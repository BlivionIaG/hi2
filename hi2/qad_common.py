# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the hi2 project
"""Shared QAD surrogate and chunked KL distillation helpers for HI2."""

from __future__ import annotations

import contextlib
import math

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

FP16_MAX = 65504.0
SCALE_MULT_MAX = 100.0
CODEBOOK_MAX = 16.0
COL_SCALE_MIN = 0.05
COL_SCALE_MAX = 20.0
RFS_AMP_MAX = 0.2206

LOSS_CHUNK = 256  # positions per LM-head chunk in the loss


class _Stop(Exception):
    pass


def _validate_surrogate(surrogate: str, rfs_amp: float) -> None:
    """Validate QAD surrogate configuration (STE vs Rotated Fourier Surrogate)."""
    if surrogate not in ("ste", "rfs"):
        raise ValueError(f"surrogate must be 'ste' or 'rfs', got {surrogate!r}")
    if isinstance(rfs_amp, bool) or not isinstance(rfs_amp, (int, float)):
        raise ValueError(f"rfs_amp must be a float, got {rfs_amp!r}")
    amp = float(rfs_amp)
    if not math.isfinite(amp) or amp < 0.0 or amp > RFS_AMP_MAX:
        raise ValueError(
            f"rfs_amp must be in [0.0, {RFS_AMP_MAX}] for well-conditioned M=0 RFS, got {rfs_amp!r}"
        )


def _rfs_codebook_grad_scale(
    z_clamped: torch.Tensor,
    cb_q: torch.Tensor,
    amp: float,
    normalize: bool = True,
) -> torch.Tensor:
    """1st-order Rotated Fourier Surrogate multiplier (arXiv:2612.00568, §3.1-3.4).

    Maps each clamped value onto the local interval ``[c_i, c_{i+1}]`` of the ordered
    non-uniform codebook ``cb_q`` and evaluates Eq. 7 in the backward pass only.
    ``amp = 0`` recovers exact identity STE (multiplier ``1``).
    """
    if amp <= 0.0 or cb_q.numel() < 2:
        return torch.ones_like(z_clamped)
    with torch.no_grad():
        zd = z_clamped.detach()
        idx_lo = (torch.bucketize(zd, cb_q, right=True) - 1).clamp(0, cb_q.numel() - 2)
        c_lo = cb_q[idx_lo]
        c_hi = cb_q[idx_lo + 1]
        delta = (c_hi - c_lo).clamp_min(1e-12)
        x_norm = ((zd - c_lo) / delta).clamp(0.0, 1.0)
        x_q = torch.round(x_norm)
        alpha = math.sqrt(2.0) * math.pi * float(amp)
        cos_t = torch.cos(math.pi * (x_norm + x_q))
        g = (1.0 - alpha * cos_t) / (1.0 + alpha * cos_t)
        if normalize and g.numel() > 0:
            g = g / g.mean().clamp_min(1e-12)
        return g


def _codebook_surrogate(
    z_clamped: torch.Tensor,
    cb_q: torch.Tensor,
    cb_h: torch.Tensor,
    q: torch.Tensor,
    surrogate: str,
    rfs_amp: float,
    rfs_norm: bool,
) -> torch.Tensor:
    """Backward surrogate ``cb_h[q] + g * (zc - zc.detach())`` for codebook rounding."""
    diff = z_clamped - z_clamped.detach()
    if surrogate == "rfs" and rfs_amp > 0.0:
        g = _rfs_codebook_grad_scale(z_clamped, cb_q, rfs_amp, normalize=rfs_norm)
        return cb_h[q] + g * diff
    return cb_h[q] + diff


def _head_input(model: nn.Module, ids: torch.Tensor) -> torch.Tensor:
    """Run ``model`` up to its LM head and return the head's input ``[T, H]``."""
    got = []

    def grab(_m, args):
        got.append(args[0])
        raise _Stop

    h = model.get_output_embeddings().register_forward_pre_hook(grab)
    try:
        with contextlib.suppress(_Stop):
            model(ids, use_cache=False)
    finally:
        h.remove()
    return got[0][0]


class _Logits(nn.Module):
    """LM head plus optional ``logit_softcap`` op seen by the loss."""

    def __init__(self, head: nn.Module, cap: nn.Module | None):
        super().__init__()
        self.head, self.cap = head, cap

    def forward(self, h):
        dtype = getattr(getattr(self.head, "weight", None), "dtype", h.dtype)
        out = self.head(h.to(dtype))
        return out if self.cap is None else self.cap(out.float())


def _logits_fn(model: nn.Module) -> nn.Module:
    head = model.get_output_embeddings()
    cap = getattr(model, "logit_softcap", None)
    return _Logits(head, cap) if isinstance(cap, nn.Module) else head


def _kl_loss(lm: nn.Module, hs: torch.Tensor, ht: torch.Tensor, pos=None, grad=True):
    """Mean over positions of KL(teacher || student) in chunked checkpoints."""
    if pos is not None:
        hs, ht = hs[pos], ht[pos]
    n = hs.shape[0]

    def chunk(a, b):
        with torch.no_grad():
            lt = torch.log_softmax(lm(b).float(), -1)
        ls = torch.log_softmax(lm(a).float(), -1)
        return (lt.exp() * (lt - ls)).sum()

    total = 0.0
    for s in range(0, n, LOSS_CHUNK):
        a, b = hs[s : s + LOSS_CHUNK], ht[s : s + LOSS_CHUNK]
        if grad:
            v = checkpoint(chunk, a, b, use_reentrant=False) / n
            v.backward()
            total += v.item()
        else:
            total += chunk(a, b).item() / n
    return total
