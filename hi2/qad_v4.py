# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the hi2 project
"""HI2 v4.0 quantization-aware distillation (QAD): layer-wise and final logit-KL.

Credits & Attribution:
    The ``1D FWHT-128`` Gaussianisation domain (``SEED_COL = 0x12345678``) and
    coarse-scale metadata elimination used in HI2 v4.0 are inspired by Ash
    (``ashhart``) and ``ashhart/TFQ`` (https://github.com/ashhart/TFQ, Apache-2.0).

This module mirrors :mod:`hi2.qad` and :mod:`hi2.finalkl` for :class:`HI2V4Tensor`:

* :class:`FakeQuantLinearV4` maintains float32 latent weights in the stored
  ``1D FWHT-128`` basis plus trainable per-row ``fp16`` scale multipliers
  (``scale_mult``), decoding via straight-through estimation (STE) through the
  exact ``fp16(row_scale) * fp16(codebook[q])`` levels.
* :class:`ScaleLinearV4` freezes packed ``2/3/4``-bit codes (including ``2+1``
  sign-magnitude INT3) on device and optimizes only per-row ``scale_mult`` and
  norm weights during the whole-network :func:`final_kl_v4` logit-KL phase.
"""

from __future__ import annotations

import contextlib
import gc
import math
import time
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

from .format_v4 import (
    HI2V4Tensor,
    assemble_v4,
    dequantize_v4,
    effective_codebook_fp16,
    unpack_codes_v4,
)
from .pinned import PinnedWindow, module_to_device, module_to_host
from .qad import (
    QadConfig,
    QadResult,
    StepBudget,
    _buffers,
    _propagate,
    _ste,
    buffer_dtype,
    final_norm,
    is_norm_param,
    parse_layers,
    split_indices,
    train_layer,
)
from .runtime import atomic_torch_save
from .transform import TILE, _col_signs, hadamard, rot_1d

FP16_MAX = 65504.0
SCALE_MULT_MAX = 100.0
CODEBOOK_MAX = 16.0
COL_SCALE_MIN = 0.05
COL_SCALE_MAX = 20.0
RFS_AMP_MAX = 0.2206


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


@dataclass
class V4QadOptions:
    """Optional HI2 v4.1 trainable degrees of freedom for QAD and Final-KL."""

    train_codebook: bool = False
    lr_cb: float = 5e-3
    final_lr_cb: float = 5e-3
    train_col_scale: bool = False
    lr_cs: float = 1e-3
    final_lr_cs: float = 1e-3
    final_code_flips: bool = False
    final_lr_code: float = 2e-3
    final_code_wd: float = 1e-2
    final_max_shift: float = 1.5
    surrogate: str = "ste"
    rfs_amp: float = 0.184
    rfs_norm: bool = True


def v41_default_options() -> V4QadOptions:
    """Verified HI2 v4.1 default QAD/Final-KL degrees of freedom."""
    return V4QadOptions(
        train_codebook=True,
        lr_cb=5e-3,
        final_lr_cb=1e-3,
        train_col_scale=True,
        lr_cs=1e-3,
        final_lr_cs=5e-4,
        final_code_flips=False,
        final_lr_code=2e-4,
        final_code_wd=1e-2,
        final_max_shift=1.5,
        surrogate="ste",
        rfs_amp=0.184,
        rfs_norm=True,
    )


def _unrot_1d_fast(
    w_rot: torch.Tensor, h128: torch.Tensor, dr: torch.Tensor
) -> torch.Tensor:
    """Differentiable orthonormal inverse ``W = (W~) H_128 D_R`` without loops."""
    r, k = w_rot.shape
    ct = k // TILE
    return (torch.matmul(w_rot.reshape(r, ct, TILE), h128) * dr).reshape(r, k)


def _max_scale_mult(base_scale: torch.Tensor) -> torch.Tensor:
    return torch.where(
        base_scale > 0,
        FP16_MAX / base_scale.clamp_min(1e-30),
        torch.full_like(base_scale, SCALE_MULT_MAX),
    ).clamp_max(SCALE_MULT_MAX)


class _GroupV4(nn.Module):
    """Rows sharing one ``nbits``: trainable row scale multipliers and optional fp16 codebook."""

    def __init__(
        self,
        rows: torch.Tensor,
        nbits: int,
        cb_init: torch.Tensor,
        base_scale: torch.Tensor,
        train_codebook: bool = False,
    ):
        super().__init__()
        self.nbits = int(nbits)
        cb_f = cb_init.float()
        self.register_buffer("rows", rows.to(torch.int64))
        self.register_buffer("cb", cb_f)
        self.register_buffer("base_scale", base_scale.float())
        self.scale_mult = nn.Parameter(torch.ones(rows.numel(), dtype=torch.float32))
        if train_codebook:
            init_p = cb_f[4:].clone() if self.nbits == 3 else cb_f.clone()
            self.cb_param: nn.Parameter | None = nn.Parameter(init_p)
        else:
            self.cb_param = None

    def codebook_fp16_and_ste(self, grad: bool) -> tuple[torch.Tensor, torch.Tensor]:
        if self.cb_param is None:
            return self.cb, self.cb
        if self.nbits == 3:
            pos = self.cb_param.clamp(1e-4, CODEBOOK_MAX)
            cb_c = torch.cat([-pos.flip(0), pos])
        else:
            cb_c = self.cb_param.clamp(-CODEBOOK_MAX, CODEBOOK_MAX)
        cb_q = cb_c.detach().to(torch.float16).float()
        cb_h = _ste(cb_q, cb_c) if grad else cb_q
        return cb_q, cb_h

    def scale_fp16_and_ste(self, grad: bool) -> tuple[torch.Tensor, torch.Tensor]:
        sc_c = (self.base_scale * self.scale_mult).clamp(0.0, FP16_MAX)
        sc_q = sc_c.detach().to(torch.float16).float()
        sc_h = _ste(sc_q, sc_c) if grad else sc_q
        return sc_q, sc_h

    @torch.no_grad()
    def project(self) -> None:
        max_mult = _max_scale_mult(self.base_scale)
        self.scale_mult.clamp_(torch.zeros_like(max_mult), max_mult)
        if self.cb_param is not None:
            if self.nbits == 3:
                self.cb_param.clamp_(1e-4, CODEBOOK_MAX)
            else:
                self.cb_param.clamp_(-CODEBOOK_MAX, CODEBOOK_MAX)
            self.cb_param.copy_(self.cb_param.sort().values)


class FakeQuantLinearV4(nn.Module):
    """Exact HI2 v4.0/v4.1 decode as a differentiable function of float32 latents,
    per-row ``fp16`` scale multipliers, and optional trainable codebooks / ``col_scale``.

    Duck-type compatible with :func:`hi2.qad.train_layer`.
    """

    def __init__(
        self,
        w: torch.Tensor,
        t0: HI2V4Tensor,
        init: str = "weights",
        units: str = "step",
        v4_opts: V4QadOptions | None = None,
    ):
        super().__init__()
        if init not in ("ptq", "weights"):
            raise ValueError(f"init must be 'ptq' or 'weights', got {init!r}")
        if units not in ("abs", "step"):
            raise ValueError(f"units must be 'abs' or 'step', got {units!r}")
        opts = v4_opts or V4QadOptions()
        _validate_surrogate(opts.surrogate, opts.rfs_amp)
        r, k = t0.shape
        if k % TILE:
            raise ValueError(f"K={k} must be a multiple of {TILE}")
        self.shape = (r, k)
        self.codebook = t0.codebook
        self.col_seed = int(t0.col_seed)
        self.col_off = int(t0.col_off)
        self.train_codebook = bool(opts.train_codebook)
        self.train_col_scale = bool(opts.train_col_scale)
        self.surrogate = str(opts.surrogate)
        self.rfs_amp = float(opts.rfs_amp)
        self.rfs_norm = bool(opts.rfs_norm)
        self._has_init_cbt = t0.codebook_tables is not None

        cs = t0.col_scale
        self.has_scale = (cs is not None) or self.train_col_scale
        if self.has_scale:
            base_cs = (
                cs.clone().to(torch.float16)
                if cs is not None
                else torch.ones(k, dtype=torch.float16)
            )
            self.register_buffer("col_scale", base_cs)
            self.cs_mult: nn.Parameter | None = (
                nn.Parameter(torch.ones(k, dtype=torch.float32))
                if self.train_col_scale
                else None
            )
        else:
            self.register_buffer("col_scale", torch.ones(0, dtype=torch.float16))
            self.cs_mult = None

        self.register_buffer("h128", hadamard(TILE, dtype=torch.float32))
        self.register_buffer(
            "dr",
            _col_signs(
                k // TILE, self.col_seed, self.col_off, torch.float32, "cpu"
            ).unsqueeze(0),
        )

        nb = t0.row_nbits.to(torch.int64)
        self.register_buffer("row_nbits", t0.row_nbits.clone())
        groups: list[_GroupV4] = []
        v = torch.zeros(r, k, dtype=torch.float32) if init == "ptq" else None
        for nbits in sorted(set(nb.tolist())):
            rows = (nb == nbits).nonzero().flatten()
            if rows.numel() == 0:
                continue
            cb_init = effective_codebook_fp16(t0, nbits)
            grp = _GroupV4(
                rows,
                nbits,
                cb_init,
                t0.row_scale[rows],
                train_codebook=self.train_codebook,
            )
            groups.append(grp)
            if v is not None:
                wr = (k * nbits) // 32
                widx = t0.code_off[rows].to(torch.int64).unsqueeze(1) + torch.arange(wr)
                codes = unpack_codes_v4(t0.codes[widx], nbits)
                v[rows] = grp.base_scale.unsqueeze(-1) * grp.cb[codes]
        if v is None:
            wf = w.float()
            if cs is not None:
                wf = wf * cs.to(wf.device, dtype=torch.float32)
            v = rot_1d(wf, col_seed=self.col_seed, col_off=self.col_off).cpu().float()

        self.groups = nn.ModuleList(groups)
        perm = torch.cat([g.rows for g in groups])
        self.register_buffer("inv_perm", torch.argsort(perm))

        self.step_units = units == "step"
        if self.step_units:
            unit_row = torch.ones(r, 1, dtype=torch.float32)
            for g in groups:
                mean_step = (g.cb[1:] - g.cb[:-1]).mean()
                u = g.base_scale.unsqueeze(-1) * mean_step
                unit_row[g.rows] = torch.where(u > 0, u, torch.ones_like(u))
            self.register_buffer("unit", unit_row)
            self.latent = nn.Parameter((v / unit_row).contiguous())
        else:
            self.register_buffer("unit", torch.ones(0, dtype=torch.float32))
            self.latent = nn.Parameter(v.clone().contiguous())

    def param_groups(self) -> tuple[list[nn.Parameter], list[nn.Parameter]]:
        aux = [g.scale_mult for g in self.groups]
        for g in self.groups:
            if g.cb_param is not None:
                aux.append(g.cb_param)
        if self.cs_mult is not None:
            aux.append(self.cs_mult)
        return [self.latent], aux

    def _col_scale_fp16_and_ste(self, grad: bool) -> tuple[torch.Tensor, torch.Tensor]:
        base = self.col_scale.float()
        if self.cs_mult is None:
            return base, base
        cs_c = (base * self.cs_mult).clamp(COL_SCALE_MIN, COL_SCALE_MAX)
        cs_q = cs_c.detach().to(torch.float16).float()
        cs_h = _ste(cs_q, cs_c) if grad else cs_q
        return cs_q, cs_h

    @torch.no_grad()
    def project(self) -> None:
        for g in self.groups:
            g.project()
        if self.cs_mult is not None:
            base = self.col_scale.float().clamp_min(1e-12)
            self.cs_mult.clamp_(COL_SCALE_MIN / base, COL_SCALE_MAX / base)

    def _group(
        self, g: _GroupV4, grad: bool
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        sc_q, sc_h = g.scale_fp16_and_ste(grad)
        cb_q, cb_h = g.codebook_fp16_and_ste(grad)
        bounds = 0.5 * (cb_q[:-1] + cb_q[1:])
        v = self.latent[g.rows]
        if self.step_units:
            v = v * self.unit[g.rows]
        if not grad:
            v = v.detach()
        zero = sc_q == 0
        safe_sc = torch.where(zero, torch.ones_like(sc_h), sc_h)
        z = v / safe_sc.unsqueeze(-1)
        with torch.no_grad():
            q = torch.bucketize(z.detach(), bounds)
            q = torch.where(zero.unsqueeze(-1), torch.zeros_like(q), q)
            val = (sc_q.unsqueeze(-1) * cb_q[q]).to(torch.float16).float()
        if grad:
            zc = z.clamp(float(cb_q[0]), float(cb_q[-1]))
            cb_ste = _codebook_surrogate(
                zc,
                cb_q,
                cb_h,
                q,
                self.surrogate,
                self.rfs_amp,
                self.rfs_norm,
            )
            y = sc_h.unsqueeze(-1) * cb_ste
            val = _ste(val, y)
        return val, q, sc_q.to(torch.float16), cb_q.to(torch.float16)

    def stored(self, grad: bool = True) -> torch.Tensor:
        parts = [self._group(g, grad)[0] for g in self.groups]
        return torch.cat(parts)[self.inv_perm]

    def forward(self) -> torch.Tensor:
        w = _unrot_1d_fast(self.stored(True), self.h128, self.dr)
        if self.has_scale:
            _, cs_h = self._col_scale_fp16_and_ste(True)
            w = w / cs_h
        return w

    @torch.no_grad()
    def export(self, stager=None) -> HI2V4Tensor:
        to_host = (
            (lambda t: stager.to_host(t)) if stager is not None else (lambda t: t.cpu())
        )
        pieces = []
        cbt: dict[int, torch.Tensor] = {}
        keep_cbt = self.train_codebook or self._has_init_cbt
        for g in self.groups:
            _, q, sc16, cb16 = self._group(g, False)
            pieces.append((to_host(g.rows), to_host(q.to(torch.uint8)), to_host(sc16)))
            if keep_cbt:
                cbt[g.nbits] = to_host(cb16)
        cs_out = None
        if self.has_scale:
            cs_q, _ = self._col_scale_fp16_and_ste(False)
            cs_out = to_host(cs_q.to(torch.float16))
        return assemble_v4(
            pieces,
            row_nbits=to_host(self.row_nbits),
            k=self.shape[1],
            codebook=self.codebook,
            col_scale=cs_out,
            col_seed=self.col_seed,
            col_off=self.col_off,
            codebook_tables=cbt or None,
        )


class ScaleLinearV4(nn.Module):
    """Quantized HI2 v4.0/v4.1 Linear for Final-KL with trainable scales and optional
    trainable codebooks, trainable ``col_scale``, and sparse STE code flips."""

    def __init__(
        self,
        t: HI2V4Tensor,
        bias: torch.Tensor | None = None,
        v4_opts: V4QadOptions | None = None,
        shared_cs_owner: ScaleLinearV4 | None = None,
    ):
        super().__init__()
        opts = v4_opts or V4QadOptions()
        _validate_surrogate(opts.surrogate, opts.rfs_amp)
        r, k = t.shape
        if k % TILE:
            raise ValueError(f"K={k} must be a multiple of {TILE}")
        self.shape = (r, k)
        self.codebook = t.codebook
        self.col_seed = int(t.col_seed)
        self.col_off = int(t.col_off)
        self.train_codebook = bool(opts.train_codebook)
        self.train_col_scale = (
            False if shared_cs_owner is not None else bool(opts.train_col_scale)
        )
        self.final_code_flips = bool(opts.final_code_flips)
        self.max_shift = float(opts.final_max_shift)
        self.surrogate = str(opts.surrogate)
        self.rfs_amp = float(opts.rfs_amp)
        self.rfs_norm = bool(opts.rfs_norm)
        self._has_init_cbt = t.codebook_tables is not None
        # Plain list avoids registering owner as a child nn.Module or duplicating parameters.
        self._cs_owner: list[ScaleLinearV4] = (
            [shared_cs_owner] if shared_cs_owner is not None else []
        )

        self.has_scale = (
            False
            if shared_cs_owner is not None
            else ((t.col_scale is not None) or self.train_col_scale)
        )
        if self.has_scale:
            base_cs = (
                t.col_scale.float()
                if t.col_scale is not None
                else torch.ones(k, dtype=torch.float32)
            )
            self.register_buffer("col_scale", base_cs)
            self.cs_mult: nn.Parameter | None = (
                nn.Parameter(torch.ones(k, dtype=torch.float32))
                if self.train_col_scale
                else None
            )
        else:
            self.register_buffer("col_scale", torch.ones(0, dtype=torch.float32))
            self.cs_mult = None

        self.register_buffer("h128", hadamard(TILE, dtype=torch.float32))
        self.register_buffer(
            "dr",
            _col_signs(
                k // TILE, self.col_seed, self.col_off, torch.float32, "cpu"
            ).unsqueeze(0),
        )

        nb = t.row_nbits.to(torch.int64)
        self.register_buffer("row_nbits", t.row_nbits.clone())
        self.cfgs: list[int] = []
        mults: list[nn.Parameter] = []
        cb_params: list[nn.Parameter | None] = []
        code_deltas: list[nn.Parameter] = []
        rows_all: list[torch.Tensor] = []
        for i, nbits in enumerate(sorted(set(nb.tolist()))):
            rows = (nb == nbits).nonzero().flatten()
            if rows.numel() == 0:
                continue
            wr = (k * nbits) // 32
            widx = t.code_off[rows].to(torch.int64).unsqueeze(1) + torch.arange(wr)
            self.register_buffer(f"codes{i}", t.codes[widx].contiguous())
            self.register_buffer(f"rows{i}", rows.to(torch.int64))
            cb_init = effective_codebook_fp16(t, nbits).float()
            self.register_buffer(f"cb{i}", cb_init)
            self.register_buffer(f"mean_step{i}", (cb_init[1:] - cb_init[:-1]).mean())
            self.register_buffer(f"base_scale{i}", t.row_scale[rows].float())
            mults.append(nn.Parameter(torch.ones(rows.numel(), dtype=torch.float32)))
            if self.train_codebook:
                init_p = cb_init[4:].clone() if nbits == 3 else cb_init.clone()
                cb_params.append(nn.Parameter(init_p))
            else:
                cb_params.append(None)
            if self.final_code_flips:
                code_deltas.append(
                    nn.Parameter(torch.zeros(rows.numel(), k, dtype=torch.float32))
                )
            rows_all.append(rows)
            self.cfgs.append(int(nbits))
        self.scale_mult = nn.ParameterList(mults)
        self.cb_params = nn.ParameterList([p for p in cb_params if p is not None])
        self._cb_param_idx: dict[int, int] = {}
        idx_c = 0
        for gi, p in enumerate(cb_params):
            if p is not None:
                self._cb_param_idx[gi] = idx_c
                idx_c += 1
        self.code_delta = nn.ParameterList(code_deltas)
        self.register_buffer("inv_perm", torch.argsort(torch.cat(rows_all)))
        self.bias = None if bias is None else nn.Parameter(bias, requires_grad=False)

    def codes_u8(self, i: int) -> torch.Tensor:
        return unpack_codes_v4(getattr(self, f"codes{i}"), self.cfgs[i]).to(torch.uint8)

    def _scales(self, i: int) -> tuple[torch.Tensor, torch.Tensor]:
        base = getattr(self, f"base_scale{i}")
        sc_c = (base * self.scale_mult[i]).clamp(0.0, FP16_MAX)
        sc_q = sc_c.detach().to(torch.float16).float()
        return sc_q, _ste(sc_q, sc_c)

    def _codebook(self, i: int, grad: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
        if i not in self._cb_param_idx:
            cb = getattr(self, f"cb{i}")
            return cb, cb
        p = self.cb_params[self._cb_param_idx[i]]
        if self.cfgs[i] == 3:
            pos = p.clamp(1e-4, CODEBOOK_MAX)
            cb_c = torch.cat([-pos.flip(0), pos])
        else:
            cb_c = p.clamp(-CODEBOOK_MAX, CODEBOOK_MAX)
        cb_q = cb_c.detach().to(torch.float16).float()
        return cb_q, (_ste(cb_q, cb_c) if grad else cb_q)

    def _col_scale(self, grad: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
        base = self.col_scale.float()
        if self.cs_mult is None:
            return base, base
        cs_c = (base * self.cs_mult).clamp(COL_SCALE_MIN, COL_SCALE_MAX)
        cs_q = cs_c.detach().to(torch.float16).float()
        return cs_q, (_ste(cs_q, cs_c) if grad else cs_q)

    @torch.no_grad()
    def project(self) -> None:
        for i in range(len(self.cfgs)):
            base = getattr(self, f"base_scale{i}")
            max_mult = _max_scale_mult(base)
            self.scale_mult[i].clamp_(torch.zeros_like(max_mult), max_mult)
            if i in self._cb_param_idx:
                p = self.cb_params[self._cb_param_idx[i]]
                if self.cfgs[i] == 3:
                    p.clamp_(1e-4, CODEBOOK_MAX)
                else:
                    p.clamp_(-CODEBOOK_MAX, CODEBOOK_MAX)
                p.copy_(p.sort().values)
            if self.final_code_flips:
                self.code_delta[i].clamp_(-self.max_shift, self.max_shift)
        if self.cs_mult is not None:
            base = self.col_scale.float().clamp_min(1e-12)
            self.cs_mult.clamp_(COL_SCALE_MIN / base, COL_SCALE_MAX / base)

    def _group_codes(self, i: int, cb_q: torch.Tensor, cb_h: torch.Tensor, grad: bool):
        q0 = self.codes_u8(i).to(torch.int64)
        if not self.final_code_flips:
            return q0, q0, None
        step = getattr(self, f"mean_step{i}")
        delta = self.code_delta[i] if grad else self.code_delta[i].detach()
        z_cont = cb_h[q0] + delta * step
        bounds = 0.5 * (cb_q[:-1] + cb_q[1:])
        with torch.no_grad():
            q = torch.bucketize(z_cont.detach(), bounds)
        return q, q0, z_cont

    @torch.no_grad()
    def flipped_codes(self) -> tuple[int, int]:
        if not self.final_code_flips:
            tot = sum(
                int(self.shape[1]) * getattr(self, f"rows{i}").numel()
                for i in range(len(self.cfgs))
            )
            return 0, tot
        changed = 0
        total = 0
        for i in range(len(self.cfgs)):
            cb_q, cb_h = self._codebook(i, grad=False)
            q, q0, _ = self._group_codes(i, cb_q, cb_h, grad=False)
            changed += int((q != q0).sum())
            total += q0.numel()
        return changed, total

    def stored(self) -> torch.Tensor:
        parts = []
        for i in range(len(self.cfgs)):
            cb_q, cb_h = self._codebook(i, grad=True)
            sc_q, sc_h = self._scales(i)
            q, _, z_cont = self._group_codes(i, cb_q, cb_h, grad=True)
            with torch.no_grad():
                val = (sc_q.unsqueeze(-1) * cb_q[q]).to(torch.float16).float()
            if z_cont is not None:
                zc = z_cont.clamp(float(cb_q[0]), float(cb_q[-1]))
                cb_ste = _codebook_surrogate(
                    zc,
                    cb_q,
                    cb_h,
                    q,
                    self.surrogate,
                    self.rfs_amp,
                    self.rfs_norm,
                )
            else:
                cb_ste = cb_h[q]
            y = sc_h.unsqueeze(-1) * cb_ste
            parts.append(_ste(val, y))
        return torch.cat(parts)[self.inv_perm]

    def weight(self) -> torch.Tensor:
        w = _unrot_1d_fast(self.stored(), self.h128, self.dr)
        if self._cs_owner:
            _, cs_h = self._cs_owner[0]._col_scale(grad=True)
            w = w / cs_h
        elif self.has_scale:
            _, cs_h = self._col_scale(grad=True)
            w = w / cs_h
        return w

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bias = None if self.bias is None else self.bias.to(x.dtype)
        return F.linear(x, self.weight().to(x.dtype), bias)

    @torch.no_grad()
    def export(self, stager=None) -> HI2V4Tensor:
        to_host = (
            (lambda t: stager.to_host(t)) if stager is not None else (lambda t: t.cpu())
        )
        pieces = []
        cbt: dict[int, torch.Tensor] = {}
        keep_cbt = self.train_codebook or self._has_init_cbt
        for i, nbits in enumerate(self.cfgs):
            sc_q, _ = self._scales(i)
            cb_q, cb_h = self._codebook(i, grad=False)
            q, _, _ = self._group_codes(i, cb_q, cb_h, grad=False)
            pieces.append(
                (
                    to_host(getattr(self, f"rows{i}")),
                    to_host(q.to(torch.uint8)),
                    to_host(sc_q.to(torch.float16)),
                )
            )
            if keep_cbt:
                cbt[nbits] = to_host(cb_q.to(torch.float16))
        cs_out = None
        if self._cs_owner:
            cs_q, _ = self._cs_owner[0]._col_scale(grad=False)
            cs_out = to_host(cs_q.to(torch.float16))
        elif self.has_scale:
            cs_q, _ = self._col_scale(grad=False)
            cs_out = to_host(cs_q.to(torch.float16))
        return assemble_v4(
            pieces,
            row_nbits=to_host(self.row_nbits),
            k=self.shape[1],
            codebook=self.codebook,
            col_scale=cs_out,
            col_seed=self.col_seed,
            col_off=self.col_off,
            codebook_tables=cbt or None,
        )


@torch.no_grad()
def changed_scales(
    scale_params: list[tuple[torch.Tensor, nn.Parameter]],
    init_scales: list[torch.Tensor],
) -> dict:
    """Count how many ``fp16`` row scales differ from the start of final logit-KL."""
    changed = 0
    total = 0
    for (base, mult), was in zip(scale_params, init_scales):
        cur = (base * mult.detach()).clamp(0.0, FP16_MAX).to(torch.float16)
        changed += int((cur != was.to(cur.device)).sum())
        total += cur.numel()
    return {
        "count": changed,
        "values": total,
        "share": changed / total if total else 0.0,
    }


def fake_quants_v4(
    layer: nn.Module,
    names: list[str],
    inits: dict[str, HI2V4Tensor],
    qc: QadConfig,
    wstager: PinnedWindow,
    v4_opts: V4QadOptions | None = None,
) -> tuple[dict[str, FakeQuantLinearV4], dict[str, FakeQuantLinearV4] | None]:
    """Create training ``FakeQuantLinearV4`` modules and optional PTQ fallbacks."""

    def weight(name: str) -> torch.Tensor:
        return wstager.to_host(layer.get_submodule(name).weight.detach().float())

    fq = {
        name: FakeQuantLinearV4(
            weight(name), inits[name], qc.init, qc.latent_units, v4_opts=v4_opts
        )
        for name in names
    }
    fb = None
    if qc.init != "ptq":
        fb = {
            name: FakeQuantLinearV4(
                dequantize_v4(inits[name]).float(), inits[name], "ptq", "abs"
            )
            for name in names
        }
    return fq, fb


def qad_layerwise_v4(
    model: nn.Module,
    ids: torch.Tensor,
    inits: dict[str, HI2V4Tensor],
    qc: QadConfig,
    ex,
    workdir: Path,
    include,
    exclude,
    resolve,
    fp: str,
    limit_layers: int | None = None,
    log=print,
    qdir: Path | None = None,
    v4_opts: V4QadOptions | None = None,
) -> QadResult:
    """Layer-wise QAD for HI2 v4.0 tensors, mirroring :func:`hi2.qad.qad_layerwise`."""
    from .checkpoint import is_eligible
    from .layerwise import capture_inputs, find_layers

    path, layers = find_layers(model)
    prefix = path + "."
    n_layers = len(layers) if limit_layers is None else min(limit_layers, len(layers))
    train_set = parse_layers(qc.layers, len(layers))
    hidden, kwargs = capture_inputs(model, layers, ids)
    n = len(hidden)
    if n < qc.val + 1:
        raise SystemExit(f"QAD v4 needs more than {qc.val} sequences, got {n}")
    dt = buffer_dtype(qc, n, hidden[0].shape[-2], hidden[0].shape[-1], log)
    xt, xs, yt = _buffers(hidden, dt)
    del hidden
    train_idx, val_idx = split_indices(n, qc)
    qdir = qdir or workdir / "qad_v4"
    qdir.mkdir(parents=True, exist_ok=True)
    res = QadResult()
    trained_time, trained_n = 0.0, 0
    todo = sorted(i for i in train_set if i < n_layers)
    budget = StepBudget(qc, len(todo))
    head = None
    if qc.kl_layers > 0:
        head = (final_norm(model, path), model.get_output_embeddings())
    log(
        f"QAD v4: {n_layers} layers ({len(todo)} trained), {len(train_idx)} train + {len(val_idx)} held-out "
        f"sequences of {ids.shape[1]} tokens, {qc.steps} steps x {qc.batch} seqs per layer, "
        f"lr {qc.lr_w:g}/{qc.lr_p:g}, init {qc.init}, buffers {str(dt).removeprefix('torch.')}, "
        f"training on {ex.primary}"
        + (f", math {qc.dtype}" if qc.dtype != "float32" else "")
    )
    wstager = PinnedWindow()
    trained: set[int] = set()
    for li in todo:
        art = qdir / f"layer{li:03d}.pt"
        rec = torch.load(art, weights_only=False, mmap=True) if art.exists() else None
        if rec is None or rec.get("fingerprint") != fp:
            trained.add(li)
    propagate = bool(trained)
    for li in range(n_layers):
        layer = layers[li]
        linears: dict[str, str] = {}
        for name, mod in layer.named_modules():
            full = f"{prefix}{li}.{name}.weight"
            if isinstance(mod, nn.Linear) and is_eligible(
                full, mod.weight.shape, mod.weight.dtype, include, exclude
            ):
                ckpt = resolve(full) if resolve else full
                if ckpt is not None and ckpt in inits:
                    linears[name] = ckpt
        if propagate:
            _propagate(layer, ex, xt, kwargs, yt)
        art = qdir / f"layer{li:03d}.pt"
        rec = torch.load(art, weights_only=False) if art.exists() else None
        norms: dict = {}
        if rec is not None and rec.get("fingerprint") == fp:
            tensors, info = rec["tensors"], rec["info"]
            norms = rec.get("norms", {})
            log(f"QAD v4 layer {li}: reusing {art.name}")
            if li in todo:
                budget.record(info)
        else:
            tl = time.time()
            layer_inits = {nm: inits[ckpt] for nm, ckpt in linears.items()}
            if li in train_set and linears:
                fq, fb = fake_quants_v4(
                    layer, list(linears), layer_inits, qc, wstager, v4_opts=v4_opts
                )
                info = train_layer(
                    layer,
                    fq,
                    xs,
                    yt,
                    train_idx,
                    val_idx,
                    kwargs,
                    qc,
                    ex.primary,
                    log,
                    f"L{li}",
                    fb,
                    budget.allot(),
                    head if li >= n_layers - qc.kl_layers else None,
                    ex.devices,
                )
                norms = info.pop("norms", {})
                tensors = {linears[nm]: m.export(wstager) for nm, m in fq.items()}
                del fq, fb
                if ex.primary.type == "cuda":
                    torch.accelerator.empty_cache()
                trained_time += time.time() - tl
                trained_n += 1
                budget.record(info)
            else:
                tensors = {linears[nm]: t for nm, t in layer_inits.items()}
                info = {"kept": "ptq", "seconds": time.time() - tl}
            atomic_torch_save(
                {
                    "fingerprint": fp,
                    "tensors": tensors,
                    "info": info,
                    **({"norms": norms} if norms else {}),
                },
                art,
            )
            left = len([i for i in todo if i > li])
            eta = (trained_time / max(trained_n, 1)) * left
            if "val_before" in info:
                gain = 1 - info["val_after"] / max(info["val_before"], 1e-30)
                log(
                    f"QAD v4 layer {li}/{n_layers - 1}: {len(linears)} linears, held-out nMSE "
                    f"{info['val_before']:.4e} -> {info['val_after']:.4e} ({-100 * gain:+.1f}%, kept {info['kept']}), "
                    f"{info['steps']}/{info['allotted']} steps, {info['seconds']:.0f} s, ETA {eta / 60:.1f} min"
                )
            else:
                log(
                    f"QAD v4 layer {li}/{n_layers - 1}: {len(linears)} linears kept at PTQ"
                )
        res.tensors.update(tensors)
        res.layers.append(
            {"layer": li, **{k: v for k, v in info.items() if k != "trace"}}
        )

        originals = {}
        for name, ckpt in linears.items():
            mod = layer.get_submodule(name)
            originals[name] = mod.weight.data
            mod.weight.data = dequantize_v4(tensors[ckpt]).to(mod.weight.dtype)
        norm_orig = {}
        for pn, val in norms.items():
            prm = layer.get_parameter(pn)
            norm_orig[pn] = prm.data
            prm.data = val.to(torch.float16).to(prm.dtype)
            full = f"{prefix}{li}.{pn}"
            res.dense[(resolve(full) if resolve else full) or full] = val.to(
                torch.float16
            )
        if propagate:
            _propagate(layer, ex, xs, kwargs, xs)
        for name, wv in originals.items():
            layer.get_submodule(name).weight.data = wv
        for pn, wv in norm_orig.items():
            layer.get_parameter(pn).data = wv
        xt, yt = yt, xt
        gc.collect()
    if todo:
        log(budget.summary())
    if propagate and qc.final_kl > 0 and n_layers == len(layers) and xt:
        norm = final_norm(model, path)
        out = torch.empty((len(xt), *xt[0].shape[1:]), dtype=torch.float32)
        with torch.no_grad():
            for i, x in enumerate(xt):
                out[i].copy_(norm(x.float())[0])
        atomic_torch_save(
            {"fingerprint": fp, "head_inputs": out}, qdir / "head_inputs.pt"
        )
        log(f"QAD v4: saved teacher head_inputs ({out.numel() * 4 / 2**30:.2f} GiB)")
        del out
    return res


LOSS_CHUNK = 256  # positions per LM-head chunk in the loss


class _Stop(Exception):
    pass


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


@contextlib.contextmanager
def _checkpointed(layers: nn.ModuleList):
    """Run every decoder layer under activation checkpointing."""
    saved = []
    for layer in layers:
        fwd = layer.forward

        def wrapped(*args, _fwd=fwd, **kwargs):
            return checkpoint(_fwd, *args, use_reentrant=False, **kwargs)

        saved.append(fwd)
        layer.forward = wrapped
    try:
        yield
    finally:
        for layer, fwd in zip(layers, saved):
            layer.forward = fwd


def final_kl_v4(
    model: nn.Module,
    ids: torch.Tensor,
    train_idx: list[int],
    val_idx: list[int],
    tensors: dict[str, HI2V4Tensor],
    dense: dict[str, torch.Tensor],
    qc: QadConfig,
    devs: torch.device | list[torch.device],
    resolve,
    log=print,
    head_inputs: torch.Tensor | None = None,
    v4_opts: V4QadOptions | None = None,
) -> tuple[dict[str, HI2V4Tensor], dict[str, torch.Tensor], dict]:
    """Whole-network logit-KL distillation over HI2 v4.0/v4.1 scales, codebooks, smoothing, and code flips."""
    from .layerwise import find_layers
    from .looped import is_looped
    from .moe import UnfusedExperts, expert_parts
    from .sensitivity import shard_layers

    opts = v4_opts or V4QadOptions()
    devs = [devs] if isinstance(devs, torch.device) else list(devs)
    dev, last = devs[0], devs[-1]

    def place():
        if len(devs) == 1:
            module_to_device(model, dev)
            return []
        return shard_layers(model, devs)

    t0 = time.time()
    torch.manual_seed(qc.seed)
    lm = _logits_fn(model)
    stager = PinnedWindow()
    if head_inputs is not None:
        teach = {}
        for i in sorted(set(train_idx) | set(val_idx)):
            hi = head_inputs[i]
            if hi.dim() == 3 and hi.shape[0] == 1:
                hi = hi[0]
            teach[i] = hi
        t_teacher = 0.0
    else:
        hooks = place()
        teach = {}
        with torch.no_grad():
            for i in sorted(set(train_idx) | set(val_idx)):
                teach[i] = stager.to_host(
                    _head_input(model, ids[i : i + 1].to(dev)).float()
                )
        for h in hooks:
            h.remove()
        module_to_host(model, stager)
        t_teacher = time.time() - t0

    mods: dict[str, ScaleLinearV4] = {}
    targets: list[tuple[int, str, nn.Linear, str]] = []
    proj_rank = {"gate_proj": 0, "up_proj": 1, "down_proj": 2}
    for name, mod in list(model.named_modules()):
        if isinstance(mod, nn.Linear):
            ckpt = resolve(f"{name}.weight")
            if ckpt in tensors:
                parts = expert_parts(ckpt)
                rk = proj_rank.get(parts[2], 3) if parts is not None else 3
                targets.append((rk, name, mod, ckpt))
    targets.sort(key=lambda item: (item[0], item[1]))
    cs_owners: dict[tuple[str, int], ScaleLinearV4] = {}
    for _, name, mod, ckpt in targets:
        b = mod.bias.detach().float() if mod.bias is not None else None
        parts = expert_parts(ckpt)
        owner = (
            cs_owners.get((parts[0], parts[1]))
            if (parts is not None and parts[2] == "up_proj")
            else None
        )
        sl = ScaleLinearV4(tensors[ckpt], b, v4_opts=opts, shared_cs_owner=owner)
        model.set_submodule(name, sl)
        mods[ckpt] = sl
        if parts is not None and parts[2] == "gate_proj":
            cs_owners[(parts[0], parts[1])] = sl
    del targets
    if is_looped(model):
        for m in model.modules():
            if isinstance(m, UnfusedExperts):
                m.checkpoint_experts = True
    gc.collect()

    norms: dict[str, nn.Parameter] = {}
    for name, p in model.named_parameters():
        if is_norm_param(name, p):
            ckpt = resolve(name) or name
            if ckpt in dense:
                p.data = dense[ckpt].to(p.dtype)
            norms[ckpt] = p
    for p in model.parameters():
        p.requires_grad_(False)

    groups = []
    scale_pairs: list[tuple[torch.Tensor, nn.Parameter]] = []
    scale_p: list[nn.Parameter] = []
    if qc.final_bytes:
        for m in mods.values():
            for i in range(len(m.cfgs)):
                base = getattr(m, f"base_scale{i}")
                mult = m.scale_mult[i]
                mult.requires_grad_(True)
                scale_pairs.append((base, mult))
                scale_p.append(mult)
        groups.append({"params": scale_p, "lr": qc.final_lr_p})
    cb_p: list[nn.Parameter] = []
    cb_init_ref: list[tuple[ScaleLinearV4, int, torch.Tensor]] = []
    if opts.train_codebook:
        for m in mods.values():
            for i in range(len(m.cfgs)):
                if i in m._cb_param_idx:
                    p = m.cb_params[m._cb_param_idx[i]]
                    p.requires_grad_(True)
                    cb_p.append(p)
                    cb_init_ref.append(
                        (m, i, getattr(m, f"cb{i}").to(torch.float16).cpu().clone())
                    )
        if cb_p:
            groups.append({"params": cb_p, "lr": opts.final_lr_cb})
    cs_p: list[nn.Parameter] = []
    cs_init_ref: list[tuple[ScaleLinearV4, torch.Tensor]] = []
    if opts.train_col_scale:
        for m in mods.values():
            if m.cs_mult is not None:
                m.cs_mult.requires_grad_(True)
                cs_p.append(m.cs_mult)
                cs_init_ref.append((m, m.col_scale.to(torch.float16).cpu().clone()))
        if cs_p:
            groups.append({"params": cs_p, "lr": opts.final_lr_cs})
    code_p: list[nn.Parameter] = []
    if opts.final_code_flips:
        for m in mods.values():
            for d_p in m.code_delta:
                d_p.requires_grad_(True)
                code_p.append(d_p)
        if code_p:
            groups.append(
                {
                    "params": code_p,
                    "lr": opts.final_lr_code,
                    "weight_decay": opts.final_code_wd,
                }
            )
    if qc.final_norms and norms:
        for p in norms.values():
            p.data = p.data.float()
            p.requires_grad_(True)
        groups.append({"params": list(norms.values()), "lr": qc.final_lr_norm})

    place()
    model.eval()
    _, layers = find_layers(model)
    opt = torch.optim.AdamW(groups, weight_decay=0.0)
    steps = qc.final_kl
    warm = max(1, int(qc.warmup * steps))

    def lr_scale(s: int) -> float:
        if s < warm:
            return (s + 1) / warm
        return 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_scale)
    trainable = [p for g in groups for p in g["params"]]

    def snapshot():
        return [p.detach().to("cpu", copy=True) for p in trainable]

    def restore(st) -> None:
        with torch.no_grad():
            for p, v in zip(trainable, st):
                p.copy_(v.to(p.device))

    n_tok = ids.shape[1]
    k_tok = min(qc.final_tokens, n_tok) if qc.final_tokens > 0 else n_tok
    gen = torch.Generator().manual_seed(qc.seed + 2)

    def positions():
        if k_tok >= n_tok:
            return None
        return torch.randperm(n_tok, generator=gen)[:k_tok].sort().values.to(last)

    @torch.no_grad()
    def val_kl() -> tuple[float, list[float]]:
        each = [
            _kl_loss(
                lm,
                _head_input(model, ids[i : i + 1].to(dev)).float(),
                teach[i].to(last),
                None,
                grad=False,
            )
            for i in val_idx
        ]
        return sum(each) / max(len(val_idx), 1), each

    acc = getattr(torch, "accelerator", None)
    on_gpu = dev.type != "cpu" and acc is not None
    peak = [0.0] * len(devs)

    def note_peaks() -> list[float]:
        if not on_gpu:
            return []
        now = [torch.cuda.max_memory_allocated(d) / 2**30 for d in devs]
        for d in devs:
            torch.cuda.reset_peak_memory_stats(d)
        for i, gib in enumerate(now):
            peak[i] = max(peak[i], gib)
        return now

    if on_gpu:
        for d in devs:
            torch.cuda.reset_peak_memory_stats(d)

    v0, v0_each = val_kl()
    best, best_state, best_step = v0, snapshot(), 0
    init_scales = [base.to(torch.float16).cpu().clone() for base, _ in scale_pairs]

    def sc_stats() -> dict:
        return changed_scales(scale_pairs, init_scales)

    log(
        f"final KL v4: {len(mods)} quantized Linears, {len(norms)} norms, "
        f"{sum(p.numel() for p in trainable) / 1e6:.2f}M trainable values, {steps} steps x "
        f"{qc.final_batch} windows, held-out KL {v0:.4f} (teacher {t_teacher:.0f} s)"
    )
    every = max(1, steps // max(1, qc.final_evals))
    order: list[int] = []
    g = torch.Generator().manual_seed(qc.seed)
    trace = [(0, None, v0)]
    evals = [
        {"step": 0, "held_out": v0, "windows": v0_each, "changed_scales": sc_stats()}
    ]
    steps_log: list[dict] = []
    touched: set[str] = set()
    with _checkpointed(layers):
        for step in range(steps):
            t_step = time.time()
            if len(order) < qc.final_batch:
                order += [
                    train_idx[j]
                    for j in torch.randperm(len(train_idx), generator=g).tolist()
                ]
            batch, order = order[: qc.final_batch], order[qc.final_batch :]
            tot = 0.0
            for i in batch:
                hs = _head_input(model, ids[i : i + 1].to(dev)).float()
                hd = hs.detach().requires_grad_(True)
                tot += _kl_loss(lm, hd, teach[i].to(last), positions()) / len(batch)
                hs.backward(hd.grad / len(batch))
            if step == 0:
                touched = {c for c, p in norms.items() if p.grad is not None}
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            for m in mods.values():
                m.project()
            step_s = time.time() - t_step
            now = note_peaks()
            steps_log.append(
                {
                    "step": step + 1,
                    "train": tot,
                    "seconds": round(step_s, 1),
                    "peak_gib": [round(x, 2) for x in now],
                }
            )
            log(
                f"  final KL v4 step {step + 1}/{steps} train {tot:.4f}, {step_s:.1f} s"
                + (f", peak {'/'.join(f'{x:.1f}' for x in now)} GiB" if now else "")
            )
            if (step + 1) % every == 0 or step + 1 == steps:
                vl, each = val_kl()
                note_peaks()
                cs = sc_stats()
                trace.append((step + 1, tot, vl))
                evals.append(
                    {
                        "step": step + 1,
                        "held_out": vl,
                        "windows": each,
                        "changed_scales": cs,
                    }
                )
                if vl < best:
                    best, best_state, best_step = vl, snapshot(), step + 1
                log(
                    f"  final KL v4 step {step + 1}/{steps} train {tot:.4f} held-out {vl:.4f} "
                    f"scales changed {cs['count']:,}/{cs['values']:,} ({100 * cs['share']:.2f} %)"
                )

    restore(best_state)
    out_t = dict(tensors)
    for ckpt, m in mods.items():
        out_t[ckpt] = m.export(stager)
    out_d = dict(dense)
    if qc.final_norms and steps > 0:
        for ckpt, p in norms.items():
            if ckpt in touched:
                out_d[ckpt] = p.detach().to(torch.float16).cpu()
    note_peaks()
    kept_sc = sc_stats()
    flipped_info = None
    if opts.final_code_flips:
        ch_c = sum(m.flipped_codes()[0] for m in mods.values())
        tot_c = sum(m.flipped_codes()[1] for m in mods.values())
        flipped_info = {
            "count": ch_c,
            "values": tot_c,
            "share": ch_c / tot_c if tot_c else 0.0,
        }
    changed_cb = None
    if opts.train_codebook and cb_init_ref:
        ch_cb, tot_cb = 0, 0
        for m, gi, init_cb in cb_init_ref:
            cur_cb = m._codebook(gi, grad=False)[0].to(torch.float16).cpu()
            ch_cb += int((cur_cb != init_cb).sum())
            tot_cb += cur_cb.numel()
        changed_cb = {
            "count": ch_cb,
            "values": tot_cb,
            "share": ch_cb / tot_cb if tot_cb else 0.0,
        }
    changed_cs = None
    if opts.train_col_scale and cs_init_ref:
        ch_cs, tot_cs = 0, 0
        for m, init_cs in cs_init_ref:
            cur_cs = m._col_scale(grad=False)[0].to(torch.float16).cpu()
            ch_cs += int((cur_cs != init_cs).sum())
            tot_cs += cur_cs.numel()
        changed_cs = {
            "count": ch_cs,
            "values": tot_cs,
            "share": ch_cs / tot_cs if tot_cs else 0.0,
        }

    info = {
        "val_before": v0,
        "val_after": best,
        "kept": "init" if best == v0 else "best",
        "best_step": best_step,
        "steps": steps,
        "seconds": time.time() - t0,
        "teacher_seconds": t_teacher,
        "gpu_peak_gib": max(peak) if on_gpu else None,
        "gpu_peak_gib_per_device": [round(x, 2) for x in peak] if on_gpu else None,
        "changed_scales": kept_sc,
        **({"flipped_codes": flipped_info} if flipped_info is not None else {}),
        **({"changed_codebooks": changed_cb} if changed_cb is not None else {}),
        **({"changed_col_scales": changed_cs} if changed_cs is not None else {}),
        "trace": trace,
        "evals": evals,
        "steps_log": steps_log,
    }
    extra_log = ""
    if flipped_info is not None:
        extra_log += (
            f", codes flipped {flipped_info['count']:,}/{flipped_info['values']:,}"
        )
    if changed_cb is not None:
        extra_log += f", cb changed {changed_cb['count']:,}/{changed_cb['values']:,}"
    if changed_cs is not None:
        extra_log += f", cs changed {changed_cs['count']:,}/{changed_cs['values']:,}"
    log(
        f"final KL v4: held-out KL {v0:.4f} -> {best:.4f} ({100 * (best / max(v0, 1e-30) - 1):+.1f}%), "
        f"kept {info['kept']} (step {best_step}), scales changed {kept_sc['count']:,}/{kept_sc['values']:,}"
        f"{extra_log}, {info['seconds'] / 60:.1f} min"
    )
    return out_t, out_d, info
