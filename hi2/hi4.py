# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the hi2 project
"""HI4 v0 quantizer: int4 weights/activations for ``v_dot8_i32_i4``.

Wire format (see ``v62-study/docs/specs/hi4-v0.md``):
``hi4_weight`` int32 ``[R, K/8]`` (8 nibbles/word, little-endian, two's
complement), ``hi4_row_scale`` fp16 ``[R]``, ``hi4_group_scale``
float8_e4m3fn ``[R, K/32]``, ``hi4_rot_signs`` int8 ``[K/128, 128]``.

The encoder is the quality lever: row normalization, FWHT-128 rotation
(shared with HI2), GPTQ/LDLQ error feedback, per-group output-aware clip
search, and a per-group ``E4M3`` QAD neighbour search (encoder-only, zero
extra bits).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .encode_v6 import prepare_hessian_inv_v6
from .transform import SEED_COL, _col_signs, rot_1d

HI4_VERSION = "hi4-v0"
HI4_QUANT_METHOD = "hi4"
HI4_GROUP = 32
HI4_ROT = 128
HI4_CLIPS = (7.0, 7.5, 8.0)


@dataclass
class Hi4Tensor:
    """Quantized ``[R, K]`` matrix in the HI4 v0 wire layout."""

    weight: torch.Tensor  # int32 [R, K/8]
    row_scale: torch.Tensor  # float16 [R]
    group_scale: torch.Tensor  # float8_e4m3fn [R, K/32]
    rot_signs: torch.Tensor  # int8 [K/128, 128]
    shape: tuple[int, int]


def _e4m3(x: torch.Tensor) -> torch.Tensor:
    return x.to(torch.float8_e4m3fn).float()


def pack_int4(q: torch.Tensor) -> torch.Tensor:
    """Pack int4 codes ``[-8, 7]`` (``[R, K]``) into ``[R, K/8]`` int32 words."""
    r, k = q.shape
    if k % 8:
        raise ValueError(f"K={k} must be a multiple of 8")
    nib = (q.to(torch.int32) & 0xF).reshape(r, k // 8, 8)
    shifts = (torch.arange(8, device=q.device, dtype=torch.int32) * 4).reshape(1, 1, 8)
    return (nib << shifts).sum(dim=2, dtype=torch.int32)


def unpack_int4(w: torch.Tensor, k: int) -> torch.Tensor:
    """Inverse of :func:`pack_int4`: ``[R, K/8]`` int32 -> ``[R, K]`` int8."""
    shifts = (torch.arange(8, device=w.device, dtype=torch.int32) * 4).reshape(1, 1, 8)
    nib = (w.to(torch.int32).unsqueeze(2) >> shifts) & 0xF
    q = nib.reshape(w.shape[0], k)
    return torch.where(q >= 8, q - 16, q).to(torch.int8)


def dequantize_hi4(t: Hi4Tensor) -> torch.Tensor:
    """Reference dequantization ``s1 * s2[group] * q`` in fp32."""
    r, k = t.shape
    q = unpack_int4(t.weight, k).to(torch.float32)
    g2 = t.group_scale.to(torch.float32).repeat_interleave(k // t.group_scale.shape[1], 1)
    return q * t.row_scale.to(torch.float32).unsqueeze(1) * g2


def _group_cost(err: torch.Tensor, hgg: torch.Tensor | None) -> torch.Tensor:
    if hgg is None:
        return (err * err).sum(dim=1)
    return torch.einsum("rg,gh,rh->r", err, hgg, err)


@torch.no_grad()
def quantize_matrix_hi4(
    w: torch.Tensor,
    h_rot: torch.Tensor | None = None,
    *,
    group: int = HI4_GROUP,
    gptq: bool = True,
    lwc: bool = True,
    qad: bool = True,
    damp: float = 0.01,
    col_seed: int = SEED_COL,
    col_off: int = 0,
) -> Hi4Tensor:
    """Quantize ``w[R, K]`` with GPTQ + LWC + per-group E4M3 QAD.

    ``h_rot`` is the layer-input Hessian already rotated by the same
    ``rot_1d`` transform (``W D_R H``); pass ``None`` for RTN-only.
    """
    r, k = w.shape
    if k % HI4_ROT or k % group:
        raise ValueError(f"K={k} must be divisible by {HI4_ROT} and {group}")
    dev = w.device
    if h_rot is not None:
        h_rot = h_rot.to(dev)
    wf = w.detach().to(torch.float32)
    s1 = wf.std(dim=1).clamp_min(1e-6)
    u_rot = rot_1d(wf / s1.unsqueeze(1), col_seed=col_seed, col_off=col_off, tile=HI4_ROT)
    signs = _col_signs(k // HI4_ROT, col_seed, col_off, torch.int8, dev, tile=HI4_ROT)

    h64 = h_rot.to(torch.float64) if h_rot is not None else None
    u_hinv = prepare_hessian_inv_v6(h64, damp) if (gptq and h64 is not None) else None

    work = u_rot.to(torch.float64).clone()
    q = torch.empty((r, k), dtype=torch.int8, device=dev)
    gs = torch.empty((r, k // group), dtype=torch.float32, device=dev)
    clips = HI4_CLIPS if lwc else (8.0,)

    for g in range(k // group):
        g0, g1 = g * group, (g + 1) * group
        blk = work[:, g0:g1]
        amax = blk.abs().amax(dim=1).clamp_min(1e-12)
        hgg = h64[g0:g1, g0:g1] if h64 is not None else None

        costs: list[torch.Tensor] = []
        cand_q: list[torch.Tensor] = []
        cand_s: list[float | torch.Tensor] = []
        for c in clips:
            s0 = amax / c
            s8 = _e4m3(s0)
            scales = [s8]
            if qad:
                scales += [_e4m3(s8 * 1.125), _e4m3(s8 * 0.875)]
            for s in scales:
                qc = torch.round(blk / s.unsqueeze(1).clamp_min(1e-30)).clamp(-8, 7)
                e = blk - qc * s.unsqueeze(1)
                costs.append(_group_cost(e, hgg))
                cand_q.append(qc)
                cand_s.append(s)
        cost = torch.stack(costs)  # [C, R]
        pick = cost.argmin(dim=0)
        ar = torch.arange(r, device=dev)
        q[:, g0:g1] = torch.stack(cand_q)[pick, ar].to(torch.int8)
        gs[:, g] = torch.stack(
            [s if torch.is_tensor(s) else torch.full_like(amax, s) for s in cand_s]
        )[pick, ar]

        if u_hinv is not None and g1 < k:
            e = blk - q[:, g0:g1].to(torch.float64) * gs[:, g].to(torch.float64).unsqueeze(1)
            p = torch.linalg.solve_triangular(
                u_hinv[g0:g1, g0:g1], u_hinv[g0:g1, g1:], upper=True
            )
            work[:, g1:] -= e @ p

    return Hi4Tensor(
        weight=pack_int4(q).cpu(),
        row_scale=s1.to(torch.float16).cpu(),
        group_scale=gs.to(torch.float8_e4m3fn).cpu(),
        rot_signs=signs.to(torch.int8).reshape(k // HI4_ROT, HI4_ROT).cpu(),
        shape=(r, k),
    )


def to_tensors_hi4(t: Hi4Tensor, base: str) -> dict[str, torch.Tensor]:
    """Checkpoint tensors for a Linear prefix (``base`` without ``.weight``)."""
    return {
        f"{base}.hi4_weight": t.weight,
        f"{base}.hi4_row_scale": t.row_scale,
        f"{base}.hi4_group_scale": t.group_scale,
        f"{base}.hi4_rot_signs": t.rot_signs,
    }
