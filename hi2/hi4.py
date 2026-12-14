# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the hi2 project
"""HI4 quantizer: int4 weights/activations for ``v_dot8_i32_i4``.

Wire format (see ``v62-study/docs/specs/hi4-v0.md``):
``hi4_weight`` int32 ``[R, K/8]`` (8 nibbles/word, little-endian, two's
complement), ``hi4_row_scale`` fp16 ``[R]``, ``hi4_group_scale``
float8_e4m3fn ``[R, K/group]``, ``hi4_rot_signs`` int8 ``[K/128, 128]``.

Optional format extensions (all backward compatible with the v0 tensors):

* ``group`` = 16 or 32 (stage-2 and activation group size).
* A8 row escapes: ``hi4_esc_rows`` int32 ``[E_r]`` rows whose codes live in
  ``hi4_esc_weight8`` int8 ``[E_r, K]``; their row/group scales stay in
  ``hi4_row_scale`` / ``hi4_group_scale`` (int4 rows are zeroed).
* A8 column escapes (in the rotated domain): ``hi4_esc_cols`` int32 ``[E_c]``,
  ``hi4_esc_col_weight8`` int8 ``[R, E_c]``, ``hi4_esc_col_scale`` fp16
  ``[E_c]``; escaped columns hold int4 code 0, are excluded from the group
  scale search, and are applied as a rank-1 correction with fp16 activations.

Encoder levers: row normalization, FWHT-128 rotation, act-order GPTQ/LDLQ
error feedback with the real Hessian, per-group output-aware clip search
(LWC), per-group E4M3 QAD neighbour search, and A8 row/column escapes.
Activation quantization (encoder side, runtime does the same search) has a
per-token/group asymmetric zero-point QAD search.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .encode_v6 import prepare_hessian_inv_v6
from .transform import SEED_COL, _col_signs, rot_1d

HI4_VERSION = "hi4-v0"
HI4_QUANT_METHOD = "hi4"
HI4_GROUP = 32
HI4_GROUPS = (16, 32)
HI4_ROT = 128
HI4_CLIPS = (7.0, 7.5, 8.0)
HI4_CLIPS8 = (127.0, 120.0, 112.0)
HI4_ACT_QAD_SA_MULTS = (0.9375, 1.0, 1.0625)
HI4_ACT_QAD_SHIFTS = (-0.25, 0.0, 0.25)


@dataclass
class Hi4Tensor:
    """Quantized ``[R, K]`` matrix in the HI4 wire layout."""

    weight: torch.Tensor  # int32 [R, K/8]
    row_scale: torch.Tensor  # float16 [R]
    group_scale: torch.Tensor  # float8_e4m3fn [R, K/group]
    rot_signs: torch.Tensor  # int8 [K/128, 128]
    shape: tuple[int, int]
    esc_rows: torch.Tensor | None = None  # int32 [E_r]
    esc_weight8: torch.Tensor | None = None  # int8 [E_r, K]
    esc_cols: torch.Tensor | None = None  # int32 [E_c]
    esc_col_weight8: torch.Tensor | None = None  # int8 [R, E_c]
    esc_col_scale: torch.Tensor | None = None  # float16 [E_c]


def _e4m3(x: torch.Tensor) -> torch.Tensor:
    return x.to(torch.float32).to(torch.float8_e4m3fn).float()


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


def _group_size(t: Hi4Tensor) -> int:
    return t.shape[1] // t.group_scale.shape[1]


def dequantize_hi4(t: Hi4Tensor, *, include_col_escapes: bool = True) -> torch.Tensor:
    """Reference dequantization in fp32 (rotated domain)."""
    r, k = t.shape
    q = unpack_int4(t.weight, k).to(torch.float32)
    group = _group_size(t)
    s1 = t.row_scale.to(torch.float32)
    g2 = t.group_scale.to(torch.float32).repeat_interleave(group, dim=1)
    out = q * s1.unsqueeze(1) * g2
    has_rows = t.esc_rows is not None and t.esc_rows.numel() > 0
    if has_rows:
        rows = t.esc_rows.long()
        q8 = t.esc_weight8.to(torch.float32)
        out[rows] = q8 * s1[rows].unsqueeze(1) * g2[rows]
    if (
        include_col_escapes
        and t.esc_cols is not None
        and t.esc_cols.numel() > 0
    ):
        cols = t.esc_cols.long()
        vals = t.esc_col_weight8.to(torch.float32) * t.esc_col_scale.to(
            torch.float32
        ).unsqueeze(0)
        row_mask = torch.ones(r, dtype=torch.bool, device=out.device)
        if has_rows:
            row_mask[t.esc_rows.long()] = False
        out[:, cols] = torch.where(row_mask.unsqueeze(1), vals, out[:, cols])
    return out


def _group_cost(err: torch.Tensor, hgg: torch.Tensor | None) -> torch.Tensor:
    if hgg is None:
        return (err * err).sum(dim=1)
    return torch.einsum("rg,gh,rh->r", err, hgg, err)


def _search_scale(
    blk: torch.Tensor,
    hgg: torch.Tensor | None,
    qmin: int,
    qmax: int,
    clips: tuple[float, ...],
    qad: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Choose per-row group scale from clip candidates + E4M3 QAD neighbours.

    ``blk`` is ``[n, group]`` in level units; returns ``(q [n, group], s [n])``
    with ``q`` clamped to ``[qmin, qmax]`` and ``s`` float32 (E4M3-rounded).
    """
    amax = blk.abs().amax(dim=1).clamp_min(1e-12)
    costs: list[torch.Tensor] = []
    cand_q: list[torch.Tensor] = []
    cand_s: list[torch.Tensor] = []
    for c in clips:
        s0 = amax / c
        s8 = _e4m3(s0)
        scales = [s8]
        if qad:
            scales += [_e4m3(s8 * 1.125), _e4m3(s8 * 0.875)]
        for s in scales:
            qc = torch.round(blk / s.unsqueeze(1).clamp_min(1e-30)).clamp(qmin, qmax)
            e = blk - qc * s.unsqueeze(1)
            costs.append(_group_cost(e, hgg))
            cand_q.append(qc)
            cand_s.append(s)
    cost = torch.stack(costs)  # [C, n]
    pick = cost.argmin(dim=0)
    ar = torch.arange(blk.shape[0], device=blk.device)
    q_all = torch.stack(cand_q)
    s_all = torch.stack(cand_s)
    return q_all[pick, ar], s_all[pick, ar]


def _encode_group_scale(
    blk: torch.Tensor, hgg: torch.Tensor | None, qmin: int, qmax: int, clips, qad
) -> tuple[torch.Tensor, torch.Tensor]:
    return _search_scale(blk, hgg, qmin, qmax, clips, qad)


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
    act_order: bool = False,
    escape_rows: int = 0,
    escape_cols: int = 0,
) -> Hi4Tensor:
    """Quantize ``w[R, K]`` with GPTQ + LWC + QAD and optional A8 escapes.

    ``h_rot`` is the layer-input Hessian already rotated by the same
    ``rot_1d`` transform (``W D_R H``); pass ``None`` for RTN-only.

    ``act_order`` processes the ``group``-wide column blocks in descending
    Hessian-diagonal order (block act-order; the wire keeps original group
    order).  ``escape_rows`` / ``escape_cols`` select that many rows / rotated
    columns for A8 storage.
    """
    r, k = w.shape
    if group not in HI4_GROUPS:
        raise ValueError(f"group must be one of {HI4_GROUPS}, got {group}")
    if k % HI4_ROT or k % group:
        raise ValueError(f"K={k} must be divisible by {HI4_ROT} and {group}")
    dev = w.device
    h64 = h_rot.to(device=dev, dtype=torch.float64) if h_rot is not None else None
    wf = w.detach().to(torch.float32)
    s1 = wf.std(dim=1).clamp_min(1e-6)
    u_rot = rot_1d(
        wf / s1.unsqueeze(1), col_seed=col_seed, col_off=col_off, tile=HI4_ROT
    )
    signs = _col_signs(
        k // HI4_ROT, col_seed, col_off, torch.int8, dev, tile=HI4_ROT
    )
    ng = k // group
    n_er = max(0, min(int(escape_rows), r))
    n_ec = max(0, min(int(escape_cols), k))

    # ---- column escape selection (rotated-domain columns that are group maxima)
    esc_col_mask = torch.zeros(k, dtype=torch.bool, device=dev)
    if n_ec > 0:
        ua = u_rot.abs().reshape(r, ng, group)
        top2 = ua.topk(min(2, group), dim=2).values
        excess = top2[..., 0] - (top2[..., 1] if top2.shape[2] > 1 else 0.0)
        local_idx = ua.argmax(dim=2)
        col_ids = (
            torch.arange(ng, device=dev, dtype=torch.long)[None, :] * group
            + local_idx
        ).reshape(-1)
        col_score = torch.zeros(k, device=dev, dtype=torch.float64)
        col_score.index_add_(0, col_ids, excess.reshape(-1).to(torch.float64))
        sel = torch.topk(col_score, n_ec).indices.sort().values
        esc_col_mask[sel] = True
    else:
        sel = None

    # ---- block act-order: permute original groups by Hessian-diagonal mean
    if act_order and h64 is not None:
        diag = h64.diag()
        block_sens = diag.reshape(ng, group).mean(dim=1)
        bperm = torch.argsort(block_sens, descending=True)
    else:
        bperm = torch.arange(ng, device=dev)
    col_perm = (
        bperm[:, None] * group
        + torch.arange(group, device=dev, dtype=torch.long)[None, :]
    ).reshape(-1)
    h64p = h64[col_perm][:, col_perm] if h64 is not None else None
    u_hinv = prepare_hessian_inv_v6(h64p, damp) if (gptq and h64p is not None) else None

    work = u_rot[:, col_perm].to(torch.float64).clone()
    perm_esc = esc_col_mask[col_perm]
    if n_ec > 0:
        work[:, perm_esc] = 0.0

    q = torch.zeros((r, k), dtype=torch.int8, device=dev)
    gs = torch.zeros((r, ng), dtype=torch.float32, device=dev)
    clips = HI4_CLIPS if lwc else (8.0,)

    for g in range(ng):
        og = int(bperm[g].item())
        g0, g1 = g * group, (g + 1) * group
        blk_raw = work[:, g0:g1]
        local_mask = ~perm_esc[g0:g1]
        blk = blk_raw * local_mask.to(blk_raw.dtype) if n_ec > 0 else blk_raw
        hgg = h64p[g0:g1, g0:g1] if h64p is not None else None
        qc, s = _encode_group_scale(blk, hgg, -8, 7, clips, qad)
        if n_ec > 0:
            qc = torch.where(local_mask[None, :], qc, torch.zeros_like(qc))
        q[:, col_perm[g0:g1]] = qc.to(torch.int8)
        gs[:, og] = s
        if u_hinv is not None and g1 < k:
            e = blk - qc.to(torch.float64) * s.to(torch.float64).unsqueeze(1)
            p = torch.linalg.solve_triangular(
                u_hinv[g0:g1, g0:g1], u_hinv[g0:g1, g1:], upper=True
            )
            work[:, g1:] -= e @ p

    # ---- row escape selection (largest Hessian-weighted int4 row error)
    esc_rows_t = None
    esc_weight8 = None
    row_mask = torch.ones(r, dtype=torch.bool, device=dev)
    if n_er > 0:
        u_hat = q.to(torch.float64) * gs.to(torch.float64).repeat_interleave(
            group, dim=1
        )
        e_row = u_rot.to(torch.float64) - u_hat
        if n_ec > 0:
            e_row[:, sel] = 0.0
        if h64 is not None:
            row_score = ((e_row @ h64) * e_row).sum(dim=1)
        else:
            row_score = (e_row * e_row).sum(dim=1)
        er_idx = torch.topk(row_score, n_er).indices.sort().values
        row_mask[er_idx] = False
        q8_rows = torch.zeros((n_er, k), dtype=torch.int8, device=dev)
        gs8 = torch.zeros((n_er, ng), dtype=torch.float32, device=dev)
        clips8 = HI4_CLIPS8 if lwc else (127.0,)
        for g in range(ng):
            g0, g1 = g * group, (g + 1) * group
            blk_r = u_rot[er_idx, g0:g1].to(torch.float64)
            hgg = h64[g0:g1, g0:g1] if h64 is not None else None
            qc8, s8 = _encode_group_scale(blk_r, hgg, -127, 127, clips8, qad)
            q8_rows[:, g0:g1] = qc8.to(torch.int8)
            gs8[:, g] = s8
        q[er_idx, :] = 0
        gs[er_idx, :] = gs8
        esc_rows_t = er_idx.to(torch.int32).cpu()
        esc_weight8 = q8_rows.cpu()

    # ---- column escape payload (non-escaped rows only)
    esc_cols_t = None
    esc_col_weight8 = None
    esc_col_scale = None
    if n_ec > 0:
        w_rot = u_rot * s1.unsqueeze(1)
        wc = w_rot[:, sel]
        wc_use = wc * row_mask.unsqueeze(1).to(wc.dtype)
        cscale_fp16 = (wc_use.abs().amax(dim=0).clamp_min(1e-12) / 127.0).to(
            torch.float16
        )
        cscale = cscale_fp16.to(torch.float32)
        q8c = torch.round(wc / cscale.unsqueeze(0).clamp_min(1e-30)).clamp(-127, 127)
        q8c = torch.where(row_mask.unsqueeze(1), q8c, torch.zeros_like(q8c))
        esc_cols_t = sel.to(torch.int32).cpu()
        esc_col_weight8 = q8c.to(torch.int8).cpu()
        esc_col_scale = cscale_fp16.cpu()

    return Hi4Tensor(
        weight=pack_int4(q).cpu(),
        row_scale=s1.to(torch.float16).cpu(),
        group_scale=gs.to(torch.float8_e4m3fn).cpu(),
        rot_signs=signs.to(torch.int8).reshape(k // HI4_ROT, HI4_ROT).cpu(),
        shape=(r, k),
        esc_rows=esc_rows_t,
        esc_weight8=esc_weight8,
        esc_cols=esc_cols_t,
        esc_col_weight8=esc_col_weight8,
        esc_col_scale=esc_col_scale,
    )


@torch.no_grad()
def quantize_activations_hi4(
    a: torch.Tensor, group: int = HI4_GROUP, qad: bool = True
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per-token/group asymmetric int4 activation quantization (rotated domain).

    Returns ``(q [M, K] int8, sa [M, K/group] float32, zp [M, K/group] float32)``
    with reconstruction ``sa * q + zp`` and ``q`` in ``[-8, 7]``.  ``zp`` is
    the grid offset (a float; ``zp + 0.5*sa`` is the grid center), so the grid
    phase is not snapped to integer value units.  With ``qad`` the encoder
    searches x0.9375/x1.0625 scale neighbours and +/-0.25-step grid shifts
    against the exact group MSE (the non-QAD pair is included).
    """
    if a.ndim < 2:
        raise ValueError("a must be at least 2-D")
    lead = a.shape[:-1]
    k = a.shape[-1]
    if k % group:
        raise ValueError(f"K={k} must be divisible by {group}")
    x = a.to(torch.float32).reshape(-1, k // group, group)
    m = x.shape[0]
    ng = x.shape[1]
    lo = x.amin(dim=2)
    hi = x.amax(dim=2)
    sa0 = ((hi - lo) / 15.0).clamp_min(1e-6)
    mid = 0.5 * (hi + lo)
    zp0 = mid + 0.5 * sa0
    if not qad:
        q = torch.round((x - zp0.unsqueeze(2)) / sa0.unsqueeze(2)).clamp(-8, 7)
        return (
            q.to(torch.int8).reshape(*lead, k),
            sa0.reshape(*lead, ng),
            zp0.reshape(*lead, ng),
        )
    best_cost = torch.full((m, ng), float("inf"), device=x.device)
    best_sa = sa0.clone()
    best_zp = zp0.clone()
    best_q = torch.zeros_like(x)
    for mult in HI4_ACT_QAD_SA_MULTS:
        sa_c = sa0 * mult
        for dz in HI4_ACT_QAD_SHIFTS:
            # grid center is zp - 0.5*sa; keep it at mid + dz*sa
            zp_c = mid + (0.5 + dz) * sa_c
            q_c = torch.round(
                (x - zp_c.unsqueeze(2)) / sa_c.unsqueeze(2)
            ).clamp(-8, 7)
            recon = q_c * sa_c.unsqueeze(2) + zp_c.unsqueeze(2)
            cost = (x - recon).square().sum(dim=2)
            upd = cost < best_cost
            best_cost = torch.where(upd, cost, best_cost)
            best_sa = torch.where(upd, sa_c, best_sa)
            best_zp = torch.where(upd, zp_c, best_zp)
            best_q = torch.where(upd.unsqueeze(2), q_c, best_q)
    return (
        best_q.to(torch.int8).reshape(*lead, k),
        best_sa.reshape(*lead, ng),
        best_zp.reshape(*lead, ng),
    )


def dequantize_activations_hi4(
    q: torch.Tensor, sa: torch.Tensor, zp: torch.Tensor, group: int = HI4_GROUP
) -> torch.Tensor:
    """Reference dequantization ``sa * q + zp`` back to ``[..., K]`` float32."""
    lead = q.shape[:-1]
    k = q.shape[-1]
    ng = k // group
    qf = q.to(torch.float32).reshape(*lead, ng, group)
    recon = qf * sa.to(torch.float32).unsqueeze(-1) + zp.to(torch.float32).unsqueeze(-1)
    return recon.reshape(*lead, k)


def to_tensors_hi4(t: Hi4Tensor, base: str) -> dict[str, torch.Tensor]:
    """Checkpoint tensors for a Linear prefix (``base`` without ``.weight``)."""
    out = {
        f"{base}.hi4_weight": t.weight,
        f"{base}.hi4_row_scale": t.row_scale,
        f"{base}.hi4_group_scale": t.group_scale,
        f"{base}.hi4_rot_signs": t.rot_signs,
    }
    if t.esc_rows is not None and t.esc_rows.numel() > 0:
        out[f"{base}.hi4_esc_rows"] = t.esc_rows
        out[f"{base}.hi4_esc_weight8"] = t.esc_weight8
    if t.esc_cols is not None and t.esc_cols.numel() > 0:
        out[f"{base}.hi4_esc_cols"] = t.esc_cols
        out[f"{base}.hi4_esc_col_weight8"] = t.esc_col_weight8
        out[f"{base}.hi4_esc_col_scale"] = t.esc_col_scale
    return out
