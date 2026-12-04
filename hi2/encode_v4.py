# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the hi2 project
"""HI2 v4.0 encoder: 1D FWHT-128 Hessian transform, row-scale fit, GPTQ, and global allocation.

Credits & Attribution:
    The ``FWHT-128`` Gaussianisation transform (``SEED_COL = 0x12345678``) and
    coarse-scale metadata elimination are inspired by Ash (``ashhart``) and
    ``ashhart/TFQ`` (Apache-2.0). This module couples that transformed domain
    with HI2's per-channel smoothing, Hessian-aware error-compensated rounding
    (GPTQ), and Lagrangian bit-width allocation.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

import torch

from .format_v4 import (
    CODEBOOKS,
    SUPPORTED_NBITS,
    TILE,
    HI2V4Tensor,
    assemble_v4,
    codebook_fp16,
    row_bits_v4,
)
from .hessian import BLOCK_COLUMNS, inverse_factor
from .hip_ext import get_gptq_block_v4
from .transform import SEED_COL, rot_1d, unrot_1d


def transform_sigma_v4(
    sigma: torch.Tensor,
    col_scale: torch.Tensor | None = None,
    col_seed: int = SEED_COL,
    col_off: int = 0,
) -> torch.Tensor:
    """``Hs = T Sigma T^T`` with ``T = H_128 D_R diag(1 / s)`` in the 1D FWHT-128 domain."""
    work = torch.float64 if sigma.dtype == torch.float64 else torch.float32
    s = sigma.to(work)
    if col_scale is not None:
        inv = 1.0 / col_scale.to(s.device, dtype=work)
        s = s * inv[:, None] * inv[None, :]
    s = rot_1d(s, col_seed=col_seed, col_off=col_off)
    s = rot_1d(s.T, col_seed=col_seed, col_off=col_off).T
    return 0.5 * (s + s.T)


def fit_row_scale_v4(
    w_rot: torch.Tensor,
    d: torch.Tensor,
    nbits: int,
    codebook: str = "gauss_lm",
    ls_steps: int = 2,
) -> torch.Tensor:
    """Weighted RMS scale + ``ls_steps`` weighted least-squares polish, rounded to ``fp16``."""
    if nbits not in SUPPORTED_NBITS:
        raise ValueError(f"nbits must be in {SUPPORTED_NBITS}, got {nbits}")
    if codebook not in CODEBOOKS:
        raise ValueError(f"codebook must be in {CODEBOOKS}, got {codebook!r}")
    wb = w_rot.float()
    df = d.to(wb.device, dtype=torch.float32)
    if df.dim() == 1:
        df = df.unsqueeze(0)
    cb = codebook_fp16(nbits, codebook, wb.device).float()
    bounds = 0.5 * (cb[:-1] + cb[1:])
    sc = torch.sqrt((df * wb * wb).sum(-1) / df.sum(-1).clamp_min(1e-30))
    idx = torch.bucketize(wb / sc.clamp_min(1e-30).unsqueeze(-1), bounds)
    c = cb[idx]
    best_err = (df * (sc.unsqueeze(-1) * c - wb) ** 2).sum(-1)
    for _ in range(ls_steps):
        den = (df * c * c).sum(-1)
        sc_new = torch.where(
            den > 1e-30, (df * wb * c).sum(-1) / den.clamp_min(1e-30), sc
        )
        idx_new = torch.bucketize(wb / sc_new.clamp_min(1e-30).unsqueeze(-1), bounds)
        c_new = cb[idx_new]
        err_new = (df * (sc_new.unsqueeze(-1) * c_new - wb) ** 2).sum(-1)
        keep = (sc_new > 0) & (err_new < best_err)
        sc = torch.where(keep, sc_new, sc)
        c = torch.where(keep.unsqueeze(-1), c_new, c)
        best_err = torch.where(keep, err_new, best_err)
    return sc.to(torch.float16)


@dataclass
class EncodedV4:
    codes: torch.Tensor  # uint8 [N, K]
    row_scale: torch.Tensor  # fp16 [N]
    sse: torch.Tensor  # float32 [N]


@torch.no_grad()
def encode_rows_v4(
    w_rot: torch.Tensor,
    d: torch.Tensor,
    nbits: int,
    codebook: str = "gauss_lm",
    ls_steps: int = 2,
) -> EncodedV4:
    """Nearest-centroid v4 row encoder in the ``1D FWHT-128`` basis."""
    wb = w_rot.float()
    df = d.to(wb.device, dtype=torch.float32)
    row_scale = fit_row_scale_v4(wb, df, nbits, codebook, ls_steps)
    sc = row_scale.float()
    cb = codebook_fp16(nbits, codebook, wb.device).float()
    bounds = 0.5 * (cb[:-1] + cb[1:])
    codes = torch.bucketize(wb / sc.clamp_min(1e-30).unsqueeze(-1), bounds)
    codes = torch.where((sc == 0).unsqueeze(-1), torch.zeros_like(codes), codes)
    rec = (sc.unsqueeze(-1) * cb[codes]).to(torch.float16).float()
    sse = (df * (rec - wb) ** 2).sum(-1)
    return EncodedV4(codes=codes.to(torch.uint8), row_scale=row_scale, sse=sse)


def _gptq_pass(
    wb: torch.Tensor,
    sc: torch.Tensor,
    cb: torch.Tensor,
    bounds: torch.Tensor,
    u_dev: torch.Tensor,
    perm: torch.Tensor | None,
) -> torch.Tensor:
    k = wb.shape[1]
    safe_sc = sc.clamp_min(1e-30)
    zero_mask = sc == 0
    wc = wb.clone()
    if perm is not None:
        wc = wc[:, perm]
    codes_work = torch.zeros_like(wc, dtype=torch.int64)
    for i1 in range(0, k, BLOCK_COLUMNS):
        i2 = min(i1 + BLOCK_COLUMNS, k)
        w1 = wc[:, i1:i2].clone()
        err1 = torch.zeros_like(w1)
        u1 = u_dev[i1:i2, i1:i2]
        for i in range(i2 - i1):
            j = i1 + i
            col = w1[:, i]
            q = torch.bucketize(col / safe_sc, bounds)
            q = torch.where(zero_mask, torch.zeros_like(q), q)
            wq = (sc * cb[q]).to(torch.float16).float()
            codes_work[:, j] = q
            e = (col - wq) / u1[i, i]
            w1[:, i:] -= e[:, None] * u1[i, i:][None, :]
            err1[:, i] = e
        wc[:, i2:] -= err1 @ u_dev[i1:i2, i2:]

    if perm is not None:
        codes = torch.zeros_like(codes_work)
        codes[:, perm] = codes_work
        return codes
    return codes_work


def _row_err(
    rec: torch.Tensor, wb: torch.Tensor, df: torch.Tensor, hs_dev: torch.Tensor | None
) -> torch.Tensor:
    diff = rec - wb
    if hs_dev is not None:
        return ((diff @ hs_dev) * diff).sum(-1)
    return (df * diff * diff).sum(-1)


def _fit_scale_from_codes(
    wb: torch.Tensor, df: torch.Tensor, c: torch.Tensor, prev_sc: torch.Tensor
) -> torch.Tensor:
    den = (df * c * c).sum(-1)
    sc = torch.where(
        den > 1e-30, (df * wb * c).sum(-1) / den.clamp_min(1e-30), prev_sc.float()
    )
    return sc.clamp(0.0, 65504.0).to(torch.float16)


@torch.no_grad()
def encode_rows_v4_gptq(
    w_rot: torch.Tensor,
    d: torch.Tensor,
    u: torch.Tensor,
    nbits: int,
    codebook: str = "gauss_lm",
    ls_steps: int = 2,
    perm: torch.Tensor | None = None,
    refine_passes: int = 0,
    hs: torch.Tensor | None = None,
) -> EncodedV4:
    """Lazy-block GPTQ rounding in the ``1D FWHT-128`` domain with optional scale+GPTQ refinement."""
    wb = w_rot.float()
    df = d.to(wb.device, dtype=torch.float32)
    if df.dim() == 1:
        df = df.unsqueeze(0)
    u_dev = u.to(wb.device, dtype=torch.float32)
    hs_dev = hs.to(wb.device, dtype=torch.float32) if hs is not None else None
    cb = codebook_fp16(nbits, codebook, wb.device).float()
    bounds = 0.5 * (cb[:-1] + cb[1:])

    best_sc = fit_row_scale_v4(wb, df, nbits, codebook, ls_steps)
    best_codes = _gptq_pass(wb, best_sc.float(), cb, bounds, u_dev, perm)
    best_rec = (
        (best_sc.float().unsqueeze(-1) * cb[best_codes]).to(torch.float16).float()
    )

    if refine_passes > 0:
        best_err = _row_err(best_rec, wb, df, hs_dev)
        for _ in range(refine_passes):
            sc_new = _fit_scale_from_codes(wb, df, cb[best_codes], best_sc)
            codes_new = _gptq_pass(wb, sc_new.float(), cb, bounds, u_dev, perm)
            rec_new = (
                (sc_new.float().unsqueeze(-1) * cb[codes_new]).to(torch.float16).float()
            )
            err_new = _row_err(rec_new, wb, df, hs_dev)
            keep = (sc_new > 0) & (err_new < best_err)
            best_sc = torch.where(keep, sc_new, best_sc)
            best_codes = torch.where(keep.unsqueeze(-1), codes_new, best_codes)
            best_rec = torch.where(keep.unsqueeze(-1), rec_new, best_rec)
            best_err = torch.where(keep, err_new, best_err)

        sc_pol = _fit_scale_from_codes(wb, df, cb[best_codes], best_sc)
        rec_pol = (
            (sc_pol.float().unsqueeze(-1) * cb[best_codes]).to(torch.float16).float()
        )
        err_pol = _row_err(rec_pol, wb, df, hs_dev)
        keep_p = (sc_pol > 0) & (err_pol < best_err)
        best_sc = torch.where(keep_p, sc_pol, best_sc)
        best_rec = torch.where(keep_p.unsqueeze(-1), rec_pol, best_rec)

    sse = (df * (best_rec - wb) ** 2).sum(-1)
    return EncodedV4(codes=best_codes.to(torch.uint8), row_scale=best_sc, sse=sse)


def _gptq_pass_mixed(
    wb: torch.Tensor,
    sc: torch.Tensor,
    groups: list[tuple[int, torch.Tensor, torch.Tensor, torch.Tensor]],
    u_dev: torch.Tensor,
    perm: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-matrix GPTQ pass supporting heterogeneous per-row bit widths."""
    k = wb.shape[1]
    safe_sc = sc.clamp_min(1e-30)
    zero_mask = sc == 0
    wc = wb.clone()
    if perm is not None:
        wc = wc[:, perm]
    codes_work = torch.zeros_like(wc, dtype=torch.int64)
    q_col = torch.empty(wb.shape[0], dtype=torch.int64, device=wb.device)
    wq_col = torch.empty(wb.shape[0], dtype=torch.float32, device=wb.device)
    for i1 in range(0, k, BLOCK_COLUMNS):
        i2 = min(i1 + BLOCK_COLUMNS, k)
        w1 = wc[:, i1:i2].clone()
        err1 = torch.zeros_like(w1)
        u1 = u_dev[i1:i2, i1:i2]
        for i in range(i2 - i1):
            j = i1 + i
            col = w1[:, i]
            for _, idx, cb, bounds in groups:
                qm = torch.bucketize(col[idx] / safe_sc[idx], bounds)
                qm = torch.where(zero_mask[idx], torch.zeros_like(qm), qm)
                q_col[idx] = qm
                wq_col[idx] = (sc[idx] * cb[qm]).to(torch.float16).float()
            codes_work[:, j] = q_col
            e = (col - wq_col) / u1[i, i]
            w1[:, i:] -= e[:, None] * u1[i, i:][None, :]
            err1[:, i] = e
        wc[:, i2:] -= err1 @ u_dev[i1:i2, i2:]

    if perm is not None:
        codes = torch.zeros_like(codes_work)
        codes[:, perm] = codes_work
    else:
        codes = codes_work
    c_vals = torch.empty_like(wb)
    for _, idx, cb, _ in groups:
        c_vals[idx] = cb[codes[idx]]
    return codes, c_vals


@torch.no_grad()
def encode_rows_v4_gptq_mixed(
    w_rot: torch.Tensor,
    d: torch.Tensor,
    u: torch.Tensor,
    row_nbits: torch.Tensor,
    codebook: str = "gauss_lm",
    ls_steps: int = 2,
    perm: torch.Tensor | None = None,
    refine_passes: int = 0,
    hs: torch.Tensor | None = None,
) -> EncodedV4:
    """Lazy-block GPTQ rounding across rows with mixed bit widths in a single K-loop."""
    wb = w_rot.float()
    if row_nbits.numel() != wb.shape[0]:
        raise ValueError(
            f"row_nbits has {row_nbits.numel()} entries, expected {wb.shape[0]}"
        )
    widths = sorted({int(x) for x in row_nbits.tolist()})
    if len(widths) == 1:
        return encode_rows_v4_gptq(
            wb,
            d,
            u,
            widths[0],
            codebook=codebook,
            ls_steps=ls_steps,
            perm=perm,
            refine_passes=refine_passes,
            hs=hs,
        )

    df = d.to(wb.device, dtype=torch.float32)
    if df.dim() == 1:
        df = df.unsqueeze(0)
    u_dev = u.to(wb.device, dtype=torch.float32)
    hs_dev = hs.to(wb.device, dtype=torch.float32) if hs is not None else None
    nb_dev = row_nbits.to(wb.device, dtype=torch.int64)

    groups: list[tuple[int, torch.Tensor, torch.Tensor, torch.Tensor]] = []
    best_sc = torch.empty(wb.shape[0], dtype=torch.float16, device=wb.device)
    for nb in widths:
        idx = (nb_dev == nb).nonzero().flatten()
        cb = codebook_fp16(nb, codebook, wb.device).float()
        bounds = 0.5 * (cb[:-1] + cb[1:])
        groups.append((nb, idx, cb, bounds))
        best_sc[idx] = fit_row_scale_v4(wb[idx], df, nb, codebook, ls_steps)

    best_codes, c_best = _gptq_pass_mixed(wb, best_sc.float(), groups, u_dev, perm)
    best_rec = (best_sc.float().unsqueeze(-1) * c_best).to(torch.float16).float()

    if refine_passes > 0:
        best_err = _row_err(best_rec, wb, df, hs_dev)
        for _ in range(refine_passes):
            sc_new = _fit_scale_from_codes(wb, df, c_best, best_sc)
            codes_new, c_new = _gptq_pass_mixed(wb, sc_new.float(), groups, u_dev, perm)
            rec_new = (sc_new.float().unsqueeze(-1) * c_new).to(torch.float16).float()
            err_new = _row_err(rec_new, wb, df, hs_dev)
            keep = (sc_new > 0) & (err_new < best_err)
            best_sc = torch.where(keep, sc_new, best_sc)
            best_codes = torch.where(keep.unsqueeze(-1), codes_new, best_codes)
            c_best = torch.where(keep.unsqueeze(-1), c_new, c_best)
            best_rec = torch.where(keep.unsqueeze(-1), rec_new, best_rec)
            best_err = torch.where(keep, err_new, best_err)

        sc_pol = _fit_scale_from_codes(wb, df, c_best, best_sc)
        rec_pol = (sc_pol.float().unsqueeze(-1) * c_best).to(torch.float16).float()
        err_pol = _row_err(rec_pol, wb, df, hs_dev)
        keep_p = (sc_pol > 0) & (err_pol < best_err)
        best_sc = torch.where(keep_p, sc_pol, best_sc)
        best_rec = torch.where(keep_p.unsqueeze(-1), rec_pol, best_rec)

    sse = (df * (best_rec - wb) ** 2).sum(-1)
    return EncodedV4(codes=best_codes.to(torch.uint8), row_scale=best_sc, sse=sse)


def _lookup_cb_batched(
    codes_or_v: torch.Tensor,
    nb_dev: torch.Tensor,
    widths: list[int],
    cbs: dict[int, torch.Tensor],
    bounds_map: dict[int, torch.Tensor] | None = None,
    zero_mask: torch.Tensor | None = None,
    *,
    is_values: bool = False,
) -> tuple[torch.Tensor | None, torch.Tensor]:
    """Return ``(q_or_None, codebook_values)`` without boolean-mask indexing in the hot loop."""
    if len(widths) == 1:
        nb = widths[0]
        if is_values:
            q = torch.bucketize(codes_or_v, bounds_map[nb])
            if zero_mask is not None:
                q = torch.where(zero_mask, torch.zeros_like(q), q)
            return q, cbs[nb][q]
        return None, cbs[nb][codes_or_v.to(torch.int64)]

    if len(widths) == 2:
        nb0, nb1 = widths
        is1 = nb_dev == nb1
        if is_values:
            q0 = torch.bucketize(codes_or_v, bounds_map[nb0])
            q1 = torch.bucketize(codes_or_v, bounds_map[nb1])
            q = torch.where(is1, q1, q0)
            if zero_mask is not None:
                q = torch.where(zero_mask, torch.zeros_like(q), q)
            c = torch.where(is1, cbs[nb1][q1], cbs[nb0][q0])
            if zero_mask is not None:
                c = torch.where(zero_mask, cbs[nb0][0], c)
                # zero_mask forces q=0; keep exact cb[0] matching each row's bit width
                c = torch.where(zero_mask & is1, cbs[nb1][0], c)
            return q, c
        ci = codes_or_v.to(torch.int64)
        return None, torch.where(
            is1,
            cbs[nb1][ci.clamp_max(cbs[nb1].numel() - 1)],
            cbs[nb0][ci.clamp_max(cbs[nb0].numel() - 1)],
        )

    # General >= 3 widths fallback
    nb0 = widths[0]
    if is_values:
        q = torch.bucketize(codes_or_v, bounds_map[nb0])
        c = cbs[nb0][q]
        for nb in widths[1:]:
            m = nb_dev == nb
            qn = torch.bucketize(codes_or_v, bounds_map[nb])
            q = torch.where(m, qn, q)
            c = torch.where(m, cbs[nb][qn], c)
        if zero_mask is not None:
            q = torch.where(zero_mask, torch.zeros_like(q), q)
            c0 = cbs[nb0][0].expand_as(c)
            for nb in widths[1:]:
                c0 = torch.where(nb_dev == nb, cbs[nb][0], c0)
            c = torch.where(zero_mask, c0, c)
        return q, c

    ci = codes_or_v.to(torch.int64)
    c = cbs[nb0][ci.clamp_max(cbs[nb0].numel() - 1)]
    for nb in widths[1:]:
        m = nb_dev == nb
        c = torch.where(m, cbs[nb][ci.clamp_max(cbs[nb].numel() - 1)], c)
    return None, c


def _gptq_pass_batched(
    wb: torch.Tensor,
    sc: torch.Tensor,
    nb_dev: torch.Tensor,
    widths: list[int],
    cbs: dict[int, torch.Tensor],
    bounds_map: dict[int, torch.Tensor],
    u_dev: torch.Tensor,
    perm: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Batched ``[B, R, K]`` lazy-block GPTQ pass across ``B`` independent experts."""
    bsz, r, k = wb.shape
    safe_sc = sc.clamp_min(1e-30)
    zero_mask = sc == 0
    if perm is not None:
        p_idx = perm.unsqueeze(1).expand(bsz, r, k)
        wc = wb.gather(2, p_idx)
    else:
        p_idx = None
        wc = wb.clone()

    codes_work = torch.empty((bsz, r, k), dtype=torch.uint8, device=wb.device)
    nb_expand = nb_dev.unsqueeze(-1)
    hip_fn = (
        get_gptq_block_v4()
        if wb.is_cuda and BLOCK_COLUMNS <= 128 and all(nb in (2, 3, 4) for nb in widths)
        else None
    )
    if hip_fn is not None and k > 0 and r > 0 and bsz > 0:
        if not wc.is_contiguous():
            wc = wc.contiguous()
        sc_c = sc.contiguous()
        nb_u8 = nb_dev.to(torch.uint8).contiguous()
        u_c = u_dev.contiguous()
        cb2 = (
            cbs[2].contiguous()
            if 2 in cbs
            else torch.zeros(4, dtype=torch.float32, device=wb.device)
        )
        cb3 = (
            cbs[3].contiguous()
            if 3 in cbs
            else torch.zeros(8, dtype=torch.float32, device=wb.device)
        )
        cb4 = (
            cbs[4].contiguous()
            if 4 in cbs
            else torch.zeros(16, dtype=torch.float32, device=wb.device)
        )
        err1_full = torch.empty(
            (bsz, r, min(BLOCK_COLUMNS, k)), dtype=torch.float32, device=wb.device
        )
        for i1 in range(0, k, BLOCK_COLUMNS):
            i2 = min(i1 + BLOCK_COLUMNS, k)
            blk = i2 - i1
            err1 = (
                err1_full
                if blk == err1_full.size(2)
                else torch.empty((bsz, r, blk), dtype=torch.float32, device=wb.device)
            )
            hip_fn(wc, i1, blk, sc_c, nb_u8, u_c, cb2, cb3, cb4, codes_work, err1)
            if i2 < k:
                wc[:, :, i2:].baddbmm_(err1, u_c[:, i1:i2, i2:], alpha=-1.0)
    else:
        for i1 in range(0, k, BLOCK_COLUMNS):
            i2 = min(i1 + BLOCK_COLUMNS, k)
            w1 = wc[:, :, i1:i2].clone()
            err1 = torch.empty_like(w1)
            u1 = u_dev[:, i1:i2, i1:i2]
            for i in range(i2 - i1):
                col = w1[:, :, i]
                v = col / safe_sc
                q, c = _lookup_cb_batched(
                    v, nb_dev, widths, cbs, bounds_map, zero_mask, is_values=True
                )
                wq = (sc * c).to(torch.float16).float()
                codes_work[:, :, i1 + i] = q.to(torch.uint8)
                e = (col - wq) / u1[:, i, i].unsqueeze(1)
                w1[:, :, i:].baddbmm_(
                    e.unsqueeze(2), u1[:, i, i:].unsqueeze(1), alpha=-1.0
                )
                err1[:, :, i] = e
            if i2 < k:
                wc[:, :, i2:].baddbmm_(err1, u_dev[:, i1:i2, i2:], alpha=-1.0)

    del wc
    if p_idx is not None:
        codes = torch.empty_like(codes_work)
        codes.scatter_(2, p_idx, codes_work)
    else:
        codes = codes_work
    _, c_vals = _lookup_cb_batched(codes, nb_expand, widths, cbs, is_values=False)
    return codes, c_vals


def _row_err_batched(
    rec: torch.Tensor,
    wb: torch.Tensor,
    d_exp: torch.Tensor,
    hs_dev: torch.Tensor | None,
) -> torch.Tensor:
    diff = rec - wb
    if hs_dev is not None:
        return (torch.bmm(diff, hs_dev) * diff).sum(-1)
    return (d_exp * diff * diff).sum(-1)


def _fit_scale_from_codes_batched(
    wb: torch.Tensor, d_exp: torch.Tensor, c: torch.Tensor, prev_sc: torch.Tensor
) -> torch.Tensor:
    den = (d_exp * c * c).sum(-1)
    sc = torch.where(
        den > 1e-30, (d_exp * wb * c).sum(-1) / den.clamp_min(1e-30), prev_sc.float()
    )
    return sc.clamp(0.0, 65504.0).to(torch.float16)


@torch.no_grad()
def encode_rows_v4_gptq_batched(
    w_rot: torch.Tensor,
    d: torch.Tensor,
    u: torch.Tensor,
    row_nbits: torch.Tensor,
    codebook: str = "gauss_lm",
    ls_steps: int = 2,
    perm: torch.Tensor | None = None,
    refine_passes: int = 0,
    hs: torch.Tensor | None = None,
) -> EncodedV4:
    """Batched ``[B, R, K]`` mixed-width GPTQ encoder bit-identical to per-expert calls."""
    if w_rot.dim() != 3:
        raise ValueError(f"expected 3-D w_rot [B, R, K], got {tuple(w_rot.shape)}")
    bsz, r, k = w_rot.shape
    if tuple(row_nbits.shape) != (bsz, r):
        raise ValueError(f"row_nbits shape {tuple(row_nbits.shape)} != {(bsz, r)}")

    wb = w_rot.float()
    d_dev = d.to(wb.device, dtype=torch.float32)
    if d_dev.dim() == 1:
        d_dev = d_dev.unsqueeze(0).expand(bsz, k)
    d_exp = d_dev.unsqueeze(1)
    u_dev = u.to(wb.device, dtype=torch.float32)
    hs_dev = hs.to(wb.device, dtype=torch.float32) if hs is not None else None
    perm_dev = perm.to(wb.device, dtype=torch.int64) if perm is not None else None
    nb_dev = row_nbits.to(wb.device, dtype=torch.int64)

    widths = sorted({int(x) for x in nb_dev.reshape(-1).tolist()})
    cbs = {nb: codebook_fp16(nb, codebook, wb.device).float() for nb in widths}
    bounds_map = {nb: 0.5 * (cbs[nb][:-1] + cbs[nb][1:]) for nb in widths}

    wb_flat = wb.reshape(bsz * r, k)
    d_flat = d_exp.expand(bsz, r, k).reshape(bsz * r, k)
    nb_flat = nb_dev.reshape(-1)
    best_sc_flat = torch.empty(bsz * r, dtype=torch.float16, device=wb.device)
    for nb in widths:
        mask = nb_flat == nb
        best_sc_flat[mask] = fit_row_scale_v4(
            wb_flat[mask], d_flat[mask], nb, codebook, ls_steps
        )
    best_sc = best_sc_flat.reshape(bsz, r)

    best_codes, c_best = _gptq_pass_batched(
        wb, best_sc.float(), nb_dev, widths, cbs, bounds_map, u_dev, perm_dev
    )

    if refine_passes > 0:
        best_rec = (best_sc.float().unsqueeze(-1) * c_best).to(torch.float16).float()
        best_err = _row_err_batched(best_rec, wb, d_exp, hs_dev)
        del best_rec
        for _ in range(refine_passes):
            sc_new = _fit_scale_from_codes_batched(wb, d_exp, c_best, best_sc)
            codes_new, c_new = _gptq_pass_batched(
                wb, sc_new.float(), nb_dev, widths, cbs, bounds_map, u_dev, perm_dev
            )
            rec_new = (sc_new.float().unsqueeze(-1) * c_new).to(torch.float16).float()
            err_new = _row_err_batched(rec_new, wb, d_exp, hs_dev)
            del rec_new
            keep = (sc_new > 0) & (err_new < best_err)
            best_sc = torch.where(keep, sc_new, best_sc)
            best_codes = torch.where(keep.unsqueeze(-1), codes_new, best_codes)
            c_best = torch.where(keep.unsqueeze(-1), c_new, c_best)
            best_err = torch.where(keep, err_new, best_err)

        sc_pol = _fit_scale_from_codes_batched(wb, d_exp, c_best, best_sc)
        rec_pol = (sc_pol.float().unsqueeze(-1) * c_best).to(torch.float16).float()
        err_pol = _row_err_batched(rec_pol, wb, d_exp, hs_dev)
        del rec_pol
        keep_p = (sc_pol > 0) & (err_pol < best_err)
        best_sc = torch.where(keep_p, sc_pol, best_sc)

    final_rec = (best_sc.float().unsqueeze(-1) * c_best).to(torch.float16).float()
    sse = (d_exp * (final_rec - wb) ** 2).sum(-1)
    return EncodedV4(codes=best_codes, row_scale=best_sc, sse=sse)


@dataclass
class TensorTableV4:
    name: str
    shape: tuple[int, int]
    sse: torch.Tensor  # float32 [C, R]
    candidates: list[int]  # e.g. [2, 3, 4] or [2, 4]
    energy: float
    n_tokens: int
    codebook: str = "gauss_lm"
    col_scale: torch.Tensor | None = None


@dataclass
class AllocationV4:
    picks: dict[str, torch.Tensor]  # name -> candidate index per row
    bpw: float
    lam: float
    feasible: bool
    frac_by_bits: dict[int, float]


def _overhead_v4(tables: list[TensorTableV4]) -> int:
    total = 0
    for t in tables:
        widths = len(set(t.candidates))
        flag_bits = math.ceil(math.log2(widths)) if widths > 1 else 0
        total += flag_bits * t.shape[0]
        if t.col_scale is not None:
            total += 16 * t.shape[1]
    return total


def allocate_global_v4(
    tables: list[TensorTableV4],
    target_bpw: float,
    sensitivity: dict[str, float] | None = None,
    iters: int = 80,
) -> AllocationV4:
    """Global Lagrangian bisection allocating ``nbits`` per row across ``tables``."""
    sens = sensitivity or {}
    data = []
    for t in tables:
        k = t.shape[1]
        s = sens.get(t.name, 1.0)
        cost = ((s / max(t.energy, 1e-30)) * t.sse).double()
        bits = torch.tensor(
            [row_bits_v4(nb, k) for nb in t.candidates], dtype=torch.float64
        )
        data.append((t, cost, bits))

    total_w = sum(t.shape[0] * t.shape[1] for t in tables)
    overhead = _overhead_v4(tables)
    budget = target_bpw * total_w - overhead

    def solve(lam: float):
        picks: dict[str, torch.Tensor] = {}
        bits_total = 0.0
        for t, cost, bits in data:
            obj = cost + lam * bits.unsqueeze(1)
            p = obj.argmin(dim=0)
            picks[t.name] = p
            bits_total += float(bits[p].sum().item())
        return picks, bits_total

    def finish(
        picks: dict[str, torch.Tensor], bits_total: float, lam: float, ok: bool
    ) -> AllocationV4:
        counts: dict[int, int] = {}
        rows = 0
        for t, _, _ in data:
            p = picks[t.name]
            for ci, nb in enumerate(t.candidates):
                counts[nb] = counts.get(nb, 0) + int((p == ci).sum())
            rows += p.numel()
        return AllocationV4(
            picks=picks,
            bpw=(bits_total + overhead) / max(total_w, 1),
            lam=lam,
            feasible=ok,
            frac_by_bits={nb: n / max(rows, 1) for nb, n in counts.items()},
        )

    lam_hi = 1.0
    for _, cost, bits in data:
        span_b = (bits.max() - bits.min()).clamp_min(1e-9)
        lam_hi = max(
            lam_hi,
            2.0 * float(((cost.max(0).values - cost.min(0).values) / span_b).max()),
        )
    lo, hi = lam_hi * 1e-12, lam_hi
    picks_min, min_bits = solve(hi)
    if min_bits > budget:
        return finish(picks_min, min_bits, hi, False)
    picks_max, max_bits = solve(lo)
    if max_bits <= budget:
        return finish(picks_max, max_bits, lo, True)

    best_picks, best_bits, best_lam = picks_min, min_bits, hi
    for _ in range(iters):
        mid = (lo * hi) ** 0.5
        p, b = solve(mid)
        if b <= budget:
            hi, best_picks, best_bits, best_lam = mid, p, b, mid
        else:
            lo = mid
    return finish(best_picks, best_bits, best_lam, True)


@torch.no_grad()
def quantize_linear_v4(
    w: torch.Tensor,
    row_nbits: torch.Tensor,
    codebook: str = "gauss_lm",
    col_scale: torch.Tensor | None = None,
    sigma: torch.Tensor | None = None,
    damp: float = 0.01,
    act_order: bool = False,
    col_seed: int = SEED_COL,
    col_off: int = 0,
    ls_steps: int = 2,
    refine_passes: int = 0,
) -> HI2V4Tensor:
    """Quantise a 2-D linear weight ``w[R, K]`` into an :class:`HI2V4Tensor`."""
    r, k = w.shape
    if k % TILE:
        raise ValueError(f"K={k} must be a multiple of {TILE}")
    if row_nbits.numel() != r:
        raise ValueError(f"row_nbits has {row_nbits.numel()} entries, expected {r}")

    wf = w.float()
    if col_scale is not None:
        cs16 = col_scale.to(dtype=torch.float16)
        wf = wf * cs16.to(wf.device, dtype=torch.float32)
    else:
        cs16 = None
    w_rot = rot_1d(wf, col_seed=col_seed, col_off=col_off)

    if sigma is not None:
        hs_orig = transform_sigma_v4(
            sigma.to(wf.device), cs16, col_seed=col_seed, col_off=col_off
        )
        d = hs_orig.diagonal().clone()
        perm = torch.argsort(d, descending=True) if act_order else None
        hs_perm = hs_orig[perm][:, perm] if perm is not None else hs_orig
        u = inverse_factor(hs_perm, damp)
        hs_for_refine = hs_orig if refine_passes > 0 else None
        if hs_for_refine is not hs_perm:
            del hs_perm
    else:
        d = torch.ones(k, dtype=torch.float32, device=wf.device)
        u = None
        perm = None
        hs_for_refine = None

    nb = row_nbits.to(torch.int64).cpu()
    widths = sorted(set(nb.tolist()))
    pieces = []
    if u is not None and len(widths) > 1:
        enc_all = encode_rows_v4_gptq_mixed(
            w_rot,
            d,
            u,
            nb,
            codebook=codebook,
            ls_steps=ls_steps,
            perm=perm,
            refine_passes=refine_passes,
            hs=hs_for_refine,
        )
        for nbits in widths:
            rows = (nb == nbits).nonzero().flatten()
            rows_d = rows.to(w_rot.device)
            pieces.append((rows, enc_all.codes[rows_d], enc_all.row_scale[rows_d]))
    else:
        for nbits in widths:
            rows = (nb == nbits).nonzero().flatten()
            wr = w_rot[rows.to(w_rot.device)]
            if u is not None:
                enc = encode_rows_v4_gptq(
                    wr,
                    d,
                    u,
                    nbits,
                    codebook,
                    ls_steps,
                    perm=perm,
                    refine_passes=refine_passes,
                    hs=hs_for_refine,
                )
            else:
                enc = encode_rows_v4(wr, d, nbits, codebook, ls_steps)
            pieces.append((rows, enc.codes, enc.row_scale))
    return assemble_v4(
        pieces,
        row_nbits=row_nbits,
        k=k,
        codebook=codebook,
        col_scale=cs16,
        col_seed=col_seed,
        col_off=col_off,
    )


def smoothing_scale_v4(diag: torch.Tensor, alpha: float) -> torch.Tensor | None:
    """``s_j = (E[x_j^2] / geomean(E[x^2]))**(alpha / 2)`` clamped to ``[0.05, 20.0]`` as ``fp16``."""
    if alpha <= 0:
        return None
    d = diag.float().clamp_min(1e-12)
    s = (d / d.log().mean().exp()).pow(alpha / 2.0).clamp(0.05, 20.0)
    return s.to(torch.float16).cpu()


@torch.no_grad()
def probe_sensitivity_v4(
    model: torch.nn.Module,
    tables: dict[str, TensorTableV4],
    diags: dict[str, torch.Tensor],
    ids: torch.Tensor,
    dev: torch.device,
    ref_nbits: int = 2,
    floor: float = 0.05,
    batch: int = 2,
    skip_prefix: bool = True,
    log=print,
) -> dict[str, float]:
    """Single-tensor perturbation KL sensitivity probe for HI2 v4.0 (normalised to median 1)."""
    from .format_v4 import dequantize_v4
    from .layerwise import find_layers
    from .sensitivity import _layer_index, _Replay

    model.to(dev)
    model.eval()
    params = {
        f"{n}.weight": m.weight
        for n, m in model.named_modules()
        if hasattr(m, "weight") and f"{n}.weight" in tables
    }
    ids_d = ids.to(dev)
    chunks = [ids_d[i : i + batch] for i in range(0, ids_d.shape[0], batch)]
    try:
        layers = find_layers(model)[1]
    except ValueError:
        layers = None

    replay: list[dict[int, object]] = [dict() for _ in chunks]
    hooks = []
    calls = [0] * (len(layers) if layers is not None else 0)
    current = [0]
    if skip_prefix and layers is not None:
        for li, layer in enumerate(layers):

            def keep(_m, _a, out, li=li):
                replay[current[0]][li] = out
                calls[li] += 1

            hooks.append(layer.register_forward_hook(keep))

    ref = []
    for ci, c in enumerate(chunks):
        current[0] = ci
        lg = model(c, use_cache=False).logits.float()
        ref.append(torch.log_softmax(lg, -1).half())
        del lg
    for h in hooks:
        h.remove()
    replaying = bool(hooks) and (max(calls) <= len(chunks))

    def kl(first_layer: int) -> float:
        total, n = 0.0, 0
        start = first_layer if replaying else 0
        saved = []
        for ci, c in enumerate(chunks):
            for li in range(start):
                if ci == 0:
                    saved.append(layers[li])
                layers[li] = _Replay(saved[li], replay[ci][li])
            lq = torch.log_softmax(model(c, use_cache=False).logits.float(), -1)
            lr = ref[ci].float()
            total += float((lr.exp() * (lr - lq)).sum().item())
            n += lr.shape[0] * lr.shape[1]
        for li, layer in enumerate(saved):
            layers[li] = layer
        return total / max(n, 1)

    raw: list[tuple[str, float, float]] = []
    t_names = [n for n in tables if n in params]
    for k_i, name in enumerate(t_names):
        tbl = tables[name]
        p = params[name]
        orig = p.data.clone()
        ci = tbl.candidates.index(ref_nbits) if ref_nbits in tbl.candidates else 0
        nb = tbl.candidates[ci]
        wf = orig.float()
        if tbl.col_scale is not None:
            wf = wf * tbl.col_scale.to(dev, dtype=torch.float32)
        w_rot = rot_1d(wf)
        d = diags[name].to(dev)
        enc = encode_rows_v4(w_rot, d, nb, tbl.codebook)
        r = orig.shape[0]
        rows = torch.arange(r, device=dev)
        rn = torch.full((r,), nb, dtype=torch.uint8)
        qt = assemble_v4(
            [(rows, enc.codes, enc.row_scale)],
            row_nbits=rn,
            k=orig.shape[1],
            codebook=tbl.codebook,
            col_scale=tbl.col_scale,
        )
        p.data.copy_(dequantize_v4(qt, dev).to(orig.dtype))
        dkl = max(kl(_layer_index(name)), 0.0)
        p.data.copy_(orig)
        rel = float(tbl.sse[ci].sum().item()) / max(tbl.energy, 1e-30)
        raw.append((name, dkl, rel))
        if (k_i + 1) % 40 == 0 or k_i + 1 == len(t_names):
            log(
                f"sensitivity v4 {k_i + 1}/{len(t_names)}: {name} dKL={dkl:.2e} rel_err={rel:.3f}"
            )

    s_raw = [dkl / max(rel, 1e-12) for _, dkl, rel in raw]
    vals = sorted(v for v in s_raw if v > 0)
    med = vals[len(vals) // 2] if vals else 1.0
    model.cpu()
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return {
        name: max(sv / med, floor) if med > 0 else 1.0
        for (name, _, _), sv in zip(raw, s_raw)
    }


_MOE_W13_RE = re.compile(
    r"(?:^|\.)experts?(?:\.\d+)?\."
    r"(?:gate_proj|up_proj|gate_up_proj|gate_up|w1|w3|w13)(?:\.|$)"
)


def is_moe_w13_name(name: str) -> bool:
    """Return True for MoE gate/up (`w13`) projections that must keep ``col_scale=None``.

    Keeping ``col_scale=None`` on MoE ``w13`` preserves ``R_out = T`` shared-token
    ``FWHT-128`` activation transforms in ``vllm-rdna`` instead of ``T * top_k``.
    """
    return bool(_MOE_W13_RE.search(name))


@torch.no_grad()
def fit_post_gptq_col_scale_v4(
    w: torch.Tensor,
    codes: torch.Tensor,
    row_scale: torch.Tensor,
    row_nbits: torch.Tensor,
    sigma: torch.Tensor,
    *,
    codebook: str = "gauss_lm",
    col_scale: torch.Tensor | None = None,
    col_seed: int = SEED_COL,
    col_off: int = 0,
    min_scale: float = 0.05,
    max_scale: float = 20.0,
    min_rel_improve: float = 1e-6,
) -> torch.Tensor | None:
    """Closed-form Hessian-optimal post-GPTQ ``col_scale`` rescale (``0`` extra bpw).

    Solves ``min_alpha tr((W - U diag(alpha)) H (W - U diag(alpha))^T)`` in the
    unrotated original space where ``U = unrot_1d(W_rot_q)`` and ``alpha = 1 / s``.
    Returns updated ``fp16`` ``col_scale`` only when Hessian reconstruction error
    strictly improves in ``float16`` precision; otherwise returns ``col_scale``.
    """
    if codebook not in CODEBOOKS:
        raise ValueError(f"codebook must be in {CODEBOOKS}, got {codebook!r}")
    r, k = w.shape
    if codes.shape != (r, k) or row_scale.numel() != r or row_nbits.numel() != r:
        return col_scale
    if k == 0 or r == 0:
        return col_scale

    dev = codes.device
    nb_dev = row_nbits.to(dev, dtype=torch.int64)
    sc_dev = row_scale.to(dev, dtype=torch.float16).float()
    w_rot_q = torch.zeros((r, k), dtype=torch.float32, device=dev)
    for nb in sorted({int(x) for x in nb_dev.detach().cpu().unique().tolist()}):
        rows = (nb_dev == nb).nonzero().flatten()
        if rows.numel() == 0:
            continue
        cb = codebook_fp16(nb, codebook, dev).float()
        c_vals = cb[codes[rows].to(torch.int64)]
        w_rot_q[rows] = (sc_dev[rows].unsqueeze(-1) * c_vals).to(torch.float16).float()

    u = unrot_1d(w_rot_q, col_seed=col_seed, col_off=col_off).to(torch.float64)
    wf = w.to(dev, dtype=torch.float64)
    h = sigma.to(dev, dtype=torch.float64)
    h = 0.5 * (h + h.T)

    if col_scale is None:
        cs0_f64 = torch.ones(k, dtype=torch.float64, device=dev)
    else:
        cs0_f64 = col_scale.to(dev, dtype=torch.float16).to(torch.float64)
        if bool((cs0_f64 <= 0).any()) or not bool(torch.isfinite(cs0_f64).all()):
            return col_scale

    wh = wf @ h
    diff0 = wf - u / cs0_f64
    err0 = float(((diff0 @ h) * diff0).sum().item())
    if not math.isfinite(err0) or err0 <= 0.0:
        return col_scale

    a_mat = (u.T @ u) * h
    b_vec = (u * wh).sum(dim=0)
    diag_mean = float(a_mat.diagonal().abs().mean().item())
    if not math.isfinite(diag_mean) or diag_mean <= 0.0:
        return col_scale

    # Solve the symmetric [K, K] linear system on CPU FP64 for deterministic
    # bit-exact results across ROCm/CUDA/CPU worker configurations.
    a_cpu = a_mat.detach().cpu()
    b_cpu = b_vec.detach().cpu()
    eye_k = torch.eye(k, dtype=torch.float64)
    alpha_cpu: torch.Tensor | None = None
    for ridge_frac in (1e-6, 1e-3):
        try:
            alpha_cpu = torch.linalg.solve(
                a_cpu + (ridge_frac * diag_mean) * eye_k, b_cpu
            )
            break
        except RuntimeError:
            continue
    if alpha_cpu is None:
        return col_scale

    alpha = alpha_cpu.to(dev)
    fallback_alpha = 1.0 / cs0_f64
    valid = torch.isfinite(alpha) & (alpha > 0)
    alpha = torch.where(valid, alpha, fallback_alpha)
    cs_cand = (1.0 / alpha).clamp(min_scale, max_scale).to(torch.float16)
    if not bool(torch.isfinite(cs_cand).all()) or bool((cs_cand <= 0).any()):
        return col_scale

    diff1 = wf - u / cs_cand.to(torch.float64)
    err1 = float(((diff1 @ h) * diff1).sum().item())
    if not math.isfinite(err1) or err1 >= err0 * (1.0 - min_rel_improve):
        return col_scale

    target_dev = col_scale.device if col_scale is not None else torch.device("cpu")
    return cs_cand.to(target_dev)
