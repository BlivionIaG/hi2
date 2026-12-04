# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the hi2 project
"""HI2 v5.0 encoder: FWHT-{128,256,512} Hessian transforms, ``gauss_lm_i8`` & ``plain8``
GPTQ with local Hessian stability guard, post-GPTQ ``col_scale`` polish (``!w13``),
and ``R_GROUP = 64`` block-row sensitivity allocation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import regex as re
import torch

from .encode_v4 import is_moe_w13_name
from .format_v5 import (
    CODEBOOKS_V5,
    GAUSS_LM_MAX_ABS,
    ROW_GROUP_V5,
    SUPPORTED_NBITS_V5,
    SUPPORTED_ROT_IN_V5,
    SUPPORTED_ROT_OUT_V5,
    HI2V5Tensor,
    assemble_v5,
    codebook_i8_v5,
    row_bits_v5,
)
from .hessian import BLOCK_COLUMNS, inverse_factor
from .hip_ext import get_gptq_block_v5
from .transform import SEED_COL, SEED_ROW, rot_1d, rot_rows_1d, unrot_1d, unrot_rows_1d

_MLP_DOWN_RE = re.compile(r"(?:^|\.)(?:down_proj|w2)(?:\.|$)")
_MLP_IN_RE = re.compile(
    r"(?:^|\.)(?:gate_proj|up_proj|gate_up_proj|gate_up|w1|w3|w13)(?:\.|$)"
)
_ROT_OUT_ALLOWED_RE = re.compile(r"(?:^|\.)(?:down_proj|w2|o_proj|out_proj)(?:\.|$)")


def damping_for_name_v5(name: str) -> float:
    """Normative per-group Hessian damping schedule (spec §3.2)."""
    if _MLP_DOWN_RE.search(name):
        return 0.35
    if _MLP_IN_RE.search(name):
        return 0.10
    return 0.05


def cold_expert_threshold_v5(k: int, min_expert_tokens: int = 0) -> int:
    """Cold-expert RTN fallback threshold ``max(64, H, min_expert_tokens)`` (spec §3.2)."""
    return max(64, int(k), int(min_expert_tokens))


def is_rot_out_allowed_v5(name: str) -> bool:
    """Selective ``rot_out = 128`` is permitted ONLY on ``w2``/``down_proj`` and ``o_proj``."""
    return bool(_ROT_OUT_ALLOWED_RE.search(name)) and not is_moe_w13_name(name)


def validate_rot_out_v5(name: str, rows: int, rot_out: int) -> None:
    if rot_out not in SUPPORTED_ROT_OUT_V5:
        raise ValueError(f"rot_out must be in {SUPPORTED_ROT_OUT_V5}, got {rot_out}")
    if rot_out == 1:
        return
    if not is_rot_out_allowed_v5(name):
        raise ValueError(
            f"{name}: rot_out={rot_out} is forbidden outside w2/down_proj and o_proj/out_proj"
        )
    if rows <= 0 or rows % rot_out:
        raise ValueError(
            f"{name}: R={rows} must be a positive multiple of rot_out={rot_out}"
        )


def transform_sigma_v5(
    sigma: torch.Tensor,
    col_scale: torch.Tensor | None = None,
    col_seed: int = SEED_COL,
    col_off: int = 0,
    rot_in: int = 128,
) -> torch.Tensor:
    """``Hs = T Sigma T^T`` in FP64/FP32 with ``T = H_{rot_in} D_R diag(1 / s)``."""
    if rot_in not in SUPPORTED_ROT_IN_V5:
        raise ValueError(f"rot_in must be in {SUPPORTED_ROT_IN_V5}, got {rot_in}")
    work = torch.float64 if sigma.dtype == torch.float64 else torch.float32
    s = sigma.to(work)
    if col_scale is not None:
        inv = 1.0 / col_scale.to(s.device, dtype=work)
        s = s * inv[:, None] * inv[None, :]
    s = rot_1d(s, col_seed=col_seed, col_off=col_off, tile=rot_in)
    s = rot_1d(s.T, col_seed=col_seed, col_off=col_off, tile=rot_in).T
    return 0.5 * (s + s.T)


@dataclass
class EncodedV5:
    codes: torch.Tensor  # uint8 [N, K] for 2/3/4b or int8 [N, K] for 8b (plain8)
    row_scale: torch.Tensor  # float32 [N]
    sse: torch.Tensor  # float32 [N]
    solver_mode: str = "gptq"


def fit_row_scale_v5(
    w_rot: torch.Tensor,
    d: torch.Tensor,
    nbits: int,
    codebook: str = "gauss_lm_i8",
    ls_steps: int = 2,
) -> torch.Tensor:
    """Fit ``float32[N]`` ``row_scale`` pre-folded for signed ``int8`` codebooks / ``plain8``."""
    if nbits not in SUPPORTED_NBITS_V5:
        raise ValueError(f"nbits must be in {SUPPORTED_NBITS_V5}, got {nbits}")
    if codebook not in CODEBOOKS_V5:
        raise ValueError(f"codebook must be in {CODEBOOKS_V5}, got {codebook!r}")
    wb = w_rot.float()
    if nbits == 8:
        return (wb.abs().amax(dim=-1) / 127.0).to(torch.float32)

    df = d.to(wb.device, dtype=torch.float32)
    if df.dim() == 1:
        df = df.unsqueeze(0)
    cb = codebook_i8_v5(nbits, codebook, wb.device).float()
    bounds = 0.5 * (cb[:-1] + cb[1:])
    sc = torch.sqrt((df * wb * wb).sum(-1) / df.sum(-1).clamp_min(1e-30)) * (
        GAUSS_LM_MAX_ABS[nbits] / 127.0
    )
    idx = torch.bucketize((wb / sc.clamp_min(1e-30).unsqueeze(-1)).contiguous(), bounds)
    c = cb[idx]
    best_err = (df * (sc.unsqueeze(-1) * c - wb) ** 2).sum(-1)
    for _ in range(ls_steps):
        den = (df * c * c).sum(-1)
        sc_new = torch.where(
            den > 1e-30, (df * wb * c).sum(-1) / den.clamp_min(1e-30), sc
        )
        idx_new = torch.bucketize(
            (wb / sc_new.clamp_min(1e-30).unsqueeze(-1)).contiguous(), bounds
        )
        c_new = cb[idx_new]
        err_new = (df * (sc_new.unsqueeze(-1) * c_new - wb) ** 2).sum(-1)
        keep = (sc_new > 0) & torch.isfinite(sc_new) & (err_new < best_err)
        sc = torch.where(keep, sc_new, sc)
        c = torch.where(keep.unsqueeze(-1), c_new, c)
        best_err = torch.where(keep, err_new, best_err)
    return sc.clamp_min(0.0).to(torch.float32)


def _quantize_col_v5(
    col: torch.Tensor,
    safe_sc: torch.Tensor,
    zero_mask: torch.Tensor,
    nbits: int,
    cb: torch.Tensor | None,
    bounds: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(stored_code, q_i8_float)`` for column slice ``col``."""
    if nbits == 8:
        q_i8 = torch.round(col / safe_sc).clamp(-127, 127).to(torch.int64)
        q_i8 = torch.where(zero_mask, torch.zeros_like(q_i8), q_i8)
        return q_i8, q_i8.float()
    assert cb is not None and bounds is not None
    q = torch.bucketize(col / safe_sc, bounds)
    q = torch.where(zero_mask, torch.zeros_like(q), q)
    return q, cb[q]


@torch.no_grad()
def encode_rows_v5(
    w_rot: torch.Tensor,
    d: torch.Tensor,
    nbits: int,
    codebook: str = "gauss_lm_i8",
    ls_steps: int = 2,
    *,
    solver_mode: str = "rtn",
) -> EncodedV5:
    """Nearest-centroid (RTN) ``v5.0`` row encoder for ``{2, 3, 4, 8}`` bits."""
    wb = w_rot.float()
    df = d.to(wb.device, dtype=torch.float32)
    if df.dim() == 1:
        df = df.unsqueeze(0)
    row_scale = fit_row_scale_v5(wb, df, nbits, codebook, ls_steps)
    sc = row_scale.float()
    safe_sc = sc.clamp_min(1e-30).unsqueeze(-1)
    zero_mask = (sc <= 0).unsqueeze(-1)
    if nbits == 8:
        q = torch.round(wb / safe_sc).clamp(-127, 127)
        q = torch.where(zero_mask, torch.zeros_like(q), q).to(torch.int8)
        rec = sc.unsqueeze(-1) * q.float()
        sse = (df * (rec - wb) ** 2).sum(-1)
        return EncodedV5(codes=q, row_scale=row_scale, sse=sse, solver_mode=solver_mode)
    cb = codebook_i8_v5(nbits, codebook, wb.device).float()
    bounds = 0.5 * (cb[:-1] + cb[1:])
    codes = torch.bucketize((wb / safe_sc).contiguous(), bounds)
    codes = torch.where(zero_mask, torch.zeros_like(codes), codes)
    rec = sc.unsqueeze(-1) * cb[codes]
    sse = (df * (rec - wb) ** 2).sum(-1)
    return EncodedV5(
        codes=codes.to(torch.uint8),
        row_scale=row_scale,
        sse=sse,
        solver_mode=solver_mode,
    )


def _gptq_pass_v5(
    wb: torch.Tensor,
    sc: torch.Tensor,
    nbits: int,
    cb: torch.Tensor | None,
    bounds: torch.Tensor | None,
    u_dev: torch.Tensor,
    perm: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if wb.is_cuda and BLOCK_COLUMNS <= 128 and get_gptq_block_v5() is not None:
        cbs = {nbits: cb} if cb is not None else {}
        bounds_map = {nbits: bounds} if bounds is not None else {}
        codes_b, qv_b = _gptq_pass_v5_batched(
            wb.unsqueeze(0),
            sc.unsqueeze(0),
            torch.full((1, wb.shape[0]), nbits, dtype=torch.int64, device=wb.device),
            [nbits],
            cbs,
            bounds_map,
            u_dev.unsqueeze(0),
            perm.unsqueeze(0) if perm is not None else None,
        )
        return codes_b[0].to(torch.int64), qv_b[0]

    k = wb.shape[1]
    safe_sc = sc.clamp_min(1e-30)
    zero_mask = sc <= 0
    wc = wb[:, perm].clone() if perm is not None else wb.clone()
    codes_work = torch.zeros_like(wc, dtype=torch.int64)
    for i1 in range(0, k, BLOCK_COLUMNS):
        i2 = min(i1 + BLOCK_COLUMNS, k)
        w1 = wc[:, i1:i2].clone()
        err1 = torch.zeros_like(w1)
        u1 = u_dev[i1:i2, i1:i2]
        for i in range(i2 - i1):
            j = i1 + i
            col = w1[:, i]
            q, qv = _quantize_col_v5(col, safe_sc, zero_mask, nbits, cb, bounds)
            codes_work[:, j] = q
            wq = sc * qv
            e = (col - wq) / u1[i, i]
            w1[:, i:] -= e[:, None] * u1[i, i:][None, :]
            err1[:, i] = e
        if i2 < k:
            wc[:, i2:] -= err1 @ u_dev[i1:i2, i2:]

    if perm is not None:
        codes = torch.zeros_like(codes_work)
        codes[:, perm] = codes_work
    else:
        codes = codes_work
    q_vals = codes.float() if nbits == 8 else cb[codes]  # type: ignore[index]
    return codes, q_vals


def _row_err(
    rec: torch.Tensor, wb: torch.Tensor, df: torch.Tensor, hs_dev: torch.Tensor | None
) -> torch.Tensor:
    diff = rec - wb
    if hs_dev is not None:
        return ((diff @ hs_dev) * diff).sum(-1)
    return (df * diff * diff).sum(-1)


def _fit_scale_from_qvals(
    wb: torch.Tensor, df: torch.Tensor, q_vals: torch.Tensor, prev_sc: torch.Tensor
) -> torch.Tensor:
    den = (df * q_vals * q_vals).sum(-1)
    sc = torch.where(
        den > 1e-30, (df * wb * q_vals).sum(-1) / den.clamp_min(1e-30), prev_sc.float()
    )
    return sc.clamp_min(0.0).to(torch.float32)


def _apply_stability_guard(
    wb: torch.Tensor,
    df: torch.Tensor,
    hs_dev: torch.Tensor | None,
    cand_codes: torch.Tensor,
    cand_sc: torch.Tensor,
    cand_qvals: torch.Tensor,
    nbits: int,
    codebook: str,
    ls_steps: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Revert any row where GPTQ increased local Hessian reconstruction error vs RTN."""
    rtn = encode_rows_v5(wb, df, nbits, codebook=codebook, ls_steps=ls_steps)
    rtn_qvals = (
        rtn.codes.float()
        if nbits == 8
        else codebook_i8_v5(nbits, codebook, wb.device).float()[
            rtn.codes.to(torch.int64)
        ]
    )
    gptq_rec = cand_sc.unsqueeze(-1) * cand_qvals
    rtn_rec = rtn.row_scale.unsqueeze(-1) * rtn_qvals
    err_gptq = _row_err(gptq_rec, wb, df, hs_dev)
    err_rtn = _row_err(rtn_rec, wb, df, hs_dev)
    revert = (~torch.isfinite(err_gptq)) | (err_gptq > err_rtn * (1.0 + 1e-7))
    n_reverted = int(revert.sum().item())
    if n_reverted == 0:
        return cand_codes, cand_sc, cand_qvals, 0
    r_codes = torch.where(
        revert.unsqueeze(-1), rtn.codes.to(cand_codes.dtype), cand_codes
    )
    r_sc = torch.where(revert, rtn.row_scale, cand_sc)
    r_qv = torch.where(revert.unsqueeze(-1), rtn_qvals, cand_qvals)
    return r_codes, r_sc, r_qv, n_reverted


@torch.no_grad()
def encode_rows_v5_gptq(
    w_rot: torch.Tensor,
    d: torch.Tensor,
    u: torch.Tensor,
    nbits: int,
    codebook: str = "gauss_lm_i8",
    ls_steps: int = 2,
    perm: torch.Tensor | None = None,
    refine_passes: int = 0,
    hs: torch.Tensor | None = None,
    stability_guard: bool = True,
) -> EncodedV5:
    """Lazy-block GPTQ ``v5.0`` encoder with local Hessian stability guard."""
    wb = w_rot.float()
    df = d.to(wb.device, dtype=torch.float32)
    if df.dim() == 1:
        df = df.unsqueeze(0)
    u_dev = u.to(wb.device, dtype=torch.float32)
    hs_dev = hs.to(wb.device, dtype=torch.float32) if hs is not None else None
    cb = None if nbits == 8 else codebook_i8_v5(nbits, codebook, wb.device).float()
    bounds = None if cb is None else 0.5 * (cb[:-1] + cb[1:])

    best_sc = fit_row_scale_v5(wb, df, nbits, codebook, ls_steps)
    best_codes, best_qv = _gptq_pass_v5(wb, best_sc, nbits, cb, bounds, u_dev, perm)
    best_rec = best_sc.unsqueeze(-1) * best_qv
    if refine_passes > 0:
        best_err = _row_err(best_rec, wb, df, hs_dev)
        for _ in range(refine_passes):
            sc_new = _fit_scale_from_qvals(wb, df, best_qv, best_sc)
            codes_new, qv_new = _gptq_pass_v5(
                wb, sc_new, nbits, cb, bounds, u_dev, perm
            )
            rec_new = sc_new.unsqueeze(-1) * qv_new
            err_new = _row_err(rec_new, wb, df, hs_dev)
            keep = (sc_new > 0) & torch.isfinite(sc_new) & (err_new < best_err)
            best_sc = torch.where(keep, sc_new, best_sc)
            best_codes = torch.where(keep.unsqueeze(-1), codes_new, best_codes)
            best_qv = torch.where(keep.unsqueeze(-1), qv_new, best_qv)
            best_rec = torch.where(keep.unsqueeze(-1), rec_new, best_rec)
            best_err = torch.where(keep, err_new, best_err)

        sc_pol = _fit_scale_from_qvals(wb, df, best_qv, best_sc)
        # Keep plain8 codes in [-127, 127]; for plain8 re-scale keeps q_i8 unchanged.
        rec_pol = sc_pol.unsqueeze(-1) * best_qv
        err_pol = _row_err(rec_pol, wb, df, hs_dev)
        keep_p = (sc_pol > 0) & torch.isfinite(sc_pol) & (err_pol < best_err)
        best_sc = torch.where(keep_p, sc_pol, best_sc)
        best_rec = torch.where(keep_p.unsqueeze(-1), rec_pol, best_rec)

    solver_mode = "gptq"
    if stability_guard:
        best_codes, best_sc, best_qv, n_rev = _apply_stability_guard(
            wb,
            df,
            hs_dev,
            best_codes,
            best_sc,
            best_qv,
            nbits,
            codebook,
            ls_steps,
        )
        if n_rev == wb.shape[0]:
            solver_mode = "rtn_stability_guard"
        elif n_rev > 0:
            solver_mode = "gptq_partial_guard"
        best_rec = best_sc.unsqueeze(-1) * best_qv

    sse = (df * (best_rec - wb) ** 2).sum(-1)
    out_dtype = torch.int8 if nbits == 8 else torch.uint8
    return EncodedV5(
        codes=best_codes.to(out_dtype),
        row_scale=best_sc,
        sse=sse,
        solver_mode=solver_mode,
    )


@torch.no_grad()
def encode_rows_v5_gptq_mixed(
    w_rot: torch.Tensor,
    d: torch.Tensor,
    u: torch.Tensor,
    row_nbits: torch.Tensor,
    codebook: str = "gauss_lm_i8",
    ls_steps: int = 2,
    perm: torch.Tensor | None = None,
    refine_passes: int = 0,
    hs: torch.Tensor | None = None,
    stability_guard: bool = True,
) -> EncodedV5:
    """GPTQ ``v5.0`` pass supporting mixed ``{2, 3, 4, 8}`` row widths under shared ``u``."""
    wb = w_rot.float()
    if row_nbits.numel() != wb.shape[0]:
        raise ValueError(
            f"row_nbits has {row_nbits.numel()} entries, expected {wb.shape[0]}"
        )
    widths = sorted({int(x) for x in row_nbits.tolist()})
    if len(widths) == 1:
        return encode_rows_v5_gptq(
            wb,
            d,
            u,
            widths[0],
            codebook=codebook,
            ls_steps=ls_steps,
            perm=perm,
            refine_passes=refine_passes,
            hs=hs,
            stability_guard=stability_guard,
        )

    df = d.to(wb.device, dtype=torch.float32)
    if df.dim() == 1:
        df = df.unsqueeze(0)
    u_dev = u.to(wb.device, dtype=torch.float32)
    hs_dev = hs.to(wb.device, dtype=torch.float32) if hs is not None else None
    nb_dev = row_nbits.to(wb.device, dtype=torch.int64)

    groups: list[
        tuple[int, torch.Tensor, torch.Tensor | None, torch.Tensor | None]
    ] = []
    best_sc = torch.empty(wb.shape[0], dtype=torch.float32, device=wb.device)
    for nb in widths:
        idx = (nb_dev == nb).nonzero().flatten()
        cb = None if nb == 8 else codebook_i8_v5(nb, codebook, wb.device).float()
        bounds = None if cb is None else 0.5 * (cb[:-1] + cb[1:])
        groups.append((nb, idx, cb, bounds))
        best_sc[idx] = fit_row_scale_v5(wb[idx], df, nb, codebook, ls_steps)

    def run_pass(sc_in: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if wb.is_cuda and BLOCK_COLUMNS <= 128 and get_gptq_block_v5() is not None:
            cbs = {nb: cb for nb, _, cb, _ in groups if cb is not None}
            bounds_map = {
                nb: bounds for nb, _, _, bounds in groups if bounds is not None
            }
            codes_b, qv_b = _gptq_pass_v5_batched(
                wb.unsqueeze(0),
                sc_in.unsqueeze(0),
                nb_dev.unsqueeze(0),
                widths,
                cbs,
                bounds_map,
                u_dev.unsqueeze(0),
                perm.unsqueeze(0) if perm is not None else None,
            )
            return codes_b[0].to(torch.int64), qv_b[0]

        k = wb.shape[1]
        safe_sc = sc_in.clamp_min(1e-30)
        zero_mask = sc_in <= 0
        wc = wb[:, perm].clone() if perm is not None else wb.clone()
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
                for nb, idx, cb, bounds in groups:
                    qm, qv = _quantize_col_v5(
                        col[idx], safe_sc[idx], zero_mask[idx], nb, cb, bounds
                    )
                    q_col[idx] = qm
                    wq_col[idx] = sc_in[idx] * qv
                codes_work[:, j] = q_col
                e = (col - wq_col) / u1[i, i]
                w1[:, i:] -= e[:, None] * u1[i, i:][None, :]
                err1[:, i] = e
            if i2 < k:
                wc[:, i2:] -= err1 @ u_dev[i1:i2, i2:]
        codes = torch.zeros_like(codes_work) if perm is not None else codes_work
        if perm is not None:
            codes[:, perm] = codes_work
        qv_full = torch.empty_like(wb)
        for nb, idx, cb, _ in groups:
            qv_full[idx] = codes[idx].float() if nb == 8 else cb[codes[idx]]  # type: ignore[index]
        return codes, qv_full

    best_codes, best_qv = run_pass(best_sc)
    best_rec = best_sc.unsqueeze(-1) * best_qv
    if refine_passes > 0:
        best_err = _row_err(best_rec, wb, df, hs_dev)
        for _ in range(refine_passes):
            sc_new = _fit_scale_from_qvals(wb, df, best_qv, best_sc)
            codes_new, qv_new = run_pass(sc_new)
            rec_new = sc_new.unsqueeze(-1) * qv_new
            err_new = _row_err(rec_new, wb, df, hs_dev)
            keep = (sc_new > 0) & torch.isfinite(sc_new) & (err_new < best_err)
            best_sc = torch.where(keep, sc_new, best_sc)
            best_codes = torch.where(keep.unsqueeze(-1), codes_new, best_codes)
            best_qv = torch.where(keep.unsqueeze(-1), qv_new, best_qv)
            best_rec = torch.where(keep.unsqueeze(-1), rec_new, best_rec)
            best_err = torch.where(keep, err_new, best_err)

        sc_pol = _fit_scale_from_qvals(wb, df, best_qv, best_sc)
        rec_pol = sc_pol.unsqueeze(-1) * best_qv
        err_pol = _row_err(rec_pol, wb, df, hs_dev)
        keep_p = (sc_pol > 0) & torch.isfinite(sc_pol) & (err_pol < best_err)
        best_sc = torch.where(keep_p, sc_pol, best_sc)
        best_rec = torch.where(keep_p.unsqueeze(-1), rec_pol, best_rec)

    solver_mode = "gptq"
    if stability_guard:
        total_rev = 0
        for nb, idx, _cb, _bounds in groups:
            c_g, s_g, q_g, n_rev = _apply_stability_guard(
                wb[idx],
                df,
                hs_dev,
                best_codes[idx],
                best_sc[idx],
                best_qv[idx],
                nb,
                codebook,
                ls_steps,
            )
            if n_rev > 0:
                best_codes[idx] = c_g
                best_sc[idx] = s_g
                best_qv[idx] = q_g
                total_rev += n_rev
        if total_rev == wb.shape[0]:
            solver_mode = "rtn_stability_guard"
        elif total_rev > 0:
            solver_mode = "gptq_partial_guard"
        best_rec = best_sc.unsqueeze(-1) * best_qv

    sse = (df * (best_rec - wb) ** 2).sum(-1)
    # Callers split by row_nbits (where 8-bit rows convert to int8 in assemble_v5).
    return EncodedV5(
        codes=best_codes.to(torch.int16),
        row_scale=best_sc,
        sse=sse,
        solver_mode=solver_mode,
    )


def _quantize_mixed_batched_step(
    v: torch.Tensor,
    zero_mask: torch.Tensor,
    widths: list[int],
    idx_by_nb: dict[int, torch.Tensor],
    cbs: dict[int, torch.Tensor],
    bounds_map: dict[int, torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize one ``[B, R]`` column across all active bit widths ``{2, 3, 4, 8}``."""
    bsz, r = v.shape
    if len(widths) == 1:
        nb = widths[0]
        if nb == 8:
            q = torch.round(v).clamp(-127, 127).to(torch.int64)
            q = torch.where(zero_mask, torch.zeros_like(q), q)
            return q, q.float()
        q = torch.bucketize(v.contiguous(), bounds_map[nb])
        q = torch.where(zero_mask, torch.zeros_like(q), q)
        return q, cbs[nb][q]

    v_flat = v.reshape(-1)
    q_flat = torch.zeros_like(v_flat, dtype=torch.int64)
    c_flat = torch.zeros_like(v_flat, dtype=torch.float32)
    for nb in widths:
        idx = idx_by_nb[nb]
        vf = v_flat[idx]
        if nb == 8:
            qi = torch.round(vf).clamp(-127, 127).to(torch.int64)
            ci = qi.float()
        else:
            qi = torch.bucketize(vf.contiguous(), bounds_map[nb])
            ci = cbs[nb][qi]
        q_flat[idx] = qi
        c_flat[idx] = ci
    q = q_flat.reshape(bsz, r)
    c = c_flat.reshape(bsz, r)
    q = torch.where(zero_mask, torch.zeros_like(q), q)
    # Zero scale yields wq = sc * c == 0 regardless of c; keep c_flat clean when masked.
    if 8 in widths:
        c = torch.where(zero_mask, torch.zeros_like(c), c)
    return q, c


def _gptq_pass_v5_batched(
    wb: torch.Tensor,
    sc: torch.Tensor,
    nb_dev: torch.Tensor,
    widths: list[int],
    cbs: dict[int, torch.Tensor],
    bounds_map: dict[int, torch.Tensor],
    u_dev: torch.Tensor,
    perm: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Batched ``[B, R, K]`` lazy-block GPTQ pass using native HIP kernel when on GPU."""
    bsz, r, k = wb.shape
    safe_sc = sc.clamp_min(1e-30)
    zero_mask = sc <= 0
    if perm is not None:
        p_idx = perm.unsqueeze(1).expand(bsz, r, k)
        wc = wb.gather(2, p_idx)
    else:
        p_idx = None
        wc = wb.clone()

    codes_work = torch.empty((bsz, r, k), dtype=torch.int16, device=wb.device)
    hip_fn = (
        get_gptq_block_v5()
        if wb.is_cuda and BLOCK_COLUMNS <= 128 and bsz > 0 and r > 0 and k > 0
        else None
    )
    if hip_fn is not None:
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
        nb_flat = nb_dev.reshape(-1)
        idx_by_nb = (
            {nb: (nb_flat == nb).nonzero().flatten() for nb in widths}
            if len(widths) > 1
            else {}
        )
        for i1 in range(0, k, BLOCK_COLUMNS):
            i2 = min(i1 + BLOCK_COLUMNS, k)
            w1 = wc[:, :, i1:i2].clone()
            err1 = torch.empty_like(w1)
            u1 = u_dev[:, i1:i2, i1:i2]
            for i in range(i2 - i1):
                col = w1[:, :, i]
                v = col / safe_sc
                q, c = _quantize_mixed_batched_step(
                    v, zero_mask, widths, idx_by_nb, cbs, bounds_map
                )
                wq = sc * c
                codes_work[:, :, i1 + i] = q.to(torch.int16)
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

    if len(widths) == 1:
        nb = widths[0]
        qv = codes.float() if nb == 8 else cbs[nb][codes.to(torch.int64)]
    else:
        qv_flat = torch.empty((bsz * r, k), dtype=torch.float32, device=wb.device)
        codes_flat = codes.reshape(bsz * r, k)
        nb_flat = nb_dev.reshape(-1)
        for nb in widths:
            mask = nb_flat == nb
            c_sub = codes_flat[mask]
            qv_flat[mask] = c_sub.float() if nb == 8 else cbs[nb][c_sub.to(torch.int64)]
        qv = qv_flat.reshape(bsz, r, k)
    return codes, qv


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


def _fit_scale_from_qvals_batched(
    wb: torch.Tensor, d_exp: torch.Tensor, q_vals: torch.Tensor, prev_sc: torch.Tensor
) -> torch.Tensor:
    den = (d_exp * q_vals * q_vals).sum(-1)
    sc = torch.where(
        den > 1e-30,
        (d_exp * wb * q_vals).sum(-1) / den.clamp_min(1e-30),
        prev_sc.float(),
    )
    return sc.clamp_min(0.0).to(torch.float32)


def _apply_stability_guard_batched(
    wb: torch.Tensor,
    d_exp: torch.Tensor,
    hs_dev: torch.Tensor | None,
    cand_codes: torch.Tensor,
    cand_sc: torch.Tensor,
    cand_qvals: torch.Tensor,
    nb_dev: torch.Tensor,
    widths: list[int],
    cbs: dict[int, torch.Tensor],
    codebook: str,
    ls_steps: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Revert any `[b, r]` row where GPTQ increased local Hessian error vs RTN."""
    bsz, r, k = wb.shape
    wb_flat = wb.reshape(bsz * r, k)
    d_flat = d_exp.expand(bsz, r, k).reshape(bsz * r, k)
    nb_flat = nb_dev.reshape(-1)
    rtn_codes_f = torch.empty((bsz * r, k), dtype=torch.int16, device=wb.device)
    rtn_sc_f = torch.empty(bsz * r, dtype=torch.float32, device=wb.device)
    rtn_qv_f = torch.empty((bsz * r, k), dtype=torch.float32, device=wb.device)
    for nb in widths:
        mask = nb_flat == nb
        rtn = encode_rows_v5(
            wb_flat[mask], d_flat[mask], nb, codebook=codebook, ls_steps=ls_steps
        )
        rtn_codes_f[mask] = rtn.codes.to(torch.int16)
        rtn_sc_f[mask] = rtn.row_scale
        rtn_qv_f[mask] = (
            rtn.codes.float() if nb == 8 else cbs[nb][rtn.codes.to(torch.int64)]
        )
    rtn_codes = rtn_codes_f.reshape(bsz, r, k)
    rtn_sc = rtn_sc_f.reshape(bsz, r)
    rtn_qv = rtn_qv_f.reshape(bsz, r, k)

    err_gptq = _row_err_batched(cand_sc.unsqueeze(-1) * cand_qvals, wb, d_exp, hs_dev)
    err_rtn = _row_err_batched(rtn_sc.unsqueeze(-1) * rtn_qv, wb, d_exp, hs_dev)
    revert = (~torch.isfinite(err_gptq)) | (err_gptq > err_rtn * (1.0 + 1e-7))
    n_reverted = int(revert.sum().item())
    if n_reverted == 0:
        return cand_codes, cand_sc, cand_qvals, 0
    return (
        torch.where(revert.unsqueeze(-1), rtn_codes, cand_codes),
        torch.where(revert, rtn_sc, cand_sc),
        torch.where(revert.unsqueeze(-1), rtn_qv, cand_qvals),
        n_reverted,
    )


@torch.no_grad()
def encode_rows_v5_gptq_batched(
    w_rot: torch.Tensor,
    d: torch.Tensor,
    u: torch.Tensor,
    row_nbits: torch.Tensor,
    codebook: str = "gauss_lm_i8",
    ls_steps: int = 2,
    perm: torch.Tensor | None = None,
    refine_passes: int = 0,
    hs: torch.Tensor | None = None,
    stability_guard: bool = True,
) -> EncodedV5:
    """Batched ``[B, R, K]`` mixed-width GPTQ encoder for MoE experts in ``v5.0``."""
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
    if u_dev.dim() == 2:
        u_dev = u_dev.unsqueeze(0).expand(bsz, k, k)
    hs_dev = hs.to(wb.device, dtype=torch.float32) if hs is not None else None
    if hs_dev is not None and hs_dev.dim() == 2:
        hs_dev = hs_dev.unsqueeze(0).expand(bsz, k, k)
    perm_dev = perm.to(wb.device, dtype=torch.int64) if perm is not None else None
    if perm_dev is not None and perm_dev.dim() == 1:
        perm_dev = perm_dev.unsqueeze(0).expand(bsz, k)
    nb_dev = row_nbits.to(wb.device, dtype=torch.int64)

    widths = sorted({int(x) for x in nb_dev.reshape(-1).tolist()})
    cbs = {
        nb: codebook_i8_v5(nb, codebook, wb.device).float()
        for nb in widths
        if nb in (2, 3, 4)
    }
    bounds_map = {nb: 0.5 * (cb[:-1] + cb[1:]) for nb, cb in cbs.items()}

    wb_flat = wb.reshape(bsz * r, k)
    d_flat = d_exp.expand(bsz, r, k).reshape(bsz * r, k)
    nb_flat = nb_dev.reshape(-1)
    best_sc_flat = torch.empty(bsz * r, dtype=torch.float32, device=wb.device)
    for nb in widths:
        mask = nb_flat == nb
        best_sc_flat[mask] = fit_row_scale_v5(
            wb_flat[mask], d_flat[mask], nb, codebook, ls_steps
        )
    best_sc = best_sc_flat.reshape(bsz, r)

    best_codes, best_qv = _gptq_pass_v5_batched(
        wb, best_sc, nb_dev, widths, cbs, bounds_map, u_dev, perm_dev
    )
    if refine_passes > 0:
        best_rec = best_sc.unsqueeze(-1) * best_qv
        best_err = _row_err_batched(best_rec, wb, d_exp, hs_dev)
        del best_rec
        for _ in range(refine_passes):
            sc_new = _fit_scale_from_qvals_batched(wb, d_exp, best_qv, best_sc)
            codes_new, qv_new = _gptq_pass_v5_batched(
                wb, sc_new, nb_dev, widths, cbs, bounds_map, u_dev, perm_dev
            )
            rec_new = sc_new.unsqueeze(-1) * qv_new
            err_new = _row_err_batched(rec_new, wb, d_exp, hs_dev)
            del rec_new
            keep = (sc_new > 0) & torch.isfinite(sc_new) & (err_new < best_err)
            best_sc = torch.where(keep, sc_new, best_sc)
            best_codes = torch.where(keep.unsqueeze(-1), codes_new, best_codes)
            best_qv = torch.where(keep.unsqueeze(-1), qv_new, best_qv)
            best_err = torch.where(keep, err_new, best_err)

        sc_pol = _fit_scale_from_qvals_batched(wb, d_exp, best_qv, best_sc)
        rec_pol = sc_pol.unsqueeze(-1) * best_qv
        err_pol = _row_err_batched(rec_pol, wb, d_exp, hs_dev)
        del rec_pol
        keep_p = (sc_pol > 0) & torch.isfinite(sc_pol) & (err_pol < best_err)
        best_sc = torch.where(keep_p, sc_pol, best_sc)

    solver_mode = "gptq"
    if stability_guard:
        best_codes, best_sc, best_qv, n_rev = _apply_stability_guard_batched(
            wb,
            d_exp,
            hs_dev,
            best_codes,
            best_sc,
            best_qv,
            nb_dev,
            widths,
            cbs,
            codebook,
            ls_steps,
        )
        if n_rev == bsz * r:
            solver_mode = "rtn_stability_guard"
        elif n_rev > 0:
            solver_mode = "gptq_partial_guard"

    final_rec = best_sc.unsqueeze(-1) * best_qv
    sse = (d_exp * (final_rec - wb) ** 2).sum(-1)
    return EncodedV5(
        codes=best_codes, row_scale=best_sc, sse=sse, solver_mode=solver_mode
    )


@torch.no_grad()
def fit_post_gptq_col_scale_v5(
    w: torch.Tensor,
    codes: torch.Tensor,
    row_scale: torch.Tensor,
    row_nbits: torch.Tensor,
    sigma: torch.Tensor,
    *,
    codebook: str = "gauss_lm_i8",
    col_scale: torch.Tensor | None = None,
    rot_in: int = 128,
    rot_out: int = 1,
    col_seed: int = SEED_COL,
    row_seed: int = SEED_ROW,
    col_off: int = 0,
    row_off: int = 0,
    min_scale: float = 0.05,
    max_scale: float = 20.0,
    min_rel_improve: float = 1e-6,
) -> torch.Tensor | None:
    """Closed-form Hessian-optimal post-GPTQ ``col_scale`` polish for ``v5.0`` (``!w13``)."""
    if codebook not in CODEBOOKS_V5:
        raise ValueError(f"codebook must be in {CODEBOOKS_V5}, got {codebook!r}")
    r, k = w.shape
    if codes.shape != (r, k) or row_scale.numel() != r or row_nbits.numel() != r:
        return col_scale
    if k == 0 or r == 0:
        return col_scale

    dev = codes.device
    nb_dev = row_nbits.to(dev, dtype=torch.int64)
    sc_dev = row_scale.to(dev, dtype=torch.float32)
    w_rot_q = torch.zeros((r, k), dtype=torch.float32, device=dev)
    for nb in sorted({int(x) for x in nb_dev.detach().cpu().unique().tolist()}):
        rows = (nb_dev == nb).nonzero().flatten()
        if rows.numel() == 0:
            continue
        if nb == 8:
            q_vals = codes[rows].to(torch.int8).float()
        else:
            cb = codebook_i8_v5(nb, codebook, dev).float()
            q_vals = cb[codes[rows].to(torch.int64)]
        w_rot_q[rows] = sc_dev[rows].unsqueeze(-1) * q_vals

    if rot_out > 1:
        w_rot_q = unrot_rows_1d(
            w_rot_q, row_seed=row_seed, row_off=row_off, tile=rot_out
        )
    u = unrot_1d(w_rot_q, col_seed=col_seed, col_off=col_off, tile=rot_in).to(
        torch.float64
    )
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

    # CPU FP64 linear solve guarantees 1-GPU == N-GPU bit-exact determinism.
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


# ---------------------------------------------------------------------------
# Block-row (R_GROUP = 64) sensitivity & global Lagrangian allocation
# ---------------------------------------------------------------------------


@dataclass
class TensorTableV5:
    name: str
    shape: tuple[int, int]
    sse: torch.Tensor  # float32 [C, R]
    candidates: list[int]
    energy: float
    n_tokens: int
    rot_in: int = 128
    rot_out: int = 1
    pinned_nbits: int | None = None  # e.g. 8 for plain8-pinned tensors
    col_scale: torch.Tensor | None = None


@dataclass
class AllocationV5:
    picks: dict[str, torch.Tensor]  # name -> block_nbits uint8[G_R]
    bpw: float
    lam: float
    feasible: bool
    frac_by_bits: dict[int, float]


def _overhead_v5(tables: list[TensorTableV5]) -> int:
    total = 0
    for t in tables:
        g_r = math.ceil(t.shape[0] / ROW_GROUP_V5)
        # block_off int32[G_R+1] + block_nbits uint8[G_R]
        total += (g_r + 1) * 32 + g_r * 8
        if t.col_scale is not None:
            total += 16 * t.shape[1]
    return total


def allocate_blocks_v5(
    tables: list[TensorTableV5],
    target_bpw: float,
    sensitivity: dict[str, float] | None = None,
    iters: int = 80,
) -> AllocationV5:
    """Global Lagrangian bisection allocating uniform ``nbits`` per ``64``-row block."""
    sens = sensitivity or {}
    pinned_picks: dict[str, torch.Tensor] = {}
    free_data = []
    pinned_bits = 0.0

    for t in tables:
        r, k = t.shape
        g_r = math.ceil(r / ROW_GROUP_V5)
        block_rows = torch.tensor(
            [min(ROW_GROUP_V5, r - g * ROW_GROUP_V5) for g in range(g_r)],
            dtype=torch.float64,
        )
        eff_pin = (
            int(t.pinned_nbits)
            if t.pinned_nbits is not None
            else (int(t.candidates[0]) if len(t.candidates) == 1 else None)
        )
        if eff_pin is not None:
            if eff_pin not in SUPPORTED_NBITS_V5:
                raise ValueError(f"{t.name}: unsupported pinned_nbits={eff_pin}")
            pinned_picks[t.name] = torch.full((g_r,), eff_pin, dtype=torch.uint8)
            pinned_bits += float((block_rows * row_bits_v5(eff_pin, k)).sum().item())
            continue

        s = sens.get(t.name, 1.0)
        # Aggregate per-row SSE into G_R contiguous 64-row blocks.
        c = len(t.candidates)
        if r % ROW_GROUP_V5 == 0:
            blk_sse = t.sse.double().reshape(c, g_r, ROW_GROUP_V5).sum(dim=-1)
        else:
            blk_sse = torch.zeros((c, g_r), dtype=torch.float64)
            for g in range(g_r):
                r0 = g * ROW_GROUP_V5
                r1 = min(r, r0 + ROW_GROUP_V5)
                blk_sse[:, g] = t.sse[:, r0:r1].double().sum(dim=-1)
        cost = (s / max(t.energy, 1e-30)) * blk_sse
        bits_per_row = torch.tensor(
            [row_bits_v5(nb, k) for nb in t.candidates], dtype=torch.float64
        )
        bits = bits_per_row.unsqueeze(1) * block_rows.unsqueeze(0)  # [C, G_R]
        free_data.append((t, cost, bits))

    total_w = sum(t.shape[0] * t.shape[1] for t in tables)
    overhead = _overhead_v5(tables)
    # Match v4 convention: allocate free tables cleanly against remaining budget.
    budget = target_bpw * total_w - overhead - pinned_bits

    def finish(
        free_picks: dict[str, torch.Tensor], bits_total: float, lam: float, ok: bool
    ) -> AllocationV5:
        all_picks: dict[str, torch.Tensor] = dict(pinned_picks)
        all_picks.update(free_picks)
        counts: dict[int, int] = {}
        total_rows = 0
        for t in tables:
            r = t.shape[0]
            g_r = math.ceil(r / ROW_GROUP_V5)
            bn = all_picks[t.name]
            for g in range(g_r):
                nb = int(bn[g])
                br = min(ROW_GROUP_V5, r - g * ROW_GROUP_V5)
                counts[nb] = counts.get(nb, 0) + br
                total_rows += br
        return AllocationV5(
            picks=all_picks,
            bpw=(bits_total + pinned_bits + overhead) / max(total_w, 1),
            lam=lam,
            feasible=ok,
            frac_by_bits={nb: n / max(total_rows, 1) for nb, n in counts.items()},
        )

    if not free_data:
        return finish({}, 0.0, 0.0, pinned_bits + overhead <= target_bpw * total_w)

    def solve(lam: float) -> tuple[dict[str, torch.Tensor], float]:
        picks: dict[str, torch.Tensor] = {}
        bits_total = 0.0
        for t, cost, bits in free_data:
            obj = cost + lam * bits
            idx = obj.argmin(dim=0)
            cands = torch.tensor(t.candidates, dtype=torch.uint8)
            picks[t.name] = cands[idx.cpu()]
            bits_total += float(bits.gather(0, idx.unsqueeze(0)).sum().item())
        return picks, bits_total

    lam_hi = 1.0
    for _, cost, bits in free_data:
        span_b = (bits.max(dim=0).values - bits.min(dim=0).values).clamp_min(1e-9)
        span_c = cost.max(dim=0).values - cost.min(dim=0).values
        lam_hi = max(lam_hi, 2.0 * float((span_c / span_b).max()))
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


def _expand_block_nbits(block_nbits: torch.Tensor, r: int) -> torch.Tensor:
    g_r = math.ceil(r / ROW_GROUP_V5)
    bn = block_nbits.to(torch.int64).reshape(-1).cpu()
    if bn.numel() != g_r:
        raise ValueError(f"block_nbits length {bn.numel()} != expected {g_r}")
    counts = torch.tensor(
        [min(ROW_GROUP_V5, r - g * ROW_GROUP_V5) for g in range(g_r)],
        dtype=torch.int64,
    )
    return torch.repeat_interleave(bn, counts).to(torch.uint8)


@torch.no_grad()
def quantize_linear_v5(
    w: torch.Tensor,
    block_nbits: torch.Tensor,
    *,
    name: str = "linear.weight",
    codebook: str = "gauss_lm_i8",
    rot_in: int = 128,
    rot_out: int = 1,
    col_scale: torch.Tensor | None = None,
    sigma: torch.Tensor | None = None,
    damp: float | None = None,
    act_order: bool = True,
    col_seed: int = SEED_COL,
    row_seed: int = SEED_ROW,
    col_off: int = 0,
    row_off: int = 0,
    ls_steps: int = 2,
    refine_passes: int = 0,
    post_gptq_col_scale: bool = True,
    stability_guard: bool = True,
    n_tokens: int | None = None,
    min_expert_tokens: int = 0,
) -> HI2V5Tensor:
    """Quantize a 2-D linear weight ``w[R, K]`` into an :class:`HI2V5Tensor`."""
    r, k = w.shape
    if rot_in not in SUPPORTED_ROT_IN_V5:
        raise ValueError(f"rot_in must be in {SUPPORTED_ROT_IN_V5}, got {rot_in}")
    if k <= 0 or k % rot_in:
        raise ValueError(
            f"{name}: K={k} must be a positive multiple of rot_in={rot_in}"
        )
    validate_rot_out_v5(name, r, rot_out)
    if is_moe_w13_name(name) and col_scale is not None:
        raise ValueError(f"{name}: MoE w13 must keep col_scale=None (R_out=T guard)")

    row_nbits = _expand_block_nbits(block_nbits, r)
    wf = w.float()
    cs16 = col_scale.to(dtype=torch.float16) if col_scale is not None else None
    if cs16 is not None:
        wf = wf * cs16.to(wf.device, dtype=torch.float32)

    w_rot = rot_1d(wf, col_seed=col_seed, col_off=col_off, tile=rot_in)
    if rot_out > 1:
        w_rot = rot_rows_1d(w_rot, row_seed=row_seed, row_off=row_off, tile=rot_out)

    # Cold-expert guard: fall back to RTN when expert token count < max(64, K).
    is_cold_expert = (
        n_tokens is not None
        and (
            _MLP_IN_RE.search(name) or _MLP_DOWN_RE.search(name) or ".experts." in name
        )
        and int(n_tokens) < cold_expert_threshold_v5(k, min_expert_tokens)
    )

    eff_damp = damping_for_name_v5(name) if damp is None else float(damp)
    hs_orig: torch.Tensor | None = None
    if sigma is not None and not is_cold_expert:
        hs_orig = transform_sigma_v5(
            sigma.to(wf.device),
            cs16,
            col_seed=col_seed,
            col_off=col_off,
            rot_in=rot_in,
        )
        d = hs_orig.diagonal().clone()
        perm = torch.argsort(d, descending=True) if act_order else None
        hs_perm = hs_orig[perm][:, perm] if perm is not None else hs_orig
        u = inverse_factor(hs_perm, eff_damp)
        hs_ref = hs_orig
        if hs_perm is not hs_orig:
            del hs_perm
    else:
        if sigma is not None:
            hs_orig = transform_sigma_v5(
                sigma.to(wf.device),
                cs16,
                col_seed=col_seed,
                col_off=col_off,
                rot_in=rot_in,
            )
            d = hs_orig.diagonal().clone()
        else:
            d = torch.ones(k, dtype=torch.float32, device=wf.device)
        u = None
        perm = None
        hs_ref = None

    nb_cpu = row_nbits.to(torch.int64).cpu()
    widths = sorted(set(nb_cpu.tolist()))
    raw_codes = torch.empty((r, k), dtype=torch.int16, device=w_rot.device)
    raw_sc = torch.empty((r,), dtype=torch.float32, device=w_rot.device)

    if u is not None and len(widths) > 1:
        enc_all = encode_rows_v5_gptq_mixed(
            w_rot,
            d,
            u,
            nb_cpu,
            codebook=codebook,
            ls_steps=ls_steps,
            perm=perm,
            refine_passes=refine_passes,
            hs=hs_ref,
            stability_guard=stability_guard,
        )
        raw_codes.copy_(enc_all.codes)
        raw_sc.copy_(enc_all.row_scale)
    else:
        for nb in widths:
            rows = (nb_cpu == nb).nonzero().flatten()
            rows_d = rows.to(w_rot.device)
            wr = w_rot[rows_d]
            if u is not None:
                enc = encode_rows_v5_gptq(
                    wr,
                    d,
                    u,
                    nb,
                    codebook=codebook,
                    ls_steps=ls_steps,
                    perm=perm,
                    refine_passes=refine_passes,
                    hs=hs_ref,
                    stability_guard=stability_guard,
                )
            else:
                enc = encode_rows_v5(
                    wr,
                    d,
                    nb,
                    codebook=codebook,
                    ls_steps=ls_steps,
                    solver_mode="rtn_cold_expert" if is_cold_expert else "rtn",
                )
            raw_codes[rows_d] = enc.codes.to(torch.int16)
            raw_sc[rows_d] = enc.row_scale

    cs_out = cs16
    if post_gptq_col_scale and sigma is not None and not is_moe_w13_name(name):
        cs_out = fit_post_gptq_col_scale_v5(
            w,
            raw_codes,
            raw_sc,
            row_nbits,
            sigma,
            codebook=codebook,
            col_scale=cs16,
            rot_in=rot_in,
            rot_out=rot_out,
            col_seed=col_seed,
            row_seed=row_seed,
            col_off=col_off,
            row_off=row_off,
        )

    pieces = []
    for nb in widths:
        rows = (nb_cpu == nb).nonzero().flatten()
        rows_d = rows.to(w_rot.device)
        c_slice = raw_codes[rows_d]
        c_typed = c_slice.to(torch.int8) if nb == 8 else c_slice.to(torch.uint8)
        pieces.append((rows, c_typed, raw_sc[rows_d]))

    return assemble_v5(
        pieces,
        block_nbits=block_nbits,
        r=r,
        k=k,
        codebook=codebook,
        rot_in=rot_in,
        rot_out=rot_out,
        col_scale=cs_out,
        col_seed=col_seed,
        row_seed=row_seed,
        col_off=col_off,
        row_off=row_off,
    )
