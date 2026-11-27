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
from dataclasses import dataclass

import torch

from .format_v4 import (
    CODEBOOKS,
    SUPPORTED_NBITS,
    TILE,
    HI2V4Tensor,
    assemble_v4,
    codebook_fp16,
    metadata_bits_v4,
    row_bits_v4,
)
from .hessian import BLOCK_COLUMNS, inverse_factor
from .transform import SEED_COL, rot_1d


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
        inv = (1.0 / col_scale.to(s.device, dtype=work))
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


@torch.no_grad()
def encode_rows_v4_gptq(
    w_rot: torch.Tensor,
    d: torch.Tensor,
    u: torch.Tensor,
    nbits: int,
    codebook: str = "gauss_lm",
    ls_steps: int = 2,
    perm: torch.Tensor | None = None,
) -> EncodedV4:
    """Lazy-block GPTQ rounding in the ``1D FWHT-128`` domain with fixed ``fp16`` ``row_scale``."""
    wb = w_rot.float()
    k = wb.shape[1]
    df = d.to(wb.device, dtype=torch.float32)
    row_scale = fit_row_scale_v4(wb, df, nbits, codebook, ls_steps)
    sc = row_scale.float()
    safe_sc = sc.clamp_min(1e-30)
    zero_mask = sc == 0
    cb = codebook_fp16(nbits, codebook, wb.device).float()
    bounds = 0.5 * (cb[:-1] + cb[1:])

    wc = wb.clone()
    if perm is not None:
        wc = wc[:, perm]
    u_dev = u.to(wb.device, dtype=torch.float32)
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
    else:
        codes = codes_work
    rec = (sc.unsqueeze(-1) * cb[codes]).to(torch.float16).float()
    sse = (df * (rec - wb) ** 2).sum(-1)
    return EncodedV4(codes=codes.to(torch.uint8), row_scale=row_scale, sse=sse)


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
        bits = torch.tensor([row_bits_v4(nb, k) for nb in t.candidates], dtype=torch.float64)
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

    def finish(picks: dict[str, torch.Tensor], bits_total: float, lam: float, ok: bool) -> AllocationV4:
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
        lam_hi = max(lam_hi, 2.0 * float(((cost.max(0).values - cost.min(0).values) / span_b).max()))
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
        hs = transform_sigma_v4(sigma.to(wf.device), cs16, col_seed=col_seed, col_off=col_off)
        d = hs.diagonal().clone()
        perm = torch.argsort(d, descending=True) if act_order else None
        if perm is not None:
            hs = hs[perm][:, perm]
        u = inverse_factor(hs, damp)
    else:
        d = torch.ones(k, dtype=torch.float32, device=wf.device)
        u = None
        perm = None

    nb = row_nbits.to(torch.int64).cpu()
    pieces = []
    for nbits in sorted(set(nb.tolist())):
        rows = (nb == nbits).nonzero().flatten()
        wr = w_rot[rows.to(w_rot.device)]
        if u is not None:
            enc = encode_rows_v4_gptq(wr, d, u, nbits, codebook, ls_steps, perm=perm)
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
