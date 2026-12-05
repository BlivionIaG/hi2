# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the hi2 project
"""TFQ-style 2D FWHT-128 tiles for HI2 (design borrowed from ashhart/TFQ, Apache-2.0).

TFQ3 rotates every ``128 x 128`` weight tile with an orthonormal randomized 2D
Hadamard transform, ``W~ = H D_L W D_R H``, then stores **one** fp16 scale per
tile. The Gaussianisation is what makes the coarse scale legal. Because ``H`` and
the sign matrices do not commute, the transform is orthogonal rather than
idempotent: decode applies ``rot_activation`` (``H D_R``) before the GEMM and
``unrot_output`` (``D_L H``) after it.

This module reproduces TFQ's transform bit-for-bit where it can (same Knuth
multiply-hash signs, same seeds, same normalisation) because that lets an HI2
checkpoint and a TFQ checkpoint be compared on identical rotated weights, and
because the device side is already written: TFQ's ``pw_fwht128_simd4`` runs on a
32-lane wave with 4 values per lane and seven ``__shfl_xor`` stages, zero shared
memory -- which is exactly a gfx1030 wavefront (wave32). V620 has no matrix
cores, but the transform needs none: it is register shuffles plus adds.

The transform is a conversion-time choice for HI2. At inference the cost is one
pass over the activation vector per 128-column boundary (or a fused rotate inside
the GEMM kernel's input staging, as TFQ does); it is never applied to the
weights, which are stored rotated.
"""

from __future__ import annotations

import functools
import math

import torch

TILE = 128
SEED_COL = 0x12345678
SEED_ROW = 0x9E3779B9
_HASH_MUL = 2654435761  # Knuth's 32-bit multiplicative constant, as in TFQ


def _sgn(seed: int, idx: int) -> int:
    """TFQ's ``pw_sgn``: deterministic +-1 from ``(seed ^ idx) * 2^32/phi``."""
    h = ((seed ^ idx) & 0xFFFFFFFF) * _HASH_MUL & 0xFFFFFFFF
    return -1 if (h >> 31) & 1 else 1


def rademacher(size: int, seed: int, offset: int = 0) -> torch.Tensor:
    """Sign vector for global indices ``offset .. offset+size-1``."""
    return torch.tensor(
        [_sgn(seed, offset + j) for j in range(size)], dtype=torch.float64
    )


def hadamard(
    size: int = TILE, dtype: torch.dtype = torch.float64, device="cpu"
) -> torch.Tensor:
    """Normalised Walsh-Hadamard matrix ``H_size`` (symmetric, ``H @ H = I``)."""
    if size < 2 or size & (size - 1):
        raise ValueError(f"size must be a power of two, got {size}")
    h = torch.ones(1, 1, dtype=torch.float64)
    while h.shape[0] < size:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    return (h / math.sqrt(size)).to(dtype=dtype, device=device)


def fwht(x: torch.Tensor, axis: int = -1) -> torch.Tensor:
    """Unnormalised FWHT along ``axis`` (length a power of two): log2(n) butterflies."""
    axis = axis % x.dim()
    n = x.shape[axis]
    if n & (n - 1):
        raise ValueError(f"axis length must be a power of two, got {n}")
    y = x
    step = 1
    while step < n:
        shape = list(y.shape)
        shape[axis] = n // (2 * step)
        ax = axis + 1
        shape.insert(ax, step)  # innermost: the paired block
        shape.insert(ax, 2)  # the pair index
        z = y.reshape(shape)
        a = z.narrow(ax, 0, 1)
        b = z.narrow(ax, 1, 1)
        y = torch.cat([a + b, a - b], dim=ax).reshape(y.shape)
        step *= 2
    return y


def fwht_ortho(x: torch.Tensor, axis: int = -1) -> torch.Tensor:
    """Orthonormal FWHT (``H_n``), i.e. scaled so it is its own inverse."""
    axis = axis % x.dim()
    return fwht(x, axis) / math.sqrt(x.shape[axis])


def rot_2d(
    w: torch.Tensor,
    row_seed: int = SEED_ROW,
    col_seed: int = SEED_COL,
    row_off: int = 0,
    col_off: int = 0,
) -> torch.Tensor:
    """``W~ = A_L W A_R^T`` with ``A = H D`` on every ``128 x 128`` tile of ``w[N, K]``.

    Orthogonal but **not** idempotent: ``H`` and the sign matrix do not commute, so the
    inverse is the opposite side, not the same call. Decode is
    ``y = D_L H (W~ (H D_R x))`` -- see ``rot_activation`` / ``unrot_output``.

    ``D_R`` signs follow the global column index, ``D_L`` the global row index, as in
    TFQ, so a tile rotates identically regardless of which shard or TP rank holds it;
    pass ``row_off``/``col_off`` with the shard's origin.
    """
    if w.dim() < 2:
        raise ValueError("expected at least 2-D weights")
    rows, cols = w.shape[-2], w.shape[-1]
    if rows % TILE or cols % TILE:
        raise ValueError(f"N={rows}, K={cols} must be multiples of {TILE}")
    rt, ct = rows // TILE, cols // TILE
    work = w.dtype if w.dtype in (torch.float32, torch.float64) else torch.float64
    z = w.to(work).reshape(rt, TILE, ct, TILE)
    dl = torch.tensor(
        [
            [_sgn(row_seed, row_off + ri * TILE + j) for j in range(TILE)]
            for ri in range(rt)
        ],
        dtype=work,
        device=w.device,
    ).reshape(rt, TILE, 1, 1)
    dr = torch.tensor(
        [
            [_sgn(col_seed, col_off + ci * TILE + j) for j in range(TILE)]
            for ci in range(ct)
        ],
        dtype=work,
        device=w.device,
    ).reshape(1, 1, ct, TILE)
    z = z * dr * dl
    z = fwht_ortho(z, axis=1)
    z = fwht_ortho(z, axis=3)
    return z.reshape(rows, cols).to(w.dtype)


def _validate_tile(tile: int) -> int:
    if (
        isinstance(tile, bool)
        or not isinstance(tile, int)
        or tile < 2
        or tile & (tile - 1)
    ):
        raise ValueError(f"tile must be a power of two >= 2, got {tile!r}")
    return tile


def _col_signs(
    ct: int,
    col_seed: int,
    col_off: int,
    dtype: torch.dtype,
    device: torch.device | str,
    tile: int = TILE,
) -> torch.Tensor:
    """``[ct, tile]`` Rademacher signs keyed by global index."""
    return torch.tensor(
        [
            [_sgn(col_seed, col_off + ci * tile + j) for j in range(tile)]
            for ci in range(ct)
        ],
        dtype=dtype,
        device=device,
    )


@functools.lru_cache(maxsize=32)
def _h_cached(tile: int, dtype: torch.dtype, dev_str: str) -> torch.Tensor:
    """Cached ``tile x tile`` orthonormal Walsh-Hadamard matrix for fast matmul."""
    _validate_tile(tile)
    return fwht_ortho(
        torch.eye(tile, dtype=dtype, device=torch.device(dev_str)), axis=-1
    )


def _h128_cached(dtype: torch.dtype, dev_str: str) -> torch.Tensor:
    """Cached 128x128 orthonormal Walsh-Hadamard matrix for fast matmul."""
    return _h_cached(TILE, dtype, dev_str)


def rot_1d(
    w: torch.Tensor,
    col_seed: int = SEED_COL,
    col_off: int = 0,
    tile: int = TILE,
) -> torch.Tensor:
    """``W~ = W D_R H`` on every ``tile``-wide column strip of ``w[..., N, K]``.

    Input-side-only 1D FWHT-``tile``: orthogonal along K, so decode needs only
    ``rot_activation(x, tile=tile)`` before the GEMM and **no** ``unrot_output``
    after it unless selective output rotation (``rot_out > 1``) is enabled.
    """
    _validate_tile(tile)
    if w.dim() < 2:
        raise ValueError("expected at least 2-D weights")
    cols = w.shape[-1]
    if cols % tile:
        raise ValueError(f"K={cols} must be a multiple of {tile}")
    ct = cols // tile
    work = w.dtype if w.dtype in (torch.float32, torch.float64) else torch.float64
    z = w.to(work).reshape(*w.shape[:-1], ct, tile)
    dr = _col_signs(ct, col_seed, col_off, work, w.device, tile=tile)
    z = torch.matmul(z * dr, _h_cached(tile, work, str(w.device)))
    return z.reshape(w.shape).to(w.dtype)


def unrot_1d(
    w_rot: torch.Tensor,
    col_seed: int = SEED_COL,
    col_off: int = 0,
    tile: int = TILE,
) -> torch.Tensor:
    """Inverse of :func:`rot_1d`: ``W = (W~) H D_R`` per ``tile``-wide column strip."""
    _validate_tile(tile)
    if w_rot.dim() < 2:
        raise ValueError("expected at least 2-D weights")
    cols = w_rot.shape[-1]
    if cols % tile:
        raise ValueError(f"K={cols} must be a multiple of {tile}")
    ct = cols // tile
    work = (
        w_rot.dtype if w_rot.dtype in (torch.float32, torch.float64) else torch.float64
    )
    z = w_rot.to(work).reshape(*w_rot.shape[:-1], ct, tile)
    dr = _col_signs(ct, col_seed, col_off, work, w_rot.device, tile=tile)
    z = torch.matmul(z, _h_cached(tile, work, str(w_rot.device))) * dr
    return z.reshape(w_rot.shape).to(w_rot.dtype)


def rot_rows_1d(
    w: torch.Tensor,
    row_seed: int = SEED_ROW,
    row_off: int = 0,
    tile: int = TILE,
) -> torch.Tensor:
    """``W~ = H D_L W`` on every ``tile``-wide row strip along axis ``-2``."""
    return rot_1d(
        w.transpose(-2, -1),
        col_seed=row_seed,
        col_off=row_off,
        tile=tile,
    ).transpose(-2, -1)


def unrot_rows_1d(
    w_rot: torch.Tensor,
    row_seed: int = SEED_ROW,
    row_off: int = 0,
    tile: int = TILE,
) -> torch.Tensor:
    """Inverse of :func:`rot_rows_1d`: ``W = D_L H W~`` per ``tile``-wide row strip."""
    return unrot_1d(
        w_rot.transpose(-2, -1),
        col_seed=row_seed,
        col_off=row_off,
        tile=tile,
    ).transpose(-2, -1)


def rot_activation(
    x: torch.Tensor,
    col_seed: int = SEED_COL,
    col_off: int = 0,
    tile: int = TILE,
) -> torch.Tensor:
    """``H D_R x`` for a ``[..., K]`` activation, the pre-GEMM rotation."""
    _validate_tile(tile)
    k = x.shape[-1]
    if k % tile:
        raise ValueError(f"K={k} must be a multiple of {tile}")
    work = x.dtype if x.dtype in (torch.float32, torch.float64) else torch.float64
    ct = k // tile
    y = x.to(work).reshape(*x.shape[:-1], ct, tile)
    dr = _col_signs(ct, col_seed, col_off, work, x.device, tile=tile)
    z = torch.matmul(y * dr, _h_cached(tile, work, str(x.device)))
    return z.reshape(x.shape).to(x.dtype)


def unrot_output(
    y: torch.Tensor,
    row_seed: int = SEED_ROW,
    row_off: int = 0,
    tile: int = TILE,
) -> torch.Tensor:
    """``D_L H y`` for a ``[..., N]`` GEMM output; the post-GEMM un-rotation."""
    _validate_tile(tile)
    n = y.shape[-1]
    if n % tile:
        raise ValueError(f"N={n} must be a multiple of {tile}")
    work = y.dtype if y.dtype in (torch.float32, torch.float64) else torch.float64
    rt = n // tile
    z = y.to(work).reshape(*y.shape[:-1], rt, tile)
    dl = _col_signs(rt, row_seed, row_off, work, y.device, tile=tile)
    z = torch.matmul(z, _h_cached(tile, work, str(y.device))) * dl
    return z.reshape(y.shape).to(y.dtype)


def block_rms(w: torch.Tensor) -> torch.Tensor:
    """TFQ's one fp16 scale per ``128 x 128`` tile: ``RMS(tile) * shrink``."""
    rows, cols = w.shape[-2], w.shape[-1]
    if rows % TILE or cols % TILE:
        raise ValueError(f"N={rows}, K={cols} must be multiples of {TILE}")
    f = w.detach().to(torch.float64)
    f = f.reshape(rows // TILE, TILE, cols // TILE, TILE)
    return f.pow(2).mean(dim=(1, 3)).sqrt().to(torch.float32)


def kurtosis(x: torch.Tensor) -> float:
    """Excess kurtosis; should fall to ~0 for a Gaussianised tile."""
    f = x.detach().to(torch.float64).flatten()
    f = f - f.mean()
    var = (f * f).mean()
    if float(var) == 0.0:
        return 0.0
    return float((f**4).mean() / (var * var) - 3.0)


@functools.lru_cache(maxsize=8)
def _gauss_levels_tuple(bits: int) -> tuple[float, ...]:
    """Converged MSE-optimal Lloyd-Max centroids for N(0, 1) at ``2**bits`` levels."""
    from statistics import NormalDist

    if bits < 1:
        raise ValueError(f"bits must be >= 1, got {bits}")
    k = 1 << bits
    nd = NormalDist()
    edges = [-math.inf] + [nd.inv_cdf(i / k) for i in range(1, k)] + [math.inf]
    levels = [0.0] * k
    for _ in range(200):
        prev = levels
        nxt = []
        for i in range(k):
            a, b = edges[i], edges[i + 1]
            pa = 0.0 if a == -math.inf else nd.cdf(a)
            pb = 1.0 if b == math.inf else nd.cdf(b)
            lo = 0.0 if a == -math.inf else nd.pdf(a)
            hi = 0.0 if b == math.inf else nd.pdf(b)
            nxt.append((lo - hi) / (pb - pa))
        levels = nxt
        if max(abs(levels[i] - prev[i]) for i in range(k)) < 1e-13:
            break
        edges = (
            [-math.inf]
            + [0.5 * (levels[i] + levels[i + 1]) for i in range(k - 1)]
            + [math.inf]
        )
    return tuple(levels)


def gauss_levels(bits: int) -> torch.Tensor:
    """MSE-optimal Lloyd-Max centroids for a unit Gaussian, ``2**bits`` levels, ascending.

    Solved by fixed-point Lloyd-Max iteration from equal-probability initialisation.
    No clipping, so a rotated tile's tails cost error, not range.
    """
    return torch.tensor(_gauss_levels_tuple(bits), dtype=torch.float64)


def quantize_tile_gauss(
    w: torch.Tensor, bits: int = 2, polish_scale: bool = False
) -> tuple[torch.Tensor, torch.Tensor]:
    """One Gaussian codebook per tile: ``w_q = level(nearest) * sigma_tile``.

    This is the TFQ idea with HI2's existing codes and no cosets: ``sigma`` per
    128x128 tile, ``2**bits`` Lloyd-Max levels shared by every tile. When
    ``polish_scale`` is True, perform a 1-step per-tile least-squares refit of
    ``sigma_tile`` and re-quantise. Returns ``(dequantised, scales)``.
    """
    sc = block_rms(w).to(torch.float64)
    levels = gauss_levels(bits)
    bounds = (levels[:-1] + levels[1:]) / 2.0
    wf = w.to(torch.float64)
    spread = sc.repeat_interleave(TILE, -2).repeat_interleave(TILE, -1)
    idx = torch.bucketize(wf / spread.clamp_min(1e-30), bounds)
    if polish_scale:
        rows, cols = wf.shape[-2], wf.shape[-1]
        rt, ct = rows // TILE, cols // TILE
        c = levels[idx].reshape(rt, TILE, ct, TILE)
        wt = wf.reshape(rt, TILE, ct, TILE)
        sc = (wt * c).sum(dim=(1, 3)) / (c * c).sum(dim=(1, 3)).clamp_min(1e-30)
        spread = sc.repeat_interleave(TILE, -2).repeat_interleave(TILE, -1)
        idx = torch.bucketize(wf / spread.clamp_min(1e-30), bounds)
    return (levels[idx] * spread).to(w.dtype), sc.float()
