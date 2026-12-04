# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the hi2 project
"""HadamardINT2-INT8/FP16 v5.0 (``hi2v5``): storage format, byte-lane packing,
block-row containers, row lookup tables, and reference semantics.

Normative specification: ``docs/format-spec-v5.md``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import torch

from .transform import (
    SEED_COL,
    SEED_ROW,
    rot_activation,
    unrot_1d,
    unrot_output,
    unrot_rows_1d,
)

GROUPS_V5 = {
    "gate_up": ("gate_proj", "up_proj"),
    "down": ("down_proj",),
    "w13": ("w1", "w3"),
    "w2": ("w2",),
}
PART_GROUP_V5 = {
    p: (g, i) for g, parts in GROUPS_V5.items() for i, p in enumerate(parts)
}

FORMAT_VERSION_V50 = "5.0"
SUPPORTED_V5_VERSIONS = (FORMAT_VERSION_V50,)
QUANT_METHOD_V5 = "hi2"
TENSOR_PREFIX_V5 = "hi2v5_"
STACK_MARK_V5 = "part_off"
ROW_GROUP_V5 = 64

SUPPORTED_NBITS_V5 = (2, 3, 4, 8)
QUANT_NBITS_V5 = (2, 3, 4)
SUPPORTED_ROT_IN_V5 = (128, 256, 512)
SUPPORTED_ROT_OUT_V5 = (1, 128)
CODEBOOKS_V5 = ("gauss_lm_i8",)
ROW_TABLE_MODES_V5 = ("none", "int8row", "packedrow")
FIELDS_V5 = ("codes", "block_off", "block_nbits", "row_scale")
INT32_MAX = 2**31 - 1

# Normative signed int8 Lloyd-Max N(0,1) codebooks (ascending code order).
GAUSS_LM_I8: dict[int, tuple[int, ...]] = {
    2: (-127, -38, 38, 127),
    3: (-127, -79, -45, -14, 14, 45, 79, 127),
    4: (
        -127,
        -96,
        -75,
        -58,
        -44,
        -31,
        -18,
        -6,
        6,
        18,
        31,
        44,
        58,
        75,
        96,
        127,
    ),
}
GAUSS_LM_MAX_ABS: dict[int, float] = {
    2: 1.510742,
    3: 2.152344,
    4: 2.732422,
}

# Pre-packed gfx1030 v_perm_b32 selector words for 2-bit and 3-bit sign-magnitude LUTs.
VPERM_CB2_WORD = 0x7F26DA81  # bytes [-127, -38, +38, +127] = [0x81, 0xDA, 0x26, 0x7F]
VPERM_CB3_POS_WORD = (
    0x7F4F2D0E  # bytes [+14, +45, +79, +127] = [0x0E, 0x2D, 0x4F, 0x7F]
)
VPERM_CB3_NEG_WORD = (
    0x81B1D3F2  # bytes [-14, -45, -79, -127] = [0xF2, 0xD3, 0xB1, 0x81]
)

_FP16_MIN_NORMAL = float(2.0**-14)


def _to_i32(words_i64: torch.Tensor) -> torch.Tensor:
    return torch.where(words_i64 >= (1 << 31), words_i64 - (1 << 32), words_i64).to(
        torch.int32
    )


def _pack_bytes_le_i32(byte_lanes: torch.Tensor) -> torch.Tensor:
    """Pack ``[..., 4]`` byte lanes ``0..255`` little-endian into ``[...] int32``."""
    b = byte_lanes.to(torch.int64) & 0xFF
    word = b[..., 0] | (b[..., 1] << 8) | (b[..., 2] << 16) | (b[..., 3] << 24)
    return _to_i32(word)


def _unpack_bytes_le_i64(words: torch.Tensor) -> torch.Tensor:
    """Unpack ``[...] int32`` little-endian into ``[..., 4]`` byte lanes ``0..255``."""
    w = words.to(torch.int64) & 0xFFFFFFFF
    return torch.stack([(w >> (8 * b)) & 0xFF for b in range(4)], dim=-1)


def codebook_i8_v5(
    nbits: int, kind: str = "gauss_lm_i8", device: torch.device | str = "cpu"
) -> torch.Tensor:
    """Normative 1-D ``int8[2**nbits]`` codebook levels in ascending logical order."""
    if nbits not in QUANT_NBITS_V5:
        raise ValueError(f"codebook nbits must be in {QUANT_NBITS_V5}, got {nbits}")
    if kind not in CODEBOOKS_V5:
        raise ValueError(f"codebook must be in {CODEBOOKS_V5}, got {kind!r}")
    return torch.tensor(GAUSS_LM_I8[nbits], dtype=torch.int8, device=device)


def effective_codebook_i8_v5(
    t: HI2V5Tensor, nbits: int, device: torch.device | str | None = None
) -> torch.Tensor:
    """Return per-tensor ``int8`` codebook override if present, else canonical ``gauss_lm_i8``."""
    if t.codebook_tables is not None and int(nbits) in t.codebook_tables:
        cb = t.codebook_tables[int(nbits)].to(dtype=torch.int8)
        return cb.to(device) if device is not None else cb
    return codebook_i8_v5(nbits, kind=t.codebook, device=device or "cpu")


def row_words_v5(k: int, nbits: int) -> int:
    """Number of ``int32`` words required for one row of ``k`` elements at ``nbits``."""
    if nbits not in SUPPORTED_NBITS_V5:
        raise ValueError(f"nbits must be in {SUPPORTED_NBITS_V5}, got {nbits}")
    per_group = {2: 16, 3: 32, 4: 8, 8: 4}[nbits]
    if k <= 0 or k % per_group:
        raise ValueError(
            f"K={k} must be a positive multiple of {per_group} for {nbits}b"
        )
    return (k * nbits) // 32


def to_sm3(asc_codes: torch.Tensor) -> torch.Tensor:
    """Map ascending 3-bit code ``a ∈ {0..7}`` to sign-magnitude wire code ``c ∈ {0..7}``.

    ``c[2]`` is sign (``1`` = negative for ``a < 4``, ``0`` = positive for ``a >= 4``),
    and ``c[1:0]`` is ascending magnitude ``{0..3}``.
    """
    neg = asc_codes < 4
    mag = torch.where(neg, 3 - asc_codes, asc_codes - 4)
    return torch.where(neg, 4 | mag, mag)


def from_sm3(sm_codes: torch.Tensor) -> torch.Tensor:
    """Inverse of :func:`to_sm3`."""
    neg = (sm_codes & 4) != 0
    mag = sm_codes & 3
    return torch.where(neg, 3 - mag, 4 + mag)


def pack_codes_v5(codes: torch.Tensor, nbits: int) -> torch.Tensor:
    """Pack logical ``v5.0`` codes into byte-lane-interleaved ``int32`` words.

    - ``nbits = 2``: ascending codes in ``{0..3}``, 16 weights / ``int32``.
    - ``nbits = 3``: ascending codes in ``{0..7}``, mapped via :func:`to_sm3`,
      byte-lane interleaved 32 weights / 3 ``int32`` words.
    - ``nbits = 4``: ascending codes in ``{0..15}``, strided nibbles, 8 weights / ``int32``.
    - ``nbits = 8`` (``plain8``): direct signed ``int8`` values in ``[-127, +127]``,
      4 weights / ``int32`` (``-128`` is rejected per spec).
    """
    if nbits not in SUPPORTED_NBITS_V5:
        raise ValueError(f"nbits must be in {SUPPORTED_NBITS_V5}, got {nbits}")
    n = codes.shape[-1]
    if n == 0:
        raise ValueError("cannot pack zero-length axis")

    if nbits == 2:
        if n % 16:
            raise ValueError(f"{n} codes is not a multiple of 16 for 2-bit packing")
        c = codes.to(torch.int64)
        if int(c.min()) < 0 or int(c.max()) >= 4:
            raise ValueError("2-bit code outside [0, 3]")
        g = c.reshape(*c.shape[:-1], n // 16, 4, 4)  # [q=0..3, b=0..3]
        lanes = (
            g[..., 0, :]
            | (g[..., 1, :] << 2)
            | (g[..., 2, :] << 4)
            | (g[..., 3, :] << 6)
        )
        return _pack_bytes_le_i32(lanes)

    if nbits == 3:
        if n % 32:
            raise ValueError(f"{n} codes is not a multiple of 32 for 3-bit packing")
        c = codes.to(torch.int64)
        if int(c.min()) < 0 or int(c.max()) >= 8:
            raise ValueError("3-bit code outside [0, 7]")
        sm = to_sm3(c).reshape(*c.shape[:-1], n // 32, 8, 4)  # [q=0..7, b=0..3]
        b0 = sm[..., 0, :] | (sm[..., 1, :] << 3) | ((sm[..., 2, :] & 3) << 6)
        b1 = (
            (sm[..., 2, :] >> 2)
            | (sm[..., 3, :] << 1)
            | (sm[..., 4, :] << 4)
            | ((sm[..., 5, :] & 1) << 7)
        )
        b2 = (sm[..., 5, :] >> 1) | (sm[..., 6, :] << 2) | (sm[..., 7, :] << 5)
        w0 = _pack_bytes_le_i32(b0)
        w1 = _pack_bytes_le_i32(b1)
        w2 = _pack_bytes_le_i32(b2)
        return torch.stack([w0, w1, w2], dim=-1).reshape(
            *codes.shape[:-1], (n // 32) * 3
        )

    if nbits == 4:
        if n % 8:
            raise ValueError(f"{n} codes is not a multiple of 8 for 4-bit packing")
        c = codes.to(torch.int64)
        if int(c.min()) < 0 or int(c.max()) >= 16:
            raise ValueError("4-bit code outside [0, 15]")
        g = c.reshape(*c.shape[:-1], n // 8, 2, 4)  # [q=0..1, b=0..3]
        lanes = g[..., 0, :] | (g[..., 1, :] << 4)
        return _pack_bytes_le_i32(lanes)

    # nbits == 8 (plain8)
    if n % 4:
        raise ValueError(f"{n} weights is not a multiple of 4 for plain8 packing")
    q = codes.to(torch.int64)
    if int(q.min()) < -127 or int(q.max()) > 127:
        raise ValueError("plain8 weights must lie in [-127, +127]")
    lanes = (q & 0xFF).reshape(*codes.shape[:-1], n // 4, 4)
    return _pack_bytes_le_i32(lanes)


def unpack_codes_v5(words: torch.Tensor, nbits: int) -> torch.Tensor:
    """Inverse of :func:`pack_codes_v5`.

    Returns logical indices in ``{0..2**nbits-1}`` (``uint8``) for ``nbits ∈ {2, 3, 4}``,
    or signed ``int8`` in ``[-127, +127]`` for ``nbits = 8`` (``plain8``).
    """
    if nbits not in SUPPORTED_NBITS_V5:
        raise ValueError(f"nbits must be in {SUPPORTED_NBITS_V5}, got {nbits}")
    nw = words.shape[-1]
    if nw == 0:
        raise ValueError("cannot unpack zero words")

    if nbits == 2:
        lanes = _unpack_bytes_le_i64(words)  # [..., nw, 4]
        qs = torch.stack([(lanes >> (2 * q)) & 0x3 for q in range(4)], dim=-2)
        return qs.reshape(*words.shape[:-1], nw * 16).to(torch.uint8)

    if nbits == 3:
        if nw % 3:
            raise ValueError(f"{nw} words is not a multiple of 3 for 3-bit unpacking")
        g = nw // 3
        grp = words.reshape(*words.shape[:-1], g, 3)
        b0 = _unpack_bytes_le_i64(grp[..., 0])
        b1 = _unpack_bytes_le_i64(grp[..., 1])
        b2 = _unpack_bytes_le_i64(grp[..., 2])
        q0 = b0 & 0x7
        q1 = (b0 >> 3) & 0x7
        q2 = ((b0 >> 6) & 0x3) | ((b1 & 0x1) << 2)
        q3 = (b1 >> 1) & 0x7
        q4 = (b1 >> 4) & 0x7
        q5 = ((b1 >> 7) & 0x1) | ((b2 & 0x3) << 1)
        q6 = (b2 >> 2) & 0x7
        q7 = (b2 >> 5) & 0x7
        sm = torch.stack([q0, q1, q2, q3, q4, q5, q6, q7], dim=-2)
        return from_sm3(sm).reshape(*words.shape[:-1], g * 32).to(torch.uint8)

    if nbits == 4:
        lanes = _unpack_bytes_le_i64(words)  # [..., nw, 4]
        qs = torch.stack([lanes & 0xF, (lanes >> 4) & 0xF], dim=-2)
        return qs.reshape(*words.shape[:-1], nw * 8).to(torch.uint8)

    # nbits == 8 (plain8)
    lanes = _unpack_bytes_le_i64(words)
    signed = torch.where(lanes >= 128, lanes - 256, lanes)
    if int(signed.min()) < -127:
        raise ValueError("plain8 wire payload contains invalid -128 byte")
    return signed.reshape(*words.shape[:-1], nw * 4).to(torch.int8)


@dataclass
class HI2V5Tensor:
    """Flat per-tensor container of HI2 v5.0 (block-row ``R_GROUP=64`` uniform)."""

    codes: torch.Tensor  # int32 [total_words]
    block_off: torch.Tensor  # int32 [G_R + 1]
    block_nbits: torch.Tensor  # uint8 [G_R]
    row_scale: torch.Tensor  # float32 [R] (pre-folded * max_cb / 127 or absmax / 127)
    shape: tuple[int, int]
    codebook: str = "gauss_lm_i8"
    rot_in: int = 128
    rot_out: int = 1
    col_seed: int = SEED_COL
    row_seed: int = SEED_ROW
    col_off: int = 0
    row_off: int = 0
    col_scale: torch.Tensor | None = None  # optional fp16 [K]
    codebook_tables: dict[int, torch.Tensor] | None = None  # optional int8[2**nb]


def _validate_rot_params(r: int, k: int, rot_in: int, rot_out: int) -> tuple[int, int]:
    if rot_in not in SUPPORTED_ROT_IN_V5:
        raise ValueError(f"rot_in must be in {SUPPORTED_ROT_IN_V5}, got {rot_in}")
    if rot_out not in SUPPORTED_ROT_OUT_V5:
        raise ValueError(f"rot_out must be in {SUPPORTED_ROT_OUT_V5}, got {rot_out}")
    if k <= 0 or k % rot_in:
        raise ValueError(f"K={k} must be a positive multiple of rot_in={rot_in}")
    if rot_out > 1 and (r <= 0 or r % rot_out):
        raise ValueError(f"R={r} must be a positive multiple of rot_out={rot_out}")
    return rot_in, rot_out


def _normalize_codebook_tables_v5(
    codebook_tables: dict[int, torch.Tensor] | None,
) -> dict[int, torch.Tensor] | None:
    if not codebook_tables:
        return None
    out: dict[int, torch.Tensor] = {}
    for nb, cb in codebook_tables.items():
        nbi = int(nb)
        if nbi not in QUANT_NBITS_V5:
            raise ValueError(f"codebook_tables key {nbi} must be in {QUANT_NBITS_V5}")
        if cb.shape != (1 << nbi,):
            raise ValueError(
                f"codebook_tables[{nbi}] shape {tuple(cb.shape)} != ({1 << nbi},)"
            )
        vals = cb.detach().to(torch.int64).cpu()
        if int(vals.min()) < -127 or int(vals.max()) > 127:
            raise ValueError(f"codebook_tables[{nbi}] entries must lie in [-127, +127]")
        if bool((vals[1:] < vals[:-1]).any()):
            raise ValueError(f"codebook_tables[{nbi}] must be non-decreasing")
        out[nbi] = vals.to(torch.int8).clone()
    return out or None


def assemble_v5(
    pieces: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    block_nbits: torch.Tensor,
    r: int,
    k: int,
    codebook: str = "gauss_lm_i8",
    rot_in: int = 128,
    rot_out: int = 1,
    col_scale: torch.Tensor | None = None,
    col_seed: int = SEED_COL,
    row_seed: int = SEED_ROW,
    col_off: int = 0,
    row_off: int = 0,
    stager=None,
    codebook_tables: dict[int, torch.Tensor] | None = None,
) -> HI2V5Tensor:
    """Build flat ``HI2V5Tensor`` buffers from ``(blocks_or_rows, codes, row_scale)``."""
    _validate_rot_params(r, k, rot_in, rot_out)
    if codebook not in CODEBOOKS_V5:
        raise ValueError(f"codebook must be in {CODEBOOKS_V5}, got {codebook!r}")
    g_r = math.ceil(r / ROW_GROUP_V5)
    bn = block_nbits.to(torch.int64).reshape(-1).cpu()
    if bn.numel() != g_r:
        raise ValueError(f"block_nbits has {bn.numel()} entries, expected {g_r}")
    if not all(int(x) in SUPPORTED_NBITS_V5 for x in set(bn.tolist())):
        raise ValueError(f"block_nbits must only contain {SUPPORTED_NBITS_V5}")

    # Expand per-block bits to row_bits temporarily to size each 64-row block cleanly.
    block_rows = [min(ROW_GROUP_V5, r - g * ROW_GROUP_V5) for g in range(g_r)]
    block_words = torch.tensor(
        [row_words_v5(k, int(bn[g])) * block_rows[g] for g in range(g_r)],
        dtype=torch.int64,
    )
    block_off = torch.zeros(g_r + 1, dtype=torch.int64)
    block_off[1:] = torch.cumsum(block_words, 0)
    if int(block_off[-1]) > INT32_MAX:
        raise ValueError(f"block_off total {int(block_off[-1])} exceeds int32")

    dev = pieces[0][1].device if pieces else torch.device("cpu")
    codes = torch.zeros(int(block_off[-1]), dtype=torch.int32, device=dev)
    row_scale = torch.zeros(r, dtype=torch.float32, device=dev)

    row_to_nb = torch.repeat_interleave(bn, torch.tensor(block_rows, dtype=torch.int64))
    covered = torch.zeros(r, dtype=torch.bool)
    for rows, c, rs in pieces:
        rows_c = rows.to(torch.int64).cpu()
        if rows_c.numel() == 0:
            continue
        piece_nb = set(row_to_nb[rows_c].tolist())
        if len(piece_nb) != 1:
            raise ValueError("each piece passed to assemble_v5 must have uniform nbits")
        nbits = next(iter(piece_nb))
        c_dev = c.to(dev)
        rs_dev = rs.to(dev, dtype=torch.float32)
        packed = pack_codes_v5(c_dev, nbits)
        wr = row_words_v5(k, nbits)
        covered[rows_c] = True

        # Place rows into their owning block slice using vectorized block_off offsets.
        rows_dev = rows_c.to(dev)
        g_idx = rows_dev // ROW_GROUP_V5
        local_r = rows_dev % ROW_GROUP_V5
        block_off_dev = block_off.to(dev)
        row_starts = block_off_dev[g_idx] + local_r * wr
        col_off_vec = torch.arange(wr, dtype=torch.int64, device=dev)
        dst_idx = (row_starts.unsqueeze(1) + col_off_vec.unsqueeze(0)).reshape(-1)
        codes.index_copy_(0, dst_idx, packed.reshape(-1))
        row_scale.index_copy_(0, rows_dev, rs_dev)

    if not bool(covered.all()):
        raise ValueError("pieces passed to assemble_v5 do not cover all rows [0..R-1]")

    to_host = stager.to_host if stager is not None else (lambda t: t.cpu())
    cs = None if col_scale is None else col_scale.to(torch.float16).cpu()
    return HI2V5Tensor(
        codes=to_host(codes),
        block_off=block_off.to(torch.int32),
        block_nbits=bn.to(torch.uint8).cpu(),
        row_scale=to_host(row_scale),
        shape=(r, k),
        codebook=codebook,
        rot_in=rot_in,
        rot_out=rot_out,
        col_seed=col_seed,
        row_seed=row_seed,
        col_off=col_off,
        row_off=row_off,
        col_scale=cs,
        codebook_tables=_normalize_codebook_tables_v5(codebook_tables),
    )


def assemble_v5_from_blocks(
    codes_by_block: list[torch.Tensor],
    block_nbits: torch.Tensor,
    row_scale: torch.Tensor,
    r: int,
    k: int,
    *,
    already_packed: bool = False,
    codebook: str = "gauss_lm_i8",
    rot_in: int = 128,
    rot_out: int = 1,
    col_scale: torch.Tensor | None = None,
    col_seed: int = SEED_COL,
    row_seed: int = SEED_ROW,
    col_off: int = 0,
    row_off: int = 0,
    stager=None,
    codebook_tables: dict[int, torch.Tensor] | None = None,
) -> HI2V5Tensor:
    """Fast block-contiguous assembly when ``codes_by_block[g]`` covers block ``g``."""
    _validate_rot_params(r, k, rot_in, rot_out)
    if codebook not in CODEBOOKS_V5:
        raise ValueError(f"codebook must be in {CODEBOOKS_V5}, got {codebook!r}")
    g_r = math.ceil(r / ROW_GROUP_V5)
    bn = block_nbits.to(torch.int64).reshape(-1).cpu()
    if bn.numel() != g_r or len(codes_by_block) != g_r:
        raise ValueError(
            f"expected {g_r} blocks, got {bn.numel()} / {len(codes_by_block)}"
        )
    packed_blocks: list[torch.Tensor] = []
    offs = [0]
    for g in range(g_r):
        nb = int(bn[g])
        br = min(ROW_GROUP_V5, r - g * ROW_GROUP_V5)
        wr = row_words_v5(k, nb)
        blk = codes_by_block[g]
        if already_packed:
            p = blk.reshape(-1).to(torch.int32)
            if p.numel() != br * wr:
                raise ValueError(
                    f"block {g}: expected {br * wr} packed words, got {p.numel()}"
                )
        else:
            if tuple(blk.shape) != (br, k):
                raise ValueError(
                    f"block {g}: expected {(br, k)}, got {tuple(blk.shape)}"
                )
            p = pack_codes_v5(blk, nb).reshape(-1)
        packed_blocks.append(p)
        offs.append(offs[-1] + p.numel())
    if offs[-1] > INT32_MAX:
        raise ValueError(f"block_off total {offs[-1]} exceeds int32")
    to_host = stager.to_host if stager is not None else (lambda t: t.cpu())
    cs = None if col_scale is None else col_scale.to(torch.float16).cpu()
    return HI2V5Tensor(
        codes=to_host(
            torch.cat(packed_blocks)
            if packed_blocks
            else torch.empty(0, dtype=torch.int32)
        ),
        block_off=torch.tensor(offs, dtype=torch.int32),
        block_nbits=bn.to(torch.uint8).cpu(),
        row_scale=to_host(row_scale.to(torch.float32)),
        shape=(r, k),
        codebook=codebook,
        rot_in=rot_in,
        rot_out=rot_out,
        col_seed=col_seed,
        row_seed=row_seed,
        col_off=col_off,
        row_off=row_off,
        col_scale=cs,
        codebook_tables=_normalize_codebook_tables_v5(codebook_tables),
    )


def _on_v5(t: HI2V5Tensor, device) -> HI2V5Tensor:
    if device is None:
        return t
    fields = {f: getattr(t, f).to(device) for f in FIELDS_V5}
    cs = None if t.col_scale is None else t.col_scale.to(device)
    cbt = (
        None
        if t.codebook_tables is None
        else {nb: cb.to(device) for nb, cb in t.codebook_tables.items()}
    )
    return HI2V5Tensor(
        **fields,
        shape=t.shape,
        codebook=t.codebook,
        rot_in=t.rot_in,
        rot_out=t.rot_out,
        col_seed=t.col_seed,
        row_seed=t.row_seed,
        col_off=t.col_off,
        row_off=t.row_off,
        col_scale=cs,
        codebook_tables=cbt,
    )


def unpack_i8_stored_v5(t: HI2V5Tensor, device=None) -> torch.Tensor:
    """Decode every stored weight to signed ``int8[R, K]`` in ``[-127, +127]``."""
    t = _on_v5(t, device)
    dev = t.codes.device
    r, k = t.shape
    g_r = t.block_nbits.numel()
    out = torch.zeros((r, k), dtype=torch.int8, device=dev)
    bo = t.block_off.to(torch.int64).tolist()
    bn = t.block_nbits.to(torch.int64).tolist()
    cb_cache: dict[int, torch.Tensor] = {}
    for g in range(g_r):
        nb = bn[g]
        r0 = g * ROW_GROUP_V5
        br = min(ROW_GROUP_V5, r - r0)
        wr = row_words_v5(k, nb)
        wslice = t.codes[bo[g] : bo[g + 1]].reshape(br, wr)
        dec = unpack_codes_v5(wslice, nb)
        if nb == 8:
            out[r0 : r0 + br] = dec.to(torch.int8)
        else:
            if nb not in cb_cache:
                cb_cache[nb] = effective_codebook_i8_v5(t, nb, dev)
            out[r0 : r0 + br] = cb_cache[nb][dec.to(torch.int64)]
    return out


def dequantize_stored_v5(t: HI2V5Tensor, device=None) -> torch.Tensor:
    """Stored-basis reconstruction ``row_scale[r] * q_i8[r, k]`` as ``float64[R, K]``."""
    t = _on_v5(t, device)
    q_i8 = unpack_i8_stored_v5(t)
    return q_i8.double() * t.row_scale.double().unsqueeze(-1)


def dequantize_v5(t: HI2V5Tensor, device=None) -> torch.Tensor:
    """Full reconstruction in original weight space: ``unrot_rows`` (if ``rot_out>1``) -> ``unrot_1d`` -> ``/ col_scale``."""
    w = dequantize_stored_v5(t, device)
    if t.rot_out > 1:
        w = unrot_rows_1d(w, row_seed=t.row_seed, row_off=t.row_off, tile=t.rot_out)
    w = unrot_1d(w, col_seed=t.col_seed, col_off=t.col_off, tile=t.rot_in)
    if t.col_scale is not None:
        w = w / t.col_scale.to(w.device).double()
    return w


def quantize_activation_pertok_i8(
    x_rot: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Normative symmetric per-token ``int8`` activation quantization (spec §2.2).

    Returns ``(q_x: int8[..., K], delta_x: float64[..., 1])``.
    """
    xf = x_rot.double()
    amax = xf.abs().amax(dim=-1, keepdim=True)
    delta = amax / 127.0
    safe_delta = delta.clamp_min(1e-30)
    q = torch.round(xf / safe_delta).clamp(-127, 127)
    q = torch.where(amax == 0, torch.zeros_like(q), q)
    return q.to(torch.int8), delta


def reference_linear_v5(
    x: torch.Tensor, t: HI2V5Tensor, *, mode: str = "a8_pertok"
) -> torch.Tensor:
    """Reference linear ``x[..., K] @ W.T`` matching runtime dual-ISA semantics.

    - ``mode == "a8_pertok"`` (default): exact ``int8`` ``sdot4`` accumulator scaled once
      in epilogue by ``delta_x * row_scale``, then optional ``unrot_output`` if ``rot_out > 1``.
    - ``mode == "a16"``: exact ``fp16`` rotated activation times exact ``fp16(q_i8)``
      scaled by ``row_scale``, then optional ``unrot_output``.
    """
    if mode not in ("a8_pertok", "a16"):
        raise ValueError(f"mode must be 'a8_pertok' or 'a16', got {mode!r}")
    t = _on_v5(t, x.device)
    xd = x.double()
    if t.col_scale is not None:
        xd = xd / t.col_scale.to(xd.device).double()
    x_rot = rot_activation(xd, col_seed=t.col_seed, col_off=t.col_off, tile=t.rot_in)
    if mode == "a8_pertok":
        q_x, delta_x = quantize_activation_pertok_i8(x_rot)
        q_w = unpack_i8_stored_v5(t)  # int8[R, K]
        acc_i32 = q_x.reshape(-1, t.shape[1]).to(torch.int64) @ q_w.to(torch.int64).T
        acc_i32 = acc_i32.reshape(*x.shape[:-1], t.shape[0])
        y = acc_i32.double() * (delta_x * t.row_scale.double())
    else:
        q_w_fp16 = unpack_i8_stored_v5(t).to(torch.float16).double()
        w_eff = q_w_fp16 * t.row_scale.double().unsqueeze(-1)
        y = x_rot.to(torch.float16).double() @ w_eff.T

    if t.rot_out > 1:
        y = unrot_output(y, row_seed=t.row_seed, row_off=t.row_off, tile=t.rot_out)
    return y


def to_tensors_v5(t: HI2V5Tensor, base: str) -> dict[str, torch.Tensor]:
    out = {f"{base}.{TENSOR_PREFIX_V5}{f}": getattr(t, f) for f in FIELDS_V5}
    if t.col_scale is not None:
        out[f"{base}.{TENSOR_PREFIX_V5}col_scale"] = t.col_scale
    if t.codebook_tables:
        for nb, cb in sorted(t.codebook_tables.items()):
            out[f"{base}.{TENSOR_PREFIX_V5}cb{int(nb)}_i8"] = cb.to(torch.int8)
    return out


def from_tensors_v5(
    d: dict[str, torch.Tensor],
    base: str,
    *,
    codebook: str = "gauss_lm_i8",
    rot_in: int = 128,
    rot_out: int = 1,
    col_seed: int = SEED_COL,
    row_seed: int = SEED_ROW,
    col_off: int = 0,
    row_off: int = 0,
) -> HI2V5Tensor:
    g = {f: d[f"{base}.{TENSOR_PREFIX_V5}{f}"] for f in FIELDS_V5}
    r = g["row_scale"].numel()
    if r == 0 or g["row_scale"].ndim != 1:
        raise ValueError(f"{base}: invalid row_scale")
    g_r = math.ceil(r / ROW_GROUP_V5)
    bo = g["block_off"].to(torch.int64)
    bn = g["block_nbits"].to(torch.int64)
    if bn.shape != (g_r,):
        raise ValueError(f"{base}: block_nbits shape {tuple(bn.shape)} != {(g_r,)}")
    if bo.shape != (g_r + 1,) or int(bo[0]) != 0 or int(bo[-1]) != g["codes"].numel():
        raise ValueError(f"{base}: invalid block_off")
    if not all(int(x) in SUPPORTED_NBITS_V5 for x in set(bn.tolist())):
        raise ValueError(f"{base}: unsupported nbits in block_nbits")

    nb0 = int(bn[0])
    br0 = min(ROW_GROUP_V5, r)
    w_blk0 = int(bo[1] - bo[0])
    if w_blk0 % br0:
        raise ValueError(f"{base}: block 0 words {w_blk0} not divisible by {br0} rows")
    w_row0 = w_blk0 // br0
    k = (w_row0 * 32) // nb0
    _validate_rot_params(r, k, rot_in, rot_out)
    for b_idx in range(g_r):
        br = min(ROW_GROUP_V5, r - b_idx * ROW_GROUP_V5)
        want_w = row_words_v5(k, int(bn[b_idx])) * br
        got_w = int(bo[b_idx + 1] - bo[b_idx])
        if got_w != want_w:
            raise ValueError(
                f"{base}: block {b_idx} words {got_w} != expected {want_w}"
            )

    cbt: dict[int, torch.Tensor] = {}
    for nb_c in QUANT_NBITS_V5:
        key = f"{base}.{TENSOR_PREFIX_V5}cb{nb_c}_i8"
        if key in d:
            cbt[nb_c] = d[key].to(torch.int8)
    cs = d.get(f"{base}.{TENSOR_PREFIX_V5}col_scale")
    if cs is not None and cs.shape != (k,):
        raise ValueError(
            f"{base}.{TENSOR_PREFIX_V5}col_scale: shape {tuple(cs.shape)}, expected {(k,)}"
        )
    return HI2V5Tensor(
        **g,
        shape=(r, k),
        codebook=codebook,
        rot_in=rot_in,
        rot_out=rot_out,
        col_seed=col_seed,
        row_seed=row_seed,
        col_off=col_off,
        row_off=row_off,
        col_scale=cs,
        codebook_tables=_normalize_codebook_tables_v5(cbt) if cbt else None,
    )


def build_stack_v5(experts: list[list[HI2V5Tensor]]) -> dict[str, torch.Tensor]:
    """Stack ``experts[e][p]`` into concatenated ``v5.0`` arrays with ``part_off``."""
    if not experts or not experts[0]:
        raise ValueError("empty group")
    nparts = len(experts[0])
    first = experts[0][0]
    k = first.shape[1]
    first_cs = first.col_scale is not None
    for e, parts in enumerate(experts):
        if len(parts) != nparts:
            raise ValueError(f"expert {e} has {len(parts)} parts, expected {nparts}")
        for p in parts:
            if p.shape[1] != k:
                raise ValueError(f"expert {e}: K={p.shape[1]}, expected {k}")
            if p.shape[0] % ROW_GROUP_V5:
                raise ValueError(
                    f"expert {e}: stacked slice rows R={p.shape[0]} must be divisible by {ROW_GROUP_V5}"
                )
            if (
                p.codebook != first.codebook
                or p.rot_in != first.rot_in
                or p.rot_out != first.rot_out
                or p.col_seed != first.col_seed
                or p.row_seed != first.row_seed
                or p.col_off != first.col_off
                or p.row_off != first.row_off
            ):
                raise ValueError(
                    f"expert {e}: inconsistent transform/codebook metadata"
                )
            if (p.col_scale is not None) != first_cs:
                raise ValueError("col_scale present for some experts only")
            if first_cs and not torch.equal(p.col_scale, parts[0].col_scale):
                raise ValueError(f"expert {e}: parts have different col_scale")

    pieces = [p for parts in experts for p in parts]
    bases, total = [], 0
    for p in pieces:
        o = p.block_off.to(torch.int64)
        if int(o[0]) != 0:
            raise ValueError("block_off does not start at 0")
        bases.append(o[:-1] + total)
        total += int(o[-1])
    if total > INT32_MAX:
        raise ValueError(f"block_off total {total} exceeds int32")
    out: dict[str, torch.Tensor] = {
        "codes": torch.cat([p.codes.reshape(-1) for p in pieces]),
        "block_off": torch.cat(bases + [torch.tensor([total])]).to(torch.int32),
        "block_nbits": torch.cat([p.block_nbits for p in pieces]),
        "row_scale": torch.cat([p.row_scale for p in pieces]),
        STACK_MARK_V5: torch.cumsum(
            torch.tensor([0] + [p.shape[0] for p in pieces], dtype=torch.int64), 0
        ).to(torch.int32),
    }
    if first_cs:
        out["col_scale"] = torch.stack(
            [parts[0].col_scale.reshape(-1) for parts in experts]
        )
    cb_bits = sorted(
        {int(nb) for p in pieces if p.codebook_tables for nb in p.codebook_tables}
    )
    for nb in cb_bits:
        out[f"cb{nb}_i8"] = torch.stack(
            [
                effective_codebook_i8_v5(p, nb, device="cpu").to(torch.int8)
                for p in pieces
            ]
        )
    return out


def split_stack_v5(
    d: dict[str, torch.Tensor],
    nparts: int,
    *,
    codebook: str = "gauss_lm_i8",
    rot_in: int = 128,
    rot_out: int = 1,
    col_seed: int = SEED_COL,
    row_seed: int = SEED_ROW,
    col_off: int = 0,
    row_off: int = 0,
) -> list[list[HI2V5Tensor]]:
    """Inverse of :func:`build_stack_v5`."""
    po = d[STACK_MARK_V5].to(torch.int64)
    if (po.numel() - 1) % nparts:
        raise ValueError(
            f"part_off length {po.numel()} incompatible with nparts={nparts}"
        )
    e_count = (po.numel() - 1) // nparts
    bo = d["block_off"].to(torch.int64)
    bn = d["block_nbits"]
    r_tot = int(po[-1])
    if r_tot % ROW_GROUP_V5 or bn.numel() != r_tot // ROW_GROUP_V5:
        raise ValueError("stacked block_nbits incompatible with part_off rows")
    nb0 = int(bn[0])
    br0 = min(ROW_GROUP_V5, int(po[1] - po[0]))
    k = ((int(bo[1] - bo[0]) // br0) * 32) // nb0
    has_cs = "col_scale" in d
    if has_cs and d["col_scale"].shape != (e_count, k):
        raise ValueError(
            f"col_scale shape {tuple(d['col_scale'].shape)}, expected {(e_count, k)}"
        )
    cb_bits = [nb for nb in QUANT_NBITS_V5 if f"cb{nb}_i8" in d]
    for nb in cb_bits:
        expected_cb_shape = (e_count * nparts, 1 << nb)
        if d[f"cb{nb}_i8"].shape != expected_cb_shape:
            raise ValueError(
                f"cb{nb}_i8 shape {tuple(d[f'cb{nb}_i8'].shape)}, expected {expected_cb_shape}"
            )
    out: list[list[HI2V5Tensor]] = []
    idx = 0
    for e in range(e_count):
        parts = []
        cs = d["col_scale"][e].clone() if has_cs else None
        for _ in range(nparts):
            r0, r1 = int(po[idx]), int(po[idx + 1])
            if r0 % ROW_GROUP_V5 or r1 % ROW_GROUP_V5:
                raise ValueError("part_off bounds must be multiples of ROW_GROUP_V5=64")
            b0, b1 = r0 // ROW_GROUP_V5, r1 // ROW_GROUP_V5
            cbt = (
                {nb: d[f"cb{nb}_i8"][idx].to(torch.int8).clone() for nb in cb_bits}
                if cb_bits
                else None
            )
            idx += 1
            w0, w1 = int(bo[b0]), int(bo[b1])
            parts.append(
                HI2V5Tensor(
                    codes=d["codes"][w0:w1].clone(),
                    block_off=(bo[b0 : b1 + 1] - w0).to(torch.int32),
                    block_nbits=bn[b0:b1].clone(),
                    row_scale=d["row_scale"][r0:r1].clone(),
                    shape=(r1 - r0, k),
                    codebook=codebook,
                    rot_in=rot_in,
                    rot_out=rot_out,
                    col_seed=col_seed,
                    row_seed=row_seed,
                    col_off=col_off,
                    row_off=row_off,
                    col_scale=None if cs is None else cs.clone(),
                    codebook_tables=cbt,
                )
            )
        out.append(parts)
    return out


def row_bits_v5(nbits: int, k: int) -> float:
    """Modeled code + ``fp32`` row-scale bits for one row of length ``k``."""
    return float(nbits * k + 32)


def tensor_bpw_v5(t: HI2V5Tensor) -> float:
    """Exact stored bits per logical weight (including ``block_off``, ``block_nbits``, ``row_scale``, etc.)."""
    return (8.0 * tensor_nbytes_v5(t)) / max(t.shape[0] * t.shape[1], 1)


def tensor_nbytes_v5(t: HI2V5Tensor) -> int:
    """Serialized bytes across all stored ``hi2v5_*`` tensors."""
    total = sum(getattr(t, f).numel() * getattr(t, f).element_size() for f in FIELDS_V5)
    if t.col_scale is not None:
        total += t.col_scale.numel() * t.col_scale.element_size()
    if t.codebook_tables:
        total += sum(
            cb.numel() * cb.element_size() for cb in t.codebook_tables.values()
        )
    return int(total)


# ---------------------------------------------------------------------------
# Unrotated row lookup tables (int8row / packedrow) — Spec §2.6
# ---------------------------------------------------------------------------


@dataclass
class HI2V5RowTable:
    """Unrotated ``int8row`` or ``packedrow`` lookup table container."""

    mode: str  # "int8row" | "packedrow"
    shape: tuple[int, int]  # (R, d)
    row_scale: torch.Tensor  # float16[R] (int8row) or float32[R] (packedrow)
    row_i8: torch.Tensor | None = None  # int8[R, d] for int8row
    row_codes: torch.Tensor | None = None  # int32[R * words_per_row] for packedrow
    row_nbits: torch.Tensor | None = None  # uint8[R] for packedrow
    codebook: str = "gauss_lm_i8"
    codebook_tables: dict[int, torch.Tensor] | None = None


def quantize_row_table_int8_v5(w: torch.Tensor) -> HI2V5RowTable:
    """Quantize a 2-D lookup table ``w[R, d]`` into unrotated ``int8row`` (spec §2.6)."""
    if w.ndim != 2:
        raise ValueError(f"expected 2-D table, got shape {tuple(w.shape)}")
    r, d = w.shape
    wf = w.detach().float()
    amax = wf.abs().amax(dim=-1)
    raw_sc = amax / 127.0
    underflow = (~torch.isfinite(raw_sc)) | (raw_sc < _FP16_MIN_NORMAL)
    sc16 = (
        torch.where(
            underflow,
            torch.full_like(raw_sc, _FP16_MIN_NORMAL),
            raw_sc,
        )
        .clamp_max(65504.0)
        .to(torch.float16)
    )
    scf = sc16.float().unsqueeze(-1)
    q = (wf / scf).round().clamp(-127, 127).to(torch.int8)
    q = torch.where(underflow.unsqueeze(-1), torch.zeros_like(q), q)
    return HI2V5RowTable(
        mode="int8row",
        shape=(r, d),
        row_scale=sc16.cpu(),
        row_i8=q.cpu(),
    )


def quantize_row_table_packed_v5(
    w: torch.Tensor,
    *,
    nbits: int = 4,
    codebook: str = "gauss_lm_i8",
    ls_steps: int = 2,
) -> HI2V5RowTable:
    """Quantize a 2-D lookup table ``w[R, d]`` (``d % 32 == 0``) into ``packedrow``."""
    if w.ndim != 2:
        raise ValueError(f"expected 2-D table, got shape {tuple(w.shape)}")
    if nbits not in QUANT_NBITS_V5:
        raise ValueError(f"packedrow nbits must be in {QUANT_NBITS_V5}, got {nbits}")
    if codebook not in CODEBOOKS_V5:
        raise ValueError(f"codebook must be in {CODEBOOKS_V5}, got {codebook!r}")
    r, d = w.shape
    if d % 32:
        raise ValueError(f"packedrow requires d % 32 == 0, got d={d}")
    wf = w.detach().float()
    cb = codebook_i8_v5(nbits, codebook, wf.device).float()
    bounds = 0.5 * (cb[:-1] + cb[1:])
    sc = (wf.pow(2).mean(dim=-1).sqrt() * (GAUSS_LM_MAX_ABS[nbits] / 127.0)).clamp_min(
        0.0
    )
    idx = torch.bucketize(wf / sc.clamp_min(1e-30).unsqueeze(-1), bounds)
    c = cb[idx]
    for _ in range(ls_steps):
        den = (c * c).sum(-1)
        sc_new = torch.where(den > 1e-30, (wf * c).sum(-1) / den.clamp_min(1e-30), sc)
        sc = torch.where(sc_new > 0, sc_new, sc)
        idx = torch.bucketize(wf / sc.clamp_min(1e-30).unsqueeze(-1), bounds)
        c = cb[idx]
    zero_row = sc <= 0
    idx = torch.where(zero_row.unsqueeze(-1), torch.zeros_like(idx), idx)
    sc = torch.where(zero_row, torch.zeros_like(sc), sc).to(torch.float32)
    packed = pack_codes_v5(idx.to(torch.uint8), nbits).reshape(-1)
    return HI2V5RowTable(
        mode="packedrow",
        shape=(r, d),
        row_scale=sc.cpu(),
        row_codes=packed.cpu(),
        row_nbits=torch.full((r,), nbits, dtype=torch.uint8),
        codebook=codebook,
    )


def dequantize_row_table_v5(t: HI2V5RowTable, device=None) -> torch.Tensor:
    """Reconstruct full 2-D row table in ``float32``."""
    dev = torch.device(device) if device is not None else t.row_scale.device
    if t.mode == "int8row":
        assert t.row_i8 is not None
        return t.row_i8.to(dev).float() * t.row_scale.to(dev).float().unsqueeze(-1)
    if t.mode == "packedrow":
        assert t.row_codes is not None and t.row_nbits is not None
        r, d = t.shape
        out = torch.zeros((r, d), dtype=torch.float32, device=dev)
        nb_t = t.row_nbits.to(torch.int64).cpu()
        widths = sorted(set(nb_t.tolist()))
        rc = t.row_codes.to(dev)
        rs = t.row_scale.to(dev).float()
        if len(widths) == 1:
            nb = widths[0]
            wr = row_words_v5(d, nb)
            codes = unpack_codes_v5(rc.reshape(r, wr), nb).to(torch.int64)
            cb = (
                t.codebook_tables[nb].to(dev, dtype=torch.float32)
                if (t.codebook_tables and nb in t.codebook_tables)
                else codebook_i8_v5(nb, t.codebook, dev).float()
            )
            return cb[codes] * rs.unsqueeze(-1)
        off = 0
        for row_i, nb in enumerate(nb_t.tolist()):
            wr = row_words_v5(d, nb)
            codes = unpack_codes_v5(rc[off : off + wr].unsqueeze(0), nb).to(
                torch.int64
            )[0]
            cb = (
                t.codebook_tables[nb].to(dev, dtype=torch.float32)
                if (t.codebook_tables and nb in t.codebook_tables)
                else codebook_i8_v5(nb, t.codebook, dev).float()
            )
            out[row_i] = cb[codes] * rs[row_i]
            off += wr
        return out
    raise ValueError(f"unsupported row table mode {t.mode!r}")


def gather_row_table_v5(t: HI2V5RowTable, indices: torch.Tensor) -> torch.Tensor:
    """Decode only the rows selected by ``indices`` (runtime gather semantics)."""
    idx = indices.reshape(-1).to(t.row_scale.device, dtype=torch.int64)
    if t.mode == "int8row":
        assert t.row_i8 is not None
        gathered = t.row_i8[idx].float() * t.row_scale[idx].float().unsqueeze(-1)
        return gathered.reshape(*indices.shape, t.shape[1])
    if t.mode == "packedrow":
        assert t.row_codes is not None and t.row_nbits is not None
        r, d = t.shape
        nb_all = t.row_nbits.to(torch.int64)
        widths = sorted(set(nb_all.tolist()))
        if len(widths) == 1:
            nb = widths[0]
            wr = row_words_v5(d, nb)
            codes = unpack_codes_v5(t.row_codes.reshape(r, wr)[idx], nb).to(torch.int64)
            cb = (
                t.codebook_tables[nb].to(idx.device, dtype=torch.float32)
                if (t.codebook_tables and nb in t.codebook_tables)
                else codebook_i8_v5(nb, t.codebook, idx.device).float()
            )
            out = cb[codes] * t.row_scale[idx].float().unsqueeze(-1)
            return out.reshape(*indices.shape, d)
        full = dequantize_row_table_v5(t)
        return full[idx].reshape(*indices.shape, d)
    raise ValueError(f"unsupported row table mode {t.mode!r}")


def to_row_table_tensors_v5(t: HI2V5RowTable, base: str) -> dict[str, torch.Tensor]:
    if t.mode == "int8row":
        assert t.row_i8 is not None
        return {
            f"{base}.{TENSOR_PREFIX_V5}row_i8": t.row_i8.to(torch.int8),
            f"{base}.{TENSOR_PREFIX_V5}row_scale": t.row_scale.to(torch.float16),
        }
    if t.mode == "packedrow":
        assert t.row_codes is not None and t.row_nbits is not None
        out: dict[str, torch.Tensor] = {
            f"{base}.{TENSOR_PREFIX_V5}row_codes": t.row_codes.to(torch.int32),
            f"{base}.{TENSOR_PREFIX_V5}row_nbits": t.row_nbits.to(torch.uint8),
            f"{base}.{TENSOR_PREFIX_V5}row_scale": t.row_scale.to(torch.float32),
        }
        if t.codebook_tables:
            for nb, cb in sorted(t.codebook_tables.items()):
                out[f"{base}.{TENSOR_PREFIX_V5}cb{int(nb)}_i8"] = cb.to(torch.int8)
        return out
    raise ValueError(f"unsupported row table mode {t.mode!r}")


def from_row_table_tensors_v5(
    d: dict[str, torch.Tensor], base: str, *, codebook: str = "gauss_lm_i8"
) -> HI2V5RowTable:
    i8_k = f"{base}.{TENSOR_PREFIX_V5}row_i8"
    sc_k = f"{base}.{TENSOR_PREFIX_V5}row_scale"
    rc_k = f"{base}.{TENSOR_PREFIX_V5}row_codes"
    rnb_k = f"{base}.{TENSOR_PREFIX_V5}row_nbits"
    if i8_k in d:
        ri8 = d[i8_k]
        rsc = d[sc_k]
        if ri8.ndim != 2 or ri8.dtype != torch.int8:
            raise ValueError(f"{i8_k}: expected 2-D int8")
        if rsc.shape != (ri8.shape[0],) or rsc.dtype != torch.float16:
            raise ValueError(f"{sc_k}: expected float16[{(ri8.shape[0],)}]")
        if bool((ri8 < -127).any()):
            raise ValueError(f"{i8_k}: contains -128 (forbidden by int8row spec)")
        if not bool(torch.isfinite(rsc).all()) or bool((rsc <= 0).any()):
            raise ValueError(f"{sc_k}: row_scale must be strictly positive finite fp16")
        return HI2V5RowTable(
            mode="int8row",
            shape=(int(ri8.shape[0]), int(ri8.shape[1])),
            row_scale=rsc,
            row_i8=ri8,
        )
    if rc_k in d:
        rc = d[rc_k]
        rnb = d[rnb_k]
        rsc = d[sc_k]
        r = int(rnb.numel())
        if r == 0 or rsc.shape != (r,):
            raise ValueError(f"{base}: invalid packedrow metadata")
        nb_set = set(rnb.to(torch.int64).tolist())
        if not nb_set.issubset(set(QUANT_NBITS_V5)):
            raise ValueError(f"{base}: packedrow nbits must be in {QUANT_NBITS_V5}")
        if len(nb_set) == 1:
            nb0 = next(iter(nb_set))
            if rc.numel() % r:
                raise ValueError(f"{rc_k}: length not divisible by R={r}")
            wr = rc.numel() // r
            d_dim = (wr * 32) // nb0
        else:
            unit_sum = sum(row_words_v5(32, int(nb)) for nb in rnb.tolist())
            if unit_sum == 0 or rc.numel() % unit_sum:
                raise ValueError(f"{rc_k}: incompatible heterogeneous row_codes length")
            d_dim = 32 * (rc.numel() // unit_sum)
        cbt: dict[int, torch.Tensor] = {}
        for nb_c in QUANT_NBITS_V5:
            ck = f"{base}.{TENSOR_PREFIX_V5}cb{nb_c}_i8"
            if ck in d:
                cbt[nb_c] = d[ck].to(torch.int8)
        return HI2V5RowTable(
            mode="packedrow",
            shape=(r, d_dim),
            row_scale=rsc.to(torch.float32),
            row_codes=rc.to(torch.int32),
            row_nbits=rnb.to(torch.uint8),
            codebook=codebook,
            codebook_tables=cbt or None,
        )
    raise ValueError(f"{base}: missing int8row or packedrow fields")


def quantize_row_table_stream_v5(
    src_path: Path,
    key: str,
    *,
    mode: str = "int8row",
    nbits: int = 4,
    chunk_rows: int = 1_048_576,
    device: str | torch.device = "cpu",
) -> tuple[dict[str, torch.Tensor], dict]:
    """Stream-quantize a large 2-D embedding/PLE table into ``int8row`` or ``packedrow``."""
    import torch.nn.functional as F
    from safetensors import safe_open

    from .executor import activate

    if mode not in ("int8row", "packedrow"):
        raise ValueError(f"mode must be 'int8row' or 'packedrow', got {mode!r}")
    dev = torch.device(device)
    activate(dev)
    base = key.removesuffix(".weight")
    with safe_open(src_path, framework="pt", device="cpu") as f:
        sl = f.get_slice(key)
        shape = tuple(int(dim) for dim in sl.get_shape())
        if len(shape) != 2:
            raise ValueError(f"{key}: expected 2-D tensor, got shape {shape}")
        n, d = shape
        if mode == "int8row":
            q_full = torch.empty((n, d), dtype=torch.int8, device="cpu")
            sc_full = torch.empty((n,), dtype=torch.float16, device="cpu")
        else:
            wr = row_words_v5(d, nbits)
            rc_full = torch.empty((n * wr,), dtype=torch.int32, device="cpu")
            sc_full = torch.empty((n,), dtype=torch.float32, device="cpu")

        err_sq = 0.0
        ref_sq = 0.0
        min_cos = 1.0
        max_row_nmse = 0.0
        with torch.no_grad():
            for s0 in range(0, n, chunk_rows):
                s1 = min(n, s0 + chunk_rows)
                row = sl[s0:s1].to(dev, dtype=torch.float32)
                if mode == "int8row":
                    tbl = quantize_row_table_int8_v5(row)
                    assert tbl.row_i8 is not None
                    q_full[s0:s1].copy_(tbl.row_i8)
                    sc_full[s0:s1].copy_(tbl.row_scale)
                    deq = tbl.row_i8.to(dev, dtype=torch.float32) * tbl.row_scale.to(
                        dev, dtype=torch.float32
                    ).unsqueeze(-1)
                else:
                    tbl = quantize_row_table_packed_v5(row, nbits=nbits)
                    assert tbl.row_codes is not None
                    rc_full[s0 * wr : s1 * wr].copy_(tbl.row_codes)
                    sc_full[s0:s1].copy_(tbl.row_scale)
                    deq = dequantize_row_table_v5(tbl, dev)

                diff_sq = (row - deq).pow(2).sum(dim=-1)
                row_sq = row.pow(2).sum(dim=-1)
                err_sq += float(diff_sq.sum().item())
                ref_sq += float(row_sq.sum().item())
                zero_row = row_sq == 0
                r_nmse = torch.where(
                    zero_row,
                    torch.zeros_like(diff_sq),
                    diff_sq / row_sq.clamp_min(1e-30),
                )
                if r_nmse.numel():
                    max_row_nmse = max(max_row_nmse, float(r_nmse.max().item()))
                cos_c = torch.where(
                    zero_row,
                    torch.ones_like(diff_sq),
                    F.cosine_similarity(row, deq, dim=-1),
                )
                if cos_c.numel():
                    min_cos = min(min_cos, float(cos_c.min().item()))
                del row, deq, diff_sq, row_sq, r_nmse, cos_c

    if dev.type == "cuda":
        with torch.cuda.device(dev):
            torch.cuda.empty_cache()

    if mode == "int8row":
        out_tbl = HI2V5RowTable(
            mode="int8row", shape=shape, row_scale=sc_full, row_i8=q_full
        )
    else:
        out_tbl = HI2V5RowTable(
            mode="packedrow",
            shape=shape,
            row_scale=sc_full,
            row_codes=rc_full,
            row_nbits=torch.full((n,), nbits, dtype=torch.uint8),
        )
    tensors = to_row_table_tensors_v5(out_tbl, base)
    nbytes = sum(int(t.numel() * t.element_size()) for t in tensors.values())
    metrics = {
        "key": key,
        "base": base,
        "mode": mode,
        "shape": list(shape),
        "nmse": err_sq / max(ref_sq, 1e-30),
        "max_row_nmse": max_row_nmse,
        "min_cosine": min_cos,
        "bytes": nbytes,
        "bpw": (8.0 * nbytes) / max(n * d, 1),
    }
    return tensors, metrics


# ---------------------------------------------------------------------------
# Checkpoint reader
# ---------------------------------------------------------------------------


def _read_v5_fields(f, base: str, keys: set[str]) -> dict[str, torch.Tensor]:
    out = {fld: f.get_tensor(f"{base}.{TENSOR_PREFIX_V5}{fld}") for fld in FIELDS_V5}
    for opt in (
        STACK_MARK_V5,
        "col_scale",
        *(f"cb{nb}_i8" for nb in QUANT_NBITS_V5),
    ):
        key = f"{base}.{TENSOR_PREFIX_V5}{opt}"
        if key in keys:
            out[opt] = f.get_tensor(key)
    return out


class HI2V5Checkpoint:
    """Read access to HI2 v5.0 single, stacked MoE, and row-table checkpoints."""

    def __init__(self, d):
        import json

        from .checkpoint import weight_map

        self.dir = Path(d)
        self.wmap = weight_map(self.dir)
        cfg_path = self.dir / "config.json"
        qc = (
            json.loads(cfg_path.read_text()).get("quantization_config", {})
            if cfg_path.exists()
            else {}
        )
        self.qc = qc
        self.codebook = str(qc.get("codebook", "gauss_lm_i8"))
        self.rot_in = int(qc.get("rot_in", 128))
        self.rot_out = int(qc.get("rot_out", 1))
        self.col_seed = int(qc.get("col_seed", SEED_COL))
        self.row_seed = int(qc.get("row_seed", SEED_ROW))
        self.col_off = int(qc.get("col_off", 0))
        self.row_off = int(qc.get("row_off", 0))
        self.layer_overrides: dict[str, dict] = dict(qc.get("layer_overrides", {}))
        self.groups = {
            **GROUPS_V5,
            **{g: tuple(p) for g, p in qc.get("moe_stacks", {}).items()},
        }
        mark = f".{TENSOR_PREFIX_V5}{STACK_MARK_V5}"
        codes_sfx = f".{TENSOR_PREFIX_V5}codes"
        row_i8_sfx = f".{TENSOR_PREFIX_V5}row_i8"
        row_codes_sfx = f".{TENSOR_PREFIX_V5}row_codes"

        self.stacked = sorted(
            n.removesuffix(mark) for n in self.wmap if n.endswith(mark)
        )
        st_set = set(self.stacked)
        self.single = sorted(
            b
            for b in (
                n.removesuffix(codes_sfx) for n in self.wmap if n.endswith(codes_sfx)
            )
            if b not in st_set
        )
        self.row_tables = sorted(
            {n.removesuffix(row_i8_sfx) for n in self.wmap if n.endswith(row_i8_sfx)}
            | {
                n.removesuffix(row_codes_sfx)
                for n in self.wmap
                if n.endswith(row_codes_sfx)
            }
        )
        self._handles: dict[str, object] = {}
        self._keys: dict[str, set[str]] = {}
        self._cache: dict[str, list[list[HI2V5Tensor]]] = {}

    def close(self) -> None:
        self._handles.clear()
        self._keys.clear()
        self._cache.clear()

    def __enter__(self) -> HI2V5Checkpoint:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def _overrides_for(self, base: str) -> tuple[int, int]:
        ov = (
            self.layer_overrides.get(base)
            or self.layer_overrides.get(f"{base}.weight")
            or {}
        )
        return int(ov.get("rot_in", self.rot_in)), int(ov.get("rot_out", self.rot_out))

    def parts(self, stack: str) -> tuple[str, ...]:
        return self.groups[stack.rpartition(".")[2]]

    def shard(self, base: str) -> str:
        for sfx in ("codes", "row_i8", "row_codes"):
            key = f"{base}.{TENSOR_PREFIX_V5}{sfx}"
            if key in self.wmap:
                return self.wmap[key]
        raise KeyError(base)

    def _open(self, shard: str):
        from safetensors import safe_open

        f = self._handles.get(shard)
        if f is None:
            f = self._handles[shard] = safe_open(self.dir / shard, "pt")
            self._keys[shard] = set(f.keys())
        return f, self._keys[shard]

    def members(self, stack: str) -> list[list[HI2V5Tensor]]:
        if stack in self._cache:
            return self._cache[stack]
        shard = self.shard(stack)
        f, keys = self._open(shard)
        ri, ro = self._overrides_for(stack)
        out = split_stack_v5(
            _read_v5_fields(f, stack, keys),
            len(self.parts(stack)),
            codebook=self.codebook,
            rot_in=ri,
            rot_out=ro,
            col_seed=self.col_seed,
            row_seed=self.row_seed,
            col_off=self.col_off,
            row_off=self.row_off,
        )
        if len(self._cache) >= 4:
            self._cache.pop(next(iter(self._cache)))
        self._cache[stack] = out
        return out

    def get(self, base: str) -> HI2V5Tensor:
        from .moe import expert_parts

        if base in self.single:
            shard = self.shard(base)
            f, keys = self._open(shard)
            prefix = f"{base}.{TENSOR_PREFIX_V5}"
            raw = {f"{prefix}{k}": v for k, v in _read_v5_fields(f, base, keys).items()}
            ri, ro = self._overrides_for(base)
            return from_tensors_v5(
                raw,
                base,
                codebook=self.codebook,
                rot_in=ri,
                rot_out=ro,
                col_seed=self.col_seed,
                row_seed=self.row_seed,
                col_off=self.col_off,
                row_off=self.row_off,
            )
        p = expert_parts(base)
        if p is not None and p[2] in PART_GROUP_V5:
            g, idx = PART_GROUP_V5[p[2]]
            stack = f"{p[0]}.{g}"
            if stack in self.stacked:
                return self.members(stack)[p[1]][idx]
        raise KeyError(base)

    def get_row_table(self, base: str) -> HI2V5RowTable:
        if base not in self.row_tables:
            raise KeyError(base)
        shard = self.shard(base)
        f, keys = self._open(shard)
        prefix = f"{base}.{TENSOR_PREFIX_V5}"
        raw = {}
        for fld in (
            "row_i8",
            "row_codes",
            "row_nbits",
            "row_scale",
            "cb2_i8",
            "cb3_i8",
            "cb4_i8",
        ):
            k = f"{prefix}{fld}"
            if k in keys:
                raw[k] = f.get_tensor(k)
        return from_row_table_tensors_v5(raw, base, codebook=self.codebook)

    def logical(self) -> list[str]:
        """All logical linear base names across single and stacked entries."""
        from safetensors import safe_open

        names = list(self.single)
        for s in self.stacked:
            parts = self.parts(s)
            with safe_open(self.dir / self.shard(s), "pt") as f:
                n = f.get_slice(f"{s}.{TENSOR_PREFIX_V5}part_off").get_shape()[0]
            pre = s.rpartition(".")[0]
            for e in range((n - 1) // len(parts)):
                for p in parts:
                    names.append(f"{pre}.{e}.{p}")
        return sorted(names)
