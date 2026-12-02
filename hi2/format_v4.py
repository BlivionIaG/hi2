# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the hi2 project
"""HadamardINT2-FP16 v4.0: storage format, decode, and reference semantics.

Credits & Attribution:
    The 128-wide randomized Walsh-Hadamard transform (Knuth multiplicative-hash
    signs ``SEED_COL = 0x12345678`` keyed by global column offset), coarse-scale
    metadata elimination after FWHT-128 Gaussianisation, and wave32 zero-LDS
    butterfly mapping are inspired by Ash (``ashhart``) and the TFQ project
    (https://github.com/ashhart/TFQ, Apache-2.0).

    HI2 v4.0 adapts those concepts to RDNA2 (``gfx1030``) with HI2's own
    additions: input-side-only 1D FWHT-128 (zero ``unrot_output`` before SwiGLU),
    a single ``fp16`` scale per row hoisted out of the inner K-loop, ``2+1``
    split INT3 alongside mixed per-row 2/3/4-bit global allocation, optional
    ``col_scale`` smoothing, and Hessian-aware GPTQ / QAD compatibility.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from .transform import SEED_COL, TILE, gauss_levels, rot_activation, unrot_1d

GROUPS = {
    "gate_up": ("gate_proj", "up_proj"),
    "down": ("down_proj",),
    "w13": ("w1", "w3"),
    "w2": ("w2",),
}
PART_GROUP = {p: (g, i) for g, parts in GROUPS.items() for i, p in enumerate(parts)}


def pack_codes(codes: torch.Tensor, nbits: int) -> torch.Tensor:
    """``[..., n]`` codes -> ``[..., n * nbits / 32]`` int32, LSB-first."""
    per_word = 32 // nbits
    n = codes.shape[-1]
    if n % per_word:
        raise ValueError(f"{n} codes is not a multiple of {per_word}")
    if int(codes.max()) >= 2**nbits or int(codes.min()) < 0:
        raise ValueError("code outside the ladder")
    c = codes.to(torch.int64).reshape(*codes.shape[:-1], n // per_word, per_word)
    word = torch.zeros(c.shape[:-1], dtype=torch.int64, device=codes.device)
    for i in range(per_word):
        word |= c[..., i] << (nbits * i)
    return torch.where(word >= 2**31, word - 2**32, word).to(torch.int32)


def unpack_codes(words: torch.Tensor, nbits: int) -> torch.Tensor:
    per_word = 32 // nbits
    w = words.to(torch.int64) & 0xFFFFFFFF
    mask = (1 << nbits) - 1
    c = torch.stack([(w >> (nbits * i)) & mask for i in range(per_word)], dim=-1)
    return c.reshape(*words.shape[:-1], -1)


SPEC_VERSION_V4 = "4.0"
FORMAT_VERSION_V41 = "4.1"
SUPPORTED_V4_VERSIONS = (SPEC_VERSION_V4, FORMAT_VERSION_V41)
QUANT_METHOD_V4 = "hi2"
QUANT_METHOD_V4_ALIASES = ("rdna_hint_flex_v4",)
QUANT_METHOD_V4_NAMES = (QUANT_METHOD_V4, *QUANT_METHOD_V4_ALIASES)
SUPPORTED_NBITS = (2, 3, 4)
CODEBOOKS = ("gauss_lm", "uniform_sym")
# Max's MSE-optimal symmetric uniform step sizes for N(0, 1) at 2, 3, 4 bits.
UNIFORM_DELTA = {2: 0.9957, 3: 0.5860, 4: 0.3352}
FIELDS_V4 = ("codes", "code_off", "row_scale", "row_nbits")
TENSOR_PREFIX_V4 = "hi2v4_"
STACK_MARK_V4 = "part_off"
INT32_MAX = 2**31 - 1


def codebook_fp16(
    nbits: int, kind: str = "gauss_lm", device: torch.device | str = "cpu"
) -> torch.Tensor:
    """1-D ``fp16[2**nbits]`` codebook levels in ascending order."""
    if nbits not in SUPPORTED_NBITS:
        raise ValueError(f"nbits must be in {SUPPORTED_NBITS}, got {nbits}")
    if kind not in CODEBOOKS:
        raise ValueError(f"codebook must be in {CODEBOOKS}, got {kind!r}")
    if kind == "gauss_lm":
        return gauss_levels(nbits).to(dtype=torch.float16, device=device)
    k = 1 << nbits
    grid = (torch.arange(k, dtype=torch.float64) - (k - 1) / 2.0) * UNIFORM_DELTA[nbits]
    return grid.to(dtype=torch.float16, device=device)


def codebook_mag_fp16(
    nbits: int, kind: str = "gauss_lm", device: torch.device | str = "cpu"
) -> torch.Tensor:
    """Positive half of :func:`codebook_fp16` in ascending magnitude order (``2**(nbits-1)`` fp16s)."""
    return codebook_fp16(nbits, kind=kind, device=device)[1 << (nbits - 1) :]


def effective_codebook_fp16(
    t: HI2V4Tensor, nbits: int, device: torch.device | str | None = None
) -> torch.Tensor:
    """Return per-tensor ``fp16`` codebook if overridden on ``t``, else the global preset."""
    if t.codebook_tables is not None and int(nbits) in t.codebook_tables:
        cb = t.codebook_tables[int(nbits)].to(dtype=torch.float16)
        return cb.to(device) if device is not None else cb
    return codebook_fp16(nbits, kind=t.codebook, device=device or "cpu")


def row_words_v4(k: int, nbits: int) -> int:
    """Number of ``int32`` words required for one row of length ``k`` at ``nbits``."""
    if nbits not in SUPPORTED_NBITS:
        raise ValueError(f"nbits must be in {SUPPORTED_NBITS}, got {nbits}")
    if k % 32:
        raise ValueError(f"K={k} must be a multiple of 32")
    return (k * nbits) // 32


def pack_codes_v4(codes: torch.Tensor, nbits: int) -> torch.Tensor:
    """Pack ``[..., n]`` ascending logical codes into ``int32`` words.

    ``nbits`` in ``{2, 4}`` pack LSB-first. ``nbits == 3`` uses ``2+1`` split
    sign-magnitude packing per 32 weights: ``w0`` holds 2-bit magnitudes ``0..3``
    for weights ``0..15``, ``w1`` for ``16..31``, and ``w2`` holds IEEE-754 sign
    bits (``1`` = negative for logical codes ``0..3``, ``0`` = positive for ``4..7``).
    """
    if nbits in (2, 4):
        return pack_codes(codes, nbits)
    if nbits != 3:
        raise ValueError(f"nbits must be in {SUPPORTED_NBITS}, got {nbits}")
    n = codes.shape[-1]
    if n % 32:
        raise ValueError(f"{n} codes is not a multiple of 32 for 3-bit packing")
    if int(codes.max()) >= 8 or int(codes.min()) < 0:
        raise ValueError("3-bit code outside [0, 7]")
    g = n // 32
    c = codes.to(torch.int64).reshape(*codes.shape[:-1], g, 32)
    neg = c < 4
    sign = neg.to(torch.int64)
    mag = torch.where(neg, 3 - c, c - 4)
    w0 = pack_codes(mag[..., :16], 2)[..., 0]
    w1 = pack_codes(mag[..., 16:], 2)[..., 0]
    shifts = torch.arange(32, dtype=torch.int64, device=codes.device)
    word2 = (sign << shifts).sum(dim=-1)
    w2 = torch.where(word2 >= (1 << 31), word2 - (1 << 32), word2).to(torch.int32)
    return torch.stack([w0, w1, w2], dim=-1).reshape(*codes.shape[:-1], g * 3)


def unpack_codes_v4(words: torch.Tensor, nbits: int) -> torch.Tensor:
    """Inverse of :func:`pack_codes_v4`, returning ascending logical codes."""
    if nbits in (2, 4):
        return unpack_codes(words, nbits)
    if nbits != 3:
        raise ValueError(f"nbits must be in {SUPPORTED_NBITS}, got {nbits}")
    nw = words.shape[-1]
    if nw % 3:
        raise ValueError(f"{nw} words is not a multiple of 3 for 3-bit unpacking")
    g = nw // 3
    grp = words.reshape(*words.shape[:-1], g, 3)
    mag0 = unpack_codes(grp[..., 0:1], 2)
    mag1 = unpack_codes(grp[..., 1:2], 2)
    mag = torch.cat([mag0, mag1], dim=-1)
    w2 = grp[..., 2].to(torch.int64) & 0xFFFFFFFF
    shifts = torch.arange(32, dtype=torch.int64, device=words.device)
    sign = ((w2.unsqueeze(-1) >> shifts) & 0x1).bool()
    return torch.where(sign, 3 - mag, 4 + mag).reshape(*words.shape[:-1], g * 32)


@dataclass
class HI2V4Tensor:
    """Flat per-tensor buffers of HI2 v4.0 (CPU tensors)."""

    codes: torch.Tensor  # int32 [sum words_per_row]
    code_off: torch.Tensor  # int32 [R+1]
    row_scale: torch.Tensor  # float16 [R]
    row_nbits: torch.Tensor  # uint8 [R]
    shape: tuple[int, int]
    codebook: str = "gauss_lm"
    col_seed: int = SEED_COL
    col_off: int = 0
    col_scale: torch.Tensor | None = None  # optional fp16 [K] smoothing vector
    codebook_tables: dict[int, torch.Tensor] | None = (
        None  # optional per-tensor fp16[2**nbits]
    )


def _normalize_codebook_tables(
    codebook_tables: dict[int, torch.Tensor] | None,
) -> dict[int, torch.Tensor] | None:
    if not codebook_tables:
        return None
    out: dict[int, torch.Tensor] = {}
    for nb, cb in codebook_tables.items():
        nbi = int(nb)
        if nbi not in SUPPORTED_NBITS:
            raise ValueError(f"codebook_tables key {nbi} must be in {SUPPORTED_NBITS}")
        if cb.shape != (1 << nbi,):
            raise ValueError(
                f"codebook_tables[{nbi}] shape {tuple(cb.shape)} != ({1 << nbi},)"
            )
        out[nbi] = cb.detach().to(torch.float16).cpu().clone()
    return out or None


def assemble_v4(
    pieces: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    row_nbits: torch.Tensor,
    k: int,
    codebook: str = "gauss_lm",
    col_scale: torch.Tensor | None = None,
    col_seed: int = SEED_COL,
    col_off: int = 0,
    stager=None,
    codebook_tables: dict[int, torch.Tensor] | None = None,
) -> HI2V4Tensor:
    """Build flat HI2 v4.0 buffers from ``(rows, codes[r, K] uint8, row_scale[r] fp16)`` pieces."""
    if k % TILE:
        raise ValueError(f"K={k} must be a multiple of {TILE}")
    if codebook not in CODEBOOKS:
        raise ValueError(f"codebook must be in {CODEBOOKS}, got {codebook!r}")
    r = row_nbits.numel()
    nb = row_nbits.to(torch.int64)
    if not all(int(x) in SUPPORTED_NBITS for x in set(nb.tolist())):
        raise ValueError(f"row_nbits must only contain {SUPPORTED_NBITS}")
    dev = pieces[0][1].device if pieces else torch.device("cpu")
    words = (k * nb) // 32
    code_off = torch.zeros(r + 1, dtype=torch.int64)
    code_off[1:] = torch.cumsum(words, 0)
    if int(code_off[-1]) > INT32_MAX:
        raise ValueError(f"code_off total {int(code_off[-1])} exceeds int32")
    code_off_d = code_off.to(dev)
    codes = torch.zeros(int(code_off[-1]), dtype=torch.int32, device=dev)
    row_scale = torch.zeros(r, dtype=torch.float16, device=dev)
    for rows, c, rs in pieces:
        rows_c = rows.cpu()
        rows_d = rows.to(dev)
        nbits = int(nb[rows_c[0]])
        wr = row_words_v4(k, nbits)
        widx = code_off_d[rows_d].unsqueeze(1) + torch.arange(wr, device=dev)
        codes[widx.reshape(-1)] = pack_codes_v4(c.to(dev), nbits).reshape(-1)
        row_scale[rows_d] = rs.to(dev, dtype=torch.float16)
    to_host = stager.to_host if stager is not None else (lambda t: t.cpu())
    cs = None if col_scale is None else col_scale.to(torch.float16).cpu()
    return HI2V4Tensor(
        codes=to_host(codes),
        code_off=code_off.to(torch.int32),
        row_scale=to_host(row_scale),
        row_nbits=row_nbits.to(torch.uint8).cpu(),
        shape=(r, k),
        codebook=codebook,
        col_seed=col_seed,
        col_off=col_off,
        col_scale=cs,
        codebook_tables=_normalize_codebook_tables(codebook_tables),
    )


def _on_v4(t: HI2V4Tensor, device) -> HI2V4Tensor:
    if device is None:
        return t
    fields = {f: getattr(t, f).to(device) for f in FIELDS_V4}
    cs = None if t.col_scale is None else t.col_scale.to(device)
    cbt = (
        None
        if t.codebook_tables is None
        else {nb: cb.to(device) for nb, cb in t.codebook_tables.items()}
    )
    return HI2V4Tensor(
        **fields,
        shape=t.shape,
        codebook=t.codebook,
        col_seed=t.col_seed,
        col_off=t.col_off,
        col_scale=cs,
        codebook_tables=cbt,
    )


def dequantize_stored_v4(t: HI2V4Tensor, device=None) -> torch.Tensor:
    """``fp16`` reconstruction in the stored (``1D FWHT-128``) basis as float64 ``[R, K]``."""
    t = _on_v4(t, device)
    dev = t.codes.device
    r, k = t.shape
    out = torch.zeros(r, k, dtype=torch.float64, device=dev)
    nb = t.row_nbits.to(torch.int64)
    for nbits in sorted(set(nb.tolist())):
        rows = (nb == nbits).nonzero().flatten()
        if rows.numel() == 0:
            continue
        wr = row_words_v4(k, nbits)
        widx = t.code_off[rows].to(torch.int64).unsqueeze(1) + torch.arange(
            wr, device=dev
        )
        codes = unpack_codes_v4(t.codes[widx], nbits)
        cb = effective_codebook_fp16(t, nbits, dev).float()
        sc = t.row_scale[rows].float().unsqueeze(-1)
        vals = (sc * cb[codes]).to(torch.float16).double()
        out[rows] = vals
    return out


def dequantize_v4(t: HI2V4Tensor, device=None) -> torch.Tensor:
    """Reconstruction in the original basis: ``unrot_1d`` then divide by ``col_scale``."""
    w = unrot_1d(
        dequantize_stored_v4(t, device), col_seed=t.col_seed, col_off=t.col_off
    )
    if t.col_scale is not None:
        w = w / t.col_scale.to(w.device).double()
    return w


def reference_linear_v4(x: torch.Tensor, t: HI2V4Tensor) -> torch.Tensor:
    """``x[M, K] @ W.T`` in the v4 execution domain (no ``unrot_output``)."""
    xd = x.double()
    if t.col_scale is not None:
        xd = xd / t.col_scale.to(xd.device).double()
    return (
        rot_activation(xd, col_seed=t.col_seed, col_off=t.col_off)
        @ dequantize_stored_v4(t, xd.device).T
    )


def to_tensors_v4(t: HI2V4Tensor, base: str) -> dict[str, torch.Tensor]:
    out = {f"{base}.{TENSOR_PREFIX_V4}{f}": getattr(t, f) for f in FIELDS_V4}
    if t.col_scale is not None:
        out[f"{base}.{TENSOR_PREFIX_V4}col_scale"] = t.col_scale
    if t.codebook_tables:
        for nb, cb in sorted(t.codebook_tables.items()):
            out[f"{base}.{TENSOR_PREFIX_V4}cb{int(nb)}"] = cb.to(torch.float16)
    return out


def from_tensors_v4(
    d: dict[str, torch.Tensor],
    base: str,
    codebook: str = "gauss_lm",
    col_seed: int = SEED_COL,
    col_off: int = 0,
) -> HI2V4Tensor:
    g = {f: d[f"{base}.{TENSOR_PREFIX_V4}{f}"] for f in FIELDS_V4}
    r = g["row_nbits"].numel()
    if r == 0:
        raise ValueError(f"{base}: empty row_nbits")
    if g["code_off"].numel() != r + 1 or int(g["code_off"][0]) != 0:
        raise ValueError(f"{base}: invalid code_off")
    nb0 = int(g["row_nbits"][0])
    if nb0 not in SUPPORTED_NBITS:
        raise ValueError(f"{base}: unsupported nbits {nb0}")
    w0 = int(g["code_off"][1] - g["code_off"][0])
    k = (w0 * 32) // nb0
    if k <= 0 or k % TILE or (w0 * 32) % nb0:
        raise ValueError(f"{base}: inferred K={k} is not a positive multiple of {TILE}")
    diffs = (
        g["code_off"][1:].to(torch.int64) - g["code_off"][:-1].to(torch.int64)
    ).tolist()
    nbs = g["row_nbits"].to(torch.int64).tolist()
    for row_i, (dw, nb_i) in enumerate(zip(diffs, nbs)):
        if dw != row_words_v4(k, nb_i):
            raise ValueError(
                f"{base}: row {row_i} code_off stride {dw} != {row_words_v4(k, nb_i)}"
            )
    cbt: dict[int, torch.Tensor] = {}
    for nb_c in SUPPORTED_NBITS:
        key = f"{base}.{TENSOR_PREFIX_V4}cb{nb_c}"
        if key in d:
            cb = d[key].to(torch.float16)
            if cb.shape != (1 << nb_c,):
                raise ValueError(
                    f"{key}: shape {tuple(cb.shape)}, expected {(1 << nb_c,)}"
                )
            cbt[nb_c] = cb
    cs = d.get(f"{base}.{TENSOR_PREFIX_V4}col_scale")
    if cs is not None and cs.shape != (k,):
        raise ValueError(
            f"{base}.{TENSOR_PREFIX_V4}col_scale: shape {tuple(cs.shape)}, expected {(k,)}"
        )
    return HI2V4Tensor(
        **g,
        shape=(r, k),
        codebook=codebook,
        col_seed=col_seed,
        col_off=col_off,
        col_scale=cs,
        codebook_tables=cbt or None,
    )


def build_stack_v4(experts: list[list[HI2V4Tensor]]) -> dict[str, torch.Tensor]:
    """Stack ``experts[e][p]`` into concatenated v4 arrays with ``part_off``."""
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
            if (
                p.codebook != first.codebook
                or p.col_seed != first.col_seed
                or p.col_off != first.col_off
            ):
                raise ValueError(
                    f"expert {e}: inconsistent transform/codebook metadata"
                )
            if (p.col_scale is not None) != first_cs:
                raise ValueError("smoothing on for some experts only")
            if first_cs and not torch.equal(p.col_scale, parts[0].col_scale):
                raise ValueError(f"expert {e}: parts have different smoothing")
    pieces = [p for parts in experts for p in parts]
    bases, total = [], 0
    for p in pieces:
        o = p.code_off.to(torch.int64)
        if int(o[0]) != 0:
            raise ValueError("code_off does not start at 0")
        bases.append(o[:-1] + total)
        total += int(o[-1])
    if total > INT32_MAX:
        raise ValueError(f"code_off total {total} exceeds int32")
    out: dict[str, torch.Tensor] = {
        "codes": torch.cat([p.codes.reshape(-1) for p in pieces]),
        "code_off": torch.cat(bases + [torch.tensor([total])]).to(torch.int32),
        "row_scale": torch.cat([p.row_scale for p in pieces]),
        "row_nbits": torch.cat([p.row_nbits for p in pieces]),
        STACK_MARK_V4: torch.cumsum(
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
        out[f"cb{nb}"] = torch.stack(
            [
                effective_codebook_fp16(p, nb, device="cpu").to(torch.float16)
                for p in pieces
            ]
        )
    return out


def split_stack_v4(
    d: dict[str, torch.Tensor],
    nparts: int,
    codebook: str = "gauss_lm",
    col_seed: int = SEED_COL,
    col_off: int = 0,
) -> list[list[HI2V4Tensor]]:
    """Inverse of :func:`build_stack_v4`."""
    po = d[STACK_MARK_V4].to(torch.int64)
    if (po.numel() - 1) % nparts:
        raise ValueError(
            f"part_off length {po.numel()} incompatible with nparts={nparts}"
        )
    e_count = (po.numel() - 1) // nparts
    co = d["code_off"].to(torch.int64)
    nb0 = int(d["row_nbits"][0])
    k = (int(co[1] - co[0]) * 32) // nb0
    has_cs = "col_scale" in d
    if has_cs and d["col_scale"].shape != (e_count, k):
        raise ValueError(
            f"col_scale shape {tuple(d['col_scale'].shape)}, expected {(e_count, k)}"
        )
    cb_bits = [nb for nb in SUPPORTED_NBITS if f"cb{nb}" in d]
    for nb in cb_bits:
        expected_cb_shape = (e_count * nparts, 1 << nb)
        if d[f"cb{nb}"].shape != expected_cb_shape:
            raise ValueError(
                f"cb{nb} shape {tuple(d[f'cb{nb}'].shape)}, expected {expected_cb_shape}"
            )
    out: list[list[HI2V4Tensor]] = []
    idx = 0
    for e in range(e_count):
        parts = []
        cs = d["col_scale"][e].clone() if has_cs else None
        for _ in range(nparts):
            r0, r1 = int(po[idx]), int(po[idx + 1])
            cbt = (
                {nb: d[f"cb{nb}"][idx].to(torch.float16).clone() for nb in cb_bits}
                if cb_bits
                else None
            )
            idx += 1
            c0, c1 = int(co[r0]), int(co[r1])
            parts.append(
                HI2V4Tensor(
                    codes=d["codes"][c0:c1].clone(),
                    code_off=(co[r0 : r1 + 1] - c0).to(torch.int32),
                    row_scale=d["row_scale"][r0:r1].clone(),
                    row_nbits=d["row_nbits"][r0:r1].clone(),
                    shape=(r1 - r0, k),
                    codebook=codebook,
                    col_seed=col_seed,
                    col_off=col_off,
                    col_scale=None if cs is None else cs.clone(),
                    codebook_tables=cbt,
                )
            )
        out.append(parts)
    return out


def row_bits_v4(nbits: int, k: int) -> float:
    """Modeled code + row-scale bits for one row of length ``k``."""
    return float(nbits * k + 16)


def metadata_bits_v4(row_nbits: torch.Tensor) -> int:
    """``0`` if uniform width else ``ceil(log2(#widths))`` bits per row."""
    widths = len(set(row_nbits.tolist()))
    if widths <= 1:
        return 0
    return row_nbits.numel() * math.ceil(math.log2(widths))


def tensor_bpw_v4(t: HI2V4Tensor) -> float:
    """Modeled bits per weight: codes + ``16/K`` row scales + width flags + optional ``col_scale``."""
    r, k = t.shape
    nb = t.row_nbits.to(torch.float64)
    row_bits = (nb * k + 16.0).sum().item()
    meta = metadata_bits_v4(t.row_nbits)
    extra = 16 * k if t.col_scale is not None else 0
    if t.codebook_tables:
        extra += sum(16 * int(cb.numel()) for cb in t.codebook_tables.values())
    return (row_bits + meta + extra) / (r * k)


def tensor_nbytes_v4(t: HI2V4Tensor) -> int:
    """Actual serialized bytes across all stored v4 arrays (codes, offsets, scales, flags)."""
    total = sum(getattr(t, f).numel() * getattr(t, f).element_size() for f in FIELDS_V4)
    if t.col_scale is not None:
        total += t.col_scale.numel() * t.col_scale.element_size()
    if t.codebook_tables:
        total += sum(
            cb.numel() * cb.element_size() for cb in t.codebook_tables.values()
        )
    return int(total)


def _read_v4_fields(f, base: str, keys: set[str]) -> dict[str, torch.Tensor]:
    out = {fld: f.get_tensor(f"{base}.{TENSOR_PREFIX_V4}{fld}") for fld in FIELDS_V4}
    for opt in (STACK_MARK_V4, "col_scale", *(f"cb{nb}" for nb in SUPPORTED_NBITS)):
        key = f"{base}.{TENSOR_PREFIX_V4}{opt}"
        if key in keys:
            out[opt] = f.get_tensor(key)
    return out


class HI2V4Checkpoint:
    """Read access to HI2 v4.0/v4.1 stacked or per-tensor safetensors checkpoints."""

    def __init__(self, d):
        import json
        from pathlib import Path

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
        self.codebook = str(qc.get("codebook", "gauss_lm"))
        self.col_seed = int(qc.get("col_seed", SEED_COL))
        self.col_off = int(qc.get("col_off", 0))
        self.groups = {
            **GROUPS,
            **{g: tuple(p) for g, p in qc.get("moe_stacks", {}).items()},
        }
        mark = f".{TENSOR_PREFIX_V4}{STACK_MARK_V4}"
        codes_sfx = f".{TENSOR_PREFIX_V4}codes"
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
        self._handles: dict[str, object] = {}
        self._keys: dict[str, set[str]] = {}
        self._cache: dict[str, list[list[HI2V4Tensor]]] = {}

    def close(self) -> None:
        self._handles.clear()
        self._keys.clear()
        self._cache.clear()

    def __enter__(self) -> HI2V4Checkpoint:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def parts(self, stack: str) -> tuple[str, ...]:
        return self.groups[stack.rpartition(".")[2]]

    def shard(self, base: str) -> str:
        return self.wmap[f"{base}.{TENSOR_PREFIX_V4}codes"]

    def _open(self, shard: str):
        from safetensors import safe_open

        f = self._handles.get(shard)
        if f is None:
            f = self._handles[shard] = safe_open(self.dir / shard, "pt")
            self._keys[shard] = set(f.keys())
        return f, self._keys[shard]

    def members(self, stack: str) -> list[list[HI2V4Tensor]]:
        if stack in self._cache:
            return self._cache[stack]
        shard = self.shard(stack)
        f, keys = self._open(shard)
        out = split_stack_v4(
            _read_v4_fields(f, stack, keys),
            len(self.parts(stack)),
            codebook=self.codebook,
            col_seed=self.col_seed,
            col_off=self.col_off,
        )
        if len(self._cache) >= 4:
            self._cache.pop(next(iter(self._cache)))
        self._cache[stack] = out
        return out

    def get(self, base: str) -> HI2V4Tensor:
        from .moe import expert_parts

        if base in self.single:
            shard = self.shard(base)
            f, keys = self._open(shard)
            prefix = f"{base}.{TENSOR_PREFIX_V4}"
            raw = {f"{prefix}{k}": v for k, v in _read_v4_fields(f, base, keys).items()}
            return from_tensors_v4(
                raw,
                base,
                codebook=self.codebook,
                col_seed=self.col_seed,
                col_off=self.col_off,
            )
        p = expert_parts(base)
        if p is not None and p[2] in PART_GROUP:
            g, idx = PART_GROUP[p[2]]
            stack = f"{p[0]}.{g}"
            if stack in self.stacked:
                return self.members(stack)[p[1]][idx]
        raise KeyError(base)

    def logical(self) -> list[str]:
        """All logical tensor base names across per-tensor and stacked entries."""
        from safetensors import safe_open

        names = list(self.single)
        for s in self.stacked:
            parts = self.parts(s)
            with safe_open(self.dir / self.shard(s), "pt") as f:
                n = f.get_slice(f"{s}.{TENSOR_PREFIX_V4}part_off").get_shape()[0]
            pre = s.rpartition(".")[0]
            for e in range((n - 1) // len(parts)):
                for p in parts:
                    names.append(f"{pre}.{e}.{p}")
        return sorted(names)
