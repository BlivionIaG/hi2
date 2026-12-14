# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the hi2 project
"""HadamardINT2-INT8/Trellis v6.0 (``hi2v6``): RDNA2-native ``u24`` zero-mean
vector trellis (``1.5–4.25 bpw``) + ``plain6`` (``6.0 bpw``) + ``plain8`` (``8.0 bpw``),
reference decoders, wire containers, and dual ``a8_pertok``/``a16`` semantics.

Normative specification: ``docs/format-spec-v6.md``.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path

import torch

from .format_v5 import (
    HI2V5RowTable,
    _pack_bytes_le_i32,
    _unpack_bytes_le_i64,
    dequantize_row_table_v5,
    from_row_table_tensors_v5,
    quantize_activation_pertok_i8,
    quantize_row_table_int8_v5,
    quantize_row_table_packed_v5,
    to_row_table_tensors_v5,
)
from .transform import (
    SEED_COL,
    SEED_ROW,
    rot_activation,
    unrot_1d,
    unrot_output,
    unrot_rows_1d,
)

FORMAT_VERSION_V60 = "6.0"
FORMAT_VERSION_V61 = "6.1"
FORMAT_VERSION_V62 = "6.2"
FORMAT_VERSION_V63 = "6.3"
SUPPORTED_V6_VERSIONS = (
    FORMAT_VERSION_V60,
    FORMAT_VERSION_V61,
    FORMAT_VERSION_V62,
    FORMAT_VERSION_V63,
)
QUANT_METHOD_V6 = "hi2"
TENSOR_PREFIX_V6 = "hi2v6_"
STACK_MARK_V6 = "part_off"
TILE_H_V6 = 16
TILE_W_V6 = 16
TILE_ELEMS_V6 = TILE_H_V6 * TILE_W_V6

SUPPORTED_ROT_IN_V6 = (128, 256, 512)
SUPPORTED_ROT_OUT_V6 = (1, 128)
PROFILES_V6 = ("fast", "quality")
CODEBOOKS_V6 = ("u24_trellis",)
FIELDS_V6 = ("codes", "tile_off", "tile_code_id", "row_scale")
INT32_MAX = 2**31 - 1

U24_K0: tuple[int, int, int, int] = (0x9C08B7, 0x21C301, 0xBE79B1, 0x93FDED)
U24_K1: tuple[int, int, int, int] = (0xA3BAE7, 0x541CA5, 0x64AA37, 0xB0A0D3)

DEFAULT_CB3_A: tuple[int, ...] = (-38, -20, -10, -3, 3, 10, 20, 38)
DEFAULT_CB3_B: tuple[int, ...] = (-21, -11, -5, -1, 1, 5, 11, 21)
DEFAULT_CB4_A: tuple[int, ...] = (
    -54,
    -40,
    -30,
    -23,
    -17,
    -12,
    -7,
    -2,
    2,
    7,
    12,
    17,
    23,
    30,
    40,
    54,
)
DEFAULT_CB4_B: tuple[int, ...] = (
    -26,
    -18,
    -14,
    -10,
    -7,
    -5,
    -3,
    -1,
    1,
    3,
    5,
    7,
    10,
    14,
    18,
    26,
)

# Normative code registry: (code_id, name, n_words, ks_c, f_bits, fam, delta, bpw, sigma_c, default_g, hip_mode_id, cb_pct)
# fam: 0=u24_tri, 1=u24_ih4s, 2=u24_q2z, 3=u24_p3sum, 4=u24_p4sum, 5=plain6, 6=plain8, 7=plain7
_CODE_DEFS: tuple[
    tuple[int, str, int, int, int, int, int, float, float, float, int, int], ...
] = (
    (0, "u24_tri_k1p5", 12, 6, 0, 0, 0, 1.50, 5.196, 1.00, 11, 100),
    (1, "u24_tri_k2", 16, 8, 0, 0, 0, 2.00, 5.196, 1.00, 1, 100),
    (2, "u24_tri_k2p5", 20, 10, 0, 0, 0, 2.50, 5.196, 1.00, 2, 100),
    (3, "u24_tri_f1_k2p5", 20, 6, 1, 0, 4, 2.50, 6.557, 1.15, 6, 100),
    (4, "u24_tri_f1_k2p5_d6", 20, 6, 1, 0, 6, 2.50, 7.937, 1.15, 8, 100),
    (5, "u24_tri_f1_k2p75_d4", 22, 7, 1, 0, 4, 2.75, 6.557, 1.15, 12, 100),
    (6, "u24_tri_f1_k3_d3", 24, 8, 1, 0, 3, 3.00, 6.000, 1.15, 7, 100),
    (7, "u24_tri_f1_k3", 24, 8, 1, 0, 6, 3.00, 7.937, 1.15, 3, 100),
    (8, "u24_tri_k3", 24, 12, 0, 0, 0, 3.00, 5.196, 1.00, 0, 100),
    (9, "u24_tri_f2_k4_d2", 32, 8, 2, 0, 2, 4.00, 6.856, 1.25, 13, 100),
    (10, "u24_tri_f2_k4p25_d2", 34, 9, 2, 0, 2, 4.25, 6.856, 1.25, 14, 100),
    (11, "u24_ih4s_k3p5_d3", 28, 6, 2, 1, 3, 3.50, 11.445, 1.15, 15, 100),
    (12, "u24_ih4s_k3p5", 28, 6, 2, 1, 4, 3.50, 12.649, 1.15, 4, 100),
    (13, "u24_q2z_k4", 32, 8, 2, 2, 4, 4.00, 7.681, 1.20, 5, 100),
    (14, "u24_p3sum_k2", 16, 8, 0, 3, 0, 2.00, 26.749, 1.05, 9, 100),
    (15, "u24_p3sum_k2p75", 22, 7, 1, 3, 16, 2.75, 31.169, 1.15, 16, 100),
    (16, "u24_p3sum_k3", 24, 8, 1, 3, 20, 3.00, 33.399, 1.15, 10, 100),
    (17, "u24_p3sum_k3p25", 26, 9, 1, 3, 16, 3.25, 31.169, 1.20, 17, 100),
    (18, "u24_p3sum_k3p75", 30, 7, 2, 3, 10, 3.75, 34.864, 1.25, 18, 100),
    (19, "u24_p4sum_k3", 24, 8, 1, 4, 20, 3.00, 37.901, 1.15, 19, 100),
    (20, "u24_p4sum_k3p25", 26, 9, 1, 4, 16, 3.25, 35.951, 1.20, 20, 100),
    (21, "u24_p4sum_k4p25", 34, 9, 2, 4, 10, 4.25, 39.205, 1.30, 21, 100),
    (22, "plain6", 48, 0, 0, 5, 0, 6.00, 17.900, 1.00, 0, 100),
    (23, "plain8", 64, 0, 0, 6, 0, 8.00, 73.320, 1.00, 0, 100),
    (24, "u24_p3sum_f3", 40, 8, 3, 3, 6, 5.00, 28.866, 1.35, 22, 100),
    (25, "u24_p4sum_f3", 40, 8, 3, 4, 8, 5.00, 36.447, 1.25, 23, 100),
    (26, "u24_p3sum_f3_k5p25", 42, 9, 3, 3, 6, 5.25, 34.605, 1.40, 24, 125),
    (27, "u24_p4sum_f3_k5p25", 42, 9, 3, 4, 8, 5.25, 36.447, 1.30, 25, 100),
    (28, "u24_p3sum_f4", 48, 8, 4, 3, 3, 6.00, 28.788, 1.45, 26, 100),
    (29, "u24_p4sum_f4", 48, 8, 4, 4, 4, 6.00, 36.337, 1.35, 27, 100),
    (30, "u24_p3sum_f5", 56, 8, 5, 3, 2, 7.00, 42.149, 1.50, 28, 150),
    (31, "u24_p4sum_f5", 56, 8, 5, 4, 2, 7.00, 36.309, 1.40, 29, 100),
    (32, "plain7", 56, 0, 0, 7, 0, 7.00, 36.660, 1.00, 0, 100),
    # v6.2 coarse anchors: same 7-VALU decode, more state at the 0.25 steps.
    (33, "u24_tri_k2p25", 18, 9, 0, 0, 0, 2.25, 5.196, 1.00, 30, 100),
    (34, "u24_tri_k2p75", 22, 11, 0, 0, 0, 2.75, 5.196, 1.00, 31, 100),
)


@dataclass(frozen=True)
class V6CodeSpec:
    """Descriptor for one normative HI2 v6.0 tile codec."""

    code_id: int
    name: str
    n_words: int
    ks_c: int
    f_bits: int
    fam: int
    delta: int
    bpw: float
    sigma_c: float
    default_g: float
    hip_mode_id: int
    cb_pct: int = 100


def scale_cb3_table(vals: tuple[int, ...], cb_pct: int) -> tuple[int, ...]:
    """Scale SGPR CB3 table identically to HIP ``scale_cb<CB_PCT>``."""
    if cb_pct == 100:
        return vals
    factor = cb_pct / 100.0
    return tuple(max(-127, min(127, round(v * factor))) for v in vals)


CODES_V6: dict[str, V6CodeSpec] = {row[1]: V6CodeSpec(*row) for row in _CODE_DEFS}
CODE_ID_TO_SPEC: dict[int, V6CodeSpec] = {
    row[0]: V6CodeSpec(*row) for row in _CODE_DEFS
}
CODE_NAME_TO_ID: dict[str, int] = {row[1]: row[0] for row in _CODE_DEFS}
CODE_ID_TO_NAME: dict[int, str] = {row[0]: row[1] for row in _CODE_DEFS}
HIP_MODE_TO_CODE_NAME: dict[int, str] = {
    row[10]: row[1] for row in _CODE_DEFS if row[10] > 0
}


def code_spec_v6(code: str | int) -> V6CodeSpec:
    if isinstance(code, int):
        if code not in CODE_ID_TO_SPEC:
            raise ValueError(f"Unknown HI2 v6 code_id: {code}")
        return CODE_ID_TO_SPEC[code]
    if code not in CODES_V6:
        raise ValueError(f"Unknown HI2 v6 code_name: {code!r}")
    return CODES_V6[code]


def code_bpw_v6(code: str | int) -> float:
    return code_spec_v6(code).bpw


def code_words_v6(code: str | int) -> int:
    return code_spec_v6(code).n_words


def select_v6_code_plan(target_bpw: float, *, profile: str = "fast") -> dict:
    """Return normative per-bitrate code pair & mix weights from spec §2.3."""
    if profile not in PROFILES_V6:
        raise ValueError(f"v6 profile must be in {PROFILES_V6}, got {profile!r}")
    t = float(target_bpw)
    if t < 1.5 or t > 8.0:
        raise ValueError(f"HI2 v6 target_bpw must lie in [1.5, 8.0], got {t}")

    # Ladder anchors matching empirically verified format-spec-v6.md §2.3 (A8 pertok).
    if profile == "fast":
        ladder = (
            (1.50, "u24_tri_k1p5"),
            (2.00, "u24_tri_k2"),
            (2.50, "u24_tri_f1_k2p5_d6"),
            (2.75, "u24_tri_f1_k2p75_d4"),
            (3.00, "u24_tri_f1_k3_d3"),
            (3.25, "u24_p3sum_k3p25"),
            (3.50, "u24_ih4s_k3p5_d3"),
            (3.75, "u24_p3sum_k3p75"),
            (4.00, "u24_tri_f2_k4_d2"),
            (4.25, "u24_tri_f2_k4p25_d2"),
            (5.00, "u24_p3sum_f3"),
            (6.00, "u24_p3sum_f4"),
            (8.00, "plain8"),
        )
    else:
        ladder = (
            (1.50, "u24_tri_k1p5"),
            (2.00, "u24_p3sum_k2"),
            (2.50, "u24_tri_k2p5"),
            (2.75, "u24_p3sum_k2p75"),
            (3.00, "u24_p4sum_k3"),
            (3.25, "u24_p4sum_k3p25"),
            (3.50, "u24_ih4s_k3p5_d3"),
            (3.75, "u24_p3sum_k3p75"),
            (4.00, "u24_tri_f2_k4_d2"),
            (4.25, "u24_tri_f2_k4p25_d2"),
            (5.00, "u24_p4sum_f3"),
            (5.25, "u24_p4sum_f3_k5p25"),
            (6.00, "u24_p4sum_f4"),
            (8.00, "plain8"),
        )

    for bpw, name in ladder:
        if abs(t - bpw) < 1e-6:
            return {
                "low_code": name,
                "high_code": name,
                "high_frac": 0.0,
                "eff_code_bpw": bpw,
            }

    for i in range(len(ladder) - 1):
        b0, c0 = ladder[i]
        b1, c1 = ladder[i + 1]
        if b0 < t < b1:
            frac = (t - b0) / (b1 - b0)
            return {
                "low_code": c0,
                "high_code": c1,
                "high_frac": float(frac),
                "eff_code_bpw": t,
            }
    return {
        "low_code": ladder[-1][1],
        "high_code": ladder[-1][1],
        "high_frac": 0.0,
        "eff_code_bpw": 8.0,
    }


def _stream_bit(words: list[int], total_bits: int, pos: int) -> int:
    idx = pos % total_bits
    return (words[idx >> 5] >> (31 - (idx & 31))) & 1


def _to_i8_tuple(word: int) -> tuple[int, int, int, int]:
    vals = []
    for lane in range(4):
        b = (word >> (8 * lane)) & 0xFF
        vals.append(b - 256 if b >= 128 else b)
    return (vals[0], vals[1], vals[2], vals[3])


def _fine_word_scalar(wf: list[int], fb: int, t: int) -> int:
    if fb <= 0:
        return 0
    bit_pos = t * fb
    wi = bit_pos >> 3
    sb = bit_pos & 7
    lo_b = min(fb, 8 - sb)
    lo_m = ((1 << lo_b) - 1) * 0x01010101
    val = (wf[wi] >> sb) & lo_m
    if lo_b < fb:
        hi_m = (((1 << (fb - lo_b)) - 1) << lo_b) * 0x01010101
        val |= (wf[wi + 1] << lo_b) & hi_m
    return val


def _unpack_fine_words_batch(
    w_fine: torch.Tensor, fb: int, t_idx: torch.Tensor
) -> torch.Tensor:
    m = w_fine.shape[0]
    dev = w_fine.device
    if fb <= 0:
        return torch.zeros((m, 64), dtype=torch.int64, device=dev)
    bit_pos = t_idx * fb
    wi = bit_pos >> 3
    sb = bit_pos & 7
    lo_b = (8 - sb).clamp(max=fb)
    lo_m = ((1 << lo_b) - 1) * 0x01010101
    hi_b = (fb - lo_b).clamp(min=0)
    hi_m = (((1 << hi_b) - 1) << lo_b) * 0x01010101
    w0 = w_fine[:, wi]
    w1 = w_fine[:, (wi + 1).clamp(max=w_fine.shape[1] - 1)]
    return ((w0 >> sb[None, :]) & lo_m[None, :]) | (
        (w1 << lo_b[None, :]) & hi_m[None, :]
    )


def decode_tile_v6(
    code_name: str,
    raw_bytes: bytes,
    *,
    cb3_a: tuple[int, ...] | None = None,
    cb3_b: tuple[int, ...] | None = None,
) -> list[int]:
    """Reference byte-level decoder matching ``docs/format-spec-v6.md`` §3.2 bit-for-bit."""
    spec = code_spec_v6(code_name)
    total_words = spec.n_words
    if len(raw_bytes) != total_words * 4:
        raise ValueError(f"Expected {total_words * 4} bytes, got {len(raw_bytes)}")
    words = list(struct.unpack(f"<{total_words}I", raw_bytes))
    if spec.fam == 5:
        out_p6: list[int] = []
        for g in range(16):
            w0, w1, w2 = words[3 * g], words[3 * g + 1], words[3 * g + 2]
            u0 = w0 & 0x3F3F3F3F
            u1 = ((w0 >> 6) & 0x03030303) | ((w1 & 0x0F0F0F0F) << 2)
            u2 = ((w1 >> 4) & 0x0F0F0F0F) | ((w2 & 0x03030303) << 4)
            u3 = (w2 >> 2) & 0x3F3F3F3F
            for u in (u0, u1, u2, u3):
                q_w = (((u | 0x80808080) - 0x20202020) & 0xFFFFFFFF) ^ 0x80808080
                out_p6.extend(_to_i8_tuple(q_w))
        return out_p6
    if spec.fam == 7:
        out_p7: list[int] = []
        for g in range(8):
            ws = words[7 * g : 7 * g + 7]
            us = [
                ws[0] & 0x7F7F7F7F,
                ((ws[0] >> 7) & 0x01010101) | ((ws[1] << 1) & 0x7E7E7E7E),
                ((ws[1] >> 6) & 0x03030303) | ((ws[2] << 2) & 0x7C7C7C7C),
                ((ws[2] >> 5) & 0x07070707) | ((ws[3] << 3) & 0x78787878),
                ((ws[3] >> 4) & 0x0F0F0F0F) | ((ws[4] << 4) & 0x70707070),
                ((ws[4] >> 3) & 0x1F1F1F1F) | ((ws[5] << 5) & 0x60606060),
                ((ws[5] >> 2) & 0x3F3F3F3F) | ((ws[6] << 6) & 0x40404040),
                (ws[6] >> 1) & 0x7F7F7F7F,
            ]
            for u in us:
                q_w = (((u | 0x80808080) - 0x40404040) & 0xFFFFFFFF) ^ 0x80808080
                out_p7.extend(_to_i8_tuple(q_w))
        return out_p7
    if spec.fam == 6:
        out_p8: list[int] = []
        for word in words:
            out_p8.extend(max(-127, v) for v in _to_i8_tuple(word))
        return out_p8

    ks_c = spec.ks_c
    fb = spec.f_bits
    fam = spec.fam
    delta = spec.delta
    c_a = cb3_a if cb3_a is not None else scale_cb3_table(DEFAULT_CB3_A, spec.cb_pct)
    c_b = cb3_b if cb3_b is not None else scale_cb3_table(DEFAULT_CB3_B, spec.cb_pct)
    wc = (64 * ks_c + 31) // 32
    bc = 64 * ks_c
    wf = words[wc:]
    out: list[int] = []
    for t in range(64):
        end_pos = (t + 1) * ks_c
        x = 0
        for off in range(24):
            x = (x << 1) | _stream_bit(words[:wc], bc, end_pos - 24 + off)
        p = t & 3
        a = (x * U24_K0[p]) & 0xFFFFFFFF
        fw = _fine_word_scalar(wf, fb, t)
        sym = (1 << fb) - 1 if fb > 0 else 0
        bias_asym = 1 << (fb - 1) if fb >= 3 else 0
        if fam == 0:
            hi = (a >> 4) & 0x0F0F0F0F
            lo = a & 0x0F0F0F0F
            hi_t = (hi + fw * (2 * delta) + 0x80808080) & 0xFFFFFFFF
            lo_t = (lo + (delta * sym) * 0x01010101) & 0xFFFFFFFF
            out.extend(_to_i8_tuple((hi_t - lo_t) ^ 0x80808080))
        elif fam == 1:
            b = (x * U24_K1[p]) & 0xFFFFFFFF
            pos = (a & 0x0F0F0F0F) + ((a >> 4) & 0x0F0F0F0F)
            neg = (b & 0x0F0F0F0F) + ((b >> 4) & 0x0F0F0F0F)
            hi_t = (pos + fw * (2 * delta) + 0x80808080) & 0xFFFFFFFF
            lo_t = (neg + (delta * sym) * 0x01010101) & 0xFFFFFFFF
            out.extend(_to_i8_tuple((hi_t - lo_t) ^ 0x80808080))
        elif fam == 2:
            c = (a & 0x0F0F0F0F) + ((a >> 4) & 0x0F0F0F0F)
            r = (c + (fw << 2)) & 0xFFFFFFFF
            out.extend(_to_i8_tuple(((r | 0x80808080) - 0x15151515) ^ 0x80808080))
        else:
            for lane in range(4):
                bk = (a >> (8 * lane)) & 0xFF
                val = (
                    int(c_a[(bk >> 5) & 7]) + int(c_b[(bk >> 1) & 7])
                    if fam == 3
                    else DEFAULT_CB4_A[(bk >> 4) & 15] + DEFAULT_CB4_B[bk & 15]
                )
                if fb >= 3:
                    val += delta * (((fw >> (8 * lane)) & 0xFF) - bias_asym)
                elif fb > 0:
                    val += delta * (2 * ((fw >> (8 * lane)) & 0xFF) - sym)
                out.append(int(max(-127, min(127, val))))
    return out


# ---------------------------------------------------------------------------
# Vectorized PyTorch tile encoders / decoders
# ---------------------------------------------------------------------------


def pack_plain6_tiles_v6(q_i8: torch.Tensor) -> torch.Tensor:
    """Pack ``[..., 256]`` signed integers in ``[-31, +31]`` into ``[..., 48] int32``."""
    if q_i8.shape[-1] != TILE_ELEMS_V6:
        raise ValueError(f"plain6 expects 256 weights/tile, got {q_i8.shape[-1]}")
    qi = q_i8.to(torch.int64)
    if int(qi.min()) < -31 or int(qi.max()) > 31:
        raise ValueError("plain6 weights must lie in [-31, +31]")
    c = (qi + 32).reshape(*q_i8.shape[:-1], 16, 4, 4)  # [16 groups, q=0..3, lane=0..3]
    b0 = (c[..., 0, :] & 0x3F) | ((c[..., 1, :] & 0x03) << 6)
    b1 = ((c[..., 1, :] >> 2) & 0x0F) | ((c[..., 2, :] & 0x0F) << 4)
    b2 = ((c[..., 2, :] >> 4) & 0x03) | ((c[..., 3, :] & 0x3F) << 2)
    w0 = _pack_bytes_le_i32(b0)
    w1 = _pack_bytes_le_i32(b1)
    w2 = _pack_bytes_le_i32(b2)
    return torch.stack([w0, w1, w2], dim=-1).reshape(*q_i8.shape[:-1], 48)


def unpack_plain6_tiles_v6(
    words_i32: torch.Tensor, *, strict: bool = True
) -> torch.Tensor:
    """Unpack ``[..., 48] int32`` ``plain6`` tiles into ``[..., 256] int8``."""
    if words_i32.shape[-1] != 48:
        raise ValueError(f"plain6 expects 48 words/tile, got {words_i32.shape[-1]}")
    grp = words_i32.to(torch.int64).reshape(*words_i32.shape[:-1], 16, 3) & 0xFFFFFFFF
    w0, w1, w2 = grp[..., 0], grp[..., 1], grp[..., 2]
    u0 = w0 & 0x3F3F3F3F
    u1 = ((w0 >> 6) & 0x03030303) | ((w1 & 0x0F0F0F0F) << 2)
    u2 = ((w1 >> 4) & 0x0F0F0F0F) | ((w2 & 0x03030303) << 4)
    u3 = (w2 >> 2) & 0x3F3F3F3F
    u_stack = torch.stack([u0, u1, u2, u3], dim=-1)
    qw = (((u_stack | 0x80808080) - 0x20202020) & 0xFFFFFFFF) ^ 0x80808080
    lanes = _unpack_bytes_le_i64(qw.to(torch.int64))
    signed = torch.where(lanes >= 128, lanes - 256, lanes)
    if strict and int(signed.min()) < -31:
        raise ValueError("plain6 wire payload contains invalid -32 (zero code)")
    return signed.reshape(*words_i32.shape[:-1], TILE_ELEMS_V6).to(torch.int8)


def pack_plain7_tiles_v6(q_i8: torch.Tensor) -> torch.Tensor:
    """Pack ``[..., 256]`` signed integers in ``[-63, +63]`` into ``[..., 56] int32``."""
    if q_i8.shape[-1] != TILE_ELEMS_V6:
        raise ValueError(f"plain7 expects 256 weights/tile, got {q_i8.shape[-1]}")
    qi = q_i8.to(torch.int64)
    if int(qi.min()) < -63 or int(qi.max()) > 63:
        raise ValueError("plain7 weights must lie in [-63, +63]")
    c = (qi + 64).reshape(*q_i8.shape[:-1], 8, 8, 4)
    b0 = (c[..., 0, :] & 0x7F) | ((c[..., 1, :] & 0x01) << 7)
    b1 = ((c[..., 1, :] >> 1) & 0x3F) | ((c[..., 2, :] & 0x03) << 6)
    b2 = ((c[..., 2, :] >> 2) & 0x1F) | ((c[..., 3, :] & 0x07) << 5)
    b3 = ((c[..., 3, :] >> 3) & 0x0F) | ((c[..., 4, :] & 0x0F) << 4)
    b4 = ((c[..., 4, :] >> 4) & 0x07) | ((c[..., 5, :] & 0x1F) << 3)
    b5 = ((c[..., 5, :] >> 5) & 0x03) | ((c[..., 6, :] & 0x3F) << 2)
    b6 = ((c[..., 6, :] >> 6) & 0x01) | ((c[..., 7, :] & 0x7F) << 1)
    ws = [_pack_bytes_le_i32(b) for b in (b0, b1, b2, b3, b4, b5, b6)]
    return torch.stack(ws, dim=-1).reshape(*q_i8.shape[:-1], 56)


def unpack_plain7_tiles_v6(
    words_i32: torch.Tensor, *, strict: bool = True
) -> torch.Tensor:
    """Unpack ``[..., 56] int32`` ``plain7`` tiles into ``[..., 256] int8``."""
    if words_i32.shape[-1] != 56:
        raise ValueError(f"plain7 expects 56 words/tile, got {words_i32.shape[-1]}")
    grp = words_i32.to(torch.int64).reshape(*words_i32.shape[:-1], 8, 7) & 0xFFFFFFFF
    ws = [grp[..., i] for i in range(7)]
    u0 = ws[0] & 0x7F7F7F7F
    u1 = ((ws[0] >> 7) & 0x01010101) | ((ws[1] << 1) & 0x7E7E7E7E)
    u2 = ((ws[1] >> 6) & 0x03030303) | ((ws[2] << 2) & 0x7C7C7C7C)
    u3 = ((ws[2] >> 5) & 0x07070707) | ((ws[3] << 3) & 0x78787878)
    u4 = ((ws[3] >> 4) & 0x0F0F0F0F) | ((ws[4] << 4) & 0x70707070)
    u5 = ((ws[4] >> 3) & 0x1F1F1F1F) | ((ws[5] << 5) & 0x60606060)
    u6 = ((ws[5] >> 2) & 0x3F3F3F3F) | ((ws[6] << 6) & 0x40404040)
    u7 = (ws[6] >> 1) & 0x7F7F7F7F
    u_stack = torch.stack([u0, u1, u2, u3, u4, u5, u6, u7], dim=-1)
    qw = (((u_stack | 0x80808080) - 0x40404040) & 0xFFFFFFFF) ^ 0x80808080
    lanes = _unpack_bytes_le_i64(qw.to(torch.int64))
    signed = torch.where(lanes >= 128, lanes - 256, lanes)
    if strict and int(signed.min()) < -63:
        raise ValueError("plain7 wire payload contains invalid -64 (zero code)")
    return signed.reshape(*words_i32.shape[:-1], TILE_ELEMS_V6).to(torch.int8)


def pack_plain8_tiles_v6(q_i8: torch.Tensor) -> torch.Tensor:
    """Pack ``[..., 256]`` signed ``int8`` in ``[-127, +127]`` into ``[..., 64] int32``."""
    if q_i8.shape[-1] != TILE_ELEMS_V6:
        raise ValueError(f"plain8 expects 256 weights/tile, got {q_i8.shape[-1]}")
    qi = q_i8.to(torch.int64)
    if int(qi.min()) < -127 or int(qi.max()) > 127:
        raise ValueError("plain8 weights must lie in [-127, +127]")
    lanes = (qi & 0xFF).reshape(*q_i8.shape[:-1], 64, 4)
    return _pack_bytes_le_i32(lanes)


def unpack_plain8_tiles_v6(
    words_i32: torch.Tensor, *, strict: bool = True
) -> torch.Tensor:
    """Unpack ``[..., 64] int32`` ``plain8`` tiles into ``[..., 256] int8``."""
    if words_i32.shape[-1] != 64:
        raise ValueError(f"plain8 expects 64 words/tile, got {words_i32.shape[-1]}")
    lanes = _unpack_bytes_le_i64(words_i32)
    signed = torch.where(lanes >= 128, lanes - 256, lanes)
    if strict and int(signed.min()) < -127:
        raise ValueError("plain8 wire payload contains invalid -128 byte")
    return (
        signed.clamp(-127, 127)
        .reshape(*words_i32.shape[:-1], TILE_ELEMS_V6)
        .to(torch.int8)
    )


def _decode_u24_tile_batch_v6(
    spec: V6CodeSpec,
    words_i32: torch.Tensor,
    *,
    cb3_a: torch.Tensor | None = None,
    cb3_b: torch.Tensor | None = None,
) -> torch.Tensor:
    """Vectorized PyTorch decoder for ``u24_*`` tiles ``[M, total_words] -> [M, 256] int8``."""
    m = words_i32.shape[0]
    dev = words_i32.device
    ks_c = spec.ks_c
    fb = spec.f_bits
    fam = spec.fam
    delta = spec.delta
    wc = (64 * ks_c + 31) // 32
    bc = 64 * ks_c

    wu = words_i32.to(torch.int64) & 0xFFFFFFFF
    w_coarse = wu[:, :wc]
    w_fine = wu[:, wc:]

    t_idx = torch.arange(64, device=dev, dtype=torch.int64)
    off = torch.arange(24, device=dev, dtype=torch.int64)
    bit_pos = ((t_idx[:, None] + 1) * ks_c - 24 + off[None, :]) % bc  # [64, 24]
    w_sel = w_coarse[:, bit_pos >> 5]  # [M, 64, 24]
    sh_sel = 31 - (bit_pos & 31)
    bits = (w_sel >> sh_sel[None, :, :]) & 1
    weights_pow2 = (1 << (23 - off)).to(torch.int64)
    x = (bits * weights_pow2[None, None, :]).sum(dim=-1)  # [M, 64]

    k0 = torch.tensor(U24_K0, dtype=torch.int64, device=dev)[t_idx & 3]  # [64]
    a = (x * k0[None, :]) & 0xFFFFFFFF  # [M, 64]

    fw = _unpack_fine_words_batch(w_fine, fb, t_idx)
    sym = (1 << fb) - 1 if fb > 0 else 0
    bias_asym = 1 << (fb - 1) if fb >= 3 else 0

    if fam == 0:
        hi = (a >> 4) & 0x0F0F0F0F
        lo = a & 0x0F0F0F0F
        hi_t = (hi + fw * (2 * delta) + 0x80808080) & 0xFFFFFFFF
        lo_t = (lo + (delta * sym) * 0x01010101) & 0xFFFFFFFF
        qw = ((hi_t - lo_t) & 0xFFFFFFFF) ^ 0x80808080
        lanes = _unpack_bytes_le_i64(qw)
        signed = torch.where(lanes >= 128, lanes - 256, lanes)
        return signed.reshape(m, TILE_ELEMS_V6).to(torch.int8)

    if fam == 1:
        k1 = torch.tensor(U24_K1, dtype=torch.int64, device=dev)[t_idx & 3]
        b = (x * k1[None, :]) & 0xFFFFFFFF
        pos = (a & 0x0F0F0F0F) + ((a >> 4) & 0x0F0F0F0F)
        neg = (b & 0x0F0F0F0F) + ((b >> 4) & 0x0F0F0F0F)
        hi_t = (pos + fw * (2 * delta) + 0x80808080) & 0xFFFFFFFF
        lo_t = (neg + (delta * sym) * 0x01010101) & 0xFFFFFFFF
        qw = ((hi_t - lo_t) & 0xFFFFFFFF) ^ 0x80808080
        lanes = _unpack_bytes_le_i64(qw)
        signed = torch.where(lanes >= 128, lanes - 256, lanes)
        return signed.reshape(m, TILE_ELEMS_V6).to(torch.int8)

    if fam == 2:
        c = (a & 0x0F0F0F0F) + ((a >> 4) & 0x0F0F0F0F)
        r = (c + (fw << 2)) & 0xFFFFFFFF
        qw = (((r | 0x80808080) - 0x15151515) & 0xFFFFFFFF) ^ 0x80808080
        lanes = _unpack_bytes_le_i64(qw)
        signed = torch.where(lanes >= 128, lanes - 256, lanes)
        return signed.reshape(m, TILE_ELEMS_V6).to(torch.int8)

    # fam 3 (p3sum) or fam 4 (p4sum)
    a_lanes = _unpack_bytes_le_i64(a)  # [M, 64, 4]
    if fam == 3:
        ca = (
            cb3_a.to(device=dev, dtype=torch.int64)
            if cb3_a is not None
            else torch.tensor(
                scale_cb3_table(DEFAULT_CB3_A, spec.cb_pct),
                dtype=torch.int64,
                device=dev,
            )
        )
        cb = (
            cb3_b.to(device=dev, dtype=torch.int64)
            if cb3_b is not None
            else torch.tensor(
                scale_cb3_table(DEFAULT_CB3_B, spec.cb_pct),
                dtype=torch.int64,
                device=dev,
            )
        )
        val = ca[(a_lanes >> 5) & 7] + cb[(a_lanes >> 1) & 7]
    else:
        ca4 = torch.tensor(DEFAULT_CB4_A, dtype=torch.int64, device=dev)
        cb4 = torch.tensor(DEFAULT_CB4_B, dtype=torch.int64, device=dev)
        val = ca4[(a_lanes >> 4) & 15] + cb4[a_lanes & 15]
    if fb >= 3:
        fw_lanes = _unpack_bytes_le_i64(fw)
        val = val + delta * (fw_lanes - bias_asym)
    elif fb > 0:
        fw_lanes = _unpack_bytes_le_i64(fw)
        val = val + delta * (2 * fw_lanes - sym)
    return val.clamp(-127, 127).reshape(m, TILE_ELEMS_V6).to(torch.int8)


def decode_tiles_v6(
    codes: torch.Tensor,
    tile_off: torch.Tensor,
    tile_code_id: torch.Tensor,
    rows: int,
    cols: int,
    *,
    cb3_a: torch.Tensor | None = None,
    cb3_b: torch.Tensor | None = None,
    strict: bool = True,
) -> torch.Tensor:
    """Decode flat tile container ``(codes, tile_off, tile_code_id)`` into ``int8[rows, cols]``."""
    if rows <= 0 or rows % TILE_H_V6 or cols <= 0 or cols % TILE_W_V6:
        raise ValueError(
            f"HI2 v6 shape {(rows, cols)} must be positive multiples of 16x16"
        )
    n_rt = rows // TILE_H_V6
    n_kt = cols // TILE_W_V6
    n_tiles = n_rt * n_kt
    to_l = tile_off.to(torch.int64)
    tc_l = tile_code_id.to(torch.int64)
    if tc_l.shape != (n_tiles,) or to_l.shape != (n_tiles + 1,):
        raise ValueError(
            f"Invalid tile index shapes: tile_off={tuple(to_l.shape)}, tile_code_id={tuple(tc_l.shape)}, expected {n_tiles} tiles"
        )
    if int(to_l[0]) != 0 or int(to_l[-1]) != codes.numel():
        raise ValueError("Invalid tile_off bounds vs codes length")

    dev = codes.device
    tiles_i8 = torch.empty((n_tiles, TILE_ELEMS_V6), dtype=torch.int8, device=dev)
    for cid in sorted({int(x) for x in tc_l.tolist()}):
        spec = code_spec_v6(cid)
        mask = tc_l == cid
        idx = torch.nonzero(mask, as_tuple=False).reshape(-1)
        starts = to_l[idx]
        ends = to_l[idx + 1]
        if not bool(((ends - starts) == spec.n_words).all()):
            raise ValueError(
                f"Tile word length mismatch for {spec.name} (expected {spec.n_words})"
            )
        w_offsets = (
            starts[:, None]
            + torch.arange(spec.n_words, device=dev, dtype=torch.int64)[None, :]
        )
        tile_words = codes[w_offsets]  # [M_c, n_words]
        if spec.fam == 5:
            dec = unpack_plain6_tiles_v6(tile_words, strict=strict)
        elif spec.fam == 6:
            dec = unpack_plain8_tiles_v6(tile_words, strict=strict)
        elif spec.fam == 7:
            dec = unpack_plain7_tiles_v6(tile_words, strict=strict)
        else:
            dec = _decode_u24_tile_batch_v6(spec, tile_words, cb3_a=cb3_a, cb3_b=cb3_b)
        tiles_i8.index_copy_(0, idx, dec)

    return (
        tiles_i8.reshape(n_rt, n_kt, TILE_H_V6, TILE_W_V6)
        .permute(0, 2, 1, 3)
        .reshape(rows, cols)
    )


# ---------------------------------------------------------------------------
# HI2V6Tensor Container & Serialization
# ---------------------------------------------------------------------------


@dataclass
class HI2V6Tensor:
    """Flat per-tensor container for HI2 v6.0 / v6.1 (16x16 tiles, outer row_scale + optional blk_scale)."""

    codes: torch.Tensor  # int32 [total_words]
    tile_off: torch.Tensor  # int32 [n_tiles + 1]
    tile_code_id: torch.Tensor  # uint8 [n_tiles]
    row_scale: torch.Tensor  # float32 [R] (outer_svh scale * codec scale)
    shape: tuple[int, int]
    rot_in: int = 128
    rot_out: int = 1
    outer_svh: bool = True
    col_seed: int = SEED_COL
    row_seed: int = SEED_ROW
    col_off: int = 0
    row_off: int = 0
    cb3_a: torch.Tensor | None = None  # optional int8[8]
    cb3_b: torch.Tensor | None = None  # optional int8[8]
    blk_scale: torch.Tensor | None = None  # optional float16[R, K // blk_k] (v6.1)
    blk_k: int = 0  # block size along K for blk_scale (0 when None)
    slim: bool = False  # v6.3 wire: per-strip tile_code_id, tile_off derived


def _validate_rot_params_v6(
    r: int, k: int, rot_in: int, rot_out: int
) -> tuple[int, int]:
    if rot_in not in SUPPORTED_ROT_IN_V6:
        raise ValueError(f"rot_in must be in {SUPPORTED_ROT_IN_V6}, got {rot_in}")
    if rot_out not in SUPPORTED_ROT_OUT_V6:
        raise ValueError(f"rot_out must be in {SUPPORTED_ROT_OUT_V6}, got {rot_out}")
    if r <= 0 or r % TILE_H_V6:
        raise ValueError(f"R={r} must be a positive multiple of 16")
    if k <= 0 or k % rot_in:
        raise ValueError(f"K={k} must be a positive multiple of rot_in={rot_in}")
    if rot_out > 1 and r % rot_out:
        raise ValueError(f"R={r} must be a positive multiple of rot_out={rot_out}")
    return rot_in, rot_out


def _validate_blk_scale_v6(
    blk_scale: torch.Tensor | None,
    r: int,
    k: int,
    rot_in: int,
    blk_k: int = 0,
    label: str = "blk_scale",
) -> tuple[torch.Tensor | None, int]:
    if blk_scale is None:
        if blk_k != 0:
            raise ValueError(f"{label}: blk_k={blk_k} set without blk_scale tensor")
        return None, 0
    if blk_scale.dtype != torch.float16:
        raise ValueError(f"{label}: expected float16, got {blk_scale.dtype}")
    if blk_scale.ndim != 2 or blk_scale.shape[0] != r or blk_scale.shape[1] <= 0:
        raise ValueError(
            f"{label}: invalid shape {tuple(blk_scale.shape)} for R={r}, K={k}"
        )
    n_bk = int(blk_scale.shape[1])
    if k % n_bk != 0:
        raise ValueError(f"{label}: K={k} not divisible by n_blocks={n_bk}")
    inferred_bk = k // n_bk
    if blk_k > 0 and blk_k != inferred_bk:
        raise ValueError(f"{label}: blk_k={blk_k} != K // n_blocks ({inferred_bk})")
    if inferred_bk <= 0 or inferred_bk % rot_in != 0:
        raise ValueError(
            f"{label}: block size blk_k={inferred_bk} must be a positive multiple of rot_in={rot_in}"
        )
    if not bool(torch.isfinite(blk_scale).all()) or bool((blk_scale <= 0).any()):
        raise ValueError(f"{label}: must be finite and strictly positive")
    return blk_scale, inferred_bk


def _normalize_cb3_override(cb: torch.Tensor | None, label: str) -> torch.Tensor | None:
    if cb is None:
        return None
    t = cb.detach().to(torch.int64).cpu()
    if t.shape != (8,):
        raise ValueError(f"{label} shape {tuple(t.shape)} != (8,)")
    if int(t.min()) < -127 or int(t.max()) > 127:
        raise ValueError(f"{label} entries must lie in [-127, +127]")
    if not torch.equal(t, -t.flip(0)):
        raise ValueError(f"{label} must be anti-symmetric around 0")
    return t.to(torch.int8).clone()


def unpack_i8_stored_v6(t: HI2V6Tensor, *, strict: bool = True) -> torch.Tensor:
    """Decode all compressed tiles of ``t`` to signed ``int8[R, K]``."""
    return decode_tiles_v6(
        t.codes,
        t.tile_off,
        t.tile_code_id,
        t.shape[0],
        t.shape[1],
        cb3_a=t.cb3_a,
        cb3_b=t.cb3_b,
        strict=strict,
    )


def dequantize_v6(t: HI2V6Tensor, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Reconstruct ``W[R, K]`` from ``HI2V6Tensor`` matching ``docs/format-spec-v6.md``."""
    w = unpack_i8_stored_v6(t, strict=True).float()
    if t.blk_scale is not None:
        r, k = t.shape
        n_bk = int(t.blk_scale.shape[1])
        bk = k // n_bk
        bs = t.blk_scale.to(w.device, dtype=torch.float32)
        w = (w.reshape(r, n_bk, bk) * bs[:, :, None]).reshape(r, k)
    rs = t.row_scale.to(w.device, dtype=torch.float32).unsqueeze(-1)
    if t.outer_svh:
        if t.rot_out > 1:
            w = unrot_rows_1d(w, row_seed=t.row_seed, row_off=t.row_off, tile=t.rot_out)
        w = w * rs
    else:
        w = w * rs
        if t.rot_out > 1:
            w = unrot_rows_1d(w, row_seed=t.row_seed, row_off=t.row_off, tile=t.rot_out)
    w = unrot_1d(w, col_seed=t.col_seed, col_off=t.col_off, tile=t.rot_in)
    return w.to(dtype)


def _on_v6(t: HI2V6Tensor, device: torch.device | str) -> HI2V6Tensor:
    dev = torch.device(device)
    if t.codes.device == dev and (t.blk_scale is None or t.blk_scale.device == dev):
        return t
    return HI2V6Tensor(
        codes=t.codes.to(dev),
        tile_off=t.tile_off.to(dev),
        tile_code_id=t.tile_code_id.to(dev),
        row_scale=t.row_scale.to(dev),
        shape=t.shape,
        rot_in=t.rot_in,
        rot_out=t.rot_out,
        outer_svh=t.outer_svh,
        col_seed=t.col_seed,
        row_seed=t.row_seed,
        col_off=t.col_off,
        row_off=t.row_off,
        cb3_a=None if t.cb3_a is None else t.cb3_a.to(dev),
        cb3_b=None if t.cb3_b is None else t.cb3_b.to(dev),
        blk_scale=None if t.blk_scale is None else t.blk_scale.to(dev),
        blk_k=t.blk_k,
    )


def reference_linear_v6(
    x: torch.Tensor, t: HI2V6Tensor, *, mode: str = "a8_pertok"
) -> torch.Tensor:
    """Bit-accurate FP64 reference linear under ``a8_pertok`` (``sdot4``) or ``a16``."""
    if mode not in ("a8_pertok", "a16"):
        raise ValueError(f"mode must be 'a8_pertok' or 'a16', got {mode!r}")
    t = _on_v6(t, x.device)
    xd = x.double()
    x_rot = rot_activation(xd, col_seed=t.col_seed, col_off=t.col_off, tile=t.rot_in)
    q_w = unpack_i8_stored_v6(t, strict=True)  # int8[R, K]
    r, k = t.shape
    if t.blk_scale is None:
        if mode == "a8_pertok":
            q_x, delta_x = quantize_activation_pertok_i8(x_rot)
            acc_i32 = q_x.reshape(-1, k).to(torch.int64) @ q_w.to(torch.int64).T
            y_rot = acc_i32.reshape(*x.shape[:-1], r).double() * delta_x
        else:
            y_rot = x_rot.to(torch.float16).double() @ q_w.to(torch.float16).double().T
    else:
        n_bk = int(t.blk_scale.shape[1])
        bk = k // n_bk
        bs = t.blk_scale.double()  # [R, n_bk]
        if mode == "a8_pertok":
            q_x, delta_x = quantize_activation_pertok_i8(x_rot)
            qx_b = q_x.reshape(-1, n_bk, bk).to(torch.int64)
            qw_b = q_w.reshape(r, n_bk, bk).to(torch.int64)
            y_acc = torch.zeros(
                (qx_b.shape[0], r), dtype=torch.float64, device=x.device
            )
            for b in range(n_bk):
                acc_b = qx_b[:, b, :] @ qw_b[:, b, :].T
                y_acc += acc_b.double() * bs[:, b][None, :]
            y_rot = y_acc.reshape(*x.shape[:-1], r) * delta_x
        else:
            xr_b = x_rot.to(torch.float16).double().reshape(-1, n_bk, bk)
            qw_b = q_w.to(torch.float16).double().reshape(r, n_bk, bk)
            y_acc = torch.zeros(
                (xr_b.shape[0], r), dtype=torch.float64, device=x.device
            )
            for b in range(n_bk):
                y_acc += (xr_b[:, b, :] @ qw_b[:, b, :].T) * bs[:, b][None, :]
            y_rot = y_acc.reshape(*x.shape[:-1], r)

    rs = t.row_scale.double()
    if t.outer_svh:
        if t.rot_out > 1:
            y_rot = unrot_output(
                y_rot, row_seed=t.row_seed, row_off=t.row_off, tile=t.rot_out
            )
        y = y_rot * rs
    else:
        y = y_rot * rs
        if t.rot_out > 1:
            y = unrot_output(y, row_seed=t.row_seed, row_off=t.row_off, tile=t.rot_out)
    return y


def to_tensors_v6(
    t: HI2V6Tensor, base: str, *, slim: bool = False
) -> dict[str, torch.Tensor]:
    if slim:
        n_rt = t.shape[0] // TILE_H_V6
        n_kt = t.shape[1] // TILE_W_V6
        ids = t.tile_code_id.reshape(n_rt, n_kt)
        if not bool((ids == ids[:, :1]).all()):
            raise ValueError(
                f"{base}: v6.3 needs one codec per 16-row strip; strip ids differ"
            )
        out = {
            f"{base}.{TENSOR_PREFIX_V6}codes": t.codes.contiguous(),
            f"{base}.{TENSOR_PREFIX_V6}tile_code_id": ids[:, 0]
            .to(torch.uint8)
            .contiguous(),
            f"{base}.{TENSOR_PREFIX_V6}row_scale": t.row_scale.contiguous(),
        }
    else:
        out = {f"{base}.{TENSOR_PREFIX_V6}{f}": getattr(t, f) for f in FIELDS_V6}
    if t.cb3_a is not None:
        out[f"{base}.{TENSOR_PREFIX_V6}cb3_a"] = t.cb3_a.to(torch.int8)
    if t.cb3_b is not None:
        out[f"{base}.{TENSOR_PREFIX_V6}cb3_b"] = t.cb3_b.to(torch.int8)
    if t.blk_scale is not None:
        out[f"{base}.{TENSOR_PREFIX_V6}blk_scale"] = t.blk_scale.to(torch.float16)
    return out


def from_tensors_v6(
    d: dict[str, torch.Tensor],
    base: str,
    *,
    rot_in: int = 128,
    rot_out: int = 1,
    outer_svh: bool = True,
    col_seed: int = SEED_COL,
    row_seed: int = SEED_ROW,
    col_off: int = 0,
    row_off: int = 0,
) -> HI2V6Tensor:
    raw = {f: d.get(f"{base}.{TENSOR_PREFIX_V6}{f}") for f in FIELDS_V6}
    rs = raw["row_scale"]
    if rs is None:
        raise ValueError(f"{base}: missing hi2v6_row_scale")
    r = rs.numel()
    if r == 0 or rs.ndim != 1 or r % TILE_H_V6:
        raise ValueError(f"{base}: invalid row_scale length {r}")
    n_rt = r // TILE_H_V6
    codes = raw["codes"]
    if codes is None:
        raise ValueError(f"{base}: missing hi2v6_codes")
    slim = raw["tile_off"] is None
    n_tiles = 0
    if slim:
        cid = raw["tile_code_id"]
        if cid is None:
            raise ValueError(f"{base}: missing hi2v6_tile_code_id")
        tile_code_id, tile_off, n_kt = expand_slim_layout_v6(cid, codes.numel(), n_rt)
    else:
        n_tiles = raw["tile_code_id"].numel()
        if n_tiles == 0 or n_tiles % n_rt:
            raise ValueError(
                f"{base}: tile_code_id length {n_tiles} not divisible by {n_rt}"
            )
        n_kt = n_tiles // n_rt
        to_l = raw["tile_off"].to(torch.int64)
        if (
            to_l.shape != (n_tiles + 1,)
            or int(to_l[0]) != 0
            or int(to_l[-1]) != codes.numel()
        ):
            raise ValueError(f"{base}: invalid tile_off bounds")
        tile_off = raw["tile_off"]
        tile_code_id = raw["tile_code_id"]
    k = n_kt * TILE_W_V6
    _validate_rot_params_v6(r, k, rot_in, rot_out)

    cb3_a = _normalize_cb3_override(
        d.get(f"{base}.{TENSOR_PREFIX_V6}cb3_a"), f"{base}.hi2v6_cb3_a"
    )
    cb3_b = _normalize_cb3_override(
        d.get(f"{base}.{TENSOR_PREFIX_V6}cb3_b"), f"{base}.hi2v6_cb3_b"
    )
    blk_scale, blk_k = _validate_blk_scale_v6(
        d.get(f"{base}.{TENSOR_PREFIX_V6}blk_scale"),
        r,
        k,
        rot_in,
        label=f"{base}.hi2v6_blk_scale",
    )
    return HI2V6Tensor(
        codes=codes,
        tile_off=tile_off,
        tile_code_id=tile_code_id,
        row_scale=rs,
        shape=(r, k),
        rot_in=rot_in,
        rot_out=rot_out,
        outer_svh=outer_svh,
        col_seed=col_seed,
        row_seed=row_seed,
        col_off=col_off,
        row_off=row_off,
        cb3_a=cb3_a,
        cb3_b=cb3_b,
        blk_scale=blk_scale,
        blk_k=blk_k,
        slim=slim,
    )


def build_stack_v6(experts: list[list[HI2V6Tensor]]) -> dict[str, torch.Tensor]:
    """Stack ``experts[e][p]`` into concatenated ``v6.0/v6.1`` tensors with ``part_off``."""
    if not experts or not experts[0]:
        raise ValueError("empty v6 stack group")
    nparts = len(experts[0])
    first = experts[0][0]
    k = first.shape[1]
    has_cb3 = first.cb3_a is not None
    has_blk = first.blk_scale is not None
    blk_k = first.blk_k
    for e, parts in enumerate(experts):
        if len(parts) != nparts:
            raise ValueError(f"expert {e} has {len(parts)} parts, expected {nparts}")
        for p in parts:
            if p.shape[1] != k:
                raise ValueError(f"expert {e}: K={p.shape[1]} != {k}")
            if (
                p.rot_in != first.rot_in
                or p.rot_out != first.rot_out
                or p.outer_svh != first.outer_svh
                or p.col_seed != first.col_seed
                or p.row_seed != first.row_seed
                or p.col_off != first.col_off
                or p.row_off != first.row_off
            ):
                raise ValueError(f"expert {e}: inconsistent v6 transform metadata")
            if (p.cb3_a is not None) != has_cb3 or (p.cb3_b is not None) != has_cb3:
                raise ValueError("cb3_a/cb3_b present for some stacked slices only")
            if (p.blk_scale is not None) != has_blk or p.blk_k != blk_k:
                raise ValueError(
                    "blk_scale present or blk_k differs for some stacked slices only"
                )

    pieces = [p for parts in experts for p in parts]
    bases, total = [], 0
    for p in pieces:
        o = p.tile_off.to(torch.int64)
        if int(o[0]) != 0:
            raise ValueError("tile_off does not start at 0")
        bases.append(o[:-1] + total)
        total += int(o[-1])
    if total > INT32_MAX:
        raise ValueError(f"tile_off total {total} exceeds int32")
    out: dict[str, torch.Tensor] = {
        "codes": torch.cat([p.codes.reshape(-1) for p in pieces]),
        "tile_off": torch.cat(bases + [torch.tensor([total])]).to(torch.int32),
        "tile_code_id": torch.cat([p.tile_code_id.reshape(-1) for p in pieces]),
        "row_scale": torch.cat([p.row_scale.reshape(-1) for p in pieces]),
        STACK_MARK_V6: torch.cumsum(
            torch.tensor([0] + [p.shape[0] for p in pieces], dtype=torch.int64), 0
        ).to(torch.int32),
    }
    if has_cb3:
        out["cb3_a"] = torch.stack([p.cb3_a.to(torch.int8).cpu() for p in pieces])  # type: ignore[union-attr]
        out["cb3_b"] = torch.stack([p.cb3_b.to(torch.int8).cpu() for p in pieces])  # type: ignore[union-attr]
    if has_blk:
        out["blk_scale"] = torch.cat(
            [p.blk_scale.to(torch.float16).cpu() for p in pieces],
            dim=0,  # type: ignore[union-attr]
        )
    return out


def split_stack_v6(
    d: dict[str, torch.Tensor],
    nparts: int,
    *,
    rot_in: int = 128,
    rot_out: int = 1,
    outer_svh: bool = True,
    col_seed: int = SEED_COL,
    row_seed: int = SEED_ROW,
    col_off: int = 0,
    row_off: int = 0,
) -> list[list[HI2V6Tensor]]:
    """Inverse of :func:`build_stack_v6`."""
    po = d[STACK_MARK_V6].to(torch.int64)
    if (po.numel() - 1) % nparts:
        raise ValueError(
            f"part_off length {po.numel()} incompatible with nparts={nparts}"
        )
    e_count = (po.numel() - 1) // nparts
    r_tot = int(po[-1])
    if r_tot % TILE_H_V6:
        raise ValueError("stacked part_off rows must be divisible by 16")
    n_rt_tot = r_tot // TILE_H_V6
    tc = d["tile_code_id"]
    if tc.numel() % n_rt_tot:
        raise ValueError("tile_code_id count incompatible with part_off rows")
    n_kt = tc.numel() // n_rt_tot
    k = n_kt * TILE_W_V6
    to_l = d["tile_off"].to(torch.int64)
    has_cb3 = "cb3_a" in d and "cb3_b" in d
    has_blk = "blk_scale" in d
    blk_k = 0
    if has_blk:
        _, blk_k = _validate_blk_scale_v6(
            d["blk_scale"], r_tot, k, rot_in, label="stacked.hi2v6_blk_scale"
        )

    out: list[list[HI2V6Tensor]] = []
    idx = 0
    for _e in range(e_count):
        parts = []
        for _p in range(nparts):
            r0, r1 = int(po[idx]), int(po[idx + 1])
            if r0 % TILE_H_V6 or r1 % TILE_H_V6:
                raise ValueError("part_off bounds must be multiples of 16")
            t0 = (r0 // TILE_H_V6) * n_kt
            t1 = (r1 // TILE_H_V6) * n_kt
            w0, w1 = int(to_l[t0]), int(to_l[t1])
            cb_a = d["cb3_a"][idx].clone() if has_cb3 else None
            cb_b = d["cb3_b"][idx].clone() if has_cb3 else None
            bs_slice = d["blk_scale"][r0:r1].clone() if has_blk else None
            idx += 1
            parts.append(
                HI2V6Tensor(
                    codes=d["codes"][w0:w1].clone(),
                    tile_off=(to_l[t0 : t1 + 1] - w0).to(torch.int32),
                    tile_code_id=tc[t0:t1].clone(),
                    row_scale=d["row_scale"][r0:r1].clone(),
                    shape=(r1 - r0, k),
                    rot_in=rot_in,
                    rot_out=rot_out,
                    outer_svh=outer_svh,
                    col_seed=col_seed,
                    row_seed=row_seed,
                    col_off=col_off,
                    row_off=row_off,
                    cb3_a=cb_a,
                    cb3_b=cb_b,
                    blk_scale=bs_slice,
                    blk_k=blk_k,
                )
            )
        out.append(parts)
    return out


def expand_slim_layout_v6(
    cid: torch.Tensor, codes_len: int, n_rt: int
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """v6.3 per-strip code ids -> (per-tile ids, tile_off, n_kt); offsets derived."""
    if cid.ndim != 1 or cid.numel() != n_rt:
        raise ValueError(
            f"v6.3 tile_code_id must be [n_rt={n_rt}], got {tuple(cid.shape)}"
        )
    nws = [int(code_spec_v6(int(c)).n_words) for c in cid.tolist()]
    if any(n <= 0 for n in nws):
        raise ValueError("v6.3 unknown codec id")
    tot = sum(nws)
    if tot == 0 or codes_len % tot:
        raise ValueError(
            f"v6.3 codes {codes_len} is not a multiple of {tot} words/strip-set"
        )
    n_kt = codes_len // tot
    cid_t = cid.to(torch.uint8).repeat_interleave(n_kt)
    nw_t = torch.tensor(nws, dtype=torch.int64) * n_kt
    base = torch.cumsum(nw_t, 0) - nw_t
    kt = torch.arange(n_kt, dtype=torch.int64)
    offs = (
        base[:, None] + kt[None, :] * torch.tensor(nws, dtype=torch.int64)[:, None]
    ).reshape(-1)
    if offs.numel() != n_rt * n_kt or (offs < 0).any():
        raise ValueError("v6.3 derived tile offsets are invalid")
    off = torch.cat([offs, torch.tensor([codes_len], dtype=torch.int64)]).to(
        torch.int32
    )
    return cid_t, off, n_kt


def tensor_nbytes_v6(t: HI2V6Tensor) -> int:
    if getattr(t, "slim", False):
        n_rt = t.shape[0] // TILE_H_V6
        total = t.codes.numel() * 4 + n_rt + t.row_scale.numel() * 4
    else:
        total = sum(
            getattr(t, f).numel() * getattr(t, f).element_size() for f in FIELDS_V6
        )
    if t.cb3_a is not None:
        total += t.cb3_a.numel() * t.cb3_a.element_size()
    if t.cb3_b is not None:
        total += t.cb3_b.numel() * t.cb3_b.element_size()
    if t.blk_scale is not None:
        total += t.blk_scale.numel() * t.blk_scale.element_size()
    return int(total)


def tensor_bpw_v6(t: HI2V6Tensor) -> float:
    return (8.0 * tensor_nbytes_v6(t)) / max(t.shape[0] * t.shape[1], 1)


def _read_v6_fields(f, base: str, keys: set[str]) -> dict[str, torch.Tensor]:
    # v6.2 slim containers omit tile_off; from_tensors_v6 derives it.
    out: dict[str, torch.Tensor] = {}
    for fld in FIELDS_V6:
        k = f"{base}.{TENSOR_PREFIX_V6}{fld}"
        if k in keys:
            out[fld] = f.get_tensor(k)
    for opt in (STACK_MARK_V6, "cb3_a", "cb3_b", "blk_scale"):
        k = f"{base}.{TENSOR_PREFIX_V6}{opt}"
        if k in keys:
            out[opt] = f.get_tensor(k)
    return out


class HI2V6Checkpoint:
    """Read access to HI2 v6.0 single, stacked MoE, and optional v5 row-table checkpoints."""

    def __init__(self, d: str | Path) -> None:
        import json

        from .checkpoint import weight_map
        from .format_v5 import GROUPS_V5, TENSOR_PREFIX_V5

        self.dir = Path(d)
        self.wmap = weight_map(self.dir)
        cfg_path = self.dir / "config.json"
        qc = (
            json.loads(cfg_path.read_text()).get("quantization_config", {})
            if cfg_path.exists()
            else {}
        )
        self.qc = qc
        self.rot_in = int(qc.get("rot_in", 128))
        self.rot_out = int(qc.get("rot_out", 1))
        self.outer_svh = bool(qc.get("outer_svh", True))
        self.col_seed = int(qc.get("col_seed", SEED_COL))
        self.row_seed = int(qc.get("row_seed", SEED_ROW))
        self.col_off = int(qc.get("col_off", 0))
        self.row_off = int(qc.get("row_off", 0))
        self.layer_overrides: dict[str, dict] = dict(qc.get("layer_overrides", {}))
        self.groups = {
            **GROUPS_V5,
            **{g: tuple(p) for g, p in qc.get("moe_stacks", {}).items()},
        }
        mark = f".{TENSOR_PREFIX_V6}{STACK_MARK_V6}"
        codes_sfx = f".{TENSOR_PREFIX_V6}codes"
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
        self._cache: dict[str, list[list[HI2V6Tensor]]] = {}

    def close(self) -> None:
        self._handles.clear()
        self._keys.clear()
        self._cache.clear()

    def __enter__(self) -> HI2V6Checkpoint:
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
        from .format_v5 import TENSOR_PREFIX_V5

        for sfx in (
            f"{TENSOR_PREFIX_V6}codes",
            f"{TENSOR_PREFIX_V5}row_i8",
            f"{TENSOR_PREFIX_V5}row_codes",
        ):
            key = f"{base}.{sfx}"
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

    def members(self, stack: str) -> list[list[HI2V6Tensor]]:
        if stack in self._cache:
            return self._cache[stack]
        shard = self.shard(stack)
        f, keys = self._open(shard)
        ri, ro = self._overrides_for(stack)
        out = split_stack_v6(
            _read_v6_fields(f, stack, keys),
            len(self.parts(stack)),
            rot_in=ri,
            rot_out=ro,
            outer_svh=self.outer_svh,
            col_seed=self.col_seed,
            row_seed=self.row_seed,
            col_off=self.col_off,
            row_off=self.row_off,
        )
        if len(self._cache) >= 4:
            self._cache.pop(next(iter(self._cache)))
        self._cache[stack] = out
        return out

    def get(self, base: str) -> HI2V6Tensor:
        from .format_v5 import PART_GROUP_V5
        from .moe import expert_parts

        if base in self.single:
            shard = self.shard(base)
            f, keys = self._open(shard)
            prefix = f"{base}.{TENSOR_PREFIX_V6}"
            raw = {f"{prefix}{k}": v for k, v in _read_v6_fields(f, base, keys).items()}
            ri, ro = self._overrides_for(base)
            return from_tensors_v6(
                raw,
                base,
                rot_in=ri,
                rot_out=ro,
                outer_svh=self.outer_svh,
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
        from .format_v5 import TENSOR_PREFIX_V5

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
        return from_row_table_tensors_v5(raw, base)

    def logical(self) -> list[str]:
        from safetensors import safe_open

        names = list(self.single)
        for s in self.stacked:
            parts = self.parts(s)
            with safe_open(self.dir / self.shard(s), "pt") as f:
                n = f.get_slice(f"{s}.{TENSOR_PREFIX_V6}part_off").get_shape()[0]
            pre = s.rpartition(".")[0]
            for e in range((n - 1) // len(parts)):
                for p in parts:
                    names.append(f"{pre}.{e}.{p}")
        return sorted(names)


__all__ = [
    "CODES_V6",
    "CODEBOOKS_V6",
    "CODE_ID_TO_NAME",
    "CODE_ID_TO_SPEC",
    "CODE_NAME_TO_ID",
    "DEFAULT_CB3_A",
    "DEFAULT_CB3_B",
    "DEFAULT_CB4_A",
    "DEFAULT_CB4_B",
    "FIELDS_V6",
    "FORMAT_VERSION_V60",
    "FORMAT_VERSION_V61",
    "FORMAT_VERSION_V62",
    "FORMAT_VERSION_V63",
    "HIP_MODE_TO_CODE_NAME",
    "HI2V5RowTable",
    "HI2V6Checkpoint",
    "HI2V6Tensor",
    "PROFILES_V6",
    "QUANT_METHOD_V6",
    "STACK_MARK_V6",
    "SUPPORTED_ROT_IN_V6",
    "SUPPORTED_ROT_OUT_V6",
    "SUPPORTED_V6_VERSIONS",
    "expand_slim_layout_v6",
    "TENSOR_PREFIX_V6",
    "TILE_ELEMS_V6",
    "TILE_H_V6",
    "TILE_W_V6",
    "U24_K0",
    "U24_K1",
    "V6CodeSpec",
    "build_stack_v6",
    "code_bpw_v6",
    "code_spec_v6",
    "code_words_v6",
    "decode_tile_v6",
    "decode_tiles_v6",
    "dequantize_row_table_v5",
    "dequantize_v6",
    "from_row_table_tensors_v5",
    "from_tensors_v6",
    "pack_plain6_tiles_v6",
    "pack_plain7_tiles_v6",
    "pack_plain8_tiles_v6",
    "quantize_row_table_int8_v5",
    "quantize_row_table_packed_v5",
    "reference_linear_v6",
    "scale_cb3_table",
    "select_v6_code_plan",
    "split_stack_v6",
    "tensor_bpw_v6",
    "tensor_nbytes_v6",
    "to_row_table_tensors_v5",
    "to_tensors_v6",
    "unpack_i8_stored_v6",
    "unpack_plain6_tiles_v6",
    "unpack_plain7_tiles_v6",
    "unpack_plain8_tiles_v6",
]
