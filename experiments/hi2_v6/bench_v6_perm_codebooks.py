#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""CPU rate-distortion study for RDNA2 u24_perm_gauss and state cross-mixing.

Compares three RDNA2-native zero-a_sum zero-LDS u24 codebook families across
a complete 0.25-bpw grid (2.00..4.25 bpw) to answer all 9 target bitrates
(2.0, 2.5, 2.9, 3.0, 3.2, 3.5, 3.8, 4.0, 4.25 bpw):
1. Current HI2 v6.0 suite (``u24_tri``, ``u24_ih4``, ``u24_q2z``)
2. ``u24_perm_gauss`` (``1 __umul24`` + ``v_perm_b32`` SGPR Gaussian tables):
   ``u24_p3sum``, ``u24_p3sum_wide``, ``u24_p4_lm``, ``u24_p4sum``
3. Cross-mixed 24-bit state ``x ^ (x >> 11)`` before ``__umul24`` (``*_xmix``)

Every codec is verified bit-exact against 32-bit unsigned SWAR arithmetic
and circular MSB-first + fine bitstream roundtrip (max_abs_diff == 0).
"""

from __future__ import annotations

import json
import math
import os
import time
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

import bench_trellis_sqnr as base
import numpy as np
import torch

OUT_DIR = Path(__file__).resolve().parent
RESULTS_JSON = OUT_DIR / "perm_codebook_results.json"

U24_K0 = base.U24_K0
U24_K1 = base.U24_K1

# Symmetric zero-mean SGPR permutation lookup tables (int8 in [-127, 127])
CB3_A = np.array([-38, -20, -10, -3, 3, 10, 20, 38], dtype=np.int32)
CB3_B = np.array([-21, -11, -5, -1, 1, 5, 11, 21], dtype=np.int32)

CB3W_A = np.array([-45, -21, -9, -3, 3, 9, 21, 45], dtype=np.int32)
CB3W_B = np.array([-22, -10, -4, -1, 1, 4, 10, 22], dtype=np.int32)

# Scaled 4-bit Lloyd-Max Gaussian codebook (max_abs = 64 -> leaves room up to f=3)
CB4_LM = np.array(
    [-64, -48, -38, -29, -22, -16, -9, -3, 3, 9, 16, 22, 29, 38, 48, 64],
    dtype=np.int32,
)

# 256-level sum of two 4-bit Gaussian tables (max_abs = 54 + 26 = 80)
CB4_A = np.array(
    [-54, -40, -30, -23, -17, -12, -7, -2, 2, 7, 12, 17, 23, 30, 40, 54],
    dtype=np.int32,
)
CB4_B = np.array(
    [-26, -18, -14, -10, -7, -5, -3, -1, 1, 3, 5, 7, 10, 14, 18, 26],
    dtype=np.int32,
)


@dataclass
class PermBenchRow:
    """Single CPU SQNR benchmark result."""

    signal: str
    codec: str
    group: str
    bpw: float
    n_tiles: int
    beam_width: int
    L: int
    kS_c: int
    fine_bits: int
    fine_delta: float
    best_gain: float
    sqnr_fixed_gain_db: float
    sqnr_tile_opt_db: float
    mse_fixed_gain: float
    mse_tile_opt: float
    rdna2_valu_per_4w: int
    roundtrip_ok: bool
    elapsed_s: float


# ---------------------------------------------------------------------------
# Codebook evaluators (bit-exact with RDNA2 __umul24 + v_perm_b32 SWAR)
# ---------------------------------------------------------------------------


def _xmix(states: np.ndarray) -> np.ndarray:
    """1-cycle state cross-mix: x ^ (x >> 11) in 24-bit window."""
    return (states ^ (states >> 11)) & 0xFFFFFF


def _extract_bytes_i32(word: np.ndarray) -> list[np.ndarray]:
    return [((word >> (8 * k)) & 0xFF).astype(np.int32) for k in range(4)]


def _eval_perm3_sum(
    states: np.ndarray,
    phase: int,
    cb_a: np.ndarray,
    cb_b: np.ndarray,
    xmix: bool,
) -> np.ndarray:
    s = _xmix(states) if xmix else states
    a = (s * U24_K0[phase]) & 0xFFFFFFFF
    vals = []
    for k in range(4):
        byte_k = ((a >> (8 * k)) & 0xFF).astype(np.int32)
        hi = (byte_k >> 5) & 7
        lo = (byte_k >> 1) & 7
        vals.append((cb_a[hi] + cb_b[lo]).astype(np.float32))
    return np.stack(vals, axis=-1)


def _eval_perm4_lut(
    states: np.ndarray,
    phase: int,
    cb4: np.ndarray,
    xmix: bool,
) -> np.ndarray:
    s = _xmix(states) if xmix else states
    a = (s * U24_K0[phase]) & 0xFFFFFFFF
    vals = []
    for k in range(4):
        idx = ((a >> (8 * k + 4)) & 0xF).astype(np.int32)
        vals.append(cb4[idx].astype(np.float32))
    return np.stack(vals, axis=-1)


def _eval_perm4_sum(
    states: np.ndarray,
    phase: int,
    cb4_a: np.ndarray,
    cb4_b: np.ndarray,
    xmix: bool,
) -> np.ndarray:
    s = _xmix(states) if xmix else states
    a = (s * U24_K0[phase]) & 0xFFFFFFFF
    vals = []
    for k in range(4):
        byte_k = ((a >> (8 * k)) & 0xFF).astype(np.int32)
        hi = (byte_k >> 4) & 0xF
        lo = byte_k & 0xF
        vals.append((cb4_a[hi] + cb4_b[lo]).astype(np.float32))
    return np.stack(vals, axis=-1)


def _fn_u24_tri(states: np.ndarray, phase: int) -> np.ndarray:
    return base._fn_u24_tri(states, phase)


def _fn_u24_tri_xmix(states: np.ndarray, phase: int) -> np.ndarray:
    return base._fn_u24_tri(_xmix(states), phase)


def _fn_u24_ih4(states: np.ndarray, phase: int) -> np.ndarray:
    return base._fn_u24_ih4(states, phase)


def _fn_u24_q2z_centered(states: np.ndarray, phase: int) -> np.ndarray:
    # Unbiased zero-mean center: sum4(A) - 15 in [-15, +15].
    # For f=2, d=2: (c - 15) + 2*(2f - 3) == c + 4f - 21 (matches u24_q2z_k4).
    return base._fn_u24_q2_coarse(states, phase) - 15.0


def _fn_u24_p3sum(states: np.ndarray, phase: int) -> np.ndarray:
    return _eval_perm3_sum(states, phase, CB3_A, CB3_B, xmix=False)


def _fn_u24_p3sum_xmix(states: np.ndarray, phase: int) -> np.ndarray:
    return _eval_perm3_sum(states, phase, CB3_A, CB3_B, xmix=True)


def _fn_u24_p3sum_wide(states: np.ndarray, phase: int) -> np.ndarray:
    return _eval_perm3_sum(states, phase, CB3W_A, CB3W_B, xmix=False)


def _fn_u24_p3sum_wide_xmix(states: np.ndarray, phase: int) -> np.ndarray:
    return _eval_perm3_sum(states, phase, CB3W_A, CB3W_B, xmix=True)


def _fn_u24_p4_lm(states: np.ndarray, phase: int) -> np.ndarray:
    return _eval_perm4_lut(states, phase, CB4_LM, xmix=False)


def _fn_u24_p4sum(states: np.ndarray, phase: int) -> np.ndarray:
    return _eval_perm4_sum(states, phase, CB4_A, CB4_B, xmix=False)


def _fn_u24_p4sum_xmix(states: np.ndarray, phase: int) -> np.ndarray:
    return _eval_perm4_sum(states, phase, CB4_A, CB4_B, xmix=True)


CODEC_META: dict[str, dict[str, object]] = {
    "u24_tri": {
        "group": "1_v6_baseline",
        "fn": _fn_u24_tri,
        "max_abs": 15,
        "valu_f0": 7,
        "valu_f12": 10,
        "valu_f3": 11,
        "bpw_range": (2.0, 4.25),
    },
    "u24_ih4": {
        "group": "1_v6_baseline",
        "fn": _fn_u24_ih4,
        "max_abs": 30,
        "valu_f0": 12,
        "valu_f12": 16,
        "valu_f3": 16,
        "bpw_range": (3.25, 4.25),
    },
    "u24_q2z": {
        "group": "1_v6_baseline",
        "fn": _fn_u24_q2z_centered,
        "max_abs": 15,
        "valu_f0": 10,
        "valu_f12": 11,
        "valu_f3": 12,
        "bpw_range": (3.5, 4.25),
    },
    "u24_p3sum": {
        "group": "2_perm_gauss",
        "fn": _fn_u24_p3sum,
        "max_abs": 59,
        "valu_f0": 10,
        "valu_f12": 12,
        "valu_f3": 13,
        "bpw_range": (2.0, 4.25),
    },
    "u24_p3sum_wide": {
        "group": "2_perm_gauss",
        "fn": _fn_u24_p3sum_wide,
        "max_abs": 67,
        "valu_f0": 10,
        "valu_f12": 12,
        "valu_f3": 13,
        "bpw_range": (2.0, 4.25),
    },
    "u24_p4_lm": {
        "group": "2_perm_gauss",
        "fn": _fn_u24_p4_lm,
        "max_abs": 64,
        "valu_f0": 9,
        "valu_f12": 11,
        "valu_f3": 12,
        "bpw_range": (2.0, 4.25),
    },
    "u24_p4sum": {
        "group": "2_perm_gauss",
        "fn": _fn_u24_p4sum,
        "max_abs": 80,
        "valu_f0": 15,
        "valu_f12": 17,
        "valu_f3": 18,
        "bpw_range": (2.0, 4.25),
    },
    "u24_tri_xmix": {
        "group": "3_xmix",
        "fn": _fn_u24_tri_xmix,
        "max_abs": 15,
        "valu_f0": 9,
        "valu_f12": 12,
        "valu_f3": 13,
        "bpw_range": (2.0, 4.25),
    },
    "u24_p3sum_xmix": {
        "group": "3_xmix",
        "fn": _fn_u24_p3sum_xmix,
        "max_abs": 59,
        "valu_f0": 12,
        "valu_f12": 14,
        "valu_f3": 15,
        "bpw_range": (2.0, 4.25),
    },
    "u24_p3sum_wide_xmix": {
        "group": "3_xmix",
        "fn": _fn_u24_p3sum_wide_xmix,
        "max_abs": 67,
        "valu_f0": 12,
        "valu_f12": 14,
        "valu_f3": 15,
        "bpw_range": (2.0, 4.25),
    },
    "u24_p4sum_xmix": {
        "group": "3_xmix",
        "fn": _fn_u24_p4sum_xmix,
        "max_abs": 80,
        "valu_f0": 17,
        "valu_f12": 19,
        "valu_f3": 20,
        "bpw_range": (2.0, 4.25),
    },
}


# ---------------------------------------------------------------------------
# Hardware SWAR verification (v_perm_b32 emulation + zero-borrow check)
# ---------------------------------------------------------------------------


def _v_perm_b32(src1: int, src0: int, sel: int) -> int:
    """Exact RDNA2 v_perm_b32 emulation over two 32-bit registers."""
    out = 0
    for lane in range(4):
        s = (sel >> (8 * lane)) & 0xFF
        idx = s & 7
        src = src1 if idx >= 4 else src0
        b = (src >> (8 * (idx & 3))) & 0xFF
        out |= b << (8 * lane)
    return out


def _pack_u8_pair(arr: np.ndarray, offset: int) -> tuple[int, int]:
    vals = [int(v + offset) for v in arr]
    assert all(0 <= v <= 255 for v in vals), f"Byte overflow in table pack: {vals}"
    lo = vals[0] | (vals[1] << 8) | (vals[2] << 16) | (vals[3] << 24)
    hi = vals[4] | (vals[5] << 8) | (vals[6] << 16) | (vals[7] << 24)
    return lo, hi


def _to_i8_list(word: int) -> list[int]:
    out = []
    for k in range(4):
        b = (word >> (8 * k)) & 0xFF
        out.append(b - 256 if b >= 128 else b)
    return out


def verify_swar_and_stats() -> dict[str, dict[str, float]]:
    """Verify hardware v_perm_b32 SWAR bit-identities and measure raw stats."""
    rng = np.random.default_rng(77)

    a_lo, a_hi = _pack_u8_pair(CB3_A, 38)
    b_lo, b_hi = _pack_u8_pair(CB3_B, 21)
    aw_lo, aw_hi = _pack_u8_pair(CB3W_A, 45)
    bw_lo, bw_hi = _pack_u8_pair(CB3W_B, 22)
    lm0, lm1 = _pack_u8_pair(CB4_LM[:8], 128)
    lm2, lm3 = _pack_u8_pair(CB4_LM[8:], 128)
    p4a0, p4a1 = _pack_u8_pair(CB4_A[:8], 54)
    p4a2, p4a3 = _pack_u8_pair(CB4_A[8:], 54)
    p4b0, p4b1 = _pack_u8_pair(CB4_B[:8], 26)
    p4b2, p4b3 = _pack_u8_pair(CB4_B[8:], 26)

    for _ in range(10_000):
        x = int(rng.integers(0, 1 << 24))
        p = int(rng.integers(0, 4))
        a = (x * U24_K0[p]) & 0xFFFFFFFF

        # 1. u24_p3sum via v_perm_b32 (offset 59 = 38 + 21 -> bias 128 - 59 = 69)
        hi3 = (a >> 5) & 0x07070707
        lo3 = (a >> 1) & 0x07070707
        pa = _v_perm_b32(a_hi, a_lo, hi3)
        pb = _v_perm_b32(b_hi, b_lo, lo3)
        qs = ((pa + pb + 0x45454545) & 0xFFFFFFFF) ^ 0x80808080
        ref = (
            _fn_u24_p3sum(np.array([x], dtype=np.uint64), p)[0]
            .astype(np.int32)
            .tolist()
        )
        assert _to_i8_list(qs) == ref

        # 2. u24_p3sum_wide via v_perm_b32 (offset 67 = 45 + 22 -> bias 128 - 67 = 61)
        paw = _v_perm_b32(aw_hi, aw_lo, hi3)
        pbw = _v_perm_b32(bw_hi, bw_lo, lo3)
        qsw = ((paw + pbw + 0x3D3D3D3D) & 0xFFFFFFFF) ^ 0x80808080
        refw = (
            _fn_u24_p3sum_wide(np.array([x], dtype=np.uint64), p)[0]
            .astype(np.int32)
            .tolist()
        )
        assert _to_i8_list(qsw) == refw

        # 3. u24_p4_lm via 3x v_perm_b32 SGPR ladder
        idx4 = (a >> 4) & 0x0F0F0F0F
        idx3 = idx4 & 0x07070707
        lo_p = _v_perm_b32(lm1, lm0, idx3)
        hi_p = _v_perm_b32(lm3, lm2, idx3)
        sel = ((idx4 >> 1) & 0x04040404) | 0x03020100
        q_lm = _v_perm_b32(hi_p, lo_p, sel) ^ 0x80808080
        ref_lm = (
            _fn_u24_p4_lm(np.array([x], dtype=np.uint64), p)[0]
            .astype(np.int32)
            .tolist()
        )
        assert _to_i8_list(q_lm) == ref_lm

        # 4. u24_p4sum via 6x v_perm_b32 + SWAR add (offset 80 = 54 + 26 -> bias 128 - 80 = 48)
        lo4 = a & 0x0F0F0F0F
        i3_h = idx4 & 0x07070707
        i3_l = lo4 & 0x07070707
        a_out = _v_perm_b32(
            _v_perm_b32(p4a3, p4a2, i3_h),
            _v_perm_b32(p4a1, p4a0, i3_h),
            ((idx4 >> 1) & 0x04040404) | 0x03020100,
        )
        b_out = _v_perm_b32(
            _v_perm_b32(p4b3, p4b2, i3_l),
            _v_perm_b32(p4b1, p4b0, i3_l),
            ((lo4 >> 1) & 0x04040404) | 0x03020100,
        )
        q_p4s = ((a_out + b_out + 0x30303030) & 0xFFFFFFFF) ^ 0x80808080
        ref_p4s = (
            _fn_u24_p4sum(np.array([x], dtype=np.uint64), p)[0]
            .astype(np.int32)
            .tolist()
        )
        assert _to_i8_list(q_p4s) == ref_p4s

    # Verify zero byte-lane overflow across fine bits f=1,2,3
    for cname, meta in CODEC_META.items():
        m_abs = int(meta["max_abs"])
        for fb, d_list in [
            (1, _candidate_deltas(m_abs, 1)),
            (2, _candidate_deltas(m_abs, 2)),
            (3, _candidate_deltas(m_abs, 3)),
        ]:
            sym = (1 << fb) - 1
            for d in d_list:
                assert m_abs + int(d) * sym <= 127, (
                    f"{cname} overflows 127 at f={fb}, d={d}"
                )

    stats: dict[str, dict[str, float]] = {}
    states = rng.integers(0, 1 << 24, size=100_000, dtype=np.uint64)
    for cname, meta in CODEC_META.items():
        fn: Callable[[np.ndarray, int], np.ndarray] = meta["fn"]  # type: ignore[assignment]
        c = fn(states, 0)
        mean_v = float(c.mean())
        std_v = float(c.std())
        z = (c - mean_v) / max(std_v, 1e-6)
        kurt = float((z**4).mean() - 3.0)
        corr = float(np.max(np.abs(np.corrcoef(c.T) - np.eye(4))))
        stats[cname] = {
            "mean": round(mean_v, 4),
            "std": round(std_v, 4),
            "max_over_std": round(float(np.abs(c).max()) / max(std_v, 1e-6), 3),
            "excess_kurtosis": round(kurt, 3),
            "max_byte_lane_corr": round(corr, 5),
        }
        print(
            f"stat {cname:20s}: mean={mean_v:+.3f} std={std_v:5.2f} "
            f"peak={stats[cname]['max_over_std']:.2f}σ kurt={kurt:+.2f} corr={corr:.5f}"
        )
    return stats


# ---------------------------------------------------------------------------
# Fine-bit packing (f=1, 2, 3) + vectorized Viterbi encoder
# ---------------------------------------------------------------------------


def _candidate_deltas(max_coarse: int, fine_bits: int) -> list[float]:
    """Legal integer fine deltas such that max_coarse + d * ((1<<f)-1) <= 127."""
    sym = (1 << fine_bits) - 1
    max_d = (127 - max_coarse) // sym
    raw = [1, 2, 3, 4, 6, 8, 10, 12, 16, 20, 24]
    out = [float(d) for d in raw if d <= max_d]
    return out if out else [float(max(1, max_d))]


def pack_fine_words(fines: np.ndarray, fine_bits: int) -> np.ndarray:
    """Pack [N, 64, 4] byte-lane fine codes (f in {1, 2, 3}) into uint32 words."""
    n_tiles = fines.shape[0]
    if fine_bits in (1, 2):
        words_cnt = 8 * fine_bits
        steps_per_word = 64 // words_cnt
        wf = np.zeros((n_tiles, words_cnt), dtype=np.uint32)
        for t in range(64):
            ft = fines[:, t, :].astype(np.uint32)
            byte_word = ft[:, 0] | (ft[:, 1] << 8) | (ft[:, 2] << 16) | (ft[:, 3] << 24)
            wf[:, t // steps_per_word] |= byte_word << (
                fine_bits * (t % steps_per_word)
            )
        return wf
    if fine_bits == 3:
        # 24 words total: 8 words per fine bit-plane for clean 1-cycle byte-lane extraction
        wf = np.zeros((n_tiles, 24), dtype=np.uint32)
        for bp in range(3):
            for t in range(64):
                ft = (fines[:, t, :].astype(np.uint32) >> bp) & 1
                bw = ft[:, 0] | (ft[:, 1] << 8) | (ft[:, 2] << 16) | (ft[:, 3] << 24)
                wf[:, bp * 8 + (t >> 3)] |= bw << (t & 7)
        return wf
    raise ValueError(f"Unsupported fine_bits={fine_bits}")


def read_fine_word(wf: np.ndarray, t: int, fine_bits: int) -> np.ndarray:
    """Decode step t fine values [N, 4] float32 from packed uint32 words."""
    if fine_bits == 1:
        w = (wf[:, t >> 3] >> (t & 7)) & 0x01010101
    elif fine_bits == 2:
        w = (wf[:, t >> 2] >> (2 * (t & 3))) & 0x03030303
    elif fine_bits == 3:
        b0 = (wf[:, 0 + (t >> 3)] >> (t & 7)) & 0x01010101
        b1 = (wf[:, 8 + (t >> 3)] >> (t & 7)) & 0x01010101
        b2 = (wf[:, 16 + (t >> 3)] >> (t & 7)) & 0x01010101
        w = b0 | (b1 << 1) | (b2 << 2)
    else:
        raise ValueError(f"Unsupported fine_bits={fine_bits}")
    return np.stack([(w >> (8 * k)) & 0xFF for k in range(4)], axis=-1).astype(
        np.float32
    )


def estimate_std(
    fn: Callable[[np.ndarray, int], np.ndarray],
    fine_bits: int,
    fine_delta: float,
    L: int = 24,
) -> float:
    """Empirical std across random states and phases."""
    rng = np.random.default_rng(7)
    states = rng.integers(0, 1 << L, size=60_000, dtype=np.uint64)
    sym = float((1 << fine_bits) - 1) if fine_bits > 0 else 0.0
    parts = []
    for p in range(4):
        c = fn(states, p)
        if fine_bits > 0:
            f = rng.integers(0, 1 << fine_bits, size=(60_000, 4)).astype(np.float32)
            c = c + fine_delta * (2.0 * f - sym)
        parts.append(c)
    return float(np.concatenate(parts, axis=0).std())


def _step_score_and_fine(
    fine_bits: int,
    fine_delta: float,
    coarse_np: np.ndarray,
    target_step: np.ndarray,
    raw_scale: float,
) -> tuple[np.ndarray, np.ndarray | None]:
    y = target_step * raw_scale
    if fine_bits == 0:
        return ((coarse_np - y) ** 2).sum(axis=-1), None
    sym_center = float((1 << fine_bits) - 1)
    half_span = 0.5 * sym_center
    f_opt = np.clip(
        np.rint(((y - coarse_np) / (2.0 * fine_delta)) + half_span),
        0.0,
        sym_center,
    )
    total = coarse_np + fine_delta * (2.0 * f_opt - sym_center)
    return ((total - y) ** 2).sum(axis=-1), f_opt.astype(np.uint8)


def encode_viterbi(
    x: torch.Tensor,
    fn: Callable[[np.ndarray, int], np.ndarray],
    kS_c: int,
    fine_bits: int,
    fine_delta: float,
    raw_scale: float,
    beam_width: int,
    L: int = 24,
) -> tuple[torch.Tensor, bool]:
    """2-pass tail-biting beam Viterbi for f in {0, 1, 2, 3} + bitstream roundtrip."""
    n_tiles = x.shape[0]
    n_steps = 64
    m_bits = L - kS_c
    state_mask = (1 << m_bits) - 1
    window_mask = (1 << L) - 1
    n_branches = 1 << kS_c
    total_c_bits = n_steps * kS_c
    sym_center = float((1 << fine_bits) - 1) if fine_bits > 0 else 0.0

    x_steps = x.cpu().numpy().reshape(n_tiles, n_steps, 4).astype(np.float32)
    br_all = np.arange(n_branches, dtype=np.uint64)[None, None, :]

    beam_states = np.zeros((n_tiles, 1), dtype=np.uint64)
    beam_costs = np.zeros((n_tiles, 1), dtype=np.float32)
    for t in range(n_steps):
        cur_B = beam_states.shape[1]
        cand_win = ((beam_states[:, :, None] << kS_c) | br_all) & window_mask
        cand_flat = cand_win.reshape(n_tiles, cur_B * n_branches)
        coarse_vals = fn(cand_flat, t & 3)
        step_err, _ = _step_score_and_fine(
            fine_bits, fine_delta, coarse_vals, x_steps[:, t : t + 1, :], raw_scale
        )
        cand_costs = (
            beam_costs[:, :, None] + step_err.reshape(n_tiles, cur_B, n_branches)
        ).reshape(n_tiles, cur_B * n_branches)
        keep = min(beam_width, cand_costs.shape[1])
        beam_states, beam_costs, _, _ = base._select_unique_beam(
            cand_costs, cand_flat & state_mask, keep, n_branches
        )

    s0 = beam_states[:, 0].copy()
    n_close = (m_bits + kS_c - 1) // kS_c if m_bits > 0 else 0
    beam_states = s0[:, None].astype(np.uint64)
    beam_costs = np.zeros((n_tiles, 1), dtype=np.float32)
    hist_parent = np.empty((n_steps, n_tiles, beam_width), dtype=np.int16)
    hist_branch = np.empty((n_steps, n_tiles, beam_width), dtype=np.int16)
    hist_fine = (
        np.empty((n_steps, n_tiles, beam_width, 4), dtype=np.uint8)
        if fine_bits > 0
        else None
    )

    for t in range(n_steps):
        cur_B = beam_states.shape[1]
        cand_win = ((beam_states[:, :, None] << kS_c) | br_all) & window_mask
        cand_flat = cand_win.reshape(n_tiles, cur_B * n_branches)
        coarse_vals = fn(cand_flat, t & 3)
        step_err, f_opt = _step_score_and_fine(
            fine_bits, fine_delta, coarse_vals, x_steps[:, t : t + 1, :], raw_scale
        )
        cand_costs = beam_costs[:, :, None] + step_err.reshape(
            n_tiles, cur_B, n_branches
        )

        if m_bits > 0 and t >= n_steps - n_close:
            req_mask = 0
            req_val = np.zeros(n_tiles, dtype=np.int64)
            for j in range(kS_c):
                pos = t * kS_c + j
                if pos >= total_c_bits - m_bits:
                    s0_bit = total_c_bits - 1 - pos
                    b_bit = 1 << (kS_c - 1 - j)
                    req_mask |= b_bit
                    req_val |= ((s0.astype(np.int64) >> s0_bit) & 1) * b_bit
            allowed = (br_all[:, 0, :].astype(np.int64) & req_mask) == req_val[:, None]
            cand_costs = np.where(allowed[:, None, :], cand_costs, np.inf)

        cand_costs_flat = cand_costs.reshape(n_tiles, cur_B * n_branches)
        keep = min(beam_width, cand_costs_flat.shape[1]) if t < n_steps - 1 else 1
        beam_states, beam_costs, parents, branches_sel = base._select_unique_beam(
            cand_costs_flat, cand_flat & state_mask, keep, n_branches
        )
        hist_parent[t, :, :keep] = parents
        hist_branch[t, :, :keep] = branches_sel
        if hist_fine is not None and f_opt is not None:
            flat_pick = parents.astype(np.int64) * n_branches + branches_sel.astype(
                np.int64
            )
            hist_fine[t, :, :keep] = np.take_along_axis(
                f_opt, flat_pick[:, :, None], axis=1
            )

    assert np.array_equal(beam_states[:, 0], s0)

    branches = np.empty((n_tiles, n_steps), dtype=np.int64)
    fines = np.empty((n_tiles, n_steps, 4), dtype=np.int64) if fine_bits > 0 else None
    cur_slot = np.zeros(n_tiles, dtype=np.int64)
    for t in range(n_steps - 1, -1, -1):
        for i in range(n_tiles):
            sl = int(cur_slot[i])
            branches[i, t] = hist_branch[t, i, sl]
            if fines is not None and hist_fine is not None:
                fines[i, t] = hist_fine[t, i, sl]
            cur_slot[i] = hist_parent[t, i, sl]

    words = base.pack_msb_stream(torch.from_numpy(branches), kS_c)
    dec_states = (
        base.read_circular_windows(words, n_steps, kS_c, L).numpy().astype(np.uint64)
    )
    wf = (
        pack_fine_words(fines, fine_bits)
        if (fine_bits > 0 and fines is not None)
        else None
    )

    out = np.empty((n_tiles, n_steps, 4), dtype=np.float32)
    direct = np.empty_like(out)
    st = s0.astype(np.uint64).copy()
    for t in range(n_steps):
        c_dec = fn(dec_states[:, t], t & 3)
        w_dir = ((st << kS_c) | branches[:, t].astype(np.uint64)) & window_mask
        c_dir = fn(w_dir, t & 3)
        if fine_bits > 0 and wf is not None and fines is not None:
            f_dec = read_fine_word(wf, t, fine_bits)
            f_dir = fines[:, t, :].astype(np.float32)
            out[:, t, :] = c_dec + fine_delta * (2.0 * f_dec - sym_center)
            direct[:, t, :] = c_dir + fine_delta * (2.0 * f_dir - sym_center)
        else:
            out[:, t, :] = c_dec
            direct[:, t, :] = c_dir
        st = w_dir & state_mask
    assert np.array_equal(out, direct), "Circular + fine roundtrip mismatch"
    return torch.from_numpy(out.reshape(n_tiles, base.TILE_ELEMS)), True


# ---------------------------------------------------------------------------
# Worker task (run in parallel across par1-cs25 CPU cores)
# ---------------------------------------------------------------------------


_SIGNALS_CACHE: dict[str, torch.Tensor] | None = None


def _get_signals() -> dict[str, torch.Tensor]:
    global _SIGNALS_CACHE
    if _SIGNALS_CACHE is None:
        torch.set_num_threads(2)
        _SIGNALS_CACHE = base.generate_test_signals(base.N_TILES)
    return _SIGNALS_CACHE


def _run_job(task: tuple[str, int, int, int]) -> list[dict[str, object]]:
    cname, kS_c, fine_bits, beam_w = task
    meta = CODEC_META[cname]
    fn: Callable[[np.ndarray, int], np.ndarray] = meta["fn"]  # type: ignore[assignment]
    max_abs = int(meta["max_abs"])
    bpw = (kS_c + 4 * fine_bits) / 4.0
    if fine_bits == 0:
        valu = int(meta["valu_f0"])
    elif fine_bits in (1, 2):
        valu = int(meta["valu_f12"])
    else:
        valu = int(meta["valu_f3"])

    signals = _get_signals()
    x_g = signals["gaussian"]

    # Pilot delta selection for fine_bits > 0 on 4 Gaussian tiles (B=64)
    if fine_bits == 0:
        best_delta = 0.0
    else:
        d_cands = _candidate_deltas(max_abs, fine_bits)
        # Keep tight search window for speed while covering full range
        best_delta, best_so = d_cands[0], -1e9
        for d in d_cands:
            sig = estimate_std(fn, fine_bits, d, L=24)
            for g in (1.0, 1.15):
                qp, _ = encode_viterbi(
                    x_g[:4], fn, kS_c, fine_bits, d, sig / g, 64, L=24
                )
                _, so, _, _ = base._compute_sqnr_metrics(x_g[:4], qp, sig, g)
                if so > best_so:
                    best_so = so
                    best_delta = d

    sigma = estimate_std(fn, fine_bits, best_delta, L=24)
    pilot_bw = min(beam_w, 32)
    gauss_best_g: float | None = None
    out_rows: list[dict[str, object]] = []

    for sig_name, x in signals.items():
        t0 = time.time()
        pilot = x[: base.PILOT_TILES]
        if gauss_best_g is None:
            cand_gains = list(base.GAIN_GRID)
        else:
            gi = base.GAIN_GRID.index(gauss_best_g)
            cand_gains = [
                base.GAIN_GRID[k]
                for k in range(max(0, gi - 1), min(len(base.GAIN_GRID), gi + 2))
            ]
        best_g = cand_gains[0]
        best_mse = float("inf")
        for g in cand_gains:
            qp, _ = encode_viterbi(
                pilot, fn, kS_c, fine_bits, best_delta, sigma / g, pilot_bw
            )
            mse = float(((pilot - qp * (g / sigma)) ** 2).mean().item())
            if mse < best_mse:
                best_mse = mse
                best_g = g
        if sig_name == "gaussian":
            gauss_best_g = best_g

        q_all, ok = encode_viterbi(
            x, fn, kS_c, fine_bits, best_delta, sigma / best_g, beam_w
        )
        sf, so, mf, mo = base._compute_sqnr_metrics(x, q_all, sigma, best_g)
        dt = time.time() - t0
        row = PermBenchRow(
            signal=sig_name,
            codec=cname,
            group=str(meta["group"]),
            bpw=bpw,
            n_tiles=base.N_TILES,
            beam_width=beam_w,
            L=24,
            kS_c=kS_c,
            fine_bits=fine_bits,
            fine_delta=best_delta,
            best_gain=best_g,
            sqnr_fixed_gain_db=round(sf, 3),
            sqnr_tile_opt_db=round(so, 3),
            mse_fixed_gain=round(mf, 6),
            mse_tile_opt=round(mo, 6),
            rdna2_valu_per_4w=valu,
            roundtrip_ok=ok,
            elapsed_s=round(dt, 2),
        )
        out_rows.append(asdict(row))
    return out_rows


# ---------------------------------------------------------------------------
# Summary synthesis for all 9 requested bitrates
# ---------------------------------------------------------------------------


def build_target_bitrate_summary(
    rows: list[dict[str, object]],
) -> dict[str, list[dict[str, object]]]:
    """Build exact 9-bitrate Pareto view (direct + convex unit mixtures)."""
    targets = [2.0, 2.5, 2.9, 3.0, 3.2, 3.5, 3.8, 4.0, 4.25]
    # Pick best config (max tile_opt SQNR) per (signal, codec, bpw)
    best_native: dict[tuple[str, str, float], dict[str, object]] = {}
    for r in rows:
        key = (str(r["signal"]), str(r["codec"]), float(r["bpw"]))
        cur = best_native.get(key)
        if cur is None or float(r["sqnr_tile_opt_db"]) > float(cur["sqnr_tile_opt_db"]):
            best_native[key] = r

    def mix_mse(
        r1: dict[str, object], r2: dict[str, object], alpha: float
    ) -> tuple[float, float, float]:
        # alpha * r1 + (1 - alpha) * r2 in unit MSE; signal power == 1 (normalized tiles)
        mse_f = alpha * float(r1["mse_fixed_gain"]) + (1.0 - alpha) * float(
            r2["mse_fixed_gain"]
        )
        mse_o = alpha * float(r1["mse_tile_opt"]) + (1.0 - alpha) * float(
            r2["mse_tile_opt"]
        )
        sf = 10.0 * math.log10(1.0 / max(mse_f, 1e-12))
        so = 10.0 * math.log10(1.0 / max(mse_o, 1e-12))
        valu = alpha * float(r1["rdna2_valu_per_4w"]) + (1.0 - alpha) * float(
            r2["rdna2_valu_per_4w"]
        )
        return round(sf, 3), round(so, 3), round(valu, 1)

    summary: dict[str, list[dict[str, object]]] = {
        "gaussian": [],
        "fwht_student_t5": [],
    }
    for sig in ("gaussian", "fwht_student_t5"):
        for tgt in targets:
            for cname in CODEC_META:
                entry: dict[str, object] | None = None
                if (sig, cname, tgt) in best_native:
                    r = best_native[(sig, cname, tgt)]
                    entry = {
                        "target_bpw": tgt,
                        "codec": cname,
                        "group": r["group"],
                        "mode": f"native (kS_c={r['kS_c']}, f={r['fine_bits']}, d={r['fine_delta']})",
                        "sqnr_fix_db": r["sqnr_fixed_gain_db"],
                        "sqnr_opt_db": r["sqnr_tile_opt_db"],
                        "valu_4w": r["rdna2_valu_per_4w"],
                    }
                elif tgt == 2.9:
                    r1 = best_native.get((sig, cname, 2.75))
                    r2 = best_native.get((sig, cname, 3.0))
                    r1c = best_native.get((sig, cname, 2.5))
                    if r1 and r2:
                        sf, so, val = mix_mse(r1, r2, 0.40)
                        c_str = ""
                        if r1c:
                            _, soc, _ = mix_mse(r1c, r2, 0.20)
                            c_str = f" | 0.5-mix={soc:.3f}"
                        entry = {
                            "target_bpw": tgt,
                            "codec": cname,
                            "group": r1["group"],
                            "mode": f"0.40*2.75+0.60*3.00{c_str}",
                            "sqnr_fix_db": sf,
                            "sqnr_opt_db": so,
                            "valu_4w": val,
                        }
                elif tgt == 3.2:
                    r1 = best_native.get((sig, cname, 3.0))
                    r2 = best_native.get((sig, cname, 3.25))
                    r2c = best_native.get((sig, cname, 3.5))
                    if r1 and r2:
                        sf, so, val = mix_mse(r1, r2, 0.20)
                        c_str = ""
                        if r2c:
                            _, soc, _ = mix_mse(r1, r2c, 0.60)
                            c_str = f" | 0.5-mix={soc:.3f}"
                        entry = {
                            "target_bpw": tgt,
                            "codec": cname,
                            "group": r1["group"],
                            "mode": f"0.20*3.00+0.80*3.25{c_str}",
                            "sqnr_fix_db": sf,
                            "sqnr_opt_db": so,
                            "valu_4w": val,
                        }
                elif tgt == 3.8:
                    r1 = best_native.get((sig, cname, 3.75))
                    r2 = best_native.get((sig, cname, 4.0))
                    r1c = best_native.get((sig, cname, 3.5))
                    if r1 and r2:
                        sf, so, val = mix_mse(r1, r2, 0.80)
                        c_str = ""
                        if r1c:
                            _, soc, _ = mix_mse(r1c, r2, 0.40)
                            c_str = f" | 0.5-mix={soc:.3f}"
                        entry = {
                            "target_bpw": tgt,
                            "codec": cname,
                            "group": r1["group"],
                            "mode": f"0.80*3.75+0.20*4.00{c_str}",
                            "sqnr_fix_db": sf,
                            "sqnr_opt_db": so,
                            "valu_4w": val,
                        }
                if entry is not None:
                    summary[sig].append(entry)
    return summary


def main() -> None:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    torch.set_num_threads(2)

    t_all = time.time()
    stats = verify_swar_and_stats()

    # Full quarter-bit grid: (kS_c, fine_bits, beam_width)
    # B=256 for kS_c <= 8, B=128 for kS_c == 9, B=64 for kS_c == 10 (fast CPU turnaround)
    bit_configs: list[tuple[int, int, int]] = [
        (8, 0, 256),  # 2.00 bpw
        (6, 1, 256),  # 2.50 bpw fast
        (10, 0, 64),  # 2.50 bpw pure coarse
        (7, 1, 256),  # 2.75 bpw
        (8, 1, 256),  # 3.00 bpw
        (5, 2, 256),  # 3.25 bpw (f=2)
        (9, 1, 128),  # 3.25 bpw (f=1)
        (6, 2, 256),  # 3.50 bpw
        (7, 2, 256),  # 3.75 bpw
        (8, 2, 256),  # 4.00 bpw
        (9, 2, 128),  # 4.25 bpw (f=2)
        (5, 3, 256),  # 4.25 bpw (f=3)
    ]

    jobs: list[tuple[str, int, int, int]] = []
    for cname, meta in CODEC_META.items():
        lo_b, hi_b = meta["bpw_range"]  # type: ignore[misc]
        for kS_c, fb, bw in bit_configs:
            bpw = (kS_c + 4 * fb) / 4.0
            if lo_b <= bpw <= hi_b:
                # Skip kS_c=10 on heavy perm4sum_xmix/p4sum to keep runtime tight if f=1 covers 2.5
                if kS_c == 10 and cname in (
                    "u24_p4sum",
                    "u24_p4sum_xmix",
                    "u24_p3sum_wide_xmix",
                ):
                    continue
                jobs.append((cname, kS_c, fb, bw))

    print(f"\nDispatching {len(jobs)} codec-bitrate configs across CPU pool...")
    rows: list[dict[str, object]] = []
    max_w = min(24, max(4, (os.cpu_count() or 8) // 3))
    with ProcessPoolExecutor(max_workers=max_w) as pool:
        for res_pair in pool.map(_run_job, jobs):
            for r in res_pair:
                rows.append(r)
                if r["signal"] == "gaussian":
                    print(
                        f"[gaussian] {str(r['codec']):20s} @{float(r['bpw']):4.2f}bpw "
                        f"(k={r['kS_c']},f={r['fine_bits']},d={float(r['fine_delta']):g},B={r['beam_width']:3d}) "
                        f"SQNR={float(r['sqnr_fixed_gain_db']):.3f}/{float(r['sqnr_tile_opt_db']):.3f} dB "
                        f"({r['rdna2_valu_per_4w']} VALU, {r['elapsed_s']}s)"
                    )

    summary = build_target_bitrate_summary(rows)
    payload = {
        "stats": stats,
        "rows": rows,
        "target_bitrates": summary,
        "elapsed_total_s": round(time.time() - t_all, 2),
    }
    RESULTS_JSON.write_text(json.dumps(payload, indent=2) + "\n")
    print(
        f"\nSaved {len(rows)} rows in {payload['elapsed_total_s']}s -> {RESULTS_JSON}"
    )


if __name__ == "__main__":
    main()
