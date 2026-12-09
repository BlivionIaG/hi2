#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Offline CPU rate-distortion (SQNR / MSE) benchmark for HI2 v6 trellis candidates.

Compares RDNA2-native u24 (``v_mul_u32_u24``) signed-int8 trellis variants against:
- Shannon Gaussian rate-distortion upper bound (6.0206 * R dB)
- HI2 v5.0 scalar ``gauss_lm_i8``
- EXLR8 v4 ``mcg`` (E4M3 & fp16) and ``mul1`` (exact integer ``sum_b - 510``)
- FITQ v1 ``SyAv`` (t2, t2p5, t3) and ``Q2`` split-trellis (t3p5)

All trellis codecs pass a standalone MSB-first circular ``stream_bit``
encode/decode roundtrip assertion (``max_abs_diff == 0``) before scoring.
"""

from __future__ import annotations

import json
import math
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

OUT_DIR = Path(__file__).resolve().parent
RESULTS_JSON = OUT_DIR / "sqnr_results.json"

N_TILES = 32
TILE_ELEMS = 256
GAIN_GRID = (0.75, 0.85, 0.90, 0.95, 1.00, 1.05, 1.10, 1.15, 1.25)
PILOT_TILES = 4

# Exact HI2 v5.0 GAUSS_LM_I8 levels (hi2/format_v5.py).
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

# Exact FITQ v1 constants (Morrowmake/fitq FORMAT.md §§6.2-6.3).
FITQ_SYAV_K = (0x229C08B7, 0x1721C301, 0x1CBE79B1, 0xEF93FDED)
FITQ_SYAV_M = 0x87878787
FITQ_SYAV_C = 32347.0 / 256.0
FITQ_Q2_K0 = (0xA4B0A0D3, 0x56A38BFB, 0x67BC822D, 0xED744423)

# Exact EXLR8 v4 constants (kindlingai/exlr8 FORMAT.md).
EXLR8_MCG_MUL = 0xCBAC1FED
EXLR8_MUL1_MUL = 0x83DCD12D

# RDNA2-native 24-bit odd constants (< 2^24, 1-cycle v_mul_u32_u24).
U24_K0 = (0x9C08B7, 0x21C301, 0xBE79B1, 0x93FDED)
U24_K1 = (0xA3BAE7, 0x541CA5, 0x64AA37, 0xB0A0D3)


@dataclass
class BenchRow:
    """Single rate-distortion benchmark result entry."""

    signal: str
    codec: str
    family: str
    bpw: float
    n_tiles: int
    beam_width: int
    L: int
    V: int
    best_gain: float
    sqnr_fixed_gain_db: float
    sqnr_tile_opt_db: float
    mse_fixed_gain: float
    mse_tile_opt: float
    rdna2_valu_per_4w: int
    needs_asum: bool
    roundtrip_ok: bool
    elapsed_s: float


def _fwht_128_matrix() -> torch.Tensor:
    """Normalized 128x128 Sylvester Hadamard matrix."""
    h = torch.tensor([[1.0]], dtype=torch.float64)
    for _ in range(7):
        h = torch.cat(
            [torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)],
            dim=0,
        )
    return (h / math.sqrt(128.0)).to(torch.float32)


def generate_test_signals(
    n_tiles: int = N_TILES,
) -> dict[str, torch.Tensor]:
    """Generate deterministic Gaussian and post-FWHT Student-t5 tiles."""
    g_gen = torch.Generator(device="cpu").manual_seed(42)
    gauss = torch.randn((n_tiles, TILE_ELEMS), generator=g_gen, dtype=torch.float32)

    rng = np.random.default_rng(1337)
    t5 = rng.standard_t(5.0, size=(n_tiles, TILE_ELEMS)) / math.sqrt(5.0 / 3.0)
    signs = rng.choice([-1.0, 1.0], size=(n_tiles, 2, 128))
    t5_t = torch.from_numpy(t5.reshape(n_tiles, 2, 128).astype(np.float32))
    t5_signed = t5_t * torch.from_numpy(signs.astype(np.float32))
    h128 = _fwht_128_matrix()
    fwht_t5 = (t5_signed @ h128).reshape(n_tiles, TILE_ELEMS)
    fwht_t5 = fwht_t5 / fwht_t5.std()
    return {"gaussian": gauss, "fwht_student_t5": fwht_t5}


def _compute_sqnr_metrics(
    x: torch.Tensor,
    q_centered: torch.Tensor,
    sigma_c: float,
    gain: float,
) -> tuple[float, float, float, float]:
    """Return (sqnr_fixed_db, sqnr_opt_db, mse_fixed, mse_opt)."""
    sig_power = float((x * x).mean().item())
    x_hat_fixed = q_centered * (gain / sigma_c)
    mse_fixed = float(((x - x_hat_fixed) ** 2).mean().item())
    sqnr_fixed = 10.0 * math.log10(sig_power / max(mse_fixed, 1e-12))

    num = (x * q_centered).sum(dim=1, keepdim=True)
    den = (q_centered * q_centered).sum(dim=1, keepdim=True).clamp(min=1e-12)
    s_opt = num / den
    x_hat_opt = q_centered * s_opt
    mse_opt = float(((x - x_hat_opt) ** 2).mean().item())
    sqnr_opt = 10.0 * math.log10(sig_power / max(mse_opt, 1e-12))
    return sqnr_fixed, sqnr_opt, mse_fixed, mse_opt


# ---------------------------------------------------------------------------
# Bit-level circular stream packing & reference decoder (roundtrip verifier)
# ---------------------------------------------------------------------------


def pack_msb_stream(branches: torch.Tensor, kS: int) -> torch.Tensor:
    """Pack ``[N, n_steps]`` branch symbols into little-endian ``uint32`` words."""
    n_tiles, n_steps = branches.shape
    total_bits = n_steps * kS
    n_words = (total_bits + 31) // 32
    words = np.zeros((n_tiles, n_words), dtype=np.uint32)
    br_np = branches.cpu().numpy().astype(np.int64)
    for t in range(n_steps):
        val = br_np[:, t]
        for j in range(kS):
            pos = t * kS + j
            bit = (val >> (kS - 1 - j)) & 1
            words[:, pos >> 5] |= (bit.astype(np.uint32)) << (31 - (pos & 31))
    return torch.from_numpy(words.view(np.int32))


def read_circular_windows(
    words_i32: torch.Tensor, n_steps: int, kS: int, L: int
) -> torch.Tensor:
    """Decode ``L``-bit circular MSB-first state windows matching FITQ §6.1."""
    words = words_i32.cpu().numpy().view(np.uint32)
    n_tiles = words.shape[0]
    total_bits = n_steps * kS
    states = np.zeros((n_tiles, n_steps), dtype=np.int64)
    for t in range(n_steps):
        end_pos = (t + 1) * kS
        s = np.zeros(n_tiles, dtype=np.int64)
        for off in range(L):
            pos = (end_pos - L + off) % total_bits
            w_idx = pos >> 5
            b_idx = 31 - (pos & 31)
            bit = (words[:, w_idx] >> b_idx) & 1
            s = (s << 1) | bit.astype(np.int64)
        states[:, t] = s
    return torch.from_numpy(states)


# ---------------------------------------------------------------------------
# EXLR8 (L=16, V=1) codebooks & exact Viterbi encoder
# ---------------------------------------------------------------------------


def _build_exlr8_mcg_table(e4m3: bool) -> torch.Tensor:
    """Build exact 65536-entry EXLR8 mcg lookup table."""
    s = np.arange(65536, dtype=np.uint64)
    x = (s * EXLR8_MCG_MUL) & 0xFFFFFFFF
    x = (x & 0x8FFF8FFF) ^ 0x3B603B60
    lo_u16 = (x & 0xFFFF).astype(np.uint16).view(np.float16)
    hi_u16 = ((x >> 16) & 0xFFFF).astype(np.uint16).view(np.float16)
    lo = torch.from_numpy(lo_u16)
    hi = torch.from_numpy(hi_u16)
    v = (lo + hi).to(torch.float16)
    if e4m3:
        v = v.to(torch.float8_e4m3fn).to(torch.float16)
    return v.to(torch.float32)


def _build_exlr8_mul1_table(e4m3: bool) -> torch.Tensor:
    """Build exact 65536-entry EXLR8 mul1 lookup table."""
    s = np.arange(65536, dtype=np.uint64)
    x = (s * EXLR8_MUL1_MUL) & 0xFFFFFFFF
    sb = (x & 0xFF) + ((x >> 8) & 0xFF) + ((x >> 16) & 0xFF) + ((x >> 24) & 0xFF)
    if not e4m3:
        return torch.from_numpy((sb.astype(np.int32) - 510).astype(np.float32))
    c_f16 = torch.tensor(
        np.array([0x1EEE], dtype=np.uint16).view(np.float16)[0],
        dtype=torch.float16,
    )
    d_f16 = torch.tensor(
        np.array([0xC931], dtype=np.uint16).view(np.float16)[0],
        dtype=torch.float16,
    )
    v = (torch.from_numpy((1024 + sb).astype(np.float16)) * c_f16 + d_f16).to(
        torch.float16
    )
    return v.to(torch.float8_e4m3fn).to(torch.float32)


def verify_exlr8_test_vectors() -> None:
    """Assert exact match against kindlingai/exlr8 FORMAT.md test vectors."""
    mcg_f16 = _build_exlr8_mcg_table(e4m3=False)
    mcg_e4 = _build_exlr8_mcg_table(e4m3=True)
    mul1_int = _build_exlr8_mul1_table(e4m3=False)
    mul1_e4 = _build_exlr8_mul1_table(e4m3=True)

    def to_u16(val: float) -> int:
        return int(np.array([val], dtype=np.float16).view(np.uint16)[0])

    expected = [
        (0x0000, 0x3F60, 0x3F80, 0xC300, -510),
        (0x0001, 0x304E, 0x3080, 0x3900, 95),
        (0x1234, 0x3E0F, 0x3E00, 0xB880, -85),
        (0x7FFF, 0x4172, 0x4180, 0x4000, 288),
        (0x8000, 0xB915, 0xB900, 0xBB00, -128),
        (0xBEEF, 0xC293, 0xC280, 0x3100, 24),
        (0xFFFF, 0x3ACD, 0x3B00, 0xB900, -96),
    ]
    for s, ef16, ee4, emul1e4, esb in expected:
        assert to_u16(float(mcg_f16[s])) == ef16
        assert to_u16(float(mcg_e4[s])) == ee4
        assert to_u16(float(mul1_e4[s])) == emul1e4
        assert int(round(float(mul1_int[s]))) == esb


def encode_v1_l16_exact(
    x: torch.Tensor,
    table: torch.Tensor,
    K: int,
    scale: float,
) -> tuple[torch.Tensor, bool]:
    """Exact 2-pass tail-biting Viterbi DP for L=16, V=1, K in {2,3,4}."""
    n_tiles, n_steps = x.shape
    m_bits = 16 - K
    n_states = 1 << m_bits
    n_branches = 1 << K
    n_hi = n_branches
    n_lo = n_states // n_hi
    assert n_steps == 256

    scaled_table = table * scale
    cb_view = scaled_table.view(n_hi, n_lo, n_branches)

    # Pass 1: tail-biting seed state discovery from state 0 (reads final temp_costs).
    costs = torch.full((n_tiles, n_states), float("inf"), dtype=torch.float32)
    costs[:, 0] = 0.0
    for t in range(n_steps):
        target = x[:, t].view(n_tiles, 1, 1, 1)
        d = (cb_view.unsqueeze(0) - target) ** 2
        cand = costs.view(n_tiles, n_hi, n_lo, 1) + d
        costs = cand.min(dim=1).values.reshape(n_tiles, n_states)

    best_final = torch.argmin(costs, dim=1)
    s0 = best_final & (n_states - 1)

    # Closing constraints for last n_close steps so final m_bits match s0.
    total_bits = n_steps * K
    n_close = (m_bits + K - 1) // K
    close_masks: list[tuple[torch.Tensor, torch.Tensor] | None] = [None] * n_steps
    for t in range(n_steps - n_close, n_steps):
        req_mask = 0
        req_val = torch.zeros(n_tiles, dtype=torch.int64)
        for j in range(K):
            pos = t * K + j
            if pos >= total_bits - m_bits:
                s0_bit_idx = total_bits - 1 - pos
                b_bit = 1 << (K - 1 - j)
                req_mask |= b_bit
                req_val |= ((s0 >> s0_bit_idx) & 1) * b_bit
        # Legal branches [n_tiles, n_branches]
        br_all = torch.arange(n_branches, dtype=torch.int64).unsqueeze(0)
        allowed = (br_all & req_mask) == req_val.unsqueeze(1)
        close_masks[t] = (
            torch.where(allowed, 0.0, float("inf")).to(torch.float32),
            allowed,
        )

    # Pass 2: constrained tail-biting Viterbi from s0 -> s0 with backpointers.
    costs = torch.full((n_tiles, n_states), float("inf"), dtype=torch.float32)
    costs[torch.arange(n_tiles), s0] = 0.0
    back_prev = torch.empty((n_steps, n_tiles, n_states), dtype=torch.int16)

    for t in range(n_steps):
        target = x[:, t].view(n_tiles, 1, 1, 1)
        d = (cb_view.unsqueeze(0) - target) ** 2
        if close_masks[t] is not None:
            pen, _ = close_masks[t]  # [n_tiles, n_branches]
            d = d + pen.view(n_tiles, 1, 1, n_branches)
        cand = costs.view(n_tiles, n_hi, n_lo, 1) + d
        best_vals, best_hi = cand.min(dim=1)  # [n_tiles, n_lo, n_branches]
        # prev_state = best_hi * n_lo + s_lo
        s_lo_idx = torch.arange(n_lo, dtype=torch.int64).view(1, n_lo, 1)
        prev_st = (best_hi * n_lo + s_lo_idx).reshape(n_tiles, n_states).to(torch.int16)
        back_prev[t] = prev_st
        costs = best_vals.reshape(n_tiles, n_states)

    # Backtrack from s0 at t = n_steps - 1.
    branches = torch.empty((n_tiles, n_steps), dtype=torch.int64)
    cur = s0.clone()
    tile_idx = torch.arange(n_tiles)
    for t in range(n_steps - 1, -1, -1):
        branches[:, t] = cur & (n_branches - 1)
        cur = back_prev[t, tile_idx, cur].to(torch.int64)
    assert torch.equal(cur, s0), "Tail-biting state did not return to s0"

    # Bit-exact circular stream roundtrip check.
    words = pack_msb_stream(branches, K)
    decoded_states = read_circular_windows(words, n_steps, K, 16)
    decoded_vals = table[decoded_states]

    # Direct reconstructed states from (cur -> next) trace check.
    direct_states = torch.empty((n_tiles, n_steps), dtype=torch.int64)
    st = s0.clone()
    for t in range(n_steps):
        w16 = ((st << K) | branches[:, t]) & 0xFFFF
        direct_states[:, t] = w16
        st = w16 & (n_states - 1)
    assert torch.equal(decoded_states, direct_states), "Stream roundtrip mismatch"
    return decoded_vals, True


# ---------------------------------------------------------------------------
# V=4 SWAR codebook functions (FITQ SyAv / Q2 and RDNA2 u24 variants)
# ---------------------------------------------------------------------------


def _eval_swar_words_to_bytes_u32(r: np.ndarray) -> np.ndarray:
    """Unpack uint32 word r into float32 bytes [..., 4]."""
    b0 = (r & 0xFF).astype(np.float32)
    b1 = ((r >> 8) & 0xFF).astype(np.float32)
    b2 = ((r >> 16) & 0xFF).astype(np.float32)
    b3 = ((r >> 24) & 0xFF).astype(np.float32)
    return np.stack([b0, b1, b2, b3], axis=-1)


def _eval_swar_words_to_i8(r: np.ndarray) -> np.ndarray:
    """Interpret XOR-flipped uint32 bytes as signed int8 float32 values [-128..127]."""
    out = []
    for k in range(4):
        u = ((r >> (8 * k)) & 0xFF).astype(np.int32)
        s = np.where(u >= 128, u - 256, u)
        out.append(s.astype(np.float32))
    return np.stack(out, axis=-1)


class SWARCodec:
    """V=4 SWAR trellis codec descriptor with vectorized state evaluator."""

    def __init__(
        self,
        name: str,
        family: str,
        bpw: float,
        L: int,
        kS_c: int,
        fine_bits: int,
        fine_delta: float,
        center_offset: float,
        rdna2_valu_per_4w: int,
        needs_asum: bool,
        fn: Callable[[np.ndarray, int], np.ndarray],
        fine_symmetric: bool = False,
    ) -> None:
        self.name = name
        self.family = family
        self.bpw = bpw
        self.L = L
        self.kS_c = kS_c
        self.fine_bits = fine_bits
        self.fine_delta = fine_delta
        self.center_offset = center_offset
        self.rdna2_valu_per_4w = rdna2_valu_per_4w
        self.needs_asum = needs_asum
        self.fn = fn
        self.fine_symmetric = fine_symmetric

    def eval_coarse_np(self, states: np.ndarray, phase: int) -> np.ndarray:
        """Evaluate centered coarse output [..., 4] float32 for uint64 states."""
        return self.fn(states, phase)

    def estimate_mean_std(self, n_samples: int = 100_000) -> tuple[float, float]:
        """Compute empirical mean and std over random L-bit states and phases."""
        rng = np.random.default_rng(7)
        states = rng.integers(0, 1 << self.L, size=n_samples, dtype=np.uint64)
        all_vals = []
        for p in range(4):
            c = self.eval_coarse_np(states, p)
            if self.fine_bits > 0:
                f = rng.integers(0, 1 << self.fine_bits, size=(n_samples, 4)).astype(
                    np.float32
                )
                if self.fine_symmetric:
                    c = c + self.fine_delta * (2.0 * f - 3.0)
                else:
                    c = c + self.fine_delta * f - self.center_offset
            all_vals.append(c)
        arr = np.concatenate(all_vals, axis=0)
        return float(arr.mean()), float(arr.std())


def _fn_fitq_syav(states: np.ndarray, phase: int) -> np.ndarray:
    r1 = (states * FITQ_SYAV_K[phase]) & 0xFFFFFFFF
    r = (((r1 & FITQ_SYAV_M) * 0x11) + r1) & 0xFFFFFFFF
    return _eval_swar_words_to_bytes_u32(r) - FITQ_SYAV_C


def _fn_fitq_q2(states: np.ndarray, phase: int) -> np.ndarray:
    a = (states * FITQ_Q2_K0[phase]) & 0xFFFFFFFF
    c = ((a & 0x0F0F0F0F) + ((a >> 4) & 0x0F0F0F0F)) & 0xFFFFFFFF
    return _eval_swar_words_to_bytes_u32(c)


def _fn_u24_syav(states: np.ndarray, phase: int) -> np.ndarray:
    r1 = (states * U24_K0[phase]) & 0xFFFFFFFF
    r = (((r1 & FITQ_SYAV_M) * 0x11) + r1) & 0xFFFFFFFF
    return _eval_swar_words_to_bytes_u32(r) - FITQ_SYAV_C


def _fn_u24_tri(states: np.ndarray, phase: int) -> np.ndarray:
    a = (states * U24_K0[phase]) & 0xFFFFFFFF
    hi = (a >> 4) & 0x0F0F0F0F
    lo = a & 0x0F0F0F0F
    q_s = ((hi | 0x80808080) - lo) ^ 0x80808080
    return _eval_swar_words_to_i8(q_s)


def _fn_u24_ih4(states: np.ndarray, phase: int) -> np.ndarray:
    a = (states * U24_K0[phase]) & 0xFFFFFFFF
    b = (states * U24_K1[phase]) & 0xFFFFFFFF
    pos = (a & 0x0F0F0F0F) + ((a >> 4) & 0x0F0F0F0F)
    neg = (b & 0x0F0F0F0F) + ((b >> 4) & 0x0F0F0F0F)
    q_s = ((pos | 0x80808080) - neg) ^ 0x80808080
    return _eval_swar_words_to_i8(q_s)


def _fn_u24_q2_coarse(states: np.ndarray, phase: int) -> np.ndarray:
    a = (states * U24_K0[phase]) & 0xFFFFFFFF
    c = (a & 0x0F0F0F0F) + ((a >> 4) & 0x0F0F0F0F)
    return _eval_swar_words_to_bytes_u32(c)


def build_v4_codecs() -> list[SWARCodec]:
    """Instantiate all V=4 SWAR codecs covered in the rate-distortion study."""
    return [
        # FITQ v1 SyAv & Q2 baselines
        # SyAv decode: 1 v_mul_lo_u32 (4 cycles) + 1 v_and_b32 (1) + 1 v_lshl_add_u32 (*17->1) + 1 add (1) + 1 xor (1) = 8 cycles/4w
        SWARCodec(
            "fitq_syav", "FITQ v1", 2.0, 32, 8, 0, 0.0, 0.0, 8, True, _fn_fitq_syav
        ),
        SWARCodec(
            "fitq_syav", "FITQ v1", 2.5, 32, 10, 0, 0.0, 0.0, 8, True, _fn_fitq_syav
        ),
        SWARCodec(
            "fitq_syav", "FITQ v1", 3.0, 32, 12, 0, 0.0, 0.0, 8, True, _fn_fitq_syav
        ),
        # FITQ Q2 t3p5: 1 v_mul_lo_u32 (4) + shift/and/add (4) + fine shift/mask + scale add (3) = 11 cycles/4w, q in 0..42 (no XOR)
        SWARCodec(
            "fitq_q2", "FITQ v1", 3.5, 24, 6, 2, 4.0, 21.0, 11, True, _fn_fitq_q2
        ),
        # RDNA2 u24 SyAv (1x __mul24, needs a_sum): 1 __mul24 (1) + 4 ALU (4) = 5 cycles/4w
        SWARCodec(
            "u24_syav", "RDNA2 u24", 2.0, 24, 8, 0, 0.0, 0.0, 5, True, _fn_u24_syav
        ),
        SWARCodec(
            "u24_syav", "RDNA2 u24", 2.5, 24, 10, 0, 0.0, 0.0, 5, True, _fn_u24_syav
        ),
        SWARCodec(
            "u24_syav", "RDNA2 u24", 3.0, 24, 12, 0, 0.0, 0.0, 5, True, _fn_u24_syav
        ),
        # RDNA2 u24_tri (1x __mul24, exact 0-mean signed int8 [-15,+15], 0 a_sum): 1 __mul24 + shift/and/or/sub/xor (~7 cycles/4w)
        SWARCodec(
            "u24_tri", "RDNA2 u24", 2.0, 24, 8, 0, 0.0, 0.0, 7, False, _fn_u24_tri
        ),
        SWARCodec(
            "u24_tri", "RDNA2 u24", 2.5, 24, 10, 0, 0.0, 0.0, 7, False, _fn_u24_tri
        ),
        SWARCodec(
            "u24_tri", "RDNA2 u24", 3.0, 24, 12, 0, 0.0, 0.0, 7, False, _fn_u24_tri
        ),
        # RDNA2 u24_ih4 (2x __mul24, exact 0-mean signed int8 [-30,+30], 0 a_sum): ~12 cycles/4w
        SWARCodec(
            "u24_ih4", "RDNA2 u24", 2.0, 24, 8, 0, 0.0, 0.0, 12, False, _fn_u24_ih4
        ),
        SWARCodec(
            "u24_ih4", "RDNA2 u24", 2.5, 24, 10, 0, 0.0, 0.0, 12, False, _fn_u24_ih4
        ),
        SWARCodec(
            "u24_ih4", "RDNA2 u24", 3.0, 24, 12, 0, 0.0, 0.0, 12, False, _fn_u24_ih4
        ),
        # Exact L=16 u24_ih4 ablation (256 states at 2.0 bpw!)
        SWARCodec(
            "u24_ih4_L16", "RDNA2 u24", 2.0, 16, 8, 0, 0.0, 0.0, 12, False, _fn_u24_ih4
        ),
        # RDNA2 u24_q2_zmean split-trellis (1x __mul24, L=24, f=2, q_s in [-21,+21], 0 a_sum): 11 cycles/4w
        SWARCodec(
            "u24_q2_zmean",
            "RDNA2 u24",
            3.5,
            24,
            6,
            2,
            4.0,
            21.0,
            11,
            False,
            _fn_u24_q2_coarse,
        ),
        SWARCodec(
            "u24_q2_zmean",
            "RDNA2 u24",
            4.0,
            24,
            8,
            2,
            4.0,
            21.0,
            11,
            False,
            _fn_u24_q2_coarse,
        ),
        # RDNA2 u24_ih4_split (2x __mul24, L=24, f=2, delta=4 -> [-42,+42], 0 a_sum): 16 cycles/4w
        SWARCodec(
            "u24_ih4_split",
            "RDNA2 u24",
            3.5,
            24,
            6,
            2,
            4.0,
            0.0,
            16,
            False,
            _fn_u24_ih4,
            fine_symmetric=True,
        ),
        SWARCodec(
            "u24_ih4_split",
            "RDNA2 u24",
            4.0,
            24,
            8,
            2,
            4.0,
            0.0,
            16,
            False,
            _fn_u24_ih4,
            fine_symmetric=True,
        ),
    ]


def _step_score_and_fine(
    codec: SWARCodec,
    coarse_np: np.ndarray,
    target_step: np.ndarray,
    raw_scale: float,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Compute squared error per candidate word and optimal fine indices (if split)."""
    # coarse_np: [N, S_cand, 4], target_step: [N, 1, 4]
    y = target_step * raw_scale
    if codec.fine_bits == 0:
        err = ((coarse_np - y) ** 2).sum(axis=-1)
        return err, None

    if codec.fine_symmetric:
        # total = coarse + delta * (2*f - 3)
        f_opt = np.clip(
            np.rint(((y - coarse_np) / (2.0 * codec.fine_delta)) + 1.5),
            0.0,
            float((1 << codec.fine_bits) - 1),
        )
        total = coarse_np + codec.fine_delta * (2.0 * f_opt - 3.0)
    else:
        y_biased = y + codec.center_offset
        f_opt = np.clip(
            np.rint((y_biased - coarse_np) / codec.fine_delta),
            0.0,
            float((1 << codec.fine_bits) - 1),
        )
        total = coarse_np + codec.fine_delta * f_opt - codec.center_offset
    err = ((total - y) ** 2).sum(axis=-1)
    return err, f_opt.astype(np.int64)


def _select_unique_beam(
    cand_costs: np.ndarray,
    next_states: np.ndarray,
    keep: int,
    n_branches: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Select top-``keep`` unique next states per tile using fast argpartition."""
    n_tiles, total_c = cand_costs.shape
    new_states = np.empty((n_tiles, keep), dtype=np.uint64)
    new_costs = np.empty((n_tiles, keep), dtype=np.float32)
    parents = np.empty((n_tiles, keep), dtype=np.int16)
    branches = np.empty((n_tiles, keep), dtype=np.int16)

    k_pre = min(keep * 8, total_c)
    if k_pre < total_c:
        top_idx = np.argpartition(cand_costs, k_pre - 1, axis=1)[:, :k_pre]
        top_costs = np.take_along_axis(cand_costs, top_idx, axis=1)
        sub_order = np.argsort(top_costs, axis=1)
        cand_order = np.take_along_axis(top_idx, sub_order, axis=1)
    else:
        cand_order = np.argsort(cand_costs, axis=1)

    for i in range(n_tiles):
        seen: set[int] = set()
        cnt = 0
        oi = cand_order[i]
        si = next_states[i]
        ci = cand_costs[i]
        for idx in oi:
            c_val = ci[idx]
            if not np.isfinite(c_val):
                break
            st = int(si[idx])
            if st not in seen:
                seen.add(st)
                new_states[i, cnt] = st
                new_costs[i, cnt] = c_val
                parents[i, cnt] = int(idx) // n_branches
                branches[i, cnt] = int(idx) % n_branches
                cnt += 1
                if cnt == keep:
                    break
        if cnt < keep and k_pre < total_c:
            # Exact fallback to full sorted candidates if k_pre saturated early.
            seen.clear()
            cnt = 0
            for idx in np.argsort(cand_costs[i]):
                c_val = ci[idx]
                if not np.isfinite(c_val):
                    break
                st = int(si[idx])
                if st not in seen:
                    seen.add(st)
                    new_states[i, cnt] = st
                    new_costs[i, cnt] = c_val
                    parents[i, cnt] = int(idx) // n_branches
                    branches[i, cnt] = int(idx) % n_branches
                    cnt += 1
                    if cnt == keep:
                        break
        if cnt == 0:
            raise RuntimeError(f"Beam died on tile {i}")
        if cnt < keep:
            new_states[i, cnt:] = new_states[i, 0]
            new_costs[i, cnt:] = np.inf
            parents[i, cnt:] = parents[i, 0]
            branches[i, cnt:] = branches[i, 0]
    return new_states, new_costs, parents, branches


def encode_v4_beam_viterbi(
    x: torch.Tensor,
    codec: SWARCodec,
    raw_scale: float,
    beam_width: int,
) -> tuple[torch.Tensor, bool]:
    """2-pass tail-biting beam Viterbi for V=4 SWAR codecs + circular stream check."""
    n_tiles = x.shape[0]
    n_steps = 64
    kS_c = codec.kS_c
    L = codec.L
    m_bits = L - kS_c
    state_mask = (1 << m_bits) - 1
    window_mask = (1 << L) - 1
    n_branches = 1 << kS_c
    total_c_bits = n_steps * kS_c

    x_steps = x.cpu().numpy().reshape(n_tiles, n_steps, 4).astype(np.float32)
    br_all = np.arange(n_branches, dtype=np.uint64)[None, None, :]  # [1, 1, K]

    # --- Pass 1: discover tail-biting seam state s0 ---
    beam_states = np.zeros((n_tiles, 1), dtype=np.uint64)
    beam_costs = np.zeros((n_tiles, 1), dtype=np.float32)

    for t in range(n_steps):
        cur_B = beam_states.shape[1]
        cand_win = ((beam_states[:, :, None] << kS_c) | br_all) & window_mask
        cand_flat = cand_win.reshape(n_tiles, cur_B * n_branches)
        coarse_vals = codec.eval_coarse_np(cand_flat, t & 3)
        step_err, _ = _step_score_and_fine(
            codec, coarse_vals, x_steps[:, t : t + 1, :], raw_scale
        )
        cand_costs = (
            beam_costs[:, :, None] + step_err.reshape(n_tiles, cur_B, n_branches)
        ).reshape(n_tiles, cur_B * n_branches)
        next_states = cand_flat & state_mask
        keep = min(beam_width, cand_costs.shape[1])
        beam_states, beam_costs, _, _ = _select_unique_beam(
            cand_costs, next_states, keep, n_branches
        )

    s0 = beam_states[:, 0].copy()  # [N]

    # --- Pass 2: tail-biting from s0 -> s0 with seam closure ---
    n_close = (m_bits + kS_c - 1) // kS_c if m_bits > 0 else 0
    beam_states = s0[:, None].astype(np.uint64)
    beam_costs = np.zeros((n_tiles, 1), dtype=np.float32)

    hist_parent = np.empty((n_steps, n_tiles, beam_width), dtype=np.int16)
    hist_branch = np.empty((n_steps, n_tiles, beam_width), dtype=np.int16)
    hist_fine = (
        np.empty((n_steps, n_tiles, beam_width, 4), dtype=np.uint8)
        if codec.fine_bits > 0
        else None
    )

    for t in range(n_steps):
        cur_B = beam_states.shape[1]
        cand_win = ((beam_states[:, :, None] << kS_c) | br_all) & window_mask
        cand_flat = cand_win.reshape(n_tiles, cur_B * n_branches)
        coarse_vals = codec.eval_coarse_np(cand_flat, t & 3)
        step_err, f_opt = _step_score_and_fine(
            codec, coarse_vals, x_steps[:, t : t + 1, :], raw_scale
        )
        cand_costs = beam_costs[:, :, None] + step_err.reshape(
            n_tiles, cur_B, n_branches
        )

        # Seam closure mask on last n_close steps.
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
        next_states = cand_flat & state_mask
        keep = min(beam_width, cand_costs_flat.shape[1]) if t < n_steps - 1 else 1
        beam_states, beam_costs, parents, branches_sel = _select_unique_beam(
            cand_costs_flat, next_states, keep, n_branches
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

    if m_bits > 0:
        assert np.array_equal(beam_states[:, 0], s0), "Tail-biting closure mismatch"

    # Backtrack surviving branch symbols and fine codes.
    branches = np.empty((n_tiles, n_steps), dtype=np.int64)
    fines = (
        np.empty((n_tiles, n_steps, 4), dtype=np.int64) if codec.fine_bits > 0 else None
    )
    cur_slot = np.zeros(n_tiles, dtype=np.int64)
    for t in range(n_steps - 1, -1, -1):
        for i in range(n_tiles):
            sl = int(cur_slot[i])
            branches[i, t] = hist_branch[t, i, sl]
            if fines is not None and hist_fine is not None:
                fines[i, t] = hist_fine[t, i, sl]
            cur_slot[i] = hist_parent[t, i, sl]

    # Pack coarse branches into circular MSB-first bitstream and verify roundtrip decode.
    words = pack_msb_stream(torch.from_numpy(branches), kS_c)
    decoded_states = (
        read_circular_windows(words, n_steps, kS_c, L).numpy().astype(np.uint64)
    )

    out = np.empty((n_tiles, n_steps, 4), dtype=np.float32)
    for t in range(n_steps):
        c_dec = codec.eval_coarse_np(decoded_states[:, t], t & 3)
        if codec.fine_bits > 0 and fines is not None:
            f_t = fines[:, t, :].astype(np.float32)
            if codec.fine_symmetric:
                out[:, t, :] = c_dec + codec.fine_delta * (2.0 * f_t - 3.0)
            else:
                out[:, t, :] = c_dec + codec.fine_delta * f_t - codec.center_offset
        else:
            out[:, t, :] = c_dec

    # Verify direct state trace matches circular bitstream decode identically.
    st = s0.astype(np.uint64).copy()
    direct_out = np.empty_like(out)
    for t in range(n_steps):
        w = ((st << kS_c) | branches[:, t].astype(np.uint64)) & window_mask
        c_dir = codec.eval_coarse_np(w, t & 3)
        if codec.fine_bits > 0 and fines is not None:
            f_t = fines[:, t, :].astype(np.float32)
            if codec.fine_symmetric:
                direct_out[:, t, :] = c_dir + codec.fine_delta * (2.0 * f_t - 3.0)
            else:
                direct_out[:, t, :] = (
                    c_dir + codec.fine_delta * f_t - codec.center_offset
                )
        else:
            direct_out[:, t, :] = c_dir
        st = w & state_mask
    assert np.array_equal(out, direct_out), f"Circular decode mismatch for {codec.name}"
    return torch.from_numpy(out.reshape(n_tiles, TILE_ELEMS)), True


# ---------------------------------------------------------------------------
# HI2 v5.0 scalar gauss_lm_i8 baseline
# ---------------------------------------------------------------------------


def eval_hi2_v5_scalar(
    x: torch.Tensor,
    bpw: float,
) -> tuple[float, float, float, float, float]:
    """Evaluate HI2 v5.0 gauss_lm_i8 scalar quantizer (2.0, 2.5, 3.0, 3.5, 4.0 bpw)."""
    sig_power = float((x * x).mean().item())

    def _quant_tile_half(
        xh: torch.Tensor, levels_i8: torch.Tensor, step_g: float
    ) -> torch.Tensor:
        lv = levels_i8.to(torch.float32)
        lv_norm = lv / lv.std(unbiased=False)
        idx = torch.argmin(
            (xh.unsqueeze(-1) / step_g - lv_norm.view(1, 1, -1)) ** 2, dim=-1
        )
        return lv_norm[idx]

    def _encode_all(xh: torch.Tensor, gain: float) -> torch.Tensor:
        if bpw in (2.0, 3.0, 4.0):
            lv = torch.tensor(GAUSS_LM_I8[int(bpw)], dtype=torch.float32)
            return _quant_tile_half(xh, lv, gain)
        lo_bits = 2 if bpw == 2.5 else 3
        hi_bits = lo_bits + 1
        lv_lo = torch.tensor(GAUSS_LM_I8[lo_bits], dtype=torch.float32)
        lv_hi = torch.tensor(GAUSS_LM_I8[hi_bits], dtype=torch.float32)
        q_lo = _quant_tile_half(xh[:, :128], lv_lo, gain)
        q_hi = _quant_tile_half(xh[:, 128:], lv_hi, gain)
        return torch.cat([q_lo, q_hi], dim=1)

    best_g = 1.0
    best_mse = float("inf")
    pilot = x[:PILOT_TILES]
    for g in GAIN_GRID:
        qp = _encode_all(pilot, g)
        mse = float(((pilot - qp * g) ** 2).mean().item())
        if mse < best_mse:
            best_mse = mse
            best_g = g

    q_all = _encode_all(x, best_g)
    mse_fixed = float(((x - q_all * best_g) ** 2).mean().item())
    sqnr_fixed = 10.0 * math.log10(sig_power / max(mse_fixed, 1e-12))

    # Per-tile affine refinement (3 Lloyd-Max coordinate steps) for tile-opt SQNR.
    q_opt = q_all.clone()
    for _ in range(3):
        s_opt = (x * q_opt).sum(dim=1, keepdim=True) / (q_opt * q_opt).sum(
            dim=1, keepdim=True
        ).clamp(min=1e-12)
        q_opt = _encode_all(x / s_opt.clamp(min=1e-6), 1.0)
    s_opt = (x * q_opt).sum(dim=1, keepdim=True) / (q_opt * q_opt).sum(
        dim=1, keepdim=True
    ).clamp(min=1e-12)
    mse_opt = float(((x - q_opt * s_opt) ** 2).mean().item())
    sqnr_opt = 10.0 * math.log10(sig_power / max(mse_opt, 1e-12))
    return best_g, sqnr_fixed, sqnr_opt, mse_fixed, mse_opt


def main() -> None:
    verify_exlr8_test_vectors()
    print("EXLR8 exact state vector check: PASS")

    # Quick U24 constant empirical sanity check.
    rng = np.random.default_rng(0)
    xs = rng.integers(0, 1 << 24, size=100_000, dtype=np.uint64)
    for p in range(4):
        vals = _fn_u24_ih4(xs, p)
        corr = np.corrcoef(vals.T)
        offdiag = float(np.max(np.abs(corr - np.eye(4))))
        assert offdiag < 0.02, f"High lane correlation {offdiag} at phase {p}"
    print("RDNA2 u24 byte-lane independence check (max|corr| < 0.02): PASS")

    signals = generate_test_signals(N_TILES)
    rows: list[BenchRow] = []

    # 1. HI2 v5.0 scalar gauss_lm_i8
    for sig_name, x in signals.items():
        for bpw in (2.0, 2.5, 3.0, 3.5, 4.0):
            t0 = time.time()
            g, sf, so, mf, mo = eval_hi2_v5_scalar(x, bpw)
            rows.append(
                BenchRow(
                    signal=sig_name,
                    codec="gauss_lm_i8",
                    family="HI2 v5.0 scalar",
                    bpw=bpw,
                    n_tiles=N_TILES,
                    beam_width=0,
                    L=0,
                    V=1,
                    best_gain=g,
                    sqnr_fixed_gain_db=round(sf, 3),
                    sqnr_tile_opt_db=round(so, 3),
                    mse_fixed_gain=round(mf, 6),
                    mse_tile_opt=round(mo, 6),
                    rdna2_valu_per_4w=6 if bpw in (2.0, 3.0) else 8,
                    needs_asum=False,
                    roundtrip_ok=True,
                    elapsed_s=round(time.time() - t0, 3),
                )
            )

    # 2. EXLR8 exact L=16 V=1 codecs
    exlr8_tables = {
        "exlr8_mcg_e4m3": (_build_exlr8_mcg_table(e4m3=True), 0, False),
        "exlr8_mcg_f16": (_build_exlr8_mcg_table(e4m3=False), 0, False),
        "exlr8_mul1_f16": (_build_exlr8_mul1_table(e4m3=False), 0, True),
    }
    for cname, (tbl, _, needs_asum) in exlr8_tables.items():
        c_mean = float(tbl.mean().item())
        c_std = float(tbl.std(unbiased=False).item())
        tbl_centered = tbl - c_mean
        for K in (2, 3, 4):
            for sig_name, x in signals.items():
                t0 = time.time()
                pilot = x[:PILOT_TILES]
                best_g = 1.0
                best_mse = float("inf")
                for g in GAIN_GRID:
                    qp, _ = encode_v1_l16_exact(pilot, tbl_centered, K, g / c_std)
                    mse = float(((pilot - qp * (g / c_std)) ** 2).mean().item())
                    if mse < best_mse:
                        best_mse = mse
                        best_g = g
                q_all, ok = encode_v1_l16_exact(x, tbl_centered, K, best_g / c_std)
                sf, so, mf, mo = _compute_sqnr_metrics(x, q_all, c_std, best_g)
                rows.append(
                    BenchRow(
                        signal=sig_name,
                        codec=cname,
                        family="EXLR8 v4 (L=16)",
                        bpw=float(K),
                        n_tiles=N_TILES,
                        beam_width=1 << (16 - K),
                        L=16,
                        V=1,
                        best_gain=best_g,
                        sqnr_fixed_gain_db=round(sf, 3),
                        sqnr_tile_opt_db=round(so, 3),
                        mse_fixed_gain=round(mf, 6),
                        mse_tile_opt=round(mo, 6),
                        rdna2_valu_per_4w=24,
                        needs_asum=needs_asum,
                        roundtrip_ok=ok,
                        elapsed_s=round(time.time() - t0, 3),
                    )
                )

    # 3. FITQ & RDNA2 u24 V=4 codecs
    v4_codecs = build_v4_codecs()
    codec_stats = {(c.name, c.bpw): c.estimate_mean_std() for c in v4_codecs}

    for c in v4_codecs:
        _, sigma_c = codec_stats[(c.name, c.bpw)]
        # Exact beam for u24_ih4_L16 (2^8 = 256 states); B=256 for kS_c<=8; B=128 for kS_c=10; B=64 & 16 tiles for kS_c=12
        if c.kS_c >= 12:
            beam_w = 64
            nt = 16
        elif c.kS_c >= 10:
            beam_w = 128
            nt = N_TILES
        elif c.name == "u24_ih4_L16":
            beam_w = 256
            nt = N_TILES
        else:
            beam_w = 256
            nt = N_TILES

        pilot_bw = min(beam_w, 32)
        gauss_best_g: float | None = None

        for sig_name, x_full in signals.items():
            x = x_full[:nt]
            t0 = time.time()
            pilot = x[:PILOT_TILES]
            if gauss_best_g is None:
                cand_gains = list(GAIN_GRID)
            else:
                gi = GAIN_GRID.index(gauss_best_g)
                cand_gains = [
                    GAIN_GRID[k]
                    for k in range(max(0, gi - 1), min(len(GAIN_GRID), gi + 2))
                ]
            best_g = cand_gains[0]
            best_mse = float("inf")
            for g in cand_gains:
                qp, _ = encode_v4_beam_viterbi(pilot, c, sigma_c / g, pilot_bw)
                mse = float(((pilot - qp * (g / sigma_c)) ** 2).mean().item())
                if mse < best_mse:
                    best_mse = mse
                    best_g = g
            if sig_name == "gaussian":
                gauss_best_g = best_g
            q_all, ok = encode_v4_beam_viterbi(x, c, sigma_c / best_g, beam_w)
            sf, so, mf, mo = _compute_sqnr_metrics(x, q_all, sigma_c, best_g)
            rows.append(
                BenchRow(
                    signal=sig_name,
                    codec=c.name,
                    family=c.family,
                    bpw=c.bpw,
                    n_tiles=nt,
                    beam_width=beam_w,
                    L=c.L,
                    V=4,
                    best_gain=best_g,
                    sqnr_fixed_gain_db=round(sf, 3),
                    sqnr_tile_opt_db=round(so, 3),
                    mse_fixed_gain=round(mf, 6),
                    mse_tile_opt=round(mo, 6),
                    rdna2_valu_per_4w=c.rdna2_valu_per_4w,
                    needs_asum=c.needs_asum,
                    roundtrip_ok=ok,
                    elapsed_s=round(time.time() - t0, 3),
                )
            )
            print(
                f"[{sig_name:15s}] {c.name:14s} @{c.bpw:.1f}bpw "
                f"SQNR(fix/opt)={sf:.2f}/{so:.2f} dB (g={best_g:.2f}, B={beam_w}, n={nt}, {time.time() - t0:.1f}s)"
            )

    # 4. Beam width convergence ablation on fitq_syav & u24_ih4 @ 2.0 bpw (gaussian)
    beam_ablation = []
    for cname in ("fitq_syav", "u24_ih4"):
        c = next(cc for cc in v4_codecs if cc.name == cname and cc.bpw == 2.0)
        _, sigma_c = codec_stats[(c.name, c.bpw)]
        x = signals["gaussian"][:16]
        best_row = next(
            r
            for r in rows
            if r.signal == "gaussian" and r.codec == cname and r.bpw == 2.0
        )
        for bw in (64, 128, 256):
            q_all, ok = encode_v4_beam_viterbi(x, c, sigma_c / best_row.best_gain, bw)
            sf, so, _, _ = _compute_sqnr_metrics(x, q_all, sigma_c, best_row.best_gain)
            beam_ablation.append(
                {
                    "codec": cname,
                    "bpw": 2.0,
                    "beam_width": bw,
                    "sqnr_fixed_gain_db": round(sf, 3),
                    "sqnr_tile_opt_db": round(so, 3),
                    "roundtrip_ok": ok,
                }
            )

    shannon = {f"{r:.1f}": round(6.0206 * r, 3) for r in (2.0, 2.5, 3.0, 3.5, 4.0)}
    payload = {
        "shannon_gaussian_db": shannon,
        "rows": [asdict(r) for r in rows],
        "beam_ablation_2bpw_n16": beam_ablation,
    }
    RESULTS_JSON.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"\nSaved {len(rows)} benchmark rows -> {RESULTS_JSON}")

    print("\n=== SUMMARY (gaussian) ===")
    print(
        f"{'bpw':>4} | {'codec':<16} | {'family':<15} | {'SQNR_fix':>8} | {'SQNR_opt':>8} | {'VALU/4w':>7} | {'a_sum':>5}"
    )
    print("-" * 78)
    for r in sorted(
        [r for r in rows if r.signal == "gaussian"],
        key=lambda z: (z.bpw, -z.sqnr_tile_opt_db),
    ):
        print(
            f"{r.bpw:4.1f} | {r.codec:<16} | {r.family:<15} | {r.sqnr_fixed_gain_db:8.3f} | "
            f"{r.sqnr_tile_opt_db:8.3f} | {r.rdna2_valu_per_4w:7d} | {str(r.needs_asum):>5}"
        )


if __name__ == "__main__":
    main()
