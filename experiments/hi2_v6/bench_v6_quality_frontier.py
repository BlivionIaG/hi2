#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Extended CPU SQNR Pareto-frontier benchmark for HI2 v6.0 quality-for-size.

Benchmarks remaining quality-per-bit vs inference-compute candidates on the
exact same test signals as ``bench_trellis_sqnr.py``:
- 1.5 bpw cold-expert tier (``u24_tri``, ``u24_tri63``, ``u24_ih4``)
- 127-level ``u24_tri63`` (2x ``__mul24``, 8 VALU/4w, [-63, +63], 0 a_sum)
- 1-bit fine split-trellis (``u24_tri_f1``, ``u24_tri63_f1``) at 2.5 & 3.0 bpw
- High-resolution ``u24_tri63_f2`` (``f=2``, [-87, +87], 12 VALU/4w) at 3.5 & 4.0 bpw
- GPU-beam scaling at 3.0 bpw (``B=64`` vs ``B=256`` on 8 Gaussian tiles)

Also checks all SWAR algebraic identities bit-exact and computes canonical
SHA-256 conformance digests for the normative spec.
"""

from __future__ import annotations

import hashlib
import json
import struct
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

import bench_trellis_sqnr as base
import numpy as np
import torch

OUT_DIR = Path(__file__).resolve().parent
RESULTS_JSON = OUT_DIR / "v6_frontier_results.json"

U24_K0 = base.U24_K0
U24_K1 = base.U24_K1


@dataclass
class FrontierRow:
    """Single quality-frontier benchmark record."""

    signal: str
    codec: str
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
    needs_asum: bool
    roundtrip_ok: bool
    elapsed_s: float


def _fn_u24_tri63(states: np.ndarray, phase: int) -> np.ndarray:
    a = (states * U24_K0[phase]) & 0xFFFFFFFF
    b = (states * U24_K1[phase]) & 0xFFFFFFFF
    p6 = (a >> 2) & 0x3F3F3F3F
    n6 = (b >> 2) & 0x3F3F3F3F
    q_s = ((p6 | 0x80808080) - n6) ^ 0x80808080
    return base._eval_swar_words_to_i8(q_s)


def _step_score_and_fine_gen(
    fine_bits: int,
    fine_delta: float,
    coarse_np: np.ndarray,
    target_step: np.ndarray,
    raw_scale: float,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Compute squared error and optimal fine code for arbitrary fine_bits in {0,1,2}."""
    y = target_step * raw_scale
    if fine_bits == 0:
        return ((coarse_np - y) ** 2).sum(axis=-1), None

    sym_center = float((1 << fine_bits) - 1)  # 1.0 for f=1, 3.0 for f=2
    half_span = sym_center * 0.5  # 0.5 for f=1, 1.5 for f=2
    f_opt = np.clip(
        np.rint(((y - coarse_np) / (2.0 * fine_delta)) + half_span),
        0.0,
        float((1 << fine_bits) - 1),
    )
    total = coarse_np + fine_delta * (2.0 * f_opt - sym_center)
    return ((total - y) ** 2).sum(axis=-1), f_opt.astype(np.int64)


def pack_fine_words(fines: np.ndarray, fine_bits: int) -> np.ndarray:
    """Pack ``[N, 64, 4]`` planar byte-lane fine codes into uint32 words."""
    n_tiles = fines.shape[0]
    if fine_bits == 1:
        # 8 steps/word, 1 bit per byte-lane weight: bit (8*b + (t & 7))
        wf = np.zeros((n_tiles, 8), dtype=np.uint32)
        for t in range(64):
            f_t = fines[:, t, :].astype(np.uint32)
            word = f_t[:, 0] | (f_t[:, 1] << 8) | (f_t[:, 2] << 16) | (f_t[:, 3] << 24)
            wf[:, t >> 3] |= word << (t & 7)
        return wf
    if fine_bits == 2:
        # 4 steps/word, 2 bits per byte-lane weight
        wf = np.zeros((n_tiles, 16), dtype=np.uint32)
        for t in range(64):
            f_t = fines[:, t, :].astype(np.uint32)
            word = f_t[:, 0] | (f_t[:, 1] << 8) | (f_t[:, 2] << 16) | (f_t[:, 3] << 24)
            wf[:, t >> 2] |= word << (2 * (t & 3))
        return wf
    raise ValueError(f"Unsupported fine_bits={fine_bits}")


def read_fine_word(wf: np.ndarray, t: int, fine_bits: int) -> np.ndarray:
    """Unpack step ``t`` fine byte-lane values ``[N, 4]`` from packed ``wf``."""
    if fine_bits == 1:
        w = (wf[:, t >> 3] >> (t & 7)) & 0x01010101
    elif fine_bits == 2:
        w = (wf[:, t >> 2] >> (2 * (t & 3))) & 0x03030303
    else:
        raise ValueError(f"Unsupported fine_bits={fine_bits}")
    return np.stack([(w >> (8 * k)) & 0xFF for k in range(4)], axis=-1).astype(
        np.float32
    )


def encode_v4_sym_viterbi(
    x: torch.Tensor,
    eval_fn: Callable[[np.ndarray, int], np.ndarray],
    kS_c: int,
    fine_bits: int,
    fine_delta: float,
    raw_scale: float,
    beam_width: int,
    L: int = 24,
) -> tuple[torch.Tensor, bool]:
    """2-pass tail-biting beam Viterbi supporting f=0,1,2 + bitstream roundtrip check."""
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

    # Pass 1: tail-biting seed discovery
    beam_states = np.zeros((n_tiles, 1), dtype=np.uint64)
    beam_costs = np.zeros((n_tiles, 1), dtype=np.float32)
    for t in range(n_steps):
        cur_B = beam_states.shape[1]
        cand_win = ((beam_states[:, :, None] << kS_c) | br_all) & window_mask
        cand_flat = cand_win.reshape(n_tiles, cur_B * n_branches)
        coarse_vals = eval_fn(cand_flat, t & 3)
        step_err, _ = _step_score_and_fine_gen(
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

    # Pass 2: constrained tail-biting from s0 -> s0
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
        coarse_vals = eval_fn(cand_flat, t & 3)
        step_err, f_opt = _step_score_and_fine_gen(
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

    # Full circular coarse + planar fine bitstream roundtrip verification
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
        c_dec = eval_fn(dec_states[:, t], t & 3)
        w_dir = ((st << kS_c) | branches[:, t].astype(np.uint64)) & window_mask
        c_dir = eval_fn(w_dir, t & 3)
        if fine_bits > 0 and wf is not None and fines is not None:
            f_dec = read_fine_word(wf, t, fine_bits)
            f_dir = fines[:, t, :].astype(np.float32)
            out[:, t, :] = c_dec + fine_delta * (2.0 * f_dec - sym_center)
            direct[:, t, :] = c_dir + fine_delta * (2.0 * f_dir - sym_center)
        else:
            out[:, t, :] = c_dec
            direct[:, t, :] = c_dir
        st = w_dir & state_mask
    assert np.array_equal(out, direct), "Circular + planar roundtrip mismatch"
    return torch.from_numpy(out.reshape(n_tiles, base.TILE_ELEMS)), True


def verify_swar_identities_and_stats() -> None:
    """Assert 10,000 SWAR bit-identities and low byte-lane correlation for new codecs."""
    rng = np.random.default_rng(77)

    def to_i8(word: int) -> list[int]:
        out = []
        for k in range(4):
            b = (word >> (8 * k)) & 0xFF
            out.append(b - 256 if b >= 128 else b)
        return out

    for _ in range(10_000):
        x = int(rng.integers(0, 1 << 24))
        p = int(rng.integers(0, 4))
        a = (x * U24_K0[p]) & 0xFFFFFFFF
        b = (x * U24_K1[p]) & 0xFFFFFFFF
        p6 = (a >> 2) & 0x3F3F3F3F
        n6 = (b >> 2) & 0x3F3F3F3F

        # 1. u24_tri63 [-63, +63]
        q63 = to_i8(((p6 | 0x80808080) - n6) ^ 0x80808080)
        for k in range(4):
            pk = (a >> (8 * k + 2)) & 0x3F
            nk = (b >> (8 * k + 2)) & 0x3F
            assert q63[k] == pk - nk

        # 2. u24_tri63_f1 for delta in {16, 24, 32}
        f1 = int(rng.integers(0, 16))
        f1_w = (
            (f1 & 1)
            | (((f1 >> 1) & 1) << 8)
            | (((f1 >> 2) & 1) << 16)
            | (((f1 >> 3) & 1) << 24)
        )
        for delta, dmask in [(16, 0x10101010), (24, 0x18181818), (32, 0x20202020)]:
            sh = 5 if delta == 16 else (6 if delta == 32 else None)
            fine_term = (f1_w << sh) if sh is not None else ((f1_w << 5) + (f1_w << 4))
            q_f1 = to_i8(((p6 + fine_term + 0x80808080) - (n6 + dmask)) ^ 0x80808080)
            for k in range(4):
                pk = (a >> (8 * k + 2)) & 0x3F
                nk = (b >> (8 * k + 2)) & 0x3F
                fk = (f1 >> k) & 1
                assert q_f1[k] == (pk - nk) + delta * (2 * fk - 1)

        # 3. u24_tri_f1 (1 mul) for delta in {4, 6, 8}
        p4 = (a >> 4) & 0x0F0F0F0F
        n4 = a & 0x0F0F0F0F
        for delta, dmask in [(4, 0x04040404), (6, 0x06060606), (8, 0x08080808)]:
            fine_term = (f1_w * (2 * delta)) & 0xFFFFFFFF
            q_tf1 = to_i8(((p4 + fine_term + 0x80808080) - (n4 + dmask)) ^ 0x80808080)
            for k in range(4):
                pk = (a >> (8 * k + 4)) & 0xF
                nk = (a >> (8 * k)) & 0xF
                fk = (f1 >> k) & 1
                assert q_tf1[k] == (pk - nk) + delta * (2 * fk - 1)

        # 4. u24_tri63_f2 (delta=8)
        f2 = int(rng.integers(0, 256))
        f2_w = (
            (f2 & 3)
            | (((f2 >> 2) & 3) << 8)
            | (((f2 >> 4) & 3) << 16)
            | (((f2 >> 6) & 3) << 24)
        )
        q_f2 = to_i8(((p6 + (f2_w << 4) + 0x80808080) - (n6 + 0x18181818)) ^ 0x80808080)
        for k in range(4):
            pk = (a >> (8 * k + 2)) & 0x3F
            nk = (b >> (8 * k + 2)) & 0x3F
            fk = (f2 >> (2 * k)) & 3
            assert q_f2[k] == (pk - nk) + 8 * (2 * fk - 3)

    xs = rng.integers(0, 1 << 24, size=100_000, dtype=np.uint64)
    for p in range(4):
        vals = _fn_u24_tri63(xs, p)
        corr = np.corrcoef(vals.T)
        off = float(np.max(np.abs(corr - np.eye(4))))
        assert off < 0.02, f"u24_tri63 high lane corr {off} at p={p}"
        print(
            f"u24_tri63 p={p}: mean={vals.mean():+.4f} std={vals.std():.4f} "
            f"max|corr|={off:.4f} range=[{int(vals.min())}, {int(vals.max())}]"
        )
    print("10,000 random SWAR algebraic checks + tri63 lane check: PASS")


def estimate_std(
    eval_fn: Callable[[np.ndarray, int], np.ndarray],
    fine_bits: int,
    fine_delta: float,
    L: int = 24,
) -> float:
    rng = np.random.default_rng(7)
    states = rng.integers(0, 1 << L, size=100_000, dtype=np.uint64)
    sym_center = float((1 << fine_bits) - 1) if fine_bits > 0 else 0.0
    parts = []
    for p in range(4):
        c = eval_fn(states, p)
        if fine_bits > 0:
            f = rng.integers(0, 1 << fine_bits, size=(100_000, 4)).astype(np.float32)
            c = c + fine_delta * (2.0 * f - sym_center)
        parts.append(c)
    arr = np.concatenate(parts, axis=0)
    return float(arr.std())


def compute_conformance_digests() -> dict[str, dict[str, object]]:
    """Compute canonical SHA-256[:16] conformance vectors on byte j=(37*j+11)&255."""
    specs = [
        ("u24_tri_k1p5", base._fn_u24_tri, 12, 6, 0, 0.0),
        ("u24_tri63_k1p5", _fn_u24_tri63, 12, 6, 0, 0.0),
        ("u24_tri_k2", base._fn_u24_tri, 16, 8, 0, 0.0),
        ("u24_tri63_k2", _fn_u24_tri63, 16, 8, 0, 0.0),
        ("u24_tri_k2p5", base._fn_u24_tri, 20, 10, 0, 0.0),
        ("u24_tri63_f1_k2p5_d24", _fn_u24_tri63, 20, 6, 1, 24.0),
        ("u24_tri_k3", base._fn_u24_tri, 24, 12, 0, 0.0),
        ("u24_tri63_k3", _fn_u24_tri63, 24, 12, 0, 0.0),
        ("u24_tri63_f1_k3_d16", _fn_u24_tri63, 24, 8, 1, 16.0),
        ("u24_ih4s_k3p5", base._fn_u24_ih4, 28, 6, 2, 4.0),
        ("u24_tri63_f2_k3p5_d8", _fn_u24_tri63, 28, 6, 2, 8.0),
        ("u24_q2z_k4", base._fn_u24_q2_coarse, 32, 8, 2, 4.0),
        ("u24_tri63_f2_k4_d8", _fn_u24_tri63, 32, 8, 2, 8.0),
    ]
    out: dict[str, dict[str, object]] = {}
    for name, fn, total_words, ks_c, fb, delta in specs:
        raw = bytes((37 * j + 11) & 0xFF for j in range(total_words * 4))
        words = np.array(struct.unpack(f"<{total_words}I", raw), dtype=np.uint32)[
            None, :
        ]
        wc = (64 * ks_c + 31) // 32
        wf = words[:, wc:] if fb > 0 else None
        states = (
            base.read_circular_windows(
                torch.from_numpy(words[:, :wc].view(np.int32)), 64, ks_c, 24
            )
            .numpy()
            .astype(np.uint64)
        )
        vals = []
        sym_center = float((1 << fb) - 1) if fb > 0 else 0.0
        for t in range(64):
            c = fn(states[:, t], t & 3)[0]
            if fb > 0 and wf is not None:
                fw = read_fine_word(wf, t, fb)[0]
                if name == "u24_q2z_k4":
                    v = c + 4.0 * fw - 21.0
                else:
                    v = c + delta * (2.0 * fw - sym_center)
            else:
                v = c
            vals.extend(int(round(float(z))) for z in v)
        arr = np.array(vals, dtype=np.int8)
        assert arr.shape == (256,)
        digest = hashlib.sha256(arr.tobytes()).hexdigest()[:16]
        out[name] = {
            "bytes": total_words * 4,
            "first_8": vals[:8],
            "sha256_16": digest,
        }
        print(
            f"vector {name:22s}: bytes={total_words * 4:3d} sha256[:16]={digest} first8={vals[:8]}"
        )
    return out


def main() -> None:
    verify_swar_identities_and_stats()
    signals = base.generate_test_signals(base.N_TILES)
    rows: list[FrontierRow] = []

    def run_cfg(
        codec_name: str,
        fn: Callable[[np.ndarray, int], np.ndarray],
        bpw: float,
        kS_c: int,
        fine_bits: int,
        fine_delta: float,
        valu_4w: int,
        beam_w: int,
        n_tiles: int,
    ) -> None:
        sigma = estimate_std(fn, fine_bits, fine_delta, L=24)
        pilot_bw = min(beam_w, 32)
        gauss_best_g: float | None = None
        for sig_name, x_full in signals.items():
            x = x_full[:n_tiles]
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
                qp, _ = encode_v4_sym_viterbi(
                    pilot, fn, kS_c, fine_bits, fine_delta, sigma / g, pilot_bw
                )
                mse = float(((pilot - qp * (g / sigma)) ** 2).mean().item())
                if mse < best_mse:
                    best_mse = mse
                    best_g = g
            if sig_name == "gaussian":
                gauss_best_g = best_g
            q_all, ok = encode_v4_sym_viterbi(
                x, fn, kS_c, fine_bits, fine_delta, sigma / best_g, beam_w
            )
            sf, so, mf, mo = base._compute_sqnr_metrics(x, q_all, sigma, best_g)
            dt = time.time() - t0
            rows.append(
                FrontierRow(
                    signal=sig_name,
                    codec=codec_name,
                    bpw=bpw,
                    n_tiles=n_tiles,
                    beam_width=beam_w,
                    L=24,
                    kS_c=kS_c,
                    fine_bits=fine_bits,
                    fine_delta=fine_delta,
                    best_gain=best_g,
                    sqnr_fixed_gain_db=round(sf, 3),
                    sqnr_tile_opt_db=round(so, 3),
                    mse_fixed_gain=round(mf, 6),
                    mse_tile_opt=round(mo, 6),
                    rdna2_valu_per_4w=valu_4w,
                    needs_asum=False,
                    roundtrip_ok=ok,
                    elapsed_s=round(dt, 3),
                )
            )
            print(
                f"[{sig_name:15s}] {codec_name:18s} @{bpw:.1f}bpw (d={fine_delta:g}) "
                f"SQNR={sf:.3f}/{so:.3f} dB (g={best_g:.2f}, B={beam_w}, n={n_tiles}, {dt:.1f}s)"
            )

    # 1. Cold-expert 1.5 bpw tier (kS_c = 6, f = 0, B=256, n=32)
    run_cfg("u24_tri", base._fn_u24_tri, 1.5, 6, 0, 0.0, 7, 256, 32)
    run_cfg("u24_tri63", _fn_u24_tri63, 1.5, 6, 0, 0.0, 8, 256, 32)
    run_cfg("u24_ih4", base._fn_u24_ih4, 1.5, 6, 0, 0.0, 12, 256, 32)

    # 2. u24_tri63 (2x __mul24, 8 VALU/4w) across 2.0 / 2.5 / 3.0 bpw
    run_cfg("u24_tri63", _fn_u24_tri63, 2.0, 8, 0, 0.0, 8, 256, 32)
    run_cfg("u24_tri63", _fn_u24_tri63, 2.5, 10, 0, 0.0, 8, 128, 32)
    run_cfg("u24_tri63", _fn_u24_tri63, 3.0, 12, 0, 0.0, 8, 64, 16)

    # 3. f=1 split-trellis delta sweep on pilot tiles, then full eval at 2.5 & 3.0 bpw
    x_g = signals["gaussian"]
    pilot_deltas: dict[tuple[str, float], float] = {}
    for cname, fn, ks_c, d_list in [
        ("u24_tri_f1", base._fn_u24_tri, 6, [4.0, 6.0, 8.0]),
        ("u24_tri_f1", base._fn_u24_tri, 8, [4.0, 6.0, 8.0]),
        ("u24_tri63_f1", _fn_u24_tri63, 6, [16.0, 24.0, 32.0]),
        ("u24_tri63_f1", _fn_u24_tri63, 8, [16.0, 24.0, 32.0]),
    ]:
        bpw = (ks_c + 4) / 4.0
        best_d, best_sqnr = d_list[0], -1e9
        for d in d_list:
            sig = estimate_std(fn, 1, d, L=24)
            # Test gain 1.0 & 1.1 on 4 pilot tiles
            for g in (1.0, 1.1):
                qp, _ = encode_v4_sym_viterbi(x_g[:4], fn, ks_c, 1, d, sig / g, 64)
                _, so, _, _ = base._compute_sqnr_metrics(x_g[:4], qp, sig, g)
                if so > best_sqnr:
                    best_sqnr = so
                    best_d = d
        pilot_deltas[(cname, bpw)] = best_d
        print(
            f"Pilot f=1 delta pick {cname}@{bpw:.1f}: delta={best_d:g} (SQNR={best_sqnr:.3f} dB)"
        )

    run_cfg(
        "u24_tri_f1",
        base._fn_u24_tri,
        2.5,
        6,
        1,
        pilot_deltas[("u24_tri_f1", 2.5)],
        10,
        256,
        32,
    )
    run_cfg(
        "u24_tri_f1",
        base._fn_u24_tri,
        3.0,
        8,
        1,
        pilot_deltas[("u24_tri_f1", 3.0)],
        10,
        256,
        32,
    )
    run_cfg(
        "u24_tri63_f1",
        _fn_u24_tri63,
        2.5,
        6,
        1,
        pilot_deltas[("u24_tri63_f1", 2.5)],
        11,
        256,
        32,
    )
    run_cfg(
        "u24_tri63_f1",
        _fn_u24_tri63,
        3.0,
        8,
        1,
        pilot_deltas[("u24_tri63_f1", 3.0)],
        11,
        256,
        32,
    )

    # 4. f=2 high-res u24_tri63_f2 (delta=8, [-87, +87], 12 VALU/4w) at 3.5 & 4.0 bpw
    run_cfg("u24_tri63_f2", _fn_u24_tri63, 3.5, 6, 2, 8.0, 12, 256, 32)
    run_cfg("u24_tri63_f2", _fn_u24_tri63, 4.0, 8, 2, 8.0, 12, 256, 32)

    # 5. Beam-width scaling at 3.0 bpw (B=64 vs B=256 on 8 Gaussian tiles)
    beam_3bpw: list[dict[str, object]] = []
    for cname, fn in [("u24_tri", base._fn_u24_tri), ("u24_tri63", _fn_u24_tri63)]:
        sigma = estimate_std(fn, 0, 0.0, L=24)
        best_g = (
            next(
                r.best_gain
                for r in rows
                if r.signal == "gaussian" and r.codec == cname and r.bpw == 3.0
            )
            if cname == "u24_tri63"
            else 1.15
        )
        for bw in (64, 256):
            t0 = time.time()
            q8, ok = encode_v4_sym_viterbi(x_g[:8], fn, 12, 0, 0.0, sigma / best_g, bw)
            sf, so, _, _ = base._compute_sqnr_metrics(x_g[:8], q8, sigma, best_g)
            beam_3bpw.append(
                {
                    "codec": cname,
                    "bpw": 3.0,
                    "n_tiles": 8,
                    "beam_width": bw,
                    "best_gain": best_g,
                    "sqnr_fixed_gain_db": round(sf, 3),
                    "sqnr_tile_opt_db": round(so, 3),
                    "roundtrip_ok": ok,
                    "elapsed_s": round(time.time() - t0, 2),
                }
            )
            print(
                f"[beam 3.0bpw] {cname:10s} B={bw:3d} n=8: SQNR={sf:.3f}/{so:.3f} dB ({time.time() - t0:.1f}s)"
            )

    conformance = compute_conformance_digests()

    payload = {
        "shannon_gaussian_1p5_db": round(6.0206 * 1.5, 3),
        "rows": [asdict(r) for r in rows],
        "beam_scaling_3bpw_n8": beam_3bpw,
        "conformance_digests": conformance,
    }
    RESULTS_JSON.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"\nSaved {len(rows)} rows -> {RESULTS_JSON}")


if __name__ == "__main__":
    main()
