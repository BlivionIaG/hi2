#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Real-model evaluation on LiquidAI/LFM3-1.7B: HI2 v5.0 vs HI2 v6.0 on V620.

Compares closed-loop quantized-prefix quantization across:
- BF16 reference
- HI2 v5.0 scalar GPTQ (``gauss_lm_i8``, 2.0 / 2.5 / 3.0 / 3.5 / 4.0 bpw)
- HI2 v6.0 u24 Block-LDLQ + HIP Top-128 Viterbi + ``post_ldlq_sv``:
  * 2.0 bpw (``rot_out=1`` vs ``rot_out=128``, and ``no_sv`` ablation)
  * 2.5 bpw (``u24_tri_k2p5``)
  * 3.0 bpw (``u24_tri_f1_k3``, 1-bit fine split-trellis winner)
  * 3.5 bpw (``u24_ih4s_k3p5``, 2-bit fine Irwin-Hall split-trellis winner)
  * Mixed-width ~2.5 bpw quality-for-size manifest
  * Non-destructive ``qheal`` (frozen trellis bits, tuned continuous scales/norms)
  * ``A8 pertok`` vs ``A16`` inference parity

All results are written incrementally after every arm to ``lfm3_1p7b_results.json``.
"""

from __future__ import annotations

import argparse
import ctypes
import gc
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_DIR = "/home/chenco_adm/.cache/huggingface/hub/models--LiquidAI--LFM3-1.7B/snapshots/f382538cba9c99c6706a608e91c567c7b530b751"
CALIB_JSONL = "/home/chenco_adm/calib_v4/calib_mix.jsonl"
WIKI_RAW = "/home/chenco_adm/w4a8_runs/hi2v6-lfm3/wiki.test.raw"
HIP_SO = "/home/chenco_adm/w4a8_runs/hi2v6-lfm3/libhi2v6_viterbi.so"
OUT_JSON = Path("/home/chenco_adm/w4a8_runs/hi2v6-lfm3/lfm3_1p7b_results.json")

SEED_COL = 0x12345678
SEED_ROW = 0x9E3779B9

U24_K0 = (0x9C08B7, 0x21C301, 0xBE79B1, 0x93FDED)
U24_K1 = (0xA3BAE7, 0x541CA5, 0x64AA37, 0xB0A0D3)

# HI2 v5.0 normative scalar int8 Lloyd-Max levels (scaled by 1/std during GPTQ)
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

# Pre-measured std of each v6 mode_id from 100k random states and default gain
MODE_SPECS: dict[int, dict[str, object]] = {
    0: {"name": "u24_tri_k1p5", "bpw": 1.5, "default_g": 0.95},
    1: {"name": "u24_tri_k2", "bpw": 2.0, "default_g": 1.00},
    2: {"name": "u24_tri_k2p5", "bpw": 2.5, "default_g": 1.15},
    3: {"name": "u24_tri_f1_k3", "bpw": 3.0, "default_g": 1.15},
    4: {"name": "u24_ih4s_k3p5", "bpw": 3.5, "default_g": 1.10},
    5: {"name": "u24_q2z_k4", "bpw": 4.0, "default_g": 1.25},
    6: {"name": "u24_tri_f1_k2p5", "bpw": 2.5, "default_g": 1.15},
}


def load_hip_lib() -> ctypes.CDLL:
    lib = ctypes.CDLL(HIP_SO)
    lib.hi2v6_viterbi_encode.argtypes = [
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    lib.hi2v6_viterbi_encode.restype = ctypes.c_int
    lib.hi2v5_gptq_block.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    lib.hi2v5_gptq_block.restype = ctypes.c_int
    return lib


def build_h128(
    device: torch.device, dtype: torch.dtype = torch.float32
) -> torch.Tensor:
    h = torch.tensor([[1.0]], dtype=torch.float64)
    for _ in range(7):
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    return (h / math.sqrt(128.0)).to(device=device, dtype=dtype)


def rademacher_signs(seed: int, n: int, device: torch.device) -> torch.Tensor:
    idx = np.arange(n, dtype=np.uint64)
    val = (((seed ^ idx) & 0xFFFFFFFF) * np.uint64(2654435761)) & np.uint64(0xFFFFFFFF)
    neg = ((val >> np.uint64(31)) & np.uint64(1)) == 1
    arr = np.where(neg, -1.0, 1.0).astype(np.float32)
    return torch.from_numpy(arr).to(device=device)


def rot_right_128(
    x: torch.Tensor, signs: torch.Tensor, h128: torch.Tensor
) -> torch.Tensor:
    """Compute (x * signs) @ H128 blockwise along last dim."""
    *prefix, K = x.shape
    xs = (x * signs).reshape(*prefix, K // 128, 128)
    return torch.matmul(xs, h128).reshape(*prefix, K)


def rot_left_128(
    w: torch.Tensor, signs: torch.Tensor, h128: torch.Tensor
) -> torch.Tensor:
    """Compute H128 @ (signs[:, None] * w) blockwise along dim=0."""
    R, K = w.shape
    ws = (signs[:, None] * w).reshape(R // 128, 128, K)
    return torch.matmul(h128, ws).reshape(R, K)


def unrot_out_128(
    y: torch.Tensor, signs: torch.Tensor, h128: torch.Tensor
) -> torch.Tensor:
    """Invert rot_left_128 on output activations y: (y @ H128) * signs."""
    *prefix, R = y.shape
    yr = torch.matmul(y.reshape(*prefix, R // 128, 128), h128).reshape(*prefix, R)
    return yr * signs


def estimate_mode_stds() -> dict[int, float]:
    """Compute exact empirical int8 std for modes 0..6."""
    rng = np.random.default_rng(7)
    states = rng.integers(0, 1 << 24, size=100_000, dtype=np.uint64)
    out: dict[int, float] = {}
    for mid in MODE_SPECS:
        parts = []
        for p in range(4):
            a = (states * U24_K0[p]) & 0xFFFFFFFF
            if mid in (0, 1, 2, 3, 6):
                hi = (a >> 4) & 0x0F0F0F0F
                lo = a & 0x0F0F0F0F
                c = np.stack(
                    [
                        ((hi >> (8 * k)) & 0xFF).astype(np.int32)
                        - ((lo >> (8 * k)) & 0xFF).astype(np.int32)
                        for k in range(4)
                    ],
                    axis=-1,
                ).astype(np.float32)
                if mid in (3, 6):
                    delta = 6.0 if mid == 3 else 4.0
                    f = rng.integers(0, 2, size=(100_000, 4)).astype(np.float32)
                    c = c + delta * (2.0 * f - 1.0)
            elif mid == 4:
                bv = (states * U24_K1[p]) & 0xFFFFFFFF
                pos = (a & 0x0F0F0F0F) + ((a >> 4) & 0x0F0F0F0F)
                neg = (bv & 0x0F0F0F0F) + ((bv >> 4) & 0x0F0F0F0F)
                c = np.stack(
                    [
                        ((pos >> (8 * k)) & 0xFF).astype(np.int32)
                        - ((neg >> (8 * k)) & 0xFF).astype(np.int32)
                        for k in range(4)
                    ],
                    axis=-1,
                ).astype(np.float32)
                f = rng.integers(0, 4, size=(100_000, 4)).astype(np.float32)
                c = c + 4.0 * (2.0 * f - 3.0)
            else:
                cw = (a & 0x0F0F0F0F) + ((a >> 4) & 0x0F0F0F0F)
                c = np.stack(
                    [((cw >> (8 * k)) & 0xFF).astype(np.int32) for k in range(4)],
                    axis=-1,
                ).astype(np.float32)
                f = rng.integers(0, 4, size=(100_000, 4)).astype(np.float32)
                c = c + 4.0 * f - 21.0
            parts.append(c)
        out[mid] = float(np.concatenate(parts, axis=0).std())
    return out


# ---------------------------------------------------------------------------
# Quantized module wrapper (supports A16 & A8 pertok + non-destructive qheal)
# ---------------------------------------------------------------------------


class QuantizedLinearV6(nn.Module):
    """Stores frozen int8 rotated weights + tunable continuous scales."""

    def __init__(
        self,
        q_i8_rot: torch.Tensor,  # [R, K] int8 on CPU/GPU (frozen discrete codes!)
        row_scale: torch.Tensor,  # [R] fp32
        d_in: torch.Tensor,
        d_out: torch.Tensor | None,
        h128: torch.Tensor,
        rot_out: int,
        a8_pertok: bool = False,
    ) -> None:
        super().__init__()
        self.register_buffer("q_i8", q_i8_rot.contiguous(), persistent=False)
        self.row_scale = nn.Parameter(
            row_scale.to(torch.float32).clone(), requires_grad=False
        )
        self.scale_mult = nn.Parameter(
            torch.ones_like(self.row_scale), requires_grad=False
        )
        self.register_buffer("d_in", d_in, persistent=False)
        self.d_out = d_out
        self.h128 = h128
        self.rot_out = rot_out
        self.a8_pertok = a8_pertok
        self.qheal_suh: nn.Parameter | None = None
        self._eval_w_bf16: torch.Tensor | None = None
        self._q_i8_bf16: torch.Tensor | None = None

    @torch.no_grad()
    def prepare_eval_cache(self, a8: bool) -> None:
        self.a8_pertok = a8
        if a8:
            self._eval_w_bf16 = None
            self._q_i8_bf16 = self.q_i8.to(torch.bfloat16)
        else:
            self._q_i8_bf16 = None
            eff_scale = (self.row_scale * self.scale_mult).detach()
            w_rot = self.q_i8.to(torch.float32) * eff_scale[:, None]
            if self.rot_out == 128 and self.d_out is not None:
                w_rot = unrot_out_128(w_rot.T, self.d_out, self.h128).T
            w_eff = unrot_out_128(w_rot, self.d_in, self.h128)
            self._eval_w_bf16 = w_eff.to(torch.bfloat16)

    def clear_eval_cache(self) -> None:
        self._eval_w_bf16 = None
        self._q_i8_bf16 = None

    def set_a8(self, enabled: bool) -> None:
        self.a8_pertok = enabled

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training and self._eval_w_bf16 is not None and not self.a8_pertok:
            return F.linear(x.to(torch.bfloat16), self._eval_w_bf16).to(x.dtype)
        orig_dtype = x.dtype
        xf = x.to(torch.float32)
        if self.qheal_suh is not None:
            xf = xf * self.qheal_suh
        x_rot = rot_right_128(xf, self.d_in, self.h128)
        w_bf16 = (
            self._q_i8_bf16
            if self._q_i8_bf16 is not None
            else self.q_i8.to(torch.bfloat16)
        )
        eff_scale = self.row_scale * self.scale_mult
        if self.a8_pertok:
            amax = x_rot.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
            dx = amax / 127.0
            x_q = torch.clamp(torch.round(x_rot / dx), -127.0, 127.0)
            y_rot = F.linear(x_q.to(torch.bfloat16), w_bf16).to(torch.float32)
            y_rot = y_rot * (dx * eff_scale)
        else:
            y_rot = F.linear(x_rot.to(torch.bfloat16), w_bf16).to(torch.float32)
            y_rot = y_rot * eff_scale
        if self.rot_out == 128 and self.d_out is not None:
            y_rot = unrot_out_128(y_rot, self.d_out, self.h128)
        return y_rot.to(orig_dtype)


# ---------------------------------------------------------------------------
# Solvers: HI2 v5.0 scalar GPTQ & HI2 v6.0 Block-LDLQ + HIP Viterbi
# ---------------------------------------------------------------------------


def prepare_hessian_inv(H_fp64: torch.Tensor, damp_frac: float = 0.01) -> torch.Tensor:
    """Damped Cholesky upper factor U of inv(H) so U.T @ U = inv(H)."""
    H = H_fp64.clone()
    K = H.shape[0]
    diag = torch.diag(H)
    dead = diag <= 0
    if dead.any():
        H[dead, dead] = 1.0
    mean_d = torch.diag(H).mean().item()
    damp = max(damp_frac * mean_d, 1e-6)
    for mult in (1.0, 4.0, 16.0, 64.0):
        try:
            Hd = H + (damp * mult) * torch.eye(K, dtype=torch.float64, device=H.device)
            L = torch.linalg.cholesky(Hd)
            H_inv = torch.cholesky_inverse(L)
            return torch.linalg.cholesky(H_inv, upper=True)
        except RuntimeError:
            continue
    return torch.eye(K, dtype=torch.float64, device=H.device)


def solve_v5_gptq(
    lib: ctypes.CDLL,
    W_hf: torch.Tensor,
    U_hinv: torch.Tensor,
    bpw: float,
    h128: torch.Tensor,
    d_in: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """HI2 v5.0 Full-H GPTQ via compiled HIP kernel (gauss_lm_i8, uniform or 50/50)."""
    R, K = W_hf.shape
    W_rot = rot_right_128(W_hf.to(torch.float32), d_in, h128).clone()
    U = U_hinv.to(torch.float32).contiguous()

    def norm_levels(nb: int) -> tuple[torch.Tensor, float]:
        lv = torch.tensor(GAUSS_LM_I8[nb], dtype=torch.float32, device=W_hf.device)
        return lv, float(lv.std(unbiased=False).item())

    row_std = W_rot.std(dim=1, keepdim=False).clamp(min=1e-6)
    Q_i8 = torch.empty((R, K), dtype=torch.int8, device=W_hf.device)
    row_scale = torch.empty((R,), dtype=torch.float32, device=W_hf.device)
    row_nbits = torch.empty((R,), dtype=torch.uint8, device=W_hf.device)

    if bpw in (2.0, 3.0, 4.0):
        nb = int(bpw)
        lv, lstd = norm_levels(nb)
        best_g = 1.05
        best_err = float("inf")
        sample = W_rot[: min(R, 256)] / row_std[: min(R, 256), None]
        for g in (0.95, 1.05, 1.15, 1.25):
            sc = g / lstd
            idx = torch.argmin(
                (sample.unsqueeze(-1) - (lv * sc).view(1, 1, -1)) ** 2, dim=-1
            )
            mse = float(((sample - lv[idx] * sc) ** 2).mean().item())
            if mse < best_err:
                best_err = mse
                best_g = g
        row_scale.copy_(row_std * (best_g / lstd))
        row_nbits.fill_(nb)
    else:
        nb_lo = 2 if bpw == 2.5 else 3
        nb_hi = nb_lo + 1
        _, std_lo = norm_levels(nb_lo)
        _, std_hi = norm_levels(nb_hi)
        row_norm = W_rot.pow(2).sum(dim=1)
        order = torch.argsort(row_norm, descending=True)
        hi_mask = torch.zeros(R, dtype=torch.bool, device=W_hf.device)
        hi_mask[order[: R // 2]] = True
        row_scale[hi_mask] = row_std[hi_mask] * (1.25 / std_hi)
        row_scale[~hi_mask] = row_std[~hi_mask] * (1.15 / std_lo)
        row_nbits[hi_mask] = nb_hi
        row_nbits[~hi_mask] = nb_lo

    W_work = W_rot.clone()
    block_sz = 128
    stream = torch.cuda.current_stream().cuda_stream
    q_blk = torch.empty((R, block_sz), dtype=torch.int8, device=W_hf.device)
    e_blk = torch.empty((R, block_sz), dtype=torch.float32, device=W_hf.device)

    for i0 in range(0, K, block_sz):
        i1 = min(i0 + block_sz, K)
        bsz = i1 - i0
        W_blk = W_work[:, i0:i1].contiguous()
        U_blk = U[i0:i1, i0:i1].contiguous()
        q_cur = (
            q_blk[:, :bsz]
            if bsz == block_sz
            else torch.empty((R, bsz), dtype=torch.int8, device=W_hf.device)
        )
        e_cur = (
            e_blk[:, :bsz]
            if bsz == block_sz
            else torch.empty((R, bsz), dtype=torch.float32, device=W_hf.device)
        )
        rc = lib.hi2v5_gptq_block(
            W_blk.data_ptr(),
            U_blk.data_ptr(),
            row_scale.data_ptr(),
            row_nbits.data_ptr(),
            q_cur.data_ptr(),
            e_cur.data_ptr(),
            R,
            bsz,
            stream,
        )
        assert rc == 0
        Q_i8[:, i0:i1] = q_cur
        if i1 < K:
            W_work[:, i1:] -= e_cur @ U[i0:i1, i1:]

    return Q_i8, row_scale


def solve_v6_ldlq(
    lib: ctypes.CDLL,
    mode_id: int,
    sigma_c: float,
    W_hf: torch.Tensor,
    U_hinv: torch.Tensor,
    H_rot: torch.Tensor,
    h128: torch.Tensor,
    d_in: torch.Tensor,
    d_out: torch.Tensor | None,
    rot_out: int,
    use_post_sv: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """HI2 v6.0 Block-LDLQ (16-col Schur propagation) + HIP Top-128 u24 Viterbi + post_ldlq_sv."""
    R, K = W_hf.shape
    if mode_id == 8:
        # plain8: direct signed int8 per-row scaling after rotation (no Viterbi needed)
        W_rot = rot_right_128(W_hf.to(torch.float32), d_in, h128)
        if rot_out == 128 and d_out is not None:
            W_rot = rot_left_128(W_rot, d_out, h128)
        row_scale = W_rot.abs().amax(dim=1).clamp(min=1e-8) / 127.0
        q_i8 = torch.clamp(torch.round(W_rot / row_scale[:, None]), -127.0, 127.0).to(
            torch.int8
        )
        return q_i8, row_scale

    W_rot = rot_right_128(W_hf.to(torch.float32), d_in, h128)
    if rot_out == 128 and d_out is not None:
        W_rot = rot_left_128(W_rot, d_out, h128)
    W_orig_rot = W_rot.clone()

    # Initial row scale from rotated weight std
    row_std = W_rot.std(dim=1).clamp(min=1e-6)

    # Quick 5-pt warm g_scale probe on up to 512 tiles of block 0
    g_prior = float(MODE_SPECS[mode_id]["default_g"])
    cand_g = [g_prior * f for f in (0.85, 0.93, 1.00, 1.07, 1.15)]
    n_probe = min(R // 16, 32)
    probe_w = (W_rot[: n_probe * 16, :16] / row_std[: n_probe * 16, None]).reshape(
        n_probe, 256
    )
    best_g = g_prior
    best_mse = float("inf")
    q_buf = torch.empty((n_probe, 256), dtype=torch.int8, device=W_hf.device)
    stream = torch.cuda.current_stream().cuda_stream
    for g in cand_g:
        tgt = (probe_w * (sigma_c / g)).contiguous()
        rc = lib.hi2v6_viterbi_encode(
            mode_id, tgt.data_ptr(), q_buf.data_ptr(), None, n_probe, stream
        )
        assert rc == 0
        recon = q_buf.to(torch.float32) * (g / sigma_c)
        mse = float(((probe_w - recon) ** 2).mean().item())
        if mse < best_mse:
            best_mse = mse
            best_g = g

    row_scale = row_std * (best_g / sigma_c)
    W_work = W_rot.clone()
    Q_i8 = torch.empty((R, K), dtype=torch.int8, device=W_hf.device)
    n_row_tiles = R // 16
    tile_q = torch.empty((n_row_tiles, 256), dtype=torch.int8, device=W_hf.device)

    for g0 in range(0, K, 16):
        g1 = g0 + 16
        # Shape [n_row_tiles, 16, 16] normalized by row_scale
        w_slab = W_work[:, g0:g1]
        tgt = (w_slab / row_scale[:, None]).reshape(n_row_tiles, 256).contiguous()
        rc = lib.hi2v6_viterbi_encode(
            mode_id, tgt.data_ptr(), tile_q.data_ptr(), None, n_row_tiles, stream
        )
        assert rc == 0
        q_slab = tile_q.reshape(R, 16)
        Q_i8[:, g0:g1] = q_slab
        if g1 < K:
            w_hat = q_slab.to(torch.float32) * row_scale[:, None]
            e_g = (w_slab - w_hat).to(torch.float64)
            U_gg = U_hinv[g0:g1, g0:g1]
            # Exact 16-col Schur update: W[:, g1:] -= E_g @ inv(U_gg) @ U_{g, g1:}
            p_g = torch.linalg.solve_triangular(U_gg, U_hinv[g0:g1, g1:], upper=True)
            W_work[:, g1:] -= (e_g @ p_g).to(torch.float32)

    # Closed-form post_ldlq_sv (row_scale refinement against full H_rot, clamped [0.5, 2.0])
    if use_post_sv:
        A = Q_i8.to(torch.float32) * row_scale[:, None]
        H_f32 = H_rot.to(torch.float32)
        AH = A @ H_f32
        num = (AH * W_orig_rot).sum(dim=1)
        den = (AH * A).sum(dim=1).clamp(min=1e-12)
        alpha = torch.clamp(num / den, 0.5, 2.0)
        row_scale = row_scale * alpha

    return Q_i8, row_scale


# ---------------------------------------------------------------------------
# Calibration & evaluation helpers
# ---------------------------------------------------------------------------


def load_datasets(tok) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Load disjoint calibration (128x1024), held-out KL (24x512), and WikiText-2 chunks."""
    rows_cal = []
    rows_eval = []
    with open(CALIB_JSONL) as f:
        for i, line in enumerate(f):
            if i < 200 or (1400 <= i < 1460):
                obj = json.loads(line)
                txt = "\n".join(m["content"] for m in obj["messages"])
                if i < 200:
                    rows_cal.append(txt)
                else:
                    rows_eval.append(txt)

    def pack_seqs(texts: list[str], n_seqs: int, seq_len: int) -> torch.Tensor:
        buf: list[int] = []
        for t in texts:
            buf.extend(tok.encode(t, add_special_tokens=False))
            buf.append(tok.eos_token_id or 0)
            if len(buf) >= n_seqs * seq_len:
                break
        arr = torch.tensor(buf[: n_seqs * seq_len], dtype=torch.long)
        return arr.view(n_seqs, seq_len)

    cal_ids = pack_seqs(rows_cal, 128, 1024)
    eval_ids = pack_seqs(rows_eval, 24, 512)

    wiki_txt = Path(WIKI_RAW).read_text()
    wiki_tokens = tok.encode(wiki_txt, add_special_tokens=False)
    n_wiki = len(wiki_tokens) // 2048
    wiki_ids = torch.tensor(wiki_tokens[: n_wiki * 2048], dtype=torch.long).view(
        n_wiki, 2048
    )
    print(
        f"Loaded datasets: cal={tuple(cal_ids.shape)} eval={tuple(eval_ids.shape)} wiki={tuple(wiki_ids.shape)}"
    )
    return cal_ids, eval_ids, wiki_ids


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    wiki_ids: torch.Tensor,
    eval_ids: torch.Tensor,
    bf16_eval_logits_cpu: torch.Tensor | None = None,
) -> dict[str, float]:
    """Evaluate WikiText-2 PPL and held-out KL + Top-1 against saved BF16 logits."""
    model.eval()
    total_nll = 0.0
    total_toks = 0
    for i in range(0, wiki_ids.shape[0], 4):
        inp = wiki_ids[i : i + 4].cuda()
        logits = model(inp, use_cache=False).logits
        shift_logits = logits[:, :-1, :]
        shift_labels = inp[:, 1:]
        seq_len = shift_logits.shape[1]
        for j in range(0, seq_len, 1024):
            sl = shift_logits[:, j : j + 1024, :].float()
            lb = shift_labels[:, j : j + 1024]
            loss = F.cross_entropy(
                sl.reshape(-1, sl.shape[-1]),
                lb.reshape(-1),
                reduction="sum",
            )
            total_nll += float(loss.item())
            total_toks += int(lb.numel())
        del inp, logits, shift_logits, shift_labels
    ppl = math.exp(total_nll / total_toks)

    kl_sum = 0.0
    top1_hits = 0
    eval_toks = 0
    if bf16_eval_logits_cpu is not None:
        for i in range(0, eval_ids.shape[0], 4):
            inp = eval_ids[i : i + 4].cuda()
            q_full = model(inp, use_cache=False).logits[:, :-1, :]
            seq_len = q_full.shape[1]
            for j in range(0, seq_len, 256):
                end = min(j + 256, seq_len)
                q_logits = q_full[:, j:end, :].float()
                t_logits = bf16_eval_logits_cpu[i : i + 4, j:end, :].cuda().float()
                t_logp = F.log_softmax(t_logits, dim=-1)
                q_logp = F.log_softmax(q_logits, dim=-1)
                t_p = t_logp.exp()
                kl = (t_p * (t_logp - q_logp)).sum(dim=-1)
                kl_sum += float(kl.sum().item())
                top1_hits += int(
                    (q_logits.argmax(dim=-1) == t_logits.argmax(dim=-1)).sum().item()
                )
                eval_toks += int(kl.numel())
                del q_logits, t_logits, t_logp, q_logp, t_p, kl
            del inp, q_full

    return {
        "wikitext2_ppl": round(ppl, 4),
        "heldout_kl": round(kl_sum / eval_toks, 6) if eval_toks else 0.0,
        "heldout_top1_pct": round(100.0 * top1_hits / eval_toks, 2)
        if eval_toks
        else 100.0,
    }


def _layer_forward_lfm3(
    layer: nn.Module,
    hs: torch.Tensor,
    position_ids: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor],
    causal_mask: torch.Tensor | None,
) -> torch.Tensor:
    return layer(
        hs,
        attention_mask=causal_mask,
        position_ids=position_ids,
        position_embeddings=position_embeddings,
        use_cache=False,
    )


def get_arm_plan(
    arm_name: str, layer_idx: int, proj_name: str
) -> tuple[str, float | int]:
    """Return ('v5', bpw) or ('v6', mode_id) for a given arm, layer, and projection."""
    if arm_name.startswith("v5_"):
        return ("v5", float(arm_name.split("_")[1].replace("bpw", "")))
    if arm_name.startswith("v6_2.0bpw"):
        return ("v6", 1)
    if arm_name == "v6_2.5bpw":
        return ("v6", 2)
    if arm_name == "v6_2.5bpw_fast":
        return ("v6", 6)
    if arm_name == "v6_3.0bpw":
        return ("v6", 3)
    if arm_name == "v6_3.5bpw":
        return ("v6", 4)
    if arm_name.startswith("v6_mixed_2.5bpw"):
        # Sensitivity-guided mixed-width targeting ~2.52 bpw across 1.466B linear weights:
        # - Edge layers 0, 1, 22, 23: 3.5 on out/o/v/w2, 3.0 on w1/w3/q/k/in_proj
        # - Body attention (2..21): 3.0 on o_proj/v_proj, 2.5 on q/k/w2, 2.0 on w1/w3
        # - Body conv (3..21): 3.0 on out_proj, 2.5 on in_proj/w2, 2.0 on w1/w3
        is_edge = layer_idx in (0, 1, 22, 23)
        if is_edge:
            if proj_name in ("o_proj", "out_proj", "v_proj", "w2"):
                return ("v6", 4)  # 3.5 bpw
            return ("v6", 3)  # 3.0 bpw
        if proj_name in ("o_proj", "v_proj", "out_proj"):
            return ("v6", 3)  # 3.0 bpw
        if proj_name in ("w1", "w3"):
            return ("v6", 1)  # 2.0 bpw
        return ("v6", 6)  # 2.5 bpw fast f=1 split-trellis (q_proj, k_proj, in_proj, w2)
    raise ValueError(f"Unknown arm {arm_name}")


def build_position_ctx(
    model: nn.Module, seq_len: int, bs: int
) -> tuple[
    torch.Tensor,
    dict[str, tuple[torch.Tensor, torch.Tensor]],
    dict[str, torch.Tensor | None],
]:
    """Precompute position_ids, rotary embeddings, and causal masks for Lfm3 layers."""
    pos_ids = torch.arange(seq_len, device="cuda").unsqueeze(0).expand(bs, -1)
    dummy = torch.empty(
        (bs, seq_len, model.config.hidden_size), dtype=torch.bfloat16, device="cuda"
    )
    pos_embs = {}
    for lt in ("full_attention", "sliding_attention"):
        pos_embs[lt] = model.model.rotary_emb(dummy, pos_ids, lt)
    pos_embs["conv"] = pos_embs["full_attention"]

    # Standard causal and sliding-256 causal masks (additive -inf mask)
    i_idx = torch.arange(seq_len, device="cuda")[:, None]
    j_idx = torch.arange(seq_len, device="cuda")[None, :]
    full_bool = j_idx <= i_idx
    slide_bool = (j_idx <= i_idx) & ((i_idx - j_idx) < model.config.sliding_window)
    neg_inf = torch.finfo(torch.bfloat16).min
    full_mask = torch.where(full_bool, 0.0, neg_inf).to(torch.bfloat16)[
        None, None, :, :
    ]
    slide_mask = torch.where(slide_bool, 0.0, neg_inf).to(torch.bfloat16)[
        None, None, :, :
    ]
    masks = {"full_attention": full_mask, "sliding_attention": slide_mask, "conv": None}
    return pos_ids, pos_embs, masks


def quantize_and_eval_arm(
    arm_name: str,
    model_path: str,
    lib: ctypes.CDLL,
    mode_stds: dict[int, float],
    cal_ids: torch.Tensor,
    eval_ids: torch.Tensor,
    wiki_ids: torch.Tensor,
    bf16_eval_logits_cpu: torch.Tensor,
    h128: torch.Tensor,
    d_in_cache: dict[int, torch.Tensor],
    d_out_cache: dict[int, torch.Tensor],
    do_qheal: bool = False,
) -> dict[str, object]:
    """Clone fresh BF16 LFM3-1.7B, run closed-loop quantization, optional qheal, and eval."""
    t_arm0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(
        model_path, dtype=torch.bfloat16, trust_remote_code=True
    ).cuda()
    model.eval()

    bs_cal = 8
    n_cal_batches = cal_ids.shape[0] // bs_cal
    pos_ids, pos_embs, masks = build_position_ctx(model, cal_ids.shape[1], bs_cal)

    # Capture embedding outputs for all 128 cal sequences on CPU (128*1024*2048*2B = 512 MB)
    cal_hs_quant = torch.empty(
        (cal_ids.shape[0], cal_ids.shape[1], model.config.hidden_size),
        dtype=torch.bfloat16,
        device="cpu",
    )
    with torch.no_grad():
        for b_i in range(n_cal_batches):
            sl = slice(b_i * bs_cal, (b_i + 1) * bs_cal)
            cal_hs_quant[sl] = model.model.embed_tokens(cal_ids[sl].cuda()).cpu()

    use_rot_out_128 = not arm_name.endswith("_rot1")
    use_post_sv = "_nosv" not in arm_name
    quant_bits_total = 0
    quant_weights_total = 0
    t_quant_only = 0.0
    t_qheal_only = 0.0

    # Store quantized wrapper handles for A8 toggle check
    q_modules: list[QuantizedLinearV6] = []

    for li, layer in enumerate(model.model.layers):
        ltype = model.config.layer_types[li]
        pos_emb = pos_embs[ltype]
        mask = masks[ltype]

        # Collect input Hessians on GPU via forward hooks on quantized-prefix inputs
        lin_targets: list[tuple[str, nn.Linear, nn.Module, str]] = []
        if ltype == "conv":
            lin_targets.extend(
                [
                    ("in_proj", layer.conv.in_proj, layer.conv, "in_proj"),
                    ("out_proj", layer.conv.out_proj, layer.conv, "out_proj"),
                ]
            )
        else:
            lin_targets.extend(
                [
                    ("q_proj", layer.self_attn.q_proj, layer.self_attn, "q_proj"),
                    ("k_proj", layer.self_attn.k_proj, layer.self_attn, "k_proj"),
                    ("v_proj", layer.self_attn.v_proj, layer.self_attn, "v_proj"),
                    ("o_proj", layer.self_attn.o_proj, layer.self_attn, "o_proj"),
                ]
            )
        lin_targets.extend(
            [
                ("w1", layer.feed_forward.w1, layer.feed_forward, "w1"),
                ("w3", layer.feed_forward.w3, layer.feed_forward, "w3"),
                ("w2", layer.feed_forward.w2, layer.feed_forward, "w2"),
            ]
        )

        # Group Hessians by shared input tensor: (in_proj) vs (q/k/v) vs (out/o) vs (w1/w3) vs (w2)
        h_acc: dict[str, torch.Tensor] = {}
        hooks = []

        def make_hook(key: str, acc: dict[str, torch.Tensor]):
            def _hk(_mod, inp, _out):
                x = inp[0].detach().reshape(-1, inp[0].shape[-1]).to(torch.float32)
                gram = (x.T @ x).to(torch.float64)
                if key not in acc:
                    acc[key] = gram
                else:
                    acc[key] += gram

            return _hk

        seen_groups: set[str] = set()
        group_map = {
            "in_proj": "attn_in",
            "q_proj": "attn_in",
            "k_proj": "attn_in",
            "v_proj": "attn_in",
            "out_proj": "out_in",
            "o_proj": "o_in",
            "w1": "mlp_in",
            "w3": "mlp_in",
            "w2": "w2_in",
        }
        for pname, mod, _, _ in lin_targets:
            gk = group_map[pname]
            if gk not in seen_groups:
                seen_groups.add(gk)
                hooks.append(mod.register_forward_hook(make_hook(gk, h_acc)))

        with torch.no_grad():
            for b_i in range(n_cal_batches):
                sl = slice(b_i * bs_cal, (b_i + 1) * bs_cal)
                _ = _layer_forward_lfm3(
                    layer, cal_hs_quant[sl].cuda(), pos_ids, pos_emb, mask
                )

        for hk in hooks:
            hk.remove()

        # Compute H_rot and U_hinv once per shared group
        group_solvers: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        for gk, H_raw in h_acc.items():
            K = H_raw.shape[0]
            d_in = d_in_cache[K]
            # Transform H into rotated input domain: H_rot = H128 @ D_in @ H_raw @ D_in @ H128
            H_f32 = H_raw.to(torch.float32)
            H_rot_blocks = rot_right_128(
                rot_right_128(H_f32, d_in, h128).T, d_in, h128
            ).T
            H_rot_64 = H_rot_blocks.to(torch.float64)
            U_hinv = prepare_hessian_inv(H_rot_64, damp_frac=0.01)
            group_solvers[gk] = (U_hinv, H_rot_64, d_in)

        # Quantize every linear in this layer
        tq0 = time.time()
        with torch.no_grad():
            # Check if we can batch (w1+w3) or (q+k+v) for v6 same mode
            done_names: set[str] = set()

            # Helper to replace a linear with QuantizedLinearV6
            def install_wrapper(
                parent: nn.Module,
                attr: str,
                q_i8: torch.Tensor,
                rscale: torch.Tensor,
                d_in_t: torch.Tensor,
                d_out_t: torch.Tensor | None,
                rot_out_v: int,
                bpw_v: float,
            ) -> None:
                nonlocal quant_bits_total, quant_weights_total
                w_num = q_i8.numel()
                quant_weights_total += w_num
                quant_bits_total += int(round(w_num * bpw_v))
                # Include row_scale fp32 cost cleanly as overhead
                quant_bits_total += q_i8.shape[0] * 32
                wrap = QuantizedLinearV6(q_i8, rscale, d_in_t, d_out_t, h128, rot_out_v)
                setattr(parent, attr, wrap)
                q_modules.append(wrap)

            # Batch (w1, w3) if same mode/plan
            p_w1 = get_arm_plan(arm_name, li, "w1")
            p_w3 = get_arm_plan(arm_name, li, "w3")
            if p_w1 == p_w3 and p_w1[0] == "v6":
                mid = int(p_w1[1])
                U_h, Hr, d_i = group_solvers["mlp_in"]
                W_cat = torch.cat(
                    [layer.feed_forward.w1.weight, layer.feed_forward.w3.weight], dim=0
                )
                q_cat, rs_cat = solve_v6_ldlq(
                    lib,
                    mid,
                    mode_stds[mid],
                    W_cat,
                    U_h,
                    Hr,
                    h128,
                    d_i,
                    None,
                    1,
                    use_post_sv,
                )
                R1 = layer.feed_forward.w1.weight.shape[0]
                bpw_v = float(MODE_SPECS[mid]["bpw"])
                install_wrapper(
                    layer.feed_forward,
                    "w1",
                    q_cat[:R1],
                    rs_cat[:R1],
                    d_i,
                    None,
                    1,
                    bpw_v,
                )
                install_wrapper(
                    layer.feed_forward,
                    "w3",
                    q_cat[R1:],
                    rs_cat[R1:],
                    d_i,
                    None,
                    1,
                    bpw_v,
                )
                done_names.update(("w1", "w3"))

            for pname, mod, parent, attr in lin_targets:
                if pname in done_names:
                    continue
                kind, param = get_arm_plan(arm_name, li, pname)
                U_h, Hr, d_i = group_solvers[group_map[pname]]
                R_out = mod.weight.shape[0]
                # rot_out = 128 on output/down projections when enabled
                rot_out_v = (
                    128
                    if (
                        kind == "v6"
                        and use_rot_out_128
                        and pname in ("w2", "o_proj", "out_proj")
                    )
                    else 1
                )
                d_o = d_out_cache[R_out] if rot_out_v == 128 else None
                if kind == "v5":
                    q_i8, rscale = solve_v5_gptq(
                        lib, mod.weight, U_h, float(param), h128, d_i
                    )
                    install_wrapper(
                        parent, attr, q_i8, rscale, d_i, None, 1, float(param)
                    )
                else:
                    mid = int(param)
                    q_i8, rscale = solve_v6_ldlq(
                        lib,
                        mid,
                        mode_stds[mid],
                        mod.weight,
                        U_h,
                        Hr,
                        h128,
                        d_i,
                        d_o,
                        rot_out_v,
                        use_post_sv,
                    )
                    bpw_v = 8.0 if mid == 8 else float(MODE_SPECS[mid]["bpw"])
                    install_wrapper(
                        parent, attr, q_i8, rscale, d_i, d_o, rot_out_v, bpw_v
                    )

        t_quant_only += time.time() - tq0

        # Propagate quantized layer outputs to layer i+1 (closed-loop)
        with torch.no_grad():
            for b_i in range(n_cal_batches):
                sl = slice(b_i * bs_cal, (b_i + 1) * bs_cal)
                cal_hs_quant[sl] = _layer_forward_lfm3(
                    layer, cal_hs_quant[sl].cuda(), pos_ids, pos_emb, mask
                ).cpu()

        del h_acc, group_solvers
        torch.cuda.empty_cache()

    eff_bpw = quant_bits_total / max(quant_weights_total, 1)
    # Approximate total serialized size including BF16 embeddings (262.1M * 2B) + tiny norms/conv1d/gate (~1M)
    est_total_gib = (quant_bits_total / 8.0 + 263_000_000 * 2.0) / (1024**3)

    del cal_hs_quant, pos_ids, pos_embs, masks
    gc.collect()
    torch.cuda.empty_cache()

    if do_qheal:
        th0 = time.time()
        q_checksum_before = sum(int(qm.q_i8.sum().item()) for qm in q_modules)
        for qm in q_modules:
            qm.a8_pertok = False
            qm._eval_w_bf16 = None
            qm._q_i8_bf16 = qm.q_i8.to(torch.bfloat16)

        for p in model.parameters():
            p.requires_grad_(False)
        params = []
        for p_name, p in model.named_parameters():
            if "scale_mult" in p_name or "norm" in p_name:
                p.requires_grad_(True)
                params.append(p)

        teacher = AutoModelForCausalLM.from_pretrained(
            model_path, dtype=torch.bfloat16, trust_remote_code=True
        ).cuda()
        teacher.eval()
        for p in teacher.parameters():
            p.requires_grad_(False)

        qheal_seqs = cal_ids.reshape(-1, 512)
        n_qheal_steps = 128
        opt = torch.optim.AdamW(params, lr=2e-3, eps=1e-12, weight_decay=0.0)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=n_qheal_steps, eta_min=1e-4
        )
        model.eval()
        for st in range(n_qheal_steps):
            inp = qheal_seqs[st * 2 : (st + 1) * 2].cuda()
            with torch.no_grad():
                t_logits = teacher(inp, use_cache=False).logits[:, :-1, :].float()
                t_logp = F.log_softmax(t_logits, dim=-1)
            s_logits = model(inp, use_cache=False).logits[:, :-1, :].float()
            s_logp = F.log_softmax(s_logits, dim=-1)
            loss = (
                F.kl_div(s_logp, t_logp, log_target=True, reduction="batchmean")
                / s_logits.shape[1]
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            if st in (0, 32, 64, 96, 127):
                print(f"[qheal] arm={arm_name} step={st:3d} kl={loss.item():.6f}")

        q_checksum_after = sum(int(qm.q_i8.sum().item()) for qm in q_modules)
        assert q_checksum_before == q_checksum_after, (
            "qheal modified frozen discrete q_i8!"
        )
        for p in params:
            p.requires_grad_(False)
        for qm in q_modules:
            qm.row_scale.data.mul_(qm.scale_mult.data)
            qm.scale_mult.data.fill_(1.0)
            qm._q_i8_bf16 = None
        del teacher, opt, sched, qheal_seqs
        gc.collect()
        torch.cuda.empty_cache()
        t_qheal_only = time.time() - th0

    for qm in q_modules:
        qm.prepare_eval_cache(a8=False)
    a16_metrics = evaluate_model(model, wiki_ids, eval_ids, bf16_eval_logits_cpu)
    for qm in q_modules:
        qm.clear_eval_cache()
    res: dict[str, object] = {
        "arm": arm_name,
        "eff_linear_bpw": round(eff_bpw, 4),
        "est_total_gib": round(est_total_gib, 3),
        "quant_s": round(t_quant_only, 2),
        "qheal_s": round(t_qheal_only, 2),
        "total_s": round(time.time() - t_arm0, 2),
        "a16": a16_metrics,
    }

    if arm_name in ("v6_2.0bpw_qheal", "v6_3.0bpw", "v6_mixed_2.5bpw_qheal"):
        for qm in q_modules:
            qm.prepare_eval_cache(a8=True)
        res["a8_pertok"] = evaluate_model(
            model, wiki_ids, eval_ids, bf16_eval_logits_cpu
        )
        for qm in q_modules:
            qm.clear_eval_cache()

    del model
    gc.collect()
    torch.cuda.empty_cache()
    print(f"[RESULT] {json.dumps(res)}")
    return res


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--arms",
        nargs="*",
        default=[
            "v5_2.0bpw",
            "v5_2.5bpw",
            "v5_3.0bpw",
            "v5_3.5bpw",
            "v5_4.0bpw",
            "v6_2.0bpw_rot1",
            "v6_2.0bpw_rot128",
            "v6_2.0bpw_rot128_nosv",
            "v6_2.0bpw_qheal",
            "v6_2.5bpw_fast",
            "v6_3.0bpw",
            "v6_3.5bpw",
            "v6_mixed_2.5bpw",
            "v6_mixed_2.5bpw_qheal",
            "v6_2.5bpw",
        ],
    )
    parser.add_argument("--prep-bf16", action="store_true")
    parser.add_argument(
        "--bf16-logits",
        type=str,
        default="/home/chenco_adm/w4a8_runs/hi2v6-lfm3/bf16_eval_logits.pt",
    )
    parser.add_argument("--out-json", type=str, default=str(OUT_JSON))
    args = parser.parse_args()

    out_path = Path(args.out_json)
    logits_path = Path(args.bf16_logits)
    tok = AutoTokenizer.from_pretrained(MODEL_DIR, use_fast=True)
    cal_ids, eval_ids, wiki_ids = load_datasets(tok)

    if out_path.exists():
        data = json.loads(out_path.read_text())
    else:
        data = {"model": "LiquidAI/LFM3-1.7B", "arms": []}

    if args.prep_bf16 or not logits_path.exists():
        t0 = time.time()
        bf16_model = AutoModelForCausalLM.from_pretrained(
            MODEL_DIR, dtype=torch.bfloat16, trust_remote_code=True
        ).cuda()
        bf16_model.eval()
        bf16_eval_logits = torch.empty(
            (eval_ids.shape[0], eval_ids.shape[1], bf16_model.config.vocab_size),
            dtype=torch.float16,
            device="cpu",
        )
        with torch.no_grad():
            for i in range(0, eval_ids.shape[0], 8):
                bf16_eval_logits[i : i + 8] = (
                    bf16_model(eval_ids[i : i + 8].cuda(), use_cache=False)
                    .logits.cpu()
                    .to(torch.float16)
                )
        torch.save(bf16_eval_logits, logits_path)
        bf16_metrics = evaluate_model(bf16_model, wiki_ids, eval_ids, None)
        bf16_metrics["eval_s"] = round(time.time() - t0, 2)
        bf16_metrics["eff_linear_bpw"] = 16.0
        bf16_metrics["est_total_gib"] = round(
            (1_465_900_000 + 263_000_000) * 2.0 / (1024**3), 3
        )
        Path("/home/chenco_adm/w4a8_runs/hi2v6-lfm3/bf16_baseline.json").write_text(
            json.dumps(bf16_metrics, indent=2) + "\n"
        )
        data["bf16"] = bf16_metrics
        out_path.write_text(json.dumps(data, indent=2) + "\n")
        print("BF16 baseline (bs=8):", bf16_metrics)
        del bf16_model
        gc.collect()
        torch.cuda.empty_cache()
        if args.prep_bf16:
            return
    else:
        bf16_eval_logits = torch.load(
            logits_path, map_location="cpu", weights_only=True
        )

    lib = load_hip_lib()
    mode_stds = estimate_mode_stds()
    dev = torch.device("cuda:0")
    h128 = build_h128(dev, torch.float32)
    d_in_cache = {
        d: rademacher_signs(SEED_COL, d, dev) for d in (512, 2048, 6144, 7680)
    }
    d_out_cache = {
        d: rademacher_signs(SEED_ROW, d, dev) for d in (512, 2048, 6144, 7680)
    }

    done_arms = {r["arm"] for r in data["arms"]}
    for arm in args.arms:
        if arm in done_arms:
            print(f"Skipping already completed arm: {arm}")
            continue
        do_qheal = arm.endswith("_qheal")
        res = quantize_and_eval_arm(
            arm_name=arm,
            model_path=MODEL_DIR,
            lib=lib,
            mode_stds=mode_stds,
            cal_ids=cal_ids,
            eval_ids=eval_ids,
            wiki_ids=wiki_ids,
            bf16_eval_logits_cpu=bf16_eval_logits,
            h128=h128,
            d_in_cache=d_in_cache,
            d_out_cache=d_out_cache,
            do_qheal=do_qheal,
        )
        data["arms"].append(res)
        out_path.write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    main()
