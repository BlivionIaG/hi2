#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""HI2 v6.2 tri-vs-p3sum decision-matrix arm runner on LFM3-1.7B.

One process runs one codec arm with the clean-b2 LFM3 closed-loop pipeline
(outer_svh=True, rot_in=128, rot_out=128 on w2/o_proj/out_proj, GPTAQ=True,
Block-LDLQ 16-col Schur, post-LDLQ SV, no sink_smooth/zigzag/magr/suh/perm,
no optional blk_scale) and the clean A8-in-the-loop RFS-Act mixed-domain KL QAD
configuration from eval_lfm3_partb2_clean.py (128 steps, scale_mult+norms @5e-4,
p3sum CB3 LUTs @1e-2, AdamW eps=1e-12, cosine eta_min=5e-5).

Only measurement/eval code: does not touch production codec selection or
checkpoints. The HIP library used here is tools/eval/hi2v6_viterbi_matrix_hip.hip
(codec ids match zig/src/loader/hi2_v6.zig CODES_V6; ids 133/134 are
measurement-only same-rate p3sum probes).
"""
from __future__ import annotations

import argparse
import ctypes
import gc
import json
import math
import os
import platform
import socket
import subprocess
import sys
import time
from pathlib import Path

EVAL_DIR = Path("/home/chenco_adm/w4a8_runs/hi2v6-lfm3")
if str(EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(EVAL_DIR))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

import eval_lfm3_partb_a8_qad as pb
import eval_lfm3_v5_vs_v6 as base

DEFAULT_LIB = Path("/home/chenco_adm/w4a8_runs/hi2v6-lfm3/tri_p3sum_matrix/lib/libhi2v6_matrix.so")
DEFAULT_OUT_DIR = Path("/home/chenco_adm/w4a8_runs/hi2v6-lfm3/tri_p3sum_matrix/results")

# codec_id (CODES_V6, plus measurement-only 133/134) -> spec
# valu values follow docs/format-spec-v6.md / docs/rdna2-v62-production.md.
MATRIX_CODECS: dict[int, dict[str, object]] = {
    1: {"name": "u24_tri_k2", "bpw": 2.0, "family": "tri", "valu": 7, "n_words": 16, "ks_c": 8, "f_bits": 0, "delta": 0, "cb_pct": 100, "fam": "tri", "default_g": 1.00},
    2: {"name": "u24_tri_k2p5", "bpw": 2.5, "family": "tri", "valu": 7, "n_words": 20, "ks_c": 10, "f_bits": 0, "delta": 0, "cb_pct": 100, "fam": "tri", "default_g": 1.10},
    3: {"name": "u24_tri_f1_k2p5", "bpw": 2.5, "family": "tri", "valu": 10, "n_words": 20, "ks_c": 6, "f_bits": 1, "delta": 4, "cb_pct": 100, "fam": "tri", "default_g": 1.10},
    4: {"name": "u24_tri_f1_k2p5_d6", "bpw": 2.5, "family": "tri", "valu": 10, "n_words": 20, "ks_c": 6, "f_bits": 1, "delta": 6, "cb_pct": 100, "fam": "tri", "default_g": 1.15},
    5: {"name": "u24_tri_f1_k2p75_d4", "bpw": 2.75, "family": "tri", "valu": 10, "n_words": 22, "ks_c": 7, "f_bits": 1, "delta": 4, "cb_pct": 100, "fam": "tri", "default_g": 1.15},
    6: {"name": "u24_tri_f1_k3_d3", "bpw": 3.0, "family": "tri", "valu": 10, "n_words": 24, "ks_c": 8, "f_bits": 1, "delta": 3, "cb_pct": 100, "fam": "tri", "default_g": 1.15},
    7: {"name": "u24_tri_f1_k3", "bpw": 3.0, "family": "tri", "valu": 10, "n_words": 24, "ks_c": 8, "f_bits": 1, "delta": 6, "cb_pct": 100, "fam": "tri", "default_g": 1.15},
    8: {"name": "u24_tri_k3", "bpw": 3.0, "family": "tri", "valu": 7, "n_words": 24, "ks_c": 12, "f_bits": 0, "delta": 0, "cb_pct": 100, "fam": "tri", "default_g": 1.15},
    9: {"name": "u24_tri_f2_k4_d2", "bpw": 4.0, "family": "tri", "valu": 10, "n_words": 32, "ks_c": 8, "f_bits": 2, "delta": 2, "cb_pct": 100, "fam": "tri", "default_g": 1.20},
    10: {"name": "u24_tri_f2_k4p25_d2", "bpw": 4.25, "family": "tri", "valu": 10, "n_words": 34, "ks_c": 9, "f_bits": 2, "delta": 2, "cb_pct": 100, "fam": "tri", "default_g": 1.20},
    11: {"name": "u24_ih4s_k3p5_d3", "bpw": 3.5, "family": "ih4s", "valu": 16, "n_words": 28, "ks_c": 6, "f_bits": 2, "delta": 3, "cb_pct": 100, "fam": "ih4s", "default_g": 1.10, "legacy_only": True},
    14: {"name": "u24_p3sum_k2", "bpw": 2.0, "family": "p3sum", "valu": 10, "n_words": 16, "ks_c": 8, "f_bits": 0, "delta": 0, "cb_pct": 100, "fam": "p3sum", "default_g": 1.05},
    15: {"name": "u24_p3sum_k2p75", "bpw": 2.75, "family": "p3sum", "valu": 10, "n_words": 22, "ks_c": 7, "f_bits": 1, "delta": 16, "cb_pct": 100, "fam": "p3sum", "default_g": 1.15},
    16: {"name": "u24_p3sum_k3", "bpw": 3.0, "family": "p3sum", "valu": 12, "n_words": 24, "ks_c": 8, "f_bits": 1, "delta": 20, "cb_pct": 100, "fam": "p3sum", "default_g": 1.15},
    17: {"name": "u24_p3sum_k3p25", "bpw": 3.25, "family": "p3sum", "valu": 12, "n_words": 26, "ks_c": 9, "f_bits": 1, "delta": 16, "cb_pct": 100, "fam": "p3sum", "default_g": 1.12},
    18: {"name": "u24_p3sum_k3p75", "bpw": 3.75, "family": "p3sum", "valu": 10, "n_words": 30, "ks_c": 7, "f_bits": 2, "delta": 10, "cb_pct": 100, "fam": "p3sum", "default_g": 1.16},
    23: {"name": "plain8", "bpw": 8.0, "family": "plain8", "valu": 0, "n_words": 64, "ks_c": 0, "f_bits": 0, "delta": 0, "cb_pct": 100, "fam": "plain8", "default_g": 1.0},
    24: {"name": "u24_p3sum_f3", "bpw": 5.0, "family": "p3sum", "valu": 12, "n_words": 40, "ks_c": 8, "f_bits": 3, "delta": 6, "cb_pct": 100, "fam": "p3sum", "default_g": 1.25},
    26: {"name": "u24_p3sum_f3_k5p25", "bpw": 5.25, "family": "p3sum", "valu": 12, "n_words": 42, "ks_c": 9, "f_bits": 3, "delta": 6, "cb_pct": 125, "fam": "p3sum", "default_g": 1.30},
    28: {"name": "u24_p3sum_f4", "bpw": 6.0, "family": "p3sum", "valu": 12, "n_words": 48, "ks_c": 8, "f_bits": 4, "delta": 3, "cb_pct": 100, "fam": "p3sum", "default_g": 1.40},
    33: {"name": "u24_tri_k2p25", "bpw": 2.25, "family": "tri", "valu": 7, "n_words": 18, "ks_c": 9, "f_bits": 0, "delta": 0, "cb_pct": 100, "fam": "tri", "default_g": 1.10},
    34: {"name": "u24_tri_f2_k4p5_d2", "bpw": 4.5, "family": "tri", "valu": 10, "n_words": 36, "ks_c": 10, "f_bits": 2, "delta": 2, "cb_pct": 100, "fam": "tri", "default_g": 1.20},
    35: {"name": "u24_tri_f2_k4p75_d2", "bpw": 4.75, "family": "tri", "valu": 10, "n_words": 38, "ks_c": 11, "f_bits": 2, "delta": 2, "cb_pct": 100, "fam": "tri", "default_g": 1.20},
    38: {"name": "u24_p3sum_k3p5", "bpw": 3.5, "family": "p3sum", "valu": 10, "n_words": 28, "ks_c": 10, "f_bits": 1, "delta": 12, "cb_pct": 100, "fam": "p3sum", "default_g": 1.18},
    133: {"name": "u24_p3sum_k2p25", "bpw": 2.25, "family": "p3sum", "valu": 10, "n_words": 18, "ks_c": 9, "f_bits": 0, "delta": 0, "cb_pct": 100, "fam": "p3sum", "default_g": 1.10, "measurement_only": True},
    134: {"name": "u24_p3sum_k2p5", "bpw": 2.5, "family": "p3sum", "valu": 10, "n_words": 20, "ks_c": 10, "f_bits": 0, "delta": 0, "cb_pct": 100, "fam": "p3sum", "default_g": 1.10, "measurement_only": True},
}

DEFAULT_CB3_A = (-38, -20, -10, -3, 3, 10, 20, 38)
DEFAULT_CB3_B = (-21, -11, -5, -1, 1, 5, 11, 21)


def scale_cb3(default_vals, cb_pct: int) -> list[int]:
    """Exact round-half-even scaling matching hi2_v6.zig scaleCb3Table."""
    if cb_pct == 100:
        return [int(v) for v in default_vals]
    out = []
    for v in default_vals:
        neg = v < 0
        prod = abs(int(v)) * int(cb_pct)
        q, rem = divmod(prod, 100)
        if rem > 50 or (rem == 50 and (q & 1)):
            q += 1
        out.append(-q if neg else q)
    return out


def estimate_sigma(spec: dict[str, object]) -> float:
    """Intrinsic codec q std over uniform random 24-bit states + uniform fine values.

    This mirrors eval_lfm3_partb_a8_qad.estimate_partb_mode_stds: sigma_c only
    normalizes the encoder target, and cancels in target/clipped reconstruction
    scaling except through the gain probe; best_g is calibrated on the same
    sigma definition (see tools/eval/sqnr_matrix_diag.py / calib_g.py).
    """
    rng = np.random.default_rng(7)
    n = 100_000
    states = rng.integers(0, 1 << 24, size=n, dtype=np.uint64)
    ks = int(spec["ks_c"])
    fb = int(spec["f_bits"])
    delta = float(spec["delta"])
    cb_pct = int(spec["cb_pct"])
    fam = str(spec["fam"])
    ca = np.array(scale_cb3(DEFAULT_CB3_A, cb_pct), dtype=np.float32)
    cb = np.array(scale_cb3(DEFAULT_CB3_B, cb_pct), dtype=np.float32)
    parts = []
    for p in range(4):
        a = ((states * base.U24_K0[p]) & 0xFFFFFFFF).astype(np.uint32)
        cols = []
        for lane in range(4):
            sh = 8 * lane
            if fam == "tri":
                hi = ((a >> 4) >> sh) & 0x0F
                lo = (a >> sh) & 0x0F
                c = hi.astype(np.float32) - lo.astype(np.float32)
            elif fam == "ih4s":
                b = ((states * base.U24_K1[p]) & 0xFFFFFFFF).astype(np.uint32)
                pos = (((a & 0x0F0F0F0F) + ((a >> 4) & 0x0F0F0F0F)) >> sh) & 0xFF
                neg = (((b & 0x0F0F0F0F) + ((b >> 4) & 0x0F0F0F0F)) >> sh) & 0xFF
                c = pos.astype(np.float32) - neg.astype(np.float32)
            elif fam == "p3sum":
                bk = ((a >> sh) & 0xFF).astype(np.int32)
                c = ca[(bk >> 5) & 7] + cb[(bk >> 1) & 7]
            else:
                raise ValueError(f"unsupported sigma family {fam}")
            if fb > 0:
                f = rng.integers(0, 1 << fb, size=n, dtype=np.int32)
                if fb <= 2:
                    c = c + delta * (2.0 * f - ((1 << fb) - 1))
                else:
                    c = c + delta * (f - (1 << (fb - 1)))
            cols.append(c)
        parts.append(np.stack(cols, axis=-1).astype(np.float32))
    arr = np.concatenate(parts, axis=0)
    return float(arr.std())


def load_matrix_lib(path: Path) -> ctypes.CDLL:
    lib = ctypes.CDLL(str(path))
    lib.hi2v6_viterbi_encode.argtypes = [
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    lib.hi2v6_viterbi_encode.restype = ctypes.c_int
    lib.hi2v6_decode_p3_idx6_cid.argtypes = [
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    lib.hi2v6_decode_p3_idx6_cid.restype = ctypes.c_int
    return lib


class LookupTable64MatrixFn(torch.autograd.Function):
    """Differentiable 64-entry p3sum LUT; frozen idx6/fine_mul, 256-stripe backward."""

    @staticmethod
    def forward(
        ctx,
        cb3_a_pos: torch.Tensor,
        cb3_b_pos: torch.Tensor,
        idx6_u8: torch.Tensor,
        fine_mul_i8: torch.Tensor | None,
        delta: float,
        a_lo: torch.Tensor,
        a_hi: torch.Tensor,
        b_lo: torch.Tensor,
        b_hi: torch.Tensor,
    ) -> torch.Tensor:
        a_pos_i = torch.round(cb3_a_pos.clamp(a_lo, a_hi))
        b_pos_i = torch.round(cb3_b_pos.clamp(b_lo, b_hi))
        a_full = torch.cat([-a_pos_i.flip(0), a_pos_i], dim=0)
        b_full = torch.cat([-b_pos_i.flip(0), b_pos_i], dim=0)
        tab64 = (a_full[:, None] + b_full[None, :]).reshape(64)
        w_c = tab64[idx6_u8.to(torch.int64)]
        if fine_mul_i8 is not None and delta > 0.0:
            w_c = w_c + fine_mul_i8.to(torch.float32) * delta
        ctx.save_for_backward(idx6_u8)
        return w_c.clamp(-127.0, 127.0).to(torch.bfloat16)

    @staticmethod
    def backward(ctx, grad_w: torch.Tensor):
        (idx6_u8,) = ctx.saved_tensors
        idx_flat = idx6_u8.reshape(-1).to(torch.int64)
        gw_flat = grad_w.reshape(-1).to(torch.float32)
        stripes = torch.arange(idx_flat.numel(), device=grad_w.device, dtype=torch.int64) & 255
        g_buf = torch.zeros(256 * 64, dtype=torch.float32, device=grad_w.device)
        g_buf.scatter_add_(0, (stripes << 6) | idx_flat, gw_flat)
        g64 = g_buf.reshape(256, 64).sum(dim=0)
        g_mat = g64.reshape(8, 8)
        g_a_full = g_mat.sum(dim=1)
        g_b_full = g_mat.sum(dim=0)
        g_a_pos = g_a_full[4:] - g_a_full[:4].flip(0)
        g_b_pos = g_b_full[4:] - g_b_full[:4].flip(0)
        return g_a_pos, g_b_pos, None, None, None, None, None, None, None


class QuantizedLinearMatrix(nn.Module):
    """Clean-b2 linear module generalized to arbitrary p3sum fine-bit codecs."""

    def __init__(
        self,
        q_i8: torch.Tensor,
        row_scale: torch.Tensor,
        d_in: torch.Tensor,
        d_out: torch.Tensor | None,
        h_in: torch.Tensor,
        h_out: torch.Tensor,
        rot_out: int,
        rfs_a: float = 0.06,
        idx6_u8: torch.Tensor | None = None,
        fine_mul_i8: torch.Tensor | None = None,
        p3_delta: float = 0.0,
        cb3_init_a_pos: tuple[int, ...] | None = None,
        cb3_init_b_pos: tuple[int, ...] | None = None,
    ) -> None:
        super().__init__()
        self.register_buffer("q_i8", q_i8.contiguous(), persistent=False)
        self.row_scale = nn.Parameter(row_scale.to(torch.float32).clone(), requires_grad=False)
        self.scale_mult = nn.Parameter(torch.ones_like(self.row_scale), requires_grad=False)
        self.register_buffer("d_in", d_in, persistent=False)
        self.d_out = d_out
        self.h_in = h_in
        self.h_out = h_out
        self.rot_out = rot_out
        self.rfs_a = rfs_a
        self.a8_pertok = True

        if idx6_u8 is not None:
            self.register_buffer("idx6_u8", idx6_u8.contiguous(), persistent=False)
            if fine_mul_i8 is not None:
                self.register_buffer("fine_mul_i8", fine_mul_i8.contiguous(), persistent=False)
            else:
                self.fine_mul_i8 = None
            self.p3_delta = float(p3_delta)
            ia = cb3_init_a_pos if cb3_init_a_pos is not None else tuple(DEFAULT_CB3_A[4:])
            ib = cb3_init_b_pos if cb3_init_b_pos is not None else tuple(DEFAULT_CB3_B[4:])
            init_a = torch.tensor(ia, dtype=torch.float32, device=q_i8.device)
            init_b = torch.tensor(ib, dtype=torch.float32, device=q_i8.device)
            self.cb3_a_pos = nn.Parameter(init_a.clone(), requires_grad=False)
            self.cb3_b_pos = nn.Parameter(init_b.clone(), requires_grad=False)
            self.register_buffer("a_lo", (init_a - 4.0).clamp(min=1.0), persistent=False)
            self.register_buffer("a_hi", (init_a + 4.0).clamp(max=127.0), persistent=False)
            self.register_buffer("b_lo", (init_b - 4.0).clamp(min=1.0), persistent=False)
            self.register_buffer("b_hi", (init_b + 4.0).clamp(max=127.0), persistent=False)
        else:
            self.idx6_u8 = None
            self.fine_mul_i8 = None
            self.p3_delta = 0.0
            self.cb3_a_pos = None
            self.cb3_b_pos = None
            self.a_lo = None
            self.a_hi = None
            self.b_lo = None
            self.b_hi = None

        self._eval_w_bf16: torch.Tensor | None = None
        self._q_i8_bf16: torch.Tensor | None = None

    @torch.no_grad()
    def rebuild_q_from_p3_tables(self) -> None:
        if self.idx6_u8 is None or self.cb3_a_pos is None or self.cb3_b_pos is None:
            return
        assert self.a_lo is not None and self.a_hi is not None
        assert self.b_lo is not None and self.b_hi is not None
        a_pos_i = torch.round(self.cb3_a_pos.clamp(self.a_lo, self.a_hi)).to(torch.int32)
        b_pos_i = torch.round(self.cb3_b_pos.clamp(self.b_lo, self.b_hi)).to(torch.int32)
        a_full = torch.cat([-a_pos_i.flip(0), a_pos_i], dim=0)
        b_full = torch.cat([-b_pos_i.flip(0), b_pos_i], dim=0)
        tab64 = (a_full[:, None] + b_full[None, :]).reshape(64)
        w = tab64[self.idx6_u8.to(torch.int64)]
        if self.fine_mul_i8 is not None and self.p3_delta > 0.0:
            w = w + self.fine_mul_i8.to(torch.int32) * int(self.p3_delta)
        self.q_i8.copy_(w.clamp(-127, 127).to(torch.int8))

    @torch.no_grad()
    def prepare_eval_cache(self, a8: bool) -> None:
        self.a8_pertok = a8
        if a8:
            self._eval_w_bf16 = None
            self._q_i8_bf16 = self.q_i8.to(torch.bfloat16)
        else:
            self._q_i8_bf16 = None
            eff_scale = (self.row_scale * self.scale_mult).detach()
            w_rot = self.q_i8.to(torch.float32)
            if self.rot_out == 128 and self.d_out is not None:
                w_rot = base.unrot_out_128(w_rot.T, self.d_out, self.h_out).T
            w_rot = w_rot * eff_scale[:, None]
            w_eff = pb.unrot_right_blk(w_rot, self.d_in, self.h_in, None)
            self._eval_w_bf16 = w_eff.to(torch.bfloat16)

    def clear_eval_cache(self) -> None:
        self._eval_w_bf16 = None
        self._q_i8_bf16 = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self._eval_w_bf16 is not None and not self.a8_pertok:
            return F.linear(x.to(torch.bfloat16), self._eval_w_bf16).to(x.dtype)

        orig_dtype = x.dtype
        x_rot = pb.rot_right_blk(x.to(torch.float32), self.d_in, self.h_in, None)

        if (
            self.idx6_u8 is not None
            and self.cb3_a_pos is not None
            and self.cb3_b_pos is not None
            and self._q_i8_bf16 is None
        ):
            assert self.a_lo is not None and self.a_hi is not None
            assert self.b_lo is not None and self.b_hi is not None
            w_bf16 = LookupTable64MatrixFn.apply(
                self.cb3_a_pos,
                self.cb3_b_pos,
                self.idx6_u8,
                self.fine_mul_i8,
                self.p3_delta,
                self.a_lo,
                self.a_hi,
                self.b_lo,
                self.b_hi,
            )
        else:
            w_bf16 = self._q_i8_bf16 if self._q_i8_bf16 is not None else self.q_i8.to(torch.bfloat16)

        if self.a8_pertok:
            if torch.is_grad_enabled():
                x_q = pb.RFSActPertokCleanFn.apply(x_rot, self.rfs_a) if hasattr(pb, "RFSActPertokCleanFn") else _RFSActCleanFn.apply(x_rot, self.rfs_a)
                y_rot = F.linear(x_q.to(torch.bfloat16), w_bf16).to(torch.float32)
            else:
                amax = x_rot.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
                dx = amax / 127.0
                x_q = torch.clamp(torch.round(x_rot / dx), -127.0, 127.0)
                y_rot = F.linear(x_q.to(torch.bfloat16), w_bf16).to(torch.float32) * dx
        else:
            y_rot = F.linear(x_rot.to(torch.bfloat16), w_bf16).to(torch.float32)

        eff_scale = self.row_scale * self.scale_mult
        if self.rot_out == 128 and self.d_out is not None:
            y_rot = base.unrot_out_128(y_rot, self.d_out, self.h_out)
        y_out = y_rot * eff_scale
        return y_out.to(orig_dtype)


class _RFSActCleanFn(torch.autograd.Function):
    """Fallback copy of eval_lfm3_partb2_clean.RFSActPertokCleanFn."""

    @staticmethod
    def forward(ctx, x_rot: torch.Tensor, rfs_a: float = 0.06) -> torch.Tensor:
        amax = x_rot.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
        dx = amax / 127.0
        z = x_rot / dx
        q = torch.round(z.clamp(-127.0, 127.0))
        in_range = (z.abs() <= 127.5).to(torch.float32)
        if rfs_a > 0.0:
            x_norm = z - torch.floor(z)
            c = math.sqrt(2.0) * math.pi * rfs_a
            cs = torch.cos(math.pi * (x_norm + q))
            g = (1.0 - c * cs) / (1.0 + c * cs)
            g = (g / g.mean(dim=-1, keepdim=True).clamp(min=1e-6)) * in_range
        else:
            g = in_range
        ctx.save_for_backward(g.to(torch.bfloat16))
        return q * dx

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (g_bf16,) = ctx.saved_tensors
        return grad_out * g_bf16.to(grad_out.dtype), None


def solve_v6_matrix_ldlq(
    lib: ctypes.CDLL,
    spec: dict[str, object],
    sigma_c: float,
    W_hf: torch.Tensor,
    H_q_rot_64: torch.Tensor,
    G_cq_rot_64: torch.Tensor | None,
    h_in: torch.Tensor,
    h_out: torch.Tensor,
    d_in: torch.Tensor,
    d_out: torch.Tensor | None,
    rot_out: int,
    keep_p3_idx: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Clean-b2 Block-LDLQ + HIP Viterbi solver generalized to matrix codecs."""
    codec_id = int(spec["codec_id"])
    is_p3 = spec["fam"] == "p3sum"
    f_bits = int(spec["f_bits"])
    delta = float(spec["delta"])
    n_words_tile = int(spec["n_words"])
    R, K = W_hf.shape
    device = W_hf.device
    W_scaled = W_hf.to(torch.float32)

    svh_init = W_scaled.std(dim=1).clamp(min=1e-6)
    W_in_rot = pb.rot_right_blk(W_scaled, d_in, h_in, None)

    W_normed = W_scaled / svh_init[:, None]
    W_rot_base = pb.rot_right_blk(W_normed, d_in, h_in, None)
    if rot_out == 128 and d_out is not None:
        W_rot_base = base.rot_left_128(W_rot_base, d_out, h_out)

    U_hinv = base.prepare_hessian_inv(H_q_rot_64, damp_frac=0.01)

    W_target = W_rot_base.clone()
    if G_cq_rot_64 is not None:
        U_asym = base.prepare_hessian_inv(H_q_rot_64, damp_frac=0.05)
        H_inv_reg = U_asym.T @ U_asym
        diff_gh = G_cq_rot_64 - H_q_rot_64
        corr = W_rot_base.to(torch.float64) @ (diff_gh @ H_inv_reg)
        corr_f32 = corr.to(torch.float32)
        c_norm = float(corr_f32.norm().item())
        w_norm = float(W_rot_base.norm().item())
        if c_norm > 0.25 * w_norm and c_norm > 0.0:
            corr_f32 = corr_f32 * (0.25 * w_norm / c_norm)
        W_target = W_rot_base + 0.5 * corr_f32

    row_std = torch.ones_like(svh_init)
    g_prior = float(spec["default_g"])
    cand_g = [g_prior * f for f in (0.85, 0.93, 1.00, 1.07, 1.15)]
    n_probe = min(R // 16, 32)
    probe_w = (W_target[: n_probe * 16, :16] / row_std[: n_probe * 16, None]).reshape(n_probe, 256)
    best_g = g_prior
    best_mse = float("inf")
    q_buf = torch.empty((n_probe, 256), dtype=torch.int8, device=device)
    stream = torch.cuda.current_stream().cuda_stream
    for g in cand_g:
        tgt = (probe_w * (sigma_c / g)).contiguous()
        rc = lib.hi2v6_viterbi_encode(codec_id, tgt.data_ptr(), q_buf.data_ptr(), None, n_probe, stream)
        assert rc == 0, f"encode probe failed codec={codec_id} rc={rc}"
        recon = q_buf.to(torch.float32) * (g / sigma_c)
        mse = float(((probe_w - recon) ** 2).mean().item())
        if mse < best_mse:
            best_mse = mse
            best_g = g

    inner_scale = row_std * (best_g / sigma_c)
    W_work = W_target.clone()
    Q_i8 = torch.empty((R, K), dtype=torch.int8, device=device)
    n_row_tiles = R // 16
    tile_q = torch.empty((n_row_tiles, 256), dtype=torch.int8, device=device)
    keep_p3 = bool(is_p3 and keep_p3_idx)
    idx6_full = torch.empty((R, K), dtype=torch.uint8, device=device) if keep_p3 else None
    fine_full = torch.empty((R, K), dtype=torch.int8, device=device) if (keep_p3 and f_bits > 0) else None
    tile_w = torch.empty((n_row_tiles, n_words_tile), dtype=torch.int32, device=device) if keep_p3 else None
    tile_i6 = torch.empty((n_row_tiles, 256), dtype=torch.uint8, device=device) if keep_p3 else None
    tile_fm = torch.empty((n_row_tiles, 256), dtype=torch.int8, device=device) if keep_p3 else None

    for g0 in range(0, K, 16):
        g1 = g0 + 16
        w_slab = W_work[:, g0:g1]
        tgt = (w_slab / inner_scale[:, None]).reshape(n_row_tiles, 256).contiguous()
        w_ptr = tile_w.data_ptr() if tile_w is not None else None
        rc = lib.hi2v6_viterbi_encode(codec_id, tgt.data_ptr(), tile_q.data_ptr(), w_ptr, n_row_tiles, stream)
        assert rc == 0, f"encode slab failed codec={codec_id} rc={rc}"
        q_slab = tile_q.reshape(R, 16)
        Q_i8[:, g0:g1] = q_slab
        if keep_p3 and tile_w is not None and tile_i6 is not None and tile_fm is not None and idx6_full is not None:
            fm_ptr = tile_fm.data_ptr()
            rc2 = lib.hi2v6_decode_p3_idx6_cid(
                codec_id, tile_w.data_ptr(), tile_i6.data_ptr(), fm_ptr, n_row_tiles, stream
            )
            assert rc2 == 0, f"decode p3 idx failed codec={codec_id} rc={rc2}"
            idx6_full[:, g0:g1] = tile_i6.reshape(R, 16)
            if fine_full is not None:
                fine_full[:, g0:g1] = tile_fm.reshape(R, 16)

        if g1 < K:
            w_hat = q_slab.to(torch.float32) * inner_scale[:, None]
            e_g = (w_slab - w_hat).to(torch.float64)
            U_gg = U_hinv[g0:g1, g0:g1]
            p_g = torch.linalg.solve_triangular(U_gg, U_hinv[g0:g1, g1:], upper=True)
            W_work[:, g1:] -= (e_g @ p_g).to(torch.float32)

    H_f32 = H_q_rot_64.to(torch.float32)
    q_float = Q_i8.to(torch.float32) * float(best_g / sigma_c)
    if rot_out == 128 and d_out is not None:
        A_unrot = base.unrot_out_128(q_float.T, d_out, h_out).T
    else:
        A_unrot = q_float
    AH = A_unrot @ H_f32
    B_tgt = W_in_rot / svh_init[:, None]
    num = (AH * B_tgt).sum(dim=1)
    den = (AH * A_unrot).sum(dim=1).clamp(min=1e-12)
    alpha = torch.clamp(num / den, 0.5, 2.0)
    eff_row_scale = svh_init * float(best_g / sigma_c) * alpha
    return Q_i8, eff_row_scale, idx6_full, fine_full


@torch.no_grad()
def solve_plain8_clean(
    W_hf: torch.Tensor,
    H_q_rot_64: torch.Tensor,
    G_cq_rot_64: torch.Tensor | None,
    h_in: torch.Tensor,
    h_out: torch.Tensor,
    d_in: torch.Tensor,
    d_out: torch.Tensor | None,
    rot_out: int,
    qmax: int = 127,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Clean-b2 plain8 solver (GPTAQ=True, MagR/sink/zigzag/suh off)."""
    R, K = W_hf.shape
    W_scaled = W_hf.to(torch.float32)
    svh_init = W_scaled.std(dim=1).clamp(min=1e-6)
    W_in_rot = pb.rot_right_blk(W_scaled, d_in, h_in, None)
    W_normed = W_scaled / svh_init[:, None]
    W_rot_base = pb.rot_right_blk(W_normed, d_in, h_in, None)
    if rot_out == 128 and d_out is not None:
        W_rot_base = base.rot_left_128(W_rot_base, d_out, h_out)

    U_h = base.prepare_hessian_inv(H_q_rot_64, damp_frac=0.01)
    W_target = W_rot_base.clone()
    if G_cq_rot_64 is not None:
        U_asym = base.prepare_hessian_inv(H_q_rot_64, damp_frac=0.05)
        H_inv_reg = U_asym.T @ U_asym
        diff_gh = G_cq_rot_64 - H_q_rot_64
        corr = W_rot_base.to(torch.float64) @ (diff_gh @ H_inv_reg)
        corr_f32 = corr.to(torch.float32)
        c_norm = float(corr_f32.norm().item())
        w_norm = float(W_rot_base.norm().item())
        if c_norm > 0.25 * w_norm and c_norm > 0.0:
            corr_f32 = corr_f32 * (0.25 * w_norm / c_norm)
        W_target = W_rot_base + 0.5 * corr_f32

    best_mse = float("inf")
    if rot_out == 128 and d_out is not None:
        amax_blk = W_target.reshape(R // 128, 128, K).abs().amax(dim=(1, 2)).clamp(min=1e-12)
        s_inner = (amax_blk / float(qmax)).repeat_interleave(128)
        for c in (0.75, 0.80, 0.85, 0.90, 0.93, 0.95, 0.97, 0.99, 1.00):
            s_cand = ((amax_blk * c) / float(qmax)).repeat_interleave(128)
            q = torch.clamp(torch.round(W_target / s_cand[:, None]), -float(qmax), float(qmax))
            mse = float(((W_target - q * s_cand[:, None]) ** 2).mean().item())
            if mse < best_mse:
                best_mse = mse
                s_inner = s_cand
    else:
        amax_row = W_target.abs().amax(dim=1).clamp(min=1e-12)
        s_inner = amax_row / float(qmax)
        for c in (0.75, 0.80, 0.85, 0.90, 0.93, 0.95, 0.97, 0.99, 1.00):
            s_cand = (amax_row * c) / float(qmax)
            q = torch.clamp(torch.round(W_target / s_cand[:, None]), -float(qmax), float(qmax))
            mse = float(((W_target - q * s_cand[:, None]) ** 2).mean().item())
            if mse < best_mse:
                best_mse = mse
                s_inner = s_cand

    W_work = W_target.clone()
    Q_i8 = torch.empty((R, K), dtype=torch.int8, device=W_target.device)
    for g0 in range(0, K, 16):
        g1 = g0 + 16
        w_slab = W_work[:, g0:g1]
        q_slab = torch.clamp(torch.round(w_slab / s_inner[:, None]), -float(qmax), float(qmax)).to(torch.int8)
        Q_i8[:, g0:g1] = q_slab
        if g1 < K:
            w_hat = q_slab.to(torch.float32) * s_inner[:, None]
            e_g = (w_slab - w_hat).to(torch.float64)
            U_gg = U_h[g0:g1, g0:g1]
            p_g = torch.linalg.solve_triangular(U_gg, U_h[g0:g1, g1:], upper=True)
            W_work[:, g1:] -= (e_g @ p_g).to(torch.float32)

    q_float = Q_i8.to(torch.float32) * s_inner[:, None]
    A_unrot = base.unrot_out_128(q_float.T, d_out, h_out).T if (rot_out == 128 and d_out is not None) else q_float
    H_f32 = H_q_rot_64.to(torch.float32)
    AH = A_unrot @ H_f32
    B_tgt = W_in_rot / svh_init[:, None]
    num = (AH * B_tgt).sum(dim=1)
    den = (AH * A_unrot).sum(dim=1).clamp(min=1e-12)
    alpha = torch.clamp(num / den, 0.5, 2.0)
    eff_row_scale = svh_init * s_inner * alpha
    return Q_i8, eff_row_scale


def find_spec(arm: str) -> tuple[int, dict[str, object]]:
    if arm.endswith("_legacy"):
        arm = arm[: -len("_legacy")]
    for cid, spec in MATRIX_CODECS.items():
        if str(spec["name"]) == arm:
            return cid, spec
    raise ValueError(f"Unknown matrix arm/codec: {arm}")


def run_arm(
    arm_name: str,
    eval_mode: str,
    lib: ctypes.CDLL,
    cal_ids: torch.Tensor,
    eval_ids: torch.Tensor,
    wiki_ids: torch.Tensor,
    qad_seqs: torch.Tensor | None,
    bf16_eval_logits_cpu: torch.Tensor,
    h128: torch.Tensor,
    d_in_cache: dict[int, torch.Tensor],
    d_out_cache: dict[int, torch.Tensor],
    ptq_only: bool = True,
) -> dict[str, object]:
    t0 = time.time()
    codec_id, spec = find_spec(arm_name)
    spec = dict(spec)
    spec["codec_id"] = codec_id
    is_plain = spec["fam"] == "plain8"
    is_p3 = spec["fam"] == "p3sum"
    f_bits = int(spec["f_bits"])
    delta = float(spec["delta"])
    cb_pct = int(spec["cb_pct"])
    sigma_c = None if is_plain else estimate_sigma(spec)
    print(
        f"[matrix] arm={arm_name} codec_id={codec_id} family={spec['family']} bpw={spec['bpw']} "
        f"words={spec['n_words']} valu={spec['valu']} sigma_c={sigma_c}",
        flush=True,
    )

    model = AutoModelForCausalLM.from_pretrained(
        base.MODEL_DIR, dtype=torch.bfloat16, trust_remote_code=True
    ).cuda()
    model.eval()

    bs_cal = 8
    n_cal_batches = cal_ids.shape[0] // bs_cal
    pos_ids, pos_embs, masks = base.build_position_ctx(model, cal_ids.shape[1], bs_cal)

    cal_hs_quant = torch.empty(
        (cal_ids.shape[0], cal_ids.shape[1], model.config.hidden_size),
        dtype=torch.bfloat16,
        device="cpu",
    )
    with torch.no_grad():
        for b_i in range(n_cal_batches):
            sl = slice(b_i * bs_cal, (b_i + 1) * bs_cal)
            cal_hs_quant[sl] = model.model.embed_tokens(cal_ids[sl].cuda()).cpu()
    cal_hs_clean = cal_hs_quant.clone()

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

    q_modules: list[QuantizedLinearMatrix] = []
    quant_bits_total = 0
    quant_weights_total = 0
    t_quant = 0.0

    for li, layer in enumerate(model.model.layers):
        ltype = model.config.layer_types[li]
        pos_emb = pos_embs[ltype]
        mask = masks[ltype]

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

        x_q_buf: dict[str, list[torch.Tensor]] = {}
        x_c_buf: dict[str, list[torch.Tensor]] = {}

        def make_cap_hook(gk: str, store: dict[str, list[torch.Tensor]]):
            def _hk(_mod, inputs, _output):
                store.setdefault(gk, []).append(inputs[0].detach().cpu())
            return _hk

        hooks = []
        seen_q: set[str] = set()
        for pname, mod, _, _ in lin_targets:
            gk = group_map[pname]
            if gk not in seen_q:
                seen_q.add(gk)
                hooks.append(mod.register_forward_hook(make_cap_hook(gk, x_q_buf)))
        with torch.no_grad():
            for b_i in range(n_cal_batches):
                sl = slice(b_i * bs_cal, (b_i + 1) * bs_cal)
                _ = base._layer_forward_lfm3(layer, cal_hs_quant[sl].cuda(), pos_ids, pos_emb, mask)
        for hk in hooks:
            hk.remove()

        bf16_out = torch.empty_like(cal_hs_quant)
        hooks_c = []
        seen_c: set[str] = set()
        for pname, mod, _, _ in lin_targets:
            gk = group_map[pname]
            if gk not in seen_c:
                seen_c.add(gk)
                hooks_c.append(mod.register_forward_hook(make_cap_hook(gk, x_c_buf)))
        with torch.no_grad():
            for b_i in range(n_cal_batches):
                sl = slice(b_i * bs_cal, (b_i + 1) * bs_cal)
                bf16_out[sl] = base._layer_forward_lfm3(
                    layer, cal_hs_clean[sl].cuda(), pos_ids, pos_emb, mask
                ).cpu()
        for hk in hooks_c:
            hk.remove()
        cal_hs_clean = bf16_out

        tq0 = time.time()
        group_hess_cache: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
        with torch.no_grad():
            for pname, mod, parent, attr in lin_targets:
                gk = group_map[pname]
                R_out, K_in = mod.weight.shape
                d_i = d_in_cache[K_in]
                d_o = d_out_cache[R_out]
                rot_out_v = 128 if pname in ("w2", "o_proj", "out_proj") else 1

                if gk not in group_hess_cache:
                    H_acc = torch.zeros((K_in, K_in), dtype=torch.float64, device=d_i.device)
                    G_acc = torch.zeros((K_in, K_in), dtype=torch.float64, device=d_i.device)
                    for bi in range(n_cal_batches):
                        xq = x_q_buf[gk][bi].cuda().float()
                        xq_rot = pb.rot_right_blk(xq, d_i, h128, None).reshape(-1, K_in)
                        ax = xq_rot.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
                        dx = ax / 127.0
                        xq_a8 = torch.clamp(torch.round(xq_rot / dx), -127.0, 127.0) * dx
                        xa_w = xq_a8.to(torch.float64)
                        H_acc += xa_w.T @ xa_w
                        xc = x_c_buf[gk][bi].cuda().float()
                        xc_rot = pb.rot_right_blk(xc, d_i, h128, None).reshape(-1, K_in)
                        G_acc += xc_rot.to(torch.float64).T @ xa_w
                    group_hess_cache[gk] = (H_acc, G_acc)
                H_acc, G_acc = group_hess_cache[gk]

                if is_plain:
                    q_i8, rscale = solve_plain8_clean(
                        W_hf=mod.weight,
                        H_q_rot_64=H_acc,
                        G_cq_rot_64=G_acc,
                        h_in=h128,
                        h_out=h128,
                        d_in=d_i,
                        d_out=d_o,
                        rot_out=rot_out_v,
                        qmax=127,
                    )
                    idx6_u8 = None
                    fine_mul = None
                else:
                    q_i8, rscale, idx6_u8, fine_mul = solve_v6_matrix_ldlq(
                        lib=lib,
                        spec=spec,
                        sigma_c=float(sigma_c),
                        W_hf=mod.weight,
                        H_q_rot_64=H_acc,
                        G_cq_rot_64=G_acc,
                        h_in=h128,
                        h_out=h128,
                        d_in=d_i,
                        d_out=d_o,
                        rot_out=rot_out_v,
                        keep_p3_idx=not ptq_only,
                    )
                bpw_v = float(spec["bpw"])
                w_num = q_i8.numel()
                quant_weights_total += w_num
                quant_bits_total += int(round(w_num * bpw_v)) + q_i8.shape[0] * 32
                cb3_pos_a = scale_cb3(DEFAULT_CB3_A[4:], cb_pct)[:4] if is_p3 else None
                cb3_pos_b = scale_cb3(DEFAULT_CB3_B[4:], cb_pct)[:4] if is_p3 else None
                wrap = QuantizedLinearMatrix(
                    q_i8=q_i8,
                    row_scale=rscale,
                    d_in=d_i,
                    d_out=d_o if rot_out_v == 128 else None,
                    h_in=h128,
                    h_out=h128,
                    rot_out=rot_out_v,
                    rfs_a=0.06,
                    idx6_u8=idx6_u8,
                    fine_mul_i8=fine_mul,
                    p3_delta=delta,
                    cb3_init_a_pos=tuple(int(x) for x in cb3_pos_a) if cb3_pos_a is not None else None,
                    cb3_init_b_pos=tuple(int(x) for x in cb3_pos_b) if cb3_pos_b is not None else None,
                )
                setattr(parent, attr, wrap)
                q_modules.append(wrap)
        t_quant += time.time() - tq0

        with torch.no_grad():
            for b_i in range(n_cal_batches):
                sl = slice(b_i * bs_cal, (b_i + 1) * bs_cal)
                cal_hs_quant[sl] = base._layer_forward_lfm3(
                    layer, cal_hs_quant[sl].cuda(), pos_ids, pos_emb, mask
                ).cpu()

        del group_hess_cache, x_q_buf, x_c_buf
        torch.cuda.empty_cache()

    eff_bpw = quant_bits_total / max(quant_weights_total, 1)
    est_total_gib = (quant_bits_total / 8.0 + 263_000_000 * 2.0) / (1024**3)
    del cal_hs_quant, cal_hs_clean, pos_ids, pos_embs, masks
    gc.collect()
    torch.cuda.empty_cache()

    if ptq_only:
        metrics: dict[str, object] = {}
        if eval_mode in ("a8", "both"):
            for qm in q_modules:
                qm.prepare_eval_cache(a8=True)
            metrics["ptq_a8_pertok"] = base.evaluate_model(model, wiki_ids, eval_ids, bf16_eval_logits_cpu)
            for qm in q_modules:
                qm.clear_eval_cache()
        if eval_mode in ("a16", "both"):
            for qm in q_modules:
                qm.prepare_eval_cache(a8=False)
            metrics["ptq_a16"] = base.evaluate_model(model, wiki_ids, eval_ids, bf16_eval_logits_cpu)
            for qm in q_modules:
                qm.clear_eval_cache()
        res: dict[str, object] = {
            "arm": arm_name,
            "codec_id": codec_id,
            "codec_name": spec["name"],
            "bpw": spec["bpw"],
            "family": spec["family"],
            "valu_4w": spec["valu"],
            "n_words": spec["n_words"],
            "stage": "legacy PTQ/A16 only (not primary)" if eval_mode == "a16" else "PTQ/A8",
            "eval_mode": eval_mode,
            "ptq_only": True,
            "eff_linear_bpw": round(eff_bpw, 4),
            "est_total_gib": round(est_total_gib, 3),
            "sigma_c": sigma_c,
            "default_g": spec["default_g"],
            "quant_s": round(t_quant, 2),
            "qad_s": 0.0,
            "total_s": round(time.time() - t0, 2),
            "qad_block_mean_kl": [],
            "metrics": metrics,
            "measurement_only": bool(spec.get("measurement_only", False)),
        }
        del model
        gc.collect()
        torch.cuda.empty_cache()
        print(f"[RESULT-MATRIX] {json.dumps(res)}", flush=True)
        return res

    # Clean A8-in-the-loop RFS-Act mixed-domain KL QAD.
    th0 = time.time()
    q_checksum_before = sum(
        int(qm.idx6_u8.sum().item()) if qm.idx6_u8 is not None else int(qm.q_i8.sum().item())
        for qm in q_modules
    )
    for qm in q_modules:
        qm.a8_pertok = True
        qm._eval_w_bf16 = None
        qm._q_i8_bf16 = None if qm.idx6_u8 is not None else qm.q_i8.to(torch.bfloat16)

    for p in model.parameters():
        p.requires_grad_(False)
    params_scale: list[torch.Tensor] = []
    params_lut: list[torch.Tensor] = []
    for p_name, p in model.named_parameters():
        if "scale_mult" in p_name or "norm" in p_name:
            p.requires_grad_(True)
            params_scale.append(p)
        elif "cb3_a_pos" in p_name or "cb3_b_pos" in p_name:
            p.requires_grad_(True)
            params_lut.append(p)

    teacher = AutoModelForCausalLM.from_pretrained(
        base.MODEL_DIR, dtype=torch.bfloat16, trust_remote_code=True
    ).cuda()
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    n_steps = 128
    param_groups = [{"params": params_scale, "lr": 5e-4}]
    if params_lut:
        param_groups.append({"params": params_lut, "lr": 1e-2})
    opt = torch.optim.AdamW(param_groups, eps=1e-12, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps, eta_min=5e-5)
    all_train_params = params_scale + params_lut

    model.eval()
    win_kl = 0.0
    qad_loss_log: list[float] = []
    for st in range(n_steps):
        inp = qad_seqs[st * 2 : (st + 1) * 2].cuda()
        with torch.no_grad():
            t_logits = teacher(inp, use_cache=False).logits[:, :-1, :].float()
            t_logp = F.log_softmax(t_logits, dim=-1)
        s_logits = model(inp, use_cache=False).logits[:, :-1, :].float()
        s_logp = F.log_softmax(s_logits, dim=-1)
        loss = F.kl_div(s_logp, t_logp, log_target=True, reduction="batchmean") / s_logits.shape[1]
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(all_train_params, 1.0)
        opt.step()
        with torch.no_grad():
            for qm in q_modules:
                qm.scale_mult.data.clamp_(0.5, 2.0)
                if qm.cb3_a_pos is not None and qm.a_lo is not None and qm.a_hi is not None:
                    qm.cb3_a_pos.data.clamp_(qm.a_lo, qm.a_hi)
                if qm.cb3_b_pos is not None and qm.b_lo is not None and qm.b_hi is not None:
                    qm.cb3_b_pos.data.clamp_(qm.b_lo, qm.b_hi)
        sched.step()
        win_kl += float(loss.item())
        if (st + 1) % 16 == 0:
            mean_kl = win_kl / 16.0
            qad_loss_log.append(mean_kl)
            print(f"[qad-clean] arm={arm_name} steps={st - 15:3d}..{st:3d} mean_kl={mean_kl:.6f}", flush=True)
            win_kl = 0.0

    q_checksum_after = sum(
        int(qm.idx6_u8.sum().item()) if qm.idx6_u8 is not None else int(qm.q_i8.sum().item())
        for qm in q_modules
    )
    assert q_checksum_before == q_checksum_after, "QAD modified frozen discrete trellis codes!"
    for p in all_train_params:
        p.requires_grad_(False)
    for qm in q_modules:
        qm.rebuild_q_from_p3_tables()
        qm.row_scale.data.mul_(qm.scale_mult.data)
        qm.scale_mult.data.fill_(1.0)
        qm._q_i8_bf16 = None
        qm.idx6_u8 = None
        qm.fine_mul_i8 = None
    del teacher, opt, sched
    gc.collect()
    torch.cuda.empty_cache()
    t_qad = time.time() - th0

    metrics: dict[str, object] = {}
    if eval_mode in ("a8", "both"):
        for qm in q_modules:
            qm.prepare_eval_cache(a8=True)
        metrics["a8_pertok"] = base.evaluate_model(model, wiki_ids, eval_ids, bf16_eval_logits_cpu)
        for qm in q_modules:
            qm.clear_eval_cache()
    if eval_mode in ("a16", "both"):
        for qm in q_modules:
            qm.prepare_eval_cache(a8=False)
        metrics["a16"] = base.evaluate_model(model, wiki_ids, eval_ids, bf16_eval_logits_cpu)
        for qm in q_modules:
            qm.clear_eval_cache()

    res: dict[str, object] = {
        "arm": arm_name,
        "codec_id": codec_id,
        "codec_name": spec["name"],
        "bpw": spec["bpw"],
        "family": spec["family"],
        "valu_4w": spec["valu"],
        "n_words": spec["n_words"],
        "stage": "legacy/QAD/A16" if eval_mode == "a16" else "QAD/A8",
        "eval_mode": eval_mode,
        "eff_linear_bpw": round(eff_bpw, 4),
        "est_total_gib": round(est_total_gib, 3),
        "sigma_c": sigma_c,
        "default_g": spec["default_g"],
        "quant_s": round(t_quant, 2),
        "qad_s": round(t_qad, 2),
        "total_s": round(time.time() - t0, 2),
        "qad_block_mean_kl": qad_loss_log,
        "metrics": metrics,
        "measurement_only": bool(spec.get("measurement_only", False)),
    }
    del model
    gc.collect()
    torch.cuda.empty_cache()
    print(f"[RESULT-MATRIX] {json.dumps(res)}", flush=True)
    return res


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", required=True)
    parser.add_argument("--eval-mode", choices=("a8", "a16", "both"), default="a8")
    parser.add_argument("--ptq-only", action="store_true", help="Required: PTQ stage only; no QAD")
    parser.add_argument("--lib", type=str, default=str(DEFAULT_LIB))
    parser.add_argument("--out", type=str, default="")
    parser.add_argument("--bf16-logits", type=str, default=str(EVAL_DIR / "bf16_eval_logits.pt"))
    args = parser.parse_args()
    if not args.ptq_only:
        parser.error("Matrix harness is PTQ-only; pass --ptq-only (QAD rows are discarded by user correction)")

    out_path = Path(args.out) if args.out else DEFAULT_OUT_DIR / f"{args.arm}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    tok = AutoTokenizer.from_pretrained(base.MODEL_DIR, use_fast=True)
    cal_ids, eval_ids, wiki_ids = base.load_datasets(tok)
    bf16_eval_logits = torch.load(args.bf16_logits, map_location="cpu", weights_only=True)
    qad_seqs = None

    lib = load_matrix_lib(Path(args.lib))
    dev = torch.device("cuda:0")
    h128 = pb.build_h_blk(128, dev, torch.float32)
    d_in_cache = {d: base.rademacher_signs(base.SEED_COL, d, dev) for d in (512, 2048, 6144, 7680)}
    d_out_cache = {d: base.rademacher_signs(base.SEED_ROW, d, dev) for d in (512, 2048, 6144, 7680)}

    res = run_arm(
        arm_name=args.arm,
        eval_mode=args.eval_mode,
        lib=lib,
        cal_ids=cal_ids,
        eval_ids=eval_ids,
        wiki_ids=wiki_ids,
        qad_seqs=qad_seqs,
        bf16_eval_logits_cpu=bf16_eval_logits,
        h128=h128,
        d_in_cache=d_in_cache,
        d_out_cache=d_out_cache,
        ptq_only=True,
    )
    # Per-arm provenance recorded alongside the measurements.
    env_keys = [
        "HIP_VISIBLE_DEVICES",
        "HIP_PATH",
        "ROCM_PATH",
        "LD_LIBRARY_PATH",
        "PATH",
        "PYTHONPATH",
    ]
    res["provenance"] = {
        "run_id": f"matrix-2026-12-16/{args.arm}",
        "host": socket.gethostname(),
        "gpu_physical_indices": os.environ.get("HIP_VISIBLE_DEVICES", ""),
        "python_executable": sys.executable,
        "python_version": sys.version,
        "torch_version": torch.__version__,
        "torch_hip_version": torch.version.hip,
        "transformers_version": __import__("transformers").__version__,
        "numpy_version": np.__version__,
        "argv": sys.argv,
        "command_line": " ".join([sys.executable] + sys.argv),
        "env": {k: os.environ.get(k) for k in env_keys if os.environ.get(k) is not None},
        "lib_path": args.lib,
        "lib_sha256": __import__("hashlib").sha256(Path(args.lib).read_bytes()).hexdigest(),
        "model_dir": base.MODEL_DIR,
        "calib_jsonl": base.CALIB_JSONL,
        "qad_calib_txt": pb.CALIB_QAD_TXT,
        "wiki_raw": base.WIKI_RAW,
        "calib_ids_shape": list(cal_ids.shape),
        "eval_ids_shape": list(eval_ids.shape),
        "wiki_ids_shape": list(wiki_ids.shape),
        "qad_seqs_shape": list(qad_seqs.shape) if qad_seqs is not None else None,
        "wall_s": round(time.time() - t_start, 2),
    }
    out_path.write_text(json.dumps(res, indent=2) + "\n")
    print(f"[matrix] wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
