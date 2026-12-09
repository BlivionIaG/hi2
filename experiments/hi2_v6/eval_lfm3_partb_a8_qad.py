#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Part B LFM3-1.7B ablation: keeping A8 pertok with HI2 v6.0 + u24_p3sum + RFS-Act QAD.

Tests incremental math, calibration, and codebook improvements strictly under
A8 pertok (v_dot4c_i32_i8 sdot4) execution parity:
- b0_2p0_base_a8:            HI2 v6 u24_tri_k2 baseline under A8 pertok (+ A16)
- b1_2p0_outer_svh:          + EXLR8-style outer svh outside FWHT-128 output
- b2_2p0_gptaq_a8:           + A8-aware asymmetric Block-LDLQ (G = X_clean^T X_a8)
- b3_2p0_sink_revsmooth:     + sink-clamped H + reverse SmoothQuant (W->A outer suh)
- b4_2p0_rot256_magr:        + rot_in=256 + zigzag permutation + MagR l_inf smoothing
- b5_2p0_p3sum:              b3 stack with u24_p3sum_k2 codebook (mode 9)
- b6_2p0_p3sum_qad_a8:       b5 + A8-in-the-loop RFS-Act mixed-domain QAD (incl CB3 LUT!) (+ A16)
- b7_2p0_tri_qad_a8:         b3 (u24_tri_k2) + A8 RFS-Act mixed-domain QAD (+ A16)
- b8_2p44_mixed_partb_qad_a8: Mixed ~2.44 bpw + b3 + A8 RFS-Act QAD (+ A16)
- b9_3p0_p3sum_partb_qad_a8: 3.0 bpw u24_p3sum_k3 (mode 10) + b3 + A8 RFS-Act QAD (+ A16)
"""

from __future__ import annotations

import argparse
import ctypes
import gc
import json
import math
import time
from pathlib import Path

import eval_lfm3_v5_vs_v6 as base
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

CALIB_QAD_TXT = "/home/chenco_adm/w4a8_runs/hadamard-int2/calib_qad.txt"
OUT_JSON = Path("/home/chenco_adm/w4a8_runs/hi2v6-lfm3/lfm3_partb_a8_qad_results.json")

DEFAULT_CB3_A = (-38, -20, -10, -3, 3, 10, 20, 38)
DEFAULT_CB3_B = (-21, -11, -5, -1, 1, 5, 11, 21)

# Modes 1..10 specs: std and default gain
PARTB_MODE_SPECS: dict[int, dict[str, object]] = {
    1: {
        "name": "u24_tri_k2",
        "bpw": 2.0,
        "default_g": 1.00,
        "delta": 0,
        "is_p3": False,
    },
    3: {
        "name": "u24_tri_f1_k3",
        "bpw": 3.0,
        "default_g": 1.15,
        "delta": 6,
        "is_p3": False,
    },
    4: {
        "name": "u24_ih4s_k3p5",
        "bpw": 3.5,
        "default_g": 1.10,
        "delta": 4,
        "is_p3": False,
    },
    7: {
        "name": "u24_tri_f1_k3_d3",
        "bpw": 3.0,
        "default_g": 1.15,
        "delta": 3,
        "is_p3": False,
    },
    8: {
        "name": "u24_tri_f1_k2p5_d6",
        "bpw": 2.5,
        "default_g": 1.15,
        "delta": 6,
        "is_p3": False,
    },
    9: {
        "name": "u24_p3sum_k2",
        "bpw": 2.0,
        "default_g": 1.05,
        "delta": 0,
        "is_p3": True,
    },
    10: {
        "name": "u24_p3sum_k3",
        "bpw": 3.0,
        "default_g": 1.15,
        "delta": 20,
        "is_p3": True,
    },
}


def load_hip_lib_partb() -> ctypes.CDLL:
    lib = base.load_hip_lib()
    lib.hi2v6_decode_p3_idx6.argtypes = [
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    lib.hi2v6_decode_p3_idx6.restype = ctypes.c_int
    return lib


def build_h_blk(
    size: int, device: torch.device, dtype: torch.dtype = torch.float32
) -> torch.Tensor:
    h = torch.tensor([[1.0]], dtype=torch.float64)
    steps = int(round(math.log2(size)))
    for _ in range(steps):
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    return (h / math.sqrt(float(size))).to(device=device, dtype=dtype)


def estimate_partb_mode_stds() -> dict[int, float]:
    base_stds = base.estimate_mode_stds()
    rng = np.random.default_rng(7)
    states = rng.integers(0, 1 << 24, size=100_000, dtype=np.uint64)
    cb_a = np.array(DEFAULT_CB3_A, dtype=np.float32)
    cb_b = np.array(DEFAULT_CB3_B, dtype=np.float32)

    out = dict(base_stds)
    # mode 7: tri f=1 d=3; mode 8: tri f=1 d=6
    for mid, delta in ((7, 3.0), (8, 6.0)):
        parts = []
        for p in range(4):
            a = (states * base.U24_K0[p]) & 0xFFFFFFFF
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
            f = rng.integers(0, 2, size=(100_000, 4)).astype(np.float32)
            parts.append(c + delta * (2.0 * f - 1.0))
        out[mid] = float(np.concatenate(parts, axis=0).std())

    # modes 9 & 10: u24_p3sum
    for mid, delta in ((9, 0.0), (10, 20.0)):
        parts = []
        for p in range(4):
            a = (states * base.U24_K0[p]) & 0xFFFFFFFF
            cols = []
            for k in range(4):
                bk = (a >> (8 * k)) & 0xFF
                cols.append(cb_a[(bk >> 5) & 7] + cb_b[(bk >> 1) & 7])
            c = np.stack(cols, axis=-1).astype(np.float32)
            if delta > 0.0:
                f = rng.integers(0, 2, size=(100_000, 4)).astype(np.float32)
                c = c + delta * (2.0 * f - 1.0)
            parts.append(c)
        out[mid] = float(np.concatenate(parts, axis=0).std())
    return out


def rot_right_blk(
    x: torch.Tensor,
    signs: torch.Tensor,
    h_blk: torch.Tensor,
    perm: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply optional permutation + signs + blockwise Hadamard along last dim."""
    xp = x[..., perm] if perm is not None else x
    *prefix, K = xp.shape
    blk = h_blk.shape[0]
    xs = (xp * signs).reshape(*prefix, K // blk, blk)
    return torch.matmul(xs, h_blk).reshape(*prefix, K)


def unrot_right_blk(
    x_rot: torch.Tensor,
    signs: torch.Tensor,
    h_blk: torch.Tensor,
    inv_perm: torch.Tensor | None = None,
) -> torch.Tensor:
    """Invert rot_right_blk on input-axis vectors/matrices."""
    *prefix, K = x_rot.shape
    blk = h_blk.shape[0]
    xr = (
        torch.matmul(x_rot.reshape(*prefix, K // blk, blk), h_blk).reshape(*prefix, K)
        * signs
    )
    return xr[..., inv_perm] if inv_perm is not None else xr


def zigzag_perm_from_norms(
    col_norms: torch.Tensor, rot_in: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """DuQuant-style zigzag permutation sorting channels across FWHT blocks."""
    K = col_norms.shape[0]
    n_blk = K // rot_in
    order = torch.argsort(col_norms, descending=True)
    buckets: list[list[int]] = [[] for _ in range(n_blk)]
    for i, idx in enumerate(order.tolist()):
        q, r = divmod(i, n_blk)
        b = r if (q % 2 == 0) else (n_blk - 1 - r)
        buckets[b].append(idx)
    perm = torch.tensor(
        [x for b in buckets for x in b], dtype=torch.long, device=col_norms.device
    )
    inv_perm = torch.argsort(perm)
    return perm, inv_perm


# ---------------------------------------------------------------------------
# Autograd helpers: RFS-Act (arXiv:2612.00568) & frozen-trellis SGPR table lookup
# ---------------------------------------------------------------------------


class RFSActPertokFn(torch.autograd.Function):
    """Per-token symmetric int8 quantization with mean-normalized RFS-Act backward."""

    @staticmethod
    def forward(
        ctx, x_rot: torch.Tensor, clip_ratio: torch.Tensor, rfs_a: float = 0.06
    ) -> torch.Tensor:
        amax = x_rot.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
        cr = clip_ratio.clamp(0.75, 1.0)
        dx = (amax * cr) / 127.0
        z = x_rot / dx
        z_clip = z.clamp(-127.0, 127.0)
        q = torch.round(z_clip)
        in_range = (z.abs() <= 127.5).to(torch.float32)

        if rfs_a > 0.0:
            x_norm = z - torch.floor(z)
            c = math.sqrt(2.0) * math.pi * rfs_a
            cs = torch.cos(math.pi * (x_norm + q))
            g = (1.0 - c * cs) / (1.0 + c * cs)
            g = (g / g.mean(dim=-1, keepdim=True).clamp(min=1e-6)) * in_range
        else:
            g = in_range

        ctx.save_for_backward(g.to(torch.bfloat16), z_clip.to(torch.bfloat16), amax)
        return q * dx

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        g_bf16, zc_bf16, amax = ctx.saved_tensors
        g = g_bf16.to(grad_out.dtype)
        # Straight-through / RFS gradient wrt x_rot
        grad_x = grad_out * g
        # Gradient wrt clip_ratio through residual clipping shift (approx via q/127)
        grad_cr = (
            grad_out * (zc_bf16.to(grad_out.dtype) * (amax / 127.0) * (1.0 - g))
        ).sum()
        return grad_x, grad_cr.view_as(amax.new_empty(1)).squeeze(), None


class LookupTable64U8Fn(torch.autograd.Function):
    """Differentiable SGPR 64-entry LUT on frozen uint8 indices without int64 activation cache."""

    @staticmethod
    def forward(
        ctx,
        cb3_a_pos: torch.Tensor,
        cb3_b_pos: torch.Tensor,
        idx6_u8: torch.Tensor,
        f1_s_i8: torch.Tensor | None,
        delta: float,
    ) -> torch.Tensor:
        # Enforce integer anti-symmetry with STE gradient flow on cb3_a_pos, cb3_b_pos
        a_pos_i = torch.round(cb3_a_pos.clamp(1.0, 42.0))
        b_pos_i = torch.round(cb3_b_pos.clamp(1.0, 25.0))
        a_full = torch.cat([-a_pos_i.flip(0), a_pos_i], dim=0)
        b_full = torch.cat([-b_pos_i.flip(0), b_pos_i], dim=0)
        tab64 = (a_full[:, None] + b_full[None, :]).reshape(64)

        w_c = tab64[idx6_u8.to(torch.int64)]
        if f1_s_i8 is not None and delta > 0.0:
            w_c = w_c + f1_s_i8.to(torch.float32) * delta
        ctx.save_for_backward(idx6_u8)
        return w_c.clamp(-127.0, 127.0).to(torch.bfloat16)

    @staticmethod
    def backward(ctx, grad_w: torch.Tensor):
        (idx6_u8,) = ctx.saved_tensors
        idx_flat = idx6_u8.reshape(-1).to(torch.int64)
        g64 = torch.zeros(64, dtype=torch.float32, device=grad_w.device)
        g64.scatter_add_(0, idx_flat, grad_w.reshape(-1).to(torch.float32))
        g_mat = g64.reshape(8, 8)
        g_a_full = g_mat.sum(dim=1)  # [8]
        g_b_full = g_mat.sum(dim=0)  # [8]
        g_a_pos = g_a_full[4:] - g_a_full[:4].flip(0)
        g_b_pos = g_b_full[4:] - g_b_full[:4].flip(0)
        return g_a_pos, g_b_pos, None, None, None


class QuantizedLinearPartB(nn.Module):
    """Quantized linear supporting outer suh/svh, rot_in=128/256, A8 RFS-Act, and p3sum LUT QAD."""

    def __init__(
        self,
        q_i8: torch.Tensor,
        row_scale: torch.Tensor,  # raw svh_eff [R]
        d_in: torch.Tensor,
        d_out: torch.Tensor | None,
        h_in: torch.Tensor,
        h_out: torch.Tensor,
        rot_out: int,
        suh: torch.Tensor | None = None,
        perm: torch.Tensor | None = None,
        inv_perm: torch.Tensor | None = None,
        outer_svh: bool = True,
        rfs_a: float = 0.06,
        idx6_u8: torch.Tensor | None = None,
        f1_s_i8: torch.Tensor | None = None,
        p3_delta: float = 0.0,
    ) -> None:
        super().__init__()
        self.register_buffer("q_i8", q_i8.contiguous(), persistent=False)
        self.row_scale = nn.Parameter(
            row_scale.to(torch.float32).clone(), requires_grad=False
        )
        self.scale_mult = nn.Parameter(
            torch.ones_like(self.row_scale), requires_grad=False
        )
        self.register_buffer("d_in", d_in, persistent=False)
        self.d_out = d_out
        self.h_in = h_in
        self.h_out = h_out
        self.rot_out = rot_out
        self.perm = perm
        self.inv_perm = inv_perm
        self.outer_svh = outer_svh
        self.rfs_a = rfs_a
        self.a8_pertok = True

        suh_init = (
            suh.to(torch.float32).clone() if suh is not None else torch.ones_like(d_in)
        )
        self.suh = nn.Parameter(suh_init, requires_grad=False)
        self.clip_ratio = nn.Parameter(
            torch.tensor(1.0, dtype=torch.float32), requires_grad=False
        )

        if idx6_u8 is not None:
            self.register_buffer("idx6_u8", idx6_u8.contiguous(), persistent=False)
            if f1_s_i8 is not None:
                self.register_buffer("f1_s_i8", f1_s_i8.contiguous(), persistent=False)
            else:
                self.f1_s_i8 = None
            self.p3_delta = float(p3_delta)
            self.cb3_a_pos = nn.Parameter(
                torch.tensor(
                    DEFAULT_CB3_A[4:], dtype=torch.float32, device=q_i8.device
                ),
                requires_grad=False,
            )
            self.cb3_b_pos = nn.Parameter(
                torch.tensor(
                    DEFAULT_CB3_B[4:], dtype=torch.float32, device=q_i8.device
                ),
                requires_grad=False,
            )
        else:
            self.idx6_u8 = None
            self.f1_s_i8 = None
            self.p3_delta = 0.0
            self.cb3_a_pos = None
            self.cb3_b_pos = None

        self._eval_w_bf16: torch.Tensor | None = None
        self._q_i8_bf16: torch.Tensor | None = None

    @torch.no_grad()
    def rebuild_q_from_p3_tables(self) -> None:
        if self.idx6_u8 is None or self.cb3_a_pos is None or self.cb3_b_pos is None:
            return
        a_pos_i = torch.round(self.cb3_a_pos.clamp(1.0, 42.0)).to(torch.int32)
        b_pos_i = torch.round(self.cb3_b_pos.clamp(1.0, 25.0)).to(torch.int32)
        a_full = torch.cat([-a_pos_i.flip(0), a_pos_i], dim=0)
        b_full = torch.cat([-b_pos_i.flip(0), b_pos_i], dim=0)
        tab64 = (a_full[:, None] + b_full[None, :]).reshape(64)
        w = tab64[self.idx6_u8.to(torch.int64)]
        if self.f1_s_i8 is not None and self.p3_delta > 0.0:
            w = w + self.f1_s_i8.to(torch.int32) * int(self.p3_delta)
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
            if not self.outer_svh:
                w_rot = w_rot * eff_scale[:, None]
            if self.rot_out == 128 and self.d_out is not None:
                w_rot = base.unrot_out_128(w_rot.T, self.d_out, self.h_out).T
            if self.outer_svh:
                w_rot = w_rot * eff_scale[:, None]
            w_eff = (
                unrot_right_blk(w_rot, self.d_in, self.h_in, self.inv_perm)
                * self.suh[None, :]
            )
            self._eval_w_bf16 = w_eff.to(torch.bfloat16)

    def clear_eval_cache(self) -> None:
        self._eval_w_bf16 = None
        self._q_i8_bf16 = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self._eval_w_bf16 is not None and not self.a8_pertok:
            return F.linear(x.to(torch.bfloat16), self._eval_w_bf16).to(x.dtype)

        orig_dtype = x.dtype
        xf = x.to(torch.float32) * self.suh
        x_rot = rot_right_blk(xf, self.d_in, self.h_in, self.perm)

        if (
            self.idx6_u8 is not None
            and self.cb3_a_pos is not None
            and self.cb3_b_pos is not None
            and self._q_i8_bf16 is None
        ):
            w_bf16 = LookupTable64U8Fn.apply(
                self.cb3_a_pos,
                self.cb3_b_pos,
                self.idx6_u8,
                self.f1_s_i8,
                self.p3_delta,
            )
        else:
            w_bf16 = (
                self._q_i8_bf16
                if self._q_i8_bf16 is not None
                else self.q_i8.to(torch.bfloat16)
            )

        if self.a8_pertok:
            if torch.is_grad_enabled():
                x_q = RFSActPertokFn.apply(x_rot, self.clip_ratio, self.rfs_a)
                y_rot = F.linear(x_q.to(torch.bfloat16), w_bf16).to(torch.float32)
            else:
                amax = x_rot.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
                dx = (amax * self.clip_ratio.clamp(0.75, 1.0)) / 127.0
                x_q = torch.clamp(torch.round(x_rot / dx), -127.0, 127.0)
                y_rot = F.linear(x_q.to(torch.bfloat16), w_bf16).to(torch.float32) * dx
        else:
            y_rot = F.linear(x_rot.to(torch.bfloat16), w_bf16).to(torch.float32)

        eff_scale = self.row_scale * self.scale_mult
        if self.outer_svh:
            if self.rot_out == 128 and self.d_out is not None:
                y_rot = base.unrot_out_128(y_rot, self.d_out, self.h_out)
            y_out = y_rot * eff_scale
        else:
            y_rot = y_rot * eff_scale
            y_out = (
                base.unrot_out_128(y_rot, self.d_out, self.h_out)
                if (self.rot_out == 128 and self.d_out is not None)
                else y_rot
            )
        return y_out.to(orig_dtype)


# ---------------------------------------------------------------------------
# Quantization solver with Part B levers
# ---------------------------------------------------------------------------


def apply_magr_l_inf(
    W_rot: torch.Tensor, H_rot_f32: torch.Tensor, steps: int = 25
) -> torch.Tensor:
    """MagR l_inf proximal weight magnitude smoothing in low-curvature Hessian directions."""
    R, K = W_rot.shape
    h_mean = H_rot_f32.diag().mean().clamp(min=1e-6)
    H_u = H_rot_f32 / h_mean
    # Largest eigenvalue bound via 6 power iterations
    v = torch.ones((K, 1), dtype=torch.float32, device=W_rot.device)
    v = v / v.norm()
    for _ in range(6):
        v = H_u @ v
        v = v / v.norm().clamp(min=1e-6)
    lam_max = float((v.T @ (H_u @ v)).item())
    eta = 0.5 / max(lam_max, 1.0)
    alpha = 0.002 * float(W_rot.abs().max().item())
    t_prox = eta * alpha

    W_cur = W_rot.clone()
    for _ in range(steps):
        grad = (W_cur - W_rot) @ H_u
        z = W_cur - eta * grad
        # Exact Moreau prox_{t ||.||_inf}(v) per row = clip(v, -tau, tau) where sum(|v|-tau)_+ = t?
        # Moreau decomposition: prox_{t ||.||_inf}(v) = v - t * proj_{||.||_1 <= 1}(v / t)
        u = z / max(t_prox, 1e-12)
        abs_u = u.abs()
        over = abs_u.sum(dim=1, keepdim=True) > 1.0
        if over.any():
            u_sorted, _ = torch.sort(abs_u, dim=1, descending=True)
            cssv = torch.cumsum(u_sorted, dim=1) - 1.0
            ind = torch.arange(1, K + 1, device=z.device, dtype=torch.float32)[None, :]
            cond = u_sorted - cssv / ind > 0
            rho = cond.sum(dim=1, keepdim=True).clamp(min=1)
            theta = torch.gather(cssv, 1, rho - 1) / rho.to(torch.float32)
            proj = torch.sign(u) * torch.clamp(abs_u - theta, min=0.0)
            u = torch.where(over, proj, u)
        W_cur = z - t_prox * u
    return W_cur


def solve_partb_v6_ldlq(
    lib: ctypes.CDLL,
    mode_id: int,
    sigma_c: float,
    W_hf: torch.Tensor,
    H_q_rot_64: torch.Tensor,
    G_cq_rot_64: torch.Tensor | None,
    h_in: torch.Tensor,
    h_out: torch.Tensor,
    d_in: torch.Tensor,
    d_out: torch.Tensor | None,
    rot_out: int,
    suh: torch.Tensor | None,
    perm: torch.Tensor | None,
    outer_svh: bool,
    use_gptaq: bool,
    use_magr: bool,
    keep_p3_idx: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Solve v6 Block-LDLQ + HIP Viterbi with optional outer_svh, GPTAQ, MagR, and p3 index extraction."""
    R, K = W_hf.shape
    device = W_hf.device
    W_scaled = W_hf.to(torch.float32)
    if suh is not None:
        W_scaled = W_scaled / suh[None, :]

    # Initial output row scales before optional outer rot_left_128
    svh_init = W_scaled.std(dim=1).clamp(min=1e-6)
    W_in_rot = rot_right_blk(W_scaled, d_in, h_in, perm)

    if outer_svh:
        # Equalize rows BEFORE H_out mixes channels (EXLR8 contract!)
        W_normed = W_scaled / svh_init[:, None]
        W_rot_base = rot_right_blk(W_normed, d_in, h_in, perm)
        if rot_out == 128 and d_out is not None:
            W_rot_base = base.rot_left_128(W_rot_base, d_out, h_out)
    else:
        W_rot_base = W_in_rot
        if rot_out == 128 and d_out is not None:
            W_rot_base = base.rot_left_128(W_rot_base, d_out, h_out)

    # Damped Cholesky inverse U of H_q_rot
    U_hinv = base.prepare_hessian_inv(H_q_rot_64, damp_frac=0.01)

    # Optional GPTAQ asymmetric target adjustment: W* = W + beta * W (G - H) H_reg^{-1}
    W_target = W_rot_base.clone()
    if use_gptaq and G_cq_rot_64 is not None:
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

    if use_magr:
        W_target = apply_magr_l_inf(W_target, H_q_rot_64.to(torch.float32), steps=25)

    # 5-point warm g_scale probe on up to 512 tiles of block 0
    row_std = (
        torch.ones_like(svh_init) if outer_svh else W_target.std(dim=1).clamp(min=1e-6)
    )
    g_prior = float(PARTB_MODE_SPECS[mode_id]["default_g"])
    cand_g = [g_prior * f for f in (0.85, 0.93, 1.00, 1.07, 1.15)]
    n_probe = min(R // 16, 32)
    probe_w = (W_target[: n_probe * 16, :16] / row_std[: n_probe * 16, None]).reshape(
        n_probe, 256
    )
    best_g = g_prior
    best_mse = float("inf")
    q_buf = torch.empty((n_probe, 256), dtype=torch.int8, device=device)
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

    inner_scale = row_std * (best_g / sigma_c)
    W_work = W_target.clone()
    Q_i8 = torch.empty((R, K), dtype=torch.int8, device=device)
    n_row_tiles = R // 16
    tile_q = torch.empty((n_row_tiles, 256), dtype=torch.int8, device=device)
    idx6_full = (
        torch.empty((R, K), dtype=torch.uint8, device=device) if keep_p3_idx else None
    )
    is_f1 = mode_id == 10
    f1_full = (
        torch.empty((R, K), dtype=torch.int8, device=device)
        if (keep_p3_idx and is_f1)
        else None
    )
    n_words_tile = (
        24
        if mode_id in (3, 7, 10)
        else (28 if mode_id == 4 else (20 if mode_id == 8 else 16))
    )
    tile_w = (
        torch.empty((n_row_tiles, n_words_tile), dtype=torch.int32, device=device)
        if keep_p3_idx
        else None
    )
    tile_i6 = (
        torch.empty((n_row_tiles, 256), dtype=torch.uint8, device=device)
        if keep_p3_idx
        else None
    )
    tile_f1 = (
        torch.empty((n_row_tiles, 256), dtype=torch.int8, device=device)
        if (keep_p3_idx and is_f1)
        else None
    )

    for g0 in range(0, K, 16):
        g1 = g0 + 16
        w_slab = W_work[:, g0:g1]
        tgt = (w_slab / inner_scale[:, None]).reshape(n_row_tiles, 256).contiguous()
        w_ptr = tile_w.data_ptr() if tile_w is not None else None
        rc = lib.hi2v6_viterbi_encode(
            mode_id, tgt.data_ptr(), tile_q.data_ptr(), w_ptr, n_row_tiles, stream
        )
        assert rc == 0
        q_slab = tile_q.reshape(R, 16)
        Q_i8[:, g0:g1] = q_slab
        if idx6_full is not None and tile_w is not None and tile_i6 is not None:
            f1_ptr = tile_f1.data_ptr() if tile_f1 is not None else None
            rc2 = lib.hi2v6_decode_p3_idx6(
                mode_id,
                tile_w.data_ptr(),
                tile_i6.data_ptr(),
                f1_ptr,
                n_row_tiles,
                stream,
            )
            assert rc2 == 0
            idx6_full[:, g0:g1] = tile_i6.reshape(R, 16)
            if f1_full is not None and tile_f1 is not None:
                f1_full[:, g0:g1] = tile_f1.reshape(R, 16)

        if g1 < K:
            w_hat = q_slab.to(torch.float32) * inner_scale[:, None]
            e_g = (w_slab - w_hat).to(torch.float64)
            U_gg = U_hinv[g0:g1, g0:g1]
            p_g = torch.linalg.solve_triangular(U_gg, U_hinv[g0:g1, g1:], upper=True)
            W_work[:, g1:] -= (e_g @ p_g).to(torch.float32)

    # Closed-form post_ldlq_sv on full Hessian H_q_rot_64
    H_f32 = H_q_rot_64.to(torch.float32)
    if outer_svh:
        # Unrotate Q_i8 output back into natural channel basis (per row svh * A[r])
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
    else:
        A = Q_i8.to(torch.float32) * inner_scale[:, None]
        AH = A @ H_f32
        num = (AH * W_rot_base).sum(dim=1)
        den = (AH * A).sum(dim=1).clamp(min=1e-12)
        alpha = torch.clamp(num / den, 0.5, 2.0)
        eff_row_scale = inner_scale * alpha

    return Q_i8, eff_row_scale, idx6_full, f1_full


# ---------------------------------------------------------------------------
# Dataset loading (adds disjoint mixed-domain QAD set)
# ---------------------------------------------------------------------------


def load_disjoint_qad_seqs(tok, n_seqs: int = 256, seq_len: int = 512) -> torch.Tensor:
    """Build 256x512 mixed-domain QAD tensor strictly disjoint from cal_ids/eval_ids/wiki_ids."""
    chat_texts: list[str] = []
    with open(base.CALIB_JSONL) as f:
        for i, line in enumerate(f):
            if 250 <= i < 1350:
                obj = json.loads(line)
                chat_texts.append("\n".join(m["content"] for m in obj["messages"]))
    code_prose_text = Path(CALIB_QAD_TXT).read_text(errors="ignore")
    code_chunks = [
        code_prose_text[i : i + 4096] for i in range(0, len(code_prose_text), 4096)
    ]

    def pack_half(texts: list[str], target_seqs: int) -> torch.Tensor:
        buf: list[int] = []
        eos = tok.eos_token_id or 0
        for txt in texts:
            buf.extend(tok.encode(txt, add_special_tokens=False))
            buf.append(eos)
            if len(buf) >= target_seqs * seq_len:
                break
        return torch.tensor(buf[: target_seqs * seq_len], dtype=torch.long).reshape(
            target_seqs, seq_len
        )

    half = n_seqs // 2
    a = pack_half(chat_texts, half)
    b = pack_half(code_chunks, n_seqs - half)
    # Interleave chat and code/docs batches evenly
    merged = torch.empty((n_seqs, seq_len), dtype=torch.long)
    merged[0::2] = a
    merged[1::2] = b[: a.shape[0]]
    return merged


# ---------------------------------------------------------------------------
# Arm configuration & execution
# ---------------------------------------------------------------------------


def get_partb_flags(arm_name: str) -> dict[str, object]:
    """Decode cumulative ablation flags and codec assignment."""
    if arm_name == "b0_2p0_base_a8":
        return {
            "outer_svh": False,
            "gptaq": False,
            "sink_smooth": False,
            "rot_in": 128,
            "zigzag": False,
            "magr": False,
            "p3": False,
            "qad": False,
            "plan": "2.0",
            "eval_a16": True,
        }
    if arm_name == "b1_2p0_outer_svh":
        return {
            "outer_svh": True,
            "gptaq": False,
            "sink_smooth": False,
            "rot_in": 128,
            "zigzag": False,
            "magr": False,
            "p3": False,
            "qad": False,
            "plan": "2.0",
            "eval_a16": False,
        }
    if arm_name == "b2_2p0_gptaq_a8":
        return {
            "outer_svh": True,
            "gptaq": True,
            "sink_smooth": False,
            "rot_in": 128,
            "zigzag": False,
            "magr": False,
            "p3": False,
            "qad": False,
            "plan": "2.0",
            "eval_a16": False,
        }
    if arm_name == "b3_2p0_sink_revsmooth":
        return {
            "outer_svh": True,
            "gptaq": True,
            "sink_smooth": True,
            "rot_in": 128,
            "zigzag": False,
            "magr": False,
            "p3": False,
            "qad": False,
            "plan": "2.0",
            "eval_a16": False,
        }
    if arm_name == "b4_2p0_rot256_magr":
        return {
            "outer_svh": True,
            "gptaq": True,
            "sink_smooth": True,
            "rot_in": 256,
            "zigzag": True,
            "magr": True,
            "p3": False,
            "qad": False,
            "plan": "2.0",
            "eval_a16": False,
        }
    if arm_name == "b5_2p0_p3sum":
        return {
            "outer_svh": True,
            "gptaq": True,
            "sink_smooth": True,
            "rot_in": 128,
            "zigzag": False,
            "magr": False,
            "p3": True,
            "qad": False,
            "plan": "2.0",
            "eval_a16": False,
        }
    if arm_name == "b6_2p0_p3sum_qad_a8":
        return {
            "outer_svh": True,
            "gptaq": True,
            "sink_smooth": True,
            "rot_in": 128,
            "zigzag": False,
            "magr": False,
            "p3": True,
            "qad": True,
            "plan": "2.0",
            "eval_a16": True,
        }
    if arm_name == "b7_2p0_tri_qad_a8":
        return {
            "outer_svh": True,
            "gptaq": True,
            "sink_smooth": True,
            "rot_in": 128,
            "zigzag": False,
            "magr": False,
            "p3": False,
            "qad": True,
            "plan": "2.0",
            "eval_a16": True,
        }
    if arm_name == "b8_2p44_mixed_partb_qad_a8":
        return {
            "outer_svh": True,
            "gptaq": True,
            "sink_smooth": True,
            "rot_in": 128,
            "zigzag": False,
            "magr": False,
            "p3": True,
            "qad": True,
            "plan": "mixed_2.5",
            "eval_a16": True,
        }
    if arm_name == "b9_3p0_p3sum_partb_qad_a8":
        return {
            "outer_svh": True,
            "gptaq": True,
            "sink_smooth": True,
            "rot_in": 128,
            "zigzag": False,
            "magr": False,
            "p3": True,
            "qad": True,
            "plan": "3.0",
            "eval_a16": True,
        }
    raise ValueError(f"Unknown Part B arm {arm_name}")


def select_mode_id(plan_tag: str, use_p3: bool, layer_idx: int, proj_name: str) -> int:
    if plan_tag == "2.0":
        return 9 if use_p3 else 1
    if plan_tag == "3.0":
        return 10 if use_p3 else 7
    # mixed_2.5 (~2.4429 bpw identical layer mix to Part A, upgraded codes)
    is_edge = layer_idx in (0, 1, 22, 23)
    if is_edge:
        if proj_name in ("o_proj", "out_proj", "v_proj", "w2"):
            return 4  # 3.5 bpw
        return 10 if use_p3 else 7  # 3.0 bpw
    if proj_name in ("o_proj", "v_proj", "out_proj"):
        return 10 if use_p3 else 7  # 3.0 bpw
    if proj_name in ("w1", "w3"):
        return 9 if use_p3 else 1  # 2.0 bpw
    return 8  # 2.5 bpw fast f=1 d=6


def run_partb_arm(
    arm_name: str,
    lib: ctypes.CDLL,
    mode_stds: dict[int, float],
    cal_ids: torch.Tensor,
    eval_ids: torch.Tensor,
    wiki_ids: torch.Tensor,
    qad_seqs: torch.Tensor,
    bf16_eval_logits_cpu: torch.Tensor,
    h128: torch.Tensor,
    h256: torch.Tensor,
    d_in_cache: dict[int, torch.Tensor],
    d_out_cache: dict[int, torch.Tensor],
) -> dict[str, object]:
    flags = get_partb_flags(arm_name)
    t0 = time.time()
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
    cal_hs_clean = cal_hs_quant.clone() if flags["gptaq"] else None

    rot_in = int(flags["rot_in"])
    h_in = h256 if rot_in == 256 else h128
    use_gptaq = bool(flags["gptaq"])
    use_sink_smooth = bool(flags["sink_smooth"])
    use_zigzag = bool(flags["zigzag"])
    outer_svh = bool(flags["outer_svh"])
    use_magr = bool(flags["magr"])
    use_p3 = bool(flags["p3"])
    do_qad = bool(flags["qad"])
    plan_tag = str(flags["plan"])

    q_modules: list[QuantizedLinearPartB] = []
    quant_bits_total = 0
    quant_weights_total = 0
    t_quant = 0.0
    t_qad = 0.0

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

        # Collect raw H_q = X_q^T X_q, raw cross G_raw = X_clean^T X_q, and token-energy-weighted diag
        # Keeping raw H/G allows exact per-module reverseSmooth (suh) + rot_in + A8 quantization on calibrated batch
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
        # Capture input activations per shared group [128*1024 = 131k tokens -> float16/bfloat16 host or running FP64 gram]
        # To capture exact A8 quantized Hessians after suh + perm + rot_in without double forward, accumulate:
        # 1) Pass 1: collect unrotated input stats (col_energy for revSmooth/zigzag) & clean teacher layer outputs
        x_rms_acc: dict[str, torch.Tensor] = {}
        tok_count_acc: dict[str, int] = {}
        x_q_buf: dict[str, list[torch.Tensor]] = {}
        x_c_buf: dict[str, list[torch.Tensor]] = {}

        def make_cap_hook(
            gk: str,
            store: dict[str, list[torch.Tensor]],
            rms_acc: dict[str, torch.Tensor] | None,
            tok_acc: dict[str, int] | None,
        ):
            def _hk(_mod, inputs, _output):
                x = inputs[0].detach()  # [B, S, K] bf16 on GPU
                store.setdefault(gk, []).append(x.cpu())
                if rms_acc is not None and tok_acc is not None:
                    xf = x.reshape(-1, x.shape[-1]).float()
                    e = xf.pow(2).sum(dim=0).to(torch.float64)
                    rms_acc[gk] = e if gk not in rms_acc else (rms_acc[gk] + e)
                    tok_acc[gk] = tok_acc.get(gk, 0) + xf.shape[0]

            return _hk

        hooks = []
        seen_q: set[str] = set()
        for pname, mod, _, _ in lin_targets:
            gk = group_map[pname]
            if gk not in seen_q:
                seen_q.add(gk)
                hooks.append(
                    mod.register_forward_hook(
                        make_cap_hook(gk, x_q_buf, x_rms_acc, tok_count_acc)
                    )
                )
        with torch.no_grad():
            for b_i in range(n_cal_batches):
                sl = slice(b_i * bs_cal, (b_i + 1) * bs_cal)
                _ = base._layer_forward_lfm3(
                    layer, cal_hs_quant[sl].cuda(), pos_ids, pos_emb, mask
                )
        for hk in hooks:
            hk.remove()

        if cal_hs_clean is not None:
            bf16_out = torch.empty_like(cal_hs_quant)
            hooks_c = []
            seen_c: set[str] = set()
            for pname, mod, _, _ in lin_targets:
                gk = group_map[pname]
                if gk not in seen_c:
                    seen_c.add(gk)
                    hooks_c.append(
                        mod.register_forward_hook(
                            make_cap_hook(gk, x_c_buf, None, None)
                        )
                    )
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
        with torch.no_grad():
            for pname, mod, parent, attr in lin_targets:
                gk = group_map[pname]
                R_out, K_in = mod.weight.shape
                d_i = d_in_cache[K_in]
                d_o = d_out_cache[R_out]
                rot_out_v = 128 if pname in ("w2", "o_proj", "out_proj") else 1
                mid = select_mode_id(plan_tag, use_p3, li, pname)

                # Per-projection reverse SmoothQuant suh + Zigzag perm
                suh = None
                perm = None
                inv_perm = None
                if use_sink_smooth:
                    w_rms = (
                        mod.weight.detach()
                        .float()
                        .pow(2)
                        .mean(dim=0)
                        .sqrt()
                        .clamp(min=1e-6)
                    )
                    x_rms = (
                        (x_rms_acc[gk] / max(tok_count_acc[gk], 1))
                        .sqrt()
                        .float()
                        .clamp(min=1e-6)
                    )
                    suh = ((w_rms / x_rms) ** 0.25).clamp(0.5, 2.0)
                    if use_zigzag:
                        scaled_e = x_rms * suh
                        perm, inv_perm = zigzag_perm_from_norms(scaled_e, rot_in)

                # Compute exact A8-quantized rotated Hessian H_rot_64 & clean cross-cov G_rot_64
                H_acc = torch.zeros(
                    (K_in, K_in), dtype=torch.float64, device=d_i.device
                )
                G_acc = (
                    torch.zeros((K_in, K_in), dtype=torch.float64, device=d_i.device)
                    if use_gptaq
                    else None
                )
                # Estimate median token norm across first batch for sink clamping
                x0 = x_q_buf[gk][0].cuda().float()
                med_norm = (
                    float(x0.norm(dim=-1).median().item()) if use_sink_smooth else 1.0
                )
                norm_cap = 4.0 * max(med_norm, 1e-6)

                for bi in range(n_cal_batches):
                    xq = x_q_buf[gk][bi].cuda().float()  # [B, S, K]
                    # Token weighting (sink clamp)
                    if use_sink_smooth:
                        tnorm = xq.norm(dim=-1, keepdim=True).clamp(min=1e-6)
                        wt = torch.clamp(norm_cap / tnorm, max=1.0) ** 2
                        wt[:, 0:1, :] *= 0.05  # suppress BOS attention-sink dominance
                        w_sqrt = wt.sqrt().reshape(-1, 1)
                    else:
                        w_sqrt = None

                    if suh is not None:
                        xq = xq * suh
                    xq_rot = rot_right_blk(xq, d_i, h_in, perm).reshape(-1, K_in)
                    # Real A8 pertok simulation inside H!
                    if outer_svh or use_gptaq:
                        ax = xq_rot.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
                        dx = ax / 127.0
                        xq_a8 = (
                            torch.clamp(torch.round(xq_rot / dx), -127.0, 127.0) * dx
                        )
                    else:
                        xq_a8 = xq_rot

                    xa_w = (xq_a8 * w_sqrt if w_sqrt is not None else xq_a8).to(
                        torch.float64
                    )
                    H_acc += xa_w.T @ xa_w

                    if G_acc is not None:
                        xc = x_c_buf[gk][bi].cuda().float()
                        if suh is not None:
                            xc = xc * suh
                        xc_rot = rot_right_blk(xc, d_i, h_in, perm).reshape(-1, K_in)
                        xc_w = (xc_rot * w_sqrt if w_sqrt is not None else xc_rot).to(
                            torch.float64
                        )
                        G_acc += xc_w.T @ xa_w

                keep_idx = do_qad and (mid in (9, 10))
                p3_delta = float(PARTB_MODE_SPECS[mid]["delta"])
                q_i8, rscale, idx6_u8, f1_s_i8 = solve_partb_v6_ldlq(
                    lib=lib,
                    mode_id=mid,
                    sigma_c=mode_stds[mid],
                    W_hf=mod.weight,
                    H_q_rot_64=H_acc,
                    G_cq_rot_64=G_acc,
                    h_in=h_in,
                    h_out=h128,
                    d_in=d_i,
                    d_out=d_o,
                    rot_out=rot_out_v,
                    suh=suh,
                    perm=perm,
                    outer_svh=outer_svh,
                    use_gptaq=use_gptaq,
                    use_magr=use_magr,
                    keep_p3_idx=keep_idx,
                )
                bpw_v = float(PARTB_MODE_SPECS[mid]["bpw"])
                w_num = q_i8.numel()
                quant_weights_total += w_num
                quant_bits_total += int(round(w_num * bpw_v)) + q_i8.shape[0] * 32
                wrap = QuantizedLinearPartB(
                    q_i8=q_i8,
                    row_scale=rscale,
                    d_in=d_i,
                    d_out=d_o if rot_out_v == 128 else None,
                    h_in=h_in,
                    h_out=h128,
                    rot_out=rot_out_v,
                    suh=suh,
                    perm=perm,
                    inv_perm=inv_perm,
                    outer_svh=outer_svh,
                    rfs_a=0.06,
                    idx6_u8=idx6_u8,
                    f1_s_i8=f1_s_i8,
                    p3_delta=p3_delta,
                )
                setattr(parent, attr, wrap)
                q_modules.append(wrap)
        t_quant += time.time() - tq0

        # Propagate closed-loop quantized layer outputs (using A8 forward!)
        with torch.no_grad():
            for b_i in range(n_cal_batches):
                sl = slice(b_i * bs_cal, (b_i + 1) * bs_cal)
                cal_hs_quant[sl] = base._layer_forward_lfm3(
                    layer, cal_hs_quant[sl].cuda(), pos_ids, pos_emb, mask
                ).cpu()

        del x_q_buf, x_c_buf, x_rms_acc
        torch.cuda.empty_cache()

    eff_bpw = quant_bits_total / max(quant_weights_total, 1)
    est_total_gib = (quant_bits_total / 8.0 + 263_000_000 * 2.0) / (1024**3)

    del cal_hs_quant, cal_hs_clean, pos_ids, pos_embs, masks
    gc.collect()
    torch.cuda.empty_cache()

    # Non-destructive A8-in-the-loop RFS-Act Mixed-Domain KL QAD
    if do_qad:
        th0 = time.time()
        q_checksum_before = sum(
            int(qm.idx6_u8.sum().item())
            if qm.idx6_u8 is not None
            else int(qm.q_i8.sum().item())
            for qm in q_modules
        )
        for qm in q_modules:
            qm.a8_pertok = True
            qm._eval_w_bf16 = None
            qm._q_i8_bf16 = (
                None if qm.idx6_u8 is not None else qm.q_i8.to(torch.bfloat16)
            )

        for p in model.parameters():
            p.requires_grad_(False)
        params_scale: list[torch.Tensor] = []
        params_lut: list[torch.Tensor] = []
        for p_name, p in model.named_parameters():
            if (
                "scale_mult" in p_name
                or "suh" in p_name
                or "clip_ratio" in p_name
                or "norm" in p_name
            ):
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
        param_groups = [{"params": params_scale, "lr": 1.5e-3}]
        if params_lut:
            param_groups.append({"params": params_lut, "lr": 3e-2})
        opt = torch.optim.AdamW(param_groups, eps=1e-12, weight_decay=0.0)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=n_steps, eta_min=1e-4
        )
        all_train_params = params_scale + params_lut

        model.eval()
        for st in range(n_steps):
            inp = qad_seqs[st * 2 : (st + 1) * 2].cuda()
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
            torch.nn.utils.clip_grad_norm_(all_train_params, 1.0)
            opt.step()
            sched.step()
            if st in (0, 32, 64, 96, 127):
                print(f"[qad-a8] arm={arm_name} step={st:3d} kl={loss.item():.6f}")

        q_checksum_after = sum(
            int(qm.idx6_u8.sum().item())
            if qm.idx6_u8 is not None
            else int(qm.q_i8.sum().item())
            for qm in q_modules
        )
        assert q_checksum_before == q_checksum_after, (
            "QAD modified frozen discrete trellis codes!"
        )
        for p in all_train_params:
            p.requires_grad_(False)
        for qm in q_modules:
            qm.rebuild_q_from_p3_tables()
            qm.row_scale.data.mul_(qm.scale_mult.data)
            qm.scale_mult.data.fill_(1.0)
            qm.clip_ratio.data.clamp_(0.75, 1.0)
            qm._q_i8_bf16 = None
            qm.idx6_u8 = None
            qm.f1_s_i8 = None
        del teacher, opt, sched
        gc.collect()
        torch.cuda.empty_cache()
        t_qad = time.time() - th0

    for qm in q_modules:
        qm.prepare_eval_cache(a8=True)
    a8_metrics = base.evaluate_model(model, wiki_ids, eval_ids, bf16_eval_logits_cpu)
    for qm in q_modules:
        qm.clear_eval_cache()

    res: dict[str, object] = {
        "arm": arm_name,
        "eff_linear_bpw": round(eff_bpw, 4),
        "est_total_gib": round(est_total_gib, 3),
        "quant_s": round(t_quant, 2),
        "qad_s": round(t_qad, 2),
        "total_s": round(time.time() - t0, 2),
        "a8_pertok": a8_metrics,
    }
    if flags["eval_a16"]:
        for qm in q_modules:
            qm.prepare_eval_cache(a8=False)
        res["a16"] = base.evaluate_model(
            model, wiki_ids, eval_ids, bf16_eval_logits_cpu
        )
        for qm in q_modules:
            qm.clear_eval_cache()

    del model
    gc.collect()
    torch.cuda.empty_cache()
    print(f"[RESULT-PARTB] {json.dumps(res)}")
    return res


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arms", nargs="*", default=[])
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
    tok = AutoTokenizer.from_pretrained(base.MODEL_DIR, use_fast=True)
    cal_ids, eval_ids, wiki_ids = base.load_datasets(tok)

    if args.prep_bf16 or not logits_path.exists():
        bf16_model = AutoModelForCausalLM.from_pretrained(
            base.MODEL_DIR, dtype=torch.bfloat16, trust_remote_code=True
        ).cuda()
        bf16_model.eval()
        bf16_eval_logits = torch.empty(
            (eval_ids.shape[0], eval_ids.shape[1], bf16_model.config.vocab_size),
            dtype=torch.float16,
            device="cpu",
        )
        with torch.no_grad():
            for i in range(0, eval_ids.shape[0], 4):
                bf16_eval_logits[i : i + 4] = (
                    bf16_model(eval_ids[i : i + 4].cuda(), use_cache=False)
                    .logits.cpu()
                    .to(torch.float16)
                )
        torch.save(bf16_eval_logits, logits_path)
        del bf16_model
        gc.collect()
        torch.cuda.empty_cache()
        print(f"Saved BF16 eval logits -> {logits_path}")
        if args.prep_bf16:
            return
    else:
        bf16_eval_logits = torch.load(
            logits_path, map_location="cpu", weights_only=True
        )

    qad_seqs = load_disjoint_qad_seqs(tok, n_seqs=256, seq_len=512)
    lib = load_hip_lib_partb()
    mode_stds = estimate_partb_mode_stds()
    dev = torch.device("cuda:0")
    h128 = build_h_blk(128, dev, torch.float32)
    h256 = build_h_blk(256, dev, torch.float32)
    d_in_cache = {
        d: base.rademacher_signs(base.SEED_COL, d, dev) for d in (512, 2048, 6144, 7680)
    }
    d_out_cache = {
        d: base.rademacher_signs(base.SEED_ROW, d, dev) for d in (512, 2048, 6144, 7680)
    }

    data = (
        json.loads(out_path.read_text())
        if out_path.exists()
        else {"model": "LiquidAI/LFM3-1.7B", "arms": []}
    )
    done = {r["arm"] for r in data["arms"]}
    for arm in args.arms:
        if arm in done:
            print(f"Skipping completed arm: {arm}")
            continue
        res = run_partb_arm(
            arm_name=arm,
            lib=lib,
            mode_stds=mode_stds,
            cal_ids=cal_ids,
            eval_ids=eval_ids,
            wiki_ids=wiki_ids,
            qad_seqs=qad_seqs,
            bf16_eval_logits_cpu=bf16_eval_logits,
            h128=h128,
            h256=h256,
            d_in_cache=d_in_cache,
            d_out_cache=d_out_cache,
        )
        data["arms"].append(res)
        out_path.write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    main()
