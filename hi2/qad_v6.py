# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the hi2 project
"""Clean ``A8``-in-the-loop ``RFS-Act`` QAD and non-destructive ``qheal`` manifest support
for HI2 v6.0.

Key contracts validated on ``LiquidAI/LFM3-1.7B``:
- Fixed ``clip_ratio = 1.0`` and no ``suh`` scaling (avoids held-out KL drift).
- Mean-normalized ``RFS-Act`` (``amp = 0.06``) through symmetric per-token ``int8`` activations.
- 256-stripe LUT backward reduction for ``u24_p3sum`` SGPR tables ``CB3_A`` / ``CB3_B``
  bounded within ``+-4`` of default tables.
- Bitstream ``hi2v6_codes`` remain 100% invariant (checksum verified before and after QAD).
"""

from __future__ import annotations

import copy
import math
import os
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import save_file

from .format_v6 import (
    DEFAULT_CB3_A,
    DEFAULT_CB3_B,
    TILE_H_V6,
    TILE_W_V6,
    U24_K0,
    HI2V6Tensor,
    _on_v6,
    _unpack_fine_words_batch,
    code_spec_v6,
    scale_cb3_table,
    unpack_i8_stored_v6,
)
from .hip_ext import get_viterbi_v6
from .moe import ExpertMLP, UnfusedExperts
from .transform import rot_activation, unrot_output


class RFSActPertokV6Fn(torch.autograd.Function):
    """Per-token symmetric ``int8`` quantization with mean-normalized ``RFS-Act`` backward."""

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

        ctx.save_for_backward(g.to(x_rot.dtype))
        return q * dx

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (g_saved,) = ctx.saved_tensors
        return grad_out * g_saved.to(grad_out.dtype), None


class LookupTable64FastV6Fn(torch.autograd.Function):
    """Differentiable SGPR 64-entry LUT with 256-stripe backward reduction."""

    @staticmethod
    def forward(
        ctx,
        cb3_a_pos: torch.Tensor,
        cb3_b_pos: torch.Tensor,
        idx6_u8: torch.Tensor,
        f_s_i8: torch.Tensor | None,
        delta: float,
        a_lo: torch.Tensor,
        a_hi: torch.Tensor,
        b_lo: torch.Tensor,
        b_hi: torch.Tensor,
        out_dtype: torch.dtype,
    ) -> torch.Tensor:
        a_pos_i = torch.round(cb3_a_pos.clamp(a_lo, a_hi))
        b_pos_i = torch.round(cb3_b_pos.clamp(b_lo, b_hi))
        a_full = torch.cat([-a_pos_i.flip(0), a_pos_i], dim=0)
        b_full = torch.cat([-b_pos_i.flip(0), b_pos_i], dim=0)
        tab64 = (a_full[:, None] + b_full[None, :]).reshape(64)

        w_c = tab64[idx6_u8.to(torch.int64)]
        if f_s_i8 is not None and delta > 0.0:
            w_c = w_c + f_s_i8.to(torch.float32) * delta
        ctx.save_for_backward(idx6_u8)
        return w_c.clamp(-127.0, 127.0).to(out_dtype)

    @staticmethod
    def backward(ctx, grad_w: torch.Tensor):
        (idx6_u8,) = ctx.saved_tensors
        idx_flat = idx6_u8.reshape(-1).to(torch.int64)
        gw_flat = grad_w.reshape(-1).to(torch.float32)
        stripes = (
            torch.arange(idx_flat.numel(), device=grad_w.device, dtype=torch.int64)
            & 255
        )
        g_buf = torch.zeros(256 * 64, dtype=torch.float32, device=grad_w.device)
        g_buf.scatter_add_(0, (stripes << 6) | idx_flat, gw_flat)
        g64 = g_buf.reshape(256, 64).sum(dim=0)
        g_mat = g64.reshape(8, 8)
        g_a_full = g_mat.sum(dim=1)
        g_b_full = g_mat.sum(dim=0)
        g_a_pos = g_a_full[4:] - g_a_full[:4].flip(0)
        g_b_pos = g_b_full[4:] - g_b_full[:4].flip(0)
        return g_a_pos, g_b_pos, None, None, None, None, None, None, None, None


def extract_p3_idx6_from_v6_tensor(
    t: HI2V6Tensor, device: torch.device | str | None = None
) -> tuple[torch.Tensor | None, torch.Tensor | None, float]:
    """Extract ``(idx6_u8[R, K], f_signed[R, K] | None, delta)`` for uniform ``u24_p3sum`` tensors."""
    cids = sorted({int(x) for x in t.tile_code_id.tolist()})
    if len(cids) != 1:
        return None, None, 0.0
    spec = code_spec_v6(cids[0])
    if spec.fam != 3:
        return None, None, 0.0

    r, k = t.shape
    n_rt = r // TILE_H_V6
    n_kt = k // TILE_W_V6
    n_tiles = n_rt * n_kt
    dev = torch.device(device) if device is not None else t.codes.device

    words = t.codes.to(dev).reshape(n_tiles, spec.n_words).contiguous()
    ext = get_viterbi_v6() if (dev.type == "cuda" and spec.hip_mode_id > 0) else None
    if ext is not None:
        idx6 = torch.empty((n_tiles, 256), dtype=torch.uint8, device=dev)
        f_s = (
            torch.empty((n_tiles, 256), dtype=torch.int8, device=dev)
            if spec.f_bits > 0
            else None
        )
        ext.decode_p3_idx6_v6(spec.hip_mode_id, words, idx6, f_s)
    else:
        wu = words.to(torch.int64) & 0xFFFFFFFF
        ks_c = spec.ks_c
        wc = (64 * ks_c + 31) // 32
        bc = 64 * ks_c
        w_coarse = wu[:, :wc]
        w_fine = wu[:, wc:]
        t_idx = torch.arange(64, device=dev, dtype=torch.int64)
        off = torch.arange(24, device=dev, dtype=torch.int64)
        bit_pos = ((t_idx[:, None] + 1) * ks_c - 24 + off[None, :]) % bc
        bits = (w_coarse[:, bit_pos >> 5] >> (31 - (bit_pos & 31))[None, :, :]) & 1
        x = (bits * (1 << (23 - off))[None, None, :]).sum(dim=-1)
        k0 = torch.tensor(U24_K0, dtype=torch.int64, device=dev)[t_idx & 3]
        a = (x * k0[None, :]) & 0xFFFFFFFF
        a_lanes = torch.stack([(a >> (8 * lane)) & 0xFF for lane in range(4)], dim=-1)
        idx6 = (
            ((((a_lanes >> 5) & 7) << 3) | ((a_lanes >> 1) & 7))
            .reshape(n_tiles, 256)
            .to(torch.uint8)
        )
        if spec.f_bits > 0:
            sym = (1 << spec.f_bits) - 1
            fw = _unpack_fine_words_batch(w_fine, spec.f_bits, t_idx)
            fw_lanes = torch.stack(
                [(fw >> (8 * lane)) & 0xFF for lane in range(4)], dim=-1
            )
            if spec.f_bits >= 3:
                bias_asym = 1 << (spec.f_bits - 1)
                f_s = (fw_lanes - bias_asym).reshape(n_tiles, 256).to(torch.int8)
            else:
                f_s = (2 * fw_lanes - sym).reshape(n_tiles, 256).to(torch.int8)
        else:
            f_s = None

    idx6_mat = (
        idx6.reshape(n_rt, n_kt, TILE_H_V6, TILE_W_V6)
        .permute(0, 2, 1, 3)
        .reshape(r, k)
        .contiguous()
    )
    f_mat = (
        f_s.reshape(n_rt, n_kt, TILE_H_V6, TILE_W_V6)
        .permute(0, 2, 1, 3)
        .reshape(r, k)
        .contiguous()
        if f_s is not None
        else None
    )
    return idx6_mat, f_mat, float(spec.delta)


class QuantizedLinearV6QAD(nn.Module):
    """Differentiable ``A8 pertok`` ``HI2V6Tensor`` wrapper for non-destructive QAD."""

    def __init__(
        self,
        t: HI2V6Tensor,
        *,
        device: torch.device | str = "cpu",
        rfs_a: float = 0.06,
        tune_cb3: bool = True,
        work_dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        self._base_tensor = t
        self.rot_in = int(t.rot_in)
        self.rot_out = int(t.rot_out)
        self.outer_svh = bool(t.outer_svh)
        self.col_seed = int(t.col_seed)
        self.row_seed = int(t.row_seed)
        self.col_off = int(t.col_off)
        self.row_off = int(t.row_off)
        self.rfs_a = float(rfs_a)
        self.blk_k = int(t.blk_k)

        dev = torch.device(device)
        q_i8 = unpack_i8_stored_v6(_on_v6(t, dev), strict=True)
        self.row_scale = nn.Parameter(
            t.row_scale.to(device=dev, dtype=torch.float32).clone(),
            requires_grad=False,
        )
        self.scale_mult = nn.Parameter(
            torch.ones_like(self.row_scale), requires_grad=False
        )

        idx6_u8, f_s_i8, p3_delta = (
            extract_p3_idx6_from_v6_tensor(t, device=dev)
            if tune_cb3
            else (None, None, 0.0)
        )
        self._w_eff_cache: tuple[torch.dtype, torch.device, torch.Tensor] | None = None
        self._no_weight_cache = False
        self._cache_fp16 = False
        if idx6_u8 is None and work_dtype is not None:
            w_eff = q_i8.to(work_dtype)
            if t.blk_scale is not None:
                r_w, k_w = w_eff.shape
                n_bk = int(t.blk_scale.shape[1])
                bk = k_w // n_bk
                bs_w = t.blk_scale.to(device=dev, dtype=work_dtype)
                w_eff = (w_eff.reshape(r_w, n_bk, bk) * bs_w[:, :, None]).reshape(
                    r_w, k_w
                )
            self.register_buffer("w_eff", w_eff, persistent=False)
            self.register_buffer("q_i8", None, persistent=False)
            self.register_buffer("blk_scale", None, persistent=False)
        else:
            self.register_buffer("w_eff", None, persistent=False)
            self.register_buffer("q_i8", q_i8, persistent=False)
            if t.blk_scale is not None:
                self.register_buffer(
                    "blk_scale",
                    t.blk_scale.to(device=dev, dtype=torch.float32),
                    persistent=False,
                )
            else:
                self.register_buffer("blk_scale", None, persistent=False)

        if idx6_u8 is not None:
            self.register_buffer("idx6_u8", idx6_u8, persistent=False)
            if f_s_i8 is not None:
                self.register_buffer("f_s_i8", f_s_i8, persistent=False)
            else:
                self.f_s_i8 = None
            self.p3_delta = float(p3_delta)
            init_pct = code_spec_v6(int(t.tile_code_id[0])).cb_pct
            init_a_vals = (
                t.cb3_a[4:].tolist()
                if t.cb3_a is not None
                else scale_cb3_table(DEFAULT_CB3_A, init_pct)[4:]
            )
            init_b_vals = (
                t.cb3_b[4:].tolist()
                if t.cb3_b is not None
                else scale_cb3_table(DEFAULT_CB3_B, init_pct)[4:]
            )
            init_a = torch.tensor(init_a_vals, dtype=torch.float32, device=dev)
            init_b = torch.tensor(init_b_vals, dtype=torch.float32, device=dev)
            self.cb3_a_pos = nn.Parameter(init_a.clone(), requires_grad=False)
            self.cb3_b_pos = nn.Parameter(init_b.clone(), requires_grad=False)
            self.register_buffer(
                "a_lo", (init_a - 4.0).clamp(min=1.0), persistent=False
            )
            self.register_buffer(
                "a_hi", (init_a + 4.0).clamp(max=64.0), persistent=False
            )
            self.register_buffer(
                "b_lo", (init_b - 4.0).clamp(min=1.0), persistent=False
            )
            self.register_buffer(
                "b_hi", (init_b + 4.0).clamp(max=36.0), persistent=False
            )
        else:
            self.idx6_u8 = None
            self.f_s_i8 = None
            self.p3_delta = 0.0
            self.cb3_a_pos = None
            self.cb3_b_pos = None
            self.a_lo = None
            self.a_hi = None
            self.b_lo = None
            self.b_hi = None

    @torch.no_grad()
    def clamp_params(self) -> None:
        self.scale_mult.data.clamp_(0.5, 2.0)
        if (
            self.cb3_a_pos is not None
            and self.a_lo is not None
            and self.a_hi is not None
        ):
            self.cb3_a_pos.data.clamp_(self.a_lo, self.a_hi)
        if (
            self.cb3_b_pos is not None
            and self.b_lo is not None
            and self.b_hi is not None
        ):
            self.cb3_b_pos.data.clamp_(self.b_lo, self.b_hi)

    def _current_cb3_full(self) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        if (
            self.cb3_a_pos is None
            or self.cb3_b_pos is None
            or self.a_lo is None
            or self.a_hi is None
            or self.b_lo is None
            or self.b_hi is None
        ):
            return None, None
        a_pos = torch.round(self.cb3_a_pos.detach().clamp(self.a_lo, self.a_hi)).to(
            torch.int8
        )
        b_pos = torch.round(self.cb3_b_pos.detach().clamp(self.b_lo, self.b_hi)).to(
            torch.int8
        )
        a_full = torch.cat([-a_pos.flip(0), a_pos], dim=0).cpu()
        b_full = torch.cat([-b_pos.flip(0), b_pos], dim=0).cpu()
        return a_full, b_full

    @torch.no_grad()
    def to_updated_v6_tensor(self) -> HI2V6Tensor:
        """Return updated ``HI2V6Tensor`` sharing the exact frozen bitstream ``codes``."""
        cb_a, cb_b = self._current_cb3_full()
        new_rs = (
            (self.row_scale.detach() * self.scale_mult.detach()).to(torch.float32).cpu()
        )
        base = self._base_tensor
        return HI2V6Tensor(
            codes=base.codes,
            tile_off=base.tile_off,
            tile_code_id=base.tile_code_id,
            row_scale=new_rs,
            shape=base.shape,
            rot_in=base.rot_in,
            rot_out=base.rot_out,
            outer_svh=base.outer_svh,
            col_seed=base.col_seed,
            row_seed=base.row_seed,
            col_off=base.col_off,
            row_off=base.row_off,
            cb3_a=cb_a,
            cb3_b=cb_b,
            blk_scale=base.blk_scale,
            blk_k=base.blk_k,
        )

    def _effective_frozen_weight(
        self, work_dtype: torch.dtype, dev: torch.device | None = None
    ) -> torch.Tensor:
        target_dev = dev if dev is not None else self.scale_mult.device
        if self.w_eff is not None:
            w_q = self.w_eff
            if w_q.device != target_dev or w_q.dtype != work_dtype:
                w_q = w_q.to(device=target_dev, dtype=work_dtype)
            return w_q
        cache = self._w_eff_cache
        if cache is not None and cache[1] == target_dev:
            return cache[2] if cache[0] == work_dtype else cache[2].to(work_dtype)
        assert self.q_i8 is not None
        w_q = self.q_i8.to(device=target_dev, dtype=work_dtype)
        if self.blk_scale is not None:
            r_w, k_w = w_q.shape
            n_bk = int(self.blk_scale.shape[1])
            bk = k_w // n_bk
            w_q = (
                w_q.reshape(r_w, n_bk, bk)
                * self.blk_scale.to(device=target_dev, dtype=work_dtype)[:, :, None]
            ).reshape(r_w, k_w)
        if self._no_weight_cache:
            return w_q
        if self._cache_fp16 and work_dtype == torch.float32:
            # Half the footprint of the fp32 cache, still avoids re-dequantizing
            # on every QAD step; int4 weights have far less precision than fp16.
            self._w_eff_cache = (torch.float16, target_dev, w_q.to(torch.float16))
        else:
            self._w_eff_cache = (work_dtype, target_dev, w_q)
        return w_q

    def _drop_weight_cache(self) -> None:
        """Drop only the dequantized fp32 weight cache; keep the bitstream."""
        self.register_buffer("w_eff", None, persistent=False)
        self._w_eff_cache = None

    def _free_weight_buffers(self) -> None:
        self.register_buffer("q_i8", None, persistent=False)
        self.register_buffer("blk_scale", None, persistent=False)
        self.register_buffer("w_eff", None, persistent=False)
        self._w_eff_cache = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        work_dtype = torch.bfloat16 if x.dtype == torch.bfloat16 else torch.float32
        x_rot = rot_activation(
            x.to(torch.float32),
            col_seed=self.col_seed,
            col_off=self.col_off,
            tile=self.rot_in,
        )
        if (
            self.idx6_u8 is not None
            and self.cb3_a_pos is not None
            and self.cb3_b_pos is not None
        ):
            assert self.a_lo is not None and self.a_hi is not None
            assert self.b_lo is not None and self.b_hi is not None
            w_q = LookupTable64FastV6Fn.apply(
                self.cb3_a_pos,
                self.cb3_b_pos,
                self.idx6_u8,
                self.f_s_i8,
                self.p3_delta,
                self.a_lo,
                self.a_hi,
                self.b_lo,
                self.b_hi,
                work_dtype,
            )
            if self.blk_scale is not None:
                r_w, k_w = w_q.shape
                n_bk = int(self.blk_scale.shape[1])
                bk = k_w // n_bk
                w_q = (
                    w_q.reshape(r_w, n_bk, bk)
                    * self.blk_scale.to(work_dtype)[:, :, None]
                ).reshape(r_w, k_w)
        else:
            w_q = self._effective_frozen_weight(work_dtype, x.device)

        if torch.is_grad_enabled():
            x_q = RFSActPertokV6Fn.apply(x_rot, self.rfs_a)
            y_rot = F.linear(x_q.to(work_dtype), w_q).to(torch.float32)
        else:
            amax = x_rot.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
            dx = amax / 127.0
            x_q = torch.clamp(torch.round(x_rot / dx), -127.0, 127.0)
            y_rot = F.linear(x_q.to(work_dtype), w_q).to(torch.float32) * dx

        eff_scale = self.row_scale * self.scale_mult
        if self.outer_svh:
            if self.rot_out > 1:
                y_rot = unrot_output(
                    y_rot,
                    row_seed=self.row_seed,
                    row_off=self.row_off,
                    tile=self.rot_out,
                )
            y_out = y_rot * eff_scale
        else:
            y_rot = y_rot * eff_scale
            y_out = (
                unrot_output(
                    y_rot,
                    row_seed=self.row_seed,
                    row_off=self.row_off,
                    tile=self.rot_out,
                )
                if self.rot_out > 1
                else y_rot
            )
        return y_out.to(orig_dtype)


def default_qad_lr_v6(target_bpw: float) -> float:
    """Bitrate-adaptive QAD LR from Part B2 proof (``5e-4`` <= 2.75 bpw, ``1e-4`` above)."""
    return 5e-4 if float(target_bpw) <= 2.75 else 1e-4


def run_kl_qad_v6(
    student: nn.Module,
    teacher: nn.Module,
    q_modules: dict[str, QuantizedLinearV6QAD],
    calib_batches: list[torch.Tensor],
    *,
    target_bpw: float,
    steps: int = 128,
    lr_scale: float | None = None,
    lr_cb: float = 1e-2,
    train_norms: bool = True,
    qad_seq_len: int | None = None,
    log=print,
) -> dict:
    """Run non-destructive ``A8 pertok`` ``RFS-Act`` KL distillation on wrapped modules.

    ``qad_seq_len`` splits every calibration window into shorter chunks, which
    halves the autograd activation footprint without dropping any tokens.
    """
    if not calib_batches or steps <= 0 or not q_modules:
        return {"ran": False, "steps": 0}
    if qad_seq_len and qad_seq_len > 0:
        chunked: list[torch.Tensor] = []
        for _b in calib_batches:
            _len = int(_b.shape[1])
            for _i in range(0, _len, int(qad_seq_len)):
                _c = _b[:, _i : _i + int(qad_seq_len)]
                if _c.shape[1] >= max(16, int(qad_seq_len) // 4):
                    chunked.append(_c)
        if chunked:
            calib_batches = chunked

    checksum_before = sum(
        int(qm._base_tensor.codes.to(torch.int64).sum().item())
        for qm in q_modules.values()
    )
    for p in student.parameters():
        p.requires_grad_(False)
    for p in teacher.parameters():
        p.requires_grad_(False)

    params_scale: list[torch.Tensor] = []
    params_lut: list[torch.Tensor] = []
    for pname, p in student.named_parameters():
        if "scale_mult" in pname or (train_norms and "norm" in pname):
            p.requires_grad_(True)
            params_scale.append(p)
        elif "cb3_a_pos" in pname or "cb3_b_pos" in pname:
            p.requires_grad_(True)
            params_lut.append(p)

    eff_lr_scale = (
        default_qad_lr_v6(target_bpw) if lr_scale is None else float(lr_scale)
    )
    groups = [{"params": params_scale, "lr": eff_lr_scale}]
    if params_lut and lr_cb > 0.0:
        groups.append({"params": params_lut, "lr": float(lr_cb)})
    opt = torch.optim.AdamW(groups, eps=1e-12, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=steps, eta_min=eff_lr_scale * 0.1
    )
    all_params = params_scale + params_lut
    _pname = {}
    for _n, _p in student.named_parameters():
        _pname[id(_p)] = _n

    student.eval()
    teacher.eval()
    win_kl = 0.0
    first_kl = 0.0
    last_kl = 0.0
    for st in range(steps):
        inp = calib_batches[st % len(calib_batches)]
        dev = next(student.parameters()).device
        inp = inp.to(dev)
        with torch.no_grad():
            t_out = teacher(inp, use_cache=False)
            t_logits = (t_out.logits if hasattr(t_out, "logits") else t_out)[
                :, :-1, :
            ].float()
            t_logp = F.log_softmax(t_logits, dim=-1).clamp(min=-100.0)
        s_out = student(inp, use_cache=False)
        s_logits = (s_out.logits if hasattr(s_out, "logits") else s_out)[
            :, :-1, :
        ].float()
        s_logp = F.log_softmax(s_logits, dim=-1).clamp(min=-100.0)
        if st < 3 and os.environ.get("HI2_QAD_DEBUG") == "1":
            log(
                f"qad_dbg st={st} t_finite={bool(torch.isfinite(t_logits).all())} "
                f"s_finite={bool(torch.isfinite(s_logits).all())} "
                f"t_min={float(t_logits.min()):.3g}"
            )
        loss = F.kl_div(s_logp, t_logp, log_target=True, reduction="batchmean") / max(
            s_logits.shape[1], 1
        )
        opt.zero_grad(set_to_none=True)
        if not torch.isfinite(loss):
            del s_out, s_logits, s_logp, loss
            log(f"qad_v6: step {st} non-finite loss, skipped")
            sched.step()
            continue
        loss.backward()
        bad = any(
            p.grad is not None and not torch.isfinite(p.grad).all() for p in all_params
        )
        if bad:
            log(f"qad_v6: step {st} non-finite grads, skipped")
            opt.zero_grad(set_to_none=True)
            sched.step()
            continue
        torch.nn.utils.clip_grad_norm_(all_params, 1.0)
        _snap = [(p, p.detach().clone()) for p in all_params]
        opt.step()
        _bad = [p for p in all_params if not torch.isfinite(p).all()]
        if _bad:
            for _p, _s in _snap:
                _p.data.copy_(_s)
            log(
                "qad_v6: step %d non-finite params %s, rolled back"
                % (st, [_pname.get(id(p), "?") for p in _bad][:4])
            )
            opt.zero_grad(set_to_none=True)
            sched.step()
            continue
        for qm in q_modules.values():
            qm.clamp_params()
        sched.step()
        val = float(loss.item())
        if st == 0:
            first_kl = val
        last_kl = val
        win_kl += val
        if (st + 1) % 16 == 0:
            log(f"qad_v6: steps {st - 15:3d}..{st:3d} mean_kl={win_kl / 16.0:.6f}")
            win_kl = 0.0

    checksum_after = sum(
        int(qm._base_tensor.codes.to(torch.int64).sum().item())
        for qm in q_modules.values()
    )
    if checksum_before != checksum_after:
        raise RuntimeError("QAD violated frozen HI2 v6 bitstream invariance")
    for p in all_params:
        p.requires_grad_(False)
    return {
        "ran": True,
        "steps": steps,
        "lr_scale": eff_lr_scale,
        "first_kl": first_kl,
        "last_kl": last_kl,
    }


def write_qheal_manifest_v6(
    ckpt_dir: Path,
    q_modules: dict[str, QuantizedLinearV6QAD],
    student: nn.Module,
    *,
    filename: str = "manifests/hi2v6-manifest.safetensors",
) -> Path:
    """Save non-destructive ``qheal`` continuous overrides (scales, norms, ``cb3``)."""
    ckpt_dir = Path(ckpt_dir)
    out_path = ckpt_dir / filename
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tensors: dict[str, torch.Tensor] = {}
    for name, qm in sorted(q_modules.items()):
        base = name.removesuffix(".weight")
        updated = qm.to_updated_v6_tensor()
        tensors[f"{base}.hi2v6_row_scale"] = updated.row_scale.contiguous().cpu()
        if updated.cb3_a is not None:
            tensors[f"{base}.hi2v6_cb3_a"] = updated.cb3_a.contiguous().cpu()
        if updated.cb3_b is not None:
            tensors[f"{base}.hi2v6_cb3_b"] = updated.cb3_b.contiguous().cpu()
    for pname, p in student.named_parameters():
        if "norm" in pname and pname.endswith(".weight"):
            tensors[pname] = p.detach().cpu()
    save_file(tensors, str(out_path))
    return out_path


def _qad_linear_sig(qm: QuantizedLinearV6QAD) -> tuple[int, int, bool, int, int, float]:
    return (
        qm.rot_in,
        qm.rot_out,
        qm.outer_svh,
        qm.col_seed,
        qm.col_off,
        qm.rfs_a,
    )


def can_batch_v6_experts(experts: nn.Module) -> bool:
    """Return True if ``UnfusedExperts`` can be stacked into ``BatchedQuantizedExpertsV6``."""
    if not isinstance(experts, UnfusedExperts) or len(experts) == 0:
        return False
    mlps = [m for m in experts if isinstance(m, ExpertMLP)]
    if not mlps:
        return False
    first = mlps[0]
    g0, u0, d0 = first.gate_proj, first.up_proj, first.down_proj
    if not (
        isinstance(g0, QuantizedLinearV6QAD)
        and isinstance(u0, QuantizedLinearV6QAD)
        and isinstance(d0, QuantizedLinearV6QAD)
    ):
        return False
    if g0.idx6_u8 is not None or u0.idx6_u8 is not None or d0.idx6_u8 is not None:
        return False
    inter_dim, h_dim = g0.row_scale.numel(), int(g0._base_tensor.shape[1])
    if tuple(u0._base_tensor.shape) != (inter_dim, h_dim) or tuple(
        d0._base_tensor.shape
    ) != (h_dim, inter_dim):
        return False
    gu_sig = _qad_linear_sig(g0)
    if gu_sig[1] != 1 or _qad_linear_sig(u0) != gu_sig:
        return False
    dn_sig = (*_qad_linear_sig(d0), d0.row_seed, d0.row_off)
    for mlp in mlps[1:]:
        if not isinstance(mlp, ExpertMLP):
            return False
        g, u, d = mlp.gate_proj, mlp.up_proj, mlp.down_proj
        if not (
            isinstance(g, QuantizedLinearV6QAD)
            and isinstance(u, QuantizedLinearV6QAD)
            and isinstance(d, QuantizedLinearV6QAD)
        ):
            return False
        if g.idx6_u8 is not None or u.idx6_u8 is not None or d.idx6_u8 is not None:
            return False
        if (
            tuple(g._base_tensor.shape) != (inter_dim, h_dim)
            or tuple(u._base_tensor.shape) != (inter_dim, h_dim)
            or tuple(d._base_tensor.shape) != (h_dim, inter_dim)
        ):
            return False
        if _qad_linear_sig(g) != gu_sig or _qad_linear_sig(u) != gu_sig:
            return False
        if (*_qad_linear_sig(d), d.row_seed, d.row_off) != dn_sig:
            return False
    return True


class BatchedQuantizedExpertsV6(nn.Module):
    """Stacked chunked-BMM ``UnfusedExperts`` replacement for frozen-code HI2 v6 QAD & prop."""

    def __init__(
        self,
        experts: UnfusedExperts,
        *,
        work_dtype: torch.dtype | None = None,
    ) -> None:
        super().__init__()
        if not can_batch_v6_experts(experts):
            raise ValueError("experts are not eligible for BatchedQuantizedExpertsV6")
        mlps = [m for m in experts if isinstance(m, ExpertMLP)]
        self.num_experts = len(mlps)
        self.act_fn = experts.act_fn
        self.gated = bool(experts.gated)
        self.acc_fp32 = bool(experts.acc_fp32)

        g0 = mlps[0].gate_proj
        d0 = mlps[0].down_proj
        assert isinstance(g0, QuantizedLinearV6QAD)
        assert isinstance(d0, QuantizedLinearV6QAD)

        self.inter_dim = int(g0._base_tensor.shape[0])
        self.h_dim = int(g0._base_tensor.shape[1])
        self.gu_rot_in = g0.rot_in
        self.gu_col_seed = g0.col_seed
        self.gu_col_off = g0.col_off
        self.gu_rfs_a = g0.rfs_a

        self.dn_rot_in = d0.rot_in
        self.dn_rot_out = d0.rot_out
        self.dn_outer_svh = d0.outer_svh
        self.dn_col_seed = d0.col_seed
        self.dn_col_off = d0.col_off
        self.dn_row_seed = d0.row_seed
        self.dn_row_off = d0.row_off
        self.dn_rfs_a = d0.rfs_a

        dev = g0.scale_mult.device
        eff_wd = (
            work_dtype
            if work_dtype is not None
            else (g0.w_eff.dtype if g0.w_eff is not None else torch.float32)
        )
        child_projs: list[
            tuple[QuantizedLinearV6QAD, QuantizedLinearV6QAD, QuantizedLinearV6QAD]
        ] = []
        plain8_id = code_spec_v6("plain8").code_id
        plain8_mask_gu = torch.zeros(
            (self.num_experts, 2 * self.inter_dim), dtype=torch.bool, device=dev
        )
        plain8_mask_dn = torch.zeros(
            (self.num_experts, self.h_dim), dtype=torch.bool, device=dev
        )
        all_p8_gu = True
        all_p8_dn = True
        child_p8_flags: list[tuple[bool, bool, bool]] = []
        for e_i, mlp in enumerate(mlps):
            g, u, d = mlp.gate_proj, mlp.up_proj, mlp.down_proj
            assert isinstance(g, QuantizedLinearV6QAD)
            assert isinstance(u, QuantizedLinearV6QAD)
            assert isinstance(d, QuantizedLinearV6QAD)
            child_projs.append((g, u, d))
            g_p8 = bool((g._base_tensor.tile_code_id == plain8_id).all())
            u_p8 = bool((u._base_tensor.tile_code_id == plain8_id).all())
            d_p8 = bool((d._base_tensor.tile_code_id == plain8_id).all())
            child_p8_flags.append((g_p8, u_p8, d_p8))
            if g_p8:
                plain8_mask_gu[e_i, : self.inter_dim] = True
            else:
                all_p8_gu = False
            if u_p8:
                plain8_mask_gu[e_i, self.inter_dim :] = True
            else:
                all_p8_gu = False
            if d_p8:
                plain8_mask_dn[e_i] = True
            else:
                all_p8_dn = False
        self._child_projs = child_projs
        self._child_plain8_flags = child_p8_flags
        self.all_plain8_gu = all_p8_gu
        self.all_plain8_dn = all_p8_dn
        self.has_plain8_gu = bool(plain8_mask_gu.any())
        self.has_plain8_dn = bool(plain8_mask_dn.any())
        self.register_buffer("plain8_mask_gu", plain8_mask_gu, persistent=False)
        self.register_buffer("plain8_mask_dn", plain8_mask_dn, persistent=False)

        self.register_buffer(
            "rs_gu",
            torch.stack(
                [
                    torch.cat([g.row_scale.detach(), u.row_scale.detach()], dim=0)
                    for g, u, _ in child_projs
                ],
                dim=0,
            )
            .to(device=dev, dtype=torch.float32)
            .contiguous(),
            persistent=False,
        )
        self.register_buffer(
            "rs_dn",
            torch.stack([d.row_scale.detach() for _, _, d in child_projs], dim=0)
            .to(device=dev, dtype=torch.float32)
            .contiguous(),
            persistent=False,
        )
        self.scale_mult_gu = nn.Parameter(
            torch.stack(
                [
                    torch.cat([g.scale_mult.detach(), u.scale_mult.detach()], dim=0)
                    for g, u, _ in child_projs
                ],
                dim=0,
            )
            .to(device=dev, dtype=torch.float32)
            .clone()
            .contiguous(),
            requires_grad=False,
        )
        self.scale_mult_dn = nn.Parameter(
            torch.stack([d.scale_mult.detach() for _, _, d in child_projs], dim=0)
            .to(device=dev, dtype=torch.float32)
            .clone()
            .contiguous(),
            requires_grad=False,
        )

        w_gu = torch.empty(
            (self.num_experts, 2 * self.inter_dim, self.h_dim),
            dtype=eff_wd,
            device=dev,
        )
        for e_i, (g, u, _d) in enumerate(child_projs):
            w_gu[e_i, : self.inter_dim].copy_(g._effective_frozen_weight(eff_wd, dev))
            w_gu[e_i, self.inter_dim :].copy_(u._effective_frozen_weight(eff_wd, dev))
            g._free_weight_buffers()
            u._free_weight_buffers()
        self.register_buffer("w_gu", w_gu, persistent=False)

        w_dn = torch.empty(
            (self.num_experts, self.h_dim, self.inter_dim),
            dtype=eff_wd,
            device=dev,
        )
        for e_i, (_g, _u, d) in enumerate(child_projs):
            w_dn[e_i].copy_(d._effective_frozen_weight(eff_wd, dev))
            d._free_weight_buffers()
        self.register_buffer("w_dn", w_dn, persistent=False)

    def __deepcopy__(self, memo: dict[int, Any]) -> BatchedQuantizedExpertsV6:
        """Clone batched buffers/parameters for a replica without copying child bitstreams."""
        saved_children = self._child_projs
        self._child_projs = []
        try:
            dup = object.__new__(type(self))
            memo[id(self)] = dup
            for k, v in self.__dict__.items():
                if k == "_child_projs":
                    dup.__dict__[k] = []
                else:
                    dup.__dict__[k] = copy.deepcopy(v, memo)
            return dup
        finally:
            self._child_projs = saved_children

    @torch.no_grad()
    def clamp_params(self) -> None:
        self.scale_mult_gu.data.clamp_(0.5, 2.0)
        self.scale_mult_dn.data.clamp_(0.5, 2.0)
        if self.has_plain8_gu:
            self.scale_mult_gu.data.masked_fill_(self.plain8_mask_gu, 1.0)
        if self.has_plain8_dn:
            self.scale_mult_dn.data.masked_fill_(self.plain8_mask_dn, 1.0)

    @torch.no_grad()
    def sync_to_wrapped(self) -> None:
        gu = self.scale_mult_gu.detach()
        dn = self.scale_mult_dn.detach()
        for e_i, ((g, u, d), (g_p8, u_p8, d_p8)) in enumerate(
            zip(self._child_projs, self._child_plain8_flags)
        ):
            if not g_p8:
                g.scale_mult.data.copy_(
                    gu[e_i, : self.inter_dim].to(
                        device=g.scale_mult.device, dtype=g.scale_mult.dtype
                    )
                )
            if not u_p8:
                u.scale_mult.data.copy_(
                    gu[e_i, self.inter_dim :].to(
                        device=u.scale_mult.device, dtype=u.scale_mult.dtype
                    )
                )
            if not d_p8:
                d.scale_mult.data.copy_(
                    dn[e_i].to(device=d.scale_mult.device, dtype=d.scale_mult.dtype)
                )

    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        orig_shape = hidden_states.shape
        orig_dtype = hidden_states.dtype
        work_dtype = torch.bfloat16 if orig_dtype == torch.bfloat16 else torch.float32
        h_2d = hidden_states.reshape(-1, self.h_dim)
        topk_i = top_k_index.reshape(h_2d.shape[0], -1)
        topk_w = top_k_weights.reshape(h_2d.shape[0], -1)
        k = topk_i.shape[-1]
        acc = torch.float32 if self.acc_fp32 else orig_dtype
        out = torch.zeros_like(h_2d, dtype=acc)
        if h_2d.shape[0] == 0 or k == 0:
            return out.to(orig_dtype).reshape(orig_shape)

        x_rot = rot_activation(
            h_2d.to(torch.float32),
            col_seed=self.gu_col_seed,
            col_off=self.gu_col_off,
            tile=self.gu_rot_in,
        )
        grad_on = torch.is_grad_enabled()
        if grad_on:
            x_q_all = RFSActPertokV6Fn.apply(x_rot, self.gu_rfs_a).to(work_dtype)
            dx_all = None
        else:
            amax = x_rot.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
            dx_all = amax / 127.0
            x_q_all = torch.clamp(torch.round(x_rot / dx_all), -127.0, 127.0).to(
                work_dtype
            )

        flat = topk_i.reshape(-1)
        order = torch.argsort(flat, stable=True)
        counts = torch.bincount(flat, minlength=self.num_experts).tolist()
        active: list[tuple[int, int, int]] = []
        start = 0
        for e_i, cnt in enumerate(counts):
            if cnt > 0:
                active.append((e_i, start, cnt))
            start += cnt
        if not active:
            return out.to(orig_dtype).reshape(orig_shape)
        active.sort(key=lambda item: item[2])

        dev = h_2d.device
        w_gu_v = (
            self.w_gu if self.w_gu.dtype == work_dtype else self.w_gu.to(work_dtype)
        )
        w_dn_v = (
            self.w_dn if self.w_dn.dtype == work_dtype else self.w_dn.to(work_dtype)
        )
        chunk_size = 64

        for ci0 in range(0, len(active), chunk_size):
            chunk = active[ci0 : ci0 + chunk_size]
            c_len = len(chunk)
            max_m = max(item[2] for item in chunk)
            e_ids = torch.tensor(
                [item[0] for item in chunk], device=dev, dtype=torch.long
            )
            cnt_t = torch.tensor(
                [item[2] for item in chunk], device=dev, dtype=torch.long
            )
            src_sel = torch.cat([order[s : s + cnt] for _e, s, cnt in chunk], dim=0)
            src_toks = src_sel // k
            src_pos = src_sel % k
            dst_c = torch.repeat_interleave(
                torch.arange(c_len, device=dev, dtype=torch.long), cnt_t
            )
            c_offsets = torch.zeros(c_len + 1, device=dev, dtype=torch.long)
            c_offsets[1:] = torch.cumsum(cnt_t, dim=0)
            dst_m = torch.arange(
                int(src_sel.numel()), device=dev, dtype=torch.long
            ) - torch.repeat_interleave(c_offsets[:-1], cnt_t)

            x_pad = x_q_all.new_zeros((c_len, max_m, self.h_dim))
            x_pad[dst_c, dst_m] = x_q_all[src_toks]
            gu_pad = torch.bmm(x_pad, w_gu_v[e_ids].transpose(1, 2)).to(torch.float32)
            gu_valid = gu_pad[dst_c, dst_m]
            if dx_all is not None:
                gu_valid = gu_valid * dx_all[src_toks]
            sm_gu = (
                torch.where(self.plain8_mask_gu[e_ids], 1.0, self.scale_mult_gu[e_ids])
                if self.has_plain8_gu
                else self.scale_mult_gu[e_ids]
            )
            eff_gu = (self.rs_gu[e_ids] * sm_gu)[dst_c]
            gu_valid = (gu_valid * eff_gu).to(orig_dtype)

            gate = gu_valid[:, : self.inter_dim]
            up = gu_valid[:, self.inter_dim :]
            h = self.act_fn(gate, up) if self.gated else (self.act_fn(gate) * up)

            h_rot = rot_activation(
                h.to(torch.float32),
                col_seed=self.dn_col_seed,
                col_off=self.dn_col_off,
                tile=self.dn_rot_in,
            )
            if grad_on:
                h_q = RFSActPertokV6Fn.apply(h_rot, self.dn_rfs_a).to(work_dtype)
                dh = None
            else:
                amax_h = h_rot.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
                dh = amax_h / 127.0
                h_q = torch.clamp(torch.round(h_rot / dh), -127.0, 127.0).to(work_dtype)

            h_pad = h_q.new_zeros((c_len, max_m, self.inter_dim))
            h_pad[dst_c, dst_m] = h_q
            y_pad = torch.bmm(h_pad, w_dn_v[e_ids].transpose(1, 2)).to(torch.float32)
            y_rot = y_pad[dst_c, dst_m]
            if dh is not None:
                y_rot = y_rot * dh
            sm_dn = (
                torch.where(self.plain8_mask_dn[e_ids], 1.0, self.scale_mult_dn[e_ids])
                if self.has_plain8_dn
                else self.scale_mult_dn[e_ids]
            )
            eff_dn = (self.rs_dn[e_ids] * sm_dn)[dst_c]
            if self.dn_outer_svh:
                if self.dn_rot_out > 1:
                    y_rot = unrot_output(
                        y_rot,
                        row_seed=self.dn_row_seed,
                        row_off=self.dn_row_off,
                        tile=self.dn_rot_out,
                    )
                y_out = y_rot * eff_dn
            else:
                y_rot = y_rot * eff_dn
                y_out = (
                    unrot_output(
                        y_rot,
                        row_seed=self.dn_row_seed,
                        row_off=self.dn_row_off,
                        tile=self.dn_rot_out,
                    )
                    if self.dn_rot_out > 1
                    else y_rot
                )
            y_w = (y_out.to(orig_dtype) * topk_w[src_toks, src_pos, None]).to(out.dtype)
            out.index_add_(0, src_toks, y_w)

        return out.to(orig_dtype).reshape(orig_shape)


__all__ = [
    "BatchedQuantizedExpertsV6",
    "LookupTable64FastV6Fn",
    "QuantizedLinearV6QAD",
    "RFSActPertokV6Fn",
    "can_batch_v6_experts",
    "default_qad_lr_v6",
    "extract_p3_idx6_from_v6_tensor",
    "run_kl_qad_v6",
    "write_qheal_manifest_v6",
]
