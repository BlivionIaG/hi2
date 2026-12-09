#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Clean Part B2 LFM3-1.7B evaluation on top of the winning b2_2p0_gptaq_a8 PTQ stack.

Drops the regressive sink_revsmooth / rot256 / magr / trainable-clip_ratio / trainable-suh
components and runs clean A8-in-the-loop RFS-Act QAD + fast striped CB3 LUT optimization:
- c1_2p0_b2_tri_qad:     2.01 bpw u24_tri_k2 + b2 PTQ + clean A8 RFS-Act QAD
- c2_2p0_b2_p3sum_qad:   2.01 bpw u24_p3sum_k2 + b2 PTQ + clean A8 RFS-Act QAD
- c4_2p44_b2_mixed_qad:  2.44 bpw mixed + b2 PTQ + clean A8 RFS-Act QAD
- c5_3p0_b2_p3sum_qad:   3.01 bpw u24_p3sum_k3 + b2 PTQ + clean A8 RFS-Act QAD
"""

from __future__ import annotations

import argparse
import ctypes
import gc
import json
import math
import time
from pathlib import Path

import eval_lfm3_partb_a8_qad as pb
import eval_lfm3_v5_vs_v6 as base
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

OUT_JSON = Path("/home/chenco_adm/w4a8_runs/hi2v6-lfm3/lfm3_partb2_clean_results.json")


class RFSActPertokCleanFn(torch.autograd.Function):
    """Per-token symmetric int8 quantization (fixed clip_ratio=1.0) with RFS-Act backward."""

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


class LookupTable64FastFn(torch.autograd.Function):
    """Differentiable SGPR 64-entry LUT with 256-stripe backward reduction."""

    @staticmethod
    def forward(
        ctx,
        cb3_a_pos: torch.Tensor,
        cb3_b_pos: torch.Tensor,
        idx6_u8: torch.Tensor,
        f1_s_i8: torch.Tensor | None,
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
        if f1_s_i8 is not None and delta > 0.0:
            w_c = w_c + f1_s_i8.to(torch.float32) * delta
        ctx.save_for_backward(idx6_u8)
        return w_c.clamp(-127.0, 127.0).to(torch.bfloat16)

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
        return g_a_pos, g_b_pos, None, None, None, None, None, None, None


class QuantizedLinearClean(nn.Module):
    """Clean b2 linear module (outer_svh=True, rot_in=128, no suh/perm/clip_ratio)."""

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
        self.rfs_a = rfs_a
        self.a8_pertok = True

        if idx6_u8 is not None:
            self.register_buffer("idx6_u8", idx6_u8.contiguous(), persistent=False)
            if f1_s_i8 is not None:
                self.register_buffer("f1_s_i8", f1_s_i8.contiguous(), persistent=False)
            else:
                self.f1_s_i8 = None
            self.p3_delta = float(p3_delta)
            init_a = torch.tensor(
                pb.DEFAULT_CB3_A[4:], dtype=torch.float32, device=q_i8.device
            )
            init_b = torch.tensor(
                pb.DEFAULT_CB3_B[4:], dtype=torch.float32, device=q_i8.device
            )
            self.cb3_a_pos = nn.Parameter(init_a.clone(), requires_grad=False)
            self.cb3_b_pos = nn.Parameter(init_b.clone(), requires_grad=False)
            self.register_buffer(
                "a_lo", (init_a - 4.0).clamp(min=1.0), persistent=False
            )
            self.register_buffer(
                "a_hi", (init_a + 4.0).clamp(max=42.0), persistent=False
            )
            self.register_buffer(
                "b_lo", (init_b - 4.0).clamp(min=1.0), persistent=False
            )
            self.register_buffer(
                "b_hi", (init_b + 4.0).clamp(max=25.0), persistent=False
            )
        else:
            self.idx6_u8 = None
            self.f1_s_i8 = None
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
        a_pos_i = torch.round(self.cb3_a_pos.clamp(self.a_lo, self.a_hi)).to(
            torch.int32
        )
        b_pos_i = torch.round(self.cb3_b_pos.clamp(self.b_lo, self.b_hi)).to(
            torch.int32
        )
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
            w_bf16 = LookupTable64FastFn.apply(
                self.cb3_a_pos,
                self.cb3_b_pos,
                self.idx6_u8,
                self.f1_s_i8,
                self.p3_delta,
                self.a_lo,
                self.a_hi,
                self.b_lo,
                self.b_hi,
            )
        else:
            w_bf16 = (
                self._q_i8_bf16
                if self._q_i8_bf16 is not None
                else self.q_i8.to(torch.bfloat16)
            )

        if self.a8_pertok:
            if torch.is_grad_enabled():
                x_q = RFSActPertokCleanFn.apply(x_rot, self.rfs_a)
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


def get_clean_arm_cfg(arm_name: str) -> dict[str, object]:
    if arm_name == "c1_2p0_b2_tri_qad":
        return {"plan": "2.0", "use_p3": False}
    if arm_name == "c2_2p0_b2_p3sum_qad":
        return {"plan": "2.0", "use_p3": True}
    if arm_name == "c4_2p44_b2_mixed_qad":
        return {"plan": "mixed_2.5", "use_p3": True}
    if arm_name == "c5_3p0_b2_p3sum_qad":
        return {"plan": "3.0", "use_p3": True}
    raise ValueError(f"Unknown clean Part B2 arm: {arm_name}")


def run_clean_arm(
    arm_name: str,
    lib: ctypes.CDLL,
    mode_stds: dict[int, float],
    cal_ids: torch.Tensor,
    eval_ids: torch.Tensor,
    wiki_ids: torch.Tensor,
    qad_seqs: torch.Tensor,
    bf16_eval_logits_cpu: torch.Tensor,
    h128: torch.Tensor,
    d_in_cache: dict[int, torch.Tensor],
    d_out_cache: dict[int, torch.Tensor],
) -> dict[str, object]:
    cfg = get_clean_arm_cfg(arm_name)
    plan_tag = str(cfg["plan"])
    use_p3 = bool(cfg["use_p3"])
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

    q_modules: list[QuantizedLinearClean] = []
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
                _ = base._layer_forward_lfm3(
                    layer, cal_hs_quant[sl].cuda(), pos_ids, pos_emb, mask
                )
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
                mid = pb.select_mode_id(plan_tag, use_p3, li, pname)

                if gk not in group_hess_cache:
                    H_acc = torch.zeros(
                        (K_in, K_in), dtype=torch.float64, device=d_i.device
                    )
                    G_acc = torch.zeros(
                        (K_in, K_in), dtype=torch.float64, device=d_i.device
                    )
                    for bi in range(n_cal_batches):
                        xq = x_q_buf[gk][bi].cuda().float()
                        xq_rot = pb.rot_right_blk(xq, d_i, h128, None).reshape(-1, K_in)
                        ax = xq_rot.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
                        dx = ax / 127.0
                        xq_a8 = (
                            torch.clamp(torch.round(xq_rot / dx), -127.0, 127.0) * dx
                        )
                        xa_w = xq_a8.to(torch.float64)
                        H_acc += xa_w.T @ xa_w

                        xc = x_c_buf[gk][bi].cuda().float()
                        xc_rot = pb.rot_right_blk(xc, d_i, h128, None).reshape(-1, K_in)
                        G_acc += xc_rot.to(torch.float64).T @ xa_w
                    group_hess_cache[gk] = (H_acc, G_acc)
                H_acc, G_acc = group_hess_cache[gk]

                keep_idx = mid in (9, 10)
                p3_delta = float(pb.PARTB_MODE_SPECS[mid]["delta"])
                q_i8, rscale, idx6_u8, f1_s_i8 = pb.solve_partb_v6_ldlq(
                    lib=lib,
                    mode_id=mid,
                    sigma_c=mode_stds[mid],
                    W_hf=mod.weight,
                    H_q_rot_64=H_acc,
                    G_cq_rot_64=G_acc,
                    h_in=h128,
                    h_out=h128,
                    d_in=d_i,
                    d_out=d_o,
                    rot_out=rot_out_v,
                    suh=None,
                    perm=None,
                    outer_svh=True,
                    use_gptaq=True,
                    use_magr=False,
                    keep_p3_idx=keep_idx,
                )
                bpw_v = float(pb.PARTB_MODE_SPECS[mid]["bpw"])
                w_num = q_i8.numel()
                quant_weights_total += w_num
                quant_bits_total += int(round(w_num * bpw_v)) + q_i8.shape[0] * 32
                wrap = QuantizedLinearClean(
                    q_i8=q_i8,
                    row_scale=rscale,
                    d_in=d_i,
                    d_out=d_o if rot_out_v == 128 else None,
                    h_in=h128,
                    h_out=h128,
                    rot_out=rot_out_v,
                    rfs_a=0.06,
                    idx6_u8=idx6_u8,
                    f1_s_i8=f1_s_i8,
                    p3_delta=p3_delta,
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

    # Pre-QAD A8 pertok evaluation
    for qm in q_modules:
        qm.prepare_eval_cache(a8=True)
    ptq_a8_metrics = base.evaluate_model(
        model, wiki_ids, eval_ids, bf16_eval_logits_cpu
    )
    for qm in q_modules:
        qm.clear_eval_cache()
    print(f"[PTQ-A8] arm={arm_name} {json.dumps(ptq_a8_metrics)}")

    # Clean A8-in-the-loop RFS-Act Mixed-Domain KL QAD (scale_mult + norm @ 5e-4, cb3 @ 1e-2)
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
        with torch.no_grad():
            for qm in q_modules:
                qm.scale_mult.data.clamp_(0.5, 2.0)
                if (
                    qm.cb3_a_pos is not None
                    and qm.a_lo is not None
                    and qm.a_hi is not None
                ):
                    qm.cb3_a_pos.data.clamp_(qm.a_lo, qm.a_hi)
                if (
                    qm.cb3_b_pos is not None
                    and qm.b_lo is not None
                    and qm.b_hi is not None
                ):
                    qm.cb3_b_pos.data.clamp_(qm.b_lo, qm.b_hi)
        sched.step()
        win_kl += float(loss.item())
        if (st + 1) % 16 == 0:
            print(
                f"[qad-clean] arm={arm_name} steps={st - 15:3d}..{st:3d} mean_kl={win_kl / 16.0:.6f}"
            )
            win_kl = 0.0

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

    for qm in q_modules:
        qm.prepare_eval_cache(a8=False)
    a16_metrics = base.evaluate_model(model, wiki_ids, eval_ids, bf16_eval_logits_cpu)
    for qm in q_modules:
        qm.clear_eval_cache()

    res: dict[str, object] = {
        "arm": arm_name,
        "eff_linear_bpw": round(eff_bpw, 4),
        "est_total_gib": round(est_total_gib, 3),
        "quant_s": round(t_quant, 2),
        "qad_s": round(t_qad, 2),
        "total_s": round(time.time() - t0, 2),
        "ptq_a8_pertok": ptq_a8_metrics,
        "a8_pertok": a8_metrics,
        "a16": a16_metrics,
    }
    del model
    gc.collect()
    torch.cuda.empty_cache()
    print(f"[RESULT-PARTB2] {json.dumps(res)}")
    return res


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arms", nargs="*", default=[])
    parser.add_argument(
        "--bf16-logits",
        type=str,
        default="/home/chenco_adm/w4a8_runs/hi2v6-lfm3/bf16_eval_logits.pt",
    )
    parser.add_argument("--out-json", type=str, default=str(OUT_JSON))
    args = parser.parse_args()

    out_path = Path(args.out_json)
    logits_path = Path(args.bf16_logits)
    assert logits_path.exists(), f"Missing precomputed BF16 logits: {logits_path}"

    tok = AutoTokenizer.from_pretrained(base.MODEL_DIR, use_fast=True)
    cal_ids, eval_ids, wiki_ids = base.load_datasets(tok)
    bf16_eval_logits = torch.load(logits_path, map_location="cpu", weights_only=True)
    qad_seqs = pb.load_disjoint_qad_seqs(tok, n_seqs=256, seq_len=512)

    lib = pb.load_hip_lib_partb()
    mode_stds = pb.estimate_partb_mode_stds()
    dev = torch.device("cuda:0")
    h128 = pb.build_h_blk(128, dev, torch.float32)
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
        res = run_clean_arm(
            arm_name=arm,
            lib=lib,
            mode_stds=mode_stds,
            cal_ids=cal_ids,
            eval_ids=eval_ids,
            wiki_ids=wiki_ids,
            qad_seqs=qad_seqs,
            bf16_eval_logits_cpu=bf16_eval_logits,
            h128=h128,
            d_in_cache=d_in_cache,
            d_out_cache=d_out_cache,
        )
        data["arms"].append(res)
        out_path.write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    main()
