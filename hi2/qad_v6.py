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

import math
from pathlib import Path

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
        self.register_buffer("q_i8", q_i8, persistent=False)
        if t.blk_scale is not None:
            self.register_buffer(
                "blk_scale",
                t.blk_scale.to(device=dev, dtype=torch.float32),
                persistent=False,
            )
        else:
            self.blk_scale = None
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
        else:
            w_q = self.q_i8.to(work_dtype)
        if self.blk_scale is not None:
            r_w, k_w = w_q.shape
            n_bk = int(self.blk_scale.shape[1])
            bk = k_w // n_bk
            w_q = (
                w_q.reshape(r_w, n_bk, bk) * self.blk_scale.to(work_dtype)[:, :, None]
            ).reshape(r_w, k_w)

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
    log=print,
) -> dict:
    """Run non-destructive ``A8 pertok`` ``RFS-Act`` KL distillation on wrapped modules."""
    if not calib_batches or steps <= 0 or not q_modules:
        return {"ran": False, "steps": 0}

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
            t_logp = F.log_softmax(t_logits, dim=-1)
        s_out = student(inp, use_cache=False)
        s_logits = (s_out.logits if hasattr(s_out, "logits") else s_out)[
            :, :-1, :
        ].float()
        s_logp = F.log_softmax(s_logits, dim=-1)
        loss = F.kl_div(s_logp, t_logp, log_target=True, reduction="batchmean") / max(
            s_logits.shape[1], 1
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(all_params, 1.0)
        opt.step()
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


__all__ = [
    "LookupTable64FastV6Fn",
    "QuantizedLinearV6QAD",
    "RFSActPertokV6Fn",
    "default_qad_lr_v6",
    "extract_p3_idx6_from_v6_tensor",
    "run_kl_qad_v6",
    "write_qheal_manifest_v6",
]
