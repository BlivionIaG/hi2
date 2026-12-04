# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the hi2 project
"""Native Streaming Layer-wise QAD for HI2 v4.1 (including fused 3-D MoE).

Unlike :func:`hi2.qad_v4.qad_layerwise_v4` (which holds the full model and all
``HI2V4Tensor`` dictionaries in host RAM at once), this module streams one
decoder layer at a time in native checkpoint dtype, captures teacher outputs in
exact BF16/FP16 precision, shards routed MoE experts across all available GPUs
via :class:`FakeQuantFusedExpertsV4`, trains v4.1 STE latents, row scales,
codebooks, and ``col_scale`` smoothing, and writes updated safetensors into
``workdir/qad_encoded``.
"""

from __future__ import annotations

import contextlib
import gc
import math
import os
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import Any

import regex as re
import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file
from torch import nn

from .checkpoint import _read_json, make_resolver
from .executor import Executor, activate
from .format_v4 import (
    SEED_COL,
    TILE,
    HI2V4Tensor,
    assemble_v4,
    build_stack_v4,
    effective_codebook_fp16,
    from_tensors_v4,
    split_stack_v4,
    tensor_bpw_v4,
    tensor_nbytes_v4,
    to_tensors_v4,
    unpack_codes_v4,
)
from .layerwise import find_layers
from .model_loader import (
    build_meta_model,
    materialize_module_from_safetensors,
    read_config_dict,
    release_module_to_meta,
    resolve_torch_dtype,
)
from .moe import (
    ClampedSwiGLU,
    is_fused_experts,
    is_gated_activation,
)
from .pinned import PinnedWindow, module_to_device
from .qad import QadConfig, _nmse, _out, _sample_batches, split_indices
from .qad_v4 import (
    CODEBOOK_MAX,
    COL_SCALE_MAX,
    COL_SCALE_MIN,
    FP16_MAX,
    FakeQuantLinearV4,
    ScaleLinearV4,
    V4QadOptions,
    _GroupV4,
    _max_scale_mult,
    _ste,
    v41_default_options,
)
from .runtime import atomic_json
from .transform import _col_signs, hadamard

_HI2_STACK_KEY_RE = re.compile(
    r"^(?P<pre>.+\.mlp\.experts)\.(?P<grp>gate_up|down)\.hi2v4_(?P<fld>\w+)$"
)
_HI2_SINGLE_KEY_RE = re.compile(r"^(?P<base>.+)\.hi2v4_(?P<fld>\w+)$")


def _rot_1d_diff(
    x: torch.Tensor,
    col_scale: torch.Tensor | None,
    h128: torch.Tensor,
    dr: torch.Tensor,
) -> torch.Tensor:
    """Differentiable 1D FWHT-128 activation rotation ``(x / col_scale) D_R H_128``."""
    xf = x.float()
    if col_scale is not None:
        xf = xf / col_scale.clamp_min(1e-12)
    ct = xf.shape[-1] // TILE
    z = xf.reshape(*xf.shape[:-1], ct, TILE) * dr
    return torch.matmul(z, h128).reshape(xf.shape)


class _PartV4(nn.Module):
    """Differentiable stored-domain HI2 v4.1 projection for one expert part."""

    def __init__(
        self,
        t0: HI2V4Tensor,
        *,
        ste_latents: bool,
        v4_opts: V4QadOptions,
        shared_cs_owner: _PartV4 | None = None,
        dev: torch.device | None = None,
    ):
        super().__init__()
        r, k = t0.shape
        if k % TILE:
            raise ValueError(f"K={k} must be a multiple of {TILE}")
        self.shape = (r, k)
        self.codebook = t0.codebook
        self.col_seed = int(t0.col_seed)
        self.col_off = int(t0.col_off)
        self.ste_latents = bool(ste_latents)
        self.train_codebook = bool(v4_opts.train_codebook)
        self.train_col_scale = (
            False if shared_cs_owner is not None else bool(v4_opts.train_col_scale)
        )
        self._has_init_cbt = t0.codebook_tables is not None
        self._orig_qt = t0
        self._cs_owner: list[_PartV4] = (
            [shared_cs_owner] if shared_cs_owner is not None else []
        )

        cs = t0.col_scale
        self.has_scale = (
            False
            if shared_cs_owner is not None
            else ((cs is not None) or self.train_col_scale)
        )
        if self.has_scale:
            base_cs = (
                cs.clone().to(torch.float16)
                if cs is not None
                else torch.ones(k, dtype=torch.float16)
            )
            self.register_buffer("col_scale", base_cs)
            self.cs_mult: nn.Parameter | None = (
                nn.Parameter(torch.ones(k, dtype=torch.float32))
                if self.train_col_scale
                else None
            )
        else:
            self.register_buffer("col_scale", torch.ones(0, dtype=torch.float16))
            self.cs_mult = None

        nb = t0.row_nbits.to(torch.int64)
        self.register_buffer("row_nbits", t0.row_nbits.clone())
        groups: list[_GroupV4] = []
        calc_dev = (
            dev
            if (ste_latents and dev is not None and dev.type == "cuda")
            else torch.device("cpu")
        )
        v = (
            torch.zeros(r, k, dtype=torch.float32, device=calc_dev)
            if ste_latents
            else None
        )
        for gi, nbits in enumerate(sorted(set(nb.tolist()))):
            rows = (nb == nbits).nonzero().flatten()
            if rows.numel() == 0:
                continue
            cb_init = effective_codebook_fp16(t0, nbits)
            grp = _GroupV4(
                rows,
                nbits,
                cb_init,
                t0.row_scale[rows],
                train_codebook=self.train_codebook,
            )
            groups.append(grp)
            wr = (k * nbits) // 32
            widx = t0.code_off[rows].to(torch.int64).unsqueeze(1) + torch.arange(wr)
            packed = t0.codes[widx].contiguous()
            if v is not None:
                if calc_dev.type == "cuda":
                    codes = unpack_codes_v4(packed.to(calc_dev), nbits)
                    v[rows.to(calc_dev)] = (
                        grp.base_scale.to(calc_dev).unsqueeze(-1)
                        * grp.cb.to(calc_dev)[codes]
                    )
                else:
                    codes = unpack_codes_v4(packed, nbits)
                    v[rows] = grp.base_scale.unsqueeze(-1) * grp.cb[codes]
            else:
                self.register_buffer(f"packed_{gi}", packed)

        self.groups = nn.ModuleList(groups)
        perm = torch.cat([g.rows for g in groups])
        self.register_buffer("inv_perm", torch.argsort(perm))

        if ste_latents:
            assert v is not None
            unit_row = torch.ones(r, 1, dtype=torch.float32, device=calc_dev)
            for g in groups:
                cb_d = g.cb.to(calc_dev)
                mean_step = (cb_d[1:] - cb_d[:-1]).mean()
                u = g.base_scale.to(calc_dev).unsqueeze(-1) * mean_step
                unit_row[g.rows.to(calc_dev)] = torch.where(
                    u > 0, u, torch.ones_like(u)
                )
            self.register_buffer("unit", unit_row)
            self.latent: nn.Parameter | None = nn.Parameter((v / unit_row).contiguous())
        else:
            self.register_buffer("unit", torch.ones(0, dtype=torch.float32))
            self.latent = None

    def param_groups(
        self,
    ) -> tuple[
        list[nn.Parameter], list[nn.Parameter], list[nn.Parameter], list[nn.Parameter]
    ]:
        lat = [self.latent] if self.latent is not None else []
        scales: list[nn.Parameter] = []
        cbs: list[nn.Parameter] = []
        css: list[nn.Parameter] = []
        for g in self.groups:
            scales.append(g.scale_mult)
            if g.cb_param is not None:
                cbs.append(g.cb_param)
        if self.cs_mult is not None:
            css.append(self.cs_mult)
        return lat, scales, cbs, css

    def col_scale_fp16_and_ste(
        self, grad: bool
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        if self._cs_owner:
            return self._cs_owner[0].col_scale_fp16_and_ste(grad)
        if not self.has_scale:
            return None, None
        base = self.col_scale.float()
        if self.cs_mult is None:
            return base, base
        cs_c = (base * self.cs_mult).clamp(COL_SCALE_MIN, COL_SCALE_MAX)
        cs_q = cs_c.detach().to(torch.float16).float()
        cs_h = _ste(cs_q, cs_c) if grad else cs_q
        return cs_q, cs_h

    @torch.no_grad()
    def project(self) -> None:
        for g in self.groups:
            g.project()
        if self.cs_mult is not None:
            base = self.col_scale.float().clamp_min(1e-12)
            self.cs_mult.clamp_(COL_SCALE_MIN / base, COL_SCALE_MAX / base)

    def _eval_group(
        self, gi: int, g: _GroupV4, grad: bool
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        sc_q, sc_h = g.scale_fp16_and_ste(grad)
        cb_q, cb_h = g.codebook_fp16_and_ste(grad)
        if self.latent is not None:
            bounds = 0.5 * (cb_q[:-1] + cb_q[1:])
            v = self.latent[g.rows] * self.unit[g.rows]
            if not grad:
                v = v.detach()
            zero = sc_q == 0
            safe_sc = torch.where(zero, torch.ones_like(sc_h), sc_h)
            z = v / safe_sc.unsqueeze(-1)
            with torch.no_grad():
                q = torch.bucketize(z.detach(), bounds)
                q = torch.where(zero.unsqueeze(-1), torch.zeros_like(q), q)
                val = (sc_q.unsqueeze(-1) * cb_q[q]).to(torch.float16).float()
            if grad:
                zc = z.clamp(float(cb_q[0]), float(cb_q[-1]))
                cb_ste = cb_h[q] + (zc - zc.detach())
                y = sc_h.unsqueeze(-1) * cb_ste
                val = _ste(val, y)
            return val, q, sc_q.to(torch.float16), cb_q.to(torch.float16)

        q = unpack_codes_v4(getattr(self, f"packed_{gi}"), g.nbits)
        with torch.no_grad():
            val = (sc_q.unsqueeze(-1) * cb_q[q]).to(torch.float16).float()
        if grad:
            y = sc_h.unsqueeze(-1) * cb_h[q]
            val = _ste(val, y)
        return val, q, sc_q.to(torch.float16), cb_q.to(torch.float16)

    def stored_weight(self, grad: bool = True) -> torch.Tensor:
        parts = [self._eval_group(gi, g, grad)[0] for gi, g in enumerate(self.groups)]
        return torch.cat(parts)[self.inv_perm]

    @torch.no_grad()
    def export(self, force_orig: bool = False) -> HI2V4Tensor:
        if force_orig:
            has_cs = self._cs_owner[0].has_scale if self._cs_owner else self.has_scale
            if has_cs and self._orig_qt.col_scale is None:
                return replace(
                    self._orig_qt,
                    col_scale=torch.ones(self.shape[1], dtype=torch.float16),
                )
            return self._orig_qt
        pieces = []
        cbt: dict[int, torch.Tensor] = {}
        keep_cbt = self.train_codebook or self._has_init_cbt
        for gi, g in enumerate(self.groups):
            _, q, sc16, cb16 = self._eval_group(gi, g, False)
            pieces.append((g.rows, q.to(torch.uint8), sc16))
            if keep_cbt:
                cbt[g.nbits] = cb16.cpu()
        cs_out = None
        cs_q, _ = self.col_scale_fp16_and_ste(False)
        if cs_q is not None:
            cs_out = cs_q.to(torch.float16).cpu()
        return assemble_v4(
            pieces,
            row_nbits=self.row_nbits.cpu(),
            k=self.shape[1],
            codebook=self.codebook,
            col_scale=cs_out,
            col_seed=self.col_seed,
            col_off=self.col_off,
            codebook_tables=cbt or None,
        )


class _StackedDequantFn(torch.autograd.Function):
    """Differentiable stacked-projection dequantization outside step caching."""

    @staticmethod
    def forward(
        ctx,
        proj: _StackedProjV4,
        scale_mult: torch.Tensor,
        latent: torch.Tensor | None,
        *cb_params: torch.Tensor,
    ) -> torch.Tensor:
        w_q, q_all = proj.dequant_forward()
        ctx.proj = proj
        ctx.save_for_backward(q_all)
        return w_q

    @staticmethod
    def backward(ctx, dW: torch.Tensor):
        (q_all,) = ctx.saved_tensors
        proj: _StackedProjV4 = ctx.proj
        d_lat, d_sc, d_cbs = proj._grads_from_dw(dW, q_all)
        with torch.enable_grad():
            _, sc_h = proj.scale_fp16_and_ste(True)
            g_scale_mult = torch.autograd.grad(
                sc_h, proj.scale_mult, d_sc, allow_unused=True
            )[0]
            g_cbs: list[torch.Tensor | None] = []
            for nb in proj.bitwidths:
                cbp = proj._cb_param(nb)
                if cbp is None:
                    continue
                _, cb_h = proj.codebook_fp16_and_ste(nb, True)
                g_cbs.append(
                    torch.autograd.grad(cb_h, cbp, d_cbs[nb], allow_unused=True)[0]
                )
        return (None, g_scale_mult, d_lat, *g_cbs)


class _StackedProjV4(nn.Module):
    """Vectorized stacked stored-domain HI2 v4.1 projection for all experts on one shard."""

    def __init__(
        self,
        qts: list[HI2V4Tensor],
        *,
        dev: torch.device,
        ste_latents: bool,
        v4_opts: V4QadOptions,
        shared_cs_owner: _StackedProjV4 | None = None,
    ):
        super().__init__()
        if not qts:
            raise ValueError("empty qts list")
        self.count = len(qts)
        self.dev = dev
        r, k = qts[0].shape
        if k % TILE:
            raise ValueError(f"K={k} must be a multiple of {TILE}")
        self.shape = (r, k)
        self.codebook = qts[0].codebook
        self.col_seed = int(qts[0].col_seed)
        self.col_off = int(qts[0].col_off)
        self.ste_latents = bool(ste_latents)
        self.train_codebook = bool(v4_opts.train_codebook)
        self.train_col_scale = (
            False if shared_cs_owner is not None else bool(v4_opts.train_col_scale)
        )
        self._has_init_cbt = [t.codebook_tables is not None for t in qts]
        self._orig_qts = list(qts)
        self._cs_owner: list[_StackedProjV4] = (
            [shared_cs_owner] if shared_cs_owner is not None else []
        )

        cs_any = any(t.col_scale is not None for t in qts)
        self.has_scale = (
            False if shared_cs_owner is not None else (cs_any or self.train_col_scale)
        )
        if self.has_scale:
            cs_stack = torch.stack(
                [
                    t.col_scale.to(torch.float16)
                    if t.col_scale is not None
                    else torch.ones(k, dtype=torch.float16)
                    for t in qts
                ]
            ).to(dev)
            self.register_buffer("col_scale", cs_stack)
            self.cs_mult: nn.Parameter | None = (
                nn.Parameter(
                    torch.ones((self.count, k), dtype=torch.float32, device=dev)
                )
                if self.train_col_scale
                else None
            )
        else:
            self.register_buffer(
                "col_scale", torch.ones(0, dtype=torch.float16, device=dev)
            )
            self.cs_mult = None

        row_nb = torch.stack([t.row_nbits.to(torch.uint8) for t in qts]).to(dev)
        base_scale = torch.stack([t.row_scale for t in qts]).to(
            dev, dtype=torch.float32
        )
        self.register_buffer("row_nbits", row_nb)
        self.register_buffer("base_scale", base_scale)
        self.scale_mult = nn.Parameter(
            torch.ones((self.count, r), dtype=torch.float32, device=dev)
        )

        bitwidths = sorted(set(row_nb.reshape(-1).tolist()))
        self.bitwidths: tuple[int, ...] = tuple(int(b) for b in bitwidths)
        for nb in self.bitwidths:
            ie, ir = (row_nb == nb).nonzero(as_tuple=True)
            self.register_buffer(f"idx_e_{nb}", ie.to(torch.int64))
            self.register_buffer(f"idx_r_{nb}", ir.to(torch.int64))
            cb_init = torch.stack([effective_codebook_fp16(t, nb) for t in qts]).to(
                dev, dtype=torch.float32
            )
            self.register_buffer(f"cb_base_{nb}", cb_init)
            if self.train_codebook:
                init_p = cb_init[:, 4:].clone() if nb == 3 else cb_init.clone()
                self.register_parameter(f"cb_param_{nb}", nn.Parameter(init_p))

        q_init = torch.zeros((self.count, r, k), dtype=torch.uint8, device=dev)
        for e_i, t in enumerate(qts):
            nb_e = t.row_nbits.to(torch.int64)
            for nb in sorted(set(nb_e.tolist())):
                rows_e = (nb_e == nb).nonzero().flatten()
                if rows_e.numel() == 0:
                    continue
                wr = (k * nb) // 32
                widx = t.code_off[rows_e].to(torch.int64).unsqueeze(1) + torch.arange(
                    wr
                )
                packed_e = t.codes[widx].contiguous().to(dev)
                q_init[e_i, rows_e.to(dev)] = unpack_codes_v4(packed_e, nb).to(
                    torch.uint8
                )

        if self.ste_latents:
            v = torch.zeros((self.count, r, k), dtype=torch.float32, device=dev)
            unit = torch.ones((self.count, r, 1), dtype=torch.float32, device=dev)
            for nb in self.bitwidths:
                ie = self._idx_e(nb)
                ir = self._idx_r(nb)
                cb_i = self._cb_base(nb)
                q_nb = q_init[ie, ir].long()
                cb_vals = torch.gather(cb_i[ie], 1, q_nb)
                v[ie, ir] = self.base_scale[ie, ir].unsqueeze(-1) * cb_vals
                mean_step = (cb_i[:, 1:] - cb_i[:, :-1]).mean(dim=-1)
                u = self.base_scale[ie, ir] * mean_step[ie]
                unit[ie, ir, 0] = torch.where(u > 0, u, torch.ones_like(u))
            self.register_buffer("unit", unit)
            self.register_buffer(
                "fixed_q", torch.empty(0, dtype=torch.uint8, device=dev)
            )
            self.latent: nn.Parameter | None = nn.Parameter((v / unit).contiguous())
        else:
            self.register_buffer(
                "unit", torch.empty(0, dtype=torch.float32, device=dev)
            )
            self.register_buffer("fixed_q", q_init.contiguous())
            self.latent = None

    def _idx_e(self, nb: int) -> torch.Tensor:
        return getattr(self, f"idx_e_{nb}")

    def _idx_r(self, nb: int) -> torch.Tensor:
        return getattr(self, f"idx_r_{nb}")

    def _cb_base(self, nb: int) -> torch.Tensor:
        return getattr(self, f"cb_base_{nb}")

    def _cb_param(self, nb: int) -> nn.Parameter | None:
        return getattr(self, f"cb_param_{nb}", None)

    def param_groups(
        self,
    ) -> tuple[
        list[nn.Parameter], list[nn.Parameter], list[nn.Parameter], list[nn.Parameter]
    ]:
        lat = [self.latent] if self.latent is not None else []
        scales = [self.scale_mult]
        cbs = [p for nb in self.bitwidths if (p := self._cb_param(nb)) is not None]
        css = [self.cs_mult] if self.cs_mult is not None else []
        return lat, scales, cbs, css

    def scale_fp16_and_ste(self, grad: bool) -> tuple[torch.Tensor, torch.Tensor]:
        sc_c = (self.base_scale * self.scale_mult).clamp(0.0, FP16_MAX)
        sc_q = sc_c.detach().to(torch.float16).float()
        sc_h = _ste(sc_q, sc_c) if grad else sc_q
        return sc_q, sc_h

    def codebook_fp16_and_ste(
        self, nb: int, grad: bool
    ) -> tuple[torch.Tensor, torch.Tensor]:
        p = self._cb_param(nb)
        if p is None:
            cb_b = self._cb_base(nb)
            return cb_b, cb_b
        if nb == 3:
            pos = p.clamp(1e-4, CODEBOOK_MAX)
            cb_c = torch.cat([-pos.flip(-1), pos], dim=-1)
        else:
            cb_c = p.clamp(-CODEBOOK_MAX, CODEBOOK_MAX)
        cb_q = cb_c.detach().to(torch.float16).float()
        cb_h = _ste(cb_q, cb_c) if grad else cb_q
        return cb_q, cb_h

    def col_scale_fp16_and_ste(
        self, grad: bool
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        if self._cs_owner:
            return self._cs_owner[0].col_scale_fp16_and_ste(grad)
        if not self.has_scale:
            return None, None
        base = self.col_scale.float()
        if self.cs_mult is None:
            return base, base
        cs_c = (base * self.cs_mult).clamp(COL_SCALE_MIN, COL_SCALE_MAX)
        cs_q = cs_c.detach().to(torch.float16).float()
        cs_h = _ste(cs_q, cs_c) if grad else cs_q
        return cs_q, cs_h

    @torch.no_grad()
    def project(self) -> None:
        max_mult = _max_scale_mult(self.base_scale)
        self.scale_mult.clamp_(torch.zeros_like(max_mult), max_mult)
        for nb in self.bitwidths:
            p = self._cb_param(nb)
            if p is not None:
                if nb == 3:
                    p.clamp_(1e-4, CODEBOOK_MAX)
                else:
                    p.clamp_(-CODEBOOK_MAX, CODEBOOK_MAX)
                p.copy_(p.sort(dim=-1).values)
        if self.cs_mult is not None:
            base = self.col_scale.float().clamp_min(1e-12)
            self.cs_mult.clamp_(COL_SCALE_MIN / base, COL_SCALE_MAX / base)

    @torch.no_grad()
    def dequant_forward(self, chunk_e: int = 8) -> tuple[torch.Tensor, torch.Tensor]:
        """Dequantize all experts on this shard in bounded-VRAM chunks."""
        r, k = self.shape
        sc_q, _ = self.scale_fp16_and_ste(False)
        w_out = torch.empty((self.count, r, k), dtype=torch.float32, device=self.dev)
        cbs = {nb: self.codebook_fp16_and_ste(nb, False)[0] for nb in self.bitwidths}
        if self.latent is not None:
            q_out = torch.empty((self.count, r, k), dtype=torch.uint8, device=self.dev)
            zero = sc_q == 0
            safe_sc = torch.where(zero, torch.ones_like(sc_q), sc_q)
            bnds = {nb: 0.5 * (cb[:, :-1] + cb[:, 1:]) for nb, cb in cbs.items()}
            for e0 in range(0, self.count, chunk_e):
                e1 = min(self.count, e0 + chunk_e)
                nb_c = self.row_nbits[e0:e1]
                z_c = (self.latent[e0:e1] * self.unit[e0:e1]) / safe_sc[
                    e0:e1
                ].unsqueeze(-1)
                zero_c = zero[e0:e1]
                sc_c = sc_q[e0:e1]
                for nb in self.bitwidths:
                    ie_l, ir_l = (nb_c == nb).nonzero(as_tuple=True)
                    if ie_l.numel() == 0:
                        continue
                    q_nb = torch.searchsorted(
                        bnds[nb][e0:e1][ie_l].contiguous(),
                        z_c[ie_l, ir_l].contiguous(),
                        right=False,
                        out_int32=True,
                    )
                    q_nb = torch.where(
                        zero_c[ie_l, ir_l].unsqueeze(-1),
                        torch.zeros_like(q_nb),
                        q_nb,
                    )
                    cb_vals = torch.gather(cbs[nb][e0:e1][ie_l], 1, q_nb.long())
                    w_out[e0 + ie_l, ir_l] = (
                        (sc_c[ie_l, ir_l].unsqueeze(-1) * cb_vals)
                        .to(torch.float16)
                        .float()
                    )
                    q_out[e0 + ie_l, ir_l] = q_nb.to(torch.uint8)
            return w_out, q_out

        q_out = self.fixed_q
        for e0 in range(0, self.count, chunk_e):
            e1 = min(self.count, e0 + chunk_e)
            nb_c = self.row_nbits[e0:e1]
            sc_c = sc_q[e0:e1]
            q_c = q_out[e0:e1]
            for nb in self.bitwidths:
                ie_l, ir_l = (nb_c == nb).nonzero(as_tuple=True)
                if ie_l.numel() == 0:
                    continue
                cb_vals = torch.gather(cbs[nb][e0:e1][ie_l], 1, q_c[ie_l, ir_l].long())
                w_out[e0 + ie_l, ir_l] = (
                    (sc_c[ie_l, ir_l].unsqueeze(-1) * cb_vals).to(torch.float16).float()
                )
        return w_out, q_out

    @torch.no_grad()
    def _grads_from_dw(
        self, dW: torch.Tensor, q_all: torch.Tensor, chunk_e: int = 8
    ) -> tuple[torch.Tensor | None, torch.Tensor, dict[int, torch.Tensor]]:
        dW_f = dW.float()
        sc_q, _ = self.scale_fp16_and_ste(False)
        zero = sc_q == 0
        safe_sc = torch.where(zero, torch.ones_like(sc_q), sc_q)
        d_sc = torch.zeros_like(sc_q)
        d_lat = torch.zeros_like(self.latent) if self.latent is not None else None
        cbs = {nb: self.codebook_fp16_and_ste(nb, False)[0] for nb in self.bitwidths}
        d_cbs: dict[int, torch.Tensor] = (
            {
                nb: torch.zeros(
                    (self.count, 1 << nb), dtype=torch.float32, device=self.dev
                )
                for nb in self.bitwidths
            }
            if self.train_codebook
            else {}
        )

        for e0 in range(0, self.count, chunk_e):
            e1 = min(self.count, e0 + chunk_e)
            nb_c = self.row_nbits[e0:e1]
            zero_c = zero[e0:e1]
            sc_c = sc_q[e0:e1]
            dw_c = dW_f[e0:e1]
            q_c = q_all[e0:e1]
            z_c = (
                (self.latent[e0:e1] * self.unit[e0:e1]) / safe_sc[e0:e1].unsqueeze(-1)
                if self.latent is not None
                else None
            )
            unit_c = self.unit[e0:e1] if self.latent is not None else None

            for nb in self.bitwidths:
                ie_l, ir_l = (nb_c == nb).nonzero(as_tuple=True)
                if ie_l.numel() == 0:
                    continue
                q_nb_u8 = q_c[ie_l, ir_l]
                cb_r = cbs[nb][e0:e1][ie_l]
                cb_val = torch.gather(cb_r, 1, q_nb_u8.long())
                dw_nb = dw_c[ie_l, ir_l]

                if z_c is not None:
                    assert d_lat is not None and unit_c is not None
                    z_nb = z_c[ie_l, ir_l]
                    in_range = (
                        (~zero_c[ie_l, ir_l].unsqueeze(-1))
                        & (z_nb > cb_r[:, :1])
                        & (z_nb < cb_r[:, -1:])
                    )
                    d_lat[e0 + ie_l, ir_l] = torch.where(
                        in_range, dw_nb * unit_c[ie_l, ir_l], torch.zeros_like(dw_nb)
                    )
                    d_sc[e0 + ie_l, ir_l] = (
                        dw_nb
                        * (cb_val - torch.where(in_range, z_nb, torch.zeros_like(z_nb)))
                    ).sum(dim=-1)
                else:
                    d_sc[e0 + ie_l, ir_l] = (dw_nb * cb_val).sum(dim=-1)

                if self.train_codebook:
                    src_nb = dw_nb * sc_c[ie_l, ir_l].unsqueeze(-1)
                    zero_v = src_nb.new_zeros(())
                    for c in range(1 << nb):
                        row_c = torch.where(q_nb_u8 == c, src_nb, zero_v).sum(dim=-1)
                        d_cbs[nb][e0:e1, c].scatter_add_(0, ie_l, row_c)

        return d_lat, d_sc, d_cbs

    def dequant_backward(self, dW: torch.Tensor, q_all: torch.Tensor) -> None:
        d_lat, d_sc, d_cbs = self._grads_from_dw(dW, q_all)
        if d_lat is not None and self.latent is not None:
            if self.latent.grad is None:
                self.latent.grad = d_lat
            else:
                self.latent.grad.add_(d_lat)

        with torch.enable_grad():
            outputs: list[torch.Tensor] = []
            grad_outputs: list[torch.Tensor] = []
            _, sc_h = self.scale_fp16_and_ste(True)
            if sc_h.requires_grad:
                outputs.append(sc_h)
                grad_outputs.append(d_sc)
            for nb in self.bitwidths:
                if nb not in d_cbs:
                    continue
                _, cb_h = self.codebook_fp16_and_ste(nb, True)
                if cb_h.requires_grad:
                    outputs.append(cb_h)
                    grad_outputs.append(d_cbs[nb])
            if outputs:
                torch.autograd.backward(outputs, grad_outputs)

    def dequant_autograd(self) -> torch.Tensor:
        cb_params = [
            p for nb in self.bitwidths if (p := self._cb_param(nb)) is not None
        ]
        return _StackedDequantFn.apply(self, self.scale_mult, self.latent, *cb_params)  # type: ignore[return-value]

    @torch.no_grad()
    def export_all(
        self, visited: set[int], only_visited: bool = True
    ) -> list[HI2V4Tensor]:
        has_cs = self._cs_owner[0].has_scale if self._cs_owner else self.has_scale
        need_any = (not only_visited) or (len(visited) > 0)
        if need_any:
            _, q_all = self.dequant_forward()
            sc_q, _ = self.scale_fp16_and_ste(False)
            sc16_all = sc_q.to(torch.float16)
            cb_map = {
                nb: self.codebook_fp16_and_ste(nb, False)[0].to(torch.float16).cpu()
                for nb in self.bitwidths
            }
            cs_q, _ = self.col_scale_fp16_and_ste(False)
            cs16_cpu = cs_q.to(torch.float16).cpu() if cs_q is not None else None
        else:
            q_all = sc16_all = cs16_cpu = None
            cb_map = {}

        out: list[HI2V4Tensor] = []
        k = self.shape[1]
        for le in range(self.count):
            if only_visited and le not in visited:
                orig = self._orig_qts[le]
                if has_cs and orig.col_scale is None:
                    out.append(
                        replace(orig, col_scale=torch.ones(k, dtype=torch.float16))
                    )
                else:
                    out.append(orig)
                continue
            assert q_all is not None and sc16_all is not None
            nb_row = self.row_nbits[le].cpu()
            nb_set = sorted(set(nb_row.to(torch.int64).tolist()))
            pieces = []
            cbt: dict[int, torch.Tensor] = {}
            keep_cbt = self.train_codebook or self._has_init_cbt[le]
            for nb in nb_set:
                rows_l = (self.row_nbits[le].to(torch.int64) == nb).nonzero().flatten()
                pieces.append((rows_l, q_all[le, rows_l], sc16_all[le, rows_l]))
                if keep_cbt:
                    cbt[nb] = cb_map[nb][le]
            out.append(
                assemble_v4(
                    pieces,
                    row_nbits=nb_row,
                    k=k,
                    codebook=self.codebook,
                    col_scale=cs16_cpu[le] if cs16_cpu is not None else None,
                    col_seed=self.col_seed,
                    col_off=self.col_off,
                    codebook_tables=cbt or None,
                )
            )
        return out


class _ExpertShardV4(nn.Module):
    """Expert shard ``[e_start, e_end)`` residing on a single GPU or CPU."""

    def __init__(
        self,
        e_start: int,
        gu_slice: list[list[HI2V4Tensor]],
        dn_slice: list[HI2V4Tensor],
        *,
        dev: torch.device,
        ste_latents: bool,
        v4_opts: V4QadOptions,
        act_fn,
        gated: bool,
        acc_fp32: bool,
    ):
        super().__init__()
        self.e_start = int(e_start)
        self.count = len(dn_slice)
        self.dev = dev
        self.act_fn = act_fn
        self.gated = gated
        self.acc_fp32 = acc_fp32
        self.visited: set[int] = set()
        self._step_cache: (
            tuple[
                torch.Tensor,
                torch.Tensor,
                torch.Tensor | None,
                torch.Tensor | None,
                torch.Tensor,
                torch.Tensor,
                torch.Tensor,
                bool,
            ]
            | None
        ) = None

        h128 = hadamard(TILE, dtype=torch.float32, device=dev)
        self.register_buffer("h128", h128)

        gu_sample = gu_slice[0][0]
        dn_sample = dn_slice[0]
        self.k_in = gu_sample.shape[1]
        self.k_mid = dn_sample.shape[1]
        self.out_dim = dn_sample.shape[0]
        self.register_buffer(
            "dr_in",
            _col_signs(
                self.k_in // TILE,
                int(gu_sample.col_seed),
                int(gu_sample.col_off),
                torch.float32,
                dev,
            ).unsqueeze(0),
        )
        self.register_buffer(
            "dr_mid",
            _col_signs(
                self.k_mid // TILE,
                int(dn_sample.col_seed),
                int(dn_sample.col_off),
                torch.float32,
                dev,
            ).unsqueeze(0),
        )

        g_list = [pair[0] for pair in gu_slice]
        u_list = [pair[1] for pair in gu_slice]
        with torch.cuda.device(dev) if dev.type == "cuda" else contextlib.nullcontext():
            self.gate = _StackedProjV4(
                g_list, dev=dev, ste_latents=ste_latents, v4_opts=v4_opts
            )
            self.up = _StackedProjV4(
                u_list,
                dev=dev,
                ste_latents=ste_latents,
                v4_opts=v4_opts,
                shared_cs_owner=self.gate,
            )
            self.down = _StackedProjV4(
                dn_slice, dev=dev, ste_latents=ste_latents, v4_opts=v4_opts
            )

    def param_groups(
        self, lr_w: float, lr_p: float, lr_cb: float, lr_cs: float
    ) -> list[dict[str, Any]]:
        lat, scs, cbs, css = [], [], [], []
        for m in (self.gate, self.up, self.down):
            a, b, c, d = m.param_groups()
            lat.extend(a)
            scs.extend(b)
            cbs.extend(c)
            css.extend(d)
        out: list[dict[str, Any]] = []
        if lat:
            out.append({"params": lat, "lr": lr_w})
        if scs:
            out.append({"params": scs, "lr": lr_p})
        if cbs:
            out.append({"params": cbs, "lr": lr_cb})
        if css:
            out.append({"params": css, "lr": lr_cs})
        return out

    @torch.no_grad()
    def project(self) -> None:
        self.gate.project()
        self.up.project()
        self.down.project()

    @torch.no_grad()
    def prepare_step(self, grad: bool = True) -> None:
        with (
            torch.cuda.device(self.dev)
            if self.dev.type == "cuda"
            else contextlib.nullcontext()
        ):
            w_g, q_g = self.gate.dequant_forward()
            w_u, q_u = self.up.dequant_forward()
            w_gu = torch.cat([w_g, w_u], dim=1)
            del w_g, w_u
            w_d, q_d = self.down.dequant_forward()
            cs_gu = self.gate.col_scale_fp16_and_ste(False)[0]
            cs_dn = self.down.col_scale_fp16_and_ste(False)[0]
            if grad:
                w_gu = w_gu.detach().requires_grad_(True)
                w_d = w_d.detach().requires_grad_(True)
                if cs_gu is not None and self.gate.cs_mult is not None:
                    cs_gu = cs_gu.detach().requires_grad_(True)
                if cs_dn is not None and self.down.cs_mult is not None:
                    cs_dn = cs_dn.detach().requires_grad_(True)
            self._step_cache = (w_gu, w_d, cs_gu, cs_dn, q_g, q_u, q_d, grad)

    def finish_step(self) -> None:
        cache = self._step_cache
        self._step_cache = None
        if cache is None:
            return
        w_gu, w_d, cs_gu, cs_dn, q_g, q_u, q_d, grad = cache
        if not grad:
            return
        with (
            torch.cuda.device(self.dev)
            if self.dev.type == "cuda"
            else contextlib.nullcontext()
        ):
            if w_gu.grad is not None:
                dg, du = w_gu.grad.chunk(2, dim=1)
                self.gate.dequant_backward(dg, q_g)
                del dg, q_g
                self.up.dequant_backward(du, q_u)
                del du, q_u
                w_gu.grad = None
            del w_gu
            if w_d.grad is not None:
                self.down.dequant_backward(w_d.grad, q_d)
                w_d.grad = None
            del w_d, q_d
            if cs_gu is not None and cs_gu.grad is not None:
                with torch.enable_grad():
                    _, cs_h = self.gate.col_scale_fp16_and_ste(True)
                    assert cs_h is not None
                    torch.autograd.backward(cs_h, cs_gu.grad)
            if cs_dn is not None and cs_dn.grad is not None:
                with torch.enable_grad():
                    _, cs_h = self.down.col_scale_fp16_and_ste(True)
                    assert cs_h is not None
                    torch.autograd.backward(cs_h, cs_dn.grad)

    def clear_cache(self) -> None:
        self._step_cache = None

    def forward_shard(
        self,
        x_shard: torch.Tensor,
        tok_local: torch.Tensor,
        w_local: torch.Tensor,
        exp_local: torch.Tensor,
        offsets: list[int],
        total_tokens: int,
        out_dtype: torch.dtype,
    ) -> torch.Tensor:
        grad_enabled = torch.is_grad_enabled()
        acc_dtype = torch.float32 if self.acc_fp32 else out_dtype
        out = torch.zeros(
            (total_tokens, self.out_dim), dtype=acc_dtype, device=self.dev
        )
        m_sh = x_shard.shape[0]
        if m_sh == 0:
            return out

        with (
            torch.cuda.device(self.dev)
            if self.dev.type == "cuda"
            else contextlib.nullcontext()
        ):
            if self._step_cache is not None:
                w_gu, w_d, cs_gu, cs_dn, _, _, _, _ = self._step_cache
            elif grad_enabled:
                w_g = self.gate.dequant_autograd()
                w_u = self.up.dequant_autograd()
                w_gu = torch.cat([w_g, w_u], dim=1)
                w_d = self.down.dequant_autograd()
                cs_gu = self.gate.col_scale_fp16_and_ste(True)[1]
                cs_dn = self.down.col_scale_fp16_and_ste(True)[1]
            else:
                w_g, _ = self.gate.dequant_forward()
                w_u, _ = self.up.dequant_forward()
                w_gu = torch.cat([w_g, w_u], dim=1)
                w_d, _ = self.down.dequant_forward()
                cs_gu = self.gate.col_scale_fp16_and_ste(False)[0]
                cs_dn = self.down.col_scale_fp16_and_ste(False)[0]

            xf = (
                x_shard.float() / cs_gu[exp_local].clamp_min(1e-12)
                if cs_gu is not None
                else x_shard.float()
            )
            x_rot = torch.matmul(
                xf.reshape(m_sh, self.k_in // TILE, TILE) * self.dr_in, self.h128
            ).reshape(m_sh, self.k_in)

            h_chunks: list[torch.Tensor] = []
            active: list[tuple[int, int, int]] = []
            for le in range(self.count):
                s0, s1 = offsets[le], offsets[le + 1]
                if s1 == s0:
                    continue
                if grad_enabled:
                    self.visited.add(le)
                active.append((le, s0, s1))
                gu_e = F.linear(x_rot[s0:s1], w_gu[le])
                g_e, u_e = gu_e.chunk(2, dim=-1)
                h_chunks.append(
                    self.act_fn(g_e, u_e) if self.gated else (self.act_fn(g_e) * u_e)
                )

            h_all = torch.cat(h_chunks, dim=0)
            hf = (
                h_all.float() / cs_dn[exp_local].clamp_min(1e-12)
                if cs_dn is not None
                else h_all.float()
            )
            h_rot = torch.matmul(
                hf.reshape(m_sh, self.k_mid // TILE, TILE) * self.dr_mid, self.h128
            ).reshape(m_sh, self.k_mid)

            y_chunks = [F.linear(h_rot[s0:s1], w_d[le]) for le, s0, s1 in active]
            y_all = torch.cat(y_chunks, dim=0)
            y_base = y_all.float() if self.acc_fp32 else y_all.to(x_shard.dtype).float()
            y_w = y_base * w_local.float().unsqueeze(-1)
            out.index_add_(0, tok_local, y_w.to(out.dtype))
        return out

    @torch.no_grad()
    def export_tensors(
        self, only_visited: bool = True
    ) -> tuple[list[list[HI2V4Tensor]], list[HI2V4Tensor]]:
        g_out = self.gate.export_all(self.visited, only_visited=only_visited)
        u_out = self.up.export_all(self.visited, only_visited=only_visited)
        d_out = self.down.export_all(self.visited, only_visited=only_visited)
        return [[g, u] for g, u in zip(g_out, u_out)], d_out


class FakeQuantFusedExpertsV4(nn.Module):
    """Multi-GPU sharded differentiable replacement for fused 3-D MoE experts."""

    def __init__(
        self,
        fused_mod: nn.Module,
        gu_experts: list[list[HI2V4Tensor]],
        dn_experts: list[HI2V4Tensor],
        *,
        devs: list[torch.device],
        ste_latents: bool,
        v4_opts: V4QadOptions,
    ):
        super().__init__()
        self.num_experts = len(dn_experts)
        if len(gu_experts) != self.num_experts or self.num_experts == 0:
            raise ValueError("mismatched gate_up/down expert counts")
        self.devs = list(devs) if devs else [torch.device("cpu")]
        self.hidden_dim = getattr(fused_mod, "hidden_dim", gu_experts[0][0].shape[1])
        self.intermediate_dim = getattr(
            fused_mod, "intermediate_dim", gu_experts[0][0].shape[0]
        )

        if hasattr(fused_mod, "act_fn"):
            act_fn = fused_mod.act_fn
            gated = is_gated_activation(act_fn)
            acc_fp32 = gated
        elif hasattr(fused_mod, "swiglu_limit"):
            self.swiglu_limit = float(fused_mod.swiglu_limit)
            act_fn = ClampedSwiGLU(self.swiglu_limit)
            gated = True
            acc_fp32 = False
        else:
            raise ValueError(
                f"{type(fused_mod).__name__}: missing act_fn or swiglu_limit"
            )

        n_shards = min(len(self.devs), self.num_experts)
        self._pool: ThreadPoolExecutor | None = (
            ThreadPoolExecutor(max_workers=n_shards) if n_shards > 1 else None
        )
        base_n, rem = divmod(self.num_experts, n_shards)
        shard_specs: list[tuple[int, int, int]] = []
        pos = 0
        for g in range(n_shards):
            cnt = base_n + (1 if g < rem else 0)
            shard_specs.append((g, pos, pos + cnt))
            pos += cnt

        def _build_shard(spec: tuple[int, int, int]) -> _ExpertShardV4:
            g, s0, s1 = spec
            dev = self.devs[g]
            with (
                torch.cuda.device(dev)
                if dev.type == "cuda"
                else contextlib.nullcontext()
            ):
                return _ExpertShardV4(
                    s0,
                    gu_experts[s0:s1],
                    dn_experts[s0:s1],
                    dev=dev,
                    ste_latents=ste_latents,
                    v4_opts=v4_opts,
                    act_fn=act_fn,
                    gated=gated,
                    acc_fp32=acc_fp32,
                )

        if self._pool is not None:
            shards = list(self._pool.map(_build_shard, shard_specs))
        else:
            shards = [_build_shard(spec) for spec in shard_specs]
        self.shards = nn.ModuleList(shards)

    def close(self) -> None:
        pool = getattr(self, "_pool", None)
        if pool is not None:
            pool.shutdown(wait=True)
            self._pool = None

    def make_optimizers(
        self, lr_w: float, lr_p: float, lr_cb: float, lr_cs: float
    ) -> list[torch.optim.Optimizer]:
        opts: list[torch.optim.Optimizer] = []
        for sh in self.shards:
            pgs = sh.param_groups(lr_w, lr_p, lr_cb, lr_cs)
            if not pgs:
                continue
            with (
                torch.cuda.device(sh.dev)
                if sh.dev.type == "cuda"
                else contextlib.nullcontext()
            ):
                try:
                    opts.append(
                        torch.optim.AdamW(
                            pgs, weight_decay=0.0, fused=(sh.dev.type == "cuda")
                        )
                    )
                except (RuntimeError, ValueError):
                    opts.append(torch.optim.AdamW(pgs, weight_decay=0.0))
        return opts

    @torch.no_grad()
    def project(self) -> None:
        def _proj(sh: _ExpertShardV4) -> None:
            with (
                torch.cuda.device(sh.dev)
                if sh.dev.type == "cuda"
                else contextlib.nullcontext()
            ):
                sh.project()

        if self._pool is not None:
            list(self._pool.map(_proj, self.shards))
        else:
            for sh in self.shards:
                _proj(sh)

    @torch.no_grad()
    def prepare_step(self, grad: bool = True) -> None:
        def _prep(sh: _ExpertShardV4) -> None:
            sh.prepare_step(grad=grad)

        if self._pool is not None:
            list(self._pool.map(_prep, self.shards))
        else:
            for sh in self.shards:
                _prep(sh)

    def finish_step(self) -> None:
        def _fin(sh: _ExpertShardV4) -> None:
            sh.finish_step()

        if self._pool is not None:
            list(self._pool.map(_fin, self.shards))
        else:
            for sh in self.shards:
                _fin(sh)

    def clear_cache(self) -> None:
        for sh in self.shards:
            sh.clear_cache()

    @torch.no_grad()
    def snapshot_params(self) -> list[dict[str, torch.Tensor]]:
        def _snap(sh: _ExpertShardV4) -> dict[str, torch.Tensor]:
            with (
                torch.cuda.device(sh.dev)
                if sh.dev.type == "cuda"
                else contextlib.nullcontext()
            ):
                params = [(k, p) for k, p in sh.named_parameters() if p.requires_grad]
                to_cpu = False
                if sh.dev.type == "cuda":
                    need_bytes = sum(p.numel() * p.element_size() for _, p in params)
                    try:
                        free_b, _ = torch.cuda.mem_get_info(sh.dev)
                        to_cpu = int(free_b) < (need_bytes + (8 << 30))
                    except Exception:
                        to_cpu = True
                if to_cpu:
                    return {k: p.detach().cpu().clone() for k, p in params}
                return {k: p.detach().clone() for k, p in params}

        if self._pool is not None:
            return list(self._pool.map(_snap, self.shards))
        return [_snap(sh) for sh in self.shards]

    @torch.no_grad()
    def restore_params(self, states: list[dict[str, torch.Tensor]]) -> None:
        def _rest(item: tuple[_ExpertShardV4, dict[str, torch.Tensor]]) -> None:
            sh, st = item
            with (
                torch.cuda.device(sh.dev)
                if sh.dev.type == "cuda"
                else contextlib.nullcontext()
            ):
                pmap = dict(sh.named_parameters())
                for k, v in st.items():
                    pmap[k].data.copy_(v.to(sh.dev))

        if self._pool is not None:
            list(self._pool.map(_rest, zip(self.shards, states)))
        else:
            for item in zip(self.shards, states):
                _rest(item)

    @torch.no_grad()
    def state_dict_cpu(self) -> list[dict[str, torch.Tensor]]:
        return [
            {k: v.detach().cpu().clone() for k, v in sh.state_dict().items()}
            for sh in self.shards
        ]

    @torch.no_grad()
    def load_state_dict_cpu(self, states: list[dict[str, torch.Tensor]]) -> None:
        for sh, st in zip(self.shards, states):
            sh.load_state_dict({k: v.to(sh.dev) for k, v in st.items()})

    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        dev0 = hidden_states.device
        out_dtype = hidden_states.dtype
        orig_t = hidden_states.shape[0]
        k_top = top_k_index.shape[-1]

        flat = top_k_index.reshape(-1).to(torch.int64)
        valid = (flat >= 0) & (flat < self.num_experts)
        flat_c = torch.where(valid, flat, self.num_experts)
        order = torch.argsort(flat_c, stable=True)
        counts = torch.bincount(flat_c, minlength=self.num_experts + 1).tolist()

        # Partition routed selections per shard before launching parallel GPU workers.
        jobs: list[
            tuple[
                int,
                _ExpertShardV4,
                torch.Tensor,
                torch.Tensor,
                torch.Tensor,
                torch.Tensor,
                list[int],
            ]
        ] = []
        pos = 0
        for si, sh in enumerate(self.shards):
            offsets = [0]
            shard_start = pos
            for e in range(sh.e_start, sh.e_start + sh.count):
                pos += counts[e]
                offsets.append(pos - shard_start)
            if pos == shard_start:
                continue
            sel = order[shard_start:pos]
            tok = sel // k_top
            w_loc = top_k_weights.reshape(-1)[sel]
            exp_loc = flat_c[sel] - sh.e_start
            x_sh = hidden_states[tok].to(sh.dev)
            jobs.append(
                (
                    si,
                    sh,
                    x_sh,
                    tok.to(sh.dev),
                    w_loc.to(sh.dev),
                    exp_loc.to(sh.dev),
                    offsets,
                )
            )

        if not jobs:
            return torch.zeros(
                (orig_t, self.shards[0].out_dim), dtype=out_dtype, device=dev0
            )

        if len(jobs) == 1:
            _, sh, x_sh, tok, w_loc, exp_loc, offsets = jobs[0]
            part = sh.forward_shard(
                x_sh, tok, w_loc, exp_loc, offsets, orig_t, out_dtype
            )
            return part.to(dev0, dtype=out_dtype)

        def run_job(item):
            _, sh, x_sh, tok, w_loc, exp_loc, offsets = item
            return sh.forward_shard(
                x_sh, tok, w_loc, exp_loc, offsets, orig_t, out_dtype
            )

        if self._pool is not None:
            partials = list(self._pool.map(run_job, jobs))
        else:
            with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
                partials = list(pool.map(run_job, jobs))

        acc = partials[0].to(dev0, dtype=torch.float32)
        for p in partials[1:]:
            acc = acc + p.to(dev0, dtype=torch.float32)
        return acc.to(out_dtype)

    @torch.no_grad()
    def export_stacks(
        self, only_visited: bool = True
    ) -> tuple[list[list[HI2V4Tensor]], list[list[HI2V4Tensor]]]:
        def _exp(sh: _ExpertShardV4):
            with (
                torch.cuda.device(sh.dev)
                if sh.dev.type == "cuda"
                else contextlib.nullcontext()
            ):
                return sh.export_tensors(only_visited=only_visited)

        res = (
            list(self._pool.map(_exp, self.shards))
            if self._pool is not None
            else [_exp(sh) for sh in self.shards]
        )
        gu_all: list[list[HI2V4Tensor]] = []
        dn_all: list[list[HI2V4Tensor]] = []
        for gu_s, dn_s in res:
            gu_all.extend(gu_s)
            dn_all.extend([[d] for d in dn_s])
        return gu_all, dn_all


def _parse_qad_layer_set(qad_layers: str | None, n_layers: int) -> set[int]:
    if not qad_layers or qad_layers.strip().lower() == "all":
        return set(range(n_layers))
    out: set[int] = set()
    for part in qad_layers.split(","):
        p = part.strip()
        if not p:
            continue
        if "-" in p:
            lo_s, hi_s = p.split("-", 1)
            out.update(range(int(lo_s), int(hi_s) + 1))
        else:
            out.add(int(p))
    bad = [i for i in out if i < 0 or i >= n_layers]
    if bad:
        raise ValueError(f"qad_layers {qad_layers!r}: invalid layer {bad[0]}")
    return out


def _choose_ste_latents(
    qad_mode: str, devs: list[torch.device], layer_latent_bytes: int
) -> bool:
    if qad_mode == "ste":
        return True
    if qad_mode == "scales":
        return False
    if layer_latent_bytes <= 0 or all(d.type != "cuda" for d in devs):
        return True
    total_free = 0
    for d in devs:
        if d.type == "cuda":
            with contextlib.suppress(Exception):
                free_b, _ = torch.cuda.mem_get_info(d)
                total_free += int(free_b)
    # FP32 latents + AdamW m/v + grads ≈ 4x latent size; reserve 4 GiB total headroom.
    need = int(layer_latent_bytes * 4.2 + (4 << 30))
    return total_free >= need


def _load_encoded_layer(
    st_path: Path, codebook: str
) -> tuple[
    dict[str, dict[str, dict[str, torch.Tensor]]],
    dict[str, HI2V4Tensor],
    dict[str, torch.Tensor],
    int,
]:
    """Read stacked expert dicts, individual HI2V4Tensors, and extra tensors from disk."""
    stacks: dict[str, dict[str, dict[str, torch.Tensor]]] = {}
    singles_raw: dict[str, dict[str, torch.Tensor]] = {}
    extra_tensors: dict[str, torch.Tensor] = {}
    with safe_open(st_path, framework="pt", device="cpu") as f:
        for key in f.keys():  # noqa: SIM118
            m_st = _HI2_STACK_KEY_RE.match(key)
            if m_st is not None:
                stacks.setdefault(m_st.group("pre"), {}).setdefault(
                    m_st.group("grp"), {}
                )[m_st.group("fld")] = f.get_tensor(key)
                continue
            m_sg = _HI2_SINGLE_KEY_RE.match(key)
            if m_sg is not None:
                singles_raw.setdefault(m_sg.group("base"), {})[key] = f.get_tensor(key)
                continue
            extra_tensors[key] = f.get_tensor(key)

    singles = {
        base: from_tensors_v4(flds, base, codebook=codebook)
        for base, flds in singles_raw.items()
    }
    latent_bytes = 0
    for grps in stacks.values():
        for gd in grps.values():
            po = gd["part_off"].to(torch.int64)
            co = gd["code_off"].to(torch.int64)
            nb0 = int(gd["row_nbits"][0])
            k_dim = (int(co[1] - co[0]) * 32) // nb0
            latent_bytes += int(po[-1]) * k_dim * 4
    for qt in singles.values():
        latent_bytes += qt.shape[0] * qt.shape[1] * 4
    return stacks, singles, extra_tensors, latent_bytes


@torch.no_grad()
def _clip_grad_norm_multi_device(
    optimizers: list[torch.optim.Optimizer],
    max_norm: float,
    pool: ThreadPoolExecutor | None = None,
) -> None:
    """Clip global L2 gradient norm across multi-GPU parameters using foreach kernels."""
    by_dev: dict[torch.device, list[torch.Tensor]] = {}
    for opt in optimizers:
        for pg in opt.param_groups:
            for p in pg["params"]:
                if p.grad is not None:
                    by_dev.setdefault(p.grad.device, []).append(p.grad)
    if not by_dev:
        return
    items = list(by_dev.items())

    def _dev_sq(item: tuple[torch.device, list[torch.Tensor]]) -> float:
        dev, grads = item
        with torch.cuda.device(dev) if dev.type == "cuda" else contextlib.nullcontext():
            norms = torch._foreach_norm(grads, 2.0)
            stacked = torch.stack([n.float() for n in norms])
            return float(stacked.pow(2).sum().item())

    sq_list = (
        list(pool.map(_dev_sq, items))
        if (pool is not None and len(items) > 1)
        else [_dev_sq(it) for it in items]
    )
    total_norm = math.sqrt(sum(sq_list))
    if total_norm <= max_norm:
        return
    scale = float(max_norm / (total_norm + 1e-6))

    def _dev_scale(item: tuple[torch.device, list[torch.Tensor]]) -> None:
        dev, grads = item
        with torch.cuda.device(dev) if dev.type == "cuda" else contextlib.nullcontext():
            torch._foreach_mul_(grads, scale)

    if pool is not None and len(items) > 1:
        list(pool.map(_dev_scale, items))
    else:
        for it in items:
            _dev_scale(it)


def _optimizer_device(opt: torch.optim.Optimizer) -> torch.device:
    for pg in opt.param_groups:
        for p in pg["params"]:
            return p.device
    return torch.device("cpu")


def _zero_grad_optimizers(
    optimizers: list[torch.optim.Optimizer],
    pool: ThreadPoolExecutor | None = None,
) -> None:
    def _zero(opt: torch.optim.Optimizer) -> None:
        dev = _optimizer_device(opt)
        with torch.cuda.device(dev) if dev.type == "cuda" else contextlib.nullcontext():
            opt.zero_grad(set_to_none=True)

    if pool is not None and len(optimizers) > 1:
        list(pool.map(_zero, optimizers))
    else:
        for opt in optimizers:
            _zero(opt)


def _step_optimizers(
    optimizers: list[torch.optim.Optimizer],
    pool: ThreadPoolExecutor | None = None,
) -> None:
    def _step(opt: torch.optim.Optimizer) -> None:
        dev = _optimizer_device(opt)
        with torch.cuda.device(dev) if dev.type == "cuda" else contextlib.nullcontext():
            opt.step()

    if pool is not None and len(optimizers) > 1:
        list(pool.map(_step, optimizers))
    else:
        for opt in optimizers:
            _step(opt)


def qad_streaming_layerwise_v4(
    *,
    src: Path,
    workdir: Path,
    wmap: dict[str, str],
    calib_ids: torch.Tensor,
    layer_metas: dict[str, dict[str, Any]],
    bits: tuple[int, ...],
    codebook: str,
    moe_layout: str,
    model_dtype: str,
    ex: Executor,
    fp: str,
    qad_mode: str = "auto",
    qad_steps: int = 100,
    qad_batch: int = 4,
    qad_val: int = 8,
    qad_lr_w: float = 2e-3,
    qad_lr_p: float = 1e-3,
    qad_lr_cb: float = 5e-3,
    qad_lr_cs: float = 1e-3,
    qad_layers: str | None = None,
    cleanup_encoded: bool = False,
    include: str | None = None,
    exclude: str | None = None,
    v4_opts: V4QadOptions | None = None,
    model_factory=None,
    log=print,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Run layer-wise QAD across encoded streaming layers, multi-GPU sharding MoE experts."""
    from .streaming_v4 import (
        _capture_layer0,
        _layer_activation_dtype,
        _materialize_pre_layers,
        _move_obj,
    )

    t0 = time.time()
    n_seq = int(calib_ids.shape[0])
    if n_seq < 2:
        raise ValueError(f"streaming QAD requires >= 2 sequences, got {n_seq}")
    if qad_mode not in ("auto", "ste", "scales"):
        raise ValueError(
            f"qad_mode must be 'auto', 'ste', or 'scales', got {qad_mode!r}"
        )

    eff_val = min(qad_val, max(1, n_seq // 4)) if n_seq <= qad_val else qad_val
    qc = QadConfig(
        steps=qad_steps,
        batch=qad_batch,
        val=eff_val,
        lr_w=qad_lr_w,
        lr_p=qad_lr_p,
    )
    train_idx, val_idx = split_indices(n_seq, qc)
    opts = v4_opts or v41_default_options()
    opts = V4QadOptions(
        train_codebook=opts.train_codebook,
        lr_cb=qad_lr_cb,
        final_lr_cb=opts.final_lr_cb,
        train_col_scale=opts.train_col_scale,
        lr_cs=qad_lr_cs,
        final_lr_cs=opts.final_lr_cs,
    )

    cfg = read_config_dict(src)
    model_type = cfg.get("model_type")
    resolved_dt = resolve_torch_dtype(model_dtype)
    target_dt = resolved_dt if isinstance(resolved_dt, torch.dtype) else None
    resolve_ckpt = make_resolver(wmap, model_type=model_type)

    model = model_factory() if model_factory is not None else build_meta_model(src)
    model.eval()
    layers_prefix, layers = find_layers(model)
    n_layers = len(layers)
    train_set = _parse_qad_layer_set(qad_layers, n_layers)

    enc_dir = workdir / "encoded"
    qad_dir = workdir / "qad_encoded"
    qad_dir.mkdir(parents=True, exist_ok=True)
    updated_metas = {k: dict(v) for k, v in layer_metas.items()}

    qad_fp = f"{fp}|qad:{qad_mode}:{qad_steps}:{qad_batch}:{eff_val}:{qad_lr_w}:{qad_lr_p}:{qad_lr_cb}:{qad_lr_cs}:{qad_layers}"
    quant_layer_ids = [
        li
        for li in range(n_layers)
        if updated_metas.get(f"layer_{li:03d}", {}).get("quantized_layers", 0) > 0
        and li in train_set
    ]
    all_cached = all(
        (qad_dir / f"layer_{li:03d}.json").is_file()
        and (qad_dir / f"layer_{li:03d}.safetensors").is_file()
        and _read_json(qad_dir / f"layer_{li:03d}.json").get("fp") == qad_fp
        for li in quant_layer_ids
    )
    if all_cached:
        per_layer_res = []
        for li in quant_layer_ids:
            tag = f"layer_{li:03d}"
            meta = _read_json(qad_dir / f"{tag}.json")
            meta["dir"] = str(qad_dir)
            updated_metas[tag] = meta
            per_layer_res.append(meta.get("qad_info", {"layer": li}))
        log(
            f"[streaming qad] reused cached QAD weights for all {len(quant_layer_ids)} layers"
        )
        return updated_metas, {
            "enabled": True,
            "mode": qad_mode,
            "requested_mode": qad_mode,
            "steps": qad_steps,
            "batch": qad_batch,
            "val": eff_val,
            "accepted_layers": sum(1 for r in per_layer_res if r.get("accepted")),
            "trained_layers": len(per_layer_res),
            "layers": per_layer_res,
            "elapsed_sec": round(time.time() - t0, 2),
        }

    devs = list(ex.devices)
    dev0 = devs[0]
    activate(dev0)
    for d in devs:
        activate(d)
    stager = PinnedWindow()

    _materialize_pre_layers(
        model, layers_prefix, src, wmap, model_type=model_type, target_dtype=target_dt
    )
    xt, seq_kwargs, mask_by_type, pos_emb_per_seq = _capture_layer0(
        model, layers, layers_prefix, calib_ids, cfg
    )
    xs = [h.clone() for h in xt]
    text_prefix = layers_prefix.rsplit(".", 1)[0]
    text_mod = model.get_submodule(text_prefix) if text_prefix else model
    for cname, child in text_mod.named_children():
        if cname not in ("layers", "norm", "hc_head"):
            release_module_to_meta(child)
    gc.collect()

    last_needed = max(quant_layer_ids, default=-1)
    per_layer_summary: list[dict[str, Any]] = []
    accepted_count = 0
    ste_used_any = False
    opt_pool = ThreadPoolExecutor(max_workers=len(devs)) if len(devs) > 1 else None

    def install_quantized(
        layer: nn.Module,
        li: int,
        st_path: Path,
        *,
        ste_latents: bool,
        preloaded: (
            tuple[
                dict[str, dict[str, dict[str, torch.Tensor]]],
                dict[str, HI2V4Tensor],
                dict[str, torch.Tensor],
            ]
            | None
        ) = None,
    ) -> tuple[
        list[FakeQuantFusedExpertsV4],
        dict[str, nn.Module],
        dict[str, tuple[str, str]],
        dict[str, Any],
    ]:
        if preloaded is None:
            stacks, singles, extra_tensors, _ = _load_encoded_layer(st_path, codebook)
        else:
            stacks, singles, extra_tensors = preloaded

        fq_experts_list: list[FakeQuantFusedExpertsV4] = []
        fq_linears: dict[str, nn.Module] = {}
        linear_ckpt: dict[str, tuple[str, str]] = {}

        # Match fused expert containers (e.g. `mlp.experts`).
        for mname, mod in list(layer.named_modules()):
            if not is_fused_experts(mod):
                continue
            full_pre = f"{layers_prefix}.{li}.{mname}"
            ckpt_gu = (
                resolve_ckpt(f"{full_pre}.gate_up_proj") or full_pre + ".gate_up_proj"
            )
            ckpt_pre = ckpt_gu.rsplit(".", 1)[0]
            if ckpt_pre in stacks:
                grps = stacks[ckpt_pre]
                e_cnt = int(mod.gate_up_proj.shape[0])
                gu_list = split_stack_v4(
                    grps["gate_up"], 2, codebook=codebook, col_seed=SEED_COL
                )
                dn_list_nested = split_stack_v4(
                    grps["down"], 1, codebook=codebook, col_seed=SEED_COL
                )
                dn_list = [p[0] for p in dn_list_nested]
                if len(dn_list) != e_cnt or len(gu_list) != e_cnt:
                    raise ValueError(
                        f"{ckpt_pre}: expert count {len(dn_list)} != {e_cnt}"
                    )
                fq_exp = FakeQuantFusedExpertsV4(
                    mod,
                    gu_list,
                    dn_list,
                    devs=devs,
                    ste_latents=ste_latents,
                    v4_opts=opts,
                )
                fq_exp._ckpt_pre = ckpt_pre  # type: ignore[attr-defined]
                fq_experts_list.append(fq_exp)
                layer.set_submodule(mname, fq_exp)

        # Match individual quantized linear layers if present (per-expert or dense).
        for mname, mod in list(layer.named_modules()):
            if not isinstance(mod, nn.Linear):
                continue
            full = f"{layers_prefix}.{li}.{mname}.weight"
            ckpt_w = resolve_ckpt(full) or full
            base = ckpt_w.removesuffix(".weight")
            if base in singles:
                qt0 = singles[base]
                if ste_latents:
                    fq_lin: nn.Module = FakeQuantLinearV4(
                        mod.weight.detach().float(),
                        qt0,
                        init="ptq",
                        units="step",
                        v4_opts=opts,
                    ).to(dev0)
                else:
                    b = mod.bias.detach().float() if mod.bias is not None else None
                    fq_lin = ScaleLinearV4(qt0, b, v4_opts=opts).to(dev0)
                fq_linears[mname] = fq_lin
                linear_ckpt[mname] = (base, ckpt_w)

        return (
            fq_experts_list,
            fq_linears,
            linear_ckpt,
            {
                "stacks": stacks,
                "singles": singles,
                "extra": extra_tensors,
            },
        )

    def layer_call_kwargs(
        li_obj: nn.Module, bi: int, dev: torch.device
    ) -> dict[str, Any]:
        lt = getattr(li_obj, "attention_type", None)
        override_mask = mask_by_type.get(lt) if lt is not None else None
        kw = _move_obj(seq_kwargs[bi], dev)
        if override_mask is not None:
            kw["attention_mask"] = _move_obj(override_mask, dev)
        if lt is not None and lt in pos_emb_per_seq[bi]:
            kw["position_embeddings"] = _move_obj(pos_emb_per_seq[bi][lt], dev)
        return kw

    def install_linear_forwards(
        layer: nn.Module, fq_linears: dict[str, nn.Module]
    ) -> list[tuple[nn.Linear, Any]]:
        saved_fwds: list[tuple[nn.Linear, Any]] = []
        for mname, fq in fq_linears.items():
            sub = layer.get_submodule(mname)
            assert isinstance(sub, nn.Linear)
            saved_fwds.append((sub, sub.forward))

            def _fwd(x, _fq=fq, _b=sub.bias):
                w = _fq() if isinstance(_fq, FakeQuantLinearV4) else _fq.weight()
                b = None if _b is None else _b.to(x.dtype)
                return F.linear(x, w.to(x.dtype), b)

            sub.forward = _fwd  # type: ignore[method-assign]
        return saved_fwds

    def save_qad_layer(
        li: int,
        tag: str,
        fq_experts_list: list[FakeQuantFusedExpertsV4],
        fq_linears: dict[str, nn.Module],
        linear_ckpt: dict[str, tuple[str, str]],
        extra_info: dict[str, Any],
        qad_info: dict[str, Any],
        accepted: bool,
    ) -> dict[str, Any]:
        orig_meta = updated_metas[tag]
        if not accepted:
            out_st = qad_dir / f"{tag}.safetensors"
            # Preserve exact encoded weights if QAD did not improve validation.
            src_st = (Path(orig_meta.get("dir", enc_dir)) / orig_meta["file"]).resolve()
            if src_st != out_st.resolve():
                tmp_st = out_st.with_suffix(".safetensors.tmp")
                with contextlib.suppress(FileNotFoundError):
                    tmp_st.unlink()
                try:
                    os.link(src_st, tmp_st)
                except OSError:
                    shutil.copy2(src_st, tmp_st)
                os.replace(tmp_st, out_st)
            new_meta = dict(orig_meta)
            new_meta.update(
                {
                    "fp": qad_fp,
                    "file": out_st.name,
                    "dir": str(qad_dir),
                    "qad_info": qad_info,
                }
            )
            atomic_json(qad_dir / f"{tag}.json", new_meta)
            return new_meta

        layer_tensors: dict[str, torch.Tensor] = dict(extra_info["extra"])
        q_bytes = 0
        q_weights = 0
        modeled_sum = 0.0
        total_rows = 0
        nb_counts = dict.fromkeys(bits, 0)
        q_count = 0

        def rec_qt(qt: HI2V4Tensor) -> None:
            nonlocal q_count, q_bytes, q_weights, modeled_sum, total_rows
            q_count += 1
            nw = qt.shape[0] * qt.shape[1]
            q_weights += nw
            q_bytes += tensor_nbytes_v4(qt)
            modeled_sum += tensor_bpw_v4(qt) * nw
            total_rows += qt.shape[0]
            for nb in bits:
                nb_counts[nb] += int((qt.row_nbits == nb).sum())

        for fq_exp in fq_experts_list:
            ckpt_pre = fq_exp._ckpt_pre  # type: ignore[attr-defined]
            gu_all, dn_all = fq_exp.export_stacks(only_visited=True)
            for pair in gu_all:
                for qt in pair:
                    rec_qt(qt)
            for pair in dn_all:
                for qt in pair:
                    rec_qt(qt)
            for fld, tens in build_stack_v4(gu_all).items():
                layer_tensors[f"{ckpt_pre}.gate_up.hi2v4_{fld}"] = tens
            for fld, tens in build_stack_v4(dn_all).items():
                layer_tensors[f"{ckpt_pre}.down.hi2v4_{fld}"] = tens

        for mname, fq_lin in fq_linears.items():
            base, _ = linear_ckpt[mname]
            qt_out = fq_lin.export()  # type: ignore[operator]
            rec_qt(qt_out)
            layer_tensors.update(to_tensors_v4(qt_out, base))

        out_st = qad_dir / f"{tag}.safetensors"
        tmp_st = out_st.with_suffix(".safetensors.tmp")
        save_file(layer_tensors, str(tmp_st), metadata={"format": "pt"})
        os.replace(tmp_st, out_st)
        new_meta = {
            "fp": qad_fp,
            "file": out_st.name,
            "dir": str(qad_dir),
            "quantized_layers": q_count,
            "quant_bytes": q_bytes,
            "quant_weights": q_weights,
            "modeled_bpw_sum": modeled_sum,
            "modeled_sum": modeled_sum,
            "total_rows": total_rows,
            "nb_counts": {str(b): v for b, v in nb_counts.items()},
            "groups_used": orig_meta.get("groups_used", []),
            "qad_info": qad_info,
        }
        atomic_json(qad_dir / f"{tag}.json", new_meta)
        return new_meta

    def maybe_cleanup_encoded(
        orig_meta: dict[str, Any], new_meta: dict[str, Any]
    ) -> None:
        if not cleanup_encoded:
            return
        enc_src = Path(orig_meta.get("dir", enc_dir)) / orig_meta["file"]
        qad_dst = Path(new_meta["dir"]) / new_meta["file"]
        if (
            enc_src.parent.resolve() == enc_dir.resolve()
            and enc_src.resolve() != qad_dst.resolve()
        ):
            with contextlib.suppress(OSError):
                enc_src.unlink()

    try:
        for li in range(last_needed + 1):
            t_layer = time.time()
            tag = f"layer_{li:03d}"
            cache_st = qad_dir / f"{tag}.safetensors"
            cache_meta = qad_dir / f"{tag}.json"
            has_quant = (
                tag in updated_metas
                and updated_metas[tag].get("quantized_layers", 0) > 0
            )

            if (
                has_quant
                and li in train_set
                and cache_st.is_file()
                and cache_meta.is_file()
            ):
                mdata = _read_json(cache_meta)
                if mdata.get("fp") == qad_fp:
                    orig_meta_before = updated_metas[tag]
                    mdata["dir"] = str(qad_dir)
                    updated_metas[tag] = mdata
                    maybe_cleanup_encoded(orig_meta_before, mdata)
                    per_layer_summary.append(mdata.get("qad_info", {"layer": li}))
                    if li < last_needed:
                        layer = layers[li]
                        open_handles: dict[str, Any] = {}
                        materialize_module_from_safetensors(
                            layer,
                            f"{layers_prefix}.{li}",
                            src,
                            wmap,
                            model_type=model_type,
                            target_dtype=target_dt,
                            open_handles=open_handles,
                        )
                        module_to_device(layer, dev0)
                        layer.eval()
                        ldtype = _layer_activation_dtype(layer, xt[0].dtype)
                        with torch.no_grad():
                            for bi in range(len(xt)):
                                ht_in = stager.to_device(xt[bi], dev0, ldtype)
                                ot = _out(
                                    layer(ht_in, **layer_call_kwargs(layer, bi, dev0))
                                )
                                xt[bi] = stager.to_host(ot.detach())
                        fq_exps, fq_lins, _lc, _ex = install_quantized(
                            layer, li, cache_st, ste_latents=False
                        )
                        saved_fwds = install_linear_forwards(layer, fq_lins)
                        for fq_e in fq_exps:
                            fq_e.prepare_step(grad=False)
                        try:
                            with torch.no_grad():
                                for bi in range(len(xs)):
                                    hs_in = stager.to_device(xs[bi], dev0, ldtype)
                                    os_t = _out(
                                        layer(
                                            hs_in, **layer_call_kwargs(layer, bi, dev0)
                                        )
                                    )
                                    xs[bi] = stager.to_host(os_t.detach())
                        finally:
                            for fq_e in fq_exps:
                                fq_e.clear_cache()
                        for sub, orig_f in saved_fwds:
                            sub.forward = orig_f  # type: ignore[method-assign]
                        for fq_e in fq_exps:
                            fq_e.close()
                        release_module_to_meta(layer)
                        open_handles.clear()
                        del fq_exps, fq_lins
                    continue

            t_teacher0 = time.time()
            layer = layers[li]
            open_handles = {}
            materialize_module_from_safetensors(
                layer,
                f"{layers_prefix}.{li}",
                src,
                wmap,
                model_type=model_type,
                target_dtype=target_dt,
                open_handles=open_handles,
            )
            module_to_device(layer, dev0)
            layer.eval()
            for p in layer.parameters():
                p.requires_grad_(False)
            ldtype = _layer_activation_dtype(layer, xt[0].dtype)

            # 1. Exact teacher outputs for all calibration sequences.
            yt: list[torch.Tensor] = [None] * len(xt)  # type: ignore[list-item]
            with torch.no_grad():
                for bi in range(len(xt)):
                    ht_in = stager.to_device(xt[bi], dev0, ldtype)
                    ot = _out(layer(ht_in, **layer_call_kwargs(layer, bi, dev0)))
                    yt[bi] = stager.to_host(ot.detach())
                    xt[bi] = yt[bi]
                    del ht_in, ot
            teacher_s = time.time() - t_teacher0

            if not has_quant or li not in train_set:
                if li < last_needed:
                    with torch.no_grad():
                        for bi in range(len(xs)):
                            hs_in = stager.to_device(xs[bi], dev0, ldtype)
                            os_t = _out(
                                layer(hs_in, **layer_call_kwargs(layer, bi, dev0))
                            )
                            xs[bi] = stager.to_host(os_t.detach())
                            del hs_in, os_t
                release_module_to_meta(layer)
                open_handles.clear()
                for d in devs:
                    if d.type == "cuda":
                        with torch.cuda.device(d):
                            torch.cuda.empty_cache()
                gc.collect()
                continue

            t_init0 = time.time()
            orig_meta_before = dict(updated_metas[tag])
            st_src_path = (
                Path(orig_meta_before.get("dir", enc_dir)) / orig_meta_before["file"]
            )
            stacks_pre, singles_pre, extra_pre, latent_b = _load_encoded_layer(
                st_src_path, codebook
            )
            ste_latents = _choose_ste_latents(qad_mode, devs, latent_b)
            ste_used_any = ste_used_any or ste_latents

            # Restore original fused module reference after finishing QAD on `layer`.
            saved_children = {
                mname: layer.get_submodule(mname)
                for mname, mod in layer.named_modules()
                if is_fused_experts(mod)
            }
            fq_exps, fq_lins, linear_ckpt, extra_info = install_quantized(
                layer,
                li,
                st_src_path,
                ste_latents=ste_latents,
                preloaded=(stacks_pre, singles_pre, extra_pre),
            )
            del stacks_pre, singles_pre, extra_pre
            saved_fwds = install_linear_forwards(layer, fq_lins)

            @torch.no_grad()
            def eval_val(
                cur_layer=layer,
                cur_dt=ldtype,
                cur_xs=xs,
                cur_yt=yt,
                cur_fq_exps=fq_exps,
            ) -> float:
                for fq_e in cur_fq_exps:
                    fq_e.prepare_step(grad=False)
                loss_sum = 0.0
                try:
                    for i in val_idx:
                        h_in = stager.to_device(cur_xs[i], dev0, cur_dt)
                        out_s = _out(
                            cur_layer(h_in, **layer_call_kwargs(cur_layer, i, dev0))
                        )
                        tgt = stager.to_device(cur_yt[i], dev0).float()
                        loss_sum += float(_nmse(out_s.float(), tgt).item())
                        del h_in, out_s, tgt
                finally:
                    for fq_e in cur_fq_exps:
                        fq_e.clear_cache()
                return loss_sum / max(len(val_idx), 1)

            val0 = eval_val()
            best_val = val0
            best_exp_states = [fq_e.snapshot_params() for fq_e in fq_exps]
            best_lin_states = [
                {
                    k: p.detach().cpu().clone()
                    for k, p in fq_l.named_parameters()
                    if p.requires_grad
                }
                for fq_l in fq_lins.values()
            ]

            # Build per-device optimizers + cosine schedulers.
            optimizers: list[torch.optim.Optimizer] = []
            for fq_e in fq_exps:
                optimizers.extend(
                    fq_e.make_optimizers(qad_lr_w, qad_lr_p, qad_lr_cb, qad_lr_cs)
                )
            if fq_lins:
                lin_pgs: list[dict[str, Any]] = []
                lat_l, prm_l = [], []
                for fq_l in fq_lins.values():
                    if isinstance(fq_l, FakeQuantLinearV4):
                        a, b = fq_l.param_groups()
                        lat_l.extend(a)
                        prm_l.extend(b)
                    else:
                        for p in fq_l.parameters():
                            if p.requires_grad:
                                prm_l.append(p)
                if lat_l:
                    lin_pgs.append({"params": lat_l, "lr": qad_lr_w})
                if prm_l:
                    lin_pgs.append({"params": prm_l, "lr": qad_lr_p})
                if lin_pgs:
                    with (
                        torch.cuda.device(dev0)
                        if dev0.type == "cuda"
                        else contextlib.nullcontext()
                    ):
                        try:
                            optimizers.append(
                                torch.optim.AdamW(
                                    lin_pgs,
                                    weight_decay=0.0,
                                    fused=(dev0.type == "cuda"),
                                )
                            )
                        except (RuntimeError, ValueError):
                            optimizers.append(
                                torch.optim.AdamW(lin_pgs, weight_decay=0.0)
                            )

            warm = max(1, int(0.1 * qad_steps))

            def lr_scale(
                s: int, w_steps: int = warm, tot_steps: int = qad_steps
            ) -> float:
                if s < w_steps:
                    return (s + 1) / w_steps
                return 0.5 * (
                    1.0
                    + math.cos(math.pi * (s - w_steps) / max(1, tot_steps - w_steps))
                )

            schedulers = [
                torch.optim.lr_scheduler.LambdaLR(opt, lr_scale) for opt in optimizers
            ]
            init_s = time.time() - t_init0

            t_train0 = time.time()
            gen = torch.Generator().manual_seed(17 + li)
            order: list[int] = []
            every = max(1, qad_steps // 2)
            for step in range(qad_steps):
                _zero_grad_optimizers(optimizers, opt_pool)
                batches, order = _sample_batches(order, qad_batch, 1, train_idx, gen)
                batch = batches[0]
                for fq_e in fq_exps:
                    fq_e.prepare_step(grad=True)
                try:
                    for bi in batch:
                        h_in = stager.to_device(xs[bi], dev0, ldtype)
                        out_s = _out(layer(h_in, **layer_call_kwargs(layer, bi, dev0)))
                        tgt = stager.to_device(yt[bi], dev0).float()
                        loss = _nmse(out_s.float(), tgt) / len(batch)
                        loss.backward()
                        del h_in, out_s, tgt, loss
                    for fq_e in fq_exps:
                        fq_e.finish_step()
                finally:
                    for fq_e in fq_exps:
                        fq_e.clear_cache()
                _clip_grad_norm_multi_device(optimizers, 1.0, opt_pool)
                _step_optimizers(optimizers, opt_pool)
                for sc in schedulers:
                    sc.step()
                for fq_e in fq_exps:
                    fq_e.project()
                for fq_l in fq_lins.values():
                    fq_l.project()  # type: ignore[operator]

                if (step + 1) % every == 0 or (step + 1) == qad_steps:
                    v_cur = eval_val()
                    if v_cur < best_val:
                        best_val = v_cur
                        best_exp_states = [fq_e.snapshot_params() for fq_e in fq_exps]
                        best_lin_states = [
                            {
                                k: p.detach().cpu().clone()
                                for k, p in fq_l.named_parameters()
                                if p.requires_grad
                            }
                            for fq_l in fq_lins.values()
                        ]

            accepted = best_val < val0
            if accepted:
                accepted_count += 1
            if accepted or li < last_needed:
                for fq_e, st_p in zip(fq_exps, best_exp_states):
                    fq_e.restore_params(st_p)
                for fq_l, st_cpu in zip(fq_lins.values(), best_lin_states):
                    pmap = dict(fq_l.named_parameters())
                    with torch.no_grad():
                        for k, v in st_cpu.items():
                            pmap[k].data.copy_(v.to(dev0))
            train_s = time.time() - t_train0

            t_export0 = time.time()
            visited_cnt = sum(
                sum(len(sh.visited) for sh in fq_e.shards) for fq_e in fq_exps
            )
            total_exp = sum(fq_e.num_experts for fq_e in fq_exps)
            qad_info: dict[str, Any] = {
                "layer": li,
                "mode": "ste" if ste_latents else "scales",
                "val_before": val0,
                "val_after": best_val,
                "accepted": accepted,
                "visited_experts": visited_cnt,
                "total_experts": total_exp,
                "teacher_sec": round(teacher_s, 2),
                "init_sec": round(init_s, 2),
                "train_sec": round(train_s, 2),
            }
            new_meta = save_qad_layer(
                li, tag, fq_exps, fq_lins, linear_ckpt, extra_info, qad_info, accepted
            )
            updated_metas[tag] = new_meta
            maybe_cleanup_encoded(orig_meta_before, new_meta)
            export_s = time.time() - t_export0

            t_prop0 = time.time()
            # Propagate student hidden states to next layer when downstream layers need QAD.
            if li < last_needed:
                for fq_e in fq_exps:
                    fq_e.prepare_step(grad=False)
                try:
                    with torch.no_grad():
                        for bi in range(len(xs)):
                            hs_in = stager.to_device(xs[bi], dev0, ldtype)
                            os_t = _out(
                                layer(hs_in, **layer_call_kwargs(layer, bi, dev0))
                            )
                            xs[bi] = stager.to_host(os_t.detach())
                            del hs_in, os_t
                finally:
                    for fq_e in fq_exps:
                        fq_e.clear_cache()
            prop_s = time.time() - t_prop0

            for mname, orig_mod in saved_children.items():
                layer.set_submodule(mname, orig_mod)
            for sub, orig_f in saved_fwds:
                sub.forward = orig_f  # type: ignore[method-assign]
            for fq_e in fq_exps:
                fq_e.close()
            release_module_to_meta(layer)
            open_handles.clear()
            yt.clear()
            del (
                fq_exps,
                fq_lins,
                optimizers,
                schedulers,
                best_exp_states,
                best_lin_states,
            )
            for d in devs:
                if d.type == "cuda":
                    with torch.cuda.device(d):
                        torch.cuda.empty_cache()
            gc.collect()

            elapsed_s = time.time() - t_layer
            qad_info["export_sec"] = round(export_s, 2)
            qad_info["prop_sec"] = round(prop_s, 2)
            qad_info["elapsed_sec"] = round(elapsed_s, 2)
            atomic_json(qad_dir / f"{tag}.json", new_meta)
            per_layer_summary.append(qad_info)
            ms_per_step = (train_s * 1000.0) / max(qad_steps, 1)
            log(
                f"[streaming qad] layer {li:02d}/{n_layers - 1}: "
                f"mode={'ste' if ste_latents else 'scales'} "
                f"val_nmse {val0:.5f}->{best_val:.5f} "
                f"({'ACCEPT' if accepted else 'KEEP-PTQ'}, "
                f"visited={visited_cnt}/{total_exp}, "
                f"teacher={teacher_s:.1f}s init={init_s:.1f}s "
                f"train={train_s:.1f}s ({ms_per_step:.0f}ms/step) "
                f"export={export_s:.1f}s prop={prop_s:.1f}s total={elapsed_s:.1f}s)"
            )
    finally:
        if opt_pool is not None:
            opt_pool.shutdown(wait=True)

    gc.collect()
    return updated_metas, {
        "enabled": True,
        "mode": "ste" if ste_used_any else "scales",
        "requested_mode": qad_mode,
        "steps": qad_steps,
        "batch": qad_batch,
        "val": eff_val,
        "accepted_layers": accepted_count,
        "trained_layers": len(per_layer_summary),
        "layers": per_layer_summary,
        "elapsed_sec": round(time.time() - t0, 2),
    }
