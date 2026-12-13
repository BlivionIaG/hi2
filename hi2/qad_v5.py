# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the hi2 project
"""Streaming layer-wise QAD for HI2 v5.0 (``A8-STE``, signed ``int8`` ``cb_i8``, and opt-in RFS).

Streams one decoder layer at a time in native checkpoint dtype, captures exact
teacher outputs on CPU/GPU, optimizes ``HI2V5Tensor`` parameters under live
``pertok_sym_int8`` activation quantization (``A8-STE``), validates improvement on
held-out calibration batches, and writes updated ``hi2v5_*`` safetensors cleanly.
"""

from __future__ import annotations

import gc
import math
import os
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file
from torch import nn
from torch.utils.checkpoint import checkpoint

from .checkpoint import _read_json, make_resolver
from .executor import Executor, activate
from .format_v5 import (
    GROUPS_V5,
    PART_GROUP_V5,
    QUANT_NBITS_V5,
    ROW_GROUP_V5,
    TENSOR_PREFIX_V5,
    HI2V5Tensor,
    assemble_v5_from_blocks,
    build_stack_v5,
    codebook_i8_v5,
    effective_codebook_i8_v5,
    from_tensors_v5,
    pack_codes_v5,
    split_stack_v5,
    tensor_bpw_v5,
    tensor_nbytes_v5,
    to_tensors_v5,
    unpack_codes_v5,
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
    ExpertMLP,
    UnfusedExperts,
    expert_parts,
    is_moe_w13_name,
    unfuse_experts,
)
from .pinned import PinnedWindow, module_to_device
from .qad_common import (
    _codebook_surrogate,
    _rfs_codebook_grad_scale,
    _validate_surrogate,
)
from .runtime import atomic_json
from .transform import _col_signs, fwht_ortho, rot_1d, rot_rows_1d


def _ste_round_i8(
    x: torch.Tensor,
    *,
    surrogate: str = "ste",
    rfs_amp: float = 0.0,
    rfs_norm: bool = True,
) -> torch.Tensor:
    xc = x.clamp(-127.0, 127.0)
    q = torch.round(xc)
    diff = xc - xc.detach()
    if surrogate == "rfs" and rfs_amp > 0.0:
        # Uniform unit-step integer lattice in [-127, 127]
        grid = torch.arange(-127, 128, dtype=xc.dtype, device=xc.device)
        g = _rfs_codebook_grad_scale(xc, grid, rfs_amp, normalize=rfs_norm)
        return q + g * diff
    return q + diff


def a8_pertok_ste(x_rot: torch.Tensor) -> torch.Tensor:
    """Differentiable per-token symmetric ``int8`` quantization in FWHT domain (``A8-STE``)."""
    amax = x_rot.detach().abs().amax(dim=-1, keepdim=True)
    delta = (amax / 127.0).clamp_min(1e-12)
    q = torch.round(x_rot / delta).clamp(-127.0, 127.0) * delta
    q = torch.where(amax == 0, torch.zeros_like(q), q)
    return x_rot + (q - x_rot).detach()


def _rot_in_diff(
    x: torch.Tensor,
    col_scale: torch.Tensor | None,
    h_mat: torch.Tensor,
    dr: torch.Tensor,
    rot_in: int,
) -> torch.Tensor:
    xf = x.float()
    if col_scale is not None:
        xf = xf / col_scale.clamp_min(1e-12)
    ct = xf.shape[-1] // rot_in
    z = xf.reshape(*xf.shape[:-1], ct, rot_in) * dr
    return torch.matmul(z, h_mat).reshape(xf.shape)


def _unrot_out_diff(
    y: torch.Tensor, h_mat: torch.Tensor, dl: torch.Tensor, rot_out: int
) -> torch.Tensor:
    yf = y.float()
    rt = yf.shape[-1] // rot_out
    z = yf.reshape(*yf.shape[:-1], rt, rot_out)
    return (torch.matmul(z, h_mat) * dl).reshape(yf.shape)


_ROT_CACHE: dict[tuple[Any, ...], torch.Tensor] = {}


def _get_rot_matrix(tile: int, device: torch.device) -> torch.Tensor:
    key = ("h", int(tile), str(device))
    mat = _ROT_CACHE.get(key)
    if mat is None:
        mat = fwht_ortho(torch.eye(tile, dtype=torch.float32, device=device), axis=-1)
        _ROT_CACHE[key] = mat
    return mat


def _get_rot_signs(
    count: int, seed: int, off: int, tile: int, device: torch.device
) -> torch.Tensor:
    key = ("s", int(count), int(seed), int(off), int(tile), str(device))
    sig = _ROT_CACHE.get(key)
    if sig is None:
        sig = _col_signs(count, seed, off, torch.float32, device, tile=tile)
        _ROT_CACHE[key] = sig
    return sig


class FakeQuantLinearV5(nn.Module):
    """Differentiable ``HI2V5Tensor`` wrapper for layerwise ``A8-STE`` + ``cb_i8`` QAD."""

    def __init__(
        self,
        qt: HI2V5Tensor,
        *,
        name: str,
        bias: torch.Tensor | None = None,
        init_weight: torch.Tensor | None = None,
        ste_latents: bool = False,
        train_codebook: bool = True,
        train_col_scale: bool = True,
        surrogate: str = "ste",
        rfs_amp: float = 0.184,
        rfs_norm: bool = True,
        device: torch.device | str | None = None,
    ):
        super().__init__()
        _validate_surrogate(surrogate, rfs_amp)
        self._orig_qt = qt
        self.name = name
        self.r, self.k = qt.shape
        self.rot_in = qt.rot_in
        self.rot_out = qt.rot_out
        self.ste_latents = bool(ste_latents)
        self.surrogate = surrogate
        self.rfs_amp = float(rfs_amp)
        self.rfs_norm = bool(rfs_norm)
        work_dev = torch.device(device) if device is not None else torch.device("cpu")

        with torch.cuda.device(work_dev) if work_dev.type == "cuda" else nullcontext():
            if bias is not None:
                self.register_buffer(
                    "bias", bias.detach().to(work_dev, dtype=torch.float32).clone()
                )
            else:
                self.bias = None

            self.register_buffer(
                "base_row_scale",
                qt.row_scale.detach().to(work_dev, dtype=torch.float32).clone(),
            )
            self.scale_mult = nn.Parameter(
                torch.ones_like(self.base_row_scale, device=work_dev)
            )
            can_cs = (not is_moe_w13_name(name)) and (
                qt.col_scale is not None or train_col_scale
            )
            if qt.col_scale is not None:
                cs0 = qt.col_scale.detach().to(work_dev, dtype=torch.float32).clone()
            elif can_cs:
                cs0 = torch.ones(self.k, dtype=torch.float32, device=work_dev)
            else:
                cs0 = None
            if can_cs and cs0 is not None:
                self.register_buffer("col_scale_base", cs0)
                self.cs_mult: nn.Parameter | None = (
                    nn.Parameter(
                        torch.ones(self.k, dtype=torch.float32, device=work_dev)
                    )
                    if train_col_scale
                    else None
                )
            else:
                self.col_scale_base = None
                self.cs_mult = None

            # Store rotation metadata (shared H matrices & sign vectors live in _ROT_CACHE).
            self.rot_ct = self.k // self.rot_in
            self.rot_rt = self.r // self.rot_out if self.rot_out > 1 else 0

            z_true_all: torch.Tensor | None = None
            if self.ste_latents and init_weight is not None:
                w_dev = (
                    init_weight.device
                    if init_weight.device.type != "meta"
                    else work_dev
                )
                wf = init_weight.detach().to(w_dev, dtype=torch.float32)
                if qt.col_scale is not None:
                    wf = wf * qt.col_scale.detach().to(w_dev, dtype=torch.float32)
                w_rot_init = rot_1d(
                    wf, col_seed=qt.col_seed, col_off=qt.col_off, tile=qt.rot_in
                )
                if qt.rot_out > 1:
                    w_rot_init = rot_rows_1d(
                        w_rot_init,
                        row_seed=qt.row_seed,
                        row_off=qt.row_off,
                        tile=qt.rot_out,
                    )
                rs_safe = self.base_row_scale.clamp_min(1e-12).to(w_dev).unsqueeze(-1)
                z_true_all = (w_rot_init / rs_safe).clamp(-127.0, 127.0).to(work_dev)
                del wf, w_rot_init, rs_safe

            # Normalize STE weight latents and codebook tables by mean codebook step
            # size (matching HI2 v4.1 units="step") so v4.1 AdamW learning rates act at
            # ~1/10th to ~1/2 of a quantization bin without overshooting.
            bo = qt.block_off.to(torch.int64).tolist()
            bn = qt.block_nbits.to(torch.int64).tolist()
            self.blocks_meta = [
                (g, g * ROW_GROUP_V5, min(ROW_GROUP_V5, self.r - g * ROW_GROUP_V5), nb)
                for g, nb in enumerate(bn)
            ]
            widths = sorted(set(bn))
            uniform_nb = widths[0] if len(widths) == 1 else None
            cb_steps: dict[int, float] = {}
            cb_tables_f: dict[int, torch.Tensor] = {}
            for nb in widths:
                if nb != 8:
                    cb0 = effective_codebook_i8_v5(qt, nb).to(
                        work_dev, dtype=torch.float32
                    )
                    cb_tables_f[nb] = cb0
                    cb_steps[nb] = max(float((cb0[1:] - cb0[:-1]).mean().item()), 1e-6)

            self._cb_step: dict[int, float] = cb_steps
            self._uniform_nb: int | None = None
            self._uniform_ste_nb: int | None = None
            codes_dev = qt.codes.to(work_dev)

            if uniform_nb is not None and (self.r % ROW_GROUP_V5 == 0):
                nb = uniform_nb
                wr = (self.k * nb) // 32
                dec_all = unpack_codes_v5(codes_dev.reshape(self.r, wr), nb)
                step_nb = 1.0 if nb == 8 else cb_steps[nb]
                self.register_buffer(
                    "step_unit",
                    torch.full(
                        (self.r, 1), step_nb, dtype=torch.float32, device=work_dev
                    ),
                )
                if self.ste_latents:
                    self._uniform_ste_nb = nb
                    if nb == 8:
                        dec_f = dec_all.float()
                        if z_true_all is not None:
                            dec_f = torch.minimum(
                                torch.maximum(z_true_all, dec_f - 0.49), dec_f + 0.49
                            )
                        w_lat_t = dec_f
                    else:
                        cb0 = cb_tables_f[nb]
                        dec_l = dec_all.to(torch.int64)
                        if z_true_all is not None:
                            bounds0 = 0.5 * (cb0[:-1] + cb0[1:])
                            m127 = torch.tensor(
                                [-127.0], dtype=torch.float32, device=work_dev
                            )
                            p127 = torch.tensor(
                                [127.0], dtype=torch.float32, device=work_dev
                            )
                            lo_b = torch.cat([m127, bounds0 + 1e-3])
                            hi_b = torch.cat([bounds0 - 1e-3, p127])
                            z_cell = torch.minimum(
                                torch.maximum(z_true_all, lo_b[dec_l]), hi_b[dec_l]
                            )
                            zero_rs = self.base_row_scale <= 0
                            if bool(zero_rs.any()):
                                z_cell = torch.where(
                                    zero_rs.unsqueeze(-1), cb0[dec_l], z_cell
                                )
                            w_lat_t = z_cell / step_nb
                        else:
                            w_lat_t = cb0[dec_l] / step_nb
                    self.w_lat: nn.Parameter | None = nn.Parameter(w_lat_t.contiguous())
                else:
                    self.w_lat = None
                    self._uniform_nb = nb
                    self.register_buffer("codes_uniform", dec_all.contiguous())
            else:
                lat_parts: list[torch.Tensor] = []
                step_parts: list[torch.Tensor] = []
                unpacked_parts: list[torch.Tensor] = []
                for g, r0, br, nb in self.blocks_meta:
                    wr = (self.k * nb) // 32
                    wslice = codes_dev[bo[g] : bo[g + 1]].reshape(br, wr)
                    dec = unpack_codes_v5(wslice, nb)
                    step_nb = 1.0 if nb == 8 else cb_steps[nb]
                    step_parts.append(
                        torch.full(
                            (br, 1), step_nb, dtype=torch.float32, device=work_dev
                        )
                    )
                    if self.ste_latents:
                        if nb == 8:
                            dec_f = dec.float()
                            if z_true_all is not None:
                                z_cell = torch.minimum(
                                    torch.maximum(
                                        z_true_all[r0 : r0 + br], dec_f - 0.49
                                    ),
                                    dec_f + 0.49,
                                )
                                lat_parts.append(z_cell)
                            else:
                                lat_parts.append(dec_f)
                        else:
                            cb0 = cb_tables_f[nb]
                            dec_l = dec.to(torch.int64)
                            if z_true_all is not None:
                                bounds0 = 0.5 * (cb0[:-1] + cb0[1:])
                                m127 = torch.tensor(
                                    [-127.0], dtype=torch.float32, device=work_dev
                                )
                                p127 = torch.tensor(
                                    [127.0], dtype=torch.float32, device=work_dev
                                )
                                lo_b = torch.cat([m127, bounds0 + 1e-3])
                                hi_b = torch.cat([bounds0 - 1e-3, p127])
                                z_cell = torch.minimum(
                                    torch.maximum(
                                        z_true_all[r0 : r0 + br], lo_b[dec_l]
                                    ),
                                    hi_b[dec_l],
                                )
                                zero_rs = self.base_row_scale[r0 : r0 + br] <= 0
                                if bool(zero_rs.any()):
                                    z_cell = torch.where(
                                        zero_rs.unsqueeze(-1), cb0[dec_l], z_cell
                                    )
                                lat_parts.append(z_cell / step_nb)
                            else:
                                lat_parts.append(cb0[dec_l] / step_nb)
                    else:
                        unpacked_parts.append(dec)
                self.register_buffer("step_unit", torch.cat(step_parts, dim=0))
                if self.ste_latents:
                    self.w_lat = nn.Parameter(torch.cat(lat_parts, dim=0).contiguous())
                    if uniform_nb is not None:
                        self._uniform_ste_nb = uniform_nb
                else:
                    self.w_lat = None
                    if uniform_nb is not None:
                        self._uniform_nb = uniform_nb
                        self.register_buffer(
                            "codes_uniform",
                            torch.cat(unpacked_parts, dim=0).contiguous(),
                        )
                    else:
                        for (g, _r0, _br, _nb), dec in zip(
                            self.blocks_meta, unpacked_parts
                        ):
                            self.register_buffer(f"blk_codes_{g}", dec)

            self.cb_params = nn.ParameterDict()
            for nb in widths:
                if nb in QUANT_NBITS_V5 and train_codebook:
                    cb0 = cb_tables_f[nb]
                    self.cb_params[str(nb)] = nn.Parameter(
                        (cb0 / self._cb_step[nb]).contiguous()
                    )

    def _effective_rs(self) -> torch.Tensor:
        return (self.base_row_scale * self.scale_mult.clamp(0.1, 10.0)).clamp_min(1e-8)

    def _effective_cs(self) -> torch.Tensor | None:
        if self.col_scale_base is None:
            return None
        if self.cs_mult is None:
            return self.col_scale_base
        return (self.col_scale_base * self.cs_mult).clamp(0.05, 20.0)

    @torch.no_grad()
    def project(self) -> None:
        self.scale_mult.clamp_(0.1, 10.0)
        if self.cs_mult is not None and self.col_scale_base is not None:
            base = self.col_scale_base.clamp_min(1e-12)
            self.cs_mult.clamp_(0.05 / base, 20.0 / base)
        for nb_s, prm in self.cb_params.items():
            lim = 127.0 / self._cb_step[int(nb_s)]
            prm.clamp_(-lim, lim)
            prm.copy_(prm.sort().values)

    def _cb_i8(self, nb: int, device: torch.device) -> torch.Tensor | None:
        nb_s = str(nb)
        if nb_s in self.cb_params:
            return _ste_round_i8(
                self.cb_params[nb_s] * self._cb_step[nb],
                surrogate=self.surrogate,
                rfs_amp=self.rfs_amp,
                rfs_norm=self.rfs_norm,
            )
        return None

    def _quantize_ste(
        self, z_i8: torch.Tensor, nb: int, cb_i8: torch.Tensor | None
    ) -> torch.Tensor:
        if nb == 8:
            return _ste_round_i8(
                z_i8,
                surrogate=self.surrogate,
                rfs_amp=self.rfs_amp,
                rfs_norm=self.rfs_norm,
            )
        cb = (
            cb_i8
            if cb_i8 is not None
            else codebook_i8_v5(nb, self._orig_qt.codebook, z_i8.device).float()
        )
        cb_d = cb.detach()
        zc = z_i8.clamp(cb_d[0], cb_d[-1])
        bounds = 0.5 * (cb_d[:-1] + cb_d[1:])
        q = torch.bucketize(zc.detach().contiguous(), bounds)
        return _codebook_surrogate(
            zc, cb_d, cb, q, self.surrogate, self.rfs_amp, self.rfs_norm
        )

    def _effective_stored_weight(self) -> torch.Tensor:
        rs = self._effective_rs().unsqueeze(-1)
        if self._uniform_ste_nb is not None and self.w_lat is not None:
            nb = self._uniform_ste_nb
            cb = None if nb == 8 else self._cb_i8(nb, self.w_lat.device)
            return self._quantize_ste(self.w_lat * self.step_unit, nb, cb) * rs
        if self._uniform_nb is not None:
            nb = self._uniform_nb
            if nb == 8:
                qv = self.codes_uniform.float()
            else:
                cb = self._cb_i8(nb, rs.device)
                if cb is None:
                    cb = codebook_i8_v5(nb, self._orig_qt.codebook, rs.device).float()
                qv = cb[self.codes_uniform.to(torch.int64)]
            return qv * rs
        return self._reconstruct_stored_weight()

    def _reconstruct_stored_weight(self) -> torch.Tensor:
        w_parts: list[torch.Tensor] = []
        cb_map = {
            int(nb_s): self._cb_i8(int(nb_s), self.base_row_scale.device)
            for nb_s in self.cb_params
        }
        rs = self._effective_rs()
        for g, r0, br, nb in self.blocks_meta:
            if self.ste_latents and self.w_lat is not None:
                qv = self._quantize_ste(
                    self.w_lat[r0 : r0 + br] * self.step_unit[r0 : r0 + br],
                    nb,
                    cb_map.get(nb),
                )
            else:
                codes = (
                    self.codes_uniform[r0 : r0 + br]
                    if self._uniform_nb is not None
                    else getattr(self, f"blk_codes_{g}")
                )
                if nb == 8:
                    qv = codes.float()
                else:
                    cb = cb_map.get(nb)
                    if cb is None:
                        cb = codebook_i8_v5(
                            nb, self._orig_qt.codebook, codes.device
                        ).float()
                    qv = cb[codes.to(torch.int64)]
            w_parts.append(rs[r0 : r0 + br].unsqueeze(-1) * qv)
        return torch.cat(w_parts, dim=0)

    def _forward_from_xq(
        self, x_q: torch.Tensor, out_dtype: torch.dtype
    ) -> torch.Tensor:
        if self._uniform_ste_nb is not None and self.w_lat is not None:
            nb = self._uniform_ste_nb
            cb = None if nb == 8 else self._cb_i8(nb, x_q.device)
            qv = self._quantize_ste(self.w_lat * self.step_unit, nb, cb)
            y = F.linear(x_q, qv) * self._effective_rs()
        elif self._uniform_nb is not None:
            nb = self._uniform_nb
            if nb == 8:
                qv = self.codes_uniform.float()
            else:
                cb = self._cb_i8(nb, x_q.device)
                if cb is None:
                    cb = codebook_i8_v5(nb, self._orig_qt.codebook, x_q.device).float()
                qv = cb[self.codes_uniform.to(torch.int64)]
            y = F.linear(x_q, qv) * self._effective_rs()
        else:
            w_stored = self._reconstruct_stored_weight()
            y = F.linear(x_q, w_stored)

        if self.rot_out > 1:
            qt0 = self._orig_qt
            h_out = _get_rot_matrix(self.rot_out, x_q.device)
            dl = _get_rot_signs(
                self.rot_rt, qt0.row_seed, qt0.row_off, self.rot_out, x_q.device
            )
            y = _unrot_out_diff(y, h_out, dl, self.rot_out)
        if self.bias is not None:
            y = y + self.bias
        return y.to(out_dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        cs = self._effective_cs()
        qt0 = self._orig_qt
        h_in = _get_rot_matrix(self.rot_in, x.device)
        dr = _get_rot_signs(
            self.rot_ct, qt0.col_seed, qt0.col_off, self.rot_in, x.device
        )
        x_rot = _rot_in_diff(x, cs, h_in, dr, self.rot_in)
        x_q = a8_pertok_ste(x_rot)
        return self._forward_from_xq(x_q, x.dtype)

    @torch.no_grad()
    def export_v5(self) -> HI2V5Tensor:
        qt0 = self._orig_qt
        work_dev = self.scale_mult.device
        rs_out = (
            (self.base_row_scale * self.scale_mult.detach().clamp(0.1, 10.0))
            .clamp_min(0.0)
            .to(torch.float32)
            .cpu()
        )
        cs_raw = self._effective_cs()
        cs_out = None
        if cs_raw is not None and not is_moe_w13_name(self.name):
            cs_out = cs_raw.detach().clamp(0.05, 20.0).to(torch.float16).cpu()

        cbt_out: dict[int, torch.Tensor] | None = None
        cbt_dev: dict[int, torch.Tensor] = {}
        if len(self.cb_params) > 0:
            cbt_out = {}
            for nb_s, prm in self.cb_params.items():
                nb = int(nb_s)
                vals = (
                    (prm.detach() * self._cb_step[nb])
                    .round()
                    .clamp(-127, 127)
                    .to(torch.int8)
                    .cpu()
                )
                for i in range(1, vals.numel()):
                    if int(vals[i]) < int(vals[i - 1]):
                        vals[i] = vals[i - 1]
                cbt_out[nb] = vals
                cbt_dev[nb] = vals.to(work_dev, dtype=torch.float32)

        def _bounds_dev(nb: int) -> torch.Tensor:
            cb = cbt_dev.get(nb)
            if cb is None:
                cb = codebook_i8_v5(nb, qt0.codebook, work_dev).float()
                cbt_dev[nb] = cb
            return 0.5 * (cb[:-1] + cb[1:])

        packed_blocks: list[torch.Tensor] = []
        if (
            self._uniform_ste_nb is not None
            and self.w_lat is not None
            and self.r % ROW_GROUP_V5 == 0
        ):
            nb = self._uniform_ste_nb
            z_all = self.w_lat.detach() * self.step_unit.detach()
            if nb == 8:
                codes_all = z_all.round().clamp(-127, 127).to(torch.int8)
            else:
                codes_all = torch.bucketize(z_all.contiguous(), _bounds_dev(nb)).to(
                    torch.uint8
                )
            packed_cpu = pack_codes_v5(codes_all, nb).cpu()
            for _g, r0, br, _nb in self.blocks_meta:
                packed_blocks.append(packed_cpu[r0 : r0 + br].reshape(-1))
        elif self._uniform_nb is not None and self.r % ROW_GROUP_V5 == 0:
            nb = self._uniform_nb
            packed_cpu = pack_codes_v5(self.codes_uniform, nb).cpu()
            for _g, r0, br, _nb in self.blocks_meta:
                packed_blocks.append(packed_cpu[r0 : r0 + br].reshape(-1))
        else:
            for g, r0, br, nb in self.blocks_meta:
                if self.ste_latents and self.w_lat is not None:
                    z = (
                        self.w_lat[r0 : r0 + br].detach()
                        * self.step_unit[r0 : r0 + br].detach()
                    )
                    if nb == 8:
                        codes = z.round().clamp(-127, 127).to(torch.int8)
                    else:
                        codes = torch.bucketize(z.contiguous(), _bounds_dev(nb)).to(
                            torch.uint8
                        )
                elif self._uniform_nb is not None:
                    codes = self.codes_uniform[r0 : r0 + br]
                else:
                    codes = getattr(self, f"blk_codes_{g}")
                packed_blocks.append(pack_codes_v5(codes, nb).reshape(-1).cpu())

        return assemble_v5_from_blocks(
            packed_blocks,
            qt0.block_nbits.clone(),
            rs_out,
            self.r,
            self.k,
            already_packed=True,
            codebook=qt0.codebook,
            rot_in=qt0.rot_in,
            rot_out=qt0.rot_out,
            col_scale=cs_out,
            col_seed=qt0.col_seed,
            row_seed=qt0.row_seed,
            col_off=qt0.col_off,
            row_off=qt0.row_off,
            codebook_tables=cbt_out,
        )


def _nmse(out: torch.Tensor, tgt: torch.Tensor) -> torch.Tensor:
    return (out - tgt).pow(2).mean() / tgt.pow(2).mean().clamp_min(1e-12)


@torch.no_grad()
def _clip_grad_norm_devices(
    optimizers: list[torch.optim.Optimizer], max_norm: float
) -> None:
    if max_norm <= 0.0:
        return
    by_dev: dict[torch.device, list[torch.Tensor]] = {}
    for opt in optimizers:
        for pg in opt.param_groups:
            for p in pg["params"]:
                if p.grad is not None:
                    by_dev.setdefault(p.grad.device, []).append(p.grad)
    if not by_dev:
        return
    total_sq = 0.0
    for dev, grads in by_dev.items():
        with torch.cuda.device(dev) if dev.type == "cuda" else nullcontext():
            norms = torch._foreach_norm(grads, 2.0)
            dev_sq = torch.stack([n * n for n in norms]).sum()
            total_sq += float(dev_sq.item())
    total_norm = math.sqrt(total_sq)
    if total_norm > max_norm:
        scale = max_norm / (total_norm + 1e-6)
        for dev, grads in by_dev.items():
            with torch.cuda.device(dev) if dev.type == "cuda" else nullcontext():
                torch._foreach_mul_(grads, scale)


def _pack_cpu_cached(val: Any) -> Any:
    if isinstance(val, torch.Tensor):
        return val.detach().cpu()
    if isinstance(val, tuple):
        return tuple(_pack_cpu_cached(v) for v in val)
    return val


def _unpack_cpu_cached(val: Any, device: torch.device) -> Any:
    if isinstance(val, torch.Tensor):
        return val.to(device=device)
    if isinstance(val, tuple):
        return tuple(_unpack_cpu_cached(v, device) for v in val)
    return val


@contextmanager
def _frozen_qad_fastpaths(
    layer: nn.Module,
    seq_idx_ref: list[int | None] | None = None,
    *,
    cache_attn: bool = False,
):
    """Apply bit-exact QAD/Hessian speedups to frozen sparse indexer, PLE, and attention blocks.

    - ``self_attn.indexer``: when ``past_key_values is None`` and ``kv_length // compress_ratio <= block_topk``,
      all complete blocks fit inside ``block_topk`` so every visible causal token is selected; skip the
      O(seq_len) Python ``torch.nonzero()`` loop in O(1).
    - ``ple`` (and ``self_attn`` / ``linear_attn`` when ``cache_attn=True``): when frozen and fed
      constant sequence inputs (``not hidden_states.requires_grad``), run under ``torch.no_grad()`` and
      cache CPU outputs keyed by ``seq_idx_ref[0]``.
    """
    restores: list[tuple[nn.Module, str, Any]] = []
    caches: list[dict[int, Any]] = []

    sa = getattr(layer, "self_attn", None)
    idx_mod = getattr(sa, "indexer", None) if sa is not None else None
    if (
        isinstance(idx_mod, nn.Module)
        and hasattr(idx_mod, "compress_ratio")
        and hasattr(idx_mod, "block_topk")
        and not getattr(idx_mod.forward, "_hi2_fast", False)
    ):
        orig_idx_fwd = idx_mod.forward

        def _fast_indexer_fwd(
            hidden_states: torch.Tensor,
            position_embeddings: Any,
            attention_mask: torch.Tensor | None,
            past_key_values: Any = None,
            *args: Any,
            _mod: nn.Module = idx_mod,
            _orig: Any = orig_idx_fwd,
            **kwargs: Any,
        ) -> torch.Tensor:
            if (
                past_key_values is None
                and attention_mask is not None
                and attention_mask.ndim == 4
                and attention_mask.shape[1] == 1
                and not any(p.requires_grad for p in _mod.parameters())
            ):
                kv_len = int(attention_mask.shape[-1])
                comp = int(getattr(_mod, "compress_ratio", 1))
                topk = int(getattr(_mod, "block_topk", 0))
                if comp > 0 and (kv_len // comp) <= topk:
                    if attention_mask.dtype == torch.bool:
                        return attention_mask
                    if attention_mask.is_floating_point():
                        min_dt = torch.finfo(attention_mask.dtype).min
                        return torch.where(
                            attention_mask == 0,
                            attention_mask.new_zeros(()),
                            min_dt,
                        )
            return _orig(
                hidden_states,
                position_embeddings,
                attention_mask,
                past_key_values,
                *args,
                **kwargs,
            )

        _fast_indexer_fwd._hi2_fast = True  # type: ignore[attr-defined]
        restores.append((idx_mod, "forward", orig_idx_fwd))
        idx_mod.forward = _fast_indexer_fwd  # type: ignore[method-assign]

    def _attach_seq_cache(mod: nn.Module) -> None:
        if seq_idx_ref is None or getattr(mod.forward, "_hi2_fast", False):
            return
        orig_fwd = mod.forward
        mod_cache: dict[int, Any] = {}
        caches.append(mod_cache)

        def _cached_fwd(
            hidden_states: torch.Tensor,
            *args: Any,
            _mod: nn.Module = mod,
            _orig: Any = orig_fwd,
            _cache: dict[int, Any] = mod_cache,
            _seq_ref: list[int | None] = seq_idx_ref,
            **kwargs: Any,
        ) -> Any:
            frozen = not any(p.requires_grad for p in _mod.parameters())
            has_kv = (
                kwargs.get("past_key_values") is not None
                or kwargs.get("cache_params") is not None
            )
            seq_idx = _seq_ref[0]
            if (
                frozen
                and seq_idx is not None
                and not has_kv
                and not hidden_states.requires_grad
            ):
                cached = _cache.get(seq_idx)
                if cached is not None:
                    return _unpack_cpu_cached(cached, hidden_states.device)
                with torch.no_grad():
                    out = _orig(hidden_states, *args, **kwargs)
                _cache[seq_idx] = _pack_cpu_cached(out)
                return out
            if frozen:
                with torch.no_grad():
                    return _orig(hidden_states, *args, **kwargs)
            return _orig(hidden_states, *args, **kwargs)

        _cached_fwd._hi2_fast = True  # type: ignore[attr-defined]
        restores.append((mod, "forward", orig_fwd))
        mod.forward = _cached_fwd  # type: ignore[method-assign]

    ple_mod = getattr(layer, "ple", None)
    if isinstance(ple_mod, nn.Module):
        _attach_seq_cache(ple_mod)
    if cache_attn:
        for attr in ("self_attn", "linear_attn"):
            sub = getattr(layer, attr, None)
            if isinstance(sub, nn.Module):
                _attach_seq_cache(sub)

    try:
        yield
    finally:
        for mod, attr, orig in restores:
            setattr(mod, attr, orig)
        for c in caches:
            c.clear()


def _quantize_ste_batched(
    z_i8: torch.Tensor,
    cb: torch.Tensor,
    surrogate: str,
    rfs_amp: float,
    rfs_norm: bool,
) -> torch.Tensor:
    """Vectorized codebook STE/RFS quantization for ``[E_s, R, K]`` latents with ``[E_s, C]`` codebooks."""
    cb_d = cb.detach()
    lo = cb_d[:, :1].unsqueeze(-1)
    hi = cb_d[:, -1:].unsqueeze(-1)
    zc = torch.minimum(torch.maximum(z_i8, lo), hi)
    bounds = 0.5 * (cb_d[:, :-1] + cb_d[:, 1:])
    e_s = zc.shape[0]
    q_flat = torch.searchsorted(bounds, zc.detach().reshape(e_s, -1), right=False)
    q_val = torch.gather(cb, 1, q_flat).reshape_as(zc)
    diff = zc - zc.detach()
    if surrogate == "rfs" and rfs_amp > 0.0 and cb_d.shape[-1] >= 2:
        with torch.no_grad():
            zd = zc.detach()
            idx_lo = (
                torch.searchsorted(cb_d, zd.reshape(e_s, -1), right=True) - 1
            ).clamp(0, cb_d.shape[-1] - 2)
            c_lo = torch.gather(cb_d, 1, idx_lo).reshape_as(zd)
            c_hi = torch.gather(cb_d, 1, idx_lo + 1).reshape_as(zd)
            delta = (c_hi - c_lo).clamp_min(1e-12)
            x_norm = ((zd - c_lo) / delta).clamp(0.0, 1.0)
            x_q = torch.round(x_norm)
            alpha = math.sqrt(2.0) * math.pi * float(rfs_amp)
            cos_t = torch.cos(math.pi * (x_norm + x_q))
            g = (1.0 - alpha * cos_t) / (1.0 + alpha * cos_t)
            if rfs_norm and zd.numel() > 0:
                g = g / g.mean(dim=(1, 2), keepdim=True).clamp_min(1e-12)
        return q_val + g * diff
    return q_val + diff


class _StackedProjGroupV5(nn.Module):
    """Batched ``[E_s, ...]`` QAD state for one MoE projection slot on a GPU shard."""

    def __init__(
        self,
        fqs: list[FakeQuantLinearV5],
        *,
        bases: list[str],
        stack_refs: list[tuple[str, int, int] | None],
        mnames: list[str],
    ):
        super().__init__()
        fq0 = fqs[0]
        assert fq0._uniform_ste_nb is not None and fq0.w_lat is not None
        self.nb = int(fq0._uniform_ste_nb)
        self.r = fq0.r
        self.k = fq0.k
        self.rot_in = fq0.rot_in
        self.rot_ct = fq0.rot_ct
        self.col_seed = fq0._orig_qt.col_seed
        self.col_off = fq0._orig_qt.col_off
        self.codebook = fq0._orig_qt.codebook
        self.surrogate = fq0.surrogate
        self.rfs_amp = fq0.rfs_amp
        self.rfs_norm = fq0.rfs_norm
        self.cb_step = float(fq0._cb_step[self.nb])
        self.orig_qts = [fq._orig_qt for fq in fqs]
        self.blocks_metas = [fq.blocks_meta for fq in fqs]
        self.names = [fq.name for fq in fqs]
        self.bases = list(bases)
        self.stack_refs = list(stack_refs)
        self.mnames = list(mnames)

        nb_s = str(self.nb)
        self.register_buffer(
            "base_row_scale",
            torch.stack([fq.base_row_scale.detach() for fq in fqs], dim=0),
        )
        self.register_buffer(
            "step_unit", torch.stack([fq.step_unit.detach() for fq in fqs], dim=0)
        )
        self.scale_mult = nn.Parameter(
            torch.stack([fq.scale_mult.detach() for fq in fqs], dim=0)
        )
        self.w_lat = nn.Parameter(
            torch.stack([fq.w_lat.detach() for fq in fqs], dim=0)  # type: ignore[misc]
        )
        self.cb_param = nn.Parameter(
            torch.stack([fq.cb_params[nb_s].detach() for fq in fqs], dim=0)
        )
        if fq0.col_scale_base is not None:
            self.register_buffer(
                "col_scale_base",
                torch.stack([fq.col_scale_base.detach() for fq in fqs], dim=0),  # type: ignore[misc]
            )
            self.cs_mult: nn.Parameter | None = (
                nn.Parameter(
                    torch.stack([fq.cs_mult.detach() for fq in fqs], dim=0)  # type: ignore[misc]
                )
                if fq0.cs_mult is not None
                else None
            )
        else:
            self.col_scale_base = None
            self.cs_mult = None

    def _effective_rs_all(self) -> torch.Tensor:
        return (self.base_row_scale * self.scale_mult.clamp(0.1, 10.0)).clamp_min(1e-8)

    def _effective_cs_all(self) -> torch.Tensor | None:
        if self.col_scale_base is None:
            return None
        if self.cs_mult is None:
            return self.col_scale_base
        return (self.col_scale_base * self.cs_mult).clamp(0.05, 20.0)

    def _cb_i8_all(self) -> torch.Tensor:
        if self.surrogate == "rfs" and self.rfs_amp > 0.0:
            return torch.stack(
                [
                    _ste_round_i8(
                        self.cb_param[e] * self.cb_step,
                        surrogate=self.surrogate,
                        rfs_amp=self.rfs_amp,
                        rfs_norm=self.rfs_norm,
                    )
                    for e in range(self.cb_param.shape[0])
                ],
                dim=0,
            )
        return _ste_round_i8(self.cb_param * self.cb_step)

    def _effective_stored_weight_all(self) -> torch.Tensor:
        rs = self._effective_rs_all().unsqueeze(-1)
        cb = self._cb_i8_all()
        qv = _quantize_ste_batched(
            self.w_lat * self.step_unit, cb, self.surrogate, self.rfs_amp, self.rfs_norm
        )
        return qv * rs

    @torch.no_grad()
    def _effective_stored_weight_and_codes(self) -> tuple[torch.Tensor, torch.Tensor]:
        z_i8 = self.w_lat.detach() * self.step_unit
        cb_d = self._cb_i8_all().detach()
        lo = cb_d[:, :1].unsqueeze(-1)
        hi = cb_d[:, -1:].unsqueeze(-1)
        zc = torch.minimum(torch.maximum(z_i8, lo), hi)
        bounds = 0.5 * (cb_d[:, :-1] + cb_d[:, 1:])
        e_s = zc.shape[0]
        q_flat = torch.searchsorted(bounds, zc.reshape(e_s, -1), right=False)
        q_val = torch.gather(cb_d, 1, q_flat).reshape_as(zc)
        rs = self._effective_rs_all().unsqueeze(-1)
        return q_val * rs, q_flat.to(torch.uint8).reshape_as(zc)

    def backward_from_dw(self, g_w: torch.Tensor, q_u8: torch.Tensor) -> None:
        """Analytic atomic-free backward from effective weight gradients ``g_w [E_s, R, K]``."""
        with torch.no_grad():
            rs = self._effective_rs_all().detach()
            cb_d = self._cb_i8_all().detach()
            z_i8 = self.w_lat.detach() * self.step_unit
            e_s = z_i8.shape[0]
            q_i64 = q_u8.to(torch.int64).reshape(e_s, -1)
            q_val = torch.gather(cb_d, 1, q_i64).reshape_as(z_i8)
            d_rs = (g_w * q_val).sum(dim=-1)
            d_qv = g_w * rs.unsqueeze(-1)

            if self.w_lat.requires_grad:
                lo = cb_d[:, :1].unsqueeze(-1)
                hi = cb_d[:, -1:].unsqueeze(-1)
                # Match torch.minimum(torch.maximum(z_i8, lo), hi) boundary subgradient (0.5 on exact tie).
                clamp_mask = ((z_i8 >= lo) & (z_i8 <= hi)).to(d_qv.dtype) - 0.5 * (
                    (z_i8 == lo) | (z_i8 == hi)
                ).to(d_qv.dtype)
                if (
                    self.surrogate == "rfs"
                    and self.rfs_amp > 0.0
                    and cb_d.shape[-1] >= 2
                ):
                    zd = torch.minimum(torch.maximum(z_i8, lo), hi)
                    idx_lo = (
                        torch.searchsorted(cb_d, zd.reshape(e_s, -1), right=True) - 1
                    ).clamp(0, cb_d.shape[-1] - 2)
                    c_lo = torch.gather(cb_d, 1, idx_lo).reshape_as(zd)
                    c_hi = torch.gather(cb_d, 1, idx_lo + 1).reshape_as(zd)
                    delta = (c_hi - c_lo).clamp_min(1e-12)
                    x_norm = ((zd - c_lo) / delta).clamp(0.0, 1.0)
                    x_q = torch.round(x_norm)
                    alpha = math.sqrt(2.0) * math.pi * float(self.rfs_amp)
                    cos_t = torch.cos(math.pi * (x_norm + x_q))
                    g_surr = (1.0 - alpha * cos_t) / (1.0 + alpha * cos_t)
                    if self.rfs_norm and zd.numel() > 0:
                        g_surr = g_surr / g_surr.mean(
                            dim=(1, 2), keepdim=True
                        ).clamp_min(1e-12)
                    d_w_lat = d_qv * g_surr * clamp_mask * self.step_unit
                else:
                    d_w_lat = d_qv * clamp_mask * self.step_unit
                if self.w_lat.grad is None:
                    self.w_lat.grad = d_w_lat
                else:
                    self.w_lat.grad.add_(d_w_lat)

            d_cb: torch.Tensor | None = None
            if self.cb_param.requires_grad:
                n_c = int(cb_d.shape[-1])
                d_cb = d_qv.new_zeros((e_s, n_c))
                zero_v = d_qv.new_zeros(())
                for c in range(n_c):
                    d_cb[:, c] = torch.where(q_u8 == c, d_qv, zero_v).sum(dim=(1, 2))

        with torch.enable_grad():
            outs: list[torch.Tensor] = []
            g_outs: list[torch.Tensor] = []
            if self.scale_mult.requires_grad:
                outs.append(self._effective_rs_all())
                g_outs.append(d_rs)
            if d_cb is not None and self.cb_param.requires_grad:
                outs.append(self._cb_i8_all())
                g_outs.append(d_cb)
            if outs:
                torch.autograd.backward(outs, g_outs)

    @torch.no_grad()
    def project(self) -> None:
        self.scale_mult.clamp_(0.1, 10.0)
        if self.cs_mult is not None and self.col_scale_base is not None:
            base = self.col_scale_base.clamp_min(1e-12)
            self.cs_mult.clamp_(0.05 / base, 20.0 / base)
        lim = 127.0 / self.cb_step
        self.cb_param.clamp_(-lim, lim)
        self.cb_param.copy_(self.cb_param.sort(dim=-1).values)

    @torch.no_grad()
    def export_all_v5(self, accepted: bool) -> list[HI2V5Tensor]:
        if not accepted:
            return list(self.orig_qts)
        work_dev = self.scale_mult.device
        e_s = len(self.orig_qts)
        rs_all = (
            (self.base_row_scale * self.scale_mult.detach().clamp(0.1, 10.0))
            .clamp_min(0.0)
            .to(torch.float32)
            .cpu()
        )
        cs_raw = self._effective_cs_all()
        cs_all = (
            cs_raw.detach().clamp(0.05, 20.0).to(torch.float16).cpu()
            if (cs_raw is not None and not is_moe_w13_name(self.names[0]))
            else None
        )
        cbt_cpu = (
            (self.cb_param.detach() * self.cb_step)
            .round()
            .clamp(-127, 127)
            .to(torch.int8)
            .cpu()
        )
        for i in range(1, cbt_cpu.shape[1]):
            cbt_cpu[:, i] = torch.maximum(cbt_cpu[:, i], cbt_cpu[:, i - 1])
        cbt_dev = cbt_cpu.to(work_dev, dtype=torch.float32)
        bounds = 0.5 * (cbt_dev[:, :-1] + cbt_dev[:, 1:])
        z_all = self.w_lat.detach() * self.step_unit.detach()
        codes_all = (
            torch.searchsorted(bounds, z_all.reshape(e_s, -1), right=False)
            .reshape(e_s * self.r, self.k)
            .to(torch.uint8)
        )
        packed_cpu = pack_codes_v5(codes_all, self.nb).reshape(e_s, self.r, -1).cpu()

        out: list[HI2V5Tensor] = []
        for e, qt0 in enumerate(self.orig_qts):
            packed_blocks = [
                packed_cpu[e, r0 : r0 + br].reshape(-1)
                for _g, r0, br, _nb in self.blocks_metas[e]
            ]
            out.append(
                assemble_v5_from_blocks(
                    packed_blocks,
                    qt0.block_nbits.clone(),
                    rs_all[e],
                    self.r,
                    self.k,
                    already_packed=True,
                    codebook=qt0.codebook,
                    rot_in=qt0.rot_in,
                    rot_out=qt0.rot_out,
                    col_scale=cs_all[e] if cs_all is not None else None,
                    col_seed=qt0.col_seed,
                    row_seed=qt0.row_seed,
                    col_off=qt0.col_off,
                    row_off=qt0.row_off,
                    codebook_tables={self.nb: cbt_cpu[e]},
                )
            )
        return out


class _StackedMoEShardV5(nn.Module):
    """GPU-resident stacked MoE shard for ``_PreRotUnfusedExpertsV5``."""

    def __init__(
        self,
        shard_dev: torch.device,
        e0: int,
        e1: int,
        gate: _StackedProjGroupV5,
        up: _StackedProjGroupV5,
        down: _StackedProjGroupV5,
    ):
        super().__init__()
        self.s_dev = shard_dev
        self.e0 = e0
        self.e1 = e1
        self.gate = gate
        self.up = up
        self.down = down

    @classmethod
    def from_expert_mlps(
        cls,
        shard_mlps: list[ExpertMLP],
        *,
        shard_dev: torch.device,
        e0: int,
        e1: int,
        meta_by_id: dict[int, tuple[str, str, tuple[str, int, int] | None]],
    ) -> _StackedMoEShardV5:
        with (
            torch.cuda.device(shard_dev) if shard_dev.type == "cuda" else nullcontext()
        ):
            groups: dict[str, _StackedProjGroupV5] = {}
            for attr in ("gate_proj", "up_proj", "down_proj"):
                fqs: list[FakeQuantLinearV5] = []
                bases: list[str] = []
                refs: list[tuple[str, int, int] | None] = []
                mnames: list[str] = []
                for mlp in shard_mlps:
                    fq = getattr(mlp, attr)
                    assert isinstance(fq, FakeQuantLinearV5)
                    mname, base, stack_ref = meta_by_id[id(fq)]
                    fqs.append(fq)
                    mnames.append(mname)
                    bases.append(base)
                    refs.append(stack_ref)
                groups[attr] = _StackedProjGroupV5(
                    fqs, bases=bases, stack_refs=refs, mnames=mnames
                )
        return cls(
            shard_dev,
            e0,
            e1,
            groups["gate_proj"],
            groups["up_proj"],
            groups["down_proj"],
        )

    def param_buckets(
        self, out_groups: dict[torch.device, dict[str, list[nn.Parameter]]]
    ) -> None:
        bucket = out_groups.setdefault(self.s_dev, {"w": [], "cb": [], "p": []})
        for grp in (self.gate, self.up, self.down):
            grp.w_lat.requires_grad_(True)
            bucket["w"].append(grp.w_lat)
            grp.cb_param.requires_grad_(True)
            bucket["cb"].append(grp.cb_param)
            grp.scale_mult.requires_grad_(True)
            bucket["p"].append(grp.scale_mult)
            if grp.cs_mult is not None:
                grp.cs_mult.requires_grad_(True)
                bucket["p"].append(grp.cs_mult)

    @torch.no_grad()
    def prepare_step(
        self, grad: bool
    ) -> tuple[
        list[torch.Tensor],
        list[torch.Tensor],
        list[torch.Tensor],
        list[torch.Tensor] | None,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        with (
            torch.cuda.device(self.s_dev)
            if self.s_dev.type == "cuda"
            else nullcontext()
        ):
            wg_all, q_g = self.gate._effective_stored_weight_and_codes()
            wu_all, q_u = self.up._effective_stored_weight_and_codes()
            wd_all, q_d = self.down._effective_stored_weight_and_codes()
            csd_raw = self.down._effective_cs_all()
            wg = [t.detach() for t in wg_all.unbind(0)]
            wu = [t.detach() for t in wu_all.unbind(0)]
            wd = [t.detach() for t in wd_all.unbind(0)]
            csd = (
                [t.detach() for t in csd_raw.unbind(0)] if csd_raw is not None else None
            )
            if grad:
                if any(p.requires_grad for p in self.gate.parameters()):
                    for t in wg:
                        t.requires_grad_(True)
                if any(p.requires_grad for p in self.up.parameters()):
                    for t in wu:
                        t.requires_grad_(True)
                if any(p.requires_grad for p in self.down.parameters()):
                    for t in wd:
                        t.requires_grad_(True)
                if (
                    csd is not None
                    and self.down.cs_mult is not None
                    and self.down.cs_mult.requires_grad
                ):
                    for t in csd:
                        t.requires_grad_(True)
            return wg, wu, wd, csd, q_g, q_u, q_d

    def finish_step(
        self,
        cached: tuple[
            list[torch.Tensor],
            list[torch.Tensor],
            list[torch.Tensor],
            list[torch.Tensor] | None,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor,
        ],
    ) -> None:
        wg, wu, wd, csd, q_g, q_u, q_d = cached
        with (
            torch.cuda.device(self.s_dev)
            if self.s_dev.type == "cuda"
            else nullcontext()
        ):
            for grp, wlist, q_u8 in (
                (self.gate, wg, q_g),
                (self.up, wu, q_u),
                (self.down, wd, q_d),
            ):
                if any(t.grad is not None for t in wlist):
                    g_all = torch.stack(
                        [
                            t.grad if t.grad is not None else torch.zeros_like(t)
                            for t in wlist
                        ],
                        dim=0,
                    )
                    grp.backward_from_dw(g_all, q_u8)
            if csd is not None and any(t.grad is not None for t in csd):
                g_cs = torch.stack(
                    [
                        t.grad if t.grad is not None else torch.zeros_like(t)
                        for t in csd
                    ],
                    dim=0,
                )
                with torch.enable_grad():
                    cs_diff = self.down._effective_cs_all()
                    assert cs_diff is not None
                    torch.autograd.backward(cs_diff, g_cs)

    @torch.no_grad()
    def project(self) -> None:
        with (
            torch.cuda.device(self.s_dev)
            if self.s_dev.type == "cuda"
            else nullcontext()
        ):
            self.gate.project()
            self.up.project()
            self.down.project()

    @torch.no_grad()
    def snapshot_state(self) -> dict[str, torch.Tensor]:
        return {k: v.detach().clone() for k, v in self.state_dict().items()}

    @torch.no_grad()
    def restore_state(self, state: dict[str, torch.Tensor]) -> None:
        sd = self.state_dict()
        for k, v in state.items():
            if k in sd:
                sd[k].copy_(v.to(sd[k].device) if v.device != sd[k].device else v)

    @torch.no_grad()
    def export_v5(
        self, accepted: bool
    ) -> list[tuple[str, tuple[str, int, int] | None, HI2V5Tensor]]:
        out: list[tuple[str, tuple[str, int, int] | None, HI2V5Tensor]] = []
        for grp in (self.gate, self.up, self.down):
            qts = grp.export_all_v5(accepted)
            for base, stack_ref, qt in zip(grp.bases, grp.stack_refs, qts):
                out.append((base, stack_ref, qt))
        return out


def _can_stack_shard(shard_mlps: list[ExpertMLP]) -> bool:
    if not shard_mlps:
        return False
    dn0 = shard_mlps[0].down_proj
    if not isinstance(dn0, FakeQuantLinearV5):
        return False
    dn_sig = (dn0.rot_in, dn0.rot_ct, dn0._orig_qt.col_seed, dn0._orig_qt.col_off)
    for attr in ("gate_proj", "up_proj", "down_proj"):
        p0 = getattr(shard_mlps[0], attr)
        if (
            not isinstance(p0, FakeQuantLinearV5)
            or p0._uniform_ste_nb is None
            or p0._uniform_ste_nb not in QUANT_NBITS_V5
            or p0.w_lat is None
            or p0.rot_out != 1
            or p0.bias is not None
            or str(p0._uniform_ste_nb) not in p0.cb_params
        ):
            return False
        sig = (
            p0._uniform_ste_nb,
            p0.r,
            p0.k,
            p0.rot_in,
            p0.rot_out,
            p0._orig_qt.codebook,
            p0.surrogate,
            p0.rfs_amp,
            p0.rfs_norm,
            p0.col_scale_base is not None,
            p0.cs_mult is not None,
            p0._cb_step[p0._uniform_ste_nb],
        )
        for mlp in shard_mlps[1:]:
            p = getattr(mlp, attr)
            if (
                not isinstance(p, FakeQuantLinearV5)
                or p._uniform_ste_nb != sig[0]
                or p.w_lat is None
                or p.bias is not None
                or str(p._uniform_ste_nb) not in p.cb_params
                or (
                    p._uniform_ste_nb,
                    p.r,
                    p.k,
                    p.rot_in,
                    p.rot_out,
                    p._orig_qt.codebook,
                    p.surrogate,
                    p.rfs_amp,
                    p.rfs_norm,
                    p.col_scale_base is not None,
                    p.cs_mult is not None,
                    p._cb_step[p._uniform_ste_nb],
                )
                != sig
            ):
                return False
            if attr == "down_proj" and (
                (p.rot_in, p.rot_ct, p._orig_qt.col_seed, p._orig_qt.col_off) != dn_sig
            ):
                return False
    return True


class _PreRotUnfusedExpertsV5(nn.Module):
    """Pre-rotates & A8-quantizes MoE tokens once and shards checkpointed experts across GPUs."""

    def __init__(
        self,
        experts: UnfusedExperts,
        devs: list[torch.device] | None = None,
        *,
        stacked_shards: bool = False,
        meta_by_id: dict[int, tuple[str, str, tuple[str, int, int] | None]]
        | None = None,
    ):
        super().__init__()
        self.experts = experts
        expert_list = [m for m in experts if isinstance(m, ExpertMLP)]
        if not expert_list:
            raise ValueError("UnfusedExperts contains no ExpertMLP children")
        self._expert_list = expert_list
        sample = expert_list[0].gate_proj
        assert isinstance(sample, FakeQuantLinearV5)
        self._rot_in = sample.rot_in
        self._rot_ct = sample.rot_ct
        self._col_seed = sample._orig_qt.col_seed
        self._col_off = sample._orig_qt.col_off

        dev_list = (
            [torch.device(d) for d in devs] if devs else [sample.scale_mult.device]
        )
        n_shards = min(len(dev_list), len(expert_list))
        self._devs = dev_list[:n_shards]
        base_n, rem = divmod(len(expert_list), n_shards)
        self._shards: list[tuple[torch.device, int, int]] = []
        self._stacked_list: list[_StackedMoEShardV5 | None] = []
        self.stacked_shards = nn.ModuleList()
        self.consumed_mnames: list[str] = []

        if stacked_shards and meta_by_id is None:
            meta_by_id = {
                id(getattr(mlp, attr)): (
                    f"experts.{ei}.{attr}",
                    getattr(mlp, attr).name.removesuffix(".weight"),
                    None,
                )
                for ei, mlp in enumerate(expert_list)
                for attr in ("gate_proj", "up_proj", "down_proj")
                if isinstance(getattr(mlp, attr), FakeQuantLinearV5)
            }

        pos = 0
        for s_i in range(n_shards):
            cnt = base_n + (1 if s_i < rem else 0)
            shard_dev = self._devs[s_i]
            shard_mlps = expert_list[pos : pos + cnt]
            for mlp in shard_mlps:
                mlp.to(shard_dev)
            stacked_mod: _StackedMoEShardV5 | None = None
            if (
                stacked_shards
                and meta_by_id is not None
                and _can_stack_shard(shard_mlps)
                and all(
                    id(getattr(mlp, attr)) in meta_by_id
                    for mlp in shard_mlps
                    for attr in ("gate_proj", "up_proj", "down_proj")
                )
            ):
                stacked_mod = _StackedMoEShardV5.from_expert_mlps(
                    shard_mlps,
                    shard_dev=shard_dev,
                    e0=pos,
                    e1=pos + cnt,
                    meta_by_id=meta_by_id,
                )
                self.stacked_shards.append(stacked_mod)
                for grp in (stacked_mod.gate, stacked_mod.up, stacked_mod.down):
                    self.consumed_mnames.extend(grp.mnames)
                for mlp in shard_mlps:
                    mlp.gate_proj = nn.Identity()  # type: ignore[assignment]
                    mlp.up_proj = nn.Identity()  # type: ignore[assignment]
                    mlp.down_proj = nn.Identity()  # type: ignore[assignment]
            self._stacked_list.append(stacked_mod)
            self._shards.append((shard_dev, pos, pos + cnt))
            pos += cnt
        self._pool: ThreadPoolExecutor | None = (
            ThreadPoolExecutor(max_workers=n_shards) if n_shards > 1 else None
        )
        self._step_cache: (
            list[
                dict[
                    int,
                    tuple[
                        torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None
                    ],
                ]
                | tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]
            ]
            | None
        ) = None
        self._cache_grad = False

    def close(self) -> None:
        self.clear_cache()
        if self._pool is not None:
            self._pool.shutdown(wait=True)
            self._pool = None

    def clear_cache(self) -> None:
        self._step_cache = None
        self._cache_grad = False

    def add_param_groups(
        self, dev_groups: dict[torch.device, dict[str, list[nn.Parameter]]]
    ) -> None:
        for st in self._stacked_list:
            if st is not None:
                st.param_buckets(dev_groups)

    @torch.no_grad()
    def snapshot_state(self) -> list[dict[str, torch.Tensor] | None]:
        return [
            st.snapshot_state() if st is not None else None for st in self._stacked_list
        ]

    @torch.no_grad()
    def restore_state(self, states: list[dict[str, torch.Tensor] | None]) -> None:
        for st, state in zip(self._stacked_list, states):
            if st is not None and state is not None:
                st.restore_state(state)

    @torch.no_grad()
    def export_stacked_v5(
        self, accepted: bool
    ) -> list[tuple[str, tuple[str, int, int] | None, HI2V5Tensor]]:
        out: list[tuple[str, tuple[str, int, int] | None, HI2V5Tensor]] = []
        for st in self._stacked_list:
            if st is not None:
                out.extend(st.export_v5(accepted))
        return out

    @torch.no_grad()
    def prepare_step(self, grad: bool = True) -> None:
        expert_list = self._expert_list
        n_s = len(self._shards)
        caches: list[Any] = [None for _ in range(n_s)]

        def prep_shard(s_i: int) -> None:
            st = self._stacked_list[s_i]
            if st is not None:
                caches[s_i] = st.prepare_step(grad)
                return
            s_dev, e0, e1 = self._shards[s_i]
            out_d: dict[
                int,
                tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None],
            ] = {}
            caches[s_i] = out_d
            with torch.cuda.device(s_dev) if s_dev.type == "cuda" else nullcontext():
                for e in range(e0, e1):
                    mlp = expert_list[e]
                    wg = mlp.gate_proj._effective_stored_weight().detach()
                    wu = mlp.up_proj._effective_stored_weight().detach()
                    wd = mlp.down_proj._effective_stored_weight().detach()
                    csd_raw = mlp.down_proj._effective_cs()
                    csd = csd_raw.detach() if csd_raw is not None else None
                    if grad:
                        if any(p.requires_grad for p in mlp.gate_proj.parameters()):
                            wg.requires_grad_(True)
                        if any(p.requires_grad for p in mlp.up_proj.parameters()):
                            wu.requires_grad_(True)
                        if any(p.requires_grad for p in mlp.down_proj.parameters()):
                            wd.requires_grad_(True)
                        if (
                            csd is not None
                            and mlp.down_proj.cs_mult is not None
                            and mlp.down_proj.cs_mult.requires_grad
                        ):
                            csd.requires_grad_(True)
                    out_d[e] = (wg, wu, wd, csd)

        if self._pool is not None and n_s > 1:
            list(self._pool.map(prep_shard, range(n_s)))
        else:
            for s_i in range(n_s):
                prep_shard(s_i)
        self._step_cache = caches
        self._cache_grad = grad

    def finish_step(self) -> None:
        caches = self._step_cache
        grad = self._cache_grad
        self._step_cache = None
        self._cache_grad = False
        if caches is None or not grad:
            return
        expert_list = self._expert_list
        n_s = len(self._shards)

        def bwd_shard(s_i: int) -> None:
            st = self._stacked_list[s_i]
            if st is not None:
                c_tup = caches[s_i]
                assert isinstance(c_tup, tuple)
                st.finish_step(c_tup)
                return
            s_dev, e0, e1 = self._shards[s_i]
            c_map = caches[s_i]
            assert isinstance(c_map, dict)
            with torch.cuda.device(s_dev) if s_dev.type == "cuda" else nullcontext():
                for e in range(e0, e1):
                    wg, wu, wd, csd = c_map[e]
                    mlp = expert_list[e]
                    for proj, wc in (
                        (mlp.gate_proj, wg),
                        (mlp.up_proj, wu),
                        (mlp.down_proj, wd),
                    ):
                        if wc.grad is not None:
                            with torch.enable_grad():
                                w_diff = proj._effective_stored_weight()
                                torch.autograd.backward(w_diff, wc.grad)
                    if csd is not None and csd.grad is not None:
                        with torch.enable_grad():
                            cs_diff = mlp.down_proj._effective_cs()
                            assert cs_diff is not None
                            torch.autograd.backward(cs_diff, csd.grad)

        if self._pool is not None and n_s > 1:
            list(self._pool.map(bwd_shard, range(n_s)))
        else:
            for s_i in range(n_s):
                bwd_shard(s_i)

    @torch.no_grad()
    def project_all(self) -> None:
        expert_list = self._expert_list
        n_s = len(self._shards)

        def proj_shard(s_i: int) -> None:
            st = self._stacked_list[s_i]
            if st is not None:
                st.project()
                return
            s_dev, e0, e1 = self._shards[s_i]
            with torch.cuda.device(s_dev) if s_dev.type == "cuda" else nullcontext():
                for e in range(e0, e1):
                    mlp = expert_list[e]
                    mlp.gate_proj.project()
                    mlp.up_proj.project()
                    mlp.down_proj.project()

        if self._pool is not None and n_s > 1:
            list(self._pool.map(proj_shard, range(n_s)))
        else:
            for s_i in range(n_s):
                proj_shard(s_i)

    @staticmethod
    def _run_expert(
        mlp: ExpertMLP,
        x_q: torch.Tensor,
        out_dtype: torch.dtype,
        act_fn: Any,
        gated: bool,
    ) -> torch.Tensor:
        gate = mlp.gate_proj._forward_from_xq(x_q, out_dtype)
        up = mlp.up_proj._forward_from_xq(x_q, out_dtype)
        h = act_fn(gate, up) if gated else act_fn(gate) * up
        return mlp.down_proj(h)

    @staticmethod
    def _run_expert_weights(
        x_q: torch.Tensor,
        wg: torch.Tensor,
        wu: torch.Tensor,
        wd: torch.Tensor,
        csd: torch.Tensor | None,
        *,
        dn_rot_in: int,
        dn_rot_ct: int,
        dn_col_seed: int,
        dn_col_off: int,
        out_dtype: torch.dtype,
        act_fn: Any,
        gated: bool,
        gp_meta: tuple[torch.Tensor | None, int, int, int, int] = (None, 1, 0, 0, 0),
        up_meta: tuple[torch.Tensor | None, int, int, int, int] = (None, 1, 0, 0, 0),
        dn_out_meta: tuple[torch.Tensor | None, int, int, int, int] = (
            None,
            1,
            0,
            0,
            0,
        ),
    ) -> torch.Tensor:
        gate = F.linear(x_q, wg, gp_meta[0])
        if gp_meta[1] > 1:
            _, ro, rt, rseed, roff = gp_meta
            gate = _unrot_out_diff(
                gate,
                _get_rot_matrix(ro, x_q.device),
                _get_rot_signs(rt, rseed, roff, ro, x_q.device),
                ro,
            )
        up = F.linear(x_q, wu, up_meta[0])
        if up_meta[1] > 1:
            _, ro, rt, rseed, roff = up_meta
            up = _unrot_out_diff(
                up,
                _get_rot_matrix(ro, x_q.device),
                _get_rot_signs(rt, rseed, roff, ro, x_q.device),
                ro,
            )
        h = (
            act_fn(gate.to(out_dtype), up.to(out_dtype))
            if gated
            else (act_fn(gate.to(out_dtype)) * up.to(out_dtype))
        )
        h_rot = _rot_in_diff(
            h,
            csd,
            _get_rot_matrix(dn_rot_in, h.device),
            _get_rot_signs(dn_rot_ct, dn_col_seed, dn_col_off, dn_rot_in, h.device),
            dn_rot_in,
        )
        y = F.linear(a8_pertok_ste(h_rot), wd)
        if dn_out_meta[1] > 1:
            _, ro, rt, rseed, roff = dn_out_meta
            y = _unrot_out_diff(
                y,
                _get_rot_matrix(ro, h.device),
                _get_rot_signs(rt, rseed, roff, ro, h.device),
                ro,
            )
        if dn_out_meta[0] is not None:
            y = y + dn_out_meta[0]
        return y.to(out_dtype)

    @classmethod
    def _run_expert_cached(
        cls,
        mlp: ExpertMLP,
        x_q: torch.Tensor,
        w_tup: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None],
        out_dtype: torch.dtype,
        act_fn: Any,
        gated: bool,
    ) -> torch.Tensor:
        wg, wu, wd, csd = w_tup
        gp, up_m, dn = mlp.gate_proj, mlp.up_proj, mlp.down_proj
        return cls._run_expert_weights(
            x_q,
            wg,
            wu,
            wd,
            csd,
            dn_rot_in=dn.rot_in,
            dn_rot_ct=dn.rot_ct,
            dn_col_seed=dn._orig_qt.col_seed,
            dn_col_off=dn._orig_qt.col_off,
            out_dtype=out_dtype,
            act_fn=act_fn,
            gated=gated,
            gp_meta=(
                gp.bias,
                gp.rot_out,
                gp.rot_rt,
                gp._orig_qt.row_seed,
                gp._orig_qt.row_off,
            ),
            up_meta=(
                up_m.bias,
                up_m.rot_out,
                up_m.rot_rt,
                up_m._orig_qt.row_seed,
                up_m._orig_qt.row_off,
            ),
            dn_out_meta=(
                dn.bias,
                dn.rot_out,
                dn.rot_rt,
                dn._orig_qt.row_seed,
                dn._orig_qt.row_off,
            ),
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        experts = self.experts
        expert_list = self._expert_list
        dev0 = hidden_states.device
        acc = torch.float32 if experts.acc_fp32 else hidden_states.dtype
        out = torch.zeros_like(hidden_states, dtype=acc)
        h_in = _get_rot_matrix(self._rot_in, dev0)
        dr = _get_rot_signs(
            self._rot_ct,
            self._col_seed,
            self._col_off,
            self._rot_in,
            dev0,
        )
        x_q_all = a8_pertok_ste(
            _rot_in_diff(hidden_states, None, h_in, dr, self._rot_in)
        )
        k = top_k_index.shape[-1]
        flat = top_k_index.reshape(-1)
        order = torch.argsort(flat, stable=True)
        counts = torch.bincount(flat, minlength=len(expert_list)).tolist()
        caches = self._step_cache
        use_ckpt = caches is None and torch.is_grad_enabled() and x_q_all.requires_grad

        # Fast path when all experts reside on dev0 (1-GPU or CPU).
        if len(self._shards) == 1 and self._shards[0][0] == dev0:
            c0 = caches[0] if caches is not None else None
            st0 = self._stacked_list[0]
            start = 0
            for e, mlp in enumerate(expert_list):
                cnt = counts[e]
                if cnt == 0:
                    continue
                sel = order[start : start + cnt]
                start += cnt
                tok, pos = sel // k, sel % k
                x_e = x_q_all[tok]
                if c0 is not None and st0 is not None and isinstance(c0, tuple):
                    dn_g = st0.down
                    y = self._run_expert_weights(
                        x_e,
                        c0[0][e],
                        c0[1][e],
                        c0[2][e],
                        c0[3][e] if c0[3] is not None else None,
                        dn_rot_in=dn_g.rot_in,
                        dn_rot_ct=dn_g.rot_ct,
                        dn_col_seed=dn_g.col_seed,
                        dn_col_off=dn_g.col_off,
                        out_dtype=hidden_states.dtype,
                        act_fn=experts.act_fn,
                        gated=experts.gated,
                    )
                elif c0 is not None and isinstance(c0, dict):
                    y = self._run_expert_cached(
                        mlp,
                        x_e,
                        c0[e],
                        hidden_states.dtype,
                        experts.act_fn,
                        experts.gated,
                    )
                elif use_ckpt:
                    y = checkpoint(
                        self._run_expert,
                        mlp,
                        x_e,
                        hidden_states.dtype,
                        experts.act_fn,
                        experts.gated,
                        use_reentrant=False,
                    )
                else:
                    y = self._run_expert(
                        mlp, x_e, hidden_states.dtype, experts.act_fn, experts.gated
                    )
                if experts.acc_fp32:
                    y = y.float()
                y = y * top_k_weights[tok, pos, None]
                out.index_add_(0, tok, y.to(out.dtype))
            return out.to(hidden_states.dtype)

        # Multi-device expert shard execution (stacked shard weights, per-module cached, or checkpointed).
        e_starts: list[int] = []
        cur = 0
        for cnt in counts:
            e_starts.append(cur)
            cur += cnt

        n_tok, h_dim = hidden_states.shape
        out_dtype = hidden_states.dtype
        jobs = []
        for s_i, (s_dev, e0, e1) in enumerate(self._shards):
            s_a = e_starts[e0]
            s_b = e_starts[e1 - 1] + counts[e1 - 1]
            if s_b <= s_a:
                continue
            sel_s = order[s_a:s_b]
            tok_s = sel_s // k
            pos_s = sel_s % k
            x_s = x_q_all[tok_s].to(s_dev)
            w_s = top_k_weights[tok_s, pos_s, None].to(s_dev)
            tok_dev = tok_s.to(s_dev)
            e_ranges = [
                (e, e_starts[e] - s_a, e_starts[e] + counts[e] - s_a)
                for e in range(e0, e1)
                if counts[e] > 0
            ]
            jobs.append((s_i, e0, s_dev, x_s, w_s, tok_dev, e_ranges))

        if not jobs:
            return out.to(out_dtype)

        grad_enabled = torch.is_grad_enabled()

        def run_shard(job):
            s_i, e0, s_dev, x_s, w_s, tok_dev, e_ranges = job
            c_map = caches[s_i] if caches is not None else None
            st_s = self._stacked_list[s_i]
            dn_g = st_s.down if st_s is not None else None
            with (
                torch.set_grad_enabled(grad_enabled),
                torch.cuda.device(s_dev) if s_dev.type == "cuda" else nullcontext(),
            ):
                part = torch.zeros((n_tok, h_dim), dtype=acc, device=s_dev)
                for e, r0, r1 in e_ranges:
                    mlp = expert_list[e]
                    x_e = x_s[r0:r1]
                    if (
                        c_map is not None
                        and dn_g is not None
                        and isinstance(c_map, tuple)
                    ):
                        le = e - e0
                        y = self._run_expert_weights(
                            x_e,
                            c_map[0][le],
                            c_map[1][le],
                            c_map[2][le],
                            c_map[3][le] if c_map[3] is not None else None,
                            dn_rot_in=dn_g.rot_in,
                            dn_rot_ct=dn_g.rot_ct,
                            dn_col_seed=dn_g.col_seed,
                            dn_col_off=dn_g.col_off,
                            out_dtype=out_dtype,
                            act_fn=experts.act_fn,
                            gated=experts.gated,
                        )
                    elif c_map is not None and isinstance(c_map, dict):
                        y = self._run_expert_cached(
                            mlp,
                            x_e,
                            c_map[e],
                            out_dtype,
                            experts.act_fn,
                            experts.gated,
                        )
                    elif use_ckpt:
                        y = checkpoint(
                            self._run_expert,
                            mlp,
                            x_e,
                            out_dtype,
                            experts.act_fn,
                            experts.gated,
                            use_reentrant=False,
                        )
                    else:
                        y = self._run_expert(
                            mlp, x_e, out_dtype, experts.act_fn, experts.gated
                        )
                    if experts.acc_fp32:
                        y = y.float()
                    y = y * w_s[r0:r1]
                    part.index_add_(0, tok_dev[r0:r1], y.to(acc))
                return part

        if self._pool is not None and len(jobs) > 1:
            partials = list(self._pool.map(run_shard, jobs))
        else:
            partials = [run_shard(j) for j in jobs]

        for p in partials:
            out = out + p.to(dev0, dtype=acc)
        return out.to(out_dtype)


def _install_prerot_experts_v5(
    layer: nn.Module,
    devs: list[torch.device] | None = None,
    *,
    stacked_shards: bool = False,
    meta_by_id: dict[int, tuple[str, str, tuple[str, int, int] | None]] | None = None,
) -> list[_PreRotUnfusedExpertsV5]:
    targets: list[tuple[str, UnfusedExperts]] = []
    for mod_name, mod in layer.named_modules():
        if not isinstance(mod, UnfusedExperts):
            continue
        expert_list = [m for m in mod if isinstance(m, ExpertMLP)]
        if not expert_list:
            continue
        g0 = expert_list[0].gate_proj
        if not isinstance(g0, FakeQuantLinearV5):
            continue
        sig = (g0.rot_in, g0._orig_qt.col_seed, g0._orig_qt.col_off)
        ok = True
        for mlp in expert_list:
            for proj in (mlp.gate_proj, mlp.up_proj):
                if (
                    not isinstance(proj, FakeQuantLinearV5)
                    or proj.col_scale_base is not None
                    or (proj.rot_in, proj._orig_qt.col_seed, proj._orig_qt.col_off)
                    != sig
                ):
                    ok = False
                    break
            if not ok:
                break
        if ok:
            targets.append((mod_name, mod))
    installed: list[_PreRotUnfusedExpertsV5] = []
    for mod_name, mod in targets:
        wrapper = _PreRotUnfusedExpertsV5(
            mod, devs=devs, stacked_shards=stacked_shards, meta_by_id=meta_by_id
        )
        layer.set_submodule(mod_name, wrapper)
        installed.append(wrapper)
    return installed


def _eval_layer_val(
    layer: nn.Module,
    idx_val: list[int],
    hidden: list[torch.Tensor],
    seq_kwargs: list[dict[str, Any]],
    teacher_out: list[torch.Tensor],
    override_mask: Any,
    lt: Any,
    pos_emb_per_seq: list[dict[str, tuple[torch.Tensor, torch.Tensor]]],
    dev: torch.device,
    ldtype: torch.dtype,
    stager: PinnedWindow,
    seq_idx_ref: list[int | None] | None = None,
) -> float:
    from .streaming_common import _move_obj

    tot = 0.0
    with torch.no_grad():
        for bi in idx_val:
            if seq_idx_ref is not None:
                seq_idx_ref[0] = bi
            h_in = stager.to_device(hidden[bi], dev, ldtype)
            kw = _move_obj(seq_kwargs[bi], dev)
            if override_mask is not None:
                kw["attention_mask"] = _move_obj(override_mask, dev)
            if lt is not None and lt in pos_emb_per_seq[bi]:
                kw["position_embeddings"] = _move_obj(pos_emb_per_seq[bi][lt], dev)
            out = layer(h_in, **kw)
            out_t = (out[0] if isinstance(out, tuple) else out).float()
            tgt = teacher_out[bi].to(dev).float()
            tot += float(_nmse(out_t, tgt).item())
            del h_in, kw, out, out_t, tgt
    if seq_idx_ref is not None:
        seq_idx_ref[0] = None
    return tot / max(len(idx_val), 1)


def qad_streaming_layerwise_v5(
    *,
    src: Path,
    workdir: Path,
    wmap: dict[str, str],
    calib_ids: torch.Tensor,
    layer_metas: dict[str, dict[str, Any]],
    codebook: str,
    rot_in: int,
    rot_out: int,
    layer_overrides: dict[str, dict[str, int]],
    moe_layout: str,
    model_dtype: str,
    ex: Executor,
    fp: str,
    qad_steps: int = 100,
    qad_batch: int = 4,
    qad_val: int = 8,
    qad_lr_w: float = 1e-2,
    qad_lr_p: float = 5e-4,
    qad_lr_cb: float = 1e-3,
    ste_latents: bool = True,
    qad_seqs: int | None = None,
    qad_surrogate: str = "ste",
    qad_rfs_amp: float = 0.184,
    qad_rfs_norm: bool = True,
    qad_layers: str | None = None,
    model_factory=None,
    log=print,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Run memory-bounded layer-by-layer ``A8-STE`` + ``STE latents`` + ``cb_i8`` QAD for ``HI2 v5.0``."""
    from .streaming_common import (
        _capture_layer0,
        _layer_activation_dtype,
        _materialize_pre_layers,
        _move_obj,
    )

    t0 = time.time()
    if qad_seqs is not None and int(calib_ids.shape[0]) > qad_seqs:
        calib_ids = calib_ids[:qad_seqs]
    n_seq = int(calib_ids.shape[0])
    if n_seq < 2:
        raise ValueError(f"QAD requires >= 2 calibration sequences, got {n_seq}")

    eff_val = min(qad_val, max(1, n_seq // 4)) if n_seq <= qad_val else qad_val
    n_tr = n_seq - eff_val
    eff_batch = min(qad_batch, max(1, n_tr))

    cfg = read_config_dict(src)
    model_type = cfg.get("model_type")
    resolved_dt = resolve_torch_dtype(model_dtype)
    target_dt = resolved_dt if isinstance(resolved_dt, torch.dtype) else None

    model = model_factory() if model_factory is not None else build_meta_model(src)
    model.eval()
    layers_prefix, layers = find_layers(model)
    n_layers = len(layers)
    resolve_ckpt = make_resolver(wmap, model_type=model_type)

    _materialize_pre_layers(
        model, layers_prefix, src, wmap, model_type=model_type, target_dtype=target_dt
    )
    hidden, seq_kwargs, mask_by_type, pos_emb_per_seq = _capture_layer0(
        model, layers, layers_prefix, calib_ids, cfg
    )
    text_prefix = layers_prefix.rsplit(".", 1)[0]
    text_mod = model.get_submodule(text_prefix) if text_prefix else model
    for cname, child in text_mod.named_children():
        if cname not in ("layers", "norm", "hc_head"):
            release_module_to_meta(child)
    gc.collect()

    selected_layers: set[int] | None = None
    if qad_layers:
        selected_layers = set()
        for part in qad_layers.split(","):
            if "-" in part:
                a, b = part.split("-", 1)
                selected_layers.update(range(int(a), int(b) + 1))
            else:
                selected_layers.add(int(part))

    dev = ex.primary
    devs = list(ex.devices) if ex.devices else [dev]
    activate(dev)
    stager = PinnedWindow()
    enc_dir = workdir / "encoded"
    qad_dir = workdir / "qad_encoded"
    qad_dir.mkdir(parents=True, exist_ok=True)
    mark = f".{TENSOR_PREFIX_V5}"

    updated_metas = dict(layer_metas)
    improved_layers = 0
    kept_layers = 0
    rng = torch.Generator().manual_seed(0x5A17)
    idx_tr = list(range(n_tr))
    idx_val = list(range(n_tr, n_seq))

    last_needed = -1
    if selected_layers is not None:
        last_needed = max(
            (
                i
                for i in range(n_layers)
                if i in selected_layers and f"layer_{i:03d}" in layer_metas
            ),
            default=-1,
        )
    else:
        last_needed = max(
            (i for i in range(n_layers) if f"layer_{i:03d}" in layer_metas),
            default=-1,
        )

    for li in range(n_layers):
        tag = f"layer_{li:03d}"
        if tag not in layer_metas:
            continue
        if selected_layers is not None and li not in selected_layers:
            continue
        meta = dict(layer_metas[tag])
        q_st = qad_dir / f"{tag}.safetensors"
        q_meta_p = qad_dir / f"{tag}.json"
        if (
            q_meta_p.is_file()
            and q_st.is_file()
            and _read_json(q_meta_p).get("fp") == f"{fp}|qad:v5"
        ):
            updated_metas[tag] = _read_json(q_meta_p)
            continue

        t_layer = time.time()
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
        unfuse_experts(layer)
        module_to_device(layer, dev)
        layer.eval()

        lt = getattr(layer, "attention_type", None)
        override_mask = mask_by_type.get(lt) if lt is not None else None
        ldtype = _layer_activation_dtype(layer, hidden[0].dtype)
        seq_idx_ref: list[int | None] = [None]

        with _frozen_qad_fastpaths(layer, seq_idx_ref):
            # Capture exact teacher outputs per sequence on CPU
            teacher_out: list[torch.Tensor] = []
            with torch.no_grad():
                for bi in range(n_seq):
                    seq_idx_ref[0] = bi
                    h_in = stager.to_device(hidden[bi], dev, ldtype)
                    kw = _move_obj(seq_kwargs[bi], dev)
                    if override_mask is not None:
                        kw["attention_mask"] = _move_obj(override_mask, dev)
                    if lt is not None and lt in pos_emb_per_seq[bi]:
                        kw["position_embeddings"] = _move_obj(
                            pos_emb_per_seq[bi][lt], dev
                        )
                    out = layer(h_in, **kw)
                    out_t = out[0] if isinstance(out, tuple) else out
                    teacher_out.append(out_t.detach().cpu())
                    del h_in, kw, out, out_t
            seq_idx_ref[0] = None

            # Load encoded v5 tensors for this layer and replace linears with FakeQuantLinearV5.
            src_st = Path(meta.get("dir", enc_dir)) / meta["file"]
            raw_tensors: dict[str, torch.Tensor] = {}
            with safe_open(src_st, framework="pt", device="cpu") as f:
                for k in f.keys():  # noqa: SIM118
                    raw_tensors[k] = f.get_tensor(k)

            stacks_loaded: dict[str, list[list[HI2V5Tensor]]] = {}
            if moe_layout == "stacked":
                stack_bases = {
                    k.rsplit(mark, 1)[0]
                    for k in raw_tensors
                    if k.endswith(f"{mark}part_off")
                }
                for sbase in sorted(stack_bases):
                    grp = sbase.rpartition(".")[2]
                    parts = GROUPS_V5[grp]
                    ov = layer_overrides.get(sbase, {})
                    s_dict = {
                        k[len(f"{sbase}{mark}") :]: v
                        for k, v in raw_tensors.items()
                        if k.startswith(f"{sbase}{mark}")
                    }
                    stacks_loaded[sbase] = split_stack_v5(
                        s_dict,
                        len(parts),
                        codebook=codebook,
                        rot_in=int(ov.get("rot_in", rot_in)),
                        rot_out=int(ov.get("rot_out", rot_out)),
                    )

            # Pre-compute expert shard device assignment so unpack allocates directly on target GPU.
            expert_dev_map: dict[str, torch.device] = {}
            for mod_name, mod in layer.named_modules():
                if not isinstance(mod, UnfusedExperts):
                    continue
                n_exp = len(mod)
                n_sh = min(len(devs), n_exp) if n_exp else 1
                if n_sh <= 1:
                    continue
                b_n, r_n = divmod(n_exp, n_sh)
                pos = 0
                for s_i in range(n_sh):
                    cnt = b_n + (1 if s_i < r_n else 0)
                    s_d = devs[s_i]
                    for e_i in range(pos, pos + cnt):
                        for p_name in ("gate_proj", "up_proj", "down_proj"):
                            expert_dev_map[f"{mod_name}.{e_i}.{p_name}"] = s_d
                    pos += cnt

            wrapped: dict[str, tuple[str, FakeQuantLinearV5, bool, tuple | None]] = {}
            for mod_name, mod in list(layer.named_modules()):
                if not isinstance(mod, nn.Linear):
                    continue
                full = f"{layers_prefix}.{li}.{mod_name}.weight"
                ckpt_w = resolve_ckpt(full) or full
                base = ckpt_w.removesuffix(".weight")
                qt: HI2V5Tensor | None = None
                stack_ref = None
                if f"{base}{mark}codes" in raw_tensors:
                    ov = layer_overrides.get(base, {})
                    qt = from_tensors_v5(
                        raw_tensors,
                        base,
                        codebook=codebook,
                        rot_in=int(ov.get("rot_in", rot_in)),
                        rot_out=int(ov.get("rot_out", rot_out)),
                    )
                else:
                    ep = expert_parts(ckpt_w)
                    if ep is not None and ep[2] in PART_GROUP_V5:
                        grp, pidx = PART_GROUP_V5[ep[2]]
                        sbase = f"{ep[0]}.{grp}"
                        if sbase in stacks_loaded:
                            qt = stacks_loaded[sbase][ep[1]][pidx]
                            stack_ref = (sbase, ep[1], pidx)
                if qt is None:
                    continue
                is_plain8 = all(int(b) == 8 for b in qt.block_nbits.tolist())
                target_dev = expert_dev_map.get(mod_name, dev)
                fq = FakeQuantLinearV5(
                    qt,
                    name=ckpt_w,
                    bias=mod.bias,
                    ste_latents=(ste_latents and not is_plain8),
                    train_codebook=(not is_plain8),
                    train_col_scale=(not is_moe_w13_name(ckpt_w)),
                    surrogate=qad_surrogate,
                    rfs_amp=qad_rfs_amp,
                    rfs_norm=qad_rfs_norm,
                    device=target_dev,
                )
                layer.set_submodule(mod_name, fq)
                wrapped[mod_name] = (base, fq, stack_ref is not None, stack_ref)

            if not wrapped:
                release_module_to_meta(layer)
                open_handles.clear()
                continue

            meta_by_id = {
                id(fq): (mname, base, stack_ref)
                for mname, (base, fq, _is_st, stack_ref) in wrapped.items()
            }
            prerot_pools = _install_prerot_experts_v5(
                layer, devs=devs, stacked_shards=True, meta_by_id=meta_by_id
            )
            for pool_mod in prerot_pools:
                for mname in pool_mod.consumed_mnames:
                    wrapped.pop(mname, None)

            # Freeze non-QAD parameters (norms/routers/plain8), optimize only <=4-bit parameters.
            for p in layer.parameters():
                p.requires_grad_(False)
            dev_groups: dict[torch.device, dict[str, list[nn.Parameter]]] = {}
            dense_wrapped: list[FakeQuantLinearV5] = []
            plain8_mnames = {
                mname
                for mname, (_b, fq, _is_st, _ref) in wrapped.items()
                if all(int(b) == 8 for b in fq._orig_qt.block_nbits.tolist())
            }
            for mname, (_base, fq, _is_st, _ref) in wrapped.items():
                if mname in plain8_mnames:
                    continue
                p_dev = fq.scale_mult.device
                bucket = dev_groups.setdefault(p_dev, {"w": [], "cb": [], "p": []})
                if fq.w_lat is not None:
                    fq.w_lat.requires_grad_(True)
                    bucket["w"].append(fq.w_lat)
                fq.scale_mult.requires_grad_(True)
                bucket["p"].append(fq.scale_mult)
                if fq.cs_mult is not None:
                    fq.cs_mult.requires_grad_(True)
                    bucket["p"].append(fq.cs_mult)
                for p in fq.cb_params.values():
                    p.requires_grad_(True)
                    bucket["cb"].append(p)
                if mname not in expert_dev_map:
                    dense_wrapped.append(fq)
            for pool_mod in prerot_pools:
                pool_mod.add_param_groups(dev_groups)

            def _snapshot_trainable(
                _wrapped: dict[
                    str, tuple[str, FakeQuantLinearV5, bool, tuple | None]
                ] = wrapped,
                _plain8: set[str] = plain8_mnames,
                _pools: list[_PreRotUnfusedExpertsV5] = prerot_pools,
            ) -> dict[str, Any]:
                snap: dict[str, Any] = {
                    mname: {
                        k: v.detach().clone()
                        for k, v in fq.state_dict().items()
                        if "w_lat" in k
                        or "scale" in k
                        or "cs_mult" in k
                        or "cb_params" in k
                    }
                    for mname, (_b, fq, _s, _r) in _wrapped.items()
                    if mname not in _plain8
                }
                snap["__pools__"] = [pool_mod.snapshot_state() for pool_mod in _pools]
                return snap

            def _restore_trainable(
                state: dict[str, Any],
                _wrapped: dict[
                    str, tuple[str, FakeQuantLinearV5, bool, tuple | None]
                ] = wrapped,
                _plain8: set[str] = plain8_mnames,
                _pools: list[_PreRotUnfusedExpertsV5] = prerot_pools,
            ) -> None:
                for mname, (_b, fq, _s, _r) in _wrapped.items():
                    if mname in _plain8:
                        continue
                    sd = fq.state_dict()
                    m_dev = fq.scale_mult.device
                    for k, v in state[mname].items():
                        sd[k].copy_(v.to(m_dev) if v.device != m_dev else v)
                for pool_mod, p_state in zip(_pools, state.get("__pools__", [])):
                    pool_mod.restore_state(p_state)

            def _eval_cached(
                _pools: list[_PreRotUnfusedExpertsV5] = prerot_pools,
                _layer: nn.Module = layer,
                _teacher_out: list[torch.Tensor] = teacher_out,
                _override_mask: Any = override_mask,
                _lt: Any = lt,
                _ldtype: torch.dtype = ldtype,
                _seq_ref: list[int | None] = seq_idx_ref,
            ) -> float:
                for pool_mod in _pools:
                    pool_mod.prepare_step(grad=False)
                try:
                    return _eval_layer_val(
                        _layer,
                        idx_val,
                        hidden,
                        seq_kwargs,
                        _teacher_out,
                        _override_mask,
                        _lt,
                        pos_emb_per_seq,
                        dev,
                        _ldtype,
                        stager,
                        seq_idx_ref=_seq_ref,
                    )
                finally:
                    for pool_mod in _pools:
                        pool_mod.clear_cache()

            with _frozen_qad_fastpaths(layer, seq_idx_ref, cache_attn=True):
                init_val = _eval_cached()
                best_val = init_val
                best_state = _snapshot_trainable()

                optimizers: list[torch.optim.Optimizer] = []
                for p_dev, bucket in dev_groups.items():
                    pgs: list[dict[str, Any]] = []
                    if bucket["w"]:
                        pgs.append({"params": bucket["w"], "lr": qad_lr_w})
                    if bucket["cb"]:
                        pgs.append({"params": bucket["cb"], "lr": qad_lr_cb})
                    if bucket["p"]:
                        pgs.append({"params": bucket["p"], "lr": qad_lr_p})
                    if pgs:
                        with (
                            torch.cuda.device(p_dev)
                            if p_dev.type == "cuda"
                            else nullcontext()
                        ):
                            try:
                                optimizers.append(
                                    torch.optim.AdamW(
                                        pgs,
                                        weight_decay=0.0,
                                        eps=1e-12,
                                        fused=(p_dev.type == "cuda"),
                                    )
                                )
                            except (RuntimeError, ValueError):
                                optimizers.append(
                                    torch.optim.AdamW(pgs, weight_decay=0.0, eps=1e-12)
                                )

                warm = max(1, int(0.1 * max(qad_steps, 1)))

                def _lr_scale(
                    s: int, w_s: int = warm, tot_s: int = max(qad_steps, 1)
                ) -> float:
                    if s < w_s:
                        return (s + 1) / w_s
                    return 0.5 * (
                        1.0 + math.cos(math.pi * (s - w_s) / max(1, tot_s - w_s))
                    )

                schedulers = [
                    torch.optim.lr_scheduler.LambdaLR(opt, _lr_scale)
                    for opt in optimizers
                ]

                accepted = False
                if optimizers and qad_steps > 0:
                    val_every = max(1, qad_steps // 4)
                    for step in range(qad_steps):
                        layer.train()
                        for opt in optimizers:
                            opt.zero_grad(set_to_none=True)
                        perm = torch.randperm(len(idx_tr), generator=rng).tolist()[
                            :eff_batch
                        ]
                        for pool_mod in prerot_pools:
                            pool_mod.prepare_step(grad=True)
                        try:
                            for p_idx in perm:
                                bi = idx_tr[p_idx]
                                seq_idx_ref[0] = bi
                                h_in = stager.to_device(hidden[bi], dev, ldtype)
                                kw = _move_obj(seq_kwargs[bi], dev)
                                if override_mask is not None:
                                    kw["attention_mask"] = _move_obj(override_mask, dev)
                                if lt is not None and lt in pos_emb_per_seq[bi]:
                                    kw["position_embeddings"] = _move_obj(
                                        pos_emb_per_seq[bi][lt], dev
                                    )
                                out = layer(h_in, **kw)
                                out_t = (
                                    out[0] if isinstance(out, tuple) else out
                                ).float()
                                tgt = teacher_out[bi].to(dev).float()
                                loss = _nmse(out_t, tgt) / len(perm)
                                loss.backward()
                                del h_in, kw, out, out_t, tgt, loss
                        finally:
                            seq_idx_ref[0] = None
                            for pool_mod in prerot_pools:
                                pool_mod.finish_step()

                        _clip_grad_norm_devices(optimizers, 1.0)
                        for opt in optimizers:
                            p_dev = opt.param_groups[0]["params"][0].device
                            with (
                                torch.cuda.device(p_dev)
                                if p_dev.type == "cuda"
                                else nullcontext()
                            ):
                                opt.step()
                        for fq in dense_wrapped:
                            with (
                                torch.cuda.device(fq.scale_mult.device)
                                if fq.scale_mult.device.type == "cuda"
                                else nullcontext()
                            ):
                                fq.project()
                        for pool_mod in prerot_pools:
                            pool_mod.project_all()
                        for sc in schedulers:
                            sc.step()

                        if (step + 1) % val_every == 0 or (step + 1) == qad_steps:
                            layer.eval()
                            v_cur = _eval_cached()
                            if v_cur < best_val:
                                best_val = v_cur
                                best_state = _snapshot_trainable()

                    layer.eval()
                    accepted = best_val < init_val
                    if accepted:
                        improved_layers += 1
                    else:
                        kept_layers += 1
                    _restore_trainable(best_state)

                # Advance closed-loop hidden states through QAD-refined quantized layer.
                if li < last_needed:
                    for pool_mod in prerot_pools:
                        pool_mod.prepare_step(grad=False)
                    try:
                        with torch.no_grad():
                            for bi in range(n_seq):
                                seq_idx_ref[0] = bi
                                h_in = stager.to_device(hidden[bi], dev, ldtype)
                                kw = _move_obj(seq_kwargs[bi], dev)
                                if override_mask is not None:
                                    kw["attention_mask"] = _move_obj(override_mask, dev)
                                if lt is not None and lt in pos_emb_per_seq[bi]:
                                    kw["position_embeddings"] = _move_obj(
                                        pos_emb_per_seq[bi][lt], dev
                                    )
                                out = layer(h_in, **kw)
                                out_t = out[0] if isinstance(out, tuple) else out
                                hidden[bi] = stager.to_host(out_t.detach())
                                del h_in, kw, out, out_t
                    finally:
                        seq_idx_ref[0] = None
                        for pool_mod in prerot_pools:
                            pool_mod.clear_cache()

        # Export updated layer safetensors (keep exact original PTQ container if not improved).
        new_tensors: dict[str, torch.Tensor] = {}
        new_qts: list[HI2V5Tensor] = []
        for mname, (base, fq, is_stacked, stack_ref) in wrapped.items():
            qt_new = (
                fq.export_v5()
                if (accepted and mname not in plain8_mnames)
                else fq._orig_qt
            )
            new_qts.append(qt_new)
            if is_stacked and stack_ref is not None:
                sbase, e_i, pidx = stack_ref
                stacks_loaded[sbase][e_i][pidx] = qt_new
            else:
                new_tensors.update(to_tensors_v5(qt_new, base))
        for pool_mod in prerot_pools:
            for base, stack_ref, qt_new in pool_mod.export_stacked_v5(accepted):
                new_qts.append(qt_new)
                if stack_ref is not None:
                    sbase, e_i, pidx = stack_ref
                    stacks_loaded[sbase][e_i][pidx] = qt_new
                else:
                    new_tensors.update(to_tensors_v5(qt_new, base))

        for sbase, members in stacks_loaded.items():
            st_dict = build_stack_v5(members)
            for k_st, v_st in st_dict.items():
                new_tensors[f"{sbase}{mark}{k_st}"] = v_st

        tmp_st = q_st.with_suffix(".safetensors.tmp")
        save_file(
            new_tensors, str(tmp_st), metadata={"format": "pt", "hi2_version": "5.0"}
        )
        os.replace(tmp_st, q_st)

        q_bytes = sum(tensor_nbytes_v5(q) for q in new_qts)
        q_w = sum(q.shape[0] * q.shape[1] for q in new_qts)
        m_sum = sum(tensor_bpw_v5(q) * q.shape[0] * q.shape[1] for q in new_qts)
        new_meta = dict(meta)
        new_meta["dir"] = str(qad_dir)
        new_meta["fp"] = f"{fp}|qad:v5"
        new_meta["quant_bytes"] = q_bytes
        new_meta["modeled_sum"] = m_sum
        new_meta["qad_init_val"] = init_val
        new_meta["qad_final_val"] = best_val
        new_meta["qad_accepted"] = accepted
        atomic_json(q_meta_p, new_meta)
        updated_metas[tag] = new_meta

        for pool_mod in prerot_pools:
            pool_mod.close()
        release_module_to_meta(layer)
        open_handles.clear()
        del raw_tensors, new_tensors, teacher_out, best_state, optimizers, schedulers
        for d in devs:
            if d.type == "cuda":
                with torch.cuda.device(d):
                    torch.cuda.synchronize()
                    torch.cuda.empty_cache()
        gc.collect()
        log(
            f"[qad v5] layer {li:02d}/{n_layers - 1}: "
            f"mode={'ste' if ste_latents else 'scales'} "
            f"val_nmse {init_val:.5f} -> {best_val:.5f} "
            f"({'ACCEPT' if accepted else 'KEEP-PTQ'}) "
            f"avg_bpw={(q_bytes * 8.0 / max(q_w, 1)):.3f} ({time.time() - t_layer:.1f}s)"
        )

    return updated_metas, {
        "enabled": True,
        "mode": "ste" if ste_latents else "scales",
        "activation_quant": "a8_pertok_ste",
        "surrogate": qad_surrogate,
        "qad_seqs": n_seq,
        "improved_layers": improved_layers,
        "kept_layers": kept_layers,
        "elapsed_sec": round(time.time() - t0, 2),
    }
