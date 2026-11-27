# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the hi2 project
"""HI2 v4.0 quantization-aware distillation (QAD): layer-wise and final logit-KL.

Credits & Attribution:
    The ``1D FWHT-128`` Gaussianisation domain (``SEED_COL = 0x12345678``) and
    coarse-scale metadata elimination used in HI2 v4.0 are inspired by Ash
    (``ashhart``) and ``ashhart/TFQ`` (https://github.com/ashhart/TFQ, Apache-2.0).

This module mirrors :mod:`hi2.qad` and :mod:`hi2.finalkl` for :class:`HI2V4Tensor`:

* :class:`FakeQuantLinearV4` maintains float32 latent weights in the stored
  ``1D FWHT-128`` basis plus trainable per-row ``fp16`` scale multipliers
  (``scale_mult``), decoding via straight-through estimation (STE) through the
  exact ``fp16(row_scale) * fp16(codebook[q])`` levels.
* :class:`ScaleLinearV4` freezes packed ``2/3/4``-bit codes (including ``2+1``
  sign-magnitude INT3) on device and optimizes only per-row ``scale_mult`` and
  norm weights during the whole-network :func:`final_kl_v4` logit-KL phase.
"""

from __future__ import annotations

import contextlib
import gc
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

from .format_v4 import (
    HI2V4Tensor,
    assemble_v4,
    codebook_fp16,
    dequantize_v4,
    unpack_codes_v4,
)
from .pinned import PinnedWindow, module_to_device, module_to_host
from .qad import (
    QadConfig,
    QadResult,
    StepBudget,
    _buffers,
    _propagate,
    _ste,
    buffer_dtype,
    final_norm,
    is_norm_param,
    parse_layers,
    split_indices,
    train_layer,
)
from .runtime import atomic_torch_save
from .transform import TILE, _col_signs, hadamard, rot_1d

FP16_MAX = 65504.0
SCALE_MULT_MAX = 100.0


def _unrot_1d_fast(
    w_rot: torch.Tensor, h128: torch.Tensor, dr: torch.Tensor
) -> torch.Tensor:
    """Differentiable orthonormal inverse ``W = (W~) H_128 D_R`` without loops."""
    r, k = w_rot.shape
    ct = k // TILE
    return (torch.matmul(w_rot.reshape(r, ct, TILE), h128) * dr).reshape(r, k)


def _max_scale_mult(base_scale: torch.Tensor) -> torch.Tensor:
    return torch.where(
        base_scale > 0,
        FP16_MAX / base_scale.clamp_min(1e-30),
        torch.full_like(base_scale, SCALE_MULT_MAX),
    ).clamp_max(SCALE_MULT_MAX)


class _GroupV4(nn.Module):
    """Rows sharing one ``nbits``: trainable per-row ``fp16`` scale multipliers."""

    def __init__(
        self,
        rows: torch.Tensor,
        nbits: int,
        codebook: str,
        base_scale: torch.Tensor,
    ):
        super().__init__()
        self.nbits = int(nbits)
        cb = codebook_fp16(self.nbits, codebook).float()
        self.register_buffer("rows", rows.to(torch.int64))
        self.register_buffer("cb", cb)
        self.register_buffer("bounds", 0.5 * (cb[:-1] + cb[1:]))
        self.register_buffer("base_scale", base_scale.float())
        self.scale_mult = nn.Parameter(
            torch.ones(rows.numel(), dtype=torch.float32)
        )

    def scale_fp16_and_ste(self, grad: bool) -> tuple[torch.Tensor, torch.Tensor]:
        sc_c = (self.base_scale * self.scale_mult).clamp(0.0, FP16_MAX)
        sc_q = sc_c.detach().to(torch.float16).float()
        sc_h = _ste(sc_q, sc_c) if grad else sc_q
        return sc_q, sc_h

    @torch.no_grad()
    def project(self) -> None:
        max_mult = _max_scale_mult(self.base_scale)
        self.scale_mult.clamp_(torch.zeros_like(max_mult), max_mult)


class FakeQuantLinearV4(nn.Module):
    """Exact HI2 v4.0 decode as a differentiable function of float32 latents
    (stored ``1D FWHT-128`` basis) and per-row ``fp16`` scale multipliers.

    Duck-type compatible with :func:`hi2.qad.train_layer`.
    """

    def __init__(
        self,
        w: torch.Tensor,
        t0: HI2V4Tensor,
        init: str = "weights",
        units: str = "step",
    ):
        super().__init__()
        if init not in ("ptq", "weights"):
            raise ValueError(f"init must be 'ptq' or 'weights', got {init!r}")
        if units not in ("abs", "step"):
            raise ValueError(f"units must be 'abs' or 'step', got {units!r}")
        r, k = t0.shape
        if k % TILE:
            raise ValueError(f"K={k} must be a multiple of {TILE}")
        self.shape = (r, k)
        self.codebook = t0.codebook
        self.col_seed = int(t0.col_seed)
        self.col_off = int(t0.col_off)
        cs = t0.col_scale
        self.has_scale = cs is not None
        self.register_buffer("row_nbits", t0.row_nbits.clone())
        self.register_buffer(
            "col_scale",
            cs.clone() if cs is not None else torch.ones(0, dtype=torch.float16),
        )
        self.register_buffer("h128", hadamard(TILE, dtype=torch.float32))
        self.register_buffer(
            "dr",
            _col_signs(
                k // TILE, self.col_seed, self.col_off, torch.float32, "cpu"
            ).unsqueeze(0),
        )

        nb = t0.row_nbits.to(torch.int64)
        groups: list[_GroupV4] = []
        v = torch.zeros(r, k, dtype=torch.float32) if init == "ptq" else None
        for nbits in sorted(set(nb.tolist())):
            rows = (nb == nbits).nonzero().flatten()
            if rows.numel() == 0:
                continue
            grp = _GroupV4(rows, nbits, self.codebook, t0.row_scale[rows])
            groups.append(grp)
            if v is not None:
                wr = (k * nbits) // 32
                widx = t0.code_off[rows].to(torch.int64).unsqueeze(1) + torch.arange(wr)
                codes = unpack_codes_v4(t0.codes[widx], nbits)
                v[rows] = grp.base_scale.unsqueeze(-1) * grp.cb[codes]
        if v is None:
            wf = w.float()
            if cs is not None:
                wf = wf * cs.to(wf.device, dtype=torch.float32)
            v = rot_1d(wf, col_seed=self.col_seed, col_off=self.col_off).cpu().float()

        self.groups = nn.ModuleList(groups)
        perm = torch.cat([g.rows for g in groups])
        self.register_buffer("inv_perm", torch.argsort(perm))

        self.step_units = units == "step"
        if self.step_units:
            unit_row = torch.ones(r, 1, dtype=torch.float32)
            for g in groups:
                mean_step = (g.cb[1:] - g.cb[:-1]).mean()
                u = g.base_scale.unsqueeze(-1) * mean_step
                unit_row[g.rows] = torch.where(u > 0, u, torch.ones_like(u))
            self.register_buffer("unit", unit_row)
            self.latent = nn.Parameter((v / unit_row).contiguous())
        else:
            self.register_buffer("unit", torch.ones(0, dtype=torch.float32))
            self.latent = nn.Parameter(v.clone().contiguous())

    def param_groups(self) -> tuple[list[nn.Parameter], list[nn.Parameter]]:
        return [self.latent], [g.scale_mult for g in self.groups]

    @torch.no_grad()
    def project(self) -> None:
        for g in self.groups:
            g.project()

    def _group(
        self, g: _GroupV4, grad: bool
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        sc_q, sc_h = g.scale_fp16_and_ste(grad)
        v = self.latent[g.rows]
        if self.step_units:
            v = v * self.unit[g.rows]
        if not grad:
            v = v.detach()
        zero = sc_q == 0
        safe_sc = torch.where(zero, torch.ones_like(sc_h), sc_h)
        z = v / safe_sc.unsqueeze(-1)
        with torch.no_grad():
            q = torch.bucketize(z.detach(), g.bounds)
            q = torch.where(zero.unsqueeze(-1), torch.zeros_like(q), q)
            cb_q = g.cb[q]
            val = (sc_q.unsqueeze(-1) * cb_q).to(torch.float16).float()
        if grad:
            zc = z.clamp(float(g.cb[0]), float(g.cb[-1]))
            y = sc_h.unsqueeze(-1) * _ste(cb_q, zc)
            val = _ste(val, y)
        return val, q, sc_q.to(torch.float16)

    def stored(self, grad: bool = True) -> torch.Tensor:
        parts = [self._group(g, grad)[0] for g in self.groups]
        return torch.cat(parts)[self.inv_perm]

    def forward(self) -> torch.Tensor:
        w = _unrot_1d_fast(self.stored(True), self.h128, self.dr)
        if self.has_scale:
            w = w / self.col_scale.float()
        return w

    @torch.no_grad()
    def export(self, stager=None) -> HI2V4Tensor:
        to_host = (
            (lambda t: stager.to_host(t)) if stager is not None else (lambda t: t.cpu())
        )
        pieces = []
        for g in self.groups:
            _, q, sc16 = self._group(g, False)
            pieces.append(
                (to_host(g.rows), to_host(q.to(torch.uint8)), to_host(sc16))
            )
        return assemble_v4(
            pieces,
            row_nbits=to_host(self.row_nbits),
            k=self.shape[1],
            codebook=self.codebook,
            col_scale=to_host(self.col_scale) if self.has_scale else None,
            col_seed=self.col_seed,
            col_off=self.col_off,
        )


class ScaleLinearV4(nn.Module):
    """Quantized HI2 v4.0 Linear with frozen packed codes and trainable row scales."""

    def __init__(self, t: HI2V4Tensor, bias: torch.Tensor | None = None):
        super().__init__()
        r, k = t.shape
        if k % TILE:
            raise ValueError(f"K={k} must be a multiple of {TILE}")
        self.shape = (r, k)
        self.codebook = t.codebook
        self.col_seed = int(t.col_seed)
        self.col_off = int(t.col_off)
        self.has_scale = t.col_scale is not None
        self.register_buffer("row_nbits", t.row_nbits.clone())
        self.register_buffer(
            "col_scale",
            t.col_scale.float() if self.has_scale else torch.ones(0, dtype=torch.float32),
        )
        self.register_buffer("h128", hadamard(TILE, dtype=torch.float32))
        self.register_buffer(
            "dr",
            _col_signs(
                k // TILE, self.col_seed, self.col_off, torch.float32, "cpu"
            ).unsqueeze(0),
        )

        nb = t.row_nbits.to(torch.int64)
        self.cfgs: list[int] = []
        mults: list[nn.Parameter] = []
        rows_all: list[torch.Tensor] = []
        for i, nbits in enumerate(sorted(set(nb.tolist()))):
            rows = (nb == nbits).nonzero().flatten()
            if rows.numel() == 0:
                continue
            wr = (k * nbits) // 32
            widx = t.code_off[rows].to(torch.int64).unsqueeze(1) + torch.arange(wr)
            self.register_buffer(f"codes{i}", t.codes[widx].contiguous())
            self.register_buffer(f"rows{i}", rows.to(torch.int64))
            self.register_buffer(f"cb{i}", codebook_fp16(nbits, self.codebook).float())
            self.register_buffer(f"base_scale{i}", t.row_scale[rows].float())
            mults.append(nn.Parameter(torch.ones(rows.numel(), dtype=torch.float32)))
            rows_all.append(rows)
            self.cfgs.append(int(nbits))
        self.scale_mult = nn.ParameterList(mults)
        self.register_buffer("inv_perm", torch.argsort(torch.cat(rows_all)))
        self.bias = None if bias is None else nn.Parameter(bias, requires_grad=False)

    def codes_u8(self, i: int) -> torch.Tensor:
        return unpack_codes_v4(getattr(self, f"codes{i}"), self.cfgs[i]).to(torch.uint8)

    def _scales(self, i: int) -> tuple[torch.Tensor, torch.Tensor]:
        base = getattr(self, f"base_scale{i}")
        sc_c = (base * self.scale_mult[i]).clamp(0.0, FP16_MAX)
        sc_q = sc_c.detach().to(torch.float16).float()
        return sc_q, _ste(sc_q, sc_c)

    @torch.no_grad()
    def project(self) -> None:
        for i in range(len(self.cfgs)):
            base = getattr(self, f"base_scale{i}")
            max_mult = _max_scale_mult(base)
            self.scale_mult[i].clamp_(torch.zeros_like(max_mult), max_mult)

    def stored(self) -> torch.Tensor:
        parts = []
        for i in range(len(self.cfgs)):
            cb = getattr(self, f"cb{i}")
            q = self.codes_u8(i).to(torch.int64)
            sc_q, sc_h = self._scales(i)
            cb_q = cb[q]
            with torch.no_grad():
                val = (sc_q.unsqueeze(-1) * cb_q).to(torch.float16).float()
            y = sc_h.unsqueeze(-1) * cb_q
            parts.append(_ste(val, y))
        return torch.cat(parts)[self.inv_perm]

    def weight(self) -> torch.Tensor:
        w = _unrot_1d_fast(self.stored(), self.h128, self.dr)
        if self.has_scale:
            w = w / self.col_scale
        return w

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bias = None if self.bias is None else self.bias.to(x.dtype)
        return F.linear(x, self.weight().to(x.dtype), bias)

    @torch.no_grad()
    def export(self, stager=None) -> HI2V4Tensor:
        to_host = (
            (lambda t: stager.to_host(t)) if stager is not None else (lambda t: t.cpu())
        )
        pieces = []
        for i in range(len(self.cfgs)):
            sc_q, _ = self._scales(i)
            pieces.append(
                (
                    to_host(getattr(self, f"rows{i}")),
                    to_host(self.codes_u8(i)),
                    to_host(sc_q.to(torch.float16)),
                )
            )
        return assemble_v4(
            pieces,
            row_nbits=to_host(self.row_nbits),
            k=self.shape[1],
            codebook=self.codebook,
            col_scale=to_host(self.col_scale.to(torch.float16))
            if self.has_scale
            else None,
            col_seed=self.col_seed,
            col_off=self.col_off,
        )


@torch.no_grad()
def changed_scales(
    scale_params: list[tuple[torch.Tensor, nn.Parameter]], init_scales: list[torch.Tensor]
) -> dict:
    """Count how many ``fp16`` row scales differ from the start of final logit-KL."""
    changed = 0
    total = 0
    for (base, mult), was in zip(scale_params, init_scales):
        cur = (base * mult.detach()).clamp(0.0, FP16_MAX).to(torch.float16)
        changed += int((cur != was.to(cur.device)).sum())
        total += cur.numel()
    return {
        "count": changed,
        "values": total,
        "share": changed / total if total else 0.0,
    }


def fake_quants_v4(
    layer: nn.Module,
    names: list[str],
    inits: dict[str, HI2V4Tensor],
    qc: QadConfig,
    wstager: PinnedWindow,
) -> tuple[dict[str, FakeQuantLinearV4], dict[str, FakeQuantLinearV4] | None]:
    """Create training ``FakeQuantLinearV4`` modules and optional PTQ fallbacks."""

    def weight(name: str) -> torch.Tensor:
        return wstager.to_host(layer.get_submodule(name).weight.detach().float())

    fq = {
        name: FakeQuantLinearV4(weight(name), inits[name], qc.init, qc.latent_units)
        for name in names
    }
    fb = None
    if qc.init != "ptq":
        fb = {
            name: FakeQuantLinearV4(
                dequantize_v4(inits[name]).float(), inits[name], "ptq", "abs"
            )
            for name in names
        }
    return fq, fb


def qad_layerwise_v4(
    model: nn.Module,
    ids: torch.Tensor,
    inits: dict[str, HI2V4Tensor],
    qc: QadConfig,
    ex,
    workdir: Path,
    include,
    exclude,
    resolve,
    fp: str,
    limit_layers: int | None = None,
    log=print,
    qdir: Path | None = None,
) -> QadResult:
    """Layer-wise QAD for HI2 v4.0 tensors, mirroring :func:`hi2.qad.qad_layerwise`."""
    from .checkpoint import is_eligible
    from .layerwise import capture_inputs, find_layers

    path, layers = find_layers(model)
    prefix = path + "."
    n_layers = len(layers) if limit_layers is None else min(limit_layers, len(layers))
    train_set = parse_layers(qc.layers, len(layers))
    hidden, kwargs = capture_inputs(model, layers, ids)
    n = len(hidden)
    if n < qc.val + 1:
        raise SystemExit(f"QAD v4 needs more than {qc.val} sequences, got {n}")
    dt = buffer_dtype(qc, n, hidden[0].shape[-2], hidden[0].shape[-1], log)
    xt, xs, yt = _buffers(hidden, dt)
    del hidden
    train_idx, val_idx = split_indices(n, qc)
    qdir = qdir or workdir / "qad_v4"
    qdir.mkdir(parents=True, exist_ok=True)
    res = QadResult()
    t_start, trained_time, trained_n = time.time(), 0.0, 0
    todo = sorted(i for i in train_set if i < n_layers)
    budget = StepBudget(qc, len(todo))
    head = None
    if qc.kl_layers > 0:
        head = (final_norm(model, path), model.get_output_embeddings())
    log(
        f"QAD v4: {n_layers} layers ({len(todo)} trained), {len(train_idx)} train + {len(val_idx)} held-out "
        f"sequences of {ids.shape[1]} tokens, {qc.steps} steps x {qc.batch} seqs per layer, "
        f"lr {qc.lr_w:g}/{qc.lr_p:g}, init {qc.init}, buffers {str(dt).removeprefix('torch.')}, "
        f"training on {ex.primary}"
        + (f", math {qc.dtype}" if qc.dtype != "float32" else "")
    )
    wstager = PinnedWindow()
    trained: set[int] = set()
    for li in todo:
        art = qdir / f"layer{li:03d}.pt"
        rec = torch.load(art, weights_only=False, mmap=True) if art.exists() else None
        if rec is None or rec.get("fingerprint") != fp:
            trained.add(li)
    propagate = bool(trained)
    for li in range(n_layers):
        layer = layers[li]
        linears: dict[str, str] = {}
        for name, mod in layer.named_modules():
            full = f"{prefix}{li}.{name}.weight"
            if isinstance(mod, nn.Linear) and is_eligible(
                full, mod.weight.shape, mod.weight.dtype, include, exclude
            ):
                ckpt = resolve(full) if resolve else full
                if ckpt is not None and ckpt in inits:
                    linears[name] = ckpt
        if propagate:
            _propagate(layer, ex, xt, kwargs, yt)
        art = qdir / f"layer{li:03d}.pt"
        rec = torch.load(art, weights_only=False) if art.exists() else None
        norms: dict = {}
        if rec is not None and rec.get("fingerprint") == fp:
            tensors, info = rec["tensors"], rec["info"]
            norms = rec.get("norms", {})
            log(f"QAD v4 layer {li}: reusing {art.name}")
            if li in todo:
                budget.record(info)
        else:
            tl = time.time()
            layer_inits = {nm: inits[ckpt] for nm, ckpt in linears.items()}
            if li in train_set and linears:
                fq, fb = fake_quants_v4(layer, list(linears), layer_inits, qc, wstager)
                info = train_layer(
                    layer,
                    fq,
                    xs,
                    yt,
                    train_idx,
                    val_idx,
                    kwargs,
                    qc,
                    ex.primary,
                    log,
                    f"L{li}",
                    fb,
                    budget.allot(),
                    head if li >= n_layers - qc.kl_layers else None,
                    ex.devices,
                )
                norms = info.pop("norms", {})
                tensors = {linears[nm]: m.export(wstager) for nm, m in fq.items()}
                del fq, fb
                if ex.primary.type == "cuda":
                    torch.accelerator.empty_cache()
                trained_time += time.time() - tl
                trained_n += 1
                budget.record(info)
            else:
                tensors = {linears[nm]: t for nm, t in layer_inits.items()}
                info = {"kept": "ptq", "seconds": time.time() - tl}
            atomic_torch_save(
                {"fingerprint": fp, "tensors": tensors, "info": info, **({"norms": norms} if norms else {})},
                art,
            )
            left = len([i for i in todo if i > li])
            eta = (trained_time / max(trained_n, 1)) * left
            if "val_before" in info:
                gain = 1 - info["val_after"] / max(info["val_before"], 1e-30)
                log(
                    f"QAD v4 layer {li}/{n_layers - 1}: {len(linears)} linears, held-out nMSE "
                    f"{info['val_before']:.4e} -> {info['val_after']:.4e} ({-100 * gain:+.1f}%, kept {info['kept']}), "
                    f"{info['steps']}/{info['allotted']} steps, {info['seconds']:.0f} s, ETA {eta / 60:.1f} min"
                )
            else:
                log(f"QAD v4 layer {li}/{n_layers - 1}: {len(linears)} linears kept at PTQ")
        res.tensors.update(tensors)
        res.layers.append({"layer": li, **{k: v for k, v in info.items() if k != "trace"}})

        originals = {}
        for name, ckpt in linears.items():
            mod = layer.get_submodule(name)
            originals[name] = mod.weight.data
            mod.weight.data = dequantize_v4(tensors[ckpt]).to(mod.weight.dtype)
        norm_orig = {}
        for pn, val in norms.items():
            prm = layer.get_parameter(pn)
            norm_orig[pn] = prm.data
            prm.data = val.to(torch.float16).to(prm.dtype)
            full = f"{prefix}{li}.{pn}"
            res.dense[(resolve(full) if resolve else full) or full] = val.to(torch.float16)
        if propagate:
            _propagate(layer, ex, xs, kwargs, xs)
        for name, wv in originals.items():
            layer.get_submodule(name).weight.data = wv
        for pn, wv in norm_orig.items():
            layer.get_parameter(pn).data = wv
        xt, yt = yt, xt
        gc.collect()
    if todo:
        log(budget.summary())
    if propagate and qc.final_kl > 0 and n_layers == len(layers) and xt:
        norm = final_norm(model, path)
        out = torch.empty((len(xt), *xt[0].shape[1:]), dtype=torch.float32)
        with torch.no_grad():
            for i, x in enumerate(xt):
                out[i].copy_(norm(x.float())[0])
        atomic_torch_save({"fingerprint": fp, "head_inputs": out}, qdir / "head_inputs.pt")
        log(f"QAD v4: saved teacher head_inputs ({out.numel() * 4 / 2**30:.2f} GiB)")
        del out
    return res


def final_kl_v4(
    model: nn.Module,
    ids: torch.Tensor,
    train_idx: list[int],
    val_idx: list[int],
    tensors: dict[str, HI2V4Tensor],
    dense: dict[str, torch.Tensor],
    qc: QadConfig,
    devs: torch.device | list[torch.device],
    resolve,
    log=print,
    head_inputs: torch.Tensor | None = None,
) -> tuple[dict[str, HI2V4Tensor], dict[str, torch.Tensor], dict]:
    """Whole-network logit-KL distillation over HI2 v4.0 row scales and norms."""
    from .finalkl import _checkpointed, _head_input, _kl_loss, _logits_fn
    from .layerwise import find_layers
    from .sensitivity import shard_layers

    devs = [devs] if isinstance(devs, torch.device) else list(devs)
    dev, last = devs[0], devs[-1]

    def place():
        if len(devs) == 1:
            module_to_device(model, dev)
            return []
        return shard_layers(model, devs)

    t0 = time.time()
    torch.manual_seed(qc.seed)
    lm = _logits_fn(model)
    stager = PinnedWindow()
    if head_inputs is not None:
        teach = {}
        for i in sorted(set(train_idx) | set(val_idx)):
            hi = head_inputs[i]
            if hi.dim() == 3 and hi.shape[0] == 1:
                hi = hi[0]
            teach[i] = hi
        t_teacher = 0.0
    else:
        hooks = place()
        teach = {}
        with torch.no_grad():
            for i in sorted(set(train_idx) | set(val_idx)):
                teach[i] = stager.to_host(
                    _head_input(model, ids[i : i + 1].to(dev)).float()
                )
        for h in hooks:
            h.remove()
        module_to_host(model, stager)
        t_teacher = time.time() - t0

    mods: dict[str, ScaleLinearV4] = {}
    for name, mod in list(model.named_modules()):
        if isinstance(mod, nn.Linear):
            ckpt = resolve(f"{name}.weight")
            if ckpt in tensors:
                b = mod.bias.detach().float() if mod.bias is not None else None
                sl = ScaleLinearV4(tensors[ckpt], b)
                model.set_submodule(name, sl)
                mods[ckpt] = sl

    norms: dict[str, nn.Parameter] = {}
    for name, p in model.named_parameters():
        if is_norm_param(name, p):
            ckpt = resolve(name) or name
            if ckpt in dense:
                p.data = dense[ckpt].to(p.dtype)
            norms[ckpt] = p
    for p in model.parameters():
        p.requires_grad_(False)

    groups = []
    scale_pairs: list[tuple[torch.Tensor, nn.Parameter]] = []
    scale_p: list[nn.Parameter] = []
    if qc.final_bytes:
        for m in mods.values():
            for i in range(len(m.cfgs)):
                base = getattr(m, f"base_scale{i}")
                mult = m.scale_mult[i]
                mult.requires_grad_(True)
                scale_pairs.append((base, mult))
                scale_p.append(mult)
        groups.append({"params": scale_p, "lr": qc.final_lr_p})
    if qc.final_norms and norms:
        for p in norms.values():
            p.data = p.data.float()
            p.requires_grad_(True)
        groups.append({"params": list(norms.values()), "lr": qc.final_lr_norm})

    place()
    model.eval()
    _, layers = find_layers(model)
    opt = torch.optim.AdamW(groups, weight_decay=0.0)
    steps = qc.final_kl
    warm = max(1, int(qc.warmup * steps))

    def lr_scale(s: int) -> float:
        if s < warm:
            return (s + 1) / warm
        return 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_scale)
    trainable = [p for g in groups for p in g["params"]]

    def snapshot():
        return [p.detach().to("cpu", copy=True) for p in trainable]

    def restore(st) -> None:
        with torch.no_grad():
            for p, v in zip(trainable, st):
                p.copy_(v.to(p.device))

    n_tok = ids.shape[1]
    k_tok = min(qc.final_tokens, n_tok) if qc.final_tokens > 0 else n_tok
    gen = torch.Generator().manual_seed(qc.seed + 2)

    def positions():
        if k_tok >= n_tok:
            return None
        return torch.randperm(n_tok, generator=gen)[:k_tok].sort().values.to(last)

    @torch.no_grad()
    def val_kl() -> tuple[float, list[float]]:
        each = [
            _kl_loss(
                lm,
                _head_input(model, ids[i : i + 1].to(dev)).float(),
                teach[i].to(last),
                None,
                grad=False,
            )
            for i in val_idx
        ]
        return sum(each) / max(len(val_idx), 1), each

    acc = getattr(torch, "accelerator", None)
    on_gpu = dev.type != "cpu" and acc is not None
    peak = [0.0] * len(devs)

    def note_peaks() -> list[float]:
        if not on_gpu:
            return []
        now = [torch.cuda.max_memory_allocated(d) / 2**30 for d in devs]
        for d in devs:
            torch.cuda.reset_peak_memory_stats(d)
        for i, gib in enumerate(now):
            peak[i] = max(peak[i], gib)
        return now

    if on_gpu:
        for d in devs:
            torch.cuda.reset_peak_memory_stats(d)

    v0, v0_each = val_kl()
    best, best_state, best_step = v0, snapshot(), 0
    init_scales = [base.to(torch.float16).cpu().clone() for base, _ in scale_pairs]

    def sc_stats() -> dict:
        return changed_scales(scale_pairs, init_scales)

    log(
        f"final KL v4: {len(mods)} quantized Linears, {len(norms)} norms, "
        f"{sum(p.numel() for p in trainable) / 1e6:.2f}M trainable values, {steps} steps x "
        f"{qc.final_batch} windows, held-out KL {v0:.4f} (teacher {t_teacher:.0f} s)"
    )
    every = max(1, steps // max(1, qc.final_evals))
    order: list[int] = []
    g = torch.Generator().manual_seed(qc.seed)
    trace = [(0, None, v0)]
    evals = [{"step": 0, "held_out": v0, "windows": v0_each, "changed_scales": sc_stats()}]
    steps_log: list[dict] = []
    touched: set[str] = set()
    with _checkpointed(layers):
        for step in range(steps):
            t_step = time.time()
            if len(order) < qc.final_batch:
                order += [
                    train_idx[j]
                    for j in torch.randperm(len(train_idx), generator=g).tolist()
                ]
            batch, order = order[: qc.final_batch], order[qc.final_batch :]
            tot = 0.0
            for i in batch:
                hs = _head_input(model, ids[i : i + 1].to(dev)).float()
                hd = hs.detach().requires_grad_(True)
                tot += _kl_loss(lm, hd, teach[i].to(last), positions()) / len(batch)
                hs.backward(hd.grad / len(batch))
            if step == 0:
                touched = {c for c, p in norms.items() if p.grad is not None}
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            for m in mods.values():
                m.project()
            step_s = time.time() - t_step
            now = note_peaks()
            steps_log.append(
                {
                    "step": step + 1,
                    "train": tot,
                    "seconds": round(step_s, 1),
                    "peak_gib": [round(x, 2) for x in now],
                }
            )
            log(
                f"  final KL v4 step {step + 1}/{steps} train {tot:.4f}, {step_s:.1f} s"
                + (f", peak {'/'.join(f'{x:.1f}' for x in now)} GiB" if now else "")
            )
            if (step + 1) % every == 0 or step + 1 == steps:
                vl, each = val_kl()
                note_peaks()
                cs = sc_stats()
                trace.append((step + 1, tot, vl))
                evals.append(
                    {"step": step + 1, "held_out": vl, "windows": each, "changed_scales": cs}
                )
                if vl < best:
                    best, best_state, best_step = vl, snapshot(), step + 1
                log(
                    f"  final KL v4 step {step + 1}/{steps} train {tot:.4f} held-out {vl:.4f} "
                    f"scales changed {cs['count']:,}/{cs['values']:,} ({100 * cs['share']:.2f} %)"
                )

    restore(best_state)
    out_t = dict(tensors)
    for ckpt, m in mods.items():
        out_t[ckpt] = m.export(stager)
    out_d = dict(dense)
    if qc.final_norms and steps > 0:
        for ckpt, p in norms.items():
            if ckpt in touched:
                out_d[ckpt] = p.detach().to(torch.float16).cpu()
    note_peaks()
    kept_sc = sc_stats()
    info = {
        "val_before": v0,
        "val_after": best,
        "kept": "init" if best == v0 else "best",
        "best_step": best_step,
        "steps": steps,
        "seconds": time.time() - t0,
        "teacher_seconds": t_teacher,
        "gpu_peak_gib": max(peak) if on_gpu else None,
        "gpu_peak_gib_per_device": [round(x, 2) for x in peak] if on_gpu else None,
        "changed_scales": kept_sc,
        "trace": trace,
        "evals": evals,
        "steps_log": steps_log,
    }
    log(
        f"final KL v4: held-out KL {v0:.4f} -> {best:.4f} ({100 * (best / max(v0, 1e-30) - 1):+.1f}%), "
        f"kept {info['kept']} (step {best_step}), scales changed {kept_sc['count']:,}/{kept_sc['values']:,}, "
        f"{info['seconds'] / 60:.1f} min"
    )
    return out_t, out_d, info
