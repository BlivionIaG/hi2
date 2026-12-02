# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the hi2 project
"""Shared layer-by-layer pass, input capture, and host memory utilities."""

import contextlib
import copy
import os
from concurrent.futures import ThreadPoolExecutor

import torch
from torch import nn

from .checkpoint import is_eligible
from .executor import activate
from .hessian import HessianStats
from .moe import sibling_leader
from .pinned import PinnedWindow, module_to_device

LAYER_PATHS = (
    "model.layers",
    "model.model.layers",
    "model.language_model.layers",
    "language_model.model.layers",
    "transformer.h",
    "gpt_neox.layers",
    "model.decoder.layers",
)


class _Stop(Exception):
    pass


def find_layers(model: nn.Module) -> tuple[str, nn.ModuleList]:
    for path in LAYER_PATHS:
        obj = model
        try:
            for part in path.split("."):
                obj = getattr(obj, part)
        except AttributeError:
            continue
        if isinstance(obj, nn.ModuleList):
            return path, obj
    raise ValueError(f"cannot find the decoder layers (tried {LAYER_PATHS})")


def to_device(obj, dev, stager=None):
    """Move ``obj`` to ``dev``, staging host tensors through ``stager`` when given."""
    if isinstance(obj, torch.Tensor):
        if stager is not None and obj.device.type == "cpu":
            return stager.to_device(obj, dev)
        return obj.to(dev)
    if isinstance(obj, tuple):
        return tuple(to_device(o, dev, stager) for o in obj)
    if isinstance(obj, list):
        return [to_device(o, dev, stager) for o in obj]
    if isinstance(obj, dict):
        return {k: to_device(v, dev, stager) for k, v in obj.items()}
    return obj


class _Catcher(nn.Module):
    """Stands in for layer 0: records its input and keyword arguments, then stops."""

    def __init__(self, layer: nn.Module):
        super().__init__()
        self.layer = layer
        self.inputs: list[torch.Tensor] = []
        self.kwargs: dict | None = None

    def __getattr__(self, name):
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self.layer, name)

    def forward(self, hidden_states, *args, **kwargs):
        self.inputs.append(hidden_states.detach().cpu())
        if self.kwargs is None:
            self.kwargs = kwargs
        raise _Stop


def capture_inputs(model: nn.Module, layers: nn.ModuleList, ids: torch.Tensor):
    """Layer-0 hidden states for each calibration sequence (batch size 1)."""
    catcher = _Catcher(layers[0])
    layers[0] = catcher
    try:
        for i in range(ids.shape[0]):
            with contextlib.suppress(_Stop):
                model(ids[i : i + 1], use_cache=False)
    finally:
        layers[0] = catcher.layer
    kwargs = {k: v for k, v in (catcher.kwargs or {}).items() if k != "past_key_values"}
    kwargs["use_cache"] = False
    return catcher.inputs, kwargs


def _chunks(items, batch):
    if not batch or len(items) <= batch:
        return [items]
    return [items[s : s + batch] for s in range(0, len(items), batch)]


def _extra_inputs(extras, chunk, stager, dev) -> dict:
    return {
        k: stager.to_device(torch.cat([v[i] for i in chunk], dim=0), dev)
        for k, v in (extras or {}).items()
    }


def _expand_batch(kwargs, n: int):
    def one(v):
        if torch.is_tensor(v) and v.dim() >= 2 and v.shape[0] == 1:
            return v.expand(n, *v.shape[1:])
        if isinstance(v, (tuple, list)):
            return type(v)(one(x) for x in v)
        return v

    return {k: one(v) for k, v in kwargs.items()}


def _run(
    layer,
    dev,
    items,
    hidden,
    kwargs,
    linears,
    k_of,
    with_hessian=False,
    resident=False,
    extras=None,
    batch=None,
    cast=True,
):
    """Run ``items`` through a device copy of ``layer``."""
    stats: dict = {}
    hess: dict[str, HessianStats] = {}
    leader_of: dict[str, str] = {}
    groups: dict[tuple, str] = {}
    keep_alive: list[torch.Tensor] = []

    def make_hook(key):
        def hook(_mod, args):
            x = args[0].detach()
            gk = (x.data_ptr(), tuple(x.shape))
            lead = leader_of.get(key)
            if lead is None:
                lead = leader_of[key] = groups.get(gk, key)
                if lead == key and with_hessian:
                    hess[key] = HessianStats(k_of[key], dev)
            if gk not in groups:
                groups[gk] = lead
                keep_alive.append(x)
            if lead == key and with_hessian:
                hess[key].update(x)

        return hook

    hooks = []
    for n, mod in layer.named_modules():
        if n in linears:
            hooks.append(mod.register_forward_pre_hook(make_hook(n)))
    first = next(layer.parameters(), None)
    dtype = None if first is None or not cast else first.dtype
    stager = PinnedWindow()
    kw = to_device(kwargs, dev, stager)
    outs = {}
    with torch.no_grad():
        if len(items) > 1 and os.environ.get("HI2_LAYER_BATCH", "1") != "0":
            for chunk in _chunks(items, batch):
                xs = torch.cat([hidden[i] for i in chunk], dim=0)
                out = layer(
                    stager.to_device(xs, dev, dtype),
                    **_extra_inputs(extras, chunk, stager, dev),
                    **_expand_batch(kw, len(chunk)),
                )
                o = (out[0] if isinstance(out, tuple) else out).detach()
                del xs
                for k, i in enumerate(chunk):
                    part = o[k : k + 1]
                    outs[i] = part if resident else stager.to_host(part)
                groups.clear()
                keep_alive.clear()
        else:
            for i in items:
                out = layer(
                    stager.to_device(hidden[i], dev, dtype),
                    **_extra_inputs(extras, [i], stager, dev),
                    **kw,
                )
                o = (out[0] if isinstance(out, tuple) else out).detach()
                outs[i] = o if resident else stager.to_host(o)
                groups.clear()
                keep_alive.clear()
    for h in hooks:
        h.remove()
    return outs, stats, hess, leader_of


def _device_pass(
    layer,
    dev,
    items,
    hidden,
    kwargs,
    linears,
    k_of,
    with_hessian,
    resident=False,
    extras=None,
    batch=None,
    cast=True,
):
    activate(dev)
    return _run(
        module_to_device(copy.deepcopy(layer), dev),
        dev,
        items,
        hidden,
        kwargs,
        linears,
        k_of,
        with_hessian,
        resident,
        extras,
        batch,
        cast,
    )


def _layer_pass(
    layer,
    devices,
    n_seq,
    hidden,
    kwargs,
    linears,
    k_of,
    with_hessian=False,
    resident=False,
    extras=None,
    batch=None,
    cast=True,
):
    """Run all sequences through ``layer``, split round-robin over ``devices``."""
    splits = [list(range(i, n_seq, len(devices))) for i in range(len(devices))]
    jobs = list(zip(devices, splits))
    if len(jobs) == 1:
        dev, items = jobs[0]
        return [
            _device_pass(
                layer,
                dev,
                items,
                hidden,
                kwargs,
                linears,
                k_of,
                with_hessian,
                resident,
                extras,
                batch,
                cast,
            )
        ]
    with ThreadPoolExecutor(len(jobs)) as pool:
        futs = [
            pool.submit(
                _device_pass,
                layer,
                dev,
                items,
                hidden,
                kwargs,
                linears,
                k_of,
                with_hessian,
                resident,
                extras,
                batch,
                cast,
            )
            for dev, items in jobs
        ]
        return [f.result() for f in futs]


def _layer_linears(layer, li, prefix, include, exclude, resolve, log) -> dict[str, str]:
    """``{module name: checkpoint tensor name}`` of the Linears of decoder layer ``li``."""
    linears = {}
    for n, mod in layer.named_modules():
        full = f"{prefix}{li}.{n}.weight"
        if isinstance(mod, nn.Linear) and is_eligible(
            full, mod.weight.shape, mod.weight.dtype, include, exclude
        ):
            ckpt = resolve(full) if resolve else full
            if ckpt is None:
                log(f"warning: {full} has no tensor in the checkpoint; skipped")
                continue
            linears[n] = ckpt
    return linears


def _trim_host() -> None:
    try:
        import ctypes

        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except (OSError, AttributeError):
        pass


def _rss_gib() -> int:
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) >> 20
    except OSError:
        pass
    return 0


__all__ = [
    "LAYER_PATHS",
    "_Stop",
    "_layer_linears",
    "_layer_pass",
    "_rss_gib",
    "_trim_host",
    "capture_inputs",
    "find_layers",
    "sibling_leader",
    "to_device",
]
