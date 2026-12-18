# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the hi2 project
"""Model placement, layer sharding, and replay helpers."""

import os

import regex as re
import torch
from torch import nn

from .executor import Executor
from .pinned import PinnedWindow, module_to_device

FIT_FRACTION = 0.6
SHARD_FRACTION = 0.8
HOST_FIT_FRACTION = 0.9
_LAYER_IDX = re.compile(r"\blayers\.(\d+)\.")


def _layer_index(name: str) -> int:
    m = _LAYER_IDX.search(name)
    return int(m.group(1)) if m else 0


def _layers(model):
    from .layerwise import find_layers

    try:
        return find_layers(model)[1]
    except ValueError:
        return None


class _Replay(nn.Module):
    """Stands in for a decoder layer before a perturbed one: returns recorded output."""

    def __init__(self, layer: nn.Module, out):
        super().__init__()
        self.layer = layer
        self.out = out

    def __getattr__(self, name):
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self.layer, name)

    def forward(self, *args, **kwargs):
        return self.out


def probe_fits(weight_bytes: int, device_bytes: int, n_devices: int) -> bool:
    """Whether the model fits on one device or split over ``n_devices``."""
    return (
        weight_bytes <= FIT_FRACTION * device_bytes
        or weight_bytes / n_devices <= SHARD_FRACTION * device_bytes
    )


def fp32_weight_bytes(src) -> int:
    """Model weight bytes in float32, estimated from config and checkpoint files."""
    import json
    from pathlib import Path

    from .inkling_source import stock_view

    view = stock_view(src)
    if view is not None:
        return 4 * view.parameters()
    src = Path(src)
    cfg = json.loads((src / "config.json").read_text())
    dt = cfg.get("torch_dtype") or cfg.get("dtype") or "bfloat16"
    scale = 1 if str(dt).lower() in ("float32", "fp32") else 2
    files = list(src.glob("*.safetensors")) or list(src.glob("*.bin"))
    return sum(f.stat().st_size for f in files) * scale


def host_mem_bytes() -> int:
    """Host total RAM in bytes."""
    try:
        import psutil

        return psutil.virtual_memory().total
    except ImportError:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")


def plan_placement(
    weight_bytes: int, device_bytes: int, n_devices: int, host_bytes: int = 0
) -> str:
    """Choose ``single``, ``shard``, or ``host_shard`` placement."""
    if weight_bytes <= FIT_FRACTION * device_bytes:
        return "single"
    if probe_fits(weight_bytes, device_bytes, n_devices):
        return "shard"
    if host_bytes and weight_bytes <= HOST_FIT_FRACTION * host_bytes:
        return "host_shard"
    raise SystemExit(
        f"model weights ({weight_bytes / 2**30:.0f} GiB) do not "
        f"fit {n_devices} device(s) of {device_bytes / 2**30:.0f} GiB."
    )


def _move_own(module: nn.Module, dev: torch.device) -> None:
    stager = PinnedWindow()
    for p in module.parameters(recurse=False):
        p.data = stager.to_device(p.data, dev)
    for name, b in module.named_buffers(recurse=False):
        module._buffers[name] = stager.to_device(b, dev)


def shard_layers(model: nn.Module, devices: list[torch.device]):
    """Split the model layer-wise over ``devices`` and return pre-hook handles."""
    from .layerwise import find_layers, to_device

    path, layers = find_layers(model)
    head = model.get_output_embeddings()
    emb = model.get_input_embeddings()
    if head is not None and head.weight is emb.weight:
        head.weight = nn.Parameter(emb.weight.detach().clone())
    first, last = devices[0], devices[-1]
    in_layers = {id(m) for m in layers.modules()}
    for m in model.modules():
        if id(m) not in in_layers:
            _move_own(m, first)
    parent = model.get_submodule(path.rsplit(".", 1)[0]) if "." in path else model
    final_input = getattr(parent, "final_input", None)
    message_input = getattr(parent, "message_input", None)
    for tail in (head, getattr(parent, "norm", None), final_input):
        if tail is not None:
            module_to_device(tail, last)

    def mover(dev):
        return lambda _m, args, kwargs: (to_device(args, dev), to_device(kwargs, dev))

    n = len(devices)
    handles = []
    for k, dev in enumerate(devices):
        for layer in layers[len(layers) * k // n : len(layers) * (k + 1) // n]:
            module_to_device(layer, dev)
            handles.append(
                layer.register_forward_pre_hook(mover(dev), with_kwargs=True)
            )
    for mod, dev in ((message_input, first), (final_input, last)):
        if mod is not None:
            handles.append(mod.register_forward_pre_hook(mover(dev), with_kwargs=True))
    return handles


def load_probe_model(src, dtype: torch.dtype, ex: Executor, log=print):
    """Load model and place/shard across ``ex.devices``."""
    from transformers import AutoModelForCausalLM

    from .inkling_source import register_auto_class
    from .moe import unfuse_experts

    register_auto_class(src)
    model = AutoModelForCausalLM.from_pretrained(
        src, dtype=dtype, trust_remote_code=False
    ).eval()
    unfuse_experts(model)
    dev = ex.primary
    if dev.type == "cpu":
        return model, dev, False
    need = sum(p.numel() * p.element_size() for p in model.parameters())
    if dev.type == "mps":
        cap = torch.mps.recommended_max_memory()
    elif dev.type == "cuda":
        cap = torch.cuda.get_device_properties(dev).total_memory
    else:
        cap = host_mem_bytes()
    plan = "shard" if os.environ.get("HI2_PROBE_SHARD") == "1" else None
    plan = plan or plan_placement(need, cap, len(ex.devices), host_mem_bytes())
    if plan == "single" or len(ex.devices) == 1:
        return module_to_device(model, dev), dev, False
    devices = [torch.device("cpu")] + ex.devices if plan == "host_shard" else ex.devices
    shard_layers(model, devices)
    held: dict[str, int] = {}
    for p in model.parameters():
        held[str(p.device)] = held.get(str(p.device), 0) + p.numel() * p.element_size()
    log(
        "model split layer-wise, "
        + ", ".join(f"{d} {b / 2**30:.1f} GiB" for d, b in sorted(held.items()))
    )
    return model, dev, True
