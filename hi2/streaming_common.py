# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the hi2 project
"""Shared calibration, model-streaming, and Engram INT8 helpers for HI2 v5.0 and v6.1."""

from __future__ import annotations

import gc
import os
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import regex as re
import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file

from .calib import _iter_documents
from .checkpoint import _read_json
from .executor import Executor, activate
from .format_v6 import FORMAT_VERSION_V61
from .hessian import HessianStats
from .layerwise import _Stop
from .model_loader import materialize_module_from_safetensors
from .runtime import atomic_json

_LAYER_KEY_RE = re.compile(r"^(?:.*\.)?layers\.(\d+)\.(.*)$")
_DTYPE_BYTES = {
    "F64": 8,
    "I64": 8,
    "F32": 4,
    "I32": 4,
    "F16": 2,
    "BF16": 2,
    "I16": 2,
    "U16": 2,
    "I8": 1,
    "U8": 1,
    "BOOL": 1,
}
_DTYPE_FROM_STR = {
    "F64": torch.float64,
    "F32": torch.float32,
    "F16": torch.float16,
    "BF16": torch.bfloat16,
    "I32": torch.int32,
    "I64": torch.int64,
    "I8": torch.int8,
    "U8": torch.uint8,
    "BOOL": torch.bool,
}


@dataclass(frozen=True)
class _SourceEntry:
    ckpt_key: str
    shard: str
    shape: tuple[int, ...]
    layer_idx: int | None
    kind: str  # "dense" or "fused"


def default_bits_v5(target_bpw: float) -> tuple[int, ...]:
    """HI2 v5.0 default bit candidates: ``(3, 4)`` at ``>= 3.2 bpw``, else ``(2, 3, 4)``."""
    return (3, 4) if float(target_bpw) >= 3.2 else (2, 3, 4)


def _layer_index(key: str) -> int | None:
    m = _LAYER_KEY_RE.match(key)
    return int(m.group(1)) if m else None


def _pack_upper_tri(s: torch.Tensor) -> dict[str, Any]:
    k = int(s.shape[0])
    mask = torch.ones(k, k, dtype=torch.bool, device=s.device).triu_()
    return {"k": k, "tri": s[mask].detach().cpu().float()}


def _unpack_upper_tri(obj: dict[str, Any]) -> torch.Tensor:
    k = int(obj["k"])
    mask = torch.ones(k, k, dtype=torch.bool).triu_()
    s = torch.zeros(k, k, dtype=torch.float32)
    s.masked_scatter_(mask, obj["tri"].float())
    return torch.where(mask, s, s.T)


def _load_token_windows(
    path: Path, tokenizer, n_seq: int, seq_len: int
) -> torch.Tensor:
    need = n_seq * seq_len
    if path.suffix in (".jsonl", ".json"):
        chunks: list[torch.Tensor] = []
        total = 0
        for doc in _iter_documents(path):
            # Tokenize very long docs in slices so tokenizer memory stays bounded.
            for start in range(0, len(doc), 200_000):
                piece = doc[start : start + 200_000]
                t = tokenizer(
                    piece, return_tensors="pt", add_special_tokens=False
                ).input_ids[0]
                if t.numel() == 0:
                    continue
                chunks.append(t)
                total += int(t.numel())
                if total >= need:
                    break
            if total >= need:
                break
        if total < need:
            raise ValueError(f"{path}: {total} tokens < {need}")
        ids = torch.cat(chunks)[:need]
        return ids.reshape(n_seq, seq_len)

    text = path.read_text()
    ids = tokenizer(text, return_tensors="pt", add_special_tokens=False).input_ids[0]
    if ids.numel() < need:
        raise ValueError(f"{path}: {ids.numel()} tokens < {need}")
    return ids[:need].reshape(n_seq, seq_len)


def _smoothing_from_diag(diag: torch.Tensor, alpha: float) -> torch.Tensor | None:
    if alpha <= 0:
        return None
    d = diag.float().clamp_min(1e-12)
    s = (d / d.log().mean().exp()).pow(alpha / 2.0).clamp(0.05, 20.0)
    return s.to(torch.float16).cpu()


@torch.no_grad()
def _collect_hessians(
    model,
    elig: list[tuple[str, torch.nn.Linear]],
    calib_ids: torch.Tensor,
) -> tuple[dict[str, HessianStats], dict[str, str]]:
    ptr_to_gid: dict[tuple[str, int, tuple[int, ...]], str] = {}
    name_to_gid: dict[str, str] = {}
    leader_of: dict[str, str] = {}
    unique_hess: dict[str, HessianStats] = {}
    kept_refs: list[torch.Tensor] = []
    recording = True

    def make_hook(name: str, k: int):
        parent = name.rsplit(".", 1)[0]

        def hook(_mod, inp):
            x = inp[0]
            if recording:
                kept_refs.append(x)
                key = (parent, x.data_ptr(), tuple(x.shape))
                gid = ptr_to_gid.get(key)
                if gid is None:
                    gid = f"g{len(unique_hess)}_{name}"
                    ptr_to_gid[key] = gid
                    leader_of[gid] = name
                    unique_hess[gid] = HessianStats(k)
                name_to_gid[name] = gid
            else:
                gid = name_to_gid[name]
            if name == leader_of[gid]:
                unique_hess[gid].update(x)

        return hook

    handles = [
        mod.register_forward_pre_hook(make_hook(n, mod.in_features)) for n, mod in elig
    ]
    for b in range(calib_ids.shape[0]):
        model(calib_ids[b : b + 1])
        if recording:
            kept_refs.clear()
            recording = False
    for h in handles:
        h.remove()
    return {n: unique_hess[name_to_gid[n]] for n, _ in elig}, name_to_gid


def _copy_auxiliary_files(src: Path, dst: Path) -> None:
    skip = {"config.json", "model.safetensors.index.json"}
    for item in src.iterdir():
        if (
            item.name in skip
            or item.name.endswith(".safetensors")
            or item.name.startswith(".")
        ):
            continue
        target = dst / item.name
        if item.is_dir():
            if target.exists():
                shutil.rmtree(target)
            shutil.copytree(item, target, symlinks=False)
        else:
            shutil.copy2(item, target, follow_symlinks=True)


def _materialize_pre_layers(
    model: torch.nn.Module,
    layers_prefix: str,
    src: Path,
    wmap: dict[str, str],
    model_type: str | None,
    target_dtype: torch.dtype | None,
) -> None:
    """Load embeddings, rotary buffers, and any pre-layer modules in native dtype."""
    text_prefix = layers_prefix.rsplit(".", 1)[0]
    text_mod = model.get_submodule(text_prefix) if text_prefix else model
    for name, child in text_mod.named_children():
        if name == "layers":
            continue
        if name in ("norm", "hc_head"):
            continue
        sub_prefix = f"{text_prefix}.{name}" if text_prefix else name
        materialize_module_from_safetensors(
            child,
            sub_prefix,
            src,
            wmap,
            model_type=model_type,
            target_dtype=target_dtype,
        )


class _Layer0Catcher(torch.nn.Module):
    """Capture layer-0 inputs and per-sequence kwargs cleanly, then stop."""

    def __init__(self, layer: torch.nn.Module):
        super().__init__()
        self.layer = layer
        self.hidden: list[torch.Tensor] = []
        self.seq_kwargs: list[dict[str, Any]] = []

    def __getattr__(self, name: str):
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self.layer, name)

    def forward(self, hidden_states, *args, **kwargs):
        self.hidden.append(hidden_states.detach().cpu())
        clean: dict[str, Any] = {}
        for k, v in kwargs.items():
            if k in ("past_key_values", "cache"):
                continue
            if torch.is_tensor(v):
                clean[k] = v.detach().cpu()
            elif isinstance(v, (tuple, list)):
                clean[k] = type(v)(
                    x.detach().cpu() if torch.is_tensor(x) else x for x in v
                )
            else:
                clean[k] = v
        clean["use_cache"] = False
        self.seq_kwargs.append(clean)
        raise _Stop


def _capture_layer0(
    model: torch.nn.Module,
    layers: torch.nn.ModuleList,
    layers_prefix: str,
    ids: torch.Tensor,
    cfg: dict[str, Any],
) -> tuple[
    list[torch.Tensor],
    list[dict[str, Any]],
    dict[str, Any],
    list[dict[str, tuple[torch.Tensor, torch.Tensor]]],
]:
    """Capture hidden states and build per-attention-type masks & RoPE mappings."""
    catcher = _Layer0Catcher(layers[0])
    layers[0] = catcher
    try:
        for i in range(ids.shape[0]):
            with suppress(_Stop):
                model(ids[i : i + 1], use_cache=False)
    finally:
        layers[0] = catcher.layer

    if not catcher.hidden:
        raise RuntimeError("failed to capture layer-0 inputs during streaming pass")

    text_prefix = layers_prefix.rsplit(".", 1)[0]
    text_mod = model.get_submodule(text_prefix) if text_prefix else model

    mask_by_type: dict[str, Any] = {}
    pos_emb_per_seq_by_type: list[dict[str, tuple[torch.Tensor, torch.Tensor]]] = [
        {} for _ in range(len(catcher.hidden))
    ]
    rotary = getattr(text_mod, "rotary_emb", None)
    layer0_type = getattr(layers[0], "attention_type", None)
    all_layer_types = {
        getattr(layers[i], "attention_type", None)
        for i in range(len(layers))
        if getattr(layers[i], "attention_type", None) is not None
    }

    if layer0_type is not None and "attention_mask" in catcher.seq_kwargs[0]:
        mask_by_type[layer0_type] = catcher.seq_kwargs[0]["attention_mask"]
    if (
        len(all_layer_types) > 1
        and "position_ids" in catcher.seq_kwargs[0]
        and len(mask_by_type) < len(all_layer_types)
    ):
        try:
            from transformers.masking_utils import (
                create_causal_mask,
                create_sliding_window_causal_mask,
            )

            pos0 = catcher.seq_kwargs[0]["position_ids"]
            text_pos0 = pos0[0] if pos0.ndim == 3 else pos0
            tcfg = getattr(text_mod, "config", None)
            if tcfg is not None:
                mk = {
                    "config": tcfg,
                    "inputs_embeds": catcher.hidden[0],
                    "attention_mask": None,
                    "cache": None,
                    "position_ids": text_pos0,
                    "allow_is_causal_skip": False,
                }
                for lt in all_layer_types:
                    if lt not in mask_by_type:
                        if "sliding" in lt:
                            mask_by_type[lt] = create_sliding_window_causal_mask(**mk)
                        else:
                            mask_by_type[lt] = create_causal_mask(**mk)
        except Exception:
            pass

    if rotary is not None and hasattr(rotary, "layer_types"):
        for bi, h0 in enumerate(catcher.hidden):
            pids = catcher.seq_kwargs[bi].get("position_ids")
            if pids is None:
                continue
            for lt in rotary.layer_types:
                c, s = rotary(h0, position_ids=pids, layer_type=lt)
                pos_emb_per_seq_by_type[bi][lt] = (c.detach().cpu(), s.detach().cpu())

    return catcher.hidden, catcher.seq_kwargs, mask_by_type, pos_emb_per_seq_by_type


def _move_obj(obj: Any, dev: torch.device) -> Any:
    if torch.is_tensor(obj):
        return obj.to(dev)
    if isinstance(obj, tuple):
        return tuple(_move_obj(x, dev) for x in obj)
    if isinstance(obj, list):
        return [_move_obj(x, dev) for x in obj]
    if isinstance(obj, dict):
        return {k: _move_obj(v, dev) for k, v in obj.items()}
    return obj


def _layer_activation_dtype(
    layer: torch.nn.Module, fallback: torch.dtype
) -> torch.dtype:
    """Return compute dtype of the layer's projections (ignoring fp32 sinks/HC/routers)."""
    lin = next(
        (
            m.weight
            for m in layer.modules()
            if isinstance(m, torch.nn.Linear) and m.weight.device.type != "meta"
        ),
        None,
    )
    if lin is not None:
        return lin.dtype
    norm = getattr(getattr(layer, "input_layernorm", None), "weight", None)
    if norm is not None and norm.device.type != "meta":
        return norm.dtype
    return fallback


def _set_config_fp16(cfg: dict[str, Any]) -> None:
    """Update top-level and nested sub-config dtype fields to float16."""
    for key in ("torch_dtype", "dtype"):
        if key in cfg or key == "torch_dtype":
            cfg[key] = "float16"
    for sub_key in ("text_config", "vision_config"):
        sub = cfg.get(sub_key)
        if isinstance(sub, dict):
            for key in ("torch_dtype", "dtype"):
                if key in sub:
                    sub[key] = "float16"


def _is_engram_table(name: str) -> bool:
    """True for giant Engram embedding tables kept in stock BF16 on CPU/mmap."""
    return (
        "lookup_table" in name
        or "multi_head_embedding" in name
        or name.endswith(".engram_table")
        or ".engram_embeddings." in name
    )


def _is_engram_weight_tensor(name: str, shape: tuple[int, ...], dt_str: str) -> bool:
    """True for 2-D float Engram embedding tables (excludes 1-D int32 token maps)."""
    return (
        _is_engram_table(name) and len(shape) == 2 and dt_str in ("BF16", "F16", "F32")
    )


def _engram_scale_key(weight_key: str) -> str:
    return f"{weight_key.removesuffix('.weight')}.weight_scale_inv"


def quantize_engram_table_int8_tensors(
    src_path: Path,
    key: str,
    *,
    chunk_rows: int = 1_048_576,
    device: str | torch.device = "cpu",
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Stream-quantize a 2-D Engram table to per-row symmetric INT8 + FP16 scales."""
    dev = torch.device(device)
    activate(dev)
    with safe_open(src_path, framework="pt", device="cpu") as f:
        sl = f.get_slice(key)
        shape = tuple(int(d) for d in sl.get_shape())
        if len(shape) != 2:
            raise ValueError(f"{key}: expected 2-D tensor, got shape {shape}")
        n, d = shape
        q_full = torch.empty((n, d), dtype=torch.int8, device="cpu")
        sc_full = torch.empty((n,), dtype=torch.float16, device="cpu")

        err_sq = 0.0
        ref_sq = 0.0
        min_cos = 1.0
        max_row_nmse = 0.0

        with torch.no_grad():
            for s0 in range(0, n, chunk_rows):
                s1 = min(n, s0 + chunk_rows)
                row = sl[s0:s1].to(dev, dtype=torch.float32)
                amax = row.abs().amax(dim=-1)
                sc16 = (amax / 127.0).clamp_min(1e-12).to(torch.float16)
                scf = sc16.float().unsqueeze(-1)
                q = (row / scf).round().clamp(-127, 127).to(torch.int8)
                deq = q.float() * scf

                diff_sq = (row - deq).pow(2).sum(dim=-1)
                row_sq = row.pow(2).sum(dim=-1)
                err_sq += float(diff_sq.sum().item())
                ref_sq += float(row_sq.sum().item())

                zero_row = row_sq == 0
                r_nmse = torch.where(
                    zero_row,
                    torch.zeros_like(diff_sq),
                    diff_sq / row_sq.clamp_min(1e-30),
                )
                if r_nmse.numel():
                    max_row_nmse = max(max_row_nmse, float(r_nmse.max().item()))
                cos_c = torch.where(
                    zero_row,
                    torch.ones_like(diff_sq),
                    F.cosine_similarity(row, deq, dim=-1),
                )
                if cos_c.numel():
                    min_cos = min(min_cos, float(cos_c.min().item()))

                q_full[s0:s1].copy_(q.cpu())
                sc_full[s0:s1].copy_(sc16.cpu())
                del row, amax, sc16, scf, q, deq, diff_sq, row_sq, r_nmse, cos_c

    if dev.type == "cuda":
        with torch.cuda.device(dev):
            torch.cuda.empty_cache()

    nmse = err_sq / max(ref_sq, 1e-30)
    scale_key = _engram_scale_key(key)
    metrics = {
        "key": key,
        "scale_key": scale_key,
        "shape": list(shape),
        "nmse": nmse,
        "max_row_nmse": max_row_nmse,
        "min_cosine": min_cos,
        "int8_bytes": int(q_full.numel() * q_full.element_size()),
        "scale_bytes": int(sc_full.numel() * sc_full.element_size()),
    }
    return {key: q_full, scale_key: sc_full}, metrics


def quantize_checkpoint_engrams_int8(
    ckpt_dir: Path,
    *,
    devices: list[str] | tuple[str, ...] = ("cpu",),
    chunk_rows: int = 1_048_576,
    log=print,
) -> dict[str, Any]:
    """Quantize BF16/FP16 2-D Engram tables inside an exported checkpoint to per-row INT8."""
    t0 = time.time()
    ckpt_dir = Path(ckpt_dir)
    idx_path = ckpt_dir / "model.safetensors.index.json"
    single_path = ckpt_dir / "model.safetensors"
    if idx_path.is_file():
        idx_doc = _read_json(idx_path)
        wmap: dict[str, str] = dict(idx_doc["weight_map"])
    elif single_path.is_file():
        with safe_open(single_path, framework="pt", device="cpu") as f:
            wmap = dict.fromkeys(f.keys(), "model.safetensors")  # noqa: SIM118
        idx_doc = {"metadata": {}, "weight_map": wmap}
    else:
        raise FileNotFoundError(f"{ckpt_dir}: missing model safetensors")

    cfg_path = ckpt_dir / "config.json"
    fmt_ver = FORMAT_VERSION_V61
    if cfg_path.is_file():
        cfg_doc = _read_json(cfg_path)
        qcfg_doc = cfg_doc.get("quantization_config")
        if isinstance(qcfg_doc, dict) and qcfg_doc.get("format_version"):
            fmt_ver = str(qcfg_doc["format_version"])

    by_shard: dict[str, list[str]] = {}
    for k, sh in wmap.items():
        by_shard.setdefault(sh, []).append(k)

    target_shards: list[tuple[str, list[str]]] = []
    for sh, sh_keys in sorted(by_shard.items()):
        engram_keys: list[str] = []
        with safe_open(ckpt_dir / sh, framework="pt", device="cpu") as f:
            for k in sh_keys:
                sl = f.get_slice(k)
                shape = tuple(int(d) for d in sl.get_shape())
                dt_str = str(sl.get_dtype())
                if _is_engram_weight_tensor(k, shape, dt_str):
                    engram_keys.append(k)
        if engram_keys:
            target_shards.append((sh, engram_keys))

    dev_spec = ",".join(devices) if devices else "cpu"
    ex = Executor(dev_spec)
    devs = list(ex.devices) or [torch.device("cpu")]

    def _process_one(
        item: tuple[int, str, list[str]],
    ) -> tuple[str, dict[str, int], list[dict[str, Any]]]:
        ti, sh, ekeys = item
        dev = devs[ti % len(devs)]
        activate(dev)
        sh_path = ckpt_dir / sh
        resolved_sh = sh_path.resolve()
        ekey_set = set(ekeys)
        out_tensors: dict[str, torch.Tensor] = {}
        metrics_list: list[dict[str, Any]] = []
        with safe_open(resolved_sh, framework="pt", device="cpu") as f:
            all_keys = list(f.keys())  # noqa: SIM118
            for k in all_keys:
                if k not in ekey_set:
                    out_tensors[k] = f.get_tensor(k)
        for k in ekeys:
            qt_pair, m = quantize_engram_table_int8_tensors(
                resolved_sh, k, chunk_rows=chunk_rows, device=dev
            )
            out_tensors.update(qt_pair)
            metrics_list.append(m)
            log(
                f"[engram int8] {sh} {k} shape={tuple(m['shape'])} "
                f"nmse={m['nmse']:.2e} min_cos={m['min_cosine']:.6f} (dev={dev})"
            )
        tmp_path = sh_path.with_suffix(".engram_int8.tmp")
        with suppress(FileNotFoundError):
            tmp_path.unlink()
        save_file(
            out_tensors,
            str(tmp_path),
            metadata={"format": "pt", "hi2_version": fmt_ver},
        )
        os.replace(tmp_path, sh_path)
        sizes = {k: int(v.numel() * v.element_size()) for k, v in out_tensors.items()}
        out_tensors.clear()
        gc.collect()
        return sh, sizes, metrics_list

    all_metrics: list[dict[str, Any]] = []
    shard_sizes: dict[str, dict[str, int]] = {}
    if target_shards:
        max_workers = min(len(devs), len(target_shards))
        work_items = [(i, sh, eks) for i, (sh, eks) in enumerate(target_shards)]
        if max_workers > 1:
            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                results = list(pool.map(_process_one, work_items))
        else:
            results = [_process_one(it) for it in work_items]
        for sh, sizes, mlist in results:
            shard_sizes[sh] = sizes
            all_metrics.extend(mlist)
            for k in sizes:
                wmap[k] = sh

    total_size = 0
    dst_bytes = 0
    for sh, sh_keys in sorted(by_shard.items()):
        sh_path = ckpt_dir / sh
        dst_bytes += int(sh_path.stat().st_size)
        if sh in shard_sizes:
            total_size += sum(shard_sizes[sh].values())
        else:
            with safe_open(sh_path, framework="pt", device="cpu") as f:
                for k in sh_keys:
                    sl = f.get_slice(k)
                    sz = 1
                    for dim in sl.get_shape():
                        sz *= int(dim)
                    sz *= _DTYPE_BYTES.get(str(sl.get_dtype()), 1)
                    total_size += sz

    if idx_path.is_file():
        atomic_json(
            idx_path,
            {"metadata": {"total_size": total_size}, "weight_map": wmap},
        )

    engram_info = {
        "scheme": "per_row_sym_int8",
        "scale_dtype": "float16",
        "tables": len(all_metrics),
        "total_bytes": sum(m["int8_bytes"] + m["scale_bytes"] for m in all_metrics),
        "max_nmse": max((m["nmse"] for m in all_metrics), default=0.0),
        "min_cosine": min((m["min_cosine"] for m in all_metrics), default=1.0),
        "per_table": all_metrics,
        "elapsed_sec": round(time.time() - t0, 2),
    }

    if cfg_path.is_file():
        cfg = _read_json(cfg_path)
        qcfg = cfg.get("quantization_config")
        if isinstance(qcfg, dict):
            qcfg["engram_quant"] = {
                "scheme": "per_row_sym_int8",
                "scale_dtype": "float16",
                "tables": len(all_metrics),
            }
            atomic_json(cfg_path, cfg)

    for report_name in ("hi2v6_report.json", "hi2v5_report.json"):
        rep_path = ckpt_dir / report_name
        if rep_path.is_file():
            rep = _read_json(rep_path)
            rep["engram_quant"] = engram_info
            rep["dst_safetensors_bytes"] = dst_bytes
            if isinstance(rep.get("quantization_config"), dict):
                rep["quantization_config"]["engram_quant"] = {
                    "scheme": "per_row_sym_int8",
                    "scale_dtype": "float16",
                    "tables": len(all_metrics),
                }
            atomic_json(rep_path, rep)
            break

    return engram_info
