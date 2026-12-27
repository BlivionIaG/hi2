#!/usr/bin/env python3
"""Standardized Spotlight adapter bundle writer, Model Card renderer & validator.

Each Spotlight adapter lives in its own collision-free subfolder under `adapters/`:

    adapters/<adapter-slug>/
        spotlight_head.safetensors   # Trained sidecar head weights (F32 safetensors)
        adapter_config.json          # Machine-readable schema, shapes, provenance & sha256
        eval_report.json             # Optional held-out SWE + NIAH + wire conformance report
        README.md                    # HuggingFace-ready Model Card with YAML frontmatter

This module uses only the Python standard library by default (optional NumPy / PyTorch
tensor inputs are accepted transparently when installed).
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
import struct
import sys
import urllib.error
import urllib.request
from typing import Any

SCHEMA_VERSION = "1.0"
SAFETENSORS_FORMAT_TAG = "hix2.spotlight_head.v1"
SUPPORTED_DTYPES: dict[str, int] = {"F32": 4, "F16": 2, "BF16": 2}
MAX_SAFETENSORS_HEADER_BYTES = 64 * 1024 * 1024
REQUIRED_FRONTMATTER_TAGS: tuple[str, ...] = (
    "hix2",
    "spotlight",
    "context-pruning",
    "sidecar-head",
)
REQUIRED_CONFIG_KEYS: tuple[str, ...] = (
    "schema_version",
    "adapter_slug",
    "model_family",
    "base_model",
    "n_global_layers",
    "n_q_heads",
    "mlp_hidden",
    "mlp_in_dim",
    "feature_mode",
    "train_source",
    "sha256",
    "created_utc",
)

# Compact fallback profiles for all 6 supported model families.
# Live `probe_arch_from_hix2_serve()` and `derive_arch_from_hf_config()` always take precedence.
_MISTRAL5_DEFAULT_PATTERN = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-"


def parse_mistral_layer_pattern(pattern: str) -> tuple[int, list[int]]:
    """Parses Mistral-5 hybrid `hybrid_layer_pattern` (`M`, `-`, `*`, `*E`, `ME`).

    Returns `(num_populated_blocks, dsa_source_layer_indices)` where `*` marks DSA global layers
    using source/physical layer positions (matching `zig/src/quantizer/port/mistral5_config.zig`).
    """
    if not pattern:
        raise ValueError("Mistral layer pattern must be non-empty")
    blocks = 0
    dsa_indices: list[int] = []
    i = 0
    while i < len(pattern):
        ch = pattern[i]
        if ch in ("M", "*"):
            if ch == "*":
                dsa_indices.append(i)
            blocks += 1
            if i + 1 < len(pattern) and pattern[i + 1] == "E":
                i += 2
            else:
                i += 1
        elif ch in ("E", "-"):
            if ch == "E":
                blocks += 1
            i += 1
        else:
            raise ValueError(f"Unsupported symbol {ch!r} in Mistral layer pattern at index {i}")
    return blocks, dsa_indices


_M5_BLOCKS, _M5_DSA_LAYERS = parse_mistral_layer_pattern(_MISTRAL5_DEFAULT_PATTERN)

MODEL_ARCH_PRESETS: dict[str, dict[str, Any]] = {
    "lfm3": {
        "n_global_layers": 6,
        "n_q_heads": 16,
        "global_layers": [2, 6, 10, 14, 18, 22],
        "attention_kind": "hybrid_full_sliding_conv",
        "serve_extra_flags": ["--spotlight"],
    },
    "qwen4": {
        "n_global_layers": 10,
        "n_q_heads": 16,
        "global_layers": [3, 7, 11, 15, 19, 23, 27, 31, 35, 39],
        "attention_kind": "hybrid_qsa",
        "serve_extra_flags": [],
    },
    "inkling2": {
        "n_global_layers": 8,
        "n_q_heads": 24,
        "global_layers": [5, 11, 17, 23, 29, 35, 41, 47],
        "physical_global_layers": [5, 11, 17, 11, 17, 11, 17, 23],
        "visit_call_indices": [0, 0, 0, 1, 1, 2, 2, 0],
        "attention_kind": "looped_full_visit",
        "serve_extra_flags": [],
    },
    "muse_glimmer": {
        "n_global_layers": 13,
        "n_q_heads": 32,
        "global_layers": [l for l in range(52) if (l + 1) % 4 == 0],
        "attention_kind": "hybrid_swa_global_nope",
        "serve_extra_flags": [],
    },
    "mistral5": {
        "n_global_layers": len(_M5_DSA_LAYERS),
        "n_q_heads": 16,
        "global_layers": _M5_DSA_LAYERS,
        "num_populated_blocks": _M5_BLOCKS,
        "attention_kind": "hybrid_gdp_dsa",
        "serve_extra_flags": [],
    },
    "deepseek41": {
        "n_global_layers": 50,
        "n_q_heads": 64,
        "global_layers": list(range(50)),
        "attention_kind": "sparse_mla",
        "serve_extra_flags": [],
    },
}


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def infer_model_family(base_model: str) -> str:
    low = base_model.lower()
    if "qwen4" in low or "qwen-4" in low or "qwen3.8" in low or "qwen3_8" in low:
        return "qwen4"
    if "lfm3" in low or "lfm-3" in low:
        return "lfm3"
    if "mistral" in low:
        return "mistral5"
    if "deepseek" in low or "dsv4" in low:
        return "deepseek41"
    if "muse" in low or "glimmer" in low:
        return "muse_glimmer"
    if "inkling" in low:
        return "inkling2"
    stem = base_model.rsplit("/", 1)[-1].lower()
    cleaned = re.sub(r"[^a-z0-9]+", "_", stem).strip("_")
    return cleaned or "custom"


def _infer_family_from_hf_config(cfg: Mapping[str, Any], hint: str = "") -> str:
    mt = str(cfg.get("model_type", "")).lower()
    archs = " ".join(str(a).lower() for a in (cfg.get("architectures") or []))
    cfg_probe = f"{mt} {archs}".strip()
    if cfg_probe:
        inferred_cfg = infer_model_family(cfg_probe)
        if inferred_cfg in MODEL_ARCH_PRESETS:
            return inferred_cfg
    if cfg.get("kv_lora_rank") is not None:
        return "deepseek41"
    if hint:
        inferred_hint = infer_model_family(hint)
        if inferred_hint in MODEL_ARCH_PRESETS:
            return inferred_hint
    return infer_model_family(cfg_probe or hint)


def derive_arch_from_hf_config(
    config_or_path: Mapping[str, Any] | str | Path,
    *,
    model_hint: str = "",
) -> dict[str, Any]:
    """Dynamically derives Spotlight `(family, n_global_layers, n_q_heads, global_layers)` from HF `config.json`.

    Supports omni wrappers (`text_config`), `layer_types`, Mistral `layer_pattern` /
    `hybrid_pattern`, Inkling2 looped visits, `full_attn_layer_mask`,
    `full_attention_interval`, and DeepSeek-V4.1 sparse MLA configs.
    """
    if isinstance(config_or_path, (str, Path)):
        p = Path(config_or_path)
        if p.is_dir():
            p = p / "config.json"
        raw = json.loads(p.read_text(encoding="utf-8"))
        if not model_hint:
            model_hint = str(p.parent.name)
    else:
        raw = dict(config_or_path)

    cfg = dict(raw["text_config"]) if isinstance(raw.get("text_config"), Mapping) else dict(raw)
    family = _infer_family_from_hf_config(raw, hint=model_hint)
    if family not in MODEL_ARCH_PRESETS:
        family = _infer_family_from_hf_config(cfg, hint=model_hint)

    preset = MODEL_ARCH_PRESETS.get(family, {})
    global_layers: list[int] = []
    physical_global_layers: list[int] | None = None
    visit_call_indices: list[int] | None = None
    source = "hf_config"

    pattern = (
        cfg.get("hybrid_layer_pattern")
        or cfg.get("layer_pattern")
        or cfg.get("hybrid_pattern")
        or raw.get("hybrid_layer_pattern")
        or raw.get("layer_pattern")
    )
    if isinstance(pattern, str) and pattern.strip():
        _blocks, global_layers = parse_mistral_layer_pattern(pattern.strip())
        source = "hf_config:layer_pattern"
    elif isinstance(cfg.get("layer_types"), list) and cfg["layer_types"]:
        for idx, ltype in enumerate(cfg["layer_types"]):
            lt = str(ltype).lower()
            if lt in ("full_attention", "full", "global", "global_attention", "dsa", "mla"):
                global_layers.append(idx)
        source = "hf_config:layer_types"
    elif isinstance(cfg.get("full_attn_layer_mask"), int) and cfg["full_attn_layer_mask"] > 0:
        mask_lo = int(cfg["full_attn_layer_mask"])
        mask_hi = int(cfg.get("full_attn_layer_mask_hi", 0) or 0)
        n_layers = int(cfg.get("num_hidden_layers") or 64)
        for li in range(min(n_layers, 128)):
            if li < 64 and (mask_lo & (1 << li)):
                global_layers.append(li)
            elif li >= 64 and (mask_hi & (1 << (li - 64))):
                global_layers.append(li)
        source = "hf_config:full_attn_layer_mask"
    elif cfg.get("loop_num_passes") and cfg.get("n_layers_per_attn_res_block"):
        n_phys = int(cfg.get("num_hidden_layers") or 24)
        l_start = max(0, min(n_phys, int(cfg.get("loop_start") or 0)))
        l_end = max(l_start, min(n_phys, int(cfg.get("loop_end") or n_phys)))
        passes = max(1, int(cfg.get("loop_num_passes") or 1))
        visit_order = list(range(l_start)) + list(range(l_start, l_end)) * passes + list(range(l_end, n_phys))
        stride = max(1, int(cfg.get("n_layers_per_attn_res_block") or 1))
        global_layers = [vi for vi in range(len(visit_order)) if (vi + 1) % stride == 0]
        seen_phys: dict[int, int] = {}
        phys_all: list[int] = []
        call_all: list[int] = []
        for phys_li in visit_order:
            c_idx = seen_phys.get(phys_li, 0)
            seen_phys[phys_li] = c_idx + 1
            phys_all.append(phys_li)
            call_all.append(c_idx)
        physical_global_layers = [phys_all[vi] for vi in global_layers]
        visit_call_indices = [call_all[vi] for vi in global_layers]
        source = "hf_config:looped_visits"
    elif cfg.get("full_attention_interval") and cfg.get("num_hidden_layers"):
        interval = max(1, int(cfg["full_attention_interval"]))
        n_layers = int(cfg["num_hidden_layers"])
        global_layers = [li for li in range(n_layers) if (li + 1) % interval == 0]
        source = "hf_config:full_attention_interval"
    elif cfg.get("num_hidden_layers"):
        n_layers = int(cfg["num_hidden_layers"])
        global_layers = list(range(n_layers))
        source = "hf_config:all_layers"
    elif preset.get("global_layers"):
        global_layers = list(preset["global_layers"])
        source = "preset_fallback"

    n_q_heads = int(
        cfg.get("dsa_n_heads")
        or cfg.get("num_attention_heads")
        or raw.get("num_attention_heads")
        or preset.get("n_q_heads")
        or 16
    )
    n_global = len(global_layers) if global_layers else int(preset.get("n_global_layers") or 0)
    out: dict[str, Any] = {
        "model_family": family,
        "n_global_layers": n_global,
        "n_q_heads": n_q_heads,
        "global_layers": global_layers,
        "head_dim": int(cfg.get("head_dim") or cfg.get("dsa_head_dim") or 0),
        "is_mla": cfg.get("kv_lora_rank") is not None or family == "deepseek41",
        "source": source,
    }
    if physical_global_layers is not None and visit_call_indices is not None:
        out["physical_global_layers"] = physical_global_layers
        out["visit_call_indices"] = visit_call_indices
    return out


def probe_arch_from_hix2_serve(url: str, *, timeout: float = 30.0) -> dict[str, Any]:
    """Probes running `hix2 serve` (`/v1/models` + `/v1/spotlight` `per_head`) for exact runtime shape."""
    origin = url.strip().rstrip("/")
    if origin.endswith("/v1/spotlight"):
        origin = origin[: -len("/v1/spotlight")]

    model_id = ""
    max_model_len: int | None = None
    try:
        with urllib.request.urlopen(urllib.request.Request(f"{origin}/v1/models", method="GET"), timeout=min(10.0, timeout)) as resp:
            models_data = json.loads(resp.read().decode("utf-8"))
        entries = models_data.get("data")
        if isinstance(entries, list) and entries and isinstance(entries[0], dict):
            model_id = str(entries[0].get("id") or "")
            for key in ("max_model_len", "context_window"):
                val = entries[0].get(key)
                if isinstance(val, int) and val > 0:
                    max_model_len = val
                    break
    except (OSError, ValueError, urllib.error.URLError):
        pass

    payload = json.dumps(
        {
            "query": "probe",
            "lines": ["alpha"],
            "per_head": True,
            "aggregation": "sum",
            "top_k": 0,
            "threshold": 0.0,
            "return_lines": False,
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        f"{origin}/v1/spotlight",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        probe = json.loads(resp.read().decode("utf-8"))

    head_scores = probe.get("head_scores")
    if not isinstance(head_scores, list) or not head_scores:
        raise ValueError("Server probe missing 'head_scores'; verify engine supports per_head=true")
    keys = sorted({(int(h["layer"]), int(h["head"])) for h in head_scores})
    layers = sorted({k[0] for k in keys})
    heads = sorted({k[1] for k in keys})
    if len(layers) * len(heads) != len(keys):
        raise ValueError(f"Non-rectangular per_head grid from server: {len(keys)} entries across {len(layers)}x{len(heads)}")
    if not model_id:
        model_id = str(probe.get("model") or "")
    family = infer_model_family(model_id) if model_id else "custom"
    return {
        "model_id": model_id,
        "model_family": family,
        "n_global_layers": len(layers),
        "n_q_heads": len(heads),
        "global_layers": layers,
        "bypass_layer": layers[0],
        "max_model_len": max_model_len,
        "source": "hix2-serve-probe",
    }


def slugify_adapter_name(base_model: str, version: str = "v1") -> str:
    """Builds a stable per-adapter folder slug from `base_model` and `version`.

    Examples:
        Qwen/Qwen4-35B-A3B, v1        -> qwen4-35b-a3b-spotlight-v1
        LiquidAI/LFM3-Omni-2B, v1     -> lfm3-omni-2b-spotlight-v1
        LiquidAI/LFM3-1.7B, v1        -> lfm3-1.7b-spotlight-v1
    """
    raw = base_model.strip().rsplit("/", 1)[-1].lower()
    raw = re.sub(r"\.hix2pack$", "", raw)
    raw = re.sub(r"[^a-z0-9.]+", "-", raw).strip("-.")
    if not raw:
        raw = "model"
    ver = re.sub(r"[^a-z0-9.]+", "-", version.strip().lower()).strip("-.") or "v1"
    if "spotlight" in raw:
        return raw if raw.endswith(ver) else f"{raw}-{ver}"
    return f"{raw}-spotlight-{ver}"


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Pure-Python safetensors writer / reader (zero mandatory third-party deps)
# ---------------------------------------------------------------------------


def _prod(shape: Sequence[int]) -> int:
    total = 1
    for d in shape:
        if not isinstance(d, int) or isinstance(d, bool) or d < 0:
            raise ValueError(f"Invalid tensor dimension {d!r} in shape {list(shape)}")
        total *= d
    return total


def _flatten_nested(obj: Any) -> tuple[list[int], list[float]]:
    """Infers shape and flattens nested Python lists/tuples to float list."""
    if isinstance(obj, (int, float)) and not isinstance(obj, bool):
        return [], [float(obj)]
    if not isinstance(obj, Sequence) or isinstance(obj, (str, bytes, bytearray)):
        raise TypeError(f"Unsupported tensor value type: {type(obj).__name__}")
    items = list(obj)
    if not items:
        return [0], []
    sub_shape: list[int] | None = None
    flat: list[float] = []
    for item in items:
        s, vals = _flatten_nested(item)
        if sub_shape is None:
            sub_shape = s
        elif s != sub_shape:
            raise ValueError(f"Ragged nested tensor: expected sub-shape {sub_shape}, got {s}")
        flat.extend(vals)
    assert sub_shape is not None
    return [len(items)] + sub_shape, flat


def _coerce_tensor_to_f32(value: Any) -> tuple[list[int], bytes]:
    """Converts Python sequences, numpy arrays, torch tensors, or `(shape, flat)` specs to F32 bytes."""
    if isinstance(value, tuple) and len(value) == 2 and isinstance(value[0], (list, tuple)):
        shape = [int(d) for d in value[0]]
        expected = _prod(shape)
        payload = value[1]
        if isinstance(payload, (bytes, bytearray)):
            raw = bytes(payload)
            if len(raw) != expected * 4:
                raise ValueError(f"Byte payload size {len(raw)} != {expected * 4} for shape {shape}")
            return shape, raw
        flat = [float(x) for x in payload]
        if len(flat) != expected:
            raise ValueError(f"Element count {len(flat)} != {expected} for shape {shape}")
        return shape, struct.pack(f"<{expected}f", *flat) if expected else b""

    # Optional PyTorch tensor support (duck-typed without importing torch).
    if hasattr(value, "detach") and hasattr(value, "cpu") and hasattr(value, "contiguous"):
        t = value.detach().to(device="cpu").contiguous()
        shape = [int(d) for d in t.shape]
        expected = _prod(shape)
        if hasattr(t, "float"):
            t = t.float()
        if hasattr(t, "numpy"):
            raw = t.numpy().tobytes()
            if len(raw) == expected * 4:
                return shape, raw
        flat = [float(x) for x in t.reshape(-1).tolist()]
        return shape, struct.pack(f"<{expected}f", *flat) if expected else b""

    # Optional NumPy array support (duck-typed without importing numpy).
    if hasattr(value, "shape") and hasattr(value, "astype") and hasattr(value, "tobytes"):
        arr = value.astype("<f4", copy=False)
        shape = [int(d) for d in arr.shape]
        raw = arr.tobytes(order="C")
        expected = _prod(shape)
        if len(raw) != expected * 4:
            raise ValueError(f"NumPy array byte length {len(raw)} != {expected * 4}")
        return shape, raw

    shape, flat = _flatten_nested(value)
    expected = _prod(shape)
    return shape, struct.pack(f"<{expected}f", *flat) if expected else b""


def write_safetensors(
    path: str | Path,
    tensors: Mapping[str, Any],
    metadata: Mapping[str, str] | None = None,
) -> Path:
    """Writes a canonical little-endian F32 `.safetensors` file using stdlib only."""
    if not tensors:
        raise ValueError("Cannot write safetensors file with no tensors")

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    header: dict[str, Any] = {}
    if metadata:
        header["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}

    offset = 0
    chunks: list[bytes] = []
    for name in sorted(tensors.keys()):
        if name == "__metadata__":
            raise ValueError("Tensor name '__metadata__' is reserved")
        shape, raw = _coerce_tensor_to_f32(tensors[name])
        n_el = _prod(shape)
        if n_el > 0:
            vals = struct.unpack(f"<{n_el}f", raw)
            for idx, v in enumerate(vals):
                if not math.isfinite(v):
                    raise ValueError(f"Non-finite value {v!r} in tensor '{name}' at flat index {idx}")
        nbytes = len(raw)
        header[name] = {
            "dtype": "F32",
            "shape": shape,
            "data_offsets": [offset, offset + nbytes],
        }
        chunks.append(raw)
        offset += nbytes

    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (-len(hdr_bytes)) & 7
    if pad:
        hdr_bytes += b" " * pad

    with out_path.open("wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for chunk in chunks:
            f.write(chunk)
    return out_path


def _decode_tensor_bytes(dtype: str, raw: bytes, n_el: int) -> list[float]:
    if n_el == 0:
        return []
    if dtype == "F32":
        return list(struct.unpack(f"<{n_el}f", raw))
    if dtype == "F16":
        return list(struct.unpack(f"<{n_el}e", raw))
    if dtype == "BF16":
        u16s = struct.unpack(f"<{n_el}H", raw)
        return [struct.unpack("<f", struct.pack("<I", u << 16))[0] for u in u16s]
    raise ValueError(f"Unsupported safetensors dtype: {dtype!r}")


def read_safetensors(path: str | Path) -> tuple[dict[str, dict[str, Any]], dict[str, str]]:
    """Reads and strictly validates a `.safetensors` file using stdlib only.

    Returns `(tensors, metadata)` where each entry in `tensors` is:
        {"dtype": str, "shape": list[int], "values": list[float], "data_offsets": [int, int]}
    """
    p = Path(path)
    data = p.read_bytes()
    if len(data) < 8:
        raise ValueError(f"Safetensors file too small ({len(data)} bytes): {p}")
    hdr_len = struct.unpack_from("<Q", data, 0)[0]
    if hdr_len < 2 or hdr_len > MAX_SAFETENSORS_HEADER_BYTES:
        raise ValueError(f"Invalid safetensors header length {hdr_len}: {p}")
    data_start = 8 + hdr_len
    if data_start > len(data):
        raise ValueError(f"Truncated safetensors header ({data_start} > {len(data)}): {p}")

    hdr_raw = data[8:data_start]
    try:
        header = json.loads(hdr_raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Corrupt safetensors JSON header in {p}: {exc}") from exc
    if not isinstance(header, dict):
        raise ValueError(f"Safetensors header must be a JSON object in {p}")

    metadata: dict[str, str] = {}
    if "__metadata__" in header:
        raw_meta = header["__metadata__"]
        if not isinstance(raw_meta, dict):
            raise ValueError("Safetensors __metadata__ must be an object")
        metadata = {str(k): str(v) for k, v in raw_meta.items()}

    data_len = len(data) - data_start
    spans: list[tuple[int, int, str]] = []
    tensors: dict[str, dict[str, Any]] = {}
    for name, info in header.items():
        if name == "__metadata__":
            continue
        if not isinstance(info, dict):
            raise ValueError(f"Tensor entry '{name}' must be an object")
        dtype = info.get("dtype")
        shape = info.get("shape")
        offsets = info.get("data_offsets")
        if dtype not in SUPPORTED_DTYPES:
            raise ValueError(f"Unsupported dtype {dtype!r} for tensor '{name}'")
        if not isinstance(shape, list) or not all(isinstance(d, int) and not isinstance(d, bool) and d >= 0 for d in shape):
            raise ValueError(f"Invalid shape {shape!r} for tensor '{name}'")
        if (
            not isinstance(offsets, list)
            or len(offsets) != 2
            or not all(isinstance(x, int) and not isinstance(x, bool) for x in offsets)
        ):
            raise ValueError(f"Invalid data_offsets {offsets!r} for tensor '{name}'")
        start, end = offsets
        if start < 0 or end < start or end > data_len:
            raise ValueError(f"Out-of-bounds data_offsets [{start}, {end}] (data_len={data_len}) for tensor '{name}'")
        n_el = _prod(shape)
        expected_bytes = n_el * SUPPORTED_DTYPES[dtype]
        if (end - start) != expected_bytes:
            raise ValueError(
                f"Byte length mismatch for tensor '{name}': offsets span {end - start}, expected {expected_bytes}"
            )
        spans.append((start, end, name))
        raw = data[data_start + start : data_start + end]
        vals = _decode_tensor_bytes(dtype, raw, n_el)
        tensors[name] = {
            "dtype": dtype,
            "shape": list(shape),
            "values": vals,
            "data_offsets": [start, end],
        }

    spans.sort(key=lambda s: (s[0], s[1]))
    prev_end = 0
    for start, end, name in spans:
        if start < prev_end:
            raise ValueError(f"Overlapping data_offsets at tensor '{name}' ({start} < {prev_end})")
        prev_end = end

    if not tensors:
        raise ValueError(f"Safetensors file contains no tensors: {p}")
    return tensors, metadata


# ---------------------------------------------------------------------------
# YAML frontmatter parser (pure Python, covers HF Model Card subset)
# ---------------------------------------------------------------------------


def _parse_scalar_yaml(val: str) -> Any:
    v = val.strip()
    if len(v) >= 2 and v[0] == v[-1] and v[0] in ("'", '"'):
        return v[1:-1]
    if v.startswith("[") and v.endswith("]"):
        inner = v[1:-1].strip()
        if not inner:
            return []
        return [_parse_scalar_yaml(part) for part in inner.split(",")]
    if v.lower() == "true":
        return True
    if v.lower() == "false":
        return False
    if v.lower() in ("null", "~", ""):
        return None
    if re.fullmatch(r"-?\d+", v):
        return int(v)
    return v


def parse_yaml_frontmatter(markdown_text: str) -> dict[str, Any]:
    lines = markdown_text.splitlines()
    if not lines or lines[0].strip() != "---":
        raise ValueError("README.md is missing opening YAML frontmatter delimiter '---'")
    end_idx = None
    for idx in range(1, len(lines)):
        if lines[idx].strip() == "---":
            end_idx = idx
            break
    if end_idx is None:
        raise ValueError("README.md is missing closing YAML frontmatter delimiter '---'")

    fm: dict[str, Any] = {}
    current_list_key: str | None = None
    for raw_line in lines[1:end_idx]:
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("- ") and current_list_key is not None:
            fm.setdefault(current_list_key, []).append(_parse_scalar_yaml(stripped[2:]))
            continue
        if ":" not in raw_line:
            raise ValueError(f"Invalid YAML frontmatter line: {raw_line!r}")
        key, rest = raw_line.split(":", 1)
        key = key.strip()
        rest = rest.strip()
        if not key:
            raise ValueError(f"Empty key in YAML frontmatter line: {raw_line!r}")
        if rest == "":
            fm[key] = []
            current_list_key = key
        else:
            fm[key] = _parse_scalar_yaml(rest)
            current_list_key = None
    return fm


def _format_metric(val: Any, *, percent: bool = False) -> str:
    if val is None or not isinstance(val, (int, float)) or isinstance(val, bool) or not math.isfinite(val):
        return "—"
    if percent:
        return f"{val * 100.0:.2f}%"
    return f"{val:.4f}"


def _format_delta(base_val: Any, adapter_val: Any, *, percent: bool = False) -> str:
    if (
        not isinstance(base_val, (int, float))
        or isinstance(base_val, bool)
        or not isinstance(adapter_val, (int, float))
        or isinstance(adapter_val, bool)
        or not (math.isfinite(base_val) and math.isfinite(adapter_val))
    ):
        return "—"
    diff = adapter_val - base_val
    if percent:
        return f"{diff * 100.0:+.2f} pp"
    return f"{diff:+.4f}"


def _extract_metrics_pair(eval_report: Mapping[str, Any] | None) -> tuple[dict[str, Any], dict[str, Any]]:
    """Extracts `(base_metrics, adapter_metrics)` from either train or eval report schemas."""
    if not eval_report:
        return {}, {}
    if isinstance(eval_report.get("comparison"), Mapping):
        comp = eval_report["comparison"]
        base_m = comp.get("base") if isinstance(comp.get("base"), Mapping) else {}
        adap_m = comp.get("adapter") if isinstance(comp.get("adapter"), Mapping) else {}
        return dict(base_m), dict(adap_m)
    if "swe_localization" in eval_report and isinstance(eval_report["swe_localization"], Mapping):
        swe = eval_report["swe_localization"]
        if "base" in swe or "adapter" in swe:
            base_m = swe.get("base") if isinstance(swe.get("base"), Mapping) else {}
            adap_m = swe.get("adapter") if isinstance(swe.get("adapter"), Mapping) else {}
            return dict(base_m), dict(adap_m)
        return {}, dict(swe)
    base_m = eval_report.get("eval_before") if isinstance(eval_report.get("eval_before"), Mapping) else {}
    adap_m = eval_report.get("eval_after") if isinstance(eval_report.get("eval_after"), Mapping) else {}
    if not adap_m and isinstance(eval_report.get("adapter"), Mapping):
        adap_swe = eval_report["adapter"].get("swe_localization")
        if isinstance(adap_swe, Mapping):
            adap_m = adap_swe
    if not base_m and isinstance(eval_report.get("base"), Mapping):
        base_swe = eval_report["base"].get("swe_localization")
        if isinstance(base_swe, Mapping):
            base_m = base_swe
    return dict(base_m), dict(adap_m)


def _extract_niah_summary(eval_report: Mapping[str, Any] | None) -> list[dict[str, Any]]:
    if not eval_report:
        return []
    niah_root = eval_report.get("niah")
    if isinstance(niah_root, Mapping):
        if isinstance(niah_root.get("by_length"), list):
            return [dict(x) for x in niah_root["by_length"] if isinstance(x, Mapping)]
        if isinstance(niah_root.get("adapter"), Mapping) and isinstance(niah_root["adapter"].get("by_length"), list):
            return [dict(x) for x in niah_root["adapter"]["by_length"] if isinstance(x, Mapping)]
    if isinstance(eval_report.get("adapter"), Mapping):
        adap_niah = eval_report["adapter"].get("niah")
        if isinstance(adap_niah, Mapping) and isinstance(adap_niah.get("by_length"), list):
            return [dict(x) for x in adap_niah["by_length"] if isinstance(x, Mapping)]
    return []


def render_model_card(
    config: Mapping[str, Any],
    eval_report: Mapping[str, Any] | None = None,
    *,
    license_id: str | None = None,
    safetensors_bytes: int | None = None,
) -> str:
    """Renders a HuggingFace-ready Model Card (`README.md`) with YAML frontmatter."""
    slug = str(config["adapter_slug"])
    base_model = str(config["base_model"])
    family = str(config["model_family"])
    n_global = int(config["n_global_layers"])
    n_heads = int(config["n_q_heads"])
    total_heads = n_global * n_heads
    mlp_hidden = int(config["mlp_hidden"])
    mlp_in_dim = int(config["mlp_in_dim"])
    feature_mode = str(config["feature_mode"])
    train_source = str(config["train_source"])
    sha256 = str(config["sha256"])
    created_utc = str(config["created_utc"])
    lic = str(license_id or config.get("license") or "apache-2.0")
    st_bytes = safetensors_bytes if safetensors_bytes is not None else config.get("safetensors_bytes")
    size_str = f"{int(st_bytes):,} bytes ({int(st_bytes) / 1024.0:.1f} KiB)" if isinstance(st_bytes, (int, float)) else "—"

    tags = list(REQUIRED_FRONTMATTER_TAGS)
    if family and family not in tags:
        tags.append(family)
    tags_yaml = "\n".join(f"  - {t}" for t in tags)

    base_m, adap_m = _extract_metrics_pair(eval_report)
    metric_rows = [
        ("Hit@1", "hit@1", False),
        ("Hit@3", "hit@3", False),
        ("Hit@5", "hit@5", False),
        ("MRR@10", "mrr@10", False),
        ("nDCG@10", "ndcg@10", False),
        ("Macro AUROC", "macro_auroc", False),
        ("ECE", "ece", False),
        ("Tokens Saved @ 95% Recall", "tokens_saved@95%_recall", True),
        ("Tokens Saved @ 99% Recall", "tokens_saved@99%_recall", True),
        ("Latency p50 (ms)", "latency_p50_ms", False),
        ("Latency p95 (ms)", "latency_p95_ms", False),
    ]
    metric_lines = [
        "| Metric | Base | Adapter | Delta |",
        "|---|---:|---:|---:|",
    ]
    for label, key, is_pct in metric_rows:
        bv = base_m.get(key)
        av = adap_m.get(key)
        if key in ("latency_p50_ms", "latency_p95_ms") and bv is None and av is None:
            continue
        metric_lines.append(
            f"| {label} | {_format_metric(bv, percent=is_pct)} | {_format_metric(av, percent=is_pct)} | {_format_delta(bv, av, percent=is_pct)} |"
        )

    niah_rows = _extract_niah_summary(eval_report)
    niah_section = ""
    if niah_rows:
        lines = [
            "",
            "## Multi-Depth NIAH",
            "",
            "| Context Length | Needle Rank #1 | Needle / p95 Contrast | Score Margin | Throughput (tok/s) |",
            "|---:|---:|---:|---:|---:|",
        ]
        for row in niah_rows:
            ctx_len = row.get("length", "—")
            r1 = _format_metric(row.get("needle_rank_1_rate"), percent=True)
            ratio = _format_metric(row.get("needle_p95_ratio"))
            margin = _format_metric(row.get("score_margin"))
            tps = _format_metric(row.get("tok_per_s"))
            lines.append(f"| {ctx_len} | {r1} | {ratio} | {margin} | {tps} |")
        niah_section = "\n".join(lines) + "\n"

    calib_section = ""
    calib_data = eval_report.get("calibration") if isinstance(eval_report, Mapping) else None
    if isinstance(calib_data, Mapping):
        c_lines = ["", "## Per-Head Calibration", ""]
        fit = calib_data.get("temperature_fit")
        if isinstance(fit, Mapping):
            c_lines.append(
                f"Fitted `logit_scale={_format_metric(fit.get('logit_scale'))}`, "
                f"`logit_bias={_format_metric(fit.get('logit_bias'))}`, "
                f"ECE `{_format_metric(fit.get('ece_before'))}` -> `{_format_metric(fit.get('ece_after'))}`."
            )
            c_lines.append("")
        top_heads = calib_data.get("heads") or []
        diags = {(int(d["layer"]), int(d["head"])): d for d in (calib_data.get("diagnostics") or []) if isinstance(d, Mapping) and "layer" in d and "head" in d}
        if isinstance(top_heads, list) and top_heads:
            c_lines.extend(
                [
                    "| Layer | Head | Weight | MRR | Top-1 | Contrast |",
                    "|---:|---:|---:|---:|---:|---:|",
                ]
            )
            for h in top_heads[:12]:
                if not isinstance(h, Mapping):
                    continue
                ly = int(h.get("layer", 0))
                hd = int(h.get("head", 0))
                dg = diags.get((ly, hd), {})
                c_lines.append(
                    f"| {ly} | {hd} | {_format_metric(h.get('weight'))} | "
                    f"{_format_metric(dg.get('mrr'))} | "
                    f"{_format_metric(dg.get('top1_rate'), percent=True)} | "
                    f"{_format_metric(dg.get('mean_contrast'))} |"
                )
        calib_section = "\n".join(c_lines) + "\n"

    corpus_section = ""
    corpus_info = eval_report.get("corpus_v7") if isinstance(eval_report, Mapping) else None
    if isinstance(corpus_info, Mapping) and isinstance(corpus_info.get("domains"), Mapping):
        d_lines = [
            "",
            "## Multi-Domain Calibration Corpus (`corpus_v7`)",
            "",
            f"Bundle `{corpus_info.get('bundle_id', 'unknown')}` (`public_only={corpus_info.get('public_only', False)}`, eval tail `{corpus_info.get('eval_tail_frac', 0.10)}`).",
            "",
            "| Domain | Weight % | Public | Train | Eval |",
            "|---|---:|---|---:|---:|",
        ]
        for dom_name, st in sorted(corpus_info["domains"].items()):
            if not isinstance(st, Mapping):
                continue
            d_lines.append(
                f"| {dom_name} | {_format_metric(st.get('weight_pct'))} | "
                f"{'yes' if st.get('public_source') else 'no'} | "
                f"{int(st.get('train_examples', 0))} | {int(st.get('eval_examples', 0))} |"
            )
        corpus_section = "\n".join(d_lines) + "\n"

    preset = MODEL_ARCH_PRESETS.get(family, {})
    extra_flags = " ".join(preset.get("serve_extra_flags", []))
    extra_part = f" {extra_flags}" if extra_flags else ""
    global_layers = config.get("global_layers") or preset.get("global_layers") or []
    global_layers_str = ", ".join(str(x) for x in global_layers) if global_layers else "auto / model-defined"

    eval_note = ""
    if eval_report and eval_report.get("mode"):
        eval_note = f"\nEvaluation mode: `{eval_report['mode']}`.\n"

    return (
        f"---\n"
        f"base_model: {base_model}\n"
        f"library_name: hix2\n"
        f"license: {lic}\n"
        f"tags:\n"
        f"{tags_yaml}\n"
        f"---\n"
        f"\n"
        f"# {slug}\n"
        f"\n"
        f"Calibrated Spotlight sidecar head (`spotlight_head.safetensors`) for `{base_model}` served via `hix2` (`POST /v1/spotlight`).\n"
        f"\n"
        f"## Architecture Summary\n"
        f"\n"
        f"| Field | Value |\n"
        f"|---|---|\n"
        f"| Adapter Slug | `{slug}` |\n"
        f"| Model Family | `{family}` |\n"
        f"| Base Model | `{base_model}` |\n"
        f"| Global Layers | `{n_global}` ({global_layers_str}) |\n"
        f"| Query Heads / Layer | `{n_heads}` ({total_heads} total heads) |\n"
        f"| Feature Mode | `{feature_mode}` |\n"
        f"| MLP Dimensions | `in={mlp_in_dim}`, `hidden={mlp_hidden}` |\n"
        f"| Weights Size | {size_str} |\n"
        f"| SHA-256 | `{sha256}` |\n"
        f"| Train Source | `{train_source}` |\n"
        f"| Created (UTC) | `{created_utc}` |\n"
        f"\n"
        f"## Held-Out Evaluation (Base vs Adapter)\n"
        f"{eval_note}\n"
        + "\n".join(metric_lines)
        + "\n"
        + niah_section
        + calib_section
        + corpus_section
        + "\n"
        f"## Serving with `hix2`\n"
        f"\n"
        f"```bash\n"
        f"hix2 serve {base_model}{extra_part} --spotlight-head adapters/{slug} --host 127.0.0.1 --port 8001\n"
        f"```\n"
        f"\n"
        f"Verify the Spotlight capability probe:\n"
        f"\n"
        f"```bash\n"
        f"curl -sf -o /dev/null http://127.0.0.1:8001/v1/spotlight && echo 'spotlight ready (204)'\n"
        f"```\n"
        f"\n"
        f"## OMP Configuration (`~/.omp/agent/config.yml`)\n"
        f"\n"
        f"```yaml\n"
        f"spotlight:\n"
        f"  url: http://127.0.0.1:8001/v1/spotlight\n"
        f"  model: {slug}\n"
        f"```\n"
        f"\n"
        f"## Bundle Contents\n"
        f"\n"
        f"- `spotlight_head.safetensors`: Sidecar weights (`head_weights`, `head_temps`, `logit_scale`, `logit_bias`, optional 2-layer SiLU MLP).\n"
        f"- `adapter_config.json`: Schema version, shape contract, provenance, and SHA-256 digest.\n"
        f"- `eval_report.json`: Held-out evaluation metrics (updated by `tools/spotlight/eval_spotlight.py --update-model-card`).\n"
        f"- `README.md`: This Model Card.\n"
    )


def write_adapter_bundle(
    *,
    out_dir: str | Path | None = None,
    out_root: str | Path = "adapters",
    adapter_slug: str | None = None,
    base_model: str,
    model_family: str | None = None,
    n_global_layers: int,
    n_q_heads: int,
    tensors: Mapping[str, Any],
    feature_mode: str = "mean_max_sum_log",
    mlp_hidden: int = 0,
    mlp_in_dim: int = 0,
    train_source: str = "unknown",
    license_id: str = "apache-2.0",
    global_layers: Sequence[int] | None = None,
    eval_report: Mapping[str, Any] | None = None,
    extra_config: Mapping[str, Any] | None = None,
    version: str = "v1",
) -> Path:
    """Writes a complete, validated per-adapter folder under `out_root/<adapter_slug>/`."""
    family = model_family or infer_model_family(base_model)
    slug = adapter_slug or slugify_adapter_name(base_model, version=version)
    bundle_dir = Path(out_dir) if out_dir is not None else (Path(out_root) / slug)
    bundle_dir.mkdir(parents=True, exist_ok=True)

    st_path = bundle_dir / "spotlight_head.safetensors"
    st_meta = {
        "format": SAFETENSORS_FORMAT_TAG,
        "adapter_slug": slug,
        "arch": family,
        "base_model": base_model,
        "n_global_layers": str(int(n_global_layers)),
        "n_q_heads": str(int(n_q_heads)),
        "feature_mode": feature_mode,
    }
    write_safetensors(st_path, tensors, metadata=st_meta)
    digest = sha256_file(st_path)
    st_size = st_path.stat().st_size

    config: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "adapter_slug": slug,
        "model_family": family,
        "base_model": base_model,
        "n_global_layers": int(n_global_layers),
        "n_q_heads": int(n_q_heads),
        "mlp_hidden": int(mlp_hidden),
        "mlp_in_dim": int(mlp_in_dim),
        "feature_mode": feature_mode,
        "train_source": train_source,
        "sha256": digest,
        "created_utc": utc_now_iso(),
        "license": license_id,
        "safetensors_bytes": st_size,
    }
    if global_layers is not None:
        config["global_layers"] = [int(x) for x in global_layers]
    if extra_config:
        for k, v in extra_config.items():
            if k not in config:
                config[k] = v

    cfg_path = bundle_dir / "adapter_config.json"
    cfg_path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")

    if eval_report is not None:
        eval_path = bundle_dir / "eval_report.json"
        eval_path.write_text(json.dumps(eval_report, indent=2) + "\n", encoding="utf-8")

    readme_path = bundle_dir / "README.md"
    readme_text = render_model_card(
        config,
        eval_report=eval_report,
        license_id=license_id,
        safetensors_bytes=st_size,
    )
    readme_path.write_text(readme_text, encoding="utf-8")

    validate_adapter_dir(bundle_dir)
    return bundle_dir


def update_adapter_eval(
    adapter_dir: str | Path,
    eval_report: Mapping[str, Any],
) -> Path:
    """Writes `eval_report.json` and refreshes `README.md` inside an existing adapter bundle."""
    bundle_dir = Path(adapter_dir)
    cfg_path = bundle_dir / "adapter_config.json"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Missing adapter_config.json in {bundle_dir}")
    config = json.loads(cfg_path.read_text(encoding="utf-8"))

    eval_path = bundle_dir / "eval_report.json"
    eval_path.write_text(json.dumps(eval_report, indent=2) + "\n", encoding="utf-8")

    st_path = bundle_dir / "spotlight_head.safetensors"
    st_bytes = st_path.stat().st_size if st_path.is_file() else config.get("safetensors_bytes")
    readme_text = render_model_card(config, eval_report=eval_report, safetensors_bytes=st_bytes)
    (bundle_dir / "README.md").write_text(readme_text, encoding="utf-8")

    validate_adapter_dir(bundle_dir)
    return bundle_dir


def _numel(shape: Sequence[int]) -> int:
    return _prod(shape)


def validate_adapter_dir(
    adapter_dir: str | Path,
    *,
    expected_shape: tuple[int, int] | None = None,
    check_eval_json: bool = True,
    raise_on_error: bool = True,
) -> dict[str, Any]:
    """Validates a Spotlight adapter subfolder end-to-end.

    Checks:
      1. Required files exist (`spotlight_head.safetensors`, `adapter_config.json`, `README.md`).
      2. `adapter_config.json` contains all required schema keys with valid values.
      3. `sha256` in `adapter_config.json` matches `spotlight_head.safetensors`.
      4. Safetensors binary header, dtypes (`F32`/`F16`/`BF16`), shapes, offsets, and finite values.
      5. `README.md` YAML frontmatter includes `base_model`, `library_name: hix2`, `license`, and required `tags`.
      6. Optional `eval_report.json` parses cleanly when present.
    """
    errors: list[str] = []
    bundle_dir = Path(adapter_dir)
    st_path = bundle_dir / "spotlight_head.safetensors"
    cfg_path = bundle_dir / "adapter_config.json"
    readme_path = bundle_dir / "README.md"
    eval_path = bundle_dir / "eval_report.json"

    for req_p in (st_path, cfg_path, readme_path):
        if not req_p.is_file():
            errors.append(f"Missing required file: {req_p.name}")

    config: dict[str, Any] = {}
    if cfg_path.is_file():
        try:
            loaded = json.loads(cfg_path.read_text(encoding="utf-8"))
            if not isinstance(loaded, dict):
                errors.append("adapter_config.json must be a JSON object")
            else:
                config = loaded
        except (OSError, json.JSONDecodeError) as exc:
            errors.append(f"Invalid adapter_config.json: {exc}")

    for key in REQUIRED_CONFIG_KEYS:
        if key not in config:
            errors.append(f"adapter_config.json missing required key: '{key}'")

    n_global = config.get("n_global_layers")
    n_heads = config.get("n_q_heads")
    mlp_hidden = config.get("mlp_hidden")
    mlp_in_dim = config.get("mlp_in_dim")
    family = str(config.get("model_family", ""))

    if not isinstance(n_global, int) or isinstance(n_global, bool) or n_global <= 0:
        errors.append(f"Invalid n_global_layers: {n_global!r}")
    if not isinstance(n_heads, int) or isinstance(n_heads, bool) or n_heads <= 0:
        errors.append(f"Invalid n_q_heads: {n_heads!r}")
    if not isinstance(mlp_hidden, int) or isinstance(mlp_hidden, bool) or mlp_hidden < 0:
        errors.append(f"Invalid mlp_hidden: {mlp_hidden!r}")
    if not isinstance(mlp_in_dim, int) or isinstance(mlp_in_dim, bool) or mlp_in_dim < 0:
        errors.append(f"Invalid mlp_in_dim: {mlp_in_dim!r}")

    if expected_shape is not None and isinstance(n_global, int) and isinstance(n_heads, int):
        if (n_global, n_heads) != tuple(expected_shape):
            errors.append(f"Expected shape {list(expected_shape)}, got [{n_global}, {n_heads}]")

    actual_sha = ""
    tensors: dict[str, dict[str, Any]] = {}
    st_meta: dict[str, str] = {}
    if st_path.is_file():
        actual_sha = sha256_file(st_path)
        expected_sha = str(config.get("sha256", "")).lower()
        if expected_sha and actual_sha != expected_sha:
            errors.append(f"SHA-256 mismatch: adapter_config.json={expected_sha}, actual={actual_sha}")

        try:
            tensors, st_meta = read_safetensors(st_path)
        except ValueError as exc:
            errors.append(str(exc))

    if tensors and isinstance(n_global, int) and isinstance(n_heads, int) and n_global > 0 and n_heads > 0:
        total_h = n_global * n_heads
        for tname, tinfo in tensors.items():
            for idx, v in enumerate(tinfo["values"]):
                if not math.isfinite(v):
                    errors.append(f"Non-finite value {v!r} in tensor '{tname}' at index {idx}")
                    break

        if "head_weights" not in tensors:
            errors.append("Safetensors missing required tensor 'head_weights'")
        elif tensors["head_weights"]["shape"] != [n_global, n_heads]:
            errors.append(
                f"Tensor 'head_weights' shape {tensors['head_weights']['shape']} != [{n_global}, {n_heads}]"
            )

        if "head_temps" in tensors:
            ht = tensors["head_temps"]
            if ht["shape"] != [n_global, n_heads]:
                errors.append(f"Tensor 'head_temps' shape {ht['shape']} != [{n_global}, {n_heads}]")
            if any(v <= 0.0 for v in ht["values"]):
                errors.append("Tensor 'head_temps' must contain strictly positive values")
        if config.get("per_head_calibrated") is True:
            if "head_temps" not in tensors:
                errors.append("adapter_config.json sets per_head_calibrated=true but 'head_temps' tensor is missing")
            for req_cal in ("logit_scale", "logit_bias"):
                if req_cal not in tensors:
                    errors.append(f"adapter_config.json sets per_head_calibrated=true but '{req_cal}' tensor is missing")

        for scalar_name in ("logit_scale", "logit_bias"):
            if scalar_name in tensors and _numel(tensors[scalar_name]["shape"]) != 1:
                errors.append(f"Tensor '{scalar_name}' must have 1 element, got shape {tensors[scalar_name]['shape']}")

        mlp_keys = ("mlp_w1", "mlp_b1", "mlp_w2", "mlp_b2")
        present_mlp = [k for k in mlp_keys if k in tensors]
        if present_mlp and len(present_mlp) != len(mlp_keys):
            errors.append(f"Incomplete MLP tensors: found {present_mlp}, expected all of {list(mlp_keys)}")
        elif len(present_mlp) == len(mlp_keys):
            w1_shape = tensors["mlp_w1"]["shape"]
            if len(w1_shape) != 2:
                errors.append(f"Tensor 'mlp_w1' must be 2D, got {w1_shape}")
            else:
                hid, in_d = w1_shape
                if hid <= 0 or in_d not in (total_h, 2 * total_h, 4 * total_h):
                    errors.append(f"Invalid 'mlp_w1' shape {w1_shape} for total_heads={total_h}")
                if mlp_hidden != hid or mlp_in_dim != in_d:
                    errors.append(
                        f"adapter_config.json mlp dims ({mlp_hidden}, {mlp_in_dim}) != mlp_w1 shape ({hid}, {in_d})"
                    )
                if _numel(tensors["mlp_b1"]["shape"]) != hid:
                    errors.append(f"Tensor 'mlp_b1' shape {tensors['mlp_b1']['shape']} does not match hidden={hid}")
                w2_shape = tensors["mlp_w2"]["shape"]
                if _numel(w2_shape) != hid or (len(w2_shape) == 2 and w2_shape != [1, hid]):
                    errors.append(f"Tensor 'mlp_w2' shape {w2_shape} does not match [1, {hid}]")
                if _numel(tensors["mlp_b2"]["shape"]) != 1:
                    errors.append(f"Tensor 'mlp_b2' must have 1 element, got {tensors['mlp_b2']['shape']}")
        elif mlp_hidden != 0 or mlp_in_dim != 0:
            errors.append(f"adapter_config.json declares MLP ({mlp_hidden}, {mlp_in_dim}) but MLP tensors are missing")

    frontmatter: dict[str, Any] = {}
    if readme_path.is_file():
        try:
            frontmatter = parse_yaml_frontmatter(readme_path.read_text(encoding="utf-8"))
        except ValueError as exc:
            errors.append(str(exc))
        else:
            if not frontmatter.get("base_model"):
                errors.append("README.md frontmatter missing 'base_model'")
            elif config.get("base_model") and str(frontmatter["base_model"]) != str(config["base_model"]):
                errors.append(
                    f"README.md frontmatter base_model={frontmatter['base_model']!r} != {config['base_model']!r}"
                )
            if frontmatter.get("library_name") != "hix2":
                errors.append(f"README.md frontmatter library_name must be 'hix2', got {frontmatter.get('library_name')!r}")
            if not frontmatter.get("license"):
                errors.append("README.md frontmatter missing 'license'")
            tags = frontmatter.get("tags")
            if not isinstance(tags, list):
                errors.append("README.md frontmatter 'tags' must be a list")
            else:
                tag_set = {str(t) for t in tags}
                for req_tag in REQUIRED_FRONTMATTER_TAGS:
                    if req_tag not in tag_set:
                        errors.append(f"README.md frontmatter tags missing '{req_tag}'")
                if family and family not in tag_set:
                    errors.append(f"README.md frontmatter tags missing model family '{family}'")

    if check_eval_json and eval_path.is_file():
        try:
            ev = json.loads(eval_path.read_text(encoding="utf-8"))
            if not isinstance(ev, dict):
                errors.append("eval_report.json must be a JSON object")
        except (OSError, json.JSONDecodeError) as exc:
            errors.append(f"Invalid eval_report.json: {exc}")

    report = {
        "valid": len(errors) == 0,
        "adapter_dir": str(bundle_dir),
        "sha256": actual_sha,
        "tensors": {k: {"dtype": v["dtype"], "shape": v["shape"]} for k, v in tensors.items()},
        "safetensors_metadata": st_meta,
        "frontmatter": frontmatter,
        "errors": errors,
    }
    if errors and raise_on_error:
        raise ValueError(f"Adapter validation failed for {bundle_dir}:\n  - " + "\n  - ".join(errors))
    return report


def _build_cli() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Validate or re-render Spotlight adapter bundles.")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_val = sub.add_parser("validate", help="Validate an adapter bundle directory.")
    p_val.add_argument("adapter_dir", type=Path)
    p_val.add_argument("--expected-layers", type=int, default=0)
    p_val.add_argument("--expected-heads", type=int, default=0)

    p_ren = sub.add_parser("render", help="Re-render README.md from adapter_config.json and optional eval_report.json.")
    p_ren.add_argument("adapter_dir", type=Path)
    p_ren.add_argument("--license", dest="license_id", default=None)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_cli().parse_args(argv)
    if args.cmd == "validate":
        exp = None
        if args.expected_layers > 0 or args.expected_heads > 0:
            exp = (args.expected_layers, args.expected_heads)
        res = validate_adapter_dir(args.adapter_dir, expected_shape=exp)
        print(json.dumps(res, indent=2))
        return 0

    if args.cmd == "render":
        bundle_dir = args.adapter_dir
        cfg = json.loads((bundle_dir / "adapter_config.json").read_text(encoding="utf-8"))
        ev_path = bundle_dir / "eval_report.json"
        ev = json.loads(ev_path.read_text(encoding="utf-8")) if ev_path.is_file() else None
        st_path = bundle_dir / "spotlight_head.safetensors"
        st_bytes = st_path.stat().st_size if st_path.is_file() else None
        md = render_model_card(cfg, eval_report=ev, license_id=args.license_id, safetensors_bytes=st_bytes)
        (bundle_dir / "README.md").write_text(md, encoding="utf-8")
        validate_adapter_dir(bundle_dir)
        print(f"Updated {bundle_dir / 'README.md'}")
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
