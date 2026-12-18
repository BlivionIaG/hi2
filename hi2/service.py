# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the hi2 project
"""Shared configuration, inspection and execution contracts for local adapters.

Compute imports are deliberately lazy: discovery and recipe parsing must not
initialize a model or accelerator. Numerical work stays in the pipeline.
"""

import dataclasses
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path

from .calib import extract_num_experts, is_moe_model, validate_calib_budget
from .runtime import SCHEMA_VERSION, atomic_json, environment, file_digest, read_run

_ALLOWED_V5_BITS = {2, 3, 4, 8}
_ALLOWED_V6_BITS = {2, 3, 4, 6, 8}
_ALLOWED_V6_PROFILES = ("fast", "quality")
_ALLOWED_ROT_IN_V5 = {128, 256, 512}
_ALLOWED_ROT_OUT_V5 = {1, 128}
_ALLOWED_ROW_TABLE_MODES_V5 = {"none", "int8row", "packedrow"}
SUPPORTED_FORMAT_VERSIONS = ("5.0", "6.2")
_LEGACY_READ_FORMAT_VERSIONS = ("6.0", "6.1")
_FORMAT_VERSION_ALIASES = {"6.3": "6.2"}


def config_dict(rc) -> dict:
    """Serialize HI2 v5.0 / v6.2 run settings into JSON-compatible data."""

    def encode(value):
        if isinstance(value, Path):
            return str(value.resolve())
        if dataclasses.is_dataclass(value):
            return {
                f.name: encode(getattr(value, f.name))
                for f in dataclasses.fields(value)
            }
        if isinstance(value, (list, tuple)):
            return [encode(v) for v in value]
        if isinstance(value, dict):
            return {str(k): encode(v) for k, v in value.items()}
        return value

    return {
        item.name: encode(getattr(rc, item.name)) for item in dataclasses.fields(rc)
    }


def config_from_dict(document: dict, overrides: dict | None = None):
    """Load a versioned recipe; explicit overrides win over file settings."""
    from .pipeline import RunConfig

    if document.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("recipe schema_version must be 1")
    if set(document) - {"schema_version", "config"}:
        raise ValueError("recipe accepts only schema_version and config")
    values = document.get("config")
    if not isinstance(values, dict):
        raise ValueError("recipe config must be an object")
    values = dict(values)
    values.update(overrides or {})
    allowed = {f.name for f in dataclasses.fields(RunConfig)}
    if extra := set(values) - allowed:
        raise ValueError(f"unknown recipe settings: {sorted(extra)}")
    for key in ("src", "dst", "workdir", "cache_dir", "eval_path"):
        if values.get(key) is not None:
            values[key] = Path(values[key])
    if values.get("calib") is not None:
        value = values["calib"]
        values["calib"] = (
            [Path(p) for p in value] if isinstance(value, list) else Path(value)
        )
    if values.get("format_version") is not None:
        raw_version = values["format_version"]
        fmt_ver = "6.2" if raw_version == "6.3" else raw_version
        if fmt_ver not in SUPPORTED_FORMAT_VERSIONS:
            raise ValueError(
                f"unsupported writer HI2 format_version {raw_version!r}; "
                f"expected one of {sorted(SUPPORTED_FORMAT_VERSIONS)} "
                f"(v6.0/v6.1 are legacy read-only profiles; 6.3 normalizes to 6.2)"
            )
        values["format_version"] = fmt_ver
    if values.get("bits") is not None:
        raw_bits = values["bits"]
        fmt_ver = str(values.get("format_version") or "6.2")
        allowed_bits = (
            _ALLOWED_V6_BITS
            if fmt_ver in ("6.0", "6.1", "6.2", "6.3")
            else _ALLOWED_V5_BITS
        )
        if (
            not isinstance(raw_bits, (list, tuple))
            or not raw_bits
            or any(
                isinstance(b, bool) or not isinstance(b, int) or b not in allowed_bits
                for b in raw_bits
            )
        ):
            raise ValueError(f"bits must be a nonempty list of {sorted(allowed_bits)}")
        values["bits"] = tuple(raw_bits)
    try:
        return RunConfig(**values)
    except TypeError as exc:
        raise ValueError(f"invalid recipe: {exc}") from exc


def save_recipe(path: Path, rc) -> None:
    atomic_json(path, {"schema_version": SCHEMA_VERSION, "config": config_dict(rc)})


def output_paths(rc) -> list[Path]:
    return [rc.dst]


def _positive(name, value, *, zero=False):
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
    ):
        raise ValueError(f"{name} must be a finite number")
    if value < 0 or (not zero and value == 0):
        raise ValueError(f"{name} must be {'nonnegative' if zero else 'positive'}")


def cuda_device_count() -> int:
    """The accelerators the runtime opens, 0 when there is none.

    ``torch.cuda.device_count()`` before the first call into the runtime is answered by amdsmi on
    ROCm, and measured 0 under ``HIP_VISIBLE_DEVICES=0,1`` (torch 2.12+rocm7.14: ``is_available()``
    True, ``device_count()`` 0, 2 after ``torch.cuda.init()``), which made every ``cuda:N`` look
    unavailable and stopped a GPU run at its first check."""
    import torch

    if not torch.cuda.is_available():
        return 0
    torch.cuda.init()
    return torch.cuda.device_count()


def mps_available() -> bool:
    """True when PyTorch can use Apple Metal (MPS) on this host."""
    import torch

    return bool(torch.backends.mps.is_available())


def mps_device_name() -> str:
    """Best-effort label for the Apple GPU; MPS exposes no device name API."""
    import platform
    import subprocess

    if platform.system() != "Darwin":
        return "Apple GPU (MPS)"
    try:
        chip = subprocess.run(
            ["sysctl", "-n", "machdep.cpu.brand_string"],
            check=True,
            capture_output=True,
            text=True,
            timeout=2,
        ).stdout.strip()
    except Exception:
        chip = ""
    return f"{chip} (MPS)" if chip else "Apple GPU (MPS)"


def resolve_config(rc, log=lambda message: None, *, check_ownership=True):
    """Resolve all fallbacks before either planning or allocating compute work."""
    import regex
    import torch

    from .paths import check_output_paths
    from .pipeline import calib_paths, check_inputs

    rc = dataclasses.replace(rc)
    rc.src = Path(rc.src).resolve()
    rc.dst = Path(rc.dst).resolve()
    rc.workdir = (
        Path(rc.workdir).resolve()
        if rc.workdir is not None
        else Path(f"{rc.dst}.work").resolve()
    )
    if rc.cache_dir is not None:
        rc.cache_dir = Path(rc.cache_dir).resolve()
    if rc.eval_path is not None:
        rc.eval_path = Path(rc.eval_path).resolve()
    if rc.calib is not None:
        resolved_calib = [p.resolve() for p in calib_paths(rc.calib)]
        if not resolved_calib:
            raise ValueError("calibration path list cannot be empty")
        rc.calib = resolved_calib

    if rc.mode not in ("auto", "in_memory", "streaming"):
        raise ValueError("mode must be 'auto', 'in_memory', or 'streaming'")
    if rc.model_dtype not in ("auto", "bfloat16", "float16", "float32"):
        raise ValueError(
            "model_dtype must be 'auto', 'bfloat16', 'float16', or 'float32'"
        )
    if rc.dense_dtype not in ("preserve", "float16"):
        raise ValueError("dense_dtype must be 'preserve' or 'float16'")
    if rc.engram_quant not in ("none", "int8"):
        raise ValueError("engram_quant must be 'none' or 'int8'")
    if rc.qad_mode not in ("auto", "ste", "scales"):
        raise ValueError("qad_mode must be 'auto', 'ste', or 'scales'")
    if rc.moe_layout not in ("auto", "stacked", "per-expert"):
        raise ValueError("moe_layout must be 'auto', 'stacked', or 'per-expert'")
    _positive("expert_min_tokens", rc.expert_min_tokens, zero=True)
    if not isinstance(rc.expert_min_tokens, int) or isinstance(
        rc.expert_min_tokens, bool
    ):
        raise ValueError("expert_min_tokens must be an integer")
    _positive("max_shard_mb", rc.max_shard_mb)
    if not isinstance(rc.max_shard_mb, int) or isinstance(rc.max_shard_mb, bool):
        raise ValueError("max_shard_mb must be an integer")
    if rc.format_version in _LEGACY_READ_FORMAT_VERSIONS:
        raise ValueError(
            f"unsupported writer format_version {rc.format_version!r}: "
            "HI2 v6.0/v6.1 are legacy read-only profiles; write format_version "
            "'6.2' (or '5.0'; '6.3' normalizes to '6.2')"
        )
    if rc.format_version == "6.3":
        rc.format_version = "6.2"
    if rc.format_version not in SUPPORTED_FORMAT_VERSIONS:
        raise ValueError(
            f"unsupported HI2 format_version {rc.format_version!r}; "
            f"expected one of {sorted(SUPPORTED_FORMAT_VERSIONS)} "
            f"(v6.0/v6.1 are legacy read-only profiles; 6.3 normalizes to 6.2)"
        )
    if not isinstance(rc.allow_nonproduction, bool):
        raise ValueError("allow_nonproduction must be a boolean")
    if not isinstance(rc.qad, bool):
        raise ValueError("qad must be a boolean")
    if rc.format_version == "6.2":
        if rc.codebook in ("gauss_lm", "gauss_lm_i8"):
            rc.codebook = "u24_trellis"
        if rc.codebook != "u24_trellis":
            raise ValueError(f"v{rc.format_version} codebook must be 'u24_trellis'")
        if rc.v6_profile not in _ALLOWED_V6_PROFILES:
            raise ValueError(
                f"v6_profile must be in {_ALLOWED_V6_PROFILES}, got {rc.v6_profile!r}"
            )
        if float(rc.target_bpw) < 1.5 or float(rc.target_bpw) > 8.0:
            raise ValueError(
                f"v{rc.format_version} target_bpw must lie in [1.5, 8.0], got {rc.target_bpw}"
            )
        if rc.moe_down_bpw is not None and (
            float(rc.moe_down_bpw) < 1.5 or float(rc.moe_down_bpw) > 8.0
        ):
            raise ValueError(
                f"moe_down_bpw must lie in [1.5, 8.0], got {rc.moe_down_bpw}"
            )
        if float(rc.expert_protect_frac) < 0.0 or float(rc.expert_protect_frac) > 1.0:
            raise ValueError(
                f"expert_protect_frac must lie in [0.0, 1.0], got {rc.expert_protect_frac}"
            )
        if rc.expert_protect_bpw is not None and (
            float(rc.expert_protect_bpw) < 1.5 or float(rc.expert_protect_bpw) > 8.0
        ):
            raise ValueError(
                f"expert_protect_bpw must lie in [1.5, 8.0], got {rc.expert_protect_bpw}"
            )
        allowed_bits = _ALLOWED_V6_BITS
        if isinstance(rc.rot_in, bool) or rc.rot_in not in _ALLOWED_ROT_IN_V5:
            raise ValueError(f"rot_in must be in {sorted(_ALLOWED_ROT_IN_V5)}")
        if isinstance(rc.rot_out, bool) or rc.rot_out not in _ALLOWED_ROT_OUT_V5:
            raise ValueError(f"rot_out must be in {sorted(_ALLOWED_ROT_OUT_V5)}")
        if rc.blk_k is not None:
            if (
                isinstance(rc.blk_k, bool)
                or not isinstance(rc.blk_k, int)
                or rc.blk_k < 0
            ):
                raise ValueError("blk_k must be a nonnegative integer or None")
            if rc.blk_k and rc.blk_k % rc.rot_in != 0:
                raise ValueError(
                    f"blk_k={rc.blk_k} must be a positive multiple of rot_in={rc.rot_in}"
                )
        elif float(rc.target_bpw) >= 3.0:
            rc.blk_k = int(rc.rot_in)
        else:
            rc.blk_k = 0
        if rc.row_table_quant not in _ALLOWED_ROW_TABLE_MODES_V5:
            raise ValueError(
                f"row_table_quant must be in {sorted(_ALLOWED_ROW_TABLE_MODES_V5)}"
            )
        if isinstance(rc.row_table_bits, bool) or rc.row_table_bits not in (2, 3, 4):
            raise ValueError("row_table_bits must be 2, 3, or 4")
        if rc.plain6_include is not None:
            regex.compile(rc.plain6_include)
        if rc.tier6_include is not None:
            regex.compile(rc.tier6_include)
        if rc.plain8_include is not None:
            regex.compile(rc.plain8_include)
        if rc.row_table_include is not None:
            regex.compile(rc.row_table_include)
    else:
        if rc.codebook in ("gauss_lm", "u24_trellis"):
            rc.codebook = "gauss_lm_i8"
        if rc.codebook != "gauss_lm_i8":
            raise ValueError("v5.0 codebook must be 'gauss_lm_i8'")
        allowed_bits = _ALLOWED_V5_BITS
        if isinstance(rc.rot_in, bool) or rc.rot_in not in _ALLOWED_ROT_IN_V5:
            raise ValueError(f"rot_in must be in {sorted(_ALLOWED_ROT_IN_V5)}")
        if isinstance(rc.rot_out, bool) or rc.rot_out not in _ALLOWED_ROT_OUT_V5:
            raise ValueError(f"rot_out must be in {sorted(_ALLOWED_ROT_OUT_V5)}")
        if rc.row_table_quant not in _ALLOWED_ROW_TABLE_MODES_V5:
            raise ValueError(
                f"row_table_quant must be in {sorted(_ALLOWED_ROW_TABLE_MODES_V5)}"
            )
        if isinstance(rc.row_table_bits, bool) or rc.row_table_bits not in (2, 3, 4):
            raise ValueError("row_table_bits must be 2, 3, or 4")
        if rc.plain8_include is not None:
            regex.compile(rc.plain8_include)
        if rc.row_table_include is not None:
            regex.compile(rc.row_table_include)
        if (
            rc.plain6_include is not None
            or rc.tier6_include is not None
            or rc.qad_manifest
            or rc.blk_k is not None
            or rc.moe_down_bpw is not None
            or rc.expert_protect_frac != 0.0
            or rc.expert_protect_bpw is not None
        ):
            raise ValueError(
                "plain6_include / tier6_include / qad_manifest / v6.2 options require --format-version 6.2"
            )
    _positive("target_bpw", rc.target_bpw)
    if rc.bits is not None:
        bits = tuple(rc.bits)
        if not bits or any(
            isinstance(b, bool) or not isinstance(b, int) or b not in allowed_bits
            for b in bits
        ):
            raise ValueError(
                f"bits must be a nonempty subset of {sorted(allowed_bits)}"
            )
        rc.bits = bits

    for key in ("calib_seqs", "seq_len", "qad_batch", "final_batch", "eval_seqs"):
        value = getattr(rc, key)
        _positive(key, value)
        if not isinstance(value, int):
            raise ValueError(f"{key} must be an integer")
    for key in ("allow_short_calib", "post_gptq_col_scale"):
        if not isinstance(getattr(rc, key), bool):
            raise ValueError(f"{key} must be a boolean")
    for key in ("refine_passes", "qad_steps", "qad_val", "qad_kl_layers", "final_kl"):
        value = getattr(rc, key)
        _positive(key, value, zero=True)
        if not isinstance(value, int):
            raise ValueError(f"{key} must be an integer")
    for key in (
        "smooth",
        "damp",
        "qad_lr_w",
        "qad_lr_p",
        "qad_lr_cb",
        "qad_rfs_amp",
        "final_lr_p",
        "final_lr_cb",
        "final_lr_cs",
        "final_lr_norm",
        "warmup",
    ):
        _positive(key, getattr(rc, key), zero=True)
    if rc.qad_surrogate not in ("ste", "rfs"):
        raise ValueError(
            f"qad_surrogate must be 'ste' or 'rfs', got {rc.qad_surrogate!r}"
        )
    if float(rc.qad_rfs_amp) > 0.2206:
        raise ValueError(
            f"qad_rfs_amp must be <= 0.2206 for well-conditioned M=0 RFS, got {rc.qad_rfs_amp!r}"
        )
    if not isinstance(rc.qad_rfs_norm, bool):
        raise ValueError("qad_rfs_norm must be a boolean")

    regex.compile(rc.exclude)
    if rc.include is None:  # a looped model (Inkling-2) quantizes its routed experts
        from .looped import default_include

        rc.include = default_include(rc.src)
        if rc.include is not None:
            log(
                f"looped model: --include {rc.include} (the routed experts; attention, "
                "controllers, sinks, convolutions and the vision tower stay dense)"
            )
    if rc.include:
        regex.compile(rc.include)

    if not rc.devices:
        raise ValueError("select at least one compute device")
    devices = []
    for value in rc.devices:
        device = torch.device(value)
        if device.type == "cuda":
            index = device.index if device.index is not None else 0
            if index >= cuda_device_count():
                raise RuntimeError(f"requested accelerator is unavailable: {value}")
            device = torch.device("cuda", index)
        elif device.type == "mps":
            if not mps_available():
                raise RuntimeError(
                    f"requested accelerator is unavailable: {value} "
                    "(PyTorch MPS is not available on this host)"
                )
            # MPS exposes one logical device; normalise mps:N to mps.
            device = torch.device("mps")
        elif device.type != "cpu":
            raise ValueError(
                f"unsupported quantizer device {value}; use cpu, cuda:N, or mps"
            )
        devices.append(str(device))
    if any(torch.device(d).type == "mps" for d in devices) and len(devices) > 1:
        raise ValueError("MPS exposes one device; pass a single --devices mps")
    rc.devices = devices

    production = not rc.allow_nonproduction
    if production:
        violations = []
        if rc.calib is None:
            violations.append(
                "missing calibration (--calib) runs data-free nearest PTQ only"
            )
        if not rc.qad:
            violations.append(
                "qad=False (--no-qad) is PTQ-only; production requires QAD"
            )
        if rc.qad_steps <= 0:
            violations.append(
                "qad_steps must be > 0 for production QAD (PTQ-only is non-production)"
            )
        if rc.allow_short_calib:
            violations.append(
                "--allow-short-calib is not permitted for production checkpoints"
            )
        if rc.v6_profile == "fast":
            violations.append(
                "v6_profile='fast' is not permitted for production checkpoints; "
                "use v6_profile='quality'"
            )
        if violations:
            raise ValueError(
                "production HI2 quantization rejected non-production settings: "
                + "; ".join(violations)
                + ". Pass --allow-nonproduction (allow_nonproduction=True) only for "
                "research/smoke runs (NOT recommended for production checkpoints)"
            )
    calibrated = rc.calib is not None
    if not calibrated:
        log(
            "warning: non-production data-free quantization (no --calib) uses nearest "
            "rounding only; quick mode is NOT recommended for production checkpoints"
        )
        if rc.qad:
            log("warning: no calibration; QAD falls back to PTQ only (non-production)")
    elif not rc.qad:
        log(
            "warning: non-production PTQ-only mode (--no-qad) skips QAD distillation; "
            "quick/fast mode is NOT recommended for production quality checkpoints"
        )

    inputs = [rc.src, *(rc.calib or [])]
    if rc.eval_path is not None:
        inputs.append(rc.eval_path)
    outputs = [rc.workdir, *output_paths(rc)]
    if rc.cache_dir is not None:
        outputs.append(rc.cache_dir)
    check_output_paths(inputs=inputs, outputs=outputs)

    rc._input_facts = check_inputs(rc, log)
    rc._checkpoint_info = inspect_model(rc.src)
    if calibrated:
        is_moe = bool(
            rc._checkpoint_info.get("is_moe")
            or rc._input_facts.get("fused_expert_tensors", 0) > 0
        )
        calib_tokens = rc.calib_seqs * rc.seq_len
        required = validate_calib_budget(
            calib_tokens,
            is_moe=is_moe,
            allow_short_calib=rc.allow_short_calib,
            qad=bool(rc.qad and rc.qad_steps > 0),
        )
        if rc.allow_short_calib and calib_tokens < required:
            log(
                f"warning: allow_short_calib enabled with {calib_tokens:,} tokens "
                f"(< {required:,} minimum); non-production quick/smoke-test only, "
                "NOT recommended and non-conformant for production HI2 checkpoints"
            )
    rc._resource_estimates = resource_estimates(rc)
    from .runtime import check_run_ownership

    rc._identity = (
        check_run_ownership(rc.workdir, output_paths(rc), lambda: run_identity(rc))
        if check_ownership
        else None
    )
    return rc


def inspect_model(path: Path) -> dict:
    from safetensors import safe_open

    from .checkpoint import open_source, weight_map

    path = Path(path).resolve()
    config = json.loads((path / "config.json").read_text())
    mapping = weight_map(path)
    if not mapping:
        raise ValueError(f"checkpoint has no tensors: {path}")
    size = 0
    count = 0
    tensor_bytes = 0
    largest_tensor_bytes = 0
    largest_hessian_bytes = 0
    parameters = 0
    dtype_bytes = {
        "F64": 8,
        "F32": 4,
        "F16": 2,
        "BF16": 2,
        "I64": 8,
        "I32": 4,
        "I16": 2,
        "I8": 1,
        "U8": 1,
        "BOOL": 1,
    }
    lazy_repo = bool(os.environ.get("HI2_LAZY_HF_REPO"))
    for name in sorted(set(mapping.values())):
        shard = (path / name).resolve()
        if not shard.is_file() and not lazy_repo:
            raise ValueError(f"missing checkpoint shard: {name}")
        sh_tensor_bytes = 0
        with (
            safe_open(shard, framework="pt")
            if shard.is_file()
            else open_source(path, name)
        ) as stream:
            present = set(stream.keys())
            missing = {k for k, v in mapping.items() if v == name} - present
            if missing:
                raise ValueError(
                    f"{name}: missing indexed tensors {sorted(missing)[:3]}"
                )
            count += len(present)
            for key in present:
                tensor = stream.get_slice(key)
                shape = tensor.get_shape()
                elements = math.prod(shape)
                parameters += elements
                size_bytes = elements * dtype_bytes.get(tensor.get_dtype(), 1)
                tensor_bytes += size_bytes
                sh_tensor_bytes += size_bytes
                largest_tensor_bytes = max(largest_tensor_bytes, size_bytes)
                if len(shape) == 2 and key.endswith(".weight"):
                    largest_hessian_bytes = max(
                        largest_hessian_bytes, shape[1] ** 2 * 4
                    )
                elif len(shape) == 3 and key.endswith(("gate_up_proj", "down_proj")):
                    largest_hessian_bytes = max(
                        largest_hessian_bytes, shape[2] ** 2 * 4
                    )
        size += shard.stat().st_size if shard.is_file() else sh_tensor_bytes
    from .inkling_source import stock_view

    view = stock_view(path)
    if view is not None:  # packed experts: the weights of the model, not of the files
        parameters = view.parameters()
    text = config.get("text_config", config)
    return {
        "schema_version": SCHEMA_VERSION,
        "path": str(path),
        "model_type": config.get("model_type"),
        "architectures": config.get("architectures", []),
        "layers": text.get("num_hidden_layers"),
        "hidden_size": text.get("hidden_size"),
        "num_experts": extract_num_experts(config),
        "is_moe": is_moe_model(config),
        "quantization_config": config.get("quantization_config"),
        "tensor_count": count,
        "shard_bytes": size,
        "parameters": parameters,
        "tensor_bytes": tensor_bytes,
        "largest_tensor_bytes": largest_tensor_bytes,
        "largest_hessian_bytes_fp32": largest_hessian_bytes,
        "compatibility": {
            "metadata": "readable",
            "native_runtime": "not_measured",
            "model_execution": "not_measured",
        },
    }


def run_identity(rc) -> dict:
    from .cache import auxiliary_model_inputs, model_fingerprint
    from .pipeline import calib_paths

    config = config_dict(rc)
    data = []
    for path in calib_paths(rc.calib) if rc.calib is not None else []:
        data.append({"path": str(path.resolve()), "sha256": file_digest(path)})
    assets = {}
    for path in sorted(rc.src.iterdir()):
        if (
            path.is_file()
            and path.suffix != ".safetensors"
            and not path.name.startswith(".")
        ):
            assets[path.name] = file_digest(path)
    return {
        "config": config,
        "source": {
            "path": str(rc.src),
            "fingerprint": model_fingerprint(rc.src),
            "assets": assets,
            "auxiliary_inputs": auxiliary_model_inputs(),
        },
        "calibration": {"paths": data, "ids_fingerprint": None},
        "environment": environment(),
    }


def plan_run(rc, log=lambda message: None) -> dict:
    from .pipeline import plan

    return plan(rc, log)


def execute_run(rc, log=lambda message: None) -> dict:
    from .pipeline import run

    return run(rc, log)


def inspect_artifact(path: Path) -> dict:
    from .checkpoint import validate_checkpoint
    from .size import size_report

    path = Path(path)
    result = inspect_model(path)
    if result["quantization_config"]:
        result["validation"] = validate_checkpoint(path, log=lambda _: None)
        result["size"] = size_report(path)
    for report_name in ("hi2v6_report.json", "hi2v5_report.json"):
        report_path = path / report_name
        if report_path.exists():
            result["report"] = json.loads(report_path.read_text())
            break
    marker = path / "hi2_run.json"
    if marker.exists():
        result["run"] = json.loads(marker.read_text())
    return result


def doctor() -> dict:
    info = environment()
    try:
        import torch

        info["torch_backend"] = (
            "rocm"
            if torch.version.hip
            else "cuda"
            if torch.version.cuda
            else "mps"
            if mps_available()
            else "cpu"
        )
        if not cuda_device_count() and mps_available():
            info["devices"] = [
                {"index": 0, "name": mps_device_name(), "backend": "mps"}
            ]
        else:
            info["devices"] = [
                {
                    "index": i,
                    "name": torch.cuda.get_device_name(i),
                    "backend": info["torch_backend"],
                }
                for i in range(cuda_device_count())
            ]
        info["cpu_available"] = True
        info["fused_kernel"] = {
            "compiler": shutil.which("hipcc"),
            "fallback": "torch",
            "execution": "not_measured",
        }
    except ImportError as exc:
        info.update(cpu_available=False, error=str(exc))
    return {
        "schema_version": SCHEMA_VERSION,
        "status": "ready" if info.get("cpu_available") else "unavailable",
        **info,
    }


def status(workdir: Path) -> dict:
    record = read_run(Path(workdir))
    return {
        "schema_version": SCHEMA_VERSION,
        **record,
        "recovery": "Replay the recorded configuration only with matching input identities; use fresh output/work paths for changes.",
    }


class Progress:
    """A shared event sink, also callable by existing text-log producers."""

    def __init__(self, sink=None, *, quiet=False, jsonl=False):
        self.sink = sink
        self.quiet = quiet
        self.jsonl = jsonl
        self.started = time.monotonic()

    def event(self, phase, status, **details):
        item = {
            "schema_version": SCHEMA_VERSION,
            "phase": phase,
            "status": status,
            "elapsed_s": round(time.monotonic() - self.started, 3),
            **details,
        }
        if self.sink:
            self.sink(item)
        if not self.quiet:
            print(
                json.dumps(item)
                if self.jsonl
                else f"{phase}: {status}" + (f" {details}" if details else ""),
                file=sys.stderr,
            )
        return item

    def __call__(self, message):
        self.event("log", "message", message=str(message))


def resource_estimates(rc) -> dict:
    """Metadata-only bounds, deliberately not a GPU-fit or runtime guarantee."""
    model = rc._checkpoint_info
    storage = []
    for purpose, path in [
        ("work", rc.workdir),
        *[("output", p) for p in output_paths(rc)],
    ]:
        parent = path.resolve()
        while not parent.exists():
            parent = parent.parent
        if not parent.is_dir():
            raise ValueError(f"{purpose} ancestor is not a directory: {parent}")
        if not os.access(parent, os.W_OK | os.X_OK):
            raise ValueError(f"{purpose} parent is not writable: {parent}")
        storage.append(
            {
                "purpose": purpose,
                "path": str(path),
                "free_bytes": shutil.disk_usage(parent).free,
            }
        )
    try:
        memory = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    except (ValueError, OSError, AttributeError):
        memory = None
    from .pipeline import resolve_execution_mode

    exec_mode, _ = resolve_execution_mode(rc, model, rc._input_facts)
    calibrated = rc.calib is not None
    full_model_stages = []
    if exec_mode == "in_memory":
        if rc.use_sensitivity and calibrated:
            full_model_stages.append("sensitivity_probe")
        if rc.qad and calibrated and rc.final_kl > 0:
            full_model_stages.append("final_kl")
    return {
        "scope": "metadata-derived component sizes; not simultaneous peak estimates",
        "source_tensor_bytes": model["tensor_bytes"],
        "largest_source_tensor_bytes": model["largest_tensor_bytes"],
        "largest_hessian_bytes_fp32": model["largest_hessian_bytes_fp32"]
        if calibrated
        else 0,
        "dense_export_bytes_fp16": model["parameters"] * 2,
        "full_model_weights_bytes_fp32": model["parameters"] * 4,
        "full_model_stages": full_model_stages,
        "host_physical_memory_bytes": memory,
        "storage": storage,
        "total_runtime_s": None,
        "peak_vram_bytes": None,
        "warning": "These are component sizes, not fit guarantees. Codebooks, Hessians, activations, optimizer state, and evaluation exports require additional space.",
    }
