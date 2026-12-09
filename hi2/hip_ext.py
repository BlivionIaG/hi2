# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the hi2 project
"""Optional JIT HIP/CUDA extension loader for fast GPTQ block sweeps."""

from __future__ import annotations

import os
import shutil
import threading
import warnings
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch

_LOCK = threading.Lock()
_CACHED_EXTS: dict[str, Any] = {}


def _is_disabled() -> bool:
    val = os.environ.get("HI2_DISABLE_HIP_EXT", "").strip().lower()
    return val in ("1", "true", "yes", "on")


def _load_named_ext(ext_name: str, hip_filename: str, cuda_alias: str) -> Any | None:
    if _is_disabled() or not torch.cuda.is_available():
        return None
    if ext_name in _CACHED_EXTS:
        return _CACHED_EXTS[ext_name]

    with _LOCK:
        if ext_name in _CACHED_EXTS:
            return _CACHED_EXTS[ext_name]
        src_hip = Path(__file__).resolve().parent / "csrc" / hip_filename
        if not src_hip.exists():
            _CACHED_EXTS[ext_name] = None
            return None

        cache_dir = Path(
            os.environ.get("HI2_EXT_CACHE", Path.home() / ".cache" / "hi2" / "ext")
        )
        try:
            cache_dir.mkdir(parents=True, exist_ok=True)
            from torch.utils.cpp_extension import load

            src_path = src_hip
            if getattr(torch.version, "hip", None) is None:
                src_cu = cache_dir / cuda_alias
                shutil.copy2(src_hip, src_cu)
                src_path = src_cu

            loaded = load(
                name=ext_name,
                sources=[str(src_path)],
                build_directory=str(cache_dir),
                extra_cuda_cflags=["-O3"],
                verbose=False,
            )
            _CACHED_EXTS[ext_name] = loaded
        except Exception as exc:  # pragma: no cover - fallback when toolkit missing
            warnings.warn(
                f"HI2 HIP/CUDA extension {ext_name} unavailable, falling back: {exc}",
                RuntimeWarning,
                stacklevel=2,
            )
            _CACHED_EXTS[ext_name] = None
        return _CACHED_EXTS[ext_name]


def _load_ext() -> Any | None:
    return _load_named_ext("hi2_gptq_v5_ext", "gptq_v4_hip.hip", "gptq_v5_cuda.cu")


def get_gptq_block_v4() -> Callable[..., None] | None:
    """Return JIT-compiled ``gptq_block_v4`` callable, or ``None`` if unavailable."""
    ext = _load_ext()
    return None if ext is None else ext.gptq_block_v4


def get_gptq_block_v5() -> Callable[..., None] | None:
    """Return JIT-compiled ``gptq_block_v5`` callable, or ``None`` if unavailable."""
    ext = _load_ext()
    return None if ext is None else ext.gptq_block_v5


def get_viterbi_v6() -> Any | None:
    """Return JIT-compiled ``hi2_viterbi_v6_ext`` module, or ``None`` if unavailable."""
    return _load_named_ext(
        "hi2_viterbi_v6_ext", "viterbi_v6_hip.hip", "viterbi_v6_cuda.cu"
    )
