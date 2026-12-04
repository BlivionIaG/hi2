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

_UNSET = object()
_LOCK = threading.Lock()
_CACHED_EXT: Any = _UNSET


def _is_disabled() -> bool:
    val = os.environ.get("HI2_DISABLE_HIP_EXT", "").strip().lower()
    return val in ("1", "true", "yes", "on")


def _load_ext() -> Any | None:
    global _CACHED_EXT
    if _is_disabled() or not torch.cuda.is_available():
        return None
    if _CACHED_EXT is not _UNSET:
        return _CACHED_EXT

    with _LOCK:
        if _CACHED_EXT is not _UNSET:
            return _CACHED_EXT
        src_hip = Path(__file__).resolve().parent / "csrc" / "gptq_v4_hip.hip"
        if not src_hip.exists():
            _CACHED_EXT = None
            return None

        cache_dir = Path(
            os.environ.get("HI2_EXT_CACHE", Path.home() / ".cache" / "hi2" / "ext")
        )
        try:
            cache_dir.mkdir(parents=True, exist_ok=True)
            from torch.utils.cpp_extension import load

            src_path = src_hip
            if getattr(torch.version, "hip", None) is None:
                src_cu = cache_dir / "gptq_v5_cuda.cu"
                shutil.copy2(src_hip, src_cu)
                src_path = src_cu

            _CACHED_EXT = load(
                name="hi2_gptq_v5_ext",
                sources=[str(src_path)],
                build_directory=str(cache_dir),
                extra_cuda_cflags=["-O3"],
                verbose=False,
            )
        except Exception as exc:  # pragma: no cover - fallback when toolkit missing
            warnings.warn(
                f"HI2 HIP/CUDA GPTQ extension unavailable, falling back to PyTorch: {exc}",
                RuntimeWarning,
                stacklevel=2,
            )
            _CACHED_EXT = None
        return _CACHED_EXT


def get_gptq_block_v4() -> Callable[..., None] | None:
    """Return JIT-compiled ``gptq_block_v4`` callable, or ``None`` if unavailable."""
    ext = _load_ext()
    return None if ext is None else ext.gptq_block_v4


def get_gptq_block_v5() -> Callable[..., None] | None:
    """Return JIT-compiled ``gptq_block_v5`` callable, or ``None`` if unavailable."""
    ext = _load_ext()
    return None if ext is None else ext.gptq_block_v5
