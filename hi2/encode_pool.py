# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the hi2 project
"""Multi-GPU HI2 v6/v6.2 tensor encoder.

Per-tensor encoding (rate allocation + GPTQ) is independent once the rotated
Hessians are captured, so tensors can be spread over several V620s. Results are
bit-identical to the single-GPU path: every task runs the same code on the same
inputs, only the device differs.
"""

from __future__ import annotations

import dataclasses
import torch.multiprocessing as mp
from collections.abc import Iterable
from typing import Any

import torch

from .encode_v6 import allocate_v6_codes, allocate_v6_codes_v62, encode_matrix_v6
from .format_v6 import (
    FORMAT_VERSION_V62,
    FORMAT_VERSION_V63,
    HI2V6Tensor,
    TILE_H_V6,
    TILE_W_V6,
)
from .transform import rot_1d

_TENSOR_FIELDS = (
    "codes",
    "tile_off",
    "tile_code_id",
    "row_scale",
    "cb3_a",
    "cb3_b",
    "blk_scale",
)


def _to_cpu(t: HI2V6Tensor) -> HI2V6Tensor:
    vals: dict[str, Any] = {}
    for f in _TENSOR_FIELDS:
        v = getattr(t, f)
        vals[f] = v.cpu() if isinstance(v, torch.Tensor) else v
    return dataclasses.replace(t, **vals)


def encode_one_v6(
    *,
    w_cpu: torch.Tensor,
    h_cpu: torch.Tensor | None,
    layer_bpw: float,
    fmt_ver: str,
    profile: str,
    use_sensitivity: bool,
    forced: str | None,
    candidates: tuple[str, ...] | None,
    damp: float,
    rot_in: int,
    rot_out: int,
    outer_svh: bool,
    blk_k: int,
    device: str,
) -> HI2V6Tensor:
    """Encode one tensor on ``device``; returns CPU-resident fields."""
    dev = torch.device(device)
    if dev.type == "cuda":
        torch.cuda.set_device(dev)
    elif dev.type not in ("cpu", "mps"):
        raise ValueError(f"unsupported encode device {device}")
    w_f = w_cpu.to(dev, torch.float32)
    if h_cpu is not None:
        h = (h_cpu.float() if dev.type == "mps" else h_cpu).to(dev)
    else:
        h = None
    h_diag = h.diagonal().float() if h is not None else None
    w_rot = rot_1d(w_f, tile=rot_in)
    if fmt_ver in (FORMAT_VERSION_V62, FORMAT_VERSION_V63):
        # --target-bpw is the model-wide WIRE budget, but the allocator picks
        # codec bits. Subtract the per-tensor wire overhead so the stored
        # average matches the request.
        # v6.2 slim: one codec per 16-row strip, tile_off derived.
        _r, _k = w_rot.shape
        # v6.2 writes the slim layout (tile_off derived, one id per strip).
        _overhead = 8.0 / (float(TILE_H_V6) * _k) + 32.0 / float(_k)
        if blk_k:
            _overhead += 16.0 / float(blk_k)
        code_bpw = max(0.5, float(layer_bpw) - _overhead)
    else:
        code_bpw = float(layer_bpw)
    if fmt_ver in (FORMAT_VERSION_V62, FORMAT_VERSION_V63):
        tile_codes = allocate_v6_codes_v62(
            w_rot,
            h_diag,
            target_bpw=code_bpw,
            profile=profile,
            use_sensitivity=use_sensitivity,
            force_code_name=forced,
            candidates=candidates,
        )
    else:
        tile_codes = allocate_v6_codes(
            w_rot,
            h_diag,
            target_bpw=code_bpw,
            profile=profile,
            use_sensitivity=use_sensitivity,
            force_code_name=forced,
        )
    qt = encode_matrix_v6(
        w_f,
        h,
        g_cq_rot=None,
        tile_codes=tile_codes,
        rot_in=rot_in,
        rot_out=rot_out,
        outer_svh=outer_svh,
        use_gptaq=False,
        damp_frac=damp,
        blk_k=(int(blk_k) if blk_k else None),
    )
    return _to_cpu(qt)


def _worker(task: tuple[int, dict[str, Any]]) -> tuple[int, HI2V6Tensor]:
    idx, kw = task
    return idx, encode_one_v6(**kw)


def encode_tensors(
    jobs: Iterable[dict[str, Any]],
    *,
    devices: list[str],
    procs: int | None = None,
) -> list[HI2V6Tensor]:
    """Encode ``jobs`` across ``devices`` and return results in job order."""
    jobs = list(jobs)
    if not jobs:
        return []
    if len(devices) <= 1:
        return [encode_one_v6(**{**kw, "device": devices[0]}) for kw in jobs]
    tasks = []
    for i, kw in enumerate(jobs):
        kw = dict(kw)
        kw["device"] = devices[i % len(devices)]
        tasks.append((i, kw))
    ctx = mp.get_context("spawn")
    out: list[HI2V6Tensor | None] = [None] * len(tasks)
    with ctx.Pool(processes=procs or len(devices)) as pool:
        for idx, qt in pool.imap_unordered(_worker, tasks, chunksize=1):
            out[idx] = qt
    return [t for t in out if t is not None]
