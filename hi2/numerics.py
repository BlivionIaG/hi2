# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the hi2 project
"""Device-aware numeric precision.

The GPTQ/Hessian path uses float64 so the Cholesky and error-feedback solves
stay well-conditioned.  Apple's MPS backend has no float64, so on MPS the same
path runs in float32.  Keep this policy in one place: exporter and reference
code intentionally stay on the CPU and may still use float64.
"""

from __future__ import annotations

import torch


def high_precision(device: torch.device | str) -> torch.dtype:
    """The best available float dtype for a compute device."""
    dev = torch.device(device) if not isinstance(device, torch.device) else device
    return torch.float32 if dev.type == "mps" else torch.float64


def work_dtype(tensor: torch.Tensor) -> torch.dtype:
    """Work dtype for a transform over ``tensor``'s device."""
    if tensor.device.type == "mps":
        return torch.float32
    if tensor.dtype in (torch.float32, torch.float64):
        return tensor.dtype
    return torch.float64
