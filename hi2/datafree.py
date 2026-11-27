# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the hi2 project
"""Data-free expert ranking for the INT2/INT4 split, after TFQ's MoE heat rank.

The calibrated HI2 path ranks experts by measured KL through a routing trace; this
ranks them from the checkpoint alone, so an allocation exists before any
calibration runs. The scoring follows TFQ's data-free ranker (``0.5 * z(router
row L2) + 0.5 * z(expert scale energy)``, TFQ ``src/converters/moe_heat_rank.hpp``,
Apache-2.0): the z-scores make the two signals comparable per layer, and the equal
weights are TFQ's published choice, not a tuned one here.

"Scale energy" is the checkpoint's own per-block magnitude: for an FP8 checkpoint
that is ``weight_scale_inv``; for HI2 it is the block ``step`` (and ``lo`` range)
that the encoder writes per 16/32/64 weights. The caller passes whichever it has.
"""

from __future__ import annotations

import torch


def _z(v: torch.Tensor) -> torch.Tensor:
    f = v.detach().to(torch.float64)
    mean = f.mean()
    sd = f.std(unbiased=False)
    if float(sd) < 1e-12:
        return torch.zeros_like(f)
    return (f - mean) / sd


def router_norms(router_weight: torch.Tensor) -> torch.Tensor:
    """Per-expert L2 norm of the router row, ``[E, H] -> [E]``."""
    if router_weight.dim() != 2:
        raise ValueError(f"router_weight must be 2-D, got {tuple(router_weight.shape)}")
    return router_weight.detach().to(torch.float64).pow(2).sum(dim=1).sqrt().float()


def scale_energy(steps: list[torch.Tensor]) -> torch.Tensor:
    """Per-expert energy: mean over projections of ``RMS(block steps)``.

    ``steps`` holds one tensor per expert projection (gate/up/down), each shaped
    ``[E, ...]``; the per-expert value is averaged across projections, as TFQ does.
    """
    if not steps:
        raise ValueError("need at least one projection")
    n = steps[0].shape[0]
    acc = torch.zeros(n, dtype=torch.float64)
    for s in steps:
        if s.shape[0] != n:
            raise ValueError("projections must agree on the expert count")
        acc += s.detach().to(torch.float64).reshape(n, -1).pow(2).mean(dim=1).sqrt()
    return (acc / len(steps)).float()


def expert_scores(
    router_weight: torch.Tensor | None,
    energy: torch.Tensor,
) -> torch.Tensor:
    """TFQ's combined score; the router term is dropped when the tensor is absent."""
    z = _z(energy)
    if router_weight is None:
        return z.float()
    z = 0.5 * z + 0.5 * _z(router_norms(router_weight))
    return z.float()


def allocate(scores: torch.Tensor, int4_fraction: float) -> torch.Tensor:
    """Boolean mask: True = INT4 for the top ``int4_fraction`` of experts."""
    if not 0.0 <= int4_fraction <= 1.0:
        raise ValueError(f"int4_fraction must be in [0, 1], got {int4_fraction}")
    n = scores.numel()
    k = int(round(n * int4_fraction))
    order = torch.argsort(scores, descending=True, stable=True)
    mask = torch.zeros(n, dtype=torch.bool)
    mask[order[:k]] = True
    return mask


def spearman(a: torch.Tensor, b: torch.Tensor) -> float:
    """Rank correlation; how well the data-free order matches a measured one."""
    if a.numel() != b.numel():
        raise ValueError("rankings must have the same length")
    ra = torch.argsort(torch.argsort(a.detach().to(torch.float64))).to(torch.float64)
    rb = torch.argsort(torch.argsort(b.detach().to(torch.float64))).to(torch.float64)
    ra -= ra.mean()
    rb -= rb.mean()
    den = ra.pow(2).sum().sqrt() * rb.pow(2).sum().sqrt()
    if float(den) == 0.0:
        return 0.0
    return float((ra * rb).sum() / den)
