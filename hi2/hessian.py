# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the hi2 project
"""Hessian second-moment accumulators and Cholesky inverse factor for GPTQ."""

import torch

BLOCK_COLUMNS = 128  # lazy-update block of GPTQ


def _safe(step: torch.Tensor) -> torch.Tensor:
    return torch.where(step == 0, torch.ones_like(step), step)


class HessianStats:
    """Full second moment ``sum x x^T`` of a Linear's input (default fp32, ``[K, K]``)."""

    def __init__(self, k: int, device="cpu", dtype: torch.dtype = torch.float32):
        self.k = k
        self.S = torch.zeros(k, k, dtype=dtype, device=device)
        self.n = 0

    @torch.no_grad()
    def update(self, x: torch.Tensor, chunk: int = 4096) -> None:
        x = x.reshape(-1, self.k)
        for s in range(0, x.shape[0], chunk):
            # Compute xc.T @ xc on x's device (GPU) before converting [K, K] to S's dtype/device.
            xc = x[s : s + chunk].to(dtype=torch.float32)
            prod = xc.T @ xc
            self.S += prod.to(self.S.device, dtype=self.S.dtype)
        self.n += x.shape[0]

    def merge(self, other: "HessianStats") -> None:
        self.S += other.S.to(self.S.device)
        self.n += other.n

    def mean(self) -> torch.Tensor:
        return self.S / max(self.n, 1)


def inverse_factor(hs: torch.Tensor, damp: float = 0.01) -> torch.Tensor:
    """Upper Cholesky factor ``U`` of ``(Hs + damp * mean(diag) I)^-1``; the damping
    is raised tenfold (up to five times) if the factorisation fails."""
    k = hs.shape[0]
    mean = hs.diagonal().mean().clamp_min(1e-12)
    eye = torch.eye(k, dtype=hs.dtype, device=hs.device)
    last = None
    for attempt in range(6):
        h = hs + (damp * mean * 10**attempt) * eye
        try:
            chol = torch.linalg.cholesky(h)
            hinv = torch.cholesky_inverse(chol)
            return torch.linalg.cholesky(0.5 * (hinv + hinv.T), upper=True)
        except RuntimeError as e:  # not positive definite
            last = e
    raise RuntimeError(f"Hessian is not factorisable even with heavy damping: {last}")
