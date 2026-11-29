# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the hi2 project
"""Empirical bit-width rate-distortion ablation for HI2 v4.0 on Qwen3.5-0.8B (CPU).

Evaluates:
  1. Analytic N(0, 1) Gaussian SNR (dB) for Lloyd-Max vs MSE-optimal symmetric
     uniform grids across 2..8 bits.
  2. Real Qwen3.5-0.8B (186 eligible linear layers, 497.6M weights) rotated with
     1D FWHT-128 across candidate sets {2,4}, {3,4}, {2,3,4}, {2,3,4,8},
     {2,3,4,6,8}, and {2,3,4,5,6,7,8} at modeled budgets 3.0..6.0 bpw.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from statistics import NormalDist

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import regex as re
import torch
from transformers import AutoModelForCausalLM

from hi2.checkpoint import DEFAULT_EXCLUDE, is_eligible
from hi2.encode_v4 import TensorTableV4, allocate_global_v4, encode_rows_v4
from hi2.transform import gauss_levels, rot_1d

DEFAULT_MODEL = (
    "/home/chenco_adm/.cache/huggingface/hub/"
    "models--Qwen--Qwen3.5-0.8B/snapshots/2fc06364715b967f1860aea9cf38778875588b17"
)


def _exact_gaussian_mse(levels: list[float]) -> float:
    """Exact E[(X - Q(X))^2] for X ~ N(0, 1) given ascending reconstruction levels."""
    nd = NormalDist()
    k = len(levels)
    edges = (
        [-math.inf]
        + [0.5 * (levels[i] + levels[i + 1]) for i in range(k - 1)]
        + [math.inf]
    )
    mse = 0.0
    for i, c in enumerate(levels):
        a, b = edges[i], edges[i + 1]
        pa = 0.0 if a == -math.inf else nd.cdf(a)
        pb = 1.0 if b == math.inf else nd.cdf(b)
        fa = 0.0 if a == -math.inf else nd.pdf(a)
        fb = 0.0 if b == math.inf else nd.pdf(b)
        xa = 0.0 if a == -math.inf else a * fa
        xb = 0.0 if b == math.inf else b * fb
        m0 = pb - pa
        m1 = fa - fb
        m2 = m0 + xa - xb
        mse += m2 - 2.0 * c * m1 + (c * c) * m0
    return mse


def _optimal_uniform_delta(nbits: int) -> tuple[float, float]:
    """MSE-optimal symmetric uniform grid spacing on N(0, 1) via golden-section search."""
    k = 1 << nbits

    def mse_of(delta: float) -> float:
        levels = [(i - (k - 1) / 2.0) * delta for i in range(k)]
        return _exact_gaussian_mse(levels)

    lo, hi = 4.0 / k, 16.0 / k
    # Bracket cleanly just in case
    lo = min(lo, 0.01)
    hi = max(hi, 2.5)
    phi = (math.sqrt(5.0) - 1.0) / 2.0
    c = hi - phi * (hi - lo)
    d = lo + phi * (hi - lo)
    fc, fd = mse_of(c), mse_of(d)
    for _ in range(60):
        if fc < fd:
            hi = d
            d, fd = c, fc
            c = hi - phi * (hi - lo)
            fc = mse_of(c)
        else:
            lo = c
            c, fc = d, fd
            d = lo + phi * (hi - lo)
            fd = mse_of(d)
    delta = 0.5 * (lo + hi)
    return delta, mse_of(delta)


def _uniform_row_sse(
    w_rot: torch.Tensor, nbits: int, delta: float, ls_steps: int = 2
) -> torch.Tensor:
    """Fast vectorized zero-LUT symmetric uniform row SSE on 1D FWHT-128 rotated weights."""
    k_levels = 1 << nbits
    half_shift = (k_levels - 1) / 2.0
    wb = w_rot.float()
    sc = torch.sqrt((wb * wb).mean(dim=-1)).clamp_min(1e-30)

    def quant_c(scale: torch.Tensor) -> torch.Tensor:
        step = (scale * delta).clamp_min(1e-30).unsqueeze(-1)
        idx = torch.round(wb / step + half_shift).clamp(0, k_levels - 1)
        return (idx - half_shift) * delta

    c = quant_c(sc)
    best_err = ((sc.unsqueeze(-1) * c - wb) ** 2).sum(dim=-1)
    for _ in range(ls_steps):
        den = (c * c).sum(dim=-1)
        sc_new = torch.where(
            den > 1e-30, (wb * c).sum(dim=-1) / den.clamp_min(1e-30), sc
        )
        c_new = quant_c(sc_new)
        err_new = ((sc_new.unsqueeze(-1) * c_new - wb) ** 2).sum(dim=-1)
        keep = (sc_new > 0) & (err_new < best_err)
        sc = torch.where(keep, sc_new, sc)
        c = torch.where(keep.unsqueeze(-1), c_new, c)
        best_err = torch.where(keep, err_new, best_err)

    sc16 = sc.to(torch.float16).float()
    c_final = quant_c(sc16)
    rec = (sc16.unsqueeze(-1) * c_final).to(torch.float16).float()
    return ((rec - wb) ** 2).sum(dim=-1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, default=Path(DEFAULT_MODEL))
    ap.add_argument(
        "--out",
        type=Path,
        default=Path("experiments/results/bitwidth_ablation_qwen35_08b.json"),
    )
    args = ap.parse_args()

    t0 = time.time()
    gaussian_table = {}
    uniform_deltas = {}
    print("=== N(0, 1) Gaussian Rate-Distortion (Lloyd-Max vs Symmetric Uniform) ===")
    for nb in range(2, 9):
        lm = gauss_levels(nb).tolist()
        lm_mse = _exact_gaussian_mse(lm)
        lm_snr = -10.0 * math.log10(lm_mse)
        delta, u_mse = _optimal_uniform_delta(nb)
        u_snr = -10.0 * math.log10(u_mse)
        uniform_deltas[nb] = delta
        gaussian_table[str(nb)] = {
            "lloyd_max_snr_db": round(lm_snr, 4),
            "lloyd_max_mse": lm_mse,
            "uniform_sym_delta": round(delta, 6),
            "uniform_sym_snr_db": round(u_snr, 4),
            "uniform_sym_mse": u_mse,
            "lm_gain_db": round(lm_snr - u_snr, 4),
        }
        print(
            f"  {nb}b: LM={lm_snr:6.2f} dB  Uni(d={delta:.4f})={u_snr:6.2f} dB  "
            f"(LM gain +{lm_snr - u_snr:.2f} dB)",
            flush=True,
        )

    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32)
    model.eval()
    excl = re.compile(DEFAULT_EXCLUDE + r"|visual|mtp")
    elig = [
        (n, m)
        for n, m in model.named_modules()
        if isinstance(m, torch.nn.Linear)
        and is_eligible(n + ".weight", m.weight.shape, m.weight.dtype, None, excl)
    ]

    all_nb = (2, 3, 4, 5, 6, 7, 8)
    sse_by_tensor: dict[str, dict[int, torch.Tensor]] = {}
    shapes: dict[str, tuple[int, int]] = {}
    energies: dict[str, float] = {}
    total_energy = 0.0
    total_weights = 0

    print(
        f"\nPre-computing 1D FWHT-128 row SSE across {len(elig)} tensors for bits {all_nb}...",
        flush=True,
    )
    with torch.no_grad():
        for n, mod in elig:
            w_rot = rot_1d(mod.weight.detach().float())
            r, k = w_rot.shape
            d1 = torch.ones(k, dtype=torch.float32)
            shapes[n] = (r, k)
            e = float((w_rot**2).sum())
            energies[n] = e
            total_energy += e
            total_weights += r * k
            row_sses = {}
            for nb in all_nb:
                if nb <= 4:
                    row_sses[nb] = encode_rows_v4(w_rot, d1, nb, "gauss_lm").sse
                else:
                    row_sses[nb] = _uniform_row_sse(w_rot, nb, uniform_deltas[nb])
            sse_by_tensor[n] = row_sses
    del model

    sets = {
        "2,4": [2, 4],
        "3,4": [3, 4],
        "2,3,4": [2, 3, 4],
        "2,3,4,8": [2, 3, 4, 8],
        "2,3,4,6,8": [2, 3, 4, 6, 8],
        "2..8": [2, 3, 4, 5, 6, 7, 8],
    }
    budgets = [3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0]
    ablation = []

    print("\n=== Qwen3.5-0.8B 1D FWHT-128 Data-Free Global Allocation ===")
    for bpw in budgets:
        print(f"-- target={bpw:.2f} bpw --", flush=True)
        for label, cands in sets.items():
            tables = [
                TensorTableV4(
                    name=n,
                    shape=shapes[n],
                    sse=torch.stack([sse_by_tensor[n][nb] for nb in cands]),
                    candidates=cands,
                    energy=energies[n],
                    n_tokens=0,
                    codebook="mixed",
                    col_scale=None,
                )
                for n in shapes
            ]
            alloc = allocate_global_v4(tables, target_bpw=bpw)
            tot_sse = 0.0
            for t in tables:
                p = alloc.picks[t.name]
                tot_sse += float(t.sse[p, torch.arange(t.shape[0])].sum())
            rel_mse = tot_sse / total_energy
            snr_db = -10.0 * math.log10(max(rel_mse, 1e-30))
            rec = {
                "target_bpw": bpw,
                "set": label,
                "candidates": cands,
                "achieved_bpw": round(alloc.bpw, 5),
                "feasible": alloc.feasible,
                "rel_mse": rel_mse,
                "snr_db": round(snr_db, 4),
                "frac_by_bits": {
                    str(k): round(v, 4) for k, v in sorted(alloc.frac_by_bits.items())
                },
            }
            ablation.append(rec)
            mix = " ".join(
                f"{k}b:{100 * v:.1f}%"
                for k, v in sorted(alloc.frac_by_bits.items())
                if v >= 0.0005
            )
            flag = "" if alloc.feasible else " [SAT]"
            print(
                f"  {label:10s} bpw={alloc.bpw:.4f}{flag:6s} snr={snr_db:6.2f} dB  "
                f"rel_mse={rel_mse:.5f}  ({mix})",
                flush=True,
            )

    payload = {
        "model": str(args.model),
        "eligible_layers": len(shapes),
        "total_linear_weights": total_weights,
        "gaussian_n01": gaussian_table,
        "ablation": ablation,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2))
    print(f"\nwrote {args.out} in {payload['elapsed_sec']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
