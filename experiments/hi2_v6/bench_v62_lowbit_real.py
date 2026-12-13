#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Deployable SQNR at 2.0-2.5 bpw on real checkpoint weights (HI2 v6.2 study).

Measures, with the CPU beam-Viterbi harness used by ``bench_trellis_sqnr.py``:

* one gain per row (HI2 v6.0), per-128 block scales (v6.1), per-256 tile scale,
* coarse-only ``u24_tri`` at 2.0 / 2.25 / 2.5 bpw vs the 1-bit fine splits,
* per-tile rate allocation of 2.25/2.5 at a 2.35 average.

The weights are rotated per 128-block with a fixed +/-1 sign pattern (the
``suh`` contract) and each row is normalized (``row_scale``). No Hessian/LDLQ
and no QAD: this is a weight-only proxy, not a perplexity measurement.

Example::

    python experiments/hi2_v6/bench_v62_lowbit_real.py \
        --model ~/models/LFM3-1.7B/model.safetensors --out /tmp/v62.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch
from safetensors import safe_open

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench_trellis_sqnr as B  # noqa: E402

DEFAULT_MATRICES = [
    "model.layers.0.feed_forward.w1.weight",
    "model.layers.0.feed_forward.w2.weight",
    "model.layers.12.self_attn.q_proj.weight",
    "model.layers.12.self_attn.o_proj.weight",
    "model.layers.22.feed_forward.w3.weight",
    "model.layers.22.feed_forward.w2.weight",
]

# (name, kS_c, fine_bits, fine_delta, beam) -> bpw = (2*kS_c + 8*fine_bits) / 8
CODECS = [
    ("tri_k2p0", 8, 0, 0.0, 256),
    ("tri_k2p25", 9, 0, 0.0, 256),
    ("tri_k2p5", 10, 0, 0.0, 128),
    ("tri_f1_k2p25", 5, 1, 6.0, 256),
    ("tri_f1_k2p5", 6, 1, 6.0, 128),
]


def fwht128() -> torch.Tensor:
    h = torch.tensor([[1.0]], dtype=torch.float64)
    for _ in range(7):
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    return (h / math.sqrt(128.0)).to(torch.float32)


def load_tiles(path: str, names: list[str], n_rows: int, n_chunks: int):
    h = fwht128()
    out = {}
    with safe_open(path, framework="pt") as f:
        for name in names:
            w = f.get_tensor(name).to(torch.float32)
            r, k = w.shape
            if k % 256:
                raise ValueError(f"{name}: K={k} must be a multiple of 256")
            idx = torch.linspace(0, r - 1, n_rows).long()
            rows = w[idx]
            g = torch.Generator().manual_seed(abs(hash(name)) & 0xFFFF)
            signs = (torch.randint(0, 2, (k // 128,), generator=g) * 2 - 1).float()
            rows = rows * signs.repeat_interleave(128).unsqueeze(0)
            rows = (rows.reshape(len(idx), k // 128, 128) @ h).reshape(len(idx), k)
            rows = rows / rows.pow(2).mean(1, keepdim=True).sqrt().clamp_min(1e-8)
            chunks = torch.linspace(0, k // 256 - 1, n_chunks).long()
            tiles = torch.stack([rows[:, c * 256 : (c + 1) * 256] for c in chunks], 1)
            out[name] = tiles.reshape(-1, 256).contiguous()
    return out


def sqnr(x: torch.Tensor, xhat: torch.Tensor) -> float:
    sig = float((x * x).mean())
    mse = float(((x - xhat) ** 2).mean())
    return 10.0 * math.log10(sig / max(mse, 1e-12))


def tile_mse(x: torch.Tensor, q: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return ((x - q * scale) ** 2).mean(dim=1)


def best_gain(codec, sigma_c: float, x: torch.Tensor, beam: int) -> float:
    pilot = x[: min(4, x.shape[0])]
    best, best_mse = 1.0, float("inf")
    for g in (0.85, 0.90, 0.95, 1.00, 1.05, 1.10, 1.15):
        q, _ = B.encode_v4_beam_viterbi(pilot, codec, sigma_c / g, min(beam, 32))
        mse = float(((pilot - q * (g / sigma_c)) ** 2).mean())
        if mse < best_mse:
            best, best_mse = g, mse
    return best


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="local model.safetensors path")
    ap.add_argument("--matrices", nargs="*", default=DEFAULT_MATRICES)
    ap.add_argument("--rows", type=int, default=16)
    ap.add_argument("--chunks", type=int, default=4, help="256-weight chunks per row")
    ap.add_argument("--out", default="v62_lowbit_real.json")
    a = ap.parse_args()

    data = load_tiles(a.model, a.matrices, a.rows, a.chunks)
    rows = []
    for name, tiles in data.items():
        for cname, ks, fb, delta, beam in CODECS:
            codec = B.SWARCodec(
                cname,
                "RDNA2 u24",
                (2 * ks + 8 * fb) / 8.0,
                24,
                ks,
                fb,
                delta,
                0.0,
                10 if fb else 7,
                False,
                B._fn_u24_tri,
            )
            _, sigma_c = codec.estimate_mean_std()
            t0 = time.time()
            g = best_gain(codec, sigma_c, tiles, beam)
            q, ok = B.encode_v4_beam_viterbi(tiles, codec, sigma_c / g, beam)
            assert ok
            xh = tiles.reshape(-1, 2, 128)
            qh = q.reshape(-1, 2, 128)
            s_blk = (xh * qh).sum(-1, keepdim=True) / qh.pow(2).sum(-1, keepdim=True)
            s_t = (tiles * q).sum(1, keepdim=True) / q.pow(2).sum(1, keepdim=True)
            row = {
                "matrix": name,
                "codec": cname,
                "nominal_bpw": (2 * ks + 8 * fb) / 8.0,
                "beam": beam,
                "gain": g,
                "sqnr_fixed": sqnr(tiles, q * (g / sigma_c)),
                "sqnr_blk128": sqnr(tiles, (qh * s_blk).reshape(-1, 256)),
                "sqnr_tile": sqnr(tiles, q * s_t),
                "mse_tile": tile_mse(tiles, q, s_t).tolist(),
                "secs": round(time.time() - t0, 1),
            }
            rows.append(row)
            print(
                f"{name:44s} {cname:13s} {row['nominal_bpw']:.3f}bpw "
                f"fix={row['sqnr_fixed']:6.2f} blk128={row['sqnr_blk128']:6.2f} "
                f"tile={row['sqnr_tile']:6.2f} dB ({row['secs']}s)",
                flush=True,
            )

    # Per-tile 2.25/2.5 allocation at 2.35 bpw (40% of tiles at kS=10, 2-bit ids).
    by = {(r["matrix"], r["codec"]): r for r in rows}
    alloc = []
    for name, tiles in data.items():
        m9 = torch.tensor(by[(name, "tri_k2p25")]["mse_tile"])
        m10 = torch.tensor(by[(name, "tri_k2p5")]["mse_tile"])
        n = len(m9)
        frac = 0.4
        k = max(1, int(round(frac * n)))
        pick = torch.topk(m9 - m10, k).indices
        keep = torch.ones(n, dtype=torch.bool)
        keep[pick] = False
        m_mix = float(((m9 * keep).sum() + (m10 * ~keep).sum()) / n)
        sig = float((tiles * tiles).mean())
        alloc.append(
            {
                "matrix": name,
                "avg_code_bpw": 2.25 + frac * 0.25,
                "sqnr_alloc": 10 * math.log10(sig / m_mix),
                "sqnr_uniform_2p25": by[(name, "tri_k2p25")]["sqnr_fixed"],
            }
        )
        print(
            f"ALLOC {name:44s} 2.35bpw={alloc[-1]['sqnr_alloc']:6.2f} "
            f"u2.25={alloc[-1]['sqnr_uniform_2p25']:6.2f} dB",
            flush=True,
        )

    Path(a.out).write_text(json.dumps({"rows": rows, "alloc": alloc}, indent=1) + "\n")
    print("wrote", a.out)


if __name__ == "__main__":
    main()
