#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Trellis constant-set (`K0`) variety probe for HI2 v6.2/v7.

Encodes the same tiles with several 24-bit odd constant sets
(``v_mul_u32_u24`` in the decoder, so each set costs nothing per weight),
then reports single-set SQNR and the per-tile pick. A per-tile pick needs a
scalar selector per 256-weight tile in the container, not a new instruction.

Example::

    python experiments/hi2_v6/bench_v62_k0_select.py \
        --model ~/models/LFM3-1.7B/model.safetensors \
        --matrix model.layers.12.self_attn.o_proj.weight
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


def fwht128() -> torch.Tensor:
    h = torch.tensor([[1.0]], dtype=torch.float64)
    for _ in range(7):
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    return (h / math.sqrt(128.0)).to(torch.float32)


def load_tiles(path: str, name: str, n_rows: int, n_chunks: int) -> torch.Tensor:
    h = fwht128()
    with safe_open(path, framework="pt") as f:
        w = f.get_tensor(name).to(torch.float32)
    r, k = w.shape
    if k % 256:
        raise ValueError(f"{name}: K={k} must be a multiple of 256")
    idx = torch.linspace(0, r - 1, n_rows).long()
    rows = w[idx]
    g = torch.Generator().manual_seed(12)
    signs = (torch.randint(0, 2, (k // 128,), generator=g) * 2 - 1).float()
    rows = rows * signs.repeat_interleave(128).unsqueeze(0)
    rows = (rows.reshape(len(idx), k // 128, 128) @ h).reshape(len(idx), k)
    rows = rows / rows.pow(2).mean(1, keepdim=True).sqrt().clamp_min(1e-8)
    chunks = torch.linspace(0, k // 256 - 1, n_chunks).long()
    tiles = torch.stack([rows[:, c * 256 : (c + 1) * 256] for c in chunks], 1)
    return tiles.reshape(-1, 256).contiguous()


def encode(x: torch.Tensor, ks: int, beam: int, k0: tuple[int, ...]):
    B.U24_K0 = k0  # family-0 decoder reads this module constant
    codec = B.SWARCodec(
        f"k{ks}",
        "RDNA2 u24",
        2 * ks / 8.0,
        24,
        ks,
        0,
        0.0,
        0.0,
        7,
        False,
        B._fn_u24_tri,
    )
    _, sigma_c = codec.estimate_mean_std()
    best, best_mse = 1.0, float("inf")
    for g in (0.90, 0.95, 1.00, 1.05, 1.10):
        q, _ = B.encode_v4_beam_viterbi(x[:4], codec, sigma_c / g, min(beam, 64))
        mse = float(((x[:4] - q * (g / sigma_c)) ** 2).mean())
        if mse < best_mse:
            best, best_mse = g, mse
    q, ok = B.encode_v4_beam_viterbi(x, codec, sigma_c / best, beam)
    assert ok
    s = (x * q).sum(1, keepdim=True) / q.pow(2).sum(1, keepdim=True)
    return ((x - q * s) ** 2).mean(1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--matrix", default="model.layers.12.self_attn.o_proj.weight")
    ap.add_argument("--rows", type=int, default=16)
    ap.add_argument("--chunks", type=int, default=2)
    ap.add_argument("--ks", type=int, default=9)
    ap.add_argument("--beam", type=int, default=256)
    ap.add_argument("--sets", type=int, default=4, help="total sets incl. U24_K0")
    ap.add_argument("--out", default="v62_k0_select.json")
    a = ap.parse_args()

    x = load_tiles(a.model, a.matrix, a.rows, a.chunks)
    base = B.U24_K0
    rng = torch.Generator().manual_seed(0)
    sets = [base, B.U24_K1]
    while len(sets) < max(2, a.sets):
        sets.append(
            tuple(int(v) for v in (torch.randint(1, 1 << 24, (4,), generator=rng) | 1))
        )
    sig = float((x * x).mean())
    per_set, rows = [], []
    for i, k0 in enumerate(sets[: a.sets]):
        t0 = time.time()
        mse = encode(x, a.ks, a.beam, k0)
        per_set.append(mse)
        sq = 10 * math.log10(sig / float(mse.mean()))
        rows.append({"set": i, "sqnr": sq, "secs": round(time.time() - t0, 1)})
        print(f"set[{i}] sqnr={sq:.3f} dB ({rows[-1]['secs']}s)", flush=True)
    pick = torch.stack(per_set, 0).min(0).values
    out = {
        "matrix": a.matrix,
        "ks": a.ks,
        "beam": a.beam,
        "sets": rows,
        "per_tile_pick_sqnr": 10 * math.log10(sig / float(pick.mean())),
        "base_sqnr": rows[0]["sqnr"],
    }
    print(
        f"per-tile pick={out['per_tile_pick_sqnr']:.3f} dB "
        f"(base {out['base_sqnr']:.3f}, +{out['per_tile_pick_sqnr'] - out['base_sqnr']:.3f})"
    )
    Path(a.out).write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
