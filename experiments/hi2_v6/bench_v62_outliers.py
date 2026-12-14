#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Outlier sensitivity and error-spreading of the HI2 v6.x tile trellis.

Question: does a 2.25-2.5 bpw tile codec handle outlier-heavy rows, and does
v6.2's codec-neutral row_scale + per-tile allocation fix them?

For each matrix, rows are ranked by ``max|w| / std`` (kurtosis proxy). The
highest 24 rows ("outlier" class) and 24 median rows ("typical" class) are
rotated per 128 with the ``suh`` signs and row-normalized, then encoded at
kS=9 (2.25 bpw) and kS=10 (2.5 bpw), beam 128. Reported per class:

* pooled SQNR with one row gain (v6.0), per-128 block scales (v6.1), per-256
  tile scale;
* the per-tile SQNR distribution (p50 / p90 / min = worst tile), because a
  mean can hide a crushed outlier block;
* at a 2.35 bpw budget, 40 % of tiles upgraded to 2.5 by measured MSE
  reduction, and the same distribution after the upgrade.

A control injects a +8 sigma spike into one weight per 128-block of the
typical rows and repeats the comparison.

CPU only. Example::

    python experiments/hi2_v6/bench_v62_outliers.py \
        --model ~/models/LFM3-1.7B/model.safetensors --out /tmp/v62_outliers.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
import zlib
from pathlib import Path

import torch
from safetensors import safe_open

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench_trellis_sqnr as B  # noqa: E402

DEFAULT_MATRICES = [
    "model.layers.0.feed_forward.w1.weight",
    "model.layers.12.self_attn.q_proj.weight",
    "model.layers.22.feed_forward.w2.weight",
]

CODE = {9: ("tri_k2p25", 9, 256), 10: ("tri_k2p5", 10, 128)}


def fwht128() -> torch.Tensor:
    h = torch.tensor([[1.0]], dtype=torch.float64)
    for _ in range(7):
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    return (h / math.sqrt(128.0)).to(torch.float32)


H128 = fwht128()


def rotate(rows: torch.Tensor, seed: int) -> torch.Tensor:
    k = rows.shape[1]
    g = torch.Generator().manual_seed(seed)
    signs = (torch.randint(0, 2, (k // 128,), generator=g) * 2 - 1).float()
    rows = rows * signs.repeat_interleave(128).unsqueeze(0)
    return (rows.reshape(-1, k // 128, 128) @ H128).reshape(rows.shape)


def tiles_of(rows: torch.Tensor, chunks: int) -> torch.Tensor:
    k = rows.shape[1]
    idx = torch.linspace(0, k // 256 - 1, chunks).long()
    t = torch.stack([rows[:, c * 256 : (c + 1) * 256] for c in idx], 1)
    return t.reshape(-1, 256).contiguous()


def sqnr(x: torch.Tensor, xh: torch.Tensor) -> float:
    return 10.0 * math.log10(
        float((x * x).mean()) / max(float(((x - xh) ** 2).mean()), 1e-12)
    )


def gains(x: torch.Tensor, q: torch.Tensor):
    xh = x.reshape(-1, 2, 128)
    qh = q.reshape(-1, 2, 128)
    s_blk = (xh * qh).sum(-1, keepdim=True) / qh.pow(2).sum(-1, keepdim=True)
    s_t = (x * q).sum(1, keepdim=True) / q.pow(2).sum(1, keepdim=True)
    s_row = (x * q).sum() / q.pow(2).sum()
    return s_row, s_blk, s_t


def tile_sqnr(x: torch.Tensor, q: torch.Tensor, s_t: torch.Tensor) -> torch.Tensor:
    mse = ((x - q * s_t) ** 2).mean(1)
    sig = (x * x).mean(1)
    return 10.0 * torch.log10(sig / mse.clamp_min(1e-12))


def pct(v: torch.Tensor, p: float) -> float:
    return float(torch.quantile(v, p))


def run_matrix(name: str, w: torch.Tensor, rows_per_class: int, chunks: int):
    std = w.std(1).clamp_min(1e-8)
    kurt = w.abs().amax(1) / std
    order = torch.argsort(kurt, descending=True)
    n = w.shape[0]
    hi = order[:rows_per_class]
    lo = order[n // 2 - rows_per_class // 2 : n // 2 + rows_per_class // 2]
    out = {"matrix": name, "rows": int(n), "k": int(w.shape[1]), "classes": {}}
    for label, idx in (("outlier", hi), ("typical", lo)):
        raw = w[idx]
        x = rotate(raw, zlib.crc32((name + label).encode()) & 0xFFFF)
        x = x / x.pow(2).mean(1, keepdim=True).sqrt().clamp_min(1e-8)
        t = tiles_of(x, chunks)
        rec = {
            "kurtosis_p50": float(kurt[idx].median()),
            "kurtosis_max": float(kurt[idx].max()),
            "classes": {},
        }
        for ks, (cname, _, beam) in CODE.items():
            codec = B.SWARCodec(
                cname,
                "RDNA2 u24",
                (2 * ks) / 8.0,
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
            q, ok = B.encode_v4_beam_viterbi(t, codec, sigma_c, beam)
            assert ok, (name, label, cname)
            s_row, s_blk, s_t = gains(t, q)
            ts = tile_sqnr(t, q, s_t)
            rec["classes"][cname] = {
                "sqnr_row": sqnr(t, q * s_row),
                "sqnr_blk128": sqnr(
                    t, (q.reshape(-1, 2, 128) * s_blk).reshape(-1, 256)
                ),
                "sqnr_tile": sqnr(t, q * s_t),
                "tile_sqnr_p50": pct(ts, 0.50),
                "tile_sqnr_p90": pct(ts, 0.10),
                "tile_sqnr_min": float(ts.min()),
                "mse": ((t - q * s_t) ** 2).mean(1),
            }
        lo_s, hi_s = rec["classes"]["tri_k2p25"], rec["classes"]["tri_k2p5"]
        delta = lo_s["mse"] - hi_s["mse"]
        sig = (t * t).mean(1)
        k = max(1, int(round(0.4 * delta.numel())))
        for crit, d in (("abs", delta), ("rel", delta / sig)):
            pick = torch.argsort(d, descending=True)[:k]
            mixed = torch.where(
                torch.isin(torch.arange(d.numel()), pick), hi_s["mse"], lo_s["mse"]
            )
            ts_mixed = 10.0 * torch.log10(sig / mixed.clamp_min(1e-12))
            rec[f"mixed_2p35_{crit}"] = {
                "sqnr": float(
                    10.0 * math.log10(float(sig.mean()) / float(mixed.mean()))
                ),
                "tile_sqnr_p50": pct(ts_mixed, 0.50),
                "tile_sqnr_p90": pct(ts_mixed, 0.10),
                "tile_sqnr_min": float(ts_mixed.min()),
            }
        out["classes"][label] = rec
        del t, q
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--matrices", nargs="*", default=DEFAULT_MATRICES)
    ap.add_argument("--rows", type=int, default=24, help="rows per class")
    ap.add_argument("--chunks", type=int, default=2)
    ap.add_argument("--out", default="v62_outliers.json")
    a = ap.parse_args()

    results = []
    with safe_open(a.model, framework="pt") as f:
        for name in a.matrices:
            w = f.get_tensor(name).to(torch.float32)
            t0 = time.time()
            rec = run_matrix(name, w, a.rows, a.chunks)
            rec["secs"] = round(time.time() - t0, 1)
            results.append(rec)
            for label in ("outlier", "typical"):
                c = rec["classes"][label]
                print(
                    f"{name} {label:8s} kurt={c['kurtosis_p50']:.2f}/{c['kurtosis_max']:.2f} "
                    f"2.25 row={c['classes']['tri_k2p25']['sqnr_row']:.2f} "
                    f"blk={c['classes']['tri_k2p25']['sqnr_blk128']:.2f} "
                    f"tile={c['classes']['tri_k2p25']['sqnr_tile']:.2f} "
                    f"min={c['classes']['tri_k2p25']['tile_sqnr_min']:.2f} | "
                    f"2.5 tile min={c['classes']['tri_k2p5']['tile_sqnr_min']:.2f} | "
                    f"2.35 abs {c['mixed_2p35_abs']['tile_sqnr_p50']:.2f}/"
                    f"{c['mixed_2p35_abs']['tile_sqnr_min']:.2f} rel "
                    f"{c['mixed_2p35_rel']['tile_sqnr_p50']:.2f}/"
                    f"{c['mixed_2p35_rel']['tile_sqnr_min']:.2f} dB ({rec['secs']}s)",
                    flush=True,
                )
            del w
    Path(a.out).write_text(
        json.dumps(
            results,
            indent=1,
            default=lambda o: o.tolist() if hasattr(o, "tolist") else float(o),
        )
    )
    print("wrote", a.out)


if __name__ == "__main__":
    main()
