#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Real LFM3-1.7B weight-tensor SQNR diagnostics for the tri-vs-p3sum matrix.

Reads six fixed LFM3-1.7B checkpoint weight matrices (the same set used by the
v6.2 real-tensor study), samples 128 rows per matrix deterministically, applies
the clean-b2 evaluation rotations/row normalization (rot_in=128 with SEED_COL
signs; rot_out=128 on w2/o_proj/out_proj with SEED_ROW signs; per-row svh
normalization), and runs the exact production codec Viterbi encoder (HIP
Top-128, same library as the LFM3 QAD arms) on every resulting 16x16 tile.

Reported diagnostics per codec:
  - sqnr_mean_db: mean per-tile SQNR (dB), tile = 256 weights
  - sqnr_p1_tile_db: 1st-percentile per-tile SQNR (dB)
  - error_kurtosis: excess kurtosis of normalized rotated-domain error
    (recon - target) over all sampled tiles
  - coordinate_spread: max/min RMSE ratio across the 4 coordinate lanes
    (flat tile index % 4, matching the Viterbi step's 4-lane coordinate)
  - lane_rmse: the four per-lane RMSEs

These are weight-only codec diagnostics on real model tensors, not synthetic
SQNR, and not QAD metrics.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import socket
import sys
from pathlib import Path

import torch
from safetensors import safe_open

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
if "/home/chenco_adm/w4a8_runs/hi2v6-lfm3" not in sys.path:
    sys.path.insert(0, "/home/chenco_adm/w4a8_runs/hi2v6-lfm3")

import eval_lfm3_partb_a8_qad as pb
import eval_lfm3_v5_vs_v6 as base
import eval_lfm3_tri_p3sum_matrix as M

DEFAULT_SAFETENSORS = (
    "/home/chenco_adm/.cache/huggingface/hub/models--LiquidAI--LFM3-1.7B/"
    "snapshots/f382538cba9c99c6706a608e91c567c7b530b751/model.safetensors"
)
DEFAULT_OUT = "/home/chenco_adm/w4a8_runs/hi2v6-lfm3/tri_p3sum_matrix/sqnr_diag.json"
MATRICES = [
    "model.layers.0.feed_forward.w1.weight",
    "model.layers.0.feed_forward.w2.weight",
    "model.layers.12.self_attn.q_proj.weight",
    "model.layers.12.self_attn.o_proj.weight",
    "model.layers.22.feed_forward.w3.weight",
    "model.layers.22.feed_forward.w2.weight",
]
ROT_OUT_PROJS = ("w2", "o_proj", "out_proj")


def proj_name(tensor_name: str) -> str:
    return tensor_name.split(".")[-2]


def build_tiles(W_rot: torch.Tensor) -> torch.Tensor:
    R, K = W_rot.shape
    assert R % 16 == 0 and K % 16 == 0
    return (
        W_rot.reshape(R // 16, 16, K // 16, 16)
        .permute(0, 2, 1, 3)
        .reshape(-1, 256)
        .contiguous()
    )


def excess_kurtosis(x: torch.Tensor) -> float:
    x64 = x.to(torch.float64)
    m = x64.mean()
    d = x64 - m
    var = (d * d).mean()
    m4 = (d.pow(4)).mean()
    return float((m4 / var.clamp_min(1e-30).pow(2) - 3.0).item())


def prepare_matrix_tiles(safetensors: str, name: str, n_rows: int, h128: torch.Tensor, dev: torch.device):
    with safe_open(safetensors, framework="pt") as f:
        w = f.get_tensor(name).to(torch.float32)
    r, k = w.shape
    assert k % 128 == 0, (name, k)
    assert r >= n_rows and n_rows % 128 == 0
    # Use one contiguous, 128-row-aligned block from the middle of each matrix so
    # rot_out=128 and its SEED_ROW signs match the evaluator's production blocks.
    row0 = (((r // 128) // 2) * 128) if n_rows == 128 else 0
    idx = torch.arange(row0, row0 + n_rows)
    rows = w[idx].to(dev)
    svh = rows.std(dim=1).clamp_min(1e-6)
    rows_n = rows / svh[:, None]
    d_in = base.rademacher_signs(base.SEED_COL, k, dev)
    W_rot = pb.rot_right_blk(rows_n, d_in, h128, None)
    rot_out = 1
    if proj_name(name) in ROT_OUT_PROJS:
        d_out = base.rademacher_signs(base.SEED_ROW, r, dev)[row0 : row0 + n_rows].contiguous()
        W_rot = base.rot_left_128(W_rot, d_out, h128)
        rot_out = 128
    tiles = build_tiles(W_rot)
    return {
        "name": name,
        "shape": [r, k],
        "selected_rows": n_rows,
        "rot_out": rot_out,
        "tiles": tiles,
        "n_tiles": int(tiles.shape[0]),
    }


def best_gain_for_matrix(lib, codec_id: int, sigma: float, spec: dict, tiles: torch.Tensor, dev: torch.device):
    g_prior = float(spec["default_g"])
    cand_g = [g_prior * f for f in (0.85, 0.93, 1.00, 1.07, 1.15)]
    n_probe = min(32, int(tiles.shape[0]))
    probe = tiles[:n_probe].contiguous()
    q_buf = torch.empty((n_probe, 256), dtype=torch.int8, device=dev)
    stream = torch.cuda.current_stream().cuda_stream
    best_g, best_mse = g_prior, float("inf")
    for g in cand_g:
        tgt = (probe * (sigma / g)).contiguous()
        rc = lib.hi2v6_viterbi_encode(codec_id, tgt.data_ptr(), q_buf.data_ptr(), None, n_probe, stream)
        assert rc == 0, f"probe encode failed codec={codec_id} rc={rc}"
        recon = q_buf.to(torch.float32) * (g / sigma)
        mse = float(((probe - recon) ** 2).mean().item())
        if mse < best_mse:
            best_g, best_mse = g, mse
    return best_g


def codec_diagnostics(
    lib,
    codec_id: int,
    spec: dict,
    matrices: list[dict],
    dev: torch.device,
) -> dict:
    sigma = M.estimate_sigma(spec) if spec["fam"] != "plain8" else None
    sqnr_vals: list[torch.Tensor] = []
    stream = torch.cuda.current_stream().cuda_stream
    e1 = e2 = e3 = e4 = 0.0
    lane_ss = [0.0, 0.0, 0.0, 0.0]
    lane_n = 0
    n_elem = 0
    per_matrix = []
    for mat in matrices:
        tiles = mat["tiles"]
        n_tiles = int(tiles.shape[0])
        info = {"n_tiles": n_tiles}
        if spec["fam"] == "plain8":
            # Diagnostic plain8: one clip-swept scale per 16-row strip in rotated
            # normalized space. Tiles are ordered rt*n_kt + kt by build_tiles.
            n_kt = mat["shape"][1] // 16
            n_rt = mat["selected_rows"] // 16
            t_resh = tiles.reshape(n_rt, n_kt, 256)
            amax_strip = t_resh.abs().amax(dim=(1, 2)).clamp_min(1e-12)  # [n_rt]
            best_s = None
            best_mse = float("inf")
            for c in (0.75, 0.80, 0.85, 0.90, 0.93, 0.95, 0.97, 0.99, 1.00):
                s_strip = (amax_strip * c / 127.0)
                s_tiles = s_strip[:, None].expand(n_rt, n_kt).reshape(-1, 1)
                q = torch.clamp(torch.round(tiles / s_tiles), -127.0, 127.0)
                rc_t = q * s_tiles
                mse = float(((tiles - rc_t) ** 2).mean().item())
                if mse < best_mse:
                    best_mse, best_s = mse, s_strip
            s_tiles = best_s[:, None].expand(n_rt, n_kt).reshape(-1, 1)
            q = torch.clamp(torch.round(tiles / s_tiles), -127.0, 127.0)
            recon = q * s_tiles
            info["best_g"] = None
            info["plain8_strip_scale_mean"] = float(best_s.mean().item())
        else:
            best_g = best_gain_for_matrix(lib, codec_id, float(sigma), spec, tiles, dev)
            tgt = (tiles * (float(sigma) / best_g)).contiguous()
            q = torch.empty((n_tiles, 256), dtype=torch.int8, device=dev)
            rc = lib.hi2v6_viterbi_encode(codec_id, tgt.data_ptr(), q.data_ptr(), None, n_tiles, stream)
            assert rc == 0, f"encode failed codec={codec_id} rc={rc}"
            recon = q.to(torch.float32) * (best_g / float(sigma))
            info["best_g"] = best_g
            info["sigma_c"] = float(sigma)

        err = recon - tiles
        sig_t = tiles.pow(2).sum(dim=1).clamp_min(1e-30)
        mse_t = err.pow(2).sum(dim=1).clamp_min(1e-30)
        sq_t = 10.0 * torch.log10(sig_t / mse_t)
        sqnr_vals.append(sq_t.cpu())
        e64 = err.to(torch.float64)
        e1 += float(e64.sum().item())
        e2 += float((e64 * e64).sum().item())
        e3 += float((e64.pow(3)).sum().item())
        e4 += float((e64.pow(4)).sum().item())
        n_elem += int(e64.numel())
        # coordinate lane: flat element index % 4
        err_lanes = err.reshape(-1, 4)
        for v in range(4):
            lane_ss[v] += float((err_lanes[:, v].to(torch.float64) ** 2).sum().item())
        lane_n += int(err_lanes.shape[0])
        info["sqnr_mean_db"] = round(float(sq_t.mean().item()), 4)
        info["sqnr_p1_tile_db"] = round(float(torch.quantile(sq_t.float(), 0.01).item()), 4)
        per_matrix.append(info)

    all_sq = torch.cat(sqnr_vals)
    mean_err = e1 / max(n_elem, 1)
    # central moments
    # raw moments about zero -> central
    ex1 = e1 / n_elem
    ex2 = e2 / n_elem
    ex3 = e3 / n_elem
    ex4 = e4 / n_elem
    var = ex2 - ex1 * ex1
    mu3 = ex3 - 3 * ex1 * ex2 + 2 * ex1**3
    mu4 = ex4 - 4 * ex1 * ex3 + 6 * ex1**2 * ex2 - 3 * ex1**4
    kurt = mu4 / max(var * var, 1e-30) - 3.0
    lane_rmse = [math.sqrt(lane_ss[v] / max(lane_n, 1)) for v in range(4)]
    min_rmse = max(min(lane_rmse), 1e-30)
    coord_spread = max(lane_rmse) / min_rmse
    return {
        "sqnr_mean_db": round(float(all_sq.mean().item()), 4),
        "sqnr_p1_tile_db": round(float(torch.quantile(all_sq, 0.01).item()), 4),
        "error_kurtosis": round(float(kurt), 4),
        "coordinate_spread": round(float(coord_spread), 4),
        "lane_rmse": [round(x, 5) for x in lane_rmse],
        "n_tiles": int(all_sq.numel()),
        "err_std": round(math.sqrt(max(var, 0.0)), 5),
        "per_matrix": per_matrix,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--safetensors", default=DEFAULT_SAFETENSORS)
    parser.add_argument("--out", default=DEFAULT_OUT)
    parser.add_argument("--n-rows", type=int, default=128)
    parser.add_argument("--lib", default=str(M.DEFAULT_LIB))
    parser.add_argument("--codecs", nargs="*", default=[])
    args = parser.parse_args()

    dev = torch.device("cuda:0")
    h128 = pb.build_h_blk(128, dev, torch.float32)
    lib = M.load_matrix_lib(Path(args.lib))

    matrices = [prepare_matrix_tiles(args.safetensors, name, args.n_rows, h128, dev) for name in MATRICES]
    names = args.codecs if args.codecs else [str(s["name"]) for s in M.MATRIX_CODECS.values()]
    by_name = {str(s["name"]): (cid, s) for cid, s in M.MATRIX_CODECS.items()}
    out: dict[str, object] = {
        "method": "real LFM3-1.7B weight-tensor codec SQNR diagnostic (weight-only, no Hessian/QAD)",
        "matrices": [m["name"] for m in matrices],
        "selected_rows_per_matrix": args.n_rows,
        "tile": "16x16 (256 weights) in rotated normalized space",
        "rot_in": 128,
        "rot_out_projs": list(ROT_OUT_PROJS),
        "sqnr_definition": "mean and 1st-percentile (p01) of per-tile 10*log10(sum(target^2)/sum((recon-target)^2))",
        "error_kurtosis_definition": "excess kurtosis of recon-target in normalized rotated tile space",
        "coordinate_spread_definition": "max/min RMSE ratio across the 4 flat tile coordinate lanes (index%4)",
        "codecs": {},
    }
    for name in names:
        if name not in by_name:
            raise SystemExit(f"unknown codec name {name}")
        cid, spec = by_name[name]
        print(f"[sqnr] codec={name} id={cid} ...", flush=True)
        d = codec_diagnostics(lib, cid, spec, matrices, dev)
        d["codec_id"] = cid
        d["family"] = spec["family"]
        d["bpw"] = spec["bpw"]
        d["mode"] = "measurement-only" if spec.get("measurement_only") else "registry"
        out["codecs"][name] = d
        print(
            f"[sqnr] {name:24s} mean={d['sqnr_mean_db']:7.3f} p01={d['sqnr_p1_tile_db']:7.3f} "
            f"kurt={d['error_kurtosis']:7.3f} spread={d['coordinate_spread']:.4f}",
            flush=True,
        )
    out["meta"] = {
        "host": socket.gethostname(),
        "gpu_physical_indices": os.environ.get("HIP_VISIBLE_DEVICES", ""),
        "python_executable": sys.executable,
        "torch_version": torch.__version__,
        "torch_hip_version": torch.version.hip,
        "lib_path": args.lib,
        "lib_sha256": hashlib.sha256(Path(args.lib).read_bytes()).hexdigest(),
        "safetensors": args.safetensors,
        "argv": sys.argv,
        "command_line": " ".join([sys.executable] + sys.argv),
    }
    Path(args.out).write_text(json.dumps(out, indent=2) + "\n")
    print(f"[sqnr] wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
