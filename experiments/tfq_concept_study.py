# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the hi2 project
"""CPU concept study for HI2-v4 (TFQ concepts on real Inkling-2-Mini weights).

Measures:
  Part A: Kurtosis collapse (raw, had16, 1D FWHT-128, 2D FWHT-128) and
          matched-bpw reconstruction error (relative Frobenius / SNR) across
          30 real Inkling-2-Mini expert slices (NVFP4 + MXFP8, hot + cold).
  Part B: 24-layer data-free MoE expert ranking validation (router L2 + scale
          energy) against calibrated routing counts and bpw in hi2_report.json.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch

from hi2.datafree import allocate, expert_scores, router_norms, scale_energy, spearman
from hi2.encode import encode_rows
from hi2.format import GROUP, fwht_groups
from hi2.inkling_source import InklingSource, e4m3_to_float32, ue8m0_to_float32
from hi2.transform import (
    TILE,
    block_rms,
    gauss_levels,
    kurtosis,
    quantize_tile_gauss,
    rot_1d,
    rot_2d,
)

STUDY_LAYERS = (0, 12, 19, 20, 23)
SLICE_ROWS = 256
# Max's MSE-optimal uniform symmetric step sizes for N(0, 1) at 2, 3, 4 bits.
UNIFORM_DELTA = {2: 0.9957, 3: 0.5860, 4: 0.3352}


def _summary_stats(vals: list[float]) -> dict[str, float]:
    t = torch.tensor(vals, dtype=torch.float64)
    return {
        "count": len(vals),
        "mean": float(t.mean()),
        "median": float(t.median()),
        "p95": float(torch.quantile(t, 0.95)),
        "max": float(t.max()),
        "min": float(t.min()),
    }


def _tile_kurtoses(mat: torch.Tensor) -> list[float]:
    rows, cols = mat.shape
    rt, ct = rows // TILE, cols // TILE
    tiles = mat.reshape(rt, TILE, ct, TILE).permute(0, 2, 1, 3).reshape(-1, TILE, TILE)
    return [kurtosis(tiles[i]) for i in range(tiles.shape[0])]


def _quantize_tile_gauss_fp16_scale(
    w_rot: torch.Tensor, bits: int, polish_scale: bool
) -> torch.Tensor:
    """Run ``quantize_tile_gauss`` and round the per-tile scale to fp16 for realistic error."""
    _, sc = quantize_tile_gauss(w_rot, bits=bits, polish_scale=polish_scale)
    sc16 = sc.to(torch.float16).to(torch.float64)
    spread = sc16.repeat_interleave(TILE, -2).repeat_interleave(TILE, -1)
    levels = gauss_levels(bits)
    bounds = (levels[:-1] + levels[1:]) / 2.0
    idx = torch.bucketize(w_rot.to(torch.float64) / spread.clamp_min(1e-30), bounds)
    return levels[idx] * spread


def _quantize_tile_uniform_sym(w_rot: torch.Tensor, bits: int) -> torch.Tensor:
    """Zero-LUT symmetric uniform scalar quantizer per 128x128 tile (fp16 RMS scale)."""
    sc16 = block_rms(w_rot).to(torch.float16).to(torch.float64)
    spread = sc16.repeat_interleave(TILE, -2).repeat_interleave(TILE, -1)
    delta = UNIFORM_DELTA[bits]
    step = spread * delta
    half_levels = 1 << (bits - 1)
    q = torch.round(w_rot.to(torch.float64) / step.clamp_min(1e-30) - 0.5) + 0.5
    q = q.clamp(-half_levels + 0.5, half_levels - 0.5)
    return q * step


def _quantize_row_gauss_fp16_scale(w_rot: torch.Tensor, bits: int) -> torch.Tensor:
    """Per-row fp16 RMS scale + Gaussian Lloyd-Max (for 1D FWHT-128 without unrot_output)."""
    wf = w_rot.to(torch.float64)
    sc16 = (
        wf.pow(2).mean(dim=-1, keepdim=True).sqrt().to(torch.float16).to(torch.float64)
    )
    levels = gauss_levels(bits)
    bounds = (levels[:-1] + levels[1:]) / 2.0
    idx = torch.bucketize(wf / sc16.clamp_min(1e-30), bounds)
    return levels[idx] * sc16


def _quantize_strip128_gauss_fp16_scale(w_rot: torch.Tensor, bits: int) -> torch.Tensor:
    """Per-128-col-strip fp16 RMS scale + Gaussian Lloyd-Max (for 1D FWHT-128)."""
    rows, cols = w_rot.shape
    wf = w_rot.to(torch.float64).reshape(rows, cols // TILE, TILE)
    sc16 = (
        wf.pow(2).mean(dim=-1, keepdim=True).sqrt().to(torch.float16).to(torch.float64)
    )
    levels = gauss_levels(bits)
    bounds = (levels[:-1] + levels[1:]) / 2.0
    idx = torch.bucketize(wf / sc16.clamp_min(1e-30), bounds)
    return (levels[idx] * sc16).reshape(rows, cols)


def _select_hot_cold_experts(
    report: dict, layers: tuple[int, ...]
) -> dict[int, tuple[int, int]]:
    tensors = report["tensors"]
    out: dict[int, tuple[int, int]] = {}
    for layer in layers:
        counts: list[tuple[int, int]] = []
        prefix = f"model.language_model.layers.{layer}.mlp.experts."
        for e in range(128):
            entry = tensors[f"{prefix}{e}.down_proj.weight"]
            counts.append((int(entry["n_tokens"]), e))
        counts.sort()
        out[layer] = (counts[-1][1], counts[0][1])  # (hot, cold)
    return out


def run_part_a(src: InklingSource, report: dict) -> dict:
    picks = _select_hot_cold_experts(report, STUDY_LAYERS)
    kurt_buckets: dict[str, dict[str, list[float]]] = {
        tag: {
            "all": [],
            "nvfp4": [],
            "mxfp8": [],
            "gate_proj": [],
            "up_proj": [],
            "down_proj": [],
        }
        for tag in ("raw", "had16", "fwht128_1d", "fwht128_2d")
    }

    scheme_records: dict[str, list[dict[str, float]]] = {}

    def record(name: str, sse: float, norm2: float, bpw: float, k_dim: int) -> None:
        rel = math.sqrt(sse / norm2)
        scheme_records.setdefault(name, []).append(
            {"sse": sse, "norm2": norm2, "rel_frob": rel, "bpw": bpw, "k": k_dim}
        )

    orthogonality_check_max_diff = 0.0

    for layer in STUDY_LAYERS:
        fmt = src.expert_format(layer)
        hot_e, cold_e = picks[layer]
        for role_tag, expert_idx in (("hot", hot_e), ("cold", cold_e)):
            gate, up, down = src.expert(layer, expert_idx)
            for proj_name, mat in (
                ("gate_proj", gate),
                ("up_proj", up),
                ("down_proj", down),
            ):
                w = mat[:SLICE_ROWS, :].contiguous()
                r, k = w.shape
                w64 = w.double()
                norm2 = float((w64 * w64).sum())
                flags = torch.ones(k // GROUP, dtype=torch.uint8)
                d_ones = torch.ones(k, dtype=torch.float32)

                w_h16 = fwht_groups(w, flags)
                w_1d = rot_1d(w)
                w_2d = rot_2d(w)

                # Verify orthogonality identity on each slice: ||rot(deq) - rot(w)|| == ||unrot(deq) - w||
                if (
                    layer == STUDY_LAYERS[0]
                    and role_tag == "hot"
                    and proj_name == "gate_proj"
                ):
                    from hi2.transform import rot_activation, unrot_output

                    x_probe = torch.randn(
                        2,
                        k,
                        dtype=torch.float64,
                        generator=torch.Generator().manual_seed(42),
                    )
                    y_ref = x_probe @ w64.T
                    y_2d = unrot_output(rot_activation(x_probe) @ w_2d.double().T)
                    y_1d = rot_activation(x_probe) @ w_1d.double().T
                    orthogonality_check_max_diff = max(
                        float((y_2d - y_ref).abs().max() / y_ref.abs().max()),
                        float((y_1d - y_ref).abs().max() / y_ref.abs().max()),
                    )

                for tag, tensor_t in (
                    ("raw", w),
                    ("had16", w_h16),
                    ("fwht128_1d", w_1d),
                    ("fwht128_2d", w_2d),
                ):
                    ks = _tile_kurtoses(tensor_t)
                    kurt_buckets[tag]["all"].extend(ks)
                    kurt_buckets[tag][fmt].extend(ks)
                    kurt_buckets[tag][proj_name].extend(ks)

                # 1) HI2 v3.2 baseline (had16 + encode_rows)
                for nbits in (2, 4):
                    for bs in (16, 32, 64, 128):
                        enc = encode_rows(w_h16, d_ones, nbits, bs, "normal")
                        bpw = nbits + 16.0 / bs + 48.0 / k + 1.0 / (r * k)
                        record(
                            f"hi2_had16_b{nbits}_B{bs}",
                            float(enc.sse.sum()),
                            norm2,
                            bpw,
                            k,
                        )

                # 2) 1D FWHT-128 + HI2 affine ladder
                for nbits in (2, 4):
                    for bs in (64, 128):
                        enc = encode_rows(w_1d, d_ones, nbits, bs, "normal")
                        bpw = nbits + 16.0 / bs + 48.0 / k + 1.0 / (r * k)
                        record(
                            f"fwht1d_ladder_b{nbits}_B{bs}",
                            float(enc.sse.sum()),
                            norm2,
                            bpw,
                            k,
                        )

                # 3) 2D FWHT-128 + HI2 affine ladder
                for nbits in (2, 4):
                    for bs in (16, 32, 64, 128):
                        enc = encode_rows(w_2d, d_ones, nbits, bs, "normal")
                        bpw = nbits + 16.0 / bs + 48.0 / k + 1.0 / (r * k)
                        record(
                            f"fwht2d_ladder_b{nbits}_B{bs}",
                            float(enc.sse.sum()),
                            norm2,
                            bpw,
                            k,
                        )

                # 4) 2D FWHT-128 + per-128x128-tile fp16 scale (+16/16384 = 0.0009765625 bpw)
                w_2d64 = w_2d.double()
                tile_meta = 16.0 / (TILE * TILE)
                for bits in (2, 3, 4):
                    deq_lm = _quantize_tile_gauss_fp16_scale(
                        w_2d64, bits, polish_scale=False
                    )
                    sse_lm = float((deq_lm - w_2d64).pow(2).sum())
                    record(
                        f"fwht2d_tile_lm_b{bits}", sse_lm, norm2, bits + tile_meta, k
                    )

                    deq_pol = _quantize_tile_gauss_fp16_scale(
                        w_2d64, bits, polish_scale=True
                    )
                    sse_pol = float((deq_pol - w_2d64).pow(2).sum())
                    record(
                        f"fwht2d_tile_lm_pol_b{bits}",
                        sse_pol,
                        norm2,
                        bits + tile_meta,
                        k,
                    )

                    deq_uni = _quantize_tile_uniform_sym(w_2d64, bits)
                    sse_uni = float((deq_uni - w_2d64).pow(2).sum())
                    record(
                        f"fwht2d_tile_unisym_b{bits}",
                        sse_uni,
                        norm2,
                        bits + tile_meta,
                        k,
                    )

                # 5) 1D FWHT-128 + per-row / per-128-strip fp16 scale + Lloyd-Max
                w_1d64 = w_1d.double()
                for bits in (2, 3, 4):
                    deq_row = _quantize_row_gauss_fp16_scale(w_1d64, bits)
                    sse_row = float((deq_row - w_1d64).pow(2).sum())
                    record(f"fwht1d_row_lm_b{bits}", sse_row, norm2, bits + 16.0 / k, k)

                    deq_strip = _quantize_strip128_gauss_fp16_scale(w_1d64, bits)
                    sse_strip = float((deq_strip - w_1d64).pow(2).sum())
                    record(
                        f"fwht1d_strip128_lm_b{bits}",
                        sse_strip,
                        norm2,
                        bits + 16.0 / TILE,
                        k,
                    )

    kurt_summary = {
        tag: {bucket: _summary_stats(vals) for bucket, vals in buckets.items()}
        for tag, buckets in kurt_buckets.items()
    }

    scheme_summary = {}
    for name, recs in scheme_records.items():
        tot_sse = sum(x["sse"] for x in recs)
        tot_norm2 = sum(x["norm2"] for x in recs)
        glob_rel = math.sqrt(tot_sse / tot_norm2)
        rels = [x["rel_frob"] for x in recs]
        bpws = [x["bpw"] for x in recs]
        scheme_summary[name] = {
            "mean_bpw": sum(bpws) / len(bpws),
            "global_rel_frob": glob_rel,
            "global_snr_db": 20.0 * math.log10(1.0 / glob_rel),
            "mean_rel_frob": sum(rels) / len(rels),
            "median_rel_frob": float(torch.tensor(rels).median()),
            "max_rel_frob": max(rels),
            "tot_sse": tot_sse,
            "tot_norm2": tot_norm2,
        }

    def mix(name_lo: str, name_hi: str, target_bpw: float, per: str = "row") -> dict:
        lo_recs = scheme_records[name_lo]
        hi_recs = scheme_records[name_hi]
        tot_sse = 0.0
        tot_norm2 = 0.0
        bpw_sum = 0.0
        f_hi_list = []
        for a, b in zip(lo_recs, hi_recs):
            row_flag_overhead = (
                (1.0 / a["k"]) if per == "row" else (1.0 / (TILE * TILE))
            )
            ba = a["bpw"] + row_flag_overhead
            bb = b["bpw"] + row_flag_overhead
            f_hi = max(0.0, min(1.0, (target_bpw - ba) / (bb - ba)))
            f_hi_list.append(f_hi)
            tot_sse += (1.0 - f_hi) * a["sse"] + f_hi * b["sse"]
            tot_norm2 += a["norm2"]
            bpw_sum += (1.0 - f_hi) * ba + f_hi * bb
        glob_rel = math.sqrt(tot_sse / tot_norm2)
        return {
            "target_bpw": target_bpw,
            "actual_mean_bpw": bpw_sum / len(lo_recs),
            "mean_frac_hi": sum(f_hi_list) / len(f_hi_list),
            "global_rel_frob": glob_rel,
            "global_snr_db": 20.0 * math.log10(1.0 / glob_rel),
        }

    matched_bpw = {
        "3.03_bpw": {
            "hi2_v32_b2_B16": scheme_summary["hi2_had16_b2_B16"],
            "fwht2d_ladder_b2_B16": scheme_summary["fwht2d_ladder_b2_B16"],
            "fwht2d_tile_lm_b3": scheme_summary["fwht2d_tile_lm_b3"],
            "fwht2d_tile_lm_pol_b3": scheme_summary["fwht2d_tile_lm_pol_b3"],
            "fwht2d_tile_unisym_b3": scheme_summary["fwht2d_tile_unisym_b3"],
            "fwht2d_tile_lm_pol_mix24": mix(
                "fwht2d_tile_lm_pol_b2", "fwht2d_tile_lm_pol_b4", 3.001, "tile"
            ),
            "fwht1d_row_lm_b3": scheme_summary["fwht1d_row_lm_b3"],
        },
        "3.50_bpw": {
            "hi2_v32_mix_B64": mix("hi2_had16_b2_B64", "hi2_had16_b4_B64", 3.50, "row"),
            "fwht2d_ladder_mix_B64": mix(
                "fwht2d_ladder_b2_B64", "fwht2d_ladder_b4_B64", 3.50, "row"
            ),
            "fwht2d_ladder_mix_B128": mix(
                "fwht2d_ladder_b2_B128", "fwht2d_ladder_b4_B128", 3.50, "row"
            ),
            "fwht1d_ladder_mix_B128": mix(
                "fwht1d_ladder_b2_B128", "fwht1d_ladder_b4_B128", 3.50, "row"
            ),
            "fwht2d_tile_lm_pol_mix24": mix(
                "fwht2d_tile_lm_pol_b2", "fwht2d_tile_lm_pol_b4", 3.50, "tile"
            ),
            "fwht2d_tile_lm_pol_mix34": mix(
                "fwht2d_tile_lm_pol_b3", "fwht2d_tile_lm_pol_b4", 3.501, "tile"
            ),
            "fwht2d_tile_unisym_mix34": mix(
                "fwht2d_tile_unisym_b3", "fwht2d_tile_unisym_b4", 3.501, "tile"
            ),
            "fwht1d_row_lm_mix24": mix(
                "fwht1d_row_lm_b2", "fwht1d_row_lm_b4", 3.50, "row"
            ),
            "fwht1d_strip128_lm_mix24": mix(
                "fwht1d_strip128_lm_b2", "fwht1d_strip128_lm_b4", 3.50, "row"
            ),
        },
        "4.00_bpw": {
            "hi2_v32_mix_B64": mix(
                "hi2_had16_b2_B64", "hi2_had16_b4_B64", 4.001, "row"
            ),
            "fwht2d_ladder_mix_B128": mix(
                "fwht2d_ladder_b2_B128", "fwht2d_ladder_b4_B128", 4.001, "row"
            ),
            "fwht1d_ladder_mix_B128": mix(
                "fwht1d_ladder_b2_B128", "fwht1d_ladder_b4_B128", 4.001, "row"
            ),
            "fwht2d_tile_lm_b4": scheme_summary["fwht2d_tile_lm_b4"],
            "fwht2d_tile_lm_pol_b4": scheme_summary["fwht2d_tile_lm_pol_b4"],
            "fwht2d_tile_unisym_b4": scheme_summary["fwht2d_tile_unisym_b4"],
            "fwht1d_row_lm_b4": scheme_summary["fwht1d_row_lm_b4"],
            "fwht1d_strip128_lm_b4": scheme_summary["fwht1d_strip128_lm_b4"],
        },
        "4.28_vs_4.00": {
            "hi2_v32_b4_B64": scheme_summary["hi2_had16_b4_B64"],
            "fwht2d_tile_lm_pol_b4": scheme_summary["fwht2d_tile_lm_pol_b4"],
            "fwht2d_tile_unisym_b4": scheme_summary["fwht2d_tile_unisym_b4"],
            "fwht1d_row_lm_b4": scheme_summary["fwht1d_row_lm_b4"],
        },
    }

    return {
        "slices": len(STUDY_LAYERS) * 2 * 3,
        "tiles_128x128": len(kurt_buckets["raw"]["all"]),
        "slice_rows": SLICE_ROWS,
        "layers": list(STUDY_LAYERS),
        "selected_experts": {
            str(k): {"hot": v[0], "cold": v[1]} for k, v in picks.items()
        },
        "orthogonality_check_rel_diff": orthogonality_check_max_diff,
        "kurtosis": kurt_summary,
        "schemes": scheme_summary,
        "matched_bpw": matched_bpw,
    }


def run_part_b(src: InklingSource, report: dict) -> dict:
    tensors = report["tensors"]
    per_layer = []
    int4_frac_target = 0.58

    for layer in range(src.num_layers):
        fmt = src.expert_format(layer)
        router_w = src.tensor(f"model.llm.layers.{layer}.mlp.gate.weight").float()
        r_norms = router_norms(router_w)

        _, s13, amax13, den13 = src.raw(layer, "w13")
        _, s2, amax2, den2 = src.raw(layer, "w2")
        if fmt == "nvfp4":
            g13 = (amax13.double() / den13.double().reshape(-1)[0]).float()[
                :, None, None
            ]
            eff13 = e4m3_to_float32(s13) * g13
            g2 = (amax2.double() / den2.double().reshape(-1)[0]).float()[:, None, None]
            eff2 = e4m3_to_float32(s2) * g2
        else:
            eff13 = ue8m0_to_float32(s13)
            eff2 = ue8m0_to_float32(s2)

        gate_s = eff13[:, 0::2, :]
        up_s = eff13[:, 1::2, :]
        down_s = eff2
        energy = scale_energy([gate_s, up_s, down_s])

        scores_comb = expert_scores(router_w, energy)
        scores_router = r_norms
        scores_energy = energy

        cal_tokens = []
        cal_bpw = []
        prefix = f"model.language_model.layers.{layer}.mlp.experts."
        for e in range(src.n_experts):
            d_rep = tensors[f"{prefix}{e}.down_proj.weight"]
            g_rep = tensors[f"{prefix}{e}.gate_proj.weight"]
            u_rep = tensors[f"{prefix}{e}.up_proj.weight"]
            cal_tokens.append(float(d_rep["n_tokens"]))
            cal_bpw.append(
                (float(d_rep["bpw"]) + float(g_rep["bpw"]) + float(u_rep["bpw"])) / 3.0
            )

        t_tokens = torch.tensor(cal_tokens, dtype=torch.float64)
        t_bpw = torch.tensor(cal_bpw, dtype=torch.float64)

        top_tok = allocate(t_tokens, int4_frac_target)
        top_bpw = allocate(t_bpw, int4_frac_target)
        k_top = int(top_tok.sum())

        row = {"layer": layer, "format": fmt}
        for label, sc in (
            ("combined", scores_comb),
            ("router_only", scores_router),
            ("energy_only", scores_energy),
        ):
            mask = allocate(sc, int4_frac_target)
            row[label] = {
                "spearman_tokens": spearman(sc, t_tokens),
                "spearman_bpw": spearman(sc, t_bpw),
                "top58_overlap_tokens": float((mask & top_tok).sum()) / k_top,
                "top58_overlap_bpw": float((mask & top_bpw).sum()) / k_top,
            }
        per_layer.append(row)

    def agg(rows: list[dict], signal: str, metric: str) -> dict[str, float]:
        vals = [r[signal][metric] for r in rows]
        return _summary_stats(vals)

    nvfp4_rows = [r for r in per_layer if r["format"] == "nvfp4"]
    mxfp8_rows = [r for r in per_layer if r["format"] == "mxfp8"]
    signals = ("combined", "router_only", "energy_only")
    metrics = (
        "spearman_tokens",
        "spearman_bpw",
        "top58_overlap_tokens",
        "top58_overlap_bpw",
    )

    summary = {}
    for subset_name, subset_rows in (
        ("all_24", per_layer),
        ("nvfp4_0_19", nvfp4_rows),
        ("mxfp8_20_23", mxfp8_rows),
    ):
        summary[subset_name] = {
            sig: {met: agg(subset_rows, sig, met) for met in metrics} for sig in signals
        }

    return {
        "n_layers": len(per_layer),
        "n_experts": src.n_experts,
        "summary": summary,
        "per_layer": per_layer,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--model", type=Path, default=Path("/home/chenco_adm/hfcache/inkling2-mini")
    )
    ap.add_argument(
        "--report",
        type=Path,
        default=Path(
            "/home/chenco_adm/w4a8_runs/inkling-hi2/stage4/runs/bpw3.5/hi2_report.json"
        ),
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=Path("experiments/results/tfq_concept_study.json"),
    )
    args = ap.parse_args()

    t0 = time.time()
    report = json.loads(args.report.read_text())
    with InklingSource(args.model, device="cpu") as src:
        part_a = run_part_a(src, report)
        t_a = time.time() - t0
        t1 = time.time()
        part_b = run_part_b(src, report)
        t_b = time.time() - t1

    payload = {
        "model": str(args.model),
        "report": str(args.report),
        "timing_sec": {"part_a": t_a, "part_b": t_b, "total": time.time() - t0},
        "part_a": part_a,
        "part_b": part_b,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2))
    print(
        f"wrote {args.out} in {payload['timing_sec']['total']:.1f}s (A={t_a:.1f}s, B={t_b:.1f}s)"
    )


if __name__ == "__main__":
    main()
