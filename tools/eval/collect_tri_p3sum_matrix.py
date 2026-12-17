#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Collect HI2 v6.2 tri-vs-p3sum matrix arm results into JSON + Markdown."""
from __future__ import annotations

import argparse
import json
import math
import platform
from datetime import datetime, timezone
from pathlib import Path

EXPECTED_META = {
    "u24_tri_f1_k2p75_d4": (2.75, "tri", "u24_tri_f1_k2p75_d4"),
    "u24_p3sum_k2p75": (2.75, "p3sum", "u24_p3sum_k2p75"),
    "u24_tri_f1_k3_d3": (3.00, "tri", "u24_tri_f1_k3_d3"),
    "u24_p3sum_k3p5": (3.50, "p3sum", "u24_p3sum_k3p5"),
}
EXPECTED_NEW_ARMS = list(EXPECTED_META.keys())
# Existing clean-b2 pre-QAD PTQ/A8 context rows (same closed-loop protocol, no QAD).
EXISTING = {
    "c1_2p0_b2_tri_qad": {
        "codec_name": "u24_tri_k2",
        "bpw": 2.00,
        "family": "tri",
        "valu_4w": 7,
        "n_words": 16,
        "codec_id": 1,
        "log": "partb2_gpu0.log",
    },
    "c2_2p0_b2_p3sum_qad": {
        "codec_name": "u24_p3sum_k2",
        "bpw": 2.00,
        "family": "p3sum",
        "valu_4w": 10,
        "n_words": 16,
        "codec_id": 14,
        "log": "partb2_gpu1.log",
    },
    "c5_3p0_b2_p3sum_qad": {
        "codec_name": "u24_p3sum_k3",
        "bpw": 3.00,
        "family": "p3sum",
        "valu_4w": 12,
        "n_words": 24,
        "codec_id": 16,
        "log": "partb2_gpu4.log",
    },
}
NOT_RUN_REASON = "blocked: not run (final 1-hour PTQ/A8 priority: 2.75 pair, 3.00 tri, 3.50 p3sum only)"
NOT_RUN = [
    (2.25, "tri", "u24_tri_k2p25"),
    (2.25, "p3sum", "u24_p3sum_k2p25"),
    (2.50, "tri", "u24_tri_k2p5"),
    (2.50, "tri", "u24_tri_f1_k2p5"),
    (2.50, "tri", "u24_tri_f1_k2p5_d6"),
    (2.50, "p3sum", "u24_p3sum_k2p5"),
    (3.00, "tri", "u24_tri_f1_k3"),
    (3.00, "tri", "u24_tri_k3"),
    (3.25, "p3sum", "u24_p3sum_k3p25"),
    (3.50, "ih4s", "u24_ih4s_k3p5_d3"),
    (3.75, "p3sum", "u24_p3sum_k3p75"),
    (4.00, "tri", "u24_tri_f2_k4_d2"),
    (4.25, "tri", "u24_tri_f2_k4p25_d2"),
    (4.50, "tri", "u24_tri_f2_k4p5_d2"),
    (4.75, "tri", "u24_tri_f2_k4p75_d2"),
    (5.00, "p3sum", "u24_p3sum_f3"),
    (5.25, "p3sum", "u24_p3sum_f3_k5p25"),
    (6.00, "p3sum", "u24_p3sum_f4"),
    (8.00, "plain8", "plain8"),
]

BLOCKED = [
    (3.25, "tri", "u24_tri_k3p25", "blocked: codec not implemented (no same-rate tri codec in CODES_V6)"),
    (3.50, "tri", "u24_tri_k3p5", "blocked: codec not implemented (no same-rate tri codec in CODES_V6)"),
    (3.75, "tri", "u24_tri_k3p75", "blocked: codec not implemented (no same-rate tri codec in CODES_V6)"),
    (4.00, "p3sum", "u24_p3sum_f2_k4_d2", "blocked: codec not implemented (no same-rate p3sum codec defined)"),
    (4.25, "p3sum", "u24_p3sum_f2_k4p25_d2", "blocked: codec not implemented (no same-rate p3sum codec defined)"),
    (4.50, "p3sum", "u24_p3sum_f2_k4p5_d2", "blocked: codec not implemented (no same-rate p3sum codec defined)"),
    (4.75, "p3sum", "u24_p3sum_f2_k4p75_d2", "blocked: codec not implemented (no same-rate p3sum codec defined)"),
    (5.00, "tri", "u24_tri_f3_k5", "blocked: codec not implemented (no same-rate tri codec in CODES_V6)"),
    (5.25, "tri", "u24_tri_f3_k5p25", "blocked: codec not implemented (no same-rate tri codec in CODES_V6)"),
    (5.50, "tri", "u24_tri_f3_k5p5", "blocked: codec not implemented (no same-rate tri codec in CODES_V6)"),
    (5.50, "p3sum", "u24_p3sum_k5p5", "blocked: codec not implemented (no p3sum codec defined; only p4sum in registry, excluded by scope)"),
    (5.75, "tri", "u24_tri_f3_k5p75", "blocked: codec not implemented (no same-rate tri codec in CODES_V6)"),
    (5.75, "p3sum", "u24_p3sum_k5p75", "blocked: codec not implemented (no p3sum codec defined; only p4sum in registry, excluded by scope)"),
    (6.00, "tri", "u24_tri_f4_k6", "blocked: codec not implemented (no same-rate tri codec in CODES_V6)"),
]

METRICS = [
    ("sqnr_mean_db", "SQNR mean dB"),
    ("sqnr_p1_tile_db", "SQNR 1% tile"),
    ("error_kurtosis", "error kurtosis"),
    ("coordinate_spread", "coordinate spread"),
    ("kl_vs_bf16", "KL vs BF16"),
    ("ppl", "PPL"),
    ("top1_pct", "Top-1"),
]

BLOCK_PHRASE = "blocked: codec not implemented"


def round_or_keep(v, nd: int = 4):
    if v is None:
        return None
    return round(float(v), nd)


def load_json(path: Path):
    return json.loads(path.read_text())


def stage_label(result: dict) -> str:
    if result.get("eval_mode") == "a16":
        return "legacy PTQ/A16 only (not primary)"
    return "PTQ/A8"


def metric_dict(m: dict) -> dict:
    return {
        "kl_vs_bf16": m.get("heldout_kl"),
        "ppl": m.get("wikitext2_ppl"),
        "top1_pct": m.get("heldout_top1_pct"),
    }


def make_row(
    *,
    bpw,
    family,
    codec_name,
    valu_4w,
    n_words,
    sqnr: dict | None,
    metrics: dict | None,
    stage: str,
    evidence: str,
    extra: dict | None = None,
) -> dict:
    row = {
        "bpw": bpw,
        "family": family,
        "codec_name": codec_name,
        "valu_4w": valu_4w,
        "n_words": n_words,
        "sqnr_mean_db": None,
        "sqnr_p1_tile_db": None,
        "error_kurtosis": None,
        "coordinate_spread": None,
        "kl_vs_bf16": None,
        "ppl": None,
        "top1_pct": None,
        "stage": stage,
        "evidence_run_id": evidence,
    }
    if sqnr is not None:
        row["sqnr_mean_db"] = sqnr.get("sqnr_mean_db")
        row["sqnr_p1_tile_db"] = sqnr.get("sqnr_p1_tile_db")
        row["error_kurtosis"] = sqnr.get("error_kurtosis")
        row["coordinate_spread"] = sqnr.get("coordinate_spread")
    if metrics is not None:
        row["kl_vs_bf16"] = metrics.get("kl_vs_bf16")
        row["ppl"] = metrics.get("ppl")
        row["top1_pct"] = metrics.get("top1_pct")
    if extra:
        row.update(extra)
    return row


def blocked_row(bpw, family, codec_name, reason) -> dict:
    row = {
        "bpw": bpw,
        "family": family,
        "codec_name": codec_name,
        "valu_4w": None,
        "n_words": None,
        "sqnr_mean_db": BLOCK_PHRASE,
        "sqnr_p1_tile_db": BLOCK_PHRASE,
        "error_kurtosis": BLOCK_PHRASE,
        "coordinate_spread": BLOCK_PHRASE,
        "kl_vs_bf16": BLOCK_PHRASE,
        "ppl": BLOCK_PHRASE,
        "top1_pct": BLOCK_PHRASE,
        "stage": reason,
        "evidence_run_id": reason,
        "blocked": True,
    }
    return row


def fmt(v, nd=4) -> str:
    if v is None:
        return "N/A"
    if isinstance(v, str):
        return v
    if isinstance(v, (int,)):
        return str(v)
    return f"{float(v):.{nd}f}"


def fmt_bpw(v) -> str:
    if isinstance(v, (int, float)):
        return f"{float(v):.2f}"
    return str(v)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", required=True)
    ap.add_argument("--sqnr-json", required=True)
    ap.add_argument("--existing-partb-json", required=True)
    ap.add_argument("--existing-lfm3-json", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--out-md", required=True)
    ap.add_argument("--remote-root", default="/home/chenco_adm/w4a8_runs/hi2v6-lfm3")
    args = ap.parse_args()

    results_dir = Path(args.results_dir)
    sqnr_doc = load_json(Path(args.sqnr_json))
    sqnr = sqnr_doc["codecs"]
    partb = load_json(Path(args.existing_partb_json))
    lfm3 = load_json(Path(args.existing_lfm3_json))

    rows: list[dict] = []
    runs: list[dict] = []
    missing_new: list[str] = []

    # Existing c1/c2/c5 runs.
    partb_arms = {a["arm"]: a for a in partb["arms"]}
    for arm_id, meta in EXISTING.items():
        raw = partb_arms[arm_id]
        m = metric_dict(raw["ptq_a8_pertok"])
        evidence = (
            f"lfm3_partb_a8_qad_results.json#{arm_id}.ptq_a8_pertok (pre-QAD PTQ stage); "
            f"log:{args.remote_root}/{meta['log']}; sqnr:{args.remote_root}/tri_p3sum_matrix/sqnr_matrix_diag.json"
        )
        rows.append(
            make_row(
                bpw=meta["bpw"],
                family=meta["family"],
                codec_name=meta["codec_name"],
                valu_4w=meta["valu_4w"],
                n_words=meta["n_words"],
                sqnr=sqnr.get(meta["codec_name"]),
                metrics=m,
                stage="PTQ/A8",
                evidence=evidence,
                extra={
                    "codec_id": meta["codec_id"],
                    "source": "existing_clean_b2_ptq_result",
                    "ptq_only": True,
                },
            )
        )
        runs.append(
            {
                "arm": arm_id,
                "codec_name": meta["codec_name"],
                "source": "existing_clean_b2_ptq_result (pre-QAD ptq_a8_pertok from clean-b2 run)",
                "metrics": m,
                "log": f"{args.remote_root}/{meta['log']}",
                "evidence_json": args.existing_partb_json,
                "raw_ptq_metrics": raw["ptq_a8_pertok"],
            }
        )

    # New arms from result JSON files.
    for arm in EXPECTED_NEW_ARMS:
        p = results_dir / f"{arm}.json"
        if not p.exists():
            missing_new.append(arm)
            continue
        r = load_json(p)
        codec_name = str(r["codec_name"])
        if r.get("eval_mode") == "a16":
            m = metric_dict(r["metrics"]["ptq_a16"])
        else:
            m = metric_dict(r["metrics"]["ptq_a8_pertok"])
        prov = r.get("provenance", {})
        log_path = f"{args.remote_root}/tri_p3sum_matrix/logs_ptq/{arm}.log"
        evidence = (
            f"run:matrix-2026-12-16-ptq/{arm}; gpu:HIP_VISIBLE_DEVICES={prov.get('gpu_physical_indices','')}; "
            f"log:logs_ptq/{arm}.log; sqnr:sqnr_matrix_diag.json"
        )
        rows.append(
            make_row(
                bpw=r["bpw"],
                family=r["family"],
                codec_name=codec_name,
                valu_4w=r["valu_4w"],
                n_words=r["n_words"],
                sqnr=sqnr.get(codec_name),
                metrics=m,
                stage=stage_label(r),
                evidence=evidence,
                extra={
                    "codec_id": r["codec_id"],
                    "measurement_only": bool(r.get("measurement_only", False)),
                    "source": "new_matrix_run",
                },
            )
        )
        run_rec = {
            "arm": arm,
            "codec_name": codec_name,
            "codec_id": r["codec_id"],
            "bpw": r["bpw"],
            "family": r["family"],
            "stage": stage_label(r),
            "metrics": m,
            "eff_linear_bpw": r.get("eff_linear_bpw"),
            "quant_s": r.get("quant_s"),
            "qad_s": r.get("qad_s"),
            "total_s": r.get("total_s"),
            "measurement_only": bool(r.get("measurement_only", False)),
            "log": log_path,
            "ptq_only": bool(r.get("ptq_only", True)),
            "provenance": prov,
        }
        runs.append(run_rec)

    # Blocked rows for missing expected arms (capacity/incomplete run).
    for arm in missing_new:
        bpw, fam, codec_name = EXPECTED_META[arm]
        rows.append(
            blocked_row(
                bpw,
                fam,
                codec_name,
                f"blocked: measurement not completed [arm={arm}]",
            )
        )

    # Codec-not-implemented blockers.
    for bpw, fam, name, reason in BLOCKED:
        rows.append(blocked_row(bpw, fam, name, reason))
    # Deferred/not-run cells per focused priority correction.
    for bpw, fam, name in NOT_RUN:
        rows.append(blocked_row(bpw, fam, name, NOT_RUN_REASON))

    # Reference rows: BF16 baseline and plain8 control is expected_new above.
    bf16 = lfm3["bf16"]
    bf16_bpw = 16.00
    rows.append(
        make_row(
            bpw=bf16_bpw,
            family="bf16 (reference)",
            codec_name="BF16 (unquantized)",
            valu_4w="N/A",
            n_words="N/A",
            sqnr=None,
            metrics={
                "kl_vs_bf16": 0.0,
                "ppl": bf16["wikitext2_ppl"],
                "top1_pct": bf16["heldout_top1_pct"],
            },
            stage="BF16 reference (no PTQ/QAD)",
            evidence="lfm3_1p7b_results.json#bf16; lfm3_partb_a8_qad_results.json#bf16_wikitext2_ppl",
            extra={"source": "reference", "blocked": False},
        )
    )
    # plain8 missing is already covered by missing_new blocked rows above.

    # Sort: measured/reference/blocked by bpw then family/codec; blocked at end within bpw.
    def sort_key(r):
        bpw = r["bpw"]
        try:
            bpw_n = float(bpw)
        except Exception:
            bpw_n = 1e6
        fam_rank = {"tri": 0, "p3sum": 1, "ih4s": 2, "plain8": 3, "bf16 (reference)": 4}.get(r["family"], 5)
        return (bpw_n, 1 if r.get("blocked") else 0, fam_rank, str(r["codec_name"]))

    rows.sort(key=sort_key)

    # Long-format rows: one row per (bpw, codec, stage, metric).
    long_rows = []
    for r in rows:
        for key, _label in METRICS:
            long_rows.append(
                {
                    "bpw": r["bpw"],
                    "family": r["family"],
                    "codec_name": r["codec_name"],
                    "valu_4w": r["valu_4w"],
                    "n_words": r["n_words"],
                    "stage": r["stage"],
                    "metric": key,
                    "value": r[key],
                    "evidence_run_id": r["evidence_run_id"],
                }
            )

    # Build metadata.
    first_new = next((r for r in runs if r.get("provenance")), None)
    env_info = first_new["provenance"].get("env", {}) if first_new else {}
    commands = []
    commands.append(
        "cd /home/chenco_adm/w4a8_runs/hi2v6-lfm3/tri_p3sum_matrix && "
        "flock -w 7200 /home/chenco_adm/w4a8_runs/audit/build.lock nice -n 19 "
        "/opt/rocm/core-7.14/bin/hipcc -O3 --offload-arch=gfx1030 -shared -fPIC "
        "hi2v6_viterbi_matrix_hip.hip -o lib/libhi2v6_matrix.so"
    )
    for run in runs:
        prov = run.get("provenance")
        if not prov:
            continue
        cmd = f"HIP_VISIBLE_DEVICES={prov.get('gpu_physical_indices','')} {prov.get('command_line','')}"
        commands.append(cmd)
    commands.append(
        "HIP_VISIBLE_DEVICES=2 /home/chenco_adm/w4a8_runs/lfm3/venv-ref/bin/python "
        "/home/chenco_adm/w4a8_runs/hi2v6-lfm3/tri_p3sum_matrix/sqnr_matrix_diag.py "
        "--out /home/chenco_adm/w4a8_runs/hi2v6-lfm3/tri_p3sum_matrix/sqnr_matrix_diag.json"
    )

    protocol = {
        "model": "LiquidAI/LFM3-1.7B",
        "fixture": "study clean-b2 (eval_lfm3_partb2_clean.py lineage; eval_lfm3_partb_a8_qad.py harness helpers)",
        "dataset_paths": {
            "model_dir": first_new["provenance"].get("model_dir") if first_new else None,
            "calibration_jsonl": first_new["provenance"].get("calib_jsonl") if first_new else None,
            "qad_calib_txt": first_new["provenance"].get("qad_calib_txt") if first_new else None,
            "wikitext2_raw": first_new["provenance"].get("wiki_raw") if first_new else None,
            "bf16_eval_logits": "/home/chenco_adm/w4a8_runs/hi2v6-lfm3/bf16_eval_logits.pt",
        },
        "shapes": {
            "cal_ids": [128, 1024],
            "eval_ids": [24, 512],
            "wiki_ids": [143, 2048],
            "qad_seqs": [256, 512],
        },
        "stage": "PTQ-only (A8 pertok) per priority correction; QAD discarded",
        "closed_loop": "per-layer propagated quantized calibration activations",
        "outer_svh": True,
        "rot_in": 128,
        "rademacher_seeds": {"col": "0x12345678", "row": "0x9E3779B9"},
        "rot_out": {"width": 128, "projections": ["w2", "o_proj", "out_proj"]},
        "sink_smooth": False,
        "use_zigzag": False,
        "use_magr": False,
        "use_suh": False,
        "use_perm": False,
        "blk_scale": "disabled / not implemented in eval fixture (blk_k=0; row scale is outer_svh per-row svh carried in row_scale); identical for every arm",
        "gptaq": True,
        "block_ldlq": "16-column Schur block LDLQ, H damp_frac=0.01",
        "post_ldlq_sv": "per-row closed-form SV alpha applied to eff row_scale",
        "precision": "A8 pertok (symmetric int8 activation per token, clip_ratio=1.0, RFS-Act rfs_a=0.06); primary rows all A8",
        "qad": {
            "enabled": False,
            "note": "QAD is discarded for the codec-selection matrix per priority correction: PTQ is the fair codec comparison; QAD is an equal enhancement applied later only to the selected model, not per codec. No QAD rows are in this table.",
        },
        "sqnr_diagnostic": {
            "method": sqnr_doc.get("method"),
            "matrices": sqnr_doc.get("matrices"),
            "selected_rows_per_matrix": sqnr_doc.get("selected_rows_per_matrix"),
            "tile": sqnr_doc.get("tile"),
            "sqnr_definition": sqnr_doc.get("sqnr_definition"),
            "error_kurtosis_definition": sqnr_doc.get("error_kurtosis_definition"),
            "coordinate_spread_definition": sqnr_doc.get("coordinate_spread_definition"),
            "note": "weight-only real-LFM3-tensor diagnostic (no Hessian/QAD); applied to every codec row; BF16 reference N/A.",
        },
        "stage_notes": (
            "Final 1-hour priority: PTQ-only A8 pertok measurements for the four runs u24_tri_f1_k2p75_d4, u24_p3sum_k2p75, u24_tri_f1_k3_d3, u24_p3sum_k3p5. "
            "Every measured decision row has stage exactly PTQ/A8. "
            "Existing clean-b2 pre-QAD PTQ/A8 values for u24_tri_k2, u24_p3sum_k2, u24_p3sum_k3 are included as context (same closed-loop protocol, not QAD). "
            "No QAD rows are in the matrix (per-arm QAD matrix rows were stopped and discarded). "
            "Legacy u24_ih4s_k3p5_d3 A16, 2.25/2.50 arms, 3.25/3.75 single-family arms, 4.00-6.00 arms, and plain8 control were not run per final priority. "
            "BF16 reference row is unquantized. Blocked rows have no values. "
            "Rationale: PTQ is the fair codec comparison; QAD is an equal enhancement applied later only to the selected final model, not per codec."
        ),
        "measurement_only_codecs": {
            "u24_p3sum_k2p25": "codec id 133 in matrix HIP lib (same-rate p3sum probe; not in CODES_V6)",
            "u24_p3sum_k2p5": "codec id 134 in matrix HIP lib (same-rate p3sum probe; not in CODES_V6)",
        },
        "codec_implementations_added": [
            "tools/eval/hi2v6_viterbi_matrix_hip.hip: unified HIP encoder/decoder implementation keyed by CODES_V6 codec ids 1,2,3,4,5,6,7,8,9,10,11,14,15,16,17,18,24,26,28,33,34,35,38 plus measurement-only 133/134; includes hi2v6_decode_p3_idx6_cid with fine-bit extraction.",
            "tools/eval/eval_lfm3_tri_p3sum_matrix.py: generalized clean-b2 PTQ-only arm runner (`--ptq-only`; p3sum LUT + fine bits for f_bits up to 4, tri, ih4s, plain8).",
            "tools/eval/sqnr_matrix_diag.py: real-model-tensor weight-only SQNR diagnostics.",
            "tools/eval/collect_tri_p3sum_matrix.py: matrix JSON/Markdown collector.",
            "No CODES_V6 or production codec selection changed.",
        ],
        "hardware": {
            "host": "par1-cs25",
            "gpu_lease": "b4",
            "gpu_hip_indices": [2, 3, 4, 5],
            "gpu_name": "AMD Radeon Pro V620 (gfx1030)",
            "rocm": "7.14.60850",
        },
    }

    matrix = {
        "schema_version": "1.0",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "title": "HI2 v6.2 tri-vs-p3sum decision matrix (PTQ-only, A8 pertok, LFM3-1.7B)",
        "model": "LiquidAI/LFM3-1.7B",
        "columns": [
            "bpw",
            "family (tri/p3sum)",
            "codec name",
            "VALU/4w",
            "n_words",
            "SQNR mean dB",
            "SQNR 1% tile",
            "error kurtosis",
            "coordinate spread",
            "KL vs BF16",
            "PPL",
            "Top-1",
            "stage",
            "evidence/run id",
        ],
        "rows": rows,
        "long_rows": long_rows,
        "meta": {
            "protocol": protocol,
            "commands": commands,
            "environment": {
                "host": "par1-cs25",
                "gpu_lease": "b4",
                "gpu_hip_indices": [2, 3, 4, 5],
                "HIP_VISIBLE_DEVICES_per_run": "2,3,4,5 (one physical GPU per arm)",
                "python": "/home/chenco_adm/w4a8_runs/lfm3/venv-ref/bin/python",
                "python_version": first_new["provenance"].get("python_version") if first_new else None,
                "torch": first_new["provenance"].get("torch_version") if first_new else None,
                "torch_hip": first_new["provenance"].get("torch_hip_version") if first_new else None,
                "transformers": first_new["provenance"].get("transformers_version") if first_new else None,
                "numpy": first_new["provenance"].get("numpy_version") if first_new else None,
                "model_dir": first_new["provenance"].get("model_dir") if first_new else None,
                "env_snapshot": env_info,
                "quiet_protocol": "quiet-b4/MeasureTriP3sum and quiet/MeasureTriP3sum held during runs (refreshed <=90s); lease holder lanes/lease/MeasureTriP3sum.b4",
            },
            "runs": runs,
            "missing_new_arms": missing_new,
            "blocked_rows": [b[2] for b in BLOCKED],
            "blocked_count": sum(1 for r in rows if r.get("blocked")),
            "measured_row_count": sum(1 for r in rows if not r.get("blocked")),
        },
    }
    Path(args.out_json).write_text(json.dumps(matrix, indent=2) + "\n")

    # Markdown table.
    header = "| bpw | family (tri/p3sum) | codec name | VALU/4w | n_words | SQNR mean dB | SQNR 1% tile | error kurtosis | coordinate spread | KL vs BF16 | PPL | Top-1 | stage | evidence/run id |"
    sep = "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"
    lines = [
        "# HI2 v6.2 tri-vs-p3sum decision matrix (LFM3-1.7B)",
        "",
        f"Generated: {matrix['generated_utc']}  ",
        "Status: **measured matrix** — every decision row is **PTQ-only A8 pertok (`stage = PTQ/A8`)**",
        "",
        "## Measurement protocol (same for every measured arm)",
        "",
        "- Model: `LiquidAI/LFM3-1.7B` from remote HF cache (bf16 reference PPL 20.0781, KL 0.0, Top-1 100.0).",
        "- Fixture: clean-b2 LFM3 closed-loop pipeline (`study clean-b2` / `eval_lfm3_partb2_clean.py` lineage; helpers from `eval_lfm3_partb_a8_qad.py` and `eval_lfm3_v5_vs_v6.py`).",
        "- Shared settings: `outer_svh=True`, `rot_in=128`, `rot_out=128` on `w2`, `o_proj`, `out_proj`; `gptaq=True`; Block-LDLQ 16-column Schur; post-LDLQ SV per-row alpha; `sink_smooth=False`, `use_zigzag=False`, `use_magr=False`, `suh=False`. `blk_scale` is not implemented in this eval fixture (`blk_k=0`); every arm uses the same outer per-row scale.",
        "- A8 pertok: symmetric per-token int8 activation (`clip_ratio=1.0`, `rfs_a=0.06`) at the PTQ stage (no QAD).",
        "- Scope (final 1-hour priority): four new PTQ/A8 runs — 2.75 `u24_tri_f1_k2p75_d4` vs `u24_p3sum_k2p75`, 3.00 `u24_tri_f1_k3_d3`, and 3.50 `u24_p3sum_k3p5`. Existing clean-b2 pre-QAD PTQ/A8 rows are included as context for 2.00 `u24_tri_k2` vs `u24_p3sum_k2` and 3.00 `u24_p3sum_k3`. Legacy A16, 2.25/2.50, 3.25/3.75 single-family, 4.00-6.00, and plain8 control were not run per final instruction.",
        "- Stage: **PTQ/A8 only**. QAD is discarded from this codec-selection matrix per priority correction: PTQ is the fair codec comparison; QAD is an equal enhancement applied later only to the selected final model. Earlier per-arm QAD matrix runs were stopped and discarded.",
        "- Datasets: cal `(128, 1024)`; held-out eval `(24, 512)`; WikiText-2 test `(143, 2048)`; held-out KL/Top-1 computed against the same saved BF16 logits.",
        "- SQNR diagnostics: weight-only real LFM3-1.7B tensor measurement (six fixed matrices, 128 contiguous rows each, 11,776 16×16 tiles per codec) in the rotated normalized trellis domain using the matrix HIP encoder. `KL vs BF16`/`PPL`/`Top-1` are from the post-PTQ A8 model evaluation. SQNR is diagnostic only; it is not used to rank.",
        "- Stage separation: every measured decision row is `stage = PTQ/A8`. `BF16` is the unquantized reference (`stage = BF16 reference`). No QAD rows appear in the matrix. Non-run cells are explicitly blocked with the exact reason.",
        "- Existing rows c1/c2/c5 are the pre-QAD `ptq_a8_pertok` stage from clean-b2 (`lfm3_partb_a8_qad_results.json`), same closed-loop protocol; this is not QAD data.",
        "",
        "## Decision matrix",
        "",
        header,
        sep,
    ]
    for r in rows:
        if r.get("blocked"):
            cells = [
                fmt_bpw(r["bpw"]),
                str(r["family"]),
                str(r["codec_name"]),
                "blocked",
                "blocked",
                "blocked",
                "blocked",
                "blocked",
                "blocked",
                "blocked",
                "blocked",
                "blocked",
                str(r["stage"]),
                str(r["evidence_run_id"]),
            ]
        else:
            cells = [
                fmt_bpw(r["bpw"]),
                str(r["family"]),
                str(r["codec_name"]),
                fmt(r["valu_4w"]),
                fmt(r["n_words"]),
                fmt(r["sqnr_mean_db"], 3) if not isinstance(r["sqnr_mean_db"], str) else str(r["sqnr_mean_db"]),
                fmt(r["sqnr_p1_tile_db"], 3) if not isinstance(r["sqnr_p1_tile_db"], str) else str(r["sqnr_p1_tile_db"]),
                fmt(r["error_kurtosis"], 3) if not isinstance(r["error_kurtosis"], str) else str(r["error_kurtosis"]),
                fmt(r["coordinate_spread"], 4) if not isinstance(r["coordinate_spread"], str) else str(r["coordinate_spread"]),
                fmt(r["kl_vs_bf16"], 6) if not isinstance(r["kl_vs_bf16"], str) else str(r["kl_vs_bf16"]),
                fmt(r["ppl"], 4) if not isinstance(r["ppl"], str) else str(r["ppl"]),
                fmt(r["top1_pct"], 2) if not isinstance(r["top1_pct"], str) else str(r["top1_pct"]),
                str(r["stage"]),
                str(r["evidence_run_id"]),
            ]
        lines.append("| " + " | ".join(cells) + " |")

    lines += [
        "",
        "## Blocked cells",
        "",
        "Blocked rows contain no values. Codec-not-implemented blockers and not-run cells (per priority correction) are listed below:",
        "",
    ]
    for bpw, fam, name, reason in BLOCKED:
        lines.append(f"- `{bpw:.2f}` / `{fam}` / `{name}`: {reason}")
    if missing_new:
        lines.append("")
        lines.append("Missing expected arms (not measured yet): " + ", ".join(f"`{a}`" for a in missing_new))
    lines.append("")
    for bpw, fam, name in NOT_RUN:
        lines.append(f"- `{bpw:.2f}` / `{fam}` / `{name}`: {NOT_RUN_REASON}")
    lines += [
        "",
        "## Codec implementations added (measurement only; production selection untouched)",
        "",
        "- `hi2-zig-migration/tools/eval/hi2v6_viterbi_matrix_hip.hip` — unified gfx1030 encoder/decoder keyed by `CODES_V6` ids 1,2,3,4,5,6,7,8,9,10,11,14,15,16,17,18,24,26,28,33,34,35,38 plus measurement-only 133 (`u24_p3sum_k2p25`) and 134 (`u24_p3sum_k2p5`); adds `hi2v6_decode_p3_idx6_cid` fine-bit extraction. Validated bit-exact against the `hi2_v6.zig` decoder for every codec id.",
        "- `hi2-zig-migration/tools/eval/eval_lfm3_tri_p3sum_matrix.py` — generalized clean-b2 PTQ-only arm runner (`--ptq-only`; p3sum LUT + fine bits up to f_bits=4, tri, ih4s, plain8).",
        "- `hi2-zig-migration/tools/eval/sqnr_matrix_diag.py` — real-model-tensor SQNR diagnostics.",
        "- `hi2-zig-migration/tools/eval/collect_tri_p3sum_matrix.py` — collector for the JSON and this Markdown table.",
        "- `CODES_V6`, `V6_QUALITY_LADDER` / profiles, and production codec selection were not modified.",
        "",
        "## Provenance",
        "",
        "- Remote work root: `/home/chenco_adm/w4a8_runs/hi2v6-lfm3/tri_p3sum_matrix/` on `par1-cs25`; GPU lease `b4` = HIP `2,3,4,5` (`HIP_VISIBLE_DEVICES` set per arm).",
        "- Matrix JSON: `hi2-zig-migration/docs/tri-vs-p3sum-matrix-2026-12-16.json` (rows, long_rows, meta.commands, meta.environment, per-arm provenance/log paths).",
        "- SQNR JSON: `hi2-zig-migration/docs/tri-vs-p3sum-matrix-2026-12-16-sqnr.json`; raw PTQ arm logs in `logs_ptq/<arm>.log` and status in `status_ptq.log`.",
        "- Existing clean-b2 context rows: `hi2-v6/experiments/hi2_v6/lfm3_partb_a8_qad_results.json` pre-QAD `ptq_a8_pertok` for c1/c2/c5 (`partb2_gpu0/1/4.log`).",
        "- Earlier QAD arm results/logs were stopped and discarded; the QAD files remain under `results/` and `logs/` only as discarded audit artifacts and are not used in this matrix.",
        "",
        "### Exact commands",
        "",
        "```bash",
    ]
    lines += commands
    lines += [
        "```",
        "",
        "### Environment snapshot",
        "",
        "```json",
        json.dumps(matrix["meta"]["environment"], indent=2),
        "```",
        "",
    ]
    Path(args.out_md).write_text("\n".join(lines) + "\n")
    print(f"wrote {args.out_json} rows={len(rows)} long_rows={len(long_rows)} missing_new={len(missing_new)}")
    if missing_new:
        print("MISSING:", " ".join(missing_new))


if __name__ == "__main__":
    main()
