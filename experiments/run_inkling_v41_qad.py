# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the hi2 project
"""Driver & 3-layer pilot for Inkling-2-Mini HI2 v4.1 Looped QAD.

Credits & Attribution:
    Builds on HI2 v4.x (``1D FWHT-128``, ``SEED_COL = 0x12345678``) inspired by Ash
    (``ashhart``) and ``ashhart/TFQ`` (https://github.com/ashhart/TFQ, Apache-2.0).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import regex as re
import torch
from transformers import AutoTokenizer

from hi2.checkpoint import make_resolver, source_map
from hi2.executor import Executor
from hi2.layerwise import _layer_linears, find_layers
from hi2.looped import _Program
from hi2.pipeline import RunConfig, _load_model, sample_calibration_windows
from hi2.qad import QadConfig, parse_layers
from hi2.qad_looped import _capture, _layout
from hi2.qad_looped_v4 import export_qad_v4_checkpoint, qad_looped_v4
from hi2.qad_v4 import v41_default_options


def _fingerprint(payload: dict) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def _summarize_layers(layers: list[dict], selected: list[int]) -> dict:
    sel_set = set(selected)
    recs = [x for x in layers if x["layer"] in sel_set]
    improved = 0
    for x in recs:
        vb = x.get("layer_val_before", x.get("val_before", 0.0))
        va = x.get("layer_val_after", x.get("val_after", 0.0))
        if va < vb:
            improved += 1
    return {
        "selected": len(recs),
        "improved": improved,
        "seconds": round(sum(float(x.get("seconds", 0.0)) for x in recs), 1),
        "gpu_peak_gib": max(
            (float(x["gpu_peak_gib"]) for x in recs if x.get("gpu_peak_gib") is not None),
            default=None,
        ),
        "layers": [
            {
                "layer": x["layer"],
                "kept": x.get("kept"),
                "kept_per_group": x.get("kept_per_group"),
                "val_before": x.get("layer_val_before", x.get("val_before")),
                "val_after": x.get("layer_val_after", x.get("val_after")),
                "delta_pct": 100.0
                * (
                    x.get("layer_val_after", x.get("val_after", 0.0))
                    - x.get("layer_val_before", x.get("val_before", 0.0))
                )
                / max(x.get("layer_val_before", x.get("val_before", 0.0)), 1e-30),
                "seconds": round(float(x.get("seconds", 0.0)), 1),
                "gpu_peak_gib": x.get("gpu_peak_gib"),
            }
            for x in recs
        ],
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--src", type=Path, default=Path("/home/chenco_adm/hfcache/inkling2-mini"))
    ap.add_argument("--ptq-dir", type=Path, required=True)
    ap.add_argument(
        "--calib",
        type=Path,
        default=Path("/home/chenco_adm/w4a8_runs/inkling-hi2/stage8/prepared/calib_union_50_50.txt"),
    )
    ap.add_argument("--workdir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--dst", type=Path, default=None, help="export directory (full mode)")
    ap.add_argument("--pilot", action="store_true", help="compare continuous vs full_ptq on --layers")
    ap.add_argument("--mode", choices=("continuous", "full"), default="continuous")
    ap.add_argument("--layers", default="0,12,18")
    ap.add_argument("--samples", type=int, default=64)
    ap.add_argument("--val", type=int, default=8)
    ap.add_argument("--seq-len", type=int, default=2048)
    ap.add_argument("--steps", type=int, default=150)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--lr-w", type=float, default=5e-3)
    ap.add_argument("--lr-p", type=float, default=1e-3)
    ap.add_argument("--expert-groups", type=int, default=2)
    ap.add_argument("--train-norms", action="store_true", default=False)
    ap.add_argument("--devices", default="cuda:0,cuda:1")
    ap.add_argument("--compute-dtype", default="float32")
    ap.add_argument("--qad-dtype", default="float32")
    ap.add_argument("--transformers", type=Path, default=None)
    args = ap.parse_args(argv)

    if args.transformers is not None and str(args.transformers) not in sys.path:
        sys.path.insert(0, str(args.transformers))

    log = lambda *m: print(*m, flush=True)  # noqa: E731
    ex = Executor(args.devices)
    n_seq = args.samples + args.val
    tok = AutoTokenizer.from_pretrained(args.src, trust_remote_code=False)
    ids = sample_calibration_windows(args.calib, tok, n_seq, args.seq_len, seed=0, balanced=False)
    log(f"Loaded {tuple(ids.shape)} QAD calibration windows from {args.calib}")

    rc = RunConfig(
        src=args.src,
        dst=args.workdir / "unused",
        workdir=args.workdir,
        include=r"\.mlp\.experts\.",
        compute_dtype=args.compute_dtype,
        devices=args.devices.split(","),
    )
    model = _load_model(rc, log)
    _, layers_mod = find_layers(model)
    resolve = make_resolver(source_map(args.src))
    selected = sorted(parse_layers(args.layers, len(layers_mod)))
    opts = v41_default_options()
    cfg_json = json.loads((args.src / "config.json").read_text())
    tc = cfg_json.get("text_config", cfg_json)
    n_layers = int(tc["num_hidden_layers"])
    n_experts = int(tc["n_routed_experts"])

    args.workdir.mkdir(parents=True, exist_ok=True)
    if args.pilot:
        prog = _Program(model, ids, ex, log)
        layout = _layout(prog.calls, prog.layers, prog.text.config)
        qc_cap = QadConfig(samples=args.samples, val=args.val, layers=args.layers, dtype=args.qad_dtype)
        cap_fp = _fingerprint({"pilot": True, "layers": selected, "n_seq": n_seq, "seq_len": args.seq_len, "compute_dtype": args.compute_dtype})
        teacher = _capture(prog, selected, qc_cap, args.workdir / "cap", cap_fp, log)
        pre = (prog, layout, teacher)

        configs = [
            (
                "continuous",
                "continuous",
                QadConfig(
                    steps=200,
                    batch=args.batch,
                    lr_w=5e-3,
                    lr_p=1e-3,
                    samples=args.samples,
                    val=args.val,
                    init="ptq",
                    layers=args.layers,
                    dtype=args.qad_dtype,
                    expert_groups=2,
                    train_norms=False,
                    data_parallel=True,
                ),
            ),
            (
                "full_ptq",
                "full",
                QadConfig(
                    steps=300,
                    batch=args.batch,
                    lr_w=2e-3,
                    lr_p=5e-3,
                    samples=args.samples,
                    val=args.val,
                    init="ptq",
                    latent_units="step",
                    layers=args.layers,
                    dtype=args.qad_dtype,
                    expert_groups=4,
                    train_norms=False,
                    data_parallel=True,
                ),
            ),
        ]

        pilot_report: dict = {
            "src": str(args.src),
            "ptq_dir": str(args.ptq_dir),
            "layers": selected,
            "samples": args.samples,
            "val": args.val,
            "seq_len": args.seq_len,
            "modes": {},
        }
        for label, mode, qc in configs:
            t0 = time.time()
            fp = _fingerprint({"label": label, "mode": mode, "steps": qc.steps, "lr_w": qc.lr_w, "lr_p": qc.lr_p, "n_seq": n_seq})
            qdir = args.workdir / label
            res = qad_looped_v4(
                model,
                ids,
                args.ptq_dir,
                qc,
                ex,
                args.workdir,
                include=re.compile(rc.include) if rc.include else None,
                exclude=re.compile(rc.exclude),
                resolve=resolve,
                fp=fp,
                mode=mode,
                v4_opts=opts,
                pre_captured=pre,
                log=log,
                qdir=qdir,
            )
            summ = _summarize_layers(res.layers, selected)
            summ["wall_seconds"] = round(time.time() - t0, 1)
            pilot_report["modes"][label] = summ

        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(pilot_report, indent=2))
        log(f"[pilot] saved {args.out}")
        return 0

    qc = QadConfig(
        steps=args.steps,
        batch=args.batch,
        lr_w=args.lr_w,
        lr_p=args.lr_p,
        samples=args.samples,
        val=args.val,
        init="ptq",
        latent_units="step",
        layers=args.layers,
        dtype=args.qad_dtype,
        expert_groups=args.expert_groups,
        train_norms=args.train_norms,
        data_parallel=not args.train_norms,
    )
    fp = _fingerprint(
        {
            "ptq_dir": str(args.ptq_dir),
            "mode": args.mode,
            "layers": args.layers,
            "steps": qc.steps,
            "lr_w": qc.lr_w,
            "lr_p": qc.lr_p,
            "expert_groups": qc.expert_groups,
            "samples": qc.samples,
            "val": qc.val,
        }
    )
    t0 = time.time()
    res = qad_looped_v4(
        model,
        ids,
        args.ptq_dir,
        qc,
        ex,
        args.workdir,
        include=rc.include,
        exclude=rc.exclude,
        resolve=resolve,
        fp=fp,
        mode=args.mode,
        v4_opts=opts,
        log=log,
        qdir=args.workdir / "qad_v4",
    )
    summ = _summarize_layers(res.layers, selected)
    summ["wall_seconds"] = round(time.time() - t0, 1)
    if args.dst is not None:
        ptq_cfg = json.loads((args.ptq_dir / "config.json").read_text()).get("quantization_config", {})
        quant_meta = {
            **ptq_cfg,
            "qad_v4_mode": args.mode,
            "qad_steps": qc.steps,
            "qad_samples": qc.samples,
            "qad_lr": [qc.lr_w, qc.lr_p],
            "qad_train_codebook": opts.train_codebook,
            "qad_train_col_scale": opts.train_col_scale,
        }
        summ["export"] = export_qad_v4_checkpoint(
            args.src, args.dst, res, n_layers=n_layers, n_experts=n_experts, quant_meta=quant_meta, log=log
        )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summ, indent=2))
    log(f"[qad] saved {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
