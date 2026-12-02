# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the hi2 project
"""Driver & 3-layer pilot for Inkling-2-Mini HI2 v4.1 Looped QAD.

Credits & Attribution:
    Builds on HI2 v4.x (``1D FWHT-128``, ``SEED_COL = 0x12345678``) inspired by Ash
    (``ashhart``) and ``ashhart/TFQ`` (https://github.com/ashhart/TFQ, Apache-2.0).
"""

from __future__ import annotations

import argparse
import dataclasses
import gc
import hashlib
import json
import os
import resource
import sys
import time
from pathlib import Path

import regex as re
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from hi2.calib import read_calibration_text
from hi2.checkpoint import DEFAULT_EXCLUDE, make_resolver, source_map
from hi2.evalq import _attach_mmap_ngram, _shrink_ngram_embedding
from hi2.executor import Executor
from hi2.inkling_source import register_auto_class
from hi2.layerwise import find_layers
from hi2.looped import DEFAULT_INCLUDE, _Program
from hi2.moe import check_unfused, unfuse_experts
from hi2.qad import QadConfig, QadResult, parse_layers, split_indices
from hi2.qad_looped_v4 import (
    _capture,
    _layout,
    export_qad_v4_checkpoint,
    load_tensors_with_deltas_v4,
    qad_looped_v4,
)
from hi2.qad_v4 import final_kl_v4, v41_default_options


def _sample_calibration_windows(
    path: Path, tok, samples: int, seq_len: int, seed: int = 0
) -> torch.Tensor:
    text = read_calibration_text(path)
    ids = tok(text, return_tensors="pt", add_special_tokens=False).input_ids[0]
    n_win = ids.numel() // seq_len
    if n_win < samples:
        raise SystemExit(
            f"{path} has {n_win} windows of {seq_len} tokens, need {samples}"
        )
    gen = torch.Generator().manual_seed(seed)
    pick = torch.randperm(n_win, generator=gen)[:samples]
    return ids[: n_win * seq_len].reshape(n_win, seq_len)[pick.sort().values]


def _load_inkling_model(src_dir: Path, compute_dtype: str = "float32", log=print):
    register_auto_class(src_dir)
    if os.environ.get("HI2_NGRAM_MMAP"):
        _shrink_ngram_embedding(log)
    model = AutoModelForCausalLM.from_pretrained(
        src_dir,
        dtype=getattr(torch, compute_dtype),
        low_cpu_mem_usage=True,
        trust_remote_code=False,
        ignore_mismatched_sizes=True,
    ).eval()
    _attach_mmap_ngram(model, log)
    if unfuse_experts(model):
        check_unfused(model, src_dir, make_resolver(source_map(src_dir)), log)
    return model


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
            (
                float(x["gpu_peak_gib"])
                for x in recs
                if x.get("gpu_peak_gib") is not None
            ),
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


def _rss_gib() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 1)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--ptq-dir", type=Path, required=True)
    ap.add_argument("--calib", type=Path, required=True)
    ap.add_argument("--workdir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument(
        "--dst",
        type=Path,
        default=None,
        help="export directory (export_lw/final_kl/all mode)",
    )
    ap.add_argument(
        "--phase",
        choices=(
            "pilot",
            "layerwise",
            "smoke_final_kl",
            "export_lw",
            "final_kl",
            "all",
        ),
        default=None,
    )
    ap.add_argument(
        "--pilot",
        action="store_true",
        help="compare continuous vs full_ptq on --layers",
    )
    ap.add_argument("--mode", choices=("continuous", "full"), default="continuous")
    ap.add_argument("--layers", default="0,12,18")
    ap.add_argument("--chunk-layers", type=int, default=4)
    ap.add_argument("--samples", type=int, default=64)
    ap.add_argument("--val", type=int, default=8)
    ap.add_argument("--seq-len", type=int, default=2048)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--lr-w", type=float, default=2e-3)
    ap.add_argument("--lr-p", type=float, default=1e-3)
    ap.add_argument("--expert-groups", type=int, default=2)
    ap.add_argument("--train-norms", action="store_true", default=False)
    ap.add_argument("--final-kl", type=int, default=0)
    ap.add_argument("--final-batch", type=int, default=2)
    ap.add_argument("--final-evals", type=int, default=5)
    ap.add_argument("--final-lr-p", type=float, default=2e-4)
    ap.add_argument("--final-lr-cb", type=float, default=3e-4)
    ap.add_argument("--final-lr-cs", type=float, default=2e-4)
    ap.add_argument("--final-lr-norm", type=float, default=5e-5)
    ap.add_argument("--warmup", type=float, default=0.15)
    ap.add_argument(
        "--final-norms", action=argparse.BooleanOptionalAction, default=True
    )
    ap.add_argument("--devices", default="cuda:0,cuda:1")
    ap.add_argument("--compute-dtype", default="float32")
    ap.add_argument("--qad-dtype", default="float32")
    ap.add_argument("--transformers", type=Path, default=None)
    args = ap.parse_args(argv)
    phase = args.phase or ("pilot" if args.pilot else "all")

    if args.transformers is not None and str(args.transformers) not in sys.path:
        sys.path.insert(0, str(args.transformers))

    log = lambda *m: print(*m, flush=True)  # noqa: E731
    opts = dataclasses.replace(
        v41_default_options(),
        final_lr_cb=args.final_lr_cb,
        final_lr_cs=args.final_lr_cs,
    )
    cfg_json = json.loads((args.src / "config.json").read_text())
    tc = cfg_json.get("text_config", cfg_json)
    n_layers = int(tc["num_hidden_layers"])
    n_experts = int(tc["n_routed_experts"])

    args.workdir.mkdir(parents=True, exist_ok=True)
    qdir = args.workdir / "qad_v4"

    if phase == "export_lw":
        if args.dst is None:
            raise SystemExit("--dst is required for --phase export_lw")
        t0 = time.time()
        tensors, dense = load_tensors_with_deltas_v4(args.ptq_dir, qdir)
        res = QadResult(tensors=tensors, dense=dense)
        ptq_cfg = json.loads((args.ptq_dir / "config.json").read_text()).get(
            "quantization_config", {}
        )
        ptq_cfg = {
            k: v
            for k, v in ptq_cfg.items()
            if k not in ("stats_dir", "workdir", "ptq_dir", "calib")
        }
        quant_meta = {
            **ptq_cfg,
            "qad_v4_mode": args.mode,
            "qad_steps": args.steps,
            "qad_samples": args.samples,
            "qad_lr": [args.lr_w, args.lr_p],
            "qad_train_codebook": opts.train_codebook,
            "qad_train_col_scale": opts.train_col_scale,
            "qad_final_kl_steps": 0,
        }
        summ = {
            "phase": "export_lw",
            "export": export_qad_v4_checkpoint(
                args.src,
                args.dst,
                res,
                n_layers=n_layers,
                n_experts=n_experts,
                quant_meta=quant_meta,
                log=log,
            ),
            "wall_seconds": round(time.time() - t0, 1),
            "rss_gib": _rss_gib(),
        }
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(summ, indent=2))
        log(f"[export_lw] saved {args.out}")
        return 0

    ex = Executor(args.devices)
    n_seq = 6 if phase == "smoke_final_kl" else (args.samples + args.val)
    tok = AutoTokenizer.from_pretrained(args.src, trust_remote_code=False)
    ids = _sample_calibration_windows(args.calib, tok, n_seq, args.seq_len, seed=0)
    log(
        f"Loaded {tuple(ids.shape)} QAD calibration windows from {args.calib} (phase={phase})"
    )

    model = _load_inkling_model(args.src, args.compute_dtype, log)
    _, layers_mod = find_layers(model)
    resolve = make_resolver(source_map(args.src))
    selected = sorted(parse_layers(args.layers, len(layers_mod)))

    if phase == "smoke_final_kl":
        smoke_dir = args.workdir / "smoke_fkl"
        smoke_dir.mkdir(parents=True, exist_ok=True)
        smoke_head_path = smoke_dir / "head_inputs.pt"
        smoke_fp = _fingerprint(
            {
                "smoke_fkl": True,
                "n_seq": n_seq,
                "seq_len": args.seq_len,
                "compute_dtype": args.compute_dtype,
            }
        )
        prog = _Program(model, ids, ex, log)
        qc_cap = QadConfig(
            samples=4, val=2, layers=str(n_layers - 1), final_kl=2, dtype=args.qad_dtype
        )
        teacher = _capture(prog, [n_layers - 1], qc_cap, smoke_dir, smoke_fp, log)
        del prog, teacher
        gc.collect()
        if ex.primary.type == "cuda":
            torch.cuda.empty_cache()

        head_blob = torch.load(smoke_head_path, map_location="cpu", weights_only=True)
        head_inputs = head_blob["head_inputs"]
        del head_blob
        tensors, dense = load_tensors_with_deltas_v4(args.ptq_dir, None)
        qc_smoke = QadConfig(
            samples=4,
            val=2,
            final_kl=2,
            final_batch=args.final_batch,
            final_evals=2,
            final_lr_p=args.final_lr_p,
            final_lr_norm=args.final_lr_norm,
            final_norms=args.final_norms,
            dtype=args.qad_dtype,
        )
        train_idx, val_idx = split_indices(len(ids), qc_smoke)
        t0 = time.time()
        _, _, fk_info = final_kl_v4(
            model,
            ids,
            train_idx,
            val_idx,
            tensors,
            dense,
            qc_smoke,
            ex.devices,
            resolve,
            log=log,
            head_inputs=head_inputs,
            v4_opts=opts,
        )
        smoke_head_path.unlink(missing_ok=True)
        steps_s = [float(s["seconds"]) for s in fk_info.get("steps_log", [])]
        mean_step_s = round(sum(steps_s) / len(steps_s), 1) if steps_s else None
        out = {
            "phase": "smoke_final_kl",
            "steps": len(steps_s),
            "step_seconds": mean_step_s,
            "steps_seconds_each": steps_s,
            "gpu_peak_gib_per_device": fk_info.get("gpu_peak_gib_per_device"),
            "gpu_peak_gib": fk_info.get("gpu_peak_gib"),
            "val_before": fk_info.get("val_before"),
            "val_after": fk_info.get("val_after"),
            "changed_scales": fk_info.get("changed_scales"),
            "changed_codebooks": fk_info.get("changed_codebooks"),
            "changed_col_scales": fk_info.get("changed_col_scales"),
            "rss_gib": _rss_gib(),
            "wall_seconds": round(time.time() - t0, 1),
        }
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(out, indent=2))
        log(f"[smoke_final_kl] saved {args.out}")
        return 0

    if phase == "pilot":
        prog = _Program(model, ids, ex, log)
        layout = _layout(prog.calls, prog.layers, prog.text.config)
        qc_cap = QadConfig(
            samples=args.samples, val=args.val, layers=args.layers, dtype=args.qad_dtype
        )
        cap_fp = _fingerprint(
            {
                "pilot": True,
                "layers": selected,
                "n_seq": n_seq,
                "seq_len": args.seq_len,
                "compute_dtype": args.compute_dtype,
            }
        )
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
            fp = _fingerprint(
                {
                    "label": label,
                    "mode": mode,
                    "steps": qc.steps,
                    "lr_w": qc.lr_w,
                    "lr_p": qc.lr_p,
                    "n_seq": n_seq,
                }
            )
            qdir = args.workdir / label
            res = qad_looped_v4(
                model,
                ids,
                args.ptq_dir,
                qc,
                ex,
                args.workdir,
                include=re.compile(DEFAULT_INCLUDE),
                exclude=re.compile(DEFAULT_EXCLUDE),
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
        final_kl=args.final_kl,
        final_batch=args.final_batch,
        final_evals=args.final_evals,
        final_lr_p=args.final_lr_p,
        final_lr_norm=args.final_lr_norm,
        final_norms=args.final_norms,
        warmup=0.05 if phase in ("layerwise", "all") else args.warmup,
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
            "seq_len": args.seq_len,
        }
    )

    summ: dict = {}
    res: QadResult | None = None
    if phase in ("layerwise", "all"):
        t0 = time.time()
        res = qad_looped_v4(
            model,
            ids,
            args.ptq_dir,
            qc,
            ex,
            args.workdir,
            include=DEFAULT_INCLUDE,
            exclude=DEFAULT_EXCLUDE,
            resolve=resolve,
            fp=fp,
            mode=args.mode,
            v4_opts=opts,
            log=log,
            qdir=qdir,
            chunk_layers=args.chunk_layers,
            return_tensors=(phase == "all" and qc.final_kl == 0),
        )
        summ = _summarize_layers(res.layers, selected)
        summ["phase"] = phase
        summ["wall_seconds"] = round(time.time() - t0, 1)
        summ["rss_gib"] = _rss_gib()
        if phase == "layerwise":
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(summ, indent=2))
            log(f"[qad-layerwise] saved {args.out}")
            return 0

    if phase in ("final_kl", "all") and qc.final_kl > 0:
        head_path = qdir / "head_inputs.pt"
        if not head_path.exists():
            raise FileNotFoundError(
                f"Missing cached teacher head_inputs at {head_path}; run --phase layerwise first."
            )
        head_blob = torch.load(head_path, map_location="cpu", weights_only=True)
        head_inputs = head_blob["head_inputs"]
        del head_blob
        tensors, dense = load_tensors_with_deltas_v4(args.ptq_dir, qdir)
        train_idx, val_idx = split_indices(len(ids), qc)
        qc_fkl = dataclasses.replace(qc, warmup=args.warmup)
        t_fk = time.time()
        fk_tensors, fk_dense, fk_info = final_kl_v4(
            model,
            ids,
            train_idx,
            val_idx,
            tensors,
            dense,
            qc_fkl,
            ex.devices,
            resolve,
            log=log,
            head_inputs=head_inputs,
            v4_opts=opts,
        )
        del tensors, dense, head_inputs
        gc.collect()
        fk_info["wall_seconds"] = round(time.time() - t_fk, 1)
        fk_info["rss_gib"] = _rss_gib()
        res = QadResult(tensors=fk_tensors, dense=fk_dense)
        if phase == "final_kl":
            summ = {"phase": "final_kl", "final_kl": fk_info}
        else:
            summ["final_kl"] = fk_info

    if phase == "final_kl" and qc.final_kl <= 0:
        tensors, dense = load_tensors_with_deltas_v4(args.ptq_dir, qdir)
        res = QadResult(tensors=tensors, dense=dense)
        summ = {"phase": "export_lw"}

    assert res is not None
    if args.dst is not None:
        ptq_cfg = json.loads((args.ptq_dir / "config.json").read_text()).get(
            "quantization_config", {}
        )
        ptq_cfg = {
            k: v
            for k, v in ptq_cfg.items()
            if k not in ("stats_dir", "workdir", "ptq_dir", "calib")
        }
        quant_meta = {
            **ptq_cfg,
            "qad_v4_mode": args.mode,
            "qad_steps": qc.steps,
            "qad_samples": qc.samples,
            "qad_lr": [qc.lr_w, qc.lr_p],
            "qad_train_codebook": opts.train_codebook,
            "qad_train_col_scale": opts.train_col_scale,
            "qad_final_kl_steps": qc.final_kl,
        }
        if qc.final_kl > 0:
            quant_meta["qad_final_lr"] = [
                qc.final_lr_p,
                opts.final_lr_cb,
                opts.final_lr_cs,
                qc.final_lr_norm,
            ]
        summ["export"] = export_qad_v4_checkpoint(
            args.src,
            args.dst,
            res,
            n_layers=n_layers,
            n_experts=n_experts,
            quant_meta=quant_meta,
            log=log,
        )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summ, indent=2))
    log(f"[qad] saved {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
