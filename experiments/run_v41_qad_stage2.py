# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the hi2 project
"""Stage 2 full HI2 v4.1 QAD + Final-KL run on Qwen3.5-0.8B @ 3.5 bpw.

Starts from the Stage 1 winning PTQ checkpoint (``--ptq-ckpt``) and enables the
HI2 v4.1 trainable degrees of freedom across QAD layer-wise distillation and
whole-network Final-KL:
  * trainable per-tensor fp16 codebooks (antisymmetric at 3b for 2+1 split INT3)
  * trainable fp16 col_scale smoothing vector
  * train_norms=True and auxiliary kl_layers=2 during layer-wise QAD
  * sparse STE code flips + trainable row scales + norms in final_kl_v4
"""

from __future__ import annotations

import argparse
import gc
import json
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import eval_suite as es  # noqa: E402
import regex as re  # noqa: E402
import torch  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

from hi2.checkpoint import DEFAULT_EXCLUDE  # noqa: E402
from hi2.executor import Executor  # noqa: E402
from hi2.format_v4 import HI2V4Tensor, dequantize_v4  # noqa: E402
from hi2.qad import QadConfig  # noqa: E402
from hi2.qad_v4 import V4QadOptions, final_kl_v4, qad_layerwise_v4  # noqa: E402

DEFAULT_MODEL = (
    "/home/chenco_adm/.cache/huggingface/hub/"
    "models--Qwen--Qwen3.5-0.8B/snapshots/2fc06364715b967f1860aea9cf38778875588b17"
)
DEFAULT_CALIB = Path("/home/chenco_adm/w4a8_runs/inkling-hi2/stage4/calib/calib.txt")
DEFAULT_CALIB_DIR = Path("/home/chenco_adm/w4a8_runs/inkling-hi2/stage4/calib")


@torch.no_grad()
def _score_overlay(
    model_path: Path,
    qmap: dict[str, HI2V4Tensor],
    dense: dict[str, torch.Tensor],
    text_sets: dict[str, dict],
    teacher_cache: dict,
    dev: torch.device,
    batch_size: int = 2,
) -> dict[str, dict]:
    m = AutoModelForCausalLM.from_pretrained(model_path, dtype=torch.float32)
    m.eval()
    for name, mod in m.named_modules():
        if isinstance(mod, torch.nn.Linear):
            ck = f"{name}.weight"
            if ck in qmap:
                mod.weight.data.copy_(dequantize_v4(qmap[ck]).to(mod.weight.dtype))
    for p_name, val in dense.items():
        try:
            prm = m.get_parameter(p_name)
            prm.data.copy_(val.to(prm.dtype))
        except AttributeError:
            pass
    m.to(dev)
    res, _ = es.eval_text_sets(
        m, text_sets, dev, teacher_cache=teacher_cache, batch_size=batch_size
    )
    m.cpu()
    del m
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return res


def _fmt(tag: str, ev: dict, sec: float | None = None) -> str:
    s = " | ".join(
        f"{k}: ppl={v['ppl']:.3f}({v['ppl_ratio']:.3f}x) kl={v['kl_nats']:.4f} top1={v['top1']:.3f}"
        for k, v in ev.items()
    )
    mean_kl = sum(v["kl_nats"] for v in ev.values()) / max(len(ev), 1)
    extra = f" ({sec:.1f}s)" if sec is not None else ""
    return f"[{tag}] {s} | mean_kl={mean_kl:.4f}{extra}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, default=Path(DEFAULT_MODEL))
    ap.add_argument("--ptq-ckpt", type=Path, required=True)
    ap.add_argument("--calib", type=Path, default=DEFAULT_CALIB)
    ap.add_argument("--calib-dir", type=Path, default=DEFAULT_CALIB_DIR)
    ap.add_argument("--workdir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--teacher-cache", type=Path, default=None)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--qad-seqs", type=int, default=128)
    ap.add_argument("--qad-val", type=int, default=8)
    ap.add_argument("--seq-len", type=int, default=1024)
    ap.add_argument("--qad-steps", type=int, default=300)
    ap.add_argument("--qad-batch", type=int, default=4)
    ap.add_argument("--final-kl", type=int, default=200)
    ap.add_argument("--final-batch", type=int, default=2)
    ap.add_argument("--kl-layers", type=int, default=0)
    ap.add_argument("--final-lr-p", type=float, default=1e-3)
    ap.add_argument("--final-lr-cb", type=float, default=1e-3)
    ap.add_argument("--final-lr-cs", type=float, default=5e-4)
    ap.add_argument("--final-code-flips", action="store_true")
    ap.add_argument("--fp-tag", default="v41_stage2")
    ap.add_argument("--reuse-prefix-dir", type=Path, default=None)
    ap.add_argument("--text-batch-size", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    t0 = time.time()
    dev = torch.device(args.device)
    ex = Executor([args.device])
    tok = AutoTokenizer.from_pretrained(args.model)
    qad_ids = es._load_token_windows(args.calib, tok, args.qad_seqs, args.seq_len)
    text_sets = es._parse_text_sets(
        [
            f"wiki={args.calib_dir / 'heldout_wiki.txt'}:8",
            f"mixed={args.calib_dir / 'heldout_mixed.txt'}:16",
            f"pydocs={args.calib_dir / 'heldout_pydocs.txt'}:8",
        ],
        tok,
        args.seq_len,
    )

    if args.teacher_cache and args.teacher_cache.exists():
        teacher_cache = torch.load(args.teacher_cache, weights_only=False)
        teacher_text = {
            k: {
                "fp32_ppl": v[2],
                "ppl": v[2],
                "ppl_ratio": 1.0,
                "kl_nats": 0.0,
                "top1": 1.0,
            }
            for k, v in teacher_cache.items()
        }
    else:
        m_ref = AutoModelForCausalLM.from_pretrained(
            args.model, dtype=torch.float32
        ).to(dev)
        m_ref.eval()
        teacher_text, teacher_cache = es.eval_text_sets(
            m_ref, text_sets, dev, teacher_cache=None, batch_size=args.text_batch_size
        )
        m_ref.cpu()
        del m_ref
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    ptq_rec = torch.load(args.ptq_ckpt, weights_only=False)
    ptq_map: dict[str, HI2V4Tensor] = dict(ptq_rec["tensors"])
    ev_ptq = _score_overlay(
        args.model,
        ptq_map,
        {},
        text_sets,
        teacher_cache,
        dev,
        batch_size=args.text_batch_size,
    )
    print(_fmt("v41 PTQ", ev_ptq), flush=True)

    excl = re.compile(DEFAULT_EXCLUDE + r"|visual|mtp")
    qc = QadConfig(
        steps=args.qad_steps,
        batch=args.qad_batch,
        val=args.qad_val,
        lr_w=0.01,
        lr_p=2e-3,
        latent_units="step",
        init="weights",
        dtype="float32",
        train_norms=True,
        lr_norm=1e-4,
        kl_layers=args.kl_layers,
        kl_weight=1.0,
        kl_tokens=256,
        final_kl=args.final_kl,
        final_batch=args.final_batch,
        final_lr_p=args.final_lr_p,
        final_lr_norm=5e-5,
        seed=args.seed,
    )
    v4_opts = V4QadOptions(
        train_codebook=True,
        lr_cb=5e-3,
        final_lr_cb=args.final_lr_cb,
        train_col_scale=True,
        lr_cs=1e-3,
        final_lr_cs=args.final_lr_cs,
        final_code_flips=bool(args.final_code_flips),
        final_lr_code=2e-4,
        final_code_wd=1e-2,
        final_max_shift=1.5,
    )

    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32)
    model.eval()
    args.workdir.mkdir(parents=True, exist_ok=True)
    qad_work = args.workdir / "qad_lw_workdir"
    qad_dir = qad_work / "qad"
    qad_dir.mkdir(parents=True, exist_ok=True)

    if args.reuse_prefix_dir and args.reuse_prefix_dir.is_dir():
        copied = 0
        for li in range(22):
            src_f = args.reuse_prefix_dir / f"layer{li:03d}.pt"
            dst_f = qad_dir / f"layer{li:03d}.pt"
            if src_f.exists() and not dst_f.exists():
                shutil.copy2(src_f, dst_f)
                copied += 1
        print(
            f"Reused {copied} prefix layer checkpoints from {args.reuse_prefix_dir}",
            flush=True,
        )

    tq0 = time.time()
    q_res = qad_layerwise_v4(
        model,
        qad_ids,
        ptq_map,
        qc,
        ex,
        qad_work,
        None,
        excl,
        lambda n: n,
        args.fp_tag,
        log=print,
        qdir=qad_dir,
        v4_opts=v4_opts,
    )
    qad_lw_sec = round(time.time() - tq0, 2)
    lw_map = dict(ptq_map)
    lw_map.update(q_res.tensors)
    lw_dense = dict(q_res.dense)
    torch.save({"tensors": lw_map, "dense": lw_dense}, qad_work / "final_kl.pt")
    ev_lw = _score_overlay(
        args.model,
        lw_map,
        lw_dense,
        text_sets,
        teacher_cache,
        dev,
        batch_size=args.text_batch_size,
    )
    print(_fmt("v41 QAD-LW", ev_lw, qad_lw_sec), flush=True)

    tf0 = time.time()
    hi_path = qad_work / "qad" / "head_inputs.pt"
    head_inputs = None
    if hi_path.exists():
        head_inputs = torch.load(hi_path, weights_only=False).get("head_inputs")
    train_idx = list(range(qad_ids.shape[0] - qc.val))
    val_idx = list(range(qad_ids.shape[0] - qc.val, qad_ids.shape[0]))
    fk_map, fk_dense, fk_info = final_kl_v4(
        model,
        qad_ids,
        train_idx,
        val_idx,
        lw_map,
        lw_dense,
        qc,
        [dev],
        lambda n: n,
        log=print,
        head_inputs=head_inputs,
        v4_opts=v4_opts,
    )
    final_kl_sec = round(time.time() - tf0, 2)
    fk_work = args.workdir / "final_kl_workdir"
    fk_work.mkdir(parents=True, exist_ok=True)
    torch.save({"tensors": fk_map, "dense": fk_dense}, fk_work / "final_kl.pt")

    del model
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    ev_fk = _score_overlay(
        args.model,
        fk_map,
        fk_dense,
        text_sets,
        teacher_cache,
        dev,
        batch_size=args.text_batch_size,
    )
    print(_fmt("v41 Final-KL", ev_fk, final_kl_sec), flush=True)

    summary = {
        "model": str(args.model),
        "ptq_ckpt": str(args.ptq_ckpt),
        "device": args.device,
        "qad_seqs": args.qad_seqs,
        "seq_len": args.seq_len,
        "qad_steps": args.qad_steps,
        "final_kl_steps": args.final_kl,
        "qad_config": {
            "lr_w": qc.lr_w,
            "lr_p": qc.lr_p,
            "train_norms": qc.train_norms,
            "lr_norm": qc.lr_norm,
            "kl_layers": qc.kl_layers,
            "kl_weight": qc.kl_weight,
            "kl_tokens": qc.kl_tokens,
            "final_batch": qc.final_batch,
            "final_lr_p": qc.final_lr_p,
            "final_lr_norm": qc.final_lr_norm,
        },
        "v4_opts": {
            "train_codebook": v4_opts.train_codebook,
            "lr_cb": v4_opts.lr_cb,
            "final_lr_cb": v4_opts.final_lr_cb,
            "train_col_scale": v4_opts.train_col_scale,
            "lr_cs": v4_opts.lr_cs,
            "final_lr_cs": v4_opts.final_lr_cs,
            "final_code_flips": v4_opts.final_code_flips,
            "final_lr_code": v4_opts.final_lr_code,
            "final_code_wd": v4_opts.final_code_wd,
            "final_max_shift": v4_opts.final_max_shift,
        },
        "size": es._summarize_quant_dict(fk_map),
        "teacher": teacher_text,
        "qad_lw_sec": qad_lw_sec,
        "final_kl_sec": final_kl_sec,
        "total_sec": round(time.time() - t0, 2),
        "ptq": ev_ptq,
        "qad_layerwise": ev_lw,
        "final_kl": ev_fk,
        "qad_layers": q_res.layers,
        "final_kl_info": {
            k: v for k, v in fk_info.items() if k not in ("evals", "steps_log")
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2))
    print(f"Wrote {args.out} in {summary['total_sec']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
