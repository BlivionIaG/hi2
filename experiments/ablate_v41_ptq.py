# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the hi2 project
"""Stage 1 controlled PTQ lever screening for HI2 v4.1 on Qwen3.5-0.8B @ 3.5 bpw.

Screens individual PTQ improvements against the v4.0 baseline:
  1. v40_base      (smooth=0, act_order=False, refine=0, sensitivity=False, bits=[2,3,4])
  2. v41_smooth05  (smooth=0.5 shared per-input-group smoothing)
  3. v41_act_order (act_order=True descending Hessian-diagonal GPTQ order)
  4. v41_refine2   (refine_passes=2 iterative scale + GPTQ polish)
  5. v41_sens      (probe_sensitivity_v4 per-tensor KL sensitivity allocation)
  6. v41_bits34    (bits=[3,4] candidate restriction)
  7. v41_ptq_combo (combines every toggle from 2..5 that lowers mean KLD vs v40_base)

Optionally exports the best PTQ state into a workdir ``final_kl.pt`` for ``eval_suite.py``.
"""

from __future__ import annotations

import argparse
import json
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

from hi2.checkpoint import DEFAULT_EXCLUDE, is_eligible  # noqa: E402
from hi2.encode_v4 import (  # noqa: E402
    TensorTableV4,
    allocate_global_v4,
    encode_rows_v4,
    encode_rows_v4_gptq,
    probe_sensitivity_v4,
    smoothing_scale_v4,
    transform_sigma_v4,
)
from hi2.format_v4 import HI2V4Tensor, assemble_v4, dequantize_v4  # noqa: E402
from hi2.hessian import HessianStats, inverse_factor  # noqa: E402
from hi2.transform import rot_1d  # noqa: E402

DEFAULT_MODEL = (
    "/home/chenco_adm/.cache/huggingface/hub/"
    "models--Qwen--Qwen3.5-0.8B/snapshots/2fc06364715b967f1860aea9cf38778875588b17"
)
DEFAULT_CALIB = "/home/chenco_adm/w4a8_runs/inkling-hi2/stage4/calib/calib.txt"
DEFAULT_CALIB_DIR = Path("/home/chenco_adm/w4a8_runs/inkling-hi2/stage4/calib")


def _eligible(model: torch.nn.Module) -> list[tuple[str, torch.nn.Linear]]:
    excl = re.compile(DEFAULT_EXCLUDE + r"|visual|mtp")
    return [
        (n, m)
        for n, m in model.named_modules()
        if isinstance(m, torch.nn.Linear)
        and is_eligible(n + ".weight", m.weight.shape, m.weight.dtype, None, excl)
    ]


@torch.no_grad()
def _collect_hessians(
    model: torch.nn.Module,
    elig: list[tuple[str, torch.nn.Linear]],
    calib_ids: torch.Tensor,
    dev: torch.device,
) -> tuple[dict[str, HessianStats], dict[str, str]]:
    ptr_to_gid: dict[tuple[str, int, tuple[int, ...]], str] = {}
    name_to_gid: dict[str, str] = {}
    leader_of: dict[str, str] = {}
    unique_hess: dict[str, HessianStats] = {}
    kept_refs: list[torch.Tensor] = []
    recording = True

    def make_hook(name: str, k: int):
        parent = name.rsplit(".", 1)[0]

        def hook(_mod, inp):
            x = inp[0]
            if recording:
                kept_refs.append(x)
                key = (parent, x.data_ptr(), tuple(x.shape))
                gid = ptr_to_gid.get(key)
                if gid is None:
                    gid = f"g{len(unique_hess)}_{name}"
                    ptr_to_gid[key] = gid
                    leader_of[gid] = name
                    unique_hess[gid] = HessianStats(k, dev)
                name_to_gid[name] = gid
            else:
                gid = name_to_gid[name]
            if name == leader_of[gid]:
                unique_hess[gid].update(x)

        return hook

    handles = [
        mod.register_forward_pre_hook(make_hook(n, mod.in_features)) for n, mod in elig
    ]
    for b in range(calib_ids.shape[0]):
        model(calib_ids[b : b + 1].to(dev), use_cache=False)
        if recording:
            kept_refs.clear()
            recording = False
    for h in handles:
        h.remove()
    for h in unique_hess.values():
        h.S = h.S.cpu()
    return {n: unique_hess[name_to_gid[n]] for n, _ in elig}, name_to_gid


@torch.no_grad()
def _run_ptq_arm(
    arm_name: str,
    model: torch.nn.Module,
    elig: list[tuple[str, torch.nn.Linear]],
    orig_weights: dict[str, torch.Tensor],
    hess_stats: dict[str, HessianStats],
    name_to_gid: dict[str, str],
    text_sets: dict[str, dict],
    teacher_cache: dict,
    calib_ids: torch.Tensor,
    target_bpw: float,
    dev: torch.device,
    *,
    smooth_alpha: float = 0.0,
    act_order: bool = False,
    refine_passes: int = 0,
    use_sensitivity: bool = False,
    bits: tuple[int, ...] = (2, 3, 4),
    text_batch_size: int = 4,
) -> tuple[dict, dict[str, HI2V4Tensor]]:
    t0 = time.time()
    cands = list(bits)
    codebook = "gauss_lm"
    factors: dict[
        str,
        tuple[
            torch.Tensor | None,
            torch.Tensor,
            torch.Tensor,
            torch.Tensor | None,
            torch.Tensor | None,
        ],
    ] = {}
    tables: dict[str, TensorTableV4] = {}
    diags: dict[str, torch.Tensor] = {}
    staged: dict[str, tuple[torch.Tensor, str]] = {}

    for n, _ in elig:
        gid = name_to_gid[n]
        if gid not in factors:
            sigma = hess_stats[n].mean().to(dev)
            cs16 = (
                smoothing_scale_v4(sigma.diagonal(), smooth_alpha)
                if smooth_alpha > 0
                else None
            )
            hs_orig = transform_sigma_v4(sigma, cs16)
            d = hs_orig.diagonal().clone()
            perm = torch.argsort(d, descending=True) if act_order else None
            hs_perm = hs_orig[perm][:, perm] if perm is not None else hs_orig
            u = inverse_factor(hs_perm, damp=0.01)
            if hs_perm is not hs_orig:
                del hs_perm
            factors[gid] = (cs16, d, u, perm, hs_orig if refine_passes > 0 else None)
            del sigma

    for n, _mod in elig:
        ck = f"{n}.weight"
        gid = name_to_gid[n]
        cs16, d, _, _, _ = factors[gid]
        wf = orig_weights[ck].to(dev, dtype=torch.float32)
        if cs16 is not None:
            wf = wf * cs16.to(dev, dtype=torch.float32)
        w_rot = rot_1d(wf)
        sses = torch.stack(
            [encode_rows_v4(w_rot, d, nb, codebook).sse for nb in cands]
        ).cpu()
        energy = float((d * (w_rot**2)).sum())
        tables[ck] = TensorTableV4(
            name=ck,
            shape=tuple(w_rot.shape),
            sse=sses,
            candidates=cands,
            energy=energy,
            n_tokens=hess_stats[n].n,
            codebook=codebook,
            col_scale=cs16,
        )
        diags[ck] = d.cpu()
        staged[ck] = (w_rot, gid)

    sens = None
    if use_sensitivity:
        sens_ids = calib_ids[: min(8, calib_ids.shape[0])]
        sens = probe_sensitivity_v4(
            model,
            tables,
            diags,
            sens_ids,
            dev,
            ref_nbits=cands[0],
            batch=2,
            log=lambda msg: print(f"  [{arm_name}] {msg}", flush=True),
        )
        model.to(dev)

    alloc = allocate_global_v4(
        list(tables.values()), target_bpw=target_bpw, sensitivity=sens
    )
    ptq_map: dict[str, HI2V4Tensor] = {}
    for ck, (w_rot, gid) in staged.items():
        cs16, d, u, perm, hs_ref = factors[gid]
        picks = alloc.picks[ck]
        row_nbits = torch.tensor([cands[i] for i in picks.tolist()], dtype=torch.uint8)
        pieces = []
        for ci, nb in enumerate(cands):
            rows = (picks == ci).nonzero().flatten()
            if rows.numel() == 0:
                continue
            enc = encode_rows_v4_gptq(
                w_rot[rows.to(dev)],
                d,
                u,
                nb,
                codebook,
                perm=perm,
                refine_passes=refine_passes,
                hs=hs_ref,
            )
            pieces.append((rows, enc.codes, enc.row_scale))
        ptq_map[ck] = assemble_v4(
            pieces,
            row_nbits=row_nbits,
            k=w_rot.shape[1],
            codebook=codebook,
            col_scale=cs16,
        )

    staged.clear()
    factors.clear()
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    for n, mod in elig:
        ck = f"{n}.weight"
        mod.weight.data.copy_(dequantize_v4(ptq_map[ck], dev).to(mod.weight.dtype))

    text_res, _ = es.eval_text_sets(
        model, text_sets, dev, teacher_cache=teacher_cache, batch_size=text_batch_size
    )
    for n, mod in elig:
        mod.weight.data.copy_(orig_weights[f"{n}.weight"].to(dev))

    mean_kl = sum(text_res[k]["kl_nats"] for k in text_res) / max(len(text_res), 1)
    size_info = es._summarize_quant_dict(ptq_map)
    elapsed = round(time.time() - t0, 2)
    summary = " | ".join(
        f"{k}: ppl={text_res[k]['ppl']:.3f}({text_res[k]['ppl_ratio']:.3f}x) kl={text_res[k]['kl_nats']:.4f} top1={text_res[k]['top1']:.3f}"
        for k in text_res
    )
    print(
        f"[{arm_name}] {summary} | mean_kl={mean_kl:.4f} | bpw={size_info['actual_bpw']:.3f} ({elapsed:.1f}s)",
        flush=True,
    )
    return {
        "arm": arm_name,
        "config": {
            "smooth_alpha": smooth_alpha,
            "act_order": act_order,
            "refine_passes": refine_passes,
            "use_sensitivity": use_sensitivity,
            "bits": cands,
        },
        "elapsed_sec": elapsed,
        "size": size_info,
        "mean_kl": mean_kl,
        "text": text_res,
    }, ptq_map


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, default=Path(DEFAULT_MODEL))
    ap.add_argument("--calib", type=Path, default=Path(DEFAULT_CALIB))
    ap.add_argument("--calib-dir", type=Path, default=DEFAULT_CALIB_DIR)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--save-best-ptq", type=Path, default=None)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--target-bpw", type=float, default=3.5)
    ap.add_argument("--calib-seqs", type=int, default=128)
    ap.add_argument("--seq-len", type=int, default=1024)
    ap.add_argument("--text-batch-size", type=int, default=4)
    args = ap.parse_args()

    t_start = time.time()
    dev = torch.device(args.device)
    tok = AutoTokenizer.from_pretrained(args.model)
    calib_ids = es._load_token_windows(args.calib, tok, args.calib_seqs, args.seq_len)
    text_sets = es._parse_text_sets(
        [
            f"wiki={args.calib_dir / 'heldout_wiki.txt'}:8",
            f"mixed={args.calib_dir / 'heldout_mixed.txt'}:16",
            f"pydocs={args.calib_dir / 'heldout_pydocs.txt'}:8",
        ],
        tok,
        args.seq_len,
    )

    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32).to(
        dev
    )
    model.eval()
    elig = _eligible(model)
    orig_weights = {f"{n}.weight": m.weight.detach().cpu().clone() for n, m in elig}

    print(
        f"Collecting Hessians + FP32 teacher logits ({len(elig)} eligible, dev={dev})...",
        flush=True,
    )
    hess_stats, name_to_gid = _collect_hessians(model, elig, calib_ids, dev)
    teacher_text, teacher_cache = es.eval_text_sets(
        model, text_sets, dev, teacher_cache=None, batch_size=args.text_batch_size
    )
    print(
        "FP32 teacher: "
        + ", ".join(f"{k}={v['ppl']:.3f}" for k, v in teacher_text.items()),
        flush=True,
    )

    results: dict = {
        "model": str(args.model),
        "target_bpw": args.target_bpw,
        "calib_seqs": args.calib_seqs,
        "seq_len": args.seq_len,
        "teacher": teacher_text,
        "arms": {},
    }

    specs = [
        (
            "v40_base",
            dict(
                smooth_alpha=0.0,
                act_order=False,
                refine_passes=0,
                use_sensitivity=False,
                bits=(2, 3, 4),
            ),
        ),
        (
            "v41_smooth05",
            dict(
                smooth_alpha=0.5,
                act_order=False,
                refine_passes=0,
                use_sensitivity=False,
                bits=(2, 3, 4),
            ),
        ),
        (
            "v41_act_order",
            dict(
                smooth_alpha=0.0,
                act_order=True,
                refine_passes=0,
                use_sensitivity=False,
                bits=(2, 3, 4),
            ),
        ),
        (
            "v41_refine2",
            dict(
                smooth_alpha=0.0,
                act_order=False,
                refine_passes=2,
                use_sensitivity=False,
                bits=(2, 3, 4),
            ),
        ),
        (
            "v41_sens",
            dict(
                smooth_alpha=0.0,
                act_order=False,
                refine_passes=0,
                use_sensitivity=True,
                bits=(2, 3, 4),
            ),
        ),
        (
            "v41_bits34",
            dict(
                smooth_alpha=0.0,
                act_order=False,
                refine_passes=0,
                use_sensitivity=False,
                bits=(3, 4),
            ),
        ),
    ]

    best_map: dict[str, HI2V4Tensor] | None = None
    for name, kw in specs:
        arm_res, _ = _run_ptq_arm(
            name,
            model,
            elig,
            orig_weights,
            hess_stats,
            name_to_gid,
            text_sets,
            teacher_cache,
            calib_ids,
            args.target_bpw,
            dev,
            text_batch_size=args.text_batch_size,
            **kw,
        )
        results["arms"][name] = arm_res

    base_kl = results["arms"]["v40_base"]["mean_kl"]
    combo_kw = {
        "smooth_alpha": 0.5
        if results["arms"]["v41_smooth05"]["mean_kl"] < base_kl
        else 0.0,
        "act_order": results["arms"]["v41_act_order"]["mean_kl"] < base_kl,
        "refine_passes": 2
        if results["arms"]["v41_refine2"]["mean_kl"] < base_kl
        else 0,
        "use_sensitivity": results["arms"]["v41_sens"]["mean_kl"] < base_kl,
        "bits": (3, 4)
        if results["arms"]["v41_bits34"]["mean_kl"] < base_kl
        else (2, 3, 4),
    }
    print(f"Selected combo knobs vs base ({base_kl:.4f}): {combo_kw}", flush=True)
    combo_res, best_map = _run_ptq_arm(
        "v41_ptq_combo",
        model,
        elig,
        orig_weights,
        hess_stats,
        name_to_gid,
        text_sets,
        teacher_cache,
        calib_ids,
        args.target_bpw,
        dev,
        text_batch_size=args.text_batch_size,
        **combo_kw,
    )
    results["arms"]["v41_ptq_combo"] = combo_res
    results["selected_combo"] = combo_kw
    results["total_sec"] = round(time.time() - t_start, 2)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2))
    print(f"Wrote {args.out} in {results['total_sec']:.1f}s", flush=True)

    if args.save_best_ptq and best_map is not None:
        args.save_best_ptq.mkdir(parents=True, exist_ok=True)
        torch.save(
            {"tensors": best_map, "dense": {}}, args.save_best_ptq / "final_kl.pt"
        )
        print(
            f"Saved best PTQ workdir to {args.save_best_ptq / 'final_kl.pt'}",
            flush=True,
        )


if __name__ == "__main__":
    main()
