# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the hi2 project
"""End-to-end Qwen3.5-0.8B CPU benchmark comparing HI2 v4.0 vs HI2 v3.2.

Evaluates both data-free (nearest) and calibrated (smooth + GPTQ) paths across
matched modeled and actual serialized bpw targets, isolating:
  - #107: B=128 affine blocks vs B=16/32/64
  - #108: 1D FWHT-128 vs order-16 group Hadamard
  - #111: 2+1 split INT3 vs INT2/INT4 only
  - #112: Gaussian Lloyd-Max vs zero-LUT symmetric uniform grid
  - #119: Larger transform + data-free baseline + GPTQ in transformed domain
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import regex as re
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from hi2.allocate import allocate_global
from hi2.calibrate import (
    ALL_CANDIDATES,
    Config,
    EncodeRequest,
    build_table,
    encode_many,
)
from hi2.checkpoint import DEFAULT_EXCLUDE, is_eligible
from hi2.encode_v4 import (
    TensorTableV4,
    allocate_global_v4,
    encode_rows_v4,
    encode_rows_v4_gptq,
    transform_sigma_v4,
)
from hi2.executor import Executor
from hi2.format import FIELDS, HI2Tensor, dequantize
from hi2.format_v4 import (
    HI2V4Tensor,
    assemble_v4,
    dequantize_v4,
    tensor_bpw_v4,
    tensor_nbytes_v4,
)
from hi2.hessian import HessianStats, inverse_factor
from hi2.stats import ColumnStats
from hi2.transform import rot_1d

DEFAULT_MODEL = (
    "/home/chenco_adm/.cache/huggingface/hub/"
    "models--Qwen--Qwen3.5-0.8B/snapshots/2fc06364715b967f1860aea9cf38778875588b17"
)
DEFAULT_CALIB = "/home/chenco_adm/w4a8_runs/inkling-hi2/stage4/calib/calib.txt"
DEFAULT_EVAL = "/home/chenco_adm/w4a8_runs/inkling-hi2/stage4/calib/heldout_wiki.txt"


def _load_token_windows(
    path: Path, tokenizer, n_seq: int, seq_len: int
) -> torch.Tensor:
    text = path.read_text()
    ids = tokenizer(text, return_tensors="pt", add_special_tokens=False).input_ids[0]
    need = n_seq * seq_len
    if ids.numel() < need:
        raise ValueError(f"{path}: {ids.numel()} tokens < {need}")
    return ids[:need].reshape(n_seq, seq_len)


def _tensor_nbytes_v32(t: HI2Tensor) -> int:
    total = sum(getattr(t, f).numel() * getattr(t, f).element_size() for f in FIELDS)
    if t.col_scale is not None:
        total += t.col_scale.numel() * t.col_scale.element_size()
    return int(total)


def _tensor_bpw_v32(t: HI2Tensor) -> float:
    from hi2.format import tensor_bpw

    return tensor_bpw(t)


def _smoothing_from_diag(diag: torch.Tensor, alpha: float) -> torch.Tensor | None:
    if alpha <= 0:
        return None
    d = diag.float().clamp_min(1e-12)
    s = (d / d.log().mean().exp()).pow(alpha / 2.0).clamp(0.05, 20.0)
    return s.to(torch.float16).cpu()


@torch.no_grad()
def _collect_stats_and_teacher(
    model,
    elig: list[tuple[str, torch.nn.Linear]],
    calib_ids: torch.Tensor,
    eval_ids: torch.Tensor,
):
    col_stats: dict[str, ColumnStats] = {}
    hess_stats: dict[str, HessianStats] = {}
    ptr_to_gid: dict[tuple[str, int, tuple[int, ...]], str] = {}
    name_to_gid: dict[str, str] = {}
    leader_of: dict[str, str] = {}
    unique_hess: dict[str, HessianStats] = {}
    unique_cols: dict[str, ColumnStats] = {}
    kept_refs: list[torch.Tensor] = []
    recording_groups = True

    def make_hook(name: str, k: int):
        parent = name.rsplit(".", 1)[0]

        def hook(_mod, inp):
            x = inp[0]
            if recording_groups:
                kept_refs.append(x)
                key = (parent, x.data_ptr(), tuple(x.shape))
                gid = ptr_to_gid.get(key)
                if gid is None:
                    gid = f"g{len(unique_hess)}_{name}"
                    ptr_to_gid[key] = gid
                    leader_of[gid] = name
                    unique_hess[gid] = HessianStats(k)
                    unique_cols[gid] = ColumnStats(k)
                name_to_gid[name] = gid
            else:
                gid = name_to_gid[name]
            if name == leader_of[gid]:
                unique_hess[gid].update(x)
                unique_cols[gid].update(x)

        return hook

    handles = [
        mod.register_forward_pre_hook(make_hook(n, mod.in_features)) for n, mod in elig
    ]
    for b in range(calib_ids.shape[0]):
        model(calib_ids[b : b + 1])
        if recording_groups:
            kept_refs.clear()
            recording_groups = False
    for h in handles:
        h.remove()

    for name, _ in elig:
        gid = name_to_gid[name]
        col_stats[name] = unique_cols[gid]
        hess_stats[name] = unique_hess[gid]

    # Cache fp32 teacher outputs on held-out eval windows
    teacher_log_probs = []
    teacher_argmax = []
    nll_sum = 0.0
    tok_count = 0
    bs = 2
    for i in range(0, eval_ids.shape[0], bs):
        batch = eval_ids[i : i + bs]
        logits = model(batch).logits[:, :-1, :].float()
        labels = batch[:, 1:]
        lp = F.log_softmax(logits, dim=-1)
        nll = -lp.gather(-1, labels.unsqueeze(-1)).squeeze(-1)
        nll_sum += float(nll.sum())
        tok_count += int(labels.numel())
        teacher_log_probs.append(lp.cpu())
        teacher_argmax.append(logits.argmax(dim=-1).cpu())
    fp32_ppl = math.exp(nll_sum / tok_count)
    return (
        col_stats,
        hess_stats,
        name_to_gid,
        teacher_log_probs,
        teacher_argmax,
        fp32_ppl,
    )


@torch.no_grad()
def _eval_student(
    model,
    eval_ids: torch.Tensor,
    teacher_log_probs: list[torch.Tensor],
    teacher_argmax: list[torch.Tensor],
    fp32_ppl: float,
) -> dict[str, float]:
    nll_sum = 0.0
    kl_sum = 0.0
    agree_sum = 0
    tok_count = 0
    bs = 2
    for bi, i in enumerate(range(0, eval_ids.shape[0], bs)):
        batch = eval_ids[i : i + bs]
        logits = model(batch).logits[:, :-1, :].float()
        labels = batch[:, 1:]
        lp_s = F.log_softmax(logits, dim=-1)
        lp_t = teacher_log_probs[bi]
        p_t = lp_t.exp()
        nll = -lp_s.gather(-1, labels.unsqueeze(-1)).squeeze(-1)
        kl = (p_t * (lp_t - lp_s)).sum(dim=-1)
        agree = (logits.argmax(dim=-1) == teacher_argmax[bi]).sum()
        nll_sum += float(nll.sum())
        kl_sum += float(kl.sum())
        agree_sum += int(agree)
        tok_count += int(labels.numel())
    ppl = math.exp(nll_sum / tok_count)
    return {
        "ppl": ppl,
        "ppl_ratio": ppl / fp32_ppl,
        "kl_nats": kl_sum / tok_count,
        "top1": agree_sum / tok_count,
    }


def _apply_dequant_v32(orig_weights, mods, quant_tensors: dict[str, HI2Tensor]):
    total_w = 0
    total_bytes = 0
    nb_counts = {2: 0, 4: 0}
    tot_rows = 0
    for name, mod in mods.items():
        qt = quant_tensors[name]
        mod.weight.data.copy_(dequantize(qt).to(dtype=orig_weights[name].dtype))
        r, k = qt.shape
        total_w += r * k
        total_bytes += _tensor_nbytes_v32(qt)
        for nb in (2, 4):
            nb_counts[nb] += int((qt.row_nbits == nb).sum())
        tot_rows += r
    return {
        "modeled_bpw": sum(
            _tensor_bpw_v32(qt) * (qt.shape[0] * qt.shape[1])
            for qt in quant_tensors.values()
        )
        / total_w,
        "actual_bytes": total_bytes,
        "actual_bpw": (total_bytes * 8.0) / total_w,
        "frac_by_bits": {str(k): v / tot_rows for k, v in nb_counts.items() if v > 0},
    }


def _apply_dequant_v4(orig_weights, mods, quant_tensors: dict[str, HI2V4Tensor]):
    total_w = 0
    total_bytes = 0
    nb_counts = {2: 0, 3: 0, 4: 0}
    tot_rows = 0
    for name, mod in mods.items():
        qt = quant_tensors[name]
        mod.weight.data.copy_(dequantize_v4(qt).to(dtype=orig_weights[name].dtype))
        r, k = qt.shape
        total_w += r * k
        total_bytes += tensor_nbytes_v4(qt)
        for nb in (2, 3, 4):
            nb_counts[nb] += int((qt.row_nbits == nb).sum())
        tot_rows += r
    return {
        "modeled_bpw": sum(
            tensor_bpw_v4(qt) * (qt.shape[0] * qt.shape[1])
            for qt in quant_tensors.values()
        )
        / total_w,
        "actual_bytes": total_bytes,
        "actual_bpw": (total_bytes * 8.0) / total_w,
        "frac_by_bits": {str(k): v / tot_rows for k, v in nb_counts.items() if v > 0},
    }


def _run_v32_family(
    orig_weights: dict[str, torch.Tensor],
    mods: dict[str, torch.nn.Linear],
    col_stats: dict[str, ColumnStats] | None,
    hess_stats: dict[str, HessianStats] | None,
    name_to_gid: dict[str, str],
    candidates: list[tuple[int, int]],
    smooth: float,
    rounding: str,
    targets: list[float],
    ex: Executor,
    effort: str = "fast",
    refine_passes: int = 0,
    tables_cache: dict | None = None,
) -> dict[float, tuple[dict[str, HI2Tensor], float]]:
    t0 = time.time()
    cfg = Config(
        candidates=candidates,
        rotation="on",
        smooth=smooth,
        rounding=rounding,
        refine_passes=refine_passes,
        effort=effort,
    )
    if tables_cache is not None and "tables" in tables_cache:
        tables = tables_cache["tables"]
        t_table = tables_cache["t_table"]
    else:
        tables = {}
        for name, w in orig_weights.items():
            cs = None if col_stats is None else col_stats[name]
            tables[name] = build_table(name, w, cs, cfg, ex)
        t_table = time.time() - t0
        if tables_cache is not None:
            tables_cache["tables"] = tables
            tables_cache["t_table"] = t_table

    sigmas = (
        None
        if hess_stats is None
        else {name: hess_stats[name].mean() for name in orig_weights}
    )
    out = {}
    for target in targets:
        t1 = time.time()
        alloc = allocate_global(list(tables.values()), target_bpw=target)
        reqs = [
            EncodeRequest(
                w=orig_weights[name],
                stats=None if col_stats is None else col_stats[name],
                table=tables[name],
                picks=alloc.picks[name],
                sigma=None if sigmas is None else sigmas[name],
                sigma_id=name_to_gid.get(name),
            )
            for name in orig_weights
        ]
        qts = encode_many(reqs, cfg, ex)
        qmap = dict(zip(orig_weights.keys(), qts))
        out[target] = (qmap, t_table + (time.time() - t1))
    return out


def _run_v4_family(
    orig_weights: dict[str, torch.Tensor],
    hess_stats: dict[str, HessianStats] | None,
    name_to_gid: dict[str, str],
    candidates: list[int],
    codebook: str,
    smooth: float,
    use_gptq: bool,
    targets: list[float],
) -> dict[float, tuple[dict[str, HI2V4Tensor], float]]:
    t0 = time.time()
    # Precompute smoothed/rotated weights, diag, and optional GPTQ inverse factors once per group.
    factors: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    prepared: dict[
        str, tuple[torch.Tensor, torch.Tensor | None, torch.Tensor, torch.Tensor | None]
    ] = {}
    tables: dict[str, TensorTableV4] = {}
    cached_gptq: dict[tuple[str, int], object] = {}

    for name, w in orig_weights.items():
        r, k = w.shape
        if hess_stats is not None and smooth > 0:
            cs16 = _smoothing_from_diag(hess_stats[name].mean().diagonal(), smooth)
            wf = w.float() * cs16.float()
        else:
            cs16 = None
            wf = w.float()
        w_rot = rot_1d(wf)

        if hess_stats is not None:
            gid = name_to_gid[name]
            cs_key = None if cs16 is None else cs16.numpy().tobytes()
            fk = (gid, cs_key)
            if fk not in factors:
                hs = transform_sigma_v4(hess_stats[name].mean(), cs16)
                d = hs.diagonal().clone()
                u = inverse_factor(hs, damp=0.01) if use_gptq else None
                factors[fk] = (d, u)
            d, u = factors[fk]
            n_tok = hess_stats[name].n
        else:
            d = torch.ones(k, dtype=torch.float32)
            u = None
            n_tok = 0

        prepared[name] = (w_rot, cs16, d, u)
        sses = torch.stack(
            [encode_rows_v4(w_rot, d, nb, codebook).sse for nb in candidates]
        )
        energy = float((d * (w_rot**2)).sum())
        tables[name] = TensorTableV4(
            name=name,
            shape=(r, k),
            sse=sses,
            candidates=list(candidates),
            energy=energy,
            n_tokens=n_tok,
            codebook=codebook,
            col_scale=cs16,
        )

    # Pre-encode all (name, nb) once if GPTQ is enabled so multiple targets reuse exact rows.
    if use_gptq:
        for name, (w_rot, _cs16, d, u) in prepared.items():
            for nb in candidates:
                cached_gptq[(name, nb)] = encode_rows_v4_gptq(w_rot, d, u, nb, codebook)
    else:
        for name, (w_rot, _cs16, d, _u) in prepared.items():
            for nb in candidates:
                cached_gptq[(name, nb)] = encode_rows_v4(w_rot, d, nb, codebook)

    t_prep = time.time() - t0
    out = {}
    for target in targets:
        t1 = time.time()
        alloc = allocate_global_v4(list(tables.values()), target_bpw=target)
        qmap: dict[str, HI2V4Tensor] = {}
        for name, (w_rot, cs16, _d, _u) in prepared.items():
            r, k = w_rot.shape
            picks = alloc.picks[name]
            row_nbits = torch.tensor(
                [candidates[i] for i in picks.tolist()], dtype=torch.uint8
            )
            pieces = []
            for ci, nb in enumerate(candidates):
                rows = (picks == ci).nonzero().flatten()
                if rows.numel() == 0:
                    continue
                enc = cached_gptq[(name, nb)]
                pieces.append((rows, enc.codes[rows], enc.row_scale[rows]))
            qmap[name] = assemble_v4(
                pieces, row_nbits=row_nbits, k=k, codebook=codebook, col_scale=cs16
            )
        out[target] = (qmap, t_prep + (time.time() - t1))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, default=Path(DEFAULT_MODEL))
    ap.add_argument("--calib", type=Path, default=Path(DEFAULT_CALIB))
    ap.add_argument("--eval", type=Path, default=Path(DEFAULT_EVAL))
    ap.add_argument("--calib-seqs", type=int, default=12)
    ap.add_argument("--eval-seqs", type=int, default=6)
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--effort", choices=("fast", "normal", "max"), default="fast")
    ap.add_argument("--v32-default-only", action="store_true")
    ap.add_argument(
        "--out",
        type=Path,
        default=Path("experiments/results/v4_vs_v32_qwen35_08b.json"),
    )
    args = ap.parse_args()

    t_start = time.time()
    tok = AutoTokenizer.from_pretrained(args.model)
    calib_ids = _load_token_windows(args.calib, tok, args.calib_seqs, args.seq_len)
    eval_ids = _load_token_windows(args.eval, tok, args.eval_seqs, args.seq_len)

    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32)
    model.eval()

    excl = re.compile(DEFAULT_EXCLUDE + r"|visual|mtp")
    elig: list[tuple[str, torch.nn.Linear]] = [
        (n, m)
        for n, m in model.named_modules()
        if isinstance(m, torch.nn.Linear)
        and is_eligible(n + ".weight", m.weight.shape, m.weight.dtype, None, excl)
    ]
    mods = dict(elig)
    orig_weights = {n: m.weight.detach().clone() for n, m in elig}
    total_weights = sum(w.numel() for w in orig_weights.values())
    print(
        f"model={args.model.name} eligible={len(elig)} linear_weights={total_weights:,}",
        flush=True,
    )

    t0 = time.time()
    col_stats, hess_stats, name_to_gid, t_lp, t_arg, fp32_ppl = (
        _collect_stats_and_teacher(model, elig, calib_ids, eval_ids)
    )
    print(f"teacher fp32 ppl={fp32_ppl:.4f} (prep {time.time() - t0:.1f}s)", flush=True)

    ex = Executor(["cpu"])
    df_targets = [3.0, 3.5, 4.0]
    cal_targets = [3.0, 3.5]

    runs = []

    def evaluate_family(
        label: str, family_map: dict[float, tuple[dict, float]], is_v4: bool
    ):
        for target, (qmap, q_sec) in family_map.items():
            stats = (
                _apply_dequant_v4(orig_weights, mods, qmap)
                if is_v4
                else _apply_dequant_v32(orig_weights, mods, qmap)
            )
            t_ev0 = time.time()
            ev = _eval_student(model, eval_ids, t_lp, t_arg, fp32_ppl)
            ev_sec = time.time() - t_ev0
            rec = {
                "name": f"{label}@{target:.2f}",
                "family": label,
                "target_bpw": target,
                "quant_sec": round(q_sec, 2),
                "eval_sec": round(ev_sec, 2),
                **stats,
                **ev,
            }
            runs.append(rec)
            print(
                f"  {rec['name']:26s} mod={rec['modeled_bpw']:.4f} act={rec['actual_bpw']:.4f} "
                f"ppl={rec['ppl']:.3f} ({rec['ppl_ratio']:.3f}x) kl={rec['kl_nats']:.4f} "
                f"top1={rec['top1']:.3f} q={q_sec:.1f}s",
                flush=True,
            )

    if args.v32_default_only:
        cal_cache: dict = {}
        evaluate_family(
            f"v32_df_{args.effort}",
            _run_v32_family(
                orig_weights,
                mods,
                None,
                None,
                name_to_gid,
                ALL_CANDIDATES,
                0.0,
                "nearest",
                df_targets,
                ex,
                effort=args.effort,
            ),
            is_v4=False,
        )
        evaluate_family(
            f"v32_gptq_{args.effort}_r0",
            _run_v32_family(
                orig_weights,
                mods,
                col_stats,
                hess_stats,
                name_to_gid,
                ALL_CANDIDATES,
                0.5,
                "gptq",
                cal_targets,
                ex,
                effort=args.effort,
                refine_passes=0,
                tables_cache=cal_cache,
            ),
            is_v4=False,
        )
        evaluate_family(
            f"v32_gptq_{args.effort}_r2",
            _run_v32_family(
                orig_weights,
                mods,
                col_stats,
                hess_stats,
                name_to_gid,
                ALL_CANDIDATES,
                0.5,
                "gptq",
                cal_targets,
                ex,
                effort=args.effort,
                refine_passes=2,
                tables_cache=cal_cache,
            ),
            is_v4=False,
        )
    else:
        # 1. Data-free paths (#119 Idea 2)
        evaluate_family(
            "v32_df",
            _run_v32_family(
                orig_weights,
                mods,
                None,
                None,
                name_to_gid,
                ALL_CANDIDATES,
                0.0,
                "nearest",
                df_targets,
                ex,
                effort=args.effort,
            ),
            is_v4=False,
        )
        evaluate_family(
            "v4_df_lm_24",
            _run_v4_family(
                orig_weights,
                None,
                name_to_gid,
                [2, 4],
                "gauss_lm",
                0.0,
                False,
                df_targets,
            ),
            is_v4=True,
        )
        evaluate_family(
            "v4_df_lm_234",
            _run_v4_family(
                orig_weights,
                None,
                name_to_gid,
                [2, 3, 4],
                "gauss_lm",
                0.0,
                False,
                df_targets,
            ),
            is_v4=True,
        )
        evaluate_family(
            "v4_df_uni_234",
            _run_v4_family(
                orig_weights,
                None,
                name_to_gid,
                [2, 3, 4],
                "uniform_sym",
                0.0,
                False,
                df_targets,
            ),
            is_v4=True,
        )

        # 2. Calibrated + GPTQ paths (#107, #108, #111, #112, #119)
        evaluate_family(
            "v32_gptq",
            _run_v32_family(
                orig_weights,
                mods,
                col_stats,
                hess_stats,
                name_to_gid,
                ALL_CANDIDATES,
                0.5,
                "gptq",
                cal_targets,
                ex,
                effort=args.effort,
            ),
            is_v4=False,
        )
        evaluate_family(
            "v32_b128_gptq",
            _run_v32_family(
                orig_weights,
                mods,
                col_stats,
                hess_stats,
                name_to_gid,
                ALL_CANDIDATES + [(2, 128), (4, 128)],
                0.5,
                "gptq",
                cal_targets,
                ex,
                effort=args.effort,
            ),
            is_v4=False,
        )
        evaluate_family(
            "v4_gptq_lm_24_s05",
            _run_v4_family(
                orig_weights,
                hess_stats,
                name_to_gid,
                [2, 4],
                "gauss_lm",
                0.5,
                True,
                cal_targets,
            ),
            is_v4=True,
        )
        evaluate_family(
            "v4_gptq_lm_234_s05",
            _run_v4_family(
                orig_weights,
                hess_stats,
                name_to_gid,
                [2, 3, 4],
                "gauss_lm",
                0.5,
                True,
                cal_targets,
            ),
            is_v4=True,
        )
        evaluate_family(
            "v4_gptq_lm_234_s00",
            _run_v4_family(
                orig_weights,
                hess_stats,
                name_to_gid,
                [2, 3, 4],
                "gauss_lm",
                0.0,
                True,
                cal_targets,
            ),
            is_v4=True,
        )
        evaluate_family(
            "v4_gptq_uni_234_s05",
            _run_v4_family(
                orig_weights,
                hess_stats,
                name_to_gid,
                [2, 3, 4],
                "uniform_sym",
                0.5,
                True,
                cal_targets,
            ),
            is_v4=True,
        )

    payload = {
        "model": str(args.model),
        "calib_tokens": args.calib_seqs * args.seq_len,
        "eval_tokens": args.eval_seqs * args.seq_len,
        "eligible_layers": len(elig),
        "total_linear_weights": total_weights,
        "fp32_ppl": fp32_ppl,
        "v32_effort": args.effort,
        "total_sec": round(time.time() - t_start, 2),
        "runs": runs,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2))
    print(f"wrote {args.out} in {payload['total_sec']:.1f}s")


if __name__ == "__main__":
    main()
