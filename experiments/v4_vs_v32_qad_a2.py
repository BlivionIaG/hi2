# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the hi2 project
"""Controlled Qwen3.5-0.8B QAD benchmark: HI2 v4.0 (PTQ + QAD + final-KL) vs HI2 v3.2 default.

Runs both arms on identical calibration/QAD windows, eligible layers, and held-out
teacher logits across multi-domain held-out text sets (wiki + mixed). Supports
``--smoke-cpu`` for fast end-to-end CPU verification or 2-GPU execution on ``par1-cs25``.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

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
from hi2.finalkl import final_kl
from hi2.format import FIELDS, HI2Tensor, dequantize, tensor_bpw
from hi2.format_v4 import (
    HI2V4Tensor,
    assemble_v4,
    dequantize_v4,
    tensor_bpw_v4,
    tensor_nbytes_v4,
)
from hi2.hessian import HessianStats, inverse_factor
from hi2.qad import QadConfig, qad_layerwise
from hi2.qad_v4 import final_kl_v4, qad_layerwise_v4
from hi2.stats import ColumnStats
from hi2.transform import rot_1d

DEFAULT_MODEL = (
    "/home/chenco_adm/.cache/huggingface/hub/"
    "models--Qwen--Qwen3.5-0.8B/snapshots/2fc06364715b967f1860aea9cf38778875588b17"
)
DEFAULT_CALIB = "/home/chenco_adm/w4a8_runs/inkling-hi2/stage4/calib/calib.txt"
DEFAULT_EVAL = "/home/chenco_adm/w4a8_runs/inkling-hi2/stage4/calib/heldout_wiki.txt"
DEFAULT_EVAL_MIXED = (
    "/home/chenco_adm/w4a8_runs/inkling-hi2/stage4/calib/heldout_mixed.txt"
)
DEFAULT_PROMPTS = (
    "The capital of France is",
    "def fibonacci(n):",
)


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


def _eligible(
    model: torch.nn.Module,
) -> tuple[list[tuple[str, torch.nn.Linear]], object]:
    excl = re.compile(DEFAULT_EXCLUDE + r"|visual|mtp")
    elig = [
        (n, m)
        for n, m in model.named_modules()
        if isinstance(m, torch.nn.Linear)
        and is_eligible(n + ".weight", m.weight.shape, m.weight.dtype, None, excl)
    ]
    return elig, excl


@torch.no_grad()
def _collect_stats_and_teacher(
    model: torch.nn.Module,
    elig: list[tuple[str, torch.nn.Linear]],
    calib_ids: torch.Tensor,
    eval_sets: dict[str, torch.Tensor],
    dev: torch.device,
):
    model.to(dev)
    model.eval()
    col_stats: dict[str, ColumnStats] = {}
    hess_stats: dict[str, HessianStats] = {}
    ptr_to_gid: dict[tuple[str, int, tuple[int, ...]], str] = {}
    name_to_gid: dict[str, str] = {}
    leader_of: dict[str, str] = {}
    unique_hess: dict[str, HessianStats] = {}
    unique_cols: dict[str, ColumnStats] = {}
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
                    unique_cols[gid] = ColumnStats(k, dev)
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
        model(calib_ids[b : b + 1].to(dev), use_cache=False)
        if recording:
            kept_refs.clear()
            recording = False
    for h in handles:
        h.remove()

    for h in unique_hess.values():
        h.S = h.S.cpu()
    for c in unique_cols.values():
        c.S = c.S.cpu()
    for n, _ in elig:
        gid = name_to_gid[n]
        col_stats[n] = unique_cols[gid]
        hess_stats[n] = unique_hess[gid]

    teacher: dict[str, tuple[list[torch.Tensor], list[torch.Tensor], float]] = {}
    for label, ids in eval_sets.items():
        t_lp, t_arg = [], []
        nll_sum = 0.0
        tok_count = 0
        for i in range(ids.shape[0]):
            batch = ids[i : i + 1].to(dev)
            logits = model(batch, use_cache=False).logits[:, :-1, :].float()
            labels = batch[:, 1:]
            lp = F.log_softmax(logits, dim=-1)
            nll_sum += float(-lp.gather(-1, labels.unsqueeze(-1)).squeeze(-1).sum())
            tok_count += int(labels.numel())
            t_lp.append(lp.cpu())
            t_arg.append(logits.argmax(dim=-1).cpu())
        teacher[label] = (t_lp, t_arg, math.exp(nll_sum / tok_count))

    model.cpu()
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return col_stats, hess_stats, name_to_gid, teacher


@torch.no_grad()
def _eval_model(
    model: torch.nn.Module,
    tokenizer,
    eval_sets: dict[str, torch.Tensor],
    teacher: dict[str, tuple[list[torch.Tensor], list[torch.Tensor], float]],
    dev: torch.device,
) -> dict:
    model.to(dev)
    model.eval()
    per_set: dict[str, dict] = {}
    for label, ids in eval_sets.items():
        t_lp, t_arg, fp32_ppl = teacher[label]
        nll_sum = 0.0
        kl_sum = 0.0
        agree_sum = 0
        tok_count = 0
        for bi in range(ids.shape[0]):
            batch = ids[bi : bi + 1].to(dev)
            logits = model(batch, use_cache=False).logits[:, :-1, :].float().cpu()
            labels = ids[bi : bi + 1][:, 1:]
            lp_s = F.log_softmax(logits, dim=-1)
            lp_t = t_lp[bi]
            p_t = lp_t.exp()
            nll_sum += float(-lp_s.gather(-1, labels.unsqueeze(-1)).squeeze(-1).sum())
            kl_sum += float((p_t * (lp_t - lp_s)).sum(dim=-1).sum())
            agree_sum += int((logits.argmax(dim=-1) == t_arg[bi]).sum())
            tok_count += int(labels.numel())
        ppl = math.exp(nll_sum / tok_count)
        per_set[label] = {
            "fp32_ppl": fp32_ppl,
            "ppl": ppl,
            "ppl_ratio": ppl / fp32_ppl,
            "kl_nats": kl_sum / tok_count,
            "top1": agree_sum / tok_count,
        }

    gens = {}
    for p in DEFAULT_PROMPTS:
        enc = tokenizer(p, return_tensors="pt").to(dev)
        out = model.generate(
            **enc,
            max_new_tokens=20,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
        gens[p] = tokenizer.decode(
            out[0, enc["input_ids"].shape[1] :], skip_special_tokens=True
        )

    model.cpu()
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    primary = per_set.get("wiki") or next(iter(per_set.values()))
    return {
        **primary,
        **per_set,
        "generations": gens,
    }


def _stats_v32(qmap: dict[str, HI2Tensor]) -> dict:
    total_w = sum(t.shape[0] * t.shape[1] for t in qmap.values())
    total_bytes = sum(_tensor_nbytes_v32(t) for t in qmap.values())
    nb_counts = {2: 0, 4: 0, 8: 0}
    tot_rows = 0
    for t in qmap.values():
        tot_rows += t.shape[0]
        for nb in nb_counts:
            nb_counts[nb] += int((t.row_nbits == nb).sum())
    return {
        "modeled_bpw": sum(
            tensor_bpw(t) * (t.shape[0] * t.shape[1]) for t in qmap.values()
        )
        / total_w,
        "actual_bytes": total_bytes,
        "actual_bpw": (total_bytes * 8.0) / total_w,
        "body_mib": total_bytes / (1024.0 * 1024.0),
        "frac_by_bits": {str(k): v / tot_rows for k, v in nb_counts.items() if v > 0},
    }


def _stats_v4(qmap: dict[str, HI2V4Tensor]) -> dict:
    total_w = sum(t.shape[0] * t.shape[1] for t in qmap.values())
    total_bytes = sum(tensor_nbytes_v4(t) for t in qmap.values())
    nb_counts = {2: 0, 3: 0, 4: 0}
    tot_rows = 0
    for t in qmap.values():
        tot_rows += t.shape[0]
        for nb in nb_counts:
            nb_counts[nb] += int((t.row_nbits == nb).sum())
    return {
        "modeled_bpw": sum(
            tensor_bpw_v4(t) * (t.shape[0] * t.shape[1]) for t in qmap.values()
        )
        / total_w,
        "actual_bytes": total_bytes,
        "actual_bpw": (total_bytes * 8.0) / total_w,
        "body_mib": total_bytes / (1024.0 * 1024.0),
        "frac_by_bits": {str(k): v / tot_rows for k, v in nb_counts.items() if v > 0},
    }


@torch.no_grad()
def _apply_weights_and_norms(
    model_path: Path,
    qmap: dict,
    dense_norms: dict[str, torch.Tensor],
    is_v4: bool,
) -> torch.nn.Module:
    model = AutoModelForCausalLM.from_pretrained(model_path, dtype=torch.float32)
    model.eval()
    deq = dequantize_v4 if is_v4 else dequantize
    for name, mod in model.named_modules():
        if isinstance(mod, torch.nn.Linear):
            ck = f"{name}.weight"
            if ck in qmap:
                mod.weight.data.copy_(deq(qmap[ck]).to(mod.weight.dtype))
    for name, val in dense_norms.items():
        prm = model.get_parameter(name)
        prm.data.copy_(val.to(prm.dtype))
    return model


def _load_or_init_qad_stats_for_v32(
    elig: list[tuple[str, torch.nn.Linear]],
    col_stats: dict[str, ColumnStats],
    hess_stats: dict[str, HessianStats],
    name_to_gid: dict[str, str],
    workdir: Path,
) -> None:
    """Populate ``workdir/stats`` and ``workdir/hessian`` for :func:`hi2.qad.qad_layerwise`."""
    from hi2.cache import sigma_payload
    from hi2.checkpoint import table_hessian_path, table_stats_path

    (workdir / "stats").mkdir(parents=True, exist_ok=True)
    (workdir / "hessian").mkdir(parents=True, exist_ok=True)
    leader_hp: dict[str, Path] = {}
    for n, _ in elig:
        ck = f"{n}.weight"
        gid = name_to_gid[n]
        hp = table_hessian_path(workdir, ck)
        if hp.exists() or hp.is_symlink():
            hp.unlink()
        if gid not in leader_hp:
            torch.save(sigma_payload(hess_stats[n].mean(), hess_stats[n].n), hp)
            leader_hp[gid] = hp
        else:
            hp.symlink_to(leader_hp[gid].name)
        sp = table_stats_path(workdir, ck)
        torch.save(col_stats[n].state(), sp)


def _fmt_ev(tag: str, ev: dict, extra: str = "") -> str:
    parts = [f"[{tag}]"]
    for k in ("wiki", "mixed"):
        if k in ev:
            s = ev[k]
            parts.append(
                f"{k}: ppl={s['ppl']:.3f}({s['ppl_ratio']:.3f}x) kl={s['kl_nats']:.4f} top1={s['top1']:.3f}"
            )
    if extra:
        parts.append(extra)
    return " | ".join(parts)


def _run_arm_v32(
    args,
    tok,
    qad_ids: torch.Tensor,
    eval_sets: dict[str, torch.Tensor],
    col_stats: dict[str, ColumnStats],
    hess_stats: dict[str, HessianStats],
    name_to_gid: dict[str, str],
    teacher: dict[str, tuple[list[torch.Tensor], list[torch.Tensor], float]],
    ex: Executor,
) -> dict:
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32)
    model.eval()
    elig, excl = _eligible(model)
    orig_weights = {f"{n}.weight": m.weight.detach().clone() for n, m in elig}

    t0 = time.time()
    cfg = Config(
        candidates=ALL_CANDIDATES,
        rotation="auto",
        smooth=0.5,
        rounding="gptq",
        refine_passes=args.v32_refine,
        effort=args.v32_effort,
    )
    tables = {
        ck: build_table(ck, orig_weights[ck], col_stats[ck[:-7]], cfg, ex)
        for ck in orig_weights
    }
    alloc = allocate_global(list(tables.values()), target_bpw=args.target_bpw)
    sigmas = {ck: hess_stats[ck[:-7]].mean() for ck in orig_weights}
    reqs = [
        EncodeRequest(
            w=orig_weights[ck],
            stats=col_stats[ck[:-7]],
            table=tables[ck],
            picks=alloc.picks[ck],
            sigma=sigmas[ck],
            sigma_id=name_to_gid[ck[:-7]],
        )
        for ck in orig_weights
    ]
    ptq_map = dict(zip(orig_weights.keys(), encode_many(reqs, cfg, ex)))
    ptq_sec = time.time() - t0
    print(
        f"[v32] PTQ complete in {ptq_sec:.1f}s ({_stats_v32(ptq_map)['modeled_bpw']:.4f} bpw)",
        flush=True,
    )

    m_ptq = _apply_weights_and_norms(args.model, ptq_map, {}, is_v4=False)
    ev_ptq = _eval_model(m_ptq, tok, eval_sets, teacher, ex.primary)
    del m_ptq
    gc.collect()
    print(_fmt_ev("v32 PTQ", ev_ptq), flush=True)

    arm_work = args.workdir / "v32"
    _load_or_init_qad_stats_for_v32(elig, col_stats, hess_stats, name_to_gid, arm_work)
    qc = QadConfig(
        steps=args.qad_steps,
        batch=args.qad_batch,
        val=args.qad_val,
        lr_w=args.lr_w,
        lr_p=args.v32_lr_p,
        latent_units="step",
        init="weights",
        dtype=args.qad_dtype,
        final_kl=args.final_kl,
        final_batch=args.final_batch,
        final_lr_p=args.v32_final_lr_p,
        final_lr_norm=args.final_lr_norm,
        seed=args.seed,
    )
    qad_cfg = Config(
        candidates=ALL_CANDIDATES,
        rotation="auto",
        smooth=0.5,
        rounding="gptq",
        refine_passes=0,
        effort=args.v32_effort,
    )

    tq0 = time.time()
    q_res = qad_layerwise(
        model,
        qad_ids,
        tables,
        alloc.picks,
        qad_cfg,
        qc,
        ex,
        arm_work,
        None,
        excl,
        lambda n: n,
        "v32_bench",
        limit_layers=args.limit_layers,
        log=print,
        qdir=arm_work / "qad",
    )
    qad_sec = time.time() - tq0
    lw_map = dict(ptq_map)
    lw_map.update(q_res.tensors)
    m_lw = _apply_weights_and_norms(args.model, lw_map, q_res.dense, is_v4=False)
    ev_lw = _eval_model(m_lw, tok, eval_sets, teacher, ex.primary)
    del m_lw
    gc.collect()
    print(_fmt_ev("v32 QAD-LW", ev_lw, f"({qad_sec:.1f}s)"), flush=True)

    tf0 = time.time()
    ev_fk = None
    fk_info = None
    fk_map = lw_map
    fk_dense = dict(q_res.dense)
    if args.final_kl > 0:
        hi_path = arm_work / "qad" / "head_inputs.pt"
        head_inputs = None
        if hi_path.exists():
            rec = torch.load(hi_path, weights_only=False)
            head_inputs = rec.get("head_inputs")
        train_idx, val_idx = (
            list(range(qad_ids.shape[0] - qc.val)),
            list(range(qad_ids.shape[0] - qc.val, qad_ids.shape[0])),
        )
        fk_map, fk_dense, fk_info = final_kl(
            model,
            qad_ids,
            train_idx,
            val_idx,
            lw_map,
            q_res.dense,
            qc,
            [ex.primary],
            lambda n: n,
            log=print,
            head_inputs=head_inputs,
        )
        torch.save({"tensors": fk_map, "dense": fk_dense}, arm_work / "final_kl.pt")
        m_fk = _apply_weights_and_norms(args.model, fk_map, fk_dense, is_v4=False)
        ev_fk = _eval_model(m_fk, tok, eval_sets, teacher, ex.primary)
        del m_fk
        gc.collect()
        print(_fmt_ev("v32 Final-KL", ev_fk, f"({time.time() - tf0:.1f}s)"), flush=True)

    del model
    gc.collect()
    if ex.primary.type == "cuda":
        torch.cuda.empty_cache()
    return {
        "arm": "v32",
        "size": _stats_v32(fk_map),
        "ptq_sec": round(ptq_sec, 2),
        "qad_lw_sec": round(qad_sec, 2),
        "final_kl_sec": round(time.time() - tf0, 2) if args.final_kl > 0 else 0.0,
        "ptq": ev_ptq,
        "qad_layerwise": ev_lw,
        "final_kl": ev_fk,
        "qad_layers": q_res.layers,
        "final_kl_info": None
        if fk_info is None
        else {k: v for k, v in fk_info.items() if k not in ("evals", "steps_log")},
    }


def _run_arm_v4(
    args,
    tok,
    qad_ids: torch.Tensor,
    eval_sets: dict[str, torch.Tensor],
    hess_stats: dict[str, HessianStats],
    name_to_gid: dict[str, str],
    teacher: dict[str, tuple[list[torch.Tensor], list[torch.Tensor], float]],
    ex: Executor,
) -> dict:
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32)
    model.eval()
    elig, excl = _eligible(model)
    dev = ex.primary

    t0 = time.time()
    cands = [2, 3, 4]
    codebook = "gauss_lm"
    factors: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    tables: dict[str, TensorTableV4] = {}
    ptq_map: dict[str, HI2V4Tensor] = {}

    # Compute Hessian factors on dev (grouped by shared input) and encode per tensor.
    with torch.no_grad():
        for n, _ in elig:
            gid = name_to_gid[n]
            if gid not in factors:
                hs = transform_sigma_v4(hess_stats[n].mean().to(dev), None)
                d = hs.diagonal().clone()
                u = inverse_factor(hs, damp=0.01)
                del hs
                factors[gid] = (d, u)
        staged: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        for n, mod in elig:
            ck = f"{n}.weight"
            gid = name_to_gid[n]
            d, u = factors[gid]
            w_rot = rot_1d(mod.weight.detach().to(dev, dtype=torch.float32))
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
                col_scale=None,
            )
            staged[ck] = (w_rot, d, u)

        alloc = allocate_global_v4(list(tables.values()), target_bpw=args.target_bpw)
        for ck, (w_rot, d, u) in staged.items():
            picks = alloc.picks[ck]
            row_nbits = torch.tensor(
                [cands[i] for i in picks.tolist()], dtype=torch.uint8
            )
            pieces = []
            for ci, nb in enumerate(cands):
                rows = (picks == ci).nonzero().flatten()
                if rows.numel() == 0:
                    continue
                enc = encode_rows_v4_gptq(w_rot[rows.to(dev)], d, u, nb, codebook)
                pieces.append((rows, enc.codes, enc.row_scale))
            ptq_map[ck] = assemble_v4(
                pieces, row_nbits=row_nbits, k=w_rot.shape[1], codebook=codebook
            )
        staged.clear()
        factors.clear()
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    ptq_sec = time.time() - t0
    print(
        f"[v4] PTQ complete in {ptq_sec:.1f}s ({_stats_v4(ptq_map)['modeled_bpw']:.4f} bpw)",
        flush=True,
    )

    m_ptq = _apply_weights_and_norms(args.model, ptq_map, {}, is_v4=True)
    ev_ptq = _eval_model(m_ptq, tok, eval_sets, teacher, dev)
    del m_ptq
    gc.collect()
    print(_fmt_ev("v4 PTQ", ev_ptq), flush=True)

    arm_work = args.workdir / "v4"
    qc = QadConfig(
        steps=args.qad_steps,
        batch=args.qad_batch,
        val=args.qad_val,
        lr_w=args.lr_w,
        lr_p=args.v4_lr_s,
        latent_units="step",
        init="weights",
        dtype=args.qad_dtype,
        final_kl=args.final_kl,
        final_batch=args.final_batch,
        final_lr_p=args.v4_final_lr_s,
        final_lr_norm=args.final_lr_norm,
        seed=args.seed,
    )

    tq0 = time.time()
    q_res = qad_layerwise_v4(
        model,
        qad_ids,
        ptq_map,
        qc,
        ex,
        arm_work,
        None,
        excl,
        lambda n: n,
        "v4_bench",
        limit_layers=args.limit_layers,
        log=print,
        qdir=arm_work / "qad",
    )
    qad_sec = time.time() - tq0
    lw_map = dict(ptq_map)
    lw_map.update(q_res.tensors)
    m_lw = _apply_weights_and_norms(args.model, lw_map, q_res.dense, is_v4=True)
    ev_lw = _eval_model(m_lw, tok, eval_sets, teacher, dev)
    del m_lw
    gc.collect()
    print(_fmt_ev("v4 QAD-LW", ev_lw, f"({qad_sec:.1f}s)"), flush=True)

    tf0 = time.time()
    ev_fk = None
    fk_info = None
    fk_map = lw_map
    fk_dense = dict(q_res.dense)
    if args.final_kl > 0:
        hi_path = arm_work / "qad" / "head_inputs.pt"
        head_inputs = None
        if hi_path.exists():
            rec = torch.load(hi_path, weights_only=False)
            head_inputs = rec.get("head_inputs")
        train_idx, val_idx = (
            list(range(qad_ids.shape[0] - qc.val)),
            list(range(qad_ids.shape[0] - qc.val, qad_ids.shape[0])),
        )
        fk_map, fk_dense, fk_info = final_kl_v4(
            model,
            qad_ids,
            train_idx,
            val_idx,
            lw_map,
            q_res.dense,
            qc,
            [dev],
            lambda n: n,
            log=print,
            head_inputs=head_inputs,
        )
        torch.save({"tensors": fk_map, "dense": fk_dense}, arm_work / "final_kl.pt")
        m_fk = _apply_weights_and_norms(args.model, fk_map, fk_dense, is_v4=True)
        ev_fk = _eval_model(m_fk, tok, eval_sets, teacher, dev)
        del m_fk
        gc.collect()
        print(_fmt_ev("v4 Final-KL", ev_fk, f"({time.time() - tf0:.1f}s)"), flush=True)

    del model
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    return {
        "arm": "v4",
        "size": _stats_v4(fk_map),
        "ptq_sec": round(ptq_sec, 2),
        "qad_lw_sec": round(qad_sec, 2),
        "final_kl_sec": round(time.time() - tf0, 2) if args.final_kl > 0 else 0.0,
        "ptq": ev_ptq,
        "qad_layerwise": ev_lw,
        "final_kl": ev_fk,
        "qad_layers": q_res.layers,
        "final_kl_info": None
        if fk_info is None
        else {k: v for k, v in fk_info.items() if k not in ("evals", "steps_log")},
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, default=Path(DEFAULT_MODEL))
    ap.add_argument("--calib", type=Path, default=Path(DEFAULT_CALIB))
    ap.add_argument("--eval", type=Path, default=Path(DEFAULT_EVAL))
    ap.add_argument("--eval-mixed", type=Path, default=Path(DEFAULT_EVAL_MIXED))
    ap.add_argument("--workdir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--arms", default="v32,v4")
    ap.add_argument("--devices", default="cuda:0,cuda:1")
    ap.add_argument("--target-bpw", type=float, default=3.5)
    ap.add_argument("--calib-seqs", type=int, default=128)
    ap.add_argument("--qad-seqs", type=int, default=128)
    ap.add_argument("--qad-val", type=int, default=8)
    ap.add_argument("--seq-len", type=int, default=1024)
    ap.add_argument("--eval-seqs", type=int, default=8)
    ap.add_argument("--mixed-eval-seqs", type=int, default=16)
    ap.add_argument("--qad-steps", type=int, default=300)
    ap.add_argument("--qad-batch", type=int, default=4)
    ap.add_argument("--final-kl", type=int, default=200)
    ap.add_argument("--final-batch", type=int, default=2)
    ap.add_argument("--qad-dtype", default="float32")
    ap.add_argument("--lr-w", type=float, default=0.01)
    ap.add_argument("--v32-lr-p", type=float, default=0.05)
    ap.add_argument("--v32-final-lr-p", type=float, default=0.03)
    ap.add_argument("--v4-lr-s", type=float, default=1e-3)
    ap.add_argument("--v4-final-lr-s", type=float, default=1e-3)
    ap.add_argument("--final-lr-norm", type=float, default=5e-5)
    ap.add_argument("--v32-effort", choices=("fast", "normal", "max"), default="normal")
    ap.add_argument("--v32-refine", type=int, default=2)
    ap.add_argument("--limit-layers", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--smoke-cpu", action="store_true")
    args = ap.parse_args()

    if args.smoke_cpu:
        args.devices = "cpu"
        args.limit_layers = 1
        args.calib_seqs = 2
        args.qad_seqs = 4
        args.qad_val = 1
        args.seq_len = 128
        args.eval_seqs = 2
        args.mixed_eval_seqs = 2
        args.qad_steps = 2
        args.qad_batch = 1
        args.final_kl = 2
        args.final_batch = 1
        args.qad_dtype = "float32"
        args.v32_effort = "fast"
        args.v32_refine = 0

    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    devs = [d.strip() for d in args.devices.split(",") if d.strip()]
    ex = Executor(devs)
    args.workdir.mkdir(parents=True, exist_ok=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)

    t_start = time.time()
    tok = AutoTokenizer.from_pretrained(args.model)
    n_cal = max(args.calib_seqs, args.qad_seqs)
    all_calib = _load_token_windows(args.calib, tok, n_cal, args.seq_len)
    calib_ids = all_calib[: args.calib_seqs]
    qad_ids = all_calib[: args.qad_seqs]
    eval_sets = {
        "wiki": _load_token_windows(args.eval, tok, args.eval_seqs, args.seq_len),
    }
    if args.eval_mixed and args.mixed_eval_seqs > 0 and Path(args.eval_mixed).exists():
        eval_sets["mixed"] = _load_token_windows(
            Path(args.eval_mixed), tok, args.mixed_eval_seqs, args.seq_len
        )

    base_model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32)
    base_model.eval()
    elig, _ = _eligible(base_model)
    print(
        f"collecting stats & teacher logits on {ex.primary} "
        f"({args.calib_seqs}x{args.seq_len} calib, eval={list(eval_sets)})...",
        flush=True,
    )
    col_stats, hess_stats, name_to_gid, teacher = _collect_stats_and_teacher(
        base_model, elig, calib_ids, eval_sets, ex.primary
    )
    fp32_summary = {k: round(v[2], 4) for k, v in teacher.items()}
    print(f"teacher fp32_ppl={fp32_summary} (eligible={len(elig)})", flush=True)
    del base_model
    gc.collect()
    if ex.primary.type == "cuda":
        torch.cuda.empty_cache()

    results: dict = {
        "model": str(args.model),
        "devices": devs,
        "target_bpw": args.target_bpw,
        "calib_seqs": args.calib_seqs,
        "qad_seqs": args.qad_seqs,
        "seq_len": args.seq_len,
        "eval_seqs": {k: int(v.shape[0]) for k, v in eval_sets.items()},
        "qad_steps": args.qad_steps,
        "final_kl_steps": args.final_kl,
        "v32_effort": args.v32_effort,
        "v32_refine": args.v32_refine,
        "fp32_ppl": {k: v[2] for k, v in teacher.items()},
        "arms": {},
    }

    def save_report() -> None:
        results["total_sec"] = round(time.time() - t_start, 2)
        args.out.write_text(json.dumps(results, indent=2))

    save_report()
    for arm in arms:
        if arm == "v32":
            results["arms"]["v32"] = _run_arm_v32(
                args,
                tok,
                qad_ids,
                eval_sets,
                col_stats,
                hess_stats,
                name_to_gid,
                teacher,
                ex,
            )
        elif arm == "v4":
            results["arms"]["v4"] = _run_arm_v4(
                args, tok, qad_ids, eval_sets, hess_stats, name_to_gid, teacher, ex
            )
        else:
            raise SystemExit(f"unknown arm {arm!r} (expected v32 or v4)")
        save_report()
    print(f"wrote {args.out} in {results['total_sec']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
