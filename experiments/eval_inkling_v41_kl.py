# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the hi2 project
"""Evaluate an Inkling-2-Mini HI2 v4.0/v4.1 stacked checkpoint against FP32 stock teacher heads.

Supports both cached stage-4 splits (``--splits mixed wiki pydocs``) and full v2
multi-domain manifests (``--eval-set-dir .../stage8/eval_ids``) with reusable
FP32 teacher head-input caching.

Credits & Attribution:
    Uses the HI2 v4.x ``1D FWHT-128`` format inspired by Ash (``ashhart``) and
    ``ashhart/TFQ`` (Apache-2.0), decoded directly via :func:`hi2.format_v4.dequantize_v4`.
"""

from __future__ import annotations

import argparse
import collections
import copy
import hashlib
import json
import os
import resource
import sys
import time
from pathlib import Path

import numpy as np
import torch

from hi2 import looped
from hi2.executor import Executor
from hi2.format_v4 import HI2V4Checkpoint, dequantize_v4
from hi2.inkling_source import InklingSource
from hi2.moe import ExpertMLP, UnfusedExperts
from hi2.qad_looped_v4 import apply_continuous_delta_v4, load_delta_overlays_v4
from hi2.qad_v4 import _logits_fn
from hi2.runtime import atomic_torch_save

METRICS = ("kl", "top1", "ear", "nll_teacher", "nll_student")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_array(a: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(a, dtype=np.int32).tobytes()).hexdigest()


def fingerprint(src: Path, ids: np.ndarray, dtype: str) -> str:
    h = hashlib.sha256()
    h.update((src / "config.json").read_bytes())
    for f in sorted(src.glob("*.safetensors")):
        h.update(f"{f.name}:{f.stat().st_size}".encode())
    h.update(sha256_array(ids).encode())
    h.update(f"{ids.shape}:{dtype}".encode())
    return h.hexdigest()


@torch.no_grad()
def kl_stats(
    lm, hs, ht, ids, device=None, chunk: int = 256, lm_student=None
) -> dict[str, torch.Tensor]:
    n, t, _ = hs.shape
    out = {k: torch.zeros(n, dtype=torch.float64) for k in METRICS}
    for i in range(n):
        tot = dict.fromkeys(METRICS, 0.0)
        for s in range(0, t, chunk):
            a, b = hs[i, s : s + chunk], ht[i, s : s + chunk]
            if device is not None:
                a, b = a.to(device), b.to(device)
            lt = torch.log_softmax(lm(b).float(), -1)
            ls = torch.log_softmax(
                (lm if lm_student is None else lm_student)(a).float(), -1
            )
            p = lt.exp()
            tot["kl"] += (p * (lt - ls)).sum().item()
            tot["top1"] += (lt.argmax(-1) == ls.argmax(-1)).sum().item()
            tot["ear"] += torch.minimum(p, ls.exp()).sum().item()
            tgt = ids[i, s + 1 : s + chunk + 1].to(lt.device)
            m = tgt.numel()
            if m:
                tot["nll_teacher"] -= lt[:m].gather(1, tgt[:, None]).sum().item()
                tot["nll_student"] -= ls[:m].gather(1, tgt[:, None]).sum().item()
        for k in METRICS:
            out[k][i] = tot[k] / (max(t - 1, 1) if k.startswith("nll") else t)
    return out


def summarize(stats: dict[str, torch.Tensor]) -> dict:
    kl = stats["kl"]
    n = len(kl)
    sem = float(kl.std(unbiased=True) / n**0.5) if n > 1 else None
    d_nll = float((stats["nll_student"] - stats["nll_teacher"]).mean())
    return {
        "windows": n,
        "kl_mean": float(kl.mean()),
        "kl_sem": sem,
        "kl_median_window": float(kl.median()),
        "kl_max_window": float(kl.max()),
        "top1_agreement": float(stats["top1"].mean()),
        "expected_acceptance": float(stats["ear"].mean()),
        "nll_teacher": float(stats["nll_teacher"].mean()),
        "nll_student": float(stats["nll_student"].mean()),
        "delta_nll": d_nll,
        "ppl_ratio": float(np.exp(d_nll)),
        "kl_per_window": [float(x) for x in kl],
    }


def load_eval_set(
    root: Path, split: str = "heldout", limit: int = 0
) -> list[tuple[str, np.ndarray, dict]]:
    mpath = root / "manifest.json"
    if not mpath.exists():
        raise SystemExit(f"{mpath}: missing (a directory eval set needs manifest.json)")
    manifest = json.loads(mpath.read_text())
    if manifest.get("schema") != "hi2.inkling-calib-v2/1":
        raise SystemExit(f"{mpath}: schema {manifest.get('schema')!r} is not v2")
    if manifest.get("ok") is not True or not isinstance(manifest.get("gates"), dict):
        raise SystemExit(f"{mpath}: manifest failed gates or lacks gates")
    entries = []
    for name, info in sorted(manifest.get("files", {}).items()):
        if not name.startswith(f"{split}_"):
            continue
        key = name[len(split) + 1 : -len("_ids.npy")]
        path = root / name
        if path.stat().st_size != info["bytes"] or sha256_file(path) != info["sha256"]:
            raise SystemExit(f"{name}: sha256/size differ from manifest")
        ids = np.load(path)
        if limit:
            ids = ids[:limit]
        entries.append(
            (
                key,
                ids,
                {
                    "category": info["category"],
                    "language": info["language"],
                    "length": int(ids.shape[1]),
                    "file": name,
                },
            )
        )
    if not entries:
        raise SystemExit(f"{root}: no {split} files in manifest")
    return entries


def _load_inkling_model(src_dir: Path, compute_dtype: str = "float32", log=print):
    from transformers import AutoModelForCausalLM

    from hi2.checkpoint import make_resolver, source_map
    from hi2.evalq import _attach_mmap_ngram, _shrink_ngram_embedding
    from hi2.inkling_source import register_auto_class
    from hi2.moe import check_unfused, unfuse_experts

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


BASELINE_V32_PTQ = {
    "name": "v3.2 PTQ (bpw3.5-union)",
    "file_bytes": 14039021432,
    "mixed_kl": 0.10592,
    "wiki_kl": 0.03067,
    "pydocs_kl": 0.03039,
}


class _ExpertsV4:
    """Install HI2 v4.x decoded experts into unfused Inkling-2-Mini layers and measure RMS error."""

    def __init__(
        self,
        model,
        src: InklingSource,
        ck: HI2V4Checkpoint,
        device: torch.device,
        deltas: dict[str, dict] | None = None,
        dense_norms: dict[str, torch.Tensor] | None = None,
    ):
        from hi2.layerwise import find_layers

        self.path, layers = find_layers(model)
        self.src = src
        self.ck = ck
        self.device = device
        self.deltas = deltas or {}
        self.dense_norms = dense_norms or {}
        self.model = model
        self.mods: dict[int, list[ExpertMLP]] = {}
        for i, layer in enumerate(layers):
            mod = getattr(getattr(layer, "mlp", None), "experts", None)
            if not isinstance(mod, UnfusedExperts):
                raise SystemExit(f"layer {i}: experts are not unfused ({type(mod)})")
            self.mods[i] = [m for m in mod if isinstance(m, ExpertMLP)]
        self.weight_error: dict[int, dict] = {}
        self.installed = 0

    @torch.no_grad()
    def install_student(self, log=print) -> None:
        t0 = time.time()
        if self.dense_norms:
            applied_norms = 0
            for pname, param in self.model.named_parameters():
                if pname in self.dense_norms:
                    param.copy_(
                        self.dense_norms[pname].to(
                            device=param.device, dtype=param.dtype
                        )
                    )
                    applied_norms += 1
            log(f"[eval] applied {applied_norms} dense norm delta tensor(s)")
        for layer, mod in sorted(self.mods.items()):
            dtype = mod[0].gate_proj.weight.dtype
            gate_up_ref, down_ref = self.src.fused_layer(
                layer, device=self.device, dtype=dtype
            )
            inter = mod[0].gate_proj.weight.shape[0]
            err = ref = 0.0
            count = 0
            for e, mlp in enumerate(mod):
                refs = {
                    "gate_proj": gate_up_ref[e, :inter],
                    "up_proj": gate_up_ref[e, inter:],
                    "down_proj": down_ref[e],
                }
                for proj, ref_w in refs.items():
                    lin = getattr(mlp, proj)
                    base = f"{self.path}.{layer}.mlp.experts.{e}.{proj}"
                    t = self.ck.get(base)
                    delta = self.deltas.get(f"{base}.weight") or self.deltas.get(base)
                    if delta is not None:
                        t = apply_continuous_delta_v4(t, delta)
                    w = dequantize_v4(t, self.device).to(dtype)
                    if tuple(w.shape) != tuple(lin.weight.shape):
                        raise SystemExit(
                            f"layer {layer} expert {e} {proj}: shape {tuple(w.shape)} != {tuple(lin.weight.shape)}"
                        )
                    diff = w.float() - ref_w.float()
                    err += float((diff * diff).sum().item())
                    ref += float((ref_w.float() ** 2).sum().item())
                    lin.weight.copy_(w.to(lin.weight.device))
                    count += 1
            rel_rms = (err / ref) ** 0.5 if ref else None
            self.weight_error[layer] = {"relative_rms": rel_rms, "tensors": count}
            self.installed += count
            del gate_up_ref, down_ref
            if (layer + 1) % 6 == 0 or layer + 1 == len(self.mods):
                log(
                    f"[eval] installed v4.1 experts up to layer {layer:02d} "
                    f"(rel_rms={rel_rms:.4f}, {time.time() - t0:.1f}s)"
                )
        if self.device.type == "cuda":
            torch.cuda.empty_cache()


def _run_chunked_heads(
    model, ids: torch.Tensor, ex: Executor, batch_windows: int, log=print
) -> torch.Tensor:
    n = int(ids.shape[0])
    if not batch_windows or n <= batch_windows:
        return looped.teacher_head_inputs(model, ids, ex, log=log)
    parts = []
    for i in range(0, n, batch_windows):
        j = min(i + batch_windows, n)
        log(f"[eval] chunk windows {i}..{j} / {n}")
        parts.append(looped.teacher_head_inputs(model, ids[i:j], ex, log=log))
    return torch.cat(parts, dim=0)


def aggregate_eval_set(
    entries_stats: list[tuple[str, dict, dict[str, torch.Tensor]]],
) -> dict:
    """Aggregate per-file stats into sets, categories, languages, and pooled ``student``."""
    sets: dict[str, dict] = {}
    by_cat: dict[str, list[dict[str, torch.Tensor]]] = collections.defaultdict(list)
    by_lang: dict[str, list[dict[str, torch.Tensor]]] = collections.defaultdict(list)
    all_stats: list[dict[str, torch.Tensor]] = []
    for key, meta, st in entries_stats:
        s = summarize(st)
        sets[key] = {
            "category": meta["category"],
            "language": meta["language"],
            "length": meta["length"],
            "windows": int(st["kl"].numel()),
            **s,
        }
        by_cat[meta["category"]].append(st)
        by_lang[meta["language"]].append(st)
        all_stats.append(st)

    def pool(items: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
        return {k: torch.cat([it[k] for it in items]) for k in METRICS}

    return {
        "sets": sets,
        "category": {c: summarize(pool(v)) for c, v in sorted(by_cat.items())},
        "language": {lg: summarize(pool(v)) for lg, v in sorted(by_lang.items())},
        "student": summarize(pool(all_stats)),
    }


def _set_fingerprint(
    src_dir: Path, compute_dtype: str, entries: list[tuple[str, np.ndarray, dict]]
) -> str:
    h = hashlib.sha256()
    meta = {
        "src": str(src_dir),
        "compute_dtype": compute_dtype,
        "entries": [[k, list(arr.shape), sha256_array(arr)] for k, arr, _ in entries],
    }
    h.update(json.dumps(meta, sort_keys=True).encode())
    return h.hexdigest()


def _base_result(
    src_dir: Path, dst_dir: Path, compute_dtype: str, devices: list[str]
) -> dict:
    report_path = dst_dir / "hi2v4_report.json"
    v4_report = json.loads(report_path.read_text()) if report_path.exists() else {}
    shard_sizes = {
        p.name: p.stat().st_size for p in sorted(dst_dir.glob("*.safetensors"))
    }
    return {
        "src": str(src_dir),
        "dst": str(dst_dir),
        "compute_dtype": compute_dtype,
        "devices": devices,
        "checkpoint_sizes": shard_sizes,
        "v4_summary": v4_report.get("summary"),
        "v4_config": v4_report.get("config"),
    }


def _finalize_metrics(
    result: dict, devices: list[str], t_all: float, out_path: Path, log=print
) -> dict:
    result["seconds_total"] = round(time.perf_counter() - t_all, 1)
    result["rss_gib"] = round(
        resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 1
    )
    cuda_devs = [d for d in devices if str(d).startswith("cuda")]
    if cuda_devs and torch.cuda.is_available():
        result["peak_memory_gib"] = {
            str(d): round(torch.cuda.max_memory_allocated(d) / 2**30, 2)
            for d in cuda_devs
        }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2))
    log(f"[eval] saved {out_path}")
    return result


def eval_inkling_v41_set(
    src_dir: Path,
    dst_dir: Path,
    eval_set_dir: Path,
    out_path: Path,
    eval_split: str = "heldout",
    teacher_set_cache: Path | None = None,
    batch_windows: int = 32,
    devices: list[str] = ("cuda:0", "cuda:1"),
    compute_dtype: str = "float32",
    transformers_path: Path | None = None,
    compare_v32_heldout: Path | None = None,
    compare_v32_new: Path | None = None,
    delta_dir: Path | None = None,
    log=print,
) -> dict:
    if transformers_path is not None and str(transformers_path) not in sys.path:
        sys.path.insert(0, str(transformers_path))

    t_all = time.perf_counter()
    dev_objs = [torch.device(d) for d in devices]
    decode_dev = next((d for d in dev_objs if d.type == "cuda"), torch.device("cpu"))
    head_dev = dev_objs[0] if dev_objs[0].type != "cpu" else None

    entries = load_eval_set(eval_set_dir, eval_split, limit=0)
    lengths = sorted({int(arr.shape[1]) for _, arr, _ in entries})
    if len(lengths) != 1:
        raise SystemExit(
            f"Expected uniform sequence length in {eval_set_dir}, got {lengths}"
        )
    ids_all = torch.from_numpy(
        np.concatenate([arr for _, arr, _ in entries], axis=0).astype(np.int64)
    )
    spans: list[tuple[str, dict, int, int]] = []
    off = 0
    for key, arr, meta in entries:
        n_w = int(arr.shape[0])
        spans.append((key, meta, off, off + n_w))
        off += n_w

    fp = _set_fingerprint(src_dir, compute_dtype, entries)
    result = _base_result(src_dir, dst_dir, compute_dtype, list(devices))
    if delta_dir is not None:
        result["delta_dir"] = str(delta_dir)
    result["eval_set_meta"] = {
        "dir": str(eval_set_dir),
        "split": eval_split,
        "windows": int(ids_all.shape[0]),
        "seq_len": lengths[0],
        "fingerprint": fp,
    }

    deltas, dense_norms = load_delta_overlays_v4(delta_dir)
    if deltas:
        log(f"[eval] loaded {len(deltas)} QAD delta tensor(s) from {delta_dir}")

    with (
        HI2V4Checkpoint(dst_dir) as ck,
        InklingSource(src_dir, device=decode_dev) as src,
    ):
        ex = Executor(list(devices))
        model = _load_inkling_model(src_dir, compute_dtype, log)
        lm = _logits_fn(model)
        if head_dev is not None:
            lm = copy.deepcopy(lm).to(head_dev)

        ht_all = None
        if teacher_set_cache is not None and teacher_set_cache.exists():
            blob = torch.load(teacher_set_cache, map_location="cpu", weights_only=True)
            if blob.get("fingerprint") == fp:
                ht_all = blob["heads"]
                log(
                    f"[eval] reused FP32 teacher head cache {teacher_set_cache} {tuple(ht_all.shape)}"
                )
        if ht_all is None:
            t_tp = time.perf_counter()
            log(
                f"[eval] running FP32 teacher program across {ids_all.shape[0]} windows..."
            )
            ht_all = _run_chunked_heads(model, ids_all, ex, batch_windows, log=log)
            if not bool(torch.isfinite(ht_all).all()):
                raise RuntimeError("nonfinite teacher head inputs")
            result["teacher_seconds"] = round(time.perf_counter() - t_tp, 1)
            if teacher_set_cache is not None:
                teacher_set_cache.parent.mkdir(parents=True, exist_ok=True)
                atomic_torch_save(
                    {
                        "fingerprint": fp,
                        "keys": [k for k, _, _ in entries],
                        "heads": ht_all,
                    },
                    teacher_set_cache,
                )
                log(f"[eval] saved teacher head cache to {teacher_set_cache}")

        experts = _ExpertsV4(
            model, src, ck, decode_dev, deltas=deltas, dense_norms=dense_norms
        )
        experts.install_student(log=log)
        result["tensors_installed"] = experts.installed
        result["weight_error_per_layer"] = {
            str(k): v for k, v in sorted(experts.weight_error.items())
        }

        t_sp = time.perf_counter()
        log(f"[eval] running v4.1 student program across {ids_all.shape[0]} windows...")
        hs_all = _run_chunked_heads(model, ids_all, ex, batch_windows, log=log)
        if not bool(torch.isfinite(hs_all).all()):
            raise RuntimeError("nonfinite student head inputs")
        result["student_seconds"] = round(time.perf_counter() - t_sp, 1)

        entries_stats = []
        for key, meta, a, b in spans:
            st = kl_stats(lm, hs_all[a:b], ht_all[a:b], ids_all[a:b], head_dev)
            entries_stats.append((key, meta, st))
            log(
                f"[eval] {key}: KL={float(st['kl'].mean()):.6g} top1={float(st['top1'].mean()):.4f}"
            )

        agg = aggregate_eval_set(entries_stats)
        result["student"] = agg.pop("student")
        result["eval_set"] = {"dir": str(eval_set_dir), "split": eval_split, **agg}
        log(
            f"[eval] pooled {result['student']['windows']} windows: "
            f"KL={result['student']['kl_mean']:.6g} (+- {result['student']['kl_sem']:.3g}), "
            f"top1={result['student']['top1_agreement']:.4f}, ppl_ratio={result['student']['ppl_ratio']:.5f}"
        )

    vs_v32: dict[str, dict] = {}
    for label, p in (
        ("v32_old_heldout", compare_v32_heldout),
        ("v32_new_heldout", compare_v32_new),
    ):
        if p is not None and p.exists():
            ref = json.loads(p.read_text())
            comp = {
                "pooled": {
                    "v41_kl": result["student"]["kl_mean"],
                    "ref_kl": ref["student"]["kl_mean"],
                    "delta_pct": 100.0
                    * (result["student"]["kl_mean"] - ref["student"]["kl_mean"])
                    / ref["student"]["kl_mean"],
                    "v41_top1": result["student"]["top1_agreement"],
                    "ref_top1": ref["student"]["top1_agreement"],
                    "v41_ppl_ratio": result["student"]["ppl_ratio"],
                    "ref_ppl_ratio": ref["student"]["ppl_ratio"],
                },
                "category": {},
            }
            for cat, v4_c in result["eval_set"]["category"].items():
                ref_c = ref.get("eval_set", {}).get("category", {}).get(cat)
                if ref_c:
                    comp["category"][cat] = {
                        "v41_kl": v4_c["kl_mean"],
                        "ref_kl": ref_c["kl_mean"],
                        "delta_pct": 100.0
                        * (v4_c["kl_mean"] - ref_c["kl_mean"])
                        / ref_c["kl_mean"],
                        "v41_top1": v4_c["top1_agreement"],
                        "ref_top1": ref_c["top1_agreement"],
                    }
            vs_v32[label] = comp
    if vs_v32:
        result["vs_v32"] = vs_v32

    return _finalize_metrics(result, list(devices), t_all, out_path, log=log)


def eval_inkling_v41(
    src_dir: Path,
    dst_dir: Path,
    teacher_dir: Path,
    calib_dir: Path,
    out_path: Path,
    splits: list[str],
    devices: list[str],
    compute_dtype: str = "float32",
    transformers_path: Path | None = None,
    delta_dir: Path | None = None,
    log=print,
) -> dict:
    if transformers_path is not None and str(transformers_path) not in sys.path:
        sys.path.insert(0, str(transformers_path))

    t_all = time.perf_counter()
    dev_objs = [torch.device(d) for d in devices]
    decode_dev = next((d for d in dev_objs if d.type == "cuda"), torch.device("cpu"))
    head_dev = dev_objs[0] if dev_objs[0].type != "cpu" else None

    result = _base_result(src_dir, dst_dir, compute_dtype, devices)
    if delta_dir is not None:
        result["delta_dir"] = str(delta_dir)
    result["splits"] = {}
    result["baseline_v32_ptq"] = BASELINE_V32_PTQ

    deltas, dense_norms = load_delta_overlays_v4(delta_dir)
    if deltas:
        log(f"[eval] loaded {len(deltas)} QAD delta tensor(s) from {delta_dir}")

    with (
        HI2V4Checkpoint(dst_dir) as ck,
        InklingSource(src_dir, device=decode_dev) as src,
    ):
        ex = Executor(devices)
        model = _load_inkling_model(src_dir, compute_dtype, log)
        experts = _ExpertsV4(
            model, src, ck, decode_dev, deltas=deltas, dense_norms=dense_norms
        )
        experts.install_student(log=log)
        result["tensors_installed"] = experts.installed
        result["weight_error_per_layer"] = {
            str(k): v for k, v in sorted(experts.weight_error.items())
        }

        lm = _logits_fn(model)
        if head_dev is not None:
            lm = copy.deepcopy(lm).to(head_dev)

        for split in splits:
            t0 = time.perf_counter()
            tfile = teacher_dir / f"{split}_w32_float32.pt"
            ifile = calib_dir / f"heldout_{split}_ids.npy"
            blob = torch.load(tfile, map_location="cpu", weights_only=True)
            ht = blob["heads"]
            n_win = int(ht.shape[0])
            ids_np = np.load(ifile)[:n_win]
            fp_exp = blob.get("fingerprint")
            fp_got = fingerprint(src_dir, ids_np, compute_dtype)
            ids = torch.from_numpy(ids_np.astype(np.int64))

            log(
                f"[eval] running student program for split={split} ({n_win} x {ids.shape[1]} tokens)"
            )
            hs = looped.teacher_head_inputs(model, ids, ex, log=log)
            if not bool(torch.isfinite(hs).all()):
                raise RuntimeError(f"split={split}: nonfinite student head inputs")
            stats = kl_stats(lm, hs, ht, ids, head_dev)
            summary = summarize(stats)
            summary["fingerprint_match"] = (fp_got == fp_exp) if fp_exp else None
            summary["seconds"] = round(time.perf_counter() - t0, 1)
            result["splits"][split] = summary
            log(
                f"[eval] {split}: KL={summary['kl_mean']:.6g} (+- {summary['kl_sem']:.3g}), "
                f"top1={summary['top1_agreement']:.4f}, ear={summary['expected_acceptance']:.4f}, "
                f"ppl_ratio={summary['ppl_ratio']:.5f} ({summary['seconds']}s)"
            )

    comp: dict[str, dict] = {}
    for split, key_b in (
        ("mixed", "mixed_kl"),
        ("wiki", "wiki_kl"),
        ("pydocs", "pydocs_kl"),
    ):
        if split in result["splits"]:
            v4_kl = result["splits"][split]["kl_mean"]
            v32_kl = BASELINE_V32_PTQ[key_b]
            comp[split] = {
                "v41_kl": v4_kl,
                "v32_kl": v32_kl,
                "delta_abs": v4_kl - v32_kl,
                "delta_pct": 100.0 * (v4_kl - v32_kl) / v32_kl,
            }
    result["vs_v32_ptq"] = comp
    return _finalize_metrics(result, devices, t_all, out_path, log=log)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--dst", type=Path, required=True)
    ap.add_argument(
        "--delta-dir",
        type=Path,
        default=None,
        help="optional layer*.delta.pt directory to overlay on --dst",
    )
    ap.add_argument("--teacher-dir", type=Path, default=None)
    ap.add_argument("--calib-dir", type=Path, default=None)
    ap.add_argument("--eval-set-dir", type=Path, default=None)
    ap.add_argument(
        "--eval-split", choices=("heldout", "calib", "ood"), default="heldout"
    )
    ap.add_argument("--teacher-set-cache", type=Path, default=None)
    ap.add_argument("--batch-windows", type=int, default=32)
    ap.add_argument("--compare-v32-heldout", type=Path, default=None)
    ap.add_argument("--compare-v32-new", type=Path, default=None)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--splits", nargs="+", default=["mixed", "wiki", "pydocs"])
    ap.add_argument("--devices", nargs="+", default=["cuda:0", "cuda:1"])
    ap.add_argument("--compute-dtype", default="float32")
    ap.add_argument("--transformers", type=Path, default=None)
    args = ap.parse_args(argv)

    if args.eval_set_dir is not None:
        eval_inkling_v41_set(
            src_dir=args.src,
            dst_dir=args.dst,
            eval_set_dir=args.eval_set_dir,
            out_path=args.out,
            eval_split=args.eval_split,
            teacher_set_cache=args.teacher_set_cache,
            batch_windows=args.batch_windows,
            devices=args.devices,
            compute_dtype=args.compute_dtype,
            transformers_path=args.transformers,
            compare_v32_heldout=args.compare_v32_heldout,
            compare_v32_new=args.compare_v32_new,
            delta_dir=args.delta_dir,
        )
    else:
        if args.teacher_dir is None or args.calib_dir is None:
            raise SystemExit(
                "--teacher-dir and --calib-dir are required unless --eval-set-dir is given"
            )
        eval_inkling_v41(
            src_dir=args.src,
            dst_dir=args.dst,
            teacher_dir=args.teacher_dir,
            calib_dir=args.calib_dir,
            out_path=args.out,
            splits=args.splits,
            devices=args.devices,
            compute_dtype=args.compute_dtype,
            transformers_path=args.transformers,
            delta_dir=args.delta_dir,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
