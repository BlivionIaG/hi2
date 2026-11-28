# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the hi2 project
"""Evaluate an Inkling-2-Mini HI2 v4.0/v4.1 stacked checkpoint against cached FP32 stock teacher heads.

Credits & Attribution:
    Uses the HI2 v4.x ``1D FWHT-128`` format inspired by Ash (``ashhart``) and
    ``ashhart/TFQ`` (Apache-2.0), decoded directly via :func:`hi2.format_v4.dequantize_v4`.
"""

from __future__ import annotations

import argparse
import copy
import json
import resource
import sys
import time
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

from experiments.inkling_kl_eval import fingerprint, kl_stats, summarize
from hi2 import looped
from hi2.checkpoint import weight_map
from hi2.executor import Executor
from hi2.finalkl import _logits_fn
from hi2.format_v4 import (
    FIELDS_V4,
    STACK_MARK_V4,
    SUPPORTED_NBITS,
    TENSOR_PREFIX_V4,
    HI2V4Tensor,
    dequantize_v4,
    from_tensors_v4,
    split_stack_v4,
)
from hi2.inkling_source import InklingSource
from hi2.moe import UnfusedExperts, ExpertMLP, expert_parts
from hi2.pipeline import RunConfig, _load_model
from hi2.stack import GROUPS, PART_GROUP
from hi2.transform import SEED_COL

BASELINE_V32_PTQ = {
    "name": "v3.2 PTQ (bpw3.5-union)",
    "file_bytes": 14039021432,
    "mixed_kl": 0.10592,
    "wiki_kl": 0.03067,
    "pydocs_kl": 0.03039,
}


def _read_v4_fields(f, base: str, keys: set[str]) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {}
    for fld in FIELDS_V4:
        out[fld] = f.get_tensor(f"{base}.{TENSOR_PREFIX_V4}{fld}")
    for opt in (STACK_MARK_V4, "col_scale", *(f"cb{nb}" for nb in SUPPORTED_NBITS)):
        key = f"{base}.{TENSOR_PREFIX_V4}{opt}"
        if key in keys:
            out[opt] = f.get_tensor(key)
    return out


class HI2V4Checkpoint:
    """Read access to HI2 v4.0/v4.1 stacked or single checkpoints without modifying ``hi2/checkpoint.py``."""

    def __init__(self, d: Path):
        self.dir = Path(d)
        self.wmap = weight_map(self.dir)
        cfg_path = self.dir / "config.json"
        qc = json.loads(cfg_path.read_text()).get("quantization_config", {}) if cfg_path.exists() else {}
        self.qc = qc
        self.codebook = str(qc.get("codebook", "gauss_lm"))
        self.col_seed = int(qc.get("col_seed", SEED_COL))
        self.col_off = int(qc.get("col_off", 0))
        self.groups = {
            **GROUPS,
            **{g: tuple(p) for g, p in qc.get("moe_stacks", {}).items()},
        }
        mark = f".{TENSOR_PREFIX_V4}{STACK_MARK_V4}"
        codes_sfx = f".{TENSOR_PREFIX_V4}codes"
        self.stacked = sorted(n.removesuffix(mark) for n in self.wmap if n.endswith(mark))
        st_set = set(self.stacked)
        self.single = sorted(
            b for b in (n.removesuffix(codes_sfx) for n in self.wmap if n.endswith(codes_sfx)) if b not in st_set
        )
        self._handles: dict[str, object] = {}
        self._keys: dict[str, set[str]] = {}
        self._cache: dict[str, list[list[HI2V4Tensor]]] = {}

    def close(self) -> None:
        self._handles.clear()
        self._keys.clear()
        self._cache.clear()

    def __enter__(self) -> "HI2V4Checkpoint":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def parts(self, stack: str) -> tuple[str, ...]:
        return self.groups[stack.rpartition(".")[2]]

    def shard(self, base: str) -> str:
        return self.wmap[f"{base}.{TENSOR_PREFIX_V4}codes"]

    def _open(self, shard: str):
        f = self._handles.get(shard)
        if f is None:
            f = self._handles[shard] = safe_open(self.dir / shard, "pt")
            self._keys[shard] = set(f.keys())
        return f, self._keys[shard]

    def members(self, stack: str) -> list[list[HI2V4Tensor]]:
        if stack in self._cache:
            return self._cache[stack]
        shard = self.shard(stack)
        f, keys = self._open(shard)
        d = _read_v4_fields(f, stack, keys)
        out = split_stack_v4(
            d,
            len(self.parts(stack)),
            codebook=self.codebook,
            col_seed=self.col_seed,
            col_off=self.col_off,
        )
        if len(self._cache) >= 4:
            self._cache.pop(next(iter(self._cache)))
        self._cache[stack] = out
        return out

    def get(self, base: str) -> HI2V4Tensor:
        if base in self.single:
            shard = self.shard(base)
            f, keys = self._open(shard)
            prefix = f"{base}.{TENSOR_PREFIX_V4}"
            raw = {f"{prefix}{k}": v for k, v in _read_v4_fields(f, base, keys).items()}
            return from_tensors_v4(raw, base, codebook=self.codebook, col_seed=self.col_seed, col_off=self.col_off)
        p = expert_parts(base)
        if p is not None and p[2] in PART_GROUP:
            g, idx = PART_GROUP[p[2]]
            stack = f"{p[0]}.{g}"
            if stack in self.stacked:
                return self.members(stack)[p[1]][idx]
        raise KeyError(base)


class _ExpertsV4:
    """Install HI2 v4.x decoded experts into unfused Inkling-2-Mini layers and measure RMS error."""

    def __init__(self, model, src: InklingSource, ck: HI2V4Checkpoint, device: torch.device):
        from hi2.layerwise import find_layers

        self.path, layers = find_layers(model)
        self.src = src
        self.ck = ck
        self.device = device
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
        for layer, mod in sorted(self.mods.items()):
            dtype = mod[0].gate_proj.weight.dtype
            gate_up_ref, down_ref = self.src.fused_layer(layer, device=self.device, dtype=dtype)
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
                    t = self.ck.get(f"{self.path}.{layer}.mlp.experts.{e}.{proj}")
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
    log=print,
) -> dict:
    if transformers_path is not None and str(transformers_path) not in sys.path:
        sys.path.insert(0, str(transformers_path))

    t_all = time.perf_counter()
    dev_objs = [torch.device(d) for d in devices]
    decode_dev = next((d for d in dev_objs if d.type == "cuda"), torch.device("cpu"))
    head_dev = dev_objs[0] if dev_objs[0].type != "cpu" else None

    report_path = dst_dir / "hi2v4_report.json"
    v4_report = json.loads(report_path.read_text()) if report_path.exists() else {}
    shard_sizes = {p.name: p.stat().st_size for p in sorted(dst_dir.glob("*.safetensors"))}

    result: dict = {
        "src": str(src_dir),
        "dst": str(dst_dir),
        "compute_dtype": compute_dtype,
        "devices": devices,
        "checkpoint_sizes": shard_sizes,
        "v4_summary": v4_report.get("summary"),
        "v4_config": v4_report.get("config"),
        "splits": {},
        "baseline_v32_ptq": BASELINE_V32_PTQ,
    }

    with HI2V4Checkpoint(dst_dir) as ck, InklingSource(src_dir, device=decode_dev) as src:
        ex = Executor(devices)
        rc = RunConfig(
            src=src_dir,
            dst=out_path.parent / "unused",
            workdir=out_path.parent / "work-unused",
            compute_dtype=compute_dtype,
            devices=devices,
        )
        model = _load_model(rc, log)
        experts = _ExpertsV4(model, src, ck, decode_dev)
        experts.install_student(log=log)
        result["tensors_installed"] = experts.installed
        result["weight_error_per_layer"] = {str(k): v for k, v in sorted(experts.weight_error.items())}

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

            log(f"[eval] running student program for split={split} ({n_win} x {ids.shape[1]} tokens)")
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
    for split, key_b in (("mixed", "mixed_kl"), ("wiki", "wiki_kl"), ("pydocs", "pydocs_kl")):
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
    result["seconds_total"] = round(time.perf_counter() - t_all, 1)
    result["rss_gib"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 1)
    cuda_devs = [d for d in devices if str(d).startswith("cuda")]
    if cuda_devs and torch.cuda.is_available():
        result["peak_memory_gib"] = {
            str(d): round(torch.cuda.max_memory_allocated(d) / 2**30, 2) for d in cuda_devs
        }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2))
    log(f"[eval] saved {out_path}")
    return result


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--src", type=Path, default=Path("/home/chenco_adm/hfcache/inkling2-mini"))
    ap.add_argument("--dst", type=Path, required=True)
    ap.add_argument("--teacher-dir", type=Path, default=Path("/home/chenco_adm/w4a8_runs/inkling-hi2/stage4/teacher"))
    ap.add_argument("--calib-dir", type=Path, default=Path("/home/chenco_adm/w4a8_runs/inkling-hi2/stage4/calib"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--splits", nargs="+", default=["mixed", "wiki", "pydocs"])
    ap.add_argument("--devices", nargs="+", default=["cuda:0", "cuda:1"])
    ap.add_argument("--compute-dtype", default="float32")
    ap.add_argument("--transformers", type=Path, default=None)
    args = ap.parse_args(argv)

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
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
