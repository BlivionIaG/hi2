# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the hi2 project
"""HI2 v4.0 checkpoint exporter and disk-reload verifier.

Credits & Attribution:
    The ``1D FWHT-128`` transform (``SEED_COL = 0x12345678``) and coarse-scale
    metadata elimination used in HI2 v4.0 are inspired by Ash (``ashhart``) and
    ``ashhart/TFQ`` (https://github.com/ashhart/TFQ, Apache-2.0). This module
    packages HI2 v4.0 quantized weights into a self-contained Hugging Face
    safetensors checkpoint and verifies exact disk reload and model quality.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import time
from pathlib import Path

import regex as re
import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import AutoModelForCausalLM, AutoTokenizer

from .checkpoint import DEFAULT_EXCLUDE, is_eligible, make_resolver, weight_map
from .encode_v4 import (
    TensorTableV4,
    allocate_global_v4,
    encode_rows_v4,
    encode_rows_v4_gptq,
    probe_sensitivity_v4,
    transform_sigma_v4,
)
from .format_v4 import (
    SPEC_VERSION_V4,
    TENSOR_PREFIX_V4,
    HI2V4Tensor,
    assemble_v4,
    dequantize_v4,
    from_tensors_v4,
    tensor_bpw_v4,
    tensor_nbytes_v4,
    to_tensors_v4,
)
from .hessian import HessianStats, inverse_factor
from .transform import SEED_COL, TILE, rot_1d

DEFAULT_PROMPTS = (
    "The capital of France is",
    "def fibonacci(n):",
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_token_windows(path: Path, tokenizer, n_seq: int, seq_len: int) -> torch.Tensor:
    text = path.read_text()
    ids = tokenizer(text, return_tensors="pt", add_special_tokens=False).input_ids[0]
    need = n_seq * seq_len
    if ids.numel() < need:
        raise ValueError(f"{path}: {ids.numel()} tokens < {need}")
    return ids[:need].reshape(n_seq, seq_len)


def _smoothing_from_diag(diag: torch.Tensor, alpha: float) -> torch.Tensor | None:
    if alpha <= 0:
        return None
    d = diag.float().clamp_min(1e-12)
    s = (d / d.log().mean().exp()).pow(alpha / 2.0).clamp(0.05, 20.0)
    return s.to(torch.float16).cpu()


@torch.no_grad()
def _collect_hessians(
    model,
    elig: list[tuple[str, torch.nn.Linear]],
    calib_ids: torch.Tensor,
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
                    unique_hess[gid] = HessianStats(k)
                name_to_gid[name] = gid
            else:
                gid = name_to_gid[name]
            if name == leader_of[gid]:
                unique_hess[gid].update(x)

        return hook

    handles = [mod.register_forward_pre_hook(make_hook(n, mod.in_features)) for n, mod in elig]
    for b in range(calib_ids.shape[0]):
        model(calib_ids[b : b + 1])
        if recording:
            kept_refs.clear()
            recording = False
    for h in handles:
        h.remove()
    return {n: unique_hess[name_to_gid[n]] for n, _ in elig}, name_to_gid


@torch.no_grad()
def _eval_and_generate(
    model,
    tokenizer,
    eval_ids: torch.Tensor | None,
    prompts: tuple[str, ...],
    teacher_cache: tuple[list[torch.Tensor], list[torch.Tensor], float] | None = None,
):
    metrics: dict = {}
    if eval_ids is not None:
        bs = 2
        if teacher_cache is None:
            t_lp, t_arg = [], []
            nll_sum = 0.0
            tok_count = 0
            for i in range(0, eval_ids.shape[0], bs):
                batch = eval_ids[i : i + bs]
                logits = model(batch).logits[:, :-1, :].float()
                labels = batch[:, 1:]
                lp = F.log_softmax(logits, dim=-1)
                nll_sum += float(-lp.gather(-1, labels.unsqueeze(-1)).squeeze(-1).sum())
                tok_count += int(labels.numel())
                t_lp.append(lp.cpu())
                t_arg.append(logits.argmax(dim=-1).cpu())
            fp32_ppl = math.exp(nll_sum / tok_count)
            metrics = {
                "fp32_ppl": fp32_ppl,
                "teacher_cache": (t_lp, t_arg, fp32_ppl),
            }
        else:
            t_lp, t_arg, fp32_ppl = teacher_cache
            nll_sum = 0.0
            kl_sum = 0.0
            agree_sum = 0
            tok_count = 0
            for bi, i in enumerate(range(0, eval_ids.shape[0], bs)):
                batch = eval_ids[i : i + bs]
                logits = model(batch).logits[:, :-1, :].float()
                labels = batch[:, 1:]
                lp_s = F.log_softmax(logits, dim=-1)
                lp_t = t_lp[bi]
                p_t = lp_t.exp()
                nll_sum += float(-lp_s.gather(-1, labels.unsqueeze(-1)).squeeze(-1).sum())
                kl_sum += float((p_t * (lp_t - lp_s)).sum(dim=-1).sum())
                agree_sum += int((logits.argmax(dim=-1) == t_arg[bi]).sum())
                tok_count += int(labels.numel())
            ppl = math.exp(nll_sum / tok_count)
            metrics = {
                "ppl": ppl,
                "ppl_ratio": ppl / fp32_ppl,
                "kl_nats": kl_sum / tok_count,
                "top1": agree_sum / tok_count,
                "eval_tokens": tok_count + eval_ids.shape[0],
            }

    gens = {}
    pad_id = tokenizer.eos_token_id
    for p in prompts:
        enc = tokenizer(p, return_tensors="pt")
        out = model.generate(
            **enc,
            max_new_tokens=24,
            do_sample=False,
            pad_token_id=pad_id,
        )
        new_toks = out[0, enc["input_ids"].shape[1] :]
        gens[p] = tokenizer.decode(new_toks, skip_special_tokens=True)
    metrics["generations"] = gens
    return metrics


def _copy_auxiliary_files(src: Path, dst: Path) -> None:
    skip = {"config.json", "model.safetensors.index.json"}
    for item in src.iterdir():
        if item.name in skip or item.name.endswith(".safetensors") or item.name.startswith("."):
            continue
        target = dst / item.name
        if item.is_dir():
            if target.exists():
                shutil.rmtree(target)
            shutil.copytree(item, target, symlinks=False)
        else:
            shutil.copy2(item, target, follow_symlinks=True)


def default_bits_v4(target_bpw: float) -> tuple[int, ...]:
    """HI2 v4.1 default bit candidates: ``(3, 4)`` at ``>= 3.2 bpw``, else ``(2, 3, 4)``."""
    return (3, 4) if float(target_bpw) >= 3.2 else (2, 3, 4)


def quantize_and_export_v4(
    src: Path,
    dst: Path,
    target_bpw: float = 3.5,
    calib_path: Path | None = None,
    calib_seqs: int = 16,
    seq_len: int = 512,
    codebook: str = "gauss_lm",
    bits: tuple[int, ...] | None = None,
    smooth: float = 0.0,
    damp: float = 0.01,
    act_order: bool = True,
    refine_passes: int = 2,
    use_sensitivity: bool = False,
    eval_path: Path | None = None,
    eval_seqs: int = 8,
    prompts: tuple[str, ...] = DEFAULT_PROMPTS,
) -> dict:
    """Quantise ``src`` into an HI2 v4.0/v4.1 safetensors checkpoint at ``dst`` and verify it."""
    t0 = time.time()
    src = Path(src)
    dst = Path(dst)
    dst.mkdir(parents=True, exist_ok=True)
    if bits is None:
        bits = default_bits_v4(target_bpw)

    tok = AutoTokenizer.from_pretrained(src)
    model = AutoModelForCausalLM.from_pretrained(src, dtype=torch.float32)
    model.eval()

    excl = re.compile(DEFAULT_EXCLUDE + r"|visual|mtp")
    elig: list[tuple[str, torch.nn.Linear]] = [
        (n, m)
        for n, m in model.named_modules()
        if isinstance(m, torch.nn.Linear)
        and is_eligible(n + ".weight", m.weight.shape, m.weight.dtype, None, excl)
    ]
    if not elig:
        raise ValueError(f"{src}: no eligible linear layers found")

    wmap = weight_map(src)
    resolve = make_resolver(wmap)
    mod_to_ckpt: dict[str, str] = {}
    for mod_name, _ in elig:
        ck = resolve(mod_name + ".weight")
        if ck is None:
            raise ValueError(f"{mod_name}: could not resolve weight key in {src}")
        mod_to_ckpt[mod_name] = ck

    calib_ids: torch.Tensor | None = None
    hess_stats: dict[str, HessianStats] | None = None
    name_to_gid: dict[str, str] = {}
    calib_tokens = 0
    if calib_path is not None:
        calib_ids = _load_token_windows(Path(calib_path), tok, calib_seqs, seq_len)
        calib_tokens = int(calib_ids.numel())
        print(f"collecting Hessians over {calib_seqs}x{seq_len} tokens...", flush=True)
        hess_stats, name_to_gid = _collect_hessians(model, elig, calib_ids)

    use_gptq = hess_stats is not None
    factors: dict[
        tuple[str, bytes | None],
        tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None],
    ] = {}
    tables: list[TensorTableV4] = []
    diags: dict[str, torch.Tensor] = {}
    prepared: dict[
        str,
        tuple[
            torch.Tensor,
            torch.Tensor | None,
            torch.Tensor,
            torch.Tensor | None,
            torch.Tensor | None,
            torch.Tensor | None,
        ],
    ] = {}

    for mod_name, mod in elig:
        w = mod.weight.detach()
        r, k = w.shape
        if hess_stats is not None and smooth > 0:
            cs16 = _smoothing_from_diag(hess_stats[mod_name].mean().diagonal(), smooth)
            wf = w.float() * cs16.float()
        else:
            cs16 = None
            wf = w.float()
        w_rot = rot_1d(wf)

        if hess_stats is not None:
            gid = name_to_gid[mod_name]
            cs_key = None if cs16 is None else cs16.numpy().tobytes()
            fk = (gid, cs_key)
            if fk not in factors:
                hs_orig = transform_sigma_v4(hess_stats[mod_name].mean(), cs16)
                d = hs_orig.diagonal().clone()
                perm = torch.argsort(d, descending=True) if act_order else None
                hs_perm = hs_orig[perm][:, perm] if perm is not None else hs_orig
                u = inverse_factor(hs_perm, damp=damp)
                factors[fk] = (d, u, perm, hs_orig if refine_passes > 0 else None)
                if hs_perm is not hs_orig:
                    del hs_perm
            d, u, perm, hs_ref = factors[fk]
            n_tok = hess_stats[mod_name].n
        else:
            d = torch.ones(k, dtype=torch.float32)
            u = None
            perm = None
            hs_ref = None
            n_tok = 0

        prepared[mod_name] = (w_rot, cs16, d, u, perm, hs_ref)
        sses = torch.stack([encode_rows_v4(w_rot, d, nb, codebook).sse for nb in bits])
        energy = float((d * (w_rot ** 2)).sum())
        diags[f"{mod_name}.weight"] = d
        tables.append(
            TensorTableV4(
                name=mod_name,
                shape=(r, k),
                sse=sses,
                candidates=list(bits),
                energy=energy,
                n_tokens=n_tok,
                codebook=codebook,
                col_scale=cs16,
            )
        )

    sens = None
    if use_sensitivity and calib_ids is not None and len(bits) > 1:
        sens_tables = {
            f"{t.name}.weight": TensorTableV4(
                name=f"{t.name}.weight",
                shape=t.shape,
                sse=t.sse,
                candidates=t.candidates,
                energy=t.energy,
                n_tokens=t.n_tokens,
                codebook=t.codebook,
                col_scale=t.col_scale,
            )
            for t in tables
        }
        sens_raw = probe_sensitivity_v4(
            model,
            sens_tables,
            diags,
            calib_ids[: min(8, calib_ids.shape[0])],
            torch.device("cpu"),
            ref_nbits=bits[0],
            batch=2,
        )
        sens = {k.removesuffix(".weight"): v for k, v in sens_raw.items()}

    alloc = allocate_global_v4(tables, target_bpw=target_bpw, sensitivity=sens)
    quant_by_ckpt: dict[str, HI2V4Tensor] = {}
    nb_counts = {b: 0 for b in bits}
    tot_rows = 0
    tot_weights = 0
    tot_qbytes = 0
    modeled_sum = 0.0

    for mod_name, _mod in elig:
        w_rot, cs16, d, u, perm, hs_ref = prepared[mod_name]
        r, k = w_rot.shape
        picks = alloc.picks[mod_name]
        row_nbits = torch.tensor([bits[i] for i in picks.tolist()], dtype=torch.uint8)
        pieces = []
        for ci, nb in enumerate(bits):
            rows = (picks == ci).nonzero().flatten()
            if rows.numel() == 0:
                continue
            enc = (
                encode_rows_v4_gptq(
                    w_rot[rows],
                    d,
                    u,
                    nb,
                    codebook,
                    perm=perm,
                    refine_passes=refine_passes,
                    hs=hs_ref,
                )
                if use_gptq
                else encode_rows_v4(w_rot[rows], d, nb, codebook)
            )
            pieces.append((rows, enc.codes, enc.row_scale))
            nb_counts[nb] += int(rows.numel())
        qt = assemble_v4(pieces, row_nbits=row_nbits, k=k, codebook=codebook, col_scale=cs16)
        quant_by_ckpt[mod_to_ckpt[mod_name]] = qt
        tot_rows += r
        tot_weights += r * k
        tot_qbytes += tensor_nbytes_v4(qt)
        modeled_sum += tensor_bpw_v4(qt) * (r * k)

    # Free teacher weights and calibration state before writing output tensors.
    del model, prepared, factors, hess_stats

    out_tensors: dict[str, torch.Tensor] = {}
    src_shards = sorted(set(wmap.values()))
    src_bytes = sum((src / sh).stat().st_size for sh in src_shards)
    non_quant_count = 0
    for sh in src_shards:
        with safe_open(src / sh, framework="pt", device="cpu") as f:
            for k_name in f.keys():  # noqa: SIM118
                if k_name in quant_by_ckpt:
                    base = k_name.removesuffix(".weight")
                    out_tensors.update(to_tensors_v4(quant_by_ckpt[k_name], base))
                else:
                    out_tensors[k_name] = f.get_tensor(k_name)
                    non_quant_count += 1

    st_tmp = dst / "model.safetensors.tmp"
    st_dst = dst / "model.safetensors"
    save_file(out_tensors, str(st_tmp), metadata={"format": "pt", "hi2_version": SPEC_VERSION_V4})
    st_tmp.replace(st_dst)
    del out_tensors

    _copy_auxiliary_files(src, dst)

    cfg = json.loads((src / "config.json").read_text())
    cfg["quantization_config"] = {
        "quant_method": "rdna_hint_flex_v4",
        "format_version": SPEC_VERSION_V4,
        "codebook": codebook,
        "transform": "fwht128_1d",
        "col_seed": SEED_COL,
        "tile": TILE,
        "bits": list(bits),
        "smooth": smooth,
        "act_order": act_order,
        "refine_passes": refine_passes,
        "use_sensitivity": use_sensitivity,
        "target_bpw": target_bpw,
        "rounding": "gptq" if use_gptq else "nearest",
    }
    cfg_tmp = dst / "config.json.tmp"
    cfg_tmp.write_text(json.dumps(cfg, indent=2) + "\n")
    cfg_tmp.replace(dst / "config.json")

    export_sec = time.time() - t0
    dst_bytes = st_dst.stat().st_size
    sha256 = _sha256_file(st_dst)

    report = {
        "source": str(src),
        "destination": str(dst),
        "format_version": SPEC_VERSION_V4,
        "quantization_config": cfg["quantization_config"],
        "quantized_layers": len(quant_by_ckpt),
        "non_quantized_tensors": non_quant_count,
        "total_linear_weights": tot_weights,
        "calib_tokens": calib_tokens,
        "modeled_bpw": modeled_sum / tot_weights,
        "actual_quant_bytes": tot_qbytes,
        "actual_quant_bpw": (tot_qbytes * 8.0) / tot_weights,
        "frac_by_bits": {str(b): c / tot_rows for b, c in nb_counts.items()},
        "src_safetensors_bytes": src_bytes,
        "dst_safetensors_bytes": dst_bytes,
        "model_safetensors_sha256": sha256,
        "export_sec": round(export_sec, 2),
    }

    verify = verify_v4_checkpoint(
        dst, src, eval_path=eval_path, eval_seqs=eval_seqs, seq_len=seq_len, prompts=prompts
    )
    report["verification"] = verify
    rep_tmp = dst / "hi2v4_report.json.tmp"
    rep_tmp.write_text(json.dumps(report, indent=2) + "\n")
    rep_tmp.replace(dst / "hi2v4_report.json")
    return report


def verify_v4_checkpoint(
    ckpt_dir: Path,
    src_dir: Path,
    eval_path: Path | None = None,
    eval_seqs: int = 8,
    seq_len: int = 512,
    prompts: tuple[str, ...] = DEFAULT_PROMPTS,
) -> dict:
    """Reload ``ckpt_dir`` from disk, verify every tensor, and score vs ``src_dir``."""
    t0 = time.time()
    ckpt_dir = Path(ckpt_dir)
    src_dir = Path(src_dir)
    cfg = json.loads((ckpt_dir / "config.json").read_text())
    qcfg = cfg["quantization_config"]
    assert qcfg["quant_method"] == "rdna_hint_flex_v4"
    assert qcfg["format_version"] == SPEC_VERSION_V4
    codebook = qcfg["codebook"]
    col_seed = int(qcfg["col_seed"])

    ckpt_path = ckpt_dir / "model.safetensors"
    src_map = weight_map(src_dir)

    dequantized: dict[str, torch.Tensor] = {}
    non_quant_checked = 0
    suffix_codes = f".{TENSOR_PREFIX_V4}codes"

    with safe_open(ckpt_path, framework="pt", device="cpu") as f:
        keys = set(f.keys())
        v4_bases = sorted(k[: -len(suffix_codes)] for k in keys if k.endswith(suffix_codes))
        v4_tensor_names = set()
        for base in v4_bases:
            d = {}
            for fld in ("codes", "code_off", "row_scale", "row_nbits", "col_scale"):
                name = f"{base}.{TENSOR_PREFIX_V4}{fld}"
                if name in keys:
                    d[name] = f.get_tensor(name)
                    v4_tensor_names.add(name)
            qt = from_tensors_v4(d, base, codebook=codebook, col_seed=col_seed)
            w_deq = dequantize_v4(qt)
            if not torch.isfinite(w_deq).all():
                raise ValueError(f"{base}: non-finite dequantized weights")
            dequantized[base + ".weight"] = w_deq

        # Verify every non-quantized tensor matches source bit-for-bit.
        non_quant_keys = sorted(keys - v4_tensor_names)
        src_files = {}
        try:
            for k_name in non_quant_keys:
                shard = src_map[k_name]
                sf = src_files.get(shard)
                if sf is None:
                    sf = src_files[shard] = safe_open(src_dir / shard, framework="pt", device="cpu")
                got = f.get_tensor(k_name)
                ref = sf.get_tensor(k_name)
                if got.dtype != ref.dtype or not torch.equal(got, ref):
                    raise ValueError(f"{k_name}: non-quantized tensor mismatch against {src_dir}")
                non_quant_checked += 1
        finally:
            src_files.clear()

    tok = AutoTokenizer.from_pretrained(ckpt_dir)
    model = AutoModelForCausalLM.from_pretrained(src_dir, dtype=torch.float32)
    model.eval()

    eval_ids = (
        _load_token_windows(Path(eval_path), tok, eval_seqs, seq_len)
        if eval_path is not None
        else None
    )
    teacher_res = _eval_and_generate(model, tok, eval_ids, prompts, teacher_cache=None)

    resolve = make_resolver({k: "model.safetensors" for k in dequantized})
    swapped = 0
    for mod_name, mod in model.named_modules():
        if isinstance(mod, torch.nn.Linear):
            ck = resolve(mod_name + ".weight")
            if ck is not None and ck in dequantized:
                mod.weight.data.copy_(dequantized[ck].to(dtype=mod.weight.dtype))
                swapped += 1
    if swapped != len(dequantized):
        raise RuntimeError(f"swapped {swapped} modules != {len(dequantized)} disk v4 tensors")

    student_res = _eval_and_generate(
        model, tok, eval_ids, prompts, teacher_cache=teacher_res.get("teacher_cache")
    )

    out = {
        "reloaded_v4_tensors": len(dequantized),
        "swapped_modules": swapped,
        "non_quantized_bit_exact": non_quant_checked,
        "verify_sec": round(time.time() - t0, 2),
        "teacher_generations": teacher_res["generations"],
        "student_generations": student_res["generations"],
    }
    if "fp32_ppl" in teacher_res:
        out.update(
            {
                "fp32_ppl": teacher_res["fp32_ppl"],
                "ppl": student_res["ppl"],
                "ppl_ratio": student_res["ppl_ratio"],
                "kl_nats": student_res["kl_nats"],
                "top1": student_res["top1"],
                "eval_tokens": student_res["eval_tokens"],
            }
        )
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Export and verify an HI2 v4.0 checkpoint (CPU)")
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--dst", type=Path, required=True)
    ap.add_argument("--target-bpw", type=float, default=3.5)
    ap.add_argument("--calib", type=Path, default=None)
    ap.add_argument("--calib-seqs", type=int, default=16)
    ap.add_argument("--eval", type=Path, default=None)
    ap.add_argument("--eval-seqs", type=int, default=8)
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--codebook", choices=("gauss_lm", "uniform_sym"), default="gauss_lm")
    ap.add_argument("--smooth", type=float, default=0.0)
    ap.add_argument("--damp", type=float, default=0.01)
    args = ap.parse_args()

    rep = quantize_and_export_v4(
        src=args.src,
        dst=args.dst,
        target_bpw=args.target_bpw,
        calib_path=args.calib,
        calib_seqs=args.calib_seqs,
        seq_len=args.seq_len,
        codebook=args.codebook,
        smooth=args.smooth,
        damp=args.damp,
        eval_path=args.eval,
        eval_seqs=args.eval_seqs,
    )
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
