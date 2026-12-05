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
from dataclasses import dataclass
from pathlib import Path

import regex as re
import torch
import torch.nn.functional as F
from safetensors import SafetensorError, safe_open
from safetensors.torch import save_file
from transformers import AutoTokenizer

from .calib import (
    DEFAULT_CALIB_SEQS,
    DEFAULT_SEQ_LEN,
    is_moe_model,
    validate_calib_budget,
)
from .checkpoint import DEFAULT_EXCLUDE, is_eligible, make_resolver, weight_map
from .encode_v4 import (
    TensorTableV4,
    allocate_global_v4,
    encode_rows_v4,
    encode_rows_v4_gptq_mixed,
    fit_post_gptq_col_scale_v4,
    is_moe_w13_name,
    probe_sensitivity_v4,
    transform_sigma_v4,
)
from .format_v4 import (
    FORMAT_VERSION_V41,
    QUANT_METHOD_V4,
    QUANT_METHOD_V4_NAMES,
    SPEC_VERSION_V4,
    STACK_MARK_V4,
    SUPPORTED_NBITS,
    SUPPORTED_V4_VERSIONS,
    TENSOR_PREFIX_V4,
    HI2V4Tensor,
    assemble_v4,
    dequantize_v4,
    from_tensors_v4,
    split_stack_v4,
    tensor_bpw_v4,
    tensor_nbytes_v4,
    to_tensors_v4,
)
from .hessian import HessianStats, inverse_factor
from .model_loader import load_hf_model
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


def _load_token_windows(
    path: Path, tokenizer, n_seq: int, seq_len: int
) -> torch.Tensor:
    need = n_seq * seq_len
    if path.suffix in (".jsonl", ".json"):
        from .calib import _iter_documents

        chunks: list[torch.Tensor] = []
        total = 0
        for doc in _iter_documents(path):
            # Tokenize very long docs in slices so tokenizer memory stays bounded.
            for start in range(0, len(doc), 200_000):
                piece = doc[start : start + 200_000]
                t = tokenizer(
                    piece, return_tensors="pt", add_special_tokens=False
                ).input_ids[0]
                if t.numel() == 0:
                    continue
                chunks.append(t)
                total += int(t.numel())
                if total >= need:
                    break
            if total >= need:
                break
        if total < need:
            raise ValueError(f"{path}: {total} tokens < {need}")
        ids = torch.cat(chunks)[:need]
        return ids.reshape(n_seq, seq_len)

    text = path.read_text()
    ids = tokenizer(text, return_tensors="pt", add_special_tokens=False).input_ids[0]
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

    handles = [
        mod.register_forward_pre_hook(make_hook(n, mod.in_features)) for n, mod in elig
    ]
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
                nll_sum += float(
                    -lp_s.gather(-1, labels.unsqueeze(-1)).squeeze(-1).sum()
                )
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
    if prompts:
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
        if (
            item.name in skip
            or item.name.endswith(".safetensors")
            or item.name.startswith(".")
        ):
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


@dataclass
class V41Config:
    """Locked HI2 v4.1 default PTQ + QAD configuration."""

    target_bpw: float = 3.5
    codebook: str = "gauss_lm"
    bits: tuple[int, ...] = (3, 4)
    smooth: float = 0.0
    damp: float = 0.01
    act_order: bool = True
    refine_passes: int = 2
    post_gptq_col_scale: bool = True
    use_sensitivity: bool = True
    qad: bool = True
    qad_steps: int = 200
    qad_batch: int = 4
    qad_val: int = 8
    qad_lr_w: float = 2e-3
    qad_lr_p: float = 1e-3
    qad_train_norms: bool = False
    qad_kl_layers: int = 0
    qad_surrogate: str = "ste"
    qad_rfs_amp: float = 0.184
    qad_rfs_norm: bool = True
    final_kl: int = 0
    final_batch: int = 2
    final_lr_p: float = 2e-4
    final_lr_cb: float = 3e-4
    final_lr_cs: float = 2e-4
    final_lr_norm: float = 5e-5
    warmup: float = 0.15


def v41_default_config(target_bpw: float = 3.5) -> V41Config:
    """Return the verified default HI2 v4.1 + QAD configuration for ``target_bpw``."""
    return V41Config(
        target_bpw=float(target_bpw),
        bits=default_bits_v4(target_bpw),
    )


def quantize_and_export_v4(
    src: Path,
    dst: Path,
    target_bpw: float = 3.5,
    calib_path: Path | None = None,
    calib_seqs: int = DEFAULT_CALIB_SEQS,
    seq_len: int = DEFAULT_SEQ_LEN,
    allow_short_calib: bool = False,
    codebook: str = "gauss_lm",
    bits: tuple[int, ...] | None = None,
    smooth: float = 0.0,
    damp: float = 0.01,
    act_order: bool = True,
    refine_passes: int = 2,
    post_gptq_col_scale: bool = True,
    use_sensitivity: bool = True,
    qad: bool = False,
    qad_steps: int = 200,
    qad_batch: int = 4,
    qad_val: int = 8,
    qad_lr_w: float = 2e-3,
    qad_lr_p: float = 1e-3,
    qad_train_norms: bool = False,
    qad_kl_layers: int = 0,
    qad_surrogate: str = "ste",
    qad_rfs_amp: float = 0.184,
    qad_rfs_norm: bool = True,
    final_kl: int = 0,
    final_batch: int = 2,
    final_lr_p: float = 2e-4,
    final_lr_cb: float = 3e-4,
    final_lr_cs: float = 2e-4,
    final_lr_norm: float = 5e-5,
    warmup: float = 0.15,
    v4_opts=None,
    device: str = "cpu",
    workdir: Path | None = None,
    eval_path: Path | None = None,
    eval_seqs: int = 8,
    prompts: tuple[str, ...] = DEFAULT_PROMPTS,
    verify: bool = True,
    include: str | None = None,
    exclude: str | None = None,
    model_dtype: str = "auto",
) -> dict:
    """Quantise ``src`` into an HI2 v4.0/v4.1 safetensors checkpoint at ``dst`` and verify it."""
    from .executor import Executor
    from .qad import QadConfig, split_indices
    from .qad_v4 import final_kl_v4, qad_layerwise_v4, v41_default_options

    t0 = time.time()
    src = Path(src)
    dst = Path(dst)
    is_moe = False
    cfg_path = src / "config.json"
    if cfg_path.is_file():
        is_moe = is_moe_model(json.loads(cfg_path.read_text()))
    if calib_path is not None:
        validate_calib_budget(
            calib_seqs * seq_len,
            is_moe=is_moe,
            allow_short_calib=allow_short_calib,
        )
    dst.mkdir(parents=True, exist_ok=True)
    if bits is None:
        bits = default_bits_v4(target_bpw)
    ex = Executor(device)

    tok = (
        AutoTokenizer.from_pretrained(src)
        if (calib_path is not None or eval_path is not None or prompts)
        else None
    )
    model = load_hf_model(src, model_dtype=model_dtype)
    model.eval()
    from .moe import unfuse_experts

    unfuse_experts(model)

    incl = re.compile(include) if include else None
    excl = re.compile(
        exclude if exclude is not None else DEFAULT_EXCLUDE + r"|visual|mtp"
    )
    elig: list[tuple[str, torch.nn.Linear]] = [
        (n, m)
        for n, m in model.named_modules()
        if isinstance(m, torch.nn.Linear)
        and is_eligible(n + ".weight", m.weight.shape, m.weight.dtype, incl, excl)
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
        validate_calib_budget(
            calib_tokens,
            is_moe=is_moe,
            allow_short_calib=allow_short_calib,
        )
        print(f"collecting Hessians over {calib_seqs}x{seq_len} tokens...", flush=True)
        hess_stats, name_to_gid = _collect_hessians(model, elig, calib_ids)

    use_gptq = hess_stats is not None
    factors: dict[
        tuple[str, bytes | None],
        tuple[
            torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None
        ],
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
        energy = float((d * (w_rot**2)).sum())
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
            ex.primary,
            ref_nbits=bits[0],
            batch=2,
        )
        sens = {k.removesuffix(".weight"): v for k, v in sens_raw.items()}

    alloc = allocate_global_v4(tables, target_bpw=target_bpw, sensitivity=sens)
    quant_by_ckpt: dict[str, HI2V4Tensor] = {}
    nb_counts = dict.fromkeys(bits, 0)
    tot_rows = 0
    tot_weights = 0
    tot_qbytes = 0
    modeled_sum = 0.0

    def _record_qt(mod_name: str, qt: HI2V4Tensor) -> None:
        nonlocal tot_rows, tot_weights, tot_qbytes, modeled_sum
        r_m, k_m = qt.shape
        quant_by_ckpt[mod_to_ckpt[mod_name]] = qt
        tot_rows += r_m
        tot_weights += r_m * k_m
        tot_qbytes += tensor_nbytes_v4(qt)
        modeled_sum += tensor_bpw_v4(qt) * (r_m * k_m)

    if use_gptq:
        assert hess_stats is not None
        grouped: dict[
            tuple[str, bytes | None, int], list[tuple[str, torch.nn.Linear]]
        ] = {}
        for mod_name, mod in elig:
            w_rot_m, cs16_m = prepared[mod_name][0], prepared[mod_name][1]
            cs_key = None if cs16_m is None else cs16_m.numpy().tobytes()
            grouped.setdefault(
                (name_to_gid[mod_name], cs_key, w_rot_m.shape[1]), []
            ).append((mod_name, mod))

        for group_items in grouped.values():
            first_name = group_items[0][0]
            w0, cs16, d, u, perm, hs_ref = prepared[first_name]
            assert u is not None
            k = w0.shape[1]
            w_cat = torch.cat([prepared[m][0] for m, _ in group_items], dim=0)
            nb_list = [
                torch.tensor(
                    [bits[i] for i in alloc.picks[m].tolist()], dtype=torch.uint8
                )
                for m, _ in group_items
            ]
            nb_cat = torch.cat(nb_list, dim=0)
            enc = encode_rows_v4_gptq_mixed(
                w_cat,
                d,
                u,
                nb_cat,
                codebook=codebook,
                perm=perm,
                refine_passes=refine_passes,
                hs=hs_ref,
            )
            row_off = 0
            for (mod_name, mod), row_nbits in zip(group_items, nb_list):
                r_m = row_nbits.numel()
                c_part = enc.codes[row_off : row_off + r_m]
                sc_part = enc.row_scale[row_off : row_off + r_m]
                row_off += r_m
                cs_out = cs16
                if post_gptq_col_scale and not is_moe_w13_name(mod_name):
                    cs_out = fit_post_gptq_col_scale_v4(
                        mod.weight.detach(),
                        c_part,
                        sc_part,
                        row_nbits,
                        hess_stats[mod_name].mean(),
                        codebook=codebook,
                        col_scale=cs16,
                    )
                pieces = []
                for nb in sorted(set(row_nbits.tolist())):
                    rows = (row_nbits == nb).nonzero().flatten()
                    rows_d = rows.to(c_part.device)
                    pieces.append((rows, c_part[rows_d], sc_part[rows_d]))
                    nb_counts[nb] += int(rows.numel())
                qt = assemble_v4(
                    pieces,
                    row_nbits=row_nbits,
                    k=k,
                    codebook=codebook,
                    col_scale=cs_out,
                )
                _record_qt(mod_name, qt)
    else:
        for mod_name, _mod in elig:
            w_rot, cs16, d, _u, _perm, _hs_ref = prepared[mod_name]
            r, k = w_rot.shape
            picks = alloc.picks[mod_name]
            row_nbits = torch.tensor(
                [bits[i] for i in picks.tolist()], dtype=torch.uint8
            )
            pieces = []
            for ci, nb in enumerate(bits):
                rows = (picks == ci).nonzero().flatten()
                if rows.numel() == 0:
                    continue
                enc = encode_rows_v4(w_rot[rows], d, nb, codebook)
                pieces.append((rows, enc.codes, enc.row_scale))
                nb_counts[nb] += int(rows.numel())
            qt = assemble_v4(
                pieces, row_nbits=row_nbits, k=k, codebook=codebook, col_scale=cs16
            )
            _record_qt(mod_name, qt)

    # Free PTQ staging before optional QAD and output serialization.
    del prepared, factors, hess_stats

    dense_updates: dict[str, torch.Tensor] = {}
    qad_summary: dict | None = None
    if qad and calib_ids is not None:
        n_seq = int(calib_ids.shape[0])
        if n_seq < 2:
            raise ValueError(
                f"QAD requires at least 2 calibration windows, got {n_seq}"
            )
        eff_val = min(qad_val, max(1, n_seq // 4)) if n_seq <= qad_val else qad_val
        opts = v4_opts or v41_default_options()
        use_surrogate = (
            opts.surrogate
            if (v4_opts is not None and qad_surrogate == "ste")
            else qad_surrogate
        )
        use_rfs_amp = (
            opts.rfs_amp
            if (v4_opts is not None and qad_surrogate == "ste")
            else qad_rfs_amp
        )
        use_rfs_norm = (
            opts.rfs_norm
            if (v4_opts is not None and qad_surrogate == "ste")
            else qad_rfs_norm
        )
        opts = type(opts)(
            train_codebook=opts.train_codebook,
            lr_cb=opts.lr_cb,
            final_lr_cb=final_lr_cb,
            train_col_scale=opts.train_col_scale,
            lr_cs=opts.lr_cs,
            final_lr_cs=final_lr_cs,
            final_code_flips=opts.final_code_flips,
            final_lr_code=opts.final_lr_code,
            final_code_wd=opts.final_code_wd,
            final_max_shift=opts.final_max_shift,
            surrogate=use_surrogate,
            rfs_amp=use_rfs_amp,
            rfs_norm=use_rfs_norm,
        )
        qc = QadConfig(
            steps=qad_steps,
            batch=min(qad_batch, max(1, n_seq - eff_val)),
            val=eff_val,
            lr_w=qad_lr_w,
            lr_p=qad_lr_p,
            latent_units="step",
            init="weights",
            dtype="float32",
            train_norms=qad_train_norms,
            kl_layers=qad_kl_layers,
            final_kl=final_kl,
            final_batch=min(final_batch, max(1, n_seq - eff_val)),
            final_lr_p=final_lr_p,
            final_lr_norm=final_lr_norm,
            warmup=warmup,
        )
        qad_work = Path(workdir) if workdir is not None else Path(str(dst) + ".work")
        qad_work.mkdir(parents=True, exist_ok=True)
        fp_data = {
            "src": str(src),
            "target_bpw": target_bpw,
            "bits": list(bits),
            "codebook": codebook,
            "qad_steps": qad_steps,
            "qad_lr_w": qad_lr_w,
            "qad_lr_p": qad_lr_p,
            "train_cb": opts.train_codebook,
            "train_cs": opts.train_col_scale,
            "train_norms": qad_train_norms,
            "calib_tokens": calib_tokens,
        }
        if opts.surrogate != "ste":
            fp_data["qad_surrogate"] = opts.surrogate
            fp_data["qad_rfs_amp"] = opts.rfs_amp
            fp_data["qad_rfs_norm"] = opts.rfs_norm
        fp = hashlib.sha256(json.dumps(fp_data, sort_keys=True).encode()).hexdigest()
        q_res = qad_layerwise_v4(
            model,
            calib_ids,
            quant_by_ckpt,
            qc,
            ex,
            qad_work,
            None,
            excl,
            resolve,
            fp,
            log=print,
            v4_opts=opts,
        )
        quant_by_ckpt.update(q_res.tensors)
        dense_updates.update(q_res.dense)
        qad_summary = {
            "enabled": True,
            "steps": qad_steps,
            "lr_w": qad_lr_w,
            "lr_p": qad_lr_p,
            "train_codebook": opts.train_codebook,
            "train_col_scale": opts.train_col_scale,
            "train_norms": qad_train_norms,
            "layers": len(q_res.layers),
        }
        if final_kl > 0:
            hi_path = qad_work / "qad_v4" / "head_inputs.pt"
            head_inputs = (
                torch.load(hi_path, map_location="cpu", weights_only=False).get(
                    "head_inputs"
                )
                if hi_path.exists()
                else None
            )
            train_idx, val_idx = split_indices(n_seq, qc)
            fk_t, fk_d, fk_info = final_kl_v4(
                model,
                calib_ids,
                train_idx,
                val_idx,
                quant_by_ckpt,
                dense_updates,
                qc,
                ex.devices,
                resolve,
                log=print,
                head_inputs=head_inputs,
                v4_opts=opts,
            )
            quant_by_ckpt.update(fk_t)
            dense_updates.update(fk_d)
            qad_summary["final_kl"] = {
                k: v for k, v in fk_info.items() if k not in ("evals", "steps_log")
            }

    del model

    tot_qbytes = sum(tensor_nbytes_v4(qt) for qt in quant_by_ckpt.values())
    modeled_sum = sum(
        tensor_bpw_v4(qt) * (qt.shape[0] * qt.shape[1]) for qt in quant_by_ckpt.values()
    )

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
                elif k_name in dense_updates:
                    out_tensors[k_name] = dense_updates[k_name].contiguous()
                    non_quant_count += 1
                else:
                    out_tensors[k_name] = f.get_tensor(k_name)
                    non_quant_count += 1

    st_tmp = dst / "model.safetensors.tmp"
    st_dst = dst / "model.safetensors"
    save_file(
        out_tensors,
        str(st_tmp),
        metadata={"format": "pt", "hi2_version": FORMAT_VERSION_V41},
    )
    st_tmp.replace(st_dst)
    del out_tensors

    _copy_auxiliary_files(src, dst)

    cfg = json.loads((src / "config.json").read_text())
    cfg["quantization_config"] = {
        "quant_method": QUANT_METHOD_V4,
        "format_version": FORMAT_VERSION_V41,
        "spec_version": SPEC_VERSION_V4,
        "codebook": codebook,
        "transform": "fwht128_1d",
        "col_seed": SEED_COL,
        "tile": TILE,
        "bit_widths": list(bits),
        "smooth": smooth,
        "act_order": act_order,
        "refine_passes": refine_passes,
        "post_gptq_col_scale": bool(post_gptq_col_scale and use_gptq),
        "use_sensitivity": use_sensitivity,
        "target_bpw": target_bpw,
        "rounding": "gptq" if use_gptq else "nearest",
        "qad": bool(qad and calib_ids is not None),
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
        "format_version": FORMAT_VERSION_V41,
        "spec_version": SPEC_VERSION_V4,
        "quantization_config": cfg["quantization_config"],
        "quantized_layers": len(quant_by_ckpt),
        "non_quantized_tensors": non_quant_count,
        "modified_dense_tensors": sorted(dense_updates),
        "total_linear_weights": tot_weights,
        "calib_tokens": calib_tokens,
        "allow_short_calib": bool(allow_short_calib),
        "modeled_bpw": modeled_sum / tot_weights,
        "actual_quant_bytes": tot_qbytes,
        "actual_quant_bpw": (tot_qbytes * 8.0) / tot_weights,
        "frac_by_bits": {str(b): c / tot_rows for b, c in nb_counts.items()},
        "src_safetensors_bytes": src_bytes,
        "dst_safetensors_bytes": dst_bytes,
        "model_safetensors_sha256": sha256,
        "export_sec": round(export_sec, 2),
        **({"qad": qad_summary} if qad_summary is not None else {}),
    }

    if verify:
        verify_res = verify_v4_checkpoint(
            dst,
            src,
            eval_path=eval_path,
            eval_seqs=eval_seqs,
            seq_len=seq_len,
            prompts=prompts,
            modified_dense=set(dense_updates),
        )
        report["verification"] = verify_res
    rep_tmp = dst / "hi2v4_report.json.tmp"
    rep_tmp.write_text(json.dumps(report, indent=2) + "\n")
    rep_tmp.replace(dst / "hi2v4_report.json")
    return report


def quantize_v41(
    src: Path,
    dst: Path,
    *,
    config: V41Config | None = None,
    calib_path: Path | None = None,
    calib_seqs: int = DEFAULT_CALIB_SEQS,
    seq_len: int = DEFAULT_SEQ_LEN,
    allow_short_calib: bool = False,
    eval_path: Path | None = None,
    eval_seqs: int = 8,
    device: str = "cpu",
    workdir: Path | None = None,
    verify: bool = True,
    model_dtype: str = "auto",
) -> dict:
    """Run the locked HI2 v4.1 + QAD pipeline using :class:`V41Config` defaults."""
    cfg = config or v41_default_config()
    return quantize_and_export_v4(
        src=src,
        dst=dst,
        target_bpw=cfg.target_bpw,
        calib_path=calib_path,
        calib_seqs=calib_seqs,
        seq_len=seq_len,
        allow_short_calib=allow_short_calib,
        codebook=cfg.codebook,
        bits=cfg.bits,
        smooth=cfg.smooth,
        damp=cfg.damp,
        act_order=cfg.act_order,
        refine_passes=cfg.refine_passes,
        post_gptq_col_scale=cfg.post_gptq_col_scale,
        use_sensitivity=cfg.use_sensitivity,
        qad=cfg.qad and calib_path is not None,
        qad_steps=cfg.qad_steps,
        qad_batch=cfg.qad_batch,
        qad_val=cfg.qad_val,
        qad_lr_w=cfg.qad_lr_w,
        qad_lr_p=cfg.qad_lr_p,
        qad_train_norms=cfg.qad_train_norms,
        qad_kl_layers=cfg.qad_kl_layers,
        qad_surrogate=cfg.qad_surrogate,
        qad_rfs_amp=cfg.qad_rfs_amp,
        qad_rfs_norm=cfg.qad_rfs_norm,
        final_kl=cfg.final_kl,
        final_batch=cfg.final_batch,
        final_lr_p=cfg.final_lr_p,
        final_lr_cb=cfg.final_lr_cb,
        final_lr_cs=cfg.final_lr_cs,
        final_lr_norm=cfg.final_lr_norm,
        warmup=cfg.warmup,
        device=device,
        workdir=workdir,
        eval_path=eval_path,
        eval_seqs=eval_seqs,
        verify=verify,
        model_dtype=model_dtype,
    )


def _v4_finite(label: str, tensor: torch.Tensor) -> None:
    if tensor.is_floating_point() or tensor.is_complex():
        for chunk in tensor.reshape(-1).split(1024 * 1024):
            if not bool(torch.isfinite(chunk).all()):
                raise ValueError(f"{label}: non-finite values")


def _validate_v4_container(
    label: str,
    d: dict[str, torch.Tensor],
    *,
    codebook: str,
    col_seed: int,
    col_off: int,
    nparts: int | None,
    base: str,
) -> tuple[int, int, float, bool, bool]:
    """Validate one v4 container (dense linear or stacked MoE) and return summary stats."""
    req = {"codes", "code_off", "row_scale", "row_nbits"}
    opt = {"part_off", "col_scale", *(f"cb{nb}" for nb in SUPPORTED_NBITS)}
    if not req.issubset(d) or set(d) - req - opt:
        raise ValueError(
            f"{label}: missing or unsupported hi2v4 fields {sorted(set(d))}"
        )

    dtypes = {
        "codes": torch.int32,
        "code_off": torch.int32,
        "row_scale": torch.float16,
        "row_nbits": torch.uint8,
        "part_off": torch.int32,
        "col_scale": torch.float16,
        "cb2": torch.float16,
        "cb3": torch.float16,
        "cb4": torch.float16,
    }
    for fld, tensor in d.items():
        if tensor.dtype != dtypes[fld]:
            raise ValueError(
                f"{label}.hi2v4_{fld}: expected {dtypes[fld]}, got {tensor.dtype}"
            )
        _v4_finite(f"{label}.hi2v4_{fld}", tensor)

    nb = d["row_nbits"].to(torch.int64)
    r = nb.numel()
    if nb.ndim != 1 or r == 0:
        raise ValueError(f"{label}.hi2v4_row_nbits: expected non-empty 1D tensor")
    if not bool(((nb == 2) | (nb == 3) | (nb == 4)).all()):
        raise ValueError(f"{label}.hi2v4_row_nbits: supported widths are 2, 3, 4")

    rs = d["row_scale"]
    if rs.shape != (r,):
        raise ValueError(
            f"{label}.hi2v4_row_scale: shape {tuple(rs.shape)}, expected {(r,)}"
        )
    if bool((rs < 0).any()):
        raise ValueError(f"{label}.hi2v4_row_scale: negative scale")

    co = d["code_off"].to(torch.int64)
    if co.shape != (r + 1,) or int(co[0]) != 0 or int(co[-1]) != d["codes"].numel():
        raise ValueError(f"{label}.hi2v4_code_off: invalid offsets or codes length")
    if d["codes"].ndim != 1:
        raise ValueError(f"{label}.hi2v4_codes: expected 1D tensor")

    nb0 = int(nb[0])
    w0 = int(co[1] - co[0])
    k = (w0 * 32) // nb0
    if k <= 0 or k % TILE or (w0 * 32) % nb0:
        raise ValueError(
            f"{label}: inferred K={k} is not a positive multiple of {TILE}"
        )
    if bool(((k * nb) % 32 != 0).any()):
        raise ValueError(f"{label}: row width {k} incompatible with row_nbits")
    expected_strides = (k * nb) // 32
    if not torch.equal(co[1:] - co[:-1], expected_strides):
        raise ValueError(f"{label}.hi2v4_code_off: row stride mismatch")

    has_cs = "col_scale" in d
    has_cb = any(f"cb{b}" in d for b in SUPPORTED_NBITS)
    if nparts is not None:
        po = d[STACK_MARK_V4].to(torch.int64)
        if po.ndim != 1 or po.numel() < 2 or int(po[0]) != 0 or int(po[-1]) != r:
            raise ValueError(f"{label}.hi2v4_part_off: invalid bounds")
        if bool((po[1:] <= po[:-1]).any()):
            raise ValueError(f"{label}.hi2v4_part_off: non-increasing offsets")
        if (po.numel() - 1) % nparts:
            raise ValueError(
                f"{label}.hi2v4_part_off: length incompatible with nparts={nparts}"
            )
        e_count = (po.numel() - 1) // nparts
        if has_cs:
            cs = d["col_scale"]
            if cs.shape != (e_count, k) or bool((cs <= 0).any()):
                raise ValueError(
                    f"{label}.hi2v4_col_scale: invalid shape or non-positive scales"
                )
        for b in SUPPORTED_NBITS:
            key = f"cb{b}"
            if key in d:
                cb = d[key]
                if cb.shape != (e_count * nparts, 1 << b):
                    raise ValueError(
                        f"{label}.hi2v4_{key}: invalid shape {tuple(cb.shape)}"
                    )
                if bool((cb[:, 1:] < cb[:, :-1]).any()):
                    raise ValueError(
                        f"{label}.hi2v4_{key}: codebook levels must be ascending"
                    )
        members = split_stack_v4(
            d, nparts, codebook=codebook, col_seed=col_seed, col_off=col_off
        )
        n_logical = 0
        w_sum = 0
        b_sum = 0.0
        for ei, parts_list in enumerate(members):
            for qt in parts_list:
                n_logical += 1
                nw = qt.shape[0] * qt.shape[1]
                w_sum += nw
                b_sum += tensor_bpw_v4(qt) * nw
                if ei == 0 or (e_count <= 2 and qt.shape[0] <= 64):
                    _v4_finite(f"{label}[e={ei}]", dequantize_v4(qt))
        return n_logical, w_sum, b_sum, has_cb, has_cs

    if has_cs:
        cs = d["col_scale"]
        if cs.shape != (k,) or bool((cs <= 0).any()):
            raise ValueError(
                f"{label}.hi2v4_col_scale: invalid shape or non-positive scales"
            )
    for b in SUPPORTED_NBITS:
        key = f"cb{b}"
        if key in d:
            cb = d[key]
            if cb.shape != (1 << b,):
                raise ValueError(
                    f"{label}.hi2v4_{key}: invalid shape {tuple(cb.shape)}"
                )
            if bool((cb[1:] < cb[:-1]).any()):
                raise ValueError(
                    f"{label}.hi2v4_{key}: codebook levels must be ascending"
                )

    raw = {f"{base}.{TENSOR_PREFIX_V4}{fld}": val for fld, val in d.items()}
    qt = from_tensors_v4(
        raw, base, codebook=codebook, col_seed=col_seed, col_off=col_off
    )
    if r <= 64:
        _v4_finite(label, dequantize_v4(qt))
    else:
        sub_r = 16
        sub_co = co[: sub_r + 1]
        sub_codes = d["codes"][: int(sub_co[-1])]
        sub_raw = {
            f"{base}.{TENSOR_PREFIX_V4}codes": sub_codes,
            f"{base}.{TENSOR_PREFIX_V4}code_off": sub_co.to(torch.int32),
            f"{base}.{TENSOR_PREFIX_V4}row_scale": rs[:sub_r],
            f"{base}.{TENSOR_PREFIX_V4}row_nbits": d["row_nbits"][:sub_r],
            **(
                {f"{base}.{TENSOR_PREFIX_V4}col_scale": d["col_scale"]}
                if has_cs
                else {}
            ),
            **{
                f"{base}.{TENSOR_PREFIX_V4}cb{b}": d[f"cb{b}"]
                for b in SUPPORTED_NBITS
                if f"cb{b}" in d
            },
        }
        _v4_finite(
            label,
            dequantize_v4(
                from_tensors_v4(
                    sub_raw, base, codebook=codebook, col_seed=col_seed, col_off=col_off
                )
            ),
        )
    return 1, r * k, tensor_bpw_v4(qt) * (r * k), has_cb, has_cs


def validate_v4_checkpoint(ckpt_dir: Path, log=print) -> dict:
    """Fast CPU structural validation for single/sharded, dense/stacked HI2 v4.0/v4.1 checkpoints."""
    from .checkpoint import _local_path, _read_json
    from .stack import GROUPS

    ckpt_dir = Path(ckpt_dir)
    cfg_path = _local_path(ckpt_dir, "config.json")
    if not cfg_path.is_file():
        raise ValueError(f"{ckpt_dir}: missing config.json")
    cfg = _read_json(cfg_path)
    qcfg = cfg.get("quantization_config")
    if (
        not isinstance(qcfg, dict)
        or qcfg.get("quant_method") not in QUANT_METHOD_V4_NAMES
    ):
        raise ValueError(
            f"{cfg_path}: unsupported quant_method (expected {QUANT_METHOD_V4!r})"
        )
    ver = str(qcfg.get("format_version") or qcfg.get("version") or "")
    if ver not in SUPPORTED_V4_VERSIONS:
        raise ValueError(f"{cfg_path}: unsupported HI2 v4 version {ver!r}")

    codebook = str(qcfg.get("codebook", "gauss_lm"))
    col_seed = int(qcfg.get("col_seed", SEED_COL))
    col_off = int(qcfg.get("col_off", 0))
    layout = qcfg.get("moe_layout", "per-expert")
    groups = (
        {g: tuple(p) for g, p in qcfg["moe_stacks"].items()}
        if "moe_stacks" in qcfg
        else dict(GROUPS)
    )

    idx_path = ckpt_dir / "model.safetensors.index.json"
    idx_meta: dict = {}
    if idx_path.exists() or idx_path.is_symlink():
        idx_meta = _read_json(
            _local_path(ckpt_dir, "model.safetensors.index.json")
        ).get("metadata", {})

    try:
        wmap = weight_map(ckpt_dir)
    except (OSError, SafetensorError) as exc:
        raise ValueError(f"{ckpt_dir}: unreadable index or shards: {exc}") from exc
    shards = set(wmap.values())
    present = {str(p.relative_to(ckpt_dir)) for p in ckpt_dir.rglob("*.safetensors")}
    if present != shards:
        raise ValueError(
            f"{ckpt_dir}: shard/index mismatch; missing={sorted(shards - present)}, unindexed={sorted(present - shards)}"
        )

    mark = f".{TENSOR_PREFIX_V4}"
    containers: dict[str, tuple[str, set[str]]] = {}
    dense_names: set[str] = set()
    for name, shard in wmap.items():
        if mark not in name:
            dense_names.add(name)
            continue
        base, fld = name.rsplit(mark, 1)
        if not base:
            raise ValueError(f"{ckpt_dir}: empty hi2v4 base name for {name}")
        old_sh, flds = containers.setdefault(base, (shard, set()))
        if old_sh != shard:
            raise ValueError(f"{ckpt_dir}:{base}: hi2v4 fields split across shards")
        flds.add(fld)
    if not containers:
        raise ValueError(f"{ckpt_dir}: zero expected hi2v4 quantized tensors")

    logical_count = 0
    stack_count = 0
    weight_sum = 0
    bit_sum = 0.0
    total_tensor_bytes = 0
    has_cb_tables = False
    has_col_scale = False
    quant_logical: set[str] = set()

    for shard in sorted(shards):
        sh_path = _local_path(ckpt_dir, shard)
        try:
            with safe_open(sh_path, framework="pt", device="cpu") as f:
                keys = set(f.keys())
                indexed = {n for n, s in wmap.items() if s == shard}
                if keys != indexed:
                    raise ValueError(f"{sh_path}: tensor/index coverage mismatch")
                for k_name in keys:
                    sl = f.get_slice(k_name)
                    n_elem = 1
                    for dim in sl.get_shape():
                        n_elem *= int(dim)
                    dt_n = {
                        "F64": 8,
                        "I64": 8,
                        "F32": 4,
                        "I32": 4,
                        "F16": 2,
                        "BF16": 2,
                        "I16": 2,
                        "U16": 2,
                        "I8": 1,
                        "U8": 1,
                        "BOOL": 1,
                    }.get(str(sl.get_dtype()), 1)
                    total_tensor_bytes += n_elem * dt_n
                for dn in sorted(keys & dense_names):
                    _v4_finite(f"{sh_path}:{dn}", f.get_tensor(dn))
                for base, (loc, flds) in sorted(containers.items()):
                    if loc != shard:
                        continue
                    nparts = None
                    if STACK_MARK_V4 in flds:
                        grp = base.rpartition(".")[2]
                        if layout != "stacked" or grp not in groups:
                            raise ValueError(
                                f"{sh_path}:{base}: stack contradicts config/moe_layout/moe_stacks"
                            )
                        parts = groups[grp]
                        nparts = len(parts)
                        stack_count += 1
                        e_cnt = (
                            f.get_slice(f"{base}{mark}{STACK_MARK_V4}").get_shape()[0]
                            - 1
                        ) // nparts
                        pre = base.rpartition(".")[0]
                        for ei in range(e_cnt):
                            for pname in parts:
                                quant_logical.add(f"{pre}.{ei}.{pname}.weight")
                    else:
                        quant_logical.add(f"{base}.weight")
                    d = {fld: f.get_tensor(f"{base}{mark}{fld}") for fld in flds}
                    n_log, nw, nb_w, cb_flag, cs_flag = _validate_v4_container(
                        f"{sh_path}:{base}",
                        d,
                        codebook=codebook,
                        col_seed=col_seed,
                        col_off=col_off,
                        nparts=nparts,
                        base=base,
                    )
                    logical_count += n_log
                    weight_sum += nw
                    bit_sum += nb_w
                    has_cb_tables = has_cb_tables or cb_flag
                    has_col_scale = has_col_scale or cs_flag
        except (OSError, SafetensorError) as exc:
            raise ValueError(f"{sh_path}: unreadable shard: {exc}") from exc

    dup = sorted(quant_logical & dense_names)
    if dup:
        raise ValueError(f"{ckpt_dir}: duplicate logical tensor(s) {dup}")
    expected_total = idx_meta.get("total_size") if isinstance(idx_meta, dict) else None
    if isinstance(expected_total, int) and expected_total != total_tensor_bytes:
        raise ValueError(
            f"{ckpt_dir}: model.safetensors.index.json total_size {expected_total} != {total_tensor_bytes}"
        )

    avg_bpw = bit_sum / max(weight_sum, 1)
    log(
        f"validate_v4 full_structural: v{ver}, {logical_count} logical tensors "
        f"({stack_count} stacks), {len(shards)} shard(s), avg_bpw={avg_bpw:.4f}"
    )
    return {
        "mode": "full_structural",
        "status": "ok",
        "ok": True,
        "format_version": ver,
        "tensors": logical_count,
        "checked": logical_count,
        "expected": logical_count,
        "coverage": 1.0,
        "stacks": stack_count,
        "avg_bpw": round(avg_bpw, 6),
        "has_codebook_tables": has_cb_tables,
        "has_col_scale": has_col_scale,
        "non_quantized_tensors": len(dense_names),
        "shards": len(shards),
        "native_runtime": "not_run",
    }


def verify_v4_checkpoint(
    ckpt_dir: Path,
    src_dir: Path,
    eval_path: Path | None = None,
    eval_seqs: int = 8,
    seq_len: int = 512,
    prompts: tuple[str, ...] = DEFAULT_PROMPTS,
    modified_dense: set[str] | None = None,
    model_dtype: str = "auto",
) -> dict:
    """Reload ``ckpt_dir`` from disk, verify every tensor, and score vs ``src_dir``."""
    t0 = time.time()
    ckpt_dir = Path(ckpt_dir)
    src_dir = Path(src_dir)
    cfg = json.loads((ckpt_dir / "config.json").read_text())
    qcfg = cfg["quantization_config"]
    assert qcfg["quant_method"] in QUANT_METHOD_V4_NAMES
    ver = str(qcfg.get("format_version") or qcfg.get("version") or "")
    assert ver in SUPPORTED_V4_VERSIONS, f"unsupported format_version {ver!r}"
    codebook = qcfg["codebook"]
    col_seed = int(qcfg["col_seed"])

    if modified_dense is None:
        rep_path = ckpt_dir / "hi2v4_report.json"
        if rep_path.is_file():
            rep_data = json.loads(rep_path.read_text())
            modified_dense = set(rep_data.get("modified_dense_tensors", []))
        else:
            modified_dense = set()

    ckpt_path = ckpt_dir / "model.safetensors"
    src_map = weight_map(src_dir)

    dequantized: dict[str, torch.Tensor] = {}
    dense_overrides: dict[str, torch.Tensor] = {}
    non_quant_checked = 0
    suffix_codes = f".{TENSOR_PREFIX_V4}codes"

    with safe_open(ckpt_path, framework="pt", device="cpu") as f:
        keys = set(f.keys())
        v4_bases = sorted(
            k[: -len(suffix_codes)] for k in keys if k.endswith(suffix_codes)
        )
        v4_tensor_names = set()
        for base in v4_bases:
            d = {}
            for fld in (
                "codes",
                "code_off",
                "row_scale",
                "row_nbits",
                "col_scale",
                "cb2",
                "cb3",
                "cb4",
            ):
                name = f"{base}.{TENSOR_PREFIX_V4}{fld}"
                if name in keys:
                    d[name] = f.get_tensor(name)
                    v4_tensor_names.add(name)
            qt = from_tensors_v4(d, base, codebook=codebook, col_seed=col_seed)
            w_deq = dequantize_v4(qt)
            if not torch.isfinite(w_deq).all():
                raise ValueError(f"{base}: non-finite dequantized weights")
            dequantized[base + ".weight"] = w_deq

        # Verify every non-quantized tensor matches source bit-for-bit (except QAD-updated norms).
        non_quant_keys = sorted(keys - v4_tensor_names)
        src_files = {}
        try:
            for k_name in non_quant_keys:
                shard = src_map[k_name]
                sf = src_files.get(shard)
                if sf is None:
                    sf = src_files[shard] = safe_open(
                        src_dir / shard, framework="pt", device="cpu"
                    )
                got = f.get_tensor(k_name)
                ref = sf.get_tensor(k_name)
                if k_name in modified_dense:
                    if got.shape != ref.shape or not torch.isfinite(got).all():
                        raise ValueError(f"{k_name}: invalid QAD-modified dense tensor")
                    dense_overrides[k_name] = got
                elif got.dtype != ref.dtype or not torch.equal(got, ref):
                    raise ValueError(
                        f"{k_name}: non-quantized tensor mismatch against {src_dir}"
                    )
                non_quant_checked += 1
        finally:
            src_files.clear()

    tok = (
        AutoTokenizer.from_pretrained(ckpt_dir)
        if (eval_path is not None or prompts)
        else None
    )
    model = load_hf_model(src_dir, model_dtype=model_dtype)
    model.eval()

    eval_ids = (
        _load_token_windows(Path(eval_path), tok, eval_seqs, seq_len)
        if eval_path is not None
        else None
    )
    teacher_res = _eval_and_generate(model, tok, eval_ids, prompts, teacher_cache=None)

    resolve = make_resolver(dict.fromkeys(dequantized, "model.safetensors"))
    swapped = 0
    for mod_name, mod in model.named_modules():
        if isinstance(mod, torch.nn.Linear):
            ck = resolve(mod_name + ".weight")
            if ck is not None and ck in dequantized:
                mod.weight.data.copy_(dequantized[ck].to(dtype=mod.weight.dtype))
                swapped += 1
    if swapped != len(dequantized):
        raise RuntimeError(
            f"swapped {swapped} modules != {len(dequantized)} disk v4 tensors"
        )
    for k_name, val in dense_overrides.items():
        try:
            prm = model.get_parameter(k_name)
            prm.data.copy_(val.to(dtype=prm.dtype))
        except AttributeError:
            pass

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
    ap = argparse.ArgumentParser(
        description="Export and verify an HI2 v4.0 checkpoint (CPU)"
    )
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--dst", type=Path, required=True)
    ap.add_argument("--target-bpw", type=float, default=3.5)
    ap.add_argument("--calib", type=Path, default=None)
    ap.add_argument("--calib-seqs", type=int, default=DEFAULT_CALIB_SEQS)
    ap.add_argument("--eval", type=Path, default=None)
    ap.add_argument("--eval-seqs", type=int, default=8)
    ap.add_argument("--seq-len", type=int, default=DEFAULT_SEQ_LEN)
    ap.add_argument("--allow-short-calib", action="store_true", default=False)
    ap.add_argument(
        "--codebook", choices=("gauss_lm", "uniform_sym"), default="gauss_lm"
    )
    ap.add_argument("--smooth", type=float, default=0.0)
    ap.add_argument("--damp", type=float, default=0.01)
    ap.add_argument(
        "--post-gptq-col-scale",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    args = ap.parse_args()

    rep = quantize_and_export_v4(
        src=args.src,
        dst=args.dst,
        target_bpw=args.target_bpw,
        calib_path=args.calib,
        calib_seqs=args.calib_seqs,
        seq_len=args.seq_len,
        allow_short_calib=args.allow_short_calib,
        codebook=args.codebook,
        smooth=args.smooth,
        damp=args.damp,
        post_gptq_col_scale=args.post_gptq_col_scale,
        eval_path=args.eval,
        eval_seqs=args.eval_seqs,
    )
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
