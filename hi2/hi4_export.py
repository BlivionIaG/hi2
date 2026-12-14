# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the hi2 project
"""HI4 checkpoint exporter: int4 W4A4 (``v_dot8_i32_i4``) for gfx1030.

Reuses the HI2 v6 model loader, tokenizer, calibration windowing, eligibility
filter and rotation/Hessian capture; swaps the per-layer quantizer for
:func:`hi2.hi4.quantize_matrix_hi4` and writes the HI4 v0 tensor set
(``hi4_weight`` / ``hi4_row_scale`` / ``hi4_group_scale`` / ``hi4_rot_signs``).
"""

from __future__ import annotations

import contextlib
import json
import time
from pathlib import Path
from typing import Any

import regex as re
import torch
from safetensors.torch import save_file

from .calib import (
    DEFAULT_CALIB_SEQS,
    DEFAULT_SEQ_LEN,
    is_moe_model,
    validate_calib_budget,
)
from .checkpoint import open_source, source_map, weight_map
from .export_v6 import _collect_a8_rot_stats_in_memory, is_eligible_v6
from .hi4 import (
    HI4_GROUP,
    HI4_GROUPS,
    HI4_ROT,
    HI4_VERSION,
    Hi4Tensor,
    dequantize_hi4,
    quantize_matrix_hi4,
    to_tensors_hi4,
)
from .model_loader import load_hf_model, load_tokenizer
from .moe import unfuse_experts
from .streaming_common import _copy_auxiliary_files, _load_token_windows
from .transform import unrot_1d


def load_dequantized_hi4(dst: Path) -> dict[str, torch.Tensor]:
    """Dense fp32 state dict of an HI4 v0 checkpoint (rotated weights unrotated)."""
    cfg = json.loads((Path(dst) / "config.json").read_text())
    qc = cfg.get("quantization_config") or {}
    rotation = qc.get("rotation", "had")
    smap = source_map(Path(dst))
    out: dict[str, torch.Tensor] = {}
    parts: dict[str, dict[str, torch.Tensor]] = {}
    for shard in sorted(set(smap.values())):
        with open_source(Path(dst), shard) as f:
            for name in f.keys():  # noqa: SIM118
                if ".hi4_" in name:
                    base, _, field = name.rpartition(".hi4_")
                    parts.setdefault(base, {})[field] = f.get_tensor(name)
                else:
                    out[name] = f.get_tensor(name)
    for base, fields in parts.items():
        w = fields["weight"]
        shape = (int(w.shape[0]), int(w.shape[1]) * 8)
        t = Hi4Tensor(
            weight=w,
            row_scale=fields["row_scale"],
            group_scale=fields["group_scale"],
            rot_signs=fields["rot_signs"],
            shape=shape,
            esc_rows=fields.get("esc_rows"),
            esc_weight8=fields.get("esc_weight8"),
            esc_cols=fields.get("esc_cols"),
            esc_col_weight8=fields.get("esc_col_weight8"),
            esc_col_scale=fields.get("esc_col_scale"),
        )
        dense = dequantize_hi4(t)
        if rotation != "none":
            dense = unrot_1d(dense, tile=HI4_ROT)
        out[f"{base}.weight"] = dense.float()
    return out


def _eligible_modules(
    model: torch.nn.Module,
    src: Path,
    *,
    include: str | None,
    exclude: str | None,
) -> list[tuple[str, torch.nn.Linear, str]]:
    wmap = weight_map(src)
    from .checkpoint import make_resolver

    resolve = make_resolver(wmap)
    inc = re.compile(include) if include else None
    exc = re.compile(exclude) if exclude else re.compile(r"$^")
    out: list[tuple[str, torch.nn.Linear, str]] = []
    for mod_name, mod in model.named_modules():
        if not isinstance(mod, torch.nn.Linear):
            continue
        wname = resolve(f"{mod_name}.weight")
        if wname is None:
            continue
        if is_eligible_v6(
            wname,
            mod.weight.shape,
            mod.weight.dtype,
            inc,
            exc,
            rot_in=HI4_ROT,
            plain6_include=None,
            tier6_include=None,
            plain8_include=None,
            row_table_include=None,
        ):
            out.append((mod_name, mod, wname))
    return out


def _sqnr(x: torch.Tensor, y: torch.Tensor) -> float:
    num = float(x.to(torch.float64).square().sum())
    den = float((x.to(torch.float64) - y.to(torch.float64)).square().sum())
    return 10.0 * torch.log10(torch.tensor(num / max(den, 1e-30))).item()


def quantize_and_export_hi4(
    src: Path,
    dst: Path,
    *,
    include: str | None = None,
    exclude: str | None = None,
    calib_path: Path | None = None,
    calib_seqs: int = DEFAULT_CALIB_SEQS,
    seq_len: int = DEFAULT_SEQ_LEN,
    allow_short_calib: bool = False,
    device: str = "cuda:0",
    model_dtype: str = "auto",
    trust_remote_code: bool = False,
    damp: float = 0.01,
    gptq: bool = True,
    qad: bool = True,
    group: int = HI4_GROUP,
    act_order: bool = True,
    escape_rows_frac: float = 0.0,
    escape_cols_frac: float = 0.0,
    activation_qad: bool = True,
    verify: bool = True,
    log=print,
) -> dict[str, Any]:
    """Quantize ``src`` to an HI4 v0 checkpoint at ``dst``."""
    if group not in HI4_GROUPS:
        raise ValueError(f"group must be one of {HI4_GROUPS}, got {group}")
    if escape_rows_frac < 0.0 or escape_rows_frac >= 1.0:
        raise ValueError("escape_rows_frac must be in [0, 1)")
    if escape_cols_frac < 0.0 or escape_cols_frac >= 1.0:
        raise ValueError("escape_cols_frac must be in [0, 1)")
    t0 = time.time()
    src, dst = Path(src), Path(dst)
    dst.mkdir(parents=True, exist_ok=True)
    dev = torch.device(device)
    calibrated = calib_path is not None
    if calibrated:
        validate_calib_budget(
            calib_seqs * seq_len,
            is_moe=is_moe_model(src),
            allow_short_calib=allow_short_calib,
        )

    calib_ids: torch.Tensor | None = None
    if calibrated:
        tok = load_tokenizer(src, trust_remote_code=trust_remote_code)
        calib_ids = _load_token_windows(Path(calib_path), tok, calib_seqs, seq_len)

    model = load_hf_model(
        src, model_dtype=model_dtype, trust_remote_code=trust_remote_code
    )
    model.eval()
    with contextlib.suppress(Exception):
        unfuse_experts(model)

    elig = _eligible_modules(model, src, include=include, exclude=exclude)
    if not elig:
        raise ValueError(f"{src}: no eligible linear weights for HI4")

    h_rot_map: dict[str, torch.Tensor] = {}
    if calibrated and calib_ids is not None:
        model.to(dev)
        rot_map = {wname: (HI4_ROT, 1) for _m, _mod, wname in elig}
        h_rot_map, _n = _collect_a8_rot_stats_in_memory(
            model,
            [(m, mod, w, None) for m, mod, w in elig],
            calib_ids,
            rot_map,
            dev,  # type: ignore[arg-type]
        )
        model.cpu()

    quant: dict[str, Hi4Tensor] = {}
    tot_weights = 0
    for _mname, mod, wname in elig:
        w = mod.weight.detach().to(dev, torch.float32)
        h = h_rot_map.get(wname)
        r, k = w.shape
        quant[wname] = quantize_matrix_hi4(
            w,
            h,
            group=group,
            gptq=bool(gptq and h is not None),
            lwc=True,
            qad=bool(qad),
            damp=damp,
            act_order=bool(act_order and gptq and h is not None),
            escape_rows=int(round(escape_rows_frac * r)),
            escape_cols=int(round(escape_cols_frac * k)),
        )
        tot_weights += int(w.numel())
    del model

    out_tensors: dict[str, torch.Tensor] = {}
    non_quant = 0
    for sh in sorted(set(source_map(src).values())):
        with open_source(src, sh) as f:
            for k_name in f.keys():  # noqa: SIM118
                if k_name in quant:
                    out_tensors.update(
                        to_tensors_hi4(quant[k_name], k_name.removesuffix(".weight"))
                    )
                else:
                    out_tensors[k_name] = f.get_tensor(k_name)
                    non_quant += 1

    st_tmp = dst / "model.safetensors.tmp"
    save_file(
        out_tensors, str(st_tmp), metadata={"format": "pt", "hi4_version": HI4_VERSION}
    )
    st_tmp.replace(dst / "model.safetensors")
    del out_tensors

    _copy_auxiliary_files(src, dst)
    cfg = json.loads((src / "config.json").read_text())
    qbytes = sum(
        int(v.numel()) * int(v.element_size())
        for t in quant.values()
        for v in to_tensors_hi4(t, "x").values()
    )
    actual_bpw = 8.0 * qbytes / max(tot_weights, 1)
    cfg["quantization_config"] = {
        "quant_method": "hi4",
        "version": HI4_VERSION,
        "group_size": group,
        "activation_group_size": group,
        "activation_quant": "per_token_asym_int4",
        "activation_qad": bool(activation_qad),
        "rotation": "had",
        "gptq": bool(gptq and calibrated),
        "qad": bool(qad),
        "act_order_gptq": bool(act_order and gptq and calibrated),
        "escapes": {
            "row_frac": float(escape_rows_frac),
            "col_frac": float(escape_cols_frac),
        },
        "bpw": round(actual_bpw, 4),
    }
    (dst / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")

    report: dict[str, Any] = {
        "quant_method": "hi4",
        "version": HI4_VERSION,
        "quantized_layers": len(quant),
        "non_quant_tensors": non_quant,
        "weights": tot_weights,
        "bpw": round(actual_bpw, 4),
        "elapsed_s": round(time.time() - t0, 1),
    }
    if verify and quant:
        # Weight SQNR after unrotation on up to 4 layers (cheap structural gate).
        sample = list(quant.items())[:4]
        sqnrs = {}
        smap = source_map(src)
        for wname, t in sample:
            with open_source(src, smap[wname]) as f:
                w = f.get_tensor(wname).to(torch.float32)
            d = unrot_1d(dequantize_hi4(t), tile=HI4_ROT)
            sqnrs[wname] = round(_sqnr(w, d), 3)
        report["sqnr_db"] = sqnrs
        report["sqnr_min_db"] = min(sqnrs.values())
    (dst / "hi4_report.json").write_text(json.dumps(report, indent=2) + "\n")
    log(f"hi4: {len(quant)} layers, {report['elapsed_s']}s, {dst}")
    return report
