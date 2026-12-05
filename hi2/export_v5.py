# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the hi2 project
"""HI2 v5.0 in-memory exporter, structural validator, and numerical verifier."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import regex as re
import torch
from safetensors import SafetensorError, safe_open
from safetensors.torch import save_file

from .calib import (
    DEFAULT_CALIB_SEQS,
    DEFAULT_SEQ_LEN,
    RECOMMENDED_CALIB_TOKENS_LARGE_MOE,
    assess_v5_standard_compliance,
    extract_num_experts,
    is_moe_model,
    validate_calib_budget,
)
from .checkpoint import (
    DEFAULT_EXCLUDE,
    _local_path,
    _read_json,
    is_eligible_v5,
    make_resolver,
    open_source,
    source_map,
    weight_map,
)
from .conformance_v5 import (
    MANIFEST_FILENAME,
    verify_sha256_manifest,
    write_sha256_manifest,
)
from .encode_v4 import is_moe_w13_name
from .encode_v5 import (
    TensorTableV5,
    allocate_blocks_v5,
    damping_for_name_v5,
    encode_rows_v5,
    is_rot_out_allowed_v5,
    transform_sigma_v5,
)
from .executor import Executor, activate
from .export_v4 import (
    _collect_hessians,
    _copy_auxiliary_files,
    _load_token_windows,
    _smoothing_from_diag,
)
from .format_v5 import (
    CODEBOOKS_V5,
    FIELDS_V5,
    FORMAT_VERSION_V50,
    QUANT_METHOD_V5,
    QUANT_NBITS_V5,
    ROW_GROUP_V5,
    ROW_TABLE_MODES_V5,
    STACK_MARK_V5,
    SUPPORTED_NBITS_V5,
    SUPPORTED_ROT_IN_V5,
    SUPPORTED_ROT_OUT_V5,
    SUPPORTED_V5_VERSIONS,
    TENSOR_PREFIX_V5,
    HI2V5Checkpoint,
    HI2V5Tensor,
    dequantize_row_table_v5,
    dequantize_v5,
    from_row_table_tensors_v5,
    from_tensors_v5,
    quantize_row_table_int8_v5,
    quantize_row_table_packed_v5,
    split_stack_v5,
    tensor_bpw_v5,
    tensor_nbytes_v5,
    to_row_table_tensors_v5,
    to_tensors_v5,
    unpack_i8_stored_v5,
)
from .model_loader import load_hf_model, load_tokenizer
from .moe import read_fused_expert_slice, unfuse_experts
from .transform import SEED_COL, SEED_ROW, rot_1d, rot_rows_1d

DEFAULT_ROW_TABLE_INCLUDE = (
    r"(?:^|\.)(?:embed_tokens\.weight"
    r"|ngram_embedding\.shard_\d+\.weight"
    r"|engram_layer\.multi_head_embedding(?:\.[^.]+)*\.weight"
    r"|lookup_table\.weight|engram_table\.weight)$"
)


def default_bits_v5(target_bpw: float) -> tuple[int, ...]:
    """Default block bit-width candidates for ``HI2 v5.0``."""
    return (3, 4) if float(target_bpw) >= 3.2 else (2, 3, 4)


def resolve_role_rot_v5(
    name: str, *, rot_in: int = 128, rot_out: int = 1
) -> tuple[int, int]:
    """Resolve effective ``(rot_in, rot_out)`` for projection ``name`` (enforcing ``!w13`` guardrail)."""
    eff_in = int(rot_in)
    eff_out = int(rot_out) if (int(rot_out) > 1 and is_rot_out_allowed_v5(name)) else 1
    if is_moe_w13_name(name) and eff_out != 1:
        raise ValueError(f"{name}: MoE w13 must keep rot_out=1")
    return eff_in, eff_out


def _finite(label: str, tensor: torch.Tensor) -> None:
    if tensor.is_floating_point() or tensor.is_complex():
        for chunk in tensor.reshape(-1).split(1024 * 1024):
            if not bool(torch.isfinite(chunk).all()):
                raise ValueError(f"{label}: non-finite tensor values")


def _row_table_kind(flds: set[str]) -> str | None:
    if "row_i8" in flds:
        return "int8row"
    if "row_codes" in flds:
        return "packedrow"
    return None


def _validate_v5_container(
    label: str,
    d: dict[str, torch.Tensor],
    *,
    codebook: str,
    rot_in: int,
    rot_out: int,
    col_seed: int,
    row_seed: int,
    col_off: int,
    row_off: int,
    nparts: int | None,
    base: str,
) -> tuple[int, int, float, bool, bool]:
    req = set(FIELDS_V5)
    opt = {STACK_MARK_V5, "col_scale", *(f"cb{nb}_i8" for nb in QUANT_NBITS_V5)}
    if not req.issubset(d) or set(d) - req - opt:
        raise ValueError(
            f"{label}: missing or unsupported hi2v5 fields {sorted(set(d))}"
        )

    dtypes = {
        "codes": torch.int32,
        "block_off": torch.int32,
        "block_nbits": torch.uint8,
        "row_scale": torch.float32,
        "part_off": torch.int32,
        "col_scale": torch.float16,
        "cb2_i8": torch.int8,
        "cb3_i8": torch.int8,
        "cb4_i8": torch.int8,
    }
    for fld, tensor in d.items():
        if tensor.dtype != dtypes[fld]:
            raise ValueError(
                f"{label}.hi2v5_{fld}: expected {dtypes[fld]}, got {tensor.dtype}"
            )
        _finite(f"{label}.hi2v5_{fld}", tensor)

    rs = d["row_scale"]
    r = rs.numel()
    if rs.ndim != 1 or r == 0 or bool((rs < 0).any()):
        raise ValueError(f"{label}.hi2v5_row_scale: invalid shape or negative scale")
    g_r = math.ceil(r / ROW_GROUP_V5)
    bn = d["block_nbits"].to(torch.int64)
    if bn.shape != (g_r,):
        raise ValueError(
            f"{label}.hi2v5_block_nbits: shape {tuple(bn.shape)} != {(g_r,)}"
        )
    if not all(int(x) in SUPPORTED_NBITS_V5 for x in set(bn.tolist())):
        raise ValueError(f"{label}.hi2v5_block_nbits: unsupported nbits")
    bo = d["block_off"].to(torch.int64)
    if bo.shape != (g_r + 1,) or int(bo[0]) != 0 or int(bo[-1]) != d["codes"].numel():
        raise ValueError(f"{label}.hi2v5_block_off: invalid offsets or codes length")
    if d["codes"].ndim != 1:
        raise ValueError(f"{label}.hi2v5_codes: expected 1-D tensor")

    has_cs = "col_scale" in d
    has_cb = any(f"cb{b}_i8" in d for b in QUANT_NBITS_V5)
    if nparts is not None:
        po = d[STACK_MARK_V5].to(torch.int64)
        if po.ndim != 1 or po.numel() < 2 or int(po[0]) != 0 or int(po[-1]) != r:
            raise ValueError(f"{label}.hi2v5_part_off: invalid bounds")
        if bool((po[1:] <= po[:-1]).any()) or (po.numel() - 1) % nparts:
            raise ValueError(f"{label}.hi2v5_part_off: invalid expert slices")
        members = split_stack_v5(
            d,
            nparts,
            codebook=codebook,
            rot_in=rot_in,
            rot_out=rot_out,
            col_seed=col_seed,
            row_seed=row_seed,
            col_off=col_off,
            row_off=row_off,
        )
        e_count = len(members)
        if has_cs:
            cs = d["col_scale"]
            if cs.shape != (e_count, members[0][0].shape[1]) or bool((cs <= 0).any()):
                raise ValueError(f"{label}.hi2v5_col_scale: invalid stacked col_scale")
        n_logical = 0
        w_sum = 0
        b_sum = 0.0
        for ei, parts_list in enumerate(members):
            for qt in parts_list:
                n_logical += 1
                nw = qt.shape[0] * qt.shape[1]
                w_sum += nw
                b_sum += tensor_bpw_v5(qt) * nw
                if ei == 0 or (e_count <= 2 and qt.shape[0] <= 128):
                    _finite(f"{label}[e={ei}]", dequantize_v5(qt))
                    # Verify pack/unpack decode never sees -128 in stored int8.
                    q_i8 = unpack_i8_stored_v5(qt)
                    if bool((q_i8 < -127).any()):
                        raise ValueError(f"{label}[e={ei}]: invalid -128 code")
        return n_logical, w_sum, b_sum, has_cb, has_cs

    raw = {f"{base}.{TENSOR_PREFIX_V5}{fld}": val for fld, val in d.items()}
    qt = from_tensors_v5(
        raw,
        base,
        codebook=codebook,
        rot_in=rot_in,
        rot_out=rot_out,
        col_seed=col_seed,
        row_seed=row_seed,
        col_off=col_off,
        row_off=row_off,
    )
    if has_cs and bool((qt.col_scale <= 0).any()):
        raise ValueError(f"{label}.hi2v5_col_scale: non-positive col_scale")
    q_i8 = unpack_i8_stored_v5(qt)
    if bool((q_i8 < -127).any()):
        raise ValueError(f"{label}: invalid -128 stored weight")
    _finite(label, dequantize_v5(qt))
    return (
        1,
        qt.shape[0] * qt.shape[1],
        tensor_bpw_v5(qt) * (qt.shape[0] * qt.shape[1]),
        has_cb,
        has_cs,
    )


def validate_v5_checkpoint(
    ckpt_dir: Path,
    *,
    expected_tensors: list[str] | tuple[str, ...] | None = None,
    require_report: bool = True,
    verify_manifest: bool = True,
    log=print,
) -> dict:
    """Full CPU structural validation of an HI2 v5.0 checkpoint."""
    from .stack import GROUPS

    ckpt_dir = Path(ckpt_dir)
    cfg_path = _local_path(ckpt_dir, "config.json")
    if not cfg_path.is_file():
        raise ValueError(f"{ckpt_dir}: missing config.json")
    cfg = _read_json(cfg_path)
    qcfg = cfg.get("quantization_config")
    if not isinstance(qcfg, dict) or qcfg.get("quant_method") != QUANT_METHOD_V5:
        raise ValueError(f"{cfg_path}: expected quant_method={QUANT_METHOD_V5!r}")
    ver = str(qcfg.get("format_version") or "")
    if ver not in SUPPORTED_V5_VERSIONS:
        raise ValueError(f"{cfg_path}: unsupported HI2 v5 version {ver!r}")

    codebook = str(qcfg.get("codebook", "gauss_lm_i8"))
    if codebook not in CODEBOOKS_V5:
        raise ValueError(f"{cfg_path}: unsupported v5 codebook {codebook!r}")
    def_rot_in = int(qcfg.get("rot_in", 128))
    def_rot_out = int(qcfg.get("rot_out", 1))
    if def_rot_in not in SUPPORTED_ROT_IN_V5 or def_rot_out not in SUPPORTED_ROT_OUT_V5:
        raise ValueError(
            f"{cfg_path}: invalid rot_in/rot_out ({def_rot_in}/{def_rot_out})"
        )
    col_seed = int(qcfg.get("col_seed", SEED_COL))
    row_seed = int(qcfg.get("row_seed", SEED_ROW))
    col_off = int(qcfg.get("col_off", 0))
    row_off = int(qcfg.get("row_off", 0))
    overrides: dict[str, dict] = dict(qcfg.get("layer_overrides", {}))
    layout = qcfg.get("moe_layout", "per-expert")
    groups = (
        {g: tuple(p) for g, p in qcfg["moe_stacks"].items()}
        if "moe_stacks" in qcfg
        else dict(GROUPS)
    )

    rep_path = _local_path(ckpt_dir, "hi2v5_report.json")
    has_report = rep_path.exists()
    if require_report and not has_report:
        raise ValueError(f"{ckpt_dir}: missing hi2v5_report.json")

    idx_path = ckpt_dir / "model.safetensors.index.json"
    idx_meta: dict = {}
    if idx_path.exists() or idx_path.is_symlink():
        idx_meta = _read_json(idx_path).get("metadata", {})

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

    mark = f".{TENSOR_PREFIX_V5}"
    linear_containers: dict[str, tuple[str, set[str]]] = {}
    row_table_containers: dict[str, tuple[str, set[str], str]] = {}
    dense_names: set[str] = set()
    for name, shard in wmap.items():
        if mark not in name:
            dense_names.add(name)
            continue
        base, fld = name.rsplit(mark, 1)
        if not base:
            raise ValueError(f"{ckpt_dir}: empty hi2v5 base name for {name}")
        if fld in ("row_i8", "row_codes", "row_nbits"):
            old = row_table_containers.get(base)
            if old is not None and old[0] != shard:
                raise ValueError(f"{ckpt_dir}:{base}: row table split across shards")
            flds = old[1] if old is not None else set()
            flds.add(fld)
            kind = _row_table_kind(flds) or (old[2] if old else "pending")
            row_table_containers[base] = (shard, flds, kind)
        elif fld == "row_scale":
            # Could belong to either linear container or row table; resolve after grouping.
            old_rt = row_table_containers.get(base)
            if old_rt is not None:
                if old_rt[0] != shard:
                    raise ValueError(
                        f"{ckpt_dir}:{base}: row table split across shards"
                    )
                old_rt[1].add(fld)
            else:
                old_ln = linear_containers.setdefault(base, (shard, set()))
                if old_ln[0] != shard:
                    raise ValueError(f"{ckpt_dir}:{base}: fields split across shards")
                old_ln[1].add(fld)
        elif fld.startswith("cb") and base in row_table_containers:
            if row_table_containers[base][0] != shard:
                raise ValueError(f"{ckpt_dir}:{base}: row table split across shards")
            row_table_containers[base][1].add(fld)
        else:
            old_ln = linear_containers.setdefault(base, (shard, set()))
            if old_ln[0] != shard:
                raise ValueError(f"{ckpt_dir}:{base}: hi2v5 fields split across shards")
            old_ln[1].add(fld)

    # Reconcile bases where row_scale appeared before row_i8 / row_codes in iteration order.
    for base in list(row_table_containers):
        if base in linear_containers:
            sh_ln, flds_ln = linear_containers.pop(base)
            sh_rt, flds_rt, kind_rt = row_table_containers[base]
            if sh_ln != sh_rt:
                raise ValueError(f"{ckpt_dir}:{base}: row table split across shards")
            flds_rt |= flds_ln
            row_table_containers[base] = (
                sh_rt,
                flds_rt,
                _row_table_kind(flds_rt) or kind_rt,
            )

    if not linear_containers and not row_table_containers:
        raise ValueError(f"{ckpt_dir}: zero hi2v5 quantized tensors")

    logical_count = 0
    stack_count = 0
    row_table_count = 0
    weight_sum = 0
    bit_sum = 0.0
    total_tensor_bytes = 0
    has_cb_tables = False
    has_col_scale = False
    quant_logical: set[str] = set()

    for shard in sorted(shards):
        sh_path = _local_path(ckpt_dir, shard)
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
                _finite(f"{sh_path}:{dn}", f.get_tensor(dn))

            for base, (loc, flds) in sorted(linear_containers.items()):
                if loc != shard:
                    continue
                nparts = None
                if STACK_MARK_V5 in flds:
                    grp = base.rpartition(".")[2]
                    if layout != "stacked" or grp not in groups:
                        raise ValueError(f"{sh_path}:{base}: invalid v5 stack")
                    parts = groups[grp]
                    nparts = len(parts)
                    stack_count += 1
                    e_cnt = (
                        f.get_slice(f"{base}{mark}{STACK_MARK_V5}").get_shape()[0] - 1
                    ) // nparts
                    pre = base.rpartition(".")[0]
                    for ei in range(e_cnt):
                        for pname in parts:
                            quant_logical.add(f"{pre}.{ei}.{pname}.weight")
                else:
                    quant_logical.add(f"{base}.weight")

                ov = overrides.get(base) or overrides.get(f"{base}.weight") or {}
                ri = int(ov.get("rot_in", def_rot_in))
                ro = int(ov.get("rot_out", def_rot_out))
                d = {fld: f.get_tensor(f"{base}{mark}{fld}") for fld in flds}
                n_log, nw, nb_w, cb_flag, cs_flag = _validate_v5_container(
                    f"{sh_path}:{base}",
                    d,
                    codebook=codebook,
                    rot_in=ri,
                    rot_out=ro,
                    col_seed=col_seed,
                    row_seed=row_seed,
                    col_off=col_off,
                    row_off=row_off,
                    nparts=nparts,
                    base=base,
                )
                logical_count += n_log
                weight_sum += nw
                bit_sum += nb_w
                has_cb_tables = has_cb_tables or cb_flag
                has_col_scale = has_col_scale or cs_flag

            for base, (loc, flds, _kind) in sorted(row_table_containers.items()):
                if loc != shard:
                    continue
                raw_rt = {
                    f"{base}{mark}{fld}": f.get_tensor(f"{base}{mark}{fld}")
                    for fld in flds
                }
                rt = from_row_table_tensors_v5(raw_rt, base, codebook=codebook)
                # Sample decode check on first/last rows.
                sample_idx = torch.tensor([0, rt.shape[0] - 1], dtype=torch.int64)
                from .format_v5 import gather_row_table_v5

                _finite(
                    f"{sh_path}:{base}:row_table", gather_row_table_v5(rt, sample_idx)
                )
                row_table_count += 1
                quant_logical.add(f"{base}.weight")

    dup = sorted(quant_logical & dense_names)
    if dup:
        raise ValueError(f"{ckpt_dir}: duplicate logical tensor(s) {dup}")
    expected_total = idx_meta.get("total_size") if isinstance(idx_meta, dict) else None
    if isinstance(expected_total, int) and expected_total != total_tensor_bytes:
        raise ValueError(
            f"{ckpt_dir}: index total_size {expected_total} != {total_tensor_bytes}"
        )

    if expected_tensors is not None:
        exp_set = set(expected_tensors)
        if exp_set != quant_logical:
            raise ValueError(
                f"{ckpt_dir}: expected tensor mismatch; missing={sorted(exp_set - quant_logical)}, "
                f"unexpected={sorted(quant_logical - exp_set)}"
            )

    manifest_res = None
    if verify_manifest and (ckpt_dir / MANIFEST_FILENAME).is_file():
        manifest_res = verify_sha256_manifest(ckpt_dir)

    avg_bpw = bit_sum / max(weight_sum, 1)
    log(
        f"validate_v5 full_structural: v{ver}, {logical_count} linear(s) "
        f"({stack_count} stacks) + {row_table_count} row_table(s), {len(shards)} shard(s), "
        f"avg_bpw={avg_bpw:.4f}"
    )
    return {
        "mode": "full_structural",
        "status": "ok",
        "ok": True,
        "format_version": ver,
        "tensors": logical_count,
        "row_tables": row_table_count,
        "stacks": stack_count,
        "avg_bpw": round(avg_bpw, 6),
        "has_codebook_tables": has_cb_tables,
        "has_col_scale": has_col_scale,
        "non_quantized_tensors": len(dense_names),
        "shards": len(shards),
        "report_checked": has_report,
        "sha256_manifest": manifest_res,
        "native_runtime": "not_run",
    }


def verify_v5_sampled(src: Path, dst: Path, *, max_tensors: int = 8, log=print) -> dict:
    """Sampled numerical verification of an HI2 v5.0 checkpoint against ``src``."""
    src, dst = Path(src), Path(dst)
    ck = HI2V5Checkpoint(dst)
    logical = ck.logical()
    if not logical and not ck.row_tables:
        raise ValueError(f"{dst}: zero HI2 v5 tensors found")
    wsrc = source_map(src)

    worst, checked = 0.0, 0
    # Sample across both linear projections and row tables if present.
    lin_sample = (
        logical[: max(1, max_tensors - min(2, len(ck.row_tables)))] if logical else []
    )
    for base in lin_sample:
        wname = f"{base}.weight"
        t = ck.get(base)
        if wname in wsrc:
            with open_source(src, wsrc[wname]) as f:
                w = f.get_tensor(wname).double()
        else:
            w = read_fused_expert_slice(src, wsrc, wname)
            if w is None:
                raise ValueError(f"{src}: missing source tensor for {wname}")
            w = w.double()
        decoded = dequantize_v5(t).double()
        loss = float(((decoded - w) ** 2).sum().item())
        energy = float((w**2).sum().item())
        rel = loss / energy if energy else 0.0
        worst = max(worst, rel)
        checked += 1
        log(
            f"verify v5 {wname}: weight energy loss {rel:.4f} bpw {tensor_bpw_v5(t):.3f}"
        )

    for base in ck.row_tables[: max(0, max_tensors - checked)]:
        wname = f"{base}.weight"
        rt = ck.get_row_table(base)
        with open_source(src, wsrc[wname]) as f:
            w = f.get_tensor(wname).float()
        decoded = dequantize_row_table_v5(rt)
        loss = float(((decoded - w) ** 2).sum().item())
        energy = float((w**2).sum().item())
        rel = loss / energy if energy else 0.0
        worst = max(worst, rel)
        checked += 1
        log(f"verify v5 row_table {wname} ({rt.mode}): rel energy loss {rel:.5f}")

    manifest_res = (
        verify_sha256_manifest(dst) if (dst / MANIFEST_FILENAME).is_file() else None
    )
    return {
        "mode": "sampled_numerical",
        "status": "ok",
        "checked": checked,
        "expected": len(logical) + len(ck.row_tables),
        "worst_unweighted_energy_loss": worst,
        "sha256_manifest": manifest_res,
        "native_runtime": "not_run",
    }


def load_dequantized_v5(dst: Path) -> dict[str, torch.Tensor]:
    """Dense fp32 state dict of an HI2 v5.0 checkpoint (linear + row tables + dense)."""
    ck = HI2V5Checkpoint(dst)
    mark = f".{TENSOR_PREFIX_V5}"
    out: dict[str, torch.Tensor] = {}
    for shard in sorted(set(ck.wmap.values())):
        with safe_open(Path(dst) / shard, "pt") as f:
            for name in f.keys():  # noqa: SIM118
                if mark not in name:
                    out[name] = f.get_tensor(name)
    for base in ck.single:
        out[f"{base}.weight"] = dequantize_v5(ck.get(base)).float()
    for s in ck.stacked:
        parts = ck.parts(s)
        pre = s.rpartition(".")[0]
        for e, ts in enumerate(ck.members(s)):
            for pname, t in zip(parts, ts):
                out[f"{pre}.{e}.{pname}.weight"] = dequantize_v5(t).float()
    for base in ck.row_tables:
        out[f"{base}.weight"] = dequantize_row_table_v5(ck.get_row_table(base)).float()
    ck.close()
    return out


# ---------------------------------------------------------------------------
# In-memory HI2 v5.0 Quantize + Export (with optional A8-STE QAD)
# ---------------------------------------------------------------------------


def _run_v5_ste_qad_in_memory(
    model,
    calib_ids: torch.Tensor,
    elig: list[tuple[str, torch.nn.Linear, str, bool]],
    quant_by_ckpt: dict[str, HI2V5Tensor],
    *,
    qad_steps: int,
    qad_batch: int,
    qad_lr_w: float,
    qad_lr_p: float,
    qad_lr_cb: float = 1e-3,
    qad_surrogate: str = "ste",
    qad_rfs_amp: float = 0.184,
    dev: torch.device | None = None,
    log=print,
) -> None:
    """Block-wise ``A8-STE`` + ``STE latents`` + ``cb_i8`` / RFS QAD over quantized linears in-memory."""
    if qad_steps <= 0 or not quant_by_ckpt:
        return
    if dev is None:
        dev = torch.device("cpu")
    import math

    import torch.nn.functional as F

    from .qad_v5 import FakeQuantLinearV5, _nmse

    model.to(dev)
    inputs_by_name: dict[str, list[torch.Tensor]] = {
        wname: [] for _, _, wname, _ in elig
    }
    handles = []
    for _mname, mod, wname, _ in elig:
        if wname not in quant_by_ckpt:
            continue

        def _cap(_mod, inp, wn=wname):
            inputs_by_name[wn].append(inp[0].detach().cpu())

        handles.append(mod.register_forward_pre_hook(_cap))

    max_seqs = min(int(calib_ids.shape[0]), max(4, qad_batch * 2))
    with torch.no_grad():
        for bi in range(max_seqs):
            model(calib_ids[bi : bi + 1].to(dev), use_cache=False)
    for h in handles:
        h.remove()
    model.cpu()

    improved = 0
    for _mname, mod, wname, _ in elig:
        qt0 = quant_by_ckpt.get(wname)
        xs = inputs_by_name.get(wname)
        if qt0 is None or not xs:
            continue
        x_cat = torch.cat([x.reshape(-1, qt0.shape[1]) for x in xs], dim=0).float()
        if x_cat.shape[0] > 512:
            x_cat = x_cat[:512]
        x_dev = x_cat.to(dev)
        w_ref = mod.weight.detach().to(dev, dtype=torch.float32)
        b_ref = (
            mod.bias.detach().to(dev, dtype=torch.float32)
            if mod.bias is not None
            else None
        )
        with torch.no_grad():
            y_ref = F.linear(x_dev, w_ref, b_ref)

        is_plain8 = all(int(b) == 8 for b in qt0.block_nbits.tolist())
        fq = FakeQuantLinearV5(
            qt0,
            name=wname,
            bias=mod.bias,
            ste_latents=(not is_plain8),
            train_codebook=(not is_plain8),
            train_col_scale=(not is_moe_w13_name(wname)),
            surrogate=qad_surrogate,
            rfs_amp=qad_rfs_amp,
        ).to(dev)
        with torch.no_grad():
            init_loss = float(_nmse(fq(x_dev), y_ref).item())

        scale_params = [fq.scale_mult] + (
            [fq.cs_mult] if fq.cs_mult is not None else []
        )
        pgs: list[dict[str, Any]] = [{"params": scale_params, "lr": qad_lr_p}]
        if fq.w_lat is not None:
            pgs.append({"params": [fq.w_lat], "lr": qad_lr_w})
        if len(fq.cb_params) > 0:
            pgs.append({"params": list(fq.cb_params.values()), "lr": qad_lr_cb})
        opt = torch.optim.AdamW(pgs, weight_decay=0.0, eps=1e-12)
        steps = min(qad_steps, 40)
        tot_s = max(steps, 1)
        warm = max(1, int(0.1 * tot_s))
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt,
            lambda s, w_s=warm, t_s=tot_s: (
                (s + 1) / w_s
                if s < w_s
                else 0.5 * (1.0 + math.cos(math.pi * (s - w_s) / max(1, t_s - w_s)))
            ),
        )
        fq.train()
        for _ in range(steps):
            opt.zero_grad(set_to_none=True)
            loss = _nmse(fq(x_dev), y_ref)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(fq.parameters(), 1.0)
            opt.step()
            fq.project()
            sched.step()
        fq.eval()
        with torch.no_grad():
            fin_loss = float(_nmse(fq(x_dev), y_ref).item())
        if fin_loss < init_loss:
            quant_by_ckpt[wname] = fq.export_v5()
            improved += 1

    log(
        f"qad v5 (in-memory A8-STE, {qad_surrogate}): improved {improved}/{len(quant_by_ckpt)} linears"
    )


def quantize_and_export_v5(
    src: Path,
    dst: Path,
    *,
    target_bpw: float = 3.5,
    calib_path: Path | None = None,
    calib_ids: torch.Tensor | None = None,
    calib_seqs: int = DEFAULT_CALIB_SEQS,
    seq_len: int = DEFAULT_SEQ_LEN,
    allow_short_calib: bool = False,
    codebook: str = "gauss_lm_i8",
    bits: tuple[int, ...] | None = None,
    rot_in: int = 128,
    rot_out: int = 1,
    plain8_include: str | None = None,
    row_table_quant: str = "none",
    row_table_include: str | None = None,
    row_table_bits: int = 4,
    smooth: float = 0.0,
    damp: float = 0.01,
    act_order: bool = True,
    refine_passes: int = 2,
    post_gptq_col_scale: bool = True,
    use_sensitivity: bool = True,
    expert_min_tokens: int = 128,
    qad: bool = True,
    qad_steps: int = 100,
    qad_batch: int = 4,
    qad_lr_w: float = 1e-2,
    qad_lr_p: float = 5e-4,
    qad_lr_cb: float = 1e-3,
    qad_surrogate: str = "ste",
    qad_rfs_amp: float = 0.184,
    device: str = "cpu",
    workdir: Path | None = None,
    verify: bool = True,
    include: str | None = None,
    exclude: str | None = None,
    model_dtype: str = "auto",
    log=print,
) -> dict[str, Any]:
    """Quantize ``src`` in-memory into an HI2 v5.0 checkpoint at ``dst``."""
    t0 = time.time()
    src, dst = Path(src), Path(dst)
    dst.mkdir(parents=True, exist_ok=True)
    if codebook not in CODEBOOKS_V5:
        raise ValueError(f"v5 codebook must be in {CODEBOOKS_V5}, got {codebook!r}")
    if bits is None:
        bits = default_bits_v5(target_bpw)
    if rot_in not in SUPPORTED_ROT_IN_V5:
        raise ValueError(f"rot_in must be in {SUPPORTED_ROT_IN_V5}, got {rot_in}")
    if rot_out not in SUPPORTED_ROT_OUT_V5:
        raise ValueError(f"rot_out must be in {SUPPORTED_ROT_OUT_V5}, got {rot_out}")
    if row_table_quant not in ROW_TABLE_MODES_V5:
        raise ValueError(
            f"row_table_quant must be in {ROW_TABLE_MODES_V5}, got {row_table_quant!r}"
        )

    ex = Executor(device)
    dev = ex.primary
    activate(dev)

    incl = re.compile(include) if include else None
    excl = re.compile(exclude if exclude is not None else DEFAULT_EXCLUDE)
    p8_re = re.compile(plain8_include) if plain8_include else None
    rt_pat = (
        row_table_include
        if row_table_include is not None
        else DEFAULT_ROW_TABLE_INCLUDE
    )
    rt_re = re.compile(rt_pat) if row_table_quant != "none" else None

    src_cfg = json.loads((src / "config.json").read_text())
    num_experts = extract_num_experts(src_cfg)
    is_moe = is_moe_model(src_cfg)
    if calib_ids is None and calib_path is not None:
        validate_calib_budget(
            calib_seqs * seq_len, is_moe=is_moe, allow_short_calib=allow_short_calib
        )
        tok = load_tokenizer(src)
        calib_ids = _load_token_windows(Path(calib_path), tok, calib_seqs, seq_len)

    calibrated = calib_ids is not None
    calib_tokens = int(calib_ids.numel()) if calib_ids is not None else 0
    if calibrated:
        validate_calib_budget(
            calib_tokens, is_moe=is_moe, allow_short_calib=allow_short_calib
        )
        if (
            num_experts is not None
            and num_experts >= 256
            and calib_tokens < RECOMMENDED_CALIB_TOKENS_LARGE_MOE
        ):
            log(
                f"warning: {num_experts}-expert MoE calibrated with {calib_tokens:,} tokens; "
                f"spec recommends >= {RECOMMENDED_CALIB_TOKENS_LARGE_MOE:,} tokens for production HI2 v5.0"
            )
        if not qad:
            log(
                "warning: PTQ-only mode (qad=False) skips HI2 v5.0 QAD distillation "
                "(NOT recommended / non-conformant for production checkpoints)"
            )

    model = load_hf_model(src, model_dtype=model_dtype)
    model.eval()
    unfuse_experts(model)

    wmap = weight_map(src)
    resolve = make_resolver(wmap)
    elig: list[tuple[str, torch.nn.Linear, str, bool]] = []
    for mod_name, mod in model.named_modules():
        if not isinstance(mod, torch.nn.Linear):
            continue
        wname = resolve(f"{mod_name}.weight")
        if wname is None:
            continue
        if is_eligible_v5(
            wname,
            mod.weight.shape,
            mod.weight.dtype,
            incl,
            excl,
            rot_in=rot_in,
            plain8_include=p8_re,
            row_table_include=rt_re,
        ):
            pinned_p8 = bool(p8_re is not None and p8_re.search(wname) is not None)
            elig.append((mod_name, mod, wname, pinned_p8))

    if not elig:
        raise ValueError(f"{src}: no eligible linear weights for HI2 v5.0")

    sigmas: dict[str, torch.Tensor] = {}
    n_toks_map: dict[str, int] = {}
    if calibrated:
        model.to(dev)
        h_stats, _ = _collect_hessians(
            model, [(m, mod) for m, mod, _, _ in elig], calib_ids.to(dev)
        )
        model.cpu()
        for mname, _mod, wname, _ in elig:
            hs = h_stats[mname]
            sigmas[wname] = (hs.S.double() / max(hs.n, 1)).float()
            n_toks_map[wname] = int(hs.n)
    else:
        for _mname, _mod, wname, _ in elig:
            n_toks_map[wname] = 0

    tables: list[TensorTableV5] = []
    col_scales: dict[str, torch.Tensor | None] = {}
    rot_map: dict[str, tuple[int, int]] = {}
    layer_overrides: dict[str, dict[str, int]] = {}
    for _mname, mod, wname, pinned_p8 in elig:
        ri, ro = resolve_role_rot_v5(wname, rot_in=rot_in, rot_out=rot_out)
        rot_map[wname] = (ri, ro)
        if ri != rot_in or ro != 1:
            layer_overrides[wname.removesuffix(".weight")] = {
                "rot_in": ri,
                "rot_out": ro,
            }
        w_f = mod.weight.detach().to(dev, torch.float32)
        r, k = w_f.shape
        sig = sigmas.get(wname)
        if sig is not None:
            sig_d = sig.to(dev, torch.float32)
            cs16 = (
                None
                if (smooth <= 0 or is_moe_w13_name(wname))
                else _smoothing_from_diag(sig_d.diagonal(), smooth)
            )
            hs_orig = transform_sigma_v5(sig_d, cs16, rot_in=ri)
            d = hs_orig.diagonal().clamp_min(0.0)
        else:
            cs16 = None
            d = torch.ones(k, dtype=torch.float32, device=dev)
        col_scales[wname] = cs16
        wf = w_f * cs16.to(dev, torch.float32) if cs16 is not None else w_f
        w_rot = rot_1d(wf, tile=ri)
        if ro > 1:
            w_rot = rot_rows_1d(w_rot, tile=ro)
        cands = [8] if pinned_p8 else list(bits)
        sse = torch.stack(
            [encode_rows_v5(w_rot, d, nb, codebook).sse for nb in cands]
        ).cpu()
        energy = float((d * (w_rot * w_rot)).sum().item())
        tables.append(
            TensorTableV5(
                name=wname,
                shape=(r, k),
                sse=sse,
                candidates=cands,
                energy=energy,
                n_tokens=n_toks_map.get(wname, 0),
                rot_in=ri,
                rot_out=ro,
                pinned_nbits=8 if pinned_p8 else None,
                col_scale=cs16,
            )
        )

    alloc = allocate_blocks_v5(tables, target_bpw=target_bpw)

    quant_by_ckpt: dict[str, HI2V5Tensor] = {}
    nb_counts: dict[int, int] = dict.fromkeys(SUPPORTED_NBITS_V5, 0)
    tot_weights = 0
    tot_rows = 0
    for _mname, mod, wname, _pinned in elig:
        ri, ro = rot_map[wname]
        bn = alloc.picks[wname]
        w_f = mod.weight.detach().to(dev, torch.float32)
        sig = sigmas.get(wname)
        from .encode_v5 import quantize_linear_v5

        eff_damp = damping_for_name_v5(wname) if damp == 0.01 else float(damp)
        qt = quantize_linear_v5(
            w_f,
            bn,
            name=wname,
            codebook=codebook,
            rot_in=ri,
            rot_out=ro,
            col_scale=col_scales[wname],
            sigma=sig,
            damp=eff_damp,
            act_order=act_order,
            refine_passes=refine_passes,
            post_gptq_col_scale=bool(post_gptq_col_scale and calibrated),
            n_tokens=n_toks_map.get(wname) if calibrated else None,
            min_expert_tokens=expert_min_tokens,
        )
        quant_by_ckpt[wname] = qt
        r, k = qt.shape
        tot_weights += r * k
        tot_rows += r
        for g in range(bn.numel()):
            br = min(ROW_GROUP_V5, r - g * ROW_GROUP_V5)
            nb = int(bn[g])
            nb_counts[nb] += br

    if qad and calibrated:
        _run_v5_ste_qad_in_memory(
            model,
            calib_ids,  # type: ignore[arg-type]
            elig,
            quant_by_ckpt,
            qad_steps=qad_steps,
            qad_batch=qad_batch,
            qad_lr_w=qad_lr_w,
            qad_lr_p=qad_lr_p,
            qad_lr_cb=qad_lr_cb,
            qad_surrogate=qad_surrogate,
            qad_rfs_amp=qad_rfs_amp,
            dev=dev,
            log=log,
        )
    del model

    out_tensors: dict[str, torch.Tensor] = {}
    row_table_metrics: list[dict] = []
    non_quant_count = 0
    src_shards = sorted(set(wmap.values()))
    src_bytes = sum((src / sh).stat().st_size for sh in src_shards)
    for sh in src_shards:
        with open_source(src, sh) as f:
            for k_name in f.keys():  # noqa: SIM118
                if k_name in quant_by_ckpt:
                    out_tensors.update(
                        to_tensors_v5(
                            quant_by_ckpt[k_name], k_name.removesuffix(".weight")
                        )
                    )
                else:
                    ten = f.get_tensor(k_name)
                    if (
                        row_table_quant != "none"
                        and rt_re is not None
                        and rt_re.search(k_name) is not None
                        and ten.ndim == 2
                        and ten.is_floating_point()
                    ):
                        if row_table_quant == "int8row":
                            rt = quantize_row_table_int8_v5(ten)
                        else:
                            rt = quantize_row_table_packed_v5(ten, nbits=row_table_bits)
                        base = k_name.removesuffix(".weight")
                        rt_tensors = to_row_table_tensors_v5(rt, base)
                        out_tensors.update(rt_tensors)
                        row_table_metrics.append(
                            {
                                "key": k_name,
                                "mode": row_table_quant,
                                "shape": list(ten.shape),
                                "bytes": sum(
                                    t.numel() * t.element_size()
                                    for t in rt_tensors.values()
                                ),
                            }
                        )
                    else:
                        out_tensors[k_name] = ten
                        non_quant_count += 1

    st_tmp = dst / "model.safetensors.tmp"
    st_dst = dst / "model.safetensors"
    save_file(
        out_tensors,
        str(st_tmp),
        metadata={"format": "pt", "hi2_version": FORMAT_VERSION_V50},
    )
    st_tmp.replace(st_dst)
    del out_tensors

    _copy_auxiliary_files(src, dst)
    cfg = json.loads((src / "config.json").read_text())
    qcfg: dict[str, Any] = {
        "quant_method": QUANT_METHOD_V5,
        "format_version": FORMAT_VERSION_V50,
        "codebook": codebook,
        "transform": "fwht_1d",
        "activation_quant": "pertok_sym_int8",
        "rot_in": rot_in,
        "rot_out": 1,
        "col_seed": SEED_COL,
        "row_seed": SEED_ROW,
        "tile": rot_in,
        "row_group": ROW_GROUP_V5,
        "bit_widths": list(bits),
        "smooth": smooth,
        "act_order": act_order,
        "refine_passes": refine_passes,
        "post_gptq_col_scale": bool(post_gptq_col_scale and calibrated),
        "target_bpw": target_bpw,
        "rounding": "gptq" if calibrated else "nearest",
        "qad": bool(qad and calibrated),
    }
    if layer_overrides:
        qcfg["layer_overrides"] = layer_overrides
    if row_table_metrics:
        qcfg["row_table_quant"] = row_table_quant
    cfg["quantization_config"] = qcfg
    cfg_tmp = dst / "config.json.tmp"
    cfg_tmp.write_text(json.dumps(cfg, indent=2) + "\n")
    cfg_tmp.replace(dst / "config.json")

    tot_qbytes = sum(tensor_nbytes_v5(qt) for qt in quant_by_ckpt.values())
    modeled_sum = sum(
        tensor_bpw_v5(qt) * (qt.shape[0] * qt.shape[1]) for qt in quant_by_ckpt.values()
    )
    manifest_path = write_sha256_manifest(dst)

    qad_eff = bool(qad and calibrated and qad_steps > 0)
    compliance = assess_v5_standard_compliance(
        calibrated=calibrated,
        calib_tokens=calib_tokens,
        is_moe=is_moe,
        num_experts=num_experts,
        allow_short_calib=allow_short_calib,
        qad_enabled=qad_eff,
        qad_ste_latents=qad_eff,
    )
    report: dict[str, Any] = {
        "source": str(src),
        "destination": str(dst),
        "format_version": FORMAT_VERSION_V50,
        "quantization_config": qcfg,
        "standard_compliance": compliance,
        "quantized_layers": len(quant_by_ckpt),
        "row_tables": row_table_metrics,
        "non_quantized_tensors": non_quant_count,
        "total_linear_weights": tot_weights,
        "calib_tokens": calib_tokens,
        "allow_short_calib": bool(allow_short_calib),
        "modeled_bpw": modeled_sum / max(tot_weights, 1),
        "actual_quant_bytes": tot_qbytes,
        "actual_quant_bpw": (tot_qbytes * 8.0) / max(tot_weights, 1),
        "frac_by_bits": {
            str(b): c / max(tot_rows, 1) for b, c in nb_counts.items() if c > 0
        },
        "src_safetensors_bytes": src_bytes,
        "dst_safetensors_bytes": st_dst.stat().st_size,
        "sha256_manifest": str(manifest_path.name),
        "export_sec": round(time.time() - t0, 2),
    }
    rep_tmp = dst / "hi2v5_report.json.tmp"
    rep_tmp.write_text(json.dumps(report, indent=2) + "\n")
    rep_tmp.replace(dst / "hi2v5_report.json")

    if verify:
        report["verification"] = {
            "structural": validate_v5_checkpoint(dst, log=log),
            "numerical": verify_v5_sampled(
                src, dst, max_tensors=min(8, len(quant_by_ckpt)), log=log
            ),
        }
        rep_tmp = dst / "hi2v5_report.json.tmp"
        rep_tmp.write_text(json.dumps(report, indent=2) + "\n")
        rep_tmp.replace(dst / "hi2v5_report.json")
    return report
