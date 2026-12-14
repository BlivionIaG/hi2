# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the hi2 project
"""HI2 v6.0 exporter, structural validator, and sampled numerical verifier."""

from __future__ import annotations

import json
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
    is_moe_model,
    validate_calib_budget,
)
from .checkpoint import (
    _local_path,
    _read_json,
    make_resolver,
    open_source,
    source_map,
    weight_map,
)
from .conformance_v5 import MANIFEST_FILENAME, verify_sha256_manifest
from .conformance_v6 import write_sha256_manifest_v6
from .encode_v6 import (
    allocate_v6_codes,
    allocate_v6_codes_v62,
    damping_for_name_v5,
    encode_matrix_v6,
    resolve_role_rot_v6,
    transform_sigma_v5,
)
from .executor import Executor, activate
from .export_v5 import DEFAULT_ROW_TABLE_INCLUDE
from .format_v5 import (
    ROW_TABLE_MODES_V5,
    TENSOR_PREFIX_V5,
    from_row_table_tensors_v5,
    gather_row_table_v5,
    quantize_row_table_int8_v5,
    quantize_row_table_packed_v5,
    to_row_table_tensors_v5,
)
from .format_v6 import (
    CODEBOOKS_V6,
    CODES_V6,
    FORMAT_VERSION_V61,
    FORMAT_VERSION_V62,
    FORMAT_VERSION_V63,
    QUANT_METHOD_V6,
    STACK_MARK_V6,
    SUPPORTED_ROT_IN_V6,
    SUPPORTED_ROT_OUT_V6,
    SUPPORTED_V6_VERSIONS,
    TENSOR_PREFIX_V6,
    TILE_H_V6,
    TILE_W_V6,
    HI2V6Checkpoint,
    HI2V6Tensor,
    _validate_blk_scale_v6,
    code_spec_v6,
    dequantize_v6,
    from_tensors_v6,
    split_stack_v6,
    tensor_bpw_v6,
    tensor_nbytes_v6,
    to_tensors_v6,
    unpack_i8_stored_v6,
)
from .model_loader import load_hf_model, load_tokenizer
from .moe import is_moe_w13_name, read_fused_expert_slice, unfuse_experts
from .qad_v6 import (
    QuantizedLinearV6QAD,
    run_kl_qad_v6,
    write_qheal_manifest_v6,
)
from .streaming_common import (
    _collect_hessians,
    _copy_auxiliary_files,
    _load_token_windows,
)
from .transform import SEED_COL, SEED_ROW, rot_1d

_HARD_EXCLUDE_V6 = re.compile(
    r"(norm|\.mlp\.gate(\.weight)?$|router|indexer|conv1d"
    r"|\.in_proj_[ab](\.weight)?$|hyper_connection|\.ple\.(key_proj|value_proj|conv1d)"
    r"|shared_expert_gate|(^|\.)(visual|mtp|vit|vision_tower|dfly_layers)\."
    r"|ngram_embedding\.shard_\d+|engram_layer\.multi_head_embedding"
    r"|hc_(attn|mlp)_layer|(attn|ffn)_hc|hc_head|\.bias$)"
)


def _parse_bpw_map(spec: str | None) -> tuple[tuple[re.Pattern[str], float], ...]:
    """Parse ``pattern=bpw[,pattern=bpw...]`` into ordered regex rules."""
    if not spec:
        return ()
    rules: list[tuple[re.Pattern[str], float]] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        pat, sep, val = part.rpartition("=")
        if not sep or not pat:
            raise ValueError(f"--bpw-map entry {part!r} must be 'regex=bpw'")
        try:
            bpw = float(val)
        except ValueError as exc:
            raise ValueError(f"--bpw-map entry {part!r}: bad bpw {val!r}") from exc
        if not 0.5 <= bpw <= 16.0:
            raise ValueError(f"--bpw-map entry {part!r}: bpw out of range")
        rules.append((re.compile(pat), bpw))
    return tuple(rules)


def _resolve_bpw(
    name: str, default: float, rules: tuple[tuple[re.Pattern[str], float], ...]
) -> float:
    """First matching rule wins; put specific patterns before fallbacks."""
    for pat, val in rules:
        if pat.search(name):
            return val
    return default


def is_eligible_v6(
    name: str,
    shape,
    dtype,
    include,
    exclude,
    *,
    rot_in: int = 128,
    plain6_include=None,
    tier6_include=None,
    plain8_include=None,
    row_table_include=None,
) -> bool:
    """HI2 v6.0 linear eligibility (rows % 16 == 0, cols % rot_in == 0)."""
    if (
        len(shape) != 2
        or not name.endswith(".weight")
        or not dtype.is_floating_point
        or shape[1] <= 0
        or shape[1] % rot_in != 0
        or shape[0] < TILE_H_V6
        or shape[0] % TILE_H_V6 != 0
    ):
        return False
    if row_table_include is not None and row_table_include.search(name) is not None:
        return False
    if _HARD_EXCLUDE_V6.search(name) is not None:
        return False
    if include is not None and include.search(name) is None:
        return False
    if plain8_include is not None and plain8_include.search(name) is not None:
        return True
    if tier6_include is not None and tier6_include.search(name) is not None:
        return True
    if plain6_include is not None and plain6_include.search(name) is not None:
        return True
    return exclude.search(name) is None


def resolve_forced_v6_code(
    name: str,
    *,
    profile: str = "fast",
    plain8_re=None,
    tier6_re=None,
    plain6_re=None,
) -> str | None:
    """Resolve explicit tier pin precedence (plain8 > tier6 > plain6)."""
    if plain8_re is not None and plain8_re.search(name) is not None:
        return "plain8"
    if tier6_re is not None and tier6_re.search(name) is not None:
        return "u24_p3sum_f4" if profile == "fast" else "u24_p4sum_f4"
    if plain6_re is not None and plain6_re.search(name) is not None:
        return "plain6"
    return None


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


def _validate_v6_container(
    label: str,
    d: dict[str, torch.Tensor],
    *,
    rot_in: int,
    rot_out: int,
    outer_svh: bool,
    col_seed: int,
    row_seed: int,
    col_off: int,
    row_off: int,
    nparts: int | None,
    base: str,
) -> tuple[int, int, float, bool, set[str]]:
    slim = "tile_off" not in d
    req = {"codes", "tile_code_id", "row_scale"}
    if not slim:
        req.add("tile_off")
    opt = {STACK_MARK_V6, "cb3_a", "cb3_b", "blk_scale", "tile_off"}
    if not req.issubset(d) or set(d) - req - opt:
        raise ValueError(
            f"{label}: missing or unsupported hi2v6 fields {sorted(set(d))}"
        )

    dtypes = {
        "codes": torch.int32,
        "tile_off": torch.int32,
        "tile_code_id": torch.uint8,
        "row_scale": torch.float32,
        "part_off": torch.int32,
        "cb3_a": torch.int8,
        "cb3_b": torch.int8,
        "blk_scale": torch.float16,
    }
    for fld, tensor in d.items():
        if fld not in dtypes:
            continue
        if tensor.dtype != dtypes[fld]:
            raise ValueError(
                f"{label}.hi2v6_{fld}: expected {dtypes[fld]}, got {tensor.dtype}"
            )
        _finite(f"{label}.hi2v6_{fld}", tensor)

    rs = d["row_scale"]
    r = rs.numel()
    if rs.ndim != 1 or r == 0 or r % TILE_H_V6 or bool((rs < 0).any()):
        raise ValueError(f"{label}.hi2v6_row_scale: invalid shape or negative scale")
    if d["codes"].ndim != 1 or d["tile_code_id"].ndim != 1:
        raise ValueError(f"{label}: codes/tile_code_id must be 1-D")
    n_rt_all = r // TILE_H_V6
    if slim:
        from .format_v6 import expand_slim_layout_v6

        exp_id, exp_off, _n_kt = expand_slim_layout_v6(
            d["tile_code_id"], d["codes"].numel(), n_rt_all
        )
        d = dict(d)
        d["tile_code_id"] = exp_id
        d["tile_off"] = exp_off
    else:
        if d["tile_off"].ndim != 1:
            raise ValueError(f"{label}: tile_off must be 1-D")

    used_codes = {
        code_spec_v6(int(cid)).name for cid in set(d["tile_code_id"].tolist())
    }
    has_cb = "cb3_a" in d or "cb3_b" in d
    if "blk_scale" in d:
        n_rt_tot = r // TILE_H_V6
        n_kt_tot = d["tile_code_id"].numel() // max(n_rt_tot, 1)
        _validate_blk_scale_v6(
            d["blk_scale"],
            r,
            n_kt_tot * TILE_W_V6,
            rot_in,
            label=f"{label}.hi2v6_blk_scale",
        )

    if nparts is not None:
        po = d[STACK_MARK_V6].to(torch.int64)
        if po.ndim != 1 or po.numel() < 2 or int(po[0]) != 0 or int(po[-1]) != r:
            raise ValueError(f"{label}.hi2v6_part_off: invalid bounds")
        if bool((po[1:] <= po[:-1]).any()) or (po.numel() - 1) % nparts:
            raise ValueError(f"{label}.hi2v6_part_off: invalid expert slices")
        members = split_stack_v6(
            d,
            nparts,
            rot_in=rot_in,
            rot_out=rot_out,
            outer_svh=outer_svh,
            col_seed=col_seed,
            row_seed=row_seed,
            col_off=col_off,
            row_off=row_off,
        )
        e_count = len(members)
        n_logical = 0
        w_sum = 0
        b_sum = 0.0
        for ei, parts_list in enumerate(members):
            for qt in parts_list:
                n_logical += 1
                nw = qt.shape[0] * qt.shape[1]
                w_sum += nw
                if slim:
                    qt.slim = True
                b_sum += tensor_bpw_v6(qt) * nw
                if ei == 0 or (e_count <= 2 and qt.shape[0] <= 128):
                    q_i8 = unpack_i8_stored_v6(qt, strict=True)
                    if bool((q_i8 < -127).any()):
                        raise ValueError(f"{label}[e={ei}]: invalid -128 code")
                    _finite(f"{label}[e={ei}]", dequantize_v6(qt))
        return n_logical, w_sum, b_sum, has_cb, used_codes

    raw = {f"{base}.{TENSOR_PREFIX_V6}{fld}": val for fld, val in d.items()}
    qt = from_tensors_v6(
        raw,
        base,
        rot_in=rot_in,
        rot_out=rot_out,
        outer_svh=outer_svh,
        col_seed=col_seed,
        row_seed=row_seed,
        col_off=col_off,
        row_off=row_off,
    )
    q_i8 = unpack_i8_stored_v6(qt, strict=True)
    if bool((q_i8 < -127).any()):
        raise ValueError(f"{label}: invalid -128 stored weight")
    _finite(label, dequantize_v6(qt))
    return (
        1,
        qt.shape[0] * qt.shape[1],
        tensor_bpw_v6(qt) * (qt.shape[0] * qt.shape[1]),
        has_cb,
        used_codes,
    )


def validate_v6_checkpoint(
    ckpt_dir: Path,
    *,
    expected_tensors: list[str] | tuple[str, ...] | None = None,
    require_report: bool = True,
    verify_manifest: bool = True,
    log=print,
) -> dict:
    """Full CPU structural validation of an HI2 v6.0 checkpoint."""
    from .format_v5 import GROUPS_V5 as GROUPS

    ckpt_dir = Path(ckpt_dir)
    cfg_path = _local_path(ckpt_dir, "config.json")
    if not cfg_path.is_file():
        raise ValueError(f"{ckpt_dir}: missing config.json")
    cfg = _read_json(cfg_path)
    qcfg = cfg.get("quantization_config")
    if not isinstance(qcfg, dict) or qcfg.get("quant_method") != QUANT_METHOD_V6:
        raise ValueError(f"{cfg_path}: expected quant_method={QUANT_METHOD_V6!r}")
    ver = str(qcfg.get("format_version") or "")
    if ver not in SUPPORTED_V6_VERSIONS:
        raise ValueError(f"{cfg_path}: unsupported HI2 v6 version {ver!r}")

    def_rot_in = int(qcfg.get("rot_in", 128))
    def_rot_out = int(qcfg.get("rot_out", 1))
    if def_rot_in not in SUPPORTED_ROT_IN_V6 or def_rot_out not in SUPPORTED_ROT_OUT_V6:
        raise ValueError(
            f"{cfg_path}: invalid rot_in/rot_out ({def_rot_in}/{def_rot_out})"
        )
    outer_svh = bool(qcfg.get("outer_svh", True))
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

    rep_path = _local_path(ckpt_dir, "hi2v6_report.json")
    has_report = rep_path.exists()
    if require_report and not has_report:
        raise ValueError(f"{ckpt_dir}: missing hi2v6_report.json")

    idx_path = _local_path(ckpt_dir, "model.safetensors.index.json")
    idx_meta: dict = {}
    if idx_path.exists():
        idx_meta = _read_json(idx_path).get("metadata", {})

    try:
        wmap = weight_map(ckpt_dir)
    except (OSError, SafetensorError) as exc:
        raise ValueError(f"{ckpt_dir}: unreadable index or shards: {exc}") from exc
    shards = set(wmap.values())
    # Only the indexed root shards count; multimodal checkpoints carry auxiliary
    # component safetensors (e.g. audio_tokenizer/) that the index does not list.
    present = {p.name for p in ckpt_dir.glob("*.safetensors")}
    if present != shards:
        raise ValueError(
            f"{ckpt_dir}: shard/index mismatch; missing={sorted(shards - present)}, unindexed={sorted(present - shards)}"
        )

    mark6 = f".{TENSOR_PREFIX_V6}"
    mark5 = f".{TENSOR_PREFIX_V5}"
    linear_containers: dict[str, tuple[str, set[str]]] = {}
    row_table_containers: dict[str, tuple[str, set[str], str]] = {}
    dense_names: set[str] = set()
    for name, shard in wmap.items():
        if mark6 in name:
            base, fld = name.rsplit(mark6, 1)
            old_ln = linear_containers.setdefault(base, (shard, set()))
            if old_ln[0] != shard:
                raise ValueError(f"{ckpt_dir}:{base}: hi2v6 fields split across shards")
            old_ln[1].add(fld)
        elif mark5 in name:
            base, fld = name.rsplit(mark5, 1)
            old_rt = row_table_containers.get(base)
            if old_rt is not None and old_rt[0] != shard:
                raise ValueError(f"{ckpt_dir}:{base}: row table split across shards")
            flds = old_rt[1] if old_rt is not None else set()
            flds.add(fld)
            kind = _row_table_kind(flds) or (old_rt[2] if old_rt else "pending")
            row_table_containers[base] = (shard, flds, kind)
        else:
            dense_names.add(name)

    if not linear_containers and not row_table_containers:
        raise ValueError(f"{ckpt_dir}: zero hi2v6 quantized tensors")

    logical_count = 0
    stack_count = 0
    row_table_count = 0
    weight_sum = 0
    bit_sum = 0.0
    total_tensor_bytes = 0
    has_cb_tables = False
    used_codes_all: set[str] = set()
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
                if STACK_MARK_V6 in flds:
                    grp = base.rpartition(".")[2]
                    if layout != "stacked" or grp not in groups:
                        raise ValueError(f"{sh_path}:{base}: invalid v6 stack")
                    parts = groups[grp]
                    nparts = len(parts)
                    stack_count += 1
                    e_cnt = (
                        f.get_slice(f"{base}{mark6}{STACK_MARK_V6}").get_shape()[0] - 1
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
                d = {fld: f.get_tensor(f"{base}{mark6}{fld}") for fld in flds}
                n_log, nw, nb_w, cb_flag, cnames = _validate_v6_container(
                    f"{sh_path}:{base}",
                    d,
                    rot_in=ri,
                    rot_out=ro,
                    outer_svh=outer_svh,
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
                used_codes_all |= cnames

            for base, (loc, flds, _kind) in sorted(row_table_containers.items()):
                if loc != shard:
                    continue
                raw_rt = {
                    f"{base}{mark5}{fld}": f.get_tensor(f"{base}{mark5}{fld}")
                    for fld in flds
                }
                rt = from_row_table_tensors_v5(raw_rt, base)
                sample_idx = torch.tensor([0, rt.shape[0] - 1], dtype=torch.int64)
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

    req_list = qcfg.get("requires")
    if isinstance(req_list, list):
        missing_caps = sorted(used_codes_all - set(req_list))
        if missing_caps:
            raise ValueError(
                f"{cfg_path}: config requires misses active wire code(s) {missing_caps}"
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
        f"validate_v6 full_structural: v{ver}, {logical_count} linear(s) "
        f"({stack_count} stacks) + {row_table_count} row_table(s), {len(shards)} shard(s), "
        f"codes={sorted(used_codes_all)}, avg_bpw={avg_bpw:.4f}"
    )
    return {
        "mode": "full_structural",
        "status": "ok",
        "ok": True,
        "format_version": ver,
        "tensors": logical_count,
        "row_tables": row_table_count,
        "stacks": stack_count,
        "codes_used": sorted(used_codes_all),
        "avg_bpw": round(avg_bpw, 6),
        "has_cb3_overrides": has_cb_tables,
        "non_quantized_tensors": len(dense_names),
        "shards": len(shards),
        "report_checked": has_report,
        "sha256_manifest": manifest_res,
        "native_runtime": "not_run",
    }


def verify_v6_sampled(src: Path, dst: Path, *, max_tensors: int = 8, log=print) -> dict:
    """Sampled numerical verification of an HI2 v6.0 checkpoint against ``src``."""
    src, dst = Path(src), Path(dst)
    ck = HI2V6Checkpoint(dst)
    logical = ck.logical()
    if not logical and not ck.row_tables:
        raise ValueError(f"{dst}: zero HI2 v6 tensors found")
    wsrc = source_map(src)

    worst, checked = 0.0, 0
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
        decoded = dequantize_v6(t).double()
        loss = float(((decoded - w) ** 2).sum().item())
        energy = float((w**2).sum().item())
        rel = loss / energy if energy else 0.0
        worst = max(worst, rel)
        checked += 1
        log(
            f"verify v6 {wname}: weight energy loss {rel:.4f} bpw {tensor_bpw_v6(t):.3f}"
        )

    for base in ck.row_tables[: max(0, max_tensors - checked)]:
        wname = f"{base}.weight"
        rt = ck.get_row_table(base)
        with open_source(src, wsrc[wname]) as f:
            w = f.get_tensor(wname).float()
        from .format_v5 import dequantize_row_table_v5

        decoded = dequantize_row_table_v5(rt)
        loss = float(((decoded - w) ** 2).sum().item())
        energy = float((w**2).sum().item())
        rel = loss / energy if energy else 0.0
        worst = max(worst, rel)
        checked += 1
        log(f"verify v6 row_table {wname} ({rt.mode}): rel energy loss {rel:.5f}")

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


def load_dequantized_v6(dst: Path) -> dict[str, torch.Tensor]:
    """Dense fp32 state dict of an HI2 v6.0 checkpoint (linear + row tables + dense)."""
    from .format_v5 import dequantize_row_table_v5

    ck = HI2V6Checkpoint(dst)
    mark6 = f".{TENSOR_PREFIX_V6}"
    mark5 = f".{TENSOR_PREFIX_V5}"
    out: dict[str, torch.Tensor] = {}
    for shard in sorted(set(ck.wmap.values())):
        with safe_open(Path(dst) / shard, "pt") as f:
            for name in f.keys():  # noqa: SIM118
                if mark6 not in name and mark5 not in name:
                    out[name] = f.get_tensor(name)
    for base in ck.single:
        out[f"{base}.weight"] = dequantize_v6(ck.get(base)).float()
    for s in ck.stacked:
        parts = ck.parts(s)
        pre = s.rpartition(".")[0]
        for e, ts in enumerate(ck.members(s)):
            for pname, t in zip(parts, ts):
                out[f"{pre}.{e}.{pname}.weight"] = dequantize_v6(t).float()
    for base in ck.row_tables:
        out[f"{base}.weight"] = dequantize_row_table_v5(ck.get_row_table(base)).float()
    ck.close()
    return out


def _collect_a8_rot_stats_in_memory(
    model: torch.nn.Module,
    elig: list[tuple[str, torch.nn.Linear, str, str | None]],
    calib_ids: torch.Tensor,
    rot_map: dict[str, tuple[int, int]],
    dev: torch.device,
) -> tuple[dict[str, torch.Tensor], dict[str, int]]:
    """Collect A8-pertok rotated Hessian ``H_rot`` in FP64 (and CPU Hessians) on ``elig``."""
    h_stats, _ = _collect_hessians(
        model, [(m, mod) for m, mod, _, _ in elig], calib_ids.to(dev)
    )
    h_rot_map: dict[str, torch.Tensor] = {}
    n_toks: dict[str, int] = {}
    for mname, _mod, wname, _ in elig:
        hs = h_stats[mname]
        ri, _ro = rot_map[wname]
        sig = hs.S.double() / max(hs.n, 1)
        h_rot_map[wname] = transform_sigma_v5(sig, None, rot_in=ri)
        n_toks[wname] = int(hs.n)
    return h_rot_map, n_toks


def _set_submodule_attr(
    root: torch.nn.Module, mod_name: str, new_mod: torch.nn.Module
) -> None:
    if "." in mod_name:
        parent_name, attr = mod_name.rsplit(".", 1)
        parent = root.get_submodule(parent_name)
    else:
        parent = root
        attr = mod_name
    setattr(parent, attr, new_mod)


def _parse_qad_layers(spec: str) -> set[int]:
    """Parse ``"1"`` / ``"1-5,8"`` into 0-based layer indices."""
    out: set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            out.update(range(int(a), int(b) + 1))
        else:
            out.add(int(part))
    return out


def quantize_and_export_v6(
    src: Path,
    dst: Path,
    *,
    format_version: str = FORMAT_VERSION_V61,
    blk_k: int | None = None,
    target_bpw: float = 3.0,
    bpw_map: str | None = None,
    profile: str = "fast",
    calib_path: Path | None = None,
    calib_ids: torch.Tensor | None = None,
    calib_seqs: int = DEFAULT_CALIB_SEQS,
    seq_len: int = DEFAULT_SEQ_LEN,
    allow_short_calib: bool = False,
    rot_in: int = 128,
    rot_out: int = 1,
    outer_svh: bool = True,
    plain6_include: str | None = None,
    tier6_include: str | None = None,
    plain8_include: str | None = None,
    row_table_quant: str = "none",
    row_table_include: str | None = None,
    row_table_bits: int = 4,
    damp: float = 0.01,
    use_sensitivity: bool = True,
    qad: bool = True,
    qad_steps: int = 128,
    qad_batch: int = 2,
    qad_layers: str | None = None,
    v62_candidates: str | None = None,
    encode_devices: str | None = None,
    qad_lr_p: float | None = None,
    qad_lr_cb: float = 1e-2,
    qad_seq_len: int | None = None,
    qad_train_norms: bool = False,
    qad_manifest: bool = False,
    device: str = "cpu",
    workdir: Path | None = None,
    verify: bool = True,
    include: str | None = None,
    exclude: str | None = None,
    model_dtype: str = "auto",
    trust_remote_code: bool = False,
    log=print,
) -> dict[str, Any]:
    """Quantize ``src`` in-memory into an HI2 v6.0 checkpoint at ``dst``."""
    del workdir
    t0 = time.time()
    src, dst = Path(src), Path(dst)
    dst.mkdir(parents=True, exist_ok=True)
    if str(format_version) not in SUPPORTED_V6_VERSIONS:
        raise ValueError(
            f"format_version must be in {SUPPORTED_V6_VERSIONS}, got {format_version!r}"
        )
    fmt_ver = str(format_version)
    if fmt_ver == FORMAT_VERSION_V63:
        # 6.3 was never released: its slim layout is an optional v6.2 layout.
        fmt_ver = FORMAT_VERSION_V62
    bpw_rules = _parse_bpw_map(bpw_map)
    if rot_in not in SUPPORTED_ROT_IN_V6:
        raise ValueError(f"rot_in must be in {SUPPORTED_ROT_IN_V6}, got {rot_in}")
    if fmt_ver == FORMAT_VERSION_V61:
        eff_blk_k = int(blk_k) if blk_k is not None else int(rot_in)
    elif fmt_ver == FORMAT_VERSION_V62:
        # Low-bit default: codec bits beat block scales (~10x per the
        # 2.35/2.5 study), so 6.2 drops blk_scale unless asked or high bpw.
        if blk_k is not None:
            eff_blk_k = int(blk_k)
        else:
            eff_blk_k = 0 if float(target_bpw) < 3.0 else int(rot_in)
    else:
        eff_blk_k = None
    if rot_out not in SUPPORTED_ROT_OUT_V6:
        raise ValueError(f"rot_out must be in {SUPPORTED_ROT_OUT_V6}, got {rot_out}")
    if row_table_quant not in ROW_TABLE_MODES_V5:
        raise ValueError(
            f"row_table_quant must be in {ROW_TABLE_MODES_V5}, got {row_table_quant!r}"
        )

    ex = Executor(device)
    dev = ex.primary
    activate(dev)

    incl = re.compile(include) if include else None
    excl = re.compile(exclude if exclude is not None else "__never__")
    if exclude is None:
        from .checkpoint import DEFAULT_EXCLUDE

        excl = re.compile(DEFAULT_EXCLUDE)
    p6_re = re.compile(plain6_include) if plain6_include else None
    t6_re = re.compile(tier6_include) if tier6_include else None
    p8_re = re.compile(plain8_include) if plain8_include else None
    rt_pat = (
        row_table_include
        if row_table_include is not None
        else DEFAULT_ROW_TABLE_INCLUDE
    )
    rt_re = re.compile(rt_pat) if row_table_quant != "none" else None

    src_cfg = json.loads((src / "config.json").read_text())
    is_moe = is_moe_model(src_cfg)
    if calib_ids is None and calib_path is not None:
        validate_calib_budget(
            calib_seqs * seq_len, is_moe=is_moe, allow_short_calib=allow_short_calib
        )
        tok = load_tokenizer(src, trust_remote_code=trust_remote_code)
        calib_ids = _load_token_windows(Path(calib_path), tok, calib_seqs, seq_len)

    calibrated = calib_ids is not None
    calib_tokens = int(calib_ids.numel()) if calib_ids is not None else 0
    if calibrated:
        validate_calib_budget(
            calib_tokens, is_moe=is_moe, allow_short_calib=allow_short_calib
        )

    model = load_hf_model(
        src, model_dtype=model_dtype, trust_remote_code=trust_remote_code
    )
    model.eval()
    unfuse_experts(model)

    wmap = weight_map(src)
    resolve = make_resolver(wmap)
    elig: list[tuple[str, torch.nn.Linear, str, str | None]] = []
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
            incl,
            excl,
            rot_in=rot_in,
            plain6_include=p6_re,
            tier6_include=t6_re,
            plain8_include=p8_re,
            row_table_include=rt_re,
        ):
            forced = resolve_forced_v6_code(
                wname,
                profile=profile,
                plain8_re=p8_re,
                tier6_re=t6_re,
                plain6_re=p6_re,
            )
            elig.append((mod_name, mod, wname, forced))

    if not elig:
        raise ValueError(f"{src}: no eligible linear weights for HI2 v6.0")

    rot_map: dict[str, tuple[int, int]] = {}
    layer_overrides: dict[str, dict[str, int]] = {}
    for _mname, _mod, wname, _forced in elig:
        ri, ro = resolve_role_rot_v6(wname, rot_in=rot_in, rot_out=rot_out)
        rot_map[wname] = (ri, ro)
        if ri != rot_in or ro != 1:
            layer_overrides[wname.removesuffix(".weight")] = {
                "rot_in": ri,
                "rot_out": ro,
            }

    h_rot_map: dict[str, torch.Tensor] = {}
    n_toks_map: dict[str, int] = {}
    if calibrated:
        model.to(dev)
        h_rot_map, n_toks_map = _collect_a8_rot_stats_in_memory(
            model,
            elig,
            calib_ids,
            rot_map,
            dev,  # type: ignore[arg-type]
        )
        model.cpu()

    quant_by_ckpt: dict[str, HI2V6Tensor] = {}
    code_weight_counts: dict[str, int] = {}
    tot_weights = 0
    from .encode_pool import encode_one_v6, encode_tensors

    _enc_devs = (
        [d.strip() for d in encode_devices.split(",") if d.strip()]
        if encode_devices
        else []
    )
    _pool = len(_enc_devs) > 1
    _cands = (
        tuple(x.strip() for x in v62_candidates.split(",") if x.strip())
        if v62_candidates
        else None
    )
    _jobs: list[dict[str, Any]] = []
    for _mname, mod, wname, forced in elig:
        ri, ro = rot_map[wname]
        layer_bpw = _resolve_bpw(wname, target_bpw, bpw_rules)
        _blk = (
            ri
            if fmt_ver in (FORMAT_VERSION_V61, FORMAT_VERSION_V62, FORMAT_VERSION_V63)
            and eff_blk_k == rot_in
            else eff_blk_k
        )
        _damp = damping_for_name_v5(wname) if damp == 0.01 else float(damp)
        _h = h_rot_map.get(wname)
        if _pool:
            _h_cpu = _h.detach().cpu().contiguous() if _h is not None else None
            if _h_cpu is not None:
                _h_cpu.share_memory_()
            _w_cpu = mod.weight.detach().cpu().contiguous()
            _w_cpu.share_memory_()
            _jobs.append(
                dict(
                    w_cpu=_w_cpu,
                    h_cpu=_h_cpu,
                    layer_bpw=layer_bpw,
                    fmt_ver=fmt_ver,
                    profile=profile,
                    use_sensitivity=use_sensitivity,
                    forced=forced,
                    candidates=_cands,
                    damp=_damp,
                    rot_in=ri,
                    rot_out=ro,
                    outer_svh=outer_svh,
                    blk_k=_blk,
                )
            )
        else:
            qt = encode_one_v6(
                w_cpu=mod.weight.detach(),
                h_cpu=_h.detach() if _h is not None else None,
                layer_bpw=layer_bpw,
                fmt_ver=fmt_ver,
                profile=profile,
                use_sensitivity=use_sensitivity,
                forced=forced,
                candidates=_cands,
                damp=_damp,
                rot_in=ri,
                rot_out=ro,
                outer_svh=outer_svh,
                blk_k=_blk,
                device=str(dev),
            )
            for _f in ("row_scale", "blk_scale", "cb3_a", "cb3_b"):
                _v = getattr(qt, _f)
                if (
                    _v is not None
                    and _v.is_floating_point()
                    and not torch.isfinite(_v).all()
                ):
                    raise ValueError(f"{wname}: non-finite {_f} after encode")
            quant_by_ckpt[wname] = qt
            r, k = qt.shape
            tot_weights += r * k
            for cid in qt.tile_code_id.tolist():
                cname = code_spec_v6(int(cid)).name
                code_weight_counts[cname] = code_weight_counts.get(cname, 0) + 256
    if _jobs:
        _qts = encode_tensors(_jobs, devices=_enc_devs)
        for (_mname, _mod, wname, _forced), qt in zip(elig, _qts, strict=True):
            for _f in ("row_scale", "blk_scale", "cb3_a", "cb3_b"):
                _v = getattr(qt, _f)
                if (
                    _v is not None
                    and _v.is_floating_point()
                    and not torch.isfinite(_v).all()
                ):
                    raise ValueError(f"{wname}: non-finite {_f} after encode")
            quant_by_ckpt[wname] = qt
            r, k = qt.shape
            tot_weights += r * k
            for cid in qt.tile_code_id.tolist():
                cname = code_spec_v6(int(cid)).name
                code_weight_counts[cname] = code_weight_counts.get(cname, 0) + 256
        del _jobs, _qts

    # The rotated per-layer Hessians are K x K (several GiB for a 2B model).
    # Nothing after this point needs them; keep them out of the QAD peak.
    h_rot_map.clear()
    n_toks_map.clear()

    qad_res: dict[str, Any] = {"ran": False, "steps": 0}
    manifest_qheal_path: Path | None = None
    trained_norms: dict[str, torch.Tensor] = {}
    if qad and calibrated and qad_steps > 0:
        teacher = load_hf_model(
            src, model_dtype=model_dtype, trust_remote_code=trust_remote_code
        ).to(dev)
        teacher.eval()
        q_wrapped: dict[str, QuantizedLinearV6QAD] = {}
        qad_sel = _parse_qad_layers(qad_layers) if qad_layers else None
        for mod_name, _mod, wname, _ in elig:
            if qad_sel is not None:
                m = re.search(r"\.layers\.(\d+)\.", wname)
                if m is None or int(m.group(1)) not in qad_sel:
                    continue
            wrap = QuantizedLinearV6QAD(
                quant_by_ckpt[wname],
                device=dev,
                rfs_a=0.06,
                tune_cb3=not is_moe_w13_name(wname),
            )
            # Never cache the fp32 dequant across QAD steps: 153 layers of it
            # is ~6 GiB and is the step-1 peak.
            wrap._cache_fp16 = True
            _set_submodule_attr(model, mod_name, wrap)
            q_wrapped[wname] = wrap
        # ``elig`` still holds the replaced nn.Linear objects (their fp16 weights).
        # Drop them before QAD: teacher + student + caches otherwise exceed 30 GiB.
        del elig
        import gc

        gc.collect()
        torch.cuda.empty_cache()
        model.to(dev)
        batches = [
            calib_ids[i : i + max(1, qad_batch)]  # type: ignore[index]
            for i in range(
                0,
                min(calib_ids.shape[0], qad_steps * max(1, qad_batch)),
                max(1, qad_batch),
            )  # type: ignore[union-attr]
        ]
        qad_res = run_kl_qad_v6(
            model,
            teacher,
            q_wrapped,
            batches,
            target_bpw=target_bpw,
            steps=min(qad_steps, max(1, len(batches) * 4)),
            lr_scale=qad_lr_p,
            lr_cb=qad_lr_cb,
            train_norms=bool(qad_train_norms),
            qad_seq_len=qad_seq_len,
            log=log,
        )
        if qad_manifest:
            manifest_qheal_path = write_qheal_manifest_v6(dst, q_wrapped, model)
        else:
            for wname, qm in q_wrapped.items():
                quant_by_ckpt[wname] = qm.to_updated_v6_tensor()
            for pname, param in model.named_parameters():
                if "norm" in pname and pname.endswith(".weight"):
                    resolved_n = resolve(pname)
                    trained_norms[resolved_n or pname] = param.detach().cpu()
        del teacher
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
                        to_tensors_v6(
                            quant_by_ckpt[k_name],
                            k_name.removesuffix(".weight"),
                            slim=True,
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
                        out_tensors[k_name] = (
                            trained_norms[k_name].to(ten.dtype)
                            if k_name in trained_norms
                            else ten
                        )
                        non_quant_count += 1

    st_tmp = dst / "model.safetensors.tmp"
    st_dst = dst / "model.safetensors"
    save_file(
        out_tensors,
        str(st_tmp),
        metadata={"format": "pt", "hi2_version": fmt_ver},
    )
    st_tmp.replace(st_dst)
    del out_tensors

    _copy_auxiliary_files(src, dst)
    cfg = json.loads((src / "config.json").read_text())
    requires_codes = sorted(code_weight_counts)
    qcfg: dict[str, Any] = {
        "quant_method": QUANT_METHOD_V6,
        "format_version": fmt_ver,
        "codebook": CODEBOOKS_V6[0],
        "profile": profile,
        "transform": "fwht_1d",
        "activation_quant": "pertok_sym_int8",
        "outer_svh": outer_svh,
        "rot_in": rot_in,
        "rot_out": 1,
        "col_seed": SEED_COL,
        "row_seed": SEED_ROW,
        "tile": [TILE_H_V6, TILE_W_V6],
        "requires": requires_codes,
        "target_bpw": target_bpw,
        "rounding": "ldlq" if calibrated else "nearest",
        "qad": bool(qad_res.get("ran", False)),
    }
    if eff_blk_k is not None:
        qcfg["blk_k"] = eff_blk_k
    if fmt_ver in (FORMAT_VERSION_V62, FORMAT_VERSION_V63):
        qcfg["tile_alloc"] = "error_v1"
    if bpw_map:
        qcfg["bpw_map"] = bpw_map
    if layer_overrides:
        qcfg["layer_overrides"] = layer_overrides
    if row_table_metrics:
        qcfg["row_table_quant"] = row_table_quant
    if manifest_qheal_path is not None:
        qcfg["qheal_manifest"] = str(manifest_qheal_path.relative_to(dst))
    cfg["quantization_config"] = qcfg
    cfg_tmp = dst / "config.json.tmp"
    cfg_tmp.write_text(json.dumps(cfg, indent=2) + "\n")
    cfg_tmp.replace(dst / "config.json")

    # The in-memory exporter writes the v6.2 slim container; account its
    # wire bytes, not the encoder's expanded per-tile-offset view.
    if fmt_ver in (FORMAT_VERSION_V62, FORMAT_VERSION_V63):
        for _qt in quant_by_ckpt.values():
            _qt.slim = True
    tot_qbytes = sum(tensor_nbytes_v6(qt) for qt in quant_by_ckpt.values())
    modeled_sum = sum(
        tensor_bpw_v6(qt) * (qt.shape[0] * qt.shape[1]) for qt in quant_by_ckpt.values()
    )
    manifest_path = write_sha256_manifest_v6(dst, format_version=fmt_ver)

    report: dict[str, Any] = {
        "source": str(src),
        "destination": str(dst),
        "format_version": fmt_ver,
        "quantization_config": qcfg,
        "quantized_layers": len(quant_by_ckpt),
        "row_tables": row_table_metrics,
        "non_quantized_tensors": non_quant_count,
        "total_linear_weights": tot_weights,
        "calib_tokens": calib_tokens,
        "allow_short_calib": bool(allow_short_calib),
        "modeled_bpw": modeled_sum / max(tot_weights, 1),
        "actual_quant_bytes": tot_qbytes,
        "actual_quant_bpw": (tot_qbytes * 8.0) / max(tot_weights, 1),
        "frac_by_code": {
            c: n / max(tot_weights, 1) for c, n in sorted(code_weight_counts.items())
        },
        "qad_summary": qad_res,
        "src_safetensors_bytes": src_bytes,
        "dst_safetensors_bytes": st_dst.stat().st_size,
        "sha256_manifest": str(manifest_path.name),
        "export_sec": round(time.time() - t0, 2),
    }
    rep_tmp = dst / "hi2v6_report.json.tmp"
    rep_tmp.write_text(json.dumps(report, indent=2) + "\n")
    rep_tmp.replace(dst / "hi2v6_report.json")

    if verify:
        report["verification"] = {
            "structural": validate_v6_checkpoint(dst, log=log),
            "numerical": verify_v6_sampled(
                src, dst, max_tensors=min(8, len(quant_by_ckpt)), log=log
            ),
        }
        rep_tmp = dst / "hi2v6_report.json.tmp"
        rep_tmp.write_text(json.dumps(report, indent=2) + "\n")
        rep_tmp.replace(dst / "hi2v6_report.json")
    return report


__all__ = [
    "CODES_V6",
    "HI2V6Checkpoint",
    "is_eligible_v6",
    "load_dequantized_v6",
    "quantize_and_export_v6",
    "validate_v6_checkpoint",
    "verify_v6_sampled",
]
