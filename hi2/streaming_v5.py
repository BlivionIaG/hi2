# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the hi2 project
"""Streaming layer-by-layer HI2 v5.0 (``hi2v5``) quantizer for large & fused-3D MoE models.

Features:
- Closed-loop quantized-prefix sequential calibration activations (spec §3.1)
- FP64 Hessian accumulation + immediate per-layer Hessian cleanup
- Per-group Hessian damping (``attn=0.05, mlp_in=0.10, mlp_down=0.35``) & cold-expert RTN guard
- Block-row ``R_GROUP = 64`` allocation (``{2, 3, 4, 8}`` bits) + regex-pinned ``plain8`` tiers
- Unrotated row lookup tables (``int8row`` / ``packedrow``) for embeddings & PLE/engram shards
- Optional layer-wise ``A8-STE`` + signed ``int8`` ``cb_i8`` / RFS QAD
- ``tensor_sha256_manifest.json`` + bit-exact ``1-worker == N-worker`` export determinism
"""

from __future__ import annotations

import copy
import gc
import hashlib
import json
import os
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, nullcontext, suppress
from pathlib import Path
from typing import Any

import regex as re
import torch
from safetensors import safe_open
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
    _read_json,
    is_eligible_v5,
    make_resolver,
    open_source,
    source_map,
    validate_checkpoint,
    verify_checkpoint,
)
from .conformance_v5 import write_sha256_manifest
from .encode_v4 import is_moe_w13_name
from .encode_v5 import (
    TensorTableV5,
    allocate_blocks_v5,
    cold_expert_threshold_v5,
    damping_for_name_v5,
    encode_rows_v5,
    encode_rows_v5_gptq_batched,
    encode_rows_v5_gptq_mixed,
    fit_post_gptq_col_scale_v5,
    transform_sigma_v5,
)
from .executor import Executor, activate
from .export_v4 import _copy_auxiliary_files, _load_token_windows, _smoothing_from_diag
from .export_v5 import (
    DEFAULT_ROW_TABLE_INCLUDE,
    default_bits_v5,
    resolve_role_rot_v5,
)
from .format_v5 import (
    CODEBOOKS_V5,
    FORMAT_VERSION_V50,
    GROUPS_V5,
    QUANT_METHOD_V5,
    ROW_GROUP_V5,
    ROW_TABLE_MODES_V5,
    SUPPORTED_ROT_IN_V5,
    SUPPORTED_ROT_OUT_V5,
    TENSOR_PREFIX_V5,
    HI2V5Tensor,
    assemble_v5,
    build_stack_v5,
    dequantize_v5,
    quantize_row_table_stream_v5,
    tensor_bpw_v5,
    tensor_nbytes_v5,
    to_tensors_v5,
)
from .hessian import HessianStats, inverse_factor
from .layerwise import find_layers
from .model_loader import (
    build_meta_model,
    load_tokenizer,
    materialize_module_from_safetensors,
    read_config_dict,
    release_module_to_meta,
    resolve_torch_dtype,
)
from .moe import (
    apply_expert_hessian_fallback,
    expert_parts,
    expert_weights,
    fused_expert_parts,
    is_fused_expert_tensor,
    unfuse_experts,
)
from .pinned import PinnedWindow, module_to_device
from .runtime import atomic_json, atomic_torch_save
from .streaming_v4 import (
    _DTYPE_BYTES,
    _DTYPE_FROM_STR,
    _capture_layer0,
    _layer_activation_dtype,
    _layer_index,
    _materialize_pre_layers,
    _move_obj,
    _pack_upper_tri,
    _set_config_fp16,
    _SourceEntry,
    _unpack_upper_tri,
)
from .transform import SEED_COL, SEED_ROW, rot_1d, rot_rows_1d


def _scan_inventory_v5(
    src: Path,
    wmap: dict[str, str],
    incl: re.Pattern | None,
    excl: re.Pattern,
    *,
    rot_in: int,
    p8_re: re.Pattern | None,
    rt_re: re.Pattern | None,
) -> tuple[list[_SourceEntry], list[_SourceEntry], set[str]]:
    dense: list[_SourceEntry] = []
    fused: list[_SourceEntry] = []
    plain8_names: set[str] = set()
    by_shard: dict[str, list[str]] = {}
    for k, sh in wmap.items():
        by_shard.setdefault(sh, []).append(k)
    for shard in sorted(by_shard):
        with open_source(src, shard) as f:
            for key in sorted(by_shard[shard]):
                sl = f.get_slice(key)
                shape = tuple(int(d) for d in sl.get_shape())
                dt = _DTYPE_FROM_STR.get(str(sl.get_dtype()), torch.int8)
                li = _layer_index(key)
                if is_fused_expert_tensor(key, shape, dt, incl, excl):
                    fused.append(_SourceEntry(key, shard, shape, li, "fused"))
                elif is_eligible_v5(
                    key,
                    shape,
                    dt,
                    incl,
                    excl,
                    rot_in=rot_in,
                    plain8_include=p8_re,
                    row_table_include=rt_re,
                ):
                    dense.append(_SourceEntry(key, shard, shape, li, "dense"))
                    if p8_re is not None and p8_re.search(key) is not None:
                        lname = key if key.endswith(".weight") else f"{key}.weight"
                        plain8_names.add(lname)
    return dense, fused, plain8_names


def _compute_run_fingerprint_v5(**kwargs) -> str:
    return hashlib.sha256(
        json.dumps(kwargs, sort_keys=True, default=str).encode()
    ).hexdigest()


def _collect_layer_hessians_fp64(
    layer: torch.nn.Module,
    mod_info: dict[str, tuple[str, _SourceEntry, int]],
    hidden: list[torch.Tensor],
    seq_kwargs: list[dict[str, Any]],
    mask_by_type: dict[str, Any],
    pos_emb_per_seq: list[dict[str, tuple[torch.Tensor, torch.Tensor]]],
    *,
    dev: torch.device,
    stager: PinnedWindow,
    advance_hidden: bool = True,
    devs: list[torch.device] | None = None,
) -> tuple[dict[str, HessianStats], dict[str, int], dict[str, str], dict[str, str]]:
    """Gather layer Hessians in FP64 host buffers without corrupting ``hidden`` prior to closed-loop quantization."""
    lt = getattr(layer, "attention_type", None)
    override_mask = mask_by_type.get(lt) if lt is not None else None
    ldtype = _layer_activation_dtype(layer, hidden[0].dtype)

    def _run_slice(
        slice_layer: torch.nn.Module,
        slice_indices: list[int],
        slice_dev: torch.device,
        out_hidden: dict[int, torch.Tensor],
    ) -> tuple[dict[str, str], dict[str, str], dict[str, HessianStats]]:
        ptr_to_gid: dict[tuple[str, int, tuple[int, ...]], str] = {}
        l2g: dict[str, str] = {}
        ldr: dict[str, str] = {}
        uhess: dict[str, HessianStats] = {}
        keep_refs: list[torch.Tensor] = []
        recording_ptrs = True

        def _alloc_hess(k_dim: int, *, is_expert: bool) -> HessianStats:
            if (
                slice_dev.type == "cuda"
                and torch.cuda.mem_get_info(slice_dev)[0] >= 2 * 1024**3
            ):
                return HessianStats(
                    k_dim,
                    device=slice_dev,
                    dtype=torch.float32 if is_expert else torch.float64,
                )
            return HessianStats(k_dim, device="cpu", dtype=torch.float64)

        def make_hook(mname: str):
            lname, _entry, k_dim = mod_info[mname]
            ep = expert_parts(lname)
            is_expert = ep is not None
            fixed_gid = (
                f"moe_gu_{ep[0]}_{ep[1]}"
                if ep is not None and ep[2] in ("gate_proj", "up_proj", "w1", "w3")
                else None
            )
            parent = mname.rsplit(".", 1)[0] if "." in mname else ""

            def hook(_mod, inp):
                x = inp[0].detach()
                if x.numel() == 0:
                    return
                if fixed_gid is not None:
                    gid = fixed_gid
                    if gid not in uhess:
                        ldr[gid] = lname
                        uhess[gid] = _alloc_hess(k_dim, is_expert=True)
                    l2g[lname] = gid
                elif recording_ptrs:
                    keep_refs.append(x)
                    pk = (parent, int(x.data_ptr()), tuple(x.shape))
                    gid = ptr_to_gid.get(pk)
                    if gid is None:
                        gid = f"g{len(uhess)}_{lname}"
                        ptr_to_gid[pk] = gid
                        ldr[gid] = lname
                        uhess[gid] = _alloc_hess(k_dim, is_expert=is_expert)
                    l2g[lname] = gid
                else:
                    gid = l2g.get(lname)
                    if gid is None:
                        gid = f"g{len(uhess)}_{lname}"
                        ldr[gid] = lname
                        uhess[gid] = _alloc_hess(k_dim, is_expert=is_expert)
                        l2g[lname] = gid
                if ldr[gid] == lname:
                    uhess[gid].update(x)

            return hook

        handles = [
            slice_layer.get_submodule(mname).register_forward_pre_hook(make_hook(mname))
            for mname in mod_info
        ]
        dev_ctx = (
            torch.cuda.device(slice_dev) if slice_dev.type == "cuda" else nullcontext()
        )
        from .qad_v5 import _frozen_qad_fastpaths

        with dev_ctx, torch.no_grad(), _frozen_qad_fastpaths(slice_layer):
            for bi in slice_indices:
                h_in = stager.to_device(hidden[bi], slice_dev, ldtype)
                kw = _move_obj(seq_kwargs[bi], slice_dev)
                if override_mask is not None:
                    kw["attention_mask"] = _move_obj(override_mask, slice_dev)
                if lt is not None and lt in pos_emb_per_seq[bi]:
                    kw["position_embeddings"] = _move_obj(
                        pos_emb_per_seq[bi][lt], slice_dev
                    )
                out = slice_layer(h_in, **kw)
                out_t = out[0] if isinstance(out, tuple) else out
                if advance_hidden:
                    out_hidden[bi] = stager.to_host(out_t.detach())
                keep_refs.clear()
                recording_ptrs = False
                del h_in, kw, out, out_t

        for h in handles:
            h.remove()

        for h_stat in uhess.values():
            if h_stat.S.device.type != "cpu" or h_stat.S.dtype != torch.float64:
                h_stat.S = h_stat.S.to(device="cpu", dtype=torch.float64)
        return l2g, ldr, uhess

    out_hidden: dict[int, torch.Tensor] = {}
    has_ple = getattr(layer, "ple", None) is not None
    active_devs = (
        [torch.device(d) for d in devs]
        if (
            devs
            and len(devs) > 1
            and devs[0].type == "cuda"
            and not has_ple
            and len(hidden) >= len(devs)
        )
        else [dev]
    )

    if len(active_devs) == 1:
        lname_to_gid, leader_of, unique_hess = _run_slice(
            layer, list(range(len(hidden))), dev, out_hidden
        )
    else:
        n_w = len(active_devs)
        replicas: list[torch.nn.Module] = [layer]
        for s_dev in active_devs[1:]:
            with torch.cuda.device(s_dev):
                rep = copy.deepcopy(layer)
                module_to_device(rep, s_dev)
                rep.eval()
                replicas.append(rep)
        shards: list[list[int]] = [[] for _ in range(n_w)]
        for bi in range(len(hidden)):
            shards[bi % n_w].append(bi)
        with ThreadPoolExecutor(max_workers=n_w) as pool:
            results = list(
                pool.map(
                    lambda idx: _run_slice(
                        replicas[idx], shards[idx], active_devs[idx], out_hidden
                    ),
                    range(n_w),
                )
            )
        for rep, s_dev in zip(replicas[1:], active_devs[1:]):
            del rep
            with torch.cuda.device(s_dev):
                torch.cuda.empty_cache()
        del replicas

        lname_to_gid = {}
        leader_of = {}
        unique_hess = {}
        for l2g_s, ldr_s, uhess_s in results:
            # Canonicalize by fixed moe_gu group or leader parameter name across shards.
            local_to_canon: dict[str, str] = {}
            for gid_s, ldr_name in ldr_s.items():
                canon = gid_s if gid_s.startswith("moe_gu_") else f"canon_{ldr_name}"
                local_to_canon[gid_s] = canon
                h_stat = uhess_s[gid_s]
                if canon not in unique_hess:
                    leader_of[canon] = ldr_name
                    unique_hess[canon] = h_stat
                else:
                    unique_hess[canon].merge(h_stat)
            for lname, gid_s in l2g_s.items():
                lname_to_gid[lname] = local_to_canon[gid_s]

    if advance_hidden:
        for bi, h_out in out_hidden.items():
            hidden[bi] = h_out
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    hess_by_lname: dict[str, HessianStats] = {}
    n_by_lname: dict[str, int] = {}
    for lname, _entry, k_dim in mod_info.values():
        gid = lname_to_gid.get(lname)
        if gid is None:
            ep = expert_parts(lname)
            if ep is not None and ep[2] in ("up_proj", "w3"):
                sib = f"{ep[0]}.{ep[1]}.{'gate_proj' if ep[2] == 'up_proj' else 'w1'}.weight"
                gid = lname_to_gid.get(sib)
            if gid is None:
                gid = f"empty_{lname}"
                leader_of[gid] = lname
                unique_hess[gid] = HessianStats(
                    k_dim, device="cpu", dtype=torch.float64
                )
            lname_to_gid[lname] = gid
        hess_by_lname[lname] = unique_hess[gid]
        n_by_lname[lname] = int(unique_hess[gid].n)

    return hess_by_lname, n_by_lname, lname_to_gid, leader_of


def _tabulate_datafree_v5(
    src: Path,
    dense_entries: list[_SourceEntry],
    fused_entries: list[_SourceEntry],
    bits: tuple[int, ...],
    codebook: str,
    rot_in: int,
    rot_out: int,
    plain8_names: set[str],
    ex: Executor,
    log=print,
) -> tuple[
    list[TensorTableV5],
    dict[str, str],
    dict[str, torch.Tensor | None],
    dict[str, tuple[int, int]],
    dict[str, int],
    dict[str, Any],
]:
    dev = ex.primary
    activate(dev)
    tables: list[TensorTableV5] = []
    logical_to_source: dict[str, str] = {}
    col_scales: dict[str, torch.Tensor | None] = {}
    rot_map: dict[str, tuple[int, int]] = {}
    n_toks_map: dict[str, int] = {}
    bits_list = list(bits)

    with ExitStack() as es:
        files: dict[str, Any] = {}

        def get_f(sh: str):
            f = files.get(sh)
            if f is None:
                f = files[sh] = es.enter_context(open_source(src, sh))
            return f

        for entry in dense_entries:
            lname = (
                entry.ckpt_key
                if entry.ckpt_key.endswith(".weight")
                else f"{entry.ckpt_key}.weight"
            )
            ri, ro = resolve_role_rot_v5(lname, rot_in=rot_in, rot_out=rot_out)
            rot_map[lname] = (ri, ro)
            w = get_f(entry.shard).get_tensor(entry.ckpt_key).to(dev, torch.float32)
            r, k = w.shape
            w_rot = rot_1d(w, tile=ri)
            if ro > 1:
                w_rot = rot_rows_1d(w_rot, tile=ro)
            d = torch.ones(k, dtype=torch.float32, device=dev)
            is_p8 = lname in plain8_names
            cands = [8] if is_p8 else bits_list
            sse = torch.stack(
                [encode_rows_v5(w_rot, d, nb, codebook).sse for nb in cands]
            ).cpu()
            energy = float((w_rot * w_rot).sum().item())
            logical_to_source[lname] = entry.ckpt_key
            col_scales[lname] = None
            n_toks_map[lname] = 0
            tables.append(
                TensorTableV5(
                    name=lname,
                    shape=(r, k),
                    sse=sse,
                    candidates=cands,
                    energy=energy,
                    n_tokens=0,
                    rot_in=ri,
                    rot_out=ro,
                    pinned_nbits=8 if is_p8 else None,
                )
            )
            del w, w_rot, d

        for entry in fused_entries:
            parts = fused_expert_parts(entry.ckpt_key)
            assert parts is not None
            pre, kind = parts
            e_cnt = entry.shape[0]
            k = entry.shape[2]
            d = torch.ones(k, dtype=torch.float32, device=dev)
            sl = get_f(entry.shard).get_slice(entry.ckpt_key)
            chunk = 32
            for e0 in range(0, e_cnt, chunk):
                e1 = min(e_cnt, e0 + chunk)
                w_blk = sl[e0:e1].to(dev, torch.float32)
                if kind == "gate_up_proj":
                    w_rot_blk = rot_1d(w_blk, tile=rot_in)
                    inter = entry.shape[1] // 2
                    for idx_local, e in enumerate(range(e0, e1)):
                        w_gu = w_rot_blk[idx_local]
                        sse_gu = torch.stack(
                            [
                                encode_rows_v5(w_gu, d, nb, codebook).sse
                                for nb in bits_list
                            ]
                        ).cpu()
                        for off_slice, proj_name, rows in (
                            (slice(0, inter), "gate_proj", inter),
                            (slice(inter, 2 * inter), "up_proj", inter),
                        ):
                            lname = f"{pre}.{e}.{proj_name}.weight"
                            logical_to_source[lname] = entry.ckpt_key
                            col_scales[lname] = None
                            rot_map[lname] = (rot_in, 1)
                            n_toks_map[lname] = 0
                            w_p = w_gu[off_slice]
                            tables.append(
                                TensorTableV5(
                                    name=lname,
                                    shape=(rows, k),
                                    sse=sse_gu[:, off_slice],
                                    candidates=bits_list,
                                    energy=float((w_p * w_p).sum().item()),
                                    n_tokens=0,
                                    rot_in=rot_in,
                                    rot_out=1,
                                )
                            )
                else:
                    sample_name = f"{pre}.0.down_proj.weight"
                    ri, ro = resolve_role_rot_v5(
                        sample_name, rot_in=rot_in, rot_out=rot_out
                    )
                    w_rot_blk = rot_1d(w_blk, tile=ri)
                    if ro > 1:
                        w_rot_blk = rot_rows_1d(w_rot_blk, tile=ro)
                    rows = entry.shape[1]
                    for idx_local, e in enumerate(range(e0, e1)):
                        w_dn = w_rot_blk[idx_local]
                        sse_dn = torch.stack(
                            [
                                encode_rows_v5(w_dn, d, nb, codebook).sse
                                for nb in bits_list
                            ]
                        ).cpu()
                        lname = f"{pre}.{e}.down_proj.weight"
                        logical_to_source[lname] = entry.ckpt_key
                        col_scales[lname] = None
                        rot_map[lname] = (ri, ro)
                        n_toks_map[lname] = 0
                        tables.append(
                            TensorTableV5(
                                name=lname,
                                shape=(rows, k),
                                sse=sse_dn,
                                candidates=bits_list,
                                energy=float((w_dn * w_dn).sum().item()),
                                n_tokens=0,
                                rot_in=ri,
                                rot_out=ro,
                            )
                        )
                del w_blk, w_rot_blk
            del d
    return (
        tables,
        logical_to_source,
        col_scales,
        rot_map,
        n_toks_map,
        {"calibrated": False},
    )


def _collect_and_tabulate_calibrated_v5(
    src: Path,
    workdir: Path,
    wmap: dict[str, str],
    dense_entries: list[_SourceEntry],
    fused_entries: list[_SourceEntry],
    calib_ids: torch.Tensor,
    bits: tuple[int, ...],
    codebook: str,
    rot_in: int,
    rot_out: int,
    plain8_names: set[str],
    smooth: float,
    target_bpw: float,
    expert_min_tokens: int,
    model_dtype: str,
    ex: Executor,
    fp: str,
    model_factory=None,
    log=print,
) -> tuple[
    list[TensorTableV5],
    dict[str, str],
    dict[str, torch.Tensor | None],
    dict[str, tuple[int, int]],
    dict[str, int],
    dict[int, dict[str, str]],
    dict[str, Any],
]:
    """Stream layers sequentially with closed-loop quantized-prefix activations and FP64 Hessians."""
    cfg = read_config_dict(src)
    model_type = cfg.get("model_type")
    resolved_dt = resolve_torch_dtype(model_dtype)
    target_dt = resolved_dt if isinstance(resolved_dt, torch.dtype) else None

    model = model_factory() if model_factory is not None else build_meta_model(src)
    model.eval()
    layers_prefix, layers = find_layers(model)
    n_layers = len(layers)
    resolve_ckpt = make_resolver(wmap, model_type=model_type)
    entry_by_ckpt = {e.ckpt_key: e for e in dense_entries + fused_entries}
    dense_ckpt_set = {e.ckpt_key for e in dense_entries}
    fused_ckpt_set = {e.ckpt_key for e in fused_entries}

    stream_root = workdir / "streaming"
    stream_root.mkdir(parents=True, exist_ok=True)
    bits_list = list(bits)

    all_cached = all(
        (stream_root / f"layer_{li:03d}" / "meta.json").is_file()
        and _read_json(stream_root / f"layer_{li:03d}" / "meta.json").get("fp") == fp
        for li in range(n_layers)
    )

    tables: list[TensorTableV5] = []
    logical_to_source: dict[str, str] = {}
    col_scales: dict[str, torch.Tensor | None] = {}
    rot_map: dict[str, tuple[int, int]] = {}
    n_toks_map: dict[str, int] = {}
    leader_by_layer: dict[int, dict[str, str]] = {}
    coverage_summary: dict[str, Any] = {
        "calibrated": True,
        "closed_loop_quantized_prefix": True,
        "expert_min_tokens": int(expert_min_tokens),
        "total_experts": 0,
        "zero_token_experts": 0,
        "fallback_experts": 0,
        "layers": {},
    }

    if not all_cached:
        _materialize_pre_layers(
            model,
            layers_prefix,
            src,
            wmap,
            model_type=model_type,
            target_dtype=target_dt,
        )
        hidden, seq_kwargs, mask_by_type, pos_emb_per_seq = _capture_layer0(
            model, layers, layers_prefix, calib_ids, cfg
        )
        text_prefix = layers_prefix.rsplit(".", 1)[0]
        text_mod = model.get_submodule(text_prefix) if text_prefix else model
        for cname, child in text_mod.named_children():
            if cname not in ("layers", "norm", "hc_head"):
                release_module_to_meta(child)
        gc.collect()
    else:
        hidden, seq_kwargs, mask_by_type, pos_emb_per_seq = [], [], {}, []

    dev = ex.primary
    activate(dev)
    stager = PinnedWindow()

    for li in range(n_layers):
        ldir = stream_root / f"layer_{li:03d}"
        meta_path = ldir / "meta.json"
        if meta_path.is_file() and _read_json(meta_path).get("fp") == fp:
            rec = torch.load(ldir / "tables.pt", map_location="cpu", weights_only=False)
            tables.extend(rec["tables"])
            logical_to_source.update(rec["logical_to_source"])
            col_scales.update(rec["col_scales"])
            rot_map.update(rec["rot_map"])
            n_toks_map.update(rec["n_toks_map"])
            leader_by_layer[li] = rec["leader_of"]
            mdata = _read_json(meta_path)
            lcov = mdata.get("coverage", {})
            coverage_summary["total_experts"] += int(lcov.get("total_experts", 0))
            coverage_summary["zero_token_experts"] += int(
                lcov.get("zero_token_experts", 0)
            )
            coverage_summary["fallback_experts"] += int(lcov.get("fallback_experts", 0))
            coverage_summary["layers"][str(li)] = lcov
            continue

        t_layer = time.time()
        layer = layers[li]
        open_handles: dict[str, Any] = {}
        materialize_module_from_safetensors(
            layer,
            f"{layers_prefix}.{li}",
            src,
            wmap,
            model_type=model_type,
            target_dtype=target_dt,
            open_handles=open_handles,
        )
        n_unfused = unfuse_experts(layer)

        mod_info: dict[str, tuple[str, _SourceEntry, int]] = {}
        for mod_name, mod in layer.named_modules():
            if not isinstance(mod, torch.nn.Linear):
                continue
            full = f"{layers_prefix}.{li}.{mod_name}.weight"
            ep = expert_parts(full)
            if ep is not None:
                pre, e_idx, proj = ep
                kind = (
                    "gate_up_proj"
                    if proj in ("gate_proj", "up_proj", "w1", "w3")
                    else "down_proj"
                )
                ckpt_key = resolve_ckpt(f"{pre}.{kind}") or resolve_ckpt(
                    f"{pre}.{kind}.weight"
                )
                if ckpt_key is not None and ckpt_key in fused_ckpt_set:
                    ckpt_pre = ckpt_key.rsplit(".", 1)[0]
                    lname = f"{ckpt_pre}.{e_idx}.{proj}.weight"
                    mod_info[mod_name] = (
                        lname,
                        entry_by_ckpt[ckpt_key],
                        mod.in_features,
                    )
                else:
                    ckpt2 = resolve_ckpt(full)
                    if ckpt2 is not None and ckpt2 in dense_ckpt_set:
                        mod_info[mod_name] = (
                            ckpt2,
                            entry_by_ckpt[ckpt2],
                            mod.in_features,
                        )
            else:
                ckpt2 = resolve_ckpt(full)
                if ckpt2 is not None and ckpt2 in dense_ckpt_set:
                    mod_info[mod_name] = (ckpt2, entry_by_ckpt[ckpt2], mod.in_features)

        module_to_device(layer, dev)
        layer.eval()

        # Pass A: collect layer L Hessians from closed-loop hidden[0..n-1] WITHOUT overwriting hidden yet.
        hess_by_lname, n_by_lname, lname_to_gid, leader_of = (
            _collect_layer_hessians_fp64(
                layer,
                mod_info,
                hidden,
                seq_kwargs,
                mask_by_type,
                pos_emb_per_seq,
                dev=dev,
                stager=stager,
                advance_hidden=(li == n_layers - 1),
                devs=list(ex.devices),
            )
        )

        sigmas_by_lname, layer_cov = apply_expert_hessian_fallback(
            hess_by_lname, min_tokens=expert_min_tokens
        )
        hess_by_lname.clear()

        layer_tables: list[TensorTableV5] = []
        layer_sources: dict[str, str] = {}
        layer_cs: dict[str, torch.Tensor | None] = {}
        layer_rot: dict[str, tuple[int, int]] = {}
        layer_ntoks: dict[str, int] = {}
        packed_sigmas: dict[str, dict[str, Any]] = {}
        diag_cache: dict[tuple[str, int], tuple[torch.Tensor, torch.Tensor | None]] = {}

        # Tabulate per-module SSE tables cleanly.
        for mname, (lname, entry, _k_dim) in mod_info.items():
            mod = layer.get_submodule(mname)
            w_f = mod.weight.detach().to(dev, torch.float32)
            r, k = w_f.shape
            gid = lname_to_gid[lname]
            lead = leader_of[gid]
            sig = sigmas_by_lname[lname]

            if lead not in packed_sigmas:
                packed_sigmas[lead] = _pack_upper_tri(sig)

            ri, ro = resolve_role_rot_v5(lname, rot_in=rot_in, rot_out=rot_out)
            layer_rot[lname] = (ri, ro)

            dkey = (gid, ri)
            if dkey not in diag_cache:
                sig_dev = sig.to(dev, torch.float32)
                cs16 = (
                    None
                    if (smooth <= 0 or is_moe_w13_name(lname))
                    else _smoothing_from_diag(sig_dev.diagonal(), smooth)
                )
                hs_orig = transform_sigma_v5(sig_dev, cs16, rot_in=ri)
                d = hs_orig.diagonal().clamp_min(0.0).clone()
                diag_cache[dkey] = (d, cs16)
                del sig_dev, hs_orig
            d, cs16 = diag_cache[dkey]
            if is_moe_w13_name(lname):
                cs16 = None

            wf = w_f * cs16.to(dev, torch.float32) if cs16 is not None else w_f
            w_rot = rot_1d(wf, tile=ri)
            if ro > 1:
                w_rot = rot_rows_1d(w_rot, tile=ro)

            is_p8 = lname in plain8_names
            cands = [8] if is_p8 else bits_list
            sses = torch.stack(
                [encode_rows_v5(w_rot, d, nb, codebook).sse for nb in cands]
            ).cpu()
            energy = float((d * (w_rot * w_rot)).sum().item())
            n_tok = n_by_lname.get(lname, 0)
            layer_tables.append(
                TensorTableV5(
                    name=lname,
                    shape=(r, k),
                    sse=sses,
                    candidates=cands,
                    energy=energy,
                    n_tokens=n_tok,
                    rot_in=ri,
                    rot_out=ro,
                    pinned_nbits=8 if is_p8 else None,
                    col_scale=cs16,
                )
            )
            layer_sources[lname] = entry.ckpt_key
            layer_cs[lname] = cs16
            layer_ntoks[lname] = n_tok
            del w_f, wf, w_rot

        # Pass B: closed-loop quantized forward into layer L+1 using live quantized weights!
        if li < n_layers - 1 and layer_tables:
            local_alloc = allocate_blocks_v5(layer_tables, target_bpw=target_bpw)
            lt = getattr(layer, "attention_type", None)
            override_mask = mask_by_type.get(lt) if lt is not None else None
            ldtype = _layer_activation_dtype(layer, hidden[0].dtype)
            with torch.no_grad():
                for mname, (lname, _entry, _k_dim) in mod_info.items():
                    mod = layer.get_submodule(mname)
                    ri, ro = layer_rot[lname]
                    bn = local_alloc.picks[lname]
                    wf = mod.weight.detach().to(dev, torch.float32)
                    cs16 = layer_cs[lname]
                    if cs16 is not None:
                        wf = wf * cs16.to(dev, torch.float32)
                    w_rot = rot_1d(wf, tile=ri)
                    if ro > 1:
                        w_rot = rot_rows_1d(w_rot, tile=ro)
                    d = diag_cache[(lname_to_gid[lname], ri)][0]
                    # Quick RTN-level preview matching local block bit allocation so routing
                    # decisions for layer L+1 reflect quantized activations accurately.
                    nb_exp = torch.repeat_interleave(
                        bn.to(torch.int64),
                        torch.tensor(
                            [
                                min(ROW_GROUP_V5, wf.shape[0] - g * ROW_GROUP_V5)
                                for g in range(bn.numel())
                            ],
                            dtype=torch.int64,
                        ),
                    )
                    pieces = []
                    for nb in sorted(set(nb_exp.tolist())):
                        rows = (nb_exp == nb).nonzero().flatten().to(dev)
                        enc = encode_rows_v5(w_rot[rows], d, nb, codebook)
                        pieces.append((rows, enc.codes, enc.row_scale))
                    qt_tmp = assemble_v5(
                        pieces,
                        bn,
                        wf.shape[0],
                        wf.shape[1],
                        codebook=codebook,
                        rot_in=ri,
                        rot_out=ro,
                        col_scale=cs16,
                    )
                    mod.weight.data.copy_(
                        dequantize_v5(qt_tmp, dev).to(mod.weight.dtype)
                    )
                    del wf, w_rot, qt_tmp

                from .qad_v5 import _frozen_qad_fastpaths

                with _frozen_qad_fastpaths(layer):
                    for bi in range(len(hidden)):
                        h_in = stager.to_device(hidden[bi], dev, ldtype)
                        kw = _move_obj(seq_kwargs[bi], dev)
                        if override_mask is not None:
                            kw["attention_mask"] = _move_obj(override_mask, dev)
                        if lt is not None and lt in pos_emb_per_seq[bi]:
                            kw["position_embeddings"] = _move_obj(
                                pos_emb_per_seq[bi][lt], dev
                            )
                        out = layer(h_in, **kw)
                        out_t = out[0] if isinstance(out, tuple) else out
                        hidden[bi] = stager.to_host(out_t.detach())
                        del h_in, kw, out, out_t

        ldir.mkdir(parents=True, exist_ok=True)
        atomic_torch_save(packed_sigmas, ldir / "sigma.pt")
        atomic_torch_save(
            {
                "tables": layer_tables,
                "logical_to_source": layer_sources,
                "col_scales": layer_cs,
                "rot_map": layer_rot,
                "n_toks_map": layer_ntoks,
                "leader_of": {ln: leader_of[g] for ln, g in lname_to_gid.items()},
            },
            ldir / "tables.pt",
        )
        atomic_json(meta_path, {"fp": fp, "coverage": layer_cov, "unfused": n_unfused})

        tables.extend(layer_tables)
        logical_to_source.update(layer_sources)
        col_scales.update(layer_cs)
        rot_map.update(layer_rot)
        n_toks_map.update(layer_ntoks)
        leader_by_layer[li] = {ln: leader_of[g] for ln, g in lname_to_gid.items()}
        coverage_summary["total_experts"] += int(layer_cov["total_experts"])
        coverage_summary["zero_token_experts"] += int(layer_cov["zero_token_experts"])
        coverage_summary["fallback_experts"] += int(layer_cov["fallback_experts"])
        coverage_summary["layers"][str(li)] = {
            k: v for k, v in layer_cov.items() if k != "by_group"
        }

        release_module_to_meta(layer)
        open_handles.clear()
        del sigmas_by_lname, packed_sigmas, diag_cache
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        gc.collect()
        log(
            f"[streaming v5 phase1] layer {li:02d}/{n_layers - 1}: "
            f"{len(layer_tables)} tensors in {time.time() - t_layer:.1f}s "
            f"(experts={layer_cov['total_experts']}, fallback={layer_cov['fallback_experts']}, "
            f"zero={layer_cov['zero_token_experts']})"
        )

    extra_dense = [e for e in dense_entries if e.layer_idx is None]
    if extra_dense:
        etbls, esrc, ecs, erot, entoks, _ = _tabulate_datafree_v5(
            src,
            extra_dense,
            [],
            bits,
            codebook,
            rot_in,
            rot_out,
            plain8_names,
            ex,
            log=log,
        )
        tables.extend(etbls)
        logical_to_source.update(esrc)
        col_scales.update(ecs)
        rot_map.update(erot)
        n_toks_map.update(entoks)

    return (
        tables,
        logical_to_source,
        col_scales,
        rot_map,
        n_toks_map,
        leader_by_layer,
        coverage_summary,
    )


def _encode_layer_worker_v5(
    *,
    src: Path,
    workdir: Path,
    layer_id: int | None,
    dense_entries: list[_SourceEntry],
    fused_entries: list[_SourceEntry],
    picks_map: dict[str, torch.Tensor],
    col_scales: dict[str, torch.Tensor | None],
    rot_map: dict[str, tuple[int, int]],
    n_toks_map: dict[str, int],
    leader_map: dict[str, str],
    codebook: str,
    damp_override: float | None,
    act_order: bool,
    refine_passes: int,
    post_gptq_col_scale: bool,
    expert_min_tokens: int,
    moe_layout: str,
    calibrated: bool,
    dev: torch.device,
    fp: str,
    cleanup_sigma: bool = True,
    log=print,
) -> dict[str, Any]:
    enc_dir = workdir / "encoded"
    enc_dir.mkdir(parents=True, exist_ok=True)
    tag = f"layer_{layer_id:03d}" if layer_id is not None else "non_layer"
    out_st = enc_dir / f"{tag}.safetensors"
    out_meta = enc_dir / f"{tag}.json"
    if out_st.is_file() and out_meta.is_file():
        meta = _read_json(out_meta)
        if meta.get("fp") == fp:
            return meta

    activate(dev)
    stager = PinnedWindow()
    sigma_path = (
        workdir / "streaming" / f"layer_{layer_id:03d}" / "sigma.pt"
        if layer_id is not None
        else None
    )
    sigma_blob = (
        torch.load(sigma_path, map_location="cpu", weights_only=True)
        if (calibrated and sigma_path is not None and sigma_path.is_file())
        else {}
    )
    factors: dict[
        tuple[str, bytes | None, int, float],
        tuple[
            torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None
        ],
    ] = {}

    def get_factor(lname: str, k: int, cs16: torch.Tensor | None, ri: int):
        is_cold = expert_parts(lname) is not None and int(
            n_toks_map.get(lname, 0)
        ) < cold_expert_threshold_v5(k, expert_min_tokens)
        if not calibrated or lname not in leader_map:
            return torch.ones(k, dtype=torch.float32, device=dev), None, None, None
        eff_damp = (
            damping_for_name_v5(lname)
            if damp_override is None
            else float(damp_override)
        )
        lead = leader_map[lname]
        if is_cold:
            sig = stager.to_device(
                _unpack_upper_tri(sigma_blob[lead]), dev, torch.float32
            )
            hs_orig = transform_sigma_v5(sig, cs16, rot_in=ri)
            d = hs_orig.diagonal().clamp_min(0.0).clone()
            del sig, hs_orig
            return d, None, None, None
        cs_key = None if cs16 is None else cs16.cpu().numpy().tobytes()
        fk = (lead, cs_key, ri, eff_damp)
        if fk not in factors:
            sig = stager.to_device(
                _unpack_upper_tri(sigma_blob[lead]), dev, torch.float32
            )
            hs_orig = transform_sigma_v5(sig, cs16, rot_in=ri)
            d = hs_orig.diagonal().clamp_min(0.0).clone()
            perm = torch.argsort(d, descending=True) if act_order else None
            hs_perm = hs_orig[perm][:, perm] if perm is not None else hs_orig
            u = inverse_factor(hs_perm, damp=eff_damp)
            factors[fk] = (d, u, perm, hs_orig)
            del sig, hs_perm
        return factors[fk]

    def expand_bn(bn: torch.Tensor, r: int) -> torch.Tensor:
        counts = torch.tensor(
            [min(ROW_GROUP_V5, r - g * ROW_GROUP_V5) for g in range(bn.numel())],
            dtype=torch.int64,
        )
        return torch.repeat_interleave(bn.to(torch.int64), counts).to(torch.uint8)

    def encode_single(
        w: torch.Tensor,
        bn: torch.Tensor,
        lname: str,
        cs16: torch.Tensor | None,
    ) -> HI2V5Tensor:
        r, k = w.shape
        ri, ro = rot_map[lname]
        if is_moe_w13_name(lname):
            cs16 = None
        d, u, perm, hs_ref = get_factor(lname, k, cs16, ri)
        wf = w * cs16.to(dev, torch.float32) if cs16 is not None else w
        w_rot = rot_1d(wf, tile=ri)
        if ro > 1:
            w_rot = rot_rows_1d(w_rot, tile=ro)
        row_nbits = expand_bn(bn, r)
        widths = sorted(set(row_nbits.tolist()))
        pieces = []
        cs_out = cs16
        if u is not None:
            enc = encode_rows_v5_gptq_mixed(
                w_rot,
                d,
                u,
                row_nbits,
                codebook=codebook,
                perm=perm,
                refine_passes=refine_passes,
                hs=hs_ref,
                stability_guard=True,
            )
            if (
                post_gptq_col_scale
                and not is_moe_w13_name(lname)
                and (lead := leader_map.get(lname)) is not None
                and lead in sigma_blob
            ):
                sig_raw = stager.to_device(
                    _unpack_upper_tri(sigma_blob[lead]), dev, torch.float32
                )
                cs_out = fit_post_gptq_col_scale_v5(
                    w,
                    enc.codes,
                    enc.row_scale,
                    row_nbits,
                    sig_raw,
                    codebook=codebook,
                    col_scale=cs16,
                    rot_in=ri,
                    rot_out=ro,
                )
                del sig_raw
            for nb in widths:
                rows = (row_nbits == nb).nonzero().flatten()
                rows_d = rows.to(enc.codes.device)
                c_part = enc.codes[rows_d]
                pieces.append(
                    (
                        rows,
                        c_part.to(torch.int8) if nb == 8 else c_part.to(torch.uint8),
                        enc.row_scale[rows_d],
                    )
                )
        else:
            for nb in widths:
                rows = (row_nbits == nb).nonzero().flatten()
                enc = encode_rows_v5(w_rot[rows.to(dev)], d, nb, codebook)
                pieces.append((rows, enc.codes, enc.row_scale))
        return assemble_v5(
            pieces,
            block_nbits=bn,
            r=r,
            k=k,
            codebook=codebook,
            rot_in=ri,
            rot_out=ro,
            col_scale=cs_out,
            stager=stager,
        )

    layer_tensors: dict[str, torch.Tensor] = {}
    q_count = 0
    q_bytes = 0
    q_weights = 0
    modeled_sum = 0.0
    total_rows = 0
    nb_counts: dict[int, int] = {}
    groups_used: set[str] = set()

    def record_qt(qt: HI2V5Tensor) -> None:
        nonlocal q_count, q_bytes, q_weights, modeled_sum, total_rows
        q_count += 1
        r_q, k_q = qt.shape
        nw = r_q * k_q
        q_weights += nw
        q_bytes += tensor_nbytes_v5(qt)
        modeled_sum += tensor_bpw_v5(qt) * nw
        total_rows += r_q
        for g in range(qt.block_nbits.numel()):
            nb = int(qt.block_nbits[g])
            br = min(ROW_GROUP_V5, r_q - g * ROW_GROUP_V5)
            nb_counts[nb] = nb_counts.get(nb, 0) + br

    with ExitStack() as es:
        files: dict[str, Any] = {}

        def get_f(sh: str):
            f = files.get(sh)
            if f is None:
                f = files[sh] = es.enter_context(open_source(src, sh))
            return f

        # Group calibrated dense siblings under shared Hessian + damping + rot_in.
        if calibrated:
            dense_groups: dict[
                tuple[str, bytes | None, int, int, int, float],
                list[tuple[_SourceEntry, str]],
            ] = {}
            dense_ungrouped: list[tuple[_SourceEntry, str]] = []
            for entry in sorted(dense_entries, key=lambda e: e.ckpt_key):
                lname = (
                    entry.ckpt_key
                    if entry.ckpt_key.endswith(".weight")
                    else f"{entry.ckpt_key}.weight"
                )
                if lname in leader_map:
                    ri, ro = rot_map[lname]
                    eff_d = (
                        damping_for_name_v5(lname)
                        if damp_override is None
                        else float(damp_override)
                    )
                    cs16_e = None if is_moe_w13_name(lname) else col_scales.get(lname)
                    cs_key = None if cs16_e is None else cs16_e.cpu().numpy().tobytes()
                    dense_groups.setdefault(
                        (leader_map[lname], cs_key, entry.shape[1], ri, ro, eff_d), []
                    ).append((entry, lname))
                else:
                    dense_ungrouped.append((entry, lname))

            for group_items in dense_groups.values():
                if len(group_items) == 1:
                    entry, lname = group_items[0]
                    w = (
                        get_f(entry.shard)
                        .get_tensor(entry.ckpt_key)
                        .to(dev, torch.float32)
                    )
                    qt = encode_single(
                        w, picks_map[lname], lname, col_scales.get(lname)
                    )
                    record_qt(qt)
                    layer_tensors.update(
                        to_tensors_v5(qt, entry.ckpt_key.removesuffix(".weight"))
                    )
                    del w
                    continue

                first_entry, first_lname = group_items[0]
                cs16 = (
                    None
                    if is_moe_w13_name(first_lname)
                    else col_scales.get(first_lname)
                )
                ri, ro = rot_map[first_lname]
                k_dim = first_entry.shape[1]
                d, u, perm, hs_ref = get_factor(first_lname, k_dim, cs16, ri)
                if u is None:
                    for entry, lname in group_items:
                        w = (
                            get_f(entry.shard)
                            .get_tensor(entry.ckpt_key)
                            .to(dev, torch.float32)
                        )
                        qt = encode_single(w, picks_map[lname], lname, cs16)
                        record_qt(qt)
                        layer_tensors.update(
                            to_tensors_v5(qt, entry.ckpt_key.removesuffix(".weight"))
                        )
                        del w
                    continue

                w_raw_list: list[torch.Tensor] = []
                w_rot_list: list[torch.Tensor] = []
                nb_list: list[torch.Tensor] = []
                bn_list: list[torch.Tensor] = []
                cs_dev = cs16.to(dev, torch.float32) if cs16 is not None else None
                for entry, lname in group_items:
                    w = (
                        get_f(entry.shard)
                        .get_tensor(entry.ckpt_key)
                        .to(dev, torch.float32)
                    )
                    wf = w * cs_dev if cs_dev is not None else w
                    wr = rot_1d(wf, tile=ri)
                    if ro > 1:
                        wr = rot_rows_1d(wr, tile=ro)
                    w_raw_list.append(w)
                    w_rot_list.append(wr)
                    bn_e = picks_map[lname]
                    bn_list.append(bn_e)
                    nb_list.append(expand_bn(bn_e, w.shape[0]))
                enc = encode_rows_v5_gptq_mixed(
                    torch.cat(w_rot_list, dim=0),
                    d,
                    u,
                    torch.cat(nb_list, dim=0),
                    codebook=codebook,
                    perm=perm,
                    refine_passes=refine_passes,
                    hs=hs_ref,
                    stability_guard=True,
                )
                del w_rot_list, cs_dev
                lead = leader_map[first_lname]
                sig_raw = (
                    stager.to_device(
                        _unpack_upper_tri(sigma_blob[lead]), dev, torch.float32
                    )
                    if (
                        post_gptq_col_scale
                        and lead in sigma_blob
                        and any(not is_moe_w13_name(ln) for _, ln in group_items)
                    )
                    else None
                )
                row_off = 0
                for (entry, lname), w, row_nbits, bn_e in zip(
                    group_items, w_raw_list, nb_list, bn_list
                ):
                    r_m = row_nbits.numel()
                    c_part = enc.codes[row_off : row_off + r_m]
                    sc_part = enc.row_scale[row_off : row_off + r_m]
                    row_off += r_m
                    cs_out = cs16
                    if (
                        sig_raw is not None
                        and post_gptq_col_scale
                        and not is_moe_w13_name(lname)
                    ):
                        cs_out = fit_post_gptq_col_scale_v5(
                            w,
                            c_part,
                            sc_part,
                            row_nbits,
                            sig_raw,
                            codebook=codebook,
                            col_scale=cs16,
                            rot_in=ri,
                            rot_out=ro,
                        )
                    pieces = []
                    for nb in sorted(set(row_nbits.tolist())):
                        rows = (row_nbits == nb).nonzero().flatten()
                        rows_d = rows.to(c_part.device)
                        c_sl = c_part[rows_d]
                        pieces.append(
                            (
                                rows,
                                c_sl.to(torch.int8)
                                if nb == 8
                                else c_sl.to(torch.uint8),
                                sc_part[rows_d],
                            )
                        )
                    qt = assemble_v5(
                        pieces,
                        block_nbits=bn_e,
                        r=w.shape[0],
                        k=k_dim,
                        codebook=codebook,
                        rot_in=ri,
                        rot_out=ro,
                        col_scale=cs_out,
                        stager=stager,
                    )
                    record_qt(qt)
                    layer_tensors.update(
                        to_tensors_v5(qt, entry.ckpt_key.removesuffix(".weight"))
                    )
                del sig_raw, w_raw_list, enc
        else:
            dense_ungrouped = [
                (
                    entry,
                    entry.ckpt_key
                    if entry.ckpt_key.endswith(".weight")
                    else f"{entry.ckpt_key}.weight",
                )
                for entry in sorted(dense_entries, key=lambda e: e.ckpt_key)
            ]

        for entry, lname in dense_ungrouped:
            w = get_f(entry.shard).get_tensor(entry.ckpt_key).to(dev, torch.float32)
            qt = encode_single(w, picks_map[lname], lname, col_scales.get(lname))
            record_qt(qt)
            layer_tensors.update(
                to_tensors_v5(qt, entry.ckpt_key.removesuffix(".weight"))
            )
            del w

        # Encode fused 3-D MoE expert tensors.
        fused_by_pre: dict[str, dict[str, _SourceEntry]] = {}
        for entry in fused_entries:
            parts = fused_expert_parts(entry.ckpt_key)
            assert parts is not None
            fused_by_pre.setdefault(parts[0], {})[parts[1]] = entry

        expert_chunk = 32
        for pre, kinds in sorted(fused_by_pre.items()):
            for kind, entry in sorted(kinds.items()):
                e_cnt = entry.shape[0]
                k = entry.shape[2]
                sl = get_f(entry.shard).get_slice(entry.ckpt_key)
                if kind == "gate_up_proj":
                    inter = entry.shape[1] // 2
                    members_gu: list[list[HI2V5Tensor]] = [[] for _ in range(e_cnt)]
                    ri_gu, ro_gu = rot_map[f"{pre}.0.gate_proj.weight"]
                    for e0 in range(0, e_cnt, expert_chunk):
                        e1 = min(e_cnt, e0 + expert_chunk)
                        w_blk = sl[e0:e1].to(dev, torch.float32)
                        # Batch warm experts that have Hessians; RTN fallback for cold experts.
                        warm_idx: list[int] = []
                        cold_idx: list[int] = []
                        for idx_l, e in enumerate(range(e0, e1)):
                            gname = f"{pre}.{e}.gate_proj.weight"
                            uname = f"{pre}.{e}.up_proj.weight"
                            d_e, u_e, p_e, hs_e = get_factor(gname, k, None, ri_gu)
                            if u_e is not None:
                                warm_idx.append(idx_l)
                            else:
                                cold_idx.append(idx_l)
                        if warm_idx:
                            w_rot_l, d_l, u_l, p_l, hs_l, nb_l, bn_l = (
                                [],
                                [],
                                [],
                                [],
                                [],
                                [],
                                [],
                            )
                            for idx_l in warm_idx:
                                e = e0 + idx_l
                                gname = f"{pre}.{e}.gate_proj.weight"
                                uname = f"{pre}.{e}.up_proj.weight"
                                d_e, u_e, p_e, hs_e = get_factor(gname, k, None, ri_gu)
                                assert u_e is not None
                                w_rot_l.append(rot_1d(w_blk[idx_l], tile=ri_gu))
                                d_l.append(d_e)
                                u_l.append(u_e)
                                p_l.append(p_e)
                                hs_l.append(hs_e)
                                bng = picks_map[gname]
                                bnu = picks_map[uname]
                                bn_l.append((bng, bnu))
                                nb_l.append(
                                    torch.cat(
                                        [expand_bn(bng, inter), expand_bn(bnu, inter)]
                                    )
                                )
                            enc_b = encode_rows_v5_gptq_batched(
                                torch.stack(w_rot_l),
                                torch.stack(d_l),
                                torch.stack(u_l),
                                torch.stack(nb_l),
                                codebook=codebook,
                                perm=torch.stack(p_l)
                                if all(p is not None for p in p_l)
                                else None,
                                refine_passes=refine_passes,
                                hs=torch.stack(hs_l)
                                if all(h is not None for h in hs_l)
                                else None,
                                stability_guard=True,
                            )
                            for wi, idx_l in enumerate(warm_idx):
                                e = e0 + idx_l
                                bng, bnu = bn_l[wi]
                                nb_cpu = nb_l[wi]
                                for sl_r, bn_p in (
                                    (slice(0, inter), bng),
                                    (slice(inter, 2 * inter), bnu),
                                ):
                                    nb_slice = nb_cpu[sl_r]
                                    c_p = enc_b.codes[wi, sl_r]
                                    s_p = enc_b.row_scale[wi, sl_r]
                                    pieces = []
                                    for nb_val in sorted(set(nb_slice.tolist())):
                                        rows = (nb_slice == nb_val).nonzero().flatten()
                                        rows_d = rows.to(dev)
                                        c_sub = c_p[rows_d]
                                        pieces.append(
                                            (
                                                rows,
                                                c_sub.to(torch.int8)
                                                if nb_val == 8
                                                else c_sub.to(torch.uint8),
                                                s_p[rows_d],
                                            )
                                        )
                                    qt = assemble_v5(
                                        pieces,
                                        block_nbits=bn_p,
                                        r=inter,
                                        k=k,
                                        codebook=codebook,
                                        rot_in=ri_gu,
                                        rot_out=1,
                                        col_scale=None,
                                        stager=stager,
                                    )
                                    record_qt(qt)
                                    members_gu[e].append(qt)
                        for idx_l in cold_idx:
                            e = e0 + idx_l
                            gname = f"{pre}.{e}.gate_proj.weight"
                            uname = f"{pre}.{e}.up_proj.weight"
                            for sl_r, lname_p in (
                                (slice(0, inter), gname),
                                (slice(inter, 2 * inter), uname),
                            ):
                                qt = encode_single(
                                    w_blk[idx_l, sl_r],
                                    picks_map[lname_p],
                                    lname_p,
                                    None,
                                )
                                record_qt(qt)
                                members_gu[e].append(qt)
                        del w_blk
                    if moe_layout == "stacked":
                        groups_used.add("gate_up")
                        st_dict = build_stack_v5(members_gu)
                        for fld, val in st_dict.items():
                            layer_tensors[f"{pre}.gate_up.{TENSOR_PREFIX_V5}{fld}"] = (
                                val
                            )
                    else:
                        for e, parts_l in enumerate(members_gu):
                            for pname, qt in zip(GROUPS_V5["gate_up"], parts_l):
                                layer_tensors.update(
                                    to_tensors_v5(qt, f"{pre}.{e}.{pname}")
                                )
                    del members_gu
                else:
                    rows = entry.shape[1]
                    members_dn: list[list[HI2V5Tensor]] = [[] for _ in range(e_cnt)]
                    ri_dn, ro_dn = rot_map[f"{pre}.0.down_proj.weight"]
                    for e0 in range(0, e_cnt, expert_chunk):
                        e1 = min(e_cnt, e0 + expert_chunk)
                        w_blk = sl[e0:e1].to(dev, torch.float32)
                        warm_idx_dn: list[int] = []
                        cold_idx_dn: list[int] = []
                        for idx_l, e in enumerate(range(e0, e1)):
                            dname = f"{pre}.{e}.down_proj.weight"
                            cs_d = col_scales.get(dname)
                            _d_e, u_e, _p_e, _hs_e = get_factor(dname, k, cs_d, ri_dn)
                            if u_e is not None:
                                warm_idx_dn.append(idx_l)
                            else:
                                cold_idx_dn.append(idx_l)
                        if warm_idx_dn:
                            w_rot_l, d_l, u_l, p_l, hs_l, nb_l, bn_l, cs_l = (
                                [],
                                [],
                                [],
                                [],
                                [],
                                [],
                                [],
                                [],
                            )
                            for idx_l in warm_idx_dn:
                                e = e0 + idx_l
                                dname = f"{pre}.{e}.down_proj.weight"
                                cs_d = col_scales.get(dname)
                                d_e, u_e, p_e, hs_e = get_factor(dname, k, cs_d, ri_dn)
                                assert u_e is not None
                                wf = (
                                    w_blk[idx_l] * cs_d.to(dev, torch.float32)
                                    if cs_d is not None
                                    else w_blk[idx_l]
                                )
                                wr = rot_1d(wf, tile=ri_dn)
                                if ro_dn > 1:
                                    wr = rot_rows_1d(wr, tile=ro_dn)
                                w_rot_l.append(wr)
                                d_l.append(d_e)
                                u_l.append(u_e)
                                p_l.append(p_e)
                                hs_l.append(hs_e)
                                bnd = picks_map[dname]
                                bn_l.append(bnd)
                                nb_l.append(expand_bn(bnd, rows))
                                cs_l.append(cs_d)
                            enc_b = encode_rows_v5_gptq_batched(
                                torch.stack(w_rot_l),
                                torch.stack(d_l),
                                torch.stack(u_l),
                                torch.stack(nb_l),
                                codebook=codebook,
                                perm=torch.stack(p_l)
                                if all(p is not None for p in p_l)
                                else None,
                                refine_passes=refine_passes,
                                hs=torch.stack(hs_l)
                                if all(h is not None for h in hs_l)
                                else None,
                                stability_guard=True,
                            )
                            for wi, idx_l in enumerate(warm_idx_dn):
                                e = e0 + idx_l
                                dname = f"{pre}.{e}.down_proj.weight"
                                bnd = bn_l[wi]
                                nb_cpu = nb_l[wi]
                                c_p = enc_b.codes[wi]
                                s_p = enc_b.row_scale[wi]
                                cs_out = cs_l[wi]
                                if (
                                    post_gptq_col_scale
                                    and (lead := leader_map.get(dname)) is not None
                                    and lead in sigma_blob
                                ):
                                    sig_raw = stager.to_device(
                                        _unpack_upper_tri(sigma_blob[lead]),
                                        dev,
                                        torch.float32,
                                    )
                                    cs_out = fit_post_gptq_col_scale_v5(
                                        w_blk[idx_l],
                                        c_p,
                                        s_p,
                                        nb_cpu,
                                        sig_raw,
                                        codebook=codebook,
                                        col_scale=cs_l[wi],
                                        rot_in=ri_dn,
                                        rot_out=ro_dn,
                                    )
                                    del sig_raw
                                pieces = []
                                for nb_val in sorted(set(nb_cpu.tolist())):
                                    r_sel = (nb_cpu == nb_val).nonzero().flatten()
                                    r_sel_d = r_sel.to(dev)
                                    c_sub = c_p[r_sel_d]
                                    pieces.append(
                                        (
                                            r_sel,
                                            c_sub.to(torch.int8)
                                            if nb_val == 8
                                            else c_sub.to(torch.uint8),
                                            s_p[r_sel_d],
                                        )
                                    )
                                qt = assemble_v5(
                                    pieces,
                                    block_nbits=bnd,
                                    r=rows,
                                    k=k,
                                    codebook=codebook,
                                    rot_in=ri_dn,
                                    rot_out=ro_dn,
                                    col_scale=cs_out,
                                    stager=stager,
                                )
                                record_qt(qt)
                                members_dn[e].append(qt)
                        for idx_l in cold_idx_dn:
                            e = e0 + idx_l
                            dname = f"{pre}.{e}.down_proj.weight"
                            qt = encode_single(
                                w_blk[idx_l],
                                picks_map[dname],
                                dname,
                                col_scales.get(dname),
                            )
                            record_qt(qt)
                            members_dn[e].append(qt)
                        del w_blk
                    if moe_layout == "stacked":
                        groups_used.add("down")
                        # Normalize mixed col_scale presence cleanly before build_stack_v5.
                        if any(m[0].col_scale is not None for m in members_dn):
                            for m in members_dn:
                                if m[0].col_scale is None:
                                    m[0].col_scale = torch.ones(k, dtype=torch.float16)
                        st_dict = build_stack_v5(members_dn)
                        for fld, val in st_dict.items():
                            layer_tensors[f"{pre}.down.{TENSOR_PREFIX_V5}{fld}"] = val
                    else:
                        for e, parts_l in enumerate(members_dn):
                            layer_tensors.update(
                                to_tensors_v5(parts_l[0], f"{pre}.{e}.down_proj")
                            )
                    del members_dn

    tmp_st = out_st.with_suffix(".safetensors.tmp")
    save_file(
        layer_tensors,
        str(tmp_st),
        metadata={"format": "pt", "hi2_version": FORMAT_VERSION_V50},
    )
    os.replace(tmp_st, out_st)

    meta = {
        "fp": fp,
        "dir": str(enc_dir),
        "file": out_st.name,
        "quantized_layers": q_count,
        "quant_bytes": q_bytes,
        "quant_weights": q_weights,
        "modeled_sum": modeled_sum,
        "total_rows": total_rows,
        "nb_counts": {str(k_b): v for k_b, v in sorted(nb_counts.items())},
        "groups_used": sorted(groups_used),
    }
    atomic_json(out_meta, meta)
    if cleanup_sigma and sigma_path is not None and sigma_path.is_file():
        sigma_path.unlink(missing_ok=True)
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    gc.collect()
    log(
        f"[streaming v5 phase2] {tag}: {q_count} linear(s), "
        f"avg_bpw={(q_bytes * 8.0 / max(q_weights, 1)):.3f} (dev={dev})"
    )
    return meta


def _export_sharded_checkpoint_v5(
    *,
    src: Path,
    dst: Path,
    wmap: dict[str, str],
    replaced_keys: set[str],
    layer_meta_by_tag: dict[str, dict[str, Any]],
    layer_of_ckpt: dict[str, int | None],
    workdir: Path,
    max_shard_bytes: int,
    config_payload: dict[str, Any],
    dense_dtype: str = "preserve",
    hardlink_untouched: bool = True,
    row_table_quant: str = "none",
    row_table_re: re.Pattern | None = None,
    row_table_bits: int = 4,
    devices: list[str] | tuple[str, ...] = ("cpu",),
    log=print,
) -> tuple[dict[str, str], int, int, int, dict[str, Any] | None]:
    """Assemble sharded ``hi2v5`` safetensors on disk with streamed row-table quantization."""
    enc_dir = workdir / "encoded"
    shards = sorted(set(wmap.values()))
    keys_by_shard: dict[str, list[str]] = {sh: [] for sh in shards}
    for k, sh in sorted(wmap.items()):
        keys_by_shard[sh].append(k)

    attach_shard: dict[str, str] = {}
    for ck_key, li in sorted(layer_of_ckpt.items()):
        tag = f"layer_{li:03d}" if li is not None else "non_layer"
        attach_shard.setdefault(tag, wmap[ck_key])

    for stale in dst.glob(".pending-shard-*.safetensors*"):
        stale.unlink(missing_ok=True)

    pending_shards: list[tuple[Path, dict[str, int]]] = []
    emitted_tags: set[str] = set()
    non_quant_count = 0
    total_tensor_bytes = 0
    buf: dict[str, torch.Tensor] = {}
    buf_bytes = 0
    mark = f".{TENSOR_PREFIX_V5}"

    def flush_buf() -> None:
        nonlocal buf_bytes
        if not buf:
            return
        part_path = dst / f".pending-shard-{len(pending_shards):05d}.safetensors"
        tmp_path = dst / f".pending-shard-{len(pending_shards):05d}.safetensors.tmp"
        save_file(
            buf,
            str(tmp_path),
            metadata={"format": "pt", "hi2_version": FORMAT_VERSION_V50},
        )
        os.replace(tmp_path, part_path)
        sizes = {k: int(v.numel() * v.element_size()) for k, v in buf.items()}
        pending_shards.append((part_path, sizes))
        buf.clear()
        buf_bytes = 0

    def add_group(tensors: dict[str, torch.Tensor]) -> None:
        nonlocal buf_bytes, total_tensor_bytes
        if not tensors:
            return
        nb = sum(int(t.numel() * t.element_size()) for t in tensors.values())
        if buf and buf_bytes + nb > max_shard_bytes:
            flush_buf()
        for name, tensor in tensors.items():
            buf[name] = tensor
        buf_bytes += nb
        total_tensor_bytes += nb
        if buf_bytes >= max_shard_bytes:
            flush_buf()

    def add_tensor(name: str, tensor: torch.Tensor) -> None:
        add_group({name: tensor})

    def emit_encoded_file(st_file: Path) -> None:
        with safe_open(st_file, framework="pt", device="cpu") as ef:
            groups: dict[str, list[str]] = {}
            for k in sorted(ef.keys()):  # noqa: SIM118
                base = k.rsplit(mark, 1)[0] if mark in k else k
                groups.setdefault(base, []).append(k)
            for base in sorted(groups):
                grp = {k: ef.get_tensor(k) for k in groups[base]}
                add_group(grp)
                grp.clear()

    def is_rt_candidate(k: str, shape: tuple[int, ...], dt_str: str) -> bool:
        return (
            row_table_quant != "none"
            and row_table_re is not None
            and row_table_re.search(k) is not None
            and len(shape) == 2
            and dt_str in ("BF16", "F16", "F32")
        )

    rt_metrics: list[dict[str, Any]] = []
    rt_dev = Executor(",".join(devices) if devices else "cpu").primary

    for sh in shards:
        sh_keys = keys_by_shard[sh]
        tags_here = sorted(
            tag
            for tag, t_sh in attach_shard.items()
            if t_sh == sh and tag not in emitted_tags
        )
        has_replaced = any(k in replaced_keys for k in sh_keys)
        if not has_replaced and not tags_here:
            needs_cast = False
            rt_keys_here: list[str] = []
            sizes: dict[str, int] = {}
            with open_source(src, sh) as f:
                for k in sh_keys:
                    sl = f.get_slice(k)
                    shape = tuple(int(d) for d in sl.get_shape())
                    dt_str = str(sl.get_dtype())
                    if is_rt_candidate(k, shape, dt_str):
                        rt_keys_here.append(k)
                    elif dense_dtype == "float16" and dt_str == "BF16":
                        needs_cast = True
                        break
                    sz = 1
                    for dim in shape:
                        sz *= dim
                    sz *= _DTYPE_BYTES.get(dt_str, 1)
                    sizes[k] = sz
            if not needs_cast and not rt_keys_here:
                part_path = (
                    dst / f".pending-shard-{len(pending_shards):05d}.safetensors"
                )
                tmp_path = (
                    dst / f".pending-shard-{len(pending_shards):05d}.safetensors.tmp"
                )
                with suppress(FileNotFoundError):
                    tmp_path.unlink()
                linked = False
                src_shard = (src / sh).resolve()
                if hardlink_untouched:
                    try:
                        os.link(src_shard, tmp_path)
                        linked = True
                    except OSError:
                        linked = False
                if not linked:
                    shutil.copy2(src_shard, tmp_path)
                os.replace(tmp_path, part_path)
                total_tensor_bytes += sum(sizes.values())
                non_quant_count += len(sh_keys)
                pending_shards.append((part_path, sizes))
                continue

        src_shard = (src / sh).resolve()
        with open_source(src, sh) as f:
            for k in sh_keys:
                if k in replaced_keys:
                    continue
                sl = f.get_slice(k)
                shape = tuple(int(d) for d in sl.get_shape())
                dt_str = str(sl.get_dtype())
                if is_rt_candidate(k, shape, dt_str):
                    rt_tensors, m = quantize_row_table_stream_v5(
                        src_shard,
                        k,
                        mode=row_table_quant,
                        nbits=row_table_bits,
                        device=rt_dev,
                    )
                    rt_metrics.append(m)
                    add_group(rt_tensors)
                    continue
                t = f.get_tensor(k)
                if dense_dtype == "float16" and t.dtype == torch.bfloat16:
                    t = t.to(torch.float16)
                add_tensor(k, t)
                non_quant_count += 1

        for tag in tags_here:
            emitted_tags.add(tag)
            st_dir = Path(layer_meta_by_tag[tag].get("dir", enc_dir))
            st_file = st_dir / layer_meta_by_tag[tag]["file"]
            emit_encoded_file(st_file)

    for tag in sorted(set(layer_meta_by_tag) - emitted_tags):
        st_dir = Path(layer_meta_by_tag[tag].get("dir", enc_dir))
        st_file = st_dir / layer_meta_by_tag[tag]["file"]
        emit_encoded_file(st_file)
    flush_buf()

    for old in dst.glob("model*.safetensors"):
        if not old.name.startswith(".pending-shard-"):
            old.unlink(missing_ok=True)

    total_shards = len(pending_shards)
    weight_map_out: dict[str, str] = {}
    dst_bytes = 0
    if total_shards == 1:
        part_path, sizes = pending_shards[0]
        final_name = "model.safetensors"
        os.replace(part_path, dst / final_name)
        dst_bytes += (dst / final_name).stat().st_size
        for k in sizes:
            weight_map_out[k] = final_name
        idx_file = dst / "model.safetensors.index.json"
        if idx_file.exists():
            idx_file.unlink()
    else:
        for idx_i, (part_path, sizes) in enumerate(pending_shards, start=1):
            final_name = f"model-{idx_i:05d}-of-{total_shards:05d}.safetensors"
            os.replace(part_path, dst / final_name)
            dst_bytes += (dst / final_name).stat().st_size
            for k in sizes:
                weight_map_out[k] = final_name
        atomic_json(
            dst / "model.safetensors.index.json",
            {
                "metadata": {"total_size": total_tensor_bytes},
                "weight_map": weight_map_out,
            },
        )

    _copy_auxiliary_files(src, dst)
    if dense_dtype == "float16":
        _set_config_fp16(config_payload)
    rt_summary = None
    if row_table_quant != "none" and rt_metrics:
        rt_summary = {
            "mode": row_table_quant,
            "tables": len(rt_metrics),
            "total_bytes": sum(m["bytes"] for m in rt_metrics),
            "max_nmse": max(m["nmse"] for m in rt_metrics),
            "min_cosine": min(m["min_cosine"] for m in rt_metrics),
            "per_table": rt_metrics,
        }
        qcfg_payload = config_payload.get("quantization_config")
        if isinstance(qcfg_payload, dict):
            qcfg_payload["row_table_quant"] = row_table_quant
    atomic_json(dst / "config.json", config_payload)
    return weight_map_out, non_quant_count, dst_bytes, total_shards, rt_summary


def quantize_streaming_v5(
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
    moe_layout: str = "stacked",
    expert_min_tokens: int = 128,
    max_shard_mb: int = 4096,
    model_dtype: str = "auto",
    dense_dtype: str = "preserve",
    hardlink_untouched: bool = True,
    qad: bool = True,
    qad_mode: str = "auto",
    qad_steps: int = 100,
    qad_batch: int = 4,
    qad_val: int = 8,
    qad_lr_w: float = 1e-2,
    qad_lr_p: float = 5e-4,
    qad_lr_cb: float = 1e-3,
    qad_seqs: int | None = None,
    qad_surrogate: str = "ste",
    qad_rfs_amp: float = 0.184,
    qad_rfs_norm: bool = True,
    qad_layers: str | None = None,
    devices: list[str] | tuple[str, ...] = ("cpu",),
    workdir: Path | None = None,
    verify: bool = True,
    include: str | None = None,
    exclude: str | None = None,
    model_factory=None,
    log=print,
) -> dict[str, Any]:
    """Quantize ``src`` in streaming native-dtype mode and export sharded HI2 v5.0 safetensors."""
    t0 = time.time()
    src, dst = Path(src), Path(dst)
    dst.mkdir(parents=True, exist_ok=True)
    if codebook not in CODEBOOKS_V5:
        raise ValueError(f"v5 codebook must be in {CODEBOOKS_V5}, got {codebook!r}")
    if bits is None:
        bits = default_bits_v5(target_bpw)
    if rot_in not in SUPPORTED_ROT_IN_V5 or rot_out not in SUPPORTED_ROT_OUT_V5:
        raise ValueError(f"invalid rot_in={rot_in} or rot_out={rot_out}")
    if row_table_quant not in ROW_TABLE_MODES_V5:
        raise ValueError(f"row_table_quant must be in {ROW_TABLE_MODES_V5}")
    if moe_layout not in ("stacked", "per-expert"):
        raise ValueError("moe_layout must be 'stacked' or 'per-expert'")

    workdir = Path(workdir) if workdir is not None else Path(f"{dst}.work")
    workdir.mkdir(parents=True, exist_ok=True)

    incl = re.compile(include) if include else None
    excl_str = exclude if exclude is not None else DEFAULT_EXCLUDE
    excl = re.compile(excl_str)
    p8_re = re.compile(plain8_include) if plain8_include else None
    rt_pat = (
        row_table_include
        if row_table_include is not None
        else DEFAULT_ROW_TABLE_INCLUDE
    )
    rt_re = re.compile(rt_pat) if row_table_quant != "none" else None

    wmap = source_map(src)
    dense_entries, fused_entries, plain8_names = _scan_inventory_v5(
        src,
        wmap,
        incl,
        excl,
        rot_in=rot_in,
        p8_re=p8_re,
        rt_re=rt_re,
    )
    if not dense_entries and not fused_entries:
        raise ValueError(f"{src}: no eligible weights found for HI2 v5.0")

    src_cfg = read_config_dict(src)
    num_experts = extract_num_experts(src_cfg)
    is_moe = bool(fused_entries) or is_moe_model(src_cfg)
    if calib_ids is not None:
        validate_calib_budget(
            int(calib_ids.numel()), is_moe=is_moe, allow_short_calib=allow_short_calib
        )
    elif calib_path is not None:
        validate_calib_budget(
            calib_seqs * seq_len, is_moe=is_moe, allow_short_calib=allow_short_calib
        )

    dev_spec = ",".join(devices) if devices else "cpu"
    ex = Executor(dev_spec)
    if calib_ids is None and calib_path is not None:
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
        elif qad_mode == "scales":
            log(
                "warning: qad_mode='scales' disables STE weight latents; "
                "use qad_mode='ste' or 'auto' for full HI2 v5.0 production quality"
            )

    damp_override = None if damp == 0.01 else float(damp)
    fp = _compute_run_fingerprint_v5(
        src=str(src),
        format_version=FORMAT_VERSION_V50,
        target_bpw=target_bpw,
        bits=list(bits),
        codebook=codebook,
        rot_in=rot_in,
        rot_out=rot_out,
        plain8_include=plain8_include,
        smooth=smooth,
        damp=damp,
        act_order=act_order,
        refine_passes=refine_passes,
        post_gptq_col_scale=post_gptq_col_scale,
        calib_tokens=calib_tokens,
        expert_min_tokens=expert_min_tokens,
        moe_layout=moe_layout,
        model_dtype=model_dtype,
        include=include,
        exclude=excl_str,
    )

    if calibrated:
        (
            tables,
            _l2s,
            col_scales,
            rot_map,
            n_toks_map,
            leader_by_layer,
            cov_summary,
        ) = _collect_and_tabulate_calibrated_v5(
            src=src,
            workdir=workdir,
            wmap=wmap,
            dense_entries=dense_entries,
            fused_entries=fused_entries,
            calib_ids=calib_ids,  # type: ignore[arg-type]
            bits=bits,
            codebook=codebook,
            rot_in=rot_in,
            rot_out=rot_out,
            plain8_names=plain8_names,
            smooth=smooth,
            target_bpw=target_bpw,
            expert_min_tokens=expert_min_tokens,
            model_dtype=model_dtype,
            ex=ex,
            fp=fp,
            model_factory=model_factory,
            log=log,
        )
    else:
        tables, _l2s, col_scales, rot_map, n_toks_map, cov_summary = (
            _tabulate_datafree_v5(
                src,
                dense_entries,
                fused_entries,
                bits,
                codebook,
                rot_in,
                rot_out,
                plain8_names,
                ex,
                log=log,
            )
        )
        leader_by_layer = {}

    table_map = {t.name: t for t in tables}
    sens = expert_weights(table_map) if calibrated else None
    alloc = allocate_blocks_v5(tables, target_bpw=target_bpw, sensitivity=sens)
    picks_map = alloc.picks

    by_layer_dense: dict[int | None, list[_SourceEntry]] = {}
    by_layer_fused: dict[int | None, list[_SourceEntry]] = {}
    layer_of_ckpt: dict[str, int | None] = {}
    for e in dense_entries:
        by_layer_dense.setdefault(e.layer_idx, []).append(e)
        layer_of_ckpt[e.ckpt_key] = e.layer_idx
    for e in fused_entries:
        by_layer_fused.setdefault(e.layer_idx, []).append(e)
        layer_of_ckpt[e.ckpt_key] = e.layer_idx

    job_layers = sorted(
        set(by_layer_dense) | set(by_layer_fused),
        key=lambda x: -1 if x is None else x,
    )

    layer_metas: dict[str, dict[str, Any]] = {}
    if len(ex.devices) == 1 or len(job_layers) == 1:
        for li in job_layers:
            tag = f"layer_{li:03d}" if li is not None else "non_layer"
            layer_metas[tag] = _encode_layer_worker_v5(
                src=src,
                workdir=workdir,
                layer_id=li,
                dense_entries=by_layer_dense.get(li, []),
                fused_entries=by_layer_fused.get(li, []),
                picks_map=picks_map,
                col_scales=col_scales,
                rot_map=rot_map,
                n_toks_map=n_toks_map,
                leader_map=leader_by_layer.get(li, {}) if li is not None else {},
                codebook=codebook,
                damp_override=damp_override,
                act_order=act_order,
                refine_passes=refine_passes,
                post_gptq_col_scale=post_gptq_col_scale,
                expert_min_tokens=expert_min_tokens,
                moe_layout=moe_layout,
                calibrated=calibrated,
                dev=ex.primary,
                fp=fp,
                log=log,
            )
    else:
        buckets: list[list[int | None]] = [[] for _ in ex.devices]
        for idx_l, li in enumerate(job_layers):
            buckets[idx_l % len(ex.devices)].append(li)

        def worker(dev: torch.device, llist: list[int | None]):
            out: dict[str, dict[str, Any]] = {}
            for li in llist:
                tag = f"layer_{li:03d}" if li is not None else "non_layer"
                out[tag] = _encode_layer_worker_v5(
                    src=src,
                    workdir=workdir,
                    layer_id=li,
                    dense_entries=by_layer_dense.get(li, []),
                    fused_entries=by_layer_fused.get(li, []),
                    picks_map=picks_map,
                    col_scales=col_scales,
                    rot_map=rot_map,
                    n_toks_map=n_toks_map,
                    leader_map=leader_by_layer.get(li, {}) if li is not None else {},
                    codebook=codebook,
                    damp_override=damp_override,
                    act_order=act_order,
                    refine_passes=refine_passes,
                    post_gptq_col_scale=post_gptq_col_scale,
                    expert_min_tokens=expert_min_tokens,
                    moe_layout=moe_layout,
                    calibrated=calibrated,
                    dev=dev,
                    fp=fp,
                    log=log,
                )
            return out

        with ThreadPoolExecutor(max_workers=len(ex.devices)) as pool:
            futs = [
                pool.submit(worker, dev, bkt)
                for dev, bkt in zip(ex.devices, buckets)
                if bkt
            ]
            raw_metas: dict[str, dict[str, Any]] = {}
            for fut in futs:
                raw_metas.update(fut.result())
            for li in job_layers:
                tag = f"layer_{li:03d}" if li is not None else "non_layer"
                layer_metas[tag] = raw_metas[tag]

    # Build per-tensor / stacked rot_in/rot_out overrides map when non-default.
    layer_overrides: dict[str, dict[str, int]] = {}
    for lname, (ri, ro) in sorted(rot_map.items()):
        if ri != rot_in or ro != 1:
            base = lname.removesuffix(".weight")
            ep = expert_parts(lname)
            if ep is not None and moe_layout == "stacked":
                grp = (
                    "gate_up"
                    if ep[2] in ("gate_proj", "up_proj", "w1", "w3")
                    else "down"
                )
                base = f"{ep[0]}.{grp}"
            layer_overrides[base] = {"rot_in": ri, "rot_out": ro}

    if qad_mode not in ("auto", "ste", "scales"):
        raise ValueError(
            f"qad_mode must be 'auto', 'ste', or 'scales', got {qad_mode!r}"
        )

    qad_summary: dict[str, Any] | None = None
    if qad and calibrated:
        from .qad_v5 import qad_streaming_layerwise_v5

        eff_ste_latents = qad_mode != "scales"
        eff_qad_seqs = (
            int(qad_seqs) if qad_seqs is not None else min(int(calib_ids.shape[0]), 128)  # type: ignore[union-attr]
        )
        layer_metas, qad_summary = qad_streaming_layerwise_v5(
            src=src,
            workdir=workdir,
            wmap=wmap,
            calib_ids=calib_ids,  # type: ignore[arg-type]
            layer_metas=layer_metas,
            codebook=codebook,
            rot_in=rot_in,
            rot_out=1,
            layer_overrides=layer_overrides,
            moe_layout=moe_layout,
            model_dtype=model_dtype,
            ex=ex,
            fp=fp,
            qad_steps=qad_steps,
            qad_batch=qad_batch,
            qad_val=qad_val,
            qad_lr_w=qad_lr_w,
            qad_lr_p=qad_lr_p,
            qad_lr_cb=qad_lr_cb,
            ste_latents=eff_ste_latents,
            qad_seqs=eff_qad_seqs,
            qad_surrogate=qad_surrogate,
            qad_rfs_amp=qad_rfs_amp,
            qad_rfs_norm=qad_rfs_norm,
            qad_layers=qad_layers,
            model_factory=model_factory,
            log=log,
        )

    q_count = sum(m["quantized_layers"] for m in layer_metas.values())
    q_bytes = sum(m["quant_bytes"] for m in layer_metas.values())
    q_weights = sum(m["quant_weights"] for m in layer_metas.values())
    modeled_sum = sum(m["modeled_sum"] for m in layer_metas.values())
    total_rows = sum(m["total_rows"] for m in layer_metas.values())
    all_nb_keys = sorted({k for m in layer_metas.values() for k in m["nb_counts"]})
    nb_counts = {
        str(k): sum(m["nb_counts"].get(k, 0) for m in layer_metas.values())
        for k in all_nb_keys
    }
    groups_used = sorted(
        {g for m in layer_metas.values() for g in m.get("groups_used", [])}
    )

    cfg = read_config_dict(src)
    qcfg: dict[str, Any] = {
        "quant_method": QUANT_METHOD_V5,
        "format_version": FORMAT_VERSION_V50,
        "mode": "streaming",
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
        "qad": qad_summary is not None,
        "moe_layout": moe_layout,
    }
    if moe_layout == "stacked" and groups_used:
        qcfg["moe_stacks"] = {g: list(GROUPS_V5[g]) for g in groups_used}
    if layer_overrides:
        qcfg["layer_overrides"] = layer_overrides
    if dense_dtype != "preserve":
        qcfg["dense_dtype"] = dense_dtype
    cfg["quantization_config"] = qcfg

    replaced_keys = set(layer_of_ckpt)
    _wmap_out, non_quant_count, dst_bytes, total_shards, rt_summary = (
        _export_sharded_checkpoint_v5(
            src=src,
            dst=dst,
            wmap=wmap,
            replaced_keys=replaced_keys,
            layer_meta_by_tag=layer_metas,
            layer_of_ckpt=layer_of_ckpt,
            workdir=workdir,
            max_shard_bytes=max_shard_mb * 1024 * 1024,
            config_payload=cfg,
            dense_dtype=dense_dtype,
            hardlink_untouched=hardlink_untouched,
            row_table_quant=row_table_quant,
            row_table_re=rt_re,
            row_table_bits=row_table_bits,
            devices=devices,
            log=log,
        )
    )

    manifest_path = write_sha256_manifest(dst)
    src_shards = sorted(set(wmap.values()))
    src_bytes = sum((src / sh).stat().st_size for sh in src_shards)
    compliance = assess_v5_standard_compliance(
        calibrated=calibrated,
        calib_tokens=calib_tokens,
        is_moe=is_moe,
        num_experts=num_experts,
        allow_short_calib=allow_short_calib,
        qad_enabled=qad_summary is not None,
        qad_ste_latents=bool(qad_summary and qad_summary.get("mode") == "ste"),
    )
    report: dict[str, Any] = {
        "source": str(src),
        "destination": str(dst),
        "mode": "streaming",
        "model_dtype": model_dtype,
        "dense_dtype": dense_dtype,
        "row_tables": rt_summary,
        "format_version": FORMAT_VERSION_V50,
        "quantization_config": qcfg,
        "standard_compliance": compliance,
        "quantized_layers": q_count,
        "non_quantized_tensors": non_quant_count,
        "total_linear_weights": q_weights,
        "calib_tokens": calib_tokens,
        "allow_short_calib": bool(allow_short_calib),
        "calibration": cov_summary,
        "qad": qad_summary,
        "modeled_bpw": modeled_sum / max(q_weights, 1),
        "actual_quant_bytes": q_bytes,
        "actual_quant_bpw": (q_bytes * 8.0) / max(q_weights, 1),
        "frac_by_bits": {k: v / max(total_rows, 1) for k, v in nb_counts.items()},
        "shards": total_shards,
        "src_safetensors_bytes": src_bytes,
        "dst_safetensors_bytes": dst_bytes,
        "sha256_manifest": str(manifest_path.name),
        "export_sec": round(time.time() - t0, 2),
    }
    atomic_json(dst / "hi2v5_report.json", report)

    if verify:
        structural = validate_checkpoint(dst, require_report=True, log=log)
        numerical = verify_checkpoint(src, dst, max_tensors=min(8, q_count), log=log)
        report["verification"] = {
            "structural": structural,
            "numerical": numerical,
        }
        atomic_json(dst / "hi2v5_report.json", report)

    return report
