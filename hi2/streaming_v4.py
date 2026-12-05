# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the hi2 project
"""Streaming layer-by-layer HI2 v4.1 quantizer for large / fused-3D MoE models.

Credits & Attribution:
    The ``1D FWHT-128`` Gaussianisation domain (``SEED_COL = 0x12345678``) and
    coarse-scale metadata elimination used in HI2 v4.1 are inspired by Ash
    (``ashhart``) and ``ashhart/TFQ`` (https://github.com/ashhart/TFQ, Apache-2.0).

This pipeline keeps only the active layer's tensors resident in native checkpoint
dtype (e.g. ``bfloat16`` / ``float16``), mmap-backs gigantic lookup tables such as
``HYV4Flash`` Engram embeddings on CPU, collects FP32 per-expert Hessians with
layer-average shrinkage fallback for rare experts, encodes fused 3-D experts via
:func:`hi2.encode_v4.encode_rows_v4_gptq_batched`, and exports sharded
safetensors (``model.safetensors.index.json``) with untouched-shard file copy.
"""

from __future__ import annotations

import gc
import hashlib
import json
import os
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, suppress
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import regex as re
import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file

from .calib import (
    DEFAULT_CALIB_SEQS,
    DEFAULT_SEQ_LEN,
    is_moe_model,
    validate_calib_budget,
)
from .checkpoint import (
    DEFAULT_EXCLUDE,
    _read_json,
    is_eligible,
    make_resolver,
    open_source,
    source_map,
    validate_checkpoint,
    verify_checkpoint,
)
from .encode_v4 import (
    TensorTableV4,
    allocate_global_v4,
    encode_rows_v4,
    encode_rows_v4_gptq_batched,
    encode_rows_v4_gptq_mixed,
    fit_post_gptq_col_scale_v4,
    is_moe_w13_name,
    transform_sigma_v4,
)
from .executor import Executor, activate
from .export_v4 import (
    TENSOR_PREFIX_V4,
    _copy_auxiliary_files,
    _load_token_windows,
    _smoothing_from_diag,
    default_bits_v4,
)
from .format_v4 import (
    FORMAT_VERSION_V41,
    GROUPS,
    QUANT_METHOD_V4,
    SPEC_VERSION_V4,
    HI2V4Tensor,
    assemble_v4,
    build_stack_v4,
    tensor_bpw_v4,
    tensor_nbytes_v4,
    to_tensors_v4,
)
from .hessian import HessianStats, inverse_factor
from .layerwise import _Stop, find_layers
from .model_loader import (
    build_meta_model,
    materialize_module_from_safetensors,
    read_config_dict,
    release_module_to_meta,
    resolve_torch_dtype,
)
from .moe import (
    apply_expert_hessian_fallback,
    expert_parts,
    expert_weights,
    fused_expert_logical_names,
    fused_expert_parts,
    is_fused_expert_tensor,
    is_fused_experts,
    unfuse_experts,
)
from .pinned import PinnedWindow, module_to_device
from .runtime import atomic_json, atomic_torch_save
from .transform import SEED_COL, TILE, rot_1d

_LAYER_KEY_RE = re.compile(r"^(?:.*\.)?layers\.(\d+)\.(.*)$")
_DTYPE_BYTES = {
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
}
_DTYPE_FROM_STR = {
    "F64": torch.float64,
    "F32": torch.float32,
    "F16": torch.float16,
    "BF16": torch.bfloat16,
    "I32": torch.int32,
    "I64": torch.int64,
    "I8": torch.int8,
    "U8": torch.uint8,
    "BOOL": torch.bool,
}


@dataclass(frozen=True)
class _SourceEntry:
    ckpt_key: str
    shard: str
    shape: tuple[int, ...]
    layer_idx: int | None
    kind: str  # "dense" or "fused"


def _layer_index(key: str) -> int | None:
    m = _LAYER_KEY_RE.match(key)
    return int(m.group(1)) if m else None


def _pack_upper_tri(s: torch.Tensor) -> dict[str, Any]:
    k = int(s.shape[0])
    mask = torch.ones(k, k, dtype=torch.bool, device=s.device).triu_()
    return {"k": k, "tri": s[mask].detach().cpu().float()}


def _unpack_upper_tri(obj: dict[str, Any]) -> torch.Tensor:
    k = int(obj["k"])
    mask = torch.ones(k, k, dtype=torch.bool).triu_()
    s = torch.zeros(k, k, dtype=torch.float32)
    s.masked_scatter_(mask, obj["tri"].float())
    return torch.where(mask, s, s.T)


def _scan_inventory(
    src: Path,
    wmap: dict[str, str],
    incl: re.Pattern | None,
    excl: re.Pattern,
) -> tuple[list[_SourceEntry], list[_SourceEntry]]:
    """Read shard headers only and partition eligible 2-D and fused 3-D expert tensors."""
    dense: list[_SourceEntry] = []
    fused: list[_SourceEntry] = []
    by_shard: dict[str, list[str]] = {}
    for k, sh in wmap.items():
        by_shard.setdefault(sh, []).append(k)
    for shard in sorted(by_shard):
        with open_source(src, shard) as f:
            for key in by_shard[shard]:
                sl = f.get_slice(key)
                shape = tuple(int(d) for d in sl.get_shape())
                dt = _DTYPE_FROM_STR.get(str(sl.get_dtype()), torch.int8)
                li = _layer_index(key)
                if is_fused_expert_tensor(key, shape, dt, incl, excl):
                    fused.append(_SourceEntry(key, shard, shape, li, "fused"))
                elif is_eligible(key, shape, dt, incl, excl):
                    dense.append(_SourceEntry(key, shard, shape, li, "dense"))
    return dense, fused


def _resolve_logical_key(
    ckpt_key: str,
    resolve_fn,
    layer_idx: int | None,
) -> str:
    """Resolve checkpoint key consistently to its canonical logical prefix."""
    return ckpt_key


def _logical_to_ckpt_base(logical_name: str, ckpt_key_map: dict[str, str]) -> str:
    return ckpt_key_map[logical_name].removesuffix(".weight")


def _materialize_pre_layers(
    model: torch.nn.Module,
    layers_prefix: str,
    src: Path,
    wmap: dict[str, str],
    model_type: str | None,
    target_dtype: torch.dtype | None,
) -> None:
    """Load embeddings, rotary buffers, and any pre-layer modules in native dtype."""
    text_prefix = layers_prefix.rsplit(".", 1)[0]
    text_mod = model.get_submodule(text_prefix) if text_prefix else model
    for name, child in text_mod.named_children():
        if name == "layers":
            continue
        if name in ("norm", "hc_head"):
            continue
        sub_prefix = f"{text_prefix}.{name}" if text_prefix else name
        materialize_module_from_safetensors(
            child,
            sub_prefix,
            src,
            wmap,
            model_type=model_type,
            target_dtype=target_dtype,
        )


class _Layer0Catcher(torch.nn.Module):
    """Capture layer-0 inputs and per-sequence kwargs cleanly, then stop."""

    def __init__(self, layer: torch.nn.Module):
        super().__init__()
        self.layer = layer
        self.hidden: list[torch.Tensor] = []
        self.seq_kwargs: list[dict[str, Any]] = []

    def __getattr__(self, name: str):
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self.layer, name)

    def forward(self, hidden_states, *args, **kwargs):
        self.hidden.append(hidden_states.detach().cpu())
        clean: dict[str, Any] = {}
        for k, v in kwargs.items():
            if k in ("past_key_values", "cache"):
                continue
            if torch.is_tensor(v):
                clean[k] = v.detach().cpu()
            elif isinstance(v, (tuple, list)):
                clean[k] = type(v)(
                    x.detach().cpu() if torch.is_tensor(x) else x for x in v
                )
            else:
                clean[k] = v
        clean["use_cache"] = False
        self.seq_kwargs.append(clean)
        raise _Stop


def _capture_layer0(
    model: torch.nn.Module,
    layers: torch.nn.ModuleList,
    layers_prefix: str,
    ids: torch.Tensor,
    cfg: dict[str, Any],
) -> tuple[
    list[torch.Tensor],
    list[dict[str, Any]],
    dict[str, Any],
    list[tuple[torch.Tensor, torch.Tensor]],
]:
    """Capture hidden states and build per-attention-type masks & RoPE mappings."""
    catcher = _Layer0Catcher(layers[0])
    layers[0] = catcher
    try:
        for i in range(ids.shape[0]):
            with suppress(_Stop):
                model(ids[i : i + 1], use_cache=False)
    finally:
        layers[0] = catcher.layer

    if not catcher.hidden:
        raise RuntimeError("failed to capture layer-0 inputs during streaming pass")

    text_prefix = layers_prefix.rsplit(".", 1)[0]
    text_mod = model.get_submodule(text_prefix) if text_prefix else model

    mask_by_type: dict[str, Any] = {}
    pos_emb_per_seq_by_type: list[dict[str, tuple[torch.Tensor, torch.Tensor]]] = [
        {} for _ in range(len(catcher.hidden))
    ]
    rotary = getattr(text_mod, "rotary_emb", None)
    layer0_type = getattr(layers[0], "attention_type", None)
    all_layer_types = {
        getattr(layers[i], "attention_type", None)
        for i in range(len(layers))
        if getattr(layers[i], "attention_type", None) is not None
    }

    if layer0_type is not None and "attention_mask" in catcher.seq_kwargs[0]:
        mask_by_type[layer0_type] = catcher.seq_kwargs[0]["attention_mask"]
    if (
        len(all_layer_types) > 1
        and "position_ids" in catcher.seq_kwargs[0]
        and len(mask_by_type) < len(all_layer_types)
    ):
        try:
            from transformers.masking_utils import (
                create_causal_mask,
                create_sliding_window_causal_mask,
            )

            pos0 = catcher.seq_kwargs[0]["position_ids"]
            text_pos0 = pos0[0] if pos0.ndim == 3 else pos0
            tcfg = getattr(text_mod, "config", None)
            if tcfg is not None:
                mk = {
                    "config": tcfg,
                    "inputs_embeds": catcher.hidden[0],
                    "attention_mask": None,
                    "cache": None,
                    "position_ids": text_pos0,
                    "allow_is_causal_skip": False,
                }
                for lt in all_layer_types:
                    if lt not in mask_by_type:
                        if "sliding" in lt:
                            mask_by_type[lt] = create_sliding_window_causal_mask(**mk)
                        else:
                            mask_by_type[lt] = create_causal_mask(**mk)
        except Exception:
            pass

    if rotary is not None and hasattr(rotary, "layer_types"):
        for bi, h0 in enumerate(catcher.hidden):
            pids = catcher.seq_kwargs[bi].get("position_ids")
            if pids is None:
                continue
            for lt in rotary.layer_types:
                c, s = rotary(h0, position_ids=pids, layer_type=lt)
                pos_emb_per_seq_by_type[bi][lt] = (c.detach().cpu(), s.detach().cpu())

    # Convert pos_emb list into dict -> wait return clean per-seq dict
    return catcher.hidden, catcher.seq_kwargs, mask_by_type, pos_emb_per_seq_by_type  # type: ignore[return-value]


def _move_obj(obj: Any, dev: torch.device) -> Any:
    if torch.is_tensor(obj):
        return obj.to(dev)
    if isinstance(obj, tuple):
        return tuple(_move_obj(x, dev) for x in obj)
    if isinstance(obj, list):
        return [_move_obj(x, dev) for x in obj]
    if isinstance(obj, dict):
        return {k: _move_obj(v, dev) for k, v in obj.items()}
    return obj


def _choose_hessian_device(
    dev: torch.device, hess_bytes: int, layer_bytes: int = 0
) -> torch.device:
    if dev.type != "cuda" or hess_bytes == 0:
        return torch.device("cpu")
    try:
        free_b, _ = torch.cuda.mem_get_info(dev)
        need_b = int((hess_bytes + layer_bytes) * 1.35 + (1 << 30))
        if free_b > need_b:
            return dev
    except Exception:
        pass
    return torch.device("cpu")


def _compute_run_fingerprint(
    *,
    src: Path,
    target_bpw: float,
    bits: tuple[int, ...],
    codebook: str,
    smooth: float,
    damp: float,
    act_order: bool,
    refine_passes: int,
    post_gptq_col_scale: bool = True,
    calib_tokens: int,
    expert_min_tokens: int,
    moe_layout: str,
    model_dtype: str,
    include: str | None,
    exclude: str,
) -> str:
    payload = {
        "src": str(src),
        "target_bpw": target_bpw,
        "bits": list(bits),
        "codebook": codebook,
        "smooth": smooth,
        "damp": damp,
        "act_order": act_order,
        "refine_passes": refine_passes,
        "post_gptq_col_scale": bool(post_gptq_col_scale),
        "calib_tokens": calib_tokens,
        "expert_min_tokens": expert_min_tokens,
        "moe_layout": moe_layout,
        "model_dtype": model_dtype,
        "include": include,
        "exclude": exclude,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def _tabulate_datafree(
    src: Path,
    dense_entries: list[_SourceEntry],
    fused_entries: list[_SourceEntry],
    bits: tuple[int, ...],
    codebook: str,
    ex: Executor,
    log=print,
) -> tuple[list[TensorTableV4], dict[str, str], dict[str, torch.Tensor | None], dict]:
    """Build SSE tables straight from safetensors without constructing a model."""
    dev = ex.primary
    activate(dev)
    tables: list[TensorTableV4] = []
    logical_to_source: dict[str, str] = {}
    col_scales: dict[str, torch.Tensor | None] = {}
    bits_list = list(bits)

    with ExitStack() as es:
        files: dict[str, Any] = {}

        def get_f(sh: str):
            f = files.get(sh)
            if f is None:
                f = files[sh] = es.enter_context(open_source(src, sh))
            return f

        for entry in dense_entries:
            w = get_f(entry.shard).get_tensor(entry.ckpt_key).to(dev, torch.float32)
            r, k = w.shape
            w_rot = rot_1d(w)
            d = torch.ones(k, dtype=torch.float32, device=dev)
            sse = torch.stack(
                [encode_rows_v4(w_rot, d, nb, codebook).sse for nb in bits_list]
            ).cpu()
            energy = float((w_rot * w_rot).sum().item())
            logical = (
                entry.ckpt_key
                if entry.ckpt_key.endswith(".weight")
                else f"{entry.ckpt_key}.weight"
            )
            logical_to_source[logical] = entry.ckpt_key
            col_scales[logical] = None
            tables.append(
                TensorTableV4(
                    name=logical,
                    shape=(r, k),
                    sse=sse,
                    candidates=bits_list,
                    energy=energy,
                    n_tokens=0,
                    codebook=codebook,
                    col_scale=None,
                )
            )
            del w, w_rot, d

        for entry in fused_entries:
            logical_items = fused_expert_logical_names(entry.ckpt_key, entry.shape)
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
                w_rot_blk = rot_1d(w_blk)
                if kind == "gate_up_proj":
                    inter = entry.shape[1] // 2
                    for idx_local, e in enumerate(range(e0, e1)):
                        w_gu = w_rot_blk[idx_local]
                        sse_gu = torch.stack(
                            [
                                encode_rows_v4(w_gu, d, nb, codebook).sse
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
                            w_p = w_gu[off_slice]
                            tables.append(
                                TensorTableV4(
                                    name=lname,
                                    shape=(rows, k),
                                    sse=sse_gu[:, off_slice],
                                    candidates=bits_list,
                                    energy=float((w_p * w_p).sum().item()),
                                    n_tokens=0,
                                    codebook=codebook,
                                    col_scale=None,
                                )
                            )
                else:
                    rows = entry.shape[1]
                    for idx_local, e in enumerate(range(e0, e1)):
                        w_dn = w_rot_blk[idx_local]
                        sse_dn = torch.stack(
                            [
                                encode_rows_v4(w_dn, d, nb, codebook).sse
                                for nb in bits_list
                            ]
                        ).cpu()
                        lname = f"{pre}.{e}.down_proj.weight"
                        logical_to_source[lname] = entry.ckpt_key
                        col_scales[lname] = None
                        tables.append(
                            TensorTableV4(
                                name=lname,
                                shape=(rows, k),
                                sse=sse_dn,
                                candidates=bits_list,
                                energy=float((w_dn * w_dn).sum().item()),
                                n_tokens=0,
                                codebook=codebook,
                                col_scale=None,
                            )
                        )
                del w_blk, w_rot_blk
            del d
            log(
                f"[streaming data-free] tabulated {entry.ckpt_key} ({len(logical_items)} projections)"
            )

    return tables, logical_to_source, col_scales, {"calibrated": False}


def _layer_activation_dtype(
    layer: torch.nn.Module, fallback: torch.dtype
) -> torch.dtype:
    """Return compute dtype of the layer's projections (ignoring fp32 sinks/HC/routers)."""
    lin = next(
        (
            m.weight
            for m in layer.modules()
            if isinstance(m, torch.nn.Linear) and m.weight.device.type != "meta"
        ),
        None,
    )
    if lin is not None:
        return lin.dtype
    norm = getattr(getattr(layer, "input_layernorm", None), "weight", None)
    if norm is not None and norm.device.type != "meta":
        return norm.dtype
    return fallback


def _collect_layer_hessians(
    layer: torch.nn.Module,
    mod_info: dict[str, tuple[str, _SourceEntry, int]],
    hidden: list[torch.Tensor],
    seq_kwargs: list[dict[str, Any]],
    mask_by_type: dict[str, Any],
    pos_emb_per_seq: list[dict[str, tuple[torch.Tensor, torch.Tensor]]],
    *,
    dev: torch.device,
    hess_dev: torch.device,
    stager: PinnedWindow,
) -> tuple[dict[str, HessianStats], dict[str, int], dict[str, str], dict[str, str]]:
    """Run calibration windows through one decoder layer and gather per-module Hessians."""
    ptr_to_gid: dict[tuple[str, int, tuple[int, ...]], str] = {}
    lname_to_gid: dict[str, str] = {}
    leader_of: dict[str, str] = {}
    unique_hess: dict[str, HessianStats] = {}
    keep_refs: list[torch.Tensor] = []
    recording_ptrs = True

    def make_hook(mname: str):
        lname, _entry, k_dim = mod_info[mname]
        parent = mname.rsplit(".", 1)[0] if "." in mname else ""

        def hook(_mod, inp):
            x = inp[0].detach()
            if x.numel() == 0:
                return
            if recording_ptrs:
                keep_refs.append(x)
                pk = (parent, int(x.data_ptr()), tuple(x.shape))
                gid = ptr_to_gid.get(pk)
                if gid is None:
                    gid = f"g{len(unique_hess)}_{lname}"
                    ptr_to_gid[pk] = gid
                    leader_of[gid] = lname
                    unique_hess[gid] = HessianStats(k_dim, device=hess_dev)
                lname_to_gid[lname] = gid
            else:
                gid = lname_to_gid.get(lname)
                if gid is None:
                    gid = f"g{len(unique_hess)}_{lname}"
                    leader_of[gid] = lname
                    unique_hess[gid] = HessianStats(k_dim, device=hess_dev)
                    lname_to_gid[lname] = gid
            if leader_of[gid] == lname:
                unique_hess[gid].update(x)

        return hook

    handles = [
        layer.get_submodule(mname).register_forward_pre_hook(make_hook(mname))
        for mname in mod_info
    ]

    lt = getattr(layer, "attention_type", None)
    override_mask = mask_by_type.get(lt) if lt is not None else None
    ldtype = _layer_activation_dtype(layer, hidden[0].dtype)

    with torch.no_grad():
        for bi in range(len(hidden)):
            h_in = stager.to_device(hidden[bi], dev, ldtype)
            kw = _move_obj(seq_kwargs[bi], dev)
            if override_mask is not None:
                kw["attention_mask"] = _move_obj(override_mask, dev)
            if lt is not None and lt in pos_emb_per_seq[bi]:
                kw["position_embeddings"] = _move_obj(pos_emb_per_seq[bi][lt], dev)
            out = layer(h_in, **kw)
            out_t = out[0] if isinstance(out, tuple) else out
            hidden[bi] = stager.to_host(out_t.detach())
            keep_refs.clear()
            recording_ptrs = False
            del h_in, kw, out, out_t

    for h in handles:
        h.remove()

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
                unique_hess[gid] = HessianStats(k_dim, device="cpu")
            lname_to_gid[lname] = gid
        hess_by_lname[lname] = unique_hess[gid]
        n_by_lname[lname] = int(unique_hess[gid].n)

    return hess_by_lname, n_by_lname, lname_to_gid, leader_of


def _collect_and_tabulate_calibrated(
    src: Path,
    workdir: Path,
    wmap: dict[str, str],
    dense_entries: list[_SourceEntry],
    fused_entries: list[_SourceEntry],
    calib_ids: torch.Tensor,
    bits: tuple[int, ...],
    codebook: str,
    smooth: float,
    expert_min_tokens: int,
    model_dtype: str,
    ex: Executor,
    fp: str,
    model_factory=None,
    log=print,
) -> tuple[
    list[TensorTableV4],
    dict[str, str],
    dict[str, torch.Tensor | None],
    dict[int, dict[str, str]],
    dict[str, Any],
]:
    """Stream model layers in native dtype, accumulate Hessians with expert fallback, and save sigmas."""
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

    # Check if every layer's streaming cache already matches fingerprint `fp`.
    stream_root = workdir / "streaming"
    stream_root.mkdir(parents=True, exist_ok=True)
    bits_list = list(bits)

    all_cached = all(
        (stream_root / f"layer_{li:03d}" / "meta.json").is_file()
        and _read_json(stream_root / f"layer_{li:03d}" / "meta.json").get("fp") == fp
        for li in range(n_layers)
    )

    tables: list[TensorTableV4] = []
    logical_to_source: dict[str, str] = {}
    col_scales: dict[str, torch.Tensor | None] = {}
    leader_by_layer: dict[int, dict[str, str]] = {}
    coverage_summary: dict[str, Any] = {
        "calibrated": True,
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
        log(
            f"[streaming phase1] captured {len(hidden)} layer-0 windows "
            f"{tuple(hidden[0].shape)} dtype={hidden[0].dtype}"
        )
        # Drop pre-layer weights back to meta once layer-0 states are captured.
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
            leader_by_layer[li] = rec["leader_of"]
            mdata = _read_json(meta_path)
            lcov = mdata.get("coverage", {})
            coverage_summary["total_experts"] += int(lcov.get("total_experts", 0))
            coverage_summary["zero_token_experts"] += int(
                lcov.get("zero_token_experts", 0)
            )
            coverage_summary["fallback_experts"] += int(lcov.get("fallback_experts", 0))
            coverage_summary["layers"][str(li)] = lcov
            log(
                f"[streaming phase1] layer {li:02d}/{n_layers - 1}: reused cached tables"
            )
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

        # Map each eligible linear inside `layer` back to its canonical logical key + source entry.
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

        seen_hess_groups: set[tuple[str, str]] = set()
        hess_bytes = 0
        for mname, (_lname, _entry, k_dim) in mod_info.items():
            parent, _, leaf = mname.rpartition(".")
            dedup_leaf = (
                "gate_up" if leaf in ("gate_proj", "up_proj", "w1", "w3") else leaf
            )
            hk = (parent, dedup_leaf)
            if hk not in seen_hess_groups:
                seen_hess_groups.add(hk)
                hess_bytes += int(k_dim) * int(k_dim) * 4
        layer_bytes = sum(
            int(p.numel() * p.element_size())
            for p in layer.parameters()
            if p.device.type != "meta"
        ) + sum(
            int(b.numel() * b.element_size())
            for b in layer.buffers()
            if b.device.type != "meta"
        )
        hess_dev = _choose_hessian_device(dev, hess_bytes, layer_bytes)

        module_to_device(layer, dev)
        layer.eval()

        hess_by_lname, n_by_lname, lname_to_gid, leader_of = _collect_layer_hessians(
            layer,
            mod_info,
            hidden,
            seq_kwargs,
            mask_by_type,
            pos_emb_per_seq,
            dev=dev,
            hess_dev=hess_dev,
            stager=stager,
        )

        sigmas_by_lname, layer_cov = apply_expert_hessian_fallback(
            hess_by_lname, min_tokens=expert_min_tokens
        )
        hess_by_lname.clear()

        # Build canonical sigmas keyed by leader name, then tabulate SSEs per module.
        layer_tables: list[TensorTableV4] = []
        layer_sources: dict[str, str] = {}
        layer_cs: dict[str, torch.Tensor | None] = {}
        packed_sigmas: dict[str, dict[str, Any]] = {}
        diag_cache: dict[str, tuple[torch.Tensor, torch.Tensor | None]] = {}

        for mname, (lname, entry, _k_dim) in mod_info.items():
            mod = layer.get_submodule(mname)
            w_f = mod.weight.detach().to(dev, torch.float32)
            r, k = w_f.shape
            gid = lname_to_gid[lname]
            lead = leader_of[gid]
            sig = sigmas_by_lname[lname]

            # Save blended sigma once per unique Hessian leader.
            if lead not in packed_sigmas:
                packed_sigmas[lead] = _pack_upper_tri(sig)

            if gid not in diag_cache:
                sig_dev = sig.to(dev, torch.float32)
                cs16 = (
                    _smoothing_from_diag(sig_dev.diagonal(), smooth)
                    if smooth > 0
                    else None
                )
                hs_orig = transform_sigma_v4(sig_dev, cs16)
                d = hs_orig.diagonal().clamp_min(0.0).clone()
                diag_cache[gid] = (d, cs16)
                del sig_dev, hs_orig
            d, cs16 = diag_cache[gid]

            wf = w_f * cs16.to(dev, torch.float32) if cs16 is not None else w_f
            w_rot = rot_1d(wf)
            sses = torch.stack(
                [encode_rows_v4(w_rot, d, nb, codebook).sse for nb in bits_list]
            ).cpu()
            energy = float((d * (w_rot * w_rot)).sum().item())
            n_tok = n_by_lname.get(lname, 0)
            tbl = TensorTableV4(
                name=lname,
                shape=(r, k),
                sse=sses,
                candidates=bits_list,
                energy=energy,
                n_tokens=n_tok,
                codebook=codebook,
                col_scale=cs16,
            )
            layer_tables.append(tbl)
            layer_sources[lname] = entry.ckpt_key
            layer_cs[lname] = cs16
            del w_f, wf, w_rot

        ldir.mkdir(parents=True, exist_ok=True)
        atomic_torch_save(packed_sigmas, ldir / "sigma.pt")
        atomic_torch_save(
            {
                "tables": layer_tables,
                "logical_to_source": layer_sources,
                "col_scales": layer_cs,
                "leader_of": {ln: leader_of[g] for ln, g in lname_to_gid.items()},
            },
            ldir / "tables.pt",
        )
        atomic_json(meta_path, {"fp": fp, "coverage": layer_cov, "unfused": n_unfused})

        tables.extend(layer_tables)
        logical_to_source.update(layer_sources)
        col_scales.update(layer_cs)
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
            f"[streaming phase1] layer {li:02d}/{n_layers - 1}: "
            f"{len(layer_tables)} tensors in {time.time() - t_layer:.1f}s "
            f"(experts={layer_cov['total_experts']}, fallback={layer_cov['fallback_experts']}, "
            f"zero={layer_cov['zero_token_experts']})"
        )

    # Also tabulate any eligible tensors outside decoder layers (`layer_idx is None`), data-free.
    extra_dense = [e for e in dense_entries if e.layer_idx is None]
    if extra_dense:
        etbls, esrc, ecs, _ = _tabulate_datafree(
            src, extra_dense, [], bits, codebook, ex, log=log
        )
        tables.extend(etbls)
        logical_to_source.update(esrc)
        col_scales.update(ecs)

    return tables, logical_to_source, col_scales, leader_by_layer, coverage_summary


def _encode_layer_worker(
    *,
    src: Path,
    workdir: Path,
    layer_id: int | None,
    dense_entries: list[_SourceEntry],
    fused_entries: list[_SourceEntry],
    picks_map: dict[str, torch.Tensor],
    col_scales: dict[str, torch.Tensor | None],
    leader_map: dict[str, str],
    bits: tuple[int, ...],
    codebook: str,
    damp: float,
    act_order: bool,
    refine_passes: int,
    post_gptq_col_scale: bool = True,
    moe_layout: str,
    calibrated: bool,
    dev: torch.device,
    fp: str,
    cleanup_sigma: bool = True,
    qad_resume: bool = False,
    log=print,
) -> dict[str, Any]:
    """Encode all eligible tensors of one layer (fused 3-D batched + dense 2-D) on ``dev``."""
    enc_dir = workdir / "encoded"
    enc_dir.mkdir(parents=True, exist_ok=True)
    tag = f"layer_{layer_id:03d}" if layer_id is not None else "non_layer"
    out_st = enc_dir / f"{tag}.safetensors"
    out_meta = enc_dir / f"{tag}.json"
    if out_st.is_file() and out_meta.is_file():
        meta = _read_json(out_meta)
        if meta.get("fp") == fp:
            return meta
    if qad_resume:
        qad_dir = workdir / "qad_encoded"
        qad_st = qad_dir / f"{tag}.safetensors"
        qad_meta = qad_dir / f"{tag}.json"
        if qad_st.is_file() and qad_meta.is_file():
            qmeta = _read_json(qad_meta)
            if str(qmeta.get("fp", "")).startswith(f"{fp}|qad:"):
                if out_meta.is_file():
                    ometa = _read_json(out_meta)
                    if ometa.get("fp") == fp:
                        return ometa
                return qmeta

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
        tuple[str, bytes | None],
        tuple[
            torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None
        ],
    ] = {}

    def get_factor(lname: str, k: int, cs16: torch.Tensor | None):
        if not calibrated or lname not in leader_map:
            return torch.ones(k, dtype=torch.float32, device=dev), None, None, None
        lead = leader_map[lname]
        cs_key = None if cs16 is None else cs16.cpu().numpy().tobytes()
        fk = (lead, cs_key)
        if fk not in factors:
            sig = stager.to_device(
                _unpack_upper_tri(sigma_blob[lead]), dev, torch.float32
            )
            hs_orig = transform_sigma_v4(sig, cs16)
            d = hs_orig.diagonal().clamp_min(0.0).clone()
            perm = torch.argsort(d, descending=True) if act_order else None
            hs_perm = hs_orig[perm][:, perm] if perm is not None else hs_orig
            u = inverse_factor(hs_perm, damp=damp)
            factors[fk] = (d, u, perm, hs_orig if refine_passes > 0 else None)
            del sig, hs_perm
        return factors[fk]

    def encode_single(
        w: torch.Tensor,
        picks: torch.Tensor,
        lname: str,
        cs16: torch.Tensor | None,
    ) -> HI2V4Tensor:
        r, k = w.shape
        d, u, perm, hs_ref = get_factor(lname, k, cs16)
        wf = w * cs16.to(dev, torch.float32) if cs16 is not None else w
        w_rot = rot_1d(wf)
        row_nbits = torch.tensor([bits[i] for i in picks.tolist()], dtype=torch.uint8)
        pieces = []
        cs_out = cs16
        if u is not None:
            enc = encode_rows_v4_gptq_mixed(
                w_rot,
                d,
                u,
                row_nbits,
                codebook=codebook,
                perm=perm,
                refine_passes=refine_passes,
                hs=hs_ref,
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
                cs_out = fit_post_gptq_col_scale_v4(
                    w,
                    enc.codes,
                    enc.row_scale,
                    row_nbits,
                    sig_raw,
                    codebook=codebook,
                    col_scale=cs16,
                )
                del sig_raw
            for nb in sorted(set(row_nbits.tolist())):
                rows = (row_nbits == nb).nonzero().flatten()
                rows_d = rows.to(enc.codes.device)
                pieces.append((rows, enc.codes[rows_d], enc.row_scale[rows_d]))
        else:
            for ci, nb in enumerate(bits):
                rows = (picks == ci).nonzero().flatten()
                if rows.numel() == 0:
                    continue
                enc = encode_rows_v4(w_rot[rows], d, nb, codebook)
                pieces.append((rows, enc.codes, enc.row_scale))
        return assemble_v4(
            pieces,
            row_nbits=row_nbits,
            k=k,
            codebook=codebook,
            col_scale=cs_out,
            stager=stager,
        )

    layer_tensors: dict[str, torch.Tensor] = {}
    q_count = 0
    q_bytes = 0
    q_weights = 0
    modeled_sum = 0.0
    total_rows = 0
    nb_counts = dict.fromkeys(bits, 0)
    groups_used: set[str] = set()

    def record_qt(qt: HI2V4Tensor) -> None:
        nonlocal q_count, q_bytes, q_weights, modeled_sum, total_rows
        q_count += 1
        nw = qt.shape[0] * qt.shape[1]
        q_weights += nw
        q_bytes += tensor_nbytes_v4(qt)
        modeled_sum += tensor_bpw_v4(qt) * nw
        total_rows += qt.shape[0]
        for nb in bits:
            nb_counts[nb] += int((qt.row_nbits == nb).sum())

    with ExitStack() as es:
        files: dict[str, Any] = {}

        def get_f(sh: str):
            f = files.get(sh)
            if f is None:
                f = files[sh] = es.enter_context(open_source(src, sh))
            return f

        if calibrated:
            dense_groups: dict[
                tuple[str, bytes | None, int], list[tuple[_SourceEntry, str]]
            ] = {}
            dense_ungrouped: list[tuple[_SourceEntry, str]] = []
            for entry in dense_entries:
                lname = (
                    entry.ckpt_key
                    if entry.ckpt_key.endswith(".weight")
                    else f"{entry.ckpt_key}.weight"
                )
                if lname in leader_map:
                    cs16_e = col_scales.get(lname)
                    cs_key = None if cs16_e is None else cs16_e.cpu().numpy().tobytes()
                    dense_groups.setdefault(
                        (leader_map[lname], cs_key, entry.shape[1]), []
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
                    base = entry.ckpt_key.removesuffix(".weight")
                    layer_tensors.update(to_tensors_v4(qt, base))
                    del w
                    continue

                first_entry, first_lname = group_items[0]
                cs16 = col_scales.get(first_lname)
                k_dim = first_entry.shape[1]
                d, u, perm, hs_ref = get_factor(first_lname, k_dim, cs16)
                if u is None:
                    for entry, lname in group_items:
                        w = (
                            get_f(entry.shard)
                            .get_tensor(entry.ckpt_key)
                            .to(dev, torch.float32)
                        )
                        qt = encode_single(w, picks_map[lname], lname, cs16)
                        record_qt(qt)
                        base = entry.ckpt_key.removesuffix(".weight")
                        layer_tensors.update(to_tensors_v4(qt, base))
                        del w
                    continue

                w_raw_list: list[torch.Tensor] = []
                w_rot_list: list[torch.Tensor] = []
                nb_list: list[torch.Tensor] = []
                cs_dev = cs16.to(dev, torch.float32) if cs16 is not None else None
                for entry, lname in group_items:
                    w = (
                        get_f(entry.shard)
                        .get_tensor(entry.ckpt_key)
                        .to(dev, torch.float32)
                    )
                    wf = w * cs_dev if cs_dev is not None else w
                    w_raw_list.append(w)
                    w_rot_list.append(rot_1d(wf))
                    nb_list.append(
                        torch.tensor(
                            [bits[i] for i in picks_map[lname].tolist()],
                            dtype=torch.uint8,
                        )
                    )
                enc = encode_rows_v4_gptq_mixed(
                    torch.cat(w_rot_list, dim=0),
                    d,
                    u,
                    torch.cat(nb_list, dim=0),
                    codebook=codebook,
                    perm=perm,
                    refine_passes=refine_passes,
                    hs=hs_ref,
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
                for (entry, lname), w, row_nbits in zip(
                    group_items, w_raw_list, nb_list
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
                        cs_out = fit_post_gptq_col_scale_v4(
                            w,
                            c_part,
                            sc_part,
                            row_nbits,
                            sig_raw,
                            codebook=codebook,
                            col_scale=cs16,
                        )
                    pieces = []
                    for nb in sorted(set(row_nbits.tolist())):
                        rows = (row_nbits == nb).nonzero().flatten()
                        rows_d = rows.to(c_part.device)
                        pieces.append((rows, c_part[rows_d], sc_part[rows_d]))
                    qt = assemble_v4(
                        pieces,
                        row_nbits=row_nbits,
                        k=k_dim,
                        codebook=codebook,
                        col_scale=cs_out,
                        stager=stager,
                    )
                    record_qt(qt)
                    base = entry.ckpt_key.removesuffix(".weight")
                    layer_tensors.update(to_tensors_v4(qt, base))
                del sig_raw, w_raw_list, enc
        else:
            dense_ungrouped = [
                (
                    entry,
                    entry.ckpt_key
                    if entry.ckpt_key.endswith(".weight")
                    else f"{entry.ckpt_key}.weight",
                )
                for entry in dense_entries
            ]

        for entry, lname in dense_ungrouped:
            w = get_f(entry.shard).get_tensor(entry.ckpt_key).to(dev, torch.float32)
            qt = encode_single(w, picks_map[lname], lname, col_scales.get(lname))
            record_qt(qt)
            base = entry.ckpt_key.removesuffix(".weight")
            layer_tensors.update(to_tensors_v4(qt, base))
            del w

        # Group fused entries by experts prefix so `gate_up_proj` + `down_proj` stack cleanly.
        fused_by_pre: dict[str, dict[str, _SourceEntry]] = {}
        for entry in fused_entries:
            parts = fused_expert_parts(entry.ckpt_key)
            assert parts is not None
            fused_by_pre.setdefault(parts[0], {})[parts[1]] = entry

        expert_chunk = 32
        for pre, kinds in sorted(fused_by_pre.items()):
            for kind, entry in kinds.items():
                e_cnt = entry.shape[0]
                k = entry.shape[2]
                sl = get_f(entry.shard).get_slice(entry.ckpt_key)
                if kind == "gate_up_proj":
                    inter = entry.shape[1] // 2
                    members_gu: list[list[HI2V4Tensor]] = [[] for _ in range(e_cnt)]
                    for e0 in range(0, e_cnt, expert_chunk):
                        e1 = min(e_cnt, e0 + expert_chunk)
                        w_blk = sl[e0:e1].to(dev, torch.float32)
                        if calibrated:
                            d_list, u_list, perm_list, hs_list = [], [], [], []
                            w_rot_list, nb_list, cs_list = [], [], []
                            for idx_l, e in enumerate(range(e0, e1)):
                                gname = f"{pre}.{e}.gate_proj.weight"
                                uname = f"{pre}.{e}.up_proj.weight"
                                cs16 = col_scales.get(gname)
                                cs_list.append(cs16)
                                d_e, u_e, p_e, hs_e = get_factor(gname, k, cs16)
                                w_e = w_blk[idx_l]
                                wf = (
                                    w_e * cs16.to(dev, torch.float32)
                                    if cs16 is not None
                                    else w_e
                                )
                                w_rot_list.append(rot_1d(wf))
                                pg = picks_map[gname]
                                pu = picks_map[uname]
                                nb_list.append(
                                    torch.tensor(
                                        [bits[i] for i in torch.cat([pg, pu]).tolist()],
                                        dtype=torch.uint8,
                                        device=dev,
                                    )
                                )
                                d_list.append(d_e)
                                u_list.append(u_e)
                                perm_list.append(p_e)
                                hs_list.append(hs_e)
                            if all(u is not None for u in u_list):
                                enc_b = encode_rows_v4_gptq_batched(
                                    torch.stack(w_rot_list),
                                    torch.stack(d_list),
                                    torch.stack(u_list),  # type: ignore[arg-type]
                                    torch.stack(nb_list),
                                    codebook=codebook,
                                    perm=torch.stack(perm_list)
                                    if all(p is not None for p in perm_list)
                                    else None,
                                    refine_passes=refine_passes,
                                    hs=torch.stack(hs_list)
                                    if all(h is not None for h in hs_list)
                                    else None,
                                )
                                for idx_l, e in enumerate(range(e0, e1)):
                                    nb_cpu = nb_list[idx_l].cpu()
                                    for sl_r, _p_off in (
                                        (slice(0, inter), 0),
                                        (slice(inter, 2 * inter), 1),
                                    ):
                                        nb_p = nb_cpu[sl_r]
                                        c_p = enc_b.codes[idx_l, sl_r]
                                        s_p = enc_b.row_scale[idx_l, sl_r]
                                        pieces = []
                                        for nb_val in sorted(set(nb_p.tolist())):
                                            rows = (nb_p == nb_val).nonzero().flatten()
                                            rows_d = rows.to(dev)
                                            pieces.append(
                                                (rows, c_p[rows_d], s_p[rows_d])
                                            )
                                        qt = assemble_v4(
                                            pieces,
                                            row_nbits=nb_p,
                                            k=k,
                                            codebook=codebook,
                                            col_scale=cs_list[idx_l],
                                            stager=stager,
                                        )
                                        record_qt(qt)
                                        members_gu[e].append(qt)
                            else:
                                for idx_l, e in enumerate(range(e0, e1)):
                                    for sl_r, pname in (
                                        (slice(0, inter), "gate_proj"),
                                        (slice(inter, 2 * inter), "up_proj"),
                                    ):
                                        lname = f"{pre}.{e}.{pname}.weight"
                                        qt = encode_single(
                                            w_blk[idx_l, sl_r],
                                            picks_map[lname],
                                            lname,
                                            cs_list[idx_l],
                                        )
                                        record_qt(qt)
                                        members_gu[e].append(qt)
                        else:
                            for idx_l, e in enumerate(range(e0, e1)):
                                for sl_r, pname in (
                                    (slice(0, inter), "gate_proj"),
                                    (slice(inter, 2 * inter), "up_proj"),
                                ):
                                    lname = f"{pre}.{e}.{pname}.weight"
                                    qt = encode_single(
                                        w_blk[idx_l, sl_r],
                                        picks_map[lname],
                                        lname,
                                        col_scales.get(lname),
                                    )
                                    record_qt(qt)
                                    members_gu[e].append(qt)
                        del w_blk

                    if moe_layout == "stacked":
                        groups_used.add("gate_up")
                        for fld, tens in build_stack_v4(members_gu).items():
                            layer_tensors[f"{pre}.gate_up.hi2v4_{fld}"] = tens
                    else:
                        for e, pair in enumerate(members_gu):
                            for pname, qt in zip(GROUPS["gate_up"], pair):
                                layer_tensors.update(
                                    to_tensors_v4(qt, f"{pre}.{e}.{pname}")
                                )
                    del members_gu
                else:
                    members_dn: list[list[HI2V4Tensor]] = [[] for _ in range(e_cnt)]
                    for e0 in range(0, e_cnt, expert_chunk):
                        e1 = min(e_cnt, e0 + expert_chunk)
                        w_blk = sl[e0:e1].to(dev, torch.float32)
                        if calibrated:
                            d_list, u_list, perm_list, hs_list = [], [], [], []
                            w_rot_list, nb_list, cs_list = [], [], []
                            for idx_l, e in enumerate(range(e0, e1)):
                                dname = f"{pre}.{e}.down_proj.weight"
                                cs16 = col_scales.get(dname)
                                cs_list.append(cs16)
                                d_e, u_e, p_e, hs_e = get_factor(dname, k, cs16)
                                w_e = w_blk[idx_l]
                                wf = (
                                    w_e * cs16.to(dev, torch.float32)
                                    if cs16 is not None
                                    else w_e
                                )
                                w_rot_list.append(rot_1d(wf))
                                pd = picks_map[dname]
                                nb_list.append(
                                    torch.tensor(
                                        [bits[i] for i in pd.tolist()],
                                        dtype=torch.uint8,
                                        device=dev,
                                    )
                                )
                                d_list.append(d_e)
                                u_list.append(u_e)
                                perm_list.append(p_e)
                                hs_list.append(hs_e)
                            if all(u is not None for u in u_list):
                                enc_b = encode_rows_v4_gptq_batched(
                                    torch.stack(w_rot_list),
                                    torch.stack(d_list),
                                    torch.stack(u_list),  # type: ignore[arg-type]
                                    torch.stack(nb_list),
                                    codebook=codebook,
                                    perm=torch.stack(perm_list)
                                    if all(p is not None for p in perm_list)
                                    else None,
                                    refine_passes=refine_passes,
                                    hs=torch.stack(hs_list)
                                    if all(h is not None for h in hs_list)
                                    else None,
                                )
                                for idx_l, e in enumerate(range(e0, e1)):
                                    dname = f"{pre}.{e}.down_proj.weight"
                                    nb_p = nb_list[idx_l].cpu()
                                    c_p = enc_b.codes[idx_l]
                                    s_p = enc_b.row_scale[idx_l]
                                    cs_out = cs_list[idx_l]
                                    lead = leader_map.get(dname)
                                    if (
                                        post_gptq_col_scale
                                        and lead is not None
                                        and lead in sigma_blob
                                    ):
                                        sig_raw = stager.to_device(
                                            _unpack_upper_tri(sigma_blob[lead]),
                                            dev,
                                            torch.float32,
                                        )
                                        cs_out = fit_post_gptq_col_scale_v4(
                                            w_blk[idx_l],
                                            c_p,
                                            s_p,
                                            nb_p,
                                            sig_raw,
                                            codebook=codebook,
                                            col_scale=cs_out,
                                        )
                                        del sig_raw
                                    pieces = []
                                    for nb_val in sorted(set(nb_p.tolist())):
                                        rows = (nb_p == nb_val).nonzero().flatten()
                                        rows_d = rows.to(dev)
                                        pieces.append((rows, c_p[rows_d], s_p[rows_d]))
                                    qt = assemble_v4(
                                        pieces,
                                        row_nbits=nb_p,
                                        k=k,
                                        codebook=codebook,
                                        col_scale=cs_out,
                                        stager=stager,
                                    )
                                    record_qt(qt)
                                    members_dn[e].append(qt)
                            else:
                                for idx_l, e in enumerate(range(e0, e1)):
                                    lname = f"{pre}.{e}.down_proj.weight"
                                    qt = encode_single(
                                        w_blk[idx_l],
                                        picks_map[lname],
                                        lname,
                                        cs_list[idx_l],
                                    )
                                    record_qt(qt)
                                    members_dn[e].append(qt)
                        else:
                            for idx_l, e in enumerate(range(e0, e1)):
                                lname = f"{pre}.{e}.down_proj.weight"
                                qt = encode_single(
                                    w_blk[idx_l],
                                    picks_map[lname],
                                    lname,
                                    col_scales.get(lname),
                                )
                                record_qt(qt)
                                members_dn[e].append(qt)
                        del w_blk

                    if any(
                        p.col_scale is not None for parts in members_dn for p in parts
                    ):
                        for parts in members_dn:
                            for pi, qt in enumerate(parts):
                                if qt.col_scale is None:
                                    parts[pi] = replace(
                                        qt,
                                        col_scale=torch.ones(k, dtype=torch.float16),
                                    )

                    if moe_layout == "stacked":
                        groups_used.add("down")
                        for fld, tens in build_stack_v4(members_dn).items():
                            layer_tensors[f"{pre}.down.hi2v4_{fld}"] = tens
                    else:
                        for e, pair in enumerate(members_dn):
                            layer_tensors.update(
                                to_tensors_v4(pair[0], f"{pre}.{e}.down_proj")
                            )
                    del members_dn

    tmp_st = out_st.with_suffix(".safetensors.tmp")
    save_file(layer_tensors, str(tmp_st), metadata={"format": "pt"})
    os.replace(tmp_st, out_st)
    layer_tensors.clear()
    sigma_blob.clear()
    factors.clear()
    if cleanup_sigma and sigma_path is not None and sigma_path.is_file():
        sigma_path.unlink(missing_ok=True)
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    meta = {
        "fp": fp,
        "file": out_st.name,
        "quantized_layers": q_count,
        "quant_bytes": q_bytes,
        "quant_weights": q_weights,
        "modeled_sum": modeled_sum,
        "total_rows": total_rows,
        "nb_counts": {str(k): v for k, v in nb_counts.items()},
        "groups_used": sorted(groups_used),
    }
    atomic_json(out_meta, meta)
    log(
        f"[streaming phase3] encoded {tag}: {q_count} logical tensors, "
        f"avg_bpw={(q_bytes * 8.0 / max(q_weights, 1)):.3f} (dev={dev})"
    )
    return meta


def _is_engram_table(name: str) -> bool:
    """True for giant Engram embedding tables kept in stock BF16 on CPU/mmap."""
    return (
        "lookup_table" in name
        or "multi_head_embedding" in name
        or name.endswith(".engram_table")
        or ".engram_embeddings." in name
    )


def _is_engram_weight_tensor(name: str, shape: tuple[int, ...], dt_str: str) -> bool:
    """True for 2-D float Engram embedding tables (excludes 1-D int32 token maps)."""
    return (
        _is_engram_table(name) and len(shape) == 2 and dt_str in ("BF16", "F16", "F32")
    )


def _engram_scale_key(weight_key: str) -> str:
    return f"{weight_key.removesuffix('.weight')}.weight_scale_inv"


def quantize_engram_table_int8_tensors(
    src_path: Path,
    key: str,
    *,
    chunk_rows: int = 1_048_576,
    device: str | torch.device = "cpu",
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Stream-quantize a 2-D Engram table to per-row symmetric INT8 + FP16 scales."""
    dev = torch.device(device)
    activate(dev)
    with safe_open(src_path, framework="pt", device="cpu") as f:
        sl = f.get_slice(key)
        shape = tuple(int(d) for d in sl.get_shape())
        if len(shape) != 2:
            raise ValueError(f"{key}: expected 2-D tensor, got shape {shape}")
        n, d = shape
        q_full = torch.empty((n, d), dtype=torch.int8, device="cpu")
        sc_full = torch.empty((n,), dtype=torch.float16, device="cpu")

        err_sq = 0.0
        ref_sq = 0.0
        min_cos = 1.0
        max_row_nmse = 0.0

        with torch.no_grad():
            for s0 in range(0, n, chunk_rows):
                s1 = min(n, s0 + chunk_rows)
                row = sl[s0:s1].to(dev, dtype=torch.float32)
                amax = row.abs().amax(dim=-1)
                sc16 = (amax / 127.0).clamp_min(1e-12).to(torch.float16)
                scf = sc16.float().unsqueeze(-1)
                q = (row / scf).round().clamp(-127, 127).to(torch.int8)
                deq = q.float() * scf

                diff_sq = (row - deq).pow(2).sum(dim=-1)
                row_sq = row.pow(2).sum(dim=-1)
                err_sq += float(diff_sq.sum().item())
                ref_sq += float(row_sq.sum().item())

                zero_row = row_sq == 0
                r_nmse = torch.where(
                    zero_row,
                    torch.zeros_like(diff_sq),
                    diff_sq / row_sq.clamp_min(1e-30),
                )
                if r_nmse.numel():
                    max_row_nmse = max(max_row_nmse, float(r_nmse.max().item()))
                cos_c = torch.where(
                    zero_row,
                    torch.ones_like(diff_sq),
                    F.cosine_similarity(row, deq, dim=-1),
                )
                if cos_c.numel():
                    min_cos = min(min_cos, float(cos_c.min().item()))

                q_full[s0:s1].copy_(q.cpu())
                sc_full[s0:s1].copy_(sc16.cpu())
                del row, amax, sc16, scf, q, deq, diff_sq, row_sq, r_nmse, cos_c

    if dev.type == "cuda":
        with torch.cuda.device(dev):
            torch.cuda.empty_cache()

    nmse = err_sq / max(ref_sq, 1e-30)
    scale_key = _engram_scale_key(key)
    metrics = {
        "key": key,
        "scale_key": scale_key,
        "shape": list(shape),
        "nmse": nmse,
        "max_row_nmse": max_row_nmse,
        "min_cosine": min_cos,
        "int8_bytes": int(q_full.numel() * q_full.element_size()),
        "scale_bytes": int(sc_full.numel() * sc_full.element_size()),
    }
    return {key: q_full, scale_key: sc_full}, metrics


def quantize_checkpoint_engrams_int8(
    ckpt_dir: Path,
    *,
    devices: list[str] | tuple[str, ...] = ("cpu",),
    chunk_rows: int = 1_048_576,
    log=print,
) -> dict[str, Any]:
    """Quantize BF16/FP16 2-D Engram tables inside an exported checkpoint to per-row INT8."""
    t0 = time.time()
    ckpt_dir = Path(ckpt_dir)
    idx_path = ckpt_dir / "model.safetensors.index.json"
    single_path = ckpt_dir / "model.safetensors"
    if idx_path.is_file():
        idx_doc = _read_json(idx_path)
        wmap: dict[str, str] = dict(idx_doc["weight_map"])
    elif single_path.is_file():
        with safe_open(single_path, framework="pt", device="cpu") as f:
            wmap = dict.fromkeys(f.keys(), "model.safetensors")  # noqa: SIM118
        idx_doc = {"metadata": {}, "weight_map": wmap}
    else:
        raise FileNotFoundError(f"{ckpt_dir}: missing model safetensors")

    by_shard: dict[str, list[str]] = {}
    for k, sh in wmap.items():
        by_shard.setdefault(sh, []).append(k)

    target_shards: list[tuple[str, list[str]]] = []
    for sh, sh_keys in sorted(by_shard.items()):
        engram_keys: list[str] = []
        with safe_open(ckpt_dir / sh, framework="pt", device="cpu") as f:
            for k in sh_keys:
                sl = f.get_slice(k)
                shape = tuple(int(d) for d in sl.get_shape())
                dt_str = str(sl.get_dtype())
                if _is_engram_weight_tensor(k, shape, dt_str):
                    engram_keys.append(k)
        if engram_keys:
            target_shards.append((sh, engram_keys))

    dev_spec = ",".join(devices) if devices else "cpu"
    ex = Executor(dev_spec)
    devs = list(ex.devices) or [torch.device("cpu")]

    def _process_one(
        item: tuple[int, str, list[str]],
    ) -> tuple[str, dict[str, int], list[dict[str, Any]]]:
        ti, sh, ekeys = item
        dev = devs[ti % len(devs)]
        activate(dev)
        sh_path = ckpt_dir / sh
        resolved_sh = sh_path.resolve()
        ekey_set = set(ekeys)
        out_tensors: dict[str, torch.Tensor] = {}
        metrics_list: list[dict[str, Any]] = []
        with safe_open(resolved_sh, framework="pt", device="cpu") as f:
            all_keys = list(f.keys())  # noqa: SIM118
            for k in all_keys:
                if k not in ekey_set:
                    out_tensors[k] = f.get_tensor(k)
        for k in ekeys:
            qt_pair, m = quantize_engram_table_int8_tensors(
                resolved_sh, k, chunk_rows=chunk_rows, device=dev
            )
            out_tensors.update(qt_pair)
            metrics_list.append(m)
            log(
                f"[engram int8] {sh} {k} shape={tuple(m['shape'])} "
                f"nmse={m['nmse']:.2e} min_cos={m['min_cosine']:.6f} (dev={dev})"
            )
        tmp_path = sh_path.with_suffix(".engram_int8.tmp")
        with suppress(FileNotFoundError):
            tmp_path.unlink()
        save_file(
            out_tensors,
            str(tmp_path),
            metadata={"format": "pt", "hi2_version": FORMAT_VERSION_V41},
        )
        os.replace(tmp_path, sh_path)
        sizes = {k: int(v.numel() * v.element_size()) for k, v in out_tensors.items()}
        out_tensors.clear()
        gc.collect()
        return sh, sizes, metrics_list

    all_metrics: list[dict[str, Any]] = []
    shard_sizes: dict[str, dict[str, int]] = {}
    if target_shards:
        max_workers = min(len(devs), len(target_shards))
        work_items = [(i, sh, eks) for i, (sh, eks) in enumerate(target_shards)]
        if max_workers > 1:
            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                results = list(pool.map(_process_one, work_items))
        else:
            results = [_process_one(it) for it in work_items]
        for sh, sizes, mlist in results:
            shard_sizes[sh] = sizes
            all_metrics.extend(mlist)
            for k in sizes:
                wmap[k] = sh

    # Recompute exact total_size across all shards for updated index.json + report.
    total_size = 0
    dst_bytes = 0
    for sh, sh_keys in sorted(by_shard.items()):
        sh_path = ckpt_dir / sh
        dst_bytes += int(sh_path.stat().st_size)
        if sh in shard_sizes:
            total_size += sum(shard_sizes[sh].values())
        else:
            with safe_open(sh_path, framework="pt", device="cpu") as f:
                for k in sh_keys:
                    sl = f.get_slice(k)
                    sz = 1
                    for dim in sl.get_shape():
                        sz *= int(dim)
                    sz *= _DTYPE_BYTES.get(str(sl.get_dtype()), 1)
                    total_size += sz

    if idx_path.is_file():
        atomic_json(
            idx_path,
            {"metadata": {"total_size": total_size}, "weight_map": wmap},
        )

    engram_info = {
        "scheme": "per_row_sym_int8",
        "scale_dtype": "float16",
        "tables": len(all_metrics),
        "total_bytes": sum(m["int8_bytes"] + m["scale_bytes"] for m in all_metrics),
        "max_nmse": max((m["nmse"] for m in all_metrics), default=0.0),
        "min_cosine": min((m["min_cosine"] for m in all_metrics), default=1.0),
        "per_table": all_metrics,
        "elapsed_sec": round(time.time() - t0, 2),
    }

    cfg_path = ckpt_dir / "config.json"
    if cfg_path.is_file():
        cfg = _read_json(cfg_path)
        qcfg = cfg.get("quantization_config")
        if isinstance(qcfg, dict):
            qcfg["engram_quant"] = {
                "scheme": "per_row_sym_int8",
                "scale_dtype": "float16",
                "tables": len(all_metrics),
            }
            atomic_json(cfg_path, cfg)

    rep_path = ckpt_dir / "hi2v4_report.json"
    if rep_path.is_file():
        rep = _read_json(rep_path)
        rep["engram_quant"] = engram_info
        rep["dst_safetensors_bytes"] = dst_bytes
        if isinstance(rep.get("quantization_config"), dict):
            rep["quantization_config"]["engram_quant"] = {
                "scheme": "per_row_sym_int8",
                "scale_dtype": "float16",
                "tables": len(all_metrics),
            }
        atomic_json(rep_path, rep)

    return engram_info


def _set_config_fp16(cfg: dict[str, Any]) -> None:
    """Update top-level and nested sub-config dtype fields to float16."""
    for key in ("torch_dtype", "dtype"):
        if key in cfg or key == "torch_dtype":
            cfg[key] = "float16"
    for sub_key in ("text_config", "vision_config"):
        sub = cfg.get(sub_key)
        if isinstance(sub, dict):
            for key in ("torch_dtype", "dtype"):
                if key in sub:
                    sub[key] = "float16"


def _export_sharded_checkpoint(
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
    engram_quant: str = "none",
    devices: list[str] | tuple[str, ...] = ("cpu",),
    log=print,
) -> tuple[dict[str, str], int, int, int, dict[str, Any] | None]:
    """Assemble sharded safetensors on disk with zero-RAM passthrough for untouched shards."""
    enc_dir = workdir / "encoded"
    shards = sorted(set(wmap.values()))
    keys_by_shard: dict[str, list[str]] = {sh: [] for sh in shards}
    for k, sh in wmap.items():
        keys_by_shard[sh].append(k)

    # Map each encoded tag to the first shard containing its source keys (for locality).
    attach_shard: dict[str, str] = {}
    for ck_key, li in layer_of_ckpt.items():
        tag = f"layer_{li:03d}" if li is not None else "non_layer"
        attach_shard.setdefault(tag, wmap[ck_key])

    # Remove stale temporary/pending shards from an interrupted prior export run.
    for stale in dst.glob(".pending-shard-*.safetensors*"):
        stale.unlink(missing_ok=True)

    pending_shards: list[tuple[Path, dict[str, int]]] = []
    emitted_tags: set[str] = set()
    non_quant_count = 0
    total_tensor_bytes = 0
    buf: dict[str, torch.Tensor] = {}
    buf_bytes = 0

    def flush_buf() -> None:
        nonlocal buf_bytes
        if not buf:
            return
        part_path = dst / f".pending-shard-{len(pending_shards):05d}.safetensors"
        tmp_path = dst / f".pending-shard-{len(pending_shards):05d}.safetensors.tmp"
        save_file(
            buf,
            str(tmp_path),
            metadata={"format": "pt", "hi2_version": FORMAT_VERSION_V41},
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
        mark = f".{TENSOR_PREFIX_V4}"
        with safe_open(st_file, framework="pt", device="cpu") as ef:
            groups: dict[str, list[str]] = {}
            for k in ef.keys():  # noqa: SIM118
                base = k.rsplit(mark, 1)[0] if mark in k else k
                groups.setdefault(base, []).append(k)
            for keys_in_group in groups.values():
                grp = {k: ef.get_tensor(k) for k in keys_in_group}
                add_group(grp)
                grp.clear()

    engram_metrics: list[dict[str, Any]] = []
    eq_dev = Executor(",".join(devices) if devices else "cpu").primary

    for sh in shards:
        sh_keys = keys_by_shard[sh]
        tags_here = [
            tag
            for tag, t_sh in attach_shard.items()
            if t_sh == sh and tag not in emitted_tags
        ]
        has_replaced = any(k in replaced_keys for k in sh_keys)
        if not has_replaced and not tags_here:
            needs_cast = False
            engram_weights_here: list[str] = []
            sizes: dict[str, int] = {}
            with open_source(src, sh) as f:
                for k in sh_keys:
                    sl = f.get_slice(k)
                    shape = tuple(int(d) for d in sl.get_shape())
                    dt_str = str(sl.get_dtype())
                    if engram_quant == "int8" and _is_engram_weight_tensor(
                        k, shape, dt_str
                    ):
                        engram_weights_here.append(k)
                    if (
                        dense_dtype == "float16"
                        and dt_str == "BF16"
                        and not _is_engram_table(k)
                    ):
                        needs_cast = True
                        break
                    sz = 1
                    for dim in shape:
                        sz *= dim
                    sz *= _DTYPE_BYTES.get(dt_str, 1)
                    sizes[k] = sz
            if not needs_cast and not engram_weights_here:
                # Passthrough completely untouched shard without reading huge tensors into RAM.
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
                        # Dereference HF snapshot symlinks so hardlinking creates a real file link.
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
                verb = "hardlinked" if linked else "copied"
                log(
                    f"[streaming export] {verb} untouched shard {sh} ({len(sh_keys)} tensors)"
                )
                continue
            if not needs_cast and engram_weights_here:
                part_path = (
                    dst / f".pending-shard-{len(pending_shards):05d}.safetensors"
                )
                tmp_path = (
                    dst / f".pending-shard-{len(pending_shards):05d}.safetensors.tmp"
                )
                with suppress(FileNotFoundError):
                    tmp_path.unlink()
                src_shard = (src / sh).resolve()
                ekey_set = set(engram_weights_here)
                sh_out: dict[str, torch.Tensor] = {}
                with safe_open(src_shard, framework="pt", device="cpu") as f:
                    for k in sh_keys:
                        if k not in ekey_set:
                            sh_out[k] = f.get_tensor(k)
                for k in engram_weights_here:
                    qt_pair, m = quantize_engram_table_int8_tensors(
                        src_shard, k, device=eq_dev
                    )
                    sh_out.update(qt_pair)
                    engram_metrics.append(m)
                    log(
                        f"[streaming export] quantized Engram {k} to INT8 "
                        f"(nmse={m['nmse']:.2e}, min_cos={m['min_cosine']:.6f})"
                    )
                save_file(
                    sh_out,
                    str(tmp_path),
                    metadata={"format": "pt", "hi2_version": FORMAT_VERSION_V41},
                )
                os.replace(tmp_path, part_path)
                sh_sizes = {
                    k: int(v.numel() * v.element_size()) for k, v in sh_out.items()
                }
                total_tensor_bytes += sum(sh_sizes.values())
                non_quant_count += len(sh_out)
                pending_shards.append((part_path, sh_sizes))
                sh_out.clear()
                gc.collect()
                continue

        src_shard = (src / sh).resolve()
        with open_source(src, sh) as f:
            for k in sh_keys:
                if k in replaced_keys:
                    continue
                sl = f.get_slice(k)
                shape = tuple(int(d) for d in sl.get_shape())
                dt_str = str(sl.get_dtype())
                if engram_quant == "int8" and _is_engram_weight_tensor(
                    k, shape, dt_str
                ):
                    qt_pair, m = quantize_engram_table_int8_tensors(
                        src_shard, k, device=eq_dev
                    )
                    engram_metrics.append(m)
                    add_group(qt_pair)
                    non_quant_count += len(qt_pair)
                    continue
                t = f.get_tensor(k)
                if (
                    dense_dtype == "float16"
                    and t.dtype == torch.bfloat16
                    and not _is_engram_table(k)
                ):
                    t = t.to(torch.float16)
                add_tensor(k, t)
                non_quant_count += 1

        for tag in sorted(tags_here):
            emitted_tags.add(tag)
            st_dir = Path(layer_meta_by_tag[tag].get("dir", enc_dir))
            st_file = st_dir / layer_meta_by_tag[tag]["file"]
            emit_encoded_file(st_file)

    for tag in sorted(set(layer_meta_by_tag) - emitted_tags):
        st_dir = Path(layer_meta_by_tag[tag].get("dir", enc_dir))
        st_file = st_dir / layer_meta_by_tag[tag]["file"]
        emit_encoded_file(st_file)
    flush_buf()

    # Remove any old shards from previous interrupted exports before renaming final shards.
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
    engram_summary = None
    if engram_quant == "int8" and engram_metrics:
        engram_summary = {
            "scheme": "per_row_sym_int8",
            "scale_dtype": "float16",
            "tables": len(engram_metrics),
            "total_bytes": sum(
                m["int8_bytes"] + m["scale_bytes"] for m in engram_metrics
            ),
            "max_nmse": max(m["nmse"] for m in engram_metrics),
            "min_cosine": min(m["min_cosine"] for m in engram_metrics),
            "per_table": engram_metrics,
        }
        qcfg_payload = config_payload.get("quantization_config")
        if isinstance(qcfg_payload, dict):
            qcfg_payload["engram_quant"] = {
                "scheme": "per_row_sym_int8",
                "scale_dtype": "float16",
                "tables": len(engram_metrics),
            }
    atomic_json(dst / "config.json", config_payload)
    return weight_map_out, non_quant_count, dst_bytes, total_shards, engram_summary


def quantize_streaming_v4(
    src: Path,
    dst: Path,
    *,
    target_bpw: float = 3.5,
    calib_path: Path | None = None,
    calib_ids: torch.Tensor | None = None,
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
    moe_layout: str = "stacked",
    expert_min_tokens: int = 128,
    max_shard_mb: int = 4096,
    model_dtype: str = "auto",
    dense_dtype: str = "preserve",
    hardlink_untouched: bool = True,
    engram_quant: str = "none",
    qad: bool = False,
    qad_mode: str = "auto",
    qad_steps: int = 100,
    qad_batch: int = 4,
    qad_val: int = 8,
    qad_lr_w: float = 2e-3,
    qad_lr_p: float = 1e-3,
    qad_lr_cb: float = 5e-3,
    qad_lr_cs: float = 1e-3,
    qad_layers: str | None = None,
    qad_cleanup_encoded: bool = False,
    devices: list[str] | tuple[str, ...] = ("cpu",),
    workdir: Path | None = None,
    verify: bool = True,
    include: str | None = None,
    exclude: str | None = None,
    model_factory=None,
    log=print,
) -> dict[str, Any]:
    """Quantize ``src`` in streaming native-dtype mode and export sharded HI2 v4.1 safetensors."""
    t0 = time.time()
    src = Path(src)
    dst = Path(dst)
    dst.mkdir(parents=True, exist_ok=True)
    if bits is None:
        bits = default_bits_v4(target_bpw)
    if moe_layout not in ("stacked", "per-expert"):
        raise ValueError(
            f"moe_layout must be 'stacked' or 'per-expert', got {moe_layout!r}"
        )
    if dense_dtype not in ("preserve", "float16"):
        raise ValueError(
            f"dense_dtype must be 'preserve' or 'float16', got {dense_dtype!r}"
        )
    if engram_quant not in ("none", "int8"):
        raise ValueError(f"engram_quant must be 'none' or 'int8', got {engram_quant!r}")
    workdir = Path(workdir) if workdir is not None else Path(f"{dst}.work")
    workdir.mkdir(parents=True, exist_ok=True)

    incl = re.compile(include) if include else None
    excl_str = exclude if exclude is not None else DEFAULT_EXCLUDE
    excl = re.compile(excl_str)

    wmap = source_map(src)
    dense_entries, fused_entries = _scan_inventory(src, wmap, incl, excl)
    if not dense_entries and not fused_entries:
        raise ValueError(f"{src}: no eligible linear or fused 3-D expert weights found")

    is_moe = bool(fused_entries) or is_moe_model(read_config_dict(src))
    if calib_ids is not None:
        validate_calib_budget(
            int(calib_ids.numel()),
            is_moe=is_moe,
            allow_short_calib=allow_short_calib,
        )
    elif calib_path is not None:
        validate_calib_budget(
            calib_seqs * seq_len,
            is_moe=is_moe,
            allow_short_calib=allow_short_calib,
        )

    dev_spec = ",".join(devices) if devices else "cpu"
    ex = Executor(dev_spec)

    if calib_ids is None and calib_path is not None:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(src)
        calib_ids = _load_token_windows(Path(calib_path), tok, calib_seqs, seq_len)

    calibrated = calib_ids is not None
    calib_tokens = int(calib_ids.numel()) if calib_ids is not None else 0
    if calibrated:
        validate_calib_budget(
            calib_tokens,
            is_moe=is_moe,
            allow_short_calib=allow_short_calib,
        )
    fp = _compute_run_fingerprint(
        src=src,
        target_bpw=target_bpw,
        bits=bits,
        codebook=codebook,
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
        tables, logical_to_source, col_scales, leader_by_layer, cov_summary = (
            _collect_and_tabulate_calibrated(
                src=src,
                workdir=workdir,
                wmap=wmap,
                dense_entries=dense_entries,
                fused_entries=fused_entries,
                calib_ids=calib_ids,  # type: ignore[arg-type]
                bits=bits,
                codebook=codebook,
                smooth=smooth,
                expert_min_tokens=expert_min_tokens,
                model_dtype=model_dtype,
                ex=ex,
                fp=fp,
                model_factory=model_factory,
                log=log,
            )
        )
    else:
        tables, logical_to_source, col_scales, cov_summary = _tabulate_datafree(
            src, dense_entries, fused_entries, bits, codebook, ex, log=log
        )
        leader_by_layer = {}

    table_map = {t.name: t for t in tables}
    weights = expert_weights(table_map) if calibrated else None
    alloc = allocate_global_v4(tables, target_bpw=target_bpw, sensitivity=weights)
    picks_map = alloc.picks

    # Partition encoding jobs by layer index.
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
            layer_metas[tag] = _encode_layer_worker(
                src=src,
                workdir=workdir,
                layer_id=li,
                dense_entries=by_layer_dense.get(li, []),
                fused_entries=by_layer_fused.get(li, []),
                picks_map=picks_map,
                col_scales=col_scales,
                leader_map=leader_by_layer.get(li, {}) if li is not None else {},
                bits=bits,
                codebook=codebook,
                damp=damp,
                act_order=act_order,
                refine_passes=refine_passes,
                post_gptq_col_scale=post_gptq_col_scale,
                moe_layout=moe_layout,
                calibrated=calibrated,
                dev=ex.primary,
                fp=fp,
                qad_resume=bool(qad and calibrated),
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
                out[tag] = _encode_layer_worker(
                    src=src,
                    workdir=workdir,
                    layer_id=li,
                    dense_entries=by_layer_dense.get(li, []),
                    fused_entries=by_layer_fused.get(li, []),
                    picks_map=picks_map,
                    col_scales=col_scales,
                    leader_map=leader_by_layer.get(li, {}) if li is not None else {},
                    bits=bits,
                    codebook=codebook,
                    damp=damp,
                    act_order=act_order,
                    refine_passes=refine_passes,
                    post_gptq_col_scale=post_gptq_col_scale,
                    moe_layout=moe_layout,
                    calibrated=calibrated,
                    dev=dev,
                    fp=fp,
                    qad_resume=bool(qad and calibrated),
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

    qad_summary: dict[str, Any] | None = None
    if qad and calibrated:
        from .qad_streaming_v4 import qad_streaming_layerwise_v4

        layer_metas, qad_summary = qad_streaming_layerwise_v4(
            src=src,
            workdir=workdir,
            wmap=wmap,
            calib_ids=calib_ids,  # type: ignore[arg-type]
            layer_metas=layer_metas,
            bits=bits,
            codebook=codebook,
            moe_layout=moe_layout,
            model_dtype=model_dtype,
            ex=ex,
            fp=fp,
            qad_mode=qad_mode,
            qad_steps=qad_steps,
            qad_batch=qad_batch,
            qad_val=qad_val,
            qad_lr_w=qad_lr_w,
            qad_lr_p=qad_lr_p,
            qad_lr_cb=qad_lr_cb,
            qad_lr_cs=qad_lr_cs,
            qad_layers=qad_layers,
            cleanup_encoded=qad_cleanup_encoded,
            include=include,
            exclude=excl_str,
            model_factory=model_factory,
            log=log,
        )

    q_count = sum(m["quantized_layers"] for m in layer_metas.values())
    q_bytes = sum(m["quant_bytes"] for m in layer_metas.values())
    q_weights = sum(m["quant_weights"] for m in layer_metas.values())
    modeled_sum = sum(m["modeled_sum"] for m in layer_metas.values())
    total_rows = sum(m["total_rows"] for m in layer_metas.values())
    nb_counts = {
        str(b): sum(m["nb_counts"].get(str(b), 0) for m in layer_metas.values())
        for b in bits
    }
    groups_used = sorted(
        {g for m in layer_metas.values() for g in m.get("groups_used", [])}
    )

    cfg = read_config_dict(src)
    qcfg: dict[str, Any] = {
        "quant_method": QUANT_METHOD_V4,
        "format_version": FORMAT_VERSION_V41,
        "spec_version": SPEC_VERSION_V4,
        "mode": "streaming",
        "codebook": codebook,
        "transform": "fwht128_1d",
        "col_seed": SEED_COL,
        "tile": TILE,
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
        qcfg["moe_stacks"] = {g: list(GROUPS[g]) for g in groups_used}
    if dense_dtype != "preserve":
        qcfg["dense_dtype"] = dense_dtype
    cfg["quantization_config"] = qcfg

    replaced_keys = set(layer_of_ckpt)
    _wmap_out, non_quant_count, dst_bytes, total_shards, engram_summary = (
        _export_sharded_checkpoint(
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
            engram_quant=engram_quant,
            devices=devices,
            log=log,
        )
    )

    src_shards = sorted(set(wmap.values()))
    src_bytes = sum((src / sh).stat().st_size for sh in src_shards)
    report: dict[str, Any] = {
        "source": str(src),
        "destination": str(dst),
        "mode": "streaming",
        "model_dtype": model_dtype,
        "dense_dtype": dense_dtype,
        "engram_quant": engram_summary,
        "format_version": FORMAT_VERSION_V41,
        "spec_version": SPEC_VERSION_V4,
        "quantization_config": qcfg,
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
        "export_sec": round(time.time() - t0, 2),
    }
    atomic_json(dst / "hi2v4_report.json", report)

    if verify:
        structural = validate_checkpoint(dst, require_report=True, log=log)
        numerical = verify_checkpoint(src, dst, max_tensors=min(8, q_count), log=log)
        report["verification"] = {
            "structural": structural,
            "numerical": numerical,
        }
        atomic_json(dst / "hi2v4_report.json", report)

    return report


def _tensor_abs_stats(obj: Any) -> tuple[float, bool]:
    """Return ``(max_abs, has_nonfinite)`` across nested tensors."""
    if torch.is_tensor(obj):
        if obj.numel() == 0 or not obj.is_floating_point():
            return 0.0, False
        t = obj.detach()
        finite = bool(torch.isfinite(t).all().item())
        return (float(t.abs().max().item()) if finite else float("inf")), (not finite)
    mx = 0.0
    bad = False
    if isinstance(obj, (tuple, list)):
        for x in obj:
            xm, xb = _tensor_abs_stats(x)
            if xb:
                bad = True
            if xm > mx:
                mx = xm
    return mx, bad


def _make_range_hook(mod_stats: dict[str, dict[str, Any]], key: str):
    rec = mod_stats.setdefault(key, {"in_max": 0.0, "out_max": 0.0, "nonfinite": False})

    def _hook(_mod, inp, out_val):
        im, ib = _tensor_abs_stats(inp)
        om, ob = _tensor_abs_stats(out_val)
        if im > rec["in_max"]:
            rec["in_max"] = im
        if om > rec["out_max"]:
            rec["out_max"] = om
        if ib or ob:
            rec["nonfinite"] = True

    return _hook


def probe_activation_ranges(
    src: Path,
    *,
    calib_path: Path | None = None,
    calib_ids: torch.Tensor | None = None,
    calib_seqs: int = 8,
    seq_len: int = 512,
    model_dtype: str = "auto",
    device: str = "cpu",
    out_path: Path | None = None,
    model_factory=None,
    log=print,
) -> dict[str, Any]:
    """Stream layers once and measure activation ``max|x|`` across dense/MoE/MLA modules."""
    t0 = time.time()
    src = Path(src)
    if calib_ids is None:
        if calib_path is None:
            raise ValueError("provide calib_ids or calib_path for activation probing")
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(src)
        calib_ids = _load_token_windows(Path(calib_path), tok, calib_seqs, seq_len)

    ex = Executor(device)
    dev = ex.primary
    activate(dev)
    stager = PinnedWindow()

    cfg = read_config_dict(src)
    model_type = cfg.get("model_type")
    resolved_dt = resolve_torch_dtype(model_dtype)
    target_dt = resolved_dt if isinstance(resolved_dt, torch.dtype) else None
    wmap = source_map(src)

    model = model_factory() if model_factory is not None else build_meta_model(src)
    model.eval()
    layers_prefix, layers = find_layers(model)
    n_layers = len(layers)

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

    per_layer: list[dict[str, Any]] = []
    global_by_suffix: dict[str, dict[str, float]] = {}
    fp16_overflow: list[str] = []
    fp16_headroom_warn: list[str] = []
    nonfinite_modules: list[str] = []

    for li in range(n_layers):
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
        module_to_device(layer, dev)
        layer.eval()

        mod_stats: dict[str, dict[str, Any]] = {}
        handles = [layer.register_forward_hook(_make_range_hook(mod_stats, "layer"))]
        for mname, mod in layer.named_modules():
            if not mname:
                continue
            if (
                isinstance(mod, torch.nn.Linear)
                or is_fused_experts(mod)
                or mname.rsplit(".", 1)[-1]
                in (
                    "mlp",
                    "self_attn",
                    "engram_layer",
                    "compressed_indexer",
                    "dfly_layer",
                )
            ):
                handles.append(
                    mod.register_forward_hook(_make_range_hook(mod_stats, mname))
                )

        lt = getattr(layer, "attention_type", None)
        override_mask = mask_by_type.get(lt) if lt is not None else None
        ldtype = _layer_activation_dtype(layer, hidden[0].dtype)

        with torch.no_grad():
            for bi in range(len(hidden)):
                h_in = stager.to_device(hidden[bi], dev, ldtype)
                kw = _move_obj(seq_kwargs[bi], dev)
                if override_mask is not None:
                    kw["attention_mask"] = _move_obj(override_mask, dev)
                if lt is not None and lt in pos_emb_per_seq[bi]:
                    kw["position_embeddings"] = _move_obj(pos_emb_per_seq[bi][lt], dev)
                out = layer(h_in, **kw)
                out_t = out[0] if isinstance(out, tuple) else out
                hidden[bi] = stager.to_host(out_t.detach())
                del h_in, kw, out, out_t

        for h in handles:
            h.remove()
        release_module_to_meta(layer)
        open_handles.clear()
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        gc.collect()

        layer_max = max(
            (max(v["in_max"], v["out_max"]) for v in mod_stats.values()), default=0.0
        )
        per_layer.append({"layer": li, "max_abs": layer_max, "modules": mod_stats})
        for sfx, vals in mod_stats.items():
            g = global_by_suffix.setdefault(sfx, {"in_max": 0.0, "out_max": 0.0})
            if vals["in_max"] > g["in_max"]:
                g["in_max"] = vals["in_max"]
            if vals["out_max"] > g["out_max"]:
                g["out_max"] = vals["out_max"]
            peak = max(vals["in_max"], vals["out_max"])
            tag = f"layers.{li}.{sfx}"
            if vals["nonfinite"]:
                nonfinite_modules.append(tag)
            if peak > 65504.0:
                fp16_overflow.append(tag)
            elif peak > 16384.0:
                fp16_headroom_warn.append(tag)

        log(
            f"[probe] layer {li:02d}/{n_layers - 1}: "
            f"layer_out={mod_stats.get('layer', {}).get('out_max', 0.0):.2f} "
            f"peak={layer_max:.2f}"
        )

    summary: dict[str, Any] = {
        "source": str(src),
        "n_layers": n_layers,
        "calib_tokens": int(calib_ids.numel()),
        "device": str(dev),
        "global_by_module": global_by_suffix,
        "fp16_overflow_risk": fp16_overflow,
        "fp16_headroom_warn": fp16_headroom_warn,
        "nonfinite_modules": nonfinite_modules,
        "per_layer": per_layer,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    if out_path is not None:
        atomic_json(Path(out_path), summary)
    return summary
