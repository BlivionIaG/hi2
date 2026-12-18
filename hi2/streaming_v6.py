# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the hi2 project
"""Streaming layer-by-layer HI2 v6.0 (``hi2v6``) quantizer for dense & fused MoE models.

Runs in ``O(1 layer)`` GPU VRAM:
- Closed-loop quantized-prefix ``A8 pertok`` rotated Hessians ``H_q_rot`` (FP64)
- Clean-teacher cross-covariance ``G_cq_rot`` for asymmetric Block-LDLQ (``GPTAQ``)
- Shared per-group Hessian reuse + cold-expert layer-average fallback
- Optional layer-wise ``A8`` ``RFS-Act`` QAD + ``cb3`` 256-stripe LUT tuning
- Sharded ``hi2v6_*`` + ``int8row``/``packedrow`` export + SHA-256 manifest verification
"""

# Nested workers are submitted and joined within the same loop iteration, so
# capturing the current layer's loop variables is intentional.
# ruff: noqa: B023

from __future__ import annotations

import copy
import gc
import hashlib
import json
import math
import os
import shutil
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import ExitStack, contextmanager, nullcontext, suppress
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
    ensure_shard_local,
    open_source,
    source_map,
    validate_checkpoint,
    verify_checkpoint,
)
from .conformance_v6 import write_sha256_manifest_v6
from .encode_v6 import (
    PreparedHessianV6,
    allocate_v6_codes,
    cold_expert_threshold_v5,
    damping_for_name_v5,
    encode_matrix_v6,
    prepare_hessian_bundle_v6,
    resolve_role_rot_v6,
)
from .executor import Executor, activate
from .export_v5 import DEFAULT_ROW_TABLE_INCLUDE
from .export_v6 import _set_submodule_attr, is_eligible_v6, resolve_forced_v6_code
from .format_v5 import (
    GROUPS_V5,
    ROW_TABLE_MODES_V5,
    quantize_row_table_stream_v5,
)
from .format_v6 import (
    CODEBOOKS_V6,
    FORMAT_VERSION_V60,
    FORMAT_VERSION_V61,
    QUANT_METHOD_V6,
    SUPPORTED_ROT_IN_V6,
    SUPPORTED_ROT_OUT_V6,
    SUPPORTED_V6_VERSIONS,
    TENSOR_PREFIX_V6,
    TILE_H_V6,
    TILE_W_V6,
    HI2V6Tensor,
    build_stack_v6,
    code_spec_v6,
    from_tensors_v6,
    split_stack_v6,
    tensor_bpw_v6,
    tensor_nbytes_v6,
    to_tensors_v6,
)
from .hip_ext import get_viterbi_v6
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
    ExpertMLP,
    UnfusedExperts,
    expert_parts,
    fused_expert_parts,
    is_fused_expert_tensor,
    is_moe_w13_name,
    unfuse_experts,
)
from .pinned import PinnedWindow
from .qad_v6 import (
    BatchedQuantizedExpertsV6,
    QuantizedLinearV6QAD,
    can_batch_v6_experts,
    default_qad_lr_v6,
)
from .runtime import atomic_json, atomic_torch_save
from .streaming_common import (
    _DTYPE_BYTES,
    _DTYPE_FROM_STR,
    _capture_layer0,
    _copy_auxiliary_files,
    _layer_activation_dtype,
    _layer_index,
    _load_token_windows,
    _materialize_pre_layers,
    _move_obj,
    _SourceEntry,
)
from .transform import SEED_COL, SEED_ROW, rot_1d
from .numerics import high_precision


def _malloc_trim() -> None:
    """Ask glibc to unmap free non-main arena sub-heaps after merging layer Hessians."""
    try:
        import ctypes

        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass


def _record_datafree_qt_v6(
    full_name: str,
    qt_mat: HI2V6Tensor,
    *,
    moe_layout: str,
    layer_tensors: dict[str, torch.Tensor],
    df_expert_qts: dict[tuple[str, str], dict[int, list[HI2V6Tensor]]],
    groups_used: set[str],
    code_weight_counts: dict[str, int],
) -> tuple[int, int, float]:
    """Serialize or queue one data-free ``HI2V6Tensor`` and return ``(bytes, weights, modeled_sum)``."""
    nb = tensor_nbytes_v6(qt_mat)
    nw = qt_mat.shape[0] * qt_mat.shape[1]
    ms = tensor_bpw_v6(qt_mat) * nw
    u_cids, u_cnts = torch.unique(qt_mat.tile_code_id, return_counts=True)
    for cid_i, cnt_i in zip(u_cids.tolist(), u_cnts.tolist()):
        cn = code_spec_v6(int(cid_i)).name
        code_weight_counts[cn] = code_weight_counts.get(cn, 0) + int(cnt_i) * 256
    ep_df = expert_parts(full_name)
    if ep_df is not None and moe_layout == "stacked":
        pre_df, e_idx_df, pname_df = ep_df
        grp_df = (
            "gate_up"
            if pname_df in ("gate_proj", "up_proj")
            else (
                "w13"
                if pname_df in ("w1", "w3")
                else ("down" if pname_df == "down_proj" else "w2")
            )
        )
        groups_used.add(grp_df)
        df_expert_qts.setdefault((pre_df, grp_df), {}).setdefault(e_idx_df, []).append(
            qt_mat
        )
    else:
        layer_tensors.update(to_tensors_v6(qt_mat, full_name.removesuffix(".weight")))
    return nb, nw, ms


def _slice_v6_row_range(qt: HI2V6Tensor, r0: int, r1: int) -> HI2V6Tensor:
    """Slice a row-contiguous sub-matrix ``[r0:r1, :]`` from ``qt`` without re-encoding."""
    if r0 % TILE_H_V6 or r1 % TILE_H_V6:
        raise ValueError(
            f"Row slice bounds ({r0}, {r1}) must be multiples of {TILE_H_V6}"
        )
    if qt.rot_out > 1 and (r0 % qt.rot_out or (r1 - r0) % qt.rot_out):
        raise ValueError(
            f"Row slice bounds ({r0}, {r1}) must align to rot_out={qt.rot_out}"
        )
    n_kt = qt.shape[1] // TILE_W_V6
    t0 = (r0 // TILE_H_V6) * n_kt
    t1 = (r1 // TILE_H_V6) * n_kt
    to_l = qt.tile_off.to(torch.int64)
    w0, w1 = int(to_l[t0]), int(to_l[t1])
    return HI2V6Tensor(
        codes=qt.codes[w0:w1].clone(),
        tile_off=(to_l[t0 : t1 + 1] - w0).to(torch.int32),
        tile_code_id=qt.tile_code_id[t0:t1].clone(),
        row_scale=qt.row_scale[r0:r1].clone(),
        shape=(r1 - r0, qt.shape[1]),
        rot_in=qt.rot_in,
        rot_out=qt.rot_out,
        outer_svh=qt.outer_svh,
        col_seed=qt.col_seed,
        row_seed=qt.row_seed,
        col_off=qt.col_off,
        row_off=qt.row_off + r0 if qt.rot_out > 1 else qt.row_off,
        cb3_a=None if qt.cb3_a is None else qt.cb3_a.clone(),
        cb3_b=None if qt.cb3_b is None else qt.cb3_b.clone(),
        blk_scale=None if qt.blk_scale is None else qt.blk_scale[r0:r1].clone(),
        blk_k=qt.blk_k,
    )


def _make_batch_capture_hook_v6(
    batch_store: dict[str, torch.Tensor],
    record_ptrs: bool,
    *,
    full_key: str,
    mname: str,
    ptr_map: dict[tuple[str, int, tuple[int, ...]], str],
    mod_group: dict[str, str],
    only_dense: bool = False,
):
    """Capture single-batch activations on GPU keyed by group ID without storing across batches."""
    parent = mname.rsplit(".", 1)[0] if "." in mname else ""
    ep = expert_parts(full_key)
    is_expert = ep is not None
    fixed_gid = (
        f"moe_gu_{ep[0]}_{ep[1]}"
        if ep is not None and ep[2] in ("gate_proj", "up_proj", "w1", "w3")
        else None
    )

    def hook(_mod, inp):
        if only_dense and is_expert:
            return
        x = inp[0].detach()
        if x.numel() == 0:
            return
        if fixed_gid is not None:
            gid = fixed_gid
        elif mname in mod_group:
            gid = mod_group[mname]
        elif record_ptrs:
            pk = (parent, int(x.data_ptr()), tuple(x.shape))
            gid = ptr_map.setdefault(pk, f"g{len(ptr_map)}_{mname}")
        else:
            return
        mod_group[mname] = gid
        if gid not in batch_store:
            batch_store[gid] = x

    return hook


def _scan_inventory_v6(
    src: Path,
    wmap: dict[str, str],
    incl: re.Pattern | None,
    excl: re.Pattern,
    *,
    rot_in: int,
    profile: str,
    p6_re: re.Pattern | None,
    t6_re: re.Pattern | None,
    p8_re: re.Pattern | None,
    rt_re: re.Pattern | None,
) -> tuple[list[_SourceEntry], list[_SourceEntry], dict[str, str]]:
    dense: list[_SourceEntry] = []
    fused: list[_SourceEntry] = []
    forced_codes: dict[str, str] = {}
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
                elif is_eligible_v6(
                    key,
                    shape,
                    dt,
                    incl,
                    excl,
                    rot_in=rot_in,
                    plain6_include=p6_re,
                    tier6_include=t6_re,
                    plain8_include=p8_re,
                    row_table_include=rt_re,
                ):
                    dense.append(_SourceEntry(key, shard, shape, li, "dense"))
                    lname = key if key.endswith(".weight") else f"{key}.weight"
                    forced = resolve_forced_v6_code(
                        lname,
                        profile=profile,
                        plain8_re=p8_re,
                        tier6_re=t6_re,
                        plain6_re=p6_re,
                    )
                    if forced is not None:
                        forced_codes[lname] = forced
    return dense, fused, forced_codes


def _run_layer_forward(
    layer: torch.nn.Module,
    h_in: torch.Tensor,
    kw: dict[str, Any],
) -> torch.Tensor:
    out = layer(h_in, **kw)
    return out[0] if isinstance(out, tuple) else out


def _atomic_save_safetensors(
    tensors: dict[str, torch.Tensor],
    path: Path,
    *,
    metadata: dict[str, str],
) -> None:
    tmp_path = path.with_name(f".{path.name}.tmp")
    try:
        save_file(tensors, str(tmp_path), metadata=metadata)
        os.replace(tmp_path, path)
    finally:
        tmp_path.unlink(missing_ok=True)


def _pack_cpu_cached(val: Any) -> Any:
    if isinstance(val, torch.Tensor):
        return val.detach().cpu()
    if isinstance(val, tuple):
        return tuple(_pack_cpu_cached(v) for v in val)
    return val


def _unpack_cpu_cached(val: Any, device: torch.device) -> Any:
    if isinstance(val, torch.Tensor):
        return val.to(device=device)
    if isinstance(val, tuple):
        return tuple(_unpack_cpu_cached(v, device) for v in val)
    return val


@contextmanager
def _v6_layer_fastpaths(
    layer: torch.nn.Module,
    seq_idx_ref: list[int | None] | None = None,
    *,
    cache_attn: bool = False,
):
    """Apply bit-exact speedups to frozen sparse indexer, PLE, and attention blocks.

    - ``self_attn.indexer``: when ``past_key_values is None`` and ``kv_length // compress_ratio <= block_topk``,
      all complete blocks fit inside ``block_topk`` so every visible causal token is selected; skip the
      O(seq_len) Python ``torch.nonzero()`` loop in O(1) unless pre-hooks require capture.
    - ``ple`` (and ``self_attn`` / ``linear_attn`` when ``cache_attn=True``): when frozen and fed
      constant sequence inputs (``not hidden_states.requires_grad``), run under ``torch.no_grad()`` and
      cache CPU outputs keyed by ``seq_idx_ref[0]``.
    """
    restores: list[tuple[torch.nn.Module, str, Any]] = []
    caches: list[dict[int, Any]] = []

    sa = getattr(layer, "self_attn", None)
    idx_mod = getattr(sa, "indexer", None) if sa is not None else None
    if (
        isinstance(idx_mod, torch.nn.Module)
        and hasattr(idx_mod, "compress_ratio")
        and hasattr(idx_mod, "block_topk")
        and not getattr(idx_mod.forward, "_hi2_fast", False)
    ):
        orig_idx_fwd = idx_mod.forward

        def _fast_indexer_fwd(
            hidden_states: torch.Tensor,
            position_embeddings: Any,
            attention_mask: torch.Tensor | None,
            past_key_values: Any = None,
            *args: Any,
            _mod: torch.nn.Module = idx_mod,
            _orig: Any = orig_idx_fwd,
            **kwargs: Any,
        ) -> torch.Tensor:
            if (
                past_key_values is None
                and attention_mask is not None
                and attention_mask.ndim == 4
                and attention_mask.shape[1] == 1
                and not any(p.requires_grad for p in _mod.parameters())
                and not any(
                    getattr(m, "_forward_pre_hooks", None) for m in _mod.modules()
                )
            ):
                kv_len = int(attention_mask.shape[-1])
                comp = int(getattr(_mod, "compress_ratio", 1))
                topk = int(getattr(_mod, "block_topk", 0))
                if comp > 0 and (kv_len // comp) <= topk:
                    if attention_mask.dtype == torch.bool:
                        return attention_mask
                    if attention_mask.is_floating_point():
                        min_dt = torch.finfo(attention_mask.dtype).min
                        return torch.where(
                            attention_mask == 0,
                            attention_mask.new_zeros(()),
                            min_dt,
                        )
            return _orig(
                hidden_states,
                position_embeddings,
                attention_mask,
                past_key_values,
                *args,
                **kwargs,
            )

        _fast_indexer_fwd._hi2_fast = True  # type: ignore[attr-defined]
        restores.append((idx_mod, "forward", orig_idx_fwd))
        idx_mod.forward = _fast_indexer_fwd  # type: ignore[method-assign]

    def _attach_seq_cache(mod: torch.nn.Module) -> None:
        if (
            seq_idx_ref is None
            or getattr(mod.forward, "_hi2_fast", False)
            or type(mod).forward is torch.nn.Module.forward
        ):
            return
        orig_fwd = mod.forward
        mod_cache: dict[int, Any] = {}
        caches.append(mod_cache)

        def _cached_fwd(
            hidden_states: torch.Tensor,
            *args: Any,
            _mod: torch.nn.Module = mod,
            _orig: Any = orig_fwd,
            _cache: dict[int, Any] = mod_cache,
            _seq_ref: list[int | None] = seq_idx_ref,
            **kwargs: Any,
        ) -> Any:
            frozen = not any(p.requires_grad for p in _mod.parameters())
            has_hooks = any(
                getattr(m, "_forward_pre_hooks", None) for m in _mod.modules()
            )
            has_kv = (
                kwargs.get("past_key_values") is not None
                or kwargs.get("cache_params") is not None
            )
            seq_idx = _seq_ref[0]
            if (
                frozen
                and not has_hooks
                and seq_idx is not None
                and not has_kv
                and not hidden_states.requires_grad
            ):
                cached = _cache.get(seq_idx)
                if cached is not None:
                    return _unpack_cpu_cached(cached, hidden_states.device)
                with torch.no_grad():
                    out = _orig(hidden_states, *args, **kwargs)
                _cache[seq_idx] = _pack_cpu_cached(out)
                return out
            if frozen:
                with torch.no_grad():
                    return _orig(hidden_states, *args, **kwargs)
            return _orig(hidden_states, *args, **kwargs)

        _cached_fwd._hi2_fast = True  # type: ignore[attr-defined]
        restores.append((mod, "forward", orig_fwd))
        mod.forward = _cached_fwd  # type: ignore[method-assign]

    ple_mod = getattr(layer, "ple", None)
    if isinstance(ple_mod, torch.nn.Module):
        _attach_seq_cache(ple_mod)
    if cache_attn:
        for attr in ("self_attn", "linear_attn"):
            sub = getattr(layer, attr, None)
            if isinstance(sub, torch.nn.Module):
                _attach_seq_cache(sub)

    try:
        yield
    finally:
        for mod, attr, orig in restores:
            setattr(mod, attr, orig)
        for c in caches:
            c.clear()


class _BatchedCalibExpertsV6(torch.nn.Module):
    """Chunked-BMM ``UnfusedExperts`` replacement for clean forward and optional A8 Hessian capture."""

    def __init__(
        self,
        experts: UnfusedExperts,
        *,
        ep_prefix: str = "",
        gu_rot_in: int = 128,
        dn_rot_in: int = 128,
        drop_child_weights: bool = False,
    ) -> None:
        super().__init__()
        mlps = [m for m in experts if isinstance(m, ExpertMLP)]
        self.num_experts = len(mlps)
        self.act_fn = experts.act_fn
        self.gated = bool(experts.gated)
        self.acc_fp32 = bool(experts.acc_fp32)
        self.ep_prefix = ep_prefix
        self.gu_rot_in = int(gu_rot_in)
        self.dn_rot_in = int(dn_rot_in)
        self.capture_hess = False

        g0 = mlps[0].gate_proj
        self.inter_dim = int(g0.weight.shape[0])
        self.h_dim = int(g0.weight.shape[1])
        dev = g0.weight.device
        w_dt = g0.weight.dtype

        w_gu = torch.empty(
            (self.num_experts, 2 * self.inter_dim, self.h_dim),
            dtype=w_dt,
            device=dev,
        )
        for e_i, mlp in enumerate(mlps):
            w_gu[e_i, : self.inter_dim].copy_(mlp.gate_proj.weight.detach())
            w_gu[e_i, self.inter_dim :].copy_(mlp.up_proj.weight.detach())
            if drop_child_weights:
                mlp.gate_proj.weight = None  # type: ignore[assignment]
                mlp.up_proj.weight = None  # type: ignore[assignment]
        self.register_buffer("w_gu", w_gu, persistent=False)

        w_dn = torch.empty(
            (self.num_experts, self.h_dim, self.inter_dim),
            dtype=w_dt,
            device=dev,
        )
        for e_i, mlp in enumerate(mlps):
            w_dn[e_i].copy_(mlp.down_proj.weight.detach())
            if drop_child_weights:
                mlp.down_proj.weight = None  # type: ignore[assignment]
        self.register_buffer("w_dn", w_dn, persistent=False)

        self._h_gu: torch.Tensor | None = None
        self._h_dn: torch.Tensor | None = None
        self._n_tok = [0] * self.num_experts

    @torch.no_grad()
    def restore_to_experts(self, orig_experts: UnfusedExperts) -> None:
        mlps = [m for m in orig_experts if isinstance(m, ExpertMLP)]
        for e_i, mlp in enumerate(mlps):
            mlp.gate_proj.weight = torch.nn.Parameter(
                self.w_gu[e_i, : self.inter_dim], requires_grad=False
            )
            mlp.up_proj.weight = torch.nn.Parameter(
                self.w_gu[e_i, self.inter_dim :], requires_grad=False
            )
            mlp.down_proj.weight = torch.nn.Parameter(
                self.w_dn[e_i], requires_grad=False
            )

    def _ensure_hess_buffers(self, dev: torch.device) -> None:
        if self._h_gu is not None and self._h_dn is not None:
            return
        gu_dev = dev
        dn_dev = dev
        if dev.type == "cuda":
            gu_bytes = self.num_experts * self.h_dim * self.h_dim * 4
            dn_bytes = self.num_experts * self.inter_dim * self.inter_dim * 4
            free_bytes = torch.cuda.mem_get_info(dev)[0]
            if free_bytes < gu_bytes + dn_bytes + 2 * 1024**3:
                gu_dev = torch.device("cpu")
                if free_bytes < dn_bytes + 2 * 1024**3:
                    dn_dev = torch.device("cpu")
        self._h_gu = torch.zeros(
            (self.num_experts, self.h_dim, self.h_dim),
            dtype=torch.float32,
            device=gu_dev,
        )
        self._h_dn = torch.zeros(
            (self.num_experts, self.inter_dim, self.inter_dim),
            dtype=torch.float32,
            device=dn_dev,
        )

    @torch.no_grad()
    def export_to_acc(
        self,
        h_acc_w: dict[str, torch.Tensor],
        n_tok_w: dict[str, int],
        k_map_w: dict[str, int],
        ri_map_w: dict[str, int],
        exp_gids_w: set[str],
        *,
        keep_exp_cpu: bool,
    ) -> None:
        if self._h_gu is None or self._h_dn is None:
            return
        for e_i, cnt in enumerate(self._n_tok):
            if cnt <= 0:
                continue
            gid_gu = f"moe_gu_{self.ep_prefix}_{e_i}"
            gid_dn = f"moe_dn_{self.ep_prefix}_{e_i}"
            hg = self._h_gu[e_i].detach()
            hd = self._h_dn[e_i].detach()
            if hg.device.type != "cpu" and (keep_exp_cpu or gid_gu not in h_acc_w):
                hg = hg.cpu()
            if hd.device.type != "cpu" and (keep_exp_cpu or gid_dn not in h_acc_w):
                hd = hd.cpu()
            h_acc_w[gid_gu] = (
                hg
                if gid_gu not in h_acc_w
                else (h_acc_w[gid_gu] + hg.to(h_acc_w[gid_gu].device))
            )
            h_acc_w[gid_dn] = (
                hd
                if gid_dn not in h_acc_w
                else (h_acc_w[gid_dn] + hd.to(h_acc_w[gid_dn].device))
            )
            n_tok_w[gid_gu] = n_tok_w.get(gid_gu, 0) + cnt
            n_tok_w[gid_dn] = n_tok_w.get(gid_dn, 0) + cnt
            k_map_w[gid_gu] = self.h_dim
            k_map_w[gid_dn] = self.inter_dim
            ri_map_w[gid_gu] = self.gu_rot_in
            ri_map_w[gid_dn] = self.dn_rot_in
            exp_gids_w.add(gid_gu)
            exp_gids_w.add(gid_dn)
        dev_h = self._h_gu.device
        self._h_gu = None
        self._h_dn = None
        if dev_h.type == "cuda":
            with torch.cuda.device(dev_h):
                torch.cuda.empty_cache()

    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        orig_shape = hidden_states.shape
        orig_dtype = hidden_states.dtype
        h_2d = hidden_states.reshape(-1, self.h_dim)
        topk_i = top_k_index.reshape(h_2d.shape[0], -1)
        topk_w = top_k_weights.reshape(h_2d.shape[0], -1)
        k = topk_i.shape[-1]
        acc = torch.float32 if self.acc_fp32 else orig_dtype
        out = torch.zeros_like(h_2d, dtype=acc)
        if h_2d.shape[0] == 0 or k == 0:
            return out.to(orig_dtype).reshape(orig_shape)

        x_a8_all: torch.Tensor | None = None
        if self.capture_hess:
            self._ensure_hess_buffers(h_2d.device)
            x_rot = rot_1d(h_2d.to(torch.float32), tile=self.gu_rot_in)
            ax = x_rot.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
            dx = ax / 127.0
            x_a8_all = torch.round(x_rot / dx).clamp(-127.0, 127.0) * dx

        flat = topk_i.reshape(-1)
        order = torch.argsort(flat, stable=True)
        counts = torch.bincount(flat, minlength=self.num_experts).tolist()
        active: list[tuple[int, int, int]] = []
        start = 0
        for e_i, cnt in enumerate(counts):
            if cnt > 0:
                active.append((e_i, start, cnt))
            start += cnt
        if not active:
            return out.to(orig_dtype).reshape(orig_shape)
        active.sort(key=lambda item: item[2])

        dev = h_2d.device
        h_w = h_2d if h_2d.dtype == self.w_gu.dtype else h_2d.to(self.w_gu.dtype)
        chunk_size = 64

        for ci0 in range(0, len(active), chunk_size):
            chunk = active[ci0 : ci0 + chunk_size]
            c_len = len(chunk)
            max_m = max(item[2] for item in chunk)
            e_ids = torch.tensor(
                [item[0] for item in chunk], device=dev, dtype=torch.long
            )
            cnt_t = torch.tensor(
                [item[2] for item in chunk], device=dev, dtype=torch.long
            )
            src_sel = torch.cat([order[s : s + cnt] for _e, s, cnt in chunk], dim=0)
            src_toks = src_sel // k
            src_pos = src_sel % k
            dst_c = torch.repeat_interleave(
                torch.arange(c_len, device=dev, dtype=torch.long), cnt_t
            )
            c_offsets = torch.zeros(c_len + 1, device=dev, dtype=torch.long)
            c_offsets[1:] = torch.cumsum(cnt_t, dim=0)
            dst_m = torch.arange(
                int(src_sel.numel()), device=dev, dtype=torch.long
            ) - torch.repeat_interleave(c_offsets[:-1], cnt_t)

            x_pad = h_w.new_zeros((c_len, max_m, self.h_dim))
            x_pad[dst_c, dst_m] = h_w[src_toks]
            gu_pad = torch.bmm(x_pad, self.w_gu[e_ids].transpose(1, 2))
            gu_valid = gu_pad[dst_c, dst_m]
            gate = gu_valid[:, : self.inter_dim]
            up = gu_valid[:, self.inter_dim :]
            h = self.act_fn(gate, up) if self.gated else (self.act_fn(gate) * up)

            if self.capture_hess:
                assert (
                    x_a8_all is not None
                    and self._h_gu is not None
                    and self._h_dn is not None
                )
                h_rot = rot_1d(h.to(torch.float32), tile=self.dn_rot_in)
                ax_h = h_rot.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
                dx_h = ax_h / 127.0
                h_a8 = torch.round(h_rot / dx_h).clamp(-127.0, 127.0) * dx_h
                h_gu_dev = self._h_gu.device
                h_dn_dev = self._h_dn.device
                sub_c = 16
                for s0 in range(0, c_len, sub_c):
                    s1 = min(c_len, s0 + sub_c)
                    s_len = s1 - s0
                    t0 = int(c_offsets[s0].item())
                    t1 = int(c_offsets[s1].item())
                    s_max_m = max(item[2] for item in chunk[s0:s1])
                    s_dc = dst_c[t0:t1] - s0
                    s_dm = dst_m[t0:t1]
                    s_eids = e_ids[s0:s1]

                    xa_pad = x_a8_all.new_zeros((s_len, s_max_m, self.h_dim))
                    xa_pad[s_dc, s_dm] = x_a8_all[src_toks[t0:t1]]
                    gram_gu = torch.bmm(xa_pad.transpose(1, 2), xa_pad)
                    self._h_gu.index_add_(0, s_eids.to(h_gu_dev), gram_gu.to(h_gu_dev))

                    ha_pad = h_a8.new_zeros((s_len, s_max_m, self.inter_dim))
                    ha_pad[s_dc, s_dm] = h_a8[t0:t1]
                    gram_dn = torch.bmm(ha_pad.transpose(1, 2), ha_pad)
                    self._h_dn.index_add_(0, s_eids.to(h_dn_dev), gram_dn.to(h_dn_dev))

                for e_id, _s, cnt in chunk:
                    self._n_tok[e_id] += cnt

            h_w_cur = h if h.dtype == self.w_dn.dtype else h.to(self.w_dn.dtype)
            h_pad = h_w_cur.new_zeros((c_len, max_m, self.inter_dim))
            h_pad[dst_c, dst_m] = h_w_cur
            y_pad = torch.bmm(h_pad, self.w_dn[e_ids].transpose(1, 2))
            y_valid = y_pad[dst_c, dst_m]
            y_w = (y_valid.to(orig_dtype) * topk_w[src_toks, src_pos, None]).to(
                out.dtype
            )
            out.index_add_(0, src_toks, y_w)

        return out.to(orig_dtype).reshape(orig_shape)


def _install_batched_calib_experts_v6(
    w_layer: torch.nn.Module,
    *,
    rot_in: int = 128,
    rot_out: int = 1,
    elig_mods: list[tuple[str, torch.nn.Linear, str]] | None = None,
    drop_child_weights: bool = False,
) -> tuple[
    list[_BatchedCalibExpertsV6],
    set[str],
    list[tuple[str, UnfusedExperts, _BatchedCalibExpertsV6]],
]:
    """Replace eligible ``UnfusedExperts`` submodules on ``w_layer`` with ``_BatchedCalibExpertsV6``."""
    elig_by_mn = {mn: fk for mn, _m, fk in elig_mods} if elig_mods is not None else None
    candidates: list[tuple[str, UnfusedExperts]] = [
        (name, mod)
        for name, mod in w_layer.named_modules()
        if isinstance(mod, UnfusedExperts)
    ]
    batched_list: list[_BatchedCalibExpertsV6] = []
    batched_prefixes: set[str] = set()
    restores: list[tuple[str, UnfusedExperts, _BatchedCalibExpertsV6]] = []

    for sub_name, exp_mod in candidates:
        mlps = [m for m in exp_mod if isinstance(m, ExpertMLP)]
        if not mlps:
            continue
        g0, u0, d0 = mlps[0].gate_proj, mlps[0].up_proj, mlps[0].down_proj
        if not (
            type(g0) is torch.nn.Linear
            and type(u0) is torch.nn.Linear
            and type(d0) is torch.nn.Linear
            and g0.bias is None
            and u0.bias is None
            and d0.bias is None
        ):
            continue
        inter_d, h_d = tuple(g0.weight.shape)
        if tuple(u0.weight.shape) != (inter_d, h_d) or tuple(d0.weight.shape) != (
            h_d,
            inter_d,
        ):
            continue
        valid = True
        for mlp in mlps[1:]:
            g, u, d = mlp.gate_proj, mlp.up_proj, mlp.down_proj
            if not (
                type(g) is torch.nn.Linear
                and type(u) is torch.nn.Linear
                and type(d) is torch.nn.Linear
                and g.bias is None
                and u.bias is None
                and d.bias is None
                and tuple(g.weight.shape) == (inter_d, h_d)
                and tuple(u.weight.shape) == (inter_d, h_d)
                and tuple(d.weight.shape) == (h_d, inter_d)
            ):
                valid = False
                break
        if not valid:
            continue

        ep_prefix = ""
        gu_ri = int(rot_in)
        dn_ri = int(rot_in)
        if elig_by_mn is not None:
            gu_ris: set[int] = set()
            dn_ris: set[int] = set()
            ep_pres: set[str] = set()
            for e_i in range(len(mlps)):
                for attr, is_dn in (
                    ("gate_proj", False),
                    ("up_proj", False),
                    ("down_proj", True),
                ):
                    mn = f"{sub_name}.{e_i}.{attr}" if sub_name else f"{e_i}.{attr}"
                    fk = elig_by_mn.get(mn)
                    if fk is None:
                        valid = False
                        break
                    ep = expert_parts(fk)
                    if ep is None:
                        valid = False
                        break
                    ep_pres.add(ep[0])
                    ri_e = resolve_role_rot_v6(fk, rot_in=rot_in, rot_out=rot_out)[0]
                    if is_dn:
                        dn_ris.add(ri_e)
                    else:
                        gu_ris.add(ri_e)
                if not valid:
                    break
            if not valid or len(ep_pres) != 1 or len(gu_ris) != 1 or len(dn_ris) != 1:
                continue
            ep_prefix = next(iter(ep_pres))
            gu_ri = next(iter(gu_ris))
            dn_ri = next(iter(dn_ris))

        be = _BatchedCalibExpertsV6(
            exp_mod,
            ep_prefix=ep_prefix,
            gu_rot_in=gu_ri,
            dn_rot_in=dn_ri,
            drop_child_weights=drop_child_weights,
        )
        restores.append((sub_name, exp_mod, be))
        _set_submodule_attr(w_layer, sub_name, be)
        batched_list.append(be)
        batched_prefixes.add(f"{sub_name}." if sub_name else "")

    return batched_list, batched_prefixes, restores


def _install_batched_quantized_experts_v6(
    layer: torch.nn.Module,
    *,
    work_dtype: torch.dtype | None = None,
) -> list[BatchedQuantizedExpertsV6]:
    """Replace eligible quantized ``UnfusedExperts`` submodules on ``layer`` with ``BatchedQuantizedExpertsV6``."""
    installed: list[BatchedQuantizedExpertsV6] = []
    candidates = [
        (name, mod)
        for name, mod in layer.named_modules()
        if isinstance(mod, UnfusedExperts)
    ]
    for sub_name, exp_mod in candidates:
        if not can_batch_v6_experts(exp_mod):
            continue
        be = BatchedQuantizedExpertsV6(exp_mod, work_dtype=work_dtype)
        _set_submodule_attr(layer, sub_name, be)
        installed.append(be)
    return installed


def _run_multi_dev_forward_v6(
    layer: torch.nn.Module,
    hidden_in: list[torch.Tensor],
    *,
    dev: torch.device,
    devs: list[torch.device],
    seq_kwargs: list[dict[str, Any]],
    mask_by_type: dict[str, Any],
    pos_emb_per_seq: list[dict[str, tuple[torch.Tensor, torch.Tensor]]],
    stager: PinnedWindow,
    batch_calib_rot_in: int | None = None,
    batch_calib_rot_out: int = 1,
) -> list[torch.Tensor]:
    """Execute read-only layer forward across ``devs`` with O(1) fastpaths (and optional calib batching)."""
    lt = getattr(layer, "attention_type", None)
    override_mask = mask_by_type.get(lt) if lt is not None else None
    ldtype = _layer_activation_dtype(layer, hidden_in[0].dtype)

    def _fwd_worker(
        w_dev: torch.device, w_layer: torch.nn.Module, seq_indices: list[int]
    ) -> dict[int, torch.Tensor]:
        out_map: dict[int, torch.Tensor] = {}
        dev_ctx_w = torch.cuda.device(w_dev) if w_dev.type == "cuda" else nullcontext()
        restores: list[tuple[str, UnfusedExperts, _BatchedCalibExpertsV6]] = []
        with dev_ctx_w:
            try:
                if batch_calib_rot_in is not None:
                    _bl, _bp, restores = _install_batched_calib_experts_v6(
                        w_layer,
                        rot_in=batch_calib_rot_in,
                        rot_out=batch_calib_rot_out,
                        elig_mods=None,
                        drop_child_weights=True,
                    )
                with torch.no_grad(), _v6_layer_fastpaths(w_layer, cache_attn=False):
                    for bi in seq_indices:
                        h_in = stager.to_device(hidden_in[bi], w_dev, ldtype)
                        kw = _move_obj(seq_kwargs[bi], w_dev)
                        if override_mask is not None:
                            kw["attention_mask"] = _move_obj(override_mask, w_dev)
                        if lt is not None and lt in pos_emb_per_seq[bi]:
                            kw["position_embeddings"] = _move_obj(
                                pos_emb_per_seq[bi][lt], w_dev
                            )
                        out_map[bi] = stager.to_host(
                            _run_layer_forward(w_layer, h_in, kw).detach()
                        )
                        del h_in, kw
                if w_dev.type == "cuda":
                    torch.cuda.synchronize(w_dev)
            finally:
                for sub_name, orig_exp, be in restores:
                    if w_dev == dev:
                        be.restore_to_experts(orig_exp)
                    _set_submodule_attr(w_layer, sub_name, orig_exp)
        return out_map

    if len(devs) == 1 or len(hidden_in) < len(devs):
        out_by_bi = _fwd_worker(dev, layer, list(range(len(hidden_in))))
    else:
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        replicas: dict[torch.device, torch.nn.Module] = {dev: layer}
        for w_dev in devs:
            if w_dev != dev:
                replicas[w_dev] = copy.deepcopy(layer).to(w_dev)
        idxs = list(range(len(hidden_in)))
        chunks = [idxs[wi :: len(devs)] for wi in range(len(devs))]
        out_by_bi = {}
        try:
            with ThreadPoolExecutor(max_workers=len(devs)) as pool:
                futs = [
                    pool.submit(_fwd_worker, w_dev, replicas[w_dev], chunk)
                    for w_dev, chunk in zip(devs, chunks)
                    if chunk
                ]
                for fut in futs:
                    out_by_bi.update(fut.result())
        finally:
            for w_dev, rep_m in replicas.items():
                if w_dev != dev:
                    del rep_m
            replicas.clear()
            if dev.type == "cuda":
                for w_dev in devs:
                    if w_dev.type == "cuda":
                        with torch.cuda.device(w_dev):
                            torch.cuda.empty_cache()

    return [out_by_bi[i] for i in range(len(hidden_in))]


def _load_resumed_layer_tensors_v6(
    li: int | None,
    *,
    enc_dir: Path,
    fmt_ver: str,
    fp: str,
    dense_list: list[_SourceEntry],
    fused_list: list[_SourceEntry],
    layers_prefix: str,
    rot_in: int,
    rot_out: int,
    outer_svh: bool,
    eff_blk_k: int | None,
    moe_layout: str,
    calibrated: bool,
) -> (
    tuple[
        dict[str, tuple[str, HI2V6Tensor]],
        dict[str, torch.Tensor],
        dict[str, Any],
        dict[str, tuple[int, int]],
        dict[str, dict[str, int]],
        set[str],
        dict[str, int],
        dict[str, Any] | None,
    ]
    | None
):
    """Try loading a previously encoded layer (post-PR ``.json`` or pre-PR ``.safetensors``)."""
    tag = f"layer_{li:03d}" if li is not None else "non_layer"
    out_st = enc_dir / f"{tag}.safetensors"
    if not out_st.is_file():
        return None
    out_meta_p = enc_dir / f"{tag}.json"
    qad_meta_info: dict[str, Any] | None = None
    if out_meta_p.is_file():
        try:
            meta_j = json.loads(out_meta_p.read_text())
        except Exception:
            return None
        if meta_j.get("fp") != fp:
            return None
        qad_meta_info = meta_j.get("qad_log")

    try:
        with safe_open(out_st, framework="pt", device="cpu") as ef:
            ef_meta = ef.metadata() or {}
            if ef_meta.get("hi2_version") != fmt_ver:
                return None
            raw_tensors = {k: ef.get_tensor(k) for k in ef.keys()}  # noqa: SIM118
    except Exception:
        return None

    norm_path = enc_dir / f"{tag}_norms.safetensors"
    layer_norm_ovs: dict[str, torch.Tensor] = {}
    if norm_path.is_file():
        try:
            with safe_open(norm_path, framework="pt", device="cpu") as nf:
                layer_norm_ovs = {k: nf.get_tensor(k) for k in nf.keys()}  # noqa: SIM118
        except Exception:
            return None

    def _mname_for(full_key: str) -> str:
        if li is not None and calibrated:
            return full_key.removeprefix(f"{layers_prefix}.{li}.").removesuffix(
                ".weight"
            )
        return full_key

    expected_dense: list[tuple[str, str, tuple[int, int]]] = []
    # (pre, grp) -> e_idx -> list[(pname, mname, full_key, (r, k))]
    expected_stacks: dict[
        tuple[str, str], dict[int, list[tuple[str, str, str, tuple[int, int]]]]
    ] = {}

    for ent in dense_list:
        lname = ent.ckpt_key
        mname = _mname_for(lname)
        exp_sh = (int(ent.shape[0]), int(ent.shape[1]))
        ep = expert_parts(lname)
        if ep is not None and moe_layout == "stacked":
            pre, e_idx, pname = ep
            grp = (
                "gate_up"
                if pname in ("gate_proj", "up_proj")
                else (
                    "w13"
                    if pname in ("w1", "w3")
                    else ("down" if pname == "down_proj" else "w2")
                )
            )
            expected_stacks.setdefault((pre, grp), {}).setdefault(e_idx, []).append(
                (pname, mname, lname, exp_sh)
            )
        else:
            expected_dense.append((mname, lname, exp_sh))

    for ent in fused_list:
        fparts = fused_expert_parts(ent.ckpt_key)
        if fparts is None:
            continue
        pre_f, kind_f = fparts
        e_cnt = int(ent.shape[0])
        k_f = int(ent.shape[2])
        if kind_f in ("gate_up_proj", "w13"):
            inter = int(ent.shape[1]) // 2
            pnames = (
                ("gate_proj", "up_proj") if kind_f == "gate_up_proj" else ("w1", "w3")
            )
            slices_info = [(pnames[0], (inter, k_f)), (pnames[1], (inter, k_f))]
            grp = "gate_up" if kind_f == "gate_up_proj" else "w13"
        else:
            p_dn = "down_proj" if kind_f == "down_proj" else "w2"
            slices_info = [(p_dn, (int(ent.shape[1]), k_f))]
            grp = "down" if kind_f == "down_proj" else "w2"
        for e_idx in range(e_cnt):
            for pname, exp_sh in slices_info:
                lname = f"{pre_f}.{e_idx}.{pname}.weight"
                mname = _mname_for(lname)
                if moe_layout == "stacked":
                    expected_stacks.setdefault((pre_f, grp), {}).setdefault(
                        e_idx, []
                    ).append((pname, mname, lname, exp_sh))
                else:
                    expected_dense.append((mname, lname, exp_sh))

    encoded_by_mod: dict[str, tuple[str, HI2V6Tensor]] = {}
    rot_map_d: dict[str, tuple[int, int]] = {}
    layer_overrides_d: dict[str, dict[str, int]] = {}
    groups_used_d: set[str] = set()
    code_counts_d: dict[str, int] = {}
    q_cnt, q_b, q_w, mod_s = 0, 0, 0, 0.0

    def _record_qt(mname: str, full_key: str, qt: HI2V6Tensor) -> None:
        nonlocal q_cnt, q_b, q_w, mod_s
        encoded_by_mod[mname] = (full_key, qt)
        q_cnt += 1
        q_b += tensor_nbytes_v6(qt)
        nw = qt.shape[0] * qt.shape[1]
        q_w += nw
        mod_s += tensor_bpw_v6(qt) * nw
        u_cids, u_cnts = torch.unique(qt.tile_code_id, return_counts=True)
        for cid_i, cnt_i in zip(u_cids.tolist(), u_cnts.tolist()):
            cn = code_spec_v6(int(cid_i)).name
            code_counts_d[cn] = code_counts_d.get(cn, 0) + int(cnt_i) * 256

    try:
        for mname, full_key, exp_sh in expected_dense:
            ri, ro = resolve_role_rot_v6(full_key, rot_in=rot_in, rot_out=rot_out)
            rot_map_d[full_key] = (ri, ro)
            if ri != rot_in or ro != 1:
                layer_overrides_d[full_key.removesuffix(".weight")] = {
                    "rot_in": ri,
                    "rot_out": ro,
                }
            qt = from_tensors_v6(
                raw_tensors,
                full_key.removesuffix(".weight"),
                rot_in=ri,
                rot_out=ro,
                outer_svh=outer_svh,
                col_seed=SEED_COL,
                row_seed=SEED_ROW,
            )
            if tuple(qt.shape) != exp_sh:
                return None
            if eff_blk_k is not None and qt.blk_scale is None:
                return None
            _record_qt(mname, full_key, qt)

        mark = f".{TENSOR_PREFIX_V6}"
        for (pre, grp), by_e in sorted(expected_stacks.items()):
            groups_used_d.add(grp)
            st_pre = f"{pre}.{grp}{mark}"
            sub_d = {
                k[len(st_pre) :]: v
                for k, v in raw_tensors.items()
                if k.startswith(st_pre)
            }
            if not sub_d:
                return None
            e_indices = sorted(by_e)
            nparts = len(by_e[e_indices[0]])
            sample_fk = by_e[e_indices[0]][0][2]
            ri, ro = resolve_role_rot_v6(sample_fk, rot_in=rot_in, rot_out=rot_out)
            split_e = split_stack_v6(
                sub_d,
                nparts,
                rot_in=ri,
                rot_out=ro,
                outer_svh=outer_svh,
                col_seed=SEED_COL,
                row_seed=SEED_ROW,
            )
            if len(split_e) != len(e_indices):
                return None
            if rot_out > 1 and grp in ("down", "w2"):
                layer_overrides_d[f"{pre}.{grp}"] = {"rot_in": ri, "rot_out": ro}
            for e_idx, parts_qts in zip(e_indices, split_e):
                # Parts in build_stack_v6 match sorted(by_mod) or slice order (both sorted by pname)
                parts_meta = sorted(by_e[e_idx], key=lambda x: x[0])
                if len(parts_qts) != len(parts_meta):
                    return None
                for qt, (_pname, mname, full_key, exp_sh) in zip(parts_qts, parts_meta):
                    ri_m, ro_m = resolve_role_rot_v6(
                        full_key, rot_in=rot_in, rot_out=rot_out
                    )
                    rot_map_d[full_key] = (ri_m, ro_m)
                    if ri_m != rot_in or ro_m != 1:
                        layer_overrides_d[full_key.removesuffix(".weight")] = {
                            "rot_in": ri_m,
                            "rot_out": ro_m,
                        }
                    if tuple(qt.shape) != exp_sh:
                        return None
                    if eff_blk_k is not None and qt.blk_scale is None:
                        return None
                    _record_qt(mname, full_key, qt)
    except (KeyError, ValueError, RuntimeError):
        return None

    layer_meta = {
        "fp": fp,
        "dir": str(enc_dir),
        "file": out_st.name,
        "quantized_layers": q_cnt,
        "quant_bytes": q_b,
        "quant_weights": q_w,
        "modeled_sum": mod_s,
    }
    return (
        encoded_by_mod,
        layer_norm_ovs,
        layer_meta,
        rot_map_d,
        layer_overrides_d,
        groups_used_d,
        code_counts_d,
        qad_meta_info,
    )


def _export_sharded_checkpoint_v6(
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
    norm_overrides: dict[str, torch.Tensor] | None = None,
    format_version: str = FORMAT_VERSION_V60,
) -> tuple[dict[str, str], int, int, int, list[dict[str, Any]] | None]:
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
    mark = f".{TENSOR_PREFIX_V6}"

    def flush_buf() -> None:
        nonlocal buf_bytes
        if not buf:
            return
        part_path = dst / f".pending-shard-{len(pending_shards):05d}.safetensors"
        tmp_path = dst / f".pending-shard-{len(pending_shards):05d}.safetensors.tmp"
        save_file(
            buf,
            str(tmp_path),
            metadata={"format": "pt", "hi2_version": format_version},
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
    norm_ovs = norm_overrides or {}

    for sh in shards:
        sh_keys = keys_by_shard[sh]
        tags_here = sorted(
            tag
            for tag, t_sh in attach_shard.items()
            if t_sh == sh and tag not in emitted_tags
        )
        has_replaced = any(k in replaced_keys for k in sh_keys)
        has_norm_ov = any(k in norm_ovs for k in sh_keys)
        if not has_replaced and not tags_here and not has_norm_ov:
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
                src_shard = ensure_shard_local(src, sh)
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

        with open_source(src, sh) as f:
            src_shard: Path | None = None
            for k in sh_keys:
                if k in replaced_keys:
                    continue
                sl = f.get_slice(k)
                shape = tuple(int(d) for d in sl.get_shape())
                dt_str = str(sl.get_dtype())
                if is_rt_candidate(k, shape, dt_str):
                    if src_shard is None:
                        src_shard = ensure_shard_local(src, sh)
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
                t = norm_ovs[k] if k in norm_ovs else f.get_tensor(k)
                if dense_dtype == "float16" and t.dtype == torch.bfloat16:
                    t = t.to(torch.float16)
                add_group({k: t})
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

    atomic_json(dst / "config.json", config_payload)
    _copy_auxiliary_files(src, dst)
    return (
        weight_map_out,
        non_quant_count,
        dst_bytes,
        total_shards,
        rt_metrics or None,
    )


def quantize_streaming_v6(
    src: Path,
    dst: Path,
    *,
    format_version: str = FORMAT_VERSION_V61,
    blk_k: int | None = None,
    moe_down_bpw: float | None = None,
    expert_protect_frac: float = 0.0,
    expert_protect_bpw: float | None = None,
    target_bpw: float = 3.0,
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
    expert_min_tokens: int = 128,
    moe_layout: str = "auto",
    max_shard_mb: int = 4096,
    dense_dtype: str = "preserve",
    hardlink_untouched: bool = True,
    qad: bool = True,
    qad_steps: int = 64,
    qad_batch: int = 4,
    qad_val: int = 8,
    qad_lr_p: float | None = None,
    qad_lr_cb: float = 1e-2,
    devices: list[str] | tuple[str, ...] = ("cpu",),
    workdir: Path | None = None,
    resume: bool = True,
    verify: bool = True,
    include: str | None = None,
    exclude: str | None = None,
    model_dtype: str = "auto",
    model_factory=None,
    log=print,
) -> dict[str, Any]:
    """Layer-by-layer closed-loop HI2 v6.0 streaming exporter (``A8 GPTAQ`` + ``RFS-Act``)."""
    t0 = time.time()
    src, dst = Path(src), Path(dst)
    dst.mkdir(parents=True, exist_ok=True)
    if workdir is None:
        workdir = dst / ".hi2v6_work"
    workdir = Path(workdir)
    enc_dir = workdir / "encoded"
    enc_dir.mkdir(parents=True, exist_ok=True)

    if str(format_version) not in SUPPORTED_V6_VERSIONS:
        raise ValueError(
            f"format_version must be in {SUPPORTED_V6_VERSIONS}, got {format_version!r}"
        )
    fmt_ver = str(format_version)
    if rot_in not in SUPPORTED_ROT_IN_V6:
        raise ValueError(f"rot_in must be in {SUPPORTED_ROT_IN_V6}, got {rot_in}")
    eff_blk_k = (
        (int(blk_k) if blk_k is not None else int(rot_in))
        if fmt_ver == FORMAT_VERSION_V61
        else None
    )

    def _blk_k_for_rot(ri: int) -> int | None:
        if eff_blk_k is None:
            return None
        return ri if eff_blk_k == rot_in else eff_blk_k

    if rot_out not in SUPPORTED_ROT_OUT_V6:
        raise ValueError(f"rot_out must be in {SUPPORTED_ROT_OUT_V6}, got {rot_out}")
    if row_table_quant not in ROW_TABLE_MODES_V5:
        raise ValueError(
            f"row_table_quant must be in {ROW_TABLE_MODES_V5}, got {row_table_quant!r}"
        )

    ex = Executor(",".join(devices) if devices else "cpu")
    dev = ex.primary
    activate(dev)
    stager = PinnedWindow()

    src_cfg = read_config_dict(src)
    is_moe = is_moe_model(src_cfg)
    wmap = source_map(src)
    incl = re.compile(include) if include else None
    excl = re.compile(exclude if exclude is not None else DEFAULT_EXCLUDE)
    p6_re = re.compile(plain6_include) if plain6_include else None
    t6_re = re.compile(tier6_include) if tier6_include else None
    p8_re = re.compile(plain8_include) if plain8_include else None
    rt_pat = (
        row_table_include
        if row_table_include is not None
        else DEFAULT_ROW_TABLE_INCLUDE
    )
    rt_re = re.compile(rt_pat) if row_table_quant != "none" else None

    dense_entries, fused_entries, forced_codes = _scan_inventory_v6(
        src,
        wmap,
        incl,
        excl,
        rot_in=rot_in,
        profile=profile,
        p6_re=p6_re,
        t6_re=t6_re,
        p8_re=p8_re,
        rt_re=rt_re,
    )
    if not dense_entries and not fused_entries:
        raise ValueError(f"{src}: no eligible weights for HI2 v6.0 streaming")

    if moe_layout == "auto":
        moe_layout = "stacked" if fused_entries else "per-expert"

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

    model_type = src_cfg.get("model_type")
    resolved_dt = resolve_torch_dtype(model_dtype)
    target_dt = resolved_dt if isinstance(resolved_dt, torch.dtype) else None
    meta_model = None
    layers = None
    layers_prefix = "model.layers"
    hidden_q: list[torch.Tensor] = []
    hidden_c: list[torch.Tensor] = []
    seq_kwargs: list[dict[str, Any]] = []
    mask_by_type: dict[str, Any] = {}
    pos_emb_per_seq: list[dict[str, tuple[torch.Tensor, torch.Tensor]]] = []
    if calibrated:
        meta_model = (
            model_factory() if model_factory is not None else build_meta_model(src)
        )
        meta_model.eval()
        layers_prefix, layers = find_layers(meta_model)
        _materialize_pre_layers(
            meta_model,
            layers_prefix,
            src,
            wmap,
            model_type=model_type,
            target_dtype=target_dt,
        )
        assert calib_ids is not None
        hidden_q, seq_kwargs, mask_by_type, pos_emb_per_seq = _capture_layer0(
            meta_model, layers, layers_prefix, calib_ids, src_cfg
        )
        hidden_c = [h.clone() for h in hidden_q]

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
        set(layer_of_ckpt.values()), key=lambda x: -1 if x is None else x
    )

    rot_map: dict[str, tuple[int, int]] = {}
    layer_overrides: dict[str, dict[str, int]] = {}
    layer_metas: dict[str, dict[str, Any]] = {}
    norm_overrides: dict[str, torch.Tensor] = {}
    code_weight_counts: dict[str, int] = {}
    groups_used: set[str] = set()
    qad_improved_layers = 0
    qad_kept_layers = 0
    qad_layer_logs: dict[str, dict[str, Any]] = {}
    t_qad_total = 0.0
    last_cal_layer = max((idx for idx in job_layers if idx is not None), default=None)
    calib_digest: str | None = None
    if calib_ids is not None:
        c_cpu = calib_ids.detach().cpu().contiguous()
        calib_digest = hashlib.sha256(bytes(c_cpu.untyped_storage())).hexdigest()
    elif calib_path is not None:
        cp_res = Path(calib_path).resolve()
        try:
            st_cp = cp_res.stat()
            calib_digest = f"{cp_res}:{st_cp.st_size}:{st_cp.st_mtime_ns}"
        except OSError:
            calib_digest = str(cp_res)

    fp = hashlib.sha256(
        json.dumps(
            {
                "src": str(src.resolve()),
                "format_version": fmt_ver,
                "target_bpw": target_bpw,
                "profile": profile,
                "rot_in": rot_in,
                "rot_out": rot_out,
                "outer_svh": outer_svh,
                "blk_k": eff_blk_k,
                "moe_down_bpw": moe_down_bpw,
                "expert_protect_frac": expert_protect_frac,
                "expert_protect_bpw": expert_protect_bpw,
                "moe_layout": moe_layout,
                "damp": float(damp),
                "plain6_include": plain6_include,
                "tier6_include": tier6_include,
                "plain8_include": plain8_include,
                "row_table_quant": row_table_quant,
                "row_table_include": row_table_include,
                "row_table_bits": int(row_table_bits),
                "include": include,
                "exclude": exclude,
                "expert_min_tokens": int(expert_min_tokens),
                "model_dtype": model_dtype,
                "dense_dtype": dense_dtype,
                "qad": bool(calibrated and qad and qad_steps > 0),
                "qad_steps": int(qad_steps),
                "qad_batch": int(qad_batch),
                "qad_val": int(qad_val),
                "qad_lr_p": qad_lr_p,
                "qad_lr_cb": float(qad_lr_cb),
                "calib_tokens": calib_tokens,
                "calib_seqs": int(calib_seqs),
                "seq_len": int(seq_len),
                "calib_digest": calib_digest,
            },
            sort_keys=True,
        ).encode()
    ).hexdigest()[:12]

    state_path = enc_dir / "resume_state.pt"
    saved_state: dict[str, Any] | None = None
    if resume and calibrated and state_path.is_file():
        try:
            loaded_st = torch.load(state_path, map_location="cpu", weights_only=True)
            if isinstance(loaded_st, dict) and loaded_st.get("fp") == fp:
                saved_state = loaded_st
                log(
                    f"[hi2v6] found resume_state.pt at layer_{int(saved_state['last_layer_idx']):03d}"
                )
        except Exception as exc:
            log(f"[hi2v6] ignoring unreadable resume_state.pt ({exc})")

    for li in job_layers:
        tag = f"layer_{li:03d}" if li is not None else "non_layer"
        if resume:
            resumed = _load_resumed_layer_tensors_v6(
                li,
                enc_dir=enc_dir,
                fmt_ver=fmt_ver,
                fp=fp,
                dense_list=by_layer_dense.get(li, []),
                fused_list=by_layer_fused.get(li, []),
                layers_prefix=layers_prefix,
                rot_in=rot_in,
                rot_out=rot_out,
                outer_svh=outer_svh,
                eff_blk_k=eff_blk_k,
                moe_layout=moe_layout,
                calibrated=calibrated,
            )
            if resumed is not None:
                (
                    encoded_by_mod_r,
                    layer_norm_ovs_r,
                    layer_meta_r,
                    rot_map_r,
                    overrides_r,
                    groups_r,
                    counts_r,
                    qad_log_r,
                ) = resumed
                rot_map.update(rot_map_r)
                layer_overrides.update(overrides_r)
                groups_used.update(groups_r)
                for cn, cnt_c in counts_r.items():
                    code_weight_counts[cn] = code_weight_counts.get(cn, 0) + cnt_c
                norm_overrides.update(layer_norm_ovs_r)
                layer_metas[tag] = layer_meta_r

                if qad_log_r is not None:
                    qad_layer_logs[tag] = qad_log_r
                    if qad_log_r.get("accepted"):
                        qad_improved_layers += 1
                    else:
                        qad_kept_layers += 1
                elif calibrated and qad and qad_steps > 0 and li is not None:
                    if layer_norm_ovs_r:
                        qad_improved_layers += 1
                        qad_layer_logs[tag] = {
                            "base_val_mse": None,
                            "post_val_mse": None,
                            "accepted": True,
                            "skipped_steps": 0,
                            "elapsed_sec": 0.0,
                            "resumed": True,
                        }
                    else:
                        qad_kept_layers += 1
                        qad_layer_logs[tag] = {
                            "base_val_mse": None,
                            "post_val_mse": None,
                            "accepted": False,
                            "skipped_steps": 0,
                            "elapsed_sec": 0.0,
                            "resumed": True,
                        }

                if li is None or not calibrated:
                    log(
                        f"[hi2v6] {tag}: resumed ({layer_meta_r['quantized_layers']} tensors)"
                    )
                    continue

                saved_li = (
                    int(saved_state["last_layer_idx"])
                    if saved_state is not None
                    else -1
                )
                if saved_state is not None and li <= saved_li:
                    if li == saved_li:
                        hidden_q = [h.clone() for h in saved_state["hidden_q"]]
                        hidden_c = [h.clone() for h in saved_state["hidden_c"]]
                        log(
                            f"[hi2v6] {tag}: resumed from resume_state.pt (skipping forward)"
                        )
                    else:
                        log(f"[hi2v6] {tag}: resumed (cached before state)")
                    continue

                # Pre-PR workdir or layers past saved_state: replay clean hidden_c + quantized hidden_q
                t_res0 = time.time()
                assert layers is not None
                layer_r = layers[li]
                materialize_module_from_safetensors(
                    layer_r,
                    f"{layers_prefix}.{li}",
                    src,
                    wmap,
                    model_type=model_type,
                    target_dtype=target_dt,
                )
                unfuse_experts(layer_r)
                layer_r.to(dev)
                layer_r.eval()
                rep_devs = list(ex.devices) if ex.devices else [dev]
                if li != last_cal_layer:
                    hidden_c = _run_multi_dev_forward_v6(
                        layer_r,
                        hidden_c,
                        dev=dev,
                        devs=rep_devs,
                        seq_kwargs=seq_kwargs,
                        mask_by_type=mask_by_type,
                        pos_emb_per_seq=pos_emb_per_seq,
                        stager=stager,
                        batch_calib_rot_in=rot_in,
                        batch_calib_rot_out=rot_out,
                    )
                    ldtype_r = _layer_activation_dtype(layer_r, hidden_q[0].dtype)
                    wd_r = (
                        torch.bfloat16 if ldtype_r == torch.bfloat16 else torch.float32
                    )
                    for mname_r, (_fk_r, qt_r) in encoded_by_mod_r.items():
                        qm_r = QuantizedLinearV6QAD(
                            qt_r,
                            device=dev,
                            rfs_a=0.06,
                            tune_cb3=False,
                            work_dtype=wd_r,
                        )
                        _set_submodule_attr(layer_r, mname_r, qm_r)
                    if layer_norm_ovs_r:
                        prefix_li = f"{layers_prefix}.{li}."
                        with torch.no_grad():
                            for pn_r, p_r in layer_r.named_parameters():
                                full_nk = f"{prefix_li}{pn_r}"
                                if full_nk in layer_norm_ovs_r:
                                    p_r.data.copy_(
                                        layer_norm_ovs_r[full_nk].to(
                                            device=p_r.device, dtype=p_r.dtype
                                        )
                                    )
                    _install_batched_quantized_experts_v6(layer_r, work_dtype=wd_r)
                    hidden_q = _run_multi_dev_forward_v6(
                        layer_r,
                        hidden_q,
                        dev=dev,
                        devs=rep_devs,
                        seq_kwargs=seq_kwargs,
                        mask_by_type=mask_by_type,
                        pos_emb_per_seq=pos_emb_per_seq,
                        stager=stager,
                    )
                release_module_to_meta(layer_r)
                del encoded_by_mod_r
                if dev.type == "cuda":
                    torch.cuda.empty_cache()
                gc.collect()
                atomic_torch_save(
                    {
                        "fp": fp,
                        "last_layer_idx": li,
                        "hidden_q": [h.cpu() for h in hidden_q],
                        "hidden_c": [h.cpu() for h in hidden_c],
                    },
                    state_path,
                )
                atomic_json(
                    enc_dir / f"{tag}.json",
                    {**layer_meta_r, "qad_log": qad_layer_logs.get(tag)},
                )
                log(f"[hi2v6] {tag}: resumed + replayed ({time.time() - t_res0:.1f}s)")
                continue

        if li is None or not calibrated:
            # Non-layer or data-free layers encode directly from source safetensors on dev
            df_tensors: dict[str, torch.Tensor] = {}
            df_expert_qts: dict[tuple[str, str], dict[int, list[HI2V6Tensor]]] = {}
            q_cnt, q_b, q_w, mod_s = 0, 0, 0, 0.0

            for ent in by_layer_dense.get(li, []):
                with open_source(src, ent.shard) as f:
                    w = f.get_tensor(ent.ckpt_key).to(dev, torch.float32)
                lname = ent.ckpt_key
                ri, ro = resolve_role_rot_v6(lname, rot_in=rot_in, rot_out=rot_out)
                rot_map[lname] = (ri, ro)
                if ri != rot_in or ro != 1:
                    layer_overrides[lname.removesuffix(".weight")] = {
                        "rot_in": ri,
                        "rot_out": ro,
                    }
                forced_df = forced_codes.get(lname) or resolve_forced_v6_code(
                    lname,
                    profile=profile,
                    plain8_re=p8_re,
                    tier6_re=t6_re,
                    plain6_re=p6_re,
                )
                tc = allocate_v6_codes(
                    rot_1d(w, tile=ri),
                    None,
                    target_bpw=target_bpw,
                    profile=profile,
                    use_sensitivity=use_sensitivity,
                    force_code_name=forced_df,
                )
                qt = encode_matrix_v6(
                    w,
                    None,
                    tile_codes=tc,
                    rot_in=ri,
                    rot_out=ro,
                    outer_svh=outer_svh,
                    use_gptaq=False,
                    blk_k=_blk_k_for_rot(ri),
                )
                nb, nw, ms = _record_datafree_qt_v6(
                    lname,
                    qt,
                    moe_layout=moe_layout,
                    layer_tensors=df_tensors,
                    df_expert_qts=df_expert_qts,
                    groups_used=groups_used,
                    code_weight_counts=code_weight_counts,
                )
                q_cnt += 1
                q_b += nb
                q_w += nw
                mod_s += ms

            for ent in by_layer_fused.get(li, []):
                fparts = fused_expert_parts(ent.ckpt_key)
                if fparts is None:
                    continue
                pre_f, kind_f = fparts
                with open_source(src, ent.shard) as f:
                    w_fused = f.get_tensor(ent.ckpt_key).to(dev, torch.float32)
                e_cnt = int(w_fused.shape[0])
                if kind_f in ("gate_up_proj", "w13"):
                    inter = int(w_fused.shape[1]) // 2
                    pnames = (
                        ("gate_proj", "up_proj")
                        if kind_f == "gate_up_proj"
                        else ("w1", "w3")
                    )
                    slices_f = (
                        (slice(0, inter), pnames[0]),
                        (slice(inter, 2 * inter), pnames[1]),
                    )
                else:
                    p_dn = "down_proj" if kind_f == "down_proj" else "w2"
                    slices_f = ((slice(0, int(w_fused.shape[1])), p_dn),)
                for e_idx in range(e_cnt):
                    for sl_rows, p_name in slices_f:
                        lname = f"{pre_f}.{e_idx}.{p_name}.weight"
                        ri, ro = resolve_role_rot_v6(
                            lname, rot_in=rot_in, rot_out=rot_out
                        )
                        rot_map[lname] = (ri, ro)
                        if ri != rot_in or ro != 1:
                            layer_overrides[lname.removesuffix(".weight")] = {
                                "rot_in": ri,
                                "rot_out": ro,
                            }
                        w_sub = w_fused[e_idx, sl_rows]
                        forced_exp = forced_codes.get(lname) or resolve_forced_v6_code(
                            lname,
                            profile=profile,
                            plain8_re=p8_re,
                            tier6_re=t6_re,
                            plain6_re=p6_re,
                        )
                        tc = allocate_v6_codes(
                            rot_1d(w_sub, tile=ri),
                            None,
                            target_bpw=target_bpw,
                            profile=profile,
                            use_sensitivity=use_sensitivity,
                            force_code_name=forced_exp,
                        )
                        qt = encode_matrix_v6(
                            w_sub,
                            None,
                            tile_codes=tc,
                            rot_in=ri,
                            rot_out=ro,
                            outer_svh=outer_svh,
                            use_gptaq=False,
                            blk_k=_blk_k_for_rot(ri),
                        )
                        nb, nw, ms = _record_datafree_qt_v6(
                            lname,
                            qt,
                            moe_layout=moe_layout,
                            layer_tensors=df_tensors,
                            df_expert_qts=df_expert_qts,
                            groups_used=groups_used,
                            code_weight_counts=code_weight_counts,
                        )
                        q_cnt += 1
                        q_b += nb
                        q_w += nw
                        mod_s += ms

            for (pre_df, grp_df), by_e_df in sorted(df_expert_qts.items()):
                experts_ord = [by_e_df[e] for e in sorted(by_e_df)]
                st_dict = build_stack_v6(experts_ord)
                for fld, val in st_dict.items():
                    df_tensors[f"{pre_df}.{grp_df}.{TENSOR_PREFIX_V6}{fld}"] = val
                if rot_out > 1 and grp_df in ("down", "w2"):
                    layer_overrides[f"{pre_df}.{grp_df}"] = {
                        "rot_in": rot_in,
                        "rot_out": rot_out,
                    }

            (enc_dir / f"{tag}_norms.safetensors").unlink(missing_ok=True)
            out_st = enc_dir / f"{tag}.safetensors"
            _atomic_save_safetensors(
                df_tensors,
                out_st,
                metadata={"format": "pt", "hi2_version": fmt_ver},
            )
            layer_metas[tag] = {
                "fp": fp,
                "dir": str(enc_dir),
                "file": out_st.name,
                "quantized_layers": q_cnt,
                "quant_bytes": q_b,
                "quant_weights": q_w,
                "modeled_sum": mod_s,
            }
            atomic_json(enc_dir / f"{tag}.json", layer_metas[tag])
            continue

        assert layers is not None
        layer = layers[li]
        materialize_module_from_safetensors(
            layer,
            f"{layers_prefix}.{li}",
            src,
            wmap,
            model_type=model_type,
            target_dtype=target_dt,
        )
        unfuse_experts(layer)
        layer.to(dev)
        layer.eval()

        linears = {
            n: m for n, m in layer.named_modules() if isinstance(m, torch.nn.Linear)
        }
        t_layer0 = time.time()
        elig_mods: list[tuple[str, torch.nn.Linear, str]] = []
        for mname, mod in linears.items():
            full_key = f"{layers_prefix}.{li}.{mname}.weight"
            if is_eligible_v6(
                full_key,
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
                elig_mods.append((mname, mod, full_key))

        # Collect closed-loop quantized-prefix Hessians (online FP32 matmul -> FP64 accumulate)
        # & clean teacher activations/outputs. Only dense modules compute GPTAQ cross-covariance G_cq.
        h_rot_by_group: dict[str, torch.Tensor] = {}
        g_rot_by_group: dict[str, torch.Tensor] = {}
        n_tok_by_group: dict[str, int] = {}
        group_of_mod: dict[str, str] = {}
        clean_outs: list[torch.Tensor] = []

        t_calib_sec = 0.0
        if calibrated and elig_mods:
            t_c0 = time.time()
            lt = getattr(layer, "attention_type", None)
            override_mask = mask_by_type.get(lt) if lt is not None else None
            ldtype = _layer_activation_dtype(layer, hidden_q[0].dtype)

            for mn, _mod, fn in elig_mods:
                ep_c = expert_parts(fn)
                if ep_c is not None:
                    gid_c = (
                        f"moe_gu_{ep_c[0]}_{ep_c[1]}"
                        if ep_c[2] in ("gate_proj", "up_proj", "w1", "w3")
                        else f"moe_dn_{ep_c[0]}_{ep_c[1]}"
                    )
                    group_of_mod[mn] = gid_c

            def _calib_worker(
                w_dev: torch.device,
                w_layer: torch.nn.Module,
                seq_indices: list[int],
                *,
                allow_record_ptrs: bool,
                init_mod_group: dict[str, str],
            ) -> tuple[
                dict[str, torch.Tensor],
                dict[str, torch.Tensor],
                dict[str, int],
                dict[int, torch.Tensor],
                dict[str, str],
                dict[str, int],
                dict[str, int],
                set[str],
            ]:
                w_elig = [
                    (mn, w_layer.get_submodule(mn), fn) for mn, _orig_m, fn in elig_mods
                ]
                ptr_to_gid_w: dict[tuple[str, int, tuple[int, ...]], str] = {}
                mod_group_w = dict(init_mod_group)
                x_q_w: dict[str, torch.Tensor] = {}
                x_c_w: dict[str, torch.Tensor] = {}
                phase_w = ["none"]
                exp_gids_w: set[str] = set()
                h_acc_w: dict[str, torch.Tensor] = {}
                g_acc_w: dict[str, torch.Tensor] = {}
                n_tok_w: dict[str, int] = {}
                k_map_w: dict[str, int] = {}
                ri_map_w: dict[str, int] = {}
                clean_w: dict[int, torch.Tensor] = {}

                for mn, mod_w, fn in w_elig:
                    gid_m = mod_group_w.get(mn)
                    if gid_m is not None:
                        k_map_w[gid_m] = int(mod_w.weight.shape[1])
                        ri_map_w[gid_m] = resolve_role_rot_v6(
                            fn, rot_in=rot_in, rot_out=rot_out
                        )[0]
                        if expert_parts(fn) is not None:
                            exp_gids_w.add(gid_m)

                keep_exp_cpu = (
                    w_dev.type == "cuda"
                    and torch.cuda.mem_get_info(w_dev)[0] < 6 * 1024**3
                )

                def _make_hk(store, rec_ptrs, *, fn, mn, target_ph, only_d):
                    raw_hk = _make_batch_capture_hook_v6(
                        store,
                        rec_ptrs,
                        full_key=fn,
                        mname=mn,
                        ptr_map=ptr_to_gid_w,
                        mod_group=mod_group_w,
                        only_dense=only_d,
                    )

                    def wrapped(mod_, inp_):
                        if phase_w[0] != target_ph:
                            return
                        raw_hk(mod_, inp_)

                    return wrapped

                batched_calib: list[_BatchedCalibExpertsV6] = []
                batched_prefixes: set[str] = set()
                batched_restores: list[
                    tuple[str, UnfusedExperts, _BatchedCalibExpertsV6]
                ] = []
                dev_ctx_w = (
                    torch.cuda.device(w_dev) if w_dev.type == "cuda" else nullcontext()
                )
                hooks_qw: list[Any] = []
                hooks_cw: list[Any] = []
                try:
                    with dev_ctx_w:
                        (
                            batched_calib,
                            batched_prefixes,
                            batched_restores,
                        ) = _install_batched_calib_experts_v6(
                            w_layer,
                            rot_in=rot_in,
                            rot_out=rot_out,
                            elig_mods=elig_mods,
                            drop_child_weights=True,
                        )
                        hook_elig = [
                            (mn, mod_w, fn)
                            for mn, mod_w, fn in w_elig
                            if not any(mn.startswith(bp) for bp in batched_prefixes)
                        ]
                        hooks_qw = [
                            mod_w.register_forward_pre_hook(
                                _make_hk(
                                    x_q_w,
                                    allow_record_ptrs,
                                    fn=fn,
                                    mn=mn,
                                    target_ph="q",
                                    only_d=False,
                                )
                            )
                            for mn, mod_w, fn in hook_elig
                        ]
                        hooks_cw = [
                            mod_w.register_forward_pre_hook(
                                _make_hk(
                                    x_c_w,
                                    False,
                                    fn=fn,
                                    mn=mn,
                                    target_ph="c",
                                    only_d=True,
                                )
                            )
                            for mn, mod_w, fn in hook_elig
                        ]
                        with torch.no_grad(), _v6_layer_fastpaths(w_layer):
                            for cur_bi in seq_indices:
                                x_q_w.clear()
                                phase_w[0] = "q"
                                for bce in batched_calib:
                                    bce.capture_hess = True
                                h_in_q = stager.to_device(
                                    hidden_q[cur_bi], w_dev, ldtype
                                )
                                kw_q = _move_obj(seq_kwargs[cur_bi], w_dev)
                                if override_mask is not None:
                                    kw_q["attention_mask"] = _move_obj(
                                        override_mask, w_dev
                                    )
                                if lt is not None and lt in pos_emb_per_seq[cur_bi]:
                                    kw_q["position_embeddings"] = _move_obj(
                                        pos_emb_per_seq[cur_bi][lt], w_dev
                                    )
                                _ = _run_layer_forward(w_layer, h_in_q, kw_q)
                                phase_w[0] = "none"
                                for bce in batched_calib:
                                    bce.capture_hess = False
                                del h_in_q, kw_q

                                if allow_record_ptrs:
                                    for mn, mod_w, fn in hook_elig:
                                        gid_m = mod_group_w.get(mn)
                                        if gid_m is not None and gid_m not in k_map_w:
                                            k_map_w[gid_m] = int(mod_w.weight.shape[1])
                                            ri_map_w[gid_m] = resolve_role_rot_v6(
                                                fn, rot_in=rot_in, rot_out=rot_out
                                            )[0]
                                            if expert_parts(fn) is not None:
                                                exp_gids_w.add(gid_m)

                                dense_xq_a8: dict[str, torch.Tensor] = {}
                                for gid, xq_raw in list(x_q_w.items()):
                                    if gid not in k_map_w:
                                        for mn, mod_w, fn in hook_elig:
                                            if mod_group_w.get(mn) == gid:
                                                k_map_w[gid] = int(
                                                    mod_w.weight.shape[1]
                                                )
                                                ri_map_w[gid] = resolve_role_rot_v6(
                                                    fn, rot_in=rot_in, rot_out=rot_out
                                                )[0]
                                                if expert_parts(fn) is not None:
                                                    exp_gids_w.add(gid)
                                    k_dim = k_map_w[gid]
                                    ri_g = ri_map_w[gid]
                                    xq_r = rot_1d(
                                        xq_raw.to(dtype=torch.float32), tile=ri_g
                                    ).reshape(-1, k_dim)
                                    if xq_r.numel() == 0:
                                        continue
                                    ax = (
                                        xq_r.abs()
                                        .amax(dim=-1, keepdim=True)
                                        .clamp(min=1e-12)
                                    )
                                    dx = ax / 127.0
                                    xq_a8 = (
                                        torch.round(xq_r / dx).clamp(-127.0, 127.0) * dx
                                    )
                                    gram_f32 = xq_a8.T @ xq_a8
                                    if gid in exp_gids_w:
                                        if gid not in h_acc_w:
                                            acc_dev = (
                                                torch.device("cpu")
                                                if keep_exp_cpu
                                                else w_dev
                                            )
                                            h_acc_w[gid] = torch.zeros(
                                                (k_dim, k_dim),
                                                dtype=torch.float32,
                                                device=acc_dev,
                                            )
                                        h_acc_w[gid] += (
                                            stager.to_host(gram_f32)
                                            if keep_exp_cpu
                                            else gram_f32
                                        )
                                    else:
                                        if gid not in h_acc_w:
                                            h_acc_w[gid] = torch.zeros(
                                                (k_dim, k_dim),
                                                dtype=torch.float64,
                                                device=w_dev,
                                            )
                                        h_acc_w[gid] += gram_f32.to(high_precision(w_dev))
                                        dense_xq_a8[gid] = xq_a8
                                    n_tok_w[gid] = n_tok_w.get(gid, 0) + int(
                                        xq_r.shape[0]
                                    )
                                x_q_w.clear()

                                x_c_w.clear()
                                phase_w[0] = "c"
                                h_in_c = stager.to_device(
                                    hidden_c[cur_bi], w_dev, ldtype
                                )
                                kw_c = _move_obj(seq_kwargs[cur_bi], w_dev)
                                if override_mask is not None:
                                    kw_c["attention_mask"] = _move_obj(
                                        override_mask, w_dev
                                    )
                                if lt is not None and lt in pos_emb_per_seq[cur_bi]:
                                    kw_c["position_embeddings"] = _move_obj(
                                        pos_emb_per_seq[cur_bi][lt], w_dev
                                    )
                                out_c = _run_layer_forward(w_layer, h_in_c, kw_c)
                                phase_w[0] = "none"
                                clean_w[cur_bi] = stager.to_host(out_c.detach())
                                del h_in_c, kw_c, out_c

                                for gid, xq_a8 in dense_xq_a8.items():
                                    xc_raw = x_c_w.get(gid)
                                    if xc_raw is None:
                                        continue
                                    k_dim = k_map_w[gid]
                                    ri_g = ri_map_w[gid]
                                    xc_r = rot_1d(
                                        xc_raw.to(torch.float32), tile=ri_g
                                    ).reshape(-1, k_dim)
                                    if xc_r.shape != xq_a8.shape:
                                        continue
                                    if gid not in g_acc_w:
                                        g_acc_w[gid] = torch.zeros(
                                            (k_dim, k_dim),
                                            dtype=high_precision(w_dev),
                                            device=w_dev,
                                        )
                                    g_acc_w[gid] += (xc_r.T @ xq_a8).to(high_precision(w_dev))
                                x_c_w.clear()
                                dense_xq_a8.clear()
                            for bce in batched_calib:
                                bce.export_to_acc(
                                    h_acc_w,
                                    n_tok_w,
                                    k_map_w,
                                    ri_map_w,
                                    exp_gids_w,
                                    keep_exp_cpu=keep_exp_cpu,
                                )
                            if w_dev.type == "cuda":
                                torch.cuda.synchronize(w_dev)
                finally:
                    for hk in hooks_qw:
                        hk.remove()
                    for hk in hooks_cw:
                        hk.remove()
                    for sub_name, orig_exp, be in batched_restores:
                        if w_dev == dev:
                            be.restore_to_experts(orig_exp)
                        _set_submodule_attr(w_layer, sub_name, orig_exp)

                h_cpu_out: dict[str, torch.Tensor] = {}
                g_cpu_out: dict[str, torch.Tensor] = {}
                with dev_ctx_w:
                    for g in list(h_acc_w.keys()):
                        h_cpu_out[g] = stager.to_host(h_acc_w.pop(g))
                    for g in list(g_acc_w.keys()):
                        g_cpu_out[g] = stager.to_host(g_acc_w.pop(g))
                return (
                    h_cpu_out,
                    g_cpu_out,
                    n_tok_w,
                    clean_w,
                    mod_group_w,
                    k_map_w,
                    ri_map_w,
                    exp_gids_w,
                )

            def _merge_calib_res(res_t):
                nonlocal h_rot_by_group, g_rot_by_group
                h_c, g_c, nt_c, cl_c, *_ = res_t
                for gid in list(h_c.keys()):
                    h_ten = h_c.pop(gid).to(torch.float64)
                    if gid not in h_rot_by_group:
                        h_rot_by_group[gid] = h_ten
                    else:
                        h_rot_by_group[gid].add_(h_ten)
                for gid in list(g_c.keys()):
                    g_ten = g_c.pop(gid).to(torch.float64)
                    if gid not in g_rot_by_group:
                        g_rot_by_group[gid] = g_ten
                    else:
                        g_rot_by_group[gid].add_(g_ten)
                for gid, cnt in nt_c.items():
                    n_tok_by_group[gid] = n_tok_by_group.get(gid, 0) + cnt
                return cl_c

            calib_devs = list(ex.devices) if ex.devices else [dev]
            clean_by_idx: dict[int, torch.Tensor] = {}
            if len(calib_devs) == 1 or len(hidden_q) <= 1:
                res0 = _calib_worker(
                    dev,
                    layer,
                    list(range(len(hidden_q))),
                    allow_record_ptrs=True,
                    init_mod_group=group_of_mod,
                )
                clean_by_idx.update(_merge_calib_res(res0))
                group_of_mod.update(res0[4])
            else:
                # Seq 0 on dev establishes deterministic shared dense ptr groups before fanning out 1..N-1.
                res0 = _calib_worker(
                    dev,
                    layer,
                    [0],
                    allow_record_ptrs=True,
                    init_mod_group=group_of_mod,
                )
                clean_by_idx.update(_merge_calib_res(res0))
                group_of_mod.update(res0[4])
                frozen_group = dict(group_of_mod)

                if dev.type == "cuda":
                    torch.cuda.synchronize(dev)
                replicas_c: dict[torch.device, torch.nn.Module] = {dev: layer}
                for w_dev in calib_devs:
                    if w_dev != dev:
                        replicas_c[w_dev] = copy.deepcopy(layer).to(w_dev)
                rem_idxs = list(range(1, len(hidden_q)))
                c_chunks = [
                    rem_idxs[wi :: len(calib_devs)] for wi in range(len(calib_devs))
                ]
                try:
                    with ThreadPoolExecutor(max_workers=len(calib_devs)) as pool:
                        futs_c = [
                            pool.submit(
                                _calib_worker,
                                w_dev,
                                replicas_c[w_dev],
                                chunk,
                                allow_record_ptrs=False,
                                init_mod_group=frozen_group,
                            )
                            for w_dev, chunk in zip(calib_devs, c_chunks)
                            if chunk
                        ]
                        for fut in as_completed(futs_c):
                            res_w = fut.result()
                            clean_by_idx.update(_merge_calib_res(res_w))
                            del res_w
                            _malloc_trim()
                finally:
                    for w_dev, rep_m in replicas_c.items():
                        if w_dev != dev:
                            del rep_m
                    replicas_c.clear()
                    if dev.type == "cuda":
                        for w_dev in calib_devs:
                            if w_dev.type == "cuda":
                                with torch.cuda.device(w_dev):
                                    torch.cuda.empty_cache()

            clean_outs = [clean_by_idx[i] for i in range(len(hidden_q))]
            hidden_c = clean_outs
            if dev.type == "cuda":
                torch.cuda.empty_cache()
            t_calib_sec = time.time() - t_c0

        # Compute layer-average Hessian per expert projection for cold/0-token fallback
        moe_avg_h: dict[str, torch.Tensor] = {}
        moe_avg_w: dict[str, int] = {}
        seen_avg_gid: set[tuple[str, str]] = set()
        for mname, _mod, full_key in elig_mods:
            ep = expert_parts(full_key)
            gid = group_of_mod.get(mname)
            if ep is not None and gid is not None and gid in h_rot_by_group:
                nt = n_tok_by_group.get(gid, 0)
                if nt > 0 and (ep[2], gid) not in seen_avg_gid:
                    seen_avg_gid.add((ep[2], gid))
                    moe_avg_h[ep[2]] = (
                        h_rot_by_group[gid]
                        if ep[2] not in moe_avg_h
                        else moe_avg_h[ep[2]] + h_rot_by_group[gid]
                    )
                    moe_avg_w[ep[2]] = moe_avg_w.get(ep[2], 0) + nt

        # Encode every eligible module in layer li (dense on dev; experts stacked & device-parallel)
        t_enc0 = time.time()
        if dev.type == "cuda":
            get_viterbi_v6()

        encoded_by_mod: dict[str, tuple[str, HI2V6Tensor]] = {}
        dense_mods: list[tuple[str, torch.nn.Linear, str]] = []
        expert_groups: dict[
            tuple[str, int], dict[str, tuple[str, torch.nn.Linear, str]]
        ] = {}
        for mname, mod, full_key in elig_mods:
            ri, ro = resolve_role_rot_v6(full_key, rot_in=rot_in, rot_out=rot_out)
            rot_map[full_key] = (ri, ro)
            if ri != rot_in or ro != 1:
                layer_overrides[full_key.removesuffix(".weight")] = {
                    "rot_in": ri,
                    "rot_out": ro,
                }
            ep = expert_parts(full_key)
            if ep is None:
                dense_mods.append((mname, mod, full_key))
            else:
                expert_groups.setdefault((ep[0], ep[1]), {})[ep[2]] = (
                    mname,
                    mod,
                    full_key,
                )

        def _forced_for(full_key: str) -> str | None:
            return forced_codes.get(full_key) or resolve_forced_v6_code(
                full_key,
                profile=profile,
                plain8_re=p8_re,
                tier6_re=t6_re,
                plain6_re=p6_re,
            )

        # 1) Encode dense modules on primary dev with Hessian bundle caching
        dense_prep_cache: dict[tuple[str, float, bool], PreparedHessianV6] = {}
        for mname, mod, full_key in dense_mods:
            ri, ro = rot_map[full_key]
            w_f = mod.weight.detach().to(dev, torch.float32)
            gid = group_of_mod.get(mname)
            h_cpu = h_rot_by_group.get(gid) if gid is not None else None
            g_cpu = g_rot_by_group.get(gid) if gid is not None else None
            eff_damp = damping_for_name_v5(full_key) if damp == 0.01 else float(damp)
            use_g = g_cpu is not None
            prep: PreparedHessianV6 | None = None
            h_diag: torch.Tensor | None = None
            if h_cpu is not None and gid is not None:
                ck = (gid, eff_damp, use_g)
                prep = dense_prep_cache.get(ck)
                if prep is None:
                    h_src = h_cpu.float() if dev.type == "mps" else h_cpu
                    g_src = g_cpu.float() if (g_cpu is not None and dev.type == "mps") else g_cpu
                    h_d = stager.to_device(h_src, dev)
                    g_d = stager.to_device(g_src, dev) if g_src is not None else None
                    prep = prepare_hessian_bundle_v6(
                        h_d, damp_frac=eff_damp, g_cq_rot=g_d
                    )
                    dense_prep_cache[ck] = prep
                h_diag = prep.h64_f32.diagonal()
            tc = allocate_v6_codes(
                rot_1d(w_f, tile=ri),
                h_diag,
                target_bpw=target_bpw,
                profile=profile,
                use_sensitivity=use_sensitivity,
                force_code_name=_forced_for(full_key),
            )
            qt = encode_matrix_v6(
                w_f,
                None,
                tile_codes=tc,
                rot_in=ri,
                rot_out=ro,
                outer_svh=outer_svh,
                use_gptaq=use_g,
                damp_frac=eff_damp,
                blk_k=_blk_k_for_rot(ri),
                prepared_hess=prep,
            )
            encoded_by_mod[mname] = (full_key, qt)
        del dense_prep_cache

        # 2) Encode MoE experts across available devices (with gate+up stacking & cold/gid caching)
        if expert_groups:
            encode_devs = list(ex.devices) if ex.devices else [dev]
            sorted_ekeys = sorted(expert_groups)
            protected_ekeys: set[tuple[str, int]] = set()
            if expert_protect_frac > 0.0:
                scores_e: list[tuple[float, tuple[str, int]]] = []
                for ek_s in sorted_ekeys:
                    pmap_s = expert_groups[ek_s]
                    sc_e = 0.0
                    for _pname_s, (mn_s, mod_s, _fk_s) in pmap_s.items():
                        gid_s = group_of_mod.get(mn_s)
                        nt_s = n_tok_by_group.get(gid_s, 0) if gid_s is not None else 0
                        h_s = h_rot_by_group.get(gid_s) if gid_s is not None else None
                        if calibrated and h_s is not None and nt_s > 0:
                            sc_e += float(h_s.diagonal().sum().item())
                        else:
                            sc_e += float(
                                mod_s.weight.detach().float().pow(2).sum().item()
                            )
                    scores_e.append((sc_e, ek_s))
                n_prot = max(
                    1,
                    min(len(scores_e), int(round(expert_protect_frac * len(scores_e)))),
                )
                scores_e.sort(key=lambda item: item[0], reverse=True)
                protected_ekeys = {ek_s for _, ek_s in scores_e[:n_prot]}

            def _expert_bpw_for(ek_e: tuple[str, int], pname_e: str) -> float:
                is_dn = pname_e in ("down_proj", "w2")
                base = (
                    float(moe_down_bpw)
                    if (is_dn and moe_down_bpw is not None)
                    else float(target_bpw)
                )
                if ek_e not in protected_ekeys:
                    return base
                if is_dn:
                    return min(8.0, base + 1.0)
                return (
                    float(expert_protect_bpw)
                    if expert_protect_bpw is not None
                    else min(8.0, float(target_bpw) + 0.5)
                )

            def _encode_expert_subset(
                w_dev: torch.device,
                subset_keys: list[tuple[str, int]],
                stream_idx: int = 0,
            ) -> list[tuple[str, str, HI2V6Tensor]]:
                dev_ctx_w = (
                    torch.cuda.device(w_dev) if w_dev.type == "cuda" else nullcontext()
                )
                out_list: list[tuple[str, str, HI2V6Tensor]] = []
                hess_cache_w: dict[tuple[str, float], PreparedHessianV6] = {}

                def _resolve_exp_prep(
                    mn: str,
                    fk: str,
                    pname: str,
                    k_dim: int,
                    local_cache: dict[tuple[str, float], PreparedHessianV6],
                ) -> tuple[PreparedHessianV6 | None, torch.Tensor | None, float]:
                    nonlocal h_rot_by_group
                    edamp = damping_for_name_v5(fk) if damp == 0.01 else float(damp)
                    gid_e = group_of_mod.get(mn)
                    nt = n_tok_by_group.get(gid_e, 0) if gid_e is not None else 0
                    is_cold = (
                        not calibrated
                        or gid_e is None
                        or gid_e not in h_rot_by_group
                        or nt < cold_expert_threshold_v5(k_dim, expert_min_tokens)
                    )
                    if not calibrated:
                        return None, None, edamp
                    if is_cold:
                        avg_cpu = moe_avg_h.get(pname)
                        if avg_cpu is None:
                            return None, None, edamp
                        ckey = (f"__avg_{pname}", edamp)
                        pr = hess_cache_w.get(ckey)
                        if pr is None:
                            avg_src = avg_cpu.float() if w_dev.type == "mps" else avg_cpu
                            pr = prepare_hessian_bundle_v6(
                                stager.to_device(avg_src, w_dev), damp_frac=edamp
                            )
                            hess_cache_w[ckey] = pr
                        return pr, pr.h64_f32.diagonal(), edamp
                    assert gid_e is not None
                    ckey = (gid_e, edamp)
                    pr = local_cache.get(ckey)
                    if pr is None:
                        h_src = h_rot_by_group[gid_e]
                        if w_dev.type == "mps":
                            h_src = h_src.float()
                        pr = prepare_hessian_bundle_v6(
                            stager.to_device(h_src, w_dev),
                            damp_frac=edamp,
                        )
                        local_cache[ckey] = pr
                    return pr, pr.h64_f32.diagonal(), edamp

                with dev_ctx_w:
                    w_stream = (
                        (
                            torch.cuda.Stream(device=w_dev)
                            if stream_idx > 0
                            else torch.cuda.default_stream(w_dev)
                        )
                        if w_dev.type == "cuda"
                        else None
                    )
                    stream_ctx = (
                        torch.cuda.stream(w_stream)
                        if w_stream is not None
                        else nullcontext()
                    )
                    with stream_ctx, torch.no_grad():
                        for ek in subset_keys:
                            parts_map = expert_groups[ek]
                            exp_local_hess: dict[
                                tuple[str, float], PreparedHessianV6
                            ] = {}
                            handled: set[str] = set()
                            pair = (
                                ("gate_proj", "up_proj")
                                if "gate_proj" in parts_map and "up_proj" in parts_map
                                else (
                                    ("w1", "w3")
                                    if "w1" in parts_map and "w3" in parts_map
                                    else None
                                )
                            )
                            if pair is not None:
                                p_a, p_b = pair
                                mn_a, mod_a, fk_a = parts_map[p_a]
                                mn_b, mod_b, fk_b = parts_map[p_b]
                                ri_a, ro_a = rot_map[fk_a]
                                ri_b, ro_b = rot_map[fk_b]
                                w_a = mod_a.weight.detach().to(w_dev, torch.float32)
                                w_b = mod_b.weight.detach().to(w_dev, torch.float32)
                                pr_a, hd_a, ed_a = _resolve_exp_prep(
                                    mn_a, fk_a, p_a, int(w_a.shape[1]), exp_local_hess
                                )
                                pr_b, hd_b, ed_b = _resolve_exp_prep(
                                    mn_b, fk_b, p_b, int(w_b.shape[1]), exp_local_hess
                                )
                                bpw_a = _expert_bpw_for(ek, p_a)
                                bpw_b = _expert_bpw_for(ek, p_b)
                                tc_a = allocate_v6_codes(
                                    rot_1d(w_a, tile=ri_a),
                                    hd_a,
                                    target_bpw=bpw_a,
                                    profile=profile,
                                    use_sensitivity=use_sensitivity,
                                    force_code_name=_forced_for(fk_a),
                                )
                                tc_b = allocate_v6_codes(
                                    rot_1d(w_b, tile=ri_b),
                                    hd_b,
                                    target_bpw=bpw_b,
                                    profile=profile,
                                    use_sensitivity=use_sensitivity,
                                    force_code_name=_forced_for(fk_b),
                                )
                                if (
                                    ro_a == 1
                                    and ro_b == 1
                                    and ri_a == ri_b
                                    and ed_a == ed_b
                                    and pr_a is pr_b
                                    and w_a.shape[1] == w_b.shape[1]
                                    and bool((tc_a == tc_a[0, 0]).all())
                                    and bool((tc_b == tc_a[0, 0]).all())
                                ):
                                    w_cat = torch.cat([w_a, w_b], dim=0)
                                    tc_cat = torch.cat([tc_a, tc_b], dim=0)
                                    qt_cat = encode_matrix_v6(
                                        w_cat,
                                        None,
                                        tile_codes=tc_cat,
                                        rot_in=ri_a,
                                        rot_out=1,
                                        outer_svh=outer_svh,
                                        use_gptaq=False,
                                        damp_frac=ed_a,
                                        blk_k=_blk_k_for_rot(ri_a),
                                        prepared_hess=pr_a,
                                    )
                                    r_a = int(w_a.shape[0])
                                    out_list.append(
                                        (
                                            mn_a,
                                            fk_a,
                                            _slice_v6_row_range(qt_cat, 0, r_a),
                                        )
                                    )
                                    out_list.append(
                                        (
                                            mn_b,
                                            fk_b,
                                            _slice_v6_row_range(
                                                qt_cat, r_a, r_a + int(w_b.shape[0])
                                            ),
                                        )
                                    )
                                    handled.update((p_a, p_b))

                            for pname, (mn_p, mod_p, fk_p) in sorted(parts_map.items()):
                                if pname in handled:
                                    continue
                                ri_p, ro_p = rot_map[fk_p]
                                w_p = mod_p.weight.detach().to(w_dev, torch.float32)
                                pr_p, hd_p, ed_p = _resolve_exp_prep(
                                    mn_p, fk_p, pname, int(w_p.shape[1]), exp_local_hess
                                )
                                tc_p = allocate_v6_codes(
                                    rot_1d(w_p, tile=ri_p),
                                    hd_p,
                                    target_bpw=_expert_bpw_for(ek, pname),
                                    profile=profile,
                                    use_sensitivity=use_sensitivity,
                                    force_code_name=_forced_for(fk_p),
                                )
                                qt_p = encode_matrix_v6(
                                    w_p,
                                    None,
                                    tile_codes=tc_p,
                                    rot_in=ri_p,
                                    rot_out=ro_p,
                                    outer_svh=outer_svh,
                                    use_gptaq=False,
                                    damp_frac=ed_p,
                                    blk_k=_blk_k_for_rot(ri_p),
                                    prepared_hess=pr_p,
                                )
                                out_list.append((mn_p, fk_p, qt_p))
                    if w_stream is not None:
                        w_stream.synchronize()
                hess_cache_w.clear()
                return out_list

            n_streams = 2 if (dev.type == "cuda" and len(sorted_ekeys) >= 4) else 1
            stream_workers = [
                (w_dev, s_idx) for s_idx in range(n_streams) for w_dev in encode_devs
            ]
            if len(stream_workers) == 1:
                for mn_e, fk_e, qt_e in _encode_expert_subset(
                    stream_workers[0][0], sorted_ekeys, 0
                ):
                    encoded_by_mod[mn_e] = (fk_e, qt_e)
            else:
                chunks = [
                    sorted_ekeys[wi :: len(stream_workers)]
                    for wi in range(len(stream_workers))
                ]
                with ThreadPoolExecutor(max_workers=len(stream_workers)) as pool:
                    futs = [
                        pool.submit(_encode_expert_subset, w_dev, sub_k, s_idx)
                        for (w_dev, s_idx), sub_k in zip(stream_workers, chunks)
                        if sub_k
                    ]
                    for fut in futs:
                        for mn_e, fk_e, qt_e in fut.result():
                            encoded_by_mod[mn_e] = (fk_e, qt_e)

        t_enc_sec = time.time() - t_enc0
        # Drop CPU Hessians before QAD / closed-loop propagation to keep memory flat
        h_rot_by_group.clear()
        g_rot_by_group.clear()
        moe_avg_h.clear()
        gc.collect()
        _malloc_trim()

        wrapped_mods: dict[str, QuantizedLinearV6QAD] = {}
        batched_experts: list[BatchedQuantizedExpertsV6] = []
        need_qad = bool(calibrated and qad and qad_steps > 0 and clean_outs)
        if calibrated and (need_qad or li != last_cal_layer):
            ldtype_w = _layer_activation_dtype(layer, hidden_q[0].dtype)
            work_dt_q = torch.bfloat16 if ldtype_w == torch.bfloat16 else torch.float32
            for mname, _mod, full_key in elig_mods:
                _fk, qt = encoded_by_mod[mname]
                qm = QuantizedLinearV6QAD(
                    qt,
                    device=dev,
                    rfs_a=0.06,
                    tune_cb3=(
                        need_qad
                        and not is_moe_w13_name(full_key)
                        and not (
                            moe_layout == "stacked"
                            and expert_parts(full_key) is not None
                        )
                    ),
                    work_dtype=work_dt_q,
                )
                _set_submodule_attr(layer, mname, qm)
                wrapped_mods[mname] = qm
            batched_experts = _install_batched_quantized_experts_v6(
                layer, work_dtype=work_dt_q
            )

        # Optional per-layer streaming A8 RFS-Act local QAD against clean_outs with held-out val rollback
        t_qad_sec = 0.0
        qad_msg = ""
        saved_layer_norms = False
        prop_done = False
        t_prop_sec = 0.0
        if calibrated and qad and qad_steps > 0 and clean_outs and wrapped_mods:
            t_q0 = time.time()
            lt = getattr(layer, "attention_type", None)
            override_mask = mask_by_type.get(lt) if lt is not None else None
            ldtype = _layer_activation_dtype(layer, hidden_q[0].dtype)
            n_seqs_q = len(hidden_q)
            eff_val = (
                min(int(qad_val), max(1, n_seqs_q // 8))
                if (int(qad_val) > 0 and n_seqs_q >= 4)
                else 0
            )
            idx_tr = list(range(n_seqs_q - eff_val))
            idx_val = list(range(n_seqs_q - eff_val, n_seqs_q))
            eff_batch = min(max(1, int(qad_batch)), max(1, len(idx_tr)))

            plain8_id = code_spec_v6("plain8").code_id
            plain8_mnames = {
                mn
                for mn, qm in wrapped_mods.items()
                if bool((qm._base_tensor.tile_code_id == plain8_id).all())
            }
            frozen_param_ids = {id(wrapped_mods[mn].scale_mult) for mn in plain8_mnames}
            for be in batched_experts:
                if be.all_plain8_gu:
                    frozen_param_ids.add(id(be.scale_mult_gu))
                if be.all_plain8_dn:
                    frozen_param_ids.add(id(be.scale_mult_dn))

            attn_has_trainable = any(
                mn not in plain8_mnames
                and (
                    mn.startswith(("self_attn.", "linear_attn."))
                    or ".self_attn." in mn
                    or ".linear_attn." in mn
                )
                for mn in wrapped_mods
            )
            has_attn_block = any(
                isinstance(getattr(layer, attr, None), torch.nn.Module)
                for attr in ("self_attn", "linear_attn")
            )
            freeze_attn_norms = has_attn_block and not attn_has_trainable

            for p in layer.parameters():
                p.requires_grad_(False)
            p_sc: list[torch.Tensor] = []
            p_lut: list[torch.Tensor] = []
            train_params_named: list[tuple[str, torch.Tensor]] = []
            orig_norm_dtypes: dict[str, torch.dtype] = {}
            for pn, p in layer.named_parameters():
                if id(p) in frozen_param_ids:
                    continue
                if "scale_mult" in pn or ("norm" in pn and p.ndim == 1):
                    if (
                        freeze_attn_norms
                        and "norm" in pn
                        and (
                            pn.startswith(
                                (
                                    "self_attn.",
                                    "linear_attn.",
                                    "input_layernorm.",
                                    "attn_hyper_connection.",
                                )
                            )
                            or ".self_attn." in pn
                            or ".linear_attn." in pn
                            or ".input_layernorm." in pn
                            or ".attn_hyper_connection." in pn
                        )
                    ):
                        continue
                    p.requires_grad_(True)
                    p_sc.append(p)
                    train_params_named.append((pn, p))
                    if "norm" in pn and pn.endswith(".weight"):
                        orig_norm_dtypes[pn] = p.dtype
                elif "cb3_a_pos" in pn or "cb3_b_pos" in pn:
                    p.requires_grad_(True)
                    p_lut.append(p)
                    train_params_named.append((pn, p))

            all_qad_params = p_sc + p_lut
            train_param_names = [pn for pn, _ in train_params_named]
            snapshot = {pn: p.detach().cpu().clone() for pn, p in train_params_named}

            lr_s = (
                default_qad_lr_v6(target_bpw) if qad_lr_p is None else float(qad_lr_p)
            )
            pgs: list[dict[str, Any]] = []
            if p_sc:
                pgs.append({"params": p_sc, "lr": lr_s})
            if p_lut and qad_lr_cb > 0.0:
                pgs.append({"params": p_lut, "lr": float(qad_lr_cb)})

            qad_devs = list(ex.devices) if ex.devices else [dev]
            if dev.type == "cuda" and len(qad_devs) > 1:
                torch.cuda.synchronize(dev)
            replicas_q: dict[torch.device, torch.nn.Module] = {dev: layer}
            rep_param_maps: dict[torch.device, dict[str, torch.Tensor]] = {
                dev: dict(layer.named_parameters())
            }
            for w_dev in qad_devs:
                if w_dev != dev:
                    rep_m = copy.deepcopy(layer).to(w_dev)
                    replicas_q[w_dev] = rep_m
                    rep_param_maps[w_dev] = dict(rep_m.named_parameters())
            seq_ref_by_dev: dict[torch.device, list[int | None]] = {
                w_dev: [None] for w_dev in replicas_q
            }

            qad_pool: ThreadPoolExecutor | None = None

            def _eval_qad_mse(idxs: list[int]) -> float:
                if not idxs:
                    return 0.0

                def _val_worker(
                    w_dev: torch.device, w_layer: torch.nn.Module, seqs: list[int]
                ) -> tuple[float, int]:
                    acc = 0.0
                    cnt = 0
                    dev_ctx_v = (
                        torch.cuda.device(w_dev)
                        if w_dev.type == "cuda"
                        else nullcontext()
                    )
                    seq_ref_w = seq_ref_by_dev[w_dev]
                    with dev_ctx_v, torch.no_grad():
                        for bi in seqs:
                            h_in = stager.to_device(hidden_q[bi], w_dev, ldtype)
                            tgt_out = stager.to_device(
                                clean_outs[bi], w_dev, ldtype
                            ).float()
                            kw = _move_obj(seq_kwargs[bi], w_dev)
                            if override_mask is not None:
                                kw["attention_mask"] = _move_obj(override_mask, w_dev)
                            if lt is not None and lt in pos_emb_per_seq[bi]:
                                kw["position_embeddings"] = _move_obj(
                                    pos_emb_per_seq[bi][lt], w_dev
                                )
                            seq_ref_w[0] = bi
                            try:
                                st_out = _run_layer_forward(w_layer, h_in, kw).float()
                            finally:
                                seq_ref_w[0] = None
                            acc += float(F.mse_loss(st_out, tgt_out).item())
                            cnt += 1
                            del h_in, tgt_out, kw, st_out
                    return acc, cnt

                if len(qad_devs) == 1 or len(idxs) <= 1:
                    s_acc, s_cnt = _val_worker(dev, layer, idxs)
                    return s_acc / max(s_cnt, 1)
                v_chunks = [idxs[wi :: len(qad_devs)] for wi in range(len(qad_devs))]
                s_acc, s_cnt = 0.0, 0
                v_items = [(wd, ch) for wd, ch in zip(qad_devs, v_chunks) if ch]
                if qad_pool is not None:
                    for a_i, c_i in qad_pool.map(
                        lambda item: _val_worker(item[0], replicas_q[item[0]], item[1]),
                        v_items,
                    ):
                        s_acc += a_i
                        s_cnt += c_i
                else:
                    with ThreadPoolExecutor(max_workers=len(qad_devs)) as pool:
                        for a_i, c_i in pool.map(
                            lambda item: _val_worker(
                                item[0], replicas_q[item[0]], item[1]
                            ),
                            v_items,
                        ):
                            s_acc += a_i
                            s_cnt += c_i
                return s_acc / max(s_cnt, 1)

            def _qad_microbatch_worker(
                w_dev: torch.device, w_layer: torch.nn.Module, seqs: list[int]
            ) -> tuple[dict[str, torch.Tensor], float, bool]:
                grads: dict[str, torch.Tensor] = {}
                tot_loss = 0.0
                finite_ok = True
                dev_ctx_q = (
                    torch.cuda.device(w_dev) if w_dev.type == "cuda" else nullcontext()
                )
                seq_ref_w = seq_ref_by_dev[w_dev]
                with dev_ctx_q:
                    pmap_w = rep_param_maps[w_dev]
                    for pn in train_param_names:
                        if pmap_w[pn].grad is not None:
                            pmap_w[pn].grad = None
                    for bi in seqs:
                        h_in = stager.to_device(hidden_q[bi], w_dev, ldtype)
                        tgt_out = stager.to_device(
                            clean_outs[bi], w_dev, ldtype
                        ).float()
                        kw = _move_obj(seq_kwargs[bi], w_dev)
                        if override_mask is not None:
                            kw["attention_mask"] = _move_obj(override_mask, w_dev)
                        if lt is not None and lt in pos_emb_per_seq[bi]:
                            kw["position_embeddings"] = _move_obj(
                                pos_emb_per_seq[bi][lt], w_dev
                            )
                        seq_ref_w[0] = bi
                        try:
                            st_out = _run_layer_forward(w_layer, h_in, kw).float()
                        finally:
                            seq_ref_w[0] = None
                        loss = F.mse_loss(st_out, tgt_out) / float(eff_batch)
                        loss.backward()
                        tot_loss += float(loss.item())
                        del h_in, tgt_out, kw, st_out, loss
                    for pn in train_param_names:
                        g_w = pmap_w[pn].grad
                        if g_w is not None:
                            if not bool(torch.isfinite(g_w).all()):
                                finite_ok = False
                            else:
                                grads[pn] = (
                                    g_w.detach()
                                    if w_dev == dev
                                    else g_w.detach().to(dev)
                                )
                return grads, tot_loss, finite_ok

            accepted = False
            base_val_mse = 0.0
            post_val_mse = 0.0
            skipped_steps = 0
            try:
                with ExitStack() as outer_qad_stack:
                    if len(qad_devs) > 1:
                        qad_pool = outer_qad_stack.enter_context(
                            ThreadPoolExecutor(max_workers=len(qad_devs))
                        )
                    with ExitStack() as qad_stack:
                        for w_dev, rep_m in replicas_q.items():
                            qad_stack.enter_context(
                                _v6_layer_fastpaths(
                                    rep_m, seq_ref_by_dev[w_dev], cache_attn=True
                                )
                            )
                        base_val_mse = _eval_qad_mse(idx_val) if idx_val else 0.0
                        if all_qad_params and pgs:
                            opt = torch.optim.AdamW(pgs, eps=1e-12, weight_decay=0.0)
                            sched = torch.optim.lr_scheduler.CosineAnnealingLR(
                                opt, T_max=max(int(qad_steps), 1), eta_min=lr_s * 0.1
                            )
                            q_rng = torch.Generator().manual_seed(0x5A17 + int(li))
                            order: list[int] = []
                            for _st_i in range(int(qad_steps)):
                                batch_idxs: list[int] = []
                                while len(batch_idxs) < eff_batch:
                                    if not order:
                                        perm = torch.randperm(
                                            len(idx_tr), generator=q_rng
                                        ).tolist()
                                        order = [idx_tr[j] for j in perm]
                                    take = min(eff_batch - len(batch_idxs), len(order))
                                    batch_idxs.extend(order[:take])
                                    order = order[take:]

                                if len(qad_devs) == 1 or len(batch_idxs) == 1:
                                    w_results = [
                                        _qad_microbatch_worker(dev, layer, batch_idxs)
                                    ]
                                else:
                                    b_chunks = [
                                        batch_idxs[wi :: len(qad_devs)]
                                        for wi in range(len(qad_devs))
                                    ]
                                    assert qad_pool is not None
                                    futs_q = [
                                        qad_pool.submit(
                                            _qad_microbatch_worker,
                                            wd,
                                            replicas_q[wd],
                                            ch,
                                        )
                                        for wd, ch in zip(qad_devs, b_chunks)
                                        if ch
                                    ]
                                    w_results = [fut.result() for fut in futs_q]

                                if not all(ok for _, _, ok in w_results):
                                    opt.zero_grad(set_to_none=True)
                                    sched.step()
                                    skipped_steps += 1
                                    continue

                                opt.zero_grad(set_to_none=True)
                                for pn, p in train_params_named:
                                    g_acc: torch.Tensor | None = None
                                    for g_map, _, _ in w_results:
                                        g_part = g_map.get(pn)
                                        if g_part is not None:
                                            g_cast = g_part.to(p.dtype)
                                            g_acc = (
                                                g_cast
                                                if g_acc is None
                                                else g_acc + g_cast
                                            )
                                    p.grad = g_acc
                                torch.nn.utils.clip_grad_norm_(all_qad_params, 1.0)
                                opt.step()
                                for qm in wrapped_mods.values():
                                    qm.clamp_params()
                                for be in batched_experts:
                                    be.clamp_params()
                                sched.step()
                                if len(qad_devs) > 1:
                                    with torch.no_grad():
                                        for w_dev in qad_devs:
                                            if w_dev == dev:
                                                continue
                                            pmap_w = rep_param_maps[w_dev]
                                            for pn, p in train_params_named:
                                                pmap_w[pn].data.copy_(p.data)

                        post_val_mse = _eval_qad_mse(idx_val) if idx_val else 0.0
                        if idx_val:
                            accepted = bool(
                                math.isfinite(post_val_mse)
                                and post_val_mse < base_val_mse
                            )
                        else:
                            accepted = True

                    if accepted:
                        qad_improved_layers += 1
                        for be in batched_experts:
                            be.sync_to_wrapped()
                        for mname, qm in wrapped_mods.items():
                            full_key, _ = encoded_by_mod[mname]
                            encoded_by_mod[mname] = (
                                full_key,
                                qm.to_updated_v6_tensor(),
                            )
                        layer_norm_ovs: dict[str, torch.Tensor] = {}
                        for pn, p in train_params_named:
                            if pn in orig_norm_dtypes:
                                full_norm_key = f"{layers_prefix}.{li}.{pn}"
                                t_norm = p.detach().to(orig_norm_dtypes[pn]).cpu()
                                norm_overrides[full_norm_key] = t_norm
                                layer_norm_ovs[full_norm_key] = t_norm
                        if layer_norm_ovs:
                            _atomic_save_safetensors(
                                layer_norm_ovs,
                                enc_dir / f"{tag}_norms.safetensors",
                                metadata={"format": "pt", "hi2_version": fmt_ver},
                            )
                            saved_layer_norms = True
                    else:
                        qad_kept_layers += 1
                        with torch.no_grad():
                            for pn, p in train_params_named:
                                p.data.copy_(
                                    snapshot[pn].to(device=p.device, dtype=p.dtype)
                                )
                            if li != last_cal_layer and len(qad_devs) > 1:
                                for w_dev in qad_devs:
                                    if w_dev == dev:
                                        continue
                                    pmap_w = rep_param_maps[w_dev]
                                    for pn, p in train_params_named:
                                        pmap_w[pn].data.copy_(p.data)

                    for p in all_qad_params:
                        p.requires_grad_(False)
                    t_qad_sec = time.time() - t_q0
                    t_qad_total += t_qad_sec
                    status_q = "accepted" if accepted else "kept"
                    qad_layer_logs[tag] = {
                        "base_val_mse": (
                            round(base_val_mse, 8)
                            if (idx_val and math.isfinite(base_val_mse))
                            else None
                        ),
                        "post_val_mse": (
                            round(post_val_mse, 8)
                            if (idx_val and math.isfinite(post_val_mse))
                            else None
                        ),
                        "accepted": accepted,
                        "skipped_steps": skipped_steps,
                        "elapsed_sec": round(t_qad_sec, 2),
                    }
                    if idx_val:
                        qad_msg = f" (val_mse {base_val_mse:.6f}->{post_val_mse:.6f}, {status_q})"

                    # Reuse replicas_q directly for closed-loop prop without a second 7-GPU deepcopy
                    if li != last_cal_layer:
                        t_p0 = time.time()

                        def _prop_worker_q(
                            w_dev: torch.device,
                            w_layer: torch.nn.Module,
                            seqs: list[int],
                        ) -> dict[int, torch.Tensor]:
                            out_map: dict[int, torch.Tensor] = {}
                            dev_ctx_p = (
                                torch.cuda.device(w_dev)
                                if w_dev.type == "cuda"
                                else nullcontext()
                            )
                            with (
                                dev_ctx_p,
                                torch.no_grad(),
                                _v6_layer_fastpaths(w_layer),
                            ):
                                for bi in seqs:
                                    h_in = stager.to_device(hidden_q[bi], w_dev, ldtype)
                                    kw = _move_obj(seq_kwargs[bi], w_dev)
                                    if override_mask is not None:
                                        kw["attention_mask"] = _move_obj(
                                            override_mask, w_dev
                                        )
                                    if lt is not None and lt in pos_emb_per_seq[bi]:
                                        kw["position_embeddings"] = _move_obj(
                                            pos_emb_per_seq[bi][lt], w_dev
                                        )
                                    out_map[bi] = stager.to_host(
                                        _run_layer_forward(w_layer, h_in, kw).detach()
                                    )
                                if w_dev.type == "cuda":
                                    torch.cuda.synchronize(w_dev)
                            return out_map

                        if len(qad_devs) == 1 or len(hidden_q) < len(qad_devs):
                            out_by_bi = _prop_worker_q(
                                dev, layer, list(range(len(hidden_q)))
                            )
                        else:
                            if dev.type == "cuda":
                                torch.cuda.synchronize(dev)
                            p_idxs = list(range(len(hidden_q)))
                            p_chunks = [
                                p_idxs[wi :: len(qad_devs)]
                                for wi in range(len(qad_devs))
                            ]
                            out_by_bi = {}
                            assert qad_pool is not None
                            futs_p = [
                                qad_pool.submit(
                                    _prop_worker_q, w_dev, replicas_q[w_dev], chunk
                                )
                                for w_dev, chunk in zip(qad_devs, p_chunks)
                                if chunk
                            ]
                            for fut in futs_p:
                                out_by_bi.update(fut.result())
                        hidden_q = [out_by_bi[i] for i in range(len(hidden_q))]
                        t_prop_sec = time.time() - t_p0
                        prop_done = True
            finally:
                qad_pool = None
                for w_dev, rep_m in replicas_q.items():
                    if w_dev != dev:
                        del rep_m
                replicas_q.clear()
                rep_param_maps.clear()
                if dev.type == "cuda":
                    for w_dev in qad_devs:
                        if w_dev.type == "cuda":
                            with torch.cuda.device(w_dev):
                                torch.cuda.empty_cache()

        # Fallback prop path when QAD did not run (e.g. --no-qad)
        if calibrated and not prop_done and li != last_cal_layer:
            t_p0 = time.time()
            prop_devs = list(ex.devices) if ex.devices else [dev]
            hidden_q = _run_multi_dev_forward_v6(
                layer,
                hidden_q,
                dev=dev,
                devs=prop_devs,
                seq_kwargs=seq_kwargs,
                mask_by_type=mask_by_type,
                pos_emb_per_seq=pos_emb_per_seq,
                stager=stager,
            )
            t_prop_sec = time.time() - t_p0

        # Serialize encoded layer (stacked MoE if requested)
        layer_tensors = {}
        expert_qts: dict[tuple[str, str], dict[int, list[HI2V6Tensor]]] = {}
        q_cnt, q_b, q_w, mod_s = 0, 0, 0, 0.0
        for _mn, (full_key, qt) in sorted(encoded_by_mod.items()):
            q_cnt += 1
            q_b += tensor_nbytes_v6(qt)
            nw = qt.shape[0] * qt.shape[1]
            q_w += nw
            mod_s += tensor_bpw_v6(qt) * nw
            u_cids, u_cnts = torch.unique(qt.tile_code_id, return_counts=True)
            for cid_i, cnt_i in zip(u_cids.tolist(), u_cnts.tolist()):
                cn = code_spec_v6(int(cid_i)).name
                code_weight_counts[cn] = (
                    code_weight_counts.get(cn, 0) + int(cnt_i) * 256
                )
            ep = expert_parts(full_key)
            if ep is not None and moe_layout == "stacked":
                pre, e_idx, pname = ep
                grp = (
                    "gate_up"
                    if pname in ("gate_proj", "up_proj")
                    else (
                        "w13"
                        if pname in ("w1", "w3")
                        else ("down" if pname == "down_proj" else "w2")
                    )
                )
                groups_used.add(grp)
                expert_qts.setdefault((pre, grp), {}).setdefault(e_idx, []).append(qt)
            else:
                layer_tensors.update(
                    to_tensors_v6(qt, full_key.removesuffix(".weight"))
                )

        for (pre, grp), by_e in sorted(expert_qts.items()):
            experts_ordered = [by_e[e] for e in sorted(by_e)]
            st_dict = build_stack_v6(experts_ordered)
            for fld, val in st_dict.items():
                layer_tensors[f"{pre}.{grp}.{TENSOR_PREFIX_V6}{fld}"] = val
            if rot_out > 1 and grp in ("down", "w2"):
                layer_overrides[f"{pre}.{grp}"] = {"rot_in": rot_in, "rot_out": rot_out}

        norm_sidecar = enc_dir / f"{tag}_norms.safetensors"
        if not saved_layer_norms:
            norm_sidecar.unlink(missing_ok=True)
        out_st = enc_dir / f"{tag}.safetensors"
        _atomic_save_safetensors(
            layer_tensors,
            out_st,
            metadata={"format": "pt", "hi2_version": fmt_ver},
        )
        layer_metas[tag] = {
            "fp": fp,
            "dir": str(enc_dir),
            "file": out_st.name,
            "quantized_layers": q_cnt,
            "quant_bytes": q_b,
            "quant_weights": q_w,
            "modeled_sum": mod_s,
        }
        atomic_json(
            enc_dir / f"{tag}.json",
            {**layer_metas[tag], "qad_log": qad_layer_logs.get(tag)},
        )

        log(
            f"[hi2v6] {tag}: q={q_cnt} ({q_w / 1e6:.1f}M w, {mod_s / max(q_w, 1):.3f} bpw) "
            f"calib={t_calib_sec:.1f}s enc={t_enc_sec:.1f}s qad={t_qad_sec:.1f}s{qad_msg} "
            f"prop={t_prop_sec:.1f}s total={time.time() - t_layer0:.1f}s"
        )
        release_module_to_meta(layer)
        del (
            h_rot_by_group,
            g_rot_by_group,
            wrapped_mods,
            batched_experts,
            encoded_by_mod,
            layer_tensors,
        )
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        gc.collect()
        _malloc_trim()
        if calibrated:
            atomic_torch_save(
                {
                    "fp": fp,
                    "last_layer_idx": li,
                    "hidden_q": [h.cpu() for h in hidden_q],
                    "hidden_c": [h.cpu() for h in hidden_c],
                },
                state_path,
            )

    q_count = sum(m["quantized_layers"] for m in layer_metas.values())
    q_bytes = sum(m["quant_bytes"] for m in layer_metas.values())
    q_weights = sum(m["quant_weights"] for m in layer_metas.values())
    modeled_sum = sum(m["modeled_sum"] for m in layer_metas.values())

    cfg = read_config_dict(src)
    qcfg: dict[str, Any] = {
        "quant_method": QUANT_METHOD_V6,
        "format_version": fmt_ver,
        "mode": "streaming",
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
        "requires": sorted(code_weight_counts),
        "target_bpw": target_bpw,
        "rounding": "gptaq_a8" if calibrated else "nearest",
        "qad": bool(calibrated and qad and qad_steps > 0),
        "moe_layout": moe_layout,
    }
    if eff_blk_k is not None:
        qcfg["blk_k"] = eff_blk_k
    if moe_down_bpw is not None:
        qcfg["moe_down_bpw"] = float(moe_down_bpw)
    if expert_protect_frac > 0.0:
        qcfg["expert_protect_frac"] = float(expert_protect_frac)
    if expert_protect_bpw is not None:
        qcfg["expert_protect_bpw"] = float(expert_protect_bpw)
    if moe_layout == "stacked" and groups_used:
        qcfg["moe_stacks"] = {g: list(GROUPS_V5[g]) for g in sorted(groups_used)}
    if layer_overrides:
        qcfg["layer_overrides"] = layer_overrides
    if row_table_quant != "none":
        qcfg["row_table_quant"] = row_table_quant
    if dense_dtype != "preserve":
        qcfg["dense_dtype"] = dense_dtype
    cfg["quantization_config"] = qcfg

    replaced_keys = set(layer_of_ckpt)
    _wmap_out, non_quant_count, dst_bytes, total_shards, rt_summary = (
        _export_sharded_checkpoint_v6(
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
            norm_overrides=norm_overrides,
            format_version=fmt_ver,
        )
    )

    manifest_path = write_sha256_manifest_v6(dst, format_version=fmt_ver)
    src_shards = sorted(set(wmap.values()))
    if all((src / sh).is_file() for sh in src_shards):
        src_bytes = sum((src / sh).stat().st_size for sh in src_shards)
    else:
        idx_p = src / "model.safetensors.index.json"
        idx_meta = (
            json.loads(idx_p.read_text()).get("metadata", {}) if idx_p.is_file() else {}
        )
        src_bytes = int(idx_meta.get("total_size", 0))
    report: dict[str, Any] = {
        "source": str(src),
        "destination": str(dst),
        "mode": "streaming",
        "model_dtype": model_dtype,
        "dense_dtype": dense_dtype,
        "row_tables": rt_summary,
        "format_version": fmt_ver,
        "quantization_config": qcfg,
        "quantized_layers": q_count,
        "non_quantized_tensors": non_quant_count,
        "total_linear_weights": q_weights,
        "calib_tokens": calib_tokens,
        "allow_short_calib": bool(allow_short_calib),
        "modeled_bpw": modeled_sum / max(q_weights, 1),
        "actual_quant_bytes": q_bytes,
        "actual_quant_bpw": (q_bytes * 8.0) / max(q_weights, 1),
        "frac_by_code": {
            c: n / max(q_weights, 1) for c, n in sorted(code_weight_counts.items())
        },
        "shards": total_shards,
        "src_safetensors_bytes": src_bytes,
        "dst_safetensors_bytes": dst_bytes,
        "sha256_manifest": str(manifest_path.name),
        "qad": (
            {
                "enabled": True,
                "activation_quant": "a8_pertok_rfs_act",
                "qad_steps": int(qad_steps),
                "qad_batch": int(qad_batch),
                "qad_val": int(qad_val),
                "qad_seqs": int(len(hidden_q)),
                "improved_layers": int(qad_improved_layers),
                "kept_layers": int(qad_kept_layers),
                "elapsed_sec": round(t_qad_total, 2),
                "layers": qad_layer_logs,
            }
            if (calibrated and qad and qad_steps > 0)
            else {"enabled": False}
        ),
        "export_sec": round(time.time() - t0, 2),
    }
    atomic_json(dst / "hi2v6_report.json", report)

    if verify:
        structural = validate_checkpoint(dst, require_report=True, log=log)
        numerical = verify_checkpoint(src, dst, max_tensors=min(8, q_count), log=log)
        report["verification"] = {
            "structural": structural,
            "numerical": numerical,
        }
        atomic_json(dst / "hi2v6_report.json", report)

    return report


__all__ = ["quantize_streaming_v6"]
