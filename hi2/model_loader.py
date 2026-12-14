# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the hi2 project
"""Checkpoint-native dtype resolution, multimodal/Hy4 loader, and single-module materialization."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

_DTYPE_ALIASES: dict[str, str | torch.dtype] = {
    "auto": "auto",
    "bfloat16": torch.bfloat16,
    "bf16": torch.bfloat16,
    "float16": torch.float16,
    "fp16": torch.float16,
    "float32": torch.float32,
    "fp32": torch.float32,
}

_MULTIMODAL_MODEL_TYPES = frozenset(
    {
        "hy_v4_flash",
        "hy_v4_vl",
        "qwen3_vl",
        "qwen3_5",
        "qwen3_5_moe",
        "qwen4_moe",
        "qwen4_moe_text",
    }
)

_MULTIMODAL_ARCH_SUFFIXES = (
    "ForConditionalGeneration",
    "ForVision2Seq",
    "ForImageTextToText",
)

# Bidirectional module-path <-> checkpoint-key renames matching transformers PR #50903 (`hy_v4_flash`).
# Stored as (module_fragment, checkpoint_fragment) pairs.
HY_V4_FLASH_KEY_RENAMES: tuple[tuple[str, str], ...] = (
    (".self_attn.sinks", ".self_attn.learnable_sink_param"),
    (".self_attn.gate_proj.", ".self_attn.linear_gate."),
    (".post_self_attn_layernorm.", ".self_attn.post_proj_norm."),
    (".post_mlp_layernorm.", ".mlp.post_fc2_norm."),
    (".mlp.pre_expert_proj.", ".mlp.routed_expert_down_proj."),
    (".mlp.post_expert_proj.", ".mlp.routed_expert_up_proj."),
    (".attn_hc.fn", ".hc_attn_layer.hc_pre.hc_fn"),
    (".attn_hc.base", ".hc_attn_layer.hc_pre.hc_base"),
    (".attn_hc.scale", ".hc_attn_layer.hc_pre.hc_scale"),
    (".ffn_hc.fn", ".hc_mlp_layer.hc_pre.hc_fn"),
    (".ffn_hc.base", ".hc_mlp_layer.hc_pre.hc_base"),
    (".ffn_hc.scale", ".hc_mlp_layer.hc_pre.hc_scale"),
    (".hc_head.hc_fn", ".hc_head.hc_head_fn"),
    (".hc_head.hc_base", ".hc_head.hc_head_base"),
    (".hc_head.hc_scale", ".hc_head.hc_head_scale"),
)

DEFAULT_MMAP_PATTERNS: tuple[str, ...] = (
    r"engram_layer\.multi_head_embedding\.embedding\.weight$",
    r"ngram_embedding\.shard_\d+\.weight$",
    r"ple_embedding\..*\.weight$",
)


def resolve_torch_dtype(model_dtype: str = "auto") -> str | torch.dtype:
    """Resolve CLI/config ``model_dtype``; ``'auto'`` preserves native checkpoint dtypes."""
    key = str(model_dtype).strip().lower()
    if key not in _DTYPE_ALIASES:
        raise ValueError(
            f"unsupported model_dtype {model_dtype!r}; "
            "expected 'auto', 'bfloat16', 'float16', or 'float32'"
        )
    return _DTYPE_ALIASES[key]


def read_config_dict(src: Path) -> dict[str, Any]:
    cfg_path = Path(src) / "config.json"
    if not cfg_path.is_file():
        return {}
    return json.loads(cfg_path.read_text(encoding="utf-8"))


def is_multimodal_config(cfg: dict[str, Any]) -> bool:
    """True when ``cfg`` requires ``AutoModelForImageTextToText`` instead of ``AutoModelForCausalLM``."""
    model_type = str(cfg.get("model_type") or "").lower()
    if model_type in _MULTIMODAL_MODEL_TYPES:
        return True
    archs = cfg.get("architectures") or []
    return any(
        isinstance(a, str) and a.endswith(_MULTIMODAL_ARCH_SUFFIXES) for a in archs
    )


def _install_rope_aliases():
    """Temporarily alias custom rope types some checkpoints use (e.g. LFM3 axial).

    Transformers only ships a fixed ``ROPE_INIT_FUNCTIONS`` table; a custom
    model written against an older table (or using its own axial rotary code)
    still triggers ``_init_weights`` lookup and dies with KeyError. The custom
    forward keeps its own math; the alias only lets weight initialization run.
    """
    try:
        from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS
    except Exception:
        return lambda: None
    import torch

    def _compat_rope_init(config, device=None, seq_len=None, **kwargs):
        """Plain base RoPE for custom 1D/2D types absent from the table."""
        dim = getattr(config, "head_dim", None) or (
            config.hidden_size // config.num_attention_heads
        )
        base = float(getattr(config, "rope_theta", None) or 10_000.0)
        partial = getattr(config, "partial_rotary_factor", None)
        if partial is None and isinstance(
            getattr(config, "rope_parameters", None), dict
        ):
            for val in config.rope_parameters.values():
                if isinstance(val, dict) and val.get("partial_rotary_factor"):
                    partial = val["partial_rotary_factor"]
                    break
        n = max(1, int((dim // 2) * float(partial or 1.0)))
        inv = 1.0 / (
            base
            ** (
                torch.arange(0, 2 * n, 2, dtype=torch.float32, device=device)
                / float(dim)
            )
        )
        return inv, 1.0

    added = []
    for alias in ("axial", "default_2d", "2d"):
        if alias not in ROPE_INIT_FUNCTIONS:
            ROPE_INIT_FUNCTIONS[alias] = _compat_rope_init
            added.append(alias)

    def undo():
        for alias in added:
            ROPE_INIT_FUNCTIONS.pop(alias, None)

    return undo


def _rope_skip_during_init():
    """Patch ``_init_weights`` only for the duration of a checkpoint load."""

    # Custom rotary modules compute their own per-layer-type buffers in
    # __init__; the generic PreTrainedModel._init_weights rope branch tries to
    # refill them from the model config and can mismatch (or KeyError) on
    # multi-rotary checkpoints. Their buffers are non-persistent and correct,
    # so skip rope modules in weight init and leave every other module intact.
    try:
        from transformers.modeling_utils import PreTrainedModel

        orig = PreTrainedModel._init_weights
        if not getattr(orig, "_hi2_rope_skip", False):

            def _init_weights_no_rope(self, module):
                # Only custom (non-transformers) rotary modules need the skip;
                # standard backbones such as OLMoE must keep their init.
                if getattr(module, "inv_freq", None) is not None and not type(
                    module
                ).__module__.startswith("transformers"):
                    return None
                return orig(self, module)

            _init_weights_no_rope._hi2_rope_skip = True
            PreTrainedModel._init_weights = _init_weights_no_rope
            return lambda: setattr(PreTrainedModel, "_init_weights", orig)
    except Exception:
        pass
    return lambda: None


def load_tokenizer(src: Path | str, *, trust_remote_code: bool = False):
    """Load tokenizer without hanging on interactive ``auto_map`` confirmation prompts."""
    from transformers import AutoTokenizer, PreTrainedTokenizerFast

    src_p = Path(src)
    if not trust_remote_code and src_p.is_dir():
        tok_cfg_p = src_p / "tokenizer_config.json"
        if tok_cfg_p.is_file():
            tok_cfg = json.loads(tok_cfg_p.read_text(encoding="utf-8"))
            if "auto_map" in tok_cfg:
                compat = src_p / "tokenizer-compat"
                if (compat / "tokenizer.json").is_file():
                    return AutoTokenizer.from_pretrained(
                        compat, trust_remote_code=False
                    )
                if (src_p / "tokenizer.json").is_file():
                    return PreTrainedTokenizerFast.from_pretrained(src_p)
    return AutoTokenizer.from_pretrained(src, trust_remote_code=trust_remote_code)


def _auto_model_class(cfg: dict[str, Any]):
    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText

    return (
        AutoModelForImageTextToText
        if is_multimodal_config(cfg)
        else AutoModelForCausalLM
    )


def _re_raise_if_hy_v4_flash_missing(exc: Exception, cfg: dict[str, Any]) -> None:
    model_type = str(cfg.get("model_type") or "")
    if model_type == "hy_v4_flash" or "hy_v4_flash" in str(exc):
        raise RuntimeError(
            "installed `transformers` does not recognize model_type='hy_v4_flash'; "
            "install transformers PR #50903 "
            "(git+https://github.com/huggingface/transformers.git@refs/pull/50903/head)"
        ) from exc


def load_hf_model(
    src: Path,
    *,
    model_dtype: str = "auto",
    low_cpu_mem_usage: bool = True,
    trust_remote_code: bool = False,
):
    """Load an HF model in its native checkpoint dtype by default (never forced fp32)."""
    undo_aliases = _install_rope_aliases()
    from transformers import AutoModelForImageTextToText

    src = Path(src)
    cfg = read_config_dict(src)
    dtype = resolve_torch_dtype(model_dtype)
    auto_cls = _auto_model_class(cfg)
    restore = _rope_skip_during_init()
    try:
        try:
            return auto_cls.from_pretrained(
                src,
                dtype=dtype,
                low_cpu_mem_usage=low_cpu_mem_usage,
                trust_remote_code=trust_remote_code,
            )
        except ValueError as exc:
            if auto_cls is not AutoModelForImageTextToText:
                try:
                    return AutoModelForImageTextToText.from_pretrained(
                        src,
                        dtype=dtype,
                        low_cpu_mem_usage=low_cpu_mem_usage,
                        trust_remote_code=trust_remote_code,
                    )
                except (KeyError, ValueError) as exc2:
                    _re_raise_if_hy_v4_flash_missing(exc2, cfg)
                    raise
            _re_raise_if_hy_v4_flash_missing(exc, cfg)
            raise
        except KeyError as exc:
            _re_raise_if_hy_v4_flash_missing(exc, cfg)
            raise
    finally:
        restore()
        undo_aliases()


def _build_qwen4_exp_meta(raw_cfg: dict[str, Any]):
    """Instantiate Qwen4Exp meta model when ``transformers`` lacks ``qwen4_moe`` alias."""
    try:
        from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpConfig
        from transformers.models.qwen4_exp.modeling_qwen4_exp import (
            Qwen4ExpForConditionalGeneration,
        )
    except ImportError as exc:
        raise KeyError("qwen4_moe") from exc

    cfg = Qwen4ExpConfig(**raw_cfg)
    with torch.device("meta"):
        return Qwen4ExpForConditionalGeneration(cfg)


def build_meta_model(src: Path, *, trust_remote_code: bool = False):
    """Instantiate the model architecture on ``meta`` device (zero weight RAM allocated)."""
    from transformers import (
        AutoConfig,
        AutoModelForCausalLM,
        AutoModelForImageTextToText,
    )

    src = Path(src)
    raw_cfg = read_config_dict(src)
    try:
        cfg = AutoConfig.from_pretrained(src, trust_remote_code=trust_remote_code)
    except (KeyError, ValueError) as exc:
        if str(raw_cfg.get("model_type") or "") in ("qwen4_moe", "qwen4_moe_text"):
            return _build_qwen4_exp_meta(raw_cfg)
        _re_raise_if_hy_v4_flash_missing(exc, raw_cfg)
        raise

    auto_cls = _auto_model_class(raw_cfg)
    with torch.device("meta"):
        try:
            return auto_cls.from_config(cfg, trust_remote_code=trust_remote_code)
        except ValueError:
            if auto_cls is not AutoModelForImageTextToText and type(cfg) in getattr(
                AutoModelForImageTextToText, "_model_mapping", ()
            ):
                return AutoModelForImageTextToText.from_config(
                    cfg, trust_remote_code=trust_remote_code
                )
            if auto_cls is not AutoModelForCausalLM and type(cfg) in getattr(
                AutoModelForCausalLM, "_model_mapping", ()
            ):
                return AutoModelForCausalLM.from_config(
                    cfg, trust_remote_code=trust_remote_code
                )
            raise


def candidate_checkpoint_keys(name: str, model_type: str | None = None) -> list[str]:
    """Generate candidate checkpoint keys matching HF module path ``name``."""
    prefixes = [name]
    if name.startswith("model.language_model."):
        prefixes.append(name.replace("model.language_model.", "model.", 1))
        prefixes.append(name.removeprefix("model.language_model."))
    elif name.startswith("language_model."):
        prefixes.append(name.removeprefix("language_model."))
        prefixes.append("model." + name.removeprefix("language_model."))
    elif name.startswith("model."):
        prefixes.append(name.replace("model.", "model.language_model.", 1))
    else:
        prefixes.append("model." + name)
        prefixes.append("model.language_model." + name)

    if name.startswith("model.vision_tower."):
        prefixes.append(name.replace("model.vision_tower.", "vit.", 1))
    elif name.startswith("vit."):
        prefixes.append(name.replace("vit.", "model.vision_tower.", 1))

    out: list[str] = []
    seen: set[str] = set()

    def push(cand: str) -> None:
        if cand not in seen:
            seen.add(cand)
            out.append(cand)

    for base in prefixes:
        push(base)
        for mod_frag, ckpt_frag in HY_V4_FLASH_KEY_RENAMES:
            if mod_frag in base:
                push(base.replace(mod_frag, ckpt_frag))
            if ckpt_frag in base:
                push(base.replace(ckpt_frag, mod_frag))
    return out


class _MmapEmbeddingTable(nn.Module):
    """Disk-mmap'd embedding table kept on CPU; never deep-copied or moved to GPU."""

    def __init__(
        self,
        table: torch.Tensor,
        handle: object,
        weight_name: str = "",
        *,
        scale: torch.Tensor | None = None,
        scale_handle: object | None = None,
        out_dtype: torch.dtype | None = None,
    ):
        super().__init__()
        self._table = table
        self._handle = handle
        self._scale = scale
        self._scale_handle = scale_handle
        self._out_dtype = out_dtype or torch.bfloat16
        self.weight_name = weight_name

    @property
    def weight(self) -> torch.Tensor:
        return self._table

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        ids_cpu = ids.to(self._table.device)
        if self._scale is not None:
            emb = self._table[ids_cpu].float()
            sc = self._scale[ids_cpu.to(self._scale.device)].float().unsqueeze(-1)
            return (emb * sc).to(self._out_dtype).to(ids.device)
        return F.embedding(ids_cpu, self._table).to(ids.device)

    def __deepcopy__(self, memo):
        return self

    def _apply(self, fn, recurse=True):
        # Keep the mmap table on CPU in its native checkpoint dtype when parent moves to GPU.
        return self


class _ShardedMmapEmbeddingTable(nn.Module):
    """Mmap-backed row-sharded embedding table (``shard_0..shard_{M-1}.weight``)."""

    def __init__(
        self,
        shards: list[tuple[int, int, Any, Any]],
        total_rows: int,
        dim: int,
        weight_name: str = "",
        *,
        out_dtype: torch.dtype | None = None,
    ):
        super().__init__()
        self._shards = shards  # list of (r0, r1, PySafeSlice, safe_open_handle)
        self._total_rows = int(total_rows)
        self._dim = int(dim)
        self._out_dtype = out_dtype or torch.bfloat16
        self.weight_name = weight_name
        self._dummy_meta = torch.empty((0,), dtype=self._out_dtype, device="cpu")

    @property
    def weight(self) -> torch.Tensor:
        return self._dummy_meta

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        shape = ids.shape
        flat = ids.detach().to("cpu", dtype=torch.int64).reshape(-1)
        if flat.numel() == 0:
            return torch.empty(
                (*shape, self._dim), dtype=self._out_dtype, device=ids.device
            )
        uniq, inv = torch.unique(flat, sorted=True, return_inverse=True)
        uniq_emb = torch.empty((uniq.numel(), self._dim), dtype=self._out_dtype)
        for r0, r1, sl, _handle in self._shards:
            mask = (uniq >= r0) & (uniq < r1)
            if not bool(mask.any()):
                continue
            local_idx = (uniq[mask] - r0).tolist()
            gathered = sl[local_idx]
            if gathered.dtype != self._out_dtype:
                gathered = gathered.to(self._out_dtype)
            uniq_emb[mask] = gathered
        out = uniq_emb[inv].reshape(*shape, self._dim)
        return out.to(ids.device)

    def __deepcopy__(self, memo):
        return self

    def _apply(self, fn, recurse=True):
        return self


def _reinit_non_persistent_buffers(
    module: nn.Module, target_device: torch.device | str
) -> None:
    """Recompute non-persistent buffers on modules moved off ``meta``."""
    target_dev = torch.device(target_device)
    for sub in module.modules():
        if (
            hasattr(sub, "head_offsets")
            and callable(sub.head_offsets)
            and hasattr(sub, "offsets")
        ):
            sub.offsets = sub.head_offsets().to(target_dev)
        if hasattr(sub, "config_head_vocab_sizes") and hasattr(sub, "head_vocab_sizes"):
            sub.head_vocab_sizes = torch.tensor(
                sub.config_head_vocab_sizes, device=target_dev
            )
        if hasattr(sub, "draw_hash_multipliers") and hasattr(sub, "hash_multipliers"):
            size = (
                int(sub.lookup_table.shape[0])
                if hasattr(sub, "lookup_table")
                and sub.lookup_table.device.type != "meta"
                else int(sub.hash_multipliers.shape[0])
            )
            sub.hash_multipliers = sub.draw_hash_multipliers(size).to(target_dev)
        has_meta_buf = any(
            buf.device.type == "meta" for buf in sub.buffers(recurse=False)
        )
        if (
            has_meta_buf
            and hasattr(sub, "config")
            and (hasattr(sub, "rope_type") or hasattr(sub, "rope_init_fn"))
        ):
            try:
                fresh = type(sub)(sub.config, device=target_dev)
            except TypeError:
                fresh = type(sub)(sub.config)
            for bname, buf in fresh.named_buffers(recurse=False):
                sub.register_buffer(bname, buf.to(target_dev), persistent=False)


_SAFE_DTYPE_MAP: dict[str, torch.dtype] = {
    "BF16": torch.bfloat16,
    "F16": torch.float16,
    "F32": torch.float32,
}


def _maybe_build_sharded_mmap(
    full_name: str,
    model_type: str | None,
    wmap: dict[str, str],
    get_handle,
    target_dtype: torch.dtype | None,
    kept_handles: list[Any],
) -> _ShardedMmapEmbeddingTable | None:
    """Build a :class:`_ShardedMmapEmbeddingTable` when disk stores ``shard_0..N.weight``."""
    candidates: list[str] = []
    for cand in candidate_checkpoint_keys(full_name, model_type=model_type):
        if cand.endswith(".weight"):
            candidates.append(cand.removesuffix(".weight"))
    matched_base = None
    for base in candidates:
        if f"{base}.shard_0.weight" in wmap:
            matched_base = base
            break
    if matched_base is None:
        return None

    pat = re.compile(rf"^{re.escape(matched_base)}\.shard_(\d+)\.weight$")
    shard_items: list[tuple[int, str]] = []
    for key in wmap:
        m = pat.match(key)
        if m is not None:
            shard_items.append((int(m.group(1)), key))
    if not shard_items:
        return None
    shard_items.sort(key=lambda item: item[0])

    shards: list[tuple[int, int, Any, Any]] = []
    r0 = 0
    dim = 0
    eff_dtype = target_dtype
    for _idx, skey in shard_items:
        handle = get_handle(wmap[skey])
        kept_handles.append(handle)
        sl = handle.get_slice(skey)
        shape = tuple(int(d) for d in sl.get_shape())
        if len(shape) != 2:
            return None
        if dim == 0:
            dim = shape[1]
        if eff_dtype is None:
            eff_dtype = _SAFE_DTYPE_MAP.get(str(sl.get_dtype()), torch.bfloat16)
        r1 = r0 + shape[0]
        shards.append((r0, r1, sl, handle))
        r0 = r1
    return _ShardedMmapEmbeddingTable(
        shards, r0, dim, f"{matched_base}.weight", out_dtype=eff_dtype
    )


def materialize_module_from_safetensors(
    module: nn.Module,
    module_prefix: str,
    src: Path,
    wmap: dict[str, str],
    *,
    model_type: str | None = None,
    target_dtype: torch.dtype | None = None,
    mmap_patterns: tuple[str, ...] = DEFAULT_MMAP_PATTERNS,
    device: torch.device | str = "cpu",
    open_handles: dict[str, Any] | None = None,
) -> list[Any]:
    """Load only ``module``'s weights/buffers from safetensors, mmap-backing large embeddings.

    Parameters are loaded in their checkpoint dtype unless ``target_dtype`` is given.
    """
    from safetensors import safe_open

    from .checkpoint import ensure_shard_local

    src = Path(src)
    local_handles: dict[str, Any] = {} if open_handles is None else open_handles
    mmap_res = [re.compile(pat) for pat in mmap_patterns]
    kept_handles: list[Any] = []
    target_dev = torch.device(device)

    def get_handle(shard: str):
        h = local_handles.get(shard)
        if h is None:
            shard_path = ensure_shard_local(src, shard)
            h = safe_open(shard_path, framework="pt", device="cpu")
            local_handles[shard] = h
        return h

    def resolve_key(full_name: str) -> str | None:
        for cand in candidate_checkpoint_keys(full_name, model_type=model_type):
            if cand in wmap:
                return cand
        return None

    def make_param_or_buffer(tensor: torch.Tensor, is_param: bool, req_grad: bool):
        if target_dtype is not None and tensor.is_floating_point():
            tensor = tensor.to(target_dtype)
        return tensor.to(target_dev)

    # Refresh any sharded mmap wrappers from an earlier streaming/QAD pass on this module.
    mmap_replacements: list[tuple[str, nn.Module]] = []
    for rel_mod, sub in list(module.named_modules()):
        if isinstance(sub, _ShardedMmapEmbeddingTable) and rel_mod:
            refreshed = _maybe_build_sharded_mmap(
                f"{module_prefix}.{rel_mod}.weight"
                if module_prefix
                else f"{rel_mod}.weight",
                model_type,
                wmap,
                get_handle,
                target_dtype,
                kept_handles,
            )
            if refreshed is not None:
                mmap_replacements.append((rel_mod, refreshed))

    # Materialize parameters
    for rel_name, prm in list(module.named_parameters(recurse=True)):
        full_name = f"{module_prefix}.{rel_name}" if module_prefix else rel_name
        ckpt_key = resolve_key(full_name)
        if ckpt_key is None:
            parent_path, _, attr = rel_name.rpartition(".")
            if attr == "weight" and parent_path:
                sharded_wrapper = _maybe_build_sharded_mmap(
                    full_name, model_type, wmap, get_handle, target_dtype, kept_handles
                )
                if sharded_wrapper is not None:
                    mmap_replacements.append((parent_path, sharded_wrapper))
            continue
        handle = get_handle(wmap[ckpt_key])
        if any(rx.search(full_name) or rx.search(ckpt_key) for rx in mmap_res):
            tensor = handle.get_tensor(ckpt_key)
            parent_path, _, attr = rel_name.rpartition(".")
            if attr == "weight" and parent_path:
                scale_tensor = None
                scale_handle = None
                if tensor.dtype == torch.int8:
                    skey = f"{ckpt_key.removesuffix('.weight')}.weight_scale_inv"
                    s_cand = resolve_key(skey) or (skey if skey in wmap else None)
                    if s_cand is not None:
                        scale_handle = get_handle(wmap[s_cand])
                        scale_tensor = scale_handle.get_tensor(s_cand)
                        kept_handles.append(scale_handle)
                mmap_replacements.append(
                    (
                        parent_path,
                        _MmapEmbeddingTable(
                            tensor,
                            handle,
                            ckpt_key,
                            scale=scale_tensor,
                            scale_handle=scale_handle,
                            out_dtype=target_dtype,
                        ),
                    )
                )
                kept_handles.append(handle)
                continue
        tensor = handle.get_tensor(ckpt_key).clone()
        t = make_param_or_buffer(tensor, True, prm.requires_grad)
        parent_path, _, attr = rel_name.rpartition(".")
        parent = module.get_submodule(parent_path) if parent_path else module
        setattr(parent, attr, nn.Parameter(t, requires_grad=False))

    # Materialize persistent buffers (leave missing non-persistent meta buffers for
    # _reinit_non_persistent_buffers, e.g. rotary_emb.inv_freq).
    for rel_name, buf in list(module.named_buffers(recurse=True)):
        if buf.device.type != "meta":
            continue
        full_name = f"{module_prefix}.{rel_name}" if module_prefix else rel_name
        parent_path, _, attr = rel_name.rpartition(".")
        parent = module.get_submodule(parent_path) if parent_path else module
        is_persistent = attr not in getattr(parent, "_non_persistent_buffers_set", ())
        ckpt_key = resolve_key(full_name)
        if ckpt_key is not None:
            handle = get_handle(wmap[ckpt_key])
            tensor = handle.get_tensor(ckpt_key).clone()
            t = (
                tensor.to(target_dtype)
                if (target_dtype is not None and tensor.is_floating_point())
                else tensor
            ).to(target_dev)
            parent.register_buffer(attr, t, persistent=is_persistent)
        elif is_persistent:
            t = torch.zeros(buf.shape, dtype=buf.dtype, device=target_dev)
            parent.register_buffer(attr, t, persistent=True)

    # Swap mmap-backed embedding modules (e.g. Engram multi_head_embedding.embedding)
    for mod_rel_path, wrapper in mmap_replacements:
        grand_path, _, mod_attr = mod_rel_path.rpartition(".")
        grand = module.get_submodule(grand_path) if grand_path else module
        setattr(grand, mod_attr, wrapper)

    # Materialize tied outputs such as lm_head.weight from embed_tokens if missing directly
    for rel_name, prm in list(module.named_parameters(recurse=True)):
        if prm.device.type != "meta":
            continue
        if rel_name == "lm_head.weight" or rel_name.endswith(".lm_head.weight"):
            for cand in (
                "model.embed_tokens.weight",
                "model.language_model.embed_tokens.weight",
            ):
                if cand in wmap:
                    handle = get_handle(wmap[cand])
                    tensor = handle.get_tensor(cand).clone()
                    t = make_param_or_buffer(tensor, True, False)
                    parent_path, _, attr = rel_name.rpartition(".")
                    parent = (
                        module.get_submodule(parent_path) if parent_path else module
                    )
                    setattr(parent, attr, nn.Parameter(t, requires_grad=False))
                    break

    _reinit_non_persistent_buffers(module, target_dev)

    # Zero-fill any remaining non-persistent meta buffers that _reinit_non_persistent_buffers
    # did not recompute, while preserving their non-persistent status.
    for rel_name, buf in list(module.named_buffers(recurse=True)):
        if buf.device.type != "meta":
            continue
        parent_path, _, attr = rel_name.rpartition(".")
        parent = module.get_submodule(parent_path) if parent_path else module
        is_persistent = attr not in getattr(parent, "_non_persistent_buffers_set", ())
        parent.register_buffer(
            attr,
            torch.zeros(buf.shape, dtype=buf.dtype, device=target_dev),
            persistent=is_persistent,
        )
    return kept_handles


def release_module_to_meta(module: nn.Module) -> None:
    """Drop materialized weights of a single module/layer back to ``meta`` to free host RAM."""
    for sub in module.modules():
        if isinstance(sub, _ShardedMmapEmbeddingTable):
            sub._shards = []
    for rel_name, prm in list(module.named_parameters(recurse=True)):
        parent_path, _, attr = rel_name.rpartition(".")
        parent = module.get_submodule(parent_path) if parent_path else module
        setattr(
            parent,
            attr,
            nn.Parameter(
                torch.empty(prm.shape, dtype=prm.dtype, device="meta"),
                requires_grad=False,
            ),
        )
    for rel_name, buf in list(module.named_buffers(recurse=True)):
        parent_path, _, attr = rel_name.rpartition(".")
        parent = module.get_submodule(parent_path) if parent_path else module
        is_persistent = attr not in getattr(parent, "_non_persistent_buffers_set", ())
        parent.register_buffer(
            attr,
            torch.empty(buf.shape, dtype=buf.dtype, device="meta"),
            persistent=is_persistent,
        )
