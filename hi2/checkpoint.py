# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the hi2 project
"""Checkpoint I/O, eligibility, verification, dense export, and portable bundles (HI2 v4.1)."""

from __future__ import annotations

import ast
import json
import math
import os
import shutil
import struct
import threading
import urllib.request
from collections.abc import Sequence
from pathlib import Path

import regex as re
import torch

from .format_v4 import (
    FORMAT_VERSION_V41,
    QUANT_METHOD_V4_NAMES,
    SUPPORTED_V4_VERSIONS,
    TENSOR_PREFIX_V4,
    HI2V4Checkpoint,
    dequantize_v4,
    from_tensors_v4,
    split_stack_v4,
    tensor_bpw_v4,
)
from .paths import check_output_paths
from .runtime import file_digest

# Embeddings, output heads, norms, routers, indexers, vision towers, drafters, tiny GDN a/b, and iHC stay dense.
DEFAULT_EXCLUDE = (
    r"(embed|lm_head|norm|\.mlp\.gate(\.weight)?$|router|indexer|conv1d"
    r"|\.in_proj_[ab](\.weight)?$|hyper_connection|\.ple\.(key_proj|value_proj|conv1d)"
    r"|shared_expert_gate|(^|\.)visual\.|(^|\.)mtp\."
    r"|ngram_embedding\.shard_\d+"
    r"|engram_layer\.multi_head_embedding|(^|\.)vit\.|(^|\.)vision_tower\.|(^|\.)dfly_layers\."
    r"|hc_(attn|mlp)_layer|(attn|ffn)_hc|hc_head|\.bias$)"
)
# Structural non-decoder towers that ``plain8_include`` must never pull in.
_HARD_EXCLUDE_V5 = re.compile(r"(^|\.)(mtp|visual|vit|vision_tower|dfly_layers)\.")
SPEC_VERSION = FORMAT_VERSION_V41


def _json_object(pairs):
    out = {}
    for key, value in pairs:
        if key in out:
            raise ValueError(f"duplicate JSON key {key!r}")
        out[key] = value
    return out


def _invalid_constant(value):
    raise ValueError(f"nonfinite JSON value {value}")


def _read_json(path: Path) -> dict:
    try:
        value = json.loads(
            path.read_text(),
            object_pairs_hook=_json_object,
            parse_constant=_invalid_constant,
        )
        if not isinstance(value, dict):
            raise ValueError("expected a JSON object")
        return value
    except (OSError, ValueError) as exc:
        raise ValueError(f"{path}: {exc}") from exc


def _local_path(root: Path, name: str, *, contained: bool = True) -> Path:
    """Reject lexical traversal; writes/artifact validation also reject escaping links."""
    rel = Path(name)
    if not name or rel.is_absolute() or ".." in rel.parts or rel == Path("."):
        raise ValueError(f"{root}: unsafe checkpoint path {name!r}")
    path = root / rel
    if contained and not path.resolve().is_relative_to(root.resolve()):
        raise ValueError(f"{path}: checkpoint path escapes {root}")
    return path


def weight_map(d: Path) -> dict[str, str]:
    """Tensor name -> shard file; a single-file checkpoint has no index."""
    from safetensors import safe_open

    d = Path(d)
    idx = _local_path(d, "model.safetensors.index.json", contained=False)
    if idx.exists() or idx.is_symlink():
        result = _read_json(idx).get("weight_map")
        if not isinstance(result, dict) or not result:
            raise ValueError(f"{idx}: weight_map must be a nonempty object")
        for name, shard in result.items():
            if (
                not name
                or not isinstance(shard, str)
                or not shard.endswith(".safetensors")
            ):
                raise ValueError(f"{idx}: invalid weight_map entry {name!r}: {shard!r}")
            _local_path(d, shard, contained=False)
        return result
    with safe_open(_local_path(d, "model.safetensors", contained=False), "pt") as f:
        return dict.fromkeys(f.keys(), "model.safetensors")  # noqa: SIM118


def source_map(d: Path) -> dict[str, str]:
    """Decoded weight map of a stock Inkling-2 or standard HF directory."""
    from .inkling_source import stock_view

    view = stock_view(d)
    return weight_map(d) if view is None else view.weight_map()


_LAZY_SHARD_LOCK = threading.Lock()
_LAZY_HEADER_CACHE: dict[tuple[str, str], dict[str, dict]] = {}


def _lazy_hf_repo(src: Path, shard: str) -> str | None:
    if (Path(src) / shard).is_file():
        return None
    return os.environ.get("HI2_LAZY_HF_REPO") or None


def _lazy_cache_dir() -> Path:
    return Path(os.environ.get("HI2_LAZY_CACHE_DIR", "/tmp/hi2_shard_cache"))


def _evict_lazy_cache_lru(cache_dir: Path, keep_shard: str | None = None) -> None:
    max_gb = float(os.environ.get("HI2_LAZY_MAX_GB", "140"))
    target_bytes = int(max_gb * 0.90 * (1024**3))
    if not cache_dir.exists():
        return
    entries = []
    total = 0
    for p in cache_dir.rglob("*.safetensors"):
        if not p.is_file() or p.is_symlink():
            continue
        if keep_shard is not None and p.name == Path(keep_shard).name:
            continue
        st = p.stat()
        total += st.st_size
        entries.append((st.st_mtime, st.st_size, p))
    entries.sort(key=lambda item: item[0])
    for _mt, sz, p in entries:
        if total <= target_bytes:
            break
        try:
            p.unlink()
            total -= sz
        except OSError:
            pass


def ensure_shard_local(d: Path, shard: str) -> Path:
    """Resolve a shard path locally, downloading lazily from ``$HI2_LAZY_HF_REPO`` if enabled."""
    local = Path(d) / shard
    if local.is_file():
        return local
    repo = _lazy_hf_repo(Path(d), shard)
    if repo is None:
        return local
    cache_dir = _lazy_cache_dir()
    rev = os.environ.get("HI2_LAZY_HF_REV", "main")
    with _LAZY_SHARD_LOCK:
        cached = cache_dir / shard
        if cached.is_file():
            os.utime(cached, None)
            return cached
        cache_dir.mkdir(parents=True, exist_ok=True)
        _evict_lazy_cache_lru(cache_dir, keep_shard=shard)
        from huggingface_hub import hf_hub_download

        hf_hub_download(
            repo_id=repo,
            revision=rev,
            filename=shard,
            local_dir=str(cache_dir),
        )
        if cached.is_file():
            os.utime(cached, None)
        return cached


def _fetch_safetensors_header(repo: str, rev: str, shard: str) -> dict[str, dict]:
    ckey = (f"{repo}@{rev}", shard)
    if ckey in _LAZY_HEADER_CACHE:
        return _LAZY_HEADER_CACHE[ckey]
    cache_dir = _lazy_cache_dir()
    hdr_path = cache_dir / "_headers" / f"{shard}.json"
    if hdr_path.is_file():
        hdr = json.loads(hdr_path.read_text())
        _LAZY_HEADER_CACHE[ckey] = hdr
        return hdr
    from huggingface_hub import hf_hub_url

    try:
        from huggingface_hub.utils import build_hf_headers
    except ImportError:
        from huggingface_hub import build_hf_headers

    url = hf_hub_url(repo_id=repo, filename=shard, revision=rev)
    headers = build_hf_headers()
    req = urllib.request.Request(url, headers={**headers, "Range": "bytes=0-131071"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        chunk = resp.read()
    hdr_len = struct.unpack("<Q", chunk[:8])[0]
    need = 8 + hdr_len
    if need > len(chunk):
        req2 = urllib.request.Request(
            url, headers={**headers, "Range": f"bytes={len(chunk)}-{need - 1}"}
        )
        with urllib.request.urlopen(req2, timeout=60) as resp2:
            chunk = chunk + resp2.read()
    hdr = json.loads(chunk[8:need].decode("utf-8"))
    hdr.pop("__metadata__", None)
    hdr_path.parent.mkdir(parents=True, exist_ok=True)
    hdr_path.write_text(json.dumps(hdr))
    _LAZY_HEADER_CACHE[ckey] = hdr
    return hdr


class _LazySafetensorsSlice:
    def __init__(self, meta: dict, load_real_fn, key: str):
        self._meta = meta
        self._load_real = load_real_fn
        self._key = key

    def get_shape(self) -> list[int]:
        return [int(x) for x in self._meta["shape"]]

    def get_dtype(self) -> str:
        return str(self._meta["dtype"])

    def __getitem__(self, item):
        return self._load_real().get_slice(self._key)[item]


class _LazySafetensorsFile:
    """Safetensors adapter backed by HTTP Range header reads and LRU shard downloads."""

    def __init__(self, src: Path, shard: str, repo: str):
        self._src = src
        self._shard = shard
        self._repo = repo
        self._rev = os.environ.get("HI2_LAZY_HF_REV", "main")
        self._header = _fetch_safetensors_header(self._repo, self._rev, shard)
        self._real = None

    def _open_real(self):
        if self._real is None:
            from safetensors import safe_open

            local = ensure_shard_local(self._src, self._shard)
            self._real = safe_open(local, framework="pt", device="cpu")
        return self._real

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self._real = None

    def keys(self):
        return list(self._header.keys())

    def get_slice(self, key: str):
        return _LazySafetensorsSlice(self._header[key], self._open_real, key)

    def get_tensor(self, key: str):
        return self._open_real().get_tensor(key)


def open_source(d: Path, shard: str):
    """Open a shard of :func:`source_map`."""
    from safetensors import safe_open

    from .inkling_source import stock_view

    view = stock_view(d)
    if view is not None and shard == view.shard:
        return view
    local = Path(d) / shard
    if local.is_file():
        return safe_open(local, "pt")
    repo = _lazy_hf_repo(Path(d), shard)
    if repo is not None:
        cached = _lazy_cache_dir() / shard
        if cached.is_file():
            os.utime(cached, None)
            return safe_open(cached, "pt")
        return _LazySafetensorsFile(Path(d), shard, repo)
    return safe_open(local, "pt")


_LAYER_KEY = re.compile(r"^(?:.*\.)?layers\.(\d+)\.(.*)$")


def make_resolver(wmap: dict[str, str], model_type: str | None = None):
    """Map a module's weight name to the checkpoint's tensor name."""
    from .model_loader import candidate_checkpoint_keys

    index: dict[tuple[int, str], list[str]] = {}
    for key in wmap:
        m = _LAYER_KEY.match(key)
        if m:
            index.setdefault((int(m.group(1)), m.group(2)), []).append(key)

    def resolve(name: str) -> str | None:
        for cand in candidate_checkpoint_keys(name, model_type=model_type):
            if cand in wmap:
                return cand
        m = _LAYER_KEY.match(name)
        hits = index.get((int(m.group(1)), m.group(2)), []) if m else []
        return hits[0] if len(hits) == 1 else None

    return resolve


def is_eligible(name: str, shape, dtype, include, exclude) -> bool:
    return (
        len(shape) == 2
        and name.endswith(".weight")
        and dtype.is_floating_point
        and shape[1] % 128 == 0
        and (include is None or include.search(name) is not None)
        and exclude.search(name) is None
    )


def is_eligible_v5(
    name: str,
    shape,
    dtype,
    include,
    exclude,
    *,
    rot_in: int = 128,
    plain8_include=None,
    row_table_include=None,
) -> bool:
    """v5.0 linear eligibility (supports ``plain8_include`` override on e.g. ``lm_head``)."""
    from .format_v5 import ROW_GROUP_V5

    if (
        len(shape) != 2
        or not name.endswith(".weight")
        or not dtype.is_floating_point
        or shape[1] <= 0
        or shape[1] % rot_in != 0
        or shape[0] < ROW_GROUP_V5
        or shape[0] % ROW_GROUP_V5 != 0
    ):
        return False
    if row_table_include is not None and row_table_include.search(name) is not None:
        return False
    if _HARD_EXCLUDE_V5.search(name) is not None:
        return False
    if include is not None and include.search(name) is None:
        return False
    if plain8_include is not None and plain8_include.search(name) is not None:
        return True
    return exclude.search(name) is None


def table_hessian_path(workdir: Path, name: str) -> Path:
    return workdir / "hessian" / (name.replace("/", "_") + ".pt")


def table_stats_path(workdir: Path, name: str) -> Path:
    return workdir / "stats" / (name.replace("/", "_") + ".pt")


def _finite(label: str, tensor: torch.Tensor) -> None:
    if (
        tensor.dtype.is_floating_point or tensor.dtype.is_complex
    ) and not torch.isfinite(tensor).all():
        raise ValueError(f"{label}: nonfinite tensor values")


def _logical_weight_names(ck: HI2V4Checkpoint) -> set[str]:
    from safetensors import safe_open

    names = {f"{b}.weight" for b in ck.single}
    for s in ck.stacked:
        parts = ck.parts(s)
        with safe_open(ck.dir / ck.shard(s), "pt") as f:
            n = f.get_slice(f"{s}.{TENSOR_PREFIX_V4}part_off").get_shape()[0]
        pre = s.rpartition(".")[0]
        for e in range((n - 1) // len(parts)):
            for p in parts:
                names.add(f"{pre}.{e}.{p}.weight")
    return names


def _validate_report_tensors(
    dst: Path,
    report_path: Path,
    rep: dict,
    ck: HI2V4Checkpoint,
    logical: set[str],
    sample: Sequence[str] | None = None,
) -> None:
    tensors_rep = rep.get("tensors")
    if not isinstance(tensors_rep, dict) or set(tensors_rep) != logical:
        raise ValueError(f"{report_path}: tensor coverage mismatch")
    for name in logical if sample is None else sample:
        entry = tensors_rep[name]
        if not isinstance(entry, dict):
            raise ValueError(f"{report_path}: {name} invalid report entry")
        t = ck.get(name.removesuffix(".weight"))
        if entry.get("shape") != list(t.shape):
            raise ValueError(
                f"{report_path}: {name} report shape {entry.get('shape')} != {list(t.shape)}"
            )
        bpw = entry.get("bpw")
        want_bpw = tensor_bpw_v4(t)
        if (
            isinstance(bpw, bool)
            or not isinstance(bpw, (int, float))
            or not math.isfinite(bpw)
            or abs(float(bpw) - want_bpw) > 1e-3
        ):
            raise ValueError(
                f"{report_path}: {name} report bpw {bpw!r} != {want_bpw:.4f}"
            )


def validate_checkpoint(
    dst: Path,
    *,
    expected_tensors: Sequence[str] | None = None,
    require_report: bool = True,
    log=print,
) -> dict:
    """Full CPU structural validation of an HI2 v4.x or v5.0 checkpoint."""
    from .export_v4 import validate_v4_checkpoint

    dst = Path(dst)
    cfg = _read_json(_local_path(dst, "config.json"))
    qc = cfg.get("quantization_config", {}) if isinstance(cfg, dict) else {}
    fmt_ver = str(qc.get("format_version") or "") if isinstance(qc, dict) else ""
    if fmt_ver in ("6.0", "6.1"):
        from .export_v6 import validate_v6_checkpoint

        result = validate_v6_checkpoint(
            dst,
            expected_tensors=expected_tensors,
            require_report=require_report,
            log=log,
        )
        result["portable_manifest_checked"] = _validate_portable_manifest(dst)
        return result
    if fmt_ver == "5.0":
        from .export_v5 import validate_v5_checkpoint

        result = validate_v5_checkpoint(
            dst,
            expected_tensors=expected_tensors,
            require_report=require_report,
            log=log,
        )
        result["portable_manifest_checked"] = _validate_portable_manifest(dst)
        return result

    report_path = _local_path(dst, "hi2v4_report.json")
    has_report = report_path.exists()
    if require_report and not has_report:
        raise ValueError(f"{dst}: missing hi2v4_report.json")

    result = validate_v4_checkpoint(dst, log=log)
    ck = HI2V4Checkpoint(dst)
    logical = _logical_weight_names(ck)
    if has_report:
        rep = _read_json(report_path)
        if "tensors" in rep:
            _validate_report_tensors(dst, report_path, rep, ck, logical)
        elif not rep.get("quantized_layers"):
            raise ValueError(f"{report_path}: empty or invalid hi2v4 report")

    if expected_tensors is not None:
        expected = set(expected_tensors)
        if not expected or expected != logical:
            raise ValueError(
                f"{dst}: expected tensor coverage mismatch; missing={sorted(expected - logical)}, unexpected={sorted(logical - expected)}"
            )
    result["report_checked"] = has_report
    result["portable_manifest_checked"] = _validate_portable_manifest(dst)
    return result


def verify_checkpoint(src: Path, dst: Path, max_tensors: int = 8, log=print) -> dict:
    """Sampled numerical verification against ``src`` using HI2 v4.x or v5.0 dequantization."""
    if max_tensors <= 0:
        raise ValueError(
            "max_tensors must be positive; zero-coverage verification is not valid"
        )
    src, dst = Path(src), Path(dst)
    qc = _read_json(_local_path(dst, "config.json")).get("quantization_config", {})
    if not isinstance(qc, dict) or qc.get("quant_method") not in QUANT_METHOD_V4_NAMES:
        raise ValueError(f"{dst}/config.json: unsupported HI2 quantization_config")
    ver = str(qc.get("format_version") or qc.get("version") or "")
    if ver in ("6.0", "6.1"):
        from .export_v6 import verify_v6_sampled

        return verify_v6_sampled(src, dst, max_tensors=max_tensors, log=log)
    if ver == "5.0":
        from .export_v5 import verify_v5_sampled

        return verify_v5_sampled(src, dst, max_tensors=max_tensors, log=log)
    if ver not in SUPPORTED_V4_VERSIONS:
        raise ValueError(f"{dst}/config.json: unsupported HI2 v4 version {ver!r}")

    ck = HI2V4Checkpoint(dst)
    logical = sorted(_logical_weight_names(ck))
    if not logical:
        raise ValueError(f"{dst}: zero HI2 v4 tensors found")
    report_path = _local_path(dst, "hi2v4_report.json")
    sampled = logical[:max_tensors]
    if report_path.exists():
        rep = _read_json(report_path)
        if "tensors" in rep:
            _validate_report_tensors(
                dst, report_path, rep, ck, set(logical), sample=sampled
            )
    from .moe import read_fused_expert_slice

    wsrc = source_map(src)
    unresolved = []
    fused_cache: dict[str, torch.Tensor] = {}
    missing = set(logical) - set(wsrc)
    for name in sorted(missing):
        # Verify missing logical keys exist as slices of fused 3-D expert tensors.
        t_slice = read_fused_expert_slice(src, wsrc, name) if name in sampled else None
        if name in sampled:
            if t_slice is None:
                unresolved.append(name)
            else:
                fused_cache[name] = t_slice
        else:
            from .model_loader import candidate_checkpoint_keys
            from .moe import expert_parts

            p = expert_parts(name)
            if p is None:
                unresolved.append(name)
                continue
            pre, _e, proj = p
            kind = (
                "gate_up_proj"
                if proj in ("gate_proj", "up_proj", "w1", "w3")
                else "down_proj"
                if proj in ("down_proj", "w2")
                else None
            )
            if kind is None or not any(
                c in wsrc
                for base in (f"{pre}.{kind}", f"{pre}.{kind}.weight")
                for c in candidate_checkpoint_keys(base)
            ):
                unresolved.append(name)
    if unresolved:
        raise ValueError(f"{src}: missing expected source tensors {unresolved}")

    worst, checked = 0.0, 0
    for name in sampled:
        t = ck.get(name.removesuffix(".weight"))
        if name in wsrc:
            with open_source(src, wsrc[name]) as f:
                w = f.get_tensor(name).double()
        else:
            w = fused_cache[name].double()
        if tuple(w.shape) != t.shape:
            raise ValueError(
                f"{name}: source shape {tuple(w.shape)} != checkpoint {t.shape}"
            )
        _finite(f"{src}:{name}", w)
        decoded = dequantize_v4(t).double()
        _finite(f"{dst}:{name}: dequantized", decoded)
        loss = ((decoded - w) ** 2).sum().item()
        energy = (w**2).sum().item()
        if energy == 0 and loss != 0:
            raise ValueError(f"{name}: nonzero reconstruction of a zero-energy source")
        rel = loss / energy if energy else 0.0
        if not math.isfinite(rel):
            raise ValueError(f"{name}: nonfinite numerical diagnostic")
        worst = max(worst, rel)
        checked += 1
        log(f"verify {name}: weight energy loss {rel:.4f} bpw {tensor_bpw_v4(t):.3f}")

    expected = len(logical)
    log(
        f"verify sampled_numerical: {checked}/{expected} tensors; native runtime not run"
    )
    return {
        "mode": "sampled_numerical",
        "status": "ok",
        "checked": checked,
        "expected": expected,
        "coverage": checked / expected,
        "worst_unweighted_energy_loss": worst,
        "structural": {"mode": "full_structural", "status": "not_run"},
        "native_runtime": "not_run",
    }


def load_dequantized(dst: Path) -> dict[str, torch.Tensor]:
    """Dense fp32 state dict of an HI2 v4.x/v5.0/v6.0 checkpoint."""
    from safetensors import safe_open

    cfg = _read_json(_local_path(dst, "config.json"))
    qc = cfg.get("quantization_config", {}) if isinstance(cfg, dict) else {}
    ver = str(qc.get("format_version") or "") if isinstance(qc, dict) else ""
    if ver in ("6.0", "6.1"):
        from .export_v6 import load_dequantized_v6

        return load_dequantized_v6(dst)
    if ver == "5.0":
        from .export_v5 import load_dequantized_v5

        return load_dequantized_v5(dst)

    ck = HI2V4Checkpoint(dst)
    mark = f".{TENSOR_PREFIX_V4}"
    out: dict[str, torch.Tensor] = {}
    for shard in sorted(set(ck.wmap.values())):
        with safe_open(Path(dst) / shard, "pt") as f:
            keys = set(f.keys())
            for name in keys:
                if mark not in name:
                    out[name] = f.get_tensor(name)
            for b in ck.single:
                if ck.shard(b) != shard:
                    continue
                prefix = f"{b}{mark}"
                raw = {k: f.get_tensor(k) for k in keys if k.startswith(prefix)}
                t = from_tensors_v4(
                    raw,
                    b,
                    codebook=ck.codebook,
                    col_seed=ck.col_seed,
                    col_off=ck.col_off,
                )
                out[f"{b}.weight"] = dequantize_v4(t).float()
            for s in ck.stacked:
                if ck.shard(s) != shard:
                    continue
                prefix = f"{s}{mark}"
                raw_stack = {
                    k[len(prefix) :]: f.get_tensor(k)
                    for k in keys
                    if k.startswith(prefix)
                }
                parts = ck.parts(s)
                pre = s.rpartition(".")[0]
                for e, ts in enumerate(
                    split_stack_v4(
                        raw_stack,
                        len(parts),
                        codebook=ck.codebook,
                        col_seed=ck.col_seed,
                        col_off=ck.col_off,
                    )
                ):
                    for pname, t in zip(parts, ts):
                        out[f"{pre}.{e}.{pname}.weight"] = dequantize_v4(t).float()
    return out


def export_dense(src: Path, dst: Path, out: Path) -> None:
    """Write the dequantised model as a plain fp16 Hugging Face checkpoint in ``out``."""
    from safetensors.torch import save_file

    check_output_paths(inputs=[src, dst], outputs=[out])
    if out.exists() or out.is_symlink():
        raise ValueError(
            f"{out}: dense export requires a new, exclusively owned destination"
        )
    out.mkdir(parents=True)
    state = {
        k: v.to(torch.float16).contiguous() for k, v in load_dequantized(dst).items()
    }
    save_file(state, str(out / "model.safetensors"), metadata={"format": "pt"})
    cfg = json.loads((src / "config.json").read_text())
    cfg.pop("quantization_config", None)
    (out / "config.json").write_text(json.dumps(cfg, indent=2))
    skip = {"config.json", "model.safetensors", "model.safetensors.index.json"}
    for entry in src.iterdir():
        if (
            entry.name in skip
            or entry.name.startswith(".")
            or entry.suffix == ".safetensors"
        ):
            continue
        link = out / entry.name
        if not link.exists():
            os.symlink(entry.resolve(), link)


_PORTABLE_MANIFEST = "hi2_portable_manifest.json"
_EVIDENCE_FILES = {"hi2_run.json", "hi2_quality.json"}
_ASSET_NAMES = {
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "tokenizer.model",
    "spiece.model",
    "sentencepiece.bpe.model",
    "vocab.json",
    "vocab.txt",
    "merges.txt",
    "generation_config.json",
    "preprocessor_config.json",
    "processor_config.json",
    "image_processor_config.json",
    "feature_extractor_config.json",
    "chat_template.jinja",
    "chat_template.json",
}


def _portable_files(src: Path, assets_from: Path | None, shards: set[str]):
    """Resolve only recognized assets and their explicit local dependencies."""
    roots = [src.resolve()]
    if assets_from is not None:
        roots.append(assets_from.resolve())
    files: dict[str, Path] = {}
    rewritten: dict[str, dict] = {}
    reserved = {
        "config.json",
        "hi2v4_report.json",
        "model.safetensors.index.json",
        *shards,
        *_EVIDENCE_FILES,
    }

    def add(name: str, source: Path, *, asset=False):
        rel = Path(name)
        if rel.is_absolute() or ".." in rel.parts or rel == Path("."):
            raise ValueError(f"{source}: escaping portable asset path {name!r}")
        name = rel.as_posix()
        if name == _PORTABLE_MANIFEST or (
            asset
            and (
                name in reserved
                or rel.suffix in {".safetensors", ".bin", ".pt", ".pth", ".gguf"}
            )
        ):
            raise ValueError(
                f"{source}: ancillary asset collides with checkpoint weights/config"
            )
        try:
            resolved = source.resolve(strict=True)
        except (OSError, RuntimeError) as exc:
            raise ValueError(
                f"{source}: missing or invalid portable dependency"
            ) from exc
        if not resolved.is_file() or not any(
            resolved.is_relative_to(root) for root in roots
        ):
            raise ValueError(
                f"{source}: portable dependency escapes trusted asset roots"
            )
        if name in files and files[name] != resolved:
            raise ValueError(f"{name}: portable asset destination collision")
        for other in files:
            if other != name and (
                rel.is_relative_to(Path(other)) or Path(other).is_relative_to(rel)
            ):
                raise ValueError(
                    f"{name}: portable file/directory collision with {other}"
                )
        files[name] = resolved

    def find(name: str):
        for root in (src, assets_from):
            if root is not None:
                candidate = root / name
                if candidate.exists() or candidate.is_symlink():
                    return candidate
        return src / name

    for name in sorted(reserved):
        if name == "model.safetensors.index.json" and not (src / name).exists():
            continue
        if name in _EVIDENCE_FILES:
            source = _local_path(src, name)
            if not source.exists() and not source.is_symlink():
                continue
            add(name, source)
        else:
            add(name, src / name)
    for name in sorted(_ASSET_NAMES):
        source = find(name)
        if source.exists() or source.is_symlink():
            add(name, source, asset=True)
    templates = find("chat_templates")
    if templates.exists() or templates.is_symlink():
        if not templates.resolve().is_dir() or not any(
            templates.resolve().is_relative_to(root) for root in roots
        ):
            raise ValueError(
                f"{templates}: escaping or invalid chat template directory"
            )
        for entry in sorted(templates.rglob("*")):
            if entry.is_file() or entry.is_symlink():
                add(
                    "chat_templates/" + entry.relative_to(templates).as_posix(),
                    entry,
                    asset=True,
                )

    def dependency(current: str, value: str):
        reference = Path(value)
        if reference.is_absolute():
            resolved = reference.resolve()
            trusted = next(
                (root for root in roots if resolved.is_relative_to(root)), None
            )
            if trusted is None:
                raise ValueError(f"{current}: escaping asset reference {value!r}")
            target = resolved.relative_to(trusted).as_posix()
            source = reference
        else:
            if ".." in reference.parts or "://" in value:
                raise ValueError(
                    f"{current}: escaping or remote asset reference {value!r}"
                )
            target = (Path(current).parent / reference).as_posix()
            source = find(target)
        add(target, source, asset=True)
        return os.path.relpath(target, Path(current).parent).replace(os.sep, "/")

    def rewrite(current: str, obj):
        if isinstance(obj, list):
            return [rewrite(current, value) for value in obj]
        if not isinstance(obj, dict):
            return obj
        result = {}
        for key, value in obj.items():
            if key.endswith("_file") and isinstance(value, str) and value:
                result[key] = dependency(current, value)
            elif key.endswith("_files") and isinstance(value, (list, dict)):
                if isinstance(value, list):
                    result[key] = [
                        dependency(current, v) if isinstance(v, str) and v else v
                        for v in value
                    ]
                else:
                    result[key] = {
                        k: dependency(current, v) if isinstance(v, str) and v else v
                        for k, v in value.items()
                    }
            else:
                result[key] = rewrite(current, value)
            if key == "auto_map" and isinstance(value, dict):
                for classes in value.values():
                    for cls in classes if isinstance(classes, list) else [classes]:
                        if cls is None:
                            continue
                        if not isinstance(cls, str) or "--" in cls or "." not in cls:
                            raise ValueError(
                                f"{current}: unsupported remote/custom code reference {cls!r}"
                            )
                        module = cls.rsplit(".", 1)[0]
                        if not all(part.isidentifier() for part in module.split(".")):
                            raise ValueError(
                                f"{current}: invalid custom module {module!r}"
                            )
                        name = module.replace(".", "/") + ".py"
                        add(name, find(name), asset=True)
        return result

    processed = set()
    while set(files) - processed:
        name = sorted(set(files) - processed)[0]
        source = files[name]
        processed.add(name)
        if (
            name.endswith(".json")
            and name not in shards
            and name not in _EVIDENCE_FILES
            and name != "model.safetensors.index.json"
        ):
            original = _read_json(source)
            changed = rewrite(name, original)
            if changed != original:
                rewritten[name] = changed
        elif name.endswith(".py"):
            for parent in Path(name).parents:
                if parent == Path("."):
                    continue
                init = (parent / "__init__.py").as_posix()
                if find(init).exists():
                    add(init, find(init), asset=True)
            tree = ast.parse(source.read_text(), filename=str(source))
            for node in ast.walk(tree):
                modules = []
                if isinstance(node, ast.Import):
                    modules = [
                        (alias.name.replace(".", "/"), False) for alias in node.names
                    ]
                elif isinstance(node, ast.ImportFrom):
                    if node.level:
                        prefix = Path(name).parent
                        for _ in range(node.level - 1):
                            if prefix == Path("."):
                                raise ValueError(
                                    f"{source}: relative import escapes portable root"
                                )
                            prefix = prefix.parent
                        module = (
                            prefix / (node.module or "").replace(".", "/")
                        ).as_posix()
                        if node.module:
                            modules.append((module, True))
                        modules.extend(
                            ((Path(module) / alias.name).as_posix(), not node.module)
                            for alias in node.names
                            if alias.name != "*"
                        )
                    elif node.module:
                        modules = [(node.module.replace(".", "/"), False)]
                for stem, required in modules:
                    candidates = [stem + ".py", stem + "/__init__.py"]
                    found = next((n for n in candidates if find(n).exists()), None)
                    if found is not None:
                        add(found, find(found), asset=True)
                    elif required:
                        raise ValueError(
                            f"{source}: missing local Python dependency {stem}"
                        )
    tokenizers = {
        "tokenizer.json",
        "tokenizer.model",
        "spiece.model",
        "sentencepiece.bpe.model",
        "vocab.txt",
    }
    if not tokenizers.intersection(files) and not {"vocab.json", "merges.txt"}.issubset(
        files
    ):
        raise ValueError(
            f"{src}: missing tokenizer vocabulary/model for portable export"
        )
    return files, rewritten


def _validate_portable_manifest(dst: Path) -> bool:
    path = dst / _PORTABLE_MANIFEST
    if not path.exists() and not path.is_symlink():
        return False
    manifest = _read_json(_local_path(dst, _PORTABLE_MANIFEST))
    files = manifest.get("files")
    if (
        manifest.get("schema_version") != 1
        or manifest.get("format") != "hi2-portable"
        or not isinstance(files, dict)
        or not files
    ):
        raise ValueError(f"{path}: unsupported portable manifest")
    actual = set()
    for entry in dst.rglob("*"):
        if entry.is_symlink():
            raise ValueError(f"{entry}: portable bundle contains a symlink")
        if entry.is_file() and entry != path:
            actual.add(entry.relative_to(dst).as_posix())
    if actual != set(files):
        raise ValueError(f"{path}: portable file coverage mismatch")
    for name, info in files.items():
        entry = _local_path(dst, name)
        if (
            not isinstance(info, dict)
            or info.get("size_bytes") != entry.stat().st_size
            or info.get("sha256") != file_digest(entry)
        ):
            raise ValueError(f"{entry}: portable checksum/size mismatch")
    return True


def _artifact_output_lock(dst: Path):
    """Use RunSession's output ownership lock, outside the bundle's file coverage."""
    from .runtime import exclusive_lock, object_digest

    lock_name = object_digest(str(dst.resolve()))[:24]
    return exclusive_lock(dst.parent / f".hi2-output-{lock_name}.lock")


def _publish_quality_report(dst: Path, report: dict) -> None:
    """Publish under the caller's output lock, rolling back ordinary failures."""
    from .runtime import atomic_file, atomic_json

    portable = _validate_portable_manifest(dst)
    report_path = _local_path(dst, "hi2_quality.json")
    manifest_path = dst / _PORTABLE_MANIFEST
    original_report = report_path.read_bytes() if report_path.exists() else None
    original_manifest = manifest_path.read_bytes() if portable else None
    manifest = _read_json(manifest_path) if portable else None
    try:
        atomic_json(report_path, report)
        if manifest is not None:
            manifest["files"][report_path.name] = {
                "size_bytes": report_path.stat().st_size,
                "sha256": file_digest(report_path),
            }
            atomic_json(manifest_path, manifest)
    except BaseException:
        if original_report is None:
            report_path.unlink(missing_ok=True)
        else:
            with atomic_file(report_path) as stream:
                stream.write(original_report)
        if original_manifest is not None:
            with atomic_file(manifest_path) as stream:
                stream.write(original_manifest)
        raise


def export_portable(src: Path, out: Path, *, assets_from: Path | None = None) -> dict:
    """Copy a validated HI2 v4.x checkpoint into a self-contained portable bundle."""
    from .runtime import atomic_json

    src, out = Path(src), Path(out)
    assets_from = Path(assets_from) if assets_from is not None else None
    check_output_paths(
        inputs=[src] + ([assets_from] if assets_from is not None else []), outputs=[out]
    )
    with _artifact_output_lock(src), _artifact_output_lock(out):
        if out.exists() or out.is_symlink():
            raise ValueError(
                f"{out}: portable export requires a new, exclusively owned destination"
            )
        validate_checkpoint(src, log=lambda *_: None)
        files, rewritten = _portable_files(
            src, assets_from, set(weight_map(src).values())
        )
        out.mkdir(parents=True)
        try:
            checksums = {}
            for name, source in sorted(files.items()):
                dest = out / name
                dest.parent.mkdir(parents=True, exist_ok=True)
                if name in rewritten:
                    atomic_json(dest, rewritten[name])
                    digest = file_digest(dest)
                else:
                    digest = file_digest(source)
                    shutil.copyfile(source, dest)
                    if file_digest(dest) != digest:
                        raise ValueError(
                            f"{source}: changed while copying portable asset"
                        )
                checksums[name] = {"size_bytes": dest.stat().st_size, "sha256": digest}
            manifest = {
                "schema_version": 1,
                "format": "hi2-portable",
                "asset_policy": "portable",
                "quantized_weights": "byte_identical",
                "files": checksums,
            }
            atomic_json(out / _PORTABLE_MANIFEST, manifest)
            validation = validate_checkpoint(out, log=lambda *_: None)
        except BaseException:
            shutil.rmtree(out)
            raise
        return {
            "exported": str(out),
            "manifest": str(out / _PORTABLE_MANIFEST),
            "validation": validation,
            **manifest,
        }
