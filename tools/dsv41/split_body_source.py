#!/usr/bin/env python3
"""Split a body-only DeepSeek-V4.1 source view into parallel shard groups.

The filter is shard-atomic.  `quantize-model`'s SourceReader requires every
shard referenced by an index to contain exactly the tensor set listed in the
index (extra header tensors are rejected as IndexShardMismatch), so a tensor
subset of a shard cannot be indexed while the original shard is still the
symlink target.  This splitter therefore balances whole source shards (or
shards coupled by a packed-weight scale companion) by payload byte size across
the requested number of groups.

Every group directory contains:
  - symlinks to all original source shards (the 46 body shards in production),
  - a filtered model.safetensors.index.json holding the tensors of that
    group's shards with metadata.total_size updated for the group,
  - symlinks to config.json and tokenizer/auxiliary files from the source view.

The source is never modified.  Missing/duplicate tensors, shard/index
mismatches, Engram/ngram tensors, Engram shards 47/48, missing shards, and
missing config/tokenizer files are rejected.

Examples:
  split_body_source.py --source /path/to/body-source --dest /path/to/split --groups 4
  split_body_source.py --source /path/to/body-source --dest /path/to/split --verify
"""

import argparse
import json
import os
import re
import shutil
import struct
import sys
import tempfile
from pathlib import Path

INDEX_NAME = "model.safetensors.index.json"
MANIFEST_NAME = "manifest.json"
MANIFEST_SCHEMA = "dsv41-parallel-split-v1"

AUX_ORDER = (
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "chat_template.jinja",
    "chat_template.json",
    "tokenizer.model",
    "generation_config.json",
)
_TOKENIZER_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "tokenizer.model",
)

_EXPLICIT_DROPPED_SHARDS = {
    "model-00047-of-00048.safetensors",
    "model-00048-of-00048.safetensors",
}
_SHARD_NAME_RE = re.compile(r"^model-(\d{5})-of-(\d{5})\.safetensors$")

# Production worker flags: --exclude-tensors '^mtp\.'
EXCLUDE_PATTERN = "^mtp\\."
EXCLUDED_PREFIX = "mtp."

# Byte widths for the dtypes found in Hugging Face safetensors headers.
_DTYPE_BYTES = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "F8_E4M3": 1,
    "F8_E4M3FN": 1,
    "F8_E4M3FNUZ": 1,
    "F8_E5M2": 1,
    "F8_E5M2FNUZ": 1,
    "F8_E8M0": 1,
    "F8_E8M0FNU": 1,
    "UE8M0": 1,
    "I16": 2,
    "U16": 2,
    "F16": 2,
    "BF16": 2,
    "I32": 4,
    "U32": 4,
    "F32": 4,
    "I64": 8,
    "U64": 8,
    "F64": 8,
}

# Mirrors cliMXSkipName / isEightBitRole in zig/tools/quantizer/main.zig and
# the verifier in tools/dsv41/run_2p75_m5u.sh.
SKIP_SUBSTRINGS = (
    "embed_tokens", "lm_head", "norm", "engram", "vision.", "vit.",
    "aligner.", "mtp.", "router", ".ffn.gate.", "shared_expert_gate",
    "visual.", "vision_tower.", "dfly_layers.", "conv1d",
    "hyper_connection", "hc_head", ".ple.",
)
SKIP_PREFIXES = ("embed.", "head.", "hc_", "image_")
EIGHT_SUBSTRINGS = (
    ".attn.", ".attention.", "self_attn", "q_lora", "kv_lora",
    "q_proj", "k_proj", "v_proj", "o_proj", "kv_b_proj",
    "q_a_proj", "q_b_proj", "compressor", "indexer", "mla",
    "shared_expert", ".shared",
)
SCALE_SUFFIXES = (
    ".scale", ".weight_scale", ".weight_scale_inv", ".scale_inv", ".scales",
)

_MAX_HEADER_BYTES = 256 * 1024 * 1024


class SplitError(Exception):
    pass


def fail(message):
    raise SplitError(message)


def is_engram_name(name):
    lower = name.lower()
    return "engram" in lower or "ngram" in lower


def is_engram_shard(shard):
    if shard in _EXPLICIT_DROPPED_SHARDS:
        return True
    if "engram" in shard.lower() or "ngram" in shard.lower():
        return True
    match = _SHARD_NAME_RE.match(shard)
    if match is None:
        return False
    total = int(match.group(2))
    index = int(match.group(1))
    return total == 48 and index in (47, 48)


def validate_shard_name(shard):
    if not isinstance(shard, str) or not shard:
        fail("invalid shard name in index: %r" % (shard,))
    if "/" in shard or "\\" in shard or os.path.basename(shard) != shard:
        fail("shard name must be a plain file name: %r" % (shard,))
    if not shard.endswith(".safetensors"):
        fail("shard name must end with .safetensors: %r" % (shard,))
    if shard in (".", ".."):
        fail("invalid shard name in index: %r" % (shard,))


def _no_duplicate_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            fail("duplicate JSON key: %s" % (key,))
        result[key] = value
    return result


def load_json_file_strict(path, label):
    try:
        with open(path, "r", encoding="utf-8") as handle:
            return json.load(handle, object_pairs_hook=_no_duplicate_pairs)
    except SplitError:
        raise
    except (OSError, ValueError) as exc:
        fail("invalid JSON in %s: %s" % (label, exc))


def load_json_bytes_strict(raw, label):
    try:
        return json.loads(raw.decode("utf-8"), object_pairs_hook=_no_duplicate_pairs)
    except SplitError:
        raise
    except (UnicodeDecodeError, ValueError) as exc:
        fail("invalid JSON in %s: %s" % (label, exc))


def read_safetensors_header(path):
    """Return tensor metadata from a safetensors header without reading payload."""
    if not os.path.isfile(path):
        fail("missing safetensors file: %s" % (path,))
    try:
        file_size = os.path.getsize(path)
        with open(path, "rb") as handle:
            raw_len = handle.read(8)
            if len(raw_len) != 8:
                fail("truncated safetensors length prefix: %s" % (path,))
            header_len = struct.unpack("<Q", raw_len)[0]
            if header_len == 0 or header_len > _MAX_HEADER_BYTES or header_len > file_size - 8:
                fail("invalid safetensors header length in %s" % (path,))
            raw_header = handle.read(header_len)
            if len(raw_header) != header_len:
                fail("truncated safetensors header: %s" % (path,))
    except OSError as exc:
        fail("cannot read safetensors header %s: %s" % (path, exc))

    header = load_json_bytes_strict(raw_header, "safetensors header %s" % (path,))
    if not isinstance(header, dict):
        fail("safetensors header is not an object: %s" % (path,))

    payload_start = 8 + header_len
    payload_limit = file_size - payload_start
    tensors = {}
    for name, meta in header.items():
        if name == "__metadata__":
            continue
        if not isinstance(name, str) or not name:
            fail("invalid tensor name in %s" % (path,))
        if not isinstance(meta, dict):
            fail("invalid tensor metadata for %s in %s" % (name, path))
        dtype = meta.get("dtype")
        shape = meta.get("shape")
        offsets = meta.get("data_offsets")
        if not isinstance(dtype, str) or not isinstance(shape, list):
            fail("invalid dtype/shape for %s in %s" % (name, path))
        if not isinstance(offsets, list) or len(offsets) != 2:
            fail("invalid data_offsets for %s in %s" % (name, path))
        start, end = offsets
        if (not isinstance(start, int) or not isinstance(end, int)
                or isinstance(start, bool) or isinstance(end, bool)
                or start < 0 or end < start or end > payload_limit):
            fail("invalid data_offsets for %s in %s" % (name, path))
        count = 1
        for dim in shape:
            if (not isinstance(dim, int) or isinstance(dim, bool) or dim < 0):
                fail("invalid shape for %s in %s" % (name, path))
            count *= dim
        dtype_bytes = _DTYPE_BYTES.get(dtype)
        if dtype_bytes is None:
            fail("unsupported dtype %s for %s in %s" % (dtype, name, path))
        if count * dtype_bytes != end - start:
            fail("tensor byte size mismatch for %s in %s" % (name, path))
        tensors[name] = {
            "dtype": dtype,
            "shape": list(shape),
            "start": start,
            "end": end,
            "bytes": end - start,
            "payload_start": payload_start,
            "path": path,
        }
    return tensors


def load_index(directory, label):
    index_path = os.path.join(directory, INDEX_NAME)
    if not os.path.isfile(index_path):
        fail("missing %s in %s: %s" % (INDEX_NAME, label, index_path))
    index = load_json_file_strict(index_path, "%s index %s" % (label, index_path))
    if not isinstance(index, dict):
        fail("%s index is not a JSON object: %s" % (label, index_path))
    weight_map = index.get("weight_map")
    if not isinstance(weight_map, dict) or not weight_map:
        fail("%s index has no non-empty weight_map: %s" % (label, index_path))
    for name, shard in weight_map.items():
        if not isinstance(name, str) or not name:
            fail("invalid tensor name in %s: %r" % (index_path, name))
        validate_shard_name(shard)
        if is_engram_name(name):
            fail("%s index contains Engram/ngram tensor: %s" % (label, name))
        if is_engram_shard(shard):
            fail("%s index references Engram shard: %s" % (label, shard))
    return index, weight_map


def skip_name(name):
    if any(needle in name for needle in SKIP_SUBSTRINGS):
        return True
    return any(name.startswith(prefix) for prefix in SKIP_PREFIXES)


def is_eight_bit(name):
    return any(needle in name for needle in EIGHT_SUBSTRINGS)


def canonical_dtype(dtype):
    if dtype.startswith("F8_E4M3"):
        return "F8_E4M3"
    if dtype.startswith("F8_E8M0") or dtype == "UE8M0":
        return "F8_E8M0"
    if dtype in ("F8_E5M2", "F8_E5M2FNUZ"):
        return "F8_E5M2"
    return dtype


def scale_companions(name, meta):
    if not name.endswith(".weight"):
        return []
    base = name[:-len(".weight")]
    return [base + suffix for suffix in SCALE_SUFFIXES if (base + suffix) in meta]


def quant_layout(rows, cols, role):
    n_words = 64 if role == "eight" else 22
    code_words = (rows // 16) * (cols // 16) * n_words
    return code_words, code_words * 4, rows // 16, rows * 4


def _make_quant_entry(name, rows, cols, role):
    code_words, codes_bytes, tile_bytes, row_scale_bytes = quant_layout(rows, cols, role)
    return {
        "name": name,
        "rows": rows,
        "cols": cols,
        "role": role,
        "codec_id": 23 if role == "eight" else 5,
        "code_words": code_words,
        "codes_bytes": codes_bytes,
        "tile_bytes": tile_bytes,
        "row_scale_bytes": row_scale_bytes,
        "output_bytes": codes_bytes + tile_bytes + row_scale_bytes,
        "weights": rows * cols,
    }


def classify_source(meta):
    """Classify source tensors exactly like quantize-model + run_2p75 verifier."""
    excluded_mtp = set()
    quantized = {}
    consumed = set()
    for name in sorted(meta):
        if name.startswith(EXCLUDED_PREFIX):
            excluded_mtp.add(name)
            continue
        if not name.endswith(".weight"):
            continue
        info = meta[name]
        dtype = info["dtype"]
        shape = info["shape"]
        if dtype in ("F8_E4M3", "F8_E4M3FN", "F8_E4M3FNUZ", "I8", "U8"):
            if skip_name(name):
                continue
            if len(shape) != 2:
                fail("packed weight is not 2D: %s" % (name,))
            companions = scale_companions(name, meta)
            if not companions:
                fail("missing scale companion for packed weight: %s" % (name,))
            if len(companions) > 1:
                fail("multiple scale companions for packed weight %s: %s"
                     % (name, ", ".join(companions)))
            companion = companions[0]
            if companion in excluded_mtp:
                fail("scale companion is excluded by %s: %s" % (EXCLUDE_PATTERN, companion))
            if dtype.startswith("F8_E4M3"):
                rows, cols = shape[0], shape[1]
            else:
                rows, cols = shape[0], shape[1] * 2
            if rows % 16 != 0 or cols % 128 != 0:
                fail("packed weight %s has non-quantizable decoded shape [%d,%d]"
                     % (name, rows, cols))
            role = "expert" if ".ffn.experts." in name else ("eight" if is_eight_bit(name) else "other")
            entry = _make_quant_entry(name, rows, cols, role)
            entry["scale_companion"] = companion
            quantized[name] = entry
            consumed.add(name)
            consumed.add(companion)
        elif dtype in ("BF16", "F16", "F32"):
            if skip_name(name) or len(shape) != 2:
                continue
            rows, cols = shape[0], shape[1]
            if rows % 16 != 0 or cols % 128 != 0:
                continue
            role = "expert" if ".ffn.experts." in name else ("eight" if is_eight_bit(name) else "other")
            entry = _make_quant_entry(name, rows, cols, role)
            entry["scale_companion"] = None
            quantized[name] = entry
            consumed.add(name)
        elif dtype in ("F8_E8M0", "F8_E8M0FNU", "UE8M0"):
            fail("unsupported F8_E8M0 weight tensor: %s" % (name,))

    raw = {}
    for name in sorted(meta):
        if name in excluded_mtp or name in consumed:
            continue
        raw[name] = meta[name]

    if not quantized:
        fail("no quantizable weights found in body source")

    total_weights = sum(entry["weights"] for entry in quantized.values())
    total_code_words = sum(entry["code_words"] for entry in quantized.values())
    high_weight = sum(entry["weights"] for entry in quantized.values() if entry["role"] == "eight")
    estimated_payload = sum(entry["output_bytes"] for entry in quantized.values()) + sum(
        info["bytes"] for info in raw.values()
    )
    return {
        "excluded_mtp": excluded_mtp,
        "quantized": quantized,
        "raw": raw,
        "consumed": consumed,
        "quantized_tensors": len(quantized),
        "raw_tensors": len(raw),
        "output_tensor_count": len(quantized) * 3 + len(raw),
        "total_quant_weights": total_weights,
        "total_code_words": total_code_words,
        "high_weight": high_weight,
        "estimated_output_bytes": estimated_payload,
        "estimated_actual_bpw": total_code_words * 32.0 / float(total_weights),
        "estimated_encoded_high_fraction": high_weight / float(total_weights),
        "skipped_tensors": len(excluded_mtp),
        "skipped_payload_bytes": sum(meta[name]["bytes"] for name in excluded_mtp),
    }


def inspect_source(source_arg):
    source_abs = os.path.abspath(os.path.expanduser(str(source_arg)))
    if not os.path.isdir(source_abs):
        fail("body source is not a directory: %s" % (source_abs,))
    index, weight_map = load_index(source_abs, "body source")

    by_shard = {}
    for name, shard in weight_map.items():
        by_shard.setdefault(shard, set()).add(name)

    meta = {}
    seen_names = {}
    shard_file_sizes = {}
    for shard in sorted(by_shard):
        shard_path = os.path.join(source_abs, shard)
        if not os.path.exists(shard_path):
            fail("missing body source shard: %s" % (shard_path,))
        if not os.path.isfile(shard_path):
            fail("body source shard is not a regular file: %s" % (shard_path,))
        header = read_safetensors_header(shard_path)
        for name in header:
            if is_engram_name(name):
                fail("Engram/ngram tensor present in body source shard %s: %s" % (shard, name))
        indexed = by_shard[shard]
        header_names = set(header)
        missing = sorted(indexed - header_names)
        if missing:
            fail("body source shard %s missing indexed tensor(s): %s"
                 % (shard, ", ".join(missing[:5])))
        extra = sorted(header_names - indexed)
        if extra:
            fail("body source shard %s contains tensor(s) absent from filtered index: %s"
                 % (shard, ", ".join(extra[:5])))
        shard_file_sizes[shard] = os.path.getsize(shard_path)
        for name in indexed:
            if name in seen_names:
                fail("duplicate tensor in body source: %s (%s and %s)"
                     % (name, seen_names[name], shard))
            seen_names[name] = shard
            info = dict(header[name])
            info["shard"] = shard
            meta[name] = info

    for entry in sorted(os.listdir(source_abs)):
        if entry.endswith(".safetensors") and entry not in by_shard:
            fail("unexpected shard file in body source not referenced by index: %s" % (entry,))

    for name, info in meta.items():
        if info["dtype"] == "F8_E5M2" or canonical_dtype(info["dtype"]) == "F8_E5M2":
            fail("unsupported F8_E5M2 tensor in body source: %s" % (name,))

    total_size = sum(info["bytes"] for info in meta.values())
    metadata = index.get("metadata")
    if isinstance(metadata, dict) and "total_size" in metadata:
        if metadata["total_size"] != total_size:
            fail("body source index metadata.total_size=%r does not match payload sum %d"
                 % (metadata["total_size"], total_size))

    config_path = os.path.join(source_abs, "config.json")
    if not os.path.isfile(config_path):
        fail("body source is missing config.json: %s" % (config_path,))
    config = load_json_file_strict(config_path, "body source config.json")
    if not isinstance(config, dict):
        fail("body source config.json is not a JSON object: %s" % (config_path,))

    aux_files = [name for name in AUX_ORDER if os.path.isfile(os.path.join(source_abs, name))]
    if not any(name in _TOKENIZER_FILES for name in aux_files):
        fail("body source is missing tokenizer files (expected tokenizer.json, "
             "tokenizer_config.json, or tokenizer.model)")

    return {
        "source": source_abs,
        "index": index,
        "weight_map": weight_map,
        "meta": meta,
        "by_shard": by_shard,
        "shards": sorted(by_shard),
        "shard_file_sizes": shard_file_sizes,
        "aux_files": aux_files,
        "config": config,
        "total_size": total_size,
        "tensor_count": len(meta),
    }


def expected_skipped_stats(source_inspect, classification, shards):
    excluded = classification["excluded_mtp"]
    meta = source_inspect["meta"]
    skipped_tensors = 0
    skipped_bytes = 0
    skipped_shards = 0
    for shard in sorted(shards):
        names = source_inspect["by_shard"][shard]
        if names and all(name in excluded for name in names):
            skipped_shards += 1
            skipped_tensors += len(names)
            skipped_bytes += source_inspect["shard_file_sizes"][shard]
        else:
            for name in names:
                if name in excluded:
                    skipped_tensors += 1
                    skipped_bytes += meta[name]["bytes"]
    return skipped_shards, skipped_tensors, skipped_bytes


def _compute_group_stats(source_inspect, classification, shards):
    meta = source_inspect["meta"]
    by_shard = source_inspect["by_shard"]
    shard_set = set(shards)
    names = []
    for shard in sorted(shard_set):
        names.extend(sorted(by_shard[shard]))
    names_set = set(names)
    if len(names_set) != len(names):
        fail("internal error: duplicate tensor in group shard assignment")
    quant_names = sorted(n for n in names if n in classification["quantized"])
    raw_names = sorted(n for n in names if n in classification["raw"])
    excluded_names = sorted(n for n in names if n in classification["excluded_mtp"])
    source_bytes = sum(meta[name]["bytes"] for name in names)
    estimated_output_bytes = sum(
        classification["quantized"][name]["output_bytes"] for name in quant_names
    ) + sum(meta[name]["bytes"] for name in raw_names)
    quantized_weights = sum(
        classification["quantized"][name]["weights"] for name in quant_names
    )
    code_words = sum(
        classification["quantized"][name]["code_words"] for name in quant_names
    )
    high_weight = sum(
        classification["quantized"][name]["weights"]
        for name in quant_names
        if classification["quantized"][name]["role"] == "eight"
    )
    peak_extra = 0
    for name in quant_names:
        entry = classification["quantized"][name]
        extra = meta[name]["bytes"] + entry["weights"] * 4
        companion = entry.get("scale_companion")
        if companion:
            extra += meta[companion]["bytes"]
        if extra > peak_extra:
            peak_extra = extra
    skipped_shards, skipped_tensors, skipped_bytes = expected_skipped_stats(
        source_inspect, classification, shard_set
    )
    if excluded_names and not skipped_tensors:
        fail("internal error: excluded tensor accounting mismatch")
    return {
        "shards": sorted(shard_set),
        "shard_count": len(shard_set),
        "tensor_count": len(names),
        "source_bytes": source_bytes,
        "quantized_tensors": len(quant_names),
        "raw_tensors": len(raw_names),
        "output_tensor_count": len(quant_names) * 3 + len(raw_names),
        "skipped_tensors": skipped_tensors,
        "skipped_shards": skipped_shards,
        "skipped_bytes": skipped_bytes,
        "estimated_output_bytes": estimated_output_bytes,
        "quantized_weights": quantized_weights,
        "code_words": code_words,
        "high_weight": high_weight,
        "estimated_actual_bpw": (
            code_words * 32.0 / float(quantized_weights) if quantized_weights else 0.0
        ),
        "estimated_encoded_high_fraction": (
            high_weight / float(quantized_weights) if quantized_weights else 0.0
        ),
        "peak_extra_bytes": peak_extra,
    }


def _shard_unit_split(source_inspect, classification, groups):
    meta = source_inspect["meta"]
    all_shards = source_inspect["shards"]
    if groups < 1:
        fail("groups must be >= 1")
    if groups > len(all_shards):
        fail("cannot split %d source shard(s) into %d groups without splitting a shard"
             % (len(all_shards), groups))

    parent = {shard: shard for shard in all_shards}

    def find(item):
        while parent[item] != item:
            parent[item] = parent[parent[item]]
            item = parent[item]
        return item

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    # Packed weights need their scale companion in the same worker source.
    for entry in classification["quantized"].values():
        companion = entry.get("scale_companion")
        if companion:
            union(meta[entry["name"]]["shard"], meta[companion]["shard"])

    shard_bytes = {}
    for shard in all_shards:
        shard_bytes[shard] = sum(meta[name]["bytes"] for name in source_inspect["by_shard"][shard])

    unit_map = {}
    for shard in all_shards:
        unit_map.setdefault(find(shard), set()).add(shard)
    units = []
    for shards in unit_map.values():
        weight = sum(shard_bytes[shard] for shard in shards)
        units.append((weight, min(shards), sorted(shards)))
    units.sort(key=lambda item: (-item[0], item[1]))
    if len(units) < groups:
        fail("cannot split %d coupled shard unit(s) into %d groups without splitting a shard"
             % (len(units), groups))

    loads = [0] * groups
    group_shards = [set() for _ in range(groups)]
    for weight, _first, shards in units:
        target = min(range(groups), key=lambda i: (loads[i], i))
        loads[target] += weight
        group_shards[target].update(shards)

    result = []
    for shards in group_shards:
        if not shards:
            fail("internal error: empty split group")
        result.append(sorted(shards))
    return result


def build_manifest(source_inspect, classification, group_shards_list, dest):
    groups = []
    all_assigned = set()
    for index, shards in enumerate(group_shards_list):
        shard_set = set(shards)
        if shard_set & all_assigned:
            fail("internal error: shard assigned to multiple groups")
        all_assigned.update(shard_set)
        stats = _compute_group_stats(source_inspect, classification, shards)
        if stats["quantized_tensors"] == 0:
            fail("%s has no quantizable weights; increase --groups or use a source "
                 "with more shards/tensors" % ("group-%03d" % index,))
        group = {
            "index": index,
            "name": "group-%03d" % index,
            "dir": "group-%03d" % index,
        }
        group.update(stats)
        groups.append(group)
    if all_assigned != set(source_inspect["shards"]):
        fail("internal error: split does not cover every source shard")

    totals = {
        "shard_count": len(source_inspect["shards"]),
        "tensor_count": sum(g["tensor_count"] for g in groups),
        "source_bytes": sum(g["source_bytes"] for g in groups),
        "quantized_tensors": sum(g["quantized_tensors"] for g in groups),
        "raw_tensors": sum(g["raw_tensors"] for g in groups),
        "output_tensor_count": sum(g["output_tensor_count"] for g in groups),
        "skipped_tensors": sum(g["skipped_tensors"] for g in groups),
        "skipped_shards": sum(g["skipped_shards"] for g in groups),
        "skipped_bytes": sum(g["skipped_bytes"] for g in groups),
        "estimated_output_bytes": sum(g["estimated_output_bytes"] for g in groups),
        "quantized_weights": sum(g["quantized_weights"] for g in groups),
        "code_words": sum(g["code_words"] for g in groups),
        "high_weight": sum(g["high_weight"] for g in groups),
    }
    totals["estimated_actual_bpw"] = (
        totals["code_words"] * 32.0 / float(totals["quantized_weights"])
        if totals["quantized_weights"]
        else 0.0
    )
    totals["estimated_encoded_high_fraction"] = (
        totals["high_weight"] / float(totals["quantized_weights"])
        if totals["quantized_weights"]
        else 0.0
    )
    # Cross-check against the whole-source classification.
    checks = (
        ("tensor_count", source_inspect["tensor_count"]),
        ("source_bytes", source_inspect["total_size"]),
        ("quantized_tensors", classification["quantized_tensors"]),
        ("raw_tensors", classification["raw_tensors"]),
        ("output_tensor_count", classification["output_tensor_count"]),
        ("skipped_tensors", classification["skipped_tensors"]),
        ("estimated_output_bytes", classification["estimated_output_bytes"]),
        ("quantized_weights", classification["total_quant_weights"]),
        ("code_words", classification["total_code_words"]),
        ("high_weight", classification["high_weight"]),
    )
    skipped_shards, skipped_tensors, skipped_bytes = expected_skipped_stats(
        source_inspect, classification, set(source_inspect["shards"])
    )
    if totals["skipped_shards"] != skipped_shards:
        fail("internal error: skipped shard count mismatch")
    if totals["skipped_tensors"] != skipped_tensors or totals["skipped_bytes"] != skipped_bytes:
        fail("internal error: skipped tensor accounting mismatch")
    for key, expected in checks:
        if totals[key] != expected:
            fail("internal error: manifest %s=%r != computed %r"
                 % (key, totals[key], expected))

    manifest = {
        "schema": MANIFEST_SCHEMA,
        "source": source_inspect["source"],
        "dest": os.path.abspath(dest),
        "groups_count": len(groups),
        "split_unit": "shard",
        "balance_metric": "source_shard_payload_bytes",
        "exclude_pattern": EXCLUDE_PATTERN,
        "all_shards": list(source_inspect["shards"]),
        "aux_files": list(source_inspect["aux_files"]),
        "source_shard_sizes": dict(source_inspect["shard_file_sizes"]),
        "groups": groups,
        "totals": totals,
    }
    return manifest


def _make_filtered_index(original_index, weight_map, total_size):
    filtered = {}
    metadata_written = False
    for key, value in original_index.items():
        if key == "weight_map":
            continue
        if key == "metadata":
            metadata = dict(value) if isinstance(value, dict) else {}
            metadata["total_size"] = total_size
            filtered[key] = metadata
            metadata_written = True
        else:
            filtered[key] = value
    if not metadata_written:
        filtered["metadata"] = {"total_size": total_size}
    filtered["weight_map"] = weight_map
    return filtered


def _write_json(path, value):
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def _write_compact_json(path, value):
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, separators=(",", ":"))
        handle.write("\n")


def _materialize_group(dest_dir, source_inspect, manifest, group, all_shards):
    source_abs = source_inspect["source"]
    group_dir = os.path.join(dest_dir, group["dir"])
    os.makedirs(group_dir)
    for shard in all_shards:
        target = os.path.abspath(os.path.join(source_abs, shard))
        os.symlink(target, os.path.join(group_dir, shard))
    for name in source_inspect["aux_files"]:
        target = os.path.abspath(os.path.join(source_abs, name))
        os.symlink(target, os.path.join(group_dir, name))

    shard_set = set(group["shards"])
    group_wm = {}
    for name, shard in source_inspect["weight_map"].items():
        if shard in shard_set:
            group_wm[name] = shard
    group_index = _make_filtered_index(
        source_inspect["index"], group_wm, group["source_bytes"]
    )
    _write_compact_json(os.path.join(group_dir, INDEX_NAME), group_index)


def verify_split_layout(source_inspect, classification, dest_arg, manifest=None):
    dest = os.path.abspath(os.path.expanduser(str(dest_arg)))
    if not os.path.isdir(dest):
        fail("split destination is not a directory: %s" % (dest,))
    if manifest is None:
        manifest_path = os.path.join(dest, MANIFEST_NAME)
        if not os.path.isfile(manifest_path):
            fail("missing split manifest: %s" % (manifest_path,))
        manifest = load_json_file_strict(manifest_path, "split manifest")
    if not isinstance(manifest, dict):
        fail("split manifest is not a JSON object")
    if manifest.get("schema") != MANIFEST_SCHEMA:
        fail("unexpected split manifest schema: %r" % (manifest.get("schema"),))
    groups = manifest.get("groups")
    if not isinstance(groups, list) or not groups:
        fail("split manifest has no groups")

    source_abs = source_inspect["source"]
    all_shards = source_inspect["shards"]
    aux_files = source_inspect["aux_files"]
    seen_tensors = set()
    seen_shards = set()
    for expected_index, group in enumerate(groups):
        if not isinstance(group, dict):
            fail("invalid group entry in split manifest")
        if group.get("index") != expected_index:
            fail("split manifest group index mismatch: %r" % (group.get("index"),))
        name = group.get("name")
        gdir_name = group.get("dir")
        if name != "group-%03d" % expected_index or gdir_name != name:
            fail("unexpected group directory name in split manifest: %r" % (name,))
        group_dir = os.path.join(dest, gdir_name)
        if not os.path.isdir(group_dir):
            fail("missing split group directory: %s" % (group_dir,))
        shards = group.get("shards")
        if not isinstance(shards, list) or not shards:
            fail("%s has no shards in manifest" % (name,))
        shard_set = set(shards)
        if len(shard_set) != len(shards):
            fail("%s has duplicate shard names in manifest" % (name,))
        if shard_set & seen_shards:
            fail("%s shares shards with another group" % (name,))
        seen_shards.update(shard_set)
        if not shard_set <= set(all_shards):
            fail("%s references unknown shards" % (name,))

        expected_stats = _compute_group_stats(source_inspect, classification, shards)
        for key, expected in expected_stats.items():
            if key == "shards":
                if group.get("shards") != expected:
                    fail("%s manifest shards mismatch" % (name,))
                continue
            if key in ("estimated_actual_bpw", "estimated_encoded_high_fraction"):
                actual = group.get(key)
                if not isinstance(actual, (int, float)) or abs(float(actual) - expected) > 1e-9:
                    fail("%s manifest %s=%r, expected %r" % (name, key, actual, expected))
                continue
            if group.get(key) != expected:
                fail("%s manifest %s=%r, expected %r" % (name, key, group.get(key), expected))

        # Every source shard is symlinked into the group directory.
        for shard in all_shards:
            link_path = os.path.join(group_dir, shard)
            if not os.path.lexists(link_path):
                fail("%s missing shard symlink: %s" % (name, shard))
            if not os.path.islink(link_path):
                fail("%s shard entry is not a symlink: %s" % (name, shard))
            target = os.path.realpath(link_path)
            expected_target = os.path.realpath(os.path.join(source_abs, shard))
            if target != expected_target:
                fail("%s shard symlink %s points to %s, expected %s"
                     % (name, shard, target, expected_target))
        unexpected_shards = [
            entry for entry in sorted(os.listdir(group_dir))
            if entry.endswith(".safetensors") and entry not in shard_set
        ]
        # All original shards are symlinked, so only the indexed subset is expected
        # to match; the links to other original shards are intentionally present.
        if unexpected_shards and set(unexpected_shards) != (set(all_shards) - shard_set):
            fail("%s contains unexpected shard entries: %s"
                 % (name, ", ".join(unexpected_shards[:5])))

        for aux in aux_files:
            link_path = os.path.join(group_dir, aux)
            if not os.path.isfile(link_path):
                fail("%s missing auxiliary file: %s" % (name, aux))
            source_aux = os.path.join(source_abs, aux)
            if os.path.islink(link_path):
                if os.path.realpath(link_path) != os.path.realpath(source_aux):
                    fail("%s auxiliary symlink target mismatch: %s" % (name, aux))
            elif os.path.getsize(link_path) != os.path.getsize(source_aux):
                fail("%s auxiliary file size mismatch: %s" % (name, aux))

        group_index, group_wm = load_index(group_dir, "%s split" % name)
        expected_names = set()
        for shard in shard_set:
            expected_names.update(source_inspect["by_shard"][shard])
        if set(group_wm) != expected_names:
            missing = sorted(expected_names - set(group_wm))
            extra = sorted(set(group_wm) - expected_names)
            fail("%s index tensor set mismatch (missing=%s extra=%s)"
                 % (name, ", ".join(missing[:3]) or "-", ", ".join(extra[:3]) or "-"))
        group_total = 0
        for tensor_name, shard in group_wm.items():
            if shard not in shard_set:
                fail("%s index maps %s to shard outside group: %s"
                     % (name, tensor_name, shard))
            if source_inspect["weight_map"].get(tensor_name) != shard:
                fail("%s index changed shard mapping for %s" % (name, tensor_name))
            if tensor_name in seen_tensors:
                fail("%s repeats tensor assigned to another group: %s" % (name, tensor_name))
            seen_tensors.add(tensor_name)
            group_total += source_inspect["meta"][tensor_name]["bytes"]
        metadata = group_index.get("metadata")
        if isinstance(metadata, dict) and "total_size" in metadata:
            if metadata["total_size"] != group_total:
                fail("%s index metadata.total_size=%r, expected %d"
                     % (name, metadata["total_size"], group_total))
        if group_total != group.get("source_bytes"):
            fail("%s index payload=%d, manifest source_bytes=%r"
                 % (name, group_total, group.get("source_bytes")))

    if seen_shards != set(all_shards):
        fail("split groups do not cover every source shard")
    if seen_tensors != set(source_inspect["meta"]):
        fail("split groups do not cover every source tensor exactly once")

    totals = manifest.get("totals")
    if not isinstance(totals, dict):
        fail("split manifest is missing totals")
    expected_totals = {
        "shard_count": len(all_shards),
        "tensor_count": len(source_inspect["meta"]),
        "source_bytes": source_inspect["total_size"],
        "quantized_tensors": classification["quantized_tensors"],
        "raw_tensors": classification["raw_tensors"],
        "output_tensor_count": classification["output_tensor_count"],
        "skipped_tensors": classification["skipped_tensors"],
        "estimated_output_bytes": classification["estimated_output_bytes"],
        "quantized_weights": classification["total_quant_weights"],
        "code_words": classification["total_code_words"],
        "high_weight": classification["high_weight"],
    }
    for key, expected in expected_totals.items():
        if totals.get(key) != expected:
            fail("split manifest totals.%s=%r, expected %r"
                 % (key, totals.get(key), expected))
    for key, expected in (
        ("estimated_actual_bpw", classification["estimated_actual_bpw"]),
        ("estimated_encoded_high_fraction", classification["estimated_encoded_high_fraction"]),
    ):
        actual = totals.get(key)
        if not isinstance(actual, (int, float)) or abs(float(actual) - expected) > 1e-9:
            fail("split manifest totals.%s=%r, expected %r" % (key, actual, expected))
    return manifest


def print_summary(manifest, verified=False):
    totals = manifest["totals"]
    status = "verified" if verified else "ready"
    print("parallel body source %s: %s" % (status, manifest["dest"]))
    print(
        "  source: %s (%d shards, %d tensors, %.3f GB)"
        % (
            manifest["source"],
            totals["shard_count"],
            totals["tensor_count"],
            totals["source_bytes"] / 1e9,
        )
    )
    print(
        "  split: groups=%d unit=%s balance=%s"
        % (
            manifest["groups_count"],
            manifest.get("split_unit", "shard"),
            manifest.get("balance_metric", "source_shard_payload_bytes"),
        )
    )
    for group in manifest["groups"]:
        print(
            "  %s: shards=%d tensors=%d source=%.3f GB output_est=%.3f GB "
            "quantized=%d raw=%d peak_est=%.3f GB"
            % (
                group["name"],
                group["shard_count"],
                group["tensor_count"],
                group["source_bytes"] / 1e9,
                group["estimated_output_bytes"] / 1e9,
                group["quantized_tensors"],
                group["raw_tensors"],
                (group["estimated_output_bytes"] + group["peak_extra_bytes"]) / 1e9,
            )
        )
    print(
        "  totals: quantized=%d raw=%d omitted_mtp=%d output_est=%d bytes (%.3f GB) "
        "actual_bpw_est=%.9f high_frac_est=%.9f"
        % (
            totals["quantized_tensors"],
            totals["raw_tensors"],
            totals["skipped_tensors"],
            totals["estimated_output_bytes"],
            totals["estimated_output_bytes"] / 1e9,
            totals["estimated_actual_bpw"],
            totals["estimated_encoded_high_fraction"],
        )
    )
    print("  aux: %s" % ", ".join(manifest["aux_files"]))


def parse_args(argv):
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("paths", nargs="*", metavar="SOURCE DEST",
                        help="optional positional source and destination")
    parser.add_argument("--source", "--body-source", "--snapshot", "-s", dest="source",
                        help="body-only source view directory (read-only)")
    parser.add_argument("--dest", "--output", "-d", dest="dest",
                        help="split directory to create (or verify with --verify)")
    parser.add_argument("--groups", "--workers", "-n", dest="groups", type=int, default=4,
                        help="number of parallel groups (default: 4)")
    parser.add_argument("--force", action="store_true",
                        help="replace an existing destination directory")
    parser.add_argument("--verify", "--verify-only", dest="verify", action="store_true",
                        help="verify an existing split directory; do not write")
    parser.add_argument("--report", metavar="PATH",
                        help="optional additional path for the manifest JSON report")
    args = parser.parse_args(argv)
    if len(args.paths) > 2:
        parser.error("expected at most SOURCE DEST positional paths")
    if args.paths:
        if len(args.paths) == 2:
            if not args.source:
                args.source = args.paths[0]
            if not args.dest:
                args.dest = args.paths[1]
        elif args.verify and not args.dest:
            args.dest = args.paths[0]
        elif not args.source:
            args.source = args.paths[0]
        else:
            args.dest = args.paths[0]
    if not args.dest:
        parser.error("DEST/--dest is required")
    return args


def main(argv):
    args = parse_args(argv)
    try:
        dest_abs = os.path.abspath(os.path.expanduser(args.dest))
        if args.verify:
            source_arg = args.source
            manifest_path = os.path.join(dest_abs, MANIFEST_NAME)
            if not source_arg:
                if not os.path.isfile(manifest_path):
                    fail("--source is required when %s is missing" % (manifest_path,))
                manifest = load_json_file_strict(manifest_path, "split manifest")
                if not isinstance(manifest, dict) or not manifest.get("source"):
                    fail("split manifest does not name a source")
                source_arg = manifest["source"]
            source_inspect = inspect_source(source_arg)
            classification = classify_source(source_inspect["meta"])
            manifest = verify_split_layout(source_inspect, classification, dest_abs)
            print_summary(manifest, verified=True)
            return 0

        if args.groups < 1:
            fail("--groups must be >= 1")
        if not args.source:
            fail("--source is required")
        source_inspect = inspect_source(args.source)
        classification = classify_source(source_inspect["meta"])
        if os.path.commonpath([dest_abs, source_inspect["source"]]) == source_inspect["source"]:
            fail("split destination must not be inside body source: %s" % (dest_abs,))
        group_shards = _shard_unit_split(source_inspect, classification, args.groups)
        manifest = build_manifest(source_inspect, classification, group_shards, dest_abs)

        if os.path.lexists(dest_abs):
            if os.path.islink(dest_abs):
                fail("refusing to replace symlink destination: %s" % (dest_abs,))
            if args.force:
                if os.path.isdir(dest_abs):
                    shutil.rmtree(dest_abs)
                else:
                    os.unlink(dest_abs)
            elif os.path.isdir(dest_abs) and not os.listdir(dest_abs):
                os.rmdir(dest_abs)
            else:
                fail("destination already exists: %s (pass --force to replace)" % (dest_abs,))

        parent = os.path.dirname(dest_abs) or "."
        try:
            os.makedirs(parent, exist_ok=True)
        except OSError as exc:
            fail("failed to create split destination parent %s: %s" % (parent, exc))
        try:
            tmp_dir = tempfile.mkdtemp(
                prefix="." + os.path.basename(dest_abs) + ".tmp.", dir=parent
            )
        except OSError as exc:
            fail("failed to create temporary split directory under %s: %s" % (parent, exc))

        try:
            all_shards = list(source_inspect["shards"])
            for group in manifest["groups"]:
                _materialize_group(tmp_dir, source_inspect, manifest, group, all_shards)
            _write_json(os.path.join(tmp_dir, MANIFEST_NAME), manifest)
            verify_split_layout(source_inspect, classification, tmp_dir, manifest)
            os.rename(tmp_dir, dest_abs)
        except Exception:
            shutil.rmtree(tmp_dir, ignore_errors=True)
            raise

        if args.report:
            report_path = os.path.abspath(os.path.expanduser(args.report))
            report_parent = os.path.dirname(report_path) or "."
            os.makedirs(report_parent, exist_ok=True)
            _write_json(report_path, manifest)
        print_summary(manifest, verified=False)
        return 0
    except SplitError as exc:
        print("split_body_source: error: %s" % (exc,), file=sys.stderr)
        return 1
    except OSError as exc:
        print("split_body_source: error: %s" % (exc,), file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
