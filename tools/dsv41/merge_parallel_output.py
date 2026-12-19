#!/usr/bin/env python3
"""Move-merge parallel quantize-model outputs and verify the final checkpoint.

Subcommands:
  merge   validate per-group outputs, rename (same-filesystem, no copy) every
          group shard into a final staging directory, write one merged
          model.safetensors.index.json and config.json, copy tokenizer/aux
          files, and verify every tensor exactly once.
  verify  verify an existing final output directory against the body source.

The merger never copies shard payloads: every group shard is moved with
os.rename after checking the source and destination share a device.  A
cross-device or cross-filesystem move fails rather than falling back to a copy.

Examples:
  merge_parallel_output.py merge --body-source SRC --split-dir SPLIT \
      --group-output-root ENCODE --output OUT.partial
  merge_parallel_output.py verify --body-source SRC --output OUT
"""

import argparse
import copy
import json
import os
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import split_body_source as sbs  # noqa: E402

EXPECTED_LOW_CODE = "u24_tri_f1_k2p75_d4"
EXPECTED_HIGH_CODE = "plain8"
EXPECTED_TARGET_BPW = 2.8
EXPECTED_FORMAT_VERSION = "6.2"
EXPECTED_EXCLUDE = sbs.EXCLUDE_PATTERN
MAX_SHARDS = 99999

# Production BPW -> (codec_id, n_words_per_tile), matching zig/src/loader/hi2_v6_profiles.zig.
_BPW_X100_TO_CODEC = {
    200: (1, 16),
    225: (33, 18),
    250: (2, 20),
    275: (5, 22),
    300: (6, 24),
    325: (17, 26),
    350: (38, 28),
    375: (18, 30),
    400: (9, 32),
    425: (10, 34),
    450: (34, 36),
    475: (35, 38),
    500: (24, 40),
    525: (26, 42),
    600: (28, 48),
    800: (23, 64),
}


def _parse_bpw_map(qcfg):
    raw_map = qcfg.get("bpw_map")
    if not isinstance(raw_map, str) or not raw_map.strip():
        return None
    mapping = {}
    for line_no, raw_line in enumerate(raw_map.splitlines(), 1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if "=" not in line:
            fail("bpw_map line %d missing '=': %r" % (line_no, raw_line))
        name, val = line.split("=", 1)
        name = name.strip()
        try:
            bpw_x100 = int(round(float(val.strip()) * 100.0))
        except ValueError:
            fail("bpw_map line %d invalid bpw %r" % (line_no, val))
        if bpw_x100 not in _BPW_X100_TO_CODEC:
            fail("bpw_map line %d unsupported bpw_x100=%d (%s)" % (line_no, bpw_x100, name))
        mapping[name] = _BPW_X100_TO_CODEC[bpw_x100]
    return mapping


def _expected_tensor_codec(name, entry, bpw_map):
    if entry["role"] == "eight":
        return 23, 64
    if bpw_map is not None and name in bpw_map:
        return bpw_map[name]
    tiles = (entry["rows"] // 16) * (entry["cols"] // 16)
    return entry["codec_id"], entry["code_words"] // tiles


def _expected_mixed_group_ok(qcfg, group, payload_total):
    out_bytes = _as_int(qcfg.get("output_bytes_written"), "%s output_bytes_written" % (group["name"],))
    if payload_total != out_bytes:
        fail("%s output payload=%d, expected output_bytes_written=%d"
             % (group["name"], payload_total, out_bytes))


def fail(message):
    raise sbs.SplitError(message)


def _is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _as_float(value, label):
    if not _is_number(value):
        fail("%s must be numeric (got %r)" % (label, value))
    return float(value)


def _as_int(value, label):
    if not isinstance(value, int) or isinstance(value, bool):
        fail("%s must be an integer (got %r)" % (label, value))
    return value


def _config_top(config, label):
    if not isinstance(config, dict):
        fail("%s is not a JSON object" % (label,))
    return {key: value for key, value in config.items() if key != "quantization_config"}


def _compare_top_configs(worker_cfg, source_cfg, label):
    source_top = _config_top(source_cfg, "source config")
    worker_top = _config_top(worker_cfg, label)
    if worker_top != source_top:
        keys = sorted(set(source_top) | set(worker_top))
        for key in keys:
            if source_top.get(key) != worker_top.get(key):
                fail("%s changed top-level config key %r" % (label, key))
        fail("%s top-level config does not match source config" % (label,))


def _write_json(path, value):
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def _write_compact_json(path, value):
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, separators=(",", ":"))
        handle.write("\n")


def _expected_output_names(classification, source_names):
    names = set()
    quantized = classification["quantized"]
    raw = classification["raw"]
    excluded = classification["excluded_mtp"]
    consumed = classification["consumed"]
    for name in source_names:
        if name in excluded:
            continue
        if name in quantized:
            if not name.endswith(".weight"):
                fail("quantized source tensor does not end with .weight: %s" % (name,))
            base = name[:-len(".weight")]
            names.add(base + ".hi2v6_codes")
            names.add(base + ".hi2v6_tile_code_id")
            names.add(base + ".hi2v6_row_scale")
        elif name in raw:
            names.add(name)
        elif name in consumed:
            # Packed-weight scale companion consumed by the encoder.
            continue
        else:
            fail("internal error: unclassified source tensor: %s" % (name,))
    return names


def _check_worker_qcfg(qcfg, group, label):
    if not isinstance(qcfg, dict):
        fail("%s config.json has no quantization_config object" % (label,))
    mixed = isinstance(qcfg.get("bpw_map"), str) and bool(qcfg["bpw_map"].strip())
    if qcfg.get("quant_method") != "hi2":
        fail("%s quant_method=%r, expected 'hi2'" % (label, qcfg.get("quant_method")))
    if qcfg.get("format_version") != EXPECTED_FORMAT_VERSION:
        fail("%s format_version=%r, expected %r"
             % (label, qcfg.get("format_version"), EXPECTED_FORMAT_VERSION))
    if not mixed and qcfg.get("low_code") != EXPECTED_LOW_CODE:
        fail("%s low_code=%r, expected %r"
             % (label, qcfg.get("low_code"), EXPECTED_LOW_CODE))
    high_code = qcfg.get("high_code")
    if not isinstance(high_code, str):
        fail("%s high_code must be a string" % (label,))
    high_frac = _as_float(qcfg.get("high_frac"), "%s high_frac" % (label,))
    if not mixed and abs(high_frac) > 1e-9:
        fail("%s high_frac=%r, expected 0.0" % (label, high_frac))
    target_bpw = _as_float(qcfg.get("target_bpw"), "%s target_bpw" % (label,))
    if abs(target_bpw - EXPECTED_TARGET_BPW) > 1e-9:
        fail("%s target_bpw=%r, expected %.2f" % (label, target_bpw, EXPECTED_TARGET_BPW))
    if not isinstance(qcfg.get("qad"), bool):
        fail("%s quantization_config.qad must be boolean" % (label,))
    if "blk_k" in qcfg and qcfg.get("blk_k") not in (None, 0):
        fail("%s blk_k=%r, expected 0" % (label, qcfg.get("blk_k")))
    if qcfg.get("exclude_tensors") != EXPECTED_EXCLUDE:
        fail("%s exclude_tensors=%r, expected %r"
             % (label, qcfg.get("exclude_tensors"), EXPECTED_EXCLUDE))
    if "text_only" in qcfg and qcfg.get("text_only") is not False:
        fail("%s text_only=%r, expected false" % (label, qcfg.get("text_only")))

    if _as_int(qcfg.get("quantized_tensors"), "%s quantized_tensors" % (label,)) != group["quantized_tensors"]:
        fail("%s quantized_tensors=%r, expected %d"
             % (label, qcfg.get("quantized_tensors"), group["quantized_tensors"]))
    if "tensor_count" in qcfg and _as_int(qcfg.get("tensor_count"), "%s tensor_count" % (label,)) != group["quantized_tensors"]:
        fail("%s tensor_count=%r, expected %d"
             % (label, qcfg.get("tensor_count"), group["quantized_tensors"]))
    if _as_int(qcfg.get("weights"), "%s weights" % (label,)) != group["quantized_weights"]:
        fail("%s weights=%r, expected %d"
             % (label, qcfg.get("weights"), group["quantized_weights"]))
    actual_bpw = _as_float(qcfg.get("actual_encoded_bpw"), "%s actual_encoded_bpw" % (label,))
    if not mixed and abs(actual_bpw - group["estimated_actual_bpw"]) > 1e-5:
        fail("%s actual_encoded_bpw=%.9f, expected %.9f"
             % (label, actual_bpw, group["estimated_actual_bpw"]))
    if mixed and not (1.5 <= actual_bpw <= 8.0):
        fail("%s actual_encoded_bpw=%.9f outside 1.5..8.0" % (label, actual_bpw))
    if "output_bytes_written" not in qcfg:
        fail("%s config.json is missing output_bytes_written" % (label,))
    out_bytes = _as_int(qcfg.get("output_bytes_written"), "%s output_bytes_written" % (label,))
    if not mixed and out_bytes != group["estimated_output_bytes"]:
        fail("%s output_bytes_written=%r, expected %d"
             % (label, qcfg.get("output_bytes_written"), group["estimated_output_bytes"]))
    if mixed and out_bytes <= 0:
        fail("%s output_bytes_written=%r must be positive" % (label, out_bytes))
    for field, expected in (
        ("skipped_bytes", group["skipped_bytes"]),
        ("skipped_tensors", group["skipped_tensors"]),
        ("skipped_shards", group["skipped_shards"]),
    ):
        if field not in qcfg:
            fail("%s config.json is missing %s" % (label, field))
        if _as_int(qcfg.get(field), "%s %s" % (label, field)) != expected:
            fail("%s %s=%r, expected %d" % (label, field, qcfg.get(field), expected))
    for field in (
        "source_bytes_read",
        "source_metadata_bytes_read",
        "source_total_bytes_read",
    ):
        if field in qcfg:
            if _as_int(qcfg.get(field), "%s %s" % (label, field)) < 0:
                fail("%s %s must be non-negative" % (label, field))


def _validate_worker_output(out_dir, group, source_inspect, classification):
    label = group["name"]
    if not os.path.isdir(out_dir):
        fail("missing worker output directory: %s" % (out_dir,))
    config_path = os.path.join(out_dir, "config.json")
    if not os.path.isfile(config_path):
        fail("%s is missing config.json" % (label,))
    config = sbs.load_json_file_strict(config_path, "%s config.json" % (label,))
    _compare_top_configs(config, source_inspect["config"], "%s config.json" % (label,))
    qcfg = config.get("quantization_config")
    _check_worker_qcfg(qcfg, group, label)

    index, weight_map = sbs.load_index(out_dir, "%s worker output" % (label,))
    by_shard = {}
    for name, shard in weight_map.items():
        if name.startswith("mtp.") or ".mtp." in name:
            fail("%s output contains MTP tensor: %s" % (label, name))
        by_shard.setdefault(shard, set()).add(name)

    files = sorted(
        entry for entry in os.listdir(out_dir) if entry.endswith(".safetensors")
    )
    expected_shards = sorted(by_shard)
    if set(files) != set(expected_shards):
        missing = sorted(set(expected_shards) - set(files))
        extra = sorted(set(files) - set(expected_shards))
        fail("%s shard file set mismatch (missing=%s extra=%s)"
             % (label, ", ".join(missing[:3]) or "-", ", ".join(extra[:3]) or "-"))

    meta = {}
    seen = set()
    payload_total = 0
    for shard in expected_shards:
        shard_path = os.path.join(out_dir, shard)
        if not os.path.isfile(shard_path):
            fail("%s missing output shard: %s" % (label, shard_path))
        header = sbs.read_safetensors_header(shard_path)
        indexed = by_shard[shard]
        header_names = set(header)
        if header_names != indexed:
            missing = sorted(indexed - header_names)
            extra = sorted(header_names - indexed)
            fail("%s shard %s header/index mismatch (missing=%s extra=%s)"
                 % (label, shard, ", ".join(missing[:3]) or "-", ", ".join(extra[:3]) or "-"))
        for name in indexed:
            if name in seen:
                fail("%s duplicate output tensor: %s" % (label, name))
            seen.add(name)
            info = dict(header[name])
            info["shard"] = shard
            meta[name] = info
            payload_total += info["bytes"]

    source_names = set()
    for shard in group["shards"]:
        source_names.update(source_inspect["by_shard"][shard])
    bpw_map = _parse_bpw_map(qcfg)
    metadata = index.get("metadata")
    if isinstance(metadata, dict) and "total_size" in metadata:
        if metadata["total_size"] != payload_total:
            fail("%s index metadata.total_size=%r, payload=%d"
                 % (label, metadata["total_size"], payload_total))
    if bpw_map is not None:
        _expected_mixed_group_ok(qcfg, group, payload_total)
    else:
        if payload_total != group["estimated_output_bytes"]:
            fail("%s output payload=%d, expected %d"
                 % (label, payload_total, group["estimated_output_bytes"]))
    expected_names = _expected_output_names(classification, source_names)
    if seen != expected_names:
        missing = sorted(expected_names - seen)
        extra = sorted(seen - expected_names)
        fail("%s output tensor set mismatch (missing=%s extra=%s)"
             % (label, ", ".join(missing[:3]) or "-", ", ".join(extra[:3]) or "-"))

    return {
        "label": label,
        "out_dir": out_dir,
        "config": config,
        "qcfg": qcfg,
        "index": index,
        "shards": expected_shards,
        "meta": meta,
        "payload_bytes": payload_total,
        "tensor_count": len(meta),
    }


def verify_output(output_arg, body_source_arg):
    out_abs = os.path.abspath(os.path.expanduser(str(output_arg)))
    if not os.path.isdir(out_abs):
        fail("output directory is not a directory: %s" % (out_abs,))
    source_inspect = sbs.inspect_source(body_source_arg)
    classification = sbs.classify_source(source_inspect["meta"])

    config_path = os.path.join(out_abs, "config.json")
    if not os.path.isfile(config_path):
        fail("output is missing config.json: %s" % (config_path,))
    out_cfg = sbs.load_json_file_strict(config_path, "output config.json")
    if not isinstance(out_cfg, dict):
        fail("output config.json is not a JSON object")

    source_top = _config_top(source_inspect["config"], "source config")
    out_top = _config_top(out_cfg, "output config")
    if out_top != source_top:
        for key in sorted(set(source_top) | set(out_top)):
            if source_top.get(key) != out_top.get(key):
                fail("output config.json field %r was not preserved from body source" % (key,))
        fail("output config.json top-level fields do not match body source")
    extra_top = set(out_cfg) - set(source_inspect["config"]) - {"quantization_config"}
    if extra_top:
        fail("output config.json has unexpected top-level field(s): %s"
             % ", ".join(sorted(extra_top)[:5]))

    qcfg = out_cfg.get("quantization_config")
    if not isinstance(qcfg, dict):
        fail("output config.json has no quantization_config object")
    mixed = isinstance(qcfg.get("bpw_map"), str) and bool(qcfg["bpw_map"].strip())
    if qcfg.get("quant_method") != "hi2":
        fail("output quant_method=%r, expected 'hi2'" % (qcfg.get("quant_method"),))
    if qcfg.get("format_version") != EXPECTED_FORMAT_VERSION:
        fail("output format_version=%r, expected %r"
             % (qcfg.get("format_version"), EXPECTED_FORMAT_VERSION))
    if qcfg.get("qad") is not False:
        fail("PTQ output quantization_config.qad must be false")
    if not mixed and qcfg.get("low_code") != EXPECTED_LOW_CODE:
        fail("output low_code=%r, expected %r"
             % (qcfg.get("low_code"), EXPECTED_LOW_CODE))
    if not mixed and qcfg.get("high_code") != EXPECTED_HIGH_CODE:
        fail("output high_code=%r, expected %r"
             % (qcfg.get("high_code"), EXPECTED_HIGH_CODE))
    target_bpw = _as_float(qcfg.get("target_bpw"), "output target_bpw")
    if abs(target_bpw - EXPECTED_TARGET_BPW) > 1e-9:
        fail("output target_bpw=%r, expected %.2f" % (target_bpw, EXPECTED_TARGET_BPW))
    high_frac = _as_float(qcfg.get("high_frac"), "output high_frac")
    if not mixed and abs(high_frac) > 1e-9:
        fail("output high_frac=%r, expected 0.0" % (high_frac,))
    if "blk_k" in qcfg and qcfg.get("blk_k") not in (None, 0):
        fail("output blk_k=%r, expected 0 at 2.8 bpw" % (qcfg.get("blk_k"),))
    if qcfg.get("exclude_tensors") != EXPECTED_EXCLUDE:
        fail("output exclude_tensors=%r, expected %r"
             % (qcfg.get("exclude_tensors"), EXPECTED_EXCLUDE))
    if "text_only" in qcfg and qcfg.get("text_only") is not False:
        fail("output text_only=%r, expected false" % (qcfg.get("text_only"),))
    if qcfg.get("quantized_tensors") != classification["quantized_tensors"]:
        fail("output quantized_tensors=%r, expected %d"
             % (qcfg.get("quantized_tensors"), classification["quantized_tensors"]))
    if "tensor_count" in qcfg and qcfg.get("tensor_count") != classification["quantized_tensors"]:
        fail("output tensor_count=%r, expected %d"
             % (qcfg.get("tensor_count"), classification["quantized_tensors"]))
    if qcfg.get("weights") != classification["total_quant_weights"]:
        fail("output weights=%r, expected %d"
             % (qcfg.get("weights"), classification["total_quant_weights"]))
    actual_bpw = _as_float(qcfg.get("actual_encoded_bpw"), "output actual_encoded_bpw")
    if not mixed and abs(actual_bpw - classification["estimated_actual_bpw"]) > 1e-5:
        fail("output actual_encoded_bpw=%.9f, expected %.9f"
             % (actual_bpw, classification["estimated_actual_bpw"]))
    if mixed and not (1.5 <= actual_bpw <= 8.0):
        fail("output actual_encoded_bpw=%.9f outside 1.5..8.0" % (actual_bpw,))
    high_frac_value = _as_float(
        qcfg.get("encoded_high_fraction"), "output encoded_high_fraction"
    )
    if not mixed and abs(high_frac_value - classification["estimated_encoded_high_fraction"]) > 1e-5:
        fail("output encoded_high_fraction=%.9f, expected %.9f"
             % (high_frac_value, classification["estimated_encoded_high_fraction"]))
    bpw_map = _parse_bpw_map(qcfg)
    if not mixed and "output_bytes_written" in qcfg and qcfg["output_bytes_written"] != classification["estimated_output_bytes"]:
        fail("output output_bytes_written=%r, expected %d"
             % (qcfg["output_bytes_written"], classification["estimated_output_bytes"]))
    if mixed and "output_bytes_written" not in qcfg:
        fail("output config.json is missing output_bytes_written")
    expected_skipped_shards, expected_skipped_tensors, expected_skipped_bytes = (
        sbs.expected_skipped_stats(
            source_inspect, classification, set(source_inspect["shards"])
        )
    )
    if "skipped_tensors" in qcfg and qcfg["skipped_tensors"] != expected_skipped_tensors:
        fail("output skipped_tensors=%r, expected %d"
             % (qcfg["skipped_tensors"], expected_skipped_tensors))
    if "skipped_shards" in qcfg and qcfg["skipped_shards"] != expected_skipped_shards:
        fail("output skipped_shards=%r, expected %d"
             % (qcfg["skipped_shards"], expected_skipped_shards))
    if "skipped_bytes" in qcfg and qcfg["skipped_bytes"] != expected_skipped_bytes:
        fail("output skipped_bytes=%r, expected %d"
             % (qcfg["skipped_bytes"], expected_skipped_bytes))
    if "requires" in qcfg:
        requires = qcfg["requires"]
        if not isinstance(requires, list) or EXPECTED_LOW_CODE not in requires or EXPECTED_HIGH_CODE not in requires:
            fail("output requires=%r, expected %r and %r"
                 % (requires, EXPECTED_LOW_CODE, EXPECTED_HIGH_CODE))

    index, weight_map = sbs.load_index(out_abs, "output")
    for name in weight_map:
        lower = name.lower()
        if "engram" in lower or "ngram" in lower:
            fail("output index contains Engram/ngram tensor: %s" % (name,))
        if name.startswith("mtp.") or ".mtp." in name:
            fail("output index contains MTP tensor despite --exclude-tensors: %s" % (name,))
    out_shards = sorted(set(weight_map.values()))
    listed = sorted(
        entry for entry in os.listdir(out_abs) if entry.endswith(".safetensors")
    )
    if set(listed) != set(out_shards):
        missing = sorted(set(out_shards) - set(listed))
        extra = sorted(set(listed) - set(out_shards))
        fail("output shard file set mismatch (missing=%s extra=%s)"
             % (", ".join(missing[:3]) or "-", ", ".join(extra[:3]) or "-"))

    by_shard = {}
    for name, shard in weight_map.items():
        by_shard.setdefault(shard, set()).add(name)

    out_meta = {}
    seen_names = set()
    out_total = 0
    for shard in out_shards:
        shard_path = os.path.join(out_abs, shard)
        if os.path.islink(shard_path):
            fail("output shard must be a moved regular file, not a symlink: %s" % (shard_path,))
        if not os.path.isfile(shard_path):
            fail("missing output shard: %s" % (shard_path,))
        header = sbs.read_safetensors_header(shard_path)
        indexed = by_shard[shard]
        header_names = set(header)
        if header_names != indexed:
            missing = sorted(indexed - header_names)
            extra = sorted(header_names - indexed)
            fail("output shard %s header/index mismatch (missing=%s extra=%s)"
                 % (shard, ", ".join(missing[:3]) or "-", ", ".join(extra[:3]) or "-"))
        for name in indexed:
            if name in seen_names:
                fail("duplicate output tensor in shards: %s" % (name,))
            seen_names.add(name)
            info = dict(header[name])
            info["shard"] = shard
            out_meta[name] = info
            out_total += info["bytes"]

    metadata = index.get("metadata")
    if isinstance(metadata, dict) and "total_size" in metadata:
        if metadata["total_size"] != out_total:
            fail("output index metadata.total_size=%r, payload=%d"
                 % (metadata["total_size"], out_total))
    expected_out_bytes = (
        _as_int(qcfg.get("output_bytes_written"), "output output_bytes_written")
        if mixed
        else classification["estimated_output_bytes"]
    )
    if out_total != expected_out_bytes:
        fail("output payload=%d bytes, expected %d"
             % (out_total, expected_out_bytes))

    expected_names = set()
    file_cache = {}

    def read_tensor_bytes(info):
        path = info["path"]
        handle = file_cache.get(path)
        if handle is None:
            try:
                handle = open(path, "rb")
            except OSError as exc:
                fail("cannot open %s: %s" % (path, exc))
            file_cache[path] = handle
        try:
            handle.seek(info["payload_start"] + info["start"])
            data = handle.read(info["bytes"])
        except OSError as exc:
            fail("cannot read tensor payload in %s: %s" % (path, exc))
        if len(data) != info["bytes"]:
            fail("truncated tensor payload in %s" % (path,))
        return data

    cid_to_nwords = {cid: nw for cid, nw in _BPW_X100_TO_CODEC.values()}
    cid_to_nwords[23] = 64

    try:
        for name in sorted(classification["quantized"]):
            entry = classification["quantized"][name]
            base = name[:-len(".weight")]
            codes_name = base + ".hi2v6_codes"
            tile_name = base + ".hi2v6_tile_code_id"
            scale_name = base + ".hi2v6_row_scale"
            expected_names.update((codes_name, tile_name, scale_name))
            for out_name in (codes_name, tile_name, scale_name):
                if out_name not in out_meta:
                    fail("output missing tensor for %s: %s" % (name, out_name))
            info = out_meta[tile_name]
            if (info["dtype"] != "U8"
                    or info["shape"] != [entry["rows"] // 16]
                    or info["bytes"] != entry["tile_bytes"]):
                fail("bad hi2v6_tile_code_id for %s: dtype=%s shape=%s bytes=%d"
                     % (name, info["dtype"], info["shape"], info["bytes"]))
            tile_data = read_tensor_bytes(info)
            if not mixed or entry["role"] == "eight" or (bpw_map is not None and name in bpw_map):
                cid, n_words = _expected_tensor_codec(name, entry, bpw_map)
                if any(byte != cid for byte in tile_data):
                    fail("tile_code_id mismatch for %s: expected all codec id %d" % (name, cid))
                code_words = (entry["rows"] // 16) * (entry["cols"] // 16) * n_words
            else:
                # Unmapped tensor under a mixed --bpw-map falls back to low/high (5/6) strips.
                code_words = 0
                n_kt = entry["cols"] // 16
                for byte in tile_data:
                    if byte not in (5, 6):
                        fail("tile_code_id mismatch for unmapped %s: unexpected codec id %d" % (name, byte))
                    code_words += n_kt * cid_to_nwords[byte]
            codes_bytes = code_words * 4
            info = out_meta[codes_name]
            if (info["dtype"] != "I32"
                    or info["shape"] != [code_words]
                    or info["bytes"] != codes_bytes):
                fail("bad hi2v6_codes for %s: dtype=%s shape=%s bytes=%d"
                     % (name, info["dtype"], info["shape"], info["bytes"]))
            info = out_meta[scale_name]
            if (info["dtype"] != "F32"
                    or info["shape"] != [entry["rows"]]
                    or info["bytes"] != entry["row_scale_bytes"]):
                fail("bad hi2v6_row_scale for %s: dtype=%s shape=%s bytes=%d"
                     % (name, info["dtype"], info["shape"], info["bytes"]))

        for name in sorted(classification["raw"]):
            expected_names.add(name)
            if name not in out_meta:
                fail("output missing raw tensor: %s" % (name,))
            src_info = classification["raw"][name]
            out_info = out_meta[name]
            if (sbs.canonical_dtype(out_info["dtype"]) != sbs.canonical_dtype(src_info["dtype"])
                    or out_info["shape"] != src_info["shape"]
                    or out_info["bytes"] != src_info["bytes"]):
                fail("raw tensor mismatch for %s: source=(%s,%s,%d) output=(%s,%s,%d)"
                     % (name, src_info["dtype"], src_info["shape"], src_info["bytes"],
                        out_info["dtype"], out_info["shape"], out_info["bytes"]))
    finally:
        for handle in file_cache.values():
            try:
                handle.close()
            except OSError:
                pass

    if seen_names != expected_names:
        missing = sorted(expected_names - seen_names)
        extra = sorted(seen_names - expected_names)
        fail("output tensor set mismatch (missing=%s extra=%s)"
             % (", ".join(missing[:3]) or "-", ", ".join(extra[:3]) or "-"))

    for name in source_inspect["aux_files"]:
        if name == "config.json":
            continue
        src_path = os.path.join(source_inspect["source"], name)
        out_path = os.path.join(out_abs, name)
        if not os.path.isfile(out_path):
            fail("output missing auxiliary file: %s" % (name,))
        if os.path.getsize(out_path) != os.path.getsize(src_path):
            fail("output auxiliary file size mismatch: %s" % (name,))
    if not any(
        os.path.isfile(os.path.join(out_abs, name))
        for name in ("tokenizer.json", "tokenizer_config.json", "tokenizer.model")
    ):
        fail("output has no tokenizer files")

    return {
        "shards": len(out_shards),
        "quantized_tensors": classification["quantized_tensors"],
        "raw_tensors": classification["raw_tensors"],
        "entries": len(out_meta),
        "payload_bytes": out_total,
        "config": out_cfg,
        "quantization_config": qcfg,
    }


def _print_verified(summary):
    print(
        "verified: shards=%d quantized_tensors=%d raw_tensors=%d entries=%d "
        "payload=%d bytes (%.3f GB); target=2.8 experts=cid5 attn/shared=cid23 "
        "plain8 qad=off (PTQ)"
        % (
            summary["shards"],
            summary["quantized_tensors"],
            summary["raw_tensors"],
            summary["entries"],
            summary["payload_bytes"],
            summary["payload_bytes"] / 1e9,
        )
    )


def _merged_quant_config(worker_infos, source_inspect, classification):
    first = copy.deepcopy(worker_infos[0]["qcfg"])
    mixed = isinstance(first.get("bpw_map"), str) and bool(first["bpw_map"].strip())
    total_q = classification["quantized_tensors"]
    total_weights = classification["total_quant_weights"]
    total_output = classification["estimated_output_bytes"]
    actual_bpw = classification["estimated_actual_bpw"]
    high_frac = classification["estimated_encoded_high_fraction"]
    if mixed:
        weighted = 0.0
        weighted_bytes = 0
        total_output = 0
        for info in worker_infos:
            w = _as_int(info["qcfg"].get("weights"), "worker weights")
            b = _as_float(info["qcfg"].get("actual_encoded_bpw"), "worker actual_encoded_bpw")
            weighted += w * b
            weighted_bytes += w
            total_output += info["payload_bytes"]
        if weighted_bytes <= 0:
            fail("mixed map workers report zero quantized weights")
        actual_bpw = weighted / weighted_bytes
        high_frac = 0.0

    aggregate_fields = (
        "source_bytes_read",
        "source_metadata_bytes_read",
        "source_total_bytes_read",
        "skipped_bytes",
        "skipped_tensors",
        "skipped_shards",
    )
    sums = {}
    for field in aggregate_fields:
        values = [info["qcfg"].get(field) for info in worker_infos]
        if all(value is None for value in values):
            continue
        if any(value is None for value in values):
            fail("worker configs disagree on presence of %s" % (field,))
        total = 0
        for value in values:
            total += _as_int(value, "worker %s" % (field,))
        sums[field] = total

    qcfg = first
    qcfg["quant_method"] = "hi2"
    qcfg["format_version"] = EXPECTED_FORMAT_VERSION
    if not mixed:
        qcfg["low_code"] = EXPECTED_LOW_CODE
        qcfg["high_code"] = EXPECTED_HIGH_CODE
        qcfg["high_frac"] = 0.0
    qcfg["target_bpw"] = EXPECTED_TARGET_BPW
    qcfg["actual_encoded_bpw"] = round(actual_bpw, 9)
    qcfg["actual_bpw"] = round(actual_bpw, 9)
    qcfg["encoded_high_fraction"] = round(high_frac, 9)
    qcfg["quantized_tensors"] = total_q
    qcfg["tensor_count"] = total_q
    qcfg["weights"] = total_weights
    qcfg["qad"] = False
    qcfg.pop("blk_k", None)
    qcfg["exclude_tensors"] = EXPECTED_EXCLUDE
    if "text_only" in qcfg:
        qcfg["text_only"] = False
    if mixed:
        union = []
        for info in worker_infos:
            for code in info["qcfg"].get("requires", []):
                if isinstance(code, str) and code not in union:
                    union.append(code)
        if EXPECTED_HIGH_CODE not in union:
            union.append(EXPECTED_HIGH_CODE)
        qcfg["requires"] = union
    else:
        qcfg["requires"] = [EXPECTED_LOW_CODE, EXPECTED_HIGH_CODE]
    for field, total in sums.items():
        qcfg[field] = total
    qcfg["output_bytes_written"] = total_output

    expected_skipped_shards, expected_skipped_tensors, expected_skipped_bytes = (
        sbs.expected_skipped_stats(
            source_inspect, classification, set(source_inspect["shards"])
        )
    )
    if sums.get("skipped_tensors") != expected_skipped_tensors:
        fail("worker skipped_tensors sum=%r, expected %d"
             % (sums.get("skipped_tensors"), expected_skipped_tensors))
    if sums.get("skipped_shards") != expected_skipped_shards:
        fail("worker skipped_shards sum=%r, expected %d"
             % (sums.get("skipped_shards"), expected_skipped_shards))
    if sums.get("skipped_bytes") != expected_skipped_bytes:
        fail("worker skipped_bytes sum=%r, expected %d"
             % (sums.get("skipped_bytes"), expected_skipped_bytes))
    return qcfg


def merge(args):
    body_source = os.path.abspath(os.path.expanduser(args.body_source))
    split_dir = os.path.abspath(os.path.expanduser(args.split_dir))
    group_output_root = os.path.abspath(os.path.expanduser(args.group_output_root))
    output_abs = os.path.abspath(os.path.expanduser(args.output))

    if not os.path.isdir(group_output_root):
        fail("group output root is not a directory: %s" % (group_output_root,))
    if os.path.lexists(output_abs):
        fail("output path already exists: %s" % (output_abs,))

    source_inspect = sbs.inspect_source(body_source)
    classification = sbs.classify_source(source_inspect["meta"])
    manifest = sbs.verify_split_layout(
        source_inspect, classification, split_dir
    )
    groups = manifest["groups"]
    if manifest.get("groups_count") != len(groups):
        fail("split manifest groups_count=%r, expected %d"
             % (manifest.get("groups_count"), len(groups)))

    worker_infos = []
    for group in groups:
        out_dir = os.path.join(group_output_root, group["name"])
        info = _validate_worker_output(out_dir, group, source_inspect, classification)
        worker_infos.append(info)

    planned = []
    for info in worker_infos:
        for shard in info["shards"]:
            src_path = os.path.join(info["out_dir"], shard)
            planned.append((info["label"], shard, src_path))
    if not planned:
        fail("workers produced no output shards")
    total_shards = len(planned)
    if total_shards > MAX_SHARDS:
        fail("too many output shards: %d" % (total_shards,))
    final_names = [
        "model-%05d-of-%05d.safetensors" % (index + 1, total_shards)
        for index in range(total_shards)
    ]

    merged_qcfg = _merged_quant_config(worker_infos, source_inspect, classification)
    merged_cfg = copy.deepcopy(source_inspect["config"])
    merged_cfg["quantization_config"] = merged_qcfg

    expected_payload = merged_qcfg["output_bytes_written"]
    total_workers_payload = sum(info["payload_bytes"] for info in worker_infos)
    if total_workers_payload != expected_payload:
        fail("worker payload sum=%d, expected %d"
             % (total_workers_payload, expected_payload))
    total_worker_tensors = sum(info["tensor_count"] for info in worker_infos)
    expected_worker_tensors = sum(g["output_tensor_count"] for g in groups)
    if total_worker_tensors != expected_worker_tensors:
        fail("worker tensor entry sum=%d, expected %d"
             % (total_worker_tensors, expected_worker_tensors))

    parent = os.path.dirname(output_abs) or "."
    os.makedirs(parent, exist_ok=True)
    parent_dev = os.stat(parent).st_dev
    for info in worker_infos:
        if os.stat(info["out_dir"]).st_dev != parent_dev:
            fail("group output %s and final output %s are on different filesystems; "
                 "refusing to copy shards" % (info["out_dir"], parent))
    if os.path.lexists(output_abs):
        fail("output appeared before merge: %s" % (output_abs,))

    created = False
    moved_shards = []
    try:
        os.mkdir(output_abs)
        created = True
        for index, (_label, _shard, src_path) in enumerate(planned):
            dst_path = os.path.join(output_abs, final_names[index])
            if os.stat(src_path).st_dev != os.stat(output_abs).st_dev:
                fail("cross-device move would copy shard: %s" % (src_path,))
            if os.path.islink(src_path) or not os.path.isfile(src_path):
                fail("worker shard is not a regular file: %s" % (src_path,))
            os.rename(src_path, dst_path)
            moved_shards.append((dst_path, src_path))

        weight_map = {}
        total_payload = 0
        for shard in final_names:
            shard_path = os.path.join(output_abs, shard)
            header = sbs.read_safetensors_header(shard_path)
            for name, info in header.items():
                if name in weight_map:
                    fail("duplicate tensor after merge: %s" % (name,))
                weight_map[name] = shard
                total_payload += info["bytes"]
        if total_payload != expected_payload:
            fail("merged payload=%d, expected %d" % (total_payload, expected_payload))
        expected_names = _expected_output_names(
            classification, set(source_inspect["meta"])
        )
        if set(weight_map) != expected_names:
            missing = sorted(expected_names - set(weight_map))
            extra = sorted(set(weight_map) - expected_names)
            fail("merged tensor set mismatch (missing=%s extra=%s)"
                 % (", ".join(missing[:3]) or "-", ", ".join(extra[:3]) or "-"))

        index_value = {
            "metadata": {"total_size": total_payload},
            "weight_map": {name: weight_map[name] for name in sorted(weight_map)},
        }
        _write_compact_json(os.path.join(output_abs, sbs.INDEX_NAME), index_value)
        _write_json(os.path.join(output_abs, "config.json"), merged_cfg)

        for name in sbs.AUX_ORDER:
            if name == "config.json":
                continue
            src_path = os.path.join(source_inspect["source"], name)
            if os.path.isfile(src_path):
                shutil.copyfile(src_path, os.path.join(output_abs, name))

        summary = verify_output(output_abs, body_source)
    except Exception:
        # Roll back moved worker shards before removing staging so a post-move
        # metadata/verification failure never destroys encoded payloads.
        for dst_path, src_path in reversed(moved_shards):
            if os.path.exists(dst_path) and not os.path.exists(src_path):
                try:
                    os.rename(dst_path, src_path)
                except OSError:
                    pass
        if created and not any(os.path.exists(dst) for dst, _ in moved_shards):
            shutil.rmtree(output_abs, ignore_errors=True)
        raise

    for info, group in zip(worker_infos, groups):
        print(
            "move-merge: %s shards=%d tensors=%d payload=%d bytes"
            % (
                group["name"],
                len(info["shards"]),
                info["tensor_count"],
                info["payload_bytes"],
            )
        )
    print("move-merge: final shards=%d (renamed in place, no payload copy)" % (total_shards,))
    _print_verified(summary)
    return 0


def parse_args(argv):
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    subparsers = parser.add_subparsers(dest="command")
    subparsers.required = True

    merge_parser = subparsers.add_parser(
        "merge", help="move-merge group outputs and verify the result"
    )
    merge_parser.add_argument("--body-source", "--source", dest="body_source", required=True,
                              help="body-only source view directory")
    merge_parser.add_argument("--split-dir", required=True,
                              help="split directory produced by split_body_source.py")
    merge_parser.add_argument("--group-output-root", required=True,
                              help="directory containing group-000, group-001, ... outputs")
    merge_parser.add_argument("--output", required=True,
                              help="final staging directory to create")

    verify_parser = subparsers.add_parser(
        "verify", help="verify an existing final output against the body source"
    )
    verify_parser.add_argument("--body-source", "--source", dest="body_source", required=True,
                               help="body-only source view directory")
    verify_parser.add_argument("--output", required=True,
                               help="final output directory to verify")
    return parser.parse_args(argv)


def main(argv):
    args = parse_args(argv)
    try:
        if args.command == "merge":
            return merge(args)
        summary = verify_output(args.output, args.body_source)
        _print_verified(summary)
        return 0
    except sbs.SplitError as exc:
        print("merge_parallel_output: error: %s" % (exc,), file=sys.stderr)
        return 1
    except OSError as exc:
        print("merge_parallel_output: error: %s" % (exc,), file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
