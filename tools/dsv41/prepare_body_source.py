#!/usr/bin/env python3
"""Create and verify a body-only source view for DeepSeek-V4.1-Flash-1214.

The source argument is a read-only Hugging Face cache snapshot directory.
This script reads model.safetensors.index.json and the shard headers, drops
Engram/ngram tensors and shards 47/48, writes a filtered
model.safetensors.index.json, and symlinks (default) or copies the remaining
shard files plus config/tokenizer files into the destination directory.
The source snapshot is never modified.

Examples:
  prepare_body_source.py --source /path/to/snapshot --dest /path/to/body
  prepare_body_source.py --source /path/to/snapshot --dest /path/to/body --mode copy
  prepare_body_source.py --source /path/to/snapshot --dest /path/to/body --verify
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

# Engram is isolated in shards 47/48 of the 48-shard DeepSeek-V4.1 snapshot.
EXPLICIT_DROPPED_SHARDS = {
    "model-00047-of-00048.safetensors",
    "model-00048-of-00048.safetensors",
}
_SHARD_NAME_RE = re.compile(r"^model-(\d{5})-of-(\d{5})\.safetensors$")

_AUX_ORDER = (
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

# Byte widths for the dtypes found in Hugging Face safetensors headers.
_DTYPE_BYTES = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "F8_E4M3": 1,
    "F8_E4M3FN": 1,
    "F8_E4M3FNUZ": 1,
    "F8_E5M2": 1,
    "F8_E8M0": 1,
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

_MAX_HEADER_BYTES = 256 * 1024 * 1024


class PrepError(Exception):
    pass


def is_dropped_tensor(name):
    lower = name.lower()
    return "engram" in lower or "ngram" in lower


def is_dropped_shard(shard):
    if shard in EXPLICIT_DROPPED_SHARDS:
        return True
    match = _SHARD_NAME_RE.match(shard)
    if match is None:
        return False
    total = int(match.group(2))
    index = int(match.group(1))
    return total == 48 and index in (47, 48)


def validate_shard_name(shard):
    if not isinstance(shard, str) or not shard:
        raise PrepError("invalid shard name in index: %r" % (shard,))
    if "/" in shard or "\\" in shard or Path(shard).name != shard:
        raise PrepError("shard name must be a plain file name: %r" % (shard,))
    if not shard.endswith(".safetensors"):
        raise PrepError("shard name must end with .safetensors: %r" % (shard,))


def read_safetensors_header(path):
    """Return tensor metadata from a safetensors header without reading payloads."""
    try:
        file_size = os.path.getsize(path)
        if not os.path.isfile(path):
            raise PrepError("not a regular file: %s" % (path,))
        with open(path, "rb") as handle:
            raw_len = handle.read(8)
            if len(raw_len) != 8:
                raise PrepError("truncated safetensors length prefix: %s" % (path,))
            header_len = struct.unpack("<Q", raw_len)[0]
            if header_len == 0 or header_len > _MAX_HEADER_BYTES or header_len > file_size - 8:
                raise PrepError("invalid safetensors header length in %s" % (path,))
            raw_header = handle.read(header_len)
            if len(raw_header) != header_len:
                raise PrepError("truncated safetensors header: %s" % (path,))
    except OSError as exc:
        raise PrepError("cannot read safetensors header %s: %s" % (path, exc))

    try:
        header = json.loads(raw_header.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise PrepError("invalid JSON header in %s: %s" % (path, exc))
    if not isinstance(header, dict):
        raise PrepError("safetensors header is not an object: %s" % (path,))

    payload_start = 8 + header_len
    payload_limit = file_size - payload_start
    tensors = {}
    for name, meta in header.items():
        if name == "__metadata__":
            continue
        if not isinstance(meta, dict):
            raise PrepError("invalid tensor metadata for %s in %s" % (name, path))
        dtype = meta.get("dtype")
        shape = meta.get("shape")
        offsets = meta.get("data_offsets")
        if not isinstance(dtype, str) or not isinstance(shape, list):
            raise PrepError("invalid dtype/shape for %s in %s" % (name, path))
        if not isinstance(offsets, list) or len(offsets) != 2:
            raise PrepError("invalid data_offsets for %s in %s" % (name, path))
        start, end = offsets
        if not isinstance(start, int) or not isinstance(end, int) or start < 0 or end < start:
            raise PrepError("invalid data_offsets for %s in %s" % (name, path))
        if end > payload_limit:
            raise PrepError("tensor payload out of range for %s in %s" % (name, path))
        count = 1
        for dim in shape:
            if not isinstance(dim, int) or dim < 0:
                raise PrepError("invalid shape for %s in %s" % (name, path))
            count *= dim
        dtype_bytes = _DTYPE_BYTES.get(dtype)
        if dtype_bytes is not None and count * dtype_bytes != end - start:
            raise PrepError("tensor byte size mismatch for %s in %s" % (name, path))
        tensors[name] = {
            "dtype": dtype,
            "shape": shape,
            "start": start,
            "end": end,
            "bytes": end - start,
        }
    return tensors


def is_within(child, parent):
    try:
        return os.path.commonpath([str(child), str(parent)]) == str(parent)
    except ValueError:
        return False


def resolve_source(source_arg):
    raw = Path(source_arg).expanduser()
    source_abs = Path(os.path.abspath(str(raw)))
    try:
        resolved = source_abs.resolve(strict=True)
    except OSError as exc:
        raise PrepError("cannot resolve source snapshot %s: %s" % (source_arg, exc))
    if not resolved.is_dir():
        raise PrepError("source snapshot is not a directory: %s" % resolved)
    # Keep the lexical absolute path for symlink targets; validate against the resolved path.
    return source_abs


def protected_roots(source):
    resolved = Path(source).resolve()
    roots = [resolved]
    # .../models--org--repo/snapshots/<rev> -> protect the whole HF hub cache.
    if resolved.parent.name == "snapshots" and resolved.parent.parent.name.startswith("models--"):
        roots.append(resolved.parent.parent.parent)
    return roots


def ensure_not_protected(path, source, label):
    candidate = Path(path).expanduser().resolve(strict=False)
    for root in protected_roots(source):
        if is_within(candidate, root):
            raise PrepError("%s must not be inside the HF cache/source (%s): %s" % (label, root, candidate))
        if is_within(root, candidate):
            raise PrepError("%s must not contain the HF cache/source (%s): %s" % (label, root, candidate))


def load_index(directory, label):
    index_path = Path(directory) / INDEX_NAME
    if not index_path.is_file():
        raise PrepError("missing %s in %s" % (INDEX_NAME, label))
    try:
        with open(index_path, "r", encoding="utf-8") as handle:
            index = json.load(handle)
    except (OSError, ValueError) as exc:
        raise PrepError("invalid JSON in %s: %s" % (index_path, exc))
    if not isinstance(index, dict):
        raise PrepError("index is not a JSON object: %s" % (index_path,))
    weight_map = index.get("weight_map")
    if not isinstance(weight_map, dict) or not weight_map:
        raise PrepError("index has no non-empty weight_map: %s" % (index_path,))
    for name, shard in weight_map.items():
        if not isinstance(name, str) or not name:
            raise PrepError("invalid tensor name in %s" % (index_path,))
        validate_shard_name(shard)
    return index


def filter_index(original):
    weight_map = original["weight_map"]
    kept = {}
    dropped = []
    all_shards = set()
    excluded_shards = set()
    for name, shard in weight_map.items():
        all_shards.add(shard)
        if is_dropped_shard(shard):
            excluded_shards.add(shard)
        if is_dropped_tensor(name) or is_dropped_shard(shard):
            dropped.append(name)
        else:
            kept[name] = shard
    if not kept:
        raise PrepError("filtering removed every tensor from the index")
    return kept, dropped, sorted(all_shards & excluded_shards)


def inspect_source_shards(source, kept):
    by_shard = {}
    for name, shard in kept.items():
        by_shard.setdefault(shard, set()).add(name)

    meta = {}
    shard_info = {}
    total_size = 0
    for shard in sorted(by_shard):
        shard_path = source / shard
        if not shard_path.exists():
            raise PrepError("missing shard: %s (expected at %s)" % (shard, shard_path))
        if not shard_path.is_file():
            raise PrepError("shard is not a regular file: %s" % (shard_path,))
        tensors = read_safetensors_header(shard_path)
        indexed = by_shard[shard]
        header_names = set(tensors)
        missing = sorted(indexed - header_names)
        if missing:
            raise PrepError("shard %s is missing indexed tensor(s): %s" % (shard, ", ".join(missing[:3])))
        extra = sorted(header_names - indexed)
        if extra:
            raise PrepError(
                "shard %s contains tensor(s) absent from the filtered index; "
                "excluded Engram tensors must live in dropped shards: %s"
                % (shard, ", ".join(extra[:3]))
            )
        shard_size = sum(tensors[name]["bytes"] for name in indexed)
        total_size += shard_size
        shard_info[shard] = {
            "tensor_count": len(indexed),
            "payload_bytes": shard_size,
        }
        for name in indexed:
            info = dict(tensors[name])
            info["shard"] = shard
            meta[name] = info
    return meta, shard_info, total_size


def make_filtered_index(original, kept, total_size):
    filtered = {}
    metadata_written = False
    for key, value in original.items():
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
    filtered["weight_map"] = kept
    return filtered


def collect_aux(source):
    if not (source / "config.json").is_file():
        raise PrepError("missing config.json in source snapshot: %s" % source)
    present = []
    for name in _AUX_ORDER:
        if (source / name).is_file():
            present.append(name)
    if not any(name in _TOKENIZER_FILES for name in present):
        raise PrepError(
            "missing tokenizer files in source snapshot (expected tokenizer.json, "
            "tokenizer_config.json, or tokenizer.model)"
        )
    return present


def categorize(meta):
    counts = {"vision": 0, "aligner": 0, "bf16": 0}
    for name, info in meta.items():
        if name.startswith("vision."):
            counts["vision"] += 1
        if name.startswith("aligner."):
            counts["aligner"] += 1
        if info["dtype"] == "BF16":
            counts["bf16"] += 1
    return counts


def write_filtered_index(path, index):
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(index, handle, ensure_ascii=False, separators=(",", ":"))
        handle.write("\n")


def materialize(source_path, dest_path, mode):
    if mode == "symlink":
        try:
            os.symlink(os.path.abspath(str(source_path)), str(dest_path))
        except OSError as exc:
            raise PrepError("failed to symlink %s -> %s: %s" % (dest_path, source_path, exc))
    else:
        try:
            shutil.copyfile(str(source_path), str(dest_path))
        except OSError as exc:
            raise PrepError("failed to copy %s to %s: %s" % (source_path, dest_path, exc))


def verify_view(source_arg, dest_arg):
    dest = Path(dest_arg).expanduser()
    if not dest.is_dir():
        raise PrepError("destination is not a directory: %s" % dest)
    source = resolve_source(source_arg) if source_arg else None
    if source is not None:
        ensure_not_protected(dest, source, "dest")

    index = load_index(dest, "destination")
    weight_map = index["weight_map"]
    by_shard = {}
    for name, shard in weight_map.items():
        if is_dropped_tensor(name):
            raise PrepError("filtered index contains dropped Engram/ngram tensor: %s" % (name,))
        if is_dropped_shard(shard):
            raise PrepError("filtered index references dropped shard: %s" % (shard,))
        by_shard.setdefault(shard, set()).add(name)

    meta = {}
    total_size = 0
    for shard in sorted(by_shard):
        shard_path = dest / shard
        if not shard_path.exists():
            raise PrepError("missing shard in destination: %s" % (shard_path,))
        if not shard_path.is_file():
            raise PrepError("destination shard is not a regular file: %s" % (shard_path,))
        if shard_path.is_symlink():
            target = os.path.realpath(str(shard_path))
            if not os.path.isfile(target):
                raise PrepError("broken shard symlink in destination: %s" % (shard_path,))
            if source is not None:
                expected = os.path.realpath(str(source / shard))
                if target != expected:
                    raise PrepError("shard symlink %s points to %s, expected %s" % (shard, target, expected))
        elif source is not None:
            source_shard = source / shard
            if not source_shard.is_file():
                raise PrepError("source shard missing: %s" % (source_shard,))
            if os.path.getsize(shard_path) != os.path.getsize(source_shard):
                raise PrepError("copied shard size mismatch for %s" % (shard,))

        tensors = read_safetensors_header(shard_path)
        header_names = set(tensors)
        indexed = by_shard[shard]
        if header_names != indexed:
            missing = sorted(indexed - header_names)
            extra = sorted(header_names - indexed)
            raise PrepError(
                "destination shard/index mismatch for %s (missing=%s extra=%s)"
                % (shard, ", ".join(missing[:3]) or "-", ", ".join(extra[:3]) or "-")
            )
        for name in indexed:
            info = dict(tensors[name])
            info["shard"] = shard
            meta[name] = info
            total_size += info["bytes"]

    for entry in sorted(os.listdir(str(dest))):
        if entry.endswith(".safetensors") and entry not in by_shard:
            raise PrepError("unexpected shard file in destination: %s" % (entry,))

    metadata = index.get("metadata")
    if isinstance(metadata, dict) and "total_size" in metadata and metadata["total_size"] != total_size:
        raise PrepError(
            "filtered index metadata.total_size=%r does not match shard payload sum %d"
            % (metadata.get("total_size"), total_size)
        )

    config_path = dest / "config.json"
    if not config_path.is_file():
        raise PrepError("destination is missing config.json")
    try:
        with open(config_path, "r", encoding="utf-8") as handle:
            json.load(handle)
    except (OSError, ValueError) as exc:
        raise PrepError("destination config.json is invalid: %s" % exc)

    aux_found = []
    for name in _AUX_ORDER:
        path = dest / name
        if path.is_symlink() and not path.exists():
            raise PrepError("broken auxiliary symlink: %s" % path)
        if path.is_file():
            aux_found.append(name)
    if not any(name in _TOKENIZER_FILES for name in aux_found):
        raise PrepError("destination is missing tokenizer files")

    if source is not None:
        for name in aux_found:
            source_file = source / name
            if not source_file.is_file():
                raise PrepError("destination auxiliary file not present in source: %s" % name)
            dest_file = dest / name
            if dest_file.is_symlink():
                if os.path.realpath(str(dest_file)) != os.path.realpath(str(source_file)):
                    raise PrepError("auxiliary symlink target mismatch: %s" % name)
            elif os.path.getsize(dest_file) != os.path.getsize(source_file):
                raise PrepError("auxiliary copy size mismatch: %s" % name)

    dropped_tensors = []
    dropped_shards = []
    if source is not None:
        original = load_index(source, "source")
        original_map = original["weight_map"]
        expected_kept = set()
        for name, shard in original_map.items():
            if is_dropped_tensor(name) or is_dropped_shard(shard):
                dropped_tensors.append(name)
            else:
                expected_kept.add(name)
                if weight_map.get(name) != shard:
                    raise PrepError("filtered view changed or dropped non-Engram tensor: %s" % (name,))
        if set(weight_map) != expected_kept:
            extra = sorted(set(weight_map) - expected_kept)
            raise PrepError("filtered view contains unexpected tensor(s): %s" % (", ".join(extra[:3])))
        dropped_shards = sorted({shard for shard in original_map.values() if is_dropped_shard(shard)})

    return {
        "source": str(source) if source is not None else None,
        "dest": str(dest),
        "mode": "symlink" if any((dest / shard).is_symlink() for shard in by_shard) else "copy",
        "shards": sorted(by_shard),
        "shard_count": len(by_shard),
        "tensor_count": len(weight_map),
        "total_size": total_size,
        "aux_files": aux_found,
        "preserved": categorize(meta),
        "dropped_tensors": dropped_tensors,
        "dropped_shards": dropped_shards,
    }


def build_view(source_arg, dest_arg, mode, force):
    source = resolve_source(source_arg)
    dest = Path(dest_arg).expanduser()
    ensure_not_protected(dest, source, "dest")

    original = load_index(source, "source")
    kept, dropped_tensors, excluded_shards = filter_index(original)
    meta, _shard_info, total_size = inspect_source_shards(source, kept)
    aux_files = collect_aux(source)
    filtered = make_filtered_index(original, kept, total_size)

    if dest.exists() or dest.is_symlink():
        if not force:
            try:
                summary = verify_view(source, dest)
            except PrepError as exc:
                raise PrepError(
                    "destination already exists and failed verification (%s); pass --force to rebuild" % (exc,)
                )
            summary["action"] = "already_verified"
            return summary
        if dest.is_symlink():
            raise PrepError("refusing to --force replace symlink destination: %s" % dest)
        try:
            if dest.is_dir():
                shutil.rmtree(dest)
            else:
                dest.unlink()
        except OSError as exc:
            raise PrepError("failed to remove existing destination %s: %s" % (dest, exc))

    parent = dest.parent
    if not parent.exists():
        try:
            parent.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise PrepError("failed to create destination parent %s: %s" % (parent, exc))
    ensure_not_protected(parent / dest.name, source, "dest")

    try:
        tmp_dir = Path(tempfile.mkdtemp(prefix="." + dest.name + ".tmp.", dir=str(parent)))
    except OSError as exc:
        raise PrepError("failed to create temporary directory under %s: %s" % (parent, exc))

    try:
        write_filtered_index(tmp_dir / INDEX_NAME, filtered)
        for shard in sorted(set(kept.values())):
            materialize(source / shard, tmp_dir / shard, mode)
        for name in aux_files:
            materialize(source / name, tmp_dir / name, mode)
        summary = verify_view(source, tmp_dir)
        os.rename(str(tmp_dir), str(dest))
    except Exception:
        shutil.rmtree(str(tmp_dir), ignore_errors=True)
        raise

    summary["dest"] = str(dest)
    summary["mode"] = mode
    summary["shards"] = sorted(set(kept.values()))
    summary["shard_count"] = len(summary["shards"])
    summary["tensor_count"] = len(kept)
    summary["total_size"] = total_size
    summary["aux_files"] = aux_files
    summary["preserved"] = categorize(meta)
    summary["dropped_tensors"] = dropped_tensors
    summary["dropped_shards"] = excluded_shards
    summary["action"] = "built"
    return summary


def print_summary(summary, verified):
    total = summary["total_size"]
    preserved = summary["preserved"]
    status = "verified" if verified else "ready"
    print("body source %s: %s" % (status, summary["dest"]))
    print(
        "  shards=%d tensors=%d payload=%.3f GB (%.3f GiB)"
        % (
            summary["shard_count"],
            summary["tensor_count"],
            total / 1e9,
            total / float(1024 ** 3),
        )
    )
    print(
        "  preserved: vision=%d aligner=%d bf16=%d"
        % (preserved["vision"], preserved["aligner"], preserved["bf16"])
    )
    if summary.get("dropped_tensors") or summary.get("dropped_shards"):
        print(
            "  dropped: tensors=%d shards=%s"
            % (len(summary.get("dropped_tensors", [])), ",".join(summary.get("dropped_shards", [])) or "-")
        )
    print("  aux: %s" % ", ".join(summary["aux_files"]))


def parse_args(argv):
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("paths", nargs="*", metavar="SOURCE DEST", help="optional positional source and destination")
    parser.add_argument("--source", "--snapshot", "-s", dest="source", help="HF cache snapshot directory (read-only)")
    parser.add_argument("--dest", "--output", "-d", dest="dest", help="body source view directory to create/verify")
    parser.add_argument("--mode", choices=("symlink", "copy"), default=None, help="how to materialize shards/aux files")
    parser.add_argument("--symlink", action="store_true", help="shortcut for --mode symlink (default)")
    parser.add_argument("--copy", action="store_true", help="shortcut for --mode copy")
    parser.add_argument("--verify", "--verify-only", dest="verify_only", action="store_true", help="verify only; do not write")
    parser.add_argument("--force", action="store_true", help="replace an existing destination during build")
    parser.add_argument("--report", metavar="PATH", help="write a JSON verification report to PATH")
    args = parser.parse_args(argv)

    source = args.source
    dest = args.dest
    if args.paths:
        if len(args.paths) > 2:
            parser.error("too many positional paths")
        if len(args.paths) == 2:
            if source is not None or dest is not None:
                parser.error("use either positional SOURCE DEST or --source/--dest")
            source, dest = args.paths
        else:
            if source is not None and dest is None:
                dest = args.paths[0]
            elif dest is not None and source is None:
                source = args.paths[0]
            else:
                parser.error("positional paths require SOURCE and DEST")

    if not dest:
        parser.error("destination is required (--dest)")
    if not args.verify_only and not source:
        parser.error("source snapshot is required (--source)")

    if args.symlink and args.copy:
        parser.error("--symlink and --copy are mutually exclusive")
    mode = args.mode
    if args.symlink:
        if mode == "copy":
            parser.error("--symlink conflicts with --mode copy")
        mode = "symlink"
    if args.copy:
        if mode == "symlink":
            parser.error("--copy conflicts with --mode symlink")
        mode = "copy"
    if mode is None:
        mode = "symlink"

    return source, dest, mode, args.verify_only, args.force, args.report


def main(argv):
    source, dest, mode, verify_only, force, report = parse_args(argv)
    try:
        if verify_only:
            summary = verify_view(source, dest)
            summary["action"] = "verified"
            print_summary(summary, verified=True)
        else:
            summary = build_view(source, dest, mode, force)
            print_summary(summary, verified=True)
        if report:
            report_path = Path(report).expanduser()
            if source:
                source_dir = resolve_source(source)
                ensure_not_protected(report_path, source_dir, "report")
            if not report_path.parent.exists():
                report_path.parent.mkdir(parents=True, exist_ok=True)
            with open(report_path, "w", encoding="utf-8") as handle:
                json.dump(summary, handle, indent=2, sort_keys=True)
                handle.write("\n")
    except PrepError as exc:
        print("prepare_body_source: error: %s" % (exc,), file=sys.stderr)
        return 1
    except OSError as exc:
        print("prepare_body_source: error: %s" % (exc,), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
