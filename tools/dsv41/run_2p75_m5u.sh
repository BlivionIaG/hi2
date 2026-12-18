#!/usr/bin/env bash
# Production recipe: DeepSeek-V4.1-Flash-1214 body -> HI2 v6.2 at 2.75 bpw on M5U Metal.
#
# Defaults use the real M5U Hugging Face cache snapshot (shards 1-46 only;
# Engram shards 47/48 are excluded from the snapshot) and write under
# ~/models.  The body source view is symlinked by default (no second ~286 GiB
# shard copy).  The quantizer writes to <output>.partial on the same filesystem
# and the script atomically renames it to <output> only after verification.
#
# Default encode omits MTP (--exclude-tensors '^mtp\.') to match the 197.949 GB
# body layout; pass --keep-mtp to retain MTP as raw copied tensors (+7.933 GB).
# Engram is deferred: it is absent from the cache snapshot and dropped from the
# filtered index by prepare_body_source.py.
#
# Re-running is the resume path: a complete verified output exits 0; an
# unfinished <output>.partial staging directory is removed and re-encoded.
# Use --verify-only to verify the body source and existing output without
# encoding.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

DEFAULT_SNAPSHOT="$HOME/.cache/huggingface/hub/models--deepseek-ai--DeepSeek-V4.1-Flash-1214/snapshots/1589ebaad349c28fa53ee02584ff0b48c1728522"
SNAPSHOT="$DEFAULT_SNAPSHOT"
BODY_SOURCE="$HOME/models/DeepSeek-V4.1-Flash-1214-body-source"
OUTPUT="$HOME/models/DeepSeek-V4.1-Flash-1214-HI2-2.75-M5U"
QUANTIZER="$REPO_ROOT/zig/tools/quantizer/zig-out/bin/hi2-zig"
PYTHON="${PYTHON:-python3}"
SHARD_BYTES="8589934592" # 8 GiB tensor payload budget per output shard
MODE="symlink"
KEEP_MTP=0
VERIFY_ONLY=0
FORCE_SOURCE=0
SKIP_DISK_CHECK=0

die() {
  echo "run_2p75_m5u: error: $*" >&2
  exit 1
}

usage() {
  cat <<EOF
Usage: tools/dsv41/run_2p75_m5u.sh [options]

Build/verify the body-only source view and run HI2 v6.2 quantization:
  routed experts: 2.75 bpw (u24_tri_f1_k2p75_d4, codec id 5), PTQ stage (QAD via qad-dsv41)
  attention/MLA/indexer/compressor + shared expert: plain8 (codec id 23)
  BF16 static tensors + vision/aligner: retained raw
  Engram: deferred (dropped with shards 47/48)
  MTP: omitted by default; use --keep-mtp to retain raw (+7.933 GB)

Defaults (real M5U snapshot and ~/models destinations):
  --snapshot     $DEFAULT_SNAPSHOT
  --body-source  $HOME/models/DeepSeek-V4.1-Flash-1214-body-source
  --output       $HOME/models/DeepSeek-V4.1-Flash-1214-HI2-2.75-M5U
  --quantizer    $REPO_ROOT/zig/tools/quantizer/zig-out/bin/hi2-zig
  --shard-bytes  $SHARD_BYTES
  --mode         symlink

Options:
  --snapshot PATH       HF cache snapshot directory (read-only; never mutated)
  --body-source PATH    body-only source view directory
  --output PATH         final quantized output directory
  --quantizer PATH      hi2-zig binary (build with: cd zig/tools/quantizer && zig build)
  --python PATH         Python 3 interpreter (default: $PYTHON)
  --shard-bytes N       per-shard tensor payload budget in bytes (default 8 GiB)
  --mode symlink|copy   body source materialization mode (default: symlink; do not copy on M5U)
  --keep-mtp            retain MTP tensors as raw copies (default: omit MTP)
  --omit-mtp            explicit default (omit MTP)
  --verify-only         verify body source view and existing output; do not encode
  --resume              accepted for explicit resume invocations (default behavior)
  --force-source        rebuild/verify-replace an existing body source view
  --skip-disk-check     skip the free-space preflight (not recommended)
  -h, --help            show this help

Resume/verify:
  If --output already exists, it is verified; a valid output exits 0 without
  re-encoding.  If <output>.partial exists from an interrupted run, it is
  removed and the encode restarts cleanly.  quantize-model has no tensor-level
  checkpoint/resume and does not write shards until encoding completes.
EOF
}

while [ "$#" -gt 0 ]; do
  case "$1" in
    --snapshot)
      [ "$#" -ge 2 ] || die "missing value for $1"
      SNAPSHOT="$2"
      shift 2
      ;;
    --snapshot=*)
      SNAPSHOT="${1#*=}"
      shift
      ;;
    --body-source)
      [ "$#" -ge 2 ] || die "missing value for $1"
      BODY_SOURCE="$2"
      shift 2
      ;;
    --body-source=*)
      BODY_SOURCE="${1#*=}"
      shift
      ;;
    --output)
      [ "$#" -ge 2 ] || die "missing value for $1"
      OUTPUT="$2"
      shift 2
      ;;
    --output=*)
      OUTPUT="${1#*=}"
      shift
      ;;
    --quantizer)
      [ "$#" -ge 2 ] || die "missing value for $1"
      QUANTIZER="$2"
      shift 2
      ;;
    --quantizer=*)
      QUANTIZER="${1#*=}"
      shift
      ;;
    --python)
      [ "$#" -ge 2 ] || die "missing value for $1"
      PYTHON="$2"
      shift 2
      ;;
    --python=*)
      PYTHON="${1#*=}"
      shift
      ;;
    --shard-bytes)
      [ "$#" -ge 2 ] || die "missing value for $1"
      SHARD_BYTES="$2"
      shift 2
      ;;
    --shard-bytes=*)
      SHARD_BYTES="${1#*=}"
      shift
      ;;
    --mode)
      [ "$#" -ge 2 ] || die "missing value for $1"
      MODE="$2"
      shift 2
      ;;
    --mode=*)
      MODE="${1#*=}"
      shift
      ;;
    --keep-mtp)
      KEEP_MTP=1
      shift
      ;;
    --omit-mtp)
      KEEP_MTP=0
      shift
      ;;
    --verify-only|--verify)
      VERIFY_ONLY=1
      shift
      ;;
    --resume)
      shift
      ;;
    --force-source)
      FORCE_SOURCE=1
      shift
      ;;
    --skip-disk-check)
      SKIP_DISK_CHECK=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      die "unknown option: $1 (use --help)"
      ;;
  esac
done

make_abs() {
  case "$1" in
    /*) printf '%s\n' "$1" ;;
    *) printf '%s\n' "$PWD/$1" ;;
  esac
}

SNAPSHOT="$(make_abs "$SNAPSHOT")"
BODY_SOURCE="$(make_abs "$BODY_SOURCE")"
OUTPUT="$(make_abs "$OUTPUT")"
QUANTIZER="$(make_abs "$QUANTIZER")"

case "$MODE" in
  symlink|copy) ;;
  *) die "--mode must be symlink or copy (got: $MODE)" ;;
esac
case "$SHARD_BYTES" in
  ''|*[!0-9]*) die "--shard-bytes must be a positive integer (got: $SHARD_BYTES)" ;;
esac
if [ "$SHARD_BYTES" -le 0 ]; then
  die "--shard-bytes must be positive"
fi

[ -f "$SCRIPT_DIR/prepare_body_source.py" ] || die "missing helper: $SCRIPT_DIR/prepare_body_source.py"
[ -d "$SNAPSHOT" ] || die "snapshot directory not found: $SNAPSHOT"
[ -f "$SNAPSHOT/model.safetensors.index.json" ] || die "missing model.safetensors.index.json in $SNAPSHOT"
case "$BODY_SOURCE" in
  "$SNAPSHOT"|"$SNAPSHOT"/*) die "body source must not be inside the HF cache snapshot: $BODY_SOURCE" ;;
esac
case "$OUTPUT" in
  "$SNAPSHOT"|"$SNAPSHOT"/*) die "output must not be inside the HF cache snapshot: $OUTPUT" ;;
  "$BODY_SOURCE"|"$BODY_SOURCE"/*) die "output must not be inside the body source view: $OUTPUT" ;;
esac
"$PYTHON" - "$SNAPSHOT" "$BODY_SOURCE" "$OUTPUT" <<'PY'
import os
import sys


def within(child, parent):
    try:
        return os.path.commonpath([child, parent]) == parent
    except ValueError:
        return False


snapshot = os.path.realpath(sys.argv[1])
roots = [snapshot]
if (os.path.basename(os.path.dirname(snapshot)) == "snapshots"
        and os.path.basename(os.path.dirname(os.path.dirname(snapshot))).startswith("models--")):
    roots.append(os.path.dirname(os.path.dirname(os.path.dirname(snapshot))))
body_source = os.path.realpath(sys.argv[2])
output = os.path.realpath(sys.argv[3])
for label, path in (("body source", body_source), ("output", output)):
    for root in roots:
        if within(path, root):
            sys.stderr.write(
                "run_2p75_m5u: error: %s must not be inside the HF cache/source (%s): %s\n"
                % (label, root, path)
            )
            sys.exit(1)
if within(output, body_source):
    sys.stderr.write("run_2p75_m5u: error: output must not be inside the body source view: %s\n" % output)
    sys.exit(1)
PY
if [ "$MODE" = "copy" ]; then
  echo "run_2p75_m5u: warning: --mode copy duplicates the full shard set; use symlink on M5U" >&2
fi

# Inline estimator/verifier. It mirrors cliMXSkipName / isEightBitRole in
# zig/tools/quantizer/main.zig and the safetensors fields produced by
# quantize-model at --target-bpw 2.75 --qad 0 --allow-nonproduction --blk-k 0.
# This script is the PTQ stage; run qad-dsv41 on the result for production QAD.
python_model() {
  local mode="$1"
  local target="$2"
  local keep_mtp="$3"
  "$PYTHON" - "$mode" "$BODY_SOURCE" "$target" "$keep_mtp" <<'PY'
import json
import os
import struct
import sys

mode = sys.argv[1]
body_source = sys.argv[2]
target = sys.argv[3]
keep_mtp = sys.argv[4] == "1"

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
SCALE_SUFFIXES = (".scale", ".weight_scale", ".weight_scale_inv", ".scale_inv", ".scales")
AUX_NAMES = (
    "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
    "chat_template.jinja", "chat_template.json", "tokenizer.model",
    "generation_config.json",
)


def fail(msg):
    sys.stderr.write("run_2p75_m5u: error: %s\n" % (msg,))
    sys.exit(1)


def read_header(path):
    if not os.path.isfile(path):
        fail("missing file: %s" % path)
    size = os.path.getsize(path)
    try:
        with open(path, "rb") as f:
            raw = f.read(8)
            if len(raw) != 8:
                fail("truncated safetensors file: %s" % path)
            hlen = struct.unpack("<Q", raw)[0]
            if hlen == 0 or hlen > size - 8 or hlen > 256 * 1024 * 1024:
                fail("invalid safetensors header length: %s" % path)
            hdr_raw = f.read(hlen)
            if len(hdr_raw) != hlen:
                fail("truncated safetensors header: %s" % path)
    except OSError as exc:
        fail("cannot read %s: %s" % (path, exc))
    try:
        hdr = json.loads(hdr_raw.decode("utf-8"))
    except Exception as exc:
        fail("invalid safetensors JSON header %s: %s" % (path, exc))
    if not isinstance(hdr, dict):
        fail("safetensors header is not an object: %s" % path)
    pstart = 8 + hlen
    payload_limit = size - pstart
    tensors = {}
    for name, meta in hdr.items():
        if name == "__metadata__":
            continue
        if not isinstance(meta, dict):
            fail("bad tensor metadata %s in %s" % (name, path))
        dtype = meta.get("dtype")
        shape = meta.get("shape")
        offs = meta.get("data_offsets")
        if (not isinstance(dtype, str) or not isinstance(shape, list)
                or not isinstance(offs, list) or len(offs) != 2):
            fail("bad tensor entry %s in %s" % (name, path))
        start, end = offs
        if (not isinstance(start, int) or not isinstance(end, int)
                or start < 0 or end < start or end > payload_limit):
            fail("bad data offsets for %s in %s" % (name, path))
        tensors[name] = (dtype, shape, start, end, path, pstart)
    return tensors


def load_index(directory):
    path = os.path.join(directory, "model.safetensors.index.json")
    if not os.path.isfile(path):
        fail("missing index: %s" % path)
    try:
        with open(path, "r", encoding="utf-8") as f:
            index = json.load(f)
    except Exception as exc:
        fail("invalid index JSON %s: %s" % (path, exc))
    if (not isinstance(index, dict) or not isinstance(index.get("weight_map"), dict)
            or not index["weight_map"]):
        fail("invalid weight_map in %s" % path)
    return index


def validate_shard(shard):
    if (not isinstance(shard, str) or not shard
            or os.path.basename(shard) != shard
            or not shard.endswith(".safetensors")):
        fail("unsafe shard name in index: %r" % (shard,))


def canonical_dtype(dtype):
    if dtype.startswith("F8_E4M3"):
        return "F8_E4M3"
    if dtype.startswith("F8_E8M0"):
        return "F8_E8M0"
    if dtype in ("F8_E5M2", "F8_E5M2FNUZ"):
        return "F8_E5M2"
    return dtype


def load_tensor_meta(directory, index, label):
    by_shard = {}
    for name, shard in index["weight_map"].items():
        validate_shard(shard)
        by_shard.setdefault(shard, set()).add(name)
    meta = {}
    for shard in sorted(by_shard):
        tensors = read_header(os.path.join(directory, shard))
        indexed = by_shard[shard]
        header_names = set(tensors)
        if header_names != indexed:
            missing = sorted(indexed - header_names)
            extra = sorted(header_names - indexed)
            fail("%s shard/index mismatch for %s (missing=%s extra=%s)"
                 % (label, shard, ", ".join(missing[:3]) or "-", ", ".join(extra[:3]) or "-"))
        for name in indexed:
            if name in meta:
                fail("duplicate tensor in %s: %s" % (label, name))
            meta[name] = tensors[name]
    return meta


def skip_name(name):
    if any(needle in name for needle in SKIP_SUBSTRINGS):
        return True
    return any(name.startswith(prefix) for prefix in SKIP_PREFIXES)


def is_eight_bit(name):
    return any(needle in name for needle in EIGHT_SUBSTRINGS)


def quant_layout(rows, cols, role):
    n_words = 64 if role == "eight" else 22
    code_words = (rows // 16) * (cols // 16) * n_words
    return code_words, code_words * 4, rows // 16, rows * 4


src_index = load_index(body_source)
src_meta = load_tensor_meta(body_source, src_index, "source")
for name in src_meta:
    lower = name.lower()
    if "engram" in lower or "ngram" in lower:
        fail("Engram/ngram tensor leaked into body source: %s" % name)
    if src_meta[name][0] == "F8_E5M2":
        fail("unsupported F8_E5M2 tensor in body source: %s" % name)

omitted_mtp = 0
if not keep_mtp:
    kept_meta = {}
    for name, meta in src_meta.items():
        if name.startswith("mtp."):
            omitted_mtp += 1
        else:
            kept_meta[name] = meta
    src_meta = kept_meta


def scale_companions(name):
    if not name.endswith(".weight"):
        return []
    base = name[:-len(".weight")]
    return [base + suffix for suffix in SCALE_SUFFIXES if (base + suffix) in src_meta]


quantized = {}
consumed = set()
for name in sorted(src_meta):
    if not name.endswith(".weight"):
        continue
    dtype, shape, start, end, path, pstart = src_meta[name]
    if dtype in ("F8_E4M3", "F8_E4M3FN", "I8", "U8"):
        if skip_name(name):
            continue
        if len(shape) != 2:
            fail("packed weight is not 2D: %s" % name)
        companions = scale_companions(name)
        if not companions:
            fail("missing scale companion for packed weight: %s" % name)
        if len(companions) > 1:
            fail("multiple scale companions for packed weight %s: %s"
                 % (name, ",".join(companions)))
        if dtype.startswith("F8_E4M3"):
            rows, cols = shape[0], shape[1]
        else:
            rows, cols = shape[0], shape[1] * 2
        if rows % 16 != 0 or cols % 128 != 0:
            fail("packed weight %s has non-quantizable decoded shape [%d,%d]"
                 % (name, rows, cols))
        role = "expert" if ".ffn.experts." in name else ("eight" if is_eight_bit(name) else "other")
        quantized[name] = (rows, cols, role)
        consumed.add(name)
        consumed.add(companions[0])
    elif dtype in ("BF16", "F16", "F32"):
        if skip_name(name) or len(shape) != 2:
            continue
        rows, cols = shape[0], shape[1]
        if rows % 16 != 0 or cols % 128 != 0:
            continue
        role = "expert" if ".ffn.experts." in name else ("eight" if is_eight_bit(name) else "other")
        quantized[name] = (rows, cols, role)
        consumed.add(name)
    elif dtype == "F8_E8M0":
        fail("unsupported F8_E8M0 weight tensor: %s" % name)

raw_expected = {name: meta for name, meta in src_meta.items() if name not in consumed}

expected_payload = 0
total_quant_weights = 0
total_code_words = 0
high_weight = 0
for name, (rows, cols, role) in quantized.items():
    code_words, codes_bytes, tile_bytes, row_bytes = quant_layout(rows, cols, role)
    expected_payload += codes_bytes + tile_bytes + row_bytes
    total_quant_weights += rows * cols
    total_code_words += code_words
    if role == "eight":
        high_weight += rows * cols
for name, meta in raw_expected.items():
    expected_payload += meta[3] - meta[2]

if total_quant_weights == 0:
    fail("no quantizable weights found in body source")
expected_bpw = total_code_words * 32.0 / total_quant_weights
expected_high_frac = high_weight / float(total_quant_weights)

if mode == "estimate":
    sys.stderr.write(
        "estimate: source_tensors=%d quantized=%d raw=%d omitted_mtp=%d payload=%d bytes (%.3f GB)\n"
        % (len(src_meta), len(quantized), len(raw_expected), omitted_mtp,
           expected_payload, expected_payload / 1e9)
    )
    print(expected_payload)
    sys.exit(0)

if mode != "verify":
    fail("unknown helper mode: %s" % mode)

try:
    with open(os.path.join(body_source, "config.json"), "r", encoding="utf-8") as f:
        src_cfg = json.load(f)
except Exception as exc:
    fail("cannot read body source config.json: %s" % exc)
try:
    with open(os.path.join(target, "config.json"), "r", encoding="utf-8") as f:
        out_cfg = json.load(f)
except Exception as exc:
    fail("cannot read output config.json in %s: %s" % (target, exc))

qcfg = out_cfg.get("quantization_config")
if not isinstance(qcfg, dict):
    fail("output config.json has no quantization_config")
if qcfg.get("quant_method") != "hi2":
    fail("output quant_method=%r, expected 'hi2'" % (qcfg.get("quant_method"),))
if qcfg.get("qad") is not False:
    fail("PTQ output quantization_config.qad must be false")
if qcfg.get("low_code") != "u24_tri_f1_k2p75_d4":
    fail("output low_code=%r, expected u24_tri_f1_k2p75_d4" % (qcfg.get("low_code"),))
if qcfg.get("high_code") != "plain8":
    fail("output high_code=%r, expected plain8" % (qcfg.get("high_code"),))
try:
    target_bpw_value = float(qcfg.get("target_bpw"))
    high_frac_value = float(qcfg.get("high_frac"))
    actual_bpw_value = float(qcfg.get("actual_encoded_bpw"))
    encoded_high_frac_value = float(qcfg.get("encoded_high_fraction"))
except (TypeError, ValueError):
    fail("output quantization_config has non-numeric rate fields")
if abs(target_bpw_value - 2.75) > 1e-9:
    fail("output target_bpw=%r, expected 2.75" % (target_bpw_value,))
if abs(high_frac_value) > 1e-9:
    fail("output high_frac=%r, expected 0.0" % (high_frac_value,))
if abs(actual_bpw_value - expected_bpw) > 1e-5:
    fail("output actual_encoded_bpw=%.9f, expected %.9f" % (actual_bpw_value, expected_bpw))
if abs(encoded_high_frac_value - expected_high_frac) > 1e-5:
    fail("output encoded_high_fraction=%.9f, expected %.9f"
         % (encoded_high_frac_value, expected_high_frac))
if qcfg.get("quantized_tensors") != len(quantized):
    fail("output quantized_tensors=%r, expected %d"
         % (qcfg.get("quantized_tensors"), len(quantized)))
if qcfg.get("weights") != total_quant_weights:
    fail("output weights=%r, expected %d" % (qcfg.get("weights"), total_quant_weights))
blk_k = qcfg.get("blk_k", 0)
if blk_k not in (None, 0):
    fail("output blk_k=%r, expected 0 at 2.75 bpw" % (blk_k,))
if not keep_mtp:
    if qcfg.get("exclude_tensors") != "^mtp\\.":
        fail("output exclude_tensors=%r, expected '^mtp\\.'" % (qcfg.get("exclude_tensors"),))
    if "output_bytes_written" in qcfg and qcfg["output_bytes_written"] != expected_payload:
        fail("output output_bytes_written=%r, expected %d"
             % (qcfg["output_bytes_written"], expected_payload))
if isinstance(src_cfg, dict) and "vision_config" in src_cfg:
    if out_cfg.get("vision_config") != src_cfg["vision_config"]:
        fail("output vision_config was not preserved from body source config")

src_aux = [name for name in AUX_NAMES if os.path.isfile(os.path.join(body_source, name))]
if not any(name in ("tokenizer.json", "tokenizer_config.json", "tokenizer.model") for name in src_aux):
    fail("body source has no tokenizer files")
for name in src_aux:
    out_path = os.path.join(target, name)
    if not os.path.isfile(out_path):
        fail("output missing auxiliary file: %s" % name)
    if os.path.getsize(out_path) != os.path.getsize(os.path.join(body_source, name)):
        fail("output auxiliary file size mismatch: %s" % name)

out_index = load_index(target)
for name, shard in out_index["weight_map"].items():
    validate_shard(shard)
    lower = name.lower()
    if "engram" in lower or "ngram" in lower:
        fail("output index contains Engram/ngram tensor: %s" % name)
    if not keep_mtp and (name.startswith("mtp.") or ".mtp." in name):
        fail("output index contains MTP tensor despite --omit-mtp: %s" % name)
out_shards = set(out_index["weight_map"].values())
for entry in sorted(os.listdir(target)):
    if entry.endswith(".safetensors") and entry not in out_shards:
        fail("unexpected output shard not referenced by index: %s" % entry)

out_meta = load_tensor_meta(target, out_index, "output")
out_total = sum(meta[3] - meta[2] for meta in out_meta.values())
if out_total != expected_payload:
    fail("output payload=%d bytes, expected %d" % (out_total, expected_payload))
index_meta = out_index.get("metadata")
if isinstance(index_meta, dict) and "total_size" in index_meta and index_meta["total_size"] != out_total:
    fail("output index metadata.total_size=%r, payload=%d" % (index_meta["total_size"], out_total))

file_cache = {}


def read_tensor_bytes(meta):
    dtype, shape, start, end, path, pstart = meta
    handle = file_cache.get(path)
    if handle is None:
        try:
            handle = open(path, "rb")
        except OSError as exc:
            fail("cannot open %s: %s" % (path, exc))
        file_cache[path] = handle
    try:
        handle.seek(pstart + start)
        data = handle.read(end - start)
    except OSError as exc:
        fail("cannot read tensor payload in %s: %s" % (path, exc))
    if len(data) != end - start:
        fail("truncated tensor payload in %s" % path)
    return data


expected_names = set()
for name in sorted(quantized):
    rows, cols, role = quantized[name]
    base = name[:-len(".weight")]
    cid = 23 if role == "eight" else 5
    code_words, codes_bytes, tile_bytes, row_scale_bytes = quant_layout(rows, cols, role)
    codes_name = base + ".hi2v6_codes"
    tile_name = base + ".hi2v6_tile_code_id"
    scale_name = base + ".hi2v6_row_scale"
    expected_names.update((codes_name, tile_name, scale_name))
    for out_name in (codes_name, tile_name, scale_name):
        if out_name not in out_meta:
            fail("output missing tensor for %s: %s" % (name, out_name))

    out_dtype, out_shape, out_start, out_end, out_path, out_pstart = out_meta[codes_name]
    if (out_dtype != "I32" or out_shape != [code_words]
            or out_end - out_start != codes_bytes):
        fail("bad hi2v6_codes for %s: dtype=%s shape=%s bytes=%d"
             % (name, out_dtype, out_shape, out_end - out_start))
    out_dtype, out_shape, out_start, out_end, out_path, out_pstart = out_meta[tile_name]
    if (out_dtype != "U8" or out_shape != [rows // 16]
            or out_end - out_start != tile_bytes):
        fail("bad hi2v6_tile_code_id for %s: dtype=%s shape=%s bytes=%d"
             % (name, out_dtype, out_shape, out_end - out_start))
    tile_data = read_tensor_bytes(out_meta[tile_name])
    if any(byte != cid for byte in tile_data):
        fail("tile_code_id mismatch for %s: expected all codec id %d" % (name, cid))
    out_dtype, out_shape, out_start, out_end, out_path, out_pstart = out_meta[scale_name]
    if (out_dtype != "F32" or out_shape != [rows]
            or out_end - out_start != row_scale_bytes):
        fail("bad hi2v6_row_scale for %s: dtype=%s shape=%s bytes=%d"
             % (name, out_dtype, out_shape, out_end - out_start))

for name in sorted(raw_expected):
    expected_names.add(name)
    if name not in out_meta:
        fail("output missing raw tensor: %s" % name)
    src_dtype, src_shape, src_start, src_end, src_path, src_pstart = raw_expected[name]
    out_dtype, out_shape, out_start, out_end, out_path, out_pstart = out_meta[name]
    if (canonical_dtype(out_dtype) != canonical_dtype(src_dtype)
            or out_shape != src_shape
            or out_end - out_start != src_end - src_start):
        fail("raw tensor mismatch for %s: source=(%s,%s,%d) output=(%s,%s,%d)"
             % (name, src_dtype, src_shape, src_end - src_start,
                out_dtype, out_shape, out_end - out_start))

if set(out_meta) != expected_names:
    missing = sorted(expected_names - set(out_meta))
    extra = sorted(set(out_meta) - expected_names)
    fail("output tensor set mismatch (missing=%s extra=%s)"
         % (", ".join(missing[:3]) or "-", ", ".join(extra[:3]) or "-"))

print("verified: shards=%d quantized_tensors=%d raw_tensors=%d entries=%d payload=%d bytes (%.3f GB); target=2.75 experts=cid5 attn/shared=cid23 plain8 qad=off (PTQ)"
      % (len(out_shards), len(quantized), len(raw_expected), len(out_meta),
         expected_payload, expected_payload / 1e9))
PY
}

# Step 1: build or verify the body-only source view.
if [ "$VERIFY_ONLY" -eq 1 ]; then
  [ -d "$BODY_SOURCE" ] || die "body source view missing: $BODY_SOURCE (run without --verify-only first)"
  if ! PYTHONDONTWRITEBYTECODE=1 "$PYTHON" "$SCRIPT_DIR/prepare_body_source.py" \
      --source "$SNAPSHOT" --dest "$BODY_SOURCE" --verify; then
    die "body source verification failed: $BODY_SOURCE"
  fi
else
  if [ "$FORCE_SOURCE" -eq 1 ]; then
    if ! PYTHONDONTWRITEBYTECODE=1 "$PYTHON" "$SCRIPT_DIR/prepare_body_source.py" \
        --source "$SNAPSHOT" --dest "$BODY_SOURCE" --mode "$MODE" --force; then
      die "body source preparation failed"
    fi
  else
    if ! PYTHONDONTWRITEBYTECODE=1 "$PYTHON" "$SCRIPT_DIR/prepare_body_source.py" \
        --source "$SNAPSHOT" --dest "$BODY_SOURCE" --mode "$MODE"; then
      die "body source preparation failed"
    fi
  fi
fi

# Step 2: resume/verify an existing final output before any preflight that needs free space.
if [ -e "$OUTPUT" ] || [ -L "$OUTPUT" ]; then
  if [ ! -d "$OUTPUT" ]; then
    die "output path exists and is not a directory: $OUTPUT"
  fi
  if python_model verify "$OUTPUT" "$KEEP_MTP"; then
    echo "resume: output already complete and verified: $OUTPUT"
    exit 0
  fi
  if [ "$VERIFY_ONLY" -eq 1 ]; then
    die "output verification failed: $OUTPUT"
  fi
  die "existing output failed verification; move it away before retrying: $OUTPUT"
fi
if [ "$VERIFY_ONLY" -eq 1 ]; then
  die "output directory is missing: $OUTPUT"
fi

# Step 3: preflight for the encoding phase.
[ -x "$QUANTIZER" ] || die "quantizer binary missing or not executable: $QUANTIZER (build: cd $REPO_ROOT/zig/tools/quantizer && zig build)"
MSL_DIR="$REPO_ROOT/zig/kernels/metal/quant"
MSL_275="$MSL_DIR/viterbi_u24_f1_k2p75.metal"
MSL_GENERIC="$MSL_DIR/viterbi_u24_generic.metal"
MSL_PREPROCESS="$MSL_DIR/preprocess_rows.metal"
[ -f "$MSL_275" ] || die "missing Metal shader: $MSL_275"
[ -f "$MSL_GENERIC" ] || die "missing Metal shader: $MSL_GENERIC"
[ -f "$MSL_PREPROCESS" ] || die "missing Metal shader: $MSL_PREPROCESS"

EST_BYTES="$(python_model estimate "$OUTPUT" "$KEEP_MTP")" || exit 1
case "$EST_BYTES" in
  ''|*[!0-9]*) die "estimate helper returned invalid byte count: $EST_BYTES" ;;
esac

OUTPUT_PARENT="$(dirname "$OUTPUT")"
if [ ! -d "$OUTPUT_PARENT" ]; then
  mkdir -p "$OUTPUT_PARENT"
fi
AVAIL_KB="$(df -Pk "$OUTPUT_PARENT" | awk 'NR==2 {print $4}')"
case "$AVAIL_KB" in
  ''|*[!0-9]*) die "cannot determine free space on $OUTPUT_PARENT" ;;
esac
AVAIL_BYTES=$((AVAIL_KB * 1024))
MARGIN=$((EST_BYTES / 20))
MIN_MARGIN=$((1024 * 1024 * 1024))
if [ "$MARGIN" -lt "$MIN_MARGIN" ]; then
  MARGIN="$MIN_MARGIN"
fi
REQUIRED_BYTES=$((EST_BYTES + MARGIN))
echo "preflight: expected output payload=$((EST_BYTES / 1000000)) MB (${EST_BYTES} bytes), free=$((AVAIL_BYTES / 1048576)) MiB, required=$((REQUIRED_BYTES / 1048576)) MiB"
if [ "$AVAIL_BYTES" -lt "$REQUIRED_BYTES" ]; then
  if [ "$SKIP_DISK_CHECK" -eq 1 ]; then
    echo "run_2p75_m5u: warning: free space is below the safety margin; continuing because --skip-disk-check was set" >&2
  else
    die "insufficient free space on $OUTPUT_PARENT: need ${REQUIRED_BYTES} bytes (output + margin), have ${AVAIL_BYTES}"
  fi
fi

if [ "$(uname -s)" = "Darwin" ]; then
  MEM_BYTES="$(sysctl -n hw.memsize 2>/dev/null || true)"
  case "$MEM_BYTES" in
    ''|*[!0-9]*) MEM_BYTES=0 ;;
  esac
  if [ "$MEM_BYTES" -gt 0 ] && [ $((EST_BYTES * 10)) -gt $((MEM_BYTES * 7)) ]; then
    echo "preflight warning: expected output $((EST_BYTES / 1000000000)) GB exceeds 70% of physical RAM $((MEM_BYTES / 1073741824)) GiB; quantize-model buffers encoded fields in memory and may OOM/swap (no final output is published on failure)" >&2
  fi
fi

# Step 4: encode into <output>.partial, verify it, then rename atomically (no 198 GB copy).
STAGING="${OUTPUT}.partial"
STAGING_ACTIVE=0
cleanup_staging() {
  if [ "$STAGING_ACTIVE" -eq 1 ] && [ -e "$STAGING" ]; then
    rm -rf -- "$STAGING" || true
  fi
}
trap cleanup_staging EXIT

if [ -e "$STAGING" ] || [ -L "$STAGING" ]; then
  if [ -L "$STAGING" ] || [ ! -d "$STAGING" ]; then
    die "staging path exists and is not a directory: $STAGING"
  fi
  echo "resume: removing unfinished staging directory: $STAGING"
  rm -rf -- "$STAGING"
fi

export HI2_METAL=1
export HI2_METAL_MSL="$MSL_275"
export HI2_METAL_PREPROCESS_MSL="$MSL_PREPROCESS"

echo "encode: starting PTQ quantize-model (--target-bpw 2.75 --qad 0; run qad-dsv41 afterwards)"
STAGING_ACTIVE=1
(
  cd "$REPO_ROOT/zig/tools/quantizer"
  if [ "$KEEP_MTP" -eq 0 ]; then
    "$QUANTIZER" quantize-model \
      "$BODY_SOURCE" "$BODY_SOURCE/config.json" \
      "$STAGING" "$STAGING/config.json" \
      --format v6.2 --target-bpw 2.75 --qad 0 --allow-nonproduction --blk-k 0 \
      --eight-bit-roles --shard-bytes "$SHARD_BYTES" --exclude-tensors '^mtp\.'
  else
    "$QUANTIZER" quantize-model \
      "$BODY_SOURCE" "$BODY_SOURCE/config.json" \
      "$STAGING" "$STAGING/config.json" \
      --format v6.2 --target-bpw 2.75 --qad 0 --allow-nonproduction --blk-k 0 \
      --eight-bit-roles --shard-bytes "$SHARD_BYTES"
  fi
) || die "quantize-model failed; staging is removed by trap"

# Tokenizer/chat template are tiny; copy them so the output is self-contained.
for name in tokenizer.json tokenizer_config.json special_tokens_map.json chat_template.jinja chat_template.json tokenizer.model generation_config.json; do
  if [ -f "$BODY_SOURCE/$name" ]; then
    cp -f "$BODY_SOURCE/$name" "$STAGING/$name"
  fi
done

python_model verify "$STAGING" "$KEEP_MTP" || die "staging verification failed: $STAGING"

if [ -e "$OUTPUT" ] || [ -L "$OUTPUT" ]; then
  die "output appeared during encode; refusing to overwrite: $OUTPUT"
fi
mv "$STAGING" "$OUTPUT"
STAGING_ACTIVE=0
echo "complete: verified body-only HI2 v6.2 2.75 bpw output at $OUTPUT"
