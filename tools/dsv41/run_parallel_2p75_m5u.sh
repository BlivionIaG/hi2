#!/usr/bin/env bash
# Parallel production recipe: DeepSeek-V4.1-Flash-1214 body -> HI2 v6.2 at
# 2.75 bpw on M5U Metal, split across N independent quantize-model workers.
#
# The filtered body source index is split by whole source shards (shard-atomic:
# quantize-model's SourceReader requires every shard in an index to match the
# shard header tensor set exactly).  Each group directory symlinks all original
# shards plus config/tokenizer files and carries its own filtered index.  N
# quantize-model processes run concurrently with the production flags
# (--format v6.2 --target-bpw 2.75 --qad 0 --allow-nonproduction --blk-k 0 --eight-bit-roles
# --exclude-tensors '^mtp\.') into group staging directories.
#
# Merge moves each group's output safetensors into the final staging directory
# with rename(2) (same filesystem, no payload copy), writes one merged
# model.safetensors.index.json and config.json, copies tokenizer/chat-template
# files, verifies every tensor exactly once, then atomically renames
# <output>.partial to <output>.  On any failure the trap removes staging and
# work directories; a complete verified output is the resume no-op.
#
# Default output is distinct from the single-process recipe output so a running
# run_2p75_m5u.sh is never disturbed.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

DEFAULT_SNAPSHOT="$HOME/.cache/huggingface/hub/models--deepseek-ai--DeepSeek-V4.1-Flash-1214/snapshots/1589ebaad349c28fa53ee02584ff0b48c1728522"
SNAPSHOT="$DEFAULT_SNAPSHOT"
BODY_SOURCE="$HOME/models/DeepSeek-V4.1-Flash-1214-body-source"
OUTPUT="$HOME/models/DeepSeek-V4.1-Flash-1214-HI2-2.75-M5U-parallel"
QUANTIZER="$REPO_ROOT/zig/tools/quantizer/zig-out/bin/hi2-zig"
PYTHON="${PYTHON:-python3}"
SHARD_BYTES="8589934592" # 8 GiB tensor payload budget per output shard
BPW_MAP=""
WORKERS=4
MAX_CONCURRENT=0
PLAIN8_AMAX_SCALE=0
TARGET_BPW="${TARGET_BPW:-2.75}"
METAL_WORKERS="${METAL_WORKERS:-4}"
MODE="symlink"
VERIFY_ONLY=0
FORCE_SOURCE=0
SKIP_DISK_CHECK=0

die() {
  echo "run_parallel_2p75_m5u: error: $*" >&2
  exit 1
}

usage() {
  cat <<EOF
Usage: tools/dsv41/run_parallel_2p75_m5u.sh [options]

Split the body-only source by shard groups and run N concurrent HI2 v6.2
2.75 bpw quantize-model workers on M5U Metal, then move-merge and verify:
  routed experts: 2.75 bpw (u24_tri_f1_k2p75_d4, codec id 5), PTQ stage (QAD via qad-dsv41)
  attention/MLA/indexer/compressor + shared expert: plain8 (codec id 23)
  BF16 static tensors + vision/aligner: retained raw
  Engram: deferred (must be absent from the body source view)
  MTP: omitted (--exclude-tensors '^mtp\\.')

Defaults (real M5U snapshot and ~/models destinations):
  --snapshot     $DEFAULT_SNAPSHOT
  --body-source  $HOME/models/DeepSeek-V4.1-Flash-1214-body-source
  --output       $HOME/models/DeepSeek-V4.1-Flash-1214-HI2-2.75-M5U-parallel
  --quantizer    $REPO_ROOT/zig/tools/quantizer/zig-out/bin/hi2-zig
  --shard-bytes  $SHARD_BYTES
  --bpw-map      ${BPW_MAP:-(none; uniform target)}
  --workers      $WORKERS
  --mode         symlink

Options:
  --snapshot PATH       HF cache snapshot directory (read-only; never mutated)
  --body-source PATH    body-only source view directory (--source is an alias)
  --output PATH         final quantized output directory
  --quantizer PATH      hi2-zig binary (build with: cd zig/tools/quantizer && zig build)
  --python PATH         Python 3.9+ interpreter (default: $PYTHON)
  --shard-bytes N       per-shard tensor payload budget in bytes (default 8 GiB)
  --bpw-map PATH        streaming per-tensor width map from expert_distribution.py
  --workers N           parallel quantize-model processes / shard groups (default: $WORKERS)
  --groups N            alias for --workers
  --mode symlink|copy   body source materialization mode when building from --snapshot
  --verify-only         verify body source view and existing output; do not encode
  --resume              accepted for explicit resume invocations (default behavior)
  --force-source        rebuild/verify-replace an existing body source view from --snapshot
  --skip-disk-check     skip the free-space preflight (not recommended)
  -h, --help            show this help

Work layout (same filesystem as --output):
  <output>.parallel-work/  split/group-000..N-1, encode/group-000..N-1, logs/
  <output>.partial/        merged staging; renamed atomically to <output>

Resume/verify:
  If --output already exists it is verified against the body source; a valid
  output exits 0 without encoding.  Unfinished <output>.partial and
  <output>.parallel-work directories from an interrupted run are removed and
  the parallel encode restarts cleanly.  On failure both directories are
  removed by the EXIT trap so no partial final output is published.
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
    --body-source|--source)
      [ "$#" -ge 2 ] || die "missing value for $1"
      BODY_SOURCE="$2"
      shift 2
      ;;
    --body-source=*|--source=*)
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
    --bpw-map|--expert-plan)
      [ "$#" -ge 2 ] || die "missing value for $1"
      BPW_MAP="$2"
      shift 2
      [ -f "$BPW_MAP" ] || die "bpw map not found: $BPW_MAP"
      BPW_MAP="$(cd "$(dirname "$BPW_MAP")" && pwd)/$(basename "$BPW_MAP")"
      ;;
    --bpw-map=*|--expert-plan=*)
      BPW_MAP="${1#*=}"
      shift
      [ -f "$BPW_MAP" ] || die "bpw map not found: $BPW_MAP"
      BPW_MAP="$(cd "$(dirname "$BPW_MAP")" && pwd)/$(basename "$BPW_MAP")"
      ;;
    --workers|--groups|--jobs)
      [ "$#" -ge 2 ] || die "missing value for $1"
      WORKERS="$2"
      shift 2
      ;;
    --workers=*|--groups=*|--jobs=*)
      WORKERS="${1#*=}"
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
    --max-concurrent)
      [ "$#" -ge 2 ] || die "missing value for $1"
      MAX_CONCURRENT="$2"
      shift 2
      ;;
    --max-concurrent=*)
      MAX_CONCURRENT="${1#*=}"
      shift
      ;;
    --plain8-amax-scale)
      PLAIN8_AMAX_SCALE=1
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
WORK="${OUTPUT}.parallel-work"
FINAL_STAGING="${OUTPUT}.partial"
OUTPUT_PARENT="$(dirname "$OUTPUT")"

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
case "$WORKERS" in
  ''|*[!0-9]*) die "--workers must be a positive integer (got: $WORKERS)" ;;
esac
if [ "$WORKERS" -le 0 ]; then
  die "--workers must be positive"
fi
case "$MAX_CONCURRENT" in
  ''|*[!0-9]*) die "--max-concurrent must be a non-negative integer (got: $MAX_CONCURRENT)" ;;
esac

[ -f "$SCRIPT_DIR/prepare_body_source.py" ] || die "missing helper: $SCRIPT_DIR/prepare_body_source.py"
[ -f "$SCRIPT_DIR/split_body_source.py" ] || die "missing helper: $SCRIPT_DIR/split_body_source.py"
[ -f "$SCRIPT_DIR/merge_parallel_output.py" ] || die "missing helper: $SCRIPT_DIR/merge_parallel_output.py"

"$PYTHON" - "$SNAPSHOT" "$BODY_SOURCE" "$OUTPUT" "$WORK" "$FINAL_STAGING" <<'PY' || die "unsafe path configuration"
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
work = os.path.realpath(sys.argv[4])
staging = os.path.realpath(sys.argv[5])
for label, path in (
    ("body source", body_source),
    ("output", output),
    ("work", work),
    ("staging", staging),
):
    for root in roots:
        if within(path, root):
            sys.stderr.write(
                "run_parallel_2p75_m5u: error: %s must not be inside the HF cache/source (%s): %s\n"
                % (label, root, path)
            )
            sys.exit(1)
for label, path in (("output", output), ("work", work), ("staging", staging)):
    if within(path, body_source):
        sys.stderr.write(
            "run_parallel_2p75_m5u: error: %s must not be inside the body source view: %s\n"
            % (label, path)
        )
        sys.exit(1)
PY

if [ "$VERIFY_ONLY" -eq 1 ]; then
  [ -d "$BODY_SOURCE" ] || die "body source view missing: $BODY_SOURCE (prepare it with tools/dsv41/prepare_body_source.py first)"
else
  if [ "$FORCE_SOURCE" -eq 1 ] || [ ! -d "$BODY_SOURCE" ]; then
    if [ ! -d "$SNAPSHOT" ] || [ ! -f "$SNAPSHOT/model.safetensors.index.json" ]; then
      if [ "$FORCE_SOURCE" -eq 1 ]; then
        die "cannot rebuild body source: snapshot missing $SNAPSHOT/model.safetensors.index.json"
      fi
      die "body source view missing: $BODY_SOURCE (prepare it with tools/dsv41/prepare_body_source.py --source <snapshot> --dest $BODY_SOURCE --mode symlink, or pass --snapshot)"
    fi
    if [ "$MODE" = "copy" ]; then
      echo "run_parallel_2p75_m5u: warning: --mode copy duplicates the full shard set; use symlink on M5U" >&2
    fi
    if [ "$FORCE_SOURCE" -eq 1 ]; then
      PYTHONDONTWRITEBYTECODE=1 "$PYTHON" "$SCRIPT_DIR/prepare_body_source.py" \
        --source "$SNAPSHOT" --dest "$BODY_SOURCE" --mode "$MODE" --force \
        || die "body source preparation failed"
    else
      PYTHONDONTWRITEBYTECODE=1 "$PYTHON" "$SCRIPT_DIR/prepare_body_source.py" \
        --source "$SNAPSHOT" --dest "$BODY_SOURCE" --mode "$MODE" \
        || die "body source preparation failed"
    fi
  fi
  [ -d "$BODY_SOURCE" ] || die "body source view missing: $BODY_SOURCE"
fi

# Resume/verify an existing final output before any preflight that needs free space.
if [ -e "$OUTPUT" ] || [ -L "$OUTPUT" ]; then
  if [ ! -d "$OUTPUT" ]; then
    die "output path exists and is not a directory: $OUTPUT"
  fi
  if PYTHONDONTWRITEBYTECODE=1 "$PYTHON" "$SCRIPT_DIR/merge_parallel_output.py" verify \
      --body-source "$BODY_SOURCE" --output "$OUTPUT"; then
    if [ "$VERIFY_ONLY" -eq 1 ]; then
      echo "verify: output complete and verified: $OUTPUT"
    else
      echo "resume: output already complete and verified: $OUTPUT"
    fi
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

# Preflight binaries and Metal shaders for the encode phase.
[ -x "$QUANTIZER" ] || die "quantizer binary missing or not executable: $QUANTIZER (build: cd $REPO_ROOT/zig/tools/quantizer && zig build)"
MSL_DIR="$REPO_ROOT/zig/kernels/metal/quant"
MSL_275="$MSL_DIR/viterbi_u24_f1_k2p75.metal"
MSL_GENERIC="$MSL_DIR/viterbi_u24_generic.metal"
MSL_PREPROCESS="$MSL_DIR/preprocess_rows.metal"
[ -f "$MSL_275" ] || die "missing Metal shader: $MSL_275"
[ -f "$MSL_GENERIC" ] || die "missing Metal shader: $MSL_GENERIC"
[ -f "$MSL_PREPROCESS" ] || die "missing Metal shader: $MSL_PREPROCESS"

# Remove unfinished prior staging/work directories and install cleanup trap.
WORK_ACTIVE=0
FINAL_ACTIVE=0
cleanup() {
  status=$?
  if [ "$status" -ne 0 ]; then
    # Keep the expensive encoded shards when merge/verification fails.
    # Re-encoding 14 hours because one metadata check rejected the output is
    # unacceptable; preserve both the work tree and the partial merge.
    stamp="$(date -u +%Y%m%dT%H%M%SZ)"
    if [ "$FINAL_ACTIVE" -eq 1 ] && { [ -e "$FINAL_STAGING" ] || [ -L "$FINAL_STAGING" ]; }; then
      mv -- "$FINAL_STAGING" "${OUTPUT}.failed-${stamp}.partial" || true
    fi
    if [ "$WORK_ACTIVE" -eq 1 ] && { [ -e "$WORK" ] || [ -L "$WORK" ]; }; then
      mv -- "$WORK" "${OUTPUT}.failed-${stamp}.work" || true
    fi
    echo "preserved failed staging at ${OUTPUT}.failed-${stamp}.{partial,work}" >&2
  else
    if [ "$FINAL_ACTIVE" -eq 1 ] && { [ -e "$FINAL_STAGING" ] || [ -L "$FINAL_STAGING" ]; }; then
      rm -rf -- "$FINAL_STAGING" || true
    fi
    if [ "$WORK_ACTIVE" -eq 1 ] && { [ -e "$WORK" ] || [ -L "$WORK" ]; }; then
      rm -rf -- "$WORK" || true
    fi
  fi
}
trap cleanup EXIT

if [ -e "$FINAL_STAGING" ] || [ -L "$FINAL_STAGING" ]; then
  if [ -L "$FINAL_STAGING" ] || [ ! -d "$FINAL_STAGING" ]; then
    die "staging path exists and is not a directory: $FINAL_STAGING"
  fi
  stamp="$(date -u +%Y%m%dT%H%M%SZ)"
  echo "resume: preserving unfinished staging directory as ${FINAL_STAGING}.paused-${stamp}"
  mv -- "$FINAL_STAGING" "${FINAL_STAGING}.paused-${stamp}"
fi
RESUME_WORK=0
if [ -e "$WORK" ] || [ -L "$WORK" ]; then
  if [ -L "$WORK" ] || [ ! -d "$WORK" ]; then
    die "work path exists and is not a directory: $WORK"
  fi
  if find "$WORK/encode" -name model.safetensors.index.json -print -quit 2>/dev/null | grep -q .; then
    RESUME_WORK=1
    echo "resume: reusing completed group outputs under $WORK"
  else
    stamp="$(date -u +%Y%m%dT%H%M%SZ)"
    echo "resume: preserving work directory without completed groups as ${WORK}.paused-${stamp}"
    mv -- "$WORK" "${WORK}.paused-${stamp}"
  fi
fi

mkdir -p "$OUTPUT_PARENT" || die "cannot create output parent: $OUTPUT_PARENT"
mkdir -p "$WORK" || die "cannot create work directory: $WORK"
WORK_ACTIVE=1

# Split the body-only source index into shard groups with per-group symlink views.
SPLIT_DIR="$WORK/split"
MANIFEST="$SPLIT_DIR/manifest.json"
if [ "$RESUME_WORK" -eq 1 ] && [ -f "$MANIFEST" ]; then
  echo "resume: reusing existing split manifest under $SPLIT_DIR"
else
  echo "split: building $WORKERS shard-balanced source groups"
  force_split=()
  if [ -e "$SPLIT_DIR" ]; then
    force_split=(--force)
  fi
  PYTHONDONTWRITEBYTECODE=1 "$PYTHON" "$SCRIPT_DIR/split_body_source.py" \
    --source "$BODY_SOURCE" --dest "$SPLIT_DIR" --groups "$WORKERS" \
    "${force_split[@]+"${force_split[@]}"}" \
    || die "body source split failed"
fi
[ -f "$MANIFEST" ] || die "split manifest missing: $MANIFEST"

# Disk and per-worker memory preflight derived from the validated split manifest.
PREFLIGHT_NUMBERS="$WORK/preflight_numbers.txt"
"$PYTHON" - "$MANIFEST" "$PREFLIGHT_NUMBERS" <<'PY' || die "failed to read split manifest for preflight"
import json
import sys

with open(sys.argv[1], "r", encoding="utf-8") as handle:
    manifest = json.load(handle)
totals = manifest["totals"]
aggregate_peak = 0
for group in manifest["groups"]:
    peak = group["estimated_output_bytes"] + group.get("peak_extra_bytes", 0)
    aggregate_peak += peak
    print(
        "memory estimate: %s tensors=%d source_bytes=%d estimated_output_bytes=%d peak_bytes=%d (%.3f GB)"
        % (
            group["name"],
            group["tensor_count"],
            group["source_bytes"],
            group["estimated_output_bytes"],
            peak,
            peak / 1e9,
        )
    )
with open(sys.argv[2], "w", encoding="utf-8") as handle:
    handle.write("%d %d\n" % (totals["estimated_output_bytes"], aggregate_peak))
PY
read -r EST_BYTES AGG_MEM_BYTES < "$PREFLIGHT_NUMBERS" || die "failed to read preflight numbers"
case "$EST_BYTES" in
  ''|*[!0-9]*) die "split manifest returned invalid output estimate: $EST_BYTES" ;;
esac
case "$AGG_MEM_BYTES" in
  ''|*[!0-9]*) die "split manifest returned invalid memory estimate: $AGG_MEM_BYTES" ;;
esac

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
echo "preflight: expected output payload=$((EST_BYTES / 1000000)) MB (${EST_BYTES} bytes), free=$((AVAIL_BYTES / 1048576)) MiB, required=$((REQUIRED_BYTES / 1048576)) MiB, workers=$WORKERS"
if [ "$AVAIL_BYTES" -lt "$REQUIRED_BYTES" ]; then
  if [ "$SKIP_DISK_CHECK" -eq 1 ]; then
    echo "run_parallel_2p75_m5u: warning: free space is below the safety margin; continuing because --skip-disk-check was set" >&2
  else
    die "insufficient free space on $OUTPUT_PARENT: need ${REQUIRED_BYTES} bytes (output + margin), have ${AVAIL_BYTES}"
  fi
fi

MEM_BYTES=0
if [ "$(uname -s)" = "Darwin" ]; then
  MEM_BYTES="$(sysctl -n hw.memsize 2>/dev/null || true)"
elif [ -r /proc/meminfo ]; then
  MEM_BYTES="$(awk '/^MemTotal:/ {print $2 * 1024; exit}' /proc/meminfo 2>/dev/null || true)"
fi
case "$MEM_BYTES" in
  ''|*[!0-9]*) MEM_BYTES=0 ;;
esac
if [ "$MEM_BYTES" -gt 0 ]; then
  echo "preflight memory: aggregate_peak_est=$AGG_MEM_BYTES bytes ($((AGG_MEM_BYTES / 1000000000)) GB), physical RAM=$((MEM_BYTES / 1073741824)) GiB"
  if [ $((AGG_MEM_BYTES * 10)) -gt $((MEM_BYTES * 7)) ]; then
    echo "preflight warning: aggregate worker memory estimate $((AGG_MEM_BYTES / 1000000000)) GB exceeds 70% of physical RAM $((MEM_BYTES / 1073741824)) GiB; quantize-model buffers each group's encoded fields/raw copies in memory and may OOM/swap (no final output is published on failure)" >&2
  fi
fi

# Step 4: run N quantize-model workers concurrently into group staging dirs.
export HI2_METAL="${HI2_METAL:-1}"
if [ "$METAL_WORKERS" -gt "$WORKERS" ]; then
  die "METAL_WORKERS=$METAL_WORKERS exceeds WORKERS=$WORKERS"
fi
export HI2_METAL_MSL="$MSL_GENERIC"
export HI2_METAL_PREPROCESS_MSL="$MSL_PREPROCESS"

mkdir -p "$WORK/encode" "$WORK/logs"
PIDS=()
ACTIVE_PIDS=()
i=0
while [ "$i" -lt "$WORKERS" ]; do
  tag="$(printf '%03d' "$i")"
  group_dir="$SPLIT_DIR/group-$tag"
  out_dir="$WORK/encode/group-$tag"
  log="$WORK/logs/group-$tag.log"
  [ -d "$group_dir" ] || die "split group directory missing: $group_dir"
  mkdir -p "$out_dir"
  if [ -f "$out_dir/model.safetensors.index.json" ] && [ -f "$out_dir/config.json" ]; then
    echo "resume: group-$tag already complete; skipping encode"
    PIDS[$i]=""
    i=$((i + 1))
    continue
  fi
  if [ "$MAX_CONCURRENT" -gt 0 ]; then
    while [ "${#ACTIVE_PIDS[@]}" -ge "$MAX_CONCURRENT" ]; do
      NEXT_ACTIVE=()
      for apid in "${ACTIVE_PIDS[@]+"${ACTIVE_PIDS[@]}"}"; do
        if kill -0 "$apid" 2>/dev/null; then
          NEXT_ACTIVE+=("$apid")
        fi
      done
      ACTIVE_PIDS=("${NEXT_ACTIVE[@]+"${NEXT_ACTIVE[@]}"}")
      if [ "${#ACTIVE_PIDS[@]}" -ge "$MAX_CONCURRENT" ]; then
        sleep 2
      fi
    done
  fi
  echo "encode: launching worker group-$tag (log: $log)"
  if [ "$i" -lt "$METAL_WORKERS" ]; then
    group_metal=1
  else
    group_metal=0
  fi
  (
    cd "$REPO_ROOT/zig/tools/quantizer"
    plain8_flag=()
    if [ "$PLAIN8_AMAX_SCALE" -eq 1 ]; then
      plain8_flag=(--plain8-amax-scale)
    fi
    HI2_METAL="$group_metal" "$QUANTIZER" quantize-model \
      "$group_dir" "$group_dir/config.json" \
      "$out_dir" "$out_dir/config.json" \
      --format v6.2 --target-bpw "$TARGET_BPW" --qad 0 --allow-nonproduction --blk-k 0 \
      --eight-bit-roles --shard-bytes "$SHARD_BYTES" --exclude-tensors '^mtp\.' \
      "${plain8_flag[@]+"${plain8_flag[@]}"}" \
      ${BPW_MAP:+--bpw-map "$BPW_MAP"}
  ) >"$log" 2>&1 &
  PIDS[$i]=$!
  ACTIVE_PIDS+=("${PIDS[$i]}")
  i=$((i + 1))
done

FAILED=0
i=0
while [ "$i" -lt "$WORKERS" ]; do
  tag="$(printf '%03d' "$i")"
  log="$WORK/logs/group-$tag.log"
  pid="${PIDS[$i]}"
  if [ -z "$pid" ]; then
    i=$((i + 1))
    continue
  fi
  if wait "$pid"; then
    echo "encode: group-$tag complete: $(tail -n 1 "$log" 2>/dev/null || true)"
  else
    status=$?
    echo "run_parallel_2p75_m5u: error: worker group-$tag failed (exit $status); log tail:" >&2
    tail -n 40 "$log" >&2 || true
    FAILED=1
  fi
  i=$((i + 1))
done
if [ "$FAILED" -ne 0 ]; then
  die "one or more quantize-model workers failed; staging/work removed by trap"
fi

# Step 5: move-merge group shards into <output>.partial, merge index/config,
# verify every tensor exactly once, then atomically publish.
FINAL_ACTIVE=1
echo "merge: moving group shards into $FINAL_STAGING (same-filesystem rename, no payload copy)"
PYTHONDONTWRITEBYTECODE=1 "$PYTHON" "$SCRIPT_DIR/merge_parallel_output.py" merge \
  --body-source "$BODY_SOURCE" \
  --split-dir "$SPLIT_DIR" \
  --group-output-root "$WORK/encode" \
  --output "$FINAL_STAGING" \
  || die "parallel merge/verification failed; staging/work removed by trap"

if [ -e "$OUTPUT" ] || [ -L "$OUTPUT" ]; then
  die "output appeared during encode; refusing to overwrite: $OUTPUT"
fi
mv "$FINAL_STAGING" "$OUTPUT"
FINAL_ACTIVE=0
rm -rf -- "$WORK"
WORK_ACTIVE=0
echo "complete: verified parallel body-only HI2 v6.2 2.75 bpw output at $OUTPUT"
