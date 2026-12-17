#!/bin/bash
# Finish the DSV4.1-Flash-1214 HI2 v6.2 2.8bpw production body on M5U.
# Wait for PTQ, verify it, reclaim the source, then run full-corpus QAD.
# Never deletes the PTQ checkpoint. All logs stay outside /tmp.
set -euo pipefail

ROOT="$HOME/models"
PTQ="$ROOT/DeepSeek-V4.1-Flash-1214-HI2-2.8-M5U-parallel"
QAD="$ROOT/DeepSeek-V4.1-Flash-1214-HI2-2.8-M5U-qad"
BODY_SRC="$ROOT/DeepSeek-V4.1-Flash-1214-body-source"
HF_SRC="$HOME/.cache/huggingface/hub/models--deepseek-ai--DeepSeek-V4.1-Flash-1214"
CORPUS="$ROOT/dsv41-calib/corpus-curated-real.txt"
SCRATCH="$ROOT/dsv41-qad-scratch"
RUN="$ROOT/dsv41-runs"
QAD_BIN="$RUN/hi2-zig-qad"
LOG="$RUN/finish-2p8-$(date -u +%Y%m%dT%H%M%SZ).log"
REPORT="$QAD/qad.json"
mkdir -p "$RUN"

log() { printf '%s %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$*" | tee -a "$LOG"; }
die() { log "ERROR: $*"; exit 1; }

log "waiting for PTQ worker tree to exit"
while pgrep -f '[q]uantize-model' >/dev/null 2>&1; do sleep 30; done
log "PTQ workers exited"

[ -f "$PTQ/model.safetensors.index.json" ] || die "PTQ index missing: $PTQ"
[ -f "$CORPUS" ] || die "calibration corpus missing: $CORPUS"
[ -x "$QAD_BIN" ] || die "QAD binary missing: $QAD_BIN"

cd "$HOME"
log "verifying PTQ with body source"
PYTHONDONTWRITEBYTECODE=1 python3 \
  "$HOME/Projects/infrastructure/gfx1030_optimized/hi2-zig-migration/tools/dsv41/merge_parallel_output.py" \
  verify --body-source "$BODY_SRC" --output "$PTQ" >>"$LOG" 2>&1 \
  || die "PTQ verification failed; source kept"

log "PTQ verified; reclaiming HF cache, keeping body source until QAD succeeds"
rm -rf "$HF_SRC"
sync
df -h "$ROOT" >>"$LOG" 2>&1

[ -e "$QAD" ] && die "QAD output already exists: $QAD"
log "starting full-corpus QAD"
"$QAD_BIN" qad-dsv41 "$PTQ" "$CORPUS" "$QAD" \
  --full-corpus --epochs 1 --seq-len 2048 --eval-seqs 8 \
  --target-bpw 2.75 --scratch "$SCRATCH" --report "$REPORT" \
  >>"$LOG" 2>&1
rc=$?
if [ "$rc" -ne 0 ]; then
  log "QAD failed rc=$rc"
  exit "$rc"
fi
log "QAD completed: $QAD"
log "reclaiming body source after successful QAD"
rm -rf "$BODY_SRC"
sync
