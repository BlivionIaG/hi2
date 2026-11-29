#!/usr/bin/env bash
# Task 2b on par1-cs25 b4 (HIP_VISIBLE_DEVICES=4,5,6,7, Leaf B PCI buses dd, e0, e3, e6):
#   --smoke-only : 2-step final_kl_v4 smoke gate (checks VRAM, host RSS, step time)
#   default      : Phase 1 (24-layer continuous QAD, 4 GPUs, chunked by 4, compact deltas + head_inputs)
#                  Phase 2 (101-window eval of layer-wise QAD only via --delta-dir)
#                  Phase 3 (whole-network final_kl_v4 on 2 intra-leaf GPUs + export bpw3.5-v41-qad)
#                  Phase 4 (101-window + stage-4 mixed/wiki/pydocs eval of bpw3.5-v41-qad)
# Never sets PYTORCH_HIP_ALLOC_CONF=expandable_segments:True. Never touches Leaf A (0-3) or /tmp.
set -euo pipefail

SMOKE_ONLY=0
if [[ "${1:-}" == "--smoke-only" ]]; then
    SMOKE_ONLY=1
fi

W="$HOME/w4a8_runs"
LEASE_DIR="$W/lanes/lease"
QUIET_DIR="$W/lanes/quiet-b4"
OWNER="HI2V41Inkling"
QUIET_FILE="$QUIET_DIR/$OWNER"
REPO="$W/inkling-hi2/hi2-cptc"
TFM="$W/pydeps/tfm-main"
SRC="$HOME/hfcache/inkling2-mini"
OUT_ROOT="$W/inkling-hi2/inkling_v41"
PTQ_DST="$OUT_ROOT/bpw3.5-v41-ptq"
QAD_DST="$OUT_ROOT/bpw3.5-v41-qad"
WORK_DIR="$OUT_ROOT/work_qad_v41"
CALIB_TXT="$W/inkling-hi2/stage8/prepared/calib_union_50_50.txt"
EVAL_IDS="$W/inkling-hi2/stage8/eval_ids"
TEACHER_CACHE="$OUT_ROOT/teacher_eval_ids_101_fp32.pt"

VENV="$HOME/Apps/vllm/venv-7.14.0_0.34.0-rebase-1e1cac5340"
PY="$VENV/bin/python"
LEASE="b4"
BUSES=(dd e0 e3 e6)
FINAL_KL_STEPS="${FINAL_KL_STEPS:-0}"
if [[ "$FINAL_KL_STEPS" -gt 0 ]]; then
    QAD_DST="$OUT_ROOT/bpw3.5-v41-qad"
else
    QAD_DST="$OUT_ROOT/bpw3.5-v41-qad-lw"
fi

mkdir -p "$LEASE_DIR" "$QUIET_DIR" "$OUT_ROOT" "$WORK_DIR"

mine() { [[ "$(head -c ${#OWNER} "$LEASE_DIR/$LEASE.request" 2>/dev/null || true)" == "$OWNER" ]]; }

QUIET_PID=""
cleanup() {
    if [[ -n "$QUIET_PID" ]]; then
        pkill -P "$QUIET_PID" 2>/dev/null || true
        kill "$QUIET_PID" 2>/dev/null || true
    fi
    rm -f "$QUIET_FILE" "$LEASE_DIR/$OWNER.$LEASE"
    mine && rm -f "$LEASE_DIR/$LEASE.request"
}
trap cleanup EXIT
trap 'exit 143' TERM INT

free_gib() {
    local p="/sys/bus/pci/devices/0000:$1:00.0"
    [[ -r "$p/mem_info_vram_total" ]] || return 1
    echo $((($(cat "$p/mem_info_vram_total") - $(cat "$p/mem_info_vram_used")) / 1073741824))
}

wait_b4_free() {
    while :; do
        others=$(ls "$LEASE_DIR"/*.b4 "$LEASE_DIR"/*.c2 "$LEASE_DIR"/*.b3 "$LEASE_DIR"/*.c1 2>/dev/null | grep -v "/$OWNER.$LEASE$" || true)
        ok=1
        for bus in "${BUSES[@]}"; do
            f=$(free_gib "$bus") || f=0
            [[ "$f" -ge 28 ]] || ok=0
        done
        [[ -z "$others" && "$ok" -eq 1 ]] && return 0
        sleep 20
    done
}

root_avail_gib() {
    df -BG / | awk 'NR==2 {gsub("G","",$4); print $4}'
}

echo "[$(date +%T)] Waiting passively for b4 (*.b4/*.c2/*.b3/*.c1 free and ${BUSES[*]} >= 28 GiB free)..."
wait_b4_free

echo "$OWNER $(date -Is) Inkling-2-Mini v4.1 QAD full (SMOKE_ONLY=$SMOKE_ONLY) on b4 (HIP 4,5,6,7)" > "$LEASE_DIR/$LEASE.request"
wait_b4_free

echo "$OWNER $$ slot=$LEASE" > "$LEASE_DIR/$OWNER.$LEASE.tmp" && mv "$LEASE_DIR/$OWNER.$LEASE.tmp" "$LEASE_DIR/$OWNER.$LEASE"
(
    while :; do
        touch "$QUIET_FILE"
        sleep 240
    done
) </dev/null >/dev/null 2>&1 &
QUIET_PID=$!

unset ROCR_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES PYTORCH_HIP_ALLOC_CONF || true
SITE=$("$PY" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')
export HIP_VISIBLE_DEVICES=4,5,6,7
export LD_LIBRARY_PATH="$SITE/_rocm_sdk_libraries/lib:$SITE/_rocm_sdk_core/lib/host-math/lib:$SITE/_rocm_sdk_core/lib/rocm_sysdeps/lib:$SITE/_rocm_sdk_core/lib:$SITE/torch/lib:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$REPO:$TFM:${PYTHONPATH:-}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export HI2_LOOP_SEQS="${HI2_LOOP_SEQS:-4}"

"$PY" -c '
import torch
torch.cuda.init()
assert torch.cuda.device_count() == 4
buses = ["%02x" % torch.cuda.get_device_properties(i).pci_bus_id for i in range(4)]
assert set(buses) == {"dd", "e0", "e3", "e6"}, f"unexpected PCI buses: {buses}"
print(f"Verified HIP 4,5,6,7 PCI buses: {buses}")
'

FAULTS_BEFORE=$(dmesg 2>/dev/null | grep -cE "PERMISSION_FAULTS|Page fault" || true)
AVAIL_GIB=$(root_avail_gib)
echo "[$(date +%T)] Pre-run dmesg faults=$FAULTS_BEFORE, / avail=${AVAIL_GIB}G"
df -h /

if [[ "$SMOKE_ONLY" == "1" ]]; then
    echo "[$(date +%T)] Smoke Gate: 2-step final_kl_v4 on c2..."
    "$PY" -u "$REPO/experiments/run_inkling_v41_qad.py" \
      --phase smoke_final_kl \
      --src "$SRC" \
      --ptq-dir "$PTQ_DST" \
      --calib "$CALIB_TXT" \
      --workdir "$WORK_DIR" \
      --seq-len 2048 \
      --final-batch 2 \
      --final-lr-p 1e-3 \
      --final-lr-norm 5e-5 \
      --devices cuda:0,cuda:1 \
      --compute-dtype float32 \
      --qad-dtype float32 \
      --transformers "$TFM" \
      --out "$OUT_ROOT/smoke_final_kl.json" 2>&1 | tee "$OUT_ROOT/smoke_final_kl.log"
    FAULTS_AFTER=$(dmesg 2>/dev/null | grep -cE "PERMISSION_FAULTS|Page fault" || true)
    echo "[$(date +%T)] Post-smoke dmesg faults=$FAULTS_AFTER (before=$FAULTS_BEFORE)"
    exit 0
fi

rm -rf "$WORK_DIR/smoke_fkl"

# Phase 1: 24-layer continuous Looped QAD-v4 (chunk_layers=4, delta storage)
LW_OUT="$OUT_ROOT/qad_v41_layerwise.json"
if [[ "${FORCE_PHASE:-0}" != "1" && -s "$LW_OUT" && -s "$WORK_DIR/qad_v4/head_inputs.pt" ]]; then
    echo "[$(date +%T)] Phase 1: reusing $LW_OUT"
else
    echo "[$(date +%T)] Phase 1: 24-layer continuous Looped QAD-v4 (chunk_layers=4)..."
    "$PY" -u "$REPO/experiments/run_inkling_v41_qad.py" \
      --phase layerwise \
      --src "$SRC" \
      --ptq-dir "$PTQ_DST" \
      --calib "$CALIB_TXT" \
      --workdir "$WORK_DIR" \
      --layers 0-23 \
      --chunk-layers 4 \
      --samples 64 \
      --val 8 \
      --seq-len 2048 \
      --steps 200 \
      --batch 4 \
      --lr-w 2e-3 \
      --lr-p 1e-3 \
      --expert-groups 2 \
      --final-kl "$FINAL_KL_STEPS" \
      --devices cuda:0,cuda:1,cuda:2,cuda:3 \
      --compute-dtype float32 \
      --qad-dtype float32 \
      --transformers "$TFM" \
      --out "$LW_OUT" 2>&1 | tee "$OUT_ROOT/qad_v41_layerwise.log"
fi

# Phase 2: 101-window eval of Layer-wise QAD only (0 GiB extra checkpoint disk via --delta-dir)
EVAL_LW_OUT="$OUT_ROOT/eval_qad_lw_heldout101.json"
if [[ "${FORCE_PHASE:-0}" != "1" && -s "$EVAL_LW_OUT" ]]; then
    echo "[$(date +%T)] Phase 2: reusing $EVAL_LW_OUT"
else
    echo "[$(date +%T)] Phase 2: 101-window eval of Layer-wise QAD-v4..."
    "$PY" -u "$REPO/experiments/eval_inkling_v41_kl.py" \
      --src "$SRC" \
      --dst "$PTQ_DST" \
      --delta-dir "$WORK_DIR/qad_v4" \
      --eval-set-dir "$EVAL_IDS" \
      --eval-split heldout \
      --teacher-set-cache "$TEACHER_CACHE" \
      --batch-windows 4 \
      --compare-v32-heldout "$W/inkling-hi2/stage8/eval/old_heldout.json" \
      --compare-v32-new "$W/inkling-hi2/stage8/eval/new_heldout.json" \
      --out "$EVAL_LW_OUT" \
      --devices cuda:0 cuda:1 cuda:2 cuda:3 \
      --compute-dtype float32 \
      --transformers "$TFM" 2>&1 | tee "$OUT_ROOT/eval_qad_lw_101.log"
fi

# Phase 3: Export LW-QAD checkpoint (default FINAL_KL_STEPS=0) or run final_kl_v4 + export
if [[ "$FINAL_KL_STEPS" -gt 0 ]]; then
    FKL_OUT="$OUT_ROOT/qad_v41_final_kl.json"
else
    FKL_OUT="$OUT_ROOT/qad_v41_lw_export.json"
fi
if [[ "${FORCE_PHASE:-0}" != "1" && -s "$FKL_OUT" && -s "$QAD_DST/model-00001-of-00001.safetensors" ]]; then
    echo "[$(date +%T)] Phase 3: reusing $FKL_OUT and $QAD_DST"
else
    AVAIL_NOW=$(root_avail_gib)
    echo "[$(date +%T)] Phase 3 pre-check: / avail=${AVAIL_NOW}G (need >= 18G)"
    if [[ "$AVAIL_NOW" -lt 18 ]]; then
        echo "[$(date +%T)] ABORT: insufficient disk headroom (${AVAIL_NOW}G < 18G)" >&2
        exit 2
    fi
    if [[ "$FINAL_KL_STEPS" -gt 0 ]]; then
        echo "[$(date +%T)] Phase 3: final_kl_v4 (${FINAL_KL_STEPS} steps) + export $QAD_DST..."
        "$PY" -u "$REPO/experiments/run_inkling_v41_qad.py" \
          --phase final_kl \
          --src "$SRC" \
          --ptq-dir "$PTQ_DST" \
          --dst "$QAD_DST" \
          --calib "$CALIB_TXT" \
          --workdir "$WORK_DIR" \
          --samples 64 \
          --val 8 \
          --seq-len 2048 \
          --final-kl "$FINAL_KL_STEPS" \
          --final-batch 2 \
          --final-evals 5 \
          --final-lr-p 2e-4 \
          --final-lr-cb 3e-4 \
          --final-lr-cs 2e-4 \
          --final-lr-norm 5e-5 \
          --warmup 0.15 \
          --devices cuda:0,cuda:1 \
          --compute-dtype float32 \
          --qad-dtype float32 \
          --transformers "$TFM" \
          --out "$FKL_OUT" 2>&1 | tee "$OUT_ROOT/qad_v41_final_kl.log"
        rm -f "$WORK_DIR/qad_v4/head_inputs.pt"
        echo "[$(date +%T)] Cleaned temporary head_inputs.pt; / avail=$(root_avail_gib)G"
    else
        echo "[$(date +%T)] Phase 3: exporting LW-QAD checkpoint (final_kl disabled) to $QAD_DST..."
        "$PY" -u "$REPO/experiments/run_inkling_v41_qad.py" \
          --phase export_lw \
          --src "$SRC" \
          --ptq-dir "$PTQ_DST" \
          --dst "$QAD_DST" \
          --workdir "$WORK_DIR" \
          --devices cpu \
          --transformers "$TFM" \
          --out "$FKL_OUT" 2>&1 | tee "$OUT_ROOT/qad_v41_lw_export.log"
    fi
fi

# Phase 4: 101-window multi-domain eval + Stage-4 mixed/wiki/pydocs eval of exported $QAD_DST
if [[ "$FINAL_KL_STEPS" -gt 0 ]]; then
    EVAL_FINAL_101="$OUT_ROOT/eval_qad_final_heldout101.json"
    EVAL_FINAL_101_LOG="$OUT_ROOT/eval_qad_final_101.log"
    EVAL_FINAL_S4="$OUT_ROOT/eval_qad_final_fp32.json"
    EVAL_FINAL_S4_LOG="$OUT_ROOT/eval_qad_final_s4.log"
else
    EVAL_FINAL_101="$OUT_ROOT/eval_qad_lw_exported_heldout101.json"
    EVAL_FINAL_101_LOG="$OUT_ROOT/eval_qad_lw_exported_101.log"
    EVAL_FINAL_S4="$OUT_ROOT/eval_qad_lw_fp32.json"
    EVAL_FINAL_S4_LOG="$OUT_ROOT/eval_qad_lw_s4.log"
fi
if [[ "${FORCE_PHASE:-0}" != "1" && -s "$EVAL_FINAL_101" ]]; then
    echo "[$(date +%T)] Phase 4a: reusing $EVAL_FINAL_101"
else
    echo "[$(date +%T)] Phase 4a: 101-window eval of exported $QAD_DST..."
    "$PY" -u "$REPO/experiments/eval_inkling_v41_kl.py" \
      --src "$SRC" \
      --dst "$QAD_DST" \
      --eval-set-dir "$EVAL_IDS" \
      --eval-split heldout \
      --teacher-set-cache "$TEACHER_CACHE" \
      --batch-windows 4 \
      --compare-v32-heldout "$W/inkling-hi2/stage8/eval/old_heldout.json" \
      --compare-v32-new "$W/inkling-hi2/stage8/eval/new_heldout.json" \
      --out "$EVAL_FINAL_101" \
      --devices cuda:0 cuda:1 cuda:2 cuda:3 \
      --compute-dtype float32 \
      --transformers "$TFM" 2>&1 | tee "$EVAL_FINAL_101_LOG"
fi

if [[ "${FORCE_PHASE:-0}" != "1" && -s "$EVAL_FINAL_S4" ]]; then
    echo "[$(date +%T)] Phase 4b: reusing $EVAL_FINAL_S4"
else
    echo "[$(date +%T)] Phase 4b: stage-4 (mixed,wiki,pydocs) eval of exported $QAD_DST..."
    "$PY" -u "$REPO/experiments/eval_inkling_v41_kl.py" \
      --src "$SRC" \
      --dst "$QAD_DST" \
      --splits mixed wiki pydocs \
      --out "$EVAL_FINAL_S4" \
      --devices cuda:0 cuda:1 cuda:2 cuda:3 \
      --compute-dtype float32 \
      --transformers "$TFM" 2>&1 | tee "$EVAL_FINAL_S4_LOG"
fi

FAULTS_AFTER=$(dmesg 2>/dev/null | grep -cE "PERMISSION_FAULTS|Page fault" || true)
echo "[$(date +%T)] Post-run dmesg faults=$FAULTS_AFTER (before=$FAULTS_BEFORE)"
rocm-smi -d 4,5,6,7 --showtemp --showmeminfo vram 2>/dev/null || true
df -h /
echo "[$(date +%T)] ALL TASK 2b PHASES COMPLETE."
