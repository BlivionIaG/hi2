#!/usr/bin/env bash
# Task 1 (101-window stage8/eval_ids on bpw3.5-v41-ptq) + Task 2a (3-layer QAD pilot) on c2.
# Uses HIP_VISIBLE_DEVICES=4,5 (PCI buses df, e2). Never touches a2, b2, or /tmp.
set -euo pipefail

W="$HOME/w4a8_runs"
LEASE_DIR="$W/lanes/lease"
QUIET_DIR="$W/lanes/quiet-c2"
OWNER="HI2V41Inkling"
QUIET_FILE="$QUIET_DIR/$OWNER"
REPO="$W/inkling-hi2/hi2-cptc"
TFM="$W/pydeps/tfm-main"
SRC="$HOME/hfcache/inkling2-mini"
OUT_ROOT="$W/inkling-hi2/inkling_v41"
PTQ_DST="$OUT_ROOT/bpw3.5-v41-ptq"
EVAL_IDS="$W/inkling-hi2/stage8/eval_ids"
TEACHER_CACHE="$OUT_ROOT/teacher_eval_ids_101_fp32.pt"
EVAL_OUT="$OUT_ROOT/eval_ptq_heldout101.json"
PILOT_WORK="$OUT_ROOT/work_qad_pilot"
PILOT_OUT="$OUT_ROOT/qad_pilot_3layer.json"
CALIB_TXT="$W/inkling-hi2/stage8/prepared/calib_union_50_50.txt"

VENV="$HOME/Apps/vllm/venv-7.14.0_0.34.0-rebase-1e1cac5340"
PY="$VENV/bin/python"
LEASE="c2"
BUS0="df"
BUS1="e2"

mkdir -p "$LEASE_DIR" "$QUIET_DIR" "$OUT_ROOT" "$PILOT_WORK"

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

wait_c2_free() {
    while :; do
        others=$(ls "$LEASE_DIR"/*.c2 "$LEASE_DIR"/*.b4 2>/dev/null | grep -v "/$OWNER.$LEASE$" || true)
        f0=$(free_gib "$BUS0") || f0=0
        f1=$(free_gib "$BUS1") || f1=0
        [[ -z "$others" && "$f0" -ge 28 && "$f1" -ge 28 ]] && return 0
        sleep 20
    done
}

echo "[$(date +%T)] Waiting passively for c2 (*.c2/*.b4 free and $BUS0/$BUS1 >= 28 GiB free)..."
wait_c2_free

echo "$OWNER $(date -Is) Inkling-2-Mini 101-window v4.1 eval + 3-layer QAD pilot on c2 (HIP 4,5)" > "$LEASE_DIR/$LEASE.request"
wait_c2_free

echo "$OWNER $$ slot=$LEASE" > "$LEASE_DIR/$OWNER.$LEASE.tmp" && mv "$LEASE_DIR/$OWNER.$LEASE.tmp" "$LEASE_DIR/$OWNER.$LEASE"
(
    while :; do
        touch "$QUIET_FILE"
        sleep 240
    done
) </dev/null >/dev/null 2>&1 &
QUIET_PID=$!

unset ROCR_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES || true
SITE=$("$PY" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')
export HIP_VISIBLE_DEVICES=4,5
export LD_LIBRARY_PATH="$SITE/_rocm_sdk_libraries/lib:$SITE/_rocm_sdk_core/lib/host-math/lib:$SITE/_rocm_sdk_core/lib/rocm_sysdeps/lib:$SITE/_rocm_sdk_core/lib:$SITE/torch/lib:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$REPO:$TFM:${PYTHONPATH:-}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export HI2_LOOP_SEQS="${HI2_LOOP_SEQS:-4}"

"$PY" -c '
import torch
torch.cuda.init()
assert torch.cuda.device_count() == 2
b0 = "%02x" % torch.cuda.get_device_properties(0).pci_bus_id
b1 = "%02x" % torch.cuda.get_device_properties(1).pci_bus_id
assert {b0, b1} == {"df", "e2"}, f"unexpected PCI buses: {(b0, b1)}"
print(f"Verified HIP 4,5 PCI buses: {(b0, b1)}")
'

FAULTS_BEFORE=$(dmesg 2>/dev/null | grep -cE "PERMISSION_FAULTS|Page fault" || true)
echo "[$(date +%T)] Pre-run dmesg faults=$FAULTS_BEFORE"
df -h /

if [[ "${FORCE_EVAL:-0}" != "1" && -s "$EVAL_OUT" ]]; then
  echo "[$(date +%T)] Step A: reusing existing $EVAL_OUT"
else
  echo "[$(date +%T)] Step A: 101-window multi-domain FP32-teacher eval on bpw3.5-v41-ptq..."
  "$PY" -u "$REPO/experiments/eval_inkling_v41_kl.py" \
    --src "$SRC" \
    --dst "$PTQ_DST" \
    --eval-set-dir "$EVAL_IDS" \
    --eval-split heldout \
    --teacher-set-cache "$TEACHER_CACHE" \
    --batch-windows 32 \
    --compare-v32-heldout "$W/inkling-hi2/stage8/eval/old_heldout.json" \
    --compare-v32-new "$W/inkling-hi2/stage8/eval/new_heldout.json" \
    --out "$EVAL_OUT" \
    --devices cuda:0 cuda:1 \
    --compute-dtype float32 \
    --transformers "$TFM" 2>&1 | tee "$OUT_ROOT/eval_101.log"
fi

echo "[$(date +%T)] Step B: 3-layer (0,12,18) QAD v4.1 pilot (continuous vs full_ptq)..."
"$PY" -u "$REPO/experiments/run_inkling_v41_qad.py" \
  --pilot \
  --src "$SRC" \
  --ptq-dir "$PTQ_DST" \
  --calib "$CALIB_TXT" \
  --workdir "$PILOT_WORK" \
  --layers 0,12,18 \
  --samples 64 \
  --val 8 \
  --seq-len 2048 \
  --batch 4 \
  --devices cuda:0,cuda:1 \
  --compute-dtype float32 \
  --qad-dtype float32 \
  --transformers "$TFM" \
  --out "$PILOT_OUT" 2>&1 | tee "$OUT_ROOT/qad_pilot.log"

FAULTS_AFTER=$(dmesg 2>/dev/null | grep -cE "PERMISSION_FAULTS|Page fault" || true)
echo "[$(date +%T)] Post-run dmesg faults=$FAULTS_AFTER (before=$FAULTS_BEFORE)"
rocm-smi -d 4,5 --showtemp --showmeminfo vram 2>/dev/null || true
df -h /
echo "[$(date +%T)] Step A + Step B COMPLETE."
