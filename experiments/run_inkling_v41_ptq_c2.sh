#!/usr/bin/env bash
# Inkling-2-Mini 3.5 bpw HI2 v4.1 PTQ + FP32-Teacher Evaluation on par1-cs25 c2 (HIP 4,5 = PCI df, e2).
# Never touches a2, b2, or /tmp.
set -euo pipefail

W="$HOME/w4a8_runs"
LEASE_DIR="$W/lanes/lease"
QUIET_DIR="$W/lanes/quiet-c2"
OWNER="HI2V41Inkling"
QUIET_FILE="$QUIET_DIR/$OWNER"
REPO="$W/inkling-hi2/hi2-cptc"
TFM="$W/pydeps/tfm-main"
SRC="$HOME/hfcache/inkling2-mini"
STATS_DIR="$W/inkling-hi2/stage8/cache/stats/1c05567dbd0073ffe31a3af7"
TEACHER_DIR="$W/inkling-hi2/stage4/teacher"
CALIB_DIR="$W/inkling-hi2/stage4/calib"
OUT_ROOT="$W/inkling-hi2/inkling_v41"
DST="$OUT_ROOT/bpw3.5-v41-ptq"
WORK="$OUT_ROOT/work_ptq"
EVAL_OUT="$OUT_ROOT/eval_ptq_fp32_teacher.json"

VENV="$HOME/Apps/vllm/venv-7.14.0_0.34.0-rebase-1e1cac5340"
PY="$VENV/bin/python"
LEASE="c2"
BUS0="df"
BUS1="e2"

mkdir -p "$LEASE_DIR" "$QUIET_DIR" "$OUT_ROOT" "$WORK"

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

echo "$OWNER $(date -Is) Inkling-2-Mini 3.5 bpw HI2 v4.1 PTQ + FP32-teacher KL eval on c2 (HIP 4,5 = bus $BUS0,$BUS1)" > "$LEASE_DIR/$LEASE.request"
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
assert torch.cuda.device_count() == 2, f"expected 2 GPUs, got {torch.cuda.device_count()}"
b0 = "%02x" % torch.cuda.get_device_properties(0).pci_bus_id
b1 = "%02x" % torch.cuda.get_device_properties(1).pci_bus_id
assert {b0, b1} == {"df", "e2"}, f"unexpected PCI buses for HIP 4,5: {(b0, b1)}"
print(f"Verified HIP 4,5 PCI buses: {(b0, b1)}")
'

FAULTS_BEFORE=$(dmesg 2>/dev/null | grep -cE "PERMISSION_FAULTS|Page fault" || true)
echo "[$(date +%T)] Pre-run dmesg faults=$FAULTS_BEFORE"
rocm-smi -d 4,5 --showtemp --showmeminfo vram 2>/dev/null || true
df -h /

echo "[$(date +%T)] Step A: Running Inkling-2-Mini 3.5 bpw HI2 v4.1 PTQ..."
"$PY" -u "$REPO/experiments/quantize_inkling_v41.py" \
  --src "$SRC" \
  --stats-dir "$STATS_DIR" \
  --dst "$DST" \
  --workdir "$WORK" \
  --target-bpw 3.5 \
  --codebook gauss_lm \
  --act-order \
  --refine-passes 2 \
  --damp 0.01 \
  --devices cuda:0,cuda:1 \
  --expert-batch "${EXPERT_BATCH:-64}" \
  --clean-layers 2>&1 | tee "$OUT_ROOT/ptq_v41.log"

echo "[$(date +%T)] Step B: Running FP32-Teacher KL Evaluation (mixed, wiki, pydocs)..."
"$PY" -u "$REPO/experiments/eval_inkling_v41_kl.py" \
  --src "$SRC" \
  --dst "$DST" \
  --teacher-dir "$TEACHER_DIR" \
  --calib-dir "$CALIB_DIR" \
  --out "$EVAL_OUT" \
  --splits mixed wiki pydocs \
  --devices cuda:0 cuda:1 \
  --compute-dtype float32 \
  --transformers "$TFM" 2>&1 | tee "$OUT_ROOT/eval_ptq_v41.log"

FAULTS_AFTER=$(dmesg 2>/dev/null | grep -cE "PERMISSION_FAULTS|Page fault" || true)
echo "[$(date +%T)] Post-run dmesg faults=$FAULTS_AFTER (before=$FAULTS_BEFORE)"
rocm-smi -d 4,5 --showtemp --showmeminfo vram 2>/dev/null || true
df -h /
echo "[$(date +%T)] Inkling-2-Mini v4.1 PTQ + Eval COMPLETE."
