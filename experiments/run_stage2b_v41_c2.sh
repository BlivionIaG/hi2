#!/usr/bin/env bash
# Stage 2b verification on par1-cs25 c2 (HIP 4 = PCI bus df):
#   Reuses Stage 2 layers 0..21, trains L22..23 with kl_layers=0,
#   runs final_kl_v4 with conservative LRs (no code flips), then eval_suite.py.
# Never touches a2, b2, or /tmp.
set -euo pipefail

W="$HOME/w4a8_runs"
LEASE_DIR="$W/lanes/lease"
QUIET_DIR="$W/lanes/quiet-c2"
QUIET_FILE="$QUIET_DIR/V41Stage2b"
REPO="$W/inkling-hi2/hi2-cptc"
STAGE1_DIR="$W/inkling-hi2/v41_stage1_c2"
STAGE2_DIR="$W/inkling-hi2/v41_stage2_c2"
OUT_DIR="$W/inkling-hi2/v41_stage2b_c2"
MODEL="/home/chenco_adm/.cache/huggingface/hub/models--Qwen--Qwen3.5-0.8B/snapshots/2fc06364715b967f1860aea9cf38778875588b17"
VENV="$HOME/Apps/vllm/venv-7.14.0_0.34.0-rebase-1e1cac5340"
PY="$VENV/bin/python"
OWNER="V41Stage2b"
LEASE="c2"
BUS="df"

mkdir -p "$LEASE_DIR" "$QUIET_DIR" "$OUT_DIR"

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
        f=$(free_gib "$BUS") || f=0
        [[ -z "$others" && "$f" -ge 28 ]] && return 0
        sleep 20
    done
}

echo "[$(date +%T)] waiting passively for c2 (*.c2/*.b4 free and $BUS >= 28 GiB free)..."
wait_c2_free

echo "$OWNER $(date -Is) stage2b v4.1 qad(kl_layers=0)+final_kl on c2 (HIP 4, bus $BUS)" > "$LEASE_DIR/$LEASE.request"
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
export HIP_VISIBLE_DEVICES=4
export LD_LIBRARY_PATH="$SITE/_rocm_sdk_libraries/lib:$SITE/_rocm_sdk_core/lib/host-math/lib:$SITE/_rocm_sdk_core/lib/rocm_sysdeps/lib:$SITE/_rocm_sdk_core/lib:$SITE/torch/lib:${LD_LIBRARY_PATH:-}"

"$PY" -c '
import torch
torch.cuda.init()
assert torch.cuda.device_count() == 1
bus = "%02x" % torch.cuda.get_device_properties(0).pci_bus_id
assert bus == "df", f"unexpected PCI bus for HIP 4: {bus}"
print(f"Verified HIP 4 PCI bus: {bus}")
'

echo "[$(date +%T)] Running Stage 2b-a: QAD(kl_layers=0, L0-21 reused) + Final-KL..."
"$PY" "$REPO/experiments/run_v41_qad_stage2.py" \
  --ptq-ckpt "$STAGE1_DIR/best_ptq_workdir/final_kl.pt" \
  --reuse-prefix-dir "$STAGE2_DIR/qad_lw_workdir/qad" \
  --kl-layers 0 \
  --final-lr-p 1e-3 \
  --final-lr-cb 1e-3 \
  --final-lr-cs 5e-4 \
  --workdir "$OUT_DIR" \
  --out "$OUT_DIR/qwen35_08b_v41_stage2b.json" \
  --teacher-cache "$STAGE1_DIR/teacher_cache.pt" \
  --device cuda:0 \
  --text-batch-size 2 2>&1 | tee "$OUT_DIR/stage2b_qad.log"

echo "[$(date +%T)] Running Stage 2b-b: Standardized multi-domain eval_suite..."
"$PY" "$REPO/experiments/eval_suite.py" run \
  --ref "$MODEL" \
  --candidate "v41_qad_lw=$OUT_DIR/qad_lw_workdir" \
  --candidate "v41_final_kl=$OUT_DIR/final_kl_workdir" \
  --out "$OUT_DIR/eval_suite_stage2b.json" \
  --teacher-cache "$STAGE1_DIR/teacher_cache.pt" \
  --device cuda:0 \
  --eval-dtype float32 \
  --text-batch-size 2 \
  --gen-batch-size 8 2>&1 | tee "$OUT_DIR/stage2b_eval.log"

echo "[$(date +%T)] Stage 2b complete."
