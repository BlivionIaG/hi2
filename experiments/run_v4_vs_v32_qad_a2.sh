#!/usr/bin/env bash
# Lease-compliant a2 (HIP 0,1 = PCI buses d1,d4) runner for v4.0 + QAD vs v3.2 + QAD
# on Qwen3.5-0.8B. Waits until HI2Inkling.a2 (or any other *.a2 holder) exits and
# both d1 and d4 have >= 28 GiB free VRAM. Never touches b4 (HIP 2-5) or /tmp.
set -euo pipefail

W="$HOME/w4a8_runs"
LEASE_DIR="$W/lanes/lease"
QUIET_DIR="$W/lanes/quiet-a2"
QUIET_FILE="$QUIET_DIR/V4QadBench"
OUT_DIR="$W/inkling-hi2/v4_qad_bench"
REPO="$W/inkling-hi2/hi2-cptc"
VENV="$HOME/Apps/vllm/venv-7.14.0_0.34.0-rebase-1e1cac5340"
PY="$VENV/bin/python"
OWNER="V4QadBench"
LEASE="a2"
BUSES="d1 d4"

mkdir -p "$LEASE_DIR" "$QUIET_DIR" "$OUT_DIR"

mine() { [[ "$(head -c ${#OWNER} "$LEASE_DIR/$LEASE.request" 2>/dev/null || true)" == "$OWNER" ]]; }

QUIET_PID=""
cleanup() {
    [[ -n "$QUIET_PID" ]] && kill "$QUIET_PID" 2>/dev/null || true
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

wait_a2_free() {
    while :; do
        others=$(ls "$LEASE_DIR"/*."$LEASE" 2>/dev/null | grep -v "/$OWNER.$LEASE$" || true)
        ok=1
        for b in $BUSES; do
            f=$(free_gib "$b") || f=0
            ((f >= 28)) || ok=0
        done
        [[ -z "$others" && "$ok" -eq 1 ]] && return 0
        sleep 30
    done
}

# Wait passively until HI2Inkling.a2 (or any other holder) finishes without
# overwriting a2.request prematurely.
echo "[$(date +%T)] waiting passively for a2 (*.a2 holder free and d1/d4 >= 28 GiB free)..."
wait_a2_free

echo "$OWNER $(date -Is) Qwen3.5-0.8B 3.5bpw QAD v4 vs v3.2, HIP 0,1, waits for *.a2" > "$LEASE_DIR/$LEASE.request"
wait_a2_free

echo "$OWNER $$ slot=$LEASE" > "$LEASE_DIR/$LEASE.holder.tmp" && mv "$LEASE_DIR/$LEASE.holder.tmp" "$LEASE_DIR/$OWNER.$LEASE"
(
    while :; do
        touch "$QUIET_FILE"
        sleep 240
    done
) &
QUIET_PID=$!

unset ROCR_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES || true
SITE=$("$PY" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')
export LD_LIBRARY_PATH="$SITE/_rocm_sdk_libraries/lib:$SITE/_rocm_sdk_core/lib/host-math/lib:$SITE/_rocm_sdk_core/lib/rocm_sysdeps/lib:$SITE/_rocm_sdk_core/lib:$SITE/torch/lib:${LD_LIBRARY_PATH:-}"
export HIP_VISIBLE_DEVICES=0,1
export OMP_NUM_THREADS=8
export OPENBLAS_NUM_THREADS=8
export MKL_NUM_THREADS=8

# Verify HIP 0,1 resolve to PCI buses d1, d4
"$PY" -c '
import torch
torch.cuda.init()
buses = ["%02x" % torch.cuda.get_device_properties(i).pci_bus_id for i in range(2)]
assert buses == ["d1", "d4"], f"unexpected PCI buses: {buses}"
print(f"Verified a2 PCI buses: {buses}")
'

export PYTHONPATH="$REPO:${PYTHONPATH:-}"
cd "$REPO"
# Hold boot.lock briefly only across startup / weight load so b4 jobs aren't blocked for hours.
(
    flock -w 900 9
    sleep 60
) 9> "$W/boot.lock" &

exec "$PY" experiments/v4_vs_v32_qad_a2.py \
    --workdir "$OUT_DIR/work" \
    --out "$OUT_DIR/qwen35_08b_v4_vs_v32_qad.json" \
    --devices cuda:0,cuda:1 \
    "$@"
