#!/usr/bin/env bash
# Passively waits for c2 (HIP 4 = PCI bus df) to be free (after V4QadBench.c2
# finishes), claims Hi2V4Microbench.c2, verifies PCI bus df, and runs
# ~/w4a8_runs/inkling-hi2/hi2v4_microbench (~15s). Never touches a2, b2, or /tmp.
set -euo pipefail

W="$HOME/w4a8_runs"
LEASE_DIR="$W/lanes/lease"
QUIET_DIR="$W/lanes/quiet-c2"
QUIET_FILE="$QUIET_DIR/Hi2V4Microbench"
OUT_DIR="$W/inkling-hi2/v4_qad_bench_c2"
BIN="$W/inkling-hi2/hi2v4_microbench"
VENV="$HOME/Apps/vllm/venv-7.14.0_0.34.0-rebase-1e1cac5340"
PY="$VENV/bin/python"
OWNER="Hi2V4Microbench"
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

echo "$OWNER $(date -Is) hi2v4_microbench on c2 (HIP 4, bus $BUS)" > "$LEASE_DIR/$LEASE.request"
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

LD_LIBRARY_PATH="$SITE/_rocm_sdk_libraries/lib:$SITE/_rocm_sdk_core/lib/host-math/lib:$SITE/_rocm_sdk_core/lib/rocm_sysdeps/lib:$SITE/_rocm_sdk_core/lib:$SITE/torch/lib:${LD_LIBRARY_PATH:-}" \
"$PY" -c '
import torch
torch.cuda.init()
assert torch.cuda.device_count() == 1
bus = "%02x" % torch.cuda.get_device_properties(0).pci_bus_id
assert bus == "df", f"unexpected PCI bus for HIP 4: {bus}"
print(f"Verified HIP 4 PCI bus: {bus}")
'

echo "[$(date +%T)] running $BIN..."
set +e
"$BIN" > "$OUT_DIR/microbench_gfx1030.log" 2>&1
rc=$?
set -e
echo "[$(date +%T)] microbench exited with rc=$rc"
cat "$OUT_DIR/microbench_gfx1030.log"
exit "$rc"
