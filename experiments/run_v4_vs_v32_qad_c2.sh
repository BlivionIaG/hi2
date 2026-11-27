#!/usr/bin/env bash
# Lease-compliant c2 (HIP 4,5 = PCI buses df,e2) runner for v4.0 + QAD vs v3.2 + QAD
# on Qwen3.5-0.8B. Checks no *.c2 or *.b4 holder exists and df,e2 each have >= 28 GiB
# free, verifies torch HIP -> PCI mapping ['df', 'e2'], monitors GPU[4,5] thermals
# and page faults, and never touches a2 (0,1) or b2 (2,3) or /tmp.
set -euo pipefail

W="$HOME/w4a8_runs"
LEASE_DIR="$W/lanes/lease"
QUIET_DIR="$W/lanes/quiet-c2"
QUIET_FILE="$QUIET_DIR/V4QadBench"
OUT_DIR="$W/inkling-hi2/v4_qad_bench_c2"
REPO="$W/inkling-hi2/hi2-cptc"
VENV="$HOME/Apps/vllm/venv-7.14.0_0.34.0-rebase-1e1cac5340"
PY="$VENV/bin/python"
OWNER="V4QadBench"
LEASE="c2"
BUSES="df e2"

mkdir -p "$LEASE_DIR" "$QUIET_DIR" "$OUT_DIR"

mine() { [[ "$(head -c ${#OWNER} "$LEASE_DIR/$LEASE.request" 2>/dev/null || true)" == "$OWNER" ]]; }

QUIET_PID=""
CMD_PID=""
cleanup() {
    [[ -n "$CMD_PID" ]] && kill "$CMD_PID" 2>/dev/null || true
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

fault_count() {
    local out
    out=$(sudo -n journalctl -k -b --no-pager 2>/dev/null) || return 1
    { grep -i "page fault" <<< "$out" | grep -Ec "amdgpu 0000:(df|e2):00\.0"; } || true
}

temps() {
    rocm-smi --showtemp 2>/dev/null \
        | grep -E "^GPU\[(4|5)\].*Temperature" \
        | grep -oE "[0-9]+(\.[0-9]+)?$" || true
}

others=$(ls "$LEASE_DIR"/*.c2 "$LEASE_DIR"/*.b4 2>/dev/null | grep -v "/$OWNER.$LEASE$" || true)
if [[ -n "$others" ]]; then
    echo "REFUSING: c2/b4 lease busy: $others" >&2
    exit 3
fi
for b in $BUSES; do
    f=$(free_gib "$b") || f=0
    if ((f < 28)); then
        echo "REFUSING: PCI bus $b has only ${f} GiB free (< 28 GiB)" >&2
        exit 3
    fi
done

echo "$OWNER $(date -Is) Qwen3.5-0.8B 3.5bpw QAD v4 vs v3.2 on c2 (HIP 4,5)" > "$LEASE_DIR/$LEASE.request"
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
export HIP_VISIBLE_DEVICES=4,5
export OMP_NUM_THREADS=8
export OPENBLAS_NUM_THREADS=8
export MKL_NUM_THREADS=8
export PYTHONPATH="$REPO:${PYTHONPATH:-}"

# Verify HIP 4,5 resolve to PCI buses df, e2
"$PY" -c '
import torch
torch.cuda.init()
assert torch.cuda.device_count() == 2, f"expected 2 GPUs, got {torch.cuda.device_count()}"
buses = ["%02x" % torch.cuda.get_device_properties(i).pci_bus_id for i in range(2)]
assert buses == ["df", "e2"], f"unexpected PCI buses: {buses}"
print(f"Verified c2 PCI buses: {buses}")
'

f0=$(fault_count) || f0="unavailable"
echo "[$(date +%T)] page faults df+e2 before: $f0; temps: $(temps | tr '\n' ' ')"

cd "$REPO"
(
    flock -w 900 9
    sleep 30
) 9> "$W/boot.lock" &

"$PY" experiments/v4_vs_v32_qad_a2.py \
    --workdir "$OUT_DIR/work" \
    --out "$OUT_DIR/qwen35_08b_v4_vs_v32_qad.json" \
    --devices cuda:0,cuda:1 \
    "$@" &
CMD_PID=$!

maxt=0
prev=0
aborted=""
while kill -0 "$CMD_PID" 2>/dev/null; do
    t=$(temps | sort -n | tail -1)
    t=${t:-0}
    mean=$(awk -v a="$t" -v b="$prev" 'BEGIN{printf "%.1f", (a+b)/2}')
    if (( $(awk -v a="$t" -v m="$maxt" 'BEGIN{print (a>m)}') )); then maxt=$t; fi
    if (( $(awk -v a="$t" -v m="$mean" 'BEGIN{print (a>=95 || m>=90)}') )); then
        aborted="thermal: $t C (mean $mean C)"
    fi
    if [[ "$f0" != "unavailable" ]]; then
        f=$(fault_count) || f=$f0
        ((f > f0)) && aborted="new GPU page fault on df/e2 ($f0 -> $f)"
    fi
    if [[ -n "$aborted" ]]; then
        echo "[$(date +%T)] ABORT: $aborted" >&2
        pkill -TERM -P "$CMD_PID" 2>/dev/null || true
        kill -TERM "$CMD_PID" 2>/dev/null || true
        sleep 5
        pkill -KILL -P "$CMD_PID" 2>/dev/null || true
        kill -KILL "$CMD_PID" 2>/dev/null || true
        break
    fi
    prev=$t
    sleep 5
done

wait "$CMD_PID"
rc=$?
CMD_PID=""
f1=$(fault_count) || f1="unavailable"
echo "[$(date +%T)] exit=$rc max_temp=${maxt}C faults_after=$f1 (before=$f0)"
[[ -z "$aborted" ]] || exit 9
exit "$rc"
