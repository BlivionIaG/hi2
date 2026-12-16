# Agent & Developer Operational Guide (`hix2`)

Operational rules for agents and contributors modifying, building, and qualifying `hix2` on target `gfx1030` hardware.

## Non-Negotiable Invariants

1. **Never Trade Quality for Speed:**
   - Keep FP32 accumulation (`v_dot2_f32_f16`, `v_dot4_i32_i8`/`sdot4`, RMSNorm, AttnRes, MessageGate, softmax/log-scaling, Sconv, DSpark, softcap `30.0`).
   - Preserve deterministic left-to-right rank-ordered FP32 TP reduction (`rank 0 -> 1 -> ... -> W-1`).
   - Preserve exact `HI2 v4.1` `col_off` / `act_offset` 128-tile alignment and codebooks, lossless DSpark rejection sampling, and the `>= 100K` (`131,072` `128K`) minimum context contract.
2. **Zero ROCm in Production Runtime:**
   - Native `./zig-out/bin/hix2-smoke` (`ldd`) must link **only** `linux-vdso.so.1`, `libc.so.6`, and `/lib64/ld-linux-x86-64.so.2`.
   - Static `x86_64-linux-musl` builds (`./zig-out/bin/hix2`) must report `statically linked`, and runtime `/proc/self/maps` must report `zero_rocm_maps=true`.
   - **Policy on `--backend hip` (`HipThin`):** Kept **strictly for profiler (`rocprofv3`/`rocprof`) and debugger (`rocgdb`) compatibility** until a native `hix2` profiler/debugger exists; it is not a production target and is disabled in static `musl` / distroless builds.
3. **RDNA2 (`gfx1030`) ISA Rules (`kernels/check_isa.py`):**
   - Every offline `.hsaco` kernel must pass `wave=32` and `scratch=0B`.
   - Zero `flat_load_` in prefill attention, L3 combine, L3 multi-query decode, P2P kernels, and ViT cell-packing kernels (`hix2_vit_rgb_to_cells`, `hix2_vit_nv12_to_cells`).
   - Keep `hix2_decode_megakernel` at `vgpr <= 128` (`>= 2` waves/SIMD).
4. **Honest Telemetry & Eviction Gate:**
   - Every GPU verification run must pass `kfd_evicted_ms_delta=0 ms`.
   - Never claim `DMESG_CLEAN` without actually running `dmesg` (unprivileged accounts cannot read kernel ring buffers; rely on `evicted_ms` + `ebpf_monitor`).

## Test Server & Sync Workflow (`par1-cs25`)

- **Build & GPU host:** `par1-cs25` (`192.168.1.84`), SSH key `~/.ssh/id_ed25519_ansible`. **Never connect to `192.168.1.176`** (different host, not ours).
- **GPU selection on `par1-cs25`:** Always check idle GPUs first and **never run on HIP 0 or HIP 5** (W7800s on that machine). Use V620s via `--gpus <N>` (e.g. `2`, `3`, `4`) or `--gpus <csv>` for TP (e.g. `4,5` or `4,5,6,7`).
- **Local-first workflow:** Edit locally in this repo, then sync and run remotely with Zig `0.17.1` (`/home/chenco_adm/Apps/zig/0.17.1/zig`):

```bash
rsync -avz --delete \
  --exclude='.git/' --exclude='zig-out/' --exclude='.zig-cache/' \
  -e "ssh -i ~/.ssh/id_ed25519_ansible" \
  ./ chenco_adm@par1-cs25:/home/chenco_adm/hix2/
```

## Verification Checklist

```bash
# 1. ISA audit, native release build, unit tests, and linkage check
zig build isa-audit
zig build -Doptimize=ReleaseFast
zig build test --summary all
ldd ./zig-out/bin/hix2-smoke

# 2. Core CLI & single/multi-GPU parity + ABBA gates (never HIP 0/5 on par1-cs25)
./zig-out/bin/hix2 --help
./zig-out/bin/hix2 test smoke --gpus 4
./zig-out/bin/hix2 test ebpf --gpus 4
./zig-out/bin/hix2 test decode contract --gpus 2
./zig-out/bin/hix2 test prefill --gpus 2
./zig-out/bin/hix2 test vision --gpus 2
./zig-out/bin/hix2 bench sched --gpus 2
./zig-out/bin/hix2 test server --gpus 2
./zig-out/bin/hix2 test server --gpus 2 --max-active-seqs 12 --prefill-chunk 512
./zig-out/bin/hix2 test spec --gpus 4
./zig-out/bin/hix2 test p2p --gpus 4,5
./zig-out/bin/hix2 test p2p --gpus 4,5,6,7
./zig-out/bin/hix2 test tp --gpus 4,5
./zig-out/bin/hix2 test tp --gpus 4,5,6,7
./zig-out/bin/hix2 bench sched --gpus 4,5
./zig-out/bin/hix2 bench sched --gpus 4,5,6,7
./zig-out/bin/hix2 test server --gpus 4,5
python3 tools/pr_receipt.py --mode check --gpu 3 --prefill-len 32768,131072

# 3. Static musl + distroless container verification
zig build ebpf
zig build -Doptimize=ReleaseFast -Dtarget=x86_64-linux-musl
file ./zig-out/bin/hix2
docker build --target prebuilt -t hix2:distroless .
docker run --rm hix2:distroless --help
VID_GID=$(getent group video | cut -d: -f3); REN_GID=$(getent group render | cut -d: -f3)
docker run --rm --device=/dev/kfd --device=/dev/dri --group-add "$VID_GID" --group-add "$REN_GID" --ulimit memlock=-1:-1 hix2:distroless test spec --gpus 4
docker run --rm --device=/dev/kfd --device=/dev/dri --group-add "$VID_GID" --group-add "$REN_GID" --ulimit memlock=-1:-1 hix2:distroless test vision --gpus 2
docker run --rm --device=/dev/kfd --device=/dev/dri --group-add "$VID_GID" --group-add "$REN_GID" --ulimit memlock=-1:-1 hix2:distroless test tp --gpus 4,5
docker run --rm --device=/dev/kfd --device=/dev/dri --group-add "$VID_GID" --group-add "$REN_GID" --ulimit memlock=-1:-1 --security-opt seccomp=unconfined hix2:distroless test server --gpus 4,5
```

Restore native glibc binaries in `zig-out/` (`zig build -Doptimize=ReleaseFast`) if continuing native dev runs after a `musl` build.
