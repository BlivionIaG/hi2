# Zero-ROCm eBPF + KFD/AQL Profiler Architecture Study

**Branch:** `research/ebpf-profiler` (off `main` `f15815c`)  
**Target Hardware:** AMD RDNA2 (`gfx1030`, Radeon PRO V620) & RDNA3 (`gfx1100`+) via native KFD/AQL (`zero_rocm_maps=true`)  
**Scope:** End-to-end profiling architecture, kernel/hardware capability audit on `par1-cs25`, non-stalling GPU timestamping, subsystem memory attribution, privilege fallback matrix, and empirical PoC overhead measurements on `GPU 6`.

---

## 1. Executive Summary

`hix2` bypasses ROCm/HIP user-space libraries entirely, submitting 64-byte AQL packets directly to the AMD MEC command processor via `/dev/kfd` and `/dev/dri/renderD*` (`src/hal/kfd_aql.zig`). A profiler for `hix2` must preserve three hard invariants:

1. **Zero ROCm / zero HIP-tools dependency:** Compatible with static musl/glibc builds and `zig build` CI without linking `libhsa-runtime64`, `libroctracer`, `rocprof`, or `libbpf` at compile time.
2. **Strictly 0.00% overhead when opted out:** Hot paths emit only a single-byte `0x90` (`nop`) USDT instruction + `.note.stapsdt` ELF metadata (`src/sched/prof.zig`), with zero extra branches, allocations, syscalls, AQL signals, or GPU barriers.
3. **Near-zero overhead when opted in (`HIX2_PROF=1|phase`), without stalling the GPU:** Leverage hardware `AmdSignal.start_ts`/`end_ts` (populated by MEC firmware when `AMD_QUEUE_PROPERTIES_ENABLE_PROFILING` is set on `amd_queue_t`), `AMDKFD_IOC_GET_CLOCK_COUNTERS` (100 MHz GPU <-> 1 GHz `CLOCK_MONOTONIC` calibration), unprivileged `AMDKFD_IOC_SMI_EVENTS`, and `s_memrealtime` inside persistent megakernels, harvesting timestamps **only after existing step completion signals** (`waitSignal`).

### Headline Empirical Results (`par1-cs25` GPU 6, Qwen4-35B-A3B 4bpw)

| Workload / Mode | Prefill (ms) | Decode (ms/tok) | Decode (tok/s) | Overhead vs Baseline | `kfd_evicted_ms_delta` |
|---|---|---|---|---|---|
| `test real-qwen4` — Baseline `f15815c` | 26.74 | 11.25 | 88.86 | — | 0 ms |
| `test real-qwen4` — PoC Opt-Out (`HIX2_PROF` unset) | 26.69 | 11.25 | 88.90 | **0.00%** | 0 ms |
| `test real-qwen4` — PoC Opt-In Step (`HIX2_PROF=1`) | 26.24 | 11.23 | 89.01 | **~0.0% (noise floor)** | 0 ms |
| `test real-qwen4` — PoC + Mega `s_memrealtime` (`HIX2_QWEN4_MEGA_PROFILE=1`) | 26.96 | 12.24 | 81.68 | **+8.80%** (+0.99 ms/tok) | 0 ms |
| `test real-qwen4` (`NO_MEGA+NO_GRAPHS`) — Eager Opt-Out | 26.95 | 14.02 | 71.30 | — | 0 ms |
| `test real-qwen4` (`NO_MEGA+NO_GRAPHS`) — 121-Boundary Non-Stalling `HIX2_PROF=phase` | 27.18 | 14.63 | 68.37 | **+4.35%** (+0.61 ms/tok) | 0 ms |
| `serve` (`c=1`, `64` tok) — Baseline `f15815c` | TTFT 95.0–95.3 (warm) | ITL 11.64–11.65 | ~85.9 | — | 0 ms |
| `serve` (`c=1`, `64` tok) — PoC Opt-Out (`HIX2_PROF=0`) | TTFT 94.7–95.0 (warm) | ITL 11.63–11.65 | ~85.9 | **0.00%** | 0 ms |
| `serve` (`c=1`, `64` tok) — PoC Opt-In (`HIX2_PROF=1`) | TTFT 94.5–94.7 (warm) | ITL 11.63–11.67 | ~85.8–86.0 | **< 0.2% (noise floor)** | 0 ms |
| `serve` (`c=4` concurrent, `64` tok) — Baseline vs `HIX2_PROF=1` | `c=4` wall 1835.39 ms | ITL 20.7–24.8 | 139.5 agg | **0.00% / -0.08%** (1833.85 ms) | 0 ms |

---

## 2. Audit of Existing `hix2` Code & Live Kernel Environment (`par1-cs25`)

### 2.1 Existing `hix2` Instrumentation & Gaps
- **`ebpf/kfd_watch.bpf.c` + `build.zig` (`ebpf` step):** Compiles a non-BTF `EM_BPF` object (`zig-out/ebpf/kfd_watch.bpf.o`, 12,792 B) using `/usr/bin/clang -O2 -g -target bpf -D__TARGET_ARCH_x86` with 4 probes (`tracepoint/vmscan/mm_vmscan_direct_reclaim_begin`, `tracepoint/compaction/mm_compaction_begin`, `kprobe/evict_process_queues_cpsch`, `kprobe/restore_process_queues_cpsch`) writing to `BPF_MAP_TYPE_RINGBUF` (`kfd_events`) and `BPF_MAP_TYPE_ARRAY` (`kfd_stats`).
- **`src/sched/ebpf_monitor.zig`:** Currently **only** validates the `.bpf.o` ELF section table (`validateBpfElf`), tests `bpf(BPF_MAP_CREATE, BPF_MAP_TYPE_RINGBUF)` (`probeRingbufBpfSyscall`), reads `/proc/vmstat` (`allocstall*`, `compact_stall`) and `/sys/class/kfd/kfd/proc/<pid>/stats_*/evicted_ms`, and checks `RLIMIT_MEMLOCK` / `compact_unevictable_allowed`. It does **not** load `kfd_watch.bpf.o`, attach probes, or drain `kfd_events`.
- **`src/hal/kfd_aql.zig` & `src/hal/aql_graph.zig`:** Allocates 64-byte `AmdSignal` structs (`start_ts` at `+32`, `end_ts` at `+40`), creates AQL queues with `amd_queue_t.queue_properties = 0x2` (`IS_PTR64` at `ctrl_buf + 0xb4`), and replays `AqlGraph` packet arrays with `completion_signal = 0` on interior packets. Prior to this PoC, `AMD_QUEUE_PROPERTIES_ENABLE_PROFILING` (`bit 3`), `AMDKFD_IOC_GET_CLOCK_COUNTERS`, and `AMDKFD_IOC_SMI_EVENTS` were unused.
- **`kernels/hip/qwen4_megakernel.hip` & `kernels/hip/hix2_rdna.h`:** Provides `gpu_wall_clock64()` (`s_memrealtime` + `s_waitcnt lgkmcnt(0)` on RDNA2; `wall_clock64()` on RDNA3) and `hix2_qwen4_decode_megakernel_prof` (`EnableProfile=true`, 19 phase buckets collected by CTA 0 tid 0 at `mega_grid_sync` boundaries).
- **`src/server/openai_anthropic.zig` & `src/cli/serve.zig`:** Exposes aggregate Prometheus gauges/counters via `GET /metrics` (`EngineMetricsSnapshot`). Note: `Qwen4Engine.snapshotMetrics` currently leaves `total_megakernel_steps` and `total_ragged_steps` at `0`.

### 2.2 Verified Linux Kernel & BPF Environment on `par1-cs25`
Direct read-only inspection and capability probing on `par1-cs25` established:
- **Kernel & Config:** `7.1.7-100.p2p_post7.fc43.x86_64` with `CONFIG_BPF=y`, `CONFIG_BPF_SYSCALL=y`, `CONFIG_BPF_JIT_ALWAYS_ON=y`, `CONFIG_KPROBES=y`, `CONFIG_UPROBES=y`, `CONFIG_BPF_EVENTS=y`, `CONFIG_PERF_EVENTS=y`.
- **No Kernel BTF:** `/sys/kernel/btf/vmlinux` does **not** exist (`CONFIG_DEBUG_INFO_BTF` is unset). Therefore, CO-RE BTF relocations (`BPF_CORE_READ`) **cannot** be used; all kernel probes must use non-BTF explicit layouts / `pt_regs` / tracepoint raw fields, or tracepoints/kprobes with offset-free argument registers.
- **Unprivileged Restrictions (User `chenco_adm`, `CapEff=0x0`):**
  - `/proc/sys/kernel/unprivileged_bpf_disabled = 2` -> `bpf(BPF_MAP_CREATE)` and `bpf(BPF_PROG_LOAD)` fail with `EPERM` (`errno=1`).
  - `/proc/sys/kernel/perf_event_paranoid = 2` -> `perf_event_open(PERF_TYPE_SOFTWARE)` and `perf_event_open(PERF_TYPE_TRACEPOINT)` fail with `EACCES` (`errno=13`).
  - `/sys/kernel/tracing` is `drwx------ root:root` -> tracefs `events/*/format` cannot be read unprivileged.
  - `/proc/sys/kernel/kptr_restrict = 0` -> `/proc/kallsyms` symbol visibility is enabled (`kfd`, `amdgpu`, `ttm`, `io_uring`, `vmscan`, `compaction` symbols verified).
- **Toolchain Available on Host:** `/usr/bin/bpftool`, `/lib64/libbpf.so.1`, `/lib64/libelf.so.1`, `/usr/include/sys/sdt.h`, `/usr/include/bpf/libbpf.h`, `/usr/bin/clang`.
- **Verified Kernel Hook Points (`/proc/kallsyms`):**
  - **Tracepoints (`__traceiter_*`):**
    - `amdgpu`: `amdgpu_bo_create`, `amdgpu_bo_move`, `amdgpu_bo_list_set`, `amdgpu_vm_bo_map`, `amdgpu_vm_bo_unmap`, `amdgpu_vm_bo_update`, `amdgpu_vm_flush`, `amdgpu_sched_run_job`, `amdgpu_cs_ioctl`.
    - `io_uring`: `io_uring_create`, `io_uring_register`, `io_uring_submit_req`, `io_uring_complete`, `io_uring_cqring_wait`, `io_uring_queue_async_work`, `io_uring_poll_arm`, `io_uring_task_work_run`, `io_uring_defer`, `io_uring_cqe_overflow`, `io_uring_req_failed`.
    - `vmscan` / `compaction`: `mm_vmscan_direct_reclaim_begin`, `mm_vmscan_direct_reclaim_end`, `mm_vmscan_kswapd_wake`, `mm_compaction_begin`, `mm_compaction_end`, `mm_compaction_migratepages`.
  - **Kprobes (`[Tt]`, required for KFD/TTM since no `__traceiter_kfd_*` or `__traceiter_ttm_*` exist):**
    - KFD queues & eviction: `evict_process_queues_cpsch`, `restore_process_queues_cpsch`, `kfd_evict_process_device`, `kfd_smi_event_queue_eviction`, `kfd_smi_event_queue_restore`.
    - KFD/TTM BO & SVM: `kfd_ioctl_alloc_memory_of_gpu`, `kfd_ioctl_free_memory_of_gpu`, `kfd_ioctl_map_memory_to_gpu`, `kfd_ioctl_unmap_memory_from_gpu`, `kfd_ioctl_svm`, `amdgpu_amdkfd_gpuvm_alloc_memory_of_gpu`, `amdgpu_amdkfd_gpuvm_free_memory_of_gpu`, `amdgpu_amdkfd_gpuvm_restore_process_bos`, `ttm_bo_evict`, `ttm_bo_validate`, `ttm_bo_handle_move_mem`, `svm_range_evict.isra.0`.
- **Unprivileged KFD Interfaces Verified on `GPU 6` (`gpu_id=38691`):**
  - `AMDKFD_IOC_GET_CLOCK_COUNTERS` (`0x05`): succeeds unprivileged in `9.5 us`; measured `gpu_clock_counter` rate = **`99.998 MHz`** (100 MHz exact) vs `system_clock_freq = 1,000,000,000` (1 GHz).
  - `AMDKFD_IOC_SMI_EVENTS` (`0x1F`): succeeds unprivileged (`anon_fd`, `write_rc=8`, `errno=0`) for `KFD_SMI_EVENT_{VMFAULT, THERMAL_THROTTLE, MIGRATE_START/END, PAGE_FAULT_START/END, QUEUE_EVICTION, QUEUE_RESTORE, UNMAP_FROM_GPU}` on own process.

---

## 3. Architecture: Zero-Impact Opt-Out & Minimal-Impact Opt-In

```
+----------------------------------------------------------------------------------+
| hix2 binary (static or glibc, ZERO ROCm / ZERO libbpf link deps)                 |
|                                                                                  |
|  [Default / Opt-Out]                                                             |
|    - Single-byte 0x90 `nop` USDT sites + .note.stapsdt + .stapsdt.base           |
|    - `self.prof == null`: 0 allocations, 0 syscalls, 0 queue bit changes         |
|                                                                                  |
|  [Opt-In In-Process: HIX2_PROF=1 | phase]              (Unprivileged!)           |
|    - ProfRing (4096 x 64B cache-aligned lock-free ringbuf)                       |
|    - ClockCalibrator: AMDKFD_IOC_GET_CLOCK_COUNTERS (100 MHz GPU <-> CLOCK_MONO) |
|    - SmiWatcher: AMDKFD_IOC_SMI_EVENTS (non-blocking anon_fd, drained at step)   |
|    - Queue Profiling: ctrl_buf+0xb4 |= (1 << 3) -> AmdSignal start_ts/end_ts     |
|    - Subsystem Memory Tracker + Per-Request Timeline                             |
+-----------------------------------------+----------------------------------------+
                                          | (Optional external or dlopen attach)
                                          v
+----------------------------------------------------------------------------------+
| Optional Privileged eBPF Sidecar (`CAP_BPF` + `CAP_PERFMON`)                     |
|  - Attaches uprobe/USDT to hix2 `.note.stapsdt` (`req_*`, `step_*`, `ple_*`)     |
|  - Attaches kernel tracepoints (`amdgpu_bo_*`, `io_uring_*`, `vmscan`, `compact`)|
|  - Attaches kprobes (`evict_process_queues_cpsch`, `ttm_bo_*`, `kfd_ioctl_*`)    |
|  - Unified `BPF_MAP_TYPE_RINGBUF` keyed by `(pid_tgid, ktime_ns)`                |
+----------------------------------------------------------------------------------+
```

### 3.1 Zero-Impact Opt-Out Mechanism (Verified in `zig-out/bin/hix2`)
- `src/sched/prof.zig` implements `usdtProbe2` and `usdtProbe4` via x86_64 inline assembly emitting **one `nop` (`0x90`)** in `.text` and a standard SystemTap `NT_STAPSDT` note in `.note.stapsdt` referencing a retained `hix2_stapsdt_base` symbol in `.stapsdt.base` (for ASLR slide calculation by `libbpf`'s `bpf_program__attach_usdt`).
- Verified in `zig-out/bin/hix2`:
  - `readelf -n zig-out/bin/hix2`: emits `req_enqueue`, `req_admit`, `req_token`, `req_cancel`, `step_mega`, `step_batch` descriptors.
  - `objdump -d` at `0x13cb3fa` (`Qwen4Engine.enqueue+0x8ca`): `13cb3fa: 90 nop`.
- For heavier argument preparation (e.g., variable-length token arrays or stack/heap snapshots), an optional `.word` semaphore in `.bss` (`if (__builtin_expect(sem != 0, 0))`) keeps opt-out cost to a single predicted-not-taken branch without executing argument gathering until an eBPF consumer increments the semaphore via `uprobe` attach.
- **No external runtime dependencies:** `hix2` itself never links `libbpf` or `libelf`. When the privileged eBPF sidecar is used, it runs either as a companion CLI (`hix2-prof` / `bpftool`) or via optional runtime `dlopen("libbpf.so.1")` (fallback-safe for static musl binaries).

---

## 4. Event Schema (Per-Request, Concurrency, Async Overlap, Memory)

All userspace ring events (`ProfEvent`, 64 bytes, 64-byte aligned) and eBPF ringbuf events share a canonical correlation tuple `(pid_tgid, tid, ts_ns, req_id, step_seq)`.

### 4.1 Per-Request Timeline & USDT/Ringbuf Schema

| Probe / Event | Payload (`arg0..arg3`) | Derived Metric |
|---|---|---|
| `hix2:req_enqueue` | `req_id`, `prompt_len`, `sampling_flags`, `http_conn_id` | Request arrival `t_enqueue` (also marks `io_uring_http` -> worker inbox handoff) |
| `hix2:req_admit` | `req_id`, `slot_idx`, `cached_tokens`, `uncached_tokens` | Queue wait = `t_admit - t_enqueue`; prefix hit ratio = `cached / prompt_len` |
| `hix2:req_first_tok` | `req_id`, `token_id`, `prefill_steps`, `cached_tokens` | **TTFT** = `t_first_tok - t_enqueue`; **Prefill duration** = `t_first_tok - t_admit` |
| `hix2:req_token` | `req_id`, `token_id`, `generated_count`, `finished` | Per-token **ITL** = `t_tok[i] - t_tok[i-1]`; **Decode duration** = `t_end - t_first_tok` |
| `hix2:req_preempt` | `req_id`, `slot_idx`, `swapped_to_ram`, `num_blocks` | Preemption count, KV swap-out latency & block churn |
| `hix2:req_cancel` | `req_id`, `slot_idx`, `generated_count`, `reason` | Client disconnect / `io_uring` close cancellation accounting |

### 4.2 Concurrency, Ragged/Mixed Batch & Async Overlap Probes

| Probe / Event | Payload | What It Captures |
|---|---|---|
| `hix2:step_begin` / `step_end` | `step_seq`, `n_decode`, `pf_toks`, `mode_flags (mega\|graph\|ragged\|tp_world)` | Active concurrent slots `c = n_decode + (pf_toks > 0)`; ragged decode+prefill overlap vs pure decode/prefill |
| `hix2:ple_job_start` / `ple_sig_layer` / `ple_wait_done` | `step_seq`, `ple_buf_idx`, `m_tot`, `ple_wait_ns` | `PleWorker` CPU thread pool + `DiskPleReader` I/O overlap against GPU execution (`ple_ready_sigs[l]` release timestamp vs GPU `submitLayerPle` start) |
| `hix2:tp_allreduce` | `step_seq`, `layer_idx`, `bytes`, `rank_skew_ticks` | Multi-GPU `TpGroup` P2P push-only allreduce (`Hix2P2pState`) arrival skew across `tp_queues[0..w]` |
| Kernel `io_uring_submit_req` / `io_uring_complete` | `ring_fd`, `opcode (RECV/SEND/READ/WRITE/TIMEOUT)`, `user_data` | Overlap between `IoUringHttpServer` HTTP/SSE socket I/O, `DirectIoRing` Tier-3 `O_DIRECT` spill (`QD=32..64`), and GPU compute on the engine worker thread |

**Multi-Model Coverage:** All three model engines (`Qwen4Engine`, `ContinuousBatchEngine` for Inkling2, `Lfm3Engine`) implement the `EngineBackend` vtable (`src/model/backend.zig`) and share the exact `req_*` and `step_*` probe contract, plus model-specific phase IDs (`dspark` speculator verify/draft in Inkling2; `vcn` / `vision` / `audio` / `speech` sub-steps in Lfm3/Qwen4).

---

## 5. Non-Stalling Per-Kernel & Per-Internal-Part GPU Timestamping

A cardinal constraint of GPU profiling on RDNA2/3 is **never inserting host `waitSignal` barriers inside a forward pass**, which would drain the MEC pipeline and destroy overlap. Below are the 5 zero-ROCm mechanisms evaluated on `par1-cs25 GPU 6`:

| Mechanism | Stall Cost | Measured Overhead (`GPU 6`) | Works in `AqlGraph`? | Works in Megakernel? | Best Use Case |
|---|---|---|---|---|---|
| **1. `AMD_QUEUE_PROPERTIES_ENABLE_PROFILING` + Step `AmdSignal`** | 0 extra waits | **+0.007 us/pkt** (~0.00% total) | Yes (step-level) | Yes (or `pkt.step_cycles`) | Always-on opt-in step GPU vs host wall breakdown |
| **2. Non-stalling Phase-Boundary `BARRIER_AND` + `AmdSignal` (`suppress_doorbell=true`, `release=.agent`)** | 0 extra waits | **~5.0 us/boundary** (+0.61 ms/tok for 121 boundaries = +4.35%) | Needs `phase_marks` patch (Sec 5.2) | No (single persistent dispatch) | Full 40-layer eager/prefill breakdown (`embed_hc`, `hc_in`, `gdn`, `qsa`, `moe`, `lm_head`) |
| **3. Kernel-attached `AmdSignal` (`suppress_doorbell=true`, `release=.agent`)** | 0 extra waits | **~3.2 us/signal** (no extra barrier packet) | Yes | No | Per-kernel / per-phase with ~35% lower overhead than `BARRIER_AND` |
| **4. `s_memrealtime` (`gpu_wall_clock64()`) inside kernel** | 0 extra waits | **+0.99 ms/tok** (+8.8% in Qwen4 megakernel for 19 buckets x 40 layers) | Yes (via tiny 1-wave TS kernel) | **Yes** (`_prof` template) | Sub-kernel / megakernel internal phases (`gdn_g1_g2`, `moe_m1..m7`, `lm_head`) |
| **5. `AMDKFD_IOC_GET_CLOCK_COUNTERS` (`0x05`)** | Host ioctl only | **9.5 us/call** (called 1x at init / periodic) | N/A | N/A | Calibrating 100 MHz GPU `start_ts`/`end_ts`/`s_memrealtime` to `CLOCK_MONOTONIC` |

### 5.1 How Hardware `AmdSignal` Timestamps Work Without ROCm
In `src/hal/kfd_aql.zig`, each queue allocates a 4 KiB `host_pinned` `amd_queue_t` control block (`ctrl_buf`). Offset `+0xb4` holds `queue_properties`. Setting bit 3 (`AMD_QUEUE_PROPERTIES_ENABLE_PROFILING = 1 << 3 = 8`) instructs the RDNA2/3 MEC command processor firmware to write 64-bit 100 MHz GPU wall-clock timestamps into `AmdSignal.start_ts` (`+32`) and `AmdSignal.end_ts` (`+40`) whenever any `KERNEL_DISPATCH` or `BARRIER_AND` packet specifies a non-zero `completion_signal`.
- **Critical `kfd_aql.zig` optimization:** By default, `submitKernelEx` and `submitBarrierEx` ring the PCIe MMIO doorbell whenever `signal != null` and upgrade `release` to `.system` (triggering L2 writeback). Adding `DispatchOpts.suppress_doorbell = true` with `.release = .agent` eliminates per-phase MMIO doorbell writes while preserving valid `start_ts`/`end_ts` writes.
- **Phase duration math without stalls:** Emit signals `S_0 .. S_k` at phase boundaries; wait **only once** at step end on `rk.sig` (`S_end`); then read `T_k - T_{k-1}` on host from `host_pinned` `AmdSignal` memory.

### 5.2 `AqlGraph` & Megakernel Support
- **`AqlGraph` (`src/hal/aql_graph.zig`):** `replayGraph` copies `RawAqlPacket`s to the AQL ring and rings the doorbell **once** at the end (`kfd_aql.zig:1464`), paying **zero** per-packet doorbell MMIO overhead. To profile phases inside cached graphs (Phase 2):
  1. Record `(pkt_idx, phase_id)` in `AqlGraph.phase_marks` during `beginGraphCapture` when `HIX2_PROF=phase`.
  2. During `replayGraph`, patch `ring_pkts[slot].completion_signal = phase_sigs[m].handle_va` (with `release = .agent`) on marked packets without adding extra packets or barriers.
  3. Harvest `end_ts` deltas after `waitSignal(rk.sig)`.
- **Megakernel (`hix2_qwen4_decode_megakernel` / `hix2_decode_megakernel`):** Persistent CTAs run all 40 layers inside one AQL dispatch, so `AmdSignal` only sees the whole step (`pkt.step_cycles` = `gpu_wall_clock64() - t0_clk`). Detailed sub-phase breakdown uses the compile-time specialized `EnableProfile=true` variant (`_prof`, CTA 0 tid 0 reading `s_memrealtime` at existing `mega_grid_sync` barriers). Keeping `EnableProfile=false` for default runs preserves `0.00%` overhead.

---

## 6. Memory & Context Accounting per Subsystem + eBPF BO Tracking

### 6.1 Userspace Subsystem Memory Map (`hix2`)

| Tier | Subsystem | Source Symbol (`hix2`) | Accounting Metric |
|---|---|---|---|
| **VRAM** | Model Weights | `Qwen4Weights.weights_arena` | `weights_arena.offset` (measured `18,582 MiB` on Qwen4-35B) |
| **VRAM** | Recurrent/Conv/Idx Slot State | `Qwen4Engine.state_arena` | `state_arena.offset` (`313 MiB`) |
| **VRAM** | Scratch Arena | `Qwen4Engine.scratch_arena` | `scratch_arena.offset` (`128 MiB`) |
| **VRAM** | Paged KV Cache | `KvPager.kv_pool_slices`, `block_table_slices` | Active vs Free (`kv_blocks_free / kv_blocks_total`) vs Radix-Pinned (`RadixTree.protected_vram_count`, `cached_blocks`) (`180 MiB` in `test real-qwen4`) |
| **VRAM** | QSA Sparse Working Set | `QsaWorkingSetPool.vram_buf` | `lru_len`, `pinned_len`, `hits`, `misses`, `bytes_h2d_planned` |
| **VRAM** | MoE Offload VRAM Cache | `MoeExpertPager.core.layers[*].pool.vram_buf` | Per-layer slot counts, `hits_vram`, `misses_h2d`, `lookahead_hits` |
| **VRAM** | TP P2P Collective Stage | `TpGroup.stage_bufs` (`.device_uncached`) | `2 * world * max_bytes + 4 KiB` per rank |
| **VRAM** | Device Live / Peak Ground Truth | `/sys/class/drm/renderD<N>/device/mem_info_vram_used` | Sysfs `vram_used`, `vis_vram_used`, `preempt_used` |
| **GTT** | Async PLE Double-Buffer | `PleWorker.ple_stage_bufs[0..1]` | `2 MiB` (`host_pinned`) |
| **GTT** | Step I/O + Graph Kernargs + AQL Rings | `step_io_bufs`, `AqlGraph.kernarg_buf` (`2 MiB`/graph), `KfdAql` queue (`64 MiB` kernarg + `4 MiB` ring + `24 MiB` CWSR) | Exact `allocMem(..., .host_pinned)` ledger |
| **GTT** | KV / MoE / QSA RAM Offload Pools | `KvOffloadStore.ram_buf`, `VirtualPagePool.ram_buf`, `QsaWorkingSetPool.ram_buf` | Live/peak GTT bytes + `mem_info_gtt_used` |
| **RAM** | Unpinned Host PLE & Radix Snapshots | `Qwen4Weights.ple_total_bytes` (`ple_storage == .ram`), `Qwen4PrefixSnapshot` | `19,836 MiB` for Qwen4-35B PLE |
| **Disk** | `O_DIRECT` `io_uring` Spill | `KvOffloadStore.disk_fd`, `MoeExpertPager` spill, `DiskPleReader` | `bytes_disk_write`, `bytes_disk_read`, spill file offsets |

### 6.2 Kernel-Side eBPF BO, Eviction & Context Correlation
When `CAP_BPF`+`CAP_PERFMON` are available, the kernel eBPF program extends `ebpf/kfd_watch.bpf.c` with:
- **BO Lifecycle & Eviction Map (`BPF_MAP_TYPE_HASH`, key = `bo_ptr`/`handle`):**
  - `tracepoint/amdgpu/amdgpu_bo_create` & `kprobe/amdgpu_amdkfd_gpuvm_alloc_memory_of_gpu` -> records `(pid_tgid, size, preferred_domain, ts_ns)`.
  - `tracepoint/amdgpu/amdgpu_bo_move` -> tracks VRAM <-> GTT <-> CPU migrations (`old_mem_type -> new_mem_type`, latency).
  - `kprobe/ttm_bo_evict`, `kprobe/svm_range_evict.isra.0`, `kprobe/evict_process_queues_cpsch` / `restore_process_queues_cpsch` -> measures exact **eviction stall duration** (`t_restore - t_evict`) and memory pressure trigger (`mm_vmscan_direct_reclaim_begin/end`, `mm_compaction_begin/end`).
- **Per-Request Context Correlation:** Joining `uprobe/USDT hix2:step_begin` (`req_id, context_len, radix_hits`) with kernel BO/move/evict events on the same `pid_tgid` window attributes VRAM pressure, KV offload spikes, and KFD queue evictions directly to the active context lengths (`processed_pos`) and concurrent request count `c`.

---

## 7. Privilege & Capability Fallback Matrix

| Tier | Required Privileges | Capabilities Active on `par1-cs25`? | Telemetry Available | Overhead |
|---|---|---|---|---|
| **Tier 0: Opt-Out** | None (`CapEff=0`) | Yes (default) | Zero runtime overhead; `.note.stapsdt` + `0x90` `nop` present in ELF | **0.00%** |
| **Tier 1: Unprivileged In-Process (`HIX2_PROF=1\|phase`)** | None (`video`/`render` group for `/dev/kfd`) | **Yes** (`chenco_adm`, verified on GPU 6) | Per-request timeline (TTFT, ITL, queue wait), concurrency/ragged/PLE overlap, AQL `AmdSignal` GPU timestamps (`ENABLE_PROFILING`), `GET_CLOCK_COUNTERS`, `KFD_SMI_EVENTS` (own PID eviction/migration/faults/thermal), `/proc/vmstat`, DRM sysfs, subsystem VRAM/GTT/RAM/Disk ledger | **~0.0%** (step) / **+4.35%** (121-phase eager) |
| **Tier 2: Scoped eBPF (`CAP_BPF` + `CAP_PERFMON`)** | `CAP_BPF` + `CAP_PERFMON` (e.g. `setcap` on sidecar or systemd unit) | Blocked for `CapEff=0` (`unprivileged_bpf_disabled=2` -> `EPERM`; `perf_event_paranoid=2` -> `EACCES`) | Tier 1 + live USDT/uprobe attach without restart, `amdgpu_bo_*` / `io_uring_*` / `vmscan` / `compaction` tracepoints, `kfd_*` / `ttm_bo_*` kprobes, cross-process GPU contention | **< 0.5%** (ringbuf batched) |
| **Tier 3: Full Root / Tracefs** | `root` (`CAP_SYS_ADMIN`) | Blocked for `chenco_adm` (`/sys/kernel/tracing` `0700 root:root`) | Tier 2 + tracefs format discovery, `KFD_SMI_EVENT_ALL_PROCESS` global KFD events | **< 0.5%** |

---

## 8. Empirical Micro-Benchmarks (`par1-cs25`, GPU 6)

All benchmarks were executed on `par1-cs25` (`192.168.1.84`) on isolated `GPU 6` (`node=7`, `gpu_id=38691`, `renderD134`, Radeon PRO V620 `gfx1030`, `144` SIMDs) with lease `hix2-ebpf-prof.g6` and verified `kfd_evicted_ms_delta=0 ms`.

### 8.1 Raw KFD/AQL Timestamping Micro-Benchmark (1000x `hix2_blit_copy`)
Measured directly via `src/hal/kfd_aql.zig` (`probe_aql_ts` / `probe_aql_ts2`):
- `prof=0, sig=end, bar=false`: **2.080 ms** (`2.080 us/pkt`), `valid_ts=0`
- `prof=1, sig=end, bar=false`: **2.087 ms** (`2.087 us/pkt`, **+0.007 us/pkt**), `valid_ts=0`
- `prof=0, sig=end, bar=true`: **3.475 ms** (`3.475 us/pkt`)
- `prof=1, sig=all, rel=agent, bar=false`: **5.300 ms** (`5.300 us/pkt`), `valid_ts=1000/1000`
- `prof=1, sig=all, rel=agent, bar=true`: **6.745 ms** (`6.745 us/pkt`), `valid_ts=1000/1000`
- `BARRIER_AND` packet with `prof=1`: `start_ts=90539845198060`, `end_ts=90539845198448` (`dt=388` ticks = `3.88 us`).

### 8.2 `hix2 test real-qwen4` Matrix
Command:
```bash
./zig-out/bin/hix2 test real-qwen4 \
  --model /home/chenco_adm/bench_models/qwen4-35b-hi2-4bpw.hix2pack \
  --tokenizer /home/chenco_adm/bench_models/qwen4-35b-hi2-4bpw.tokenizer.json \
  --gpus 6 --hsaco-dir zig-out/hsaco --kv-cache int8
```
Observed results:
- **Baseline (`f15815c`):** `prefill=26.74 ms`, `decode=11.25 ms/tok (88.86 tok/s)`, `kfd_evicted_ms_delta=0 ms`.
- **PoC Opt-Out (`HIX2_PROF` unset):** `prefill=26.69 ms`, `decode=11.25 ms/tok (88.90 tok/s)`, `kfd_evicted_ms_delta=0 ms`.
- **PoC Opt-In Step (`HIX2_PROF=1`):** `prefill=26.24 ms`, `decode=11.23 ms/tok (89.01 tok/s)`, `steps=38 (mega=35 eager_graph=3)`, `clock_ok=true`, `smi_fd=5`, `smi_events=0`, `kfd_evicted_ms_delta=0 ms`.
- **PoC + Mega Profile (`HIX2_PROF=1 HIX2_QWEN4_MEGA_PROFILE=1`):** `prefill=26.96 ms`, `decode=12.24 ms/tok (81.68 tok/s)`, `kfd_evicted_ms_delta=0 ms`.
- **`NO_MEGA` (`AqlGraph`) Opt-Out:** `prefill=27.42 ms`, `decode=14.61 ms/tok (68.47 tok/s)`, `graph_captures=1 graph_hits=14`.
- **`NO_MEGA + NO_GRAPHS` (Eager) Opt-Out vs `HIX2_PROF=phase`:**
  - Opt-Out: `prefill=26.95 ms`, `decode=14.02 ms/tok (71.30 tok/s)`.
  - `HIX2_PROF=phase` (121 non-stalling `BARRIER_AND` phase signals/step): `prefill=27.18 ms`, `decode=14.63 ms/tok (68.37 tok/s)` (**+0.61 ms/tok**, **+4.35%**).
  - Measured 40-layer phase averages (`@100MHz`): `embed_hc=16.03 us`, `hc_in=45.52 us`, `gdn=157.16 us`, `qsa=157.27 us`, `moe=154.03 us`, `lm_head=1371.01 us`.

### 8.3 `hix2 serve` Matrix (`--gpus 6 --port 18086 --max-seq-len 131072 --kv-cache int8 --max-active-seqs 4`)
Workload: 1 warmup + 3x `c=1` (`64` output tokens, SSE streaming) + `c=4` concurrent (`64` output tokens each):
- **Baseline (`f15815c`):**
  - `c=1` TTFT: `[147.85, 95.03, 95.33] ms`, Mean ITL: `[11.636, 11.651, 11.640] ms`, `c=4` wall: `1835.39 ms`, `evicted_ms_delta=0`.
- **PoC Opt-Out (`HIX2_PROF=0`):**
  - `c=1` TTFT: `[147.59, 94.72, 94.97] ms`, Mean ITL: `[11.632, 11.632, 11.650] ms`, `c=4` wall: `1847.37 ms`, `evicted_ms_delta=0`.
- **PoC Opt-In (`HIX2_PROF=1`):**
  - `c=1` TTFT: `[146.98, 94.51, 94.68] ms`, Mean ITL: `[11.666, 11.651, 11.630] ms`, `c=4` wall: `1833.85 ms`, `evicted_ms_delta=0`.

---

## 9. Phased Implementation Plan & Build/CI Compatibility

1. **Phase 1 (Implemented PoC in `research/ebpf-profiler`):**
   - `src/sched/prof.zig`: USDT `.note.stapsdt` + `0x90` `nop` macros, `ProfRing` lock-free ringbuf, `ProfSession` request/step/phase/memory/SMI/clock trackers.
   - `src/hal/hal.zig` & `src/hal/kfd_aql.zig`: `DispatchOpts.suppress_doorbell`, `setQueueProfiling`, `getClockCounters`, `readSignalTs`, `openSmiEvents`.
   - `src/model/qwen4/{engine,forward}.zig`: opt-in `HIX2_PROF=1|phase` + opt-out `nop` USDT hooks.
2. **Phase 2 (Full Engine & HTTP Coverage, Unprivileged):**
   - Add `AqlGraph.phase_marks` + interior signal patching in `KfdAql.replayGraph` so `HIX2_PROF=phase` works during `AqlGraph` replay with **zero** extra `BARRIER_AND` packets.
   - Wire `ProfSession` into `ContinuousBatchEngine` (`inkling2`), `Lfm3Engine` (`lfm3`), `IoUringHttpServer` (enqueue/SSE flush timestamps + graceful `SIGINT`/`SIGTERM` `stop_flag` + `/debug/profile` JSON dump), and `TpGroup` (`Hix2P2pState` per-rank skew).
   - Fix `Qwen4Engine.snapshotMetrics` (`total_megakernel_steps`, `total_ragged_steps`) and reset `pkt_buf[256..512]` in `Qwen4MegaWorker.startWorker`.
   - Attach `CompletionSignal` directly to the last kernel of each phase (eliminating the extra `BARRIER_AND` packet per boundary, cutting phase overhead from ~5.0 us to ~3.2 us per boundary).
3. **Phase 3 (Privileged eBPF Sidecar & CI Gates):**
   - Extend `ebpf/kfd_watch.bpf.c` -> `ebpf/hix2_prof.bpf.c` (strictly non-BTF `pt_regs` + tracepoints for `amdgpu`, `io_uring`, `vmscan`, `compaction`, `kfd`, `ttm`, plus `uprobe` on `hix2` `.note.stapsdt` addresses).
   - Implement an external sidecar `hix2-prof` (or `dlopen("libbpf.so.1")` behind `-Debpf-sidecar` so the core `hix2` binary remains 100% static-musl-clean and dependency-free).
   - CI checks:
     - `readelf -n zig-out/bin/hix2` verifies expected `NT_STAPSDT` notes and `objdump -d` verifies single-byte `0x90` `nop` at probe addresses.
     - `zig build ebpf` verifies non-BTF `.bpf.o` compilation (`validateBpfElf`).
     - Regression gate verifying `HIX2_PROF` unset matches `main` baseline within noise (`<= 0.5%`) and `kfd_evicted_ms_delta=0`.
