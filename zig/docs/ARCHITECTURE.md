# `hix2` Architecture Guide

`hix2` is a zero-ROCm inference engine written in Zig `0.17.1` for AMD RDNA2 (`gfx1030`–`gfx1036`) and RDNA3 (`gfx1100`–`gfx1103`) GPUs. It also includes an x86_64 AVX2 / AVX-512 CPU backend (`--backend cpu`) for GPU-free diagnostics and benchmarks.

The engine removes Python, PyTorch, HIP-CLR, `rocBLAS`, `RCCL`, and Triton from the serving path. A single static binary talks directly to `/dev/kfd` and `/dev/dri`, runs tensor parallelism (`TP=1, 2, 4`) inside one OS process, and serves OpenAI- and Anthropic-compatible HTTP/SSE APIs.

---

## 1. System Overview

The one-page component map (adapters, watchdog, weight loader, caches, speculator, media path) is embedded in the [project README](../README.md#architecture) and available full size as [docs/assets/hix2-architecture-light.svg](assets/hix2-architecture-light.svg).

```mermaid
flowchart LR
    Client["OpenAI or Anthropic Client"] -->|"HTTP or SSE"| Server["io_uring HTTP Server"]
    Watch["eBPF Watchdog"] -.->|"KFD Reclaim Events"| Sched["Batch Scheduler and RadixTree"]
    Server -->|"Requests and Media"| Sched
    Sched -->|"Media Jobs"| Media["VCN and ViT or Audio"]
    Media -->|"Queue 1 Embeddings"| Engine["KFD AQL Engine or CPU"]
    Sched -->|"Batched Steps"| Engine
    Engine -->|"Logits"| Sample["GPU Sampling"]
    Sample -->|"Token Deltas"| Server
    Server -->|"SSE Stream"| Client
```

- **HTTP and SSE Ingress ([`src/server/io_uring_http.zig`](../src/server/io_uring_http.zig)):** Runs a Linux `io_uring` loop handling up to 32 concurrent connections (`64 KiB` max headers, `64 MiB` max request body). Protocol handlers in [`src/server/openai_anthropic.zig`](../src/server/openai_anthropic.zig) expose `/health`, `/metrics`, `/v1/models`, `/v1/completions`, `/v1/chat/completions`, and `/v1/messages`. Closing an SSE stream cancels the active request and frees its KV blocks.
- **Scheduler and Prefix Cache:** Active engines manage continuous batching slots, track 16-token KV prefix blocks in `RadixTree`, and run GPU-side sampling (`hix2_sample_logits_f32` and `hix2_batched_softcap_argmax`).
- **Optional eBPF Watchdog ([`ebpf/kfd_watch.bpf.c`](../ebpf/kfd_watch.bpf.c), [`src/sched/ebpf_monitor.zig`](../src/sched/ebpf_monitor.zig)):** Non-BTF eBPF probes monitor `mm_vmscan_direct_reclaim_begin`, `mm_compaction_begin`, `evict_process_queues_cpsch`, and `restore_process_queues_cpsch` via a BPF ring buffer while checking `RLIMIT_MEMLOCK` and `vm.compact_unevictable_allowed`.

---

## 2. Hardware Abstraction and Execution Backends

### 2.1 `DeviceHAL` and `/dev/kfd` AQL Runtime

[`DeviceHAL`](../src/hal/hal.zig) abstracts device execution behind a 27-entry `VTable` covering device discovery, VRAM/GTT allocation, DMA-BUF import, peer BAR mapping, HSACO loading, queue management, kernel/barrier/copy submission, signals, topology queries, and AQL graph capture/replay. Three backends implement this interface:

| Backend | Source | Target | Purpose |
|---|---|---|---|
| **KFD AQL** (`--backend kfd`) | [`src/hal/kfd_aql.zig`](../src/hal/kfd_aql.zig) | Linux `/dev/kfd` + `/dev/dri` | Primary zero-ROCm GPU runtime |
| **HIP Thin** (`--backend hip`) | [`src/hal/hip_thin.zig`](../src/hal/hip_thin.zig) | `dlopen("libamdhip64.so")` | Native glibc parity and `rocprofv3` / `rocgdb` profiling |
| **CPU SIMD** (`--backend cpu`) | [`src/hal/cpu_hal.zig`](../src/hal/cpu_hal.zig) | Host x86_64 CPU | GPU-free `test` and `bench` suites |

`KfdAql` opens `/dev/kfd` and `/dev/dri/renderD*`, acquires GPU VMs, maps 64-byte AQL packet rings (`QUEUE_PACKETS = 65536`) and kernarg rings (`64 MiB`), and submits work by ringing 64-bit PCIe doorbells. It loads offline-compiled `.hsaco` ELF64 code objects through [`src/hal/elf_hsaco.zig`](../src/hal/elf_hsaco.zig). All H2D/D2D copies use GPU compute blit kernels (`hix2_blit_copy` and `hix2_blit_batch` in [`kernels/hip/blit_copy.hip`](../kernels/hip/blit_copy.hip)) rather than hardware SDMA engines.

### 2.2 Dual-Arch Offline Kernels and ISA Audits

[`build.zig`](../build.zig) compiles every HIP module in [`kernels/hip/`](../kernels/hip/) offline through `clang --cuda-device-only` -> `llvm-mc` -> `ld.lld` into `.hsaco` code objects.

- **Target selection (`-Dgpu-arch`):** Supports `auto` (detects host KFD topology, defaults to `gfx1030`), `both` (`gfx1030,gfx1100`), or any comma-separated list of `gfx1030`–`gfx1036` and `gfx1100`–`gfx1103`. Multi-arch builds install per-arch directories under `zig-out/hsaco/<arch>/`, and `DeviceHAL.loadHsacoFile` picks the matching directory at runtime.
- **Wave32 silicon discipline:** RDNA2 kernels target `v_dot2_f32_f16`, `v_dot4_i32_i8`, `v_perm_b32`, DPP/permlane shuffles, and `slc`/`glc` cache hints. RDNA3 (`gfx11xx`) modules additionally use `v_wmma_f32_16x16x16_f16` and `v_wmma_i32_16x16x16_iu8` on prefill GEMM, attention, and ViT paths.
- **Automated ISA audit (`zig build isa-audit`):** [`kernels/check_isa.py`](../kernels/check_isa.py) inspects every `.hsaco` symbol descriptor and disassembly to enforce per-kernel VGPR caps, required instructions, and zero occurrences of `flat_load_`, `flat_store_`, `v_movrel`, `s_atomic_`, and `buffer_wbinvl1`.

### 2.3 Decode Execution: Persistent Megakernel vs. `AqlGraphCache`

```mermaid
flowchart TD
    Step["Decode Step Request"] --> Check{"Single Seq and TP=1?"}
    Check -->|"Yes"| Mega["Persistent Megakernel Grid"]
    Mega --> Ring["Write StepPacket Doorbell"]
    Ring --> Poll["Poll complete_seq on Host"]
    Poll --> Out["Sampled Token"]
    Check -->|"No (Batched or TP)"| Cache{"AqlGraphCache Hit?"}
    Cache -->|"Miss"| Capture["Record AQL Packets and Patches"]
    Capture --> Replay["Patch Kernargs and Single Doorbell"]
    Cache -->|"Hit"| Replay
    Replay --> TP{"Multi-GPU TP?"}
    TP -->|"Yes (TP=2 or 4)"| BAR["Peer BAR Push All-Reduce"]
    TP -->|"No"| Out
    BAR --> Out
```

`hix2` uses two low-overhead decode dispatch mechanisms depending on batch size and tensor parallelism:

1. **Persistent Decode Megakernel (`TP=1`, single sequence):**
   - **Inkling-2-Mini ([`kernels/hip/inkling2_megakernel.hip`](../kernels/hip/inkling2_megakernel.hip)):** Launches a resident grid sized by `resolveMegaCtas` across all 48 layer visits and polls a host-pinned `Hix2StepPacket` (`doorbell_seq` / `complete_seq`).
   - **Qwen4 ([`kernels/hip/qwen4_megakernel.hip`](../kernels/hip/qwen4_megakernel.hip), [`src/model/qwen4/megakernel.zig`](../src/model/qwen4/megakernel.zig)):** `Qwen4MegaWorker` drives a cacheline-split 128-byte `Hix2Qwen4StepPacket` (`seq` in cacheline 0, `complete_seq` in cacheline 1) for `int8_per32` / `fp16` decode with async PLE staging.
2. **`AqlGraph` and `AqlGraphCache` ([`src/hal/aql_graph.zig`](../src/hal/aql_graph.zig)):**
   - Used for batched decode, `TP > 1` decode, and LFM3-Omni decode (`BatchedGraphCache`, `Qwen4GraphCache`, `Lfm3GraphCache`).
   - Captures raw 64-byte AQL packets and host-pinned kernarg slices once, tracks dynamic offsets via `PatchSlot` (`pos_u32`, `seq_len_u32`, `rand_f32`), and replays the entire step with a single queue write and doorbell ring.
   - Fixed-capacity LRU eviction reuses `graph.reset()` to avoid KFD GTT BO teardown and remap ioctls.
3. **Single-Process Peer BAR `TP=1, 2, 4` ([`src/sched/p2p_tp.zig`](../src/sched/p2p_tp.zig)):**
   - `TpGroup` calls `DeviceHAL.enablePeerAccess` (`AMDKFD_IOC_MAP_MEMORY_TO_GPU`) to cross-map each rank's uncached VRAM staging and flag buffer across all peer GPUs within one process.
   - Collectives in [`kernels/hip/p2p_allreduce.hip`](../kernels/hip/p2p_allreduce.hip) (`hix2_p2p_allreduce_f16`, `hix2_p2p_allreduce_f32`, `hix2_p2p_argmax_f32`) use push-only peer writes and local flag polling (`s_waitcnt_vscnt` + `s_sleep`).

### 2.4 x86_64 CPU SIMD Backend (`--backend cpu`)

The CPU backend executes compute kernels directly on host memory with zero GPU or ROCm dependencies:

- [`src/cpu/isa.zig`](../src/cpu/isa.zig) detects `AVX2`, `FMA`, `F16C`, `AVX-512F/BW/VL/DQ`, and `AVX-512VNNI` via `cpuid` and `xgetbv` (controlled by `--cpu-isa auto|scalar|avx2|avx512`).
- [`build.zig`](../build.zig) compiles [`src/cpu/entry_avx2.zig`](../src/cpu/entry_avx2.zig) (`x86_64_v3`) and [`src/cpu/entry_avx512.zig`](../src/cpu/entry_avx512.zig) (`skylake_avx512+avx512vnni`) into separate object files. `zig build cpu-isa-audit` runs [`tools/check_cpu_isa.py`](../tools/check_cpu_isa.py) to verify ISA isolation so non-AVX-512 hosts never execute ZMM instructions.
- [`src/cpu/pool.zig`](../src/cpu/pool.zig) provides a lock-free generation-wakeup `ThreadPool` with bounded spin-wait before futex sleep (`--cpu-threads`).

---

## 3. Memory Management and `.hix2pack` Storage

### 3.1 Arenas, Hazards, Prefix Caching, and Tiered Offload

| Component | Source | Role |
|---|---|---|
| **`VramArena`** | [`src/mem/arena.zig`](../src/mem/arena.zig) | Bump allocator with `mark()` and `reset()` for weights, KV pools, and per-step scratch |
| **`HazardTracker`** | [`src/mem/hazards.zig`](../src/mem/hazards.zig) | Tracks up to 64 active VA ranges; inserts AQL barriers only on RAW, WAR, or WAW hazards |
| **`RadixTree`** | [`src/mem/radix_tree.zig`](../src/mem/radix_tree.zig) | 16-token block prefix cache with exact `[16]u32` verification, SLRU eviction, and RAM/disk tiers |
| **`KvPager`** | [`src/mem/kv_pager.zig`](../src/mem/kv_pager.zig) | Block-paged KV allocator supporting `fp16` and `int8_per32` KV caches |
| **`KvOffloadStore`** | [`src/mem/kv_offload.zig`](../src/mem/kv_offload.zig) | 3-tier KV offload (VRAM <-> pinned RAM via `hix2_blit_batch` <-> `O_DIRECT` + `io_uring` disk) |
| **`ExpertPager`** | [`src/mem/expert_pager.zig`](../src/mem/expert_pager.zig), [`src/mem/inkling2_expert_pager.zig`](../src/mem/inkling2_expert_pager.zig) | 3-tier MoE expert paging with knapsack per-layer slot sizing and lookahead prefetch |
| **`QsaWsRuntime`** | [`src/model/qwen4/qsa_ws.zig`](../src/model/qwen4/qsa_ws.zig), [`src/mem/qsa_working_set.zig`](../src/mem/qsa_working_set.zig) | Sparse attention working-set pool and miss planner for Qwen4 QSA blocks |

KV disk spill requires both `--ram-budget-mb > 0` and `--spill-dir`. On Inkling-2-Mini and Qwen4, automatic MoE offload with `--ram-budget-mb 0` retains the full expert set in host RAM.

### 3.2 Single-Copy `.hix2pack` Format

[`src/loader/hix2pack.zig`](../src/loader/hix2pack.zig) stores repacked checkpoints in a deterministic binary archive:

- **Header and alignment:** 104-byte header (`HIX2PACK` magic, version `1`, model metadata, TOC offset, payload offset, SHA-256 digest over TOC + payload), `4096 B`-aligned payload start, and `128 B`-aligned tensor entries.
- **Single-copy MoE layout (`PACK_FLAG_SINGLE_COPY_MOE`):** Stores one quantized weight representation shared by both prefill and decode rather than duplicate prefill/decode copies:
  - **Inkling-2-Mini (`HI2 v4.1`):** Compact `HI2BLOB1` containers ([`src/loader/hi2_blob.zig`](../src/loader/hi2_blob.zig), [`src/loader/hi2_repack.zig`](../src/loader/hi2_repack.zig)) with width-bucketed `INT3` (`2+1` sign-magnitude), `INT4`, and `INT2` planes, `FWHT-128` scales, and `TP=1, 2, 4` `col_off` / `act_offset` alignment.
  - **Qwen4 (`HI2 v5.0`):** Compact `HI2BLOB2` containers ([`src/loader/hi2_v5.zig`](../src/loader/hi2_v5.zig)) with `R_GROUP=64` K-first repacking, signed `int8` Lloyd-Max codebooks (`GAUSS_LM_I8_2/3/4`), and per-shard TP slicing.

---

## 4. Vision and Multimodal Media Pipeline

```mermaid
flowchart LR
    Input["JPEG or Media Input"] -->|"Baseline 4:2:0 or Gray"| VCN["DRM VCN Hardware Decode"]
    VCN -->|"PRIME dma-buf fd"| Import["KFD importDmabuf"]
    Import -->|"NV12 Device VA"| Pack["Queue 1 Cell Packing"]
    Input -->|"PNG or Fallback"| Host["Host Decode and Staging Copy"]
    Host -->|"RGB Buffer"| Pack
    Pack -->|"Patched Cells"| ViT["Queue 1 ViT Encoder"]
    ViT -->|"Submit Barrier"| Inject["Queue 0 Prefill Embed Inject"]
```

- **Hardware VCN zero-copy path ([`src/hal/vcn.zig`](../src/hal/vcn.zig), [`src/model/vcn_vision_pool.zig`](../src/model/vcn_vision_pool.zig)):** Opens `/dev/dri/renderD*`, submits baseline JPEG/MJPEG decode directly to VCN 3.0 (RDNA2) or VCN 4.0 (RDNA3) hardware rings, exports the output BO via `DRM_IOCTL_PRIME_HANDLE_TO_FD`, and imports the `dma-buf` into KFD GPU VM via `DeviceHAL.importDmabuf`.
- **Double-buffered `VcnVisionPool`:** Alternates two decode slots so the next JPEG decodes on VCN while Queue 1 packs NV12 frames into ViT patch cells (`hix2_vit_nv12_to_cells` or `hix2_lfm3_nv12_to_rgb` + resize/patchify) and runs the vision transformer.
- **Host media fallback and containers:** [`src/server/multimodal_decode.zig`](../src/server/multimodal_decode.zig) and [`src/media/`](../src/media/) decode PNG, BMP, PPM, non-4:2:0 JPEG, MP4/MOV (`mp4.zig`, `h264.zig`), and WAV/AAC-LC audio (`aac.zig`).
- **Prefill embedding injection:** Queue 0 waits on Queue 1's completion signal (`submitBarrier`) and splices projected visual or audio embeddings into prompt token positions (`hix2_vit_inject_embeds`, `hix2_qwen4_embed_inject_f16`).

---

## 5. Supported Model Families

| Model Family | Backbone and Quantization | Key Subsystems in `hix2` | Serving and Diagnostics |
|---|---|---|---|
| **Inkling-2-Mini** (`inkling2_loop`) | 24 layers (`6..17` looped 3x = 48 visits), `H=2304`, 24Q/8KV GQA (`hd=128`), 128 experts (`top_k=8`, `inter=1152`), `HI2 v4.1` | Persistent 48-visit megakernel, `AttnRes`, `MessageGate`, `Sconv`, L3 multi-query attention, 23L ViT, DSpark 3-layer speculative drafter (8-tok verify) | GPU `serve` (`1–8` GPUs, `TP=1, 2, 4` P2P), `test`, `bench` |
| **Qwen4** (`qwen4_moe`) | 40 layers, `H=2048`, 4-stream HyperConnections, `HI2 v5.0`, 256 experts (`top_k=8`) + shared expert | Hybrid GDN + QSA (`every 4th` layer, 16Q/2KV, `hd=256`, `rotary_dim=64`, `budget=2048`), async PLE N-gram tables, `int8_per32` megakernel + `AqlGraphCache`, 27L ViT + M-RoPE | GPU `serve` (`TP=1, 2, 4`), `test qwen4*`, `test real-qwen4` |
| **LFM3-Omni** (`lfm3_omni`) | 24 layers (13 short-conv `k=7`, 5 SWA `w=256`, 6 full attn), `H=2048`, 16Q/4KV, MLP `7680`, FP16 | `Lfm3GraphCache`, 14L vision tower, 17L audio encoder + 3-stage downsampler, 3L Depthformer + 24 kHz LiquidCodec speech output | 1-GPU `serve`, GPU & CPU `test lfm3` / `bench lfm3` |
| **Vektor-1** (`vektor1`) | 12 layers, `H=768`, 12 heads (`hd=64`), `vocab=65536`, YaRN RoPE, U-Net skips, SWA + global | Pure host AVX2 / AVX-512 / scalar kernels via `cpu_hal.zig` and `ThreadPool` | `test vektor1 --backend cpu` (no GPU) |

---

## 6. Repository Directory Layout

```text
.
├── build.zig                      # Zig build, offline HIP->HSACO pipeline, eBPF, ISA & CPU audits
├── abi/                           # C ABI headers shared between Zig host and HIP kernels
│   ├── hix2_abi.h                 # Umbrella ABI header
│   ├── hix2_common_abi.h          # Common ops, dense GEMM, blit, and P2P structs
│   ├── hix2_quant_abi.h           # HI2 v4/v5 FWHT, MoE, and codebook structs
│   ├── hix2_inkling2_abi.h        # Inkling-2 megakernel, DSpark, and ViT args
│   ├── hix2_qwen4_abi.h           # Qwen4 GDN, QSA, HC, PLE, ViT, and megakernel args
│   └── hix2_lfm3_abi.h            # LFM3 backbone, vision, and audio args
├── ebpf/
│   └── kfd_watch.bpf.c            # GPL-2.0-only eBPF KFD eviction & reclaim watchdog
├── kernels/
│   ├── check_isa.py               # Build-time VGPR, required/forbidden ISA gate
│   └── hip/                       # RDNA2/RDNA3 HIP kernels compiled offline to .hsaco
├── specs/                         # Official AMD RDNA ISA XML/PDF manifest and query instructions
├── tools/                         # ISA query, CPU ISA audit, golden generators, PR receipt scripts
└── src/
    ├── main.zig                   # CLI entry point (serve, pack, test, bench)
    ├── cli/                       # Arg parsing, HF/local model resolution, serve sizing, test suites
    ├── cpu/                       # x86_64 CPUID detection, AVX2/AVX-512 entries, lock-free ThreadPool
    ├── hal/                       # DeviceHAL, KfdAql, HipThin, CpuHal, AqlGraphCache, ELF loader, VCN
    ├── loader/                    # .hix2pack, HI2 v4/v5 packers, safetensors, tokenizer, HF Hub
    ├── media/                     # MP4/MOV, H.264, and AAC-LC container/stream decoders
    ├── mem/                       # VramArena, HazardTracker, RadixTree, KvPager, KV/MoE offload, QSA WS
    ├── model/
    │   ├── backend.zig            # EngineBackend vtable interface
    │   ├── dense_gemm.zig         # Shared dense prefill GEMM launcher
    │   ├── vcn_vision_pool.zig    # Double-buffered VCN + KFD PRIME dma-buf vision pool
    │   ├── inkling2/              # Inkling-2-Mini engine, megakernel, prefill, DSpark, ViT
    │   ├── qwen4/                 # Qwen4 engine, megakernel, GDN/QSA forward, PLE, ViT/M-RoPE, TP
    │   ├── lfm3/                  # LFM3-Omni engine, runner, vision, audio, Depthformer/LiquidCodec
    │   └── vektor1/               # Vektor-1 CPU SIMD self-test runner
    ├── sched/                     # Single-process P2P TP group and eBPF host monitor
    ├── server/                    # io_uring HTTP/SSE server, OpenAI/Anthropic APIs, media decoding
    └── util/                      # Common I/O, math, RNG, and sampling helpers
```
