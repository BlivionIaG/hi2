# HIX2-KIR Specification & Architecture

> **Design Invariant:** **Zero Python at runtime, zero Lean runtime, zero JIT overhead in production.** Every hardware-schedule calculation, ISA audit, static happens-before verification, and Lean 4 formal proof executes ahead of time at build/CI time. Production inference runs in native Zig over pre-compiled, audited AMDGCN Wave32 `.hsaco` binaries talking directly to Linux `/dev/kfd`.

HIX2-KIR is the hardware-aware Kernel Micro-IR, build-time planner/verifier, header-only HIP template library, and native Zig runtime scheduling architecture for `hix2` across AMD **RDNA2 (`gfx103x`)**, **RDNA3 / RDNA3.5 (`gfx110x`–`gfx115x`)**, and **RDNA4 (`gfx12xx`)**.

Companion notes: [docs/kir_architecture.md](kir_architecture.md) · [docs/kir_formal_verification.md](kir_formal_verification.md)

---

## 1. End-to-End Architecture

```mermaid
flowchart TD
    Targets["tools/kir/targets.zig<br/>8 RDNA targets (gfx1030..gfx1201)"]
    KirZig["tools/kir/ (Pure-Zig build CLI)<br/>emit · check-isa · verify-isa · pareto"]
    Lean["formal/lean/Hix2Formal (Lean 4 v4.36.0)<br/>Wave32 · P2P Ring · MegaSync · KIR LDS"]

    ArchH["kernels/hip/common/hix2_arch_spec.h<br/>constexpr ArchSpec kTargetArch"]
    KirHdrs["kernels/hip/common/hix2_kir_*.h<br/>sched · mma · epilogue · gemm"]
    HipKernels["Family .hip kernels -> ROCm LLVM<br/>common/ · quant/ · qwen4/ · inkling2/ · lfm3/"]

    Hsaco["Verified Wave32 .hsaco ELF64 binaries<br/>0v/0s spill · scratch=0B · HB verified"]
    ZigRt["Runtime Native Zig (zero Python)<br/>src/gpu/arch_spec.zig · live_autotune.zig"]
    Kfd["Linux /dev/kfd AQL Dispatch"]

    Targets --> KirZig
    KirZig -->|"kir emit"| ArchH
    ArchH --> KirHdrs
    KirHdrs --> HipKernels
    HipKernels --> Hsaco
    Hsaco -->|"kir check-isa / verify-isa"| KirZig
    KirZig -.->|"CI gate (main)"| Lean

    Targets -->|"emit"| ZigRt
    Hsaco --> ZigRt
    ZigRt --> Kfd
```

### Core Separation of Responsibilities

| Phase | Language / Tooling | Artifacts | Runtime Footprint |
| --- | --- | --- | --- |
| **Hardware Spec & Build CLI** | Pure Zig `0.17.1` (`tools/kir/`) | `hix2_arch_spec.h`, `src/gpu/arch_spec.zig`, `dense_gemm.hip`, `.hsaco` audits | **0 B** shipped; build-time only |
| **Offline Solver & ISA Audit** | Pure Zig (`tools/kir/{planner,verify_isa,emit}.zig`) | Pareto schedules, `.hsaco` ISA receipts | **0 B**; never imported at serve time |
| **Formal Verification** | Lean 4 `v4.36.0` (`formal/lean/`) | Machine-checked proofs over Wave32, P2P, MegaSync, LDS swizzle | **0 B**; CI-gated |
| **Kernel Templates** | Header-only HIP C++ (`kernels/hip/common/`) | `hix2_kir_{sched,mma,epilogue,gemm}.h` | Static Wave32 `.hsaco` code objects |
| **Runtime Scheduling** | Pure Zig (`src/gpu/{arch_spec,live_autotune}.zig`) | Dynamic `split_k`, `rast_m`, `use_slc`, optional SKU bandit/calibration | `O(1)` lookup when `.off` (default) |

---

## 2. Layer 1 — Target Hardware Specification

Single source of truth: [`tools/kir/targets.zig`](../tools/kir/targets.zig), emitted via `kir emit` into C++ (`kernels/hip/common/hix2_arch_spec.h`) and Zig (`src/gpu/arch_spec.zig`).

| Arch | Family | Default CUs | Wave | VGPRs/SIMD (Granule) | Max Waves/SIMD | LDS / CU | L0 / L1 / L2 / L3 Infinity Cache | `dot4` / `dot2` | `wmma` (`mnk`) |
| --- | --- | ---: | ---: | --- | ---: | ---: | --- | --- | --- |
| `gfx1030` | `rdna2` | 72 | 32 | 1024 (`16`) | 16 | 64 KiB (32 banks) | 16K / 128K / 4M / 128M | `yes` / `yes` | `no` |
| `gfx1031` | `rdna2` | 40 | 32 | 1024 (`16`) | 16 | 64 KiB (32 banks) | 16K / 128K / 3M / 96M | `yes` / `yes` | `no` |
| `gfx1100` | `rdna3` | 96 | 32 | 1536 (`24`) | 16 | 64 KiB (32 banks) | 32K / 256K / 6M / 96M | `yes` / `yes` | `f16,bf16,i8,i4` (`16x16x16`) |
| `gfx1101` | `rdna3` | 60 | 32 | 1536 (`24`) | 16 | 64 KiB (32 banks) | 32K / 256K / 4M / 64M | `yes` / `yes` | `f16,bf16,i8,i4` (`16x16x16`) |
| `gfx1150` | `rdna3` | 16 | 32 | 1024 (`16`) | 16 | 64 KiB (32 banks) | 32K / 256K / 2M / 0M | `yes` / `yes` | `f16,bf16,i8,i4` (`16x16x16`) |
| `gfx1151` | `rdna3` | 40 | 32 | 1536 (`24`) | 16 | 64 KiB (32 banks) | 32K / 256K / 4M / 32M | `yes` / `yes` | `f16,bf16,i8,i4` (`16x16x16`) |
| `gfx1200` | `rdna4` | 32 | 32 | 1536 (`24`) | 16 | 64 KiB (32 banks) | 32K / 256K / 4M / 32M | `yes` / `yes` | `f16,bf16,i8,i4` (`16x16x16`) |
| `gfx1201` | `rdna4` | 64 | 32 | 1536 (`24`) | 16 | 64 KiB (32 banks) | 32K / 256K / 8M / 64M | `yes` / `yes` | `f16,bf16,i8,i4` (`16x16x16`) |

**Live SKU Overrides:** `default_cus` provides compile-time defaults, while runtime helpers (`src/gpu/arch_spec.zig::planGemmSchedule` and `src/gpu/live_autotune.zig::SkuKey`) read live `cu_count`, `l2_kb`, `l3_kb`, and `power_cap_w` directly from KFD topology and sysfs — accommodating harvested SKUs (for example, 60-CU Radeon PRO W7800 / 72-CU V620 vs 72-CU RX 6900 XT on `gfx1030`) without recompiling.

---

## 3. Layer 2 — Micro-IR Schema & Analytical Solver

Defined in [`tools/kir/targets.zig`](../tools/kir/targets.zig), [`tools/kir/planner.zig`](../tools/kir/planner.zig), and [`tools/kir/emit.zig`](../tools/kir/emit.zig):

### 3.1 Core IR Types

| Type | Fields | Purpose |
| --- | --- | --- |
| `TargetSpec` | `name`, `family`, `default_cus`, `wave_size`, `simds_per_cu`, `vgprs_per_simd`, `vgpr_granule`, `lds_per_cu_bytes`, `l0/l1/l2/l3`, `has_dot*`/`has_wmma*`, `wmma_mnk` | Target silicon constraints and MMA capabilities |
| `TileProblem` | `name`, `bm`, `bn`, `bk`, `tm`, `tn`, `nbuf`, `pad`, `swizzle`, `b_rot`, `srp_override`, `rast_m`, `split_k`, `k_tailed`, `dtype_{a,b,acc,out}` | Tile geometry, double-buffering, swizzle, and data types |
| `QuantDecoderSpec` | `scheme` (`none \| hi2_v5 \| hi2_v6 \| i8 \| i4`), `bits`, `group_size`, `hadamard_len`, `use_sdot4`, `use_lut` | Models extra decoder/dequant/FWHT VGPR budget |
| `CachePolicy` | `rast_m`, `use_slc`, `use_glc`, `use_dlc`, `recommended_split_k`, `working_set_bytes`, `fits_l1`, `fits_l2`, `fits_l3` | L1/L2/L3 cache hierarchy & streaming policy |
| `EpilogueDAG` | Ordered `EpilogueOp`s (`store_f16 \| store_f32 \| bias \| residual \| gelu_erf \| gelu_tanh \| silu \| scale \| swiglu`) | Composable output transformations and extra VGPRs |
| `IsaConstraint` | `kernel_name`, `max_vgprs`, `require_insns`, `forbid_insns`, `min_waves_per_simd`, `lds_bytes` | Machine-checkable ELF64 `.hsaco` acceptance gate |
| `KernelSchedule` | Resolved `mma_op`, `threads`, `waves`, `mwaves`/`nwaves`, `wm`/`wn`, `srp`, `stage_bytes`, `lds_bytes`, `bank_conflict_free`, `vgpr_alloc`, `waves_per_simd`, `cache_policy`, `isa_manifest` | Complete solved schedule ready for emission |

### 3.2 Solver Invariants & Scheduling Rules

1. **Wave32 Geometry:**
   - Workgroup thread count `T = (BN / TN) * (BM / TM)` (`TX * TY`), `WAVES = T / 32`.
   - Wave partition `MWAVES = (WAVES == 8 && BM >= BN) ? 4 : 2`, `NWAVES = WAVES / MWAVES`, `WM = (BM / MWAVES) / 16`, `WN = (BN / NWAVES) / 16`.
2. **LDS XOR Swizzle & Conflict Freedom:**
   - Bank-conflict-free XOR swizzle requires `PAD == 0`, `CPR = BK / 8 ∈ {2, 4, 8}`, `TX % 8 == 0`, and `TY % 8 == 0` (enforced via `static_assert` in `KirTileSchedule` and formally proven in Lean 4).
   - Non-swizzled schedules rely on non-32-bank-multiple padding (`PAD != 0`).
   - Double-buffering capacity checks `LDS_BYTES = NBUF * (BM + BN) * (BK + PAD) * 2 <= lds_per_cu_bytes / min_blocks`.
3. **VGPR Granule & Occupancy Cliffs:**
   - Estimates accumulators + prefetch (`raw_buffer_load_b128`) + fragments + epilogue + quant decoder VGPRs, rounds up to `vgpr_granule` (`16` on `gfx1030`/`gfx1031`/`gfx1150`, `24` on `gfx1100`/`gfx1101`/`gfx1151`/`gfx1200`/`gfx1201`), and derives `waves_per_simd = min(max_waves_per_simd, vgprs_per_simd / vgpr_alloc)` and `__launch_bounds__`.
4. **Automatic MMA Lowering:**
   - RDNA3 / RDNA3.5 / RDNA4: `v_wmma_f32_16x16x16_f16` / `bf16` / `iu8` / `iu4`.
   - RDNA2 (`gfx103x`): `v_dot2_f32_f16` / `v_dot4_i32_i8`.
5. **Dynamic CU/Cache Scaling (`src/gpu/arch_spec.zig::planGemmSchedule`):**
   - **Split-K:** When `spatial < 2 * cus` and `nk >= 4`, scales `split_k` up to fill `2 * cus` subject to partial buffer memory while avoiding 4 KiB stride aliasing (`(stride_b & 4095) == 0`).
   - **L2/L3 Rasterization Width (`rast_m`):** Halves candidate `rast_m` (`8 -> 4 -> 2`) until active tile group working set `(active_m + active_n) * k * elem_bytes <= llc_bytes` (`l3_infinity_cache_mb` if non-zero, else `l2_mb`).
   - **Non-Temporal Streaming (`use_slc`):** Enabled when `weight_bytes > 0.75 * llc_bytes` and `m <= tile_bm` (cold decode weights bypass L2/L3 cache).

---

## 4. Layer 3 — Pure-Zig Build CLI (`tools/kir/`) & Code Generation

Built automatically during `zig build` via `buildHostKirTool` in `build.zig` (`tools/kir/main.zig`), providing zero-Python host tooling:

| Subcommand | Role | Key Flags |
| --- | --- | --- |
| `kir emit` | Emits / checks `hix2_arch_spec.h`, `src/gpu/arch_spec.zig`, `dense_gemm.hip` | `--check`, `--root`, `--hip-dir`, `--common-dir`, `--zig-dir` |
| `kir check-isa` | Audits ELF64 `.kd` (`vgpr_count`, `sgpr_count`, `lds`, `private_segment_fixed_size`) + `NT_AMDGPU_METADATA` + required/forbidden ISA regexes | `--hsaco`, `--kernel`, `--max-vgprs`, `--threads-per-wg`, `--max-occupancy-delta` |
| `kir verify-isa` | Runs Tier-1 static AMDGCN CFG, `EXEC`, barrier, LDS, and P2P happens-before verifier | `--asm` \| `--hsaco`, `--kernel`, `--mcpu`, `--check-p2p`, `--json` |
| `kir pareto` | Solves and ranks Pareto-optimal tile schedules for a target architecture & problem shape | `--arch`, `--m`, `--n`, `--k`, `--num-cus`, `--top-k`, `--json` |

All generated artifacts and HIP headers use bare `#include "..."` directives (`#include "hix2_arch_spec.h"`, `#include "hix2_kir_gemm.h"`), compatible with family-scoped kernel directories (`kernels/hip/{common,quant,qwen4,inkling2,lfm3}/`).

---

## 5. Layer 4 — Header-Only HIP Templates & `dense_gemm` Reference Slice

Located under [`kernels/hip/common/`](../kernels/hip/common/):

- [`hix2_kir_sched.h`](../kernels/hip/common/hix2_kir_sched.h): `KirTileSchedule`, `kir_rasterize_tile`, `kir_split_k_range`, `kir_make_buffer_rsrc`, `kir_buffer_load_b128`, `kir_load_tile_ab`, `kir_store_tile_ab_lds`, `kir_run_k_loop`
- [`hix2_kir_mma.h`](../kernels/hip/common/hix2_kir_mma.h): `KirMmaTile` unifying RDNA2 (`v_dot2_f32_f16`) and RDNA3+ (`v_wmma_f32_16x16x16_f16`) behind `zero`, `compute_stage`, `for_each_elem`, `for_each_with`
- [`hix2_kir_epilogue.h`](../kernels/hip/common/hix2_kir_epilogue.h): `KirDenseStoreEpilogue`, `KirVitEpilogue`, `kir_gelu_erf`, `kir_silu_round_f16`
- [`hix2_kir_gemm.h`](../kernels/hip/common/hix2_kir_gemm.h): `kir_dense_gemm_run`, `kir_dense_gemm_dispatch`, `kir_dense_gemm_sk_reduce_run`

**Reference Slice Results (`dense_gemm`):**
- Reduced `dense_gemm.hip` + `hix2_dense_gemm.h` from **1,025 LOC → 200 LOC (-80.5%)** while preserving 100% of ABI kernel symbols (`abi/hix2_abi.h`).
- Audited on ROCm LLVM for both `gfx1030` (`v_dot2c_f32_f16`) and `gfx1100` (`v_wmma_f32_16x16x16_f16`) with **`spill=0v/0s`, `scratch=0B`**, zero `flat_*` / `v_movrel` / `s_atomic_*` / `buffer_wbinvl1` instructions. See [docs/kir_architecture.md](kir_architecture.md) for per-kernel VGPR/LDS tables and the migration roadmap for `hi2_v5`, `hi2_v6`, `qwen4_hc`, `lfm3_block`, and `qwen4_megakernel`.

---

## 6. Layer 5 — Three-Tier Verification & Autotuning Stack

### Tier 1 — Static AMDGCN CFG & Happens-Before Verifier (`tools/kir/verify_isa.zig`, `kir verify-isa`)

Runs deterministically over LLVM AMDGCN disassembly (`llvm-objdump -d`) partitioned into scalar-branch basic blocks, tracking abstract state:

$$\sigma = \langle \text{exec\_state}, \; \text{vcnt}, \; \text{vscnt}, \; \text{lgkmcnt}, \; \text{lds\_epoch}, \; \text{gl0\_dirty}, \; \text{gl1\_dirty}, \; \text{smem\_dirty}, \; \text{in\_spin} \rangle$$

Enforces three mandatory invariants on `.hsaco` binaries:
1. **Uniform Barrier & `EXEC` Safety:** Every `s_barrier` (and RDNA4 `s_barrier_signal`/`s_barrier_wait`) must be reached with `exec_state == FULL_UNIFORM` (never nested inside lane-divergent `v_cmp_*` → `s_and_saveexec_b32`).
2. **LDS Producer-Consumer Barrier Pairing:** Addressable LDS writes (`ds_write_*`/`ds_store_*`/`ds_add_*`) followed by addressable LDS reads (`ds_read_*`/`ds_load_*`) require `lgkmcnt(0)` (RDNA4 `s_wait_dscnt 0`) + barrier separation across non-disjoint stages. Intra-wave crossbar instructions (`ds_bpermute_*`, `ds_swizzle_*`) are explicitly excluded from addressable LDS barrier checks.
3. **P2P / Megakernel Release-Acquire & Spin Liveness:**
   - *Release:* Prior payload stores must drain (`s_waitcnt_vscnt null, 0` / RDNA4 `s_wait_storecnt 0`) before coherent `glc` / atomic publication.
   - *Acquire:* Waiting on a coherent global flag must pair `glc` loads with explicit cache invalidation (`buffer_gl1_inv` + `buffer_gl0_inv`, plus `s_dcache_inv` for SMEM) before payload reads.
   - *Liveness:* Poll loops over global coherent flags must include `s_sleep` and a bounded timeout/abort exit.

Mandatory ISA blocklist enforced across all compiled `.hsaco` modules (`zig build isa-audit`): `\bs_atomic_`, `\bbuffer_wbinvl1\b`, `\bv_movrel`, `flat_load_|flat_store_`.

### Tier 2 — Offline Pareto / CompileIQ Search & Opt-In Live Autotuner

- **Offline Analytical Pareto Search (`kir pareto`, implemented in `tools/kir/planner.zig`):**
  1. `kir pareto [--arch ...] [--m ...] [--n ...] [--k ...] [--top-k ...] [--json]`: Enumerates and ranks Pareto-optimal schedules across `(BM, BN, BK, TM, TN, NBUF, SRP, BROT, split_k)` using `tools/kir/targets.zig`.
  2. Scores each candidate's `effective_waves_per_simd`, `vgpr_headroom_to_cliff`, tile arithmetic intensity, L1/L2/L3 Infinity Cache fit, and CU utilization, then prunes strictly dominated configurations. `--json` emits a machine-readable ranking.
- **Build-Time ISA & Occupancy Gate (`zig build isa-audit`):**
  1. Compiles all Wave32 `.hsaco` modules via ROCm LLVM and runs `kir emit --check` for generated-artifact drift.
  2. Runs `kir check-isa` per kernel with `--max-vgprs`, required/forbidden ISA patterns, and occupancy checks; `kir verify-isa` provides Tier-1 happens-before verification on disassembly or `.hsaco`.
- **Runtime Selector (`src/gpu/live_autotune.zig`):**
  - Partitioned by live `SkuKey` (`arch_id`, `cu_count`, `l2_kb`, `l3_kb`, `power_cap_w`), `OpKind` (`dense_gemm`, `hi2_v6_gemm`, `hi2_v6_gemv`, `qsa_prefill`), and `MBucket` (`m1`..`m257_plus`), over up to `MAX_CANDIDATES = 8` pre-compiled, ISA-audited kernels.
  - `AutotuneMode.off` (default): `O(1)` analytical dispatch with zero allocation, zero disk I/O, and zero measurement overhead.
  - `AutotuneMode.calibrate` / `.bandit`: Opt-in per-SKU UCB1 calibration persisted to `tune_<arch>_cu<N>_l2<K>_l3<K>_p<W>.json` with thermal-shift re-exploration (`reopenOnThermalShift`).

### Tier 3 — Real Lean 4 Formal Proofs (`.github/workflows/lean4-verify.yml`, `formal/lean/`)

Pinned to **`leanprover/lean4:v4.36.0`** with **zero Mathlib**, zero `sorry`/`admit`, zero custom axioms, and CI enforcement via `#print axioms` verifying dependencies only on standard Lean axioms (`{propext, Classical.choice, Quot.sound}`):

| Module | Proved Invariants & Key Theorems | Grounded HIP / Zig Targets |
| --- | --- | --- |
| `Hix2Formal.Wave32Model` | `EXEC` save/restore (`push_pop_exec_restores`), uniform barrier reachability (`barrier_requires_full_uniform`), wait+cache invalidation necessity (`wait_alone_leaves_caches_dirty`, `fullAcquireInv_clean_and_drained`), and happens-before transitivity (`release_acquire_forms_hb`) | `hix2_mega_sync.h`, `hix2_rdna.h`, `hix2_common.h` |
| `Hix2Formal.P2pRingProof` | Push-only 2-slot ring non-aliasing (`stageAddr_disjoint`, `ring_no_overwrite_unread_slot`), 32-bit sequence wraparound (`p2pBefore_forward_step`), peer-first/self-last announce (`announceOrder_peers_before_self`), `vscnt(0)` drain (`ring_announce_requires_vscnt_zero`), reader acquire visibility (`ring_reader_acquire_visibility`), and abort lockout (`ring_abort_blocks_new_round`) | `hix2_p2p_common.h`, `p2p_allreduce.hip` |
| `Hix2Formal.MegaSyncProof` | Generation/abort bit encoding (`nextGen32_not_aborted`, `withAbortBit_preserves_gen`), flat ticket uniqueness (`flat_unique_last_cta`), 8-group striped tree barrier conservation & deadlock freedom (`stripeGrpSz_sum_eq_nCtas`, `striped_barrier_no_premature_release`, `striped_barrier_progress`), cache invalidation (`mega_sync_cache_invalidation`), and bounded abort (`mega_abort_bounded_observation`) | `hix2_mega_sync.h` |
| `Hix2Formal.KirLdsProof` | XOR LDS swizzle injectivity & alignment (`storeOffSwz_bijective`, `storeOffSwz_bounds_and_aligned`), producer/consumer offset agreement (`fragOff_matches_storeOff`), 32-bank conflict freedom (`storeOff_row_bank_conflict_free`, `storeOff_col_bank_conflict_free`), and `NBUF=2` double-buffer race freedom (`pingPongBase_disjoint`, `kirRunKLoop_nbuf2_race_free`) | `hix2_kir_sched.h`, `hix2_kir_gemm.h` |
| `Hix2Formal.Qwen4Invariants` *(landing in PR #103)* | Qwen3.8-Flash-Next HC TP-sharding partition bounds/disjointness/coverage (`hcShard_in_bounds`, `hcShard_disjoint`, `hcShard_covers`), HI2 v6.1 `cid=18`/`cid=20` bitstream wraparound bounds (`bitStreamStep_lt_bc`, `bitStreamWi_lt_wc`, `cid18_cid20_all_slices_valid`), and 262K pooled-KV VRAM budget invariants | `qwen4_megakernel.hip`, `hix2_hi2_v6.h`, `src/cli/serve.zig` |

---

## 7. Quick Verification Commands

```bash
# 1. Check generated KIR artifacts for drift and run host KIR tests
zig build && ./zig-out/bin/kir emit --check
zig build test

# 2. Build all Wave32 .hsaco kernels & run ISA audit (0v/0s spills, scratch=0B, HB checks)
zig build -Doptimize=ReleaseFast isa-audit

# 3. Run Tier-1 happens-before verifier or Pareto solver directly via pure-Zig KIR CLI
./zig-out/bin/kir pareto --arch gfx1030 --m 2048 --n 2560 --k 2560 --top-k 5

# 4. Verify all Lean 4 proofs offline (zero sorry/admit/custom axioms)
(cd formal/lean && lake build)
```
