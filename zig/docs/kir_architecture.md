# HIX2-KIR: Hardware-Aware Kernel Micro-IR & Template Architecture

HIX2-KIR is a zero-dependency, build-time hardware-aware Micro-IR implemented in pure Zig (`tools/kir/`), header-only HIP template library (`kernels/hip/hix2_arch_spec.h`, `kernels/hip/hix2_kir_*.h`), and native Zig CU/cache runtime planner (`src/gpu/arch_spec.zig`) for AMD RDNA2/RDNA3/RDNA3.5/RDNA4 (`wave_size = 32`).

**Zero Python at runtime:** `tools/kir/` runs strictly ahead-of-time/build-time to solve tile schedules, emit deterministic C++/HIP/Zig artifacts, and audit `kir check-isa` constraint manifests. All runtime kernel selection and CU/cache scheduling execute in native Zig (`src/gpu/arch_spec.zig`) over precompiled `.hsaco` binaries.

---

## 1. Three-Layer Architecture

### Layer 1: Target Hardware Database (`tools/kir/targets.zig`)
Single source of truth for 8 RDNA targets (`gfx1030`, `gfx1031`, `gfx1100`, `gfx1101`, `gfx1150`, `gfx1151`, `gfx1200`, `gfx1201`), encoding:
- **Execution & Register File:** `wave_size=32`, `simds_per_cu=2`, `vgprs_per_simd` (`1024` vs `1536`), `vgpr_granule` (`16` vs `24`), `max_waves_per_simd=16`
- **Scratchpad & Cache Hierarchy:** `lds_per_cu_bytes=65536`, `lds_banks=32`, `l0_kb` (`16`/`32`), `l1_kb` (`128`/`256`), `l2_mb` (`2`..`8`), `l3_infinity_cache_mb` (`0`..`128`), `cache_line_bytes=128`
- **Compute Capabilities:** `has_dot4_i8`, `has_dot2_f16`, `has_wmma_f16`, `has_wmma_bf16`, `has_wmma_i8`, `has_wmma_i4`, `wmma_mnk` (`16x16x16` on RDNA3/3.5/4)

Emits:
1. `kernels/hip/hix2_arch_spec.h` — compile-time `constexpr hix2_kir::ArchSpec kTargetArch` selected via `__gfx1030__`..`__gfx1201__`.
2. `src/gpu/arch_spec.zig` — native Zig `ArchSpec` table + `planGemmSchedule(...)` scaling `split_k`, L3 rasterization width (`rast_m`), `persistent_ctas`, and `use_slc` from live `num_cus`, `(M, N, K)`, `l2_mb`, and `l3_infinity_cache_mb` with zero hardcoded CU counts or dimensions.

### Layer 2: Micro-IR, Solver & Deterministic Emitter (`tools/kir/`)
- `planner.zig`: Typed definitions (`targets.TargetSpec`, `TileProblem`, `QuantDecoderSpec`, `CachePolicy`, `EpilogueOp`, `EpilogueDAG`, `IsaConstraint`, `KernelSchedule`, `LdsLayout`).
  - **LDS Layout & Bank-Conflict Solver:** Enforces 32-bank conflict-free XOR swizzle (`PAD == 0`, `CPR in {2,4,8}`, `TX % 8 == 0`, `TY % 8 == 0`) or non-32-bank-multiple padding, plus double-buffering occupancy constraint `2 * stage_bytes <= lds_per_cu_bytes / min_blocks`.
  - **VGPR & Occupancy Solver:** Estimates accumulator, prefetch (`raw_buffer_load_b128`), fragment, epilogue, and quant-decoder VGPRs, rounds to `vgpr_granule` (`16` or `24`), and solves `waves_per_simd` and safe `__launch_bounds__`.
  - **Auto MMA Selection:** Routes FP16/INT8 GEMM tiles to `v_wmma_f32_16x16x16_f16` / `v_wmma_i32_16x16x16_iu8` on RDNA3/4 and `v_dot2_f32_f16` / `v_dot4_i32_i8` on RDNA2.
  - **L1/L2/L3 Cache Policy & ISA Manifest:** Plans `rast_m`, `use_slc`, `use_dlc`, CU-scaled Split-K (avoiding 4 KiB stride aliasing), and emits exact `kir check-isa` regex constraints.
- `emit.zig`: Deterministic generator (`kir emit`) with `--check` drift verification and layout-agnostic CLI flags (`--root`, `--hip-dir`, `--common-dir`, `--zig-dir`).

### Layer 3: Header-Only HIP Templates & `dense_gemm` Slice (`kernels/hip/`)
- `hix2_kir_sched.h`: `KirTileSchedule`, `kir_rasterize_tile`, `kir_split_k_range`, `kir_make_buffer_rsrc`, `kir_buffer_load_b128`, `kir_load_tile_ab`, `kir_store_tile_ab_lds`, `kir_run_k_loop`.
- `hix2_kir_mma.h`: `KirMmaTile` unifying RDNA2 `hix2_dot2_u32` and RDNA3+ `hix2_wmma_f32_f16` behind a single `compute_stage` / `emit_outputs` / `for_each_elem` / `for_each_with` interface.
- `hix2_kir_epilogue.h`: Composable epilogue functors (`KirDenseStoreEpilogue`, `KirVitEpilogue`, `kir_gelu_erf`, `kir_silu_round_f16`).
- `hix2_kir_gemm.h`: Unified `kir_dense_gemm_run`, `kir_dense_gemm_dispatch`, and `kir_dense_gemm_sk_reduce_run`.
- `hix2_dense_gemm.h` & `dense_gemm.hip`: Drop-in replacement preserving 100% of exported C kernel symbols (`abi/hix2_abi.h`) and downstream callers (`qwen4_hc.hip`, `lfm3_block.hip`, `inkling2_vit.hip`, `qwen4_vision.hip`).

---

## 2. PR #87 (`refactor/model-family-layout`) & Issue #71 Compatibility

- **Bare Header Includes:** All KIR headers and generated `.hip` files use bare `#include "..."` directives (`#include "hix2_arch_spec.h"`, `#include "hix2_kir_gemm.h"`, `#include "hix2_abi.h"`), never `../` relative paths.
- **PR #87 Family-Directory Mapping:**
  - `kernels/hip/common/` ← `hix2_arch_spec.h`, `hix2_kir_{sched,mma,epilogue,gemm}.h`, `hix2_dense_gemm.h`, `dense_gemm.hip`, `hix2_common.h`, `hix2_rdna.h`, `hix2_wmma.h`
  - `kernels/hip/quant/` ← `hi2_v5.hip`, `hi2_v6.hip`, `hi2_gemv.hip`, `hi2_prefill_a8.hip`, `hi2_prefill_a16.hip`, `hix2_hi2_v*.h`
  - `kernels/hip/qwen4/` ← `qwen4_hc.hip`, `qwen4_megakernel.hip`, `qwen4_moe.hip`, `qwen4_gdn.hip`, `qwen4_qsa.hip`, `qwen4_vision.hip`, `hix2_qwen4.h`
  - `kernels/hip/inkling2/` ← `inkling2_vit.hip`, `inkling2_megakernel.hip`, `inkling2_prefill_*.hip`, `hix2_inkling2_attn.h`
  - `kernels/hip/lfm3/` ← `lfm3_block.hip`, `lfm3_audio.hip`, `lfm3_vision.hip`
  - `kir emit --common-dir kernels/hip/common --zig-dir src/gpu` emits directly into PR #87's layout with zero code edits.
- **Issue #71 ISA Audit Gates:** Every kernel in `dense_gemm.hsaco` and all downstream callers passes `kir check-isa` with `wave=32`, `spill=0v/0s`, `scratch=0B`, zero `flat_load_|flat_store_`, and zero `v_movrel` on both `gfx1030` and `gfx1100`.

---

## 3. Before / After LOC & ISA Audit Comparison

### Dense GEMM Vertical Slice LOC

| File | Before LOC | After LOC | Notes |
| --- | ---: | ---: | --- |
| `kernels/hip/dense_gemm.hip` | 178 | 63 | Generated via `kir emit` |
| `kernels/hip/hix2_dense_gemm.h` | 847 | 137 | Thin bridge onto `hix2_kir_*.h` |
| **Total dense GEMM slice** | **1,025** | **200** | **-80.5% (-825 LOC)** |

Shared KIR infrastructure added (`tools/kir/*` + `hix2_arch_spec.h` + `hix2_kir_*.h` + `src/gpu/arch_spec.zig`): 2,415 LOC total (including target specs and unit tests) reusable across all prefill/decode/MoE kernels.

### Observed ISA Audit (`kir check-isa` via ROCm `7.14` LLVM)

| Kernel | `gfx1030` (`v_dot2c_f32_f16`) | `gfx1100` (`v_wmma_f32_16x16x16_f16`) |
| --- | --- | --- |
| `hix2_dense_gemm_128x128` | `vgpr=238/256 kd=240 4w/simd sgpr=42 spill=0v/0s lds=32768B scratch=0B` | `vgpr=256/256 kd=256 5w/simd sgpr=42 spill=0v/0s lds=32768B scratch=0B` |
| `hix2_dense_gemm_64x128` | `vgpr=197/256 kd=200 4w/simd sgpr=42 spill=0v/0s lds=49152B scratch=0B` | `vgpr=215/256 kd=248 5w/simd sgpr=42 spill=0v/0s lds=49152B scratch=0B` |
| `hix2_dense_gemm_64x64` | `vgpr=140/256 kd=200 4w/simd sgpr=40 spill=0v/0s lds=32768B scratch=0B` | `vgpr=128/256 kd=248 5w/simd sgpr=38 spill=0v/0s lds=32768B scratch=0B` |
| `hix2_dense_gemm_32x64` | `vgpr=90/256 kd=168 5w/simd sgpr=36 spill=0v/0s lds=24576B scratch=0B` | `vgpr=86/256 kd=248 5w/simd sgpr=36 spill=0v/0s lds=24576B scratch=0B` |
| `hix2_dense_gemm_64x128_sk` | `vgpr=212/256 kd=216 4w/simd sgpr=36 spill=0v/0s lds=24576B scratch=0B` | `vgpr=196/256 kd=248 5w/simd sgpr=34 spill=0v/0s lds=24576B scratch=0B` |
| `hix2_dense_gemm_64x64_sk` | `vgpr=140/256 kd=200 4w/simd sgpr=37 spill=0v/0s lds=32768B scratch=0B` | `vgpr=128/256 kd=248 5w/simd sgpr=38 spill=0v/0s lds=32768B scratch=0B` |
| `hix2_dense_gemm_32x64_sk` | `vgpr=90/256 kd=168 5w/simd sgpr=36 spill=0v/0s lds=24576B scratch=0B` | `vgpr=86/256 kd=248 5w/simd sgpr=36 spill=0v/0s lds=24576B scratch=0B` |
| `hix2_dense_gemm_sk_reduce` | `vgpr=30/48 kd=32 16w/simd sgpr=22 spill=0v/0s lds=0B scratch=0B` | `vgpr=30/48 kd=32 16w/simd sgpr=22 spill=0v/0s lds=0B scratch=0B` |

---

## 4. Migration Roadmap for Remaining Kernel Families

| Target File | Current LOC | Duplicated Patterns to Extract | Proposed KIR Extension | Est. Post-Migration LOC |
| --- | ---: | --- | --- | ---: |
| `kernels/hip/hi2_v5.hip` | 1,617 | Repeated `sdot4_i8` / `v_perm_b32` 2/3/4/8-bit unpack, Split-K LDS reduction (`s_red`), GEMV vs BM16/BM64 loops | Add `KirQuantDecoder<hi2_v5>` + `KirSplitKReduce` in `hix2_kir_quant.h`; emit 7 GEMV/GEMM instantiations via `kir emit` | ~450 |
| `kernels/hip/hi2_v6.hip` | 1,210 | Repeated `bm16`/`m4`/`cta_sk4`/`grouped` dispatch loops, row-scale epilogue, RDNA2/RDNA3 `__launch_bounds__` | Add `KirQuantDecoder<hi2_v6>` (`QuantDecoderSpec`) + per-arch `__launch_bounds__` from `tools/kir/planner.zig` | ~380 |
| `kernels/hip/qwen4_hc.hip` | 922 | Already delegates `hix2_qwen4_hc_up_gate_mix_*` to `hix2_dense_gemm.h`; remaining norm/silu/combine share row-reduce boilerplate | Move row-wise RMSNorm + SiLU-div epilogues onto `hix2_kir_epilogue.h` + `hix2_kir_reduce.h` | ~420 |
| `kernels/hip/lfm3_block.hip` | 2,842 | `hix2_lfm3_mlp_swiglu_gemm_64x64` duplicates `hix2_kir_sched.h` / `KirMmaTile` loop for dual-weight `(W1, W3)` | Parameterize `kir_dual_weight_gemm_run<P>` in `hix2_kir_gemm.h` + move elementwise ops to `hix2_kir_epilogue.h` | ~1,100 |
| `kernels/hip/qwen4_megakernel.hip` | 3,771 | Hand-maintained LDS union sizing, per-arch VGPR caps (`<= 128`), duplicated GDN/QSA/MoE inner dot loops | Drive LDS union offsets and VGPR occupancy checks from `tools/kir/planner.zig`; extract `KirMmaTile` / `sdot4_i8` tile helpers | ~2,100 |

---

## 5. Offline Pareto & Occupancy-Delta ISA Gate (`kir pareto` + `kir check-isa`)

All tuning and hardware auditing remain **strictly build/dev-time** (`ZERO` Python at inference runtime). The closed-loop workflow locks every KIR schedule against real LLVM register allocation and silicon latency:

1. **Analytical Pareto Pruning (`kir pareto`):**
   - Reads `tools/kir/targets.zig` and calls `planner.enumerateDenseGemmCandidates` / `planner.solveSchedule` across valid `(BM, BN, BK, TM, TN, NBUF, SRP, BROT, split_k)` tuples for `(arch, op, M, N, K)`.
   - Scores each candidate's `effective_waves_per_simd = min(vgpr_waves_per_simd, lds_waves_per_simd)`, `vgpr_headroom_to_cliff`, tile arithmetic intensity, L1/L2/L3 Infinity Cache fit, and CU utilization, then prunes strictly dominated configurations via multi-objective Pareto dominance (`planner.paretoPrune`).
2. **Compile & Occupancy-Delta ISA Audit (`zig build isa-audit` + `kir check-isa`):**
   - Compiles KIR kernels to `.hsaco` via ROCm `clang` / `llvm-mc` / `ld.lld`.
   - Invokes `kir check-isa --threads-per-wg <T> --expected-waves-per-simd <W> --max-occupancy-delta 0 --json` to reject spills, scratch usage, forbidden instructions (`flat_*`, `v_movrel`), and planner-vs-LLVM occupancy-cliff regressions (`occupancy_delta = expected_waves_per_simd - effective_waves_per_simd`).
   - `zig build isa-audit` also runs `kir emit --check` to reject generated-artifact drift.
3. **Isolated Silicon Microbench & Receipt:**
   - Benchmarks audited `.hsaco` survivors on isolated silicon, recording latency, HBM/L3 bandwidth, power draw, and FP64 numerical parity; `kir pareto --json` provides the winning schedule ranking used to lock target parameters into `tools/kir/emit.zig` / `build.zig`.

```bash
# 1. Portable analytical Pareto ranking (macOS / Linux, no GPU required)
./zig-out/bin/kir pareto --arch gfx1030 --m 64 --n 4096 --k 4096 --json

# 2. Compile + occupancy-delta ISA gate (on ROCm host)
zig build -Doptimize=ReleaseFast -Dgpu-arch=both isa-audit
```
