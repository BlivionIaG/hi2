# HIX2-KIR Formal Verification & CompileIQ Schedule Search Blueprint

> **Design invariant:** Zero Python, zero Lean runtime, and zero verification overhead in production inference. All verification and compiler/schedule search run **strictly offline at build/CI time** over `tools/kir/` and compiled `.hsaco` binaries, preserving `hix2`'s native Zig runtime (`src/gpu/arch_spec.zig`, `src/gpu/live_autotune.zig`).

This blueprint adapts three external lines of work to HIX2-KIR on AMD RDNA2 (`gfx1030`/`gfx1031`), RDNA3/3.5 (`gfx1100`–`gfx1151`), and RDNA4 (`gfx1200`/`gfx1201`):

1. **`facebookresearch/lean_kernel_verify` (LKV) & TensorLean:** Mechanical translation of compiler-emitted assembly (PTX in LKV/TensorLean; AMDGCN `.s`/`.hsaco` in `hix2`) into a lightweight Kernel IR capturing control flow, masking, address bounds, and happens-before synchronization, discharging safety proofs via Lean 4 `native_decide` / SMT.
2. **NVIDIA CompileIQ:** Two-layer offline search over kernel schedule parameters and backend compiler controls (`nvcc`/`ptxas` flags in CompileIQ; LLVM `clang`/MIR knobs in `hix2`), gating candidates through ISA/correctness checks and locking winners into static artifacts (analogous to CompileIQ ACFs).
3. **AMDGCN Wave32 Memory & Execution Model:** Explicit modeling of `EXEC`-mask divergence, scalar wait counters (`vmcnt`/`vscnt`/`lgkmcnt` on RDNA2/3; split `s_wait_loadcnt`/`s_wait_storecnt`/`s_wait_dscnt` on RDNA4), workgroup barriers (`s_barrier` vs RDNA4 `s_barrier_signal`/`s_barrier_wait`), and L0/L1/L2/L3 cache coherence (`glc`/`dlc`/`slc`, `sc0`/`sc1`/`nt`, `buffer_gl0_inv`/`buffer_gl1_inv`/`s_dcache_inv`).

---

## 1. Lean PTX → AMDGCN Wave32 Mapping

In LKV and TensorLean, compiler-emitted PTX is stripped of bulk arithmetic into a verification Kernel IR (KIR) that preserves control flow, thread/CTA predicates, memory addressing, asynchronous proxies, and synchronization edges, forming a symbolic **happens-before** graph ($\xrightarrow{\text{hb}} = (\xrightarrow{\text{po}} \cup \xrightarrow{\text{sw}})^+$). Because AMDGCN exposes explicit wait counters and hardware cache-invalidation instructions rather than PTX's implicit proxy/memory-space abstractions, every PTX synchronization primitive maps to a **pair** of AMDGCN mechanisms: (a) wait/barrier ordering and (b) cache visibility/invalidation.

| PTX / LKV Primitive | Semantics Modeled in LKV / TensorLean | AMDGCN RDNA2 / RDNA3 (`gfx103x` / `gfx11xx`) | AMDGCN RDNA4 (`gfx12xx`) | HIX2 Grounding & Notes |
| --- | --- | --- | --- | --- |
| `bar.sync` / `bar.arrive` | CTA-wide execution + shared/global visibility edge; requires uniform reachability across active threads | `s_barrier` (requires all waves in workgroup to reach with uniform control flow and non-corrupted `EXEC`) + `s_waitcnt lgkmcnt(0)` / `vscnt(0)` as needed | Split phase: `s_barrier_signal -1` + `s_barrier_wait -1` (allows overlap between signal and wait) | `hix2_kir_sched.h::kir_run_k_loop` (`__syncthreads()`); `hix2_kir_gemm.h` (`wave_live` guard must never wrap barriers) |
| Active thread mask / predication | Per-lane predicate bitmask; uniform vs divergent branch tracking | 32-bit `EXEC` mask (`s_and_saveexec_b32`, `s_or_b32 exec`, `s_xor_b32 exec`); uniform scalars via `s_readfirstlane_b32` | Same Wave32 `EXEC` model | `hix2_mega_sync.h::hix2_uniform_u32` pins scalar uniformity via `__builtin_amdgcn_readfirstlane` |
| `cp.async` + `cp.async.wait_group` | Async global→SMEM copy engine queue with in-flight group counter (`po` decoupled from completion) | No direct DMA-to-LDS op in HIX2-KIR: two-step `raw_buffer_load_b128` → VGPR (`s_waitcnt vmcnt(k)`) → `ds_write_b128` (`s_waitcnt lgkmcnt(0)`) | Same decoupled VMEM→VGPR→LDS or `s_wait_loadcnt(k)` + `s_wait_dscnt(0)` | `hix2_kir_sched.h::kir_load_tile_ab` + `kir_store_tile_ab_lds` |
| `mbarrier.arrive` / `mbarrier.try_wait` | Phase-parity arrival counter synchronizing producer/consumer roles | Emulated in global/LDS atomics + `s_waitcnt_vscnt null, 0` + `s_barrier` / spin-poll with `s_sleep` | Split `s_barrier_signal` / `s_barrier_wait` (intra-WG) or global atomic + `s_wait_storecnt 0` (cross-WG) | `hix2_mega_sync.h::hix2_mega_barrier_sync` (`next_gen` parity); `p2p_allreduce.hip::p2p_exchange_barrier` (`p = seq & 1u`) |
| `ld.acquire.{cta,gpu,sys}` | Acquire read forming $\xrightarrow{\text{sw}}$ edge from matching release; invalidates stale local caches | `global_load_* glc [dlc]` + `s_waitcnt vmcnt(0)` followed by `buffer_gl1_inv` / `buffer_gl0_inv` (+ `s_dcache_inv` for SMEM) + `s_waitcnt vmcnt(0) lgkmcnt(0)` | `global_load_*` with scope/cache bits (`sc0`/`sc1`, `th`) + `s_wait_loadcnt 0` + L0/L1 invalidation (`buffer_gl0_inv` / `global_inv`) | `hix2_mega_sync.h::hix2_load_u32_glc`, `hix2_p2p_common.h::hix2_g_atomic_load_sys_u32` (`__HIP_MEMORY_SCOPE_SYSTEM`) |
| `st.release.{cta,gpu,sys}` | Release write draining prior stores before publishing flag/counter | Prior stores drained via `s_waitcnt_vscnt null, 0`, then `global_store_* glc` + `s_waitcnt_vscnt null, 0` (or `__hip_atomic_store(..., __ATOMIC_RELEASE, ...)`) | Prior stores drained via `s_wait_storecnt 0`, then release store with `sc0`/`sc1` scope + `s_wait_storecnt 0` | `hix2_mega_sync.h::hix2_store_u32_glc`; `hix2_p2p_common.h::hix2_p2p_announce` (peers first, self last) |
| `.cta` / `.gpu` / `.sys` cache scopes | Visibility domain of coherence order | `.cta` → LDS (`lgkmcnt`) / L0 (`gl0`); `.gpu` → `glc` + `dlc` + `buffer_gl1_inv` + `buffer_gl0_inv` (L2 unified); `.sys` → `glc` + `slc` / system-scope atomics (bypass L0/L1/L2) | Explicit `sc0`/`sc1`/`nt` cache policy + scope bits in LLVM AMDGPU backend; `s_wait_loadcnt`/`s_wait_storecnt`/`s_wait_dscnt` | `hix2_common.h::hix2_load_uint4_slc` (`__builtin_nontemporal_load`), `hix2_rdna.h::hw_exp2_f32` (`s_waitcnt_depctr`) |

**Key architectural difference from PTX:** On NVIDIA PTX, `st.release` / `ld.acquire` bundle visibility and cache coherence into one instruction attribute; on AMDGCN, a wait instruction (`s_waitcnt_vscnt` / `s_waitcnt vmcnt(0)`) only orders **instruction completion**, while **cache coherence** across CUs/GPUs requires explicit `glc`/`dlc`/`slc` (or `sc0`/`sc1`) bits and explicit `buffer_gl1_inv` / `buffer_gl0_inv` / `s_dcache_inv` invalidations. Formal verification on AMDGCN must therefore verify **both** the wait-counter edge and the cache-invalidation edge.

---

## 2. Tier 1: Static AMDGCN CFG & Happens-Before Verifier (`tools/kir/verify_isa.zig`)

Tier 1 extends the regex/metadata checks in `kernels/check_isa.py` (`vgpr_count`, `private_segment_fixed_size`, `DEFAULT_FORBID_INSNS`, occupancy delta) with a **deterministic static analyzer over LLVM-disassembled AMDGCN basic blocks** (`llvm-objdump -d`), implemented in pure Zig (`tools/kir/verify_isa.zig`, invoked as `kir verify-isa`). Zero external solvers are required—pure Zig stdlib, keeping `tools/kir/` dependency-free.

### 2.1 Abstract Domain & Intra-Kernel CFG Extraction

For each kernel symbol extracted via `verify_isa.extractKernelDisasm(disasm, kernel_name)`, parse instructions into basic blocks $B = (V, E)$ partitioned on scalar branches (`s_branch`, `s_cbranch_*`, `s_setpc_b64`, `s_endpgm`). Track a lightweight per-program-point abstract state:

$$\sigma = \langle \text{exec\_state}, \; \text{vcnt}, \; \text{vscnt}, \; \text{lgkmcnt}, \; \text{lds\_epoch}, \; \text{gl0\_dirty}, \; \text{gl1\_dirty}, \; \text{smem\_dirty}, \; \text{in\_spin} \rangle$$

Where:
- `exec_state` $\in \{\text{FULL\_UNIFORM}, \; \text{SAVED\_MASKED}(d), \; \text{UNKNOWN\_DIVERGENT}\}$ tracks `EXEC` save/restore nesting depth $d$ (`s_and_saveexec_b32`, `s_or_b32 exec`, `s_mov_b32 exec`).
- `vcnt`, `vscnt`, `lgkmcnt` $\in \{0, 1, \dots, 63, \top\}$ track upper bounds on outstanding vector loads, vector stores, and LDS/SMEM ops (mapped uniformly from RDNA2/3 `s_waitcnt` / `s_waitcnt_vscnt` and RDNA4 `s_wait_loadcnt` / `s_wait_storecnt` / `s_wait_dscnt`).
- `lds_epoch` tracks producer-consumer phases across `s_barrier` (or RDNA4 `s_barrier_signal` $\to$ `s_barrier_wait`).
- `gl0_dirty`, `gl1_dirty`, `smem_dirty` $\in \{\text{CLEAN}, \text{MAY\_STALE}\}$ track whether global/scalar reads may hit stale L0/L1/K$ lines after a cross-CTA or P2P synchronization point.

### 2.2 Three Mandatory Tier 1 Passes

1. **Divergent `EXEC` & Uniform Barrier Check:**
   - **Rule:** Every `s_barrier` (and RDNA4 `s_barrier_signal`/`s_barrier_wait`) must be post-dominated/reached uniformly by all active waves in the workgroup with `exec_state == FULL_UNIFORM` (or an explicitly balanced `SAVED_MASKED` where all lanes of the wave enter identically, never inside a lane-divergent `v_cmp_*` $\to$ `s_and_saveexec_b32` region).
   - **HIX2 catch target:** Guards against putting `__syncthreads()` inside `if (!wave_live)` (cf. `hix2_kir_gemm.h:58-61,97` where `wave_live` is carefully scoped *inside* the `compute` callback, outside `kir_run_k_loop`'s `__syncthreads()`), or guarding a barrier with non-uniform `tid`/`lane` predicates.

2. **LDS Producer-Consumer & Barrier Ordering Check:**
   - **Rule:** Classify `ds_*` instructions into:
     - *Addressable LDS writes*: `ds_write_*`, `ds_store_*`, `ds_add_*`, `ds_min_*`, `ds_max_*`, `ds_cmpswap_*`, etc.
     - *Addressable LDS reads*: `ds_read_*`, `ds_load_*`.
     - **Explicit exclusions:** `ds_bpermute_*` (used in `hix2_moe_sort.h:54,82,84,247`) and `ds_swizzle_*` (used in `hix2_common.h:60,65,71`). These execute on the LDS crossbar for intra-wave register shuffles without touching addressable LDS banks or participating in cross-wave `s_barrier` protocols; treating them as LDS memory accesses would flood Tier 1 with false positives.
   - **Invariant:** Along any CFG path from an addressable LDS write to an addressable LDS read (without proven disjoint static bank/offset ranges, e.g., single-wave `tid`-private slots or `NBUF=2` distinct buffer halves `buf=0` vs `buf=1` in `hix2_kir_sched.h:163`), there must exist `s_waitcnt lgkmcnt(0)` (or `s_wait_dscnt 0`) followed by `s_barrier` (`s_barrier_signal` + `s_barrier_wait`). Conversely, overwriting an LDS buffer stage after `compute(buf)` must be separated by `s_barrier` before the next `lstore(buf)`.

3. **P2P / Megakernel Acquire-Release & `s_sleep` Liveness Check:**
   - **Release edge (`st.release`):** Before any global atomic/store acting as a barrier arrival or sequence publish (`global_atomic_*`, `global_store_* glc`), require `vscnt == 0` (`s_waitcnt_vscnt null, 0` / `s_wait_storecnt 0`) so all prior payload stores (e.g., `hix2_p2p_push_f16` in `hix2_p2p_common.h:262`, `p2p_exchange_barrier` in `p2p_allreduce.hip:105`, and `hix2_mega_barrier_sync` in `hix2_mega_sync.h:112`) are drained before signaling arrival.
   - **Acquire edge (`ld.acquire`):** On any spin-wait exit reading a global/system flag (`global_load_* glc [dlc]`), require `gl1_dirty == CLEAN` and `gl0_dirty == CLEAN` (`buffer_gl1_inv` + `buffer_gl0_inv` + `s_waitcnt vmcnt(0)`, plus `s_dcache_inv` + `lgkmcnt(0)` when reading via SMEM) before subsequent non-coherent payload loads (cf. `hix2_mega_sync.h:148-158`, `hix2_p2p_common.h:349`).
   - **Spin-loop bound & `s_sleep`:** Any backward edge polling a coherent global load (`global_load_* glc`) must contain `s_sleep` (preventing memory/arbiter starvation under Wave32 spin) and possess a finite escape edge (e.g., `HIX2_MEGA_BARRIER_MAX_SPINS` / `wait_ticks` abort check in `hix2_mega_sync.h:132` and `hix2_p2p_common.h:109`).

### 2.3 False-Positive / False-Negative Boundaries & Build-Time Enforcement

| Boundary | False Positives (Conservative Over-Approx) | False Negatives (Unsound Gaps in Tier 1) | Mitigation |
| --- | --- | --- | --- |
| **Address aliasing** | Static CFG cannot prove `lds + 0` (`buf=0`) and `lds + STAGE*2` (`buf=1`) are disjoint if base pointer is in a VGPR | Aliasing computed via dynamic runtime offsets (`peer_stage_va[j]`) across workgroups | Tag KIR-emitted LDS double-buffer offsets or verify `NBUF=2` phase separation on loop unroll; escalate cross-CTA/P2P protocols to Tier 3 |
| **Uniformity** | Branch on `s_cmp` derived from `v_readfirstlane` may look divergent if LLVM re-materializes into VALU | Subtle partial-wave entry into an inline-asm block if compiler splits blocks | Require `hix2_uniform_u32` (`readfirstlane` + `+s` pin, `hix2_mega_sync.h:12`) and check `EXEC` bitmask invariants across block predecessors |
| **Loop bounds** | Unknown trip count `kt1 - kt0` merges loop body and tail states | Bugs only reachable on exact edge trip counts (e.g., `kt1 - kt0 == 1` in `kir_run_k_loop` `BM < 128` path) | Unroll abstract interpretation for $k \in \{0, 1, 2, \ge 3\}$ symbolic trip counts |
| **Hardware hazards** | — | Microarchitectural hazards opaque to ISA-level CFG (e.g., GFX11 `VALUTransUseHazard` in `hix2_rdna.h:60-63`) | Keep explicit hazard pattern checks (`v_exp_f32` followed by `s_waitcnt_depctr`) inside `check_isa.py` / `verify_isa.zig` |

**Build-time enforcement:** Tier 1 is exposed as `kir verify-isa` and runs alongside `zig build isa-audit` (which enforces `kir emit --check` and `kir check-isa` gates on every `.hsaco`). Failing any Tier 1 check aborts `.hsaco` acceptance at build time—**zero runtime bytes, zero runtime cost**.

---

## 3. Tier 2: CompileIQ-Style Offline LLVM Knob + KIR Schedule Search

Currently, `tools/kir/planner.zig` (exposed via `kir pareto`) searches KIR-level `TileProblem` parameters (`bm`, `bn`, `bk`, `tm`, `tn`, `nbuf`, `srp_override`, `b_rot`, `split_k`, `rast_m`) using analytical Pareto pruning (`paretoPrune`), while `zig build isa-audit` compiles kernels with ROCm LLVM and gates them through `kir check-isa` (`--max-occupancy-delta 0` when supplied) and `kir emit --check`.

Following **NVIDIA CompileIQ**, Tier 2 extends this into a **joint two-layer offline search** over **(KIR Schedule Space) × (LLVM AMDGPU Code-Gen Knobs)**:

$$\mathcal{S}_{\text{KIR}} = (BM, BN, BK, NBUF, \text{split\_k}, \text{rast\_m}) \quad \times \quad \mathcal{S}_{\text{LLVM}} = (\text{unroll\_threshold}, \text{sched\_strategy}, \text{waves\_per\_eu}, \text{use\_slc})$$

### 3.1 Concrete Search Space & LLVM Control Mapping

| Dimension | Parameter | Candidate Values / Flags | Effect on RDNA2/3/4 `.hsaco` |
| --- | --- | --- | --- |
| **KIR Tile** | `(BM, BN, BK, NBUF, split_k, rast_m)` | Enumerated via `planner.enumerateDenseGemmCandidates` / `planner.solveSchedule` (`tools/kir/planner.zig`) | Controls LDS footprint, `tile_ai`, L2/L3 working set, and bank-conflict-free swizzle (`SWZ`) |
| **LLVM Unroll** | `unroll_threshold` | `-mllvm -unroll-threshold={150,300,600}` (and `#pragma unroll` variants) | Trades I-cache footprint and VGPR live ranges vs loop branch overhead in `kir_run_k_loop` |
| **LLVM Scheduler** | `sched_strategy` | `-mllvm -misched={default,ilp,converge}` / `-amdgpu-enable-post-misched={0,1}` + `sched_barrier` placement (`hix2_kir_mma.h:201`) | Controls `raw_buffer_load_b128` ↔ `v_dot2`/`v_wmma` overlap vs VGPR occupancy cliff (`vgpr_granule` 16 or 24) |
| **Occupancy Hint** | `waves_per_eu` | `__attribute__((amdgpu_waves_per_eu(min, max)))` / `__launch_bounds__(T, min_blocks)` | Directs LLVM register allocator (`SIFormMemoryClauses` / RA) to cap VGPRs at `max_vgprs_bound` |
| **Cache Streaming** | `SLC` (`use_slc`) | `AuxA`/`AuxB` non-temporal hints (`hix2_kir_gemm.h:23`, `hix2_common.h:153`) + `glc`/`slc`/`dlc` (`sc0`/`sc1`) | Bypasses L2/L3 Infinity Cache for cold decode weights (`weight_bytes > 0.75 * llc`, `arch_spec.zig:259-260`) |

### 3.2 Closed-Loop Search, Gating, and Locking Pipeline

1. **Stage A — Analytical Pruning:** `planner.solveSchedule` + `planner.paretoPrune` (via `kir pareto`) eliminates invalid LDS/VGPR configurations and strictly dominated `(BM, BN, BK, ...)` shapes before invoking `clang`.
2. **Stage B — Evolutionary / Multi-Armed Search over $\mathcal{S}_{\text{KIR}} \times \mathcal{S}_{\text{LLVM}}$:** On the top-$K$ analytical survivors, an offline evolutionary loop (mutating LLVM knobs + `AuxA`/`AuxB` SLC flags) compiles `.hsaco` candidates via `clang` → `llvm-mc` → `ld.lld`.
3. **Stage C — Dual Correctness + ISA Gate (Mandatory before Benchmarking):**
   - **Tier 1 Verifier (`kir verify-isa`):** Rejects any LLVM scheduling transformation (e.g., aggressive `post-misched` hoisting a `ds_read` above `s_barrier` or sinking `s_waitcnt_vscnt`) that violates happens-before invariants.
   - **ISA & Occupancy-Delta Gate (`kir check-isa --max-occupancy-delta 0`):** Rejects VGPR/SGPR spills (`spill=0v/0s`, `scratch=0B`), forbidden instructions (`DEFAULT_FORBID_INSNS`), and occupancy-cliff regressions (`kd_vgprs` crossing 16/24-VGPR granules).
4. **Stage D — Silicon Microbench & Pareto Lock-In:** Survivors are benchmarked on isolated silicon (recording median/min/p95 $\mu$s, HBM/L3 % peak BW, TFLOPS, hwmon `power1_{average,input}`, and FP64 numerical parity `rel_l2_err <= 1e-2`).
5. **Stage E — Static Artifact Emission (CompileIQ "Booster Pack" Equivalent):**
   - **Build-time lock:** Winning `(TileProblem, LLVM knob profile)` pairs are emitted into `tools/kir/emit.zig` / `build.zig` compilation flags and precompiled into numbered `.hsaco` variants (`MAX_CANDIDATES = 8` per `(OpKind, MBucket)` in `src/gpu/live_autotune.zig:10`).
   - **Runtime selection:** `src/gpu/live_autotune.zig::LiveAutotuner` selects among these **pre-verified, pre-compiled** `.hsaco` variants using live KFD SKU identity (`SkuKey`: `arch_id`, `cu_count`, `l2_kb`, `l3_kb`, `power_cap_w`):
     - `AutotuneMode.off` (default): `O(1)` analytical lookup via `analyticalDefaultCandidate`, zero disk I/O, zero allocations, zero runtime overhead.
     - `AutotuneMode.calibrate` / `.bandit`: Opt-in SKU calibration or UCB1 bandit selection (`convergence_window=12`, thermal shift reopening via `reopenOnThermalShift`) cached per-SKU in `tune_<arch>_cu<N>_l2<K>_l3<K>_p<W>.json`.

---

## 4. Tier 3: Optional Offline Lean 4 Formal Proof Backend

Tier 3 targets **protocol-level concurrency and arithmetic-index bugs** that static single-kernel CFG checking (Tier 1) cannot prove—specifically cross-workgroup, cross-GPU, and multi-stage double-buffering invariants.

### 4.1 Minimal Wave32 Operational Semantics in Lean 4

Following `facebookresearch/lean_kernel_verify`, compile `.hsaco` disassembly (or a structured MIR/KIR dump) into a small Lean 4 AST (`WaveInst`: `VMemLoad`, `VMemStore`, `DsRead`, `DsWrite`, `DsBpermute`, `WaitCnt`, `CacheInv`, `Barrier`, `Branch`, `ExecOp`) with:
- **Wave32 state:** `(pc, exec : BitVec 32, vgpr, sgpr, lds, globalMem, l0Cache, l1Cache, inFlightVM, inFlightVS, inFlightLGKM)`.
- **Weak-memory happens-before relation:** Formalize $\xrightarrow{\text{po}}$ (per-wave program order), $\xrightarrow{\text{wait}}$ (wait-counter drainage of outstanding queues), $\xrightarrow{\text{coh}}$ (per-cache-line coherence), and $\xrightarrow{\text{sw}}$ (barrier / release-acquire with explicit `glc`/`dlc`/`slc` + `buffer_gl*_inv`), requiring acyclicity and data-race freedom across all interleavings of CTAs/GPUs.
- **Proof automation:** Use Lean 4 `native_decide` to exhaustively evaluate decidable invariants over finite bounded state spaces (e.g., `world` $\in \{2, 4, 8\}$, `slot` $\in \{0, 1\}$, `NBUF=2`, `kt` $\in \{0, 1, 2, 3\}$) and SMT (`lean-smt` / Z3) for symbolic index disjointness (e.g., XOR swizzle injectivity in `KirTileSchedule::store_off`).

### 4.2 High-ROI Proof Targets in `hix2`

| Priority | Target Files & Symbols | Formal Properties to Prove | Why Tier 1 Alone Is Insufficient |
| --- | --- | --- | --- |
| **P0** | `kernels/hip/common/hix2_p2p_common.h` (`hix2_p2p_announce`, `hix2_p2p_wait_peers`, `hix2_p2p_argmax_m_cta0`) + `p2p_allreduce.hip` (`p2p_exchange_barrier`) | 1. **Push-only ring slot safety:** Alternating parity `slot = seq & 1u` never overwrites an unread slot across `world` $\in \{2,4,8\}$.<br>2. **Announcement ordering:** Writing peer flags first and own slot last guarantees `hix2_p2p_peer_announced` implies prior payload stores (`s_waitcnt_vscnt null, 0`) are globally visible.<br>3. **Timeout/abort consistency:** `s_abort` propagates cleanly without half-reduced stale reads. | Requires multi-GPU / multi-CTA interleaving over `seq` wraparound (`hix2_p2p_before`) and `peer_stage_va[j]` alias separation. |
| **P1** | `kernels/hip/common/hix2_mega_sync.h` (`hix2_mega_barrier_sync`, `hix2_mega_barrier_sync_striped_slow`, `hix2_mega_grid_sync_striped`) | 1. **Generation & wraparound safety:** `kHix2MegaGenMask` (`0x7FFFFFFF`) + `next_gen * n_ctas` ticket protocol preserves mutual exclusion across phases.<br>2. **Striped 8-group tree barrier:** No lost wakeup between `g_ctr` (`g = cta & 7u`) and master `m_ctr`.<br>3. **Abort bit & cache invalidation:** `kHix2MegaAbortBit` (`0x80000000`) + `buffer_gl1_inv` + `buffer_gl0_inv` + `s_dcache_inv` prevents stale reads across persistent phases. | Cross-CTA global atomic state machine + 2-level striped reduction tree cannot be proven within single-kernel CFG analysis. |
| **P2** | `kernels/hip/common/hix2_kir_gemm.h` (`kir_dense_gemm_run`) + `hix2_kir_sched.h` (`kir_run_k_loop`, `store_off`, `frag_off`) | 1. **Swizzle bijection:** `store_off` XOR mapping is injective and bank-conflict-free for all `SWZ=true` schedules (`CPR` $\in \{2,4,8\}$, `TX%8==0`, `TY%8==0`).<br>2. **Double-buffer race freedom:** For `NBUF=2` (`BM >= 128` and `BM < 128` branches) across all `kt1 - kt0 >= 0`, `lstore(buf)` never races with active `compute(buf)`. | `native_decide` can exhaustively verify `store_off` bijectivity and `kir_run_k_loop` schedules for bounded $K$-tile counts, whereas Tier 1 relies on unrolling heuristics. |

### 4.3 Maintenance, CI Cost Trade-Offs, and Go / No-Go Criteria

- **Toolchain & maintenance cost:** Adding Lean 4 + Lake + SMT solvers introduces ~1–2 GB of CI toolchain cache, a non-trivial translation layer from LLVM AMDGCN assembly (which shifts across ROCm 7.2, ROCm 7.14, and RDNA4 `gfx12xx` mnemonics), and dedicated proof-engineering effort whenever `hix2_p2p_common.h` or `hix2_mega_sync.h` changes.
- **Zero-runtime guarantee:** Because Lean 4 runs strictly in an isolated CI job (`verify-lean` / manual PR gate on sync-header diffs), **`hix2` ships 0 extra bytes in `.hsaco` or Zig binaries and incurs 0 ns runtime overhead**.

#### Concrete Go / No-Go Criteria (Tier 3 vs Tier 1 + Tier 2)

| Decision Gate | **GO for Tier 3 (Adopt Lean 4 Backend)** | **NO-GO (Stay on Tier 1 + Tier 2)** |
| --- | --- | --- |
| **Sync protocol churn** | Frequent edits to cross-GPU P2P (`hix2_p2p_common.h`), striped grid barriers (`hix2_mega_sync.h`), or new RDNA4 split-barrier/async primitives | Sync headers are stable and bugs caught in practice are local LDS/EXEC/waitcnt regressions |
| **Tier 1 + Tier 2 gap** | Post-Tier-1 bugs escape into silicon tests (e.g., cross-CTA race, subtle `seq` wraparound, swizzle bank overlap) | Tier 1 (`kir verify-isa`) + Tier 2 (`kir pareto`) catch 100% of observed kernel regressions |
| **CI latency budget** | `native_decide` proofs for the 3 P0–P2 targets complete in **< 3 min** on CPU CI and trigger **only** on diffs to `kernels/hip/common/hix2_{p2p_common,mega_sync,kir_sched,kir_gemm}.h` or `tools/kir/` | Proof maintenance blocks PR velocity or breaks on every ROCm LLVM minor bump |

### 4.4 Recommended Adoption Sequence for `hix2`

1. **Immediate (High ROI, Zero New Deps):** Use **Tier 1** via `kir verify-isa` (complementing `kernels/check_isa.py`), enforcing divergent `EXEC`-barrier safety, LDS barrier pairing (excluding `ds_bpermute`/`ds_swizzle`), and P2P/megakernel `vscnt`/cache-invalidation edges across all `.hsaco` targets (`gfx1030`, `gfx1100`, `gfx1200+`).
2. **Near-Term:** Upgrade `tools/kir/` search (`kir pareto`) to **Tier 2** by adding LLVM knob dimensions (`unroll_threshold`, `sched_strategy`, `waves_per_eu`, `use_slc`), gating every compiled variant with Tier 1 + `--max-occupancy-delta 0`, and publishing top Pareto `.hsaco` winners to `src/gpu/live_autotune.zig` (keeping `.off` as the zero-overhead default).
3. **Selective / Triggered:** Stand up **Tier 3** (Lean 4 `native_decide`) strictly as an isolated offline proof harness for **P0 (`hix2_p2p_common.h`) and P1 (`hix2_mega_sync.h`)** once Tier 1+2 are green, expanding to `hix2_kir_sched.h` swizzle/double-buffer proofs only if the Go criteria above are met.
