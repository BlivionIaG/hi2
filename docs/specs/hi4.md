# HI4 — Canonical Specification (W4A4 INT4 for RDNA2 & RDNA3)

Status: **canonical draft**, 2026-12-27. Consolidates `hi4-v0`, `hi4-v1` (Full
KFC port from frozen [`HI2 v7.0`](./hi2-v7.md), `BlivionIaG/hi2 v0.7.0`, `#167`,
`79e5edd`), and the 2024–2026 W4A4 quality + speed frontier blueprint (all 12
Tier-A + 6 Tier-B items) into one unified specification.

Companion to the sub-4-bit trellis line ([`hi2-v7.md`](./hi2-v7.md),
[`v62-vs-hi4.md`](./v62-vs-hi4.md)). HI4 targets **compute-bound prefill** on
AMD RDNA2 (`gfx1030`, `v_dot8_i32_i4`) and RDNA3 (`gfx1100`,
`v_wmma_i32_16x16x16_iu4`).

> **Scope & Compatibility:** Legacy `hi4-v0` checkpoints (post-FWHT `esc_cols`,
> `twos16 [-8, 7]` weights, `asym16` activations) remain readable via
> `loadDequantizedHi4` when `quantization_config.version` is omitted or
> `"hi4-v0"`. New checkpoints use `"hi4-v1"` (implemented in `hi2#172`) or
> `"hi4-v2"` (normative Phase-2 wire semantics below).

---

## 1. Non-Goals & Why Runtime Trellis / FP4 Stay Out

- **No Viterbi / TCQ / Lattice VQ inside native HI4:** RDNA2 `v_dot8_i32_i4`
  and RDNA3 `v_wmma_i32_16x16x16_iu4` require uniform linear signed
  two's-complement `int4` (`[-8, 7]`) codes. Viterbi trellis (`QTIP`,
  `HI2 v7`), lattice VQ (`QuIP#`, `NestQuant`), and clustered LUTs (`HIGGS`,
  `VPTQ`, `LO-BCQ`) require decoding a shift-register state or non-uniform
  codebook/LUT before multiplying — breaking the native `int4 × int4` dot
  instruction and stealing VALU issue slots during compute-bound prefill.
  - **Complementary bridge:** Deployments that want trellis storage alongside
    W4A4 prefill speed use the opt-in two-pass **`HI2 v7 → decode_to_i4 →
    w4a4_prefill`** path (`hix2#393`, `feat/hi2v7-optin-w4a4-prefill`).
- **No FP4 / `MXFP4` / `NVFP4` (`Quartet`, `Quartet II`):** No native FP4
  tensor hardware exists on RDNA2/RDNA3; `E2M1` requires LUT unpacking and was
  measured `0.9 dB` worse than uniform INT4 at equal grouping. Independently
  confirmed by **`INT v.s. FP`** (ICML 2026, `arXiv:2510.25602`): once Hadamard-
  rotated at `g = 32`, `NVINT4` matches/beats `NVFP4`.
- **No packed `u4` `blk_k` power-of-2 micro-exponents:** HI4 already stores
  per-group `E4M3` stage-2 scales (`s2`, 4-bit exponent + 3-bit mantissa,
  `0.250 bpw` at `g = 32`), strictly superseding `u4` power-of-2 exponents
  (`0.125 bpw`, 0-bit mantissa).
- **No mixed `i4 × i8` dot instructions (`QServe` W4A8KV4):** RDNA2 lacks
  `i4 × i8` dot hardware (borrow only `QServe`'s `i32` partial-sum shift idea).
- **No blind `auto_smooth` (`alpha = 0.25`):** Regressed `-2.20 dB` on real
  FWHT-rotated layers once Tier-1 outlier stripping handles extreme spikes.
  `hi4-v1` defaults `auto_smooth = false` and fails closed on `true`.
- **No dense `128×128` FP16 `hi4_rot` or full `PV-Tuning`:** Superseded by
  Kronecker `FlatQuant` (`16×16 ⊗ 8×8`) / `ParoQuant` and `Qronos`/`GPTAQ`/
  `QuEST` QAD respectively.

---

## 2. Wire Format & Bit Layout (`4.271 bpw` base / `4.084 bpw` mixed `g=128`)

For weight matrix `W` of shape `[R, K]` (`K` multiple of `128` and `g`,
`g = 32` default, optional `g = 128` on insensitive layers via `APEX4`):

| Tensor | Shape | Dtype | bpw (`R=K=4096, K_out=8`) | Notes |
| --- | --- | --- | ---: | --- |
| `hi4_weight` | `[R, K/8]` | `i32` | `4.000` | 8 LE nibbles/word (`twos16` in v0/v1; **`midrise16` `q+0.5`** in v2, `+0.000 bpw`) |
| `hi4_row_scale` | `[R]` | `f16` | `0.004` | Stage-1 per-row scale `s1[r]` (`sample std`, clamped `>= 1e-6`) |
| `hi4_group_scale` | `[R, K/g]` | `f8_e4m3fn` | `0.250` (`0.063` at `g=128`) | Stage-2 per-group scale `s2[r, g]` |
| `hi4_rot_signs` | `[K/G_rot, G_rot]` | `i8` (±1) | `0.001` (1 bit/col packed) | Block FWHT signs (`G_rot ∈ {32, 64, 128}`) + `SignRot` row flips |
| `hi4_esc_cols` | `[K_out]` | `i32` | — | Tier-1 **pre-FWHT** outlier col indices, strictly ascending (`K_out ∈ {0, 4, 8, 16}`, default `8`) |
| `hi4_esc_col_weight8` | `[R, K_out]` | `i8` | `0.016` (`0.031` at `K_out=16`) | Symmetric `[-127, 127]` stripped column weights |
| `hi4_esc_col_scale` | `[K_out]` | `f16` | — | Per-column scale `amax(|W[:, c]|) / 127.0` |
| `hi4_esc_rows` / `hi4_esc_weight8` | `[E_r]` / `[E_r, K]` | `i32` / `i8` | optional | Optional A8 escaped rows (legacy/fallback) |
| `hi4_rot` *(Tier B opt.)* | `[K/128, 320]` | `f16` | `0.010` (vs `0.063` dense) | Kronecker `A(16×16) ⊗ B(8×8)` (`FlatQuant`) or pairwise Givens (`ParoQuant`) |
| **Total (Tier A)** | — | — | **`4.271`** (`4.084` w/ `g=128`) | `~0.53 GB` per 1B weights |

**Nibble packing:** Little-endian 4-bit lanes per `u32` word; lane `j ∈ 0..7` is
`q = (word >> (4*j)) & 0xF`, sign-extended to `[-8, 7]`.

**Tile order (`input_major`, 16 B aligned):** For `n_rt = R / 16`,
`n_kt = K / 16`, `16 × 16` tiles (`2` `u32` words/row), AoS tile index is
`tid = kt * n_rt + rt`. With `align_16b = true`, each tile row pads from `2` to
`4` `u32` words (`16 B`) for coalesced `uint4` loads (`WPAD = 20` supported for
fused 16×128 tile strips, matching `hix2#388`).

### 2.1 `W4(midrise16) × A4(sym15)` Zero-Extra-Bit Identity (`+0.704 dB`, `+0.000 bpw`)

In `hi4-v2` wire semantics, stored weight nibbles `q ∈ [-8, 7]` represent
`q + 0.5 ∈ {-7.5, -6.5, ..., +7.5}` while activations use symmetric
`q_a ∈ [-7, 7]` (`sym15`):

$$\sum_{k=0}^{G-1} (q_{w,k} + 0.5)\, q_{a,k} = \underbrace{\sum_{k=0}^{G-1} q_{w,k}\, q_{a,k}}_{\text{native } \texttt{v\_dot8 / wmma\_iu4}} + 0.5\,\underbrace{\sum_{k=0}^{G-1} q_{a,k}}_{\texttt{sum\_a[m,g]}\text{ (free)}}$$

Verified on `128,000` Gaussian `N(0, 1)` samples (`g = 32`, `clip = 0.96·amax`):
- `twos16 × twos16` (`hi4-v0/v1`): `16.975 dB` dot SQNR (`0.000` extra bpw)
- `sym15 × sym15`: `17.374 dB` (`+0.399 dB`)
- **`W4(midrise16) × A4(sym15)`**: **`17.679 dB` (`+0.704 dB`, `+0.000` weight bpw!)**
- `W4(midrise16) × A4(midrise16)`: `17.764 dB` (`+0.789 dB`, requires `+0.25–0.50 bpw` `sum_w`)

`half2(sa, sa_sum)` stores `sa_sum = 0.5 * sum_a * sa` alongside `sa` per
activation group (`4 B/group`, zero weight bytes). Omitting `0.5·sum_a` drops dot
SQNR to `10.774 dB`.

### 2.2 Activation Zero-Point (`zp`) Epilogue Contract

Fixes the `hi4-v0` §5 vs §7 omission:
- **Default (`zp = 0` symmetric post-FWHT):** Used on all non-`down_proj`
  layers. Post-FWHT activations are zero-centered (`SAW-INT4`,
  `arXiv:2604.19157`), saving epilogue VALU and removing `zp` storage.
- **Asymmetric `zp` opt-in (`FC2` / `down_proj` only):** When asymmetric `zp`
  is enabled for skewed post-SiLU/GELU activations, the exact epilogue **must**
  include the `zp · Σw` correction:
  `y += s1[r] * s2[r, g] * (sa[m, g] * acc + zp[m, g] * sum_k(q[r, k]))`.

### 2.3 Tier-1 Pre-FWHT Outlier-Channel Strip (`K_out ∈ {0, 4, 8, 16}`)

- Selected **pre-FWHT** via `hi2_v7.selectOutlierChannels` (column L2 energy,
  optionally weighted by `diag(H)`), sorted strictly ascending.
- Zeroed in the main weight buffer before `s1` normalization and FWHT.
- In `hi4_act_qad.quantizeActivationsHi4V1Split`, the same `K_out` raw input
  columns are extracted to the A8/FP16 residual stream and **zeroed** before
  FWHT + int4 quantization so massive spikes never blow out runtime `sa[m, g]`.
- Exact reconstruction identity (unquantized):
  `(x_main R)(W_main R)^T + x_out W_out^T == x W^T`.
- Dequantization (`dequantizeHi4V1` and version-aware `loadDequantizedHi4` with
  `version == "hi4-v1"`) unrotates the main int4 matrix first, then
  **overwrites** (`=`, not `+=`) column `esc_cols[e]` with
  `esc_col_weight8[r, e] * f16(esc_col_scale[e])` so FWHT quantization leakage
  never multiplies onto massive activation spikes.

### 2.4 Block-Aligned FWHT (`H_32` / `H_64` / `H_128`) & `SignRot`

- `had_block ∈ {32, 64, 128}` (`H_128` implemented today; `H_32` / `H_64` align
  rotation width with `g = 32` scaling per ICML 2026 `arXiv:2511.04214`).
- `H_32` executes in 5 `ds_bpermute` / `__shfl_xor` Wave32 stages with **zero
  LDS and zero barriers**; `H_128` also fits in-wave at 4 elems/lane.
- `SignRot` (`arXiv:2611.16502`) stores outlier-aware sign flips inside the
  existing `hi4_rot_signs` vector to collapse bimodal post-RHT activations.

---

## 3. Offline Encoder Stack (All 12 Tier-A Items, 0% Runtime Cost)

1. **`MagR` $\ell_\infty$ weight pre-shrink** (`NeurIPS 2024`, `arXiv:2406.00800`):
   lowers peak weight magnitude inside `g = 32` groups before `s2` clipping
   while preserving `X W^T`.
2. **Offline-fused `R_1` / `R_2` rotations (`DartQuant` / `OSTQuant` /
   `SingleQuant`)** (`NeurIPS 2025`, `arXiv:2511.04063`; `ICLR 2025`,
   `arXiv:2501.13987`; `arXiv:2511.22316`): eliminates random-Hadamard lottery
   (`DartQuant`: 47× faster / 10× less RAM than `SpinQuant`; `OSTQuant`: -32%
   W4A4KV4 gap via `KL-Top`).
3. **`SignRot` + `H_32`/`H_64`/`H_128` (+ `ConvRot` regular Hadamard)**
   (`arXiv:2611.16502`, `arXiv:2511.04214`, `arXiv:2512.03673`).
4. **Kurtosis-gated Hessian LDLQ (`x_max_kurt < 100.0` vs `>= 100.0`)**
   *(implemented in `hi2#172`)*:
   - **`x_max_kurt < 100.0`** (well-conditioned attention/linear layers, measured
     strictly on the calibration train split): reuses shared dense rotated
     `H_rot` LDLQ (`prepareHessianInvV6`, **`damp = 0.01`**) to preserve
     cross-block correlations (`+1.3..+1.7 dB` vs block-`128` `damp = 1.00`).
   - **`x_max_kurt >= 100.0`** (heavy-tailed MLP `w2` layers): reuses
     `hi2_v7.factorInBlocksWithDeadCols` + `hi2_hessian.blockLdlFactorPsd` +
     `detectDeadNeurons` + `harvestDeadNeuronNullspace` (**`damp = 1.00`**,
     `dead_neuron_rms_thresh = 1e-4`), with stripped `K_out` columns zeroed in
     input Hessian blocks and marked dead prior to factorization.
5. **`Qronos` / `GPTAQ` asymmetric + A4-error-aware Cholesky LDLQ**
   (`ICLR 2026`, `arXiv:2505.11695`; `ICML 2025`, `arXiv:2504.02692`): cancels
   upstream layer drift and A4 activation error inside the Cholesky update
   (Llama-3-70B W4A4+QuaRot WT2 `9.44 → 6.93`; 405B `5.82 → 3.48`).
6. **Closed-form Hessian-optimal `E4M3` `s2` refinement**
   *(implemented in `hi2#172`)*: initializes via grid/LWC search, then runs
   `scale_iters` (default `1`) updates `s* = Σ D_j w_j q_j / Σ D_j q_j^2`,
   rounded to `E4M3`, accepted strictly when weighted SSE improves.
7. **`CDQuant` multi-pass greedy coordinate descent polish** (`NeurIPS 2024 WS`,
   `arXiv:2406.17542`): polishes `q` over already-factored `128×128` Hessian
   blocks (`5–10%` PPL cut at low bits).
8. **`AutoRound` / `SignRoundV2` / `TesseraQ` / `CBQ` / `OmniQuant` (LWC)**
   (`arXiv:2309.05516`, `arXiv:2512.04746`, `arXiv:2410.19103`,
   `arXiv:2312.07950`, `arXiv:2308.13137`): rounding-offset + scale tuning
   inside the QAD budget (loss filtering, cross-block reconstruction).
9. **`QuEST` MSE-optimal fitting + Trust Gradient Estimator** (`ICML 2025`,
   `arXiv:2502.05003`; `ParetoQ`, `arXiv:2502.02631`): replaces noisy STE during
   QAD.
10. **MoE cold-expert & router preservation (`FEED`, `MoEQuant`, `VSRAQ`,
    `EAQuant`, `ExpertQuant`)** (`arXiv:2612.29854`, `arXiv:2505.03804`,
    `arXiv:2606.05688`, `arXiv:2506.13329`, OpenReview): router-diff calibration
    tokens for cold experts, EBSS balancing, Jaccard + Gap Hinge routing loss;
    router and `lm_head` stay BF16/FP16.
11. **`FC2` (`down_proj`) targeted protection & `MC-MoE` mixed precision**
    (`ICML 2026`, `arXiv:2505.14302`; `arXiv:2410.06270`): concentrates
    `K_out = 16`, `g = 32`, and optional `asym16` strictly on `down_proj` and
    hot MoE experts (`g = 128` allowed on insensitive layers per `APEX4`).
12. **Mandatory real-text joint `(s2, sa, zp)` QAD (no PTQ-only production):**
    Matches `HI2 v7.0` policy using `calib_manifest.zig`'s fail-closed
    provenance check (`real_text_only == true` and `synthetic_tokens == 0`).
    Single-matrix `quantizeMatrixHi4V1` performs weight-side `s2` neighbor
    search only and flags `requires_joint_qad = true`.

---

## 4. Tier-B Conditional Escalations (`< 3%` Prefill Overhead)

Enable only when Tier-A fails target QA / `64K–262K+` needle benchmarks:

| ID | Method | Venue / Citation | Trigger & Notes |
| --- | --- | --- | --- |
| **B1** | **`FlatQuant`** Kronecker `16×16 ⊗ 8×8` | ICML 2025, `arXiv:2410.09426` | Replaces dense `128×128` `hi4_rot` (`~5×` smaller metadata, `0.26× → 0.07×` transform cost; Llama-3-70B W4A4 `<1%` drop) |
| **B2** | **`ParoQuant`** pairwise Givens | ICLR 2026, `arXiv:2511.10645` | Sparse alternative to B1 inside Kernel 1 (`<10%` decode overhead vs AWQ) |
| **B3** | **`IntactKV` + `PrefixQuant` + `MILLION`** | ACL 2024 / TPAMI / `arXiv:2403.01241`, `2410.05265`, `2504.03661` | Serving-layer KV sink pinning for `64K–262K+` long-context needle/RULER stability |
| **B4** | **`SVDQuant` / `ResQ` / `MiLo`** low-rank residual (`r = 16–32`) | ICLR 2025 / `arXiv:2411.05007`, `2412.14363`, `2504.02658` | Absorbs non-axis-aligned/diagonal kurtosis left by `K_out`; fused into Kernel 2 epilogue |
| **B5** | **`BitNet a4.8`** hybrid TopK / A8 fallback | `arXiv:2411.04965` | Last-resort A8 fallback on a handful of broken `down_proj` layers |
| **B6** | **`DuQuant`** zigzag perm | NeurIPS 2024 Oral, `arXiv:2406.01721` | Low priority (channel permute to balance outlier blocks; `ButterflyQuant` `arXiv:2509.09679` desk-rejected) |

---

## 5. Runtime 2-Kernel Fused RDNA2 / RDNA3 Pipeline

Diagnosis of `hix2#393` (`RX 7900 XTX`, `M=N=K=4096`): non-GEMM glue
(`apply_epilogue` `1.171 ms` + `strip_outliers` `0.589 ms` + `pack_act`
`0.392 ms` = `2.152 ms`) consumed **`55.4%`** of the `3.883 ms` W4A4 E2E time,
while `w4a4_gemm_64x128` (`1.731 ms`, `79.42 TOP/s`) sat at only `32.3%` of
`gfx1100`'s `246 TOPS` `iu4` WMMA peak due to `g=32` rescale flush every 2
WMMAs and VGPR pressure.

1. **Kernel 1 — `hi4_fused_act_prep`** (eliminates `strip_outliers`, `pack_act`,
   and standalone `RMSNorm`):
   - Single coalesced `uint4` read of `x[m, 0:K]` with optional fused `RMSNorm`
     gain-fold (`FuTransformer`, `arXiv:2610.23796`).
   - In-register `K_out` strip to tiny L2-resident `x_out[m, 0:K_out]` + zero
     in registers.
   - `SignRot` XOR + zero-LDS Wave32 FWHT (`H_32` 5-stage or `H_128` in-wave).
   - In-register `amax` + `sum_a` + `sym15` quant + `uint4` pack +
     `half2(sa, sa_sum)` store.
2. **Kernel 2 — `hi4_gemm_fused_epilogue`** (eliminates `apply_epilogue` and
   K-loop stall):
   - `QServe`-style `i32` partial-sum shift (`arXiv:2405.04532`) or `APEX4` mixed
     `g = 32` / `g = 128` (`arXiv:2606.08761`) to reduce rescale flushes.
   - `Marlin` / `BitBLAS` (`arXiv:2408.11743`, OSDI 2024) double-buffered
     `global_load_dwordx4` → swizzled/`WPAD=20` LDS → `ds_load_b128` into exact
     WMMA / `v_dot8` fragment order; RDNA3 `VOPD` dual-issue epilogue pairing.
   - Hoisted `s1[r]` multiply + fused `K_out` residual (and optional Tier-B
     low-rank residual) + single coalesced `uint4` store.

*(Target projection on `gfx1100`, unverified until silicon-benched:
`3.883 ms → ~0.85–1.20 ms` E2E, `130–185 TOP/s` WMMA, `~1.3–1.8×` vs tuned A8
`1.543 ms`. Note: `hix2#393`'s `decode_to_i4_g32` `0.280 ms` is amortized only
on the two-pass `HI2 v7` bridge; native `HI4` pays `0.000 ms`.)*

---

## 6. Implementation Status Matrix (Zero Overclaims)

| Item | Status | Location / Tracking |
| --- | --- | --- |
| `hi4-v0` golden encode/decode (`twos16`, `E4M3` `s2`, `had` `H_128`, `esc_rows`/`esc_cols`) | **Implemented** | `zig/src/quantizer/port/hi4.zig` (27/27 tests) |
| Tier-1 pre-FWHT `K_out ∈ {0, 4, 8, 16}` strip (default `8`) + split activation path | **Implemented in `hi2#172`** | `hi4.zig`, `hi4_act_qad.quantizeActivationsHi4V1Split` |
| Version-aware `loadDequantizedHi4` (`hi4-v1` pre-FWHT overwrite vs `hi4-v0` post-FWHT) | **Implemented in `hi2#172`** | `hi4.zig` (`applyPreFwhtEscColsBytes`) |
| Kurtosis-gated LDLQ (`x_max_kurt < 100`: dense `H_rot` `damp=0.01`; `>= 100`: `h_in_blocks` `blockLdlFactorPsd` `damp=1.00`) | **Implemented in `hi2#172`** | `hi4.zig` (reuses `hi2_hessian` + `hi2_v7_quant` + `prepareHessianInvV6`) |
| Dead-neuron nullspace harvesting (`1e-4`) + stripped-col Hessian zeroing | **Implemented in `hi2#172`** | `hi4.zig` via `hi2_v7.factorInBlocksWithDeadCols` |
| Grid/LWC init + 1-iter closed-form Hessian-weighted `E4M3` `s2` refinement | **Implemented in `hi2#172`** | `hi4.zig` (`refineGroupScaleHessianE4M3`) |
| Raw-basis two-sided Kronecker-Fisher distortion reporting | **Implemented in `hi2#172`** | `hi4.zig` via `hi2_hessian.twoSidedFisherDistortionBlocked` |
| `input_major` tile packing + optional 16 B alignment (`WPAD`) | **Implemented in `hi2#172`** | `hi4.zig` (`packInt4InputMajor` / `unpackInt4InputMajor`) |
| `auto_smooth = false` default (fail-closed on `true`) | **Implemented in `hi2#172`** | `hi4.zig` (`error.AutoSmoothUnsupported`) |
| Fail-closed `col_off`/`col_seed` check with `h_in_blocks` | **Implemented in `hi2#172`** | `hi4.zig` (`error.UnsupportedHi4RotationOffset`) |
| `eval-v7 --mode hi4` real-weights `LFM3-1.7B` ablation | **Implemented in `hi2#172`** | `zig/tools/quantizer/eval_v7.zig` |
| **A1** `W4(midrise16) × A4(sym15)` + `0.5·sum_a` epilogue | **Implemented in `hi2` Phase 2 (unit-tested; real-weights pending)** | `hi4.zig` (`dequantValueV2`, `groupOutV2`, `searchScaleRowMode`), `hi4_act_qad.zig` (`quantizeActivationSym15Group`, `dotMidrise16Sym15Group`), `hi4_dequant.zig` |
| **A2** `zp = 0` default + explicit `zp·Σw` on `down_proj` | **Implemented in `hi2` Phase 2 (unit-tested; real-weights pending)** | `hi4.zig` (`groupOutV2`), `hi4_act_qad.zig` (`dotGroupEpilogue`, `quantizeActivationsHi4V2Split`) |
| **A3** `Qronos` / `GPTAQ` asymmetric + A4-aware Cholesky LDLQ | **Implemented in `hi2` Phase 2 (unit-tested; real-weights pending)** | `hi4.zig` (`applyQronosAsymCompensationDense` / `Block`, `quantizeMatrixHi4V2`) |
| **A4** MoE cold-expert & router preservation (`FEED`/`MoEQuant`/`VSRAQ`/`EAQuant`/`ExpertQuant`) | **Partial — predicate & coverage guard in `hi2` Phase 2** (full EBSS/Jaccard loop pending) | `hi4.zig` (`shouldPreserveFpHi4V2`, `checkColdExpertCoverage`, `validateColdExpertCoverage`) |
| **A5** Offline `R_1`/`R_2` (`DartQuant`/`OSTQuant`/`SingleQuant`) | Normative Spec — Pending | §3.2 |
| **A6** `SignRot` + `H_32`/`H_64`/`H_128` block-aligned FWHT | **Implemented in `hi2` Phase 2 (unit-tested; kernel runtime pending)** | `hi4_act_qad.zig` (`fwhtBlockF64Inplace`, `computeSignRotSigns`), `hi4.zig`, `hi4_dequant.zig` |
| **A7–A8** `CDQuant` bounded Hessian coordinate descent + `E4M3` `s2` / rounding-offset polish | **Implemented in `hi2` Phase 2 (unit-tested; real-weights pending)** | `hi4.zig` (`cdRefineGroupHessianE4M3`, `refineGroupScaleHessianE4M3Mode`) |
| **A9–A10** `MagR` pre-shrink, full `AutoRound`/`SignRoundV2`/`TesseraQ`/`CBQ`/`OmniQuant` loop | Normative Spec — Pending | §3 |
| **A11** `FC2`/`down_proj` protection (`K_out=16`) & `APEX4` mixed `g ∈ {32, 128}` | **Implemented in `hi2` Phase 2 (unit-tested; real-weights pending)** | `hi4.zig` (`isDownProjHi4V2`, `recommendedKOutForLayer`, `HI4_V2_GROUPS`), `hi4_act_qad.zig` |
| **B1–B6** Tier-B conditional escalations (`FlatQuant`, `ParoQuant`, `IntactKV`/`PrefixQuant`/`MILLION`, `SVDQuant`/`ResQ`/`MiLo`, `BitNet a4.8`, `DuQuant`) | Normative Spec — Conditional Phase 2 | §4 |
| **S1–S4** 2-kernel fused RDNA2/RDNA3 pipeline (`hi4_fused_act_prep` + `hi4_gemm_fused_epilogue`) | Normative Spec — Kernel Phase 2 | §5 (`hix2`) |
| Mandatory real-text joint `(s2, sa, zp)` QAD gate (`QuEST` TGE + `calib_manifest.zig` + SHA-256 payload checks + token floor + `steps > 0`) | **Partial — optimizer & fail-closed checks in `hi2` Phase 2** (clearing `requires_joint_qad` awaits trusted exporter-side extraction from verified on-disk corpus) | `hi4_act_qad.zig` (`verifyJointQadManifest`, `verifyJointQadActivationBinding`, `activationScaleDeriv`, `trustGradientEstimate`, `runJointQadHi4V2` keeps `requires_joint_qad = true` on pre-extracted slices) |
| Two-pass `HI2 v7 → decode_to_i4 → w4a4_prefill` bridge | **Merged** (separate repo) | `hix2#393` (`feat/hi2v7-optin-w4a4-prefill`) |

---

## 7. Conformance Gates

1. `hi4-v0` golden pack/unpack, `E4M3` round-trip, and `loadDequantizedHi4`
   backward-compatibility unchanged.
2. `hi4-v1` pre-FWHT `esc_cols` round-trip matches `dequantizeHi4V1` bit-for-bit
   through `loadDequantizedHi4` when `version == "hi4-v1"`.
3. `hi4-v1` beats `hi4-v0` on heavy-tailed activation outlier fixtures in W4A4
   output SQNR, and `K_out` residual + main FWHT int4 sum matches exact dequant.
4. Real-weights M5U `LFM3-1.7B` ablation (`corpus-curated-real.txt` disjoint
   held-out split) verifying Option B kurtosis-gated LDLQ across 6 real layers.
5. Production checkpoint qualification follows `BENCHMARKING.md` (`64K` /
   `128K` / `200K` / `262K+` cold prefill + needle + `c=1`/`c=4` decode).

---

## 8. References & Attribution

All citations below are copied faithfully from our verified 2024–2026 literature
audits (`hi4_w4a4_literature_audit.local.md` and
`hi4_v2_frontier_research.local.md`). No author names, venues, or URLs are
synthesized.

| Short Name | Full Title | Venue / Year | Link |
| --- | --- | --- | --- |
| **Qronos** | Qronos: Correcting the Past by Shaping the Future... in PTQ | ICLR 2026 Poster | [arXiv:2505.11695](https://arxiv.org/abs/2505.11695) (companion: [arXiv:2508.04853](https://arxiv.org/abs/2508.04853)) |
| **GPTAQ** | GPTAQ: Efficient Finetuning-Free Quantization for Asymmetric Calibration | ICML 2025 | [arXiv:2504.02692](https://arxiv.org/abs/2504.02692) |
| **MagR** | MagR: Weight Magnitude Reduction for Enhancing PTQ | NeurIPS 2024 | [arXiv:2406.00800](https://arxiv.org/abs/2406.00800) |
| **CDQuant** | CDQuant: Greedy Coordinate Descent for Accurate LLM Quantization | NeurIPS 2024 WS | [arXiv:2406.17542](https://arxiv.org/abs/2406.17542) |
| **AutoRound / SignRound** | Optimize Weight Rounding via Signed Gradient Descent for LLMs | EMNLP 2024 Findings | [arXiv:2309.05516](https://arxiv.org/abs/2309.05516) |
| **SignRoundV2** | SignRoundV2: Toward Closing the Performance Gap in Extremely Low-Bit PTQ | arXiv Dec 2025 | [arXiv:2512.04746](https://arxiv.org/abs/2512.04746) |
| **TesseraQ** | TesseraQ: Ultra Low-Bit LLM PTQ with Block Reconstruction | arXiv Oct 2024 | [arXiv:2410.19103](https://arxiv.org/abs/2410.19103) |
| **CBQ** | CBQ: Cross-Block Quantization for Large Language Models | ICLR 2025 | [arXiv:2312.07950](https://arxiv.org/abs/2312.07950) |
| **OmniQuant** | OmniQuant: Omnidirectionally Calibrated Quantization for LLMs | ICLR 2024 | [arXiv:2308.13137](https://arxiv.org/abs/2308.13137) |
| **FlexRound** | FlexRound: Element-wise multiplicative rounding parameters | ICML 2023 | [arXiv:2306.00317](https://arxiv.org/abs/2306.00317) |
| **QuEST** | QuEST: Stable Training of LLMs with 1-Bit Weights and Activations | ICML 2025 | [arXiv:2502.05003](https://arxiv.org/abs/2502.05003) |
| **ParetoQ** | ParetoQ: Scaling Laws in Extremely Low-bit LLM Quantization | arXiv Feb 2025 | [arXiv:2502.02631](https://arxiv.org/abs/2502.02631) |
| **BitNet a4.8** | BitNet a4.8: 4-bit Activations for 1-bit LLMs | arXiv Nov 2024 | [arXiv:2411.04965](https://arxiv.org/abs/2411.04965) |
| **SHq** | SHq: Learnable Grids for LLM Weight Quantization | arXiv Nov 2026 | [arXiv:2611.02966](https://arxiv.org/abs/2611.02966) |
| **MoEQuant** | MoEQuant: Enhancing Quantization for MoE LLMs via EBSS & AGQ | ICML 2025 | [arXiv:2505.03804](https://arxiv.org/abs/2505.03804) |
| **EAQuant** | EAQuant: Enhancing PTQ for MoE Models via Expert-Aware Optimization | arXiv Jun 2025 | [arXiv:2506.13329](https://arxiv.org/abs/2506.13329) |
| **MC-MoE** | Mixture Compressor for Mixture-of-Experts LLMs Gains More | ICLR / IEEE TPAMI | [arXiv:2410.06270](https://arxiv.org/abs/2410.06270) |
| **MiLo** | MiLo: Efficient Quantized MoE Inference with Mixture of Low-Rank Compensators | arXiv Apr 2025 | [arXiv:2504.02658](https://arxiv.org/abs/2504.02658) |
| **VSRAQ** | Value-and-Structure Alignment for Routing-Consistent Quantization of MoE | ICML / arXiv Jun 2026 | [arXiv:2606.05688](https://arxiv.org/abs/2606.05688) |
| **FEED** | No Expert Left Behind: Calibrating MoE Quantization from the Router Itself | arXiv Dec 2026 | [arXiv:2612.29854](https://arxiv.org/abs/2612.29854) |
| **ExpertQuant** | Rank-Aware Jaccard + Gap Hinge loss (no arXiv ID) | OpenReview | OpenReview |
| **SpinQuant** | SpinQuant: LLM quantization with learned rotations (baseline for R₁/R₂ fusion) | ICLR 2025 | [arXiv:2405.16406](https://arxiv.org/abs/2405.16406) |
| **DartQuant** | DartQuant: Efficient Rotational Distribution Calibration for LLM Quantization | NeurIPS 2025 | [arXiv:2511.04063](https://arxiv.org/abs/2511.04063) |
| **OSTQuant** | OSTQuant: Refining LLM Quantization with Orthogonal & Scaling Transformations | ICLR 2025 | [arXiv:2501.13987](https://arxiv.org/abs/2501.13987) |
| **SingleQuant** | Outlier Smoothing with Closed-Form Rotations for W4A4 LLM Quantization | arXiv Nov 2025 | [arXiv:2511.22316](https://arxiv.org/abs/2511.22316) |
| **SignRot** | SignRot: LLM Quantization with Massive Outlier-Aware Sign-Adjusted Rotation | arXiv Nov 2026 | [arXiv:2611.16502](https://arxiv.org/abs/2611.16502) |
| **ConvRot** | ConvRot: Rotation-Based Plug-and-Play 4-bit Quantization for DiTs | arXiv Dec 2025 | [arXiv:2512.03673](https://arxiv.org/abs/2512.03673) |
| **Block Rotation** | Block Rotation is All You Need for MXFP4 Quantization | ICML 2026 | [arXiv:2511.04214](https://arxiv.org/abs/2511.04214) |
| **FlatQuant** | FlatQuant: Flatness Matters for LLM Quantization | ICML 2025 | [arXiv:2410.09426](https://arxiv.org/abs/2410.09426) |
| **ParoQuant** | ParoQuant: Pairwise Rotation Quantization for Efficient Reasoning LLM Inference | ICLR 2026 | [arXiv:2511.10645](https://arxiv.org/abs/2511.10645) |
| **DuQuant** | DuQuant: Distributing Outliers via Dual Transformation | NeurIPS 2024 Oral | [arXiv:2406.01721](https://arxiv.org/abs/2406.01721) |
| **ButterflyQuant** | ButterflyQuant: learned butterfly rotation *(ICLR 2026 desk-rejected)* | arXiv Sep 2025 | [arXiv:2509.09679](https://arxiv.org/abs/2509.09679) |
| **SVDQuant** | SVDQuant: Absorbing Outliers by Low-Rank Components for 4-Bit Diffusion | ICLR 2025 Spotlight | [arXiv:2411.05007](https://arxiv.org/abs/2411.05007) |
| **ResQ** | ResQ: Mixed-Precision Quantization of LLMs with Low-Rank Residuals | arXiv Dec 2024 | [arXiv:2412.14363](https://arxiv.org/abs/2412.14363) |
| **IntactKV** | IntactKV: Improving LLM Quantization by Keeping Pivot Tokens Intact | ACL 2024 Findings | [arXiv:2403.01241](https://arxiv.org/abs/2403.01241) |
| **PrefixQuant** | PrefixQuant: Static Quantization Beats Dynamic through Prefixed Outliers | IEEE TPAMI / arXiv | [arXiv:2410.05265](https://arxiv.org/abs/2410.05265) |
| **MILLION** | Mastering Long-Context LLM Inference via Outlier-Immunized KV PQ | arXiv Apr 2025 | [arXiv:2504.03661](https://arxiv.org/abs/2504.03661) |
| **SAW-INT4** | SAW-INT4: System-Aware 4-Bit KV-Cache Quantization | arXiv Apr 2026 | [arXiv:2604.19157](https://arxiv.org/abs/2604.19157) |
| **QServe / QoQ** | QServe: W4A8KV4 Quantization and System Co-design | MLSys 2025 | [arXiv:2405.04532](https://arxiv.org/abs/2405.04532) |
| **APEX4** | APEX4: Efficient Pure W4A4 LLM Inference via Intra-SM Compute Rebalancing | arXiv Jun 2026 | [arXiv:2606.08761](https://arxiv.org/abs/2606.08761) |
| **INT v.s. FP** | INT v.s. FP: A Comprehensive Study of Fine-Grained Low-bit Formats *(Chen et al.)* | ICML 2026 (PMLR 306:17447–17466) | [arXiv:2510.25602](https://arxiv.org/abs/2510.25602) |
| **QAT Scaling Law** | Scaling Law for Quantization-Aware Training | ICML 2026 | [arXiv:2505.14302](https://arxiv.org/abs/2505.14302) |
| **FuTransformer** | FuTransformer: FP8 Prefill and INT4 Decode for Llama-Style Inference | arXiv Oct 2026 | [arXiv:2610.23796](https://arxiv.org/abs/2610.23796) |
| **Marlin** | MARLIN: Mixed-Precision Auto-Regressive Parallel Inference | arXiv Aug 2024 | [arXiv:2408.11743](https://arxiv.org/abs/2408.11743) |
| **HadaCore** | HadaCore: Tensor Core Accelerated Hadamard Transform Kernel | arXiv Dec 2024 | [arXiv:2412.08832](https://arxiv.org/abs/2412.08832) |
| **Ladder / BitBLAS** | Ladder: Enabling Efficient Low-Precision DL via Tensor Transformation | USENIX OSDI 2024 | [USENIX](https://www.usenix.org/conference/osdi24/presentation/wang-lei) |
| **QTIP** | QTIP: Quantization with Trellises and Incoherence Processing *(non-transfer, HI2 lane)* | NeurIPS 2024 Spotlight | [arXiv:2406.11235](https://arxiv.org/abs/2406.11235) |
| **QuIP#** | QuIP#: Even Better LLM Quantization with Hadamard Incoherence and Lattice Codebooks *(non-transfer, HI2 lane)* | ICML 2024 | [arXiv:2402.04396](https://arxiv.org/abs/2402.04396) |
| **NestQuant** | NestQuant: Self-similar Gosset nested-lattice PTQ *(non-transfer)* | arXiv Feb 2025 | [arXiv:2502.09720](https://arxiv.org/abs/2502.09720) |
| **HIGGS** | HIGGS: Hadamard + grid/sphere quantization *(non-transfer)* | NAACL 2025 | [arXiv:2411.17525](https://arxiv.org/abs/2411.17525) |
| **VPTQ** | VPTQ: Second-order Vector / Residual VQ *(non-transfer)* | EMNLP 2024 | [arXiv:2409.17066](https://arxiv.org/abs/2409.17066) |
| **LO-BCQ** | LO-BCQ: Block-clustered optimal codebooks for W4A4 *(non-transfer)* | ICML 2026 | [arXiv:2502.05376](https://arxiv.org/abs/2502.05376) |
| **PV-Tuning** | PV-Tuning: Beyond-STE discrete+continuous fine-tuning *(non-transfer)* | NeurIPS 2024 | [arXiv:2405.14852](https://arxiv.org/abs/2405.14852) |
| **Quartet / II** | Native FP4 Training (`Quartet` & `Quartet II`) *(non-transfer)* | NeurIPS 2025 / ICML 2026 | [arXiv:2505.14669](https://arxiv.org/abs/2505.14669), [arXiv:2601.22813](https://arxiv.org/abs/2601.22813) |
