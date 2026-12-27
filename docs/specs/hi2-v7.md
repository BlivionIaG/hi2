# HI2 v7 (`hi2v7`) — Normative Specification

Status: **frozen (v7.0)** — released in `BlivionIaG/hi2 v0.7.0` (`#167`, `79e5edd`; implemented in `zig/src/loader/hi2_v7.zig` and `zig/src/quantizer/hi2_v7.zig`).
Live M5U Full KFC receipt (`Qwen4-35B-A3B`, `qwen4_350_kfc`): `3.3293` eff bpw (`3.2695` codec), `PPL=13.45` vs BF16 `12.91`, `Top5=98.34%`, `RouterTopK=90.61%`, `HMFlip=0.80%`, `HPFlip=0.11%`.
Format: **HI2 v7.0** (`format_version: "7.0"`, `HI2_V7_BLOB_MAGIC = "HI2BLOB7"`).
Predecessor: [HI2 v6.2](../rdna2-v62-production.md) (kept intact for existing checkpoints).

---

## 1. Objective & Design Rules

HI2 v7 keeps v6.2's strict **`<= 12 VALU/4w`** RDNA2 decode ceiling while adding
three-tier outlier protection, FITQ 2.0 `input_major` streaming tile order,
and three new codec families (4 codec IDs) while completely dropping `plain5`,
`plain6`, and `plain7`.

Normative invariants:

1. `format_version: "7.0"` and blob magic `"HI2BLOB7"` (8 bytes, 128-byte header).
2. **Strict decode ceiling:** every codec in `CODES_V7` has `valu_per_4w <= 12`.
   Any codec above `12 VALU/4w` is rejected.
3. **Slim uniform-codec-per-tensor layout:** exactly one codec ID per tensor
   (`uniform_cid`); intra-tensor CID mixing is forbidden. `hi2v7_tile_off` is
   absent.
4. **Removed plain codecs:** `plain5`, `plain6` (v6 cid `22`), and `plain7`
   (v6 cid `32`) are completely removed from `CODES_V7` and rejected by both
   ID and name. Only `plain8` (`8.00 bpw`, `0 VALU/4w`) remains among plain
   codecs.
5. **Mandatory real-text QAD:** production checkpoints still require layer-wise
   QAD over real tokenized text (`>= 524,288` MoE tokens / `>= 262,144` dense
   tokens). No PTQ-only production exception exists.

---

## 2. Tile Order: `input_major`

HI2 v7 adopts `tile_order: "input_major"` (from FITQ 2.0) for contiguous
K-streaming into `hix2-kir` `NON_TEMPORAL` (`buffer_load_dword ... slc`) loads.

For a matrix `[R, K]` partitioned into `n_rt = R / 16` output-row tiles and
`n_kt = K / 16` input-column (`K`) tiles (`16 x 16` tiles, `n_words` `u32`
words per tile):

- **AoS tile index:** `tid = kt * n_rt + rt` (`[n_kt, n_rt, n_words]`).
- **Uniform SoA word offset:** `off = (kt * n_words + w) * n_rt + rt`
  (`[n_kt, n_words, n_rt]`).

At every K-loop step `kt`, all output-row tiles `rt` sit contiguously in HBM
with zero stride jumps across `K` chunks. Legacy `row_major` (`rt * n_kt + kt`)
is not emitted by HI2 v7 writers.

---

## 3. Three-Tier Outlier Defense

### Tier 1 — Sparse Pre-FWHT Outlier-Channel Strip (`K_out in {0, 4, 8, 16}`)

Massive-activation spikes in a handful of input columns pollute an entire
FWHT block when rotated naively. HI2 v7 extracts the top `K_out` high-energy
input columns (ranked by column L2 energy, optionally weighted by diagonal
Hessian) **before** applying sign-flipped orthonormal `FWHT`
(`rot_in in {128, 256, 512}`, preserving Knuth Rademacher `SEED_COL = 0x12345678`
and `SEED_ROW_V6 = 0x9E3779B9`):

| Tensor | Shape | Dtype | Constraints |
| --- | --- | --- | --- |
| `hi2v7_out_idx` | `[K_out]` | `u16` | Strictly ascending, unique, all `< K` |
| `hi2v7_out_w` | `[R, K_out]` | `i8` | Symmetric signed `[-127, 127]` (`-128` forbidden) |
| `hi2v7_out_scale` | `[R]` | `f16` | Positive finite (`amax / 127.0`, or `1.0` if row strip is zero) |

Those `K_out` columns are zeroed in the main weight buffer prior to FWHT and
added back during dequantization / GEMM (`W[:, out_idx[j]] += out_w[:, j] * out_scale[:]`).
At `R = 4096, K = 4096, K_out = 8`, total overhead is
`(16 + 32768 + 8192) * 8 / (4096 * 4096) = 0.0195 bpw` (`< 0.02 bpw`).

### Tier 2 — Packed `u4` Relative Power-of-2 Micro-Exponents (`blk_k in {0, 32, 64}`)

Inspired by TrellisMX Mk2's `UE8M0` micro-block exponents, HI2 v7 stores flat
nibble-packed relative exponents in the post-FWHT domain:

| Tensor | Shape | Dtype | Overhead |
| --- | --- | --- | --- |
| `hi2v7_exp_u4` | `[R, (K / blk_k) / 2]` | `u8` | `0` bpw (`blk_k=0`), `0.0625` bpw (`blk_k=64`), `0.125` bpw (`blk_k=32`) |

- When `blk_k > 0`, `K % (2 * blk_k) == 0` and `rot_in % blk_k == 0`.
- Little-endian nibble packing: block `2*i` in low nibble `byte & 0x0F`, block
  `2*i + 1` in high nibble `(byte >> 4) & 0x0F`.
- Each nibble encodes `delta in 0..15` (90 dB dynamic range per row):
  `eff_scale[r, b] = row_scale[r] * 2^(-delta)`.
- Encoder chooses `row_scale[r]` from `max_b(block_rms[b]) / sigma_c` (or
  `max_b(block_amax[b]) / 127.0` for `plain8`) and
  `delta = clamp(floor(-log2(val[b] / max_b)), 0, 15)`.
- Decode requires a single exponent shift (`ldexp` / fp32 exponent subtract)
  with zero inner-loop entropy decoding.
- `v7_draft_u2` uses its own group-128 asymmetric `scale + zero_point` and
  requires `blk_k == 0`.

### Tier 3 — Act-Order Diagonal-Hessian Ranking & Per-Expert Uniform Promotion

- **Act-order column ranking** (`actOrderPermFromDiagHessian`, from IQR-V4
  `tcq_order=1`): ranks input columns by descending diagonal Hessian `diag_h[c]`
  (stable ascending tie-break) so high-sensitivity columns are prioritized
  during quantization and outlier selection.
- **Per-expert uniform codec promotion:** top 1–2% outlier MoE experts are
  promoted **uniformly** to `plain8` (`8.00 bpw`, `0 VALU/4w`). Every kernel
  stays 100% pure `sdot4` / `WMMA_i8` with zero `bf16` fallback kernels and
  zero intra-tensor CID mixing.

---

## 4. Normative Codec Table (`CODES_V7`)

`CODES_V7` contains **20 codecs**: the **16 proven v6.2 production codecs**
(keeping their original `code_id` values so `22` and `32` remain unambiguously
rejected) plus **4 new HI2 v7 codec IDs** (`40..43`).

| `code_id` | Name | bpw | `n_words` | `VALU/4w` | Origin / Family |
| ---: | --- | ---: | ---: | ---: | --- |
| 1 | `u24_tri_k2` | 2.00 | 16 | 7 | v6.2 `u24_tri` |
| 33 | `u24_tri_k2p25` | 2.25 | 18 | 7 | v6.2 `u24_tri` |
| 2 | `u24_tri_k2p5` | 2.50 | 20 | 7 | v6.2 `u24_tri` |
| 5 | `u24_tri_f1_k2p75_d4` | 2.75 | 22 | 10 | v6.2 `u24_tri` |
| 6 | `u24_tri_f1_k3_d3` | 3.00 | 24 | 10 | v6.2 `u24_tri` |
| 17 | `u24_p3sum_k3p25` | 3.25 | 26 | 12 | v6.2 `u24_p3sum` |
| 38 | `u24_p3sum_k3p5` | 3.50 | 28 | 10 | v6.2 `u24_p3sum` |
| 18 | `u24_p3sum_k3p75` | 3.75 | 30 | 10 | v6.2 `u24_p3sum` |
| 9 | `u24_tri_f2_k4_d2` | 4.00 | 32 | 10 | v6.2 `u24_tri` |
| 10 | `u24_tri_f2_k4p25_d2` | 4.25 | 34 | 10 | v6.2 `u24_tri` |
| 34 | `u24_tri_f2_k4p5_d2` | 4.50 | 36 | 10 | v6.2 `u24_tri` |
| 35 | `u24_tri_f2_k4p75_d2` | 4.75 | 38 | 10 | v6.2 `u24_tri` |
| 24 | `u24_p3sum_f3` | 5.00 | 40 | 12 | v6.2 `u24_p3sum` |
| 26 | `u24_p3sum_f3_k5p25` | 5.25 | 42 | 12 | v6.2 `u24_p3sum` |
| 28 | `u24_p3sum_f4` | 6.00 | 48 | 12 | v6.2 `u24_p3sum` |
| 23 | `plain8` | 8.00 | 64 | 0 | v6.2 `plain8` |
| **40** | **`v7_w4nl_perm`** | **4.00** | **32** | **6** | **v7 `w4nl_perm` (`FAM=8`)** |
| **41** | **`v7_mxfp_e2m1_k2`** | **2.00** | **16** | **9** | **v7 `mxfp_e2m1` (`FAM=9`)** |
| **42** | **`v7_mxfp_e2m1_k3`** | **3.00** | **24** | **9** | **v7 `mxfp_e2m1` (`FAM=9`)** |
| **43** | **`v7_draft_u2`** | **2.00** | **16** | **4** | **v7 `draft_u2` (`FAM=10`)** |

Explicitly rejected:

- `plain5`, `plain6` (v6 cid `22`), `plain7` (v6 cid `32`);
- any codec outside `CODES_V7` (including legacy 17-VALU `u24_p4sum` and
  `u24_ih4s` codecs);
- any codec with `valu_per_4w > 12`.

### 4.1 `v7_w4nl_perm` (`code_id = 40`, `4.00 bpw`, `6 VALU/4w`)

4-bit nonlinear Gaussian LUT (16 signed `int8` entries, inspired by IQR-V4
`w4nl64` + HI2 v5), decoded purely in-register via `v_perm_b32` (zero LDS/L1),
suited for ALU-bound `down_proj` prefill paired with `blk_k = 32/64`
micro-exponents.

- Default symmetric sign-magnitude magnitudes (16-level Lloyd-Max tuned on
  `786,432` real post-FWHT `LFM3-1.7B` weights from `corpus-curated-real.txt`;
  theoretical `N(0,1)*40` was `{5, 16, 26, 38, 50, 65, 83, 109}`):
  `pos = {5, 16, 26, 38, 51, 66, 85, 114}`:
  - `idx in 0..7` -> `+pos[idx]`
  - `idx in 8..15` -> `-pos[idx - 8]`
  When `w4nl_lut == null`, `quantizeMatrixV7` fits a per-tensor symmetric
  `[16]i8` LUT via exact Hessian-weighted 1D Lloyd-Max over a 256-bin
  half-integer magnitude histogram (stored in the existing `w4nl_lut_off`
  section, `0` extra bytes) across 3 alternating `(LDLQ + row_scale + LUT16)`
  passes. Because `v7_w4nl_perm` is a 1D scalar quantizer (~`20.17 dB` Gaussian
  ceiling), the **default 4.00 bpw body/expert codec is `u24_tri_f2_k4_d2`
  (`code_id = 9`)**, and `v7_w4nl_perm` (`code_id = 40`) is **opt-in** for
  ALU-bound fast prefill.
- Word packing: 8 little-endian 4-bit nibbles per `u32` (32 words per 16x16
  tile).
- Hardware-exact RDNA1/2/3 6-VALU/4w LUT16 `v_perm_b32` decode (matching
  `hix2#320`, `kernels/hip/quant/hi2_v7.hip:v7_lut16_decode4`). All selectors
  stay strictly in `0..7`, avoiding the AMD hardware trap where
  `v_perm_b32(src0, src1, sel)` returns `0xFF` (not `0x00`) for
  `sel in {13, 14, 15}` (and sign-fills bytes `8..11`, `0x00` for `sel == 12`):
  ```text
  // lut0=lut[0..4], lut1=lut[4..8], lut2=lut[8..12], lut3=lut[12..16]
  m_sel = idx4 & 0x07070707u;
  lo    = v_perm_b32(lut1, lut0, m_sel);
  hi    = v_perm_b32(lut3, lut2, m_sel);
  s_sel = ((idx4 >> 1) & 0x04040404u) | 0x03020100u;
  q     = v_perm_b32(hi, lo, s_sel);     // exact signed int8 in [-127,127], 6 VALU/4w
  ```
  *(With nibble unpacking/interleaving in `v7_decode_w4nl_8`, total is
  `7.5 VALU/4w`, still strictly `<= 12 VALU/4w`.)*

### 4.2 `v7_mxfp_e2m1_k2` & `v7_mxfp_e2m1_k3` (`41`, `42`, `2.00`/`3.00 bpw`, `<= 12 VALU/4w`)

TrellisMX-inspired cyclic ring-3 (`L = 24` circular MSB-first state window)
trellis decoded via one `__umul24` NPK MCG multiply (`U24_K0[t & 3]`) plus the
same hardware-exact 6-VALU/4w LUT16 `v_perm_b32` sequence (`m_sel = (a >> 4) & 0x07070707u`,
`s_sel = ((a >> 5) & 0x04040404u) | 0x03020100u`, `8 VALU/4w` total) strictly
onto **`2 x OCP E2M1`**:

```text
OCP_E2M1_X2_POS = {0, 1, 2, 3, 4, 6, 8, 12}
OCP_E2M1_X2_LUT = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12}
```

- `v7_mxfp_e2m1_k2`: `ks_c = 8`, `n_words = 16` (`2.00 bpw`).
- `v7_mxfp_e2m1_k3`: `ks_c = 12`, `n_words = 24` (`3.00 bpw`).
- Every decoded `i8` is guaranteed strictly in `{0, +/-1, +/-2, +/-3, +/-4, +/-6, +/-8, +/-12}`
  so a single checkpoint feeds **native FP4 on Apple Metal 4 NAX** and
  **full-speed `sdot4` on RDNA2**.

### 4.3 `v7_draft_u2` (`code_id = 43`, `2.00 bpw` codes + `0.25 bpw` g128 params, `<= 4 VALU/4w`)

Asymmetric 2-bit group-128 (`scale: f16`, `zp: f16`) codec **strictly for
MTP/DSpark draft `lm_head` and head tensors** (from `radiance#73`). **Do NOT
use `v7_draft_u2` on transformer body layers** (verified `PPL = 2879.07` vs
`15.43` BF16 on 52L `Muse-Glimmer-1.5-30B`); use `u24_tri_k2p25` (`code_id = 33`,
`2.25 bpw`) for `2.25 bpw` body weights.

- 16 little-endian 2-bit unsigned codes `q in {0, 1, 2, 3}` per `u32` (16 words
  per 16x16 tile).
- Dequantization: `w = zp + q * scale` per 128-column group.
- Requires `blk_k == 0`.

---

## 5. Binary Container Header (`Hi2V7BlobHeader`, 128 bytes)

| Field | Type | Notes |
| --- | --- | --- |
| `magic` | `[8]u8` | `"HI2BLOB7"` |
| `num_slices`, `r_slice`, `k_pad` | `u32` x 3 | Tensor shape (`r_slice % 16 == 0`, `k_pad % rot_in == 0`) |
| `uniform_cid` | `u8` | Single codec ID from `CODES_V7` (no mixing) |
| `tile_order` | `u8` | `0` = `input_major` (required) |
| `rot_in`, `rot_out` | `u16` x 2 | `rot_in in {128, 256, 512}`, `rot_out in {1, 128}` (`rot_out == 128` / `OUTER_SVH` requires `r_slice % 128 == 0` and `k_out == 0`) |
| `n_words` | `u32` | Words per 16x16 tile for `uniform_cid` |
| `k_out` | `u16` | Sparse outlier strip width (`{0, 4, 8, 16}`) |
| `blk_k` | `u32` | Micro-exponent block size (`{0, 32, 64}`) |
| `flags` | `u32` | `SOA`, `HAS_CB3`, `OUTER_SVH`, `HAS_MICRO_EXP_U4`, `HAS_OUTLIER_STRIP`, `HAS_W4NL_LUT` |
| `codes_off`, `row_scale_off`, `exp_u4_off`, `out_idx_off`, `out_w_off`, `out_scale_off`, `cb3_words_off`, `w4nl_lut_off` | `u64` x 8 | 64-byte aligned section offsets (`hi2v7_tile_off` absent) |
| `total_words` | `u64` | Total `u32` code words |
| `col_seed`, `row_seed` | `u32` x 2 | `SEED_COL`, `SEED_ROW_V6` |

---

## 6. TrellisMX Mk2 / QTIP Quantizer Stack (`zig/src/quantizer/hi2_v7.zig`)

Unlike HI2 v6.2's unweighted per-tile MSE Viterbi (`B = 128`, no cross-tile
feedback), HI2 v7 integrates the full Hessian-aware encoder stack (zero decode
overhead), with defaults empirically locked on M5 Ultra against real
`LFM3-1.7B` BF16 weights and real stratified disjoint splits of
`corpus-curated-real.txt` (`zig/tools/quantizer/eval_v7.zig`):

1. **Right-to-Left Block-LDLQ Error Feedback (`h_in_blocks` default, `DEFAULT_DAMP = 1.00`):**
   factors the rotated damped Hessian `H_d = L * diag(d) * L^T` (`L` lower
   unit-triangular, `hi2_hessian.zig`) per independent `rot_in x rot_in` FWHT
   block (`h_in_blocks`, matching dense block-diagonal `hessian` bit-for-bit
   with global diagonal damping and live-only nullspace preservation via
   `blockLdlFactorPsd`). Before encoding 16-column tile block `kt` (`n_kt - 1`
   down to `0`), adds `sum_{j >= (kt+1)*16} (W[:, j] - W_q[:, j]) * L[j, c]`
   using true quantization error `W - W_q` so
   `tr(E H_d E^T) = sum_c D[c] * (w_eff[c] - w_q[c])^2`. Real `LFM3-1.7B` `L0`
   ablations showed `damp = 0.05` overcompensated tail noise under heavy-tailed
   activations, while `damp = 1.00` improved held-out output SQNR by
   `+0.76..+4.14 dB` over `v6.2` while preserving `w_sqnr` (`~12.3 dB`).
   Parallelizes cleanly across independent 16-row strips (up to 32 threads) and
   batches `local_kt = (rot_in/16)-1 .. 0` into `8` Metal GPU dispatches
   (`KIR_WEIGHTED=1`, `BEAM=128`, `simd32`).
2. **Hessian-Diagonal-Weighted Viterbi (`DEFAULT_BEAM_WIDTH = 256`, up to `512`):**
   minimizes `sum_c D[c] * eff_scale[r, c]^2 * (q[r, c] - target[r, c])^2` with
   2-pass tail-biting closure across `u24_tri`, `u24_p3sum`, and
   `v7_mxfp_e2m1_k2`/`v7_mxfp_e2m1_k3`. `B = 256` captured the Pareto knee
   (`+0.06..+0.27 dB` over `128`, vs `~+0.02 dB` for `512` at ~2x cost);
   `B = 128` enables accelerated Metal batching on Apple Silicon.
3. **Alternating Closed-Form Hessian-Optimal Scale Refinement (`DEFAULT_SCALE_ITERS = 1`):**
   replaces static `rms / sigma_c` with `1` closed-form update
   `s* = (sum D[c] w_eff[c] q[c] m[c]) / (sum D[c] (q[c] m[c])^2)` and
   re-encoding (`scale_grid_init` via `scalarProxyQuant` is restricted to
   non-trellis codecs `plain8` and `v7_w4nl_perm`, because scalar rounding
   mis-scored rate-constrained trellis codebooks — e.g. `cid=38` biased to
   `1.30x` and `cid=33` regressed `-0.04..-0.27 dB` on real `LFM3-1.7B` `L0`).
4. **Activation-Outlier Smoothing (`computeSmoothScales`, `DEFAULT_SMOOTH_ALPHA = 0.0`, `auto_smooth = false`):**
   SmoothQuant/AWQ pre-scaling `s_act = amax_act^alpha / amax_w^(1 - alpha)`
   (foldable into preceding RMSNorm/LayerNorm and `W` with zero runtime cost).
   Disabled by default (including `eval_v7` `v7_auto_smooth = false`) after
   real `LFM3-1.7B` `L0` ablations showed `alpha = 0.25` inflated `row_scale`
   ~7x and regressed `L0.w2` held-out SQNR by `-2.20 dB` (below `v6.2`) and
   `L0.conv.out_proj` `w_sqnr` by `-1.80 dB`.
5. **Probe-Gated `u4` Micro-Exponents (`probeMicroExpGain`):** enables
   `blk_k = 64` (`+0.0625 bpw`) or `blk_k = 32` (`+0.125 bpw`) **only** when
   measured Hessian proxy-SQNR gain beats the trellis-state opportunity cost
   (`~5.4 dB / bpw`, i.e., `>= 0.3375 dB` for `blk_k = 64`, `>= 0.6750 dB` for
   `blk_k = 32` per `docs/research/v62-lowbit-2p35bpw-2026-12-13.md` §2/§2.75).
   Verified to keep `blk_k = 0` on every measured real `LFM3-1.7B` layer
   (`-0.01..+0.28 dB` at `blk_k = 64`).
6. **Lagrangian Marginal-Gain Knapsack Rate Allocator (`allocateRatesKnapsack`):**
   assigns per-expert uniform `CODES_V7` codecs by maximizing `-delta_E_H / delta_bits`
   subject to both mean bpw target and separate routing-weighted bpw cap, while
   promoting the top 1–2% outlier experts uniformly to `plain8` (rejecting
   infeasible promoted baselines with `error.MeanBpwBudgetExceeded` /
   `error.RoutingBpwBudgetExceeded`). Accepts two-sided Kronecker-Fisher
   distortion via `buildRatePointFromTwoSidedFisher`.

### 6.1 Unified Full-KFC Extensions (Zero `HI2BLOB7` Bytes Added)

All Full-KFC extensions below are part of unified **HI2 v7** (`format_version:
"7.0"`, `HI2BLOB7` 128-byte binary layout 100% unchanged, `0` extra bytes, zero
runtime overhead in `hix2`). Note `v7_draft_u2` (`code_id = 43`) is strictly
reserved for draft/`lm_head` tensors (not transformer body weights; use
`cid = 33` `u24_tri_k2p25` for `2.25 bpw` body weights):

1. **Two-Sided Kronecker-Fisher (`H_out ⊗ H_in`, `hi2_hessian.OutputFisher`, default ON):**
   accumulates 2-draw centered Rademacher Monte Carlo output Fisher curvature
   (`v_j = sqrt(p_j) z_j - p_j sum_k sqrt(p_k) z_k`, backpropagated through
   every transformer layer `L-1 -> 0`) alongside `h_in_blocks` (`X_b^T X_b`).
   `quantizeMatrixV7` supports `h_out_diag` row weighting and two-sided
   Block-LDLQ (`h_out_block`) with safe clamped `w^0.5` output pre-scaling,
   feeding exact `tr(H_out dW H_in dW^T)` distortion into
   `allocateRatesKnapsack`. Kept ON by default across all tiers after
   `Muse-Glimmer-1.5-30B` `cid=40` showed `v7_kfc_fish` beating `v7_base_ptq`
   (`PPL 15.45 vs 15.50`, `MeanKLD 0.03614 vs 0.03677`, `MedKLD 0.01941 vs 0.02003`,
   `PostKLD 0.03456 vs 0.03480`, `BF16m 57.8% vs 44.5%`) and `LFM3-1.7B`
   `cid=33` showed `-3.64 PPL` (`36.41 -> 32.77`, `MeanKLD 0.763 -> 0.678`).
   Default 4.00 bpw body/expert codec is `cid=9` (`u24_tri_f2_k4_d2`); `cid=40`
   (`v7_w4nl_perm` with weighted Lloyd-Max LUT16) is opt-in.
   Optional **asymmetric Block-LDLQ / GPTAQ** (`hessian_asym_g = G_st = X_s^T X_t`)
   applies `W_eff_asym = W @ G_st^T @ (H_ss + λI)^{-1}` prior to FWHT to cancel
   upstream quantization error at `0` extra bytes. Optional **`OUTER_SVH`**
   (`rot_out = 128`, strict `k_out == 0` guard) protects `out_proj` / `o_proj` /
   `down_proj` / `w2` rows at `0.000 bpw`.
   `qad_layerwise` adds opt-in `l2_reg` PTQ trust-region regularization (default
   recipe `1e-2`) and `eval_every` keep-best validation checkpointing (default
   recipe `25`) with byte-exact rollback when `best_val_mse >= base_val_mse`.
2. **Dead-Neuron Nullspace Harvesting (`dead_neuron_rms_thresh`):**
   detects dead input neurons (`act_rms < thresh`, e.g., `1e-4` targeting
   `relu^2` MoEs such as Mistral-5-Nano) via `detectDeadNeurons`, collapses their
   `H_in` rows/columns to exact zero nullspace (`harvestDeadNeuronNullspace`)
   before FWHT + Block-LDLQ, and zeros dead output rows' `row_scale[r] = 0.0`.
3. **Zero-Byte Scale + RMSNorm Logit-KL Calibration (`calibrateScalesAndNormsKlFrozen`):**
   keeps every packed trellis code word 100% bit-for-bit frozen (`0` bytes
   added) while optimizing only existing `row_scale`, preceding `RMSNorm`
   weights, and (when `mean_bpw < 2.0`) SmoothQuant `suh` via Adam against
   full-vocab teacher logits `KL(p_teacher || p_student)` with split
   `lr_dense` / `lr_moe`. `hi2v7_qad_delta.safetensors` remains optional.
4. **Sensitive Projection / MTP Protection (`classifyTensorSensitivity`):**
   protects `mtp_linear`, `fc_hidden`, `fc_embedding`, and `indexer` projections
   uniformly as `plain8` (100% pure `sdot4`/`WMMA_i8`, zero `bf16` fallback),
   while allowing MTP trunk layers (`mtp_layers.`, `mtp.layers.`, `mtp_trunk`)
   to target `v7_mxfp_e2m1_k2` (`code_id = 41`) for on-policy rollout
   distillation.

---

## 7. M5U Real-Model & Real-Corpus Validation Summary

All measurements used **real tokenized text** from
`<models>/dsv41-calib/corpus-curated-real.txt` (`67,171,655`
bytes, stratified disjoint train vs held-out splits; `manifest.json`) passed
through real `LFM3-1.7B` BF16 weights (`zero` synthetic data). Intact
`DeepSeek-V4.1-Flash-1214` `HI2-2.8-M5U-qad` shard 2 `plain8` tensors confirmed
low column kurtosis (`wo_b`: `max_col_kurt=5.45`, `top16=0.29%`;
`shared_experts.w2`: `4.68`, `1.61%`).

- **Real layer algorithm ladder (`128x2048`, exact matched bpw, `u24_tri`):**
  - `L12.o_proj`: `2.00` `10.58 -> 26.78 dB (+16.20)`, `2.25` `11.51 -> 28.31 (+16.79)`,
    `2.50` `12.10 -> 29.95 (+17.85)`, `2.75` `11.84 -> 31.37 (+19.53 dB)`.
  - `L12.w2`: `2.00` `10.86 -> 16.25 (+5.39)`, `2.25` `12.36 -> 17.91 (+5.55)`,
    `2.50` `13.80 -> 19.46 (+5.66)`, `2.75` `15.37 -> 20.97 (+5.60 dB)`.
  - `L22.w2` (`x_max_kurt=1440.55`): `2.00` `9.48 -> 15.19 (+5.71, damp=0.05)`,
    `2.25` `10.76 -> 16.22 (+5.46)`, `2.50` `12.44 -> 18.21 (+5.77, damp=0.05)`,
    `2.75` `13.99 -> 18.95 (+4.96 dB)`.
- **New v7 codecs on real layers:**
  - `v7_mxfp_e2m1_k2` (`2.00 bpw`, strict `2 x OCP E2M1`): `L22.o_proj` `23.96`
    vs `u24_tri_k2` `24.05 dB` (`-0.09 dB`); `L12.w2` `15.74` vs `16.16 dB`.
  - `v7_w4nl_perm` (`4.00 bpw`, `6 VALU/4w`, tuned real-data LUT):
    `L12.o_proj` `35.89 dB`, `L12.w2` `25.77 dB`, `L22.w2` `23.72 dB` (`+0.10`
    vs theoretical LUT).
  - `v7_draft_u2` on real `LFM3-1.7B` `lm_head` (`[128000, 2048]`, 64 held-out
    tokens): **`top1=62.50%`, `top5=95.31%`, `mean_kl=0.3255`**, `70.3 MiB` vs
    `500.0 MiB` BF16 (**`7.11x` smaller, `2.25 bpw`**).
- **Full 24-layer `LFM3-1.7B` real-text E2E + QAD (`a744fbea`, `v7_w4nl_perm`, `512` disjoint held-out tokens; baseline arm used `cid=40` unweighted `B=128` as algorithmic ablation — `eval_v7.zig` since `3611ec1` maps `v6.2` arms to actual `hi2_v62.encodeMatrix` on matched-bpw `v6.2` codecs, e.g., `cid=9 u24_tri_f2_k4_d2`):**
  - `bf16_ref`: `PPL=33.75`, `NLL=3.5190`
  - `v6.2_ptq` (`4.0127 bpw`): `PPL=42.35`, `KL=0.25113`, `Top1=73.44%`, `Top5=95.90%`
  - `v6.2_qad` (`4.0127 bpw`): `PPL=38.14`, `KL=0.22503`, `Top1=76.37%`, `Top5=97.07%`
  - `v7_ptq` (`4.0161 bpw`): `PPL=37.61` (`-4.74` vs `v6.2_ptq`), `KL=0.22791`, `Top1=74.61%`, `Top5=96.68%`
  - `v7_qad` (`4.0161 bpw`): `PPL=36.60` (`-1.54` vs `v6.2_qad`, `-66.9%` gap vs BF16), `KL=0.22333`, `Top1=73.24%`, `Top5=96.09%`
- **`w_eff` scale-fit fix recheck (`3611ec1`, `L12.o_proj`, `128x2048`, `corpus-curated-real.txt`):**
  - `u24_tri_k2` `damp=0.01`: `iters=0: 26.81 -> 1: 27.14 -> 2: 27.22 -> 3: 27.22 dB` (old flat `26.78 dB`, `+0.44 dB`)
  - `u24_tri_k2p5` `damp=0.01`: `iters=0: 29.77 -> 1: 30.22 -> 2: 30.25 -> 3: 30.25 dB` (old flat `29.95 dB`, `+0.30 dB`)
  - `u24_tri_k2p5` `damp=0.05`: `iters=0: 29.23 -> 1: 29.97 -> 2: 30.00 -> 3: 30.08 dB`
- **6-pillar real-data KFC evaluation (centered softmax KL Fisher, exact layer-local `L23.w2`, 24L `LFM3-1.7B`, `512` disjoint held-out tok, `pos >= 64`, `dead_c=15, dead_r=49`, `0` extra `HI2BLOB7` bytes, log `~/w4a8_runs/hi2_v7_m5u/stage3_6pillar_kfc_centered.log`):**
  - `bf16_ref` (`16.0000 bpw`): `PPL=33.75`, `MeanKLD=0.00000`, `ConfFlip=0.00% (0/420)`, `HMFlip=0.00% (0/133)`, `HPFlip=0.00% (0/70)`, `3g/4g=28.33%/25.00%`, `max_loop=0`, `EOS_acc=100.0% (0/4)`.
  - `v6.2_ptq` (`cid=9 u24_tri_f2_k4_d2`, `4.0129 bpw`): `PPL=38.58`, `MeanKLD=0.17379`, `MedKLD=0.10046`, `PostKLD=0.13110`, `Top1=75.39%`, `ConfFlip=18.33% (77/420)`, `HMFlip=2.26% (3/133)`, `HPFlip=1.43% (1/70)`, `3g/4g=31.67%/29.31%`, `max_loop=2`, `BF16_match=9.4%`.
  - `v7_base_ptq` (`cid=40 v7_w4nl_perm`, `4.0161 bpw`): `PPL=37.24`, `MeanKLD=0.24160`, `MedKLD=0.14400`, `PostKLD=0.20573`, `Top1=73.44%`, `ConfFlip=19.52% (82/420)`, `HMFlip=3.76% (5/133)`, `HPFlip=0.00% (0/70)`, `3g/4g=22.50%/18.10%`, `max_loop=0`, `BF16_match=15.6%`.
  - `v7_kfc_fish` (`+ exact layer-local centered L23.w2 H_out + nullspace-preserving dead-neuron damping`, `4.0161 bpw`, verified via `stage3_v7_kfc_nullspace_only.log` with `v7_base_ptq` bit-identical to `stage3_6pillar_kfc_centered.log`): `PPL=37.25`, `MeanKLD=0.23529` (`-0.00631` vs `v7_base_ptq`), `MedKLD=0.14280`, `PostKLD=0.19853` (`-0.00720`), `Top1=74.80%` (`+1.36 pp`), `Top5=95.31%`, `ConfFlip=17.86% (75/420, -7)`, `HMFlip=2.26% (3/133, -2)`, `HPFlip=0.00% (0/70)`. *(Before the dead-subspace damping fix, `v7_kfc_fish` matched `v7_base_ptq` identically; `v6.2_ptq`, `v7_kfc`, and P5 lines below are from the pre-fix `stage3_6pillar_kfc_centered.log` run and were not re-run.)*
  - `v7_kfc` (pre-fix `+ 64-tok embed_norm + L23.w2 row_scale KL calib`, train KL `0.67566 -> 0.51557`, `4.0161 bpw`): `PPL=37.45`, `MeanKLD=0.24930`, `MedKLD=0.15504`, `PostKLD=0.21339`, `Top1=73.63%`, `ConfFlip=20.24% (85/420)`, `HMFlip=3.76% (5/133)`, `HPFlip=0.00% (0/70)`, `3g/4g=17.50%/13.79%`, `max_loop=0`, `BF16_match=28.1%`.
  - *Honest takeaway:* once the Fisher draw is centered (`diag(p) - p p^T`), restricted to exact layer-local `L23.w2`, and dead-input directions (`dead_c=15`: `L0/L1/L23.conv.out_proj.weight`) are kept strictly in the nullspace through live-only damping + `blockLdlFactorPsd`, `v7_kfc_fish` improves held-out `MeanKLD` (`-0.00631`), `MedKLD` (`-0.00120`), `PostKLD` (`-0.00720`), `Top1` (`+1.36 pp`), `ConfFlip` (`82 -> 75`, below `v6.2_ptq`'s `77`), and `HMFlip` (`5 -> 3`, matching `v6.2_ptq`) with `0` extra bytes, at `Top5 -1.37 pp` and `PPL +0.01`. The pre-fix `64`-token zero-byte KL step cut train KL `-23.7%`, lowered P5 `3g/4g` repetition (`17.50%/13.79%`), and raised `BF16_tok_match` (`15.6% -> 28.1%`), but slightly overfit held-out `MeanKLD`/`MedKLD`/`PostKLD`/`PPL`/`ConfFlip`, so it stays opt-in pending `>= 262,144`-token calibration.

---

## 8. QAD Delta Overlay (`hi2v7_qad_delta.safetensors`)

To preserve fast iteration and reproducible norm/router/Engram updates without
rewriting frozen trellis code words, HI2 v7 defines a first-class companion
overlay file `hi2v7_qad_delta.safetensors` carrying:

- `format_version: "7.0"` metadata,
- norm, router, Engram, `row_scale`, `scale_mult`, and codebook LUT delta
  tensors only (no raw unquantized body weights or trellis word mutations),
- provenance metadata enforcing `real_text_calib == true` and the mandatory
  calibration floor (`>= 524,288` tokens for MoE, `>= 262,144` for dense).
- canonical non-synthetic 15-domain bundle manifest, schema, builder, and
  verifier: `tools/calib/manifest.schema.json`,
  `tools/calib/corpus_v7_manifest.json` (`hi2-v7-curated-real-v1`,
  `67,171,655` bytes = `67,171,001` category bytes + `654` framing bytes,
  `1,780,704` lines = `1,780,644` category lines + `60` framing lines, SHA-256
  `ce3bbea8e0b2db9bad1e6b46a5de57bf3e2a48e981ac901146f7d55e9eb4dd3e`),
  `tools/calib/build_corpus_v7.py`, `tools/calib/verify_corpus_v7.py`, and
  `zig/src/quantizer/port/calib_manifest.zig` (15-domain reweighted quotas +
  10% per-category disjoint eval tail; raw 64 MiB corpus is never committed
  to git).

---

## 9. Normative 6-Pillar Verification Suite

Every production HI2 v7 checkpoint and encoder change is evaluated against the
six pillars below using **real tokenized text** (stratified disjoint train vs
held-out splits; zero synthetic data):

| Pillar | Metrics & Gate | Executable Verifier |
| --- | --- | --- |
| **1. Short-context logit & tail stability** | `Med KLD`, `Mean KLD`, `PPL` / `NLL`, `Conf Flip` (teacher margin `m > 0.25`), `High-Margin Flip` (`m > 2.0`), `High-Prob Flip` (`p >= 0.90`) across multi-domain splits | `eval_v7.zig` (`computeTokenLogitTailStats`, `summarizeLogitTailMetrics`) |
| **2. Long-context compounding** | Post-window KLD (`pos >= window`) + `262K` multi-needle / RULER retrieval gate | `eval_v7.zig` (`post_window_kl`, `--post-window-pos`); serving harness for `262K` RULER |
| **3. MoE router fidelity** | Top-k expert agreement `%` + router-gate `KL(p_ref \|\| p_cand)` vs BF16 | `eval_v7.zig` (`computeRouterFidelity`) |
| **4. Autoregressive reasoning & tooling** | Code/math exact-match + JSON / tool-call schema validity gates vs BF16 | Serving / task harness (mandatory before production release) |
| **5. Long-generation degeneration gate** | `3-gram` / `4-gram` repeat `%`, max consecutive loop period count, and `EOS` stop accuracy over free greedy generation on real prompts | `eval_v7.zig` (`evaluateNgramDegeneration`, `runFreeGen` in Stage 3) |
| **6. Runtime Pareto** | `spec_accept_rate`, Core GPU GiB, and `tok/s` prefill/decode at fixed `175 W` (`BENCHMARKING.md` `262K+` tiers) | Serving harness (`BENCHMARKING.md`) |

Zero-byte invariant: HI2 v7-KFC (`H_out` 2-draw MC curvature, dead-neuron
nullspace harvesting, frozen-code `row_scale` + `RMSNorm` KL calibration) MUST
produce a standard `HI2BLOB7` stream with `0` extra bytes and zero runtime
decode changes in `hix2`.

---

## 10. References

For full verified prior-art citations (including `QTIP`, `QuIP#`, `QuaRot`,
`TCQ`, `Viterbi`, `Lloyd–Max`, `LDLQ`/`GPTQ`/`GPTAQ`, `K-FAC`/`YAQA`/`KronQ`,
`RFS-Act`, `OCP MX v1.0`, `FITQ 2.0`, and `EXLR8`), dataset licenses, and the
original-work breakdown, see [`../../REFERENCES.md`](../../REFERENCES.md).
