# HI4 v1 — normative specification (Full KFC port from HI2 v7.0)

Status: **draft**, 2026-12-27. Backward-compatible successor to
[`hi4-v0.md`](./hi4-v0.md), porting all six applicable Full KFC breakthroughs
from the frozen [`HI2 v7.0`](./hi2-v7.md) specification (`BlivionIaG/hi2 v0.7.0`,
`#167`, `79e5edd`) into the RDNA2/RDNA3 W4A4 `v_dot8_i32_i4` /
`v_wmma_i32_16x16x16_iu4` format.

`hi4-v0` checkpoints and golden fixtures remain 100% supported and unchanged.

---

## 1. Six Transfers from HI2 v7.0

### 1.1 Tier-1 Pre-FWHT Outlier-Channel Strip (`K_out ∈ {0, 4, 8, 16}`)
- `hi4-v0` selected `hi4_esc_cols` in the **post-FWHT** rotated domain.
- `hi4-v1` selects `K_out ∈ {0, 4, 8, 16}` **pre-FWHT** input columns via
  `hi2_v7.selectOutlierChannels` (column L2 energy, optionally weighted by
  diagonal Hessian `diag(H)`), sorted strictly ascending.
- Those `K_out` columns are mapped onto the existing wire tensors with zero
  schema bloat:
  - `hi4_esc_cols`: `[K_out]` `i32` (strictly ascending input column indices)
  - `hi4_esc_col_weight8`: `[R, K_out]` `i8` (symmetric `[-127, 127]`)
  - `hi4_esc_col_scale`: `[K_out]` `f16` (`amax(|W[:, c]|) / 127.0`)
- Those `K_out` columns are **zeroed** in the main weight buffer prior to `s1`
  normalization and signed FWHT-128.
- **Activation path (`hi4_act_qad`):** raw input activations at `hi4_esc_cols`
  are extracted into the A8/FP16 residual stream and **zeroed** in the main
  activation stream before FWHT-128 + `per_token_asym_int4` quantization, so
  massive activation spikes never blow out runtime `sa[m, g]`.
- Exact reconstruction identity (unquantized):
  `(x_main R)(W_main R)^T + x_out W_out^T == x W^T`.
- Storage overhead at `R = 4096, K = 4096, K_out = 8`: `< 0.02 bpw`.
- `quantization_config.version` is `"hi4-v1"` so loaders unambiguously
  distinguish pre-FWHT (`hi4-v1`) from post-FWHT (`hi4-v0`) `hi4_esc_cols`.

### 1.2 Block-`rot_in` `h_in_blocks` `blockLdlFactorPsd` LDLQ (`damp = 1.00`)
- Replaces the global dense `H` damping default `0.01` with **`damp = 1.00`**
  (`hi2_v7.DEFAULT_DAMP`, validated in HI2 v7 M5U real-layer ablations).
- Directly reuses `hi2_v7.factorInBlocksWithDeadCols` and
  `hi2_hessian.blockLdlFactorPsd` + `detectDeadNeurons` +
  `harvestDeadNeuronNullspace` (`dead_neuron_rms_thresh = 1e-4` when `act_rms`
  is supplied).
- Stripped `K_out` columns are zeroed in the input Hessian blocks and marked
  dead prior to factorization so they contribute zero spurious correlation into
  the remaining columns of their `128`-column FWHT block.
- Pre-factored `PreFactoredInHessian` (`pre_h_in`) can be shared across all
  projections consuming identical activations (e.g., `w13` / routed experts).

### 1.3 Grid Init + 1-Iter Closed-Form Hessian-Optimal `E4M3` `s2` Refinement
- Initializes each 32-weight (or 16-weight) group scale via grid/LWC search.
- Performs `scale_iters` (default `1`) closed-form Hessian-weighted scale
  updates in the rotated domain using `D = diag_w` from `PreFactoredInHessian`:
  ```text
  s* = sum_j (D_j * w_j * q_j) / sum_j (D_j * q_j^2)
  ```
- `s*` is rounded to `float8_e4m3fn` (`e4m3RoundF32`) and accepted **only** when
  the Hessian-weighted group distortion `sum_j D_j (w_j - q_j * s*)^2` strictly
  improves over the previous candidate.

### 1.4 Centered KL Fisher Sensitivity + Mandatory Real-Text Joint `(s2, sa, zp)` QAD
- Optional `h_out_block` (`[R / B, B, B]`) evaluation reuses
  `hi2_hessian.twoSidedFisherDistortionBlocked` for exact two-sided
  Kronecker-Fisher distortion accounting (`tr(H_out dW H_in dW^T)`).
- **Mandatory real-text joint `(s2, sa, zp)` QAD (no PTQ-only production):**
  matching `HI2 v7.0`'s production rule, production `HI4 v1` checkpoints MUST
  run real-text joint `(s2, sa, zp)` QAD (using `calib_manifest.zig`'s
  fail-closed provenance policy: `real_text_only == true` and
  `synthetic_tokens == 0`). Runtime A4 activation quantization is even more
  sensitive to scale/zero-point drift than weight-only quantization, so PTQ-only
  `HI4 v1` checkpoints are disallowed for production.

### 1.5 Optional `input_major` Tile Order & 16-Byte Stride Alignment
- Supports `tile_order: "input_major"` (alongside `"row_major"` for `hi4-v0`)
  matching HI2 v7 / FITQ 2.0 and `hix2#388` coalesced `uint4` / `WPAD=20` loads.
- For `R` rows (`n_rt = R / 16`), `K` cols (`n_kt = K / 16`), `16 x 16` tiles
  (`2` `u32` words = `16` int4 codes per tile row):
  - AoS tile index: `tid = kt * n_rt + rt`.
  - When `align_16b` is enabled, each tile row is padded up to a multiple of
    `4` `u32` words (`16 B`) — or callers may specify an explicit padded word
    stride (e.g., `WPAD = 20` `u32` words for 16x128 fused tile strips).

### 1.6 `auto_smooth = false` Default
- Blind per-layer SmoothQuant (`alpha = 0.25`) is **off by default**
  (`auto_smooth = false`).
- On real FWHT-rotated layers, HI2 v7 measured **`-2.20 dB`** degradation from
  blind `alpha = 0.25` smoothing once Tier-1 outlier stripping handles extreme
  activation channels.

---

## 2. Explicit Non-Transfers (Why They Stay Out of HI4)

1. **Trellis / LUT16 codecs (`u24_tri`, `v7_w4nl_perm`, `cid=40`):**
   gfx1030 `v_dot8_i32_i4` (RDNA2) and gfx1100 `v_wmma_i32_16x16x16_iu4` (RDNA3)
   require uniform linear signed two's-complement `int4` (`[-8, 7]`) codes.
   Viterbi trellis / TCQ requires decoding a shift-register state plus a
   non-uniform codebook/LUT before multiplying, which breaks the native
   `int4 × int4` dot instruction and steals VALU issue slots during
   compute-bound prefill. For deployments that want trellis storage alongside
   W4A4 prefill speed, `hix2` provides a complementary opt-in two-pass
   **`HI2 v7 → decode_to_i4 → w4a4_prefill`** path
   (`feat/hi2v7-optin-w4a4-prefill`).
2. **Packed `u4` `blk_k` power-of-2 micro-exponents:**
   HI4 already stores per-32-group `E4M3` stage-2 scales (`s2`, `0.25 bpw`,
   4-bit exponent + 3-bit mantissa), which strictly supersedes `u4`
   power-of-2 micro-exponents (`0.125 bpw`, 0-bit mantissa).

---

## 3. Code Reuse Contract

`zig/src/quantizer/port/hi4.zig` directly imports and reuses (zero copy-paste):
- `hi2_hessian`: `blockLdlFactorPsd`, `detectDeadNeurons`,
  `harvestDeadNeuronNullspace`, `twoSidedFisherDistortionBlocked`
- `hi2_v7_quant`: `PreFactoredInHessian`, `factorInBlocksWithDeadCols`,
  `selectOutlierChannels`, `DEFAULT_DAMP`

---

## 4. Compatibility & Conformance

- `hi4-v0` encoder (`quantizeMatrixHi4`), dequantizer (`dequantizeHi4`), and
  all existing golden tests remain unchanged.
- `hi4-v1` adds:
  - `Hi4V1Options` / `quantizeMatrixHi4V1` / `dequantizeHi4V1`
  - `packInt4InputMajor` / `unpackInt4InputMajor`
  - `hi4_act_qad.quantizeActivationsHi4V1Split` (zeros `esc_cols` before FWHT +
    int4 quantization, returns raw/A8 residual stream alongside main int4)
- Required gates:
  1. `hi4-v0` golden round-trip unchanged.
  2. `hi4-v1` beats `hi4-v0` on heavy-tailed activation outlier fixtures in
     W4A4 output SQNR.
  3. `K_out` residual + main FWHT int4 sum matches exact dequant.
  4. Real-weights M5U `LFM3-1.7B` ablation (`corpus-curated-real.txt` held-out
     split) comparing `HI4 v1` vs `HI4 v0` side-by-side.
