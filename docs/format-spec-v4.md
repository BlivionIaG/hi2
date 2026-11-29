# HadamardINT2-FP16 v4.0 (`hi2v4`)

Status: **specification and CPU reference implementation for HI2 v4.0 (`hi2/format_v4.py`, `hi2/encode_v4.py`)**.
Sections 2–3 define the normative tensor representation, codebook constants, `2+1` split INT3 packing, `1D FWHT-128` transform, and RDNA2 execution/recovery contract. Section 4 records the measured Inkling-2-Mini tile study and end-to-end **Qwen3.5-0.8B** CPU evaluation (`experiments/results/v4_vs_v32_qwen35_08b.json`), plus adopt/reject decisions for the open [`BlivionIaG/hi2`](https://github.com/BlivionIaG/hi2) issue backlog. Native `gfx1030` GPU kernels for v4.0 are not yet implemented or benchmarked on hardware; runtime throughput projections are tagged `[INFERENCE]`.

| Property | Scope |
| --- | --- |
| Scope | Linear weight matrices (`K % 128 == 0`). Activation handling is defined for the dot-product input (`rot_activation`). KV cache is out of scope. |
| Reference implementation | [`hi2/format_v4.py`](../hi2/format_v4.py), [`hi2/encode_v4.py`](../hi2/encode_v4.py), [`hi2/transform.py`](../hi2/transform.py), tested in [`tests/test_format_v4.py`](../tests/test_format_v4.py). |
| Compatibility | Self-contained alongside v3.2 (`hi2_*` tensors and `hi2/format.py` remain untouched). v4.0/v4.1 emits `hi2v4_*` tensor suffixes and `quant_method: "hi2"` (`"rdna_hint_flex_v4"` supported as a legacy read alias). |
| Target hardware | AMD RDNA2 (`gfx1030` V620/RX 6900 XT) and RDNA3 (`gfx1100`), wave32 `v_dot2_f32_f16` / `__hfma2`. |

---

## 0. Credits and Attribution

HI2 v4.0 is a synthesis of complementary ideas from **Ash (`ashhart`)**'s **[`ashhart/TFQ`](https://github.com/ashhart/TFQ)** (Apache-2.0) and HI2's existing calibration, allocation, and recovery stack. Specifically, we explicitly credit `ashhart/TFQ` for the four concepts it inspired:

1. **Deterministic 128-wide randomized Walsh–Hadamard transform (`TFQ` `pw_sgn` / `FWHT-128`):** The `128`-point orthonormal FWHT paired with deterministic Rademacher signs generated from Knuth's 32-bit multiplicative hash `(seed ^ idx) * 2654435761u` (`SEED_COL = 0x12345678`, `SEED_ROW = 0x9E3779B9`) keyed by global tensor offset for tensor-parallel shard invariance ([`docs/HOW_IT_WORKS.md`](https://github.com/ashhart/TFQ/blob/main/docs/HOW_IT_WORKS.md)).
2. **Coarse-scale metadata elimination after Gaussianization:** Dropping fine-grained per-block affine `(scale, bias)` / `(lo, step)` parameters once `FWHT-128` collapses tile kurtosis to near-Gaussian $\mathcal{N}(0, \sigma^2)$, spending saved bits on code precision instead of block metadata.
3. **Wave32 zero-LDS butterfly mapping (`TFQ` `pw_fwht128_simd4`):** Mapping a 128-element FWHT cleanly onto one 32-lane wavefront (`4` values/lane, 5 `__shfl_xor` stages + 2 register butterflies, zero shared memory) in [`src/kernels/hip/tfq3_hip.h`](https://github.com/ashhart/TFQ/blob/main/src/kernels/hip/tfq3_hip.h).
4. **Data-free MoE heat ranking (`TFQ` `src/converters/moe_heat_rank.hpp`):** Combining z-scored router row L2 norms and expert weight-scale Frobenius energy (`0.5·z(router) + 0.5·z(energy)`) for zero-calibration expert priority in [`hi2/datafree.py`](../hi2/datafree.py).

**What remains distinctly HI2 (not ported from TFQ):**
- **Input-side `1D FWHT-128` (`W D_R H_128`)** instead of TFQ's `2D` (`H D_L W D_R H`), eliminating `unrot_output` after `gate_proj`/`up_proj` before SwiGLU on V620;
- **One `fp16` `row_scale` per output row** hoisted completely out of the inner K-loop (instead of per-`128×128`-tile scales, at only `+0.004–0.016 bpw`), avoiding tile-scale reloads across K;
- **Scalar 1D Gaussian Lloyd–Max (`gauss_lm`) & zero-LUT symmetric uniform (`uniform_sym`) codebooks** with **`2+1` split INT3 packing** alongside mixed per-row `2/3/4`-bit global Lagrangian allocation (no 16 KiB 2D coset LUT, no beam/Viterbi search, no `.tffpw` binary format);
- **Hessian-aware GPTQ rounding in the `1D FWHT-128` domain** (`transform_sigma_v4`) and **QAD / recovery compatibility** via straight-through codes and `[R]` `row_scale` latents.

---

## 1. What Changed from v3.2 to v4.0

| Topic | HI2 v3.2 | HI2 v4.0 | Measured Impact (`Qwen3.5-0.8B` / Inkling) |
| --- | --- | --- | --- |
| Rotation | Optional order-16 group Hadamard (`fwht_groups`, `K/16` flags) | **Mandatory `1D FWHT-128`** (`W D_R H_128`, `SEED_COL = 0x12345678`, zero flag array) | Halves worst-case tile kurtosis (`0.296 -> 0.134`), no `unrot_output` needed |
| Block parameters | 8-bit `(lo_u8, step_u8)` per `B ∈ {16,32,64}` + `3×fp16` row constants (`0.25–1.0 bpw` + `48/K`) | **Eliminated** — replaced by **1 `fp16` `row_scale` per row** (`16/K bpw`) | Saves `0.27–1.02 bpw` metadata; removes `blk_params` traffic & decode FMAs |
| Code widths | `2, 4` (opt-in `8`) | **`2, 3, 4`** (`2+1` split sign-magnitude INT3: `3` `int32` words / 32 weights) | **-42.5% KL** (`0.3784 -> 0.2177`) vs CLI-default v3.2 (`normal, r=2`) at `3.50` modeled bpw (`-0.032` actual bpw) |
| Codebook | Uniform per-block affine ladder `lo + code * step` | **Gaussian Lloyd–Max (`gauss_lm`)** default, or zero-LUT `uniform_sym` | `gauss_lm` beats `uniform_sym` by `-0.124` KL at `3.5` bpw (`0.218` vs `0.342`) |
| Smoothing (`col_scale`) | `smooth = 0.5` default (`16*K` extra bits) | **Default off (`smooth = 0.0`)**; `col_scale` optional | Under `1D FWHT-128` + GPTQ, `s=0.0` beats `s=0.5` (`0.2177` vs `0.2572` KL) |
| `K` divisibility | `K % 64 == 0` | `K % 128 == 0` | Verified 186/186 linear layers on `Qwen3.5-0.8B`, all Inkling experts |

---

## 2. Normative Format Specification

### 2.1 Tensor Shape and Per-Row Widths

For weight matrix $W \in \mathbb{R}^{R \times K}$:
- $K$ **must** be a positive multiple of `TILE = 128`.
- Each row $r \in \{0, \dots, R-1\}$ selects a code width `row_nbits[r]` $\in \{2, 3, 4\}$ (`4`, `8`, or `16` codebook levels).

### 2.2 Transform (`1D FWHT-128`) and Optional Smoothing

Define deterministic Rademacher sign function `pw_sgn`:
```c
sgn(seed, idx) = (((((seed ^ idx) & 0xffffffffu) * 2654435761u) >> 31) & 1u) ? -1 : +1
```
with normative `SEED_COL = 0x12345678` and shard column origin `col_off` (default `0`; set to the global starting column index for column-parallel tensor-parallel shards).

For each `128`-column strip $c \in \{0, 128, \dots, K - 128\}$:
- Let $D_{R,c} = \mathrm{diag}(\mathrm{sgn}(\mathrm{SEED\_COL}, \mathrm{col\_off} + c + j))_{j=0}^{127}$ and $H_{128} = \frac{1}{\sqrt{128}} H_2^{\otimes 7}$ (orthonormal, symmetric, $H_{128}^2 = I$).
- Given optional `fp16` smoothing vector `col_scale` $s \in \mathbb{F}_{16}^K$ (default `None`, i.e., $s = 1$):
  - **Stored weight basis:** $\widetilde{W}_{:, c:c+128} = (W_{:, c:c+128} \cdot s_{c:c+128}) \, D_{R,c} \, H_{128}$.
  - **Runtime activation transform (`rot_activation`):** $\widetilde{x}_{c:c+128} = H_{128} \, D_{R,c} \, (x_{c:c+128} / s_{c:c+128})$.
  - **GEMM output:** $y = \widetilde{x} \widetilde{W}^T = x W^T$ directly in the original output basis — **no post-GEMM `unrot_output`**.

### 2.3 Codebooks (`gauss_lm` and `uniform_sym`)

Every quantized weight in row $r$ decodes as:
$$w_{\text{stored}}[r, k] = \mathrm{fp16}\!\left(\mathrm{fp32}(\mathrm{row\_scale}[r]) \cdot \mathrm{fp32}(\mathrm{cb}_{b}[\mathrm{code}[r, k]])\right)$$
with one `fp32` multiply and one round-to-nearest-even to `fp16` (exact in `dequantize_stored_v4`).

#### Normative `gauss_lm` Tables (`fp16`, converged $\mathcal{N}(0, 1)$ Lloyd–Max centroids)

| `nbits` | `fp16` hex bit-patterns (ascending) | Decimal `fp16` values |
| --- | --- | --- |
| `2` | `0xbe0b, 0xb73f, 0x373f, 0x3e0b` | `[-1.510742, -0.452881, 0.452881, 1.510742]` |
| `3` | `0xc04e, 0xbd60, 0xba0c, 0xb3d8, 0x33d8, 0x3a0c, 0x3d60, 0x404e` | `[-2.152344, -1.343750, -0.755859, -0.245117, 0.245117, 0.755859, 1.343750, 2.152344]` |
| `4` | `0xc177, 0xc023, 0xbe78, 0xbd06, 0xbb89, 0xb940, 0xb635, 0xb01b, 0x301b, 0x3635, 0x3940, 0x3b89, 0x3d06, 0x3e78, 0x4023, 0x4177` | `[-2.732422, -2.068359, -1.617188, -1.255859, -0.941895, -0.656250, -0.387939, -0.128296, 0.128296, 0.387939, 0.656250, 0.941895, 1.255859, 1.617188, 2.068359, 2.732422]` |

#### Optional `uniform_sym` Codebook (Zero-LUT Linear Grid)

`cb[i] = fp16((i - (2**nbits - 1) / 2) * delta)` with $\Delta_2 = 0.9957$, $\Delta_3 = 0.5860$, $\Delta_4 = 0.3352$ (`UNIFORM_DELTA`). In a kernel, `step_eff = fp16(row_scale[r] * delta)` can be pre-multiplied once per row so inner-loop dequantization uses pure integer-to-fp16 FMA with zero table lookup.

### 2.4 Bit Packing (`2`, `4`, and `2+1` Sign-Magnitude `3`-bit)

Rows are packed into flat `int32` words (`row_words(K, nbits) = (K * nbits) // 32`):
- **`nbits = 2`**: 16 codes per `int32` word, LSB-first (`(w >> (2*i)) & 0x3` for `i = 0..15`).
- **`nbits = 4`**: 8 codes per `int32` word, LSB-first (`(w >> (4*i)) & 0xF` for `i = 0..7`).
- **`nbits = 3` (`2+1` split sign-magnitude packing)**: Every group of **32** weights (`c[0..31] ∈ {0..7}` ascending logical codes) occupies **3 `int32` words** (`w0, w1, w2`) with zero cross-word bit splits:
  - Logical-to-wire bijection (`codebook_mag_fp16(3)` = `[0x33d8, 0x3a0c, 0x3d60, 0x404e]` = `[0.245117, 0.755859, 1.343750, 2.152344]`):
    - `c ∈ {0,1,2,3}` (negative) → `sign = 1`, `mag = 3 - c` (`{3,2,1,0}`)
    - `c ∈ {4,5,6,7}` (positive) → `sign = 0`, `mag = c - 4` (`{0,1,2,3}`)
  - `w0`: 2-bit magnitude indices `mag[0..15]`, LSB-first identical to `nbits=2`;
  - `w1`: 2-bit magnitude indices `mag[16..31]`, LSB-first identical to `nbits=2`;
  - `w2`: IEEE-754 sign bits (`sign[i]` at bit `i` of `w2` for `i = 0..31`, `1` = negative).

On `gfx1030`, the 4 positive `fp16` magnitudes occupy **8 bytes (two `uint32` SGPRs)**, so decoding 2 weights is a single `v_perm_b32` byte-permute select plus `v_xor_b32(..., 0x8000)` to apply sign bits from `w2` (bit-for-bit identical to `codebook_fp16(3)[c]`).

### 2.5 Container Layout and Metadata Schema

Flat per-tensor arrays under `<base>.hi2v4_<field>`:

| Tensor / Array | Dtype | Length | Notes |
| --- | --- | --- | --- |
| `hi2v4_codes` | `int32` | `sum_r (K * row_nbits[r] / 32)` | Concatenated packed row words |
| `hi2v4_code_off` | `int32` | `R + 1` | Word offset per row (`code_off[0] == 0`) |
| `hi2v4_row_scale` | `float16` | `R` | One RMS/LSQ scale per output row |
| `hi2v4_row_nbits` | `uint8` | `R` | Values in `{2, 3, 4}` |
| `hi2v4_col_scale` (optional) | `float16` | `K` | Present only when `smooth > 0` (default absent) |

**Stacked MoE layout (`build_stack_v4` / `split_stack_v4`):** concatenates `codes`, `row_scale`, and `row_nbits` across `(expert, part)` slices, rebases `code_off`, and adds `hi2v4_part_off` (`int32 [E*P + 1]`) plus optional `hi2v4_col_scale` (`float16 [E, K]`).

**Checkpoint `quantization_config` additions (`config.json`):**
```json
{
  "quant_method": "hi2",
  "format_version": "4.0",
  "codebook": "gauss_lm",
  "transform": "fwht128_1d",
  "col_seed": 305419896,
  "tile": 128
}
```
(`305419896 == 0x12345678`).

### 2.6 Bit Accounting (Modeled vs Actual Serialized Bytes)

| `nbits` | Modeled bpw (`K=1024`) | Actual serialized bpw (`K=1024`, uniform) | Actual serialized bpw (`K=1024`, mixed) | Actual at `K=3584` (mixed) |
| --- | --- | --- | --- | --- |
| `2` | `2.0156` | `2.0234` (`+16` scale + `8` `row_nbits` + `32/R` off) | `2.0547` (`+32` code_off bits/row) | `2.0156` |
| `3` | `3.0156` | `3.0234` | `3.0547` | `3.0156` |
| `4` | `4.0156` | `4.0234` | `4.0547` | `4.0156` |

When `row_nbits` is uniform across a tensor, `hi2v4_code_off` is fixed-stride and can be omitted by a future packed container; the current container stores `code_off` (`int32[R+1]`), `row_scale` (`fp16[R]`), and `row_nbits` (`uint8[R]`) explicitly, yielding **`3.0306`–`3.5306` actual bpw** across `Qwen3.5-0.8B` (vs `3.0621`–`3.5622` for v3.2).

---

## 3. RDNA2 (`gfx1030`) Execution and Recovery Contract

*(Hardware performance statements in this section are `[INFERENCE]` pending native HIP kernel bring-up; `v4.0` math parity is verified on CPU in `tests/test_format_v4.py`.)*

1. **Wave32 `FWHT-128` (`pw_fwht128_simd4`):** Each 32-lane wave loads 4 input activations per lane (`idx = c0 + lane + {0,32,64,96}`), multiplies by `pw_sgn(0x12345678u, col_off + idx)` (and optional `1/col_scale`), runs 5 `__shfl_xor(..., d, 32)` stages + 2 local register butterflies + `0.08838835f` scale, and writes/consumes `X_rot` with **0 bytes LDS**.
2. **8-HQD fusion:** Because RDNA2 has 8 HQDs, launching a standalone `FWHT-128` kernel before every linear layer hurts at high concurrency; `rot_activation` should be fused into GEMM input staging or shared across sibling projections (`q/k/v`, `in_proj_*`, `gate/up`). Crucially, `1D FWHT-128` outputs standard unrotated activations, so **`gate_proj` and `up_proj` feed SwiGLU directly with zero `unrot_output`**.
3. **Hoisted `row_scale` inner loop:** Because `row_scale[r]` is invariant across the entire `K` reduction of row $r$, the inner K-loop decodes INT3 via `v_perm_b32` against the 4-entry `fp16` magnitude SGPR pair + `v_xor_b32` (`0x8000`) from `w2` (or register constants / zero-LUT integer FMA for `uniform_sym`), accumulates `acc += sum_k x_rot[k] * cb[code[r, k]]`, and multiplies by `row_scale[r]` **once in the epilogue** — eliminating v3.2's per-block `blk_params` loads, `decode_params` FMAs, and `lo/step` VGPR pressure.
4. **MTP2 determinism:** Any MoE epilogue must preserve a fixed split/reduction order (no order-dependent CAS atomics).
5. **QAD / recovery compatibility:** In QAD, codes use straight-through quantization (`encode_rows_v4_gptq` init) while the only continuous scale parameters per layer are **`row_scale` (`[R]` fp16 latents per tensor)** — roughly `K/64` (16–56×) fewer scale parameters than v3.2's `blk_params` (`2 * R * K/B`), avoiding v3.2's 8-bit `lo_u8`/`step_u8` discretization noise during gradient updates.

---

## 4. Measured Evidence and Issue-Backlog Decisions

### 4.1 Real Inkling-2-Mini Expert Tiles (CPU Offline Study)

From [`experiments/results/tfq_concept_study.json`](../experiments/results/tfq_concept_study.json) (30 real `[256, K]` expert slices = 900 `128×128` tiles across NVFP4 layers `0,12,19` and MXFP8 layers `20,23`, hottest + coldest experts):
- **Excess kurtosis (`raw -> had16 -> fwht128_1d -> fwht128_2d`):** mean `0.1117 -> -0.0001 -> -0.0063 -> -0.0014`; worst-case tile `max` `4.7079 -> 0.2958 -> 0.1344 -> 0.1388`.
- **Offline relative Frobenius error (`d=1`) at `3.50` bpw:** HI2 v3.2 `B=64` = `0.2100` (`13.56 dB`); `1D FWHT-128 + row_scale (2b/4b)` = `0.1922` (`14.32 dB`, `+0.76 dB`); `2D FWHT-128 + tile_scale (3b/4b)` = `0.1484` (`16.57 dB`, `+3.01 dB`).
- **24-layer data-free MoE ranking:** `hi2/datafree.py` `energy_only` achieves `0.173` Spearman / `63.1%` top-58% overlap on NVFP4 layers (`0–19`), while `router_only` is uncorrelated (`-0.006`) due to `e_score_correction_bias` — making it a valid `--data-free` fallback when `n_tokens == 0`, not a replacement for routing traces.

### 4.2 End-to-End `Qwen3.5-0.8B` Quality ([`v4_vs_v32_qwen35_08b.json`](../experiments/results/v4_vs_v32_qwen35_08b.json), [`v32_default_normal_qwen35_08b.json`](../experiments/results/v32_default_normal_qwen35_08b.json))

Protocol: `Qwen/Qwen3.5-0.8B` (`fp32` teacher PPL = `18.3231`), all `186` eligible text linear layers (`497,614,848` weights, embeddings/`lm_head`/norms/`conv1d`/`visual`/`mtp` dense `fp32`), `12 × 512` = `6,144` calibration tokens (`calib.txt`), `6 × 512` = `3,072` held-out tokens (`heldout_wiki.txt`). Both the **true CLI-default v3.2** (`effort="normal"`, `refine_passes=2`, and `r=0`) and the earlier `effort="fast"` sweep (`v32_b128_gptq`) were measured on the exact same split (`fp32_ppl = 18.3231`).

#### Data-Free (`nearest` rounding, zero calibration)

| Config | Modeled bpw | Actual bpw (MiB) | Bits `2 / 3 / 4` | PPL (`ratio`) | KL (nats) | Top-1 |
| --- | ---: | ---: | --- | ---: | ---: | ---: |
| `v32_df_normal@3.00` (default) | `3.0000` | `3.0621` (`181.65`) | `72.4 / — / 27.6%` | `59.596` (`3.253×`) | `0.9864` | `0.534` |
| `v4_df_lm_24@3.00` | `3.0000` | `3.0314` (`179.82`) | `55.9 / — / 44.1%` | `73.680` (`4.021×`) | `1.1814` | `0.479` |
| `v4_df_uni_234@3.00` | `3.0000` | `3.0306` (`179.77`) | `22.2 / 60.7 / 17.1%` | `53.809` (`2.937×`) | `0.9183` | `0.549` |
| **`v4_df_lm_234@3.00`** | `3.0000` | **`3.0306` (`179.77`)** | `21.2 / 62.6 / 16.2%` | **`44.515` (`2.429×`)** | **`0.7510`** | `0.538` |
| `v32_df_normal@3.50` (default) | `3.5000` | `3.5622` (`211.31`) | `46.3 / — / 53.7%` | `33.146` (`1.809×`) | `0.4931` | `0.633` |
| `v4_df_lm_24@3.50` | `3.5000` | `3.5314` (`209.48`) | `29.0 / — / 71.0%` | `37.183` (`2.029×`) | `0.5747` | `0.618` |
| `v4_df_uni_234@3.50` | `3.4998` | `3.5306` (`209.43`) | `6.5 / 43.8 / 49.7%` | `32.234` (`1.759×`) | `0.4864` | `0.625` |
| **`v4_df_lm_234@3.50`** | `3.4998` | **`3.5306` (`209.43`)** | `5.5 / 45.6 / 48.9%` | **`30.480` (`1.663×`)** | **`0.4077`** | `0.648` |
| `v32_df_normal@4.00` (default) | `3.9999` | `4.0622` (`240.97`) | `18.6 / — / 81.4%` | `22.718` (`1.240×`) | `0.2060` | `0.760` |
| `v4_df_lm_24@4.00` | `3.9996` | `4.0314` (`239.14`) | `0.5 / — / 99.5%` | `23.313` (`1.272×`) | `0.1959` | `0.773` |
| `v4_df_uni_234@4.00` | `3.9991` | `4.0306` (`239.09`) | `0.0 / 1.2 / 98.8%` | `24.065` (`1.313×`) | `0.2601` | `0.738` |
| **`v4_df_lm_234@4.00`** | `3.9991` | **`4.0306` (`239.09`)** | `0.0 / 1.2 / 98.8%` | **`23.224` (`1.267×`)** | **`0.1886`** | **`0.785`** |

*(For reference, `v32_df` at `effort="fast"` scored `61.051 / 1.0371`, `34.031 / 0.5224`, `25.549 / 0.2431` at `3.0 / 3.5 / 4.0` bpw.)*

#### Calibrated + Hessian-Aware GPTQ (`3.00` and `3.50` bpw)

| Config | Modeled bpw | Actual bpw (MiB) | Bits `2 / 3 / 4` | PPL (`ratio`) | KL (nats) | Top-1 |
| --- | ---: | ---: | --- | ---: | ---: | ---: |
| `v32_gptq_normal_r2@3.00` (**CLI default**) | `3.0000` | `3.0621` (`181.65`) | `73.4 / — / 26.6%` | `44.017` (`2.402×`) | `0.7087` | `0.623` |
| `v32_gptq_normal_r0@3.00` (`normal`, no refine) | `3.0000` | `3.0621` (`181.65`) | `73.4 / — / 26.6%` | `42.754` (`2.333×`) | `0.6884` | `0.623` |
| `v32_b128_gptq@3.00` (`fast`, `#107`) | `3.0000` | `3.0621` (`181.65`) | `71.8 / — / 28.2%` | `41.234` (`2.250×`) | `0.6888` | `0.604` |
| `v4_gptq_lm_24_s05@3.00` | `3.0000` | `3.0314` (`179.82`) | `55.8 / — / 44.2%` | `43.066` (`2.350×`) | `0.6903` | `0.603` |
| `v4_gptq_uni_234_s05@3.00` (`#112`) | `2.9999` | `3.0306` (`179.77`) | `24.5 / 57.4 / 18.1%` | `36.252` (`1.978×`) | `0.5338` | `0.636` |
| `v4_gptq_lm_234_s05@3.00` | `2.9999` | `3.0305` (`179.77`) | `23.4 / 59.5 / 17.1%` | `34.107` (`1.861×`) | `0.4814` | `0.653` |
| **`v4_gptq_lm_234_s00@3.00`** | `2.9999` | **`3.0306` (`179.77`)** | `21.9 / 61.7 / 16.4%` | **`32.424` (`1.770×`)** | **`0.4467`** | **`0.659`** |
| `v32_gptq_normal_r2@3.50` (**CLI default**) | `3.5000` | `3.5622` (`211.31`) | `47.1 / — / 52.9%` | `30.948` (`1.689×`) | `0.3784` | `0.700` |
| `v32_gptq_normal_r0@3.50` (`normal`, no refine) | `3.5000` | `3.5622` (`211.31`) | `47.1 / — / 52.9%` | `30.381` (`1.658×`) | `0.3781` | `0.708` |
| `v32_b128_gptq@3.50` (`fast`, `#107`) | `3.5000` | `3.5622` (`211.31`) | `42.9 / — / 57.1%` | `29.710` (`1.621×`) | `0.3588` | `0.696` |
| `v4_gptq_lm_24_s05@3.50` | `3.5000` | `3.5313` (`209.48`) | `29.6 / — / 70.4%` | `29.969` (`1.636×`) | `0.3591` | `0.704` |
| `v4_gptq_uni_234_s05@3.50` (`#112`) | `3.4998` | `3.5306` (`209.43`) | `8.2 / 41.1 / 50.7%` | `28.738` (`1.568×`) | `0.3416` | `0.692` |
| `v4_gptq_lm_234_s05@3.50` | `3.4998` | `3.5306` (`209.43`) | `7.0 / 43.3 / 49.6%` | `25.707` (`1.403×`) | `0.2572` | `0.744` |
| **`v4_gptq_lm_234_s00@3.50`** | `3.4998` | **`3.5306` (`209.43`)** | `6.2 / 44.1 / 49.6%` | **`23.794` (`1.299×`)** | **`0.2177`** | **`0.765`** |

*(For reference, `v32_gptq` at `effort="fast"` scored `41.823 / 0.7080 / 0.608` at `3.00` bpw and `28.586 / 0.3659 / 0.697` at `3.50` bpw.)*

### 4.3 Issue-Backlog Decisions (`BlivionIaG/hi2`)

| Issue | Question | Decision from Measured Evidence |
| --- | --- | --- |
| **`#107`** | Standalone `B=128` affine blocks under `had16`? | **Reject standalone `B=128` on v3.2:** `v32_b128_gptq@3.50` worsens PPL (`29.710` vs `28.586`) with minimal KL gain (`0.3588` vs `0.3659`). |
| **`#108`** | Wider `128`-wide Hadamard transform? | **Adopt `1D FWHT-128` (`hi2v4`):** eliminates `unrot_output`, collapses tail kurtosis, and pairs cleanly with row-scale elimination (`s=0.0`). |
| **`#111`** | Is INT3 worthwhile for HI2? | **Adopt `2+1` sign-magnitude INT3:** without INT3, `v4_gptq_lm_24` only slightly edges `v3.2` KL (`0.3591` vs `0.3784` at `3.5`); adding INT3 drops KL **-42.5%** (`0.2177` vs `0.3784` CLI-default v3.2) and cuts data-free KL **-17.3% to -23.9%** (`effort="normal"`). |
| **`#112`** | Nonlinear scalar LUT (`gauss_lm`) vs linear grid? | **Adopt `gauss_lm` (4-mag `v_perm_b32` INT3 / 8-mag INT4, zero trellis/2D coset):** `gauss_lm` beats `uniform_sym` by **`-0.124` KL** at `3.5` bpw (`0.2177` vs `0.3416`) and **`-0.087` KL** at `3.0` bpw (`0.4467` vs `0.5338`). |
| **`#119`** | Larger transform + data-free + GPTQ in transformed domain? | **Adopt as HI2 v4.0:** `smooth = 0.0` + `1D FWHT-128` + `transform_sigma_v4` + GPTQ is strictly better on both quality and serialized size; **next gate is native `gfx1030` kernel throughput + QAD recovery verification** (and checking `#109` outlier residual only if `3.0` bpw still needs closing). |
