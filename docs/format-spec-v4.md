# HadamardINT2-FP16 v4.1 (`hi2v4`) — Normative Specification & RDNA2 Execution Contract

Status: **legacy normative format specification, Python reference implementation, and shipped RDNA2 (`gfx1030`) execution contract for HI2 v4.1** (`hi2/format_v4.py`, `hi2/encode_v4.py`, `hi2/export_v4.py`, `hi2/qad_v4.py`, `hi2/qad_looped_v4.py`). HI2 v5.0 is the current spec ([`format-spec-v5.md`](./format-spec-v5.md)); `hi2 quantize` still defaults to v4.1.
Sections 2–3 define the `1D FWHT-128` transform, `gauss_lm` / per-tensor QAD codebooks, `2+1` split INT3 packing, stacked MoE layout, locked `V41Config` pipeline, and the shipped native `gfx1030` runtime in [`opengfx1030/vllm-rdna`](https://github.com/opengfx1030/vllm-rdna) (`PR #240`, `PR #242`). Section 4 records CPU reference studies, `Qwen3.5-0.8B` v4.1 QAD, and published **Inkling-2-Mini-HI2-3.5bpw** end-to-end serving benchmarks.

| Property | Scope |
| --- | --- |
| Scope | Linear weight matrices (`K % 128 == 0`, dense or stacked MoE). Activation handling is defined for the dot-product input (`rot_activation`). KV cache is out of scope. |
| Reference implementation | [`hi2/format_v4.py`](../hi2/format_v4.py), [`hi2/encode_v4.py`](../hi2/encode_v4.py), [`hi2/export_v4.py`](../hi2/export_v4.py), [`hi2/qad_v4.py`](../hi2/qad_v4.py), [`hi2/qad_looped_v4.py`](../hi2/qad_looped_v4.py), [`hi2/transform.py`](../hi2/transform.py), [`hi2/datafree.py`](../hi2/datafree.py); tested in [`tests/test_format_v4.py`](../tests/test_format_v4.py) & [`tests/test_export_v4.py`](../tests/test_export_v4.py). |
| Compatibility | Self-contained alongside v3.2 (`hi2_*` tensors and `hi2/format.py` remain untouched). v4.0/v4.1 emits `hi2v4_*` tensor suffixes, `format_version: "4.1"`, `spec_version: "4.0"`, and canonical `quant_method: "hi2"` (`"rdna_hint_flex_v4"` supported as a legacy read alias). |
| Target hardware | Shipped native kernels for AMD RDNA2 (`gfx1030` V620 / RX 6900 XT) in `opengfx1030/vllm-rdna` (`csrc/rocm/hi2_rdna2.cu`): default A8 (`v_dot4c_i32_i8` / `sdot4`) and opt-in A16 (`v_dot2_f32_f16`) on the identical checkpoint. |
| Current format | HI2 v5.0 (`v5-A8` integer-native `sdot4`/`v_dot2`, `plain8`, row tables) is specified in [`format-spec-v5.md`](./format-spec-v5.md) and implemented in `hi2` and `vllm-rdna`; HI2 v6.0 (`u24_trellis`) is ready in `hi2` (`--format-version 6.0`) and `vllm-rdna` (`#270`). |

---

## Architecture & Evolution Summary

| Version | Status | Transform & Scales | Code Widths & Codebooks | Execution / Serving Status |
| --- | --- | --- | --- | --- |
| **HI2 v4.0** | Base v4 wire spec (`hi2/format_v4.py`) | Mandatory `1D FWHT-128` (`SEED_COL=0x12345678`) + 1 `fp16` `row_scale`, optional `col_scale` | `2, 3, 4` (`2+1` sign-mag INT3); global `gauss_lm` / `uniform_sym` | Superseded by v4.1 QAD/export + kernels |
| **HI2 v4.1** (this doc) | **Legacy; still the CLI default (`hi2 quantize` / `quantize-v4`)** | `1D FWHT-128` + `transform_sigma_v4`, `smooth=0.0` default (`col_scale` optional / QAD-trained) | `(3, 4)` at `>=3.2 bpw` else `(2,3,4)`; per-tensor QAD `hi2v4_cb{2,3,4}` | **Shipped in `vllm-rdna` (`PR #240`/`#242`)**: unified A8 `sdot4` default + A16 `v_dot2`, `0 B` spills |
| **HI2 v5.0** ([`format-spec-v5.md`](./format-spec-v5.md)) | **Current spec (`--format-version 5.0`)** | `v5-A8` byte-lane packing; `R_GROUP=64` blocks; `rot_in ∈ {128,256,512}`; `plain8`, `int8row`/`packedrow` | Byte-lane 2/3/4b `gauss_lm_i8` + `plain8` | **Shipped in `vllm-rdna` (`#265`/`#268`)**; `v5-W4A4` dropped |
| **HI2 v6.0** | **Ready** | 16×16 `u24_trellis` tiles | 33 codecs (1.5–8.0 bpw), `plain6`/`plain7`/`plain8` | **Shipped in `hi2` (`--format-version 6.0`) and `vllm-rdna` (`#270`)** |

### Diagram 1: HI2 v4.1 Quantization & QAD Pipeline

```mermaid
flowchart LR
    SRC["Source Checkpoint\n(HF dense or InklingSource NVFP4/MXFP8)"] --> ROT["1D FWHT-128\n(SEED_COL = 0x12345678, transform_sigma_v4)"]
    ROT --> ALLOC["Global Allocation\n(bits = 3,4 if >= 3.2 bpw else 2,3,4)"]
    ALLOC --> GPTQ["Hessian-Aware GPTQ\n(act_order=True, refine_passes=2, damp=0.01)"]
    GPTQ -->|"--no-qad"| EXP["Export hi2v4_* Safetensors\n(quant_method: hi2, format_version: 4.1)"]
    GPTQ -->|"QAD default (qad_steps=200)"| QAD["Layer-Wise / Looped QAD\n(trainable row_scale, cb2/3/4, col_scale; final_kl=0 default)"]
    QAD --> EXP
```

---

## 0. Credits and Attribution

HI2 v4.0/v4.1 is a synthesis of complementary ideas from **Ash (`ashhart`)**'s **[`ashhart/TFQ`](https://github.com/ashhart/TFQ)** (Apache-2.0) and HI2's existing calibration, allocation, and recovery stack. Specifically, we explicitly credit `ashhart/TFQ` for the four concepts it inspired:

1. **Deterministic 128-wide randomized Walsh–Hadamard transform (`TFQ` `pw_sgn` / `FWHT-128`):** The `128`-point orthonormal FWHT paired with deterministic Rademacher signs generated from Knuth's 32-bit multiplicative hash `(seed ^ idx) * 2654435761u` (`SEED_COL = 0x12345678`, `SEED_ROW = 0x9E3779B9`) keyed by global tensor offset for tensor-parallel shard invariance ([`docs/HOW_IT_WORKS.md`](https://github.com/ashhart/TFQ/blob/main/docs/HOW_IT_WORKS.md)).
2. **Coarse-scale metadata elimination after Gaussianization:** Dropping fine-grained per-block affine `(scale, bias)` / `(lo, step)` parameters once `FWHT-128` collapses tile kurtosis to near-Gaussian $\mathcal{N}(0, \sigma^2)$, spending saved bits on code precision instead of block metadata.
3. **Wave32 zero-LDS butterfly mapping (`TFQ` `pw_fwht128_simd4`):** Mapping a 128-element FWHT cleanly onto one 32-lane wavefront (`4` values/lane, 5 `__shfl_xor` stages + 2 register butterflies, zero shared memory) in [`src/kernels/hip/tfq3_hip.h`](https://github.com/ashhart/TFQ/blob/main/src/kernels/hip/tfq3_hip.h).
4. **Data-free MoE heat ranking (`TFQ` `src/converters/moe_heat_rank.hpp`):** Combining z-scored router row L2 norms and expert weight-scale Frobenius energy (`0.5·z(router) + 0.5·z(energy)`) for zero-calibration expert priority in [`hi2/datafree.py`](../hi2/datafree.py).

**What remains distinctly HI2 (not ported from TFQ):**
- **Input-side `1D FWHT-128` (`W D_R H_128`)** instead of TFQ's `2D` (`H D_L W D_R H`), eliminating `unrot_output` after `gate_proj`/`up_proj` before SwiGLU on V620;
- **One `fp16` `row_scale` per output row** hoisted completely out of the inner K-loop (instead of per-`128×128`-tile scales, at only `+0.004–0.016 bpw`), avoiding tile-scale reloads across K;
- **Scalar 1D Gaussian Lloyd–Max (`gauss_lm`) & zero-LUT symmetric uniform (`uniform_sym`) codebooks** with **`2+1` split INT3 packing**, mixed per-row `2/3/4`-bit global Lagrangian allocation, and per-tensor QAD-learned `hi2v4_cb{2,3,4}` tables (no 16 KiB 2D coset LUT, no beam/Viterbi search, no `.tffpw` binary format);
- **Hessian-aware GPTQ rounding in the `1D FWHT-128` domain** (`transform_sigma_v4`) and **QAD / looped-MoE recovery** via straight-through codes, `[R]` `row_scale` latents, per-tensor codebooks, and `col_scale` (`hi2/qad_v4.py`, `hi2/qad_looped_v4.py`).

### Foundational Research & Open-Source References

| Mechanism / Baseline | Authors / Project | Primary Citation |
| --- | --- | --- |
| **Gaussian Lloyd–Max (`gauss_lm`) & Optimal Uniform (`uniform_sym`)** | Stuart P. Lloyd; Joel Max | Lloyd, *"Least Squares Quantization in PCM"* (Bell Labs 1957 / *IEEE Trans. Info. Theory*, 1982); Max, *"Quantizing for Minimum Distortion"* (*IRE Trans. Info. Theory*, 1960) — converged $\mathcal{N}(0,1)$ centroids and `UNIFORM_DELTA` (`0.9957`, `0.5860`, `0.3352`). |
| **Deterministic Rademacher Hash (`pw_sgn`, `2654435761u`)** | Donald E. Knuth; Ash (`ashhart`) | Knuth, *The Art of Computer Programming, Vol. 3* (golden-ratio multiplicative constant); [`ashhart/TFQ`](https://github.com/ashhart/TFQ) (`Apache-2.0`). |
| **Hadamard Incoherence & Rotated LLMs** | Albert Tseng, Jerry Chee, Qingyao Sun, Volodymyr Kuleshov, Christopher De Sa (**QuIP#**); Saleh Ashkboos et al. (**QuaRot**); Zechun Liu et al. (**SpinQuant**); `turboderp` (**EXL3**) | Tseng et al., *QuIP#* (ICML 2024); Ashkboos et al., *QuaRot* (NeurIPS 2024); Liu et al., *SpinQuant* (ICLR 2025); [`turboderp-org/exllamav3`](https://github.com/turboderp-org/exllamav3). |
| **Hessian-Aware GPTQ & `act_order`** | Elias Frantar, Saleh Ashkboos, Torsten Hoefler, Dan Alistarh (**GPTQ**) | Frantar et al., *"GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers"* (ICLR 2023) — Cholesky lazy-block error feedback in `hi2/encode_v4.py`. |
| **Channel Smoothing & Activation Saliency** | Guangxuan Xiao, Ji Lin, Mickael Seznec, Hao Wu, Julien Demouth, Song Han (**SmoothQuant**); Ji Lin et al. (**AWQ**) | Xiao et al., *SmoothQuant* (ICML 2023); Lin et al., *AWQ* (MLSys 2024) — per-channel `col_scale` outlier migration. |
| **Gaussian Normal-Float Precedent** | Tim Dettmers, Artidoro Pagnoni, Ari Holtzman, Luke Zettlemoyer (**QLoRA / NF4**) | Dettmers et al., *"QLoRA: Efficient Finetuning of Quantized LLMs"* (NeurIPS 2023). |
| **QAD Straight-Through, Step-Size & KL Optimization** | Yoshua Bengio, Nicholas Léonard, Aaron Courville (**STE**); Steven K. Esser et al. (**LSQ**); Geoffrey Hinton, Oriol Vinyals, Jeff Dean (**Knowledge Distillation**) | Bengio et al. (2013); Esser et al., *LSQ* (ICLR 2020); Hinton et al. (2015) — layer-wise, looped-MoE, and `final_kl` recovery (`hi2/qad_v4.py`, `hi2/qad_looped_v4.py`). |
| **Runtime & Ecosystem** | `vllm-project/vllm`, `opengfx1030/vllm-rdna`, Georgi Gerganov (`llama.cpp` / GGUF), Hugging Face (`transformers`, `safetensors`), Alibaba Qwen Team, Inkling-2 | Shipped `gfx1030` serving in [`opengfx1030/vllm-rdna`](https://github.com/opengfx1030/vllm-rdna) (`PR #240`, `PR #242`); GGUF/`llama.cpp` comparison baselines; Qwen2.5/3.5 & Inkling-2-Mini evaluation targets. |

---

## 1. What Changed from v3.2 to v4.0 / v4.1

| Topic | HI2 v3.2 | HI2 v4.0 / v4.1 | Measured Impact (`Qwen3.5-0.8B` / Inkling) |
| --- | --- | --- | --- |
| Rotation | Optional order-16 group Hadamard (`fwht_groups`, `K/16` flags) | **Mandatory `1D FWHT-128`** (`W D_R H_128`, `SEED_COL = 0x12345678`, zero flag array) | Halves worst-case tile kurtosis (`0.296 -> 0.134`), no `unrot_output` needed |
| Block parameters | 8-bit `(lo_u8, step_u8)` per `B ∈ {16,32,64}` + `3×fp16` row constants (`0.25–1.0 bpw` + `48/K`) | **Eliminated** — replaced by **1 `fp16` `row_scale` per row** (`16/K bpw`) | Saves `0.27–1.02 bpw` metadata; removes `blk_params` traffic & decode FMAs |
| Code widths | `2, 4` (opt-in `8`) | **`2, 3, 4`** (`2+1` split sign-magnitude INT3); v4.1 defaults to `(3, 4)` at `>= 3.2 bpw` | **-42.5% KL** (`0.3784 -> 0.2177`) vs CLI-default v3.2 (`normal, r=2`) at `3.50` modeled bpw |
| Codebook | Uniform per-block affine ladder `lo + code * step` | **`gauss_lm` default** (plus optional per-tensor QAD `hi2v4_cb{2,3,4}` in v4.1), or zero-LUT `uniform_sym` | `gauss_lm` beats `uniform_sym` by `-0.124` KL at `3.5` bpw (`0.218` vs `0.342`) |
| Smoothing (`col_scale`) | `smooth = 0.5` default (`16*K` extra bits) | **PTQ default off (`smooth = 0.0`)**; QAD v4.1 optionally trains `col_scale` (`v41_default_options`) | Under `1D FWHT-128` + GPTQ, `s=0.0` beats `s=0.5` (`0.2177` vs `0.2572` KL) |
| `K` divisibility | `K % 64 == 0` | `K % 128 == 0` | Verified 186/186 linear layers on `Qwen3.5-0.8B`, all Inkling experts |
| RDNA2 Execution | Custom affine decode FMAs | **Unified A8 `sdot4` default + A16 `v_dot2` fallback** (`csrc/rocm/hi2_rdna2.cu`, zero spills) | Up to **+28.8% prefill** & **180k ctx** (`1× V620`) vs Stock NVFP4/MXFP8 |

---

## 2. Normative Format Specification

### 2.1 Tensor Shape and Per-Row Widths

For weight matrix $W \in \mathbb{R}^{R \times K}$:
- $K$ **must** be a positive multiple of `TILE = 128`.
- Each row $r \in \{0, \dots, R-1\}$ selects a code width `row_nbits[r]` $\in \{2, 3, 4\}$ (`4`, `8`, or `16` codebook levels).
- In HI2 v4.1 (`hi2 quantize-v4` / `V41Config`), `default_bits_v4(target_bpw)` sets allowed widths to `(3, 4)` when `target_bpw >= 3.2`, or `(2, 3, 4)` below `3.2`.

### 2.2 Transform (`1D FWHT-128`) and Optional Smoothing

Define deterministic Rademacher sign function `pw_sgn`:
```c
sgn(seed, idx) = (((((seed ^ idx) & 0xffffffffu) * 2654435761u) >> 31) & 1u) ? -1 : +1
```
with normative `SEED_COL = 0x12345678` and shard column origin `col_off` (default `0`; set to the global starting column index for column-parallel tensor-parallel shards).

For each `128`-column strip $c \in \{0, 128, \dots, K - 128\}$:
- Let $D_{R,c} = \mathrm{diag}(\mathrm{sgn}(\mathrm{SEED\_COL}, \mathrm{col\_off} + c + j))_{j=0}^{127}$ and $H_{128} = \frac{1}{\sqrt{128}} H_2^{\otimes 7}$ (orthonormal, symmetric, $H_{128}^2 = I$).
- Given optional `fp16` smoothing vector `col_scale` $s \in \mathbb{F}_{16}^K$ (PTQ default `None`, i.e., $s = 1$; optionally trained during QAD v4.1):
  - **Stored weight basis:** $\widetilde{W}_{:, c:c+128} = (W_{:, c:c+128} \cdot s_{c:c+128}) \, D_{R,c} \, H_{128}$.
  - **Runtime activation transform (`rot_activation`):** $\widetilde{x}_{c:c+128} = H_{128} \, D_{R,c} \, (x_{c:c+128} / s_{c:c+128})$.
  - **GEMM output:** $y = \widetilde{x} \widetilde{W}^T = x W^T$ directly in the original output basis — **no post-GEMM `unrot_output`**.

### 2.3 Codebooks (`gauss_lm`, `uniform_sym`, and v4.1 Per-Tensor `cb{2,3,4}`)

Every quantized weight in row $r$ decodes as:
$$w_{\text{stored}}[r, k] = \mathrm{fp16}\!\left(\mathrm{fp32}(\mathrm{row\_scale}[r]) \cdot \mathrm{fp32}(\mathrm{cb}_{b}[\mathrm{code}[r, k]])\right)$$
with one `fp32` multiply and one round-to-nearest-even to `fp16` (exact in `dequantize_stored_v4`). In v4.1, `effective_codebook_fp16(t, nbits)` returns the per-tensor QAD-trained `hi2v4_cb{nbits}` (`fp16[2^nbits]`) if serialized on the tensor, otherwise falling back to the global preset (`gauss_lm` or `uniform_sym`).

#### Normative `gauss_lm` Tables (`fp16`, converged $\mathcal{N}(0, 1)$ Lloyd–Max centroids)

| `nbits` | `fp16` hex bit-patterns (ascending) | Decimal `fp16` values |
| --- | --- | --- |
| `2` | `0xbe0b, 0xb73f, 0x373f, 0x3e0b` | `[-1.510742, -0.452881, 0.452881, 1.510742]` |
| `3` | `0xc04e, 0xbd60, 0xba0c, 0xb3d8, 0x33d8, 0x3a0c, 0x3d60, 0x404e` | `[-2.152344, -1.343750, -0.755859, -0.245117, 0.245117, 0.755859, 1.343750, 2.152344]` |
| `4` | `0xc177, 0xc023, 0xbe78, 0xbd06, 0xbb89, 0xb940, 0xb635, 0xb01b, 0x301b, 0x3635, 0x3940, 0x3b89, 0x3d06, 0x3e78, 0x4023, 0x4177` | `[-2.732422, -2.068359, -1.617188, -1.255859, -0.941895, -0.656250, -0.387939, -0.128296, 0.128296, 0.387939, 0.656250, 0.941895, 1.255859, 1.617188, 2.068359, 2.732422]` |

#### Optional `uniform_sym` Codebook (Zero-LUT Linear Grid)

`cb[i] = fp16((i - (2**nbits - 1) / 2) * delta)` with $\Delta_2 = 0.9957$, $\Delta_3 = 0.5860$, $\Delta_4 = 0.3352$ (`UNIFORM_DELTA`). In an A16 kernel, `step_eff = fp16(row_scale[r] * delta)` can be pre-multiplied once per row so inner-loop dequantization uses pure integer-to-fp16 FMA with zero table lookup.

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

#### Diagram 2: `2+1` Split Sign-Magnitude INT3 Wire Layout

```mermaid
flowchart LR
    LOG["32 Logical 3-bit Codes\nc[0..31] in {0..7}"] --> MAP["Sign-Magnitude Bijection\nc in 0..3 -> sign=1, mag=3-c\nc in 4..7 -> sign=0, mag=c-4"]
    MAP --> W0["w0 (int32): mag[0..15]\n16 x 2-bit LSB-first"]
    MAP --> W1["w1 (int32): mag[16..31]\n16 x 2-bit LSB-first"]
    MAP --> W2["w2 (int32): sign[0..31]\n32 x 1-bit sign mask"]
    W0 --> DEC["RDNA2 Runtime Decode\nv_perm_b32 SGPR LUT + sign apply"]
    W1 --> DEC
    W2 --> DEC
```

On `gfx1030`, symmetric 4-entry `fp16` magnitudes occupy **8 bytes (two `uint32` SGPRs)** for A16 (`v_perm_b32` + `v_xor_b32(..., 0x8000)`), and arbitrary asymmetric QAD-trained 8-entry `int8` codebooks (`hi2v4_cb3`) occupy **four `uint32` SGPRs (`cb3_pack[4]`)** for zero-LDS `v_perm_b32` decode under A8 `sdot4`.

### 2.5 Container Layout, Stacked MoE Schema, and Locked v4.1 Defaults

Flat per-tensor arrays under `<base>.hi2v4_<field>`:

| Tensor / Array | Dtype | Shape / Length | Notes |
| --- | --- | --- | --- |
| `hi2v4_codes` | `int32` | `sum_r (K * row_nbits[r] / 32)` | Concatenated packed row words |
| `hi2v4_code_off` | `int32` | `R + 1` | Word offset per row (`code_off[0] == 0`) |
| `hi2v4_row_scale` | `float16` | `R` | One RMS/QAD scale per output row |
| `hi2v4_row_nbits` | `uint8` | `R` | Values in `{2, 3, 4}` |
| `hi2v4_col_scale` *(opt.)* | `float16` | `K` | Present when `smooth > 0` or `train_col_scale=True` |
| `hi2v4_cb2` *(opt., v4.1)* | `float16` | `4` | Optional QAD-trained 2-bit per-tensor codebook |
| `hi2v4_cb3` *(opt., v4.1)* | `float16` | `8` | Optional QAD-trained 3-bit per-tensor codebook |
| `hi2v4_cb4` *(opt., v4.1)* | `float16` | `16` | Optional QAD-trained 4-bit per-tensor codebook |

**Stacked MoE layout (`build_stack_v4` / `split_stack_v4`):** concatenates `codes`, `row_scale`, and `row_nbits` across `(expert, part)` slices, rebases `code_off`, and adds:
- `hi2v4_part_off` (`int32 [E*P + 1]`): row boundary offsets for every `(expert, part)` slice;
- `hi2v4_col_scale` *(optional)* (`float16 [E, K]`): shared across `parts` within each expert;
- `hi2v4_cb{2,3,4}` *(optional, v4.1)* (`float16 [E*P, 2^nb]`): stacked per-slice QAD codebooks whenever any `(expert, part)` defines custom codebooks.

**Checkpoint `quantization_config` emitted by [`hi2/export_v4.py`](../hi2/export_v4.py) (`config.json`):**
```json
{
  "quant_method": "hi2",
  "format_version": "4.1",
  "spec_version": "4.0",
  "codebook": "gauss_lm",
  "transform": "fwht128_1d",
  "col_seed": 305419896,
  "tile": 128,
  "bits": [3, 4],
  "smooth": 0.0,
  "act_order": true,
  "refine_passes": 2,
  "use_sensitivity": true
}
```
(`305419896 == 0x12345678`; `quant_method: "rdna_hint_flex_v4"` is accepted as a legacy read alias).

**Locked HI2 v4.1 CLI & Config Defaults (`V41Config` & `v41_default_options()`):**

| Parameter | Default Value | Notes |
| --- | --- | --- |
| `codebook` / `bits` | `"gauss_lm"` / `(3, 4)` (`>= 3.2 bpw`), `(2, 3, 4)` (`< 3.2 bpw`) | `default_bits_v4(target_bpw)` |
| `calib_seqs` / `seq_len` | `128` / `2048` (`262,144` tokens) | Mixed-domain default; `hi2 calib` defaults to `540,672` tokens |
| `smooth` / `damp` | `0.0` / `0.01` | PTQ smoothing off; GPTQ damping `0.01` |
| `act_order` / `refine_passes` / `use_sensitivity` | `True` / `2` / `True` | Hessian column order + 2 scale-code passes |
| `qad` / `qad_steps` / `qad_batch` / `qad_val` | `True` / `200` / `4` / `8` | Layer-wise / looped QAD enabled by default |
| `train_codebook` / `train_col_scale` | `True` (`lr=5e-3`) / `True` (`lr=1e-3`) | `v41_default_options()` |
| `final_kl` / `final_code_flips` | `0` / `False` | Final-KL opt-in (`final_kl > 0` for non-MoE / custom) |

#### 2.5.1 Calibration Budget & Mixed-Domain Contract (Normative for v4.1+)

Calibrated HI2 checkpoints MUST satisfy both a **minimum token floor** and a **mixed-domain corpus requirement**:

1. **Refusal of `<= 32k` calibration budgets (fail-closed):**
   - Calibration budgets of **`<= 32,768` (`32k`) tokens are strictly refused** on all conformant runs (`MIN_CALIB_TOKENS_DENSE = 65,536` for dense models; `MIN_CALIB_TOKENS_MOE = 131,072` for routed/fused MoE models; enforced in `resolve_config`, `quantize_and_export_v4`, `quantize_streaming_v4`, `hi2 quantize`, and `hi2 calib`).
   - Rationale from measured 512-expert `Hy4-flash` runs: calibrating at `32,768` tokens (`64 x 512`) left `26,025 / 62,976` (~`41.3%`) expert tensors below `expert_min_tokens = 128`, forcing fallback to weight-only PTQ and leaving rare experts uncalibrated.
2. **Default calibration budget (`256k` PTQ / `528k` mixed corpus):**
   - `RunConfig` / `hi2 quantize` defaults to **`128 x 2048 = 262,144` (`256k`) tokens**, and `hi2 calib` defaults to **`540,672` (`~528k`) tokens** so the same file feeds default PTQ (`262k`) + QAD (`264 x 2048`). High-expert-count MoEs (`>= 256` routed experts) SHOULD use `>= 524,288` (`256 x 2048`) tokens.
3. **Mixed-domain interleaving:**
   - Production calibration corpora MUST interleave **`>= 2` domains** (recommended 4-way mix: documentation/prose, code/terminal, chat/tool-calling, and math/reasoning) prepared with `hi2 calib` so both the PTQ prefix and full-corpus QAD windows observe representative activation distributions.
4. **Smoke-test override & quick/fast modes (`--allow-short-calib`, `fast`, `--no-qad`, data-free):**
   - `--allow-short-calib` (`RunConfig.allow_short_calib = True`) explicitly unlocks short calibration budgets for synthetic CPU unit tests and bring-up smokes only. Any checkpoint written with `allow_short_calib=True` (recorded in `hi2v4_report.json`) is **NOT recommended** and **non-conformant** for production release.
   - Quick/fast quantizer shortcuts — QAD `fast` preset, `--no-qad` PTQ-only, `--qad-mode scales`, and data-free nearest rounding — are likewise **NOT recommended** for production HI2 checkpoints; always use mixed-domain calibration (`>= 256k` tokens) with default/thorough QAD.

### 2.6 Bit Accounting (Modeled vs Actual Serialized Bytes)

| `nbits` | Modeled bpw (`K=1024`) | Actual serialized bpw (`K=1024`, uniform) | Actual serialized bpw (`K=1024`, mixed) | Actual at `K=3584` (mixed) |
| --- | --- | --- | --- | --- |
| `2` | `2.0156` | `2.0234` (`+16` scale + `8` `row_nbits` + `32/R` off) | `2.0547` (`+32` code_off bits/row) | `2.0156` |
| `3` | `3.0156` | `3.0234` | `3.0547` | `3.0156` |
| `4` | `4.0156` | `4.0234` | `4.0547` | `4.0156` |

Explicit container fields add `0.0306` bpw over pure code bits on `Qwen3.5-0.8B` (`3.5404` actual bpw with `cb3/cb4` in Stage 2b), and **`3.5113` bpw** across the 9,216 MoE expert tensors of `Inkling-2-Mini-HI2-3.5bpw`.

---

## 3. Shipped RDNA2 (`gfx1030`) Execution & Recovery Contract

Native GPU kernels for HI2 v4.1 are shipped on `opengfx1030/vllm-rdna` (`rdna_extras`, `PR #240` & `PR #242`, [`csrc/rocm/hi2_rdna2.cu`](https://github.com/opengfx1030/vllm-rdna/blob/rdna_extras/csrc/rocm/hi2_rdna2.cu)) and run directly on unmodified `hi2v4_*` checkpoints via one-time load-time repacking (`vllm/models/inkling2_loop/amd/hi2.py`):

### Diagram 3: Shipped RDNA2 (`gfx1030`) Load-Time Repack & Runtime Execution

```mermaid
flowchart TD
    DISK["On-Disk hi2v4_* Checkpoint\n(uint32 codes, row_scale, cb2/3/4, optional col_scale)"] --> LOAD["Startup Load-Time Repack\n(pack_codebooks_i8 + repack_kfirst_i8_blane)"]
    LOAD --> BUCK["Homogeneous Row Buckets\n(width_off: INT3 then INT4 then INT2, byte-lane interleaved)"]
    XIN["Input Activations x"] --> XFORM["Wave32 Register FWHT-128\n(0 B LDS, 1/col_scale, Knuth pw_sgn)"]
    XFORM --> ACTQ{"VLLM_RDNA2_HI2_ACT_MODE\n(a8 default vs a16 fallback)"}
    ACTQ -->|"a8 (default)"| A8["Per-Token Symmetric INT8 + sdot4 GEMM\n(v_dot4c_i32_i8, 0-LDS INT3 SGPR cb3_pack, 0 B scratch)"]
    ACTQ -->|"a16 (fallback)"| A16["FP16 v_dot2 GEMM\n(v_dot2_f32_f16, v_perm_b32 + XOR sign)"]
    BUCK --> A8
    BUCK --> A16
    A8 --> EPI["Single Hoisted Epilogue Scale Multiply\n(row_scale * act_scale, zero unrot_output)"]
    A16 --> EPI
```

Key architectural guarantees in the shipped `csrc/rocm/hi2_rdna2.cu` runtime:
1. **Unified A8 `sdot4` default + A16 `v_dot2` fallback (`VLLM_RDNA2_HI2_ACT_MODE=a8|a16`):** `pack_codebooks_i8` scales each slice's QAD codebook into signed `int8` SGPR packs (absorbing the codebook factor into per-row `fp32` scales). `a16` uses the exact same checkpoint without re-exporting.
2. **Homogeneous `{3,4,2}`-bit row bucketing:** `repack_kfirst_i8_blane` groups rows into homogeneous bit-width slices with `width_off` + `uint16 row_id` scatter so every CTA executes pure INT3, INT4, or INT2 work with zero mixed-width warp divergence.
3. **Zero-LDS INT3 `v_perm_b32` + Wave32 `FWHT-128`:** Per-slice asymmetric QAD `cb3_pack[4]` lives in SGPRs (`0` LDS, `0` `__syncthreads()`). Glue kernels transform/swiglu activations using vectorized `uint2` half4 loads and branchless Knuth sign XOR.
4. **Zero-spill `.hip_fatbin` across every kernel:** Decode (`T < 32`) runs intra-CTA Split-K (`51–61` VGPRs, `0 B` scratch, fixed reduction order for MTP2/DSpark determinism); prefill (`T >= 32`) runs a unified `dot16` inner loop with a single-buffered 4.5 KiB `int8` LDS A-tile (`183` VGPRs, `0 B` scratch).
5. **Runtime numerical parity (`a16` -> `a8`):** On `BlivionIaG/Inkling-2-Mini-HI2-3.5bpw` (6 document passages, 23,985 tokens), `a16 -> a8` adds **`+0.052%` PPL** (`4.3114 -> 4.3136`), passes **`3/3` passkey needles (`32k`, `64k`, `128k`)**, and produces **`0` starved tokens** / **`0` KFD evictions**.

---

## 4. Measured Evidence and Issue-Backlog Decisions

### 4.1 Real Inkling-2-Mini Expert Tiles (CPU Offline Study)

From [`experiments/results/tfq_concept_study.json`](../experiments/results/tfq_concept_study.json) (30 real `[256, K]` expert slices = 900 `128×128` tiles across NVFP4 layers `0,12,19` and MXFP8 layers `20,23`, hottest + coldest experts):
- **Excess kurtosis (`raw -> had16 -> fwht128_1d -> fwht128_2d`):** mean `0.1117 -> -0.0001 -> -0.0063 -> -0.0014`; worst-case tile `max` `4.7079 -> 0.2958 -> 0.1344 -> 0.1388`.
- **Offline relative Frobenius error (`d=1`) at `3.50` bpw:** HI2 v3.2 `B=64` = `0.2100` (`13.56 dB`); `1D FWHT-128 + row_scale (2b/4b)` = `0.1922` (`14.32 dB`, `+0.76 dB`); `2D FWHT-128 + tile_scale (3b/4b)` = `0.1484` (`16.57 dB`, `+3.01 dB`).
- **24-layer data-free MoE ranking:** `hi2/datafree.py` `energy_only` achieves `0.173` Spearman / `63.1%` top-58% overlap on NVFP4 layers (`0–19`), while `router_only` is uncorrelated (`-0.006`) due to `e_score_correction_bias` — making it a valid `--data-free` fallback when `n_tokens == 0`, not a replacement for routing traces.

### 4.2 End-to-End `Qwen3.5-0.8B` PTQ Quality ([`v4_vs_v32_qwen35_08b.json`](../experiments/results/v4_vs_v32_qwen35_08b.json), [`v32_default_normal_qwen35_08b.json`](../experiments/results/v32_default_normal_qwen35_08b.json))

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
| **`#119`** | Larger transform + data-free + GPTQ in transformed domain? | **Adopted as HI2 v4.0/v4.1** and shipped end-to-end with QAD and native `gfx1030` A8/A16 kernels. |
| **`#121`** | HI2 v5 (`v5-A8` wire packing & `v5-W4A4` shift-scaled `sdot8`)? | **Adopted `v5-A8` as HI2 v5.0** and shipped in `hi2` + `vllm-rdna`; `v5-W4A4` dropped. See [`format-spec-v5.md`](./format-spec-v5.md). |

### 4.4 `Qwen3.5-0.8B` v4.1 Layer-Wise QAD ([`qwen35_08b_v41_stage2b.json`](../experiments/results/qwen35_08b_v41_stage2b.json))

Measured on `Qwen/Qwen3.5-0.8B` (`3.540` actual bpw across `186` linear layers, `56.7%` INT3 / `43.3%` INT4, `300` layer-wise QAD steps across `128 × 1024` tokens with trainable `row_scale`, `cb`, `col_scale`, and norms):

| Held-out Corpus (`fp32` teacher) | PTQ PPL (`ratio`) | PTQ KL (nats) | QAD Layer-Wise PPL (`ratio`) | QAD Layer-Wise KL (nats) | QAD Top-1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `wiki` (`15.744`) | `18.866` (`1.198×`) | `0.1183` | **`18.001` (`1.143×`)** | **`0.0951`** (`-19.6%`) | `83.9%` |
| `mixed` (`7.483`) | `7.985` (`1.067×`) | `0.0686` | **`7.794` (`1.042×`)** | **`0.0457`** (`-33.4%`) | `90.9%` |
| `pydocs` (`6.581`) | `7.348` (`1.117×`) | `0.0974` | **`7.205` (`1.095×`)** | **`0.0786`** (`-19.3%`) | `88.1%` |

### 4.5 Shipped Production Checkpoints & Serving: `Inkling-2-Mini-HI2-3.5bpw`

Published checkpoint: [`BlivionIaG/Inkling-2-Mini-HI2-3.5bpw`](https://huggingface.co/BlivionIaG/Inkling-2-Mini-HI2-3.5bpw) (`14.23 GiB` vs `18.19 GiB` stock; `9,216` MoE expert tensors quantized at **`3.5113` measured bpw**, `51.0%` INT3 / `49.0%` INT4; `200` layerwise QAD steps per layer via `hi2/qad_looped_v4.py`).

- **101-window multi-domain `fp32` evaluation (`2048` tok/window):** pooled **`KL = 0.05319`**, **`95.23%` top-1 agreement**, **`1.0061×` perplexity ratio** (`code` `0.01118`, `multilingual` `0.01772`, `general_chat` `0.03422`, `math_reasoning` `0.03615`, `agentic` `0.16862`).
- **Launch80 BetterBench 0.6.1 on AMD Radeon PRO V620 (`gfx1030`, ROCm 7.14, `opengfx1030/vllm-rdna` `fd1d4417bd`, 20 passes/category, cold cache, `0` KFD evictions) vs Stock NVFP4/MXFP8:**

| Workload | TP=1 Stock | TP=1 HI2 A8 | TP=1 Delta | TP=2 Stock | TP=2 HI2 A8 | TP=2 Delta |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Max Context (`32 GiB` card) | `125k` | **`180k`** | **`+44.0%`** | `760k` | `760k` | equal |
| Weighted Single-Stream Decode (DSpark) | `86.5 tok/s` | **`89.1 tok/s`** | **`+3.0%`** | **`113.5 tok/s`** | `110.4 tok/s` | `-2.7%` |
| Concurrency `c=8` Aggregate Decode | `172.1 tok/s` | **`192.0 tok/s`** | **`+11.6%`** | `271.5 tok/s` | **`287.6 tok/s`** | **`+5.9%`** |
| TTFT (`p50`) | `183 ms` | **`148 ms`** | **`-19.1%`** | `113 ms` | **`104 ms`** | **`-8.0%`** |
| Prefill `8k` (median) | `1,772.4 tok/s` | **`2,282.4 tok/s`** | **`+28.8%`** | `2,815.6 tok/s` | **`3,161.1 tok/s`** | **`+12.3%`** |
| Prefill `64k` (median) | `1,523.1 tok/s` | **`1,848.9 tok/s`** | **`+21.4%`** | `2,467.3 tok/s` | **`2,727.3 tok/s`** | **`+10.5%`** |
