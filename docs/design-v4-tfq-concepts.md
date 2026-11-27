# HI2-v4 Concept Study: TFQ-Inspired Metadata Elimination and Data-Free Ranking on RDNA2 (gfx1030)

**Status:** Experimental design note (CPU offline study complete; see [`format-spec-v4.md`](./format-spec-v4.md) for the v4.0 format specification and end-to-end `Qwen3.5-0.8B` PPL/KLD measurements).  
**Related:** [`BlivionIaG/hi2#119`](https://github.com/BlivionIaG/hi2/issues/119) · [`hi2/transform.py`](../hi2/transform.py) · [`hi2/datafree.py`](../hi2/datafree.py) · [`experiments/tfq_concept_study.py`](../experiments/tfq_concept_study.py) · [`experiments/results/tfq_concept_study.json`](../experiments/results/tfq_concept_study.json)

## Credits and Attribution

This work explicitly credits **Ash (`ashhart`)** and **[`ashhart/TFQ`](https://github.com/ashhart/TFQ)** (Apache-2.0) for the specific concepts adapted here:
- Deterministic `128`-wide randomized Walsh–Hadamard transform with Knuth multiplicative-hash signs (`pw_sgn`, `SEED_COL = 0x12345678`, `SEED_ROW = 0x9E3779B9`) and global index offsets for TP shard invariance;
- Coarse-scale metadata elimination following `FWHT-128` Gaussianization;
- Wave32 zero-LDS butterfly mapping (`pw_fwht128_simd4`);
- Data-free MoE expert scoring (`0.5·z(router L2) + 0.5·z(scale energy)` from `src/converters/moe_heat_rank.hpp`).

---

## 1. Scope and Non-Goals

This note evaluates concepts borrowed from [`ashhart/TFQ`](https://github.com/ashhart/TFQ) (Apache-2.0) for improving HI2 on **AMD Radeon PRO V620 (`gfx1030`, RDNA2)**, following [`BlivionIaG/hi2#119`](https://github.com/BlivionIaG/hi2/issues/119).

**Explicitly NOT a TFQ port.** We do **not** adopt:
- TFQ's 16 KiB `pw_v3_tables.bin` 2D vector codebook (`lut3`/`lut4`/`lut5`) or 64-entry affine coset state machine;
- TFQ's beam-search / Viterbi encoder;
- TFQ's `.tffpw` container (`TFPN`/`TFPW`/`TFP4`); or
- TFQ's HIP kernels (`src/kernels/hip/tfq3_hip.h`, which are source-only and unverified on `gfx1030`).

Instead, we test two hardware-aware questions for `gfx1030`:
1. **Metadata elimination & transform scaling:** If we replace HI2's order-16 group Hadamard (`fwht_groups`) and per-block 8-bit affine `(lo, step)` ladder (`B = 16/32/64`) with a larger randomized `128`-wide Fast Walsh–Hadamard Transform (`2D FWHT-128` or `1D FWHT-128`) and a single `fp16` RMS scale per tile (or row), does the `0.25–1.00 bpw` metadata saving buy back the fidelity lost by dropping the affine ladder?
2. **Data-free MoE expert ranking:** How well does TFQ's data-free `0.5 · z(router L2) + 0.5 · z(scale energy)` ranker predict calibrated routing load and calibrated bit allocation across all 24 layers of Inkling-2-Mini?

---

## 2. Executive Verdict

> **Caveat (offline proxy):** All reconstruction numbers in §§3–4 measure **offline weight Frobenius error** (`||W_hat - W||_F / ||W||_F`) without calibration activations, smoothing (`col_scale`), or GPTQ error compensation. Because GPTQ and per-channel smoothing interact strongly with rotations ([`docs/design-notes.md`](./design-notes.md) §2), these numbers decide whether a format experiment is worth running — they do **not** replace an end-to-end KLD / tool-calling measurement on a real model.

1. **Metadata elimination wins decisively at every matched bit budget `≤ 4.00 bpw`:**
   - **At `3.50 bpw` (Inkling-2-Mini target), keeping only INT2 + INT4 codes:** replacing `(B=64)` affine parameters (`0.25 bpw` block tax + `48/K` row constants) with `2D FWHT-128` + 1 `fp16` scale per `128×128` tile (`0.001 bpw`) raises the INT4 weight share from **`61.1 %` to `74.9 %`**, cutting relative Frobenius error from **`0.2100` (`13.56 dB`) to `0.1911` (`14.37 dB`, `+0.81 dB` / `-9.0 %` error)**.
   - **With `1D FWHT-128` + 1 `fp16` scale per row (`0.009 bpw` avg):** relative Frobenius error is **`0.1922` (`14.32 dB`, `+0.76 dB` vs HI2 v3.2)** — nearly identical to 2D tile-scale while **eliminating `unrot_output` entirely** after the GEMM.
   - **At `~3.00–3.03 bpw`:** HI2 v3.2 INT2 at `B=16` pays `1.00 bpw` of metadata (`3.028 bpw`, `11.87 dB`), whereas `2D FWHT-128` + 3-bit Lloyd–Max (`3.001 bpw`) reaches **`14.62 dB` (`+2.75 dB`, `-27.1 %` error)** — and even a **zero-LUT** 3-bit symmetric uniform grid reaches **`14.27 dB` (`+2.40 dB`)**. Even without 3-bit codes (`50% 2b / 50% 4b`), `2D FWHT-128` (`11.98 dB`) matches HI2 v3.2 `(2, B=16)` with zero block-parameter unpacks.
   - **At `4.00 bpw`:** `2D FWHT-128` + 4-bit Lloyd–Max (`4.001 bpw`) reaches **`0.0974` (`20.23 dB`)** vs HI2 v3.2 mixed `B=64` (`0.1415`, `16.99 dB`, **`+3.24 dB`**). Unconstrained HI2 v3.2 pure `(4, B=64)` only reaches `21.75 dB` by spending `4.278 bpw` (`+0.277 bpw` metadata tax).
   - **Coarser affine block `B=128` (zero format redesign beyond block size):** moving `B=64 -> B=128` with `1D` or `2D FWHT-128` improves `3.50 bpw` (`+0.17 dB`) and `4.00 bpw` (`+0.90 dB`) cleanly.
2. **Data-free MoE expert ranking (`hi2/datafree.py`) is a valid cold fallback, not a replacement for calibrated routing traces:**
   - Across all 24 Inkling-2-Mini layers (128 experts/layer), TFQ's `0.5/0.5` score gives weak Spearman correlation with calibrated `n_tokens` (`0.0764` mean) and `bpw` (`0.0792` mean), and `60.2 %` top-58 % overlap (vs `58.0 %` random).
   - Because Inkling-2-Mini uses auxiliary-loss-free load balancing (`mlp.gate.bias` / `e_score_correction_bias`), router L2 norm alone is uncorrelated (`-0.0056` Spearman). Weight `scale_energy` alone carries most of the signal (`0.1733` Spearman and `63.1 %` top-58 % overlap on the 20 NVFP4 layers, up to `0.381` / `74.3 %`).

---

## 3. Experimental Setup (Real Inkling-2-Mini Tiles, CPU)

Source checkpoint: `/home/chenco_adm/hfcache/inkling2-mini` (read via `hi2.inkling_source.InklingSource`, float32).  
Reference report: `/home/chenco_adm/w4a8_runs/inkling-hi2/stage4/runs/bpw3.5/hi2_report.json`.

- **Part A selection:** 5 layers spanning both source formats — layers `0, 12, 19` (NVFP4) and `20, 23` (MXFP8) — taking the hottest and coldest expert per layer by `n_tokens` (`(0: 18/39, 12: 12/118, 19: 16/57, 20: 105/33, 23: 88/62)`), across `gate_proj` (`K=2304`), `up_proj` (`K=2304`), and `down_proj` (`K=1152`) = **30 slices** of `[256, K]` (**900** real `128×128` tiles).
- **Orthogonality sanity check:** `unrot_output(rot_activation(x) @ rot_2d(W).T)` and `rot_activation(x) @ rot_1d(W).T` matched `x @ W.T` to relative max diff `1.44e-7` (fp32 input weights).
- **Scale & parameter fidelity:** `encode_rows` uses HI2's exact 8-bit parameter quantization + fp16 `decode_params` + `ladder_dequantize` (`effort="normal"`, `d=1`). All per-tile and per-row Gaussian scales (`tile_lm`, `tile_unisym`, `row_lm`, `strip128_lm`) are rounded to **`torch.float16`** before quantizing/dequantizing.
- **Lloyd–Max fix:** [`hi2/transform.py`](../hi2/transform.py) `gauss_levels(bits)` was updated from equiprobable bucket means to converged MSE-optimal Lloyd–Max centroids (`±1.5104, ±0.4528` at 2-bit; `±2.7326` outer at 4-bit), which improves 2-bit Gaussian MSE from `~0.140` to `< 0.125` and 4-bit from `~0.017` to `< 0.011`.

---

## 4. Measured Results

### 4.1 Excess Kurtosis Collapse (900 Tiles of `128×128`)

| Transform | All mean | All median | All p95 | All max | NVFP4 max | MXFP8 max |
|---|---:|---:|---:|---:|---:|---:|
| `raw` | `0.1117` | `0.0971` | `0.2093` | `4.7079` | `0.2714` | `4.7079` |
| `had16` (HI2 v3.2) | `-0.0001` | `-0.0022` | `0.0625` | `0.2958` | `0.1055` | `0.2958` |
| `fwht128_1d` (`W D_R H`) | `-0.0063` | `-0.0074` | `0.0586` | `0.1344` | `0.1344` | `0.1274` |
| `fwht128_2d` (`H D_L W D_R H`) | `-0.0014` | `-0.0008` | `0.0531` | `0.1388` | `0.1159` | `0.1388` |

Inkling-2-Mini's source weights are already pre-quantized (NVFP4/MXFP8), so mean raw kurtosis is low (`0.11`), with rare heavy-tailed MXFP8 tiles up to `4.71` (`gate_proj`). Order-16 Hadamard leaves worst-case tile kurtosis at `0.296`, while both 1D and 2D FWHT-128 halve the worst-case tail to `~0.134–0.139` and tighten p95 from `0.0625` to `0.0531` (2D).

### 4.2 Exact BPW Arithmetic

Let `R, K` be tensor dimensions (`K ∈ {1152, 2304}` for Inkling experts), `B` the block size along `K`, and `TILE = 128`:

| Scheme | Scale / parameter metadata | Exact effective bpw | `K=1152` | `K=2304` |
|---|---|---|---:|---:|
| HI2 v3.2 (`B=16`) | `2×8b` / 16 + `3×16b` / row | `nbits + 1.0 + 48/K` | `nbits + 1.042` | `nbits + 1.021` |
| HI2 v3.2 (`B=32`) | `2×8b` / 32 + `3×16b` / row | `nbits + 0.5 + 48/K` | `nbits + 0.542` | `nbits + 0.521` |
| HI2 v3.2 (`B=64`, prod) | `2×8b` / 64 + `3×16b` / row | `nbits + 0.25 + 48/K` | `nbits + 0.292` | `nbits + 0.271` |
| HI2 affine (`B=128`) | `2×8b` / 128 + `3×16b` / row | `nbits + 0.125 + 48/K` | `nbits + 0.167` | `nbits + 0.146` |
| `1D FWHT-128` + strip-128 σ | `1×fp16` / 128 along `K` | `nbits + 0.125` | `nbits + 0.125` | `nbits + 0.125` |
| `1D FWHT-128` + row σ | `1×fp16` / row | `nbits + 16/K` | `nbits + 0.0139` | `nbits + 0.0069` |
| `2D FWHT-128` + tile σ | `1×fp16` / `128×128` tile | `nbits + 16/16384` | `nbits + 0.0010` | `nbits + 0.0010` |

Mixed-width rows add `+1/K` (`0.0004–0.0009 bpw`); mixed-width tiles add `+1/16384` (`0.00006 bpw`).

### 4.3 Matched-BPW Reconstruction (Global `||W_hat - W||_F / ||W||_F` Across 30 Slices)

#### At `~3.00–3.03 bpw`
| Scheme | Mean bpw | Mix (`f_hi`) | Global rel Frob | Global SNR | vs HI2 v3.2 |
|---|---:|---:|---:|---:|---:|
| HI2 v3.2 `(2, B=16)` | `3.0278` | — | `0.25492` | `11.87 dB` | baseline |
| `2D FWHT-128` + affine `(2, B=16)` | `3.0278` | — | `0.25516` | `11.86 dB` | `-0.01 dB` |
| `2D FWHT-128` + tile LM (2b/4b) | `3.0010` | `0.500` | `0.25191` | `11.98 dB` | `+0.11 dB` |
| `2D FWHT-128` + tile Uniform (3b, no LUT) | `3.0010` | — | `0.19343` | `14.27 dB` | **`+2.40 dB`** |
| `2D FWHT-128` + tile LM (3b) | `3.0010` | — | `0.18584` | `14.62 dB` | `+2.75 dB` |
| `2D FWHT-128` + tile LM + polish (3b) | `3.0010` | — | `0.18582` | `14.62 dB` | **`+2.75 dB`** |
| `1D FWHT-128` + row LM (3b) | `3.0093` | — | **`0.18564`** | **`14.63 dB`** | **`+2.76 dB`** |

#### At `3.50 bpw` (Inkling-2-Mini Production Target)
| Scheme | Mean bpw | Mix (`f_hi`) | Global rel Frob | Global SNR | vs HI2 v3.2 |
|---|---:|---:|---:|---:|---:|
| HI2 v3.2 `(2, B=64) / (4, B=64)` | `3.5000` | `0.611` | `0.20999` | `13.56 dB` | baseline |
| `2D FWHT-128` + affine `B=64` (2b/4b) | `3.5000` | `0.611` | `0.20994` | `13.56 dB` | `+0.00 dB` |
| `1D FWHT-128` + strip-128 LM (2b/4b) | `3.5000` | `0.687` | `0.20646` | `13.70 dB` | `+0.14 dB` |
| `2D FWHT-128` + affine `B=128` (2b/4b) | `3.5000` | `0.673` | `0.20593` | `13.73 dB` | `+0.17 dB` |
| `1D FWHT-128` + affine `B=128` (2b/4b) | `3.5000` | `0.673` | `0.20581` | `13.73 dB` | `+0.17 dB` |
| `1D FWHT-128` + row LM (2b/4b) | `3.5000` | `0.745` | `0.19224` | `14.32 dB` | **`+0.76 dB`** |
| `2D FWHT-128` + tile LM + polish (2b/4b) | `3.5000` | `0.749` | `0.19113` | `14.37 dB` | **`+0.81 dB`** |
| `2D FWHT-128` + tile Uniform (3b/4b, no LUT) | `3.5010` | `0.500` | `0.15645` | `16.11 dB` | **`+2.55 dB`** |
| `2D FWHT-128` + tile LM + polish (3b/4b) | `3.5010` | `0.500` | **`0.14837`** | **`16.57 dB`** | **`+3.01 dB`** |

#### At `4.00 bpw` and `4.28 vs 4.00 bpw`
| Scheme | Mean bpw | Mix (`f_hi`) | Global rel Frob | Global SNR | vs HI2 4.00 bpw |
|---|---:|---:|---:|---:|---:|
| HI2 v3.2 `(2, B=64) / (4, B=64)` | `4.0010` | `0.861` | `0.14149` | `16.99 dB` | baseline |
| `2D FWHT-128` + affine `B=128` (2b/4b) | `4.0010` | `0.924` | `0.12754` | `17.89 dB` | `+0.90 dB` |
| `1D FWHT-128` + affine `B=128` (2b/4b) | `4.0010` | `0.924` | `0.12747` | `17.89 dB` | `+0.90 dB` |
| `2D FWHT-128` + tile Uniform (4b, no LUT) | `4.0010` | — | `0.10740` | `19.38 dB` | `+2.39 dB` |
| `2D FWHT-128` + tile LM (4b) | `4.0010` | — | `0.09745` | `20.22 dB` | `+3.23 dB` |
| `2D FWHT-128` + tile LM + polish (4b) | `4.0010` | — | `0.09744` | `20.23 dB` | **`+3.24 dB`** |
| `1D FWHT-128` + row LM (4b) | `4.0093` | — | **`0.09736`** | **`20.23 dB`** | **`+3.24 dB`** |
| *Ref:* HI2 v3.2 pure `(4, B=64)` | `4.2778` | — | `0.08180` | `21.75 dB` | (`+0.277 bpw` heavier) |

**Three key takeaways from §4.3:**
1. **1-step scale polishing (`polish_scale=True`)** changes SNR by `≤ 0.01 dB` because 16,384 entries per `128×128` tile already converge closely to unit variance after `2D FWHT-128`.
2. **Symmetric uniform grid (`tile_unisym`) vs Lloyd–Max (`tile_lm`)**: Lloyd–Max gains `+0.35 dB` at 3-bit (`14.62 vs 14.27 dB`) and `+0.85 dB` at 4-bit (`20.23 vs 19.38 dB`), and only `+0.05 dB` at 2-bit (`9.30 vs 9.25 dB`). Both still beat HI2 v3.2 by `> 2.3 dB` at 3.0 and 4.0 bpw.
3. **`1D FWHT-128 + per-row fp16 scale` matches `2D FWHT-128 + per-tile fp16 scale`** (`14.32` vs `14.37 dB` at 3.50 bpw; `20.23` vs `20.23 dB` at 4.00 bpw) at a cost of only `+0.0083 bpw` on Inkling (`16/K`), while **saving the entire `unrot_output` pass**!

### 4.4 Data-Free MoE Expert Ranking Across All 24 Inkling-2-Mini Layers

Measured against calibrated `n_tokens` and per-expert mean `bpw` from `bpw3.5/hi2_report.json` (`E = 128`, `int4_fraction = 0.58`, random overlap baseline `0.5800`):

| Subset | Signal | Spearman (`n_tokens`) | Spearman (`bpw`) | Top-58% overlap (`n_tokens`) | Top-58% overlap (`bpw`) |
|---|---|---:|---:|---:|---:|
| All 24 layers | `combined (0.5/0.5)` | `0.0764` (med `0.104`) | `0.0792` (med `0.089`) | `0.6014` | `0.6019` |
| All 24 layers | `router_only` | `-0.0056` | `0.0023` | `0.5771` | `0.5783` |
| All 24 layers | `energy_only` | **`0.1395`** (med `0.146`) | **`0.1377`** (med `0.146`) | **`0.6256`** | **`0.6256`** |
| NVFP4 (L0–19) | `router_only` | `-0.0232` | `-0.0170` | `0.5689` | `0.5703` |
| NVFP4 (L0–19) | `energy_only` | **`0.1733`** (max `0.381`) | **`0.1697`** (max `0.352`) | **`0.6311`** (max `0.743`) | **`0.6304`** (max `0.743`) |
| MXFP8 (L20–23) | `router_only` | `0.0824` | `0.0987` | `0.6182` | `0.6182` |
| MXFP8 (L20–23) | `energy_only` | `-0.0296` | `-0.0221` | `0.5980` | `0.6014` |

**Diagnosis:** Inkling-2-Mini's router includes `e_score_correction_bias` (auxiliary-loss-free balancing), which decouples router row L2 norms from routed token frequency. NVFP4 per-block E4M3 scales preserve meaningful expert-energy differences (`+5.1 pp` over random), whereas MXFP8 UE8M0 power-of-2 scales do not. Therefore `hi2/datafree.py` should back `--data-free` runs and replace the uniform `1/E` fallback in `hi2.moe.expert_weights` when `n_tokens == 0`, but calibrated runs must keep trace-based `n_tokens`.

---

## 5. V620 (`gfx1030`) Kernel-Cost & Hardware Analysis

### 5.1 Architecture Bounds
- **No matrix cores, no native BF16 dot:** `gfx1030` executes FP16 inner products via `v_dot2_f32_f16` / `__hfma2` in **wave32** mode. Decode is strictly memory-bandwidth and VGPR/occupancy bound.
- **8-HQD concurrency tax:** RDNA2 exposes 8 hardware queue descriptors per GPU. Adding standalone elementwise kernel launches before or after every projection creates launch/barrier overhead at concurrency; any `FWHT-128` transform must be **fused** into the GEMM prologue/epilogue or shared across projections (`q/k/v`, `gate/up`).

### 5.2 Wave32 `FWHT-128` Mapping (Zero LDS)
A 128-wide butterfly maps natively onto one RDNA2 wavefront (32 lanes × 4 values/lane = 128 elements):
- Stages 1–5 (strides `1, 2, 4, 8, 16`): 5 `__shfl_xor(..., d, 32)` exchanges across lanes, each lane updating its 4 values in registers.
- Stages 6–7 (strides `32, 64`): local 4-element butterfly in registers (`a0±a1`, `b0±b1`) + single multiply by `1/sqrt(128) = 0.08838835`.
- **LDS used: 0 bytes.** No bank conflicts, no `__syncthreads()` barrier across waves.

### 5.3 Critical Asymmetry: `1D FWHT-128` vs `2D FWHT-128` in SwiGLU MoE
- **`2D FWHT-128`** rotates both input (`rot_activation` = `H D_R`) and output (`unrot_output` = `D_L H`). For `gate_proj` and `up_proj`, **SwiGLU sits immediately after the GEMM**, so `unrot_output` **cannot** be fused into the next layer's input — it must run in the `gate_proj`/`up_proj` GEMM epilogue (or a separate pass before SwiGLU, incurring LDS/register staging across 128 output channels per tile).
- **`1D FWHT-128` (`W D_R H` + per-row `fp16` `sigma`)** requires **zero `unrot_output`**: `gate_proj` and `up_proj` share a **single** fused `rot_activation(x)` input transform, emit standard unrotated outputs straight into SwiGLU, and `down_proj` applies one `rot_activation(act)` before its GEMM. Since §4.3 shows `1D FWHT-128 + row_lm` matches `2D FWHT-128 + tile_lm` within `0.05 dB` (`14.32` vs `14.37 dB` at 3.50 bpw; `20.23` vs `20.23 dB` at 4.00 bpw), **`1D FWHT-128` is the leading V620 candidate** if `B=128` or row-scale metadata elimination holds up under GPTQ + KLD.

### 5.4 Inner-Loop Decode: VGPRs, Instructions, and Codebook Cost
In HI2 v3.2, every 64-element block in the inner K-loop must:
1. Load `(lo_u8, step_u8)` from `blk_params`;
2. Multiply/FMA against per-row `(lo_min, lo_scale, step_scale)` (`decode_params`);
3. Compute `lo + code * step` per weight (`v_fma_f16` / `__hfma2`).

Dropping per-block `(lo_u8, step_u8)` eliminates `blk_params` memory traffic (`-0.25` to `-1.00 bpw`), removes 2 VGPRs/block of parameter state plus `decode_params` FMAs from the hot loop, and replaces the inner decode with:
- **Option A — Symmetric uniform grid (`tile_unisym` / `row_unisym`):** `w = (code - mid) * step_eff` (where `step_eff = fp16(sigma * delta)` is hoisted outside the inner K-loop!). Zero LUT, pure `v_dot2_f32_f16` / FMA, costing only `0.05–0.85 dB` vs Lloyd–Max.
- **Option B — Scalar Gaussian Lloyd–Max LUT (`gauss_levels`):** 4 entries (INT2) or 16 entries (INT4) fit directly in SGPRs / inline constants (or `v_perm` / small register mux), **zero LDS**, with `sigma` multiplied once per row (or per tile) outside the 16-weight accumulation chunk.
- **Option C — Coarser affine `B=128`:** Keeps the existing HI2 v3.2 kernel structure unchanged (`lo_u8, step_u8` once per 128 columns instead of 64), halving parameter loads and yielding `+0.17 dB` (3.50 bpw) to `+0.90 dB` (4.00 bpw) offline.

### 5.5 Bit-Exactness for MTP2 Verify-vs-Draft
Inkling-2-Mini runs with MTP2 speculative verification, which requires deterministic reduction order across batch/token shapes. Any HI2-v4 MoE kernel must accumulate expert outputs in a **fixed deterministic order** (avoiding order-dependent CAS/float atomic adds in the MoE epilogue, using deterministic split-K/row-tile reduction like `tfq3`'s fixed split order).

---

## 6. Recommended Next Implementation Steps (Mapped to `BlivionIaG/hi2#119`)

1. **Test `1D FWHT-128` + GPTQ/smoothing on a 4B model (`hi2#119` Ideas 1 & 6):** Measure real activation-weighted KLD at `3.50 bpw` comparing (a) HI2 v3.2 (`had16`, `B=64`, smooth `0.5`, GPTQ), (b) `1D FWHT-128` + `B=128` affine + GPTQ, and (c) `1D FWHT-128` + per-row `fp16` RMS scale + Lloyd–Max (`2b/4b`) + GPTQ. This tests whether smoothing + GPTQ still favours `had16` or whether `FWHT-128` wins end-to-end KLD too.
2. **Add a clean `--data-free` MoE path (`hi2#119` Ideas 2 & 3):** Wire `hi2.datafree` into `hi2.moe.expert_weights` as the `n_tokens == 0` / data-free fallback (preferring `energy_only` or configurable weight when router bias decouples norm from load) plus `rot_1d` + row-scale nearest encoding for fast multi-minute data-free checkpoints.
3. **Evaluate a native 3-bit path only if KLD justifies a new kernel (`hi2#119` Idea 4):** At `3.0–3.5 bpw`, 3-bit (`+2.4` to `+3.0 dB` over `2b/4b`) is the single largest fidelity jump, but requires a new unpacker (`10` codes per 32-bit word or `3×128` bitplanes) on `gfx1030`. Defer until step 1 confirms whether `2b/4b` metadata elimination already closes most of the KLD gap.
