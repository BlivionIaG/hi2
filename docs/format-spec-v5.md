# HadamardINT2-INT8/FP16 v5.0 (`hi2v5`) — Normative Specification

> **Status (`format_version: "5.0"`, `hi2v5_*` schema): Quantizer, Wire Container, Conformance Verifier (`hi2 verify-spec`), SHA-256 Manifest, and native serving (`vllm-rdna` `#265`/`#268`) IMPLEMENTED.**
>
> **`hi2 quantize` still defaults to legacy `HI2 v4.1`** ([`format-spec-v4.md`](./format-spec-v4.md), `quant_method: "hi2"`, tensor prefix `hi2v4_*`); select v5.0 with `--format-version 5.0`. Existing `HI2 v4.1` checkpoints also execute in `A8 pertok` (`v_dot4c_i32_i8` / `sdot4`) mode at serving time via load-time wire repack and `int8` codebook quantization without re-quantizing weights.

| Property | Scope |
|---|---|
| **Status** | **Implemented in `hi2` (`--format-version 5.0`) and `vllm-rdna` (`--quantization hi2`)** |
| **CLI default** | [`HI2 v4.1`](./format-spec-v4.md) (`hi2v4_*`, `quant_method: "hi2"`) — legacy; pass `--format-version 5.0` for the current format |
| Primary target | AMD RDNA2 (`gfx1030` `v_dot4c_i32_i8` + `v_dot2_f32_f16` fallback) and RDNA3 (`gfx1100` `WMMA-INT8` / `v_dot4_i32_iu8`). |
| Compatibility | Major format bump (`"format_version": "5.0"`, `hi2v5_*` tensors). Not backwards-compatible on disk with `hi2v4_*` (replaces `2+1` INT3, LSB INT2/INT4, per-row `row_nbits`/`code_off`, and `fp16`-only codebooks with integer-native block layouts). Existing `v4.1` checkpoints can run `A8 pertok` via load-time repack without re-quantizing weights. |
| Scope | Linear weight matrices (`K % rot_in == 0`, `rot_in ∈ {128, 256, 512}`, partitioned into `R_GROUP = 64` blocks at `2/3/4/8` bits, plus optional shared `rot_out = 128` on `w2`/`o_proj`) AND optional unrotated row lookup tables (`int8row` / `packedrow` for embeddings & PLE/engram tables). Activation handling defines both default **A8 (`pertok_sym_int8`)** and exact **A16 (`fp16`)** fallback paths. KV cache is out of scope. |
| Dropped / Next | **`v5-W4A4` (`sdot8`) is DROPPED** (regressed decode and quality). **`HI2 v6.0`**: 16×16 tiles, `u24_trellis` 33-codec vector quantization (1.5–8.0 bpw), `plain6`/`plain7`/`plain8`, per-row `row_scale`; native `vllm-rdna` runtime (`#270`) and `Qwen4-35B-A3B-HI2-v6-4bpw` published; `hi2` quantizer implemented (`--format-version 6.0`; `#112`, `#108`). |

---

## 1. Design Motivation & Measured `gfx1030` Evidence

HI2 v4.0/v4.1 was engineered around `fp16` `v_dot2_f32_f16` (A16), which sustains `37.83 TOP/s` on V620 (`gfx1030`), vs `64.33 TOP/s` on `v_dot4c_i32_i8` (A8 `sdot4`) and `131.09 TOP/s` on `v_dot8c_i32_i4` (A4 `sdot8`). Focusing `v5.0` strictly on **`v5-A8` (`sdot4` / `WMMA-INT8`)** reflects four experimental findings:

1. **`A8 pertok` (`sdot4`) matches `A16` quality at `3.5 bpw` with zero re-quantization:**
   After `1D FWHT-128`, symmetric per-token `int8` activation quantization (`~42.5 dB` SQNR) sits far below the `3.5 bpw` weight quantization noise floor (`~14–16 dB`). Across 24 stratified held-out MoE windows + 12-prompt × 64-token greedy rollouts on a `3.5 bpw` v4.1 LW-QAD checkpoint:
   - `a16_v41`: `KL = 0.0470`, `Top-1 = 95.20%`, `Agentic KL = 0.1042`
   - `A8 pertok` (full prefill + decode): `KL = 0.0466` (`-0.8%`), `Top-1 = 95.18%`, `Agentic KL = 0.1038`, **`69.3%` greedy rollout match (`5/12` exact, `mean_fd = 43.2`)** — outperforming even mixed `A8 prefill / A16 decode` (`61.5%`, `mean_fd = 37.3`) because prefill and decode numerics remain uniform.
   - `A8 t128` (per-128-tile activation flush): worse on both quality (`KL = 0.0477`, `3/12` exact rollouts, `mean_fd = 33.0`) and decode/prefill speed (`0.41–0.90x` vs A16 in decode because flushing every 128 elements breaks the `int32` accumulation chain).

2. **`A8 pertok` + zero-LDS byte-lane packing beats both `A16` and stock `NVFP4` across live serving concurrency:**
   Measured on a single V620 (`gfx1030`, TP=1, `publish-Inkling-2-Mini-HI2-3.5bpw`):
   - **Layer-0 cold-cache MoE (`us`):**
     - `T=1`: A8 `152.0 us` vs A16 `150.2 us` (GEMMs `w13` `75.0 vs 92.0 us`, `w2` `42.9 vs 60.3 us`)
     - `T=8`: A8 `558.1 us` vs A16 `577.4 us` (`1.03x`)
     - `T=16`: A8 `837.5 us` vs A16 `952.6 us` (`1.14x`)
     - `T=32`: A8 `1144.8 us` vs A16 `1359.2 us` (`1.19x`)
     - `T=128`: A8 **`1482.8 us`** vs A16 `2010.9 us` (**`1.36x`**, faster than stock `NVFP4` `1566.7 us`)
     - `T=1024`: A8 `6986.4 us` vs A16 `8465.4 us` (`1.21x`)
   - **Live TP=1 HTTP serving (`qual_bench`):**
     - `c=1`: `57.21 tok/s` (`17.48 ms` ITL, `116.86 ms` TTFT) vs A16 `56.09 tok/s`
     - `c=2`: **`93.95 agg / 50.21 stream tok/s`** (`185.61 ms` TTFT) — beats both A16 (`89.70`) and stock (`91.87`)
     - `c=4`: **`155.67 agg / 41.78 stream tok/s`** (`240.67 ms` TTFT) — beats both A16 (`144.39`) and stock (`152.27`)
     - `c=8`: **`238.96 agg tok/s`** (`+13.1%` over A16 `211.37`)
     - `3094`-tok prefill: **`1845.74 tok/s`** (`+13.6%` over A16 `1625.01`)

3. **Why `v5.0` drops `v4.1`'s `fp16`-specific layout and adds `plain8` / row tables / wider rotations:**
   - `v4.1` stored `2+1` INT3 + contiguous INT4 + per-row arbitrary `row_nbits[R]` / `code_off[R+1]`. Serving `v4.1` via `A8` required load-time bit re-interleaving, row permutation sorting, `K`-major bucket transposition, and padding metadata (`width_off`, `bucket_off`, `row_id`).
   - Making **sign-magnitude byte-lane-interleaved packing**, **signed `int8` codebooks**, and **block-row uniform bit-widths (`R_GROUP = 64`, `{2, 3, 4, 8}` bits)** first-class in `v5.0` removes load-time repacking overhead, eliminates `code_off[R+1]` and `row_id` scatter in the epilogue, gives **0-LDS `v_perm_b32` unpacking for BOTH `int8` (`sdot4`) AND exact `fp16` (`v_dot2`)**, and lets ultra-sensitive layers run at **`plain8` (`8-bit`, zero unpack ops)** while embeddings and cold lookup tables compress cleanly via **`int8row` / `packedrow`**.

4. **Why `W4A4` (`sdot8`) is dropped (`#121`):**
   - Naive `4.0 bpw` W4A4 `sdot8` regresses decode vs both `A8 pertok` and `A16` (`0.52–0.87x` for `M_e=4..16`) while degrading MSE-PTQ KL by `+43%` to `+67%` and collapsing `w2` math rollouts (`mean_fd = 8.2`). Rather than trading prefill/decode balance or model quality for `sdot8`, HI2 focuses strictly on **`v5-A8` (`sdot4` / `WMMA-INT8`)** plus zero-prefill-cost quantizer quality & determinism improvements.

---

## 2. Normative Format Specification (`v5.0`, Current)

### 2.1 Tensor Geometry & Block-Row Allocation (`R_GROUP = 64`)

For logical weight matrix $W \in \mathbb{R}^{R \times K}$:
- **$K$ divisibility:** $K$ **must** be a positive multiple of the selected input rotation block size `rot_in ∈ {128, 256, 512}` (default `128`), and every tensor-parallel shard (`K / TP`) **must** remain a multiple of `rot_in`.
- **Block-row uniform bit-widths (`{2, 3, 4, 8}`):** Output rows are grouped into contiguous `R_GROUP = 64` row blocks (`G_R = ceil(R / 64)` blocks; global sensitivity allocation selects `group_nbits[g] ∈ {2, 3, 4, 8}` per 64-row block, or `8`-bit `plain8` per sensitive linear projection).
  - **`plain8` (`nbits = 8`):** Restores HI2 v3.2's opt-in INT8 tier in zero-unpack `FWHT` + signed `int8` + single `row_scale` form (`8.0 bpw`, **0 unpack instructions** in `sdot4`), giving near-BF16 fidelity at `0.5x` FP16 VRAM on ultra-sensitive projections (`v_proj`, `o_proj`, `lm_head`, shared experts, or first/last layers).
  - **Consequences:**
    - Every 64-wide decode CTA (`BN = 64`) and 64/512-wide prefill sub-tile sees **100% uniform bit-width** without row permutation (`row_id` eliminated) or variable-stride `code_off[R+1]`.
    - For MoE checkpoints storing `gate_up` (`num_parts = 2`) and `down` (`num_parts = 1`), if `part_rows % 64 == 0` (always true for standard multiples of 64), block boundaries align cleanly with both parts and TP shards.
    - Memory storage is ordered by bit-width buckets inside each slice (or block-indexed directly via `block_off[G_R + 1]`).

### 2.2 Transform (`FWHT-{128,256,512}` Input + Selective `rot_out = 128`) & Activation Contract

`v5.0` generalizes `v4.1`'s `1D FWHT-128` input transform to support wider input blocks and **selective output rotation** on post-activation projections only:
- Normative deterministic Rademacher hash `pw_sgn(seed, idx)` with Knuth multiplier `2654435761u` (`SEED_COL = 0x12345678u`, `SEED_ROW = 0x9E3779B9u`):
  ```c
  sgn(seed, idx) = (((((seed ^ idx) & 0xffffffffu) * 2654435761u) >> 31) & 1u) ? -1.0f : +1.0f;
  ```
- **Wider Input Rotation (`rot_in ∈ {128, 256, 512}`, default `128`):**
  For each `rot_in`-column strip (`D_in,c H_{rot_in}`), weights absorb optional `fp16` `col_scale` (`smooth = 0.0` default -> omitted; post-GPTQ closed-form `col_scale` polish allowed ONLY on dense + MoE `w2` projections). Using `rot_in = 256` or `512` on wide matrices (`K >= 2048`) flattens residual channel outliers further into near-Gaussian tails while keeping `0` stored sign vectors (signs are deterministic from `col_seed` and `col_off`).
- **Selective Output Rotation (`rot_out ∈ {1, 128}`, default `1`; enabled ONLY on `w2` / `down_proj` & `o_proj`):**
  $$\widetilde{W} = (H_{\text{rot\_out}} D_{\text{out}}) \, (W \cdot s) \, (D_{\text{in}} H_{\text{rot\_in}})$$
  - When `rot_out = 128`, `D_out` uses `pw_sgn(SEED_ROW, row_off + row)` (TP-shard invariant, zero extra stored sign vectors; `R % 128 == 0` and `(R / TP) % 128 == 0`).
  - **Explicit guardrail (`rot_out = 1` AND `col_scale = None` mandatory on MoE `gate_proj` / `up_proj`):** MoE `w13` (`gate_proj`/`up_proj`) MUST keep `rot_out = 1` and `col_scale = None` so SwiGLU executes without an `unrot_output` pass and `R_out = T` shared-token transforms run once per token instead of `T * top_k`.
  - **Shared MoE `w2` fusion rule:** All routed experts in a MoE layer share the exact same `SEED_ROW` / `H_128` output basis, so the serving engine sums all `top_k` weighted expert outputs **in rotated space first** and applies `(H_128 D_out)^-1` **once per token** (`1x`, not `top_k x`).
- **Normative Activation Quantization Modes:**
  1. **`a8_pertok` (Default on `gfx1030`/`gfx1100`):**
     For each token $x_m$:
     $$\widetilde{x}_m = H_{\text{rot\_in}} D_{\text{in}} (x_m / s), \quad a_m = \max_k |\widetilde{x}_{m,k}|, \quad \Delta_{x,m} = \frac{a_m}{127}$$
     $$q_{x,m,k} = \mathrm{clamp}\!\left(\mathrm{round\_even}\!\left(\frac{\widetilde{x}_{m,k}}{\Delta_{x,m}}\right), -127, +127\right) \in \mathbb{Z}_8$$
     Because `col_scale` is absent on MoE `w13`, transform + quantize runs once per token `m` (`R_out = T`) instead of once per `(token, expert)` pair (`R_out = T * top_k`), reading `q_{x, tok}` directly across all `top_k` routed experts.
  2. **`a16` (Exact Fallback / Parity Oracle):**
     $\widetilde{x}_m = \mathrm{fp16}(H_{\text{rot\_in}} D_{\text{in}} (x_m / s))$, evaluated directly against `int8 -> fp16` exact centroids using `v_dot2_f32_f16`.

### 2.3 Normative Integer Codebooks (`gauss_lm_i8`) & Exact Dual-Path Semantics

For quantized codes (`nbits ∈ {2, 3, 4}`), every weight code $c \in \{0, \dots, 2^{b}-1\}$ decodes to a **signed `int8` integer** `cb_i8[b][c] ∈ [-127, +127]`; for **`plain8` (`nbits = 8`)**, the stored signed `int8` byte `q ∈ [-127, +127]` IS the value directly (no codebook lookup). Both pair with one `float32` (or `float16`) `row_scale[r]` per output row:
$$w_{\text{eff}}[r, k] = \mathrm{row\_scale}[r] \cdot q_{i8}[r, k]$$
Because every integer in `[-127, +127]` is **exact in IEEE-754 `fp16`** (10-bit significand + sign, exact up to `±2048`), the **exact same weights and `cb_i8` tables** execute natively in both:
- **`sdot4` / `WMMA-INT8`:** zero dequantization error; integer accumulator `acc_i32 = Σ_k q_x[k] * q_i8[r, k]` scaled once in the epilogue by `row_scale[r] * delta_x[m]`.
- **`v_dot2_f32_f16` (`a16` fallback):** exact `fp16(q_i8[r, k])` scaled once by `row_scale[r]`.

*(Note on `row_scale` dtype vs factor folding: Storing `row_scale` already pre-multiplied by `max_cb / 127` as `float32[R]` (`+32/K bpw`, e.g. `+0.014 bpw` at `K=2304`) or `float16[R]` (`+0.007 bpw`, checked against dynamic range `[1e-5, 1.0]`) allows zero extra scale loads in the epilogue.)*

#### Normative `gauss_lm_i8` Tables (`int8[-127, +127]`, scaled from converged $\mathcal{N}(0,1)$ Lloyd–Max)

In **sign-magnitude logical order** (`code[2] = sign (0=pos, 1=neg)`, `code[1:0] = mag` for 3-bit; ascending/sign-magnitude mapping documented in §2.4):

| `nbits` | Normative `max_abs` (`gauss_lm` ratio) | Signed `int8` levels (ascending order) | `sdot4` Unpack Path |
|---|---|---|---|
| `2` | `1.510742 / 127` | `[-127, -38, 38, 127]` | `0-LDS` `v_perm_b32` (`0x7F26DA81`) |
| `3` | `2.152344 / 127` | `[-127, -79, -45, -14, 14, 45, 79, 127]` | `0-LDS` `v_perm_b32` (`pos=0x7F4F2D0E`, `neg=0x81B1D3F2`) |
| `4` | `2.732422 / 127` | `[-127, -96, -75, -58, -44, -31, -18, -6, 6, 18, 31, 44, 58, 75, 96, 127]` | `0-LDS` 3× `v_perm_b32` SGPR ladder |
| `8` (`plain8`) | `row_absmax / 127` | Direct signed `int8 ∈ [-127, +127]` | **Direct pass-through (`0` unpack ops)** |

**Optional QAD-learned codebooks (`cb2_i8`, `cb3_i8`, `cb4_i8`):** Per-slice `(E * P)` learned signed `int8` tables quantized to `[-127, +127]` with straight-through estimators during QAD (`0.0001–0.0005 bpw`), eliminating rounding drift between training and serving.

### 2.4 Dual-ISA Wire Packing: Sign-Magnitude Byte-Lane-Interleaved & `plain8`

Every word packs `4` **byte lanes `b ∈ {0, 1, 2, 3}`** so that each extract shifts & masks a single `uint32` into selector `[b0, b1, b2, b3]` matching 4 consecutive K elements `(4*q + 0, 4*q + 1, 4*q + 2, 4*q + 3)` for **single-instruction `sdot4`**:

1. **`nbits = 2` (`1 uint32` / `16` weights = `2.0 bpw`):**
   Reshape `16` codes `[0..15]` as `[q=0..3, b=0..3]` (`code ∈ {0..3}`):
   $$\mathrm{byte}[b] = c[0,b] \;|\; (c[1,b] \ll 2) \;|\; (c[2,b] \ll 4) \;|\; (c[3,b] \ll 6)$$
   - `sdot4` (`0 LDS`): `q_j = v_perm_b32(cb2_i8, cb2_i8, (w >> (2*j)) & 0x03030303u)` (`j=0..3`).
   - `v_dot2` (`0 LDS`): pair `p0 = cb2_fp16[c0], cb2_fp16[c1]`, `v_perm_b32` byte-pair select.

2. **`nbits = 3` (`3 uint32` / `32` weights = exact `3.0 bpw`, Sign-Magnitude Byte-Lane):**
   Map ascending code `a ∈ {0..7}` to **sign-magnitude 3-bit wire code** `c ∈ {0..7}`:
   - `c = (a < 4) ? (4 | (3 - a)) : (a - 4)` -> bit `2` is IEEE-754 sign (`1` = neg, `0` = pos), bits `[1:0]` = ascending magnitude `m ∈ {0..3}`!
   Reshape `32` wire codes as `[q=0..7, b=0..3]`:
   - `byte[b]` of `w0`: `c[0,b] | (c[1,b] << 3) | ((c[2,b] & 3) << 6)`
   - `byte[b]` of `w1`: `(c[2,b] >> 2) | (c[3,b] << 1) | (c[4,b] << 4) | ((c[5,b] & 1) << 7)`
   - `byte[b]` of `w2`: `(c[5,b] >> 1) | (c[6,b] << 2) | (c[7,b] << 5)`
   **Unpack on `gfx1030` (`0 LDS`, `0 imull`):**
   - For `sdot4`: extract 3-bit `sel_q ∈ {0..7}` (`q=0..7`) and execute **1 `v_perm_b32(cb3_neg_i8, cb3_pos_i8, sel_q)`** per 4 weights (`sel[2]==0` picks `cb3_pos_i8[mag]`, `sel[2]==1` picks `cb3_neg_i8[mag]`)! Works cleanly for **arbitrary asymmetric learned `cb3_i8`**!
   - For `v_dot2` (`a16`): extract `mag = sel_q & 0x03030303u` for `v_perm_b32` against the 4 positive `fp16` magnitudes (`pos_lo, pos_hi`) and apply sign `sel_q & 0x04040404u` via `0x8000` XOR — **0 LDS for `fp16` too!**

3. **`nbits = 4` (`1 uint32` / `8` weights = `4.0 bpw`):**
   Pack `8` codes `c[0..7]` as strided nibbles per byte `b ∈ {0..3}`:
   $$\mathrm{byte}[b] = c[b] \;|\; (c[4 + b] \ll 4)$$
   - `sdot4` (`0 LDS`): `q0` (`SH=0`) and `q1` (`SH=4`) via 3 `v_perm_b32` each (`idx = z & 0x07070707u`, `lo = perm(cb1, cb0, idx)`, `hi = perm(cb3, cb2, idx)`, `sel = ((z >> 1) & 0x04040404u) | 0x03020100u`, `perm(hi, lo, sel)`).

4. **`nbits = 8` (`plain8`: `1 uint32` / `4` weights = `8.0 bpw`):**
   Pack 4 signed `int8` weights `[q0, q1, q2, q3]` directly into bytes `0..3` of one `uint32` (little-endian):
   - `sdot4` (**`0` unpack ALU ops**): pass the loaded `uint32` word directly into `v_dot4c_i32_i8`.
   - `v_dot2` (`0` LDS): expand bytes via sign-extending `v_bfe_i32` / `v_cvt_f16_i16` (`a16` fallback).

#### Diagram 1: `v5.0` Zero-LDS Wire Packing & Dual-ISA Execution Flow

```mermaid
flowchart LR
    W["R_GROUP = 64 Uniform Row Blocks (2, 3, 4, or 8-bit plain8)"] --> BL["Byte-Lane-Interleaved Codes or Direct int8 (plain8)"]
    BL -->|"2/3/4-bit"| PERM["0-LDS v_perm_b32 Register Select (0 imull, 0 scatter)"]
    BL -->|"8-bit plain8"| DIRECT["Zero-Unpack Direct int8 Pass-Through"]
    LUT["SGPR gauss_lm_i8 Codebooks (exact in int8 and fp16)"] --> PERM
    PERM -->|"Default A8"| SDOT["RDNA2 sdot4 / RDNA3 WMMA-INT8 (unbroken int32 K-loop)"]
    DIRECT -->|"Default A8"| SDOT
    PERM -->|"Exact A16 fallback"| VDOT["RDNA2 v_dot2_f32_f16 (exact fp16 parity)"]
    DIRECT -->|"Exact A16 fallback"| VDOT
    SDOT --> EPI["Epilogue Scale (row_scale * delta_x) + Optional Shared rot_out = 128 on w2/o_proj"]
    VDOT --> EPI
```

### 2.5 Container Layout & On-Disk / Runtime Schema

Checkpoints store `hi2v5_*` flat tensors per linear matrix (or concatenated across `(expert, part)` for stacked MoE):

| Tensor | Dtype | Shape | Notes |
|---|---|---|---|
| `hi2v5_codes` | `int32` | flat K-major or block-major | Grouped into `R_GROUP = 64` row blocks (`K // {16, 32, 8, 4}` words per row for `2/3/4/8`-bit) |
| `hi2v5_block_off` | `int32` | `[G_R + 1]` (`G_R = R // 64`) | Word offset per 64-row block (`1/64`th size of `code_off`, eliminates row `code_off[R+1]`) |
| `hi2v5_block_nbits` | `uint8` | `[G_R]` | Bit-width `∈ {2, 3, 4, 8}` per 64-row block (64× smaller than `row_nbits`) |
| `hi2v5_row_scale` | `float32` | `[R]` (or `float16[R]`) | Pre-folded `scale * (max_cb / 127)` for `{2,3,4}` or `absmax / 127` for `plain8` |
| `hi2v5_part_off` (MoE) | `int32` | `[E * P + 1]` | Row slice bounds per `(expert, part)` |
| `hi2v5_cb{2,3,4}_i8` (opt.) | `int8` | `[S, 2**nbits]` | Present only when QAD-learned per-slice tables override `gauss_lm_i8` |
| `hi2v5_col_scale` (opt.) | `float16` | `[K]` / `[E, K]` | Omitted on MoE `w13` (`R_out = T`); permitted on dense + MoE `w2` (including closed-form post-GPTQ polish) |

**Checkpoint `quantization_config` (`config.json`):**
```json
{
  "quant_method": "hi2",
  "format_version": "5.0",
  "codebook": "gauss_lm_i8",
  "transform": "fwht_1d",
  "activation_quant": "pertok_sym_int8",
  "rot_in": 128,
  "rot_out": 1,
  "col_seed": 305419896,
  "row_seed": 2654435769,
  "tile": 128,
  "row_group": 64
}
```
Per-layer/per-role overrides record `rot_in ∈ {128, 256, 512}` (must divide matrix `K` and `K / TP`) and `rot_out ∈ {1, 128}` (`128` permitted only on `w2` / `down_proj` and `o_proj`).

### 2.6 Unrotated Row Lookup Tables (`int8row` & `packedrow`)

To compress large embedding matrices (`248k+` vocab) and multi-tens-of-gigabytes cold lookup tables (such as `Qwen3.8-Flash-Next`'s `~110 GB` PLE / Engram table) without adding rotation overhead on single-row table gathers, `hi2v5` defines two optional unrotated row-table representations:

1. **`int8row` (`8.0 bpw`, unrotated):**
   - Tensors: `hi2v5_row_i8` (`int8[R, d]`, values in `[-127, +127]`) + `hi2v5_row_scale` (`float16[R]`, finite positive; scale underflowing in `fp16` uses `2^-14` and zero codes).
   - Reconstruction on gather: `e[r, c] = float(row_scale[r]) * float(row_i8[r, c])`. Cuts FP16/BF16 embeddings and PLE tables by **`2x`** at negligible accuracy impact (`~0%` runtime overhead on row gather).
2. **`packedrow` (`2/3/4 bpw`, unrotated):**
   - Applies when `d % 32 == 0` (`32`-element alignment matches `nbits = 3` word groups cleanly).
   - Tensors: row-major unrotated byte-lane codes `hi2v5_row_codes` (`int32[R, d // {16, 32, 8}]`) + `hi2v5_row_nbits` (`uint8[R]` or uniform row header) + `hi2v5_row_scale` (`float16[R]`) + `gauss_lm_i8` codebooks (`hi2v5_cb{2,3,4}_i8` or canonical constants).
   - Reconstruction on gather decodes only the fetched token's single row (`d` elements), compressing a `~110 GB` BF16 PLE/Engram table to **`~25–30 GB`** at `~3.5–4.0 bpw`.

### 2.7 Reference Pack / Unpack Semantics (Python)

```python
def to_sm3(asc_codes: torch.Tensor) -> torch.Tensor:
    neg = asc_codes < 4
    mag = torch.where(neg, 3 - asc_codes, asc_codes - 4)
    return torch.where(neg, 4 | mag, mag)


def pack_i3_sm_blane(asc_codes: torch.Tensor) -> torch.Tensor:
    # asc_codes: [..., K] in {0..7}, K % 32 == 0
    sm = to_sm3(asc_codes).to(torch.int64).reshape(*asc_codes.shape[:-1], -1, 8, 4)
    w0 = sm[..., 0, :] | (sm[..., 1, :] << 3) | ((sm[..., 2, :] & 3) << 6)
    w1 = (
        (sm[..., 2, :] >> 2)
        | (sm[..., 3, :] << 1)
        | (sm[..., 4, :] << 4)
        | ((sm[..., 5, :] & 1) << 7)
    )
    w2 = (sm[..., 5, :] >> 1) | (sm[..., 6, :] << 2) | (sm[..., 7, :] << 5)
    # pack 4 byte lanes b=0..3 -> int32 [w0, w1, w2]
```

### 2.8 Scale Granularity Guardrail (Why `G=16` Micro-Scales Are Excluded from `v5.0` `sdot4`)

Related silicon-first 4-bit formats such as `HF-INT4-G16` (`4.26 bpw`: uniform INT4 + group-16 4-bit micro-scales `u_pack` + `fp32` `d_row` on Intel Xe2) and Blackwell `NVFP4` (`G=16` `FP8 E4M3` micro-scales) use dense sub-block float scaling because their uniform grids lack a non-uniform codebook or mixed-precision allocation, and Intel/Blackwell hardware favors uniform 4-bit steps or hardware-fused block scaling.

On `gfx1030`, `v5.0` **explicitly excludes sub-block float micro-scales from the `sdot4` path**:
- Flushing `int32` accumulators to `fp32` mid-`K` breaks the unbroken `v_dot4c_i32_i8` accumulation chain. Even a much coarser `G=128` flush (`A8 t128`) regressed V620 decode to **`0.41–0.90x`** vs `A16` (and made KL/rollout slightly worse); `G=16` would flush 8× more often while adding `+0.25–0.50 bpw`.
- Keeping a single `row_scale` with non-uniform `gauss_lm_i8` LUTs (`v_perm_b32`, 0 LDS) + mixed `2/3/4/8`-bit `R_GROUP = 64` allocation + QAD hits **`3.51 bpw`** (`+0.64%` PPL vs stock `NVFP4`) while keeping `sdot4` decode and prefill uninterrupted.

---

## 3. Quantizer, Calibration & Verification Contract (`hi2v5`)

The `hi2v5` quantizer pairs the zero-LDS `v5-A8` layout above with zero-prefill-speed-cost quality and determinism upgrades drawn from [`SergiioB/vllm-hf-int4-g16-xpu`](https://github.com/SergiioB/vllm-hf-int4-g16-xpu/blob/main/docs/TECHNICAL-REPORT.md), [`Morrowmake/fitq`](https://github.com/Morrowmake/fitq), and [`MiaAI-Lab/exl3-fast-quant`](https://github.com/MiaAI-Lab/exl3-fast-quant):

### 3.1 Closed-Loop Sequential Full-Hessian GPTQ, Sibling Grouping & Post-GPTQ `col_scale` Polish

- **Closed-loop quantized-prefix activations:** Collect layer `L`'s input Hessians sequentially from the **already-quantized layers `0..L-1`** (using live quantized MoE routing decisions rather than open-loop BF16/teacher inputs), preventing calibration/routing drift across deep MoE stacks.
- **FP64 Hessian accumulation & stability guard:** Accumulate per-projection Hessians in **FP64** (or FP32 micro-batches reduced into FP64 host buffers) and apply a **local Hessian stability guard** that rejects any GPTQ update that increases local Hessian reconstruction error on that matrix (`H`-weighted fallback to diagonal-damped/RTN solve).
- **Sibling-projection Hessian grouping (`encode_rows_v4_gptq_mixed` / `encode_rows_v4_gptq_batched`):** Sibling projections sharing one Hessian (`gate_proj + up_proj`, `q_proj + k_proj + v_proj`) MUST share a single Cholesky/inverse factor and execute in one concatenated GPTQ pass, cutting factor traffic and solving time without changing output numerics.
- **Closed-form Hessian-optimal post-GPTQ `col_scale` polish (zero prefill regression):** Solve $\min_{\alpha} \mathrm{tr}((W - U\,\mathrm{diag}(\alpha)) H (W - U\,\mathrm{diag}(\alpha))^T)$ ($\alpha = 1/s$, FP64 solve with FP16 verification and strict improvement acceptance, `post_gptq_col_scale = True`) after GPTQ refinement and before QAD (`0` extra bpw).
  - **Strict MoE `w13` exclusion (`is_moe_w13_name`):** Permitted on dense linears and MoE `w2` (`down_proj`, where `(T * top_k)` rows are already routed individually into the `down` transform), and **strictly excluded on MoE `w13` (`gate_proj` / `up_proj` / `gate_up_proj`)** so `w13` retains `col_scale = None` and executes the `R_out = T` shared-token `FWHT` fast path (`0%` prefill regression).
- **Streaming memory bound for high-expert MoEs (`128–512` experts):** For large-`E` models (e.g., 512-expert `Hy4-flash`), compute layer `L` Hessians, run sensitivity allocation + encode, and discard layer `L` Hessians before advancing to `L+1` to avoid multi-hundred-GiB Hessian caches.

### 3.2 Per-Group Hessian Damping & Cold-Expert RTN Guard

- **Per-group Hessian damping schedule:** Reflect empirical cross-family sensitivity (`v_proj` and `mlp_down` consistently carry higher quantization sensitivity than `k_proj`/`mlp_in`):
  - `attn_in/out`: `0.05`
  - `mlp_in` (`gate_proj`, `up_proj`): `0.10`
  - `mlp_down` (`down_proj`, `w2`): `0.35`
- **Cold-expert RTN fallback (`min_expert_tokens = max(64, H)`):** Any routed MoE expert that receives fewer than `max(64, H)` calibration tokens has a rank-deficient Hessian and MUST fall back to RTN (`solver_mode = rtn_cold_expert`) rather than overfitting calibration noise (which a local Hessian error check on that same rank-deficient Hessian cannot detect).

### 3.3 Normative Calibration Floor (`<= 32k` Refused), Mixed-Domain Default & Quick/Fast Policy

- **Refusal of `<= 32k` calibration budgets (normative, inherited from [`format-spec-v4.md` §2.5.1](./format-spec-v4.md)):**
  - All `v4.1` and `v5.0` quality probes, QAD runs, and production checkpoints MUST **refuse `<= 32k` (`32,768`) calibration tokens** (`MIN_CALIB_TOKENS_DENSE = 65,536`; `MIN_CALIB_TOKENS_MOE = 131,072`; default **`128 × 2048 = 262,144`** tokens; `hi2 calib` default **`540,672`** tokens; `>= 524,288` recommended for `>= 256`-expert MoEs / QAD).
- **Mandatory mixed-domain interleaving:**
  - Calibration corpora MUST interleave **`>= 2` domains** (recommended prose + code/CLI + chat/tool-calling + reasoning) via `hi2 calib`.
- **Quick/fast modes NOT recommended:**
  - `--allow-short-calib`, the QAD `fast` preset, `--no-qad` PTQ-only, data-free nearest PTQ, and single-domain runs are **NOT recommended** and CANNOT pass promotion as production checkpoints.
- **Chat-template, BOS & decontamination guardrails:** Always prepend `BOS` when defined, render chat/agentic prompts with `--chat-template`, enforce zero 6-gram overlap against held-out eval sets, and require an **OOD-chat / agentic KL gate** alongside prose and code checks.

### 3.4 Sensitivity Allocation (`2/3/4/8`b & Row Tables) & Layerwise QAD (`A8-STE` + `cb_i8`)

- **`allocate` (`R_GROUP = 64` + `plain8` + `int8row`/`packedrow`):** Select `block_nbits[g] ∈ {2, 3, 4, 8}` at `64`-row block granularity using the sensitivity-weighted Lagrangian objective from `v4.1`; sensitive attention/dense/head linears may promote cleanly to `plain8` (`8`-bit, zero unpack cost), and embeddings/PLE tables allocate to `int8row` or `packedrow`.
- **Quantizer domain (`int8` lattice):** Quantize `{2,3,4}`-bit weights in the `(rot_out, rot_in)` FWHT domain onto exact `[-127, +127]` `int8` multiples of `gauss_lm_i8` (and direct signed `int8` `[-127, +127]` for `plain8` and `int8row`).
- **QAD (`A8-STE` + opt-in RFS):**
  - Apply **per-token symmetric `int8` STE** immediately after `rot_activation` (`FWHT-{rot_in}`) during QAD forward passes (`x_q = round(x_rot / (amax/127)).clamp(-127, 127) * (amax/127)` with identity backward gradient).
  - Quantize learnable `codebook_tables` (`cb{2,3,4}_i8`) to signed `int8` `[-127, +127]` via STE during training so trained tables export losslessly as `int8`.
  - **Opt-in Rotated Fourier Surrogate (`--qad-surrogate rfs`, `arXiv:2612.00568`):** Replaces backward-pass identity STE (`A = 0`) with local non-uniform interval normalization and damped Fourier gradient (`A = 0.184`). Zero forward/checkpoint change; carries directly to `v5.0` `cb_i8` / activation QAD.
  - Keep `smooth = 0.0` and `final_kl = 0` by default (relying on post-GPTQ `col_scale` polish for dense + `w2` and keeping `col_scale = None` on `w13`).

### 3.5 `BiasCorr` Scope Boundary (Excluded at `>= 3 bpw` GPTQ/QAD)

- **Excluded for `v5.0` (`>= 3 bpw` GPTQ / QAD):** Empirical measurements in `HF-INT4-G16` show per-channel output `BiasCorr` **hurts already-calibrated GPTQ / trained checkpoints** and delivers **no statistically significant gain at 3-bit** (`58/60` vs `57/60` untruncated GSM8K, `p = 1.0`). Do NOT emit `BiasCorr` sidecars on calibrated `>= 3 bpw` checkpoints.
- **Permitted only for `<= 2.5 bpw` PTQ-only checkpoints:** An optional `fp32` per-channel output bias vector (`~2–15 MiB`, fused as one epilogue `v_add_f32` at `~0%` speed cost) MAY be emitted **only** if it passes the mandatory 4-check gate (prose + code KL improvement, negative `-b` sign-flip control failure, paired block-bootstrap 95% CI excluding zero, and OOD-chat improvement).

### 3.6 Normative Conformance Vectors, `--plant-fault`, Multi-GPU Determinism & Served Parity Gate

- **Bit-exact multi-GPU determinism gate (`1-worker == N-worker`, `0` tensor diffs):** Concurrent multi-GPU quantization MUST isolate per-device RNG state (thread-local `torch.Generator`), per-tensor locks, and canonical layer/shard ordering so 1-GPU and N-GPU exports produce **`0` byte differences** across every exported tensor.
- **Primary conformance tooling inside `hi2` (`hi2 verify-spec` + `tests/test_conformance_v5.py`, zero new CI dependencies):**
  - Deterministic `xorshift32` golden test vectors covering all packed modes (`2`, `3`, `4`, `8`-bit `plain8`), `int8row` / `packedrow`, `rot_in ∈ {128, 256, 512}`, and selective `rot_out = 128` unrotation.
  - Mandatory `--plant-fault` negative control: flipping any 1 payload bit, scale byte, header `rot_in`/`rot_out`, or metadata field MUST fail loudly with non-zero exit status.
- **Optional standalone compiled reference verifier (Zig or C99):** Dependency-free standalone reference decoder to cross-check `hi2` (Python) and `vllm-rdna` (HIP) bit-for-bit.
- **Integrity manifest (`tensor_sha256_manifest.json`):** Every exported `hi2v5` checkpoint writes per-tensor payload SHA-256 digests, shard shapes/dtypes, config/tokenizer digests, and an automated pack/unpack round-trip self-test over every serialized block.
- **Strict `< 1.0%` served-vs-offline PPL parity gate:** Live-served perplexity on `vllm-rdna` MUST match offline `hi2` quantized simulation within **`< 1.0%`** across prose and code domains and remain deterministic across fresh engine boots.

---

## 4. RDNA2 (`gfx1030`) & RDNA3 (`gfx1100`) Execution Contract

1. **Fused Activation Path (`rot_in ∈ {128, 256, 512}`):**
   - Transform + `pertok_sym_int8`: `rot_in = 128` uses the `256`-thread single-wave butterfly (`0` LDS for `FWHT-128`, `r[4][4]` VGPR cache for `K <= 4096`), producing `[R_out, K]` `int8` + `out_sc[R_out]` `fp32`. Optional `rot_in = 256` / `512` executes 1–2 cross-wave butterfly stages inside LDS (`<= 2 KiB`) within the same fused transform CTA (`~0–1%` total layer overhead).
   - Because `col_scale` is absent on MoE `w13` (`is_moe_w13_name`), transform runs with `src_div = 1, R_out = T`, reducing transform work and activation L2/DRAM footprint by `top_k×` (`8×` on Inkling, `16×` on Hy4-flash).
   - Where SwiGLU feeds `w2` (or `down_proj`), softcapped SwiGLU + optional `1/col_scale` + `1D FWHT-{rot_in}` + `pertok_sym_int8` executes in one fused kernel (`inv_col_scale` multiply hoisted into existing `uint2` half4 loads).
2. **Selective Output Unrotation (`rot_out = 128` on `w2` & `o_proj` ONLY):**
   - `w13` (`gate_proj`/`up_proj`) keeps `rot_out = 1` so SwiGLU runs untouched.
   - For MoE `w2` with `rot_out = 128`, all routed experts share the same `SEED_ROW` output rotation: the top-k weighted expert sum finishes **in rotated space**, and a single wave32 `H_128 D_out` pass unrotates **once per token** (`< 2 us` per layer). `o_proj` similarly unrotates its `[T, hidden]` output once per token before residual add.
3. **RDNA2 (`gfx1030`) `sdot4` GEMMs:**
   - **Decode (`BM ∈ {1, 2, 4, 8}`):** `BM = 1, 2, 4` uses Intra-CTA Split-K (`SPLIT_K = 4, 4, 2`, `BN = 32`) with `int32_t` LDS reduction (`0` LDS LUTs); `BM = 8` (`BN = 64`) uses **0 bytes LDS**.
   - **Prefill (`BM = 32, BN = 512, KC = 128`):** Double-buffered `int8` A tile in LDS takes `8 KiB` total (`2` `uint4` loads/thread, half the LDS traffic of `fp16`), `0` LDS LUTs, pure `int32_t` accumulators scaled once by `row_scale[r] * x_sc[m]` in epilogue (`plain8` runs with zero unpack ALU).
   - **Optimal Crossover:** On V620 MoE (`E = 128, top_k = 8`), decode vs prefill crossover sits at **`T = 32`** tokens.
4. **RDNA3 (`gfx1100`):**
   - Same `hi2v5` `int8` weights (`2/3/4/8`-bit) and `pertok_sym_int8` activations map directly onto `WMMA` INT8 (`16×16×16` tiles -> `int32`) for prefill and `v_dot4_i32_iu8` for skinny decode without changing the checkpoint format.

---

## 5. Generational Summary (`v3.2` vs `v4.1` [Legacy] vs `v5.0` [`v5-A8`, Current])

| Dimension | `HI2 v3.2` *(legacy)* | **`HI2 v4.1`** *(legacy; CLI default)* | `HI2 v5.0` *(`v5-A8`, current spec)* |
|---|---|---|---|
| **Status** | Legacy | **Shipped & Serving (Legacy; CLI default)** | **Shipped & Serving (Current)** |
| **Tensor prefix** | `hi2_*` | `hi2v4_*` (`quant_method: "hi2"`) | `hi2v5_*` (`format_version: "5.0"`) |
| **Primary ISA target** | `v_dot2_f32_f16` (`37.8 T`) | `sdot4` (`64.3 T`) & `v_dot2` fallback | `sdot4` (`64.3 T`) & RDNA3 `WMMA-INT8` |
| **Rotation** | Optional `had16` | `1D FWHT-128` (`0` LDS) | `FWHT-{128,256,512}` in + optional shared `rot_out=128` (`w2`/`o_proj`) |
| **Weight codes & tables** | `2, 4` (`8`) affine ladder | `2+1` INT3, `2/4` `gauss_lm` + QAD `cb` | Byte-lane `2/3/4` `gauss_lm_i8` + **`plain8` (`8b`)** + **`int8row`/`packedrow`** |
| **Row / block metadata** | Per-row `code_off[R+1]` | Load-time row buckets | `R_GROUP = 64` (`block_off[G_R+1]`) |
| **GPTQ / calibration** | Open-loop GPTQ + QAD | GPTQ + refine-2 + sibling group + `post_gptq_col_scale` (`!w13`) + LW-QAD | Closed-loop Full-H GPTQ (`mlp_down=0.35`, cold-expert guard, `post_gptq_col_scale` `!w13`) + `A8-STE` / `RFS` QAD; `<= 32k` calib refused |
| **Verification** | Unit / KL checks | KL + `1-GPU == N-GPU` determinism + live `qual_bench` | `hi2 verify-spec` (`--plant-fault`) + `1-GPU == N-GPU` + SHA-256 manifest + `<1%` parity gate |

---

## 6. Research Notes (`W4A4` Dropped, `HI2 v6` Sub-3.0 bpw & KV Cache)

### 6.1 Dropped Track: `W4A4` (`v_dot8c_i32_i4` / `sdot8`)

Earlier `HI2 v5.1` exploratory notes (`BlivionIaG/hi2#121`) considered a dual-mode `W4A4` (`sdot8`) heavy-prefill path. **`v5-W4A4` is dropped**:
- Even before adding runtime dispatch complexity, INT4 activations (`[-7, +7]`, `~19.3 dB` Gaussian SQNR) regressed decode (`0.52–0.87x`), degraded KL (`+43%` to `+67%`), collapsed `w2` math rollouts (`mean_fd = 8.2`), and halved throughput under per-group float flushes (`G=32` `13.2 T` vs `A8_pt` `11–14 T`).
- HI2 commits to **`A8 pertok` (`sdot4` / `WMMA-INT8`)** across prefill and decode and does not trade decode/prefill stability or quality for `sdot8`.

### 6.2 `HI2 v6.0` Track: `u24_trellis` Vector Quantization (`#112`, `#108`)

`HI2 v5.0` (`v5-A8`) intentionally focuses on **`>= 3.0 bpw` throughput** via scalar `gauss_lm_i8` LUTs and `plain8`, leaving pure `0-imull` register unpacking intact. `HI2 v6.0` is implemented in `hi2` (`--format-version 6.0`) and the `vllm-rdna` runtime (`#270`): 16×16 tiles packed with 33 `u24_trellis` codecs (1.5–8.0 bpw), `plain6`/`plain7`/`plain8`, per-row `row_scale`, optional `outer_svh`, FWHT-{128,256,512} and A8 per-token activations. The sub-3.0 bpw target remains fitting **400B–600B+ MoE models into `8× V620 = 256 GB` VRAM**:
- Pair **2D/4D vector or lattice quantization (`#112`)** / **RDNA2 `0-imull` coarse split-trellis (`v_perm_b32`/`v_lshl_add_u32`) + planar 2-bit fine bits** with **wider/2D Hadamard rotations (`#108`)** (`+2.25 dB` Frobenius SNR over `1D FWHT-128` in [`format-spec-v4.md` §4.1](./format-spec-v4.md)) and **QAD**, closing the sub-3.0 bpw quality gap without FITQ's quarter-rate `v_mul_lo_u32` penalty.

### 6.3 Out-of-Scope Serving Note: Rotated Scalar KV Cache (`Polar K4V4 / K3V4`)

KV cache compression remains orthogonal to `hi2v5` weights, but `SergiioB/vllm-hf-int4-g16-xpu` (`Exp19A` & Gemma-4 `--kv-cache-dtype fp8` benchmark) highlights two directly transferable lessons for non-FP8 GPUs such as `gfx1030`:
- On GPUs without native FP8 matrix/attention hardware, software FP8 KV can collapse long-context decode throughput (`-2.4x` to `-3.7x`).
- Plain **block-Hadamard rotated scalar Gaussian Lloyd–Max KV quantization (`Polar K4V4 / K3V4`)** beats `(b-1)`-bit scalar + 1-bit QJL (`TurboQuant`) by **`2.65x–3.13x` lower KL** (`K4V4 = 0.00723`, `K3V4 = 0.01689` vs `TurboQuant K3V4 = 0.05289`). Any future RDNA2 low-bit KV experiment should follow rotated scalar Lloyd–Max rather than 1-bit QJL residual sketches.

---

## 7. Credits, Attribution & References

`HI2 v5.0` builds directly on HI2 v4.1 ([`format-spec-v4.md`](./format-spec-v4.md#0-credits-and-attribution)) and incorporates ideas and empirical boundaries from:

| Concept in HI2 v5.0 / v6 | Authors / Project | Primary Citation / Reference |
|---|---|---|
| **`1D FWHT-128` & Wave32 Butterfly Substrate** | Ash (`ashhart`) / [`ashhart/TFQ`](https://github.com/ashhart/TFQ); Donald E. Knuth | Knuth multiplicative hash (`2654435761u`), `pw_fwht128_simd4` (Apache-2.0); QuIP# (Tseng et al., ICML 2024); QuaRot (Ashkboos et al., NeurIPS 2024). |
| **Post-LDLQ/GPTQ Closed-Form Column Rescale, Sibling Hessian Grouping & Multi-GPU Determinism Gate** | **MiaAI-Lab** / [`MiaAI-Lab/exl3-fast-quant`](https://github.com/MiaAI-Lab/exl3-fast-quant) | `post_ldlq_sv`, `id(H_data)` sibling batching, and Gate-2 `1-GPU == N-GPU` determinism protocol motivating `fit_post_gptq_col_scale_v4` (`!w13`), sibling grouping, and multi-worker determinism tests. |
| **Closed-Loop Full-H GPTQ Damping, Cold-Expert Guard, Parity Gate, `BiasCorr` & `Polar` KV Findings** | `SergiioB` / [`vllm-hf-int4-g16-xpu`](https://github.com/SergiioB/vllm-hf-int4-g16-xpu) | [`docs/TECHNICAL-REPORT.md`](https://github.com/SergiioB/vllm-hf-int4-g16-xpu/blob/main/docs/TECHNICAL-REPORT.md) — per-group GPTQ damping (`mlp_down = 0.35`), `max(64, H)` cold-expert RTN fallback, BOS/chat-template/6-gram checks, `<1%` served parity gate, `BiasCorr` `>=3b` boundaries, and `Polar` vs TurboQuant KV findings. |
| **`int8row`/`packedrow` Row Tables, Wider `rot_in` / Selective `rot_out`, `--plant-fault` Vectors & Split-Trellis Pattern** | `Morrowmake` / [`Morrowmake/fitq`](https://github.com/Morrowmake/fitq) | [`FORMAT.md`](https://github.com/Morrowmake/fitq/blob/main/FORMAT.md) v1.0 (CC BY 4.0 / Apache-2.0) — `int8row`/`packedrow` lookup-table compression, wide `rot_in` / output `rot_out` insights, `--plant-fault` conformance design, and coarse+planar fine split-trellis architecture (while `plain8` linear support restores HI2 v3.2's INT8 tier in `sdot4`-native form). |
| **Gaussian Codebooks, Surrogates & QAD Optimization** | Stuart P. Lloyd; Joel Max; Yoshua Bengio et al. (**STE**); Steven K. Esser et al. (**LSQ**); Geoffrey Hinton et al. (**KL**); Tianyi Chen et al. (**RFS**) | Lloyd (1957/1982); Max (1960); Bengio et al. (2013); Esser et al. (ICLR 2020); Hinton et al. (2015); Chen et al., *"Quantization Everywhere with Rotated Fourier Surrogate"* ([`arXiv:2612.00568`](https://arxiv.org/abs/2612.00568), 2026). |
| **RDNA2 & RDNA3 ISA Kernel & Serving Target** | `vllm-project/vllm` & [`opengfx1030/vllm-rdna`](https://github.com/opengfx1030/vllm-rdna) | `gfx1030` `v_dot4c_i32_i8` (`sdot4`) & `gfx1100` `WMMA-INT8` execution pipeline. |
