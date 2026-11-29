# HI2 v5 (`v5-A8` & `v5-W4A4`) — Exploratory Design & Validation Blueprint

> **Status: Exploratory specification and validation-gated design blueprint ([`BlivionIaG/hi2#121`](https://github.com/BlivionIaG/hi2/issues/121)).**
> Neither `v5-A8` nor `v5-W4A4` is implemented yet in `hi2` or `opengfx1030/vllm-rdna`. For the shipped production format, see [`format-spec-v4.md`](./format-spec-v4.md) (`HI2 v4.1`).

HI2 v4.0/v4.1 (`1D FWHT-128`, `gauss_lm` codebooks, `2+1` sign-magnitude INT3, single `fp16` `row_scale`, `~3.5 bpw`) was designed around RDNA2 `v_dot2_f32_f16` (A16). Hardware microbenchmarks on AMD Radeon PRO V620 (`gfx1030`) and stratified MoE quality/rollout evaluations against `v4.1` motivate two concrete **HI2 v5** exploration tracks centered on integer dot-product execution (`v_dot4c_i32_i8` / `sdot4` and `v_dot8c_i32_i4` / `sdot8`).

---

## 1. Measured `gfx1030` (V620) & Stratified Quality Baselines

**Raw sustained ISA throughput (175 W TDP):**
- `v_dot2_f32_f16` (`A16`, FP16): **37.83 TOP/s** (`2305 MHz`)
- `v_dot4c_i32_i8` (`A8` / `sdot4`, INT8): **64.33 TOP/s** (`2175 MHz`)
- `v_dot8c_i32_i4` (`A4` / `sdot8`, INT4): **131.09 TOP/s** (`2150 MHz`)

**Workload tradeoff summary** (MoE `w13` `2048×2304`, `w2` `2304×1024`, dense `4096×4096`; 24-window stratified MoE KL + 12-prompt × 64-token greedy rollout drift vs `v4.1 A16`):

| Variant | Weights | Decode `w13` (`M=1..16` HOT / COLD) | Light Prefill `w13` (`E=16, M_e=16..32`) | Heavy Prefill `w13` (`E=16, M_e=64..128`) | Dense Prefill (`4096^2, M=1024`) | Held-out KL (vs A16) | Top-1 | 64-tok Rollout Match (`mean_fd`) |
| --- | --- | --- | --- | --- | --- | ---: | ---: | --- |
| `v4.1 A16` (baseline) | `3.5 bpw` `gauss_lm` | `1.00x` (`9.2–33.8 us` / `12.3–40.1 us`) | `1.00x` (`6.3–9.1 T`) | `1.00x` (`9.0 T`) | `1.00x` (`8.9 T`) | `0.0470` | `95.20%` | Reference |
| `v4.1` + A8 `pertok` prefill, A16 decode | Existing `v4.1` | `1.00x` (A16) | `1.54–1.75x` (`11–14 T`) | `1.47–1.50x` (`13.2–13.5 T`) | `1.43x` (`12.7 T`) | `0.0473` (`+0.7%`) | `95.26%` | `61.5%` (`37.3`) |
| `v4.1` + Full A8 `pertok` (`sdot4`) | Existing `v4.1` | **`1.18–1.77x` / `1.54–3.93x`** | **`1.54–1.75x`** (`11–14 T`) | `1.47–1.50x` (`13.2–13.5 T`) | `1.43x` (`12.7 T`) | **`0.0466` (`-0.8%`)** | `95.18%` | **`69.3%` (`43.2`)** |
| `v4.1` + Full A8 `t128` (`sdot4`) | Existing `v4.1` | `0.41–0.90x` / `0.48–2.09x` | `1.13–1.49x` (`9.3–10.3 T`) | `1.02–1.04x` (`9.1–9.4 T`) | `1.01x` (`8.9 T`) | `0.0477` (`+1.5%`) | `95.13%` | `62.1%` (`33.0`) |
| Uniform W4 PTQ + A16 (floor) | `4.0 bpw` unif INT4 | slower (`+14%` bytes) | — | — | — | `0.0563` (`+19.8%`) | `94.87%` | — |
| W4 + `w13` A4 `G=64` + `w2` A8 | `4.0 bpw` unif INT4 | `0.73–0.79x` / `0.52–0.78x` (`M>=4`) | `0.71–0.75x` vs A8 | **`1.32–1.87x` vs A8** (`17.8–24.7 T`) | **`1.83x` vs A8** (`23.2 T`) | `0.0673` (`+43.3%`) | `93.85%` | `54.7%` (`29.1`) |
| W4 + `w13` A4 `G=32` + `w2` A8 | `4.0 bpw` unif INT4 | `0.82–0.87x` / `0.53–0.86x` (`M>=4`) | `0.39–0.41x` vs A8 | `0.71–1.00x` vs A8 (`9.7–13.2 T`) | `1.02x` vs A8 (`12.9 T`) | `0.0691` (`+47.1%`) | `93.99%` | `52.1%` (`26.5`) |
| W4 + All A4 `G=32` | `4.0 bpw` unif INT4 | same as `A4 G=32` | `0.39–0.45x` vs A8 | `0.71–1.00x` vs A8 | `1.02x` vs A8 | `0.0787` (`+67.4%`) | `93.35%` | `47.9%` (`26.4`, math `8.2`) |

### Key Conclusions From the Baseline Study

1. **`A8_pt` (`sdot4`) already runs cleanly on `v4.1`** with zero checkpoint re-quantization (`KL = 0.0466` vs `0.0470`, shipped as default in `opengfx1030/vllm-rdna`) and dominates decode plus light-to-moderate prefill (`M_e <= 32`).
2. **Naive W4A4 (`sdot8`) fails on both speed and quality:**
   - **Speed:** `4.0 bpw` uniform INT4 adds `+14%` decode bandwidth over `3.5 bpw`, and software float flushes per group (`G=32`/`G=64`) crush small-`M` GEMV and halve prefill from `24.7 T` (`G=64`) to `13.2 T` (`G=32`). `A4` only beats `A8_pt` in heavy saturated prefill (`M_e >= 64` or dense `M >= 512`).
   - **Quality:** Uniform 4-bit activations (`15` signed levels `[-7, +7]`, `~19.3 dB` theoretical Gaussian SQNR vs `~42.5 dB` for `int8`) plus losing `gauss_lm` and QAD degrades PTQ KL by `+43%` to `+67%`, and quantizing post-SwiGLU `w2` (`down_proj`) activations to INT4 collapses math rollouts (`mean_fd = 8.2` tokens).

### Why Blackwell NVFP4 Does Not Naively Transfer to `gfx1030` `sdot8`

- **FP4 `E2M1` non-uniform grid (`{0, ±0.5, ±1, ±1.5, ±2, ±3, ±4, ±6}`):** Gives a `12×` dynamic range ratio vs signed INT4's `7×`, but `v_dot8c_i32_i4` is strictly a linear signed integer dot product. Unpacking `E2M1` via LUT forces fallback to `int8`/`fp16` (`sdot4`/`v_dot2`), giving up `sdot8`.
- **Fine-grained `G=16` `FP8 E4M3` micro-block scaling:** Works on Blackwell because hardware MMA fuses micro-block scales natively. On `gfx1030`, software `int32 -> fp32 -> fmaf` flushes already halve `sdot8` throughput from `G=64` (`24.7 T`) to `G=32` (`13.2 T`); `G=16` (only 2 `sdot8` instructions per float flush) would fall below `v_dot2` A16 (`9.0 T`) while adding `+0.5 bpw` of scale metadata.

---

## 2. Track A: `v5-A8` Integer-Native Wire Packing (Lossless Repack of `v4.1`)

Independent of W4A4, `v4.1` `A8_pt` prefill reaches `11–14 TOP/s` out of `64.33 TOP/s` raw `sdot4` partly because `v4.1` wire packing was originally laid out for `fp16` sign-XOR rather than `int8` byte lanes (`v_perm_b32`).

- **Byte-lane-interleaved `2/3/4`-bit packing** aligned to `v_perm_b32` byte masks (`0x07070707` / `0x03030303`):
  - **`2-bit`:** `4 × 2b` per byte lane → `2` ALU ops (`1 × v_perm_b32`, `0` LDS).
  - **`3-bit` (`3.0 bpw`, `3 uint32 / 32 weights`):** `8 × 3b` per byte lane across `(w0, w1, w2)` → `~2.25` ALU + `1 × v_perm_b32`, **`0` LDS, `0` integer multiply** (eliminating `v4.1`'s `lds_m4[256]` + `imull` LUT step).
  - **`4-bit`:** interleaved nibbles `[0, 4, 1, 5, 2, 6, 3, 7]` → drops the 3-shift bit-scatter (`5` ops vs `8`, `0` LDS).
- **Native `int8` codebooks + block-row bucketing:** Stores integer `gauss_lm_i8` SGPR LUTs (optional per-tensor QAD-learned `4/8/16`-byte tables) and groups rows into **64/128-row uniform bit-width buckets**, eliminating `hi2v4_code_off[R+1]` and decode wave divergence on disk.
- **Cross-architecture payoff:** `v5-A8` byte-lane packing + row bucketing can be produced as a **lossless wire-repack of existing `v4.1` checkpoints** and maps directly to RDNA3 (`gfx1100`) `WMMA` INT8 / `v_dot4_i32_iu8`.

### Diagram 1: `v5-A8` Integer-Native Zero-LDS Wire Packing & Unpack Flow

```mermaid
flowchart LR
    V41["Existing HI2 v4.1 Checkpoint\n(or native v5-A8 export)"] -->|"Lossless repack"| BUCK["64 / 128-Row Uniform Buckets\n(drops code_off and wave divergence)"]
    BUCK --> BLANE["Byte-Lane-Interleaved 2/3/4b Words\n(aligned to 0x07070707 / 0x03030303)"]
    BLANE --> PERM["0-LDS v_perm_b32 Unpack\n(~2.25 ALU ops for 3-bit, zero imull)"]
    LUT["SGPR gauss_lm_i8 LUTs\n(4 / 8 / 16 int8 bytes)"] --> PERM
    PERM --> EXEC["RDNA2 sdot4 / RDNA3 WMMA-INT8\n(integer int32 K-loop + single epilogue scale)"]
```

---

## 3. Track B: `v5-W4A4` Dual-Mode `3.5 bpw` + Integer Shift Sub-Block Scaling (`sdot8`)

To unlock `v_dot8c_i32_i4` (`131.09 TOP/s`) for heavy prefill without losing `3.5 bpw` decode speed or collapsing math rollouts, `v5-W4A4` combines four mechanisms:

1. **Two-level power-of-2 integer shift sub-block scaling (Zero float flush):**
   - **Outer scale:** 1 `fp32` per-token activation scale + 1 `fp16` `row_scale` on weights, applied once in the epilogue.
   - **Inner sub-block scale (`G_sub = 32` or `16`):** a **2-bit power-of-2 exponent** `e in {0, 1, 2, 3}` (`×1, ×2, ×4, ×8`) on activations alone (`0 bpw` weight tax) or both activations and weights (`+0.0625 bpw` at `G_sub=32`, or `+0.016 bpw` per `128`-tile).
   - **Pure `int32` accumulation:** Every `G_sub` elements (`4` `sdot8` ops at `G_sub=32`), accumulate strictly in `int32`:
     ```c
     iacc += (dot << (e_x + e_w));  // single v_lshl_add_u32, zero int->fp32 / fmaf
     ```
   - **Overflow margin:** For `G_sub = 32`, worst-case `|dot| <= 32 * 7 * 7 = 1568`; shifted by `e <= 3` gives `12,544`. Across `K = 4096` (`128` groups), worst-case `|iacc| <= 1.6M` vs `int32` max `2.14B`.
2. **Dual-mode `3.5 bpw` integer-subset weight encoding (`A8` decode + `A4` heavy prefill):**
   - **`4-bit` rows:** signed uniform `[-7, +7]` (zero unpack for `sdot8`; 2-op sign-extend to `int8` for `sdot4`).
   - **`3-bit` rows (`3.0 bpw`):** Gaussian-like integer subset of `[-7, +7]`: **`[-7, -4, -2, -1, +1, +2, +4, +7]`** (matching `gauss_lm` 3-bit ratios `[-2.15, -1.34, -0.76, -0.25]` scaled by `7 / 2.15`).
   - **Single VRAM buffer:** Eliminates the `+14%` decode bandwidth penalty of uniform `4.0 bpw` while serving both `sdot4` and `sdot8`.
3. **Activation equalization tuned for A4:**
   - Re-enable per-channel `col_scale` smoothing (`smooth = 0.5–0.75`) so activation channel outliers migrate into weights before rotation; optionally explore `FWHT-256` or a 2-stage block-stride Hadamard across `K` to flatten cross-tile RMS variance.
4. **NVFP4-inspired selective precision + full-latent dual-mode QAD:**
   - Keep post-SwiGLU `w2` (`down_proj`) and attention projections in **`A8` (`sdot4`)** (Issue `#121` showed `w2` A4 alone adds `+0.010` KL and collapses math rollouts).
   - Train with dual-mode STE (`A4` STE on `w13` + `A8` STE on `w2`) and learned per-layer clipping thresholds `alpha`.
   - For large **dense** layers (`K, N >= 4096`) only, optionally evaluate an SVDQuant-style `fp16` low-rank outlier residual (`r = 16..32`, `+0.03–0.06 bpw`); skip for high-expert-count MoE decode where per-expert factors add VRAM and launch overhead.

### Diagram 2: `v5-W4A4` Dual-Mode Dispatch & Integer Shift-Scale Path

```mermaid
flowchart TD
    WBUF["Single 3.5 bpw Integer-Subset Weight Buffer\n(4-bit: [-7,+7] | 3-bit: [-7,-4,-2,-1,+1,+2,+4,+7])"] --> ROUTE{"Layer & Token Regime\n(M_e, projection)"}
    ROUTE -->|"w2 / attention OR M_e <= 32 decode"| PATHA8["A8 Path (sdot4)\n64.3 TOP/s · INT8 activations"]
    ROUTE -->|"w13 / dense FFN-up AND M_e >= 64 heavy prefill"| PATHA4["A4 Path (sdot8)\n131.1 TOP/s · INT4 G_sub=32"]
    PATHA4 --> SHFT["2-Bit Integer Shift Accumulation\niacc += dot << (e_x + e_w) via v_lshl_add_u32\n(zero inner-loop int32->fp32 flush)"]
    PATHA8 --> EPI["Single Epilogue Scale\n(fp16 row_scale * fp32 act_scale)"]
    SHFT --> EPI
```

---

## 4. Generational Summary (`v3.2` vs `v4.1` vs `v5` Candidates)

| Dimension | `HI2 v3.2` | `HI2 v4.1` *(shipped)* | `HI2 v5-A8` *(exploratory)* | `HI2 v5-W4A4` *(exploratory)* |
| --- | --- | --- | --- | --- |
| Primary ISA target | `v_dot2_f32_f16` (`37.8 T`) | `sdot4` (`64.3 T`) & `v_dot2` | `sdot4` (`64.3 T`) & RDNA3 WMMA | `sdot8` (`131.1 T`) + `sdot4` (`w2`/dec) |
| Rotation | Optional `had16` | `1D FWHT-128` (`0` LDS) | `1D FWHT-128` (`0` LDS) | `1D FWHT-128` / `FWHT-256` + `col_scale` |
| Weight codes | `2, 4` (`8`) affine ladder | `2, 3, 4` `gauss_lm` + QAD `cb` | Byte-lane `2, 3, 4` `gauss_lm_i8` | `[-7,+7]` 4b + `[-7,-4,-2,-1,+1,+2,+4,+7]` 3b |
| Inner-loop LUT / scale | `blk_params` (`u8`) + FMA | `v_perm_b32` (3b) / LDS (4b/2b) | `0-LDS` `v_perm_b32` + SGPR `i8` | `2-bit` shift (`v_lshl_add_u32`), `0` float flush |
| Row offsets / divergence | Per-row `code_off` | Load-time row buckets | `64/128`-row uniform buckets | `64/128`-row buckets + dual-mode router |
| Status | Legacy | **Shipped & Serving** | Candidate (Gate 1) | Candidate (Gate 1 + Gate 2) |

---

## 5. Validation & Promotion Gates

No `v5` format lands without passing hardware microbenchmarks and stratified quality/rollout gates on AMD Radeon PRO V620 (`gfx1030`):

1. **Gate 1 — V620 microbench (compute & decode ceiling):**
   - Benchmark **2-bit integer shift-scale (`G_sub=32`, `v_lshl_add_u32`)** `sdot8` against `A4_g64` (`24.7 T`) and `A4_g32` (`13.2 T`) across decode (`M=1..16`) and saturated prefill (`M_e=16..128`, dense `M=512, 1024`).
   - Benchmark **`v5-A8` zero-LDS byte-lane-interleaved packing** against shipped `v4.1 A8_pt` (`11–14 T` prefill).
2. **Gate 2 — Quality recovery probe *(run only if Gate 1 shift-scale beats `v5-A8`)*:**
   - Evaluate `3.5 bpw` dual-mode (`[-7,-4,-2,-1,+1,+2,+4,+7]` + `[-7,+7]`) + 2-bit shift sub-scales + `smooth=0.5` + `w13`-only A4 + short QAD on the 24-window stratified MoE KL & 64-token greedy rollout probe.
3. **Promotion criteria:**
   - Adopt **`v5-W4A4` + `A8`** only if Gate 1 sustains **`> 1.3×` speedup over `v5-A8`** in target prefill regimes without regressing decode, **and** Gate 2 keeps held-out KL within **`< +5%` of `v4.1 A16`** with **`> 60%` 64-token rollout match**.
   - Otherwise, scope `v5` strictly to **`v5-A8`** (provided Gate 1 confirms a meaningful prefill/decode speedup over `v4.1 A8_pt`).

### Diagram 3: HI2 v5 Validation & Promotion Decision Flow

```mermaid
flowchart LR
    G1["Gate 1: V620 Microbench\n(shift-scale sdot8 vs v5-A8 vs v4.1 A8_pt)"] --> CHK1{"Does shift-scale sdot8\nsustain >1.3x over v5-A8\nwith zero decode regression?"}
    CHK1 -->|"No"| V5A8ONLY["Scope v5 strictly to v5-A8\n(if Gate 1 beats v4.1 A8_pt)"]
    CHK1 -->|"Yes"| G2["Gate 2: Dual-Mode Quality Probe\n(w13 A4 + w2 A8, smooth=0.5, 2b shift, QAD)"]
    G2 --> CHK2{"KL < +5% vs v4.1 A16\nAND rollout > 60%?"}
    CHK2 -->|"Yes"| PROM["Promote Full v5\n(v5-W4A4 + v5-A8)"]
    CHK2 -->|"No"| V5A8ONLY
```

---

## 6. Credits, Attribution & References

`HI2 v5` builds directly on HI2 v4.1 ([`format-spec-v4.md`](./format-spec-v4.md#0-credits-and-attribution)) and incorporates ideas from the following works and authors:

| Concept in HI2 v5 | Authors / Project | Primary Citation / Reference |
| --- | --- | --- |
| **`1D FWHT-128` & Wave32 Butterfly Substrate** | Ash (`ashhart`) / [`ashhart/TFQ`](https://github.com/ashhart/TFQ); Donald E. Knuth | Knuth multiplicative hash (`2654435761u`), `pw_fwht128_simd4` (Apache-2.0); QuIP# (Tseng et al., ICML 2024); QuaRot (Ashkboos et al., NeurIPS 2024). |
| **Power-of-2 Sub-Block Exponent Scaling (`G_sub`)** | Bita Darvish Rouhani et al. / **Open Compute Project (OCP)** | *OCP Microscaling Formats (MX) Specification v1.0* (2023) — shared per-block power-of-2 scale exponents motivating `v5-W4A4`'s 2-bit integer shift `iacc += dot << (e_x + e_w)`. |
| **Selective Precision & Dual-Mode `A4`/`A8` Precedent** | NVIDIA Blackwell **NVFP4** | `E2M1` non-uniform FP4 + micro-block scaling analysis explaining why `w2` (`down_proj`) & attention stay in `A8` (`sdot4`) while `w13`/FFN-up tolerate `A4` (`sdot8`). |
| **Optional Low-Rank Outlier Branch (Dense Only)** | Muyang Li, Yujun Lin, Zhekai Zhang, Tianle Cai, Xiuyu Li, Junxian Guo, Enze Xie, Chenlin Meng, Jun-Yan Zhu, Song Han (**SVDQuant**) | Li et al., *"SVDQuant: Absorbing Outliers by Low-Rank Components for 4-Bit Diffusion Models"* (ICLR 2025) — dense layer (`K, N >= 4096`) `r = 16..32` `fp16` residual option. |
| **Channel Outlier Migration (`smooth = 0.5–0.75`)** | Guangxuan Xiao, Ji Lin, Mickael Seznec, Hao Wu, Julien Demouth, Song Han (**SmoothQuant**) | Xiao et al., *SmoothQuant* (ICML 2023) — input `col_scale` equalization ahead of W4A4 rotation. |
| **Gaussian Codebooks & Dual-Mode QAD Optimization** | Stuart P. Lloyd; Joel Max; Yoshua Bengio et al. (**STE**); Steven K. Esser et al. (**LSQ**); Geoffrey Hinton et al. (**KL**) | Lloyd (1957/1982); Max (1960); Bengio et al. (2013); Esser et al. (ICLR 2020); Hinton et al. (2015). |
| **RDNA2 ISA Kernel & Serving Target** | `vllm-project/vllm` & [`opengfx1030/vllm-rdna`](https://github.com/opengfx1030/vllm-rdna) | `gfx1030` `v_dot4c_i32_i8` (`sdot4`) & `v_dot8c_i32_i4` (`sdot8`) execution pipeline. |
