# HadamardINT2-INT8/Trellis v6.0 (`hi2v6`) — Normative Specification

> **Status (`format_version: "6.1"` default / `"6.0"` read-compat, `hi2v6_*` schema): DEFAULT — quantizer (`hi2 quantize`, default `"6.1"`), conformance verifier (`hi2 verify-spec`), and native `gfx1030` runtime (`vllm-rdna` `#270` for `6.0`).**
>
> **Production policy:** **`HI2 v6.1`** (`hi2v6_*`) is now the CLI/pipeline default (`"6.1"` adds `blk_k=128` block scales, MoE expert protection, and lazy HF shard streaming; existing `"6.0"` checkpoints remain readable/validatable). **`HI2 v5.0`** ([`format-spec-v5.md`](format-spec-v5.md), `hi2v5_*`) remains supported via `--format-version 5.0` as the faster scalar-A8 track (`1.24–1.65x` faster `gfx1030` MoE kernels and mature `vllm-rdna` serving). Legacy **`HI2 v4.x`** has been removed. **`FITQ v1`** ([`Morrowmake/fitq`](https://github.com/Morrowmake/fitq)) is also supported in `opengfx1030/vllm-rdna` on `4x Radeon PRO V620`.

| Property | Scope |
|---|---|
| **Status** | **CLI default (`--format-version 6.1`); `"6.0"` qualified (`Qwen4-35B-A3B-HI2-v6-4bpw`, `vllm-rdna` `#270`)** |
| **Supported Tracks** | **Default: `HI2 v6.1`** (`u24_trellis` + `blk_k=128`); **Supported fast track: scalar `HI2 v5.0`** (`--format-version 5.0`, `vllm-rdna` PRs `#265`–`#268`); **`HI2 v6.0`** read/validation compat; **`.fitq` runtime** (`vllm-rdna` PRs `#261`, `#263`) |
| **v6 Track** | **RDNA2-native `u24` zero-mean `int8` vector trellis (`HI2 v6.0`)** (`bench_trellis_sqnr.py`, `bench_v6_quality_frontier.py`, `bench_v6_perm_codebooks.py`, `hi2v6_viterbi_hip.hip`, `eval_lfm3_v5_vs_v6.py`, `eval_lfm3_partb_a8_qad.py`, `eval_lfm3_partb2_clean.py`) |
| **Primary Targets** | AMD RDNA2 (`gfx1030`: `v_mul_u32_u24` via `__umul24` + `v_dot4c_i32_i8` `sdot4`) and RDNA3 (`gfx1100`: `WMMA-INT8` + `int8` scratchpad GEMM) |
| **Core Architecture** | 1-cycle `__umul24` zero-mean `u24` trellis (`0` `v_mul_lo_u32`, `0` `a_sum`, `0` LDS decode) + `int8` scratchpad heavy prefill + Bitonic Top-128 HIP Viterbi + multi-width containers + non-destructive `qheal` |

---

## 1. Upstream Snapshot & Strategy (2026-12-06)

Both scalar `HI2 v5.0` (active default) and `FITQ v1` are qualified on `4x Radeon PRO V620 (gfx1030)` in `opengfx1030/vllm-rdna`, defining the decode, prefill, and quality bounds that `HI2 v6.0` addresses:

| System | Upstream Receipt | Measured Quality | Decode Throughput (`4x V620`) | Heavy Prefill / TTFT (`4x V620`) | Bottleneck Addressed by `v6` |
|---|---|---|---|---|---|
| **`HI2 v5.0` (Default)** (`4.0 bpw`, `Qwen4-35B-A3B`) | `hi2` PRs `#128`–`#135`; `vllm-rdna` PRs `#265`–`#266` | WikiText-2 `PPL 7.13` (`NLL 1.964`) | `MTP=2` `c=1`: `167.53` tok/s, `c=8`: `495.85–496.86` tok/s | `1k`: `4600.1` tok/s (`0.22 s`), `16k`: `4784.6` (`3.42 s`), `62k`: `5680.7` (`11.18 s`) | Scalar `gauss_lm_i8` loses `1.9–3.0 dB` SQNR below `3.5 bpw` vs vector trellis |
| **`FITQ v1`** (`3.90 bpw`, `Qwen3.8-Flash-Next`) | `vllm-rdna` PR `#261`, `#263` | `PPL 4.71`, `PPL_LONG 4.3890` | `c=1`: `49.31` tok/s (`MTP=0`), `c=8`: `214.16` tok/s | `16k` TTFT `6.35 s`, `64k` `26.65 s`, `128k` `43.23 s`; L0 EP4 `M=2048` `3449.0 us` | Quarter-rate `v_mul_lo_u32` (`4` cycles) + non-zero codebook mean (`a_sum` epilogue) |
| **`HI2 v6.0` Verified** | CPU SQNR + `LFM3-1.7B` GPU Eval ([`lfm3_1p7b_results.json`](../experiments/hi2_v6/lfm3_1p7b_results.json)) | `LFM3` `3.0 bpw` `PPL 22.46` beats `v5 4.0 bpw` (`23.00`); `2.5 bpw` (`27.34`) beats `v5 3.5 bpw` (`27.57`) | Shipped: zero-LDS `SPLIT_K` `__umul24` (`1` cycle) + `sdot4` | Shipped: `u24 -> int8` scratchpad + `v5` `gemm_w8a8_i8_rdna2` | `vllm-rdna` `#270`; `Qwen4-35B-A3B` 4 bpw `PPL 6.85`, `154.26 tok/s` c1 |

### Development & Promotion Pipeline

```mermaid
flowchart LR
    DEF["Active Default: HI2 v5.0 Scalar + HI2 v4.1 / FITQ v1"] --> PROD["Production vLLM Serving on 4x V620"]
    G0["Gate 0: CPU SQNR & Pareto Frontier (PASS)"] --> G1A["Gate 1A: gfx1030 HIP Viterbi ISA + LFM3-1.7B E2E Eval (PASS)"]
    G1A --> G1B["Gate 1B: Standalone gfx1030 Decode + Scratchpad Prefill Microbench"]
    G1B --> G2["Gate 2: Scale MoE Export + qheal Calibration Study"]
    G2 --> G3["Gate 3: Live 4x V620 pr_receipt.sh Qualification"]
```

---

## 2. Empirical CPU Rate-Distortion Proof (Gate 0)

Every candidate codec was measured on CPU (`float32`, `32` tiles of `256` weights for `kS <= 10`, `16` tiles for `kS = 12`, beam width `B = 256` unless noted) in [`bench_trellis_sqnr.py`](../experiments/hi2_v6/bench_trellis_sqnr.py) (`sqnr_results.json`) and [`bench_v6_quality_frontier.py`](../experiments/hi2_v6/bench_v6_quality_frontier.py) (`v6_frontier_results.json`). All `88/88` runs passed strict MSB-first circular bitstream roundtrip checks (`roundtrip_ok == True`), and `EXLR8` tables matched all 7 reference vectors from [`kindlingai/exlr8/FORMAT.md`](https://github.com/kindlingai/exlr8/blob/main/FORMAT.md).

### 2.1 Primary Gaussian (`seed=42`) & Secondary Post-FWHT Student-$t_5$ (`seed=1337`) SQNR

| `bpw` | Codec | Family | Shannon Upper | `gaussian` SQNR (`fix` / `opt` dB) | `fwht_t5` SQNR (`fix` / `opt` dB) | RDNA2 VALU / `4w` | Requires `a_sum`? |
|---|---|---|---|---|---|---|---|
| `1.5` | `u24_ih4` | `RDNA2 u24` (`kS_c=6, L=24`) | `9.031` | `8.098 / 8.111` | `—` | `12` (`2 __umul24`) | **`No` (`0`-mean)** |
| `1.5` | `u24_tri63` | `RDNA2 u24` (`kS_c=6, L=24`) | `9.031` | `8.149 / 8.162` | `—` | `8` (`2 __umul24`) | **`No` (`0`-mean)** |
| **`1.5`** | **`u24_tri` (v6 pick)** | **`RDNA2 u24` (`kS_c=6, L=24`)** | `9.031` | **`8.216 / 8.235`** | `—` | **`7` (`1 __umul24`)** | **`No` (`0`-mean)** |
| `2.0` | `gauss_lm_i8` | `HI2 v5.0` scalar | `12.041` | `9.403 / 9.463` | `9.294 / 9.389` | `6` (`0` mul) | `No` |
| `2.0` | `fitq_syav` (`t2`) | `FITQ v1` (`L=32, B=256`) | `12.041` | `10.950 / 11.002` | `11.114 / 11.159` | `8` (`1 v_mul_lo_u32`) | `Yes` (`+421`) |
| `2.0` | `u24_ih4_L16` | `RDNA2 u24` (`L=16`, exact) | `12.041` | `10.978 / 10.998` | `10.913 / 10.934` | `12` (`2 __umul24`) | **`No`** |
| `2.0` | `u24_ih4` | `RDNA2 u24` (`L=24, B=256`) | `12.041` | `11.241 / 11.259` | `11.163 / 11.188` | `12` (`2 __umul24`) | **`No`** |
| `2.0` | `u24_syav` | `RDNA2 u24` (`L=24, B=256`) | `12.041` | `11.301 / 11.333` | `11.238 / 11.263` | `5` (`1 __umul24`) | `Yes` (`+421`) |
| **`2.0`** | **`u24_tri` (v6 pick)** | **`RDNA2 u24` (`kS_c=8, L=24`)** | `12.041` | **`11.331 / 11.352`** | **`11.253 / 11.278`** | **`7` (`1 __umul24`)** | **`No`** |
| `2.0` | `exlr8_mcg_e4m3` | `EXLR8 v4` (`L=16`, exact) | `12.041` | `11.346 / 11.373` | `11.297 / 11.317` | `24` (table/fp8) | `No` |
| `2.0` | `exlr8_mul1_f16` | `EXLR8 v4` (`L=16`, exact) | `12.041` | `11.484 / 11.511` | `11.399 / 11.424` | `24` | `Yes` (`-1534`) |
| `2.5` | `gauss_lm_i8` | `HI2 v5.0` scalar (`50/50`) | `15.052` | `11.299 / 11.363` | `10.903 / 11.064` | `8` (`0` mul) | `No` |
| `2.5` | `u24_tri_f1` (`f=1, d=4`) | `RDNA2 u24` (`kS_c=6`, `2.65x–3.35x` faster encode) | `15.052` | `13.919 / 13.936` | `13.973 / 13.992` | `10` (`1 __umul24`) | **`No`** |
| `2.5` | `fitq_syav` (`t2p5`) | `FITQ v1` (`L=32, B=128`) | `15.052` | `13.943 / 13.963` | `13.885 / 13.925` | `8` (`1 v_mul_lo_u32`) | `Yes` |
| `2.5` | `u24_ih4` | `RDNA2 u24` (`kS_c=10, B=128`) | `15.052` | `14.095 / 14.114` | `13.983 / 14.007` | `12` (`2 __umul24`) | **`No`** |
| `2.5` | `u24_syav` | `RDNA2 u24` (`kS_c=10, B=128`) | `15.052` | `14.116 / 14.132` | `14.050 / 14.090` | `5` (`1 __umul24`) | `Yes` |
| **`2.5`** | **`u24_tri` (v6 pick)** | **`RDNA2 u24` (`kS_c=10, B=128`)** | `15.052` | **`14.135 / 14.166`** | `13.989 / 14.004` | **`7` (`1 __umul24`)** | **`No`** |
| `3.0` | `gauss_lm_i8` | `HI2 v5.0` scalar | `18.062` | `14.770 / 14.947` | `14.542 / 14.776` | `6` (`0` mul) | `No` |
| `3.0` | `u24_ih4` | `RDNA2 u24` (`kS_c=12, B=64`) | `18.062` | `16.720 / 16.734` | `16.726 / 16.745` | `12` (`2 __umul24`) | **`No`** |
| `3.0` | `u24_syav` | `RDNA2 u24` (`kS_c=12, B=64`) | `18.062` | `16.873 / 16.901` | `16.814 / 16.847` | `5` (`1 __umul24`) | `Yes` |
| `3.0` | `fitq_syav` (`t3`) | `FITQ v1` (`L=32, B=64`) | `18.062` | `16.889 / 16.902` | `16.639 / 16.666` | `8` (`1 v_mul_lo_u32`) | `Yes` |
| `3.0` | `u24_tri63_f1` (`d=16`) | `RDNA2 u24` (`kS_c=8, f=1`) | `18.062` | `16.965 / 16.986` | `—` | `11` (`2 __umul24`) | **`No`** |
| `3.0` | `u24_tri` (`kS_c=12`) | `RDNA2 u24` (`B=64, n=16`) | `18.062` | `16.992 / 17.014` | `16.786 / 16.823` | `7` (`1 __umul24`) | **`No`** |
| **`3.0`** | **`u24_tri_f1` (v6 pick)** | **`RDNA2 u24` (`kS_c=8, f=1, d=6`)** | `18.062` | **`17.143 / 17.169`** | **`17.015 / 17.035`** | **`10` (`1 __umul24`)** | **`No`** |
| `3.0` | `exlr8_mcg_e4m3` | `EXLR8 v4` (`L=16`, exact) | `18.062` | `17.231 / 17.243` | `16.986 / 17.023` | `24` | `No` |
| `3.0` | `exlr8_mul1_f16` | `EXLR8 v4` (`L=16`, exact) | `18.062` | `17.313 / 17.331` | `17.224 / 17.272` | `24` | `Yes` |
| `3.5` | `gauss_lm_i8` | `HI2 v5.0` scalar (`50/50`) | `21.072` | `16.700 / 16.951` | `16.240 / 16.548` | `8` (`0` mul) | `No` |
| `3.5` | `u24_tri63_f2` (`d=8`) | `RDNA2 u24` (`kS_c=6, f=2`) | `21.072` | `19.418 / 19.438` | `—` | `12` (`2 __umul24`) | **`No`** |
| `3.5` | `u24_q2_zmean` | `RDNA2 u24` split (`1 __umul24`) | `21.072` | `19.677 / 19.699` | `19.577 / 19.624` | `11` (`1 __umul24`) | **`No`** |
| `3.5` | `fitq_q2` (`t3p5`) | `FITQ v1` (`L=24, B=256`) | `21.072` | `19.773 / 19.828` | `19.662 / 19.707` | `11` (`1 v_mul_lo_u32`) | `Yes` (`+21`) |
| **`3.5`** | **`u24_ih4_split` (v6 pick)** | **`RDNA2 u24` split (`kS_c=6, f=2`)** | `21.072` | **`19.953 / 19.983`** | **`19.821 / 19.850`** | `16` (`2 __umul24`) | **`No`** |
| `4.0` | `gauss_lm_i8` | `HI2 v5.0` scalar | `24.082` | `19.863 / 20.384` | `19.475 / 20.084` | `8` (`0` mul) | `No` |
| `4.0` | `u24_ih4_split` | `RDNA2 u24` split (`kS_c=8, f=2`) | `24.082` | `23.017 / 23.043` | `22.530 / 22.559` | `16` (`2 __umul24`) | **`No`** |
| **`4.0`** | **`u24_q2_zmean` (v6 pick)** | **`RDNA2 u24` split (`kS_c=8, f=2`)** | `24.082` | **`23.044 / 23.062`** | **`22.839 / 22.909`** | **`11` (`1 __umul24`)** | **`No`** |
| `4.0` | `exlr8_mcg_e4m3` | `EXLR8 v4` (`L=16`, exact) | `24.082` | `23.097 / 23.129` | `22.860 / 22.883` | `24` | `No` |
| `4.0` | `exlr8_mul1_f16` | `EXLR8 v4` (`L=16`, exact) | `24.082` | `23.375 / 23.400` | `23.166 / 23.183` | `24` | `Yes` |

Beam convergence check at `2.0 bpw` (`16` Gaussian tiles): `fitq_syav` improves `10.633 / 10.702 -> 10.884 / 10.929 -> 10.937 / 10.981 dB` across `B = 64 / 128 / 256`; `u24_ih4` improves `10.921 / 10.937 -> 11.147 / 11.154 -> 11.227 / 11.249 dB`. On HIP `Top-128` bitonic Viterbi (`32` Gaussian tiles), GPU encode matches CPU SQNR within `~0.1 dB` while reducing `3.0 bpw` from `12`-bit `B=64` to `8`-bit `B=128` (`171.44 ms` vs `369.81 ms` per `4096` tiles for `kS_c=10`).

### 2.2 Pareto Winners & Quarter-Bit Codebook Study

1. **`u24_tri` + finer `delta ∈ {2, 3}` covers `1.5–4.25 bpw` with lowest decode compute (`7–10` VALU/`4w`):** A single `v_mul_u32_u24` (`hi_nibble - lo_nibble`) produces an exact zero-mean triangular integer using `0` `v_mul_lo_u32` and `0` `a_sum`. Sweeping integer `delta ∈ {2, 3}` in [`bench_v6_perm_codebooks.py`](../experiments/hi2_v6/bench_v6_perm_codebooks.py) ([`perm_codebook_results.json`](../experiments/hi2_v6/perm_codebook_results.json)) pushed `u24_tri` to **`14.055 / 14.018 dB` (`kS_c=6, f=1, d=6` at `2.50 bpw`)**, **`17.209 dB` (`d=3` at `3.00 bpw`)**, **`23.196 / 22.846 dB` (`d=2` at `4.00 bpw`, beating `u24_q2z` `22.972` and `EXLR8 mcg-e4m3` `23.129`)**, and **`24.607 / 24.166 dB` (`kS_c=9, f=2, d=2` at `4.25 bpw`)**.
2. **`u24_p3sum` & `u24_p4sum` (`v_perm_b32` SGPR Gaussian tables) boost peak SQNR & expose QAD-tunable tables:** Replacing `u24_tri`'s nibble difference with `1 __umul24` + two symmetric zero-mean `int8` SGPR lookup tables (`CB3_A`, `CB3_B`, `16` bytes total for `u24_p3sum`, `10–12` VALU/`4w`; `CB4_A`, `CB4_B`, `32` bytes for `u24_p4sum`, `15–17` VALU/`4w`) eliminates triangular tail clipping (`max_over_std = 2.56σ` vs `2.30σ`, kurtosis `-0.41` vs `-0.61`):
   - `u24_p3sum` leads at **`2.00` (`11.367` vs `11.352 dB`)** and **`3.80 bpw` (`21.749 dB`)**; its `2.50 k=10` candidate (`14.064 dB`) trails the coarse `u24_tri_k2p5` (`14.135 dB`) and was never added to the registry, matching `EXLR8 mcg-e4m3` (`11.373 / 17.243 dB`) while keeping SGPR tables tunable during QAD (`0` extra runtime cycles).
   - `u24_p4sum` wins peak Gaussian SQNR at **`2.90` (`16.586 dB`)**, **`3.00` (`17.362 dB`, beating `EXLR8 mul1_f16` `17.331 dB`)**, **`3.20` (`18.419 dB`)**, and **`4.25 bpw` (`24.759 dB`)**.
3. **Quarter-bit tiers (`2.75 / 3.25 / 3.75`) beat `0.50`-bpw coarse mixtures:** Mixing neighboring `0.25`-bpw native widths at `2.90 / 3.20 / 3.80 bpw` adds **`+0.08 to +0.42 dB`** over `0.50`-bpw mixes (`3.20`: `18.419` vs `18.182`; `3.80`: `21.749` vs `21.328`).
4. **`u24_ih4s_k3p5` (`d=3`) holds `3.50 bpw`:** `19.973 / 19.996 dB` (`gaussian`) and `19.771 / 19.799 dB` (`fwht_student_t5`), using `16` VALU/`4w`.

### 2.3 Per-Bitrate (`N bpw`) Normative Selection Matrix (`2.0 .. 8.0 bpw`)

All recommendations below fit comfortably inside `gfx1030` V620 decode (`20.1–80.4` free VALU cycles/`4w` behind `400 GB/s` HBM at `M=1`) and `M=2048` scratchpad prefill (`0.00%–0.83%` ALU overhead vs `sdot4`). All `234/234` rows in [`perm_codebook_results.json`](../experiments/hi2_v6/perm_codebook_results.json) passed `10,000`-sample `v_perm_b32` SWAR + circular bitstream roundtrip checks (`roundtrip_ok == True`). For `4.25..8.0 bpw`, closed-loop `LFM3-1.7B` `A8 pertok` evaluation (`16` arms, [`lfm3_high_bpw_results.json`](../experiments/hi2_v6/lfm3_high_bpw_results.json)), real-weight matrix SQNR ([`high_bpw_sqnr_results.json`](../experiments/hi2_v6/high_bpw_sqnr_results.json)), and `gfx1030` Cold-HBM2 (`RING=40`, `160–640 MB > 128 MB` Infinity Cache) decode benchmarks ([`gfx1030_gemv_cold_results.json`](../experiments/hi2_v6/gfx1030_gemv_cold_results.json)) establish **`u24_p3sum` / `u24_p4sum` with `f=3..4` (`5.0–6.0 bpw`)** and **`mix_50_p4f4_plain8` / `plain7` (`7.0 bpw`)** as clear defaults, cutting `plain5`/`plain6` KL by `51.5%–60.3%` at only `+6.75%` (`+2.9 us`) Cold-HBM2 latency vs `plain6`, while refuting `50/50 plain6 + plain8` (`-1.2` to `-3.0 dB` worse than `plain7`).

| Target `bpw` | Fast Default (`<= 12` VALU/`4w`, `0`-LDS) | Max-Quality Pick (`<= 17` VALU/`4w`) | `LFM3` `A8` KL (`Fast` / `Max`) | Cold-HBM2 `M=1` (`us`) |
|---|---|---|---|---|
| **`2.00`** | `u24_tri_k2` (`k=8, f=0`, `7` VALU) | `u24_p3sum_k2` (`k=8, f=0`, `10` VALU, **QAD LUT**) | `0.5100` / **`0.4971`** (`c1/c2` QAD) | `25.56` (`u24_tri_k2`) |
| **`2.50`** | `u24_tri_f1_k2p5_d6` (`k=6, f=1, d=6`, `10` VALU) | **`u24_tri_k2p5`** (`k=10, f=0`, `7` VALU) | `0.3086` (`2.44` mix QAD) | `—` |
| **`3.00`** | `u24_tri_f1_k3_d3` (`k=8, f=1, d=3`, `10` VALU) | **`u24_p4sum_k3`** (`k=8, f=1, d=20`, `17` VALU) | `0.1560` / `0.1493` (`p3` PTQ) | `40.13` / `38.49` |
| **`3.50`** | `u24_q2z_k3p5` / `u24_p3sum_wide` | **`u24_ih4s_k3p5_d3`** (`k=6, f=2, d=3`, `16` VALU) | `0.0816` (`A16` `ih4s`) | `—` |
| **`4.00`** | **`u24_tri_f2_k4_d2`** (`k=8, f=2, d=2`, **`10` VALU**) | **`u24_tri_f2_k4_d2`** (`10` VALU — beats `p4sum` & `q2z`) | `—` (`23.20 dB` SQNR) | **`37.35`** |
| **`4.25`** | **`u24_tri_f2_k4p25_d2`** (`k=9, f=2, d=2`, `10` VALU) | **`u24_tri_f2_k4p25_d2`** (`-15.7%` KL vs `p4sum_k4p25`) | **`0.032413`** (beats `plain5` `0.035272`) | `—` |
| **`5.00`** | **`u24_p3sum_f3`** (`k=8, f=3, d=6`, `0`-LDS) | **`u24_p4sum_f3`** (`k=8, f=3, d=8`, reg SWAR) | `0.014321` / **`0.014007`** (`-60.3%` vs `plain5`) | `43.67` (`+4.2 us` vs `plain5`) |
| **`5.25`** | `0.75*p3_f3 + 0.25*p3_f4` | **`u24_p4sum_f3_k5p25`** (`k=9, f=3, d=8`) | `—` / **`0.010155`** (**beats `plain6` `6b`!**) | `—` |
| **`6.00`** | **`u24_p3sum_f4`** (`k=8, f=4, d=3`, `0`-LDS) | **`u24_p4sum_f4`** (`k=8, f=4, d=4`, reg SWAR) | `0.006209` / **`0.005825`** (`-54.5%` vs `plain6`) | **`46.15`** / `47.27` (`-17%` vs `plain8`) |
| **`7.00`** | `0.50*p3_f4 + 0.50*plain8` or `plain7` | **`mix_50_p4f4_plain8`** (`w1/w3@p4f4`) / **`u24_p4sum_f5`** | **`0.003811`** (`mix`) / **`0.003780`** (`p4f5`) | `51.42` (`plain7`) / `55.51` (`p4f5`) |
| **`8.00`** | **`plain8`** (direct signed `int8 [-127..+127]`, `0` VALU) | **`plain8`** (within `0.00044` KL of `BF16 rot128 A8` floor) | **`0.003035`** (`A8` floor `0.002595`) | `55.64` (`301.9 GB/s`) |

**Intermediate targets (`fast` vs `quality`, measured 2026-12-13).** The `quality` ladder anchors `2.50` on the coarse `u24_tri_k2p5`; the `fast` ladder keeps `u24_tri_f1_k2p5_d6` for its `2.65x–3.35x` faster encode. On six real `LFM3-1.7B` matrices (64 tiles each, rotated and row-normalized, CPU beam Viterbi) the coarse code is **`14.02 dB`** vs **`12.79 dB`** for the fine code at the same 20 words, and **`12.68 dB`** at `2.25` (`kS_c=9`, not yet a registered code). A `2.35` target now interpolates `2.00` `p3sum` → `2.50` coarse tri at `70%` high (`12.99–13.05 dB` mixed), instead of `2.00` → `2.75` (`≈12.54 dB`). Encode time is the only cost; decode stays one `__umul24` per `4` weights.

**Allocation granularity (why error spreading stops at 16 rows).** `allocate_v6_codes` assigns one code id per `16 x K` row-tile, ranked by `h_diag`-weighted energy (absolute error reduction is first-order proportional to row energy for a scale-invariant codec). The wire stores `tile_code_id` per `16 x 16` tile, but **mixing codecs within one row is not decodable today**: `row_scale` folds the codec's `sigma_c` and the per-row gain into one scalar, so a row has exactly one `sigma_c`. Per-tile mixing therefore needs a codec-neutral `row_scale` (store `row_std * g`, have the decoder multiply by `1/sigma_c[cid]` once per tile — one scalar select per `16 x 16`, no per-weight op). Until then, the measured per-tile gain (`13.19–13.36 dB` at `2.35` vs `12.55–12.76` uniform `2.25`) is not reachable without a v6.2 wire change.

---

## 3. Normative `HI2 v6.0` Codec & Wire Specification

### 3.1 Normative Code Family (`u24` Trellis + `plain6` + `plain8` + Row Tables)

`HI2 v6.0` uses `V = 4` weights per step (`64` steps per `16 x 16` tile, `L = 24` circular MSB-first coarse state window for trellis modes) and `plain6` / `plain8` scalar integer modes for `4.25..8.0 bpw`, decoding strictly to **signed `int8` (`[-127, +127]`, `-128` forbidden)** with zero `a_sum` bias:

| Code Name | `bpw` | Coarse (`L=24`) | `f` (Fine) | `W` (`u32` Words/Tile) | Byte Range | RDNA2 Decode Formula (`__umul24`, wrapping `u32`, `p = t & 3`) |
|---|---|---|---|---|---|---|
| `u24_tri_k1p5` | `1.5` | `kS_c = 6` (`W_c = 12`) | `0` | `12` (`48 B`) | `[-15, +15]` | `A = __umul24(x, K0[p]); q_s = (((A >> 4) & M4 \| S) - (A & M4)) ^ S` |
| `u24_tri_k2` | `2.0` | `kS_c = 8` (`W_c = 16`) | `0` | `16` (`64 B`) | `[-15, +15]` | Same (`1` `__umul24`, `7` VALU cycles/`4w`, `0` `a_sum`) |
| `u24_tri_f1_k2p5_d6` | `2.5` | `kS_c = 6` (`W_c = 12`) | `1` (`W_f = 8, d = 6`) | `20` (`80 B`) | `[-21, +21]` | `A = __umul24(x, K0[p]); hi = ((A >> 4) & M4) + f1 * 12u + S; q_s = (hi - ((A & M4) + 0x06060606u)) ^ S` |
| `u24_tri_k2p5` | `2.5` | `kS_c = 10` (`W_c = 20`) | `0` | `20` (`80 B`) | `[-15, +15]` | Same as `u24_tri_k2` |
| `u24_tri_f1_k2p75_d4` | `2.75` | `kS_c = 7` (`W_c = 14`) | `1` (`W_f = 8, d = 4`) | `22` (`88 B`) | `[-19, +19]` | Same (`delta = 4`, `f1 << 3`, subtract `0x04040404u`) |
| `u24_tri_f1_k3_d3` *(pref)* | `3.0` | `kS_c = 8` (`W_c = 16`) | `1` (`W_f = 8, d = 3`) | `24` (`96 B`) | `[-18, +18]` | Same (`delta = 3`, `f1 * 6u`, subtract `0x03030303u`) |
| `u24_tri_f1_k3` *(alt)* | `3.0` | `kS_c = 8` (`W_c = 16`) | `1` (`W_f = 8, d = 6`) | `24` (`96 B`) | `[-21, +21]` | Same (`delta = 6`, `f1 * 12u`, subtract `0x06060606u`) |
| `u24_tri_f2_k4_d2` | `4.0` | `kS_c = 8` (`W_c = 16`) | `2` (`W_f = 16, d = 2`) | `32` (`128 B`) | `[-21, +21]` | `hi = ((A >> 4) & M4) + (f2 << 2) + S; q_s = (hi - ((A & M4) + 0x06060606u)) ^ S` |
| `u24_tri_f2_k4p25_d2` | `4.25` | `kS_c = 9` (`W_c = 18`) | `2` (`W_f = 16, d = 2`) | `34` (`136 B`) | `[-21, +21]` | Same as `u24_tri_f2_k4_d2` |
| `u24_ih4s_k3p5_d3` | `3.5` | `kS_c = 6` (`W_c = 12`) | `2` (`W_f = 16, d = 3`) | `28` (`112 B`) | `[-39, +39]` | `pos = sum4(A); neg = sum4(B); q_s = ((pos + f2 * 6u + S) - (neg + 0x09090909u)) ^ S` |
| `u24_q2z_k4` *(alt)* | `4.0` | `kS_c = 8` (`W_c = 16`) | `2` (`W_f = 16, d = 4`) | `32` (`128 B`) | `[-21, +21]` | `c = sum4(A); r = c + (f2 << 2); q_s = ((r \| S) - 0x15151515u) ^ S` |
| `u24_p3sum_k2` | `2.0` | `kS_c = 8` (`W_c = 16`) | `0` | `16` (`64 B`) | `[-59, +59]` | `pa = perm(A_hi, A_lo, (A>>5)&M3); pb = perm(B_hi, B_lo, (A>>1)&M3); q_s = (pa + pb + 0x45454545u) ^ S` |
| `u24_p3sum_k2p75..k3p75` | `2.75–3.75` | `kS_c = 7..9` | `1` (`d=16,20`) / `2` (`d=10`) | `22–30` | `[-79, +79]` | Same `2x v_perm_b32` + `fine` term `f * 2*delta` - `(59 + delta*sym)` biased `+128`, `^ S` |
| `u24_p4sum_k3..k4p25` | `3.0–4.25` | `kS_c = 8..9` | `1` (`d=20`) / `2` (`d=10`) | `24–34` | `[-100, +100]` | Same via `2x` 3-perm ladders on `(A>>4)&M4` + `A&M4` (`CB4_A`, `CB4_B`, `15–17` VALU/`4w`) |
| `u24_p3sum_f3/k5p25` | `5.0–5.25` | `kS_c = 8..9` | `3` (`W_f=24, d=6`) | `40–42` | `[-98, +92]` | `cb_pct in {100, 125}` + centered `d*(f - 4)` (`0`-LDS, `-60%` KL vs `plain5`) |
| `u24_p4sum_f3/k5p25` | `5.0–5.25` | `kS_c = 8..9` | `3` (`W_f=24, d=8`) | `40–42` | `[-112, +104]` | Reg SWAR `p4sum` + `d*(f - 4)` (`5.25` beats `plain6` `6.0 bpw`!) |
| `u24_p3sum_f4` *(pref)* | `6.0` | `kS_c = 8` | `4` (`W_f=32, d=3`) | `48` (`192 B`) | `[-83, +80]` | `0`-LDS `p3sum` + `(tw[WC + (t>>1)] >> 4*(t&1)) & 15 - 8` (`+6.75%` Cold-HBM2 vs `plain6`) |
| `u24_p4sum_f4` *(max)* | `6.0` | `kS_c = 8` | `4` (`W_f=32, d=4`) | `48` (`192 B`) | `[-112, +108]` | Reg SWAR `p4sum` + `d*(f - 8)` (`-54.5%` KL vs `plain6`, `-17%` latency vs `plain8`) |
| `u24_p3sum_f5` / `p4sum_f5` | `7.0` | `kS_c = 8` | `5` (`W_f=40, d=2`) | `56` (`224 B`) | `[-121, +119]` | `cb_pct in {150, 100}` + centered `d*(f - 16)` (bit-masked split fine unpack) |
| `plain6` *(opt)* | `6.0` | Uncoded `i6` | `—` | `48` (`192 B`) | `[-31, +31]` | `3 u32 / 16 w` byte-lane unpack -> `((u_q \| S) - 0x20202020u) ^ S` (`5.75` VALU/`4w`, `0` LUT) |
| `plain7` *(opt)* | `7.0` | Uncoded `i7` | `—` | `56` (`224 B`) | `[-63, +63]` | `7 u32 / 32 w` masked byte-lane unpack -> `((u_q \| S) - 0x40404040u) ^ S` (`-64` forbidden) |
| `plain8` | `8.0` | Uncoded `i8` | `—` | `64` (`256 B`) | `[-127, +127]` | Direct signed `int8` load (`-128` forbidden; `0` unpack ops, inherits `HI2 v5.0` §2.4) |

Constants & SGPR tables: `M3 = 0x07070707u`, `M4 = 0x0F0F0F0Fu`, `S = 0x80808080u`, `sum4(Z) = (Z & M4) + ((Z >> 4) & M4)`, `K0 = (0x9C08B7u, 0x21C301u, 0xBE79B1u, 0x93FDEDu)`, `K1 = (0xA3BAE7u, 0x541CA5u, 0x64AA37u, 0xB0A0D3u)`, `f1 = (wf[t >> 3] >> (t & 7)) & 0x01010101u`, `f2 = (wf[t >> 2] >> (2 * (t & 3))) & 0x03030303u`. Default `u24_p3sum` SGPR tables: `CB3_A = (-38, -20, -10, -3, 3, 10, 20, 38)`, `CB3_B = (-21, -11, -5, -1, 1, 5, 11, 21)`. Default `u24_p4sum` tables: `CB4_A = (-54, -40, -30, -23, -17, -12, -7, -2, 2, 7, 12, 17, 23, 30, 40, 54)`, `CB4_B = (-26, -18, -14, -10, -7, -5, -3, -1, 1, 3, 5, 7, 10, 14, 18, 26)`. On QAD checkpoints, `CB3_A`/`CB3_B` can hold per-layer tuned signed `int8` overrides (`|CB3_A|+|CB3_B|+delta*sym <= 127`, symmetric 16 bytes/layer in SGPRs).

**Critical RDNA2 Hardware Constraint (`__umul24`, NEVER `__mul24`):** On AMD HIP (`gfx1030`), `__mul24(int, int)` is **signed** 24-bit and sign-extends bit `23` of either operand. Because `U24_K0`, `U24_K1`, and `24`-bit trellis state windows use bit `23` (`>= 0x800000`), HIP kernels MUST use **unsigned `__umul24(uint32_t, uint32_t)`** (`v_mul_u32_u24`). [`hi2v6_viterbi_hip.hip`](../experiments/hi2_v6/hi2v6_viterbi_hip.hip) compiled to `libhi2v6_viterbi.so` for `gfx1030` passed `llvm-readelf --notes` and ISA inspection with **`private_segment_fixed_size: 0` (`0` VGPR/SGPR spills)**, `158` `v_mul_u32_u24` instructions, `1` non-trellis `v_mul_lo_u32`, and **exact `diff = 0` output match** across all `u24` modes against the Python bitstream reference decoder.

**Zero Cross-Byte Borrow Guarantee:** Every SWAR subtraction/bias keeps all 4 byte lanes strictly within `[0, 255]` (`u24_tri_f1_k3`: `[107, 155]`; `u24_p3sum_k2`: `CB3_A+38 in [0, 76]`, `CB3_B+21 in [0, 42]`, total `pa+pb+69 in [69, 187]`; `u24_p4sum`: `[48, 208]`), executing bit-identically on RDNA2, RDNA3, NVIDIA, Metal, and CPU.

**Lookup-table compatibility:** Embeddings, `lm_head`, and PLE/engram tables keep `HI2 v5.0` unrotated `int8row` / `packedrow` (using `u24_tri` / `u24_p3sum` or `plain8`), plus optional `row-trellis` (independent `256`-weight tiles along each row with `1D FWHT-128` signs for single-row lookups).

### 3.2 Normative Reference Decoder & Conformance Vectors (`Python`, Ruff-Clean)

```python
import hashlib
import struct

U24_K0 = (0x9C08B7, 0x21C301, 0xBE79B1, 0x93FDED)
U24_K1 = (0xA3BAE7, 0x541CA5, 0x64AA37, 0xB0A0D3)
CB3_A = (-38, -20, -10, -3, 3, 10, 20, 38)
CB3_B = (-21, -11, -5, -1, 1, 5, 11, 21)
CB4_A = (-54, -40, -30, -23, -17, -12, -7, -2, 2, 7, 12, 17, 23, 30, 40, 54)
CB4_B = (-26, -18, -14, -10, -7, -5, -3, -1, 1, 3, 5, 7, 10, 14, 18, 26)
U24_SPECS = {
    "u24_tri_k1p5": (12, 6, 0, 0, 0, 100),
    "u24_tri_k2": (16, 8, 0, 0, 0, 100),
    "u24_tri_k2p5": (20, 10, 0, 0, 0, 100),
    "u24_tri_f1_k2p5": (20, 6, 1, 0, 4, 100),
    "u24_tri_f1_k2p5_d6": (20, 6, 1, 0, 6, 100),
    "u24_tri_f1_k2p75_d4": (22, 7, 1, 0, 4, 100),
    "u24_tri_f1_k3_d3": (24, 8, 1, 0, 3, 100),
    "u24_tri_f1_k3": (24, 8, 1, 0, 6, 100),
    "u24_tri_k3": (24, 12, 0, 0, 0, 100),
    "u24_tri_f2_k4_d2": (32, 8, 2, 0, 2, 100),
    "u24_tri_f2_k4p25_d2": (34, 9, 2, 0, 2, 100),
    "u24_ih4s_k3p5_d3": (28, 6, 2, 1, 3, 100),
    "u24_ih4s_k3p5": (28, 6, 2, 1, 4, 100),
    "u24_q2z_k4": (32, 8, 2, 2, 4, 100),
    "u24_p3sum_k2": (16, 8, 0, 3, 0, 100),
    "u24_p3sum_k2p75": (22, 7, 1, 3, 16, 100),
    "u24_p3sum_k3": (24, 8, 1, 3, 20, 100),
    "u24_p3sum_k3p25": (26, 9, 1, 3, 16, 100),
    "u24_p3sum_k3p75": (30, 7, 2, 3, 10, 100),
    "u24_p4sum_k3": (24, 8, 1, 4, 20, 100),
    "u24_p4sum_k3p25": (26, 9, 1, 4, 16, 100),
    "u24_p4sum_k4p25": (34, 9, 2, 4, 10, 100),
    "plain6": (48, 0, 0, 5, 0, 100),
    "plain8": (64, 0, 0, 6, 0, 100),
    "u24_p3sum_f3": (40, 8, 3, 3, 6, 100),
    "u24_p4sum_f3": (40, 8, 3, 4, 8, 100),
    "u24_p3sum_f3_k5p25": (42, 9, 3, 3, 6, 125),
    "u24_p4sum_f3_k5p25": (42, 9, 3, 4, 8, 100),
    "u24_p3sum_f4": (48, 8, 4, 3, 3, 100),
    "u24_p4sum_f4": (48, 8, 4, 4, 4, 100),
    "u24_p3sum_f5": (56, 8, 5, 3, 2, 150),
    "u24_p4sum_f5": (56, 8, 5, 4, 2, 100),
    "plain7": (56, 0, 0, 7, 0, 100),
}


def _stream_bit(words: list[int], total_bits: int, pos: int) -> int:
    idx = pos % total_bits
    return (words[idx >> 5] >> (31 - (idx & 31))) & 1


def _to_i8_tuple(word: int) -> tuple[int, int, int, int]:
    vals = []
    for lane in range(4):
        b = (word >> (8 * lane)) & 0xFF
        vals.append(b - 256 if b >= 128 else b)
    return (vals[0], vals[1], vals[2], vals[3])


def _fine_word_scalar(wf: list[int], fb: int, t: int) -> int:
    if fb <= 0:
        return 0
    bit_pos = t * fb
    wi = bit_pos >> 3
    sb = bit_pos & 7
    lo_b = min(fb, 8 - sb)
    lo_m = ((1 << lo_b) - 1) * 0x01010101
    val = (wf[wi] >> sb) & lo_m
    if lo_b < fb:
        hi_m = (((1 << (fb - lo_b)) - 1) << lo_b) * 0x01010101
        val |= (wf[wi + 1] << lo_b) & hi_m
    return val


def decode_tile_u24(code_name: str, raw_bytes: bytes) -> list[int]:
    """Decode one 256-weight HI2 v6 u24, plain6, plain7, or plain8 tile into signed int8 values."""
    total_words, ks_c, fb, fam, delta, cb_pct = U24_SPECS[code_name]
    if len(raw_bytes) != total_words * 4:
        raise ValueError(f"Expected {total_words * 4} bytes, got {len(raw_bytes)}")
    words = list(struct.unpack(f"<{total_words}I", raw_bytes))
    if fam == 5:
        out_p6: list[int] = []
        for g in range(16):
            w0, w1, w2 = words[3 * g], words[3 * g + 1], words[3 * g + 2]
            u0 = w0 & 0x3F3F3F3F
            u1 = ((w0 >> 6) & 0x03030303) | ((w1 & 0x0F0F0F0F) << 2)
            u2 = ((w1 >> 4) & 0x0F0F0F0F) | ((w2 & 0x03030303) << 4)
            u3 = (w2 >> 2) & 0x3F3F3F3F
            for u in (u0, u1, u2, u3):
                q_w = (((u | 0x80808080) - 0x20202020) & 0xFFFFFFFF) ^ 0x80808080
                out_p6.extend(_to_i8_tuple(q_w))
        return out_p6
    if fam == 7:
        out_p7: list[int] = []
        for g in range(8):
            ws = words[7 * g : 7 * g + 7]
            us = [
                ws[0] & 0x7F7F7F7F,
                ((ws[0] >> 7) & 0x01010101) | ((ws[1] << 1) & 0x7E7E7E7E),
                ((ws[1] >> 6) & 0x03030303) | ((ws[2] << 2) & 0x7C7C7C7C),
                ((ws[2] >> 5) & 0x07070707) | ((ws[3] << 3) & 0x78787878),
                ((ws[3] >> 4) & 0x0F0F0F0F) | ((ws[4] << 4) & 0x70707070),
                ((ws[4] >> 3) & 0x1F1F1F1F) | ((ws[5] << 5) & 0x60606060),
                ((ws[5] >> 2) & 0x3F3F3F3F) | ((ws[6] << 6) & 0x40404040),
                (ws[6] >> 1) & 0x7F7F7F7F,
            ]
            for u in us:
                q_w = (((u | 0x80808080) - 0x40404040) & 0xFFFFFFFF) ^ 0x80808080
                out_p7.extend(_to_i8_tuple(q_w))
        return out_p7
    if fam == 6:
        out_p8: list[int] = []
        for word in words:
            out_p8.extend(max(-127, v) for v in _to_i8_tuple(word))
        return out_p8
    cb3_a = (
        CB3_A if cb_pct == 100 else tuple(round(v * (cb_pct / 100.0)) for v in CB3_A)
    )
    cb3_b = (
        CB3_B if cb_pct == 100 else tuple(round(v * (cb_pct / 100.0)) for v in CB3_B)
    )
    wc = (64 * ks_c + 31) // 32
    bc = 64 * ks_c
    wf = words[wc:]
    out: list[int] = []
    for t in range(64):
        end_pos = (t + 1) * ks_c
        x = 0
        for off in range(24):
            x = (x << 1) | _stream_bit(words[:wc], bc, end_pos - 24 + off)
        p = t & 3
        a = (x * U24_K0[p]) & 0xFFFFFFFF
        fw = _fine_word_scalar(wf, fb, t)
        sym = (1 << fb) - 1 if fb > 0 else 0
        bias_asym = 1 << (fb - 1) if fb >= 3 else 0
        if fam == 0:
            hi = (a >> 4) & 0x0F0F0F0F
            lo = a & 0x0F0F0F0F
            hi_t = (hi + fw * (2 * delta) + 0x80808080) & 0xFFFFFFFF
            lo_t = (lo + (delta * sym) * 0x01010101) & 0xFFFFFFFF
            out.extend(_to_i8_tuple((hi_t - lo_t) ^ 0x80808080))
        elif fam == 1:
            b = (x * U24_K1[p]) & 0xFFFFFFFF
            pos = (a & 0x0F0F0F0F) + ((a >> 4) & 0x0F0F0F0F)
            neg = (b & 0x0F0F0F0F) + ((b >> 4) & 0x0F0F0F0F)
            hi_t = (pos + fw * (2 * delta) + 0x80808080) & 0xFFFFFFFF
            lo_t = (neg + (delta * sym) * 0x01010101) & 0xFFFFFFFF
            out.extend(_to_i8_tuple((hi_t - lo_t) ^ 0x80808080))
        elif fam == 2:
            c = (a & 0x0F0F0F0F) + ((a >> 4) & 0x0F0F0F0F)
            r = (c + (fw << 2)) & 0xFFFFFFFF
            out.extend(_to_i8_tuple(((r | 0x80808080) - 0x15151515) ^ 0x80808080))
        else:
            for lane in range(4):
                bk = (a >> (8 * lane)) & 0xFF
                val = (
                    cb3_a[(bk >> 5) & 7] + cb3_b[(bk >> 1) & 7]
                    if fam == 3
                    else CB4_A[(bk >> 4) & 15] + CB4_B[bk & 15]
                )
                if fb >= 3:
                    val += delta * (((fw >> (8 * lane)) & 0xFF) - bias_asym)
                elif fb > 0:
                    val += delta * (2 * ((fw >> (8 * lane)) & 0xFF) - sym)
                out.append(max(-127, min(127, val)))
    return out


def verify_conformance_tile(code_name: str) -> str:
    """Return sha256[:16] over canonical byte j = (37*j + 11) mod 256 tile."""
    total_words = U24_SPECS[code_name][0]
    raw = bytes((37 * j + 11) & 0xFF for j in range(total_words * 4))
    signed_vals = decode_tile_u24(code_name, raw)
    return hashlib.sha256(struct.pack("<256b", *signed_vals)).hexdigest()[:16]
```

Canonical 256-weight `int8` SHA-256 conformance digests (for `hi2 verify-spec --plant-fault`):

| Code Name | Total Bytes | `first_8` Signed `int8` | `sha256[:16]` (256 Little-Endian `i8`) |
|---|---|---|---|
| `u24_tri_k1p5` | `48` | `[9, -7, 0, 0, 5, -4, -12, -1]` | `ac1e0572f3861b42` |
| `u24_tri_k2` | `64` | `[-3, 7, 3, 4, 0, -6, 2, 1]` | `52aa85572bd6d815` |
| `u24_tri_k2p5` | `80` | `[-7, 1, 13, -5, 2, -1, -7, 4]` | `af8f8421fa1d2983` |
| `u24_tri_f1_k2p5` | `80` | `[13, -11, 4, -4, 9, -8, -16, 3]` | `145bc56c71b4d51a` |
| `u24_tri_f1_k2p5_d6` | `80` | `[15, -13, 6, -6, 11, -10, -18, 5]` | `24828e5aec149932` |
| `u24_tri_f1_k2p75_d4` | `88` | `[-6, -1, 8, -7, 8, -12, 6, 1]` | `934fdeda7cc747ed` |
| `u24_tri_f1_k3_d3` | `96` | `[0, 4, 6, 1, 3, -9, -1, 4]` | `23ef2317e0901688` |
| `u24_tri_f1_k3` | `96` | `[3, 1, 9, -2, 6, -12, -4, 7]` | `770bf811d8291f78` |
| `u24_tri_k3` *(opt)* | `96` | `[12, -4, 6, 9, 3, 9, -5, -8]` | `25556a9638f9285f` |
| `u24_tri_f2_k4_d2` | `128` | `[3, 1, 1, 6, 2, -12, 0, 3]` | `1a950769c30e8434` |
| `u24_tri_f2_k4p25_d2` | `136` | `[0, -4, -8, 12, -5, 11, -6, -4]` | `6043bbb6b0ba4de4` |
| `u24_ih4s_k3p5_d3` | `112` | `[15, -3, 15, -8, 4, -12, 6, 8]` | `033fed9425098676` |
| `u24_ih4s_k3p5` | `112` | `[18, -6, 14, -7, 5, -15, 5, 9]` | `ad7b35b9143e64bd` |
| `u24_q2z_k4` | `128` | `[0, 2, 6, -7, -3, -9, 7, 2]` | `d31a9430142d0a40` |
| `u24_p3sum_k2` | `64` | `[-21, 39, 25, -31, -15, -19, 25, 2]` | `c1b9507830961001` |
| `u24_p3sum_k2p75` | `88` | `[-17, -57, 2, -41, 14, -15, 17, -33]` | `6d03e0a039f15d42` |
| `u24_p3sum_k3` | `96` | `[-1, 19, 45, -51, 5, -39, 5, 22]` | `2c2f992c43aaa37b` |
| `u24_p3sum_k3p25` | `104` | `[24, -57, 40, -27, 1, 17, -43, 65]` | `5a6a7b3427b47734` |
| `u24_p3sum_k3p75` | `120` | `[-3, -71, -24, -15, -32, 11, 63, -79]` | `9a6bfaf8a0543caf` |
| `u24_p4sum_k3` | `96` | `[-6, 35, 55, -50, 3, -40, 17, 21]` | `78f1cc447ab39488` |
| `u24_p4sum_k3p25` | `104` | `[19, -72, 49, -17, -3, 19, -60, 84]` | `ef8702dc31b044b8` |
| `u24_p4sum_k4p25` | `136` | `[33, -86, 23, 9, -49, 45, -14, 38]` | `cce9b77be6282926` |
| `plain6` | `192` | `[-21, 16, -11, 26, 28, -16, 5, 25]` | `5f6e3a4eeb462ae4` |
| `plain8` | `256` | `[11, 48, 85, 122, -97, -60, -23, 14]` | `d343deca35b6990f` |
| `u24_p3sum_f3` | `160` | `[-27, 15, 31, -43, -33, -7, 13, 20]` | `2140be4f2253a30f` |
| `u24_p4sum_f3` | `160` | `[-34, 23, 43, -46, -41, -4, 21, 25]` | `8cf88a1ef9a8bf08` |
| `u24_p3sum_f3_k5p25` | `168` | `[4, -75, 36, -26, -6, 36, -16, 62]` | `288356f92c63f0a2` |
| `u24_p4sum_f3_k5p25` | `168` | `[-5, -88, 41, -17, -3, 27, -20, 68]` | `f6ed01b499d707ff` |
| `u24_p3sum_f4` | `192` | `[-12, 15, 16, -25, -27, -22, 28, 11]` | `1714b5d2d1867f58` |
| `u24_p4sum_f4` | `192` | `[-14, 23, 23, -22, -33, -24, 41, 13]` | `29b26d1b8709d769` |
| `u24_p3sum_f5` | `224` | `[-42, 59, 48, -27, -3, -54, 30, 12]` | `17f73364830504d6` |
| `u24_p4sum_f5` | `224` | `[-36, 55, 45, -10, 3, -46, 29, 11]` | `b74cb219368884c5` |
| `plain7` | `224` | `[-53, -16, 21, 58, -2, -56, 18, -36]` | `9c143510dc16532c` |

*Conforming implementations must include `--plant-fault` flags that corrupt one tile bit, one fine word, or one `int8row`/`qheal` sign/scale entry and verify `hi2 verify-spec` fails cleanly (exit non-zero).*

---

## 4. Real-Model Proof (`LiquidAI/LFM3-1.7B` on `par1-cs25` `gfx1030`)

End-to-end validation ran on `Radeon PRO V620 (gfx1030)` using [`eval_lfm3_v5_vs_v6.py`](../experiments/hi2_v6/eval_lfm3_v5_vs_v6.py) and `libhi2v6_viterbi.so` (`128` closed-loop `1024`-token calibration chunks, disjoint `143 x 2048` WikiText-2 test chunks, disjoint `24 x 512` held-out assistant/dialogue KL & Top-1 chunks). `LFM3-1.7B` has `24` layers (`12` `conv`, `6` `full_attention`, `6` `sliding_attention`), `1.4659B` quantized linear parameters (`5,726,208` tiles of `16 x 16`), and `262.1M` tied BF16 embeddings (`est_total_gib` includes BF16 embed/norms + quantized linear bytes + FP32 `row_scale`).

### 4.1 Quantitative Comparison (`HI2 v5.0` Scalar vs `HI2 v6.0` Trellis)

Full machine-readable receipt: [`lfm3_1p7b_results.json`](../experiments/hi2_v6/lfm3_1p7b_results.json). BF16 baseline: **`wikitext2_ppl = 20.0781`**, `est_total_gib = 3.22`.

| Arm | Variant / Codec | `eff_linear_bpw` | `est_total_gib` | Encode + Heal Time (`s`) | `A16` WikiText-2 PPL | `A16` Held-Out KL | `A16` Top-1 (`%`) | `A8 pertok` PPL / KL / Top-1 |
|---|---|---|---|---|---|---|---|---|
| `v5_2.0bpw` | `gauss_lm_i8` GPTQ | `2.0127` | `0.833` | `18.21 + 0` | `110.1872` | `1.223683` | `53.69` | `—` |
| `v5_2.5bpw` | `gauss_lm_i8` `50/50` | `2.5127` | `0.919` | `19.28 + 0` | `52.4599` | `0.713205` | `64.29` | `—` |
| `v5_3.0bpw` | `gauss_lm_i8` GPTQ | `3.0127` | `1.004` | `18.21 + 0` | `29.2716` | `0.296779` | `76.04` | `—` |
| `v5_3.5bpw` | `gauss_lm_i8` `50/50` | `3.5127` | `1.089` | `18.55 + 0` | `27.5667` | `0.226555` | `79.03` | `—` |
| `v5_4.0bpw` | `gauss_lm_i8` GPTQ | `4.0127` | `1.175` | `17.62 + 0` | `23.0019` | `0.107446` | `85.39` | `—` |
| `v6_2.0bpw_rot1_nosv` *(note)* | `u24_tri_k2` (`rot_out=1`, no `sv`) | `2.0127` | `0.833` | `161.43 + 0` | `49.0435` | `0.661858` | `65.63` | `—` |
| **`v6_2.0bpw_rot1`** | **`u24_tri_k2` (`rot_out=1`, `sv`)** | `2.0127` | `0.833` | `168.51 + 0` | **`46.1278`** | **`0.628450`** | **`65.78`** | `—` |
| `v6_2.0bpw_rot128_nosv` | `u24_tri_k2` (`rot_out=128`, no `sv`) | `2.0127` | `0.833` | `159.64 + 0` | `52.2179` | `0.692966` | `64.29` | `—` |
| `v6_2.0bpw_rot128` | `u24_tri_k2` (`rot_out=128`, `sv`) | `2.0127` | `0.833` | `167.91 + 0` | `49.4844` | `0.651261` | `64.78` | `—` |
| **`v6_2.0bpw_qheal`** | `u24_tri_k2` (`rot_out=128`) + KL `qheal` | `2.0127` | `0.833` | `161.91 + 269.36` | **`32.3548`** | `0.673945` | `64.04` | **`32.3834`** / `0.674064` / `64.20` |
| **`v6_2.5bpw`** | **`u24_tri_k2p5` (`kS_c=10`)** | `2.5127` | `0.919` | `467.57 + 0` | **`27.3401`** | **`0.286486`** | **`76.04`** | `—` |
| `v6_2.5bpw_fast` | `u24_tri_f1_k2p5` (`kS_c=6, f=1`) | `2.5127` | `0.919` | `139.57 + 0` | `29.9240` | `0.319354` | `74.88` | `—` |
| **`v6_mixed_2.5bpw`** | Mixed (`3.0`/`2.0`/`3.5` sensitivity) | `2.4429` | `0.907` | `176.31 + 0` | **`27.9647`** | `0.317366` | `75.34` | `—` |
| **`v6_mixed_2.5bpw_qheal`** | Mixed `2.44` + KL `qheal` | `2.4429` | `0.907` | `178.72 + 279.91` | **`25.2101`** | `0.534431` | `67.46` | **`25.2406`** / `0.535669` / `67.66` |
| **`v6_3.0bpw`** | **`u24_tri_f1_k3` (`kS_c=8, f=1`)** | `3.0127` | `1.004` | `220.40 + 0` | **`22.4647`** | `0.154264` | `82.31` | **`22.4543`** / `0.155964` / `82.32` |
| **`v6_3.5bpw`** | **`u24_ih4s_k3p5` (`kS_c=6, f=2`)** | `3.5127` | `1.089` | `141.31 + 0` | **`22.7157`** | **`0.081566`** | **`87.43`** | `—` |

### 4.2 Real-Model Conclusions

1. **`HI2 v6.0` gains a full `1.0 bpw` quality-per-size advantage over `HI2 v5.0`:** **`v6_3.0bpw`** (`22.4647` PPL) beats **`v5_4.0bpw`** (`23.0019` PPL), **`v6_2.5bpw`** (`27.3401` PPL) beats **`v5_3.5bpw`** (`27.5667` PPL), and **`v6_3.5bpw`** improves KL/Top-1 over **`v5_4.0bpw`** (`0.081566` vs `0.107446` KL; `87.43%` vs `85.39%` Top-1). At `2.01 bpw`, `v6_2.0bpw_rot1` cuts WikiText-2 PPL by `58.1%` vs `v5_2.0bpw` (`110.1872 -> 46.1278`).
2. **`rot_out=1` outperforms `rot_out=128` on dense output/down projections:** Keeping natural output rows unrotated (`rot_out=1`) lets per-row `row_scale` absorb output-channel outlier magnitudes (`46.1278` vs `49.4844` PPL at `2.01 bpw`) and removes the output FWHT step; restrict `rot_out=128` to **routed MoE `down_proj` reductions** where `top_k` summation amortizes one shared unrotation (`v5` / `EXLR8` contract).
3. **`post_ldlq_sv` is a free win:** Closed-form column/row residual refinement (`alpha in [0.5, 2.0]`) improves PPL across both rotation modes (`52.2179 -> 49.4844` on `rot128`; `49.0435 -> 46.1278` on `rot1`) at zero inference overhead.
4. **Mixed-width hits the sweet spot cleanly (`2.4429 bpw`):** Pairing `3.5 bpw` attention / `3.0 bpw` `w2` + `out_proj` / `2.0 bpw` `w1+w3+in_proj` achieves `27.9647` PPL in `176.31 s` encode time (`2.65x` faster than uniform `u24_tri_k2p5`).
5. **Non-destructive `qheal` requires unit `scale_mult` and diverse QAD data:** Optimizing a unit-initialized multiplier (`row_scale * scale_mult`) preserves every frozen `q_i8` checksum (`diff = 0`) and cuts WikiText-2 PPL from `49.4844 -> 32.3548` (`2.01 bpw`) and `27.9647 -> 25.2101` (`2.44 bpw`). Critically, optimizing raw `row_scale` (`~5e-4..2e-3`) directly with `AdamW(lr=1e-3)` corrupts scales (`725.07` PPL), and single-domain (`128` chat docs) healing shifted held-out chat KL (`0.3174 -> 0.5344`), proving `qheal` must use unit multipliers and mixed-domain calibration.
6. **`A8 pertok` matches `A16` within `<= 0.031` PPL (`0.12%`):** Across `v6_3.0bpw` (`22.4647 vs 22.4543`), `v6_2.0bpw_qheal` (`32.3548 vs 32.3834`), and `v6_mixed_2.5bpw_qheal` (`25.2101 vs 25.2406`), symmetric per-token `int8` activation quantization (`sdot4` contract) is lossless.

### 4.3 Part B & Part B2: `A8 pertok` Calibration, `u24_p3sum`, & Clean `RFS-Act` QAD

End-to-end `A8 pertok` (`v_dot4c_i32_i8` `sdot4`) ablation across `14` arms in [`lfm3_partb_a8_qad_results.json`](../experiments/hi2_v6/lfm3_partb_a8_qad_results.json) via [`eval_lfm3_partb_a8_qad.py`](../experiments/hi2_v6/eval_lfm3_partb_a8_qad.py) (`b0..b9`) and [`eval_lfm3_partb2_clean.py`](../experiments/hi2_v6/eval_lfm3_partb2_clean.py) (`c1, c2, c4, c5`; pre-QAD `ptq_a8_pertok` shown where measured, `BF16` PPL `20.0781`):

| Arm | `eff_bpw` | Configuration | Pre-QAD `A8` PPL / KL / Top-1 | Final `A8 pertok` PPL | Final `A8` KL | Final `A8` Top-1 | `A16` PPL |
|---|---|---|---|---|---|---|---|
| `b0_2p0_base_a8` | `2.0127` | `u24_tri_k2` + inner `svh` (`A8` baseline) | `—` | `56.4381` | `0.727267` | `63.08%` | `56.3501` |
| `b1_2p0_outer_svh` | `2.0127` | + Outer `svh` (equalize before `H_out`) | `—` | `50.4396` | `0.654921` | `64.87%` | `—` |
| **`b2_2p0_gptaq_a8`** | `2.0127` | **+ `A8`-aware `GPTAQ` ($G = X_{\text{clean}}^\top X_{A8}$)** | `—` | **`37.9259`** | **`0.590530`** | **`66.34%`** | `—` |
| `b3_2p0_sink_revsmooth` | `2.0127` | `b2` + sink-clamped `H` + reverse SmoothQuant `suh` | `—` | `42.6982` | `0.657218` | `64.62%` | `—` |
| `b4_2p0_rot256_magr` | `2.0127` | `b3` + `rot_in=256` + zigzag + `MagR` | `—` | `45.4763` | `0.646376` | `64.97%` | `—` |
| `b5_2p0_p3sum` | `2.0127` | `b3` stack + `u24_p3sum_k2` (`mode 9`) | `—` | `42.0576` | `0.685491` | `63.80%` | `—` |
| `b6_2p0_p3sum_qad_a8` | `2.0127` | `b5` + legacy QAD (`suh` + `clip_ratio` + `CB3`) | `—` | `32.8489` | `0.668122` | `64.12%` | `32.8281` |
| `b7_2p0_tri_qad_a8` | `2.0127` | `b3` + legacy QAD (`u24_tri_k2`) | `—` | `33.2978` | `0.675498` | `63.90%` | `33.2806` |
| `b8_2p44_mixed_partb_qad_a8` | `2.4429` | `b3` + `2.44` mixed (`p3`) + legacy QAD | `—` | `25.5862` | `0.468558` | `69.38%` | `25.5498` |
| `b9_3p0_p3sum_partb_qad_a8` | `3.0127` | `b3` + `u24_p3sum_k3` + legacy QAD | `—` | `22.0444` | `0.359070` | `72.99%` | `22.0194` |
| **`c1_2p0_b2_tri_qad`** | `2.0127` | **`b2` + `u24_tri_k2` + clean `A8` `RFS-Act` QAD (`289 s`)** | `37.9259` / `0.590530` / `66.34%` | **`29.1939`** | `0.510034` | `68.44%` | `29.1583` |
| **`c2_2p0_b2_p3sum_qad`** | `2.0127` | **`b2` + `u24_p3sum_k2` + clean QAD (`CB3` 256-stripe LUT)** | `44.1971` / `0.602694` / `66.44%` | `30.0509` | **`0.497137`** | **`68.98%`** | `30.0226` |
| **`c4_2p44_b2_mixed_qad`** | `2.4429` | **`b2` + `2.44` mixed (`p3`/`tri`) + clean `A8` `RFS-Act` QAD** | `28.7749` / `0.300753` / `75.71%` | **`23.9685`** | **`0.308556`** | **`74.67%`** | `23.9448` |
| `c5_3p0_b2_p3sum_qad` | `3.0127` | `b2` + `u24_p3sum_k3` + clean `A8` `RFS-Act` QAD | `26.6849` / **`0.149334`** / **`82.41%`** | `23.4683` | `0.185536` | `80.05%` | `23.4679` |

1. **Outer `svh` + `A8`-aware asymmetric Block-LDLQ (`GPTAQ`) delivers `-18.51` PPL at zero runtime cost:** Moving row scaling outside `H_out` (`b1`: `56.4381 -> 50.4396` PPL, KL `0.727267 -> 0.654921`) and shifting targets toward `G = X_clean^T X_a8` (`b2`: `-> 37.9259` PPL, KL `0.590530`, Top-1 `66.34%`) beats Part A's best unhealed `2.01 bpw` arm (`46.1278` PPL) by `-8.20` PPL with zero QAD and zero decode/prefill overhead.
2. **Clean `A8` `RFS-Act` (`A=0.06`) mixed-domain QAD sets a new `<= 2.5 bpw` Pareto frontier:** Fixing `clip_ratio=1.0`, removing `suh`, training only `scale_mult + norm` (`lr=5e-4`) plus `CB3_A/B` (`lr=1e-2` via 256-stripe backward, `2.55x` faster than 64-bucket `scatter_add_`) drops `2.01 bpw` `u24_tri_k2` (`c1`) to **`29.1939` PPL / `0.510034` KL / `68.44%` Top-1** (matching `3.01 bpw` scalar `HI2 v5.0` `29.2716` PPL), while `u24_p3sum_k2` (`c2`) achieves the best `2.01 bpw` KL (**`0.497137`**) and Top-1 (**`68.98%`**). At `2.4429 bpw`, `c4` hits **`23.9685` PPL / `0.308556` KL / `74.67%` Top-1** (beating `3.51 bpw` scalar `HI2 v5.0` `27.5667` PPL by `-3.60` PPL).
3. **Bitrate-adaptive QAD policy (`<= 2.75 bpw` vs `>= 3.0 bpw`):** Clean `RFS-Act` QAD (`lr=5e-4`) is mandatory at `<= 2.75 bpw`. At `>= 3.0 bpw`, PTQ alone is already near-BF16 (`v6_3.0bpw` `u24_tri_f1_k3`: `22.4543` PPL / `0.155964` KL / `82.32%` Top-1; `c5` `u24_p3sum_k3` PTQ: **`0.149334` KL / `82.41%` Top-1**), whereas `lr=5e-4` + `CB3` QAD (`c5`) traded chat KL (`0.149334 -> 0.185536`) for Wiki PPL (`26.6849 -> 23.4683`). `>= 3.0 bpw` deployments still run QAD over every matrix; they use the low-LR (`<= 1e-4`) `scale_mult + norm` heal instead of the `5e-4` `CB3` pass. PTQ-only is not a production path.
4. **Tight `A8 pertok` (`sdot4`) vs `A16` parity across every QAD arm:** Post-QAD `A8 pertok` stays within `0.002%–0.14%` of `A16` (`c1`: `0.12%`, `c2`: `0.09%`, `c4`: `0.10%`, `c5`: `0.002%`).
5. **Dropping `sink_revsmooth`, `rot256+MagR`, trainable `suh`, and noisy `clip_ratio` `(1-g)` backward is critical:** Compared against legacy Part B (`b7`/`b8`), the clean `b2` stack improved `2.01 bpw` QAD by `-4.10` PPL (`33.2978 -> 29.1939`) and `-24.5%` KL (`0.675498 -> 0.510034`), and `2.44 bpw` QAD by `-1.62` PPL (`25.5862 -> 23.9685`) and `-34.1%` KL (`0.468558 -> 0.308556`).

### 4.4 Suite A / B2 / C (`4.25–8.0 bpw` Cold-HBM2 & Closed-Loop `LFM3-1.7B` `A8 pertok` Frontier)

Across real `gfx1030` Cold-HBM2 `4096×4096` `M=1` GEMV (`RING=40`, `160–640 MB > 128 MB` Infinity Cache, `bench_gfx1030_gemv_cold.hip`, [`gfx1030_gemv_cold_results.json`](../experiments/hi2_v6/gfx1030_gemv_cold_results.json)) and `16`-arm closed-loop `LFM3-1.7B` PTQ (`eval_lfm3_high_bpw.py`, [`lfm3_high_bpw_results.json`](../experiments/hi2_v6/lfm3_high_bpw_results.json)), empirical evidence overturns three earlier assumptions:

1. **Refuted: Warm-L3 vs Cold-HBM2 latency penalty on `p3sum`/`p4sum`:** A single `4096×4096` tile (`6–16.8 MB`) fits in V620's `128 MB` Infinity Cache, making `u24_p3sum_f4` appear `+59%` slower than `plain6` (`24.75 vs 15.51 us`). Under real LLM Cold-HBM2 streaming, `u24_p3sum_f4` takes **`46.15 us` vs `plain6` `43.23 us` — only `+6.75%` (`+2.9 us`) overhead** (and `17%` faster than `plain8` `55.64 us`) while cutting `A8 pertok` KL by **51.5%** (`0.006209` vs `0.012810`).
2. **Refuted: `50/50 plain6 + plain8` (`7.0 bpw`):** Loses `-1.2` to `-3.0 dB` matrix SQNR vs `plain7` (`32.85 / 32.64 / 34.28 dB` vs `35.80 / 35.42 / 35.49 dB`). Meanwhile **`mix_50_p4f4_plain8`** (`6.9826 bpw`, `w1/w3` at `u24_p4sum_f4`, rest `plain8`) achieves **`0.003811` `A8` KL / `97.20%` Top-1**, beating `plain7` (`0.004931`) and `u24_p3sum_f5` (`0.004081`).
3. **Refuted: `u24_p4sum_k4p25` over `u24_tri_f2_k4p25_d2` at `4.25 bpw` under Top-128 HIP Viterbi:** On real `LFM3-1.7B`, `u24_tri_f2_k4p25_d2` (`KL=0.032413`, `PPL=20.8964`, `Top-1=91.87%`) beats `u24_p4sum_k4p25` (`KL=0.038450`, `PPL=21.2765`, `Top-1=91.14%`) AND beats `5.0 bpw plain5` (`KL=0.035272`). Both `fast` and `quality` ladders therefore lock `4.25 bpw -> u24_tri_f2_k4p25_d2`.

| Arm | Codec / Strategy | `eff_bpw` | `A8` PPL | `A8` Held-Out KL | `A8` Top-1 | `A16` PPL / KL | Matrix SQNR `lfm3` (`dB`) | Cold-HBM2 `M=1` (`us`) |
|---|---|---|---|---|---|---|---|---|
| `bf16_ref` (`raw_a16`) | Unquantized BF16 | `16.0000` | `20.0781` *(A16)* | `0.000000` | `100.00%` | `20.0781` / `0.000000` | `∞` | `—` |
| `bf16_ref` (`raw_a8`) | BF16 weights + raw A8 pertok | `16.0000` | `20.4210` | `0.025232` | `92.91%` | `—` | `—` | `—` |
| `bf16_ref` (`rot128_a8`) | BF16 + `FWHT-128` `A8` floor | `16.0000` | `20.1042` | **`0.002595`** | `97.53%` | `—` | `—` | `—` |
| **`plain8`** | Scalar signed `int8` (`qmax=127`) | `8.0127` | `20.0845` | **`0.003035`** | `97.26%` | `20.0751` / `0.002636` | `41.44` | `55.64` (`301.9 GB/s`) |
| `u24_p4sum_f5` | `p4sum` + `f=5` (`d=2`) | `7.0127` | `20.1422` | **`0.003780`** | `96.96%` | `20.1194` / `0.003036` | **`37.94`** | `55.51` |
| `mix_50_p4f4_plain8` | `w1/w3 @ p4f4`, rest `@ plain8` | `6.9826` | `20.0276` | **`0.003811`** | **`97.20%`** | `19.9583` / `0.003592` | `37.52` | `~51.5` *(mix)* |
| `u24_p3sum_f5` | `p3sum` + `f=5` (`d=2`, `0`-LDS) | `7.0127` | `20.2026` | `0.004081` | `97.07%` | `20.1227` / `0.002916` | `37.10` | `55.54` |
| `plain7` | Scalar `int7` (`qmax=63`) | `7.0127` | `19.9210` | `0.004931` | `96.67%` | `19.9747` / `0.004584` | `35.49` | `51.42` |
| **`u24_p4sum_f4`** | `p4sum` + `f=4` (`d=4`) | `6.0127` | `20.1465` | **`0.005825`** | `96.37%` | `20.1137` / `0.004829` | **`33.81`** | `47.27` |
| **`u24_p3sum_f4`** | `p3sum` + `f=4` (`d=3`, `0`-LDS) | `6.0127` | `20.2143` | **`0.006209`** | **`96.53%`** | `20.2063` / `0.005511` | `33.45` | **`46.15`** (`-17%` vs `p8`) |
| `plain6` | Scalar `int6` (`qmax=31`) | `6.0127` | `20.2432` | `0.012810` | `94.92%` | `20.2647` / `0.011997` | `29.68` | `43.23` |
| **`u24_p4sum_f3_k5p25`** | `p4sum` + `k=9, f=3, d=8` | `5.2627` | **`20.0677`** | **`0.010155`** | **`95.20%`** | `20.0654` / `0.009622` | **`29.72`** | `—` |
| `u24_p3sum_f3_k5p25` | `p3sum` + `k=9, f=3, d=6` | `5.2627` | `20.3437` | `0.012896` | `94.64%` | `20.3359` / `0.012096` | `29.36` | `—` |
| **`u24_p4sum_f3`** | `p4sum` + `f=3` (`d=8`) | `5.0127` | `20.3181` | **`0.014007`** | **`94.45%`** | `20.3217` / `0.014006` | **`28.19`** | `—` |
| **`u24_p3sum_f3`** | `p3sum` + `f=3` (`d=6`, `0`-LDS) | `5.0127` | **`19.7882`** | **`0.014321`** | `94.45%` | `19.8517` / `0.013791` | `27.92` | **`43.67`** |
| `plain5` | Scalar `int5` (`qmax=15`) | `5.0127` | `20.7481` | `0.035272` | `91.54%` | `20.6637` / `0.034737` | `24.05` | `39.47` |
| **`u24_tri_f2_k4p25_d2`** | `tri` + `k=9, f=2, d=2` | `4.2627` | **`20.8964`** | **`0.032413`** | **`91.87%`** | `20.9031` / `0.031558` | **`24.07`** | `—` |
| `u24_p4sum_k4p25` | `p4sum` + `k=9, f=2, d=10` | `4.2627` | `21.2765` | `0.038450` | `91.14%` | `21.2635` / `0.037630` | `21.59` *(B=32)* | `—` |

### 4.5 Arithmetic MoE VRAM Capacity Sizing (`4x` & `8x Radeon PRO V620`)

Using `bytes = 1.015 * (routed_B * r_bpw / 8 + shared_B * d_bpw / 8 + embed_B * 2)` (`1.5%` headroom for FP32 `row_scale` / `suh` + `qheal` manifest, `1 GiB = 1024^3` B), `HI2 v6.0` expands deployable MoE envelopes on `4x V620 (128 GiB)` and `8x V620 (256 GiB)`:

| MoE Profile (Routed + Shared + Embed BF16) | `v5.0 (4.0 bpw)` | `v6.0 (3.5 bpw)` | `v6.0 (3.0 bpw)` | `v6.0 (2.44 mixed)` | `v6.0 (2.01 bpw)` |
|---|---|---|---|---|---|
| **`120B` MoE** (`115B` routed, `3.5B` attn, `1.5B` embed) | `58.84 GiB` (`+69.2 GiB` on `4x`) | `52.05 GiB` (`+76.0 GiB` on `4x`) | `45.26 GiB` (`+82.7 GiB` on `4x`) | `37.48 GiB` (`+90.5 GiB` on `4x`) | `31.43 GiB` (`+96.6 GiB` on `4x`) |
| **`235B` MoE** (`228B` routed, `5.0B` attn, `2.0B` embed) | `113.91 GiB` (`+14.1 GiB` on `4x`) | `100.44 GiB` (`+27.6 GiB` on `4x`) | `86.97 GiB` (`+41.0 GiB` on `4x`) | `71.66 GiB` (`+56.3 GiB` on `4x`) | `59.78 GiB` (`+68.2 GiB` on `4x`) |
| **`400B` MoE** (`390B` routed, `8.0B` attn, `2.0B` embed) | `191.89 GiB` (OOM on `4x`; `+64.1 GiB` on `8x`) | `168.85 GiB` (OOM on `4x`; `+87.2 GiB` on `8x`) | `145.81 GiB` (OOM on `4x`; `+110.2 GiB` on `8x`) | **`119.67 GiB` (`+8.3 GiB` on `4x`)** | **`99.37 GiB` (`+28.6 GiB` on `4x`)** |
| **`587B` MoE** (`573B` routed, `11.0B` attn, `3.0B` embed) | `281.70 GiB` (OOM even on `8x`!) | `247.84 GiB` (`+8.2 GiB` on `8x`) | **`213.99 GiB` (`+42.0 GiB` on `8x`)** | **`175.62 GiB` (`+80.4 GiB` on `8x`)** | **`145.84 GiB` (`+110.2 GiB` on `8x`)** |

---

## 5. Low-Cost Prefill Execution Architecture (Combining `v5`, `FITQ`, `EXLR8`)

To eliminate `FITQ`'s `v_mul_lo_u32` prefill drag while matching or exceeding `HI2 v5.0`'s prefill (`4600–5680` tok/s on `4x V620`), `HI2 v6.0` pairs **shared layer rotations** (`exlr8` / `hi2v5`) with a **three-regime `sdot4` dispatch** that switches to **EXLR8-style native-operand scratchpad dequantization** whenever arithmetic intensity crosses `M >= M_dequant`:

```mermaid
flowchart TB
    IN["Input Activations X[M, K]"] --> ROT["Shared Per-Layer FWHT-rot_in (128/256/512) + A8 pertok (1x per token)"]
    ROT --> DISP{"Dispatch by Active Token Count M"}
    DISP -->|"Decode: M <= 24 (zero moe_align)"| D1["Direct-Pair SPLIT_K Fused u24 (__umul24) + sdot4 (0 LDS, 0 a_sum)"]
    DISP -->|"Medium Prefill / Routed MoE: 24 < M < M_dequant"| D2["Tiled BM=32 BN=128 BK=128 Fused u24 (__umul24) + sdot4 (4KB LDS A-stage)"]
    DISP -->|"Heavy Prefill: M >= M_dequant (16k-128k dense / hot experts)"| D3["EXLR8 Scratchpad Dequant: u24 -> 16-32 MiB int8 Buffer -> v5 gemm_w8a8_i8_rdna2"]
    D1 --> OUTCHK{"Projection Type"}
    D2 --> OUTCHK
    D3 --> OUTCHK
    OUTCHK -->|"gate / up (rot_out = 1)"| SWI["Fused SwiGLU + Second Layer Transform"]
    OUTCHK -->|"routed MoE down_proj (shared rot_out = 128)"| RED["Sum top_k Routed Outputs -> 1x Unrotate (FWHT-128) per Token"]
```

### Three-Regime Dispatch Roles

1. **Decode (`M <= 24`):** Uses `vllm-rdna` PR `#261`'s `fitq_map_eids_rdna2` + `SPLIT_K` direct-pair kernel design (`49.5 us` at `M=1` on `gfx1030`), replacing `v_mul_lo_u32` (`4` cycles) with `v_mul_u32_u24` (`__umul24`, `1` cycle) and dropping the `a_sum` reduction & epilogue offset. Storing `2.0–3.0 bpw` cuts MoE weight bytes by `25–50%` vs `4.0 bpw`.
2. **Medium Prefill (`24 < M < M_dequant`):** Uses a Wave32 `BM=32, BN=128, BK=128` LDS A-staged kernel (`32x` weight-decode amortization, `switch(code)` hoisted outside the `K`-loop, `FitqLanePlan` `v_alignbit_b32` 1-to-3 `__shfl` stream extraction). With `u24_tri`'s `1`-cycle `__umul24` (`7` VALU cycles/`4w` vs `FITQ` quarter-rate `v_mul_lo_u32`), ALU decode cost drops roughly in half before hitting heavy prefill.
3. **Heavy Dense / Hot-Expert Prefill (`M >= M_dequant`, threshold calibrated in Gate 1B, `~128–256` tokens):** `kindlingai/exlr8` decodes trellis weights into native FP8 MMA operands so large GEMMs pay **zero** trellis ALU inside the `M`-loop. For `gfx1030`/`gfx1100`, the native operand is **signed `int8` (`sdot4` / `WMMA-INT8`)** — matching `u24`'s decoded representation. A lightweight `hi2v6_decode_to_i8` kernel unpacks tiles sequentially into a reused `16–32 MiB` pre-allocated `int8` scratchpad feeding `vllm-rdna` PR `#265`'s `gemm_w8a8_i8_rdna2` (`sdot4`) prefill kernel (`4600–5680 tok/s`).
4. **Shared Rotations (`EXLR8` + `HI2 v5.0`):** `gate_proj` and `up_proj` share per-layer `rot_in in {128, 256, 512}` (`1x`/token A8 transform), `gate/up` and dense `down/o_proj` enforce `rot_out = 1`, while routed MoE `down_proj` uses deterministic `SEED_ROW` `rot_out = 128` summed over `top_k` experts before one `FWHT-128` unrotation per token.

---

## 6. Fast Quantizer (`exl3-fast-quant`), Multi-Width Container (`exlr8`), & `qheal`

```mermaid
flowchart LR
    HESS["Closed-Loop Quantized-Prefix FP64 Hessians + Shared Group Inverse (gate+up shared L)"] --> LDLQ["Batched Block-LDLQ + Warm 5-pt g_scale Search"]
    LDLQ --> VIT["gfx1030 True Top-128 LDS Bitonic-Sort 2-Pass Viterbi (__umul24, 0 Spills, 0 temp_edges)"]
    VIT --> SVOPT["Closed-Form post_ldlq_sv (Alpha = A^T H B / A^T H A clamped [0.5, 2.0])"]
    SVOPT --> STORE["Immutable Multi-Width Trellis Store (k1p5 / k2 / k2p5 / f1_k2p5 / f1_k3 / ih4s_k3p5 / plain8 + Sharding Rule)"]
    STORE -->|"Deploy-Time Manifest"| QH["qheal Manifest (.safetensors): Unit scale_mult * row_scale + norms on Mixed-Domain QAD (~1% Bytes)"]
    STORE -->|"Direct Load"| SERVE["vLLM Runtime (Base SHA-256 Checksum Verified, Memory-Mapped Slices)"]
    QH --> SERVE
```

### 6.1 Fast HIP Trellis Quantizer (Implemented in `hi2v6_viterbi_hip.hip` + `exl3-fast-quant` Principles)

1. **Zero global `temp_edges` via in-LDS bitonic Top-128 (`~32.6 KiB` LDS, `0` spills):** Instead of writing bit-packed `temp_edges` to global VRAM, `hi2v6_viterbi_hip.hip` runs a single workgroup (`256` threads) per tile in shared LDS with bitonic Top-128 state deduplication, `0` register spills, and parallel LDS backtracking (`45.5–192.4 ms` per `4096` tiles depending on `kS_c`, `109.7 ms` for `3.5 bpw`, `171.4 ms` for `u24_tri_f1_k3`, `121.0 ms` for `u24_tri_k2`).
2. **Concatenated `gate+up` & warm 5-point `g_scale` + `post_ldlq_sv` (`exl3-fast-quant` `v1.0`/`v1.1`):** Share Cholesky inverses per `group_map`, concatenate `w1 + w3` along `out_dim` (`-5.65 GiB` VRAM saving on 587B MoE), start `g_scale` from codec priors, and apply closed-form `post_ldlq_sv` (proven `-2.73` to `-2.92` PPL on `LFM3` `2.0 bpw`).
3. **Closed-loop `HI2 v5.0` Hessian discipline:** Quantize layer-by-layer on **quantized-prefix activations** with `FP64` Cholesky inversion and adaptive damping (`0.05 / 0.10 / 0.35`, cold-expert RTN fallback when `tokens < max(64, K)`).

#### Rejected Quantizer Experiments (`exl3-fast-quant`, `perm_codebook_results.json` & `LFM3` — Do Not Repeat)

| Rejected Idea | Source Receipt | Measured Outcome | Decision |
|---|---|---|---|
| Shortened Pass-1 warmup (`W64` vs `W128`) | `exl3-fast-quant` `v2_spark5_research.json` | `1.31x` faster kernel, **`+0.66%` worse MSE at `K=2`** | **Rejected** — keep full Pass-1 |
| Hessian-weighted `g_scale` heuristic | `exl3-fast-quant` `v2_spark5_research.json` | `+0.10%` worse `proxy_err` at `K=2` | **Rejected** — unweighted proxy MSE wins |
| Unfused 2-pass LDLQ | `exl3-fast-quant` `v2_spark5_research.json` | `2x` slower, `-0.33%` vs `-0.68%` for `post_ldlq_sv` | **Rejected** — single-pass + `post_ldlq_sv` |
| State XOR cross-mix (`x ^ (x >> 11)`) | [`perm_codebook_results.json`](../experiments/hi2_v6/perm_codebook_results.json) | **`-0.38 to -0.82 dB` SQNR across all 9 bitrates** | **Rejected** — breaks overlapping Markov Viterbi windows |
| Single 4-bit Lloyd-Max LUT (`u24_p4_lm`) | [`perm_codebook_results.json`](../experiments/hi2_v6/perm_codebook_results.json) | `-0.3 to -1.2 dB` vs `u24_tri`/`u24_p3sum` | **Rejected** — only `16` coarse levels vs `31–64` |
| Direct `AdamW(lr=1e-3)` on raw `row_scale` | `LFM3-1.7B` Run 1 | Scale jumps `50–200%`, PPL **`725.07` (`2.44 bpw`)** | **Rejected** — optimize unit `scale_mult` |
| Dense `rot_out=128` (with inner `row_scale`) | `LFM3-1.7B` [`lfm3_1p7b_results.json`](../experiments/hi2_v6/lfm3_1p7b_results.json) | `+3.36` PPL loss (`49.48` vs `46.13` at `2.01 bpw`) | **Rejected** unless using outer `svh` (`EXLR8`-style) |
| Sink-clamped `H` + reverse SmoothQuant `suh` (`b3`) | [`lfm3_partb_a8_qad_results.json`](../experiments/hi2_v6/lfm3_partb_a8_qad_results.json) | **`+4.77` PPL (`42.70` vs `37.93`) & `+0.067` KL vs `b2`** | **Rejected** — hurts LFM3 & adds `+1` mul |
| `rot_in=256` + zigzag perm + `MagR` (`b4`) | [`lfm3_partb_a8_qad_results.json`](../experiments/hi2_v6/lfm3_partb_a8_qad_results.json) | **`+7.55` PPL (`45.48` vs `37.93`) vs `b2`** | **Rejected** — breaks `FWHT-128` homogeneity |
| Trainable `suh` + noisy `clip_ratio` `(1-g)` backward in QAD | [`lfm3_partb_a8_qad_results.json`](../experiments/hi2_v6/lfm3_partb_a8_qad_results.json) | **`+0.08..0.16` higher held-out KL** (`b7/b8` vs `c1/c4`) | **Rejected** — fix `clip_ratio=1.0`, omit `suh` |

### 6.2 Immutable Multi-Width Store, Sharding, & Non-Destructive `A8` `qheal` / QAD Manifests

- **Encode once, serve at multiple VRAM budgets:** Per-unit sensitivity manifests choose `k1p5 / k2 / f1_k2p5 / k2p75 / f1_k3 / ih4s_k3p5 / tri_f2_k4 / plain8` (`u24_tri`, `u24_p3sum`, or `u24_p4sum`) per `(expert, 128-channel unit)` on `gate`/`up` and per whole `expert` on `down`, checked upfront by a `requires` capability header.
- **Deterministic TP Sharding (`(U * e + u + L) mod N`):** Rank `r` owns evenly staggered units across every expert for arbitrary `TP = N` (`exlr8/FORMAT.md` §Sharding).
- **Non-destructive `A8`-in-the-loop `qheal` / QAD (`RFS-Act`, `arXiv:2612.00568`):** Continuous side vectors (`scale_mult * row_scale`, norms, and for `u24_p3sum` `<= 2.75 bpw` optional per-layer 16-byte symmetric SGPR tables `CB3_A`/`CB3_B`, clamped within `+-4` of init via 256-stripe LUT backward) are trained with **fixed `clip_ratio=1.0` and no `suh`** under **live `A8 pertok` forward simulation** with **mean-normalized `RFS-Act`** ($A = 0.06$) + mixed-domain KL distillation (`lr=5e-4` at `<= 2.75 bpw`; `<= 1e-4` at `>= 3.0 bpw`; QAD is mandatory at every width), leaving every frozen trellis bitstream word **100% bit-exact untouched** (`manifests/hi2v6-manifest-NAME.safetensors`, `~1%` checkpoint bytes).

---

The v6.0 runtime and `Qwen4-35B-A3B` 4 bpw qualification landed in `vllm-rdna` `#270`; the sub-3.0 bpw LFM3 gates below remain the research track.

## 7. Promotion Gates (`HI2 v6.0` Research -> Production)

| Gate | Requirement | Pass Criteria | Current Status |
|---|---|---|---|
| **Gate 0 (CPU SQNR)** | Gaussian + post-FWHT Student-$t_5$ SQNR & circular roundtrip (`bench_trellis_sqnr.py`, `bench_v6_quality_frontier.py`, `bench_v6_perm_codebooks.py`) | Beat `gauss_lm_i8` (`>= +1.5 dB`), match/beat `FITQ SyAv` with `0` `v_mul_lo_u32` and `0` `a_sum`, `100%` roundtrip across all 9 bitrates (`2.0–4.25 bpw`) | **PASS (`88/88` + `234/234` `v_perm_b32` roundtrip PASS across `2.0..4.25 bpw`)** |
| **Gate 1A (`gfx1030` ISA + E2E Quant Eval)** | HIP Top-128 `__umul24` Viterbi (`hi2v6_viterbi_hip.hip`) + `LiquidAI/LFM3-1.7B` Part A (`15`-arm) & Part B/B2 (`14`-arm `A8 pertok` + `RFS-Act` QAD) | `0` register spills, `diff = 0` vs Python ref decoder across modes `1..10`, `v6_3.0bpw <= v5_4.0bpw` PPL, `A8 pertok` `<= 0.5%` delta | **PASS (`0` spills across all `14` HIP kernels, `v6 3.0bpw 22.45 <= v5 4.0bpw 23.00`, `2.01 bpw` `29.19`, `2.44 bpw` `23.97`, `A8/A16` delta `0.002%–0.14%`)** |
| **Gate 1B (`gfx1030` Runtime Microbench)** | Standalone fused `SPLIT_K` decode (`M <= 24`), `BM=32 BN=128` medium prefill, and `u24 -> int8` scratchpad + `v5` `gemm_w8a8_i8_rdna2` | `0` VGPR/SGPR spills in decode/prefill kernels, `>= 1.25x` L0 EP4 prefill vs `FITQ` (`< 2760 us` at `M=2048`), exact crossover `M_dequant` measured | Pending vLLM kernel PR |
| **Gate 2 (MoE Export + QAD)** | Scale `hi2v6` HIP exporter on multi-hundred-B MoE (`2.4–3.0 bpw`) + mixed-domain KL `qheal` manifest | `0` multi-GPU determinism diffs, mixed-domain `qheal` improves both PPL and held-out KL | Pending Gate 1B |
| **Gate 3 (Live Serving)** | `opengfx1030/vllm-rdna` `pr_receipt.sh` (`4x`/`8x` `V620`, `STALL=1`, `EXACT=1`, `64k/128k` context) | `token-exact` + `concurrency` + `stall` PASS, prefill >= `HI2 v5.0` (`~4600–5600` tok/s) at `2.5–3.5 bpw` | Pending Gate 1B & 2 |

---

## 8. `HI2 v6.1` (`format_version: "6.1"`): Per-`(row, blk_k=128)` Block Scales & Mixed Expert Protection

`HI2 v6.1` is an additive, backward-compatible extension of `v6.0` (keeping `hi2v6_*` tensor prefixes and all 33 `v6.0` tile codecs):

1. **Optional `hi2v6_blk_scale` (`float16[R, K // blk_k]`, `+0.125 bpw` at `blk_k = 128`):**
   - Normalized relative per-block multipliers (`mean_k(blk_scale[r, :]) ≈ 1.0`, strictly positive finite) applied inside the `K`-loop before `outer_svh` / `row_scale` / `unrot_output`.
   - `blk_k` MUST be a positive multiple of `rot_in` dividing `K` (opt-in: `--blk-k 128`; the default is off), preserving exact `FWHT-128` homogeneity per block while bounding outlier dynamic range inside wide projection matrices (`K = 2560..4096+`).
   - Stacked MoE containers concatenate `blk_scale` along dim 0 matching `row_scale` and `part_off`.
   - Conformance negative control: `hi2 verify-spec --format-version 6.1 --plant-fault blk_scale_byte`.
2. **Per-Role & Per-Expert Mixed Recipe (`--moe-down-bpw`, `--expert-protect-frac`, `--expert-protect-bpw`):**
   - Allows higher bitrates on MoE `down_proj` (`w2`) than `gate_up_proj` (`w13`) and promotes the top sensitive/active experts per layer (ranked by calibration `H_rot` trace energy, or weight Frobenius energy when data-free) to higher bpw inside existing stacked `hi2v6` containers with zero wire-format change.

---

## 9. `HI2 v6.2` (`format_version: "6.2"`): Strip Rate Allocation + Optional Slim Container

`v6.2` keeps every `v6.1` wire element and adds two things. There is **no `6.3` format**: the slim layout below was developed under that internal label and is part of `v6.2` (`6.3` is accepted by readers as an alias only).

1. **Per-strip rate allocation (`tile_alloc: "error_v1"`).** Each 16-row strip gets one codec, uniform across `K`, chosen from the registered ladder by a Lagrangian sweep over the codecs encoded for real, then adjusted to the requested budget. `--target-bpw` is the **stored wire** bpw: the encoder subtracts the per-tensor metadata overhead before selecting codecs and never exceeds the request.
2. **Optional slim container (writer default).** Instead of `hi2v6_tile_off` (`int32[n_tiles+1]`, +0.125 bpw) and per-tile `hi2v6_tile_code_id` (+0.031 bpw):
   - `hi2v6_tile_off` is **absent**;
   - `hi2v6_tile_code_id` is `uint8[n_rt]`, one codec per 16-row strip;
   - `hi2v6_codes` stays strip-contiguous; per-tile ids and offsets are derived at load
     (`n_kt = codes.numel() / sum(n_words(codec[strip]))`, offset = strip base + `kt * n_words`).
   Readers MUST accept both layouts for `format_version: "6.2"` (tile_off present or absent); older full-layout checkpoints stay valid. Writers SHOULD emit the slim layout.
3. **`blk_scale` stays optional; low-bit default is off.** At 2.35-2.5 bpw the 0.125 bpw block scale buys +0.10-0.15 dB while the same 0.125 bpw of codes buys ~+0.65 dB (`v62-study/docs/research/v62-lowbit-2p35bpw-2026-12-13.md`), so the encoder enables it only when asked (`--blk-k`) or at > 2.5 bpw.
4. **Wire accounting at a 2.5 target (slim, blk off):** row_scale `0.0156` (K=2048) + strip ids `0.00024` -> ~`0.016` metadata, `2.484` code, `2.499` stored. At a 2.35 target: `2.349` stored. A full-layout 2.5 file with `blk_k=128` costs `2.794`.
5. **Decode cost does not grow:** no per-tile offset table, no per-block scale multiply; each 16 weights still costs one `__umul24` + `v_perm_b32` (plus the outer row scale).

### 9.1 Continuous Rate Planning, `2.0-8.0` bpw

There are no fixed deployment points: the anchors are only the measured wire
formats. Any requested **wire** bpw is reached by per-strip mixing, with
granularity `0.25 / n_rt` (0.0007 bpw at `n_rt = 384`).

1. **Wire -> code budget** for a tensor `(R, K)`:
   `R_code = R_wire - (32/K + 8/(16*K) + (16/blk_k if blk else 0))`.
   `blk_k` is `0` below 3.0 bpw (measured: the block scale is a bad deal at
   2.35-2.5) and `128` at/above 3.0 unless `--blk-k` overrides.
2. **Anchors** (`V62_RATE_ANCHORS`, fast = lowest decode cost, max = lowest
   measured KL):

| code bpw | fast | max |
|---|---|---|
| 2.00 | `u24_tri_k2` | `u24_p3sum_k2` |
| 2.50 | `u24_tri_f1_k2p5_d6` | `u24_tri_k2p5` |
| 2.75 | `u24_tri_f1_k2p75_d4` | `u24_p3sum_k2p75` |
| 3.00 | `u24_tri_f1_k3_d3` | `u24_p4sum_k3` |
| 3.25 | `u24_p4sum_k3p25` | `u24_p3sum_k3p25` |
| 3.50 | `u24_ih4s_k3p5` | `u24_ih4s_k3p5_d3` |
| 3.75 | `u24_p3sum_k3p75` | `u24_p4sum_k3p25` |
| 4.00 | `u24_tri_f2_k4_d2` | `u24_q2z_k4` |
| 4.25 | `u24_tri_f2_k4p25_d2` | `u24_p4sum_k4p25` |
| 5.00 | `u24_p3sum_f3` | `u24_p4sum_f3` |
| 5.25 | `u24_p3sum_f3_k5p25` | `u24_p4sum_f3_k5p25` |
| 6.00 | `u24_p3sum_f4` | `u24_p4sum_f4` |
| 7.00 | `u24_p3sum_f5`, `plain8` | `u24_p4sum_f5` |
| 8.00 | `plain8` | `plain8` |

3. **Window**: the nearest anchor below and above plus anchors within 0.5 bpw,
   capped at 4 anchors (`plan_codec_names`). Between 5.25 and 6.0 this yields
   6 candidates; at 8.0 only `plain8`.
4. **Mix**: the allocator encodes every candidate on the real tensor and
   chooses per 16-row strip from measured error, then adjusts strips along the
   cheapest error-per-bit direction until the mean is `<= R_code`. Linear
   interpolation is only the equal-error fallback. Examples (equal-error
   fallback ratios): 2.30 = 60 % 2.0 + 40 % 2.5; 2.67 = 32 % 2.5 + 68 % 2.75;
   3.42 = 32 % 3.25 + 68 % 3.5; 5.50 = 67 % 5.25 + 33 % 6.0; 7.50 = 50 %
   7.0 + 50 % 8.0.
5. **`plain6` / `plain7` are not in the auto envelope.** Measured (section 2):
   `u24_p4sum_f3_k5p25` at 5.25 beats `plain6` at 6.0; `u24_p4sum_f4` at 6.0
   cuts KL 54.5 % vs `plain6`; `u24_p4sum_f5` at 7.0 beats `plain7`. They remain
   registered as the cheapest-decode options and can be forced explicitly;
   `plain8` is the 8.0 endpoint (int8 floor, 0 unpack ops).

