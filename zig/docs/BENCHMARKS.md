# `hix2` Benchmarks & Verification Receipts

Measured on AMD **Radeon PRO V620 (`gfx1030`)**, **RX 7900 XTX (`gfx1100`)**, and **x86_64 CPU SIMD (`AVX2`)**.
All GPU runs use zero-ROCm `/dev/kfd` usermode AQL queues (`zero_rocm_maps=true`, `wave=32`, `scratch=0B`, `kfd_evicted_ms_delta=0 ms`). See [docs/MANUAL.md](MANUAL.md) for CLI syntax and [docs/ARCHITECTURE.md](ARCHITECTURE.md) for design details.

- **Radeon PRO V620 (`gfx1030`):** 72 CUs / 144 SIMDs, 128 MiB Infinity Cache (L3), 512 GB/s peak GDDR6 (`par1-cs25` PEX88096 topology), VCN 3.0.
- **RX 7900 XTX (`gfx1100`):** >=96 CUs, 96 MiB L3 (`192.168.1.133`), VCN 4.0, Wave32 WMMA prefill and ViT.
- **CPU SIMD (`--backend cpu`):** EPYC 7K62 (`AVX2`) and Ryzen 7 5800X3D (`AVX2`).

---

## 1. Qualification Pipeline & Static Audits

Every change passes offline binary/ISA verification and parity gates before throughput numbers are recorded.

```mermaid
flowchart LR
    Build["ReleaseFast Dual-Arch Build"] --> Audit["Offline ISA, VGPR and 0B Scratch Audit"]
    Audit --> Parity["Host Tests, KFD and HF Golden Parity Gates"]
    Parity --> Receipts["Latency and Throughput Receipts"]
```

- **Build & Test (`zig build test --summary all`):** `27/27` steps succeeded, `239/239` tests passed (`213` main + sub-suites), `kernels/test_check_isa.py` verified across all `11` RDNA targets against `/opt/rocm/llvm/bin`, and GitHub Actions CI (`hix2-ci:rocm10.2.0-zig0.17.1` with `ROCm 10.2.0` / `clang 24` + `Zig 0.17.1` + `actions/cache@v4`, `PR #81` + `PR #84`) enforces zero `0v/0s` VGPR/SGPR spills (`PR #80`) across all 5 matrix targets (`gfx1030`, `gfx1033`, `gfx1100`, `gfx1102`, `both`) in `1m27s–3m30s` per single-arch job.
- **GPU ISA Audit (`zig build isa-audit`, `PR #84` + `PR #82` / `PR #83` / `PR #79`):** Passes across all audited kernels per architecture (`gfx1030`, `gfx1033`, `gfx1100`, `gfx1102`, `both`) with `wave=32`, `spill=0v/0s`, `scratch=0B`, and zero `flat_load_`/`flat_store_`:
  - `hix2_decode_megakernel`: `gfx1030` `vgpr=104/128 (kd=104, 9w/simd) sgpr=107 lds=13968B scratch=0B` | `gfx1100` `vgpr=103/128 (kd=104, 12w/simd) sgpr=107 lds=13968B scratch=0B`.
  - `hix2_qwen4_decode_megakernel`: `gfx1030` `vgpr=109/128 (kd=112, 9w/simd) sgpr=107 lds=20752B scratch=0B` | `gfx1100` `vgpr=111/144 (kd=112, 12w/simd) sgpr=107 lds=20752B scratch=0B`.
  - `hix2_sample_logits_f32`: `vgpr=30/64 (kd=32, 16w/simd) sgpr=40 lds=9304B scratch=0B` (`gfx1030` and `gfx1100`).
  - `hix2_qwen4_qsa_idx_topk` / `hix2_qwen4_qsa_idx_topk_select`: `vgpr=23/64` (`lds=2056B`) & `vgpr=39/64` (`lds=24628B`, `10w/simd`), `scratch=0B` (`gfx1030` and `gfx1100`).
  - `hix2_qwen4_qsa_attn_f16`: `gfx1030` `vgpr=56/64 (kd=56, 16w/simd) sgpr=85 lds=8200B scratch=0B` | `gfx1100` `vgpr=56/64 (kd=56, 16w/simd) sgpr=86 lds=8200B scratch=0B`.
  - `hix2_qwen4_qsa_attn_prefill_f16` (Wave 2 `<32 KiB` LDS): `gfx1030` `vgpr=134/160 (kd=136, 7w/simd) sgpr=107 lds=32496B scratch=0B` | `gfx1100` `vgpr=221/256 (kd=248, 5w/simd) sgpr=107 lds=31968B scratch=0B`.
  - `hix2_qwen4_gdn_recurrence_f32` / `hix2_qwen4_gdn_chunk_scan_32_f32`: `vgpr=60/64 (16w/simd, lds=8192B)` & `vgpr=77/80 (6w/simd, lds=20480B)`, `scratch=0B` (`gfx1030` and `gfx1100`).
  - `hix2_v5_gemm_a8_bm64` / `hix2_qwen4_moe_unrot_swiglu_fwht_i8`: `gfx1030` `vgpr=202/208` (`195/208` `gfx1100`, `lds=17152B`) & `vgpr=34/64 (lds=32B, 16w/simd)`, `scratch=0B`.
- **CPU ISA Audit (`zig build cpu-isa-audit`, CI run `48306886238`):** `cpu_avx2.o` (`18` AVX2 kernels, `ymm=2308`, `vfmadd=626`, `zmm=0`), `cpu_avx512.o` (`18` AVX-512 kernels, `zmm=2103`, `vfmadd=629`), `non_avx512_zmm=0` across `2,744` scanned functions.

---

## 2. Qwen4-35B-A3B (`HI2 v5 4bpw` & `HI2 v6.0`)

GPU sampling and `int8_per32` KV attention execute inside the persistent Wave32 megakernel (`hix2 serve`). `PR #75` (`e366d6c`) adds `HI2 v6.0` (`sdot4_i8` RDNA2 + `WMMA_i8` RDNA3), and `PR #76` (`27bfb0c`) adds opt-in `--profile <step|phase|full>` + `/debug/profile` telemetry and 13-probe eBPF monitoring (`0.00%` opt-out impact).

### Prefill & Mixed-Serving Wave 2 (`PR #77`, `093556f`)

#### Radeon PRO V620 (`gfx1030`, solo `GPU 0` on `par1-cs25`, `--max-seq-len 131072 --kv-cache int8 --max-active-seqs 4`, `chunk=768`, `kfd_evicted_ms_delta=0 ms`)

| Workload / Metric | Wave 1 (`f15815c` / `cd0e1eb`) | Wave 2 (`093556f`) | Delta |
|---|---:|---:|---|
| Cold `4K` (`3998 tok`) prefill / TTFT | `2387.82 tok/s` / `1.674s` | **`2909.47 tok/s`** / **`1.374s`** | **+21.8%** (`-17.9%` TTFT) |
| Cold `16K` (`15892 tok`) prefill / TTFT | `2210.49 tok/s` / `7.189s` | **`2743.87 tok/s`** / **`5.792s`** | **+24.1%** (`-19.4%` TTFT) |
| Cold `32K` (`31814 tok`) prefill / TTFT | `2143.52 tok/s` / `14.842s` | **`2711.69 tok/s`** / **`11.732s`** | **+26.5%** (`-21.0%` TTFT) |
| Warm Radix `16K` (`15872+256`) TTFT / uncached / eff | `0.175s` / `1460.85` / `92,034 tok/s` | **`0.148s`** / **`1725.17`** / **`108,685 tok/s`** | **+18.1% uncached** |
| `warm4k_c1` per-req / e2e / TTFT / p95 | `83.51` / `69.69` / `0.166s` / `12.20ms` | `83.48` / **`71.00`** / **`0.149s`** / `12.24ms` | **-10.2% TTFT**, parity |
| `warm4k_c2` agg / e2e / p50 / p95 | `108.00` / `74.08` / `18.53ms` / `51.88ms` | **`109.60`** / **`88.15`** / **`18.25ms`** / **`18.65ms`** | **+19.0% e2e**, **`-64.1%` p95** |
| `warm4k_c4` agg / e2e / p50 / p95 | `175.75` / `89.20` / `22.43ms` / `58.50ms` | **`185.56`** / **`129.30`** / **`21.45ms`** / **`36.56ms`** | **+44.9% e2e**, **`-37.5%` p95** |
| `cold4k_c2` / `cold4k_c4` e2e | `19.23` / `16.83 tok/s` | **`27.55`** / **`24.91 tok/s`** | **+43.3% / +48.0% e2e** |
| Mixed `1dec_4k+1cold_4k` `pf_rate` / stalls | `553.8 tok/s` / `stalls=128` | **`1381.9 tok/s`** / `stalls=43` | **2.50x prefill**, `-66%` stalls |
| Mixed `2dec_4k+1cold_4k` `pf_rate` / `dur_p50` / stalls | `530.3 tok/s` / `56.45ms` / `stalls=0` | **`1328.5 tok/s`** / `68.32ms` / **`stalls=0`** | **2.51x prefill**, `stalls=0` |
| Mixed `1dec_4k+1cold_16k` `pf_rate` / stalls | `536.2 tok/s` / `stalls=511` | **`1335.4 tok/s`** / `stalls=168` | **2.49x prefill**, `-67%` stalls |
| `test real-qwen4` mega (`3x`, `M=5`) / `NO_MEGA=1` | `11.31–11.37` / `14.31 ms/tok` | `11.36 / 11.38 / 11.39` (**`14.18 ms/tok`** `NO_MEGA`) | `rel_l2=0.000e0`, `4/4` exact, `"15 * 17 = 255.255"` |

#### Radeon RX 7900 XTX (`gfx1100`, solo `GPU 0` on `192.168.1.133`, `kfd_evicted_ms_delta=0 ms`)

- **`test real-qwen4` (`3x`):** `prefill=18.73–20.16 ms`, **`decode=6.22 ms/tok` (`160.66 tok/s` median)**, `rel_l2=0.000e0`, `4/4` exact, `"15 * 17 = 255.255"`.
- **`test real-qwen4 NO_MEGA=1`:** **`prefill=19.88 ms`**, **`decode=8.47 ms/tok` (`118.12 tok/s`)**, `graph_captures=1`, `graph_hits=14`.
- **`serve --max-seq-len 131072 --kv-cache int8 --max-active-seqs 1` (`chunk=576`, `c1_only`):**
  - Cold `4K` (`3998 tok`): **`5963.01 tok/s`** (`ttft=0.670s`, `dec=151.96 tok/s`, `p50=6.68ms`, `p95=6.73ms`; **+38.8%** vs Wave 1 `4295.06`)
  - Cold `16K` (`15892 tok`): **`5526.80 tok/s`** (`ttft=2.875s`, `dec=148.62 tok/s`, `p50=6.94ms`, `p95=7.00ms`; **+40.4%** vs Wave 1 `3937.55`)
  - Cold `32K` (`31814 tok`): **`5347.46 tok/s`** (`ttft=5.949s`, `dec=141.52 tok/s`, `p95=7.37ms`; **+41.4%** vs Wave 1 `3782.13`)
  - Warm Radix `16K` (`15872+256`): **`ttft=0.085s`**, eff **`190,845 tok/s`**, uncached **`3029.29 tok/s`**, `dec=148.00 tok/s`
- **`serve --max-seq-len 16384 --kv-cache int8 --max-active-seqs 4` (`chunk=768`, `c24_mixed`):**
  - `warm4k_c1`: `dec=152.03 tok/s`, `e2e=129.04`, `ttft=0.083s`, `p50=6.68ms`, `p95=6.69ms`
  - `warm4k_c2`: `per_req=93.92`, **`agg=185.92 tok/s`**, **`e2e=160.06 tok/s`**, `p50=10.74ms`, `p95=10.87ms`
  - `warm4k_c4`: `per_req=74.02`, **`agg=309.54 tok/s`**, **`e2e=231.21 tok/s`**, `p50=12.88ms`, **`p95=15.17ms`** (**+41.2% e2e**, **`-56.9%` p95** vs Wave 1)
  - `cold4k_c2` / `cold4k_c4` e2e: **`57.19`** / **`54.27 tok/s`** (`+66%` / `+77%` vs Wave 1 `34.45` / `30.71`)
  - Mixed `1dec_4k+1cold_4k`: **`pf_rate=3072.6 tok/s`** (**3.39x** vs Wave 1 `907.2`), `during_pf p50=39.18ms`, `stalls=31` (`-76%`)
  - Mixed `2dec_4k+1cold_4k`: **`pf_rate=3006.0 tok/s`** (**3.46x** vs Wave 1 `868.6`), `pure_p50=10.71ms` (**3.2x faster** than Wave 1 `34.37ms`, tightening relative stall threshold from `85.9ms` -> `35.7ms`; `during_pf p50=39.16ms` vs `34.21ms`)
  - Mixed `1dec_4k+1cold_16k`: **`pf_rate=2891.2 tok/s`** (**3.36x** vs Wave 1 `861.0`), `stalls=125` (`-75%`)

### Prefill & Mixed-Serving Wave 1 (`PR #73`, `f15815c` / `cd0e1eb`)

#### Radeon PRO V620 (`gfx1030`, solo `GPU 0` on `par1-cs25`, `--max-seq-len 131072 --kv-cache int8 --max-active-seqs 4`, `kfd_evicted_ms_delta=0 ms`)

| Workload / Metric | `main` (`fb389cf`) | Wave 1 (`cd0e1eb`) | Delta |
|---|---:|---:|---|
| Cold `4K` (`3998 tok`) prefill / TTFT | `1365.32 tok/s` / `2.928s` | **`2387.82 tok/s`** / **`1.674s`** | **+74.9%** (`-42.8%` TTFT) |
| Cold `16K` (`15892 tok`) prefill / TTFT | `1324.45 tok/s` / `11.999s` | **`2210.49 tok/s`** / **`7.189s`** | **+66.9%** (`-40.1%` TTFT) |
| Cold `32K` (`31814 tok`) prefill / TTFT | `1297.72 tok/s` / `24.515s` | **`2143.52 tok/s`** / **`14.842s`** | **+65.2%** (`-39.5%` TTFT) |
| Warm Radix `16K` (`15872+256`) TTFT / uncached / eff | `0.206s` / `1243.37` / `78332 tok/s` | **`0.175s`** / **`1460.85`** / **`92034 tok/s`** | **+17.5% uncached** |
| `warm4k_c1` per-req / e2e / TTFT / p95 | `84.69` / `68.02` / `0.200s` / `12.01ms` | `83.51` / `69.69` / `0.166s` / `12.20ms` | parity (`+2.5%` e2e) |
| `warm4k_c2` per-req / agg / e2e / TTFT_max / p95 | `48.24` / `107.90` / `67.25` / `0.817s` / `75.92ms` | **`50.47`** / **`108.00`** / **`74.08`** / **`0.644s`** / **`51.88ms`** | **+10.2% e2e**, `-31.7%` p95 |
| `warm4k_c4` per-req / agg / e2e / TTFT_max / p95 | `34.35` / `178.82` / `77.67` / `2.083s` / `80.01ms` | **`37.35`** / `175.75` / **`89.20`** / **`1.638s`** / **`58.50ms`** | **+14.8% e2e**, `-26.9%` p95 |
| `cold4k_c2` agg / e2e / TTFT_max / p95 | `98.65` / `13.16` / `9.124s` / `76.19ms` | **`102.00`** / **`19.23`** / **`5.995s`** / **`56.53ms`** | **+46.1% e2e** |
| `cold4k_c4` agg / e2e / TTFT_max / p95 | `126.07` / `11.72` / `21.419s` / `76.45ms` | **`138.21`** / **`16.83`** / **`14.680s`** / **`57.13ms`** | **+43.6% e2e** |
| Mixed `1dec_4k+1cold_4k` `pf_rate` / `during_pf p50` | `426.58 tok/s` / `75.78ms` | **`553.75 tok/s`** / **`55.44ms`** | **+29.8%**, `-26.8%` ITL |
| Mixed `2dec_4k+1cold_4k` `pf_rate` / `during_pf p50` / stalls | `420.67 tok/s` / `76.20ms` / `stalls=0` | **`530.30 tok/s`** / **`56.45ms`** / **`stalls=0`** | **+26.1%**, `stalls=0` |
| Mixed `1dec_4k+1cold_16k` `pf_rate` / `during_pf p50` | `414.74 tok/s` / `77.38ms` | **`536.24 tok/s`** / **`57.89ms`** | **+29.3%**, `-25.2%` ITL |
| `test real-qwen4` mega (`M=5`, 3×) | `11.35 ms/tok` (`88.1 tok/s`) | `27.08–27.32 ms` pf, `11.31 / 11.36 / 11.37 ms/tok` (`88.38–87.94 tok/s`) | `rel_l2=0.000e0`, `4/4` exact, `"15 * 17 = 255.255"` |
| `test real-qwen4 NO_MEGA=1` (`M=5`) | `<= 14.37 ms/tok` | `27.50 ms` pf, **`14.31 ms/tok`** (`69.90 tok/s`) | `rel_l2=0.000e0`, `4/4` exact |

#### Radeon RX 7900 XTX (`gfx1100`, solo `GPU 0` on `192.168.1.133`, `kfd_evicted_ms_delta=0 ms`)

- **`test real-qwen4` (w/ tokenizer):** **`prefill=19.29 ms`**, **`decode=6.20 ms/tok` (`161.23 tok/s`)**, `rel_l2=0.000e0`, `4/4` exact, `"15 * 17 = 255.255"` (vs live `main`: `6.64 ms/tok`, `150.69 tok/s`, **+7.0%**).
- **`test real-qwen4 NO_MEGA=1`:** **`prefill=20.42 ms`**, **`decode=8.62 ms/tok` (`116.02 tok/s`)**, `graph_captures=1`, `graph_hits=14` (vs live `main`: `9.08 ms/tok`, `110.15 tok/s`, **+5.3%**).
- **`serve --max-seq-len 131072 --kv-cache int8 --max-active-seqs 1` (`chunk=576`, `c1_only`):**
  - Cold `4K` (`3998 tok`): **`4295.06 tok/s`** (`ttft=0.931s`, `dec=151.92 tok/s`, `p50=6.68ms`, `p95=6.75ms`)
  - Cold `16K` (`15892 tok`): **`3937.55 tok/s`** (`ttft=4.036s`, `dec=147.56 tok/s`, `p50=6.97ms`, `p95=7.02ms`)
  - Cold `32K` (`31814 tok`): **`3782.13 tok/s`** (`ttft=8.412s`, `dec=141.21 tok/s`, `p50=7.31ms`, `p95=7.37ms`)
  - Warm Radix `16K` (`15872+256`): `ttft=0.106s`, eff **`152278.00 tok/s`**, uncached **`2417.11 tok/s`**, `dec=148.03 tok/s`
- **`serve --max-seq-len 16384 --kv-cache int8 --max-active-seqs 4` (`chunk=768`, `c24_mixed`; live `main` could not boot `max_active_seqs=4`):**
  - `warm4k_c1`: `dec=151.86 tok/s`, `ttft=0.096s`, `p50=6.68ms`, `p95=6.73ms`
  - `warm4k_c2`: `per_req=91.81`, **`agg=182.02 tok/s`**, `e2e=150.12 tok/s`, `ttft_max=0.178s`, `p50=10.95ms`, `p95=11.12ms`
  - `warm4k_c4`: `per_req=61.87`, **`agg=289.03 tok/s`**, `e2e=163.72 tok/s`, `ttft_max=0.804s`, `p50=13.84ms`, `p95=35.23ms`
  - `cold4k_c2`: `per_req=90.60`, `agg=185.85 tok/s`, `ttft_max=3.349s`, `p50=8.76ms`, `p95=34.97ms`
  - `cold4k_c4`: `per_req=57.20`, `agg=228.79 tok/s`, `ttft_max=7.979s`, `p50=33.13ms`, `p95=34.97ms`
  - `2dec_4k+1cold_4k`: `pf_rate=868.6 tok/s`, `ttft=4.603s`, `during_pf p50=34.21ms`, **`stalls=0`**

### Decode Roofline & Batched Serve (`PR #64` / `perf/qwen4-aql-ring`)

| Workload | Branch / Commit | V620 (`gfx1030`) | RX 7900 XTX (`gfx1100`) | Notes |
|---|---|---:|---:|---|
| Megakernel `c=1` decode (`T=0`) | `PR #64` (`5ba8022`) | **`84.78 tok/s`** (`11.80 ms/tok`, `55.6%` peak BW) | **`150.37 tok/s`** (`6.65 ms/tok`, `52.6%` peak BW) | `diffs=0/34`, `rel_l2=0.000e0`, `evicted=0 ms` |
| Concurrent serve `c=2` | `PR #64` (`ad0a7eb`) | **`102.5 tok/s`** (`+31.7%`) | **`150.7 tok/s`** (`+38.3%`) | Batched decode |
| Concurrent serve `c=4` | `PR #64` (`ad0a7eb`) | **`158.7 tok/s`** (`+27.8%`) | **`245.2 tok/s`** (`+40.0%`) | Batched decode |
| Mixed serve `c=3+1` decode `p99` | `PR #64` (`ad0a7eb`) | `70.93 ms` | `44.58 ms` | Mixed-chunk ITL guard |
| Non-megakernel AQL graph (`HIX2_QWEN4_NO_MEGA=1`) | `perf/qwen4-aql-ring` (`7b8eb4a`) | `71.10 tok/s` (`14.06 ms/tok`) | `—` | `B=4@16K` graph `1,307.0 tok/s` (`warm_radix` TTFT `83.47 ms`, `30.79x`) |

### Live Server Decode — Historical Baseline (pre-PR #64)

| KV Mode | Context (`L`) | Temp (`T`) | V620 (`gfx1030`) | RX 7900 XTX (`gfx1100`) | Notes |
|---|---:|---:|---:|---:|---|
| `fp16` | `512` | `0.0` | `62.07 tok/s` | `83.18 tok/s` | Greedy |
| `fp16` | `512` | `0.7` | `60.35 tok/s` | `80.67 tok/s` | `+48.9%` V620 / `+53.0%` XTX via GPU sampling |
| `fp16` | `4,096` | `0.0` | `57.75 tok/s` | `77.11 tok/s` | Megakernel |
| `fp16` | `32,768` | `0.0` | `55.94 tok/s` | `74.36 tok/s` | Megakernel |
| `fp16` | `65,536` | `0.0` | `54.07 tok/s` | `—` | Megakernel |
| `fp16` | `98,304` | `0.0` | `52.38 tok/s` | `—` | Megakernel |
| `int8_per32` | `512` | `0.0` | `61.70 tok/s` | `83.13 tok/s` | `+51.4%` V620 / `+54.5%` XTX |
| `int8_per32` | `4,096` | `0.0` | `57.55 tok/s` | `76.79 tok/s` | `+49.0%` V620 / `+53.5%` XTX |
| `int8_per32` | `32,768` | `0.0` | `55.81 tok/s` | `74.05 tok/s` | `+66.5%` V620 / `+71.6%` XTX |
| `int8_per32` | `65,536` | `0.0` | `53.91 tok/s` | `71.81 tok/s` | `+87.0%` V620 / `+92.6%` XTX |
| `int8_per32` | `98,304` | `0.0` | `52.56 tok/s` | `69.49 tok/s` | `+103.5%` V620 / `+112.3%` XTX |
| `int8_per32` | `—` | `0.7` | `56.23 tok/s` | `75.01 tok/s` | `160/160` coherent sanity |

### Parity & Kernel Receipts

- **`hix2 test qwen4-megakernel`:** PASS (`prefill+16_decode x2`, `steps=32`, `diffs=0/34`, `kfd_evicted_ms_delta=0 ms`) on both V620 and XTX (`093556f`).
- **`hix2 test qwen4-e2e` (`093556f`, V620):** 100% PASS (`B=4 exact=4/4`, `ragged_mix=3/3`, `disk_async_ple exact=4/4`, `int8_per32 exact=true`, `sparse_working_set exact=14/14`, `kfd_evicted_ms_delta=0 ms`; prior `main` `int8_per32` cosine `0.999640` on V620, `0.999942` on XTX).
- **`hix2 test hi2v5` (`093556f`, V620):** 100% PASS across both `HI2 v5` and `HI2 v6.0` kernels (`v6_gemv`, `v6_gemm16`, `v6_gemm32`, `v6_moe`, `sdot4_i8` / `WMMA_i8`), `kfd_evicted_ms_delta=0 ms`.
- **`hix2 test qwen4` (Wave 2 GDN + QSA + MoE):** PASS on `093556f` V620 (`qwen4_gdn_conv2d_and_chunk` `conv2d_bit_exact=true` `M=5/20/65`, `qsa_dense=1.965e-5`, `qsa_sparse=2.002e-5`, `qsa_split=3.580e-6 / 2.662e-7`, `int8_per32 cos >= 0.999987`).
- **`hix2 test qwen4-tp --gpus 4,5` (`TP=2`, V620):** `pf_cos=0.999083`, `dc_cos=0.998042`, `4/4` greedy tokens match.
- **`hix2 bench 16k1k` (synthetic `16K`):** V620 (`e283c25`) synthetic Qwen4 `B=1` `25.67x` warm radix TTFT (`saved=15872`; `B=4@16K` eager-vs-graph `parity=exact`), synthetic Inkling2 `B=1` `25.07x` warm radix TTFT (`B=4@16K` eager-vs-graph `parity=exact`); historical `main` baseline V620 cold TTFT `15,325.82 ms` vs warm radix TTFT `521.00 ms` (`29.42x`, `15,872` saved tokens) and XTX cold TTFT `9,467.79 ms` vs warm radix TTFT `289.07 ms` (`32.75x`).

### MTP Speculative Decoding (`PR #79`, `cd24ddc`, V620 `GPU 6`)

- **`hix2 test spec qwen4 qwen4-e2e qwen4-megakernel --gpus 6`:** PASS (`qwen4_mtp_kernels`, `qwen4_mtp_e2e_parity` `24/24` exact greedy match, `qwen4_megakernel` `0/34` diff, `kfd_evicted_ms_delta=0 ms`).
- **`hix2 test real-qwen4` (`64` tokens, `kfd_evicted_ms_delta=0 ms`):**
  - `HI2 v5` (`--speculator none`): `total_vram=19164 MiB`, `11.33 ms/tok` (`88.25 tok/s`).
  - `HI2 v5` (`--speculator mtp --mtp-model /home/chenco_adm/models/Qwen4-35B-A3B`): `total_vram=20801 MiB`, `exact=64/64`, `steps=32`, `acc=30/32` (`alpha=0.938`, `1.94 tok/step`), **`10.66 ms/tok` (`93.85 tok/s` vs `87.95 tok/s` megakernel)**.
  - `HI2 v6` (`--speculator none`): `total_vram=19146 MiB`, `17.76 ms/tok` (`56.30 tok/s`).
  - `HI2 v6` (`--speculator auto`, embedded `mtp.*`): `total_vram=20784 MiB`, `exact=64/64`, `steps=31`, `acc=31/31` (`alpha=1.000`, `2.00 tok/step`), **`13.35 ms/tok` (`74.92 tok/s`, `+33.1%` vs baseline)**.
- **Live `hix2 serve` (`128` tokens × 2 prompts, `kfd_evicted_ms_delta=0 ms`):**
  - `HI2 v6`: `--speculator none` `53.20 / 53.49 tok/s` → `--speculator auto` **`66.21 (+24.5%) / 68.36 tok/s (+27.8%)`** (`alpha=0.939`).
  - `HI2 v5`: `--speculator none` `82.80 / 82.87 tok/s` → `--speculator mtp` **`88.04 (+6.3%) / 87.90 tok/s (+6.1%)`** (`alpha=0.938`).
- Architecture & future DFlash2 integration notes: [docs/DFLASH2_FEASIBILITY.md](DFLASH2_FEASIBILITY.md).

---

## 3. Inkling-2-Mini (`HI2 v4.1 3.5bpw`)

### Live Server Decode (`Inkling-2-Mini-HI2-3.5bpw`, `dense=fp16`)

| KV Mode | Context (`L`) | Temp (`T`) | V620 (`gfx1030`) | RX 7900 XTX (`gfx1100`) | Notes |
|---|---:|---:|---:|---:|---|
| `fp16` | `512` | `0.7` | `56.71 tok/s` | `97.75 tok/s` | `+68.0%` V620 / `+42.4%` XTX (`prose_temp07`) |
| `fp16` | `4,096` | `0.0` | `55.50 tok/s` | `95.75 tok/s` | Greedy |
| `fp16` | `65,536` | `0.0` | `45.39 tok/s` | `75.64 tok/s` | Greedy |
| `int8_per32` | `4,096` | `0.0` | `55.58 tok/s` | `94.22 tok/s` | Greedy |
| `int8_per32` | `98,304` | `0.0` | `42.03 tok/s` | `64.04 tok/s` | Greedy |

### Real-Weight `TP=1, 2, 4` Matrix (V620, `hix2 pack`)

Packed checkpoint: `1,009` entries, `24.25 GiB` (`26,041,279,360 B`, `flags=0x7`, `sha256_ok=true`, `vocab=200058`, `experts=128`, `split_w13=true`, `hot_draft=32768`).

| Topology | GPUs | VRAM / GPU | `prefill_cos` / `dec0_cos` | Greedy Match | `itl_2k` | `itl_16k` | `ttft_16tok` |
|---|---|---:|---:|---:|---:|---:|---:|
| **`TP=1`** | 1× V620 (`--gpus 4`) | `24,670 MiB` | reference (`prefill_tok=220`) | `—` | `22.65 ms` (`44.2 tok/s`) | `24.01 ms` (`41.6 tok/s`) | `117.38 ms` |
| **`TP=2`** | 2× V620 (`--gpus 4,5`) | `13,278 MiB` | `0.999858` / `0.999602` | `12/12` | `19.20 ms` (`52.1 tok/s`) | `20.53 ms` (`48.7 tok/s`) | `78.82 ms` |
| **`TP=4`** | 4× V620 (`--gpus 4,5,6,7`) | `7,583 MiB` | `0.999430` / `0.999354` | `12/12` | `17.29 ms` (`57.8 tok/s`) | `18.72 ms` (`53.4 tok/s`) | `77.82 ms` |

Real-weight acceptance gates (`hix2 test real-inkling2 --gpus 4`):
- `real_step0_logits`: `first_tok=19 (ref=19)`, `cos_sim=0.999357`, `rel_l2=3.942e-2`.
- `real_gen_megakernel` (`c=1`, 8 tok): `202.19 ms` (`real_c1_megakernel_vs_batched`: `cos_sim=0.999782`, `rel_l2=2.107e-2`; `mk=202.19 ms` vs `batched=418.06 ms`).
- `real_vit_23L` (`2×2` cells): `rel_l2=4.196e-4`, `max_abs=1.953e-3`; `real_vit_inject_embeds`: `logit_delta_rel_l2=2.259e-1`.
- `real_dspark_spec`: `lossless=bit_exact` (`2/12` accepted in 5 steps); `real_vram_prefix_snap` (`P=1280`): `radix_hits=1`, `saved_toks=1280`.
- `real_gpu_sample_logits` (`greedy_k1`, `topk16_u0`, `topp09_u0`): `tok=19 rank=1`.

### Synthetic `TP=1, 2, 4` P2P & `1K–128K` Megakernel Sweep

- **`hix2 test tp` (V620):**
  - `TP=1` (`--gpus 4`): `itl_2k=10.24 ms` (`97.7 tok/s`), `itl_16k=11.73 ms` (`85.3 tok/s`).
  - `TP=2` (`--gpus 4,5`): `itl_2k=8.60 ms` (`116.2 tok/s`), `itl_16k=10.02 ms` (`99.8 tok/s`), `rank_diff=0`, `aborts=0`, `12/12` match.
  - `TP=4` (`--gpus 4,5,6,7`): `itl_2k=7.97 ms` (`125.5 tok/s`), `itl_16k=9.52 ms` (`105.0 tok/s`), `rank_diff=0`, `aborts=0`, `12/12` match (`vram_per_gpu=766 MiB`).
- **`hix2 test p2p` (`same_pex_switch=true`, V620):**
  - `TP=2`: `max_abs=0.000e0`, `rank_diff_bytes=0`, `ar_4608B_f16 p50=27.84 us`, `ar_64KB_f16 p50=30.41 us`, `stress_1000x_f32 p50=27.05 us` (`aborts=0`).
  - `TP=4`: `max_abs=0.000e0`, `rank_diff_bytes=0`, `ar_4608B_f16 p50=32.52 us`, `ar_64KB_f16 p50=48.39 us` (`4.06 GB/s`), `stress_1000x_f32 p50=33.50 us` (`aborts=0`).

Single-GPU persistent 48-visit megakernel sweep (`hix2 test decode contract`, V620):

| Mode | `ctx=1,024` | `ctx=2,048` | `ctx=16,384` | `ctx=32,768` | `ctx=131,072` (`128K`) | `128K` Parity vs `fp16` |
|---|---:|---:|---:|---:|---:|---|
| **`w8a16_i8kv`** | `9.79 ms` (`102.16 tok/s`) | `9.90 ms` (`101.05 tok/s`) | `11.41 ms` (`87.63 tok/s`) | `13.09 ms` (`76.39 tok/s`) | `20.74 ms` (`48.22 tok/s`) | `cos=0.999210`, `4/4` exact |
| **`w8a16_fp16kv`** | `9.86 ms` (`101.38 tok/s`) | `9.96 ms` (`100.37 tok/s`) | `11.56 ms` (`86.49 tok/s`) | `13.23 ms` (`75.57 tok/s`) | `22.13 ms` (`45.18 tok/s`) | `cos=0.999568`, `4/4` exact |
| **`int8_per32`** | `14.39 ms` (`69.48 tok/s`) | `14.50 ms` (`68.99 tok/s`) | `15.98 ms` (`62.57 tok/s`) | `17.68 ms` (`56.55 tok/s`) | `25.17 ms` (`39.72 tok/s`) | `cos=0.999765`, `4/4` exact |
| **`fp16`** | `14.44 ms` (`69.23 tok/s`) | `14.56 ms` (`68.69 tok/s`) | `16.14 ms` (`61.95 tok/s`) | `17.66 ms` (`56.63 tok/s`) | `26.52 ms` (`37.70 tok/s`) | reference, `4/4` exact |

On RX 7900 XTX (`gfx1100`), `hix2 test decode` reaches `110.21 tok/s` (`fp16`) and `142.02 tok/s` (`w8a16_fp16kv`).
Standalone `128K` split-KV needle (`pos=131,072`): `fp16` `needle_cos=1.000000`, `int8_per32` `needle_cos=0.999995`.

### `128K` L3 Multi-Query Shared-Prefix Decode (`PR #83`, `637a582`, `hix2 bench decode-l3`, `hix2 test concurrency`)

`PR #83` replaces sequential LDS `ds_swizzle` stalls with DPP `row_xmask`, hoists `seq_pos` into SGPRs, removes `2^k` split cliffs, verifies physical KV block identity across slots (`verifiedCommonPrefixTokens`), and tunes architecture/batch crossovers.

- **V620 (`gfx1030`, `GPU 1`, `rel_l2 <= 1.210e-4`, `kfd_evicted_ms_delta=0 ms`):**
  - `16K dspark`: `fp16` `q=2/3/4` **`0.205 / 0.257 / 0.303 ms`** (**`2.11x / 1.75x / 2.35x`**, `q=3/4` up from `0.74x/0.87x`); `int8_per32` `q=2/3/4` **`0.211 / 0.279 / 0.338 ms`** (**`2.15x / 1.74x / 2.41x`**).
  - `16K shared_pure`: `fp16 q=4/8` **`2.00x / 1.65x`**; `int8_per32 q=4/8` **`1.86x / 1.86x`**.
  - `32K`: `dspark q=2/3/4` **`2.54x / 2.01x / 2.57x`** (`fp16`) & **`2.52x / 1.71x / 2.21x`** (`int8_per32`); `shared_pure q=4/8` **`2.16x / 1.92x`** (`fp16`) & **`1.88x / 1.98x`** (`int8_per32`).
  - `128K`: `dspark q=2/3/4` **`2.07x / 1.92x / 2.74x`** (`fp16`) & **`2.41x / 2.03x / 2.77x`** (`int8_per32`); `shared_pure q=4/8` **`2.41x / 2.53x`** (`fp16`) & **`2.46x / 2.60x`** (`int8_per32`).
  - **48v E2E (`DECODE_L3_E2E`, exact token parity):** `ctx=16K c=4/8` **`85.01 / 128.99 tok/s`** (`1.09x / 1.08x`, `fp16`) & **`82.75 / 126.98 tok/s`** (`1.08x / 1.08x`, `i8`); `ctx=131K c=4/8` **`65.23 / 87.91 tok/s`** (**`1.57x / 1.56x`**, `fp16`) & **`63.38 / 87.91 tok/s`** (**`1.57x / 1.61x`**, `i8`).
- **RX 7900 XTX (`gfx1100`, pre-`#83` `128K` L3 MQ baseline):** `shared_pure fp16 q=4/8` `2.524 ms` (`1.44x`, `212.7 GB/s`) / `4.684 ms` (`1.61x`), `shared_pure int8 q=4/8` `2.616 ms` (`1.49x`) / `4.894 ms` (`1.66x`), 48v E2E `c=8` `75.77 tok/s` (`fp16`) / `74.55 tok/s` (`i8`).
- **Batched concurrency (`hix2 test concurrency`, V620):** `w8a16_fp16kv c=4/8` `ctx=2,048` **`87.38 / 133.42 tok/s`** (`ctx=16,384`: **`75.32 / 114.66 tok/s`**); `batched_wide_c12` `0` differing tokens and `0` differing logit bytes (`kfd_evicted_ms_delta=0 ms`).

### Tiled `W3.5A16` MoE Prefill GEMM (`--moe-act a16`, `PR #82`, `08774f5`, V620 `GPU 2`)

Wave32 tiled `BM=32, BN=256, BK=128, NT=128` `hi2_prefill_a16` (`v_dot2_f32_f16` RDNA2 / `WMMA_F16` RDNA3, `vgpr=116/128` `gfx1030` & `164/256` `gfx1100`, `spill=0v/0s`, `scratch=0B`):
- **Real `Inkling-2-Mini-HI2-3.5bpw` Serve (`chunk=576`, exact parity, `kfd_evicted_ms_delta=0 ms`):**
  - `cold_4K` (`--moe-act a16`): `386.40 tok/s` (batched `dd5a578`) → **`1,206.61 tok/s`** (**`3.12x`**, `3.39s` TTFT, `71.9%` of `--moe-act a8` `1,677.06 tok/s`).
  - `cold_16K` (`--moe-act a16`): `376.84 tok/s` (batched `dd5a578`) → **`1,184.82 tok/s`** (**`3.14x`**, `13.83s` TTFT, `72.8%` of `--moe-act a8` `1,627.21 tok/s`).
- **`hix2 test prefill --gpus 2`:** `hi2_moe_w13 (M=512, P=4096)` `a16_batched=8.630 ms` → **`a16_tiled=2.998 ms` (`2.88x`, `48.3%` of `a8` `1.447 ms`)**; `prefill_48v L=64` exact token parity (`tok_a16=749 == a8`, `cos_sim=0.992041`).

### DSpark / MTP Speculative Engine (`hix2 test spec`)

- **Parity:** CPU FP64 parity (`K=7`) matches `7/7` tokens (`full V=4096` `bb_rel_l2=1.234e-3`, `logits_rel_l2=2.164e-3`; `hot V=1024` `logits_rel_l2=2.165e-3`). Closed-loop Leviathan/Chen verification (`48v target + DSpark K=4`) passes `16/16` exact tokens (`0` divergence) on both V620 and XTX.
- **Draft latency (V620, `synthetic_32768` hot vocab):**
  - `ctx=2,048`: `2.774 ms` (`K=2`), `2.946 ms` (`K=4`), `3.199 ms` (`K=7`).
  - `ctx=16,384`: `3.324 ms` (`K=2`), `3.737 ms` (`K=7`).
  - `ctx=131,072`: `8.621 ms` (`K=2`), `9.028 ms` (`K=7`).

---

## 4. Attention & Prefill

RDNA3 uses Q-split Wave32 WMMA (`28,704 B` LDS, `2 WGs/CU`) with cached L3 splits; RDNA2 uses vectorized `v_perm_b32` INT8 dequantization and `sdot4` single-copy MoE prefill (`hix2 bench attn`, `hix2 test prefill`, `hix2 bench 16k1k`).

| Benchmark | V620 (`gfx1030`) | RX 7900 XTX (`gfx1100`) | Parity / Notes |
|---|---:|---:|---|
| `hix2 bench attn` `fp16` `M=512, L=16K` | `4.105 ms` | `4.164 ms` (`24.37 TF`, `+37.9%`) | `L=32K` parity `2.3e-4` |
| `hix2 bench attn` `fp16` `M=512, L=128K` | `38.265 ms` | `28.365 ms` (`29.02 TF`, `+39.7%`) | Cached L3 splits |
| `hix2 bench attn` `int8_per32` `M=512, L=16K` | `4.422 ms` | `—` | `L=32K` parity `5.2e-3` |
| `hix2 bench attn` `int8_per32` `M=512, L=128K` | `42.279 ms` (`84.114 ms` @ `M=1024`) | `30.839 ms` (`26.69 TF`, `+42.0%`) | `v_perm_b32` / Q-split |
| `hix2 test prefill` `48v fp16` `L=1,024` | `1,990.6 tok/s` | `3,114.5 tok/s` | Chunked prefill |
| `hix2 test prefill` `48v fp16` `L=16,384` | `1,723.7 tok/s` (`9,505.14 ms`) | `2,741.5 tok/s` | Chunked prefill |
| `hix2 test prefill` `48v fp16` `L=32,768` | `—` | `2,520.8 tok/s` (`+7.2%`) | Chunked prefill |
| `hix2 bench 16k1k` `B=1` cold -> warm radix TTFT | `10,011.01 -> 401.95 ms` (`24.91x`) | `6,333.46 -> 276.92 ms` (`22.87x`) | `15,872` tokens reused |

- **`hix2_moe_prefill_a8_v8` (`M=4, top_k=8`):** `rel_l2=0.000e0`, `max_abs=0.000e0` vs CPU-A8 reference (`cos_sim=0.999357` vs FP16 reference).

---

## 5. LFM3-Omni

Measured on Radeon PRO V620 (`gfx1030`, 512 GB/s peak GDDR6) with `hix2 bench lfm3`, `hix2 serve`, and `hix2 test lfm3`.

### Microbenchmarks & Concurrent Serving (V620)

| Workload | Latency / Speed | Bandwidth / Concurrency |
|---|---|---|
| `hix2 bench lfm3` `ctx=512` prefill | `83.6 ms` (`6,125 tok/s`; `6,062 tok/s` in PR #49) | `—` |
| `hix2 bench lfm3` `ctx=512` backbone / e2e decode | `9.59 ms` (`104.2 tok/s`) / `10.89 ms` (`91.9 tok/s`) | `305.7 GB/s` / `317.6 GB/s` (`62.0%` peak) |
| `hix2 bench lfm3` `ctx=1,024` prefill | `7,866 tok/s` (`130.4 ms`, `7,853 tok/s` in PR #14) | `—` |
| `hix2 bench lfm3` `ctx=1,024` backbone / e2e decode | `9.63 ms` (`103.8 tok/s`) / `10.93 ms` (`91.5 tok/s`; `91.2` in PR #49) | `304.5 GB/s` / `316.4 GB/s` |
| `hix2 serve` `1k/512` `c=1` / `c=8` | `89.2 tok/s/req` (`p50 11.0 ms`) / `71.0 tok/s/req` (`p50 13.7 ms`) | `c=8`: `568 tok/s` agg (`70.8 tok/s/req` in PR #48) |
| `hix2 serve` `16k/1k` `c=1` / `c=8` | `81.2 tok/s/req` (`p50 12.3 ms`) / `44.6 tok/s/req` (`p50 19.3 ms`) | `c=8`: `357 tok/s` agg (`46.9 tok/s/req` in PR #48) |

### Speech Real-Time & HF Golden Parity (V620)

- **Speech RT (`hix2 serve`):**
  - Interleaved (`11.52s` audio): `3.59s` (**`3.21x` RT**).
  - TTS (`3.36s` audio): `0.97s` (**`3.46x` RT**).
  - Streaming (`11.52s` audio): `3.69–3.70s` (**`3.11x` RT**, `first_text 0.03s`, `first_audio 0.10s`; radix-`5x256` iSTFT codec reduced latency `14.3–14.7 ms -> 3.6–3.9 ms`).
- **HF Golden Parity (`hix2 test lfm3`, V620):**
  - `lfm3_golden`: `24` layers, worst `rel_l2=1.023e-3`, logits `2.547e-4`, `argmax 597 == HF`.
  - `lfm3_vision`: worst layer `rel_l2=4.170e-3`, projector `3.318e-3`, GPU prep `1.285e-2`.
  - `lfm3_video`: tower `rel_l2=7.048e-3`, GPU pair path `7.048e-3`.
  - `lfm3_audio`: worst stage `rel_l2=1.219e-3`, projector `1.377e-3`.
  - `lfm3_speech`: depth worst `rel_l2=1.294e-3` (`12/12` codes); codec worst stage `rel_l2=1.022e-3`, waveform `2.291e-3` (`71,040` samples).
- **RDNA3 Cross-Host (`gfx1100`):** `hix2 test lfm3` passes (`lfm3_vcn_420_nv12_resize_patchify rel_l2=0.000e0`, `lfm3_mel_f16 rel_l2=2.922e-5`).

---

## 6. Vision, VCN 3.0/4.0, Scheduler, Container & CPU SIMD

### Qwen4 Vision (`hix2 test qwen4-vision`, 27L HF Golden, `grid=16x18`, `delta=-63`)

| Check | V620 (`gfx1030`, VCN 3.0) | RX 7900 XTX (`gfx1100`, VCN 4.0) | CPU `AVX2` (`16T`) |
|---|---|---|---|
| Synthetic oracle | `cos=1.000000`, `rel_l2=3.208e-4` | `cos=1.000000`, `rel_l2=3.214e-4` | `cos=1.000000`, `rel_l2=2.766e-4` |
| VCN `128x96` JPEG `dma-buf` (`70` tok) | `cos=1.00000` | `cos=1.00000` | `—` |
| HF `after_blocks` / `after_merger` | `0.999995` / `0.999994` (`3.465e-3`) | `0.999994` / `0.999994` (`3.593e-3`) | `0.999995` / `0.999994` |
| HF `image.ppm` / `image.jpg` (VCN vs CPU) | `0.999988` / `0.999375` | `0.999989` / `0.999310` | `0.999990` / `—` |

### Inkling-2 23-Block ViT & VCN 3.0/4.0 Media (`hix2 test vision`)

- **Gate V1 (CPU FP64 parity):** `clip_bf16 rel_l2=6.290e-4`, `exact rel_l2=7.897e-4`.
- **Gate V2 (23-block ViT, `16×16` cells = `1,025` tokens, V620):** `dev_p50=52.48 ms`, `e2e_p50=52.67 ms`, `parity=exact`.
- **Gate V3 (GPU cell packing & VCN `dma-buf`):** `vision_rgb_to_cells_gpu` `parity=bit_exact`; `vcn_jpeg_dmabuf_vit` `quadrants=exact`, `oob_pad=-1.0` on both V620 (VCN 3.0) and XTX (VCN 4.0).
- **Gate V4 (Pooled VCN vs CPU PNG/RGB ingest, V620 `--gpus 2`):**
  - `640×640` (`256` cells): `cpu_png=1.79 ms`, `vcn_unpool=0.89 ms`, `vcn_pool=0.64 ms` (`2.79x` vs PNG, `1.39x` vs unpooled VCN); E2E (`ingest + 23L ViT`) `54.33 ms` vs `53.49 ms`.
  - `1920×1080` (`1,296` cells): `cpu_png=11.27 ms`, `vcn_unpool=2.93 ms`, `vcn_pool=2.66 ms` (`4.23x` vs PNG).
  - `16× 640×640` MJPEG (`4,096` cells): `cpu_png=28.46 ms`, `vcn_unpool=14.27 ms`, `vcn_pipe=8.30 ms` (`3.43x` vs PNG, `1.72x` vs unpooled VCN).
  - `8× 1920×1080` MJPEG (`10,368` cells): `cpu_png=90.09 ms`, `vcn_unpool=23.83 ms`, `vcn_pipe=20.41 ms` (`4.41x` vs PNG, `1.17x` vs unpooled VCN).

### Scheduler Gates (S1–S4), Server, eBPF & Distroless Container

- **Scheduler (`hix2 bench sched`):**
  - `TP=1` (V620 `--gpus 2`, `4×` concurrent `P=256->272 gen=6`): `24/24` exact parity, `radix_hits=4`, `saved_tok=1024`, `wall=508.39 ms` (`509.77 ms` in `hix2:distroless`), `kv_leaks=0`, `hazards_avoided=12`. Also passes `24/24` on XTX.
  - **Gate S1 (`ragged_fusion_parity`, `D=2+P=128`):** `ragged_steps=4`, `exact_parity=6/6`, `kv_leaks=0`.
  - **Gate S2 (`partial_prefix_multiturn_lru`, `max_snaps=2`):** `saved_tok=128`, `exact_parity=4/4`, `kv_leaks=0`.
  - **Gate S3 (`kv_oom_preemption_requeue`, `bpv=32`):** `radix_evicted=82`, `preemptions=3`, `exact_parity=32/32`, `kv_leaks=0`.
  - **Gate S4 (`moe_prefill_fp16`, `--moe-act a16`):** `i8_copy_va=0`, `exact_parity=4/4`, `kv_leaks=0`.
  - `TP=2` (V620 `--gpus 2,3`, `8×` concurrent): `48/48` exact parity, `radix_hits=8`, `saved_tok=2048`, `wall=981.34 ms`, `kv_leaks=0`.
  - `TP=4` (V620 `--gpus 4,5,6,7`, `8×` concurrent): `48/48` exact parity, `radix_hits=8`, `saved_tok=2048`, `wall=4561.90 ms`, `kv_leaks=0`.
- **Server, HF Cold-Pack & eBPF:**
  - `hix2 test server`: `io_uring_server_e2e 15/15` checks pass on V620 (`TP=1`, `TP=2`), XTX, and `hix2:distroless`.
  - `hix2 test hf BlivionIaG/Inkling-2-Mini-HI2-3.5bpw`: cold auto-pack writes `1012` entries (`14.31 GiB`, `sha256_ok=true`, `draft_vocab=32768`); `--prune-safetensors` frees `14,571 MiB` (`3` shards).
  - `hix2 test ebpf`: `zig-out/ebpf/kfd_watch.bpf.o` (`em_bpf=true sections=52 maps=true probes=13`), `reclaim/compact/kfd_evict/kfd_restore/amdgpu_bo/io_uring/ttm_kfd=true`.
- **Distroless Container (`hix2:distroless`):** Built on `gcr.io/distroless/static-debian13:nonroot`, **`28.9MB`** image size (**`17MB`** static `x86_64-linux-musl` / `x86_64_v3` binary), zero ROCm libraries.

### CPU SIMD (`--backend cpu`)

| Suite / Workload | ISA / Threads | Host | Result |
|---|---|---|---|
| `hix2 test vektor1` (`Vektor-1-132M`) | `avx2` / `scalar` | EPYC 7K62 (`par1-cs25`) | `209.17 tok/s` (`avx2`) / `241.57 tok/s` (`scalar`) |
| `hix2 test vektor1` (`Vektor-1-132M`) | `avx2` (`8T`) | Ryzen 7 5800X3D | `216.29 tok/s` |
| `hix2 test vektor1 --cpu-isa avx512` | `avx512` | AVX2-only hosts | `rc=1` (`error.Unsupported`, no `SIGILL`) |
| `hix2 test lfm3` (real-weight HF golden) | `avx2` (`16T`) | EPYC 7K62 (`par1-cs25`) | `24` layers, worst `rel_l2=1.094e-3`, `argmax 597 == HF` |
| `hix2 test qwen4-vision` (HF golden) | `avx2` (`16T`) | EPYC 7K62 (`par1-cs25`) | `after_merger cos=0.999994`, `image.ppm cos=0.999990` |
