# v6.2 trellis vs Hi4 W4A4: effectiveness on LFM3-1.7B

Status: measurement, 2026-12-14. Specs: v6.2 is
[`format-spec-v6.md` §9](../../../v62-quality/docs/format-spec-v6.md); Hi4 is
[`hi4-v0.md`](hi4-v0.md).

## Protocol

* Model: `LiquidAI/LFM3-1.7B`, CPU float32; 512 tokens of repo text.
* Split: 384 calibration tokens (Hessian), 128 held-out tokens.
* Layers: L12 `q_proj`/`o_proj`, L22 `feed_forward.w2`/`w1`; 32 output rows
  sampled uniformly per layer (16-row tiles intact).
* Rate: both formats at **4.258 bpw** (v6.2 `u24_tri_f2_k4p25_d2`; Hi4 int4
  g32 + row fp16 + group `E4M3`).
* Metric: held-out output relative error
  `||XW - XWq|| / ||XW||` on the sampled rows (lower is better). Weight SQNR
  is reported but is **not** the decision metric.
* Hi4 rows: RTN (max clip) and GPTQ+LWC (real Hessian, output-aware clip).
  v6.2 rows: plain encoder and the calibrated encoder (GPTAQ + Block-LDLQ
  with the rotated Hessian).

## Result

| Layer | Hi4 RTN | Hi4 GPTQ+LWC | v6.2 4.25 | v6.2 4.25 + H |
| --- | ---: | ---: | ---: | ---: |
| L12 q_proj | 0.0871 | 0.0624 | 0.0533 | **0.0410** |
| L12 o_proj | 0.0735 | 0.0598 | 0.1315 | **0.0554** |
| L22 w2 | 0.1447 | 0.1130 | 0.1083 | **0.0583** |
| L22 w1 | 0.0688 | 0.0592 | 0.0460 | **0.0479** |

Weight SQNR (same rows): Hi4 RTN 19.9-20.0, Hi4 GPTQ+LWC 19.7-20.0, v6.2
22.3-24.0, v6.2+H 15.6-22.7. The v6.2+H weight SQNR is *lower* on `o_proj`
(15.57) while its output error is the best in the table: both calibrated
encoders trade weight-space error for output-space error, and only the
output metric ranks them.

## What it says

1. **At equal bytes, v6.2 wins on output error on all four layers** with its
   calibrated encoder: 7 % (o_proj) to 48 % (w2) lower relative error than
   Hi4 GPTQ+LWC. The uncalibrated trellis loses badly on `o_proj`
   (0.1315), which is exactly why the Hessian matters for both formats.
2. **The Hessian is the biggest single lever for either format.** Hi4 went
   0.0871 -> 0.0624 (q_proj) and 0.1447 -> 0.1130 (w2); v6.2 went
   0.1315 -> 0.0554 (o_proj) and 0.1083 -> 0.0583 (w2).
3. **Weight SQNR misleads.** The best-output rows have lower weight SQNR
   than their RTN counterparts. Any acceptance test must use held-out
   activations, not weight MSE.
4. **Hi4's remaining case is the dot rate.** It has no quality argument at
   4.258 bpw and no presence below 4.25 bpw. The 2x `v_dot8` prefill rate is
   its only advantage, and it must be measured on the V620 (the 2026-06-28
   microbenchmark was not a GEMM roofline).

## Decision: what to pick

| Target | Pick | Why |
| --- | --- | --- |
| 2.0-2.75 bpw (any workload) | **v6.2 trellis** | Hi4 cannot reach these rates (4.25 bpw floor). |
| 4.25 bpw, decode-bound or quality-bound | **v6.2 trellis + calibrated encoder** | Best output error per byte; fewer decode bytes than Hi4 at 4.25? Equal at 4.25, but v6.2 has 2.5 bpw tiers below. |
| 4.25 bpw, prefill-bound with quality slack | Hi4 W4A4 + GPTQ/LWC | Only if a measured `v_dot8` GEMM beats `sdot4` by >=1.6x on the target shape; quality is 7-48 % worse at equal bytes. |
| Shared encoder tech | both | Output-aware LWC, GPTQ/GPTAQ with the real Hessian, Hadamard transform, QAD on scales. |

Bottom line: **the trellis is the format; Hi4 is a prefill experiment.** v6.2
carries the quality-per-byte and the sub-4-bpw tiers; Hi4 is worth building
only if a V620 GEMM measurement shows the dot8 prefill gain is real and the
served workload is prefill-dominated.

## Limits

32 rows per layer, 128 held-out tokens, one calibration split, weight-only
model state (no full-model PPL/KL). The ranking is per-layer reconstruction
on LFM3-1.7B; a full-model PPL gate is still required before any shipping
claim, and the trellis numbers here use the Python encoder (no QAD on the
served scales).
