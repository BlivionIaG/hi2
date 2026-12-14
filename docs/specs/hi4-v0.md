# HI4 v0 — normative specification

Status: draft, 2026-12-14. Companion to the v6.2 trellis line
([`format-spec-v6.md` §9](../../../v62-quality/docs/format-spec-v6.md)); this
is the W4A4 `v_dot8_i32_i4` format, not a trellis and not a replacement for
v6.2.

## 1. Scope

A 4-bit weight + 4-bit activation linear-layer format for gfx1030 (RDNA2),
decoded by `v_dot8_i32_i4` (int4 x int4 -> int32). It targets prefill and
batched decode throughput. Measured on a V620 (2026-12-14): dot8 is 1.68x the
MAC rate of `sdot4`; against the HI2 v6 trellis kernel at the same shapes it
wins 1.56-1.96x for `M >= 8` and loses 1.2-1.5x at `M = 1` (HI2 moves
3.0-3.2 bpw, Hi4 4.258).

Non-goals: sub-4-bit storage, non-uniform 4-bit codebooks (a LUT decode
breaks `v_dot8`), FP4 `E2M1` (needs a LUT; measured 0.9 dB worse than
uniform int4 at equal grouping), mixed-width dots (no `i4 x i8` on gfx1030),
and a 2.35 bpw claim (Hi4 is 4.25 bpw by construction).

## 2. Notation

`W` is `[R, K]` float; `K` is a multiple of 128. `g` is the stage-2 and
activation group size, `g in {16, 32}`; `g = 32` unless the checkpoint
config selects `16`. `q` is a signed 4-bit integer in `[-8, 7]` (two's
complement). `s1` is the stage-1 per-row scale, `s2` the stage-2
per-group scale. `q8` is a signed 8-bit integer in `[-127, 127]` used by the
A8 escape paths.

## 3. Tensors and bit layout

Per linear layer:

| Tensor | Shape | Dtype | Meaning |
| --- | --- | --- | --- |
| `hi4_weight` | `[R, K/8]` | int32 | 8 packed int4 codes per word |
| `hi4_row_scale` | `[R]` | float16 | stage-1 scale `s1[r]` |
| `hi4_group_scale` | `[R, K/g]` | float8_e4m3fn | stage-2 scale `s2[r,g]` |
| `hi4_rot_signs` | `[K/128, 128]` | int8 (+1/-1) | optional signed-Hadamard mode |
| `hi4_rot` | `[K/128, 128, 128]` | float16 | optional learned mode |
| `hi4_esc_rows` | `[E_r]` | int32 | optional A8 escaped row indices (sorted) |
| `hi4_esc_weight8` | `[E_r, K]` | int8 | optional A8 codes for escaped rows |
| `hi4_esc_cols` | `[E_c]` | int32 | optional A8 escaped column indices in the rotated domain (sorted) |
| `hi4_esc_col_weight8` | `[R, E_c]` | int8 | optional A8 codes for escaped columns (zero on escaped rows) |
| `hi4_esc_col_scale` | `[E_c]` | float16 | optional per-column scale for escaped columns |
The five `hi4_esc_*` tensors are optional and omitted when `E_r = 0` / `E_c = 0`.

Word layout: for word `i` of row `r`, the code for column `8i + j` (`j` in
`0..7`) is `q = (word >> (4*j)) & 0xF`, interpreted as `q - 16` when
`q >= 8`. Bit order is little-endian within the word.

## 4. Weight quantization (encoder)

1. Stage 1: `s1[r] = std(W[r, :])` (sample std, fp32), rounded to fp16.
2. Normalize: `u[r, k] = W[r, k] / s1[r]`.
3. Optional transform (§6) is applied to `u` (and to the activation side).
4. Stage 2, per group of `g`: `s2[r, g] = amax(|u[r, g*g:g*g+g]|) / c`,
   `c` in `[7, 8]` chosen by the encoder (output-aware clipping, §9), then
   rounded to `E4M3`.
   **QAD.** After rounding to `E4M3`, re-evaluate the rounded scale and its
   +/-1-ulp `E4M3` neighbours per group, re-quantize with each, and keep the
   one with the lowest output error. Measured on LFM3: +0.45-0.53 dB weight
   SQNR at g32 and +1.0-1.1 dB at g16, encoder-only, zero extra bits.
5. Codes: `q = clamp(round(u / s2), -8, 7)` with round-half-to-even.
6. Decode: `Wq[r, k] = s1[r] * s2[r, k//g] * q[r, k]`.
7. **Act-order GPTQ** (encoder-only, optional, default on with calibration):
   permute the `g`-column group blocks in descending sensitivity (mean
   `H[k,k]` per block); run the GPTQ block update in that order, then
   unpermute codes and scales back to original column positions. The wire
   format and decoder are unchanged (the permutation is only the
   quantization order).
8. **A8 row escapes (`E_r` rows)**: after int4 quantization select the `E_r`
   rows with the largest Hessian-weighted row error `e_r^T H e_r` (int4
   columns only; escaped columns excluded). For each escaped row re-encode the
   full rotated row `u[r, :]` as int8: per group `s2` from
   `amax(|u[r,g]|)/c8`, `c8 in [112, 127]`, E4M3 QAD neighbours as above;
   `q8 = clamp(round(u/s2), -127, 127)`. The escaped row shares `s1[r]` and
   stores its int8 group scales in `hi4_group_scale[r, :]`; its int4 codes in
   `hi4_weight` are zeroed.
9. **A8 column escapes (`E_c` columns)**: select the `E_c` rotated columns
   with the largest group-max excess (sum over rows of `top1 - top2` within a
   group). For each escaped column store `w_rot[r,c] = s1[r] * u[r,c]` as
   int8 with one fp16 scale per column over non-escaped rows
   (`scale[c] = amax_r |w_rot[r,c]| / 127`, `q8 = round(w_rot / scale)`);
   entries for escaped rows are zero. In the int4 path escaped columns are
   treated as zero (their scale search ignores them) and their codes are 0.

The decoder never needs `W`, `H`, or the encoder state.

## 5. Activation quantization (runtime)

Per token `m` and group `g` (same group size `g` as the weights):

1. `sa[m, g] = max(1e-6, (max(a) - min(a)) / 15)` and
   `mid = (max(a) + min(a)) / 2`. Reconstruction is `a_hat = zp + q*sa` with
   `q in [-8, 7]`; the grid center is `zp - 0.5*sa`, so the non-QAD offset is
   the **float32** value `zp0 = mid + 0.5*sa0` (the grid spans `[lo, hi]`
   exactly). `zp` is a real-valued grid offset, not an integer: snapping it to
   integer value units shifts the grid by up to `0.5/sa` steps and dominated the
   activation error at g16.
2. **Activation QAD (optional, runtime, no stored bits; config
   `activation_qad`)**: evaluate the candidate set
   `sa in sa0 * {0.9375, 1.0, 1.0625}` and grid shift
   `shift in {-0.25, 0.0, 0.25}` with `zp = mid + (0.5 + shift)*sa`
   (9 pairs), quantize the group with each, and keep the pair minimizing the
   sum of squared reconstruction errors in the group:
   `q = clamp(rint((a - zp)/sa), -8, 7)`, `a_hat = zp + q*sa`.
   `qad=False` uses `(sa0, zp0)` directly.
3. `qa = clamp(round((a - zp) / sa), -8, 7)`; pack 8 per int32 with the
   same little-endian nibble order.
4. `sa` (float32) and `zp` (float32) are runtime values, not stored in the
   checkpoint.

## 6. Transform (rotation)

Required to make both `W` and the activations Gaussian enough for int4.
Two modes, both orthogonal and applied on the input dimension `K`:

* `had` (default, free): block-diagonal 128, `R_b = D_b * H_128 / sqrt(128)`,
  where `H_128` is the Sylvester Hadamard and `D_b` is a per-block +/-1
  sign vector stored in `hi4_rot_signs`. Cost: one signed FWHT per 128
  elements on the activation side, folded into `W` offline.
* `learned` (optional): per-block `R_b` (or a Kronecker factorization
  `R_b = A x B` with small factors), learned on calibration (FlatQuant-style
  affine); stored fp16. Cost: a 128x128 matmul per block on activations,
  measured 2-3 % of prefill on an RTX3090 class GPU; must be re-measured on
  V620 before shipping.

Invariant: `x_r = x R`, `W_r = W R`, so `x_r W_r^T = x W^T` exactly.

## 7. Compute and decode

Per group of `g` weights (`w_g = g/8` packed words):

```
acc = 0
for i in 0..w_g-1:                  # 4 words for g32, 2 words for g16
    acc = v_dot8_i32_i4(a_word[i], w_word[i], acc)
y += s1[r] * s2[r, g] * (sa[m, g] * acc + zp[m, g] * sumq[r, g])
```
`sumq[r, g] = sum of the g int4 weight codes of the group` is a per-row-group
constant computed once at load time (`hix2_hi4_prep_sums`); it removes the
activation offset from the dot product: `sum(w*(sa*q+zp)) =
sa*sum(w*q) + zp*sum(w)` with `zp` a float32 grid offset.

`acc` is int32. Scales are applied per group in fp32; `s1` can be hoisted to
the epilogue. Decode cost per 8 weights: one dot instruction; no per-weight
VALU.

**Escapes (optional kernels)**: the main `v_dot8` pass runs on the non-escaped
rows with escaped columns zeroed in the int4 weight stream (they contribute
zero and do not enter `sumq`). Two small extra passes add them back:

* **A8 rows**: for each escaped row `r` (index from `hi4_esc_rows`), compute
  the row output for all columns with `v_dot4_i32_i8` (`sdot4`) by widening
  the int4 activation codes to int8; weight codes are `hi4_esc_weight8` with
  `s1[r]` and `hi4_group_scale[r, :]`. The zero point term uses the per-group
  sum of the int8 weight codes. Cost is proportional to `E_r / R` of the int4
  GEMM.
* **A8 columns**: for each escaped column `c` (index from `hi4_esc_cols`),
  add the rank-1 term `x_rot[m, c] * scale[c] * q8[r, c]` using the
  **unquantized fp16 rotated activation** `x_rot`. The activation-quant
  kernel stores those `E_c` fp16 columns (or a separate gather kernel
  produces them). Cost is `E_c / K` of the int4 GEMM plus the fp16
  activation write. Escaped rows have zero `q8` here (their A8 row covers
  all columns).

## 8. Rate accounting

| Component | Bits / weight | Note |
| --- | ---: | --- |
| Codes | 4.000 | 4 bits/weight |
| `s2` (g, E4M3) | 8 / g | 0.250 at g32, 0.500 at g16 |
| `s1` (row fp16) | 16 / K | 0.0078 at K=2048, 0.0021 at K=7680 |
| **Total (g32)** | **~4.258** | 0.53 GB per 1G weights |
| **Total (g16)** | **~4.508** | +0.25 bpw over g32 |
| A8 row escape | 12 * E_r / R | zeroed int4 row + int8 row + row/group scales already counted |
| A8 column escape | 8 * E_c / K + 16 * E_c / (R*K) | int8 column + per-column fp16 scale |

`fp16` stage-2 at g32 costs 4.508 as well and is not recommended. The optional `had` signs cost 128 bytes per 128-column
block (negligible); the `learned` mode costs 2 KB per 128-block (2 MB at
K=7680 per layer).

## 9. Encoder

1. Capture the layer input covariance `H = X^T X / N` on calibration text.
2. Apply the transform, select escaped columns (`E_c`, group-max excess) and
   zero them out of the int4 target; optionally permute group blocks by
   descending `H` diagonal (act-order GPTQ).
3. GPTQ (LDLQ) over `g`-column blocks with damped `H` (0.01 of the mean
   diagonal), per-group scales, in the act-order permutation; unpermute codes
   and scales back to original column positions.
4. LWC: at each `g`-group choose `c` minimizing the group output error
   `||X_g (u_g - q_g)||` (not the weight MSE — weight-SQNR-optimal clipping
   can worsen the output error); masked escaped columns contribute zero.
5. QAD on `s2` after the transform. For `s2`, search the rounded `E4M3`
   value and its +/-1-ulp neighbours per `g`-group against the group output
   error (the measured +0.5 dB g32 / +1.0 dB g16 win; plain rounding is below
   raw fp16 scales).
6. Select and encode A8 row escapes (`E_r`) by Hessian-weighted row error,
   then encode A8 column escapes (`E_c`) over non-escaped rows.
7. Activation QAD runs at inference per token/group (§5); the checkpoint
   config records whether the runtime uses it.
8. Pack codes, round scales to E4M3, store.

Measured on LFM3-1.7B (real activations, 384 calibration / 128 held-out
tokens, 32 output rows): GPTQ+LWC cuts the held-out output relative error
by 14-26 % vs RTN at 4.258 bpw (§ comparison doc). Error feedback without
the Hessian is harmful (-3 dB); GPTQ requires `H`.

### Lever measurements (LFM3-1.7B, real activations)

`bench_hi4_levers.py` on the box (HIP 7, fp32 model, 512 tokens from
`calib_qad.txt`; Hessian from 384 tokens, held-out 128 tokens; mean of
`layers.12.q_proj`, `layers.12.o_proj`, `layers.22.w1`, `layers.22.w2`;
GPTQ+LWC+QAD weights; activation QAD off/on; raw rows in
`bench/hi4_levers_lfm3.json`, int32-zp baseline rows in
`bench/hi4_levers_lfm3_intzp.json`):

| Arm | bpw | weight SQNR (dB) | weight-only rel err | full rel err (no QAD) | full rel err (QAD) |
| --- | ---: | ---: | ---: | ---: | ---: |
| base g32 | 4.2596 | 18.61 | 0.0521 | 0.0756 | 0.0724 |
| act-order g32 | 4.2596 | 18.73 | 0.0507 | 0.0745 | 0.0713 |
| act-order g16 | 4.5096 | 19.80 | 0.0446 | 0.0641 | 0.0610 |
| act-order g32 + esc 2% rows / 1% cols | 4.4989 | 18.91 | 0.0500 | 0.0738 | 0.0706 |
| act-order g16 + esc 2% rows / 1% cols | 4.7489 | 19.99 | 0.0439 | 0.0634 | 0.0604 |

Findings: g16 is the dominant lever (-15.8 % full error for +0.25 bpw);
act-order is +1.5 % at g32 and +2.2 % at g16 (weight-only); 2%/1 % escapes
cost +0.24 bpw for only -1.0 to -1.5 % full error, so escapes should be
sensitive-layer only; activation QAD is -4.2 % full error at zero weight
bits. The float grid offset is essential: with the old integer `zp`,
base g32 full QAD on `q_proj` was 0.0843 vs 0.0718 now (and g16 was
worse than g32 on full error; with float `zp`, g16 is 0.0611 vs 0.0716).

### End-to-end quality gate (LFM3-Omni-2B, 2026-12-14)

The baseline `hi4-lm` checkpoint (v0, g32, before the act-order/escape
lever stack; config target 4.78, actual quantized-weight bpw **4.266** from
781,911,392 B / 1,466,269,696 weights; safetensors 2,182,030,840 B) was
scored with the same held-out `eval_mix.txt` corpus, 8 x 2048 tokens,
16,376 tokens, fp32 dense dequant (`hi2.evalq.evaluate`):

| Metric | Hi4 v0 g32 | v6.2 2.35 slim | v6.2 2.5 slim | v6.2 2.795 full |
| --- | ---: | ---: | ---: | ---: |
| Quantized-weight bpw | 4.266 | 2.349 | 2.654 | 2.795 |
| PPL (orig 6.1484) | 6.2748 | 6.5523 | 6.3208 | 6.2726 |
| PPL ratio | 1.0206 | 1.0657 | 1.0280 | 1.0202 |
| KLD (nats/tok) | 0.04494 | 0.26371 | 0.20328 | 0.18572 |
| Top-1 agreement | 0.9146 | 0.7982 | 0.8183 | 0.8312 |
| EAR | 0.9261 | 0.8083 | 0.8340 | 0.8416 |

Hi4 buys a much lower KLD than any low-bit v6.2 point (about 4x lower than
2.795 full) at roughly 2x the quantized-weight bits; this is the expected
rate-quality tradeoff, not a same-size comparison. The g16/act-order/escape/
QAD levers above improve matrix-level error but the baseline checkpoint
predates them, so a re-quantized Hi4 checkpoint is the next end-to-end gate.

## 10. Mixed variant (optional, not v0)

A per-16-row-tile `uint8` selector may switch a tile to a v6.2 trellis codec
or an A8 path. That requires the codec-neutral `row_scale` and the
`tile_code_id` wire from the v6.2 work; it is out of scope for v0.

## 11. Conformance

* Golden pack/unpack vectors, including `q = -8` and all-zero words.
* E4M3 scale round-trip: encode `s2`, decode, and check the dequantized
  weight equals `s1 * round_e4m3(s2) * q`.
* Transform identity: `max |x W^T - (x R)(W R)^T| < 1e-5` for both modes.
* Activation offset edge: non-QAD `zp = mid + 0.5*sa`, all-equal groups
  (`max == min` -> `sa = 1e-6`, codes 0). `zp` is float32 in the kernel args.
* Output-error regression on a held-out slice, not only weight SQNR.
* QAD conformance: for a fixed group, the stored `E4M3` scale equals the
  neighbour-search winner, not the plain `amax/c` rounding.
* g16 conformance: `hi4_group_scale` has shape `[R, K/16]`; `sumq` per 16
  weights; dot loop uses 2 words per group.
* Act-order conformance: act-order and natural-order decoders produce the
  same wire schema; held-out output error is not worse than natural order.
* Escape conformance: escaped rows dequantize from `hi4_esc_weight8` with
  `s1` and their `hi4_group_scale`; escaped columns dequantize from
  `hi4_esc_col_weight8 * hi4_esc_col_scale` for non-escaped rows only; int4
  codes at escaped rows/columns are zero; `dequantize(include_col_escapes=False)`
  zeroes the escaped columns on non-escaped rows.
* Activation QAD conformance: the 9-pair `(scale x grid-shift)` search never
  has higher group MSE than the non-QAD `(sa0, zp0)` pair; codes stay in
  `[-8, 7]`.

## 12. Limits

Hi4 is a throughput format: at 4.258 bpw a calibrated int4 model is
expected to lose 1-3 QA points at 7B class (2-3 PPL tenths), and it loses
~4 dB weight SQNR against the 4.25 bpw v6.2 trellis at the same bytes. Its
wins are the 1.68x dot rate (measured 1.56-1.96x at M >= 8 against the HI2
v6 kernel) and half the bytes of int8; at M = 1 it is 1.2-1.5x slower than
a 3.0-3.2 bpw HI2 trellis model on the same shapes.

## 13. Checkpoint contract (for hix2 and the reference decoder)

A Hi4 checkpoint is a standard HF directory plus a `quantization_config`:
`{"quant_method": "hi4", "version": "hi4-v0", "group_size": 32,
"activation_group_size": 32, "activation_quant": "per_token_asym_int4",
"activation_qad": true, "rotation": "had", "gptq": true,
"act_order_gptq": true, "escapes": {"row_frac": 0.0, "col_frac": 0.0}}`.
Per-quantized Linear `<prefix>`, the store holds:

| Tensor | Shape | Dtype |
| --- | --- | --- |
| `<prefix>.hi4_weight` | `[R, K/8]` | int32 |
| `<prefix>.hi4_row_scale` | `[R]` | float16 |
| `<prefix>.hi4_group_scale` | `[R, K/g]` | float8_e4m3fn |
| `<prefix>.hi4_rot_signs` | `[K/128, 128]` | int8 (only for `rotation: had`) |
| `<prefix>.hi4_esc_rows` | `[E_r]` | int32 (optional) |
| `<prefix>.hi4_esc_weight8` | `[E_r, K]` | int8 (optional) |
| `<prefix>.hi4_esc_cols` | `[E_c]` | int32 (optional) |
| `<prefix>.hi4_esc_col_weight8` | `[R, E_c]` | int8 (optional) |
| `<prefix>.hi4_esc_col_scale` | `[E_c]` | float16 (optional) |

Group size `g` is 32 unless the layer appears in
`quantization_config.layer_group_sizes` (g16 for sensitive layers) or the
config sets `group_size: 16` globally. `activation_group_size` must equal `g`
(weight and activation groups share the same g). The loader validates `K % 128 == 0`,
the tensor shapes, and `version`; it derives `Wq` on the fly and never needs
calibration artifacts. Unquantized tensors (embeddings, norms, lm_head by
policy) keep their original names and dtypes.
