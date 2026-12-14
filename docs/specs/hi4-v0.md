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

`W` is `[R, K]` float; `K` is a multiple of 32 (groups) and 256 (tiles in the
mixed variant). `g = 32` unless stated. `q` is a signed 4-bit integer in
`[-8, 7]` (two's complement). `s1` is the stage-1 per-row scale, `s2` the
stage-2 per-group scale.

## 3. Tensors and bit layout

Per linear layer:

| Tensor | Shape | Dtype | Meaning |
| --- | --- | --- | --- |
| `hi4_weight` | `[R, K/8]` | int32 | 8 packed int4 codes per word |
| `hi4_row_scale` | `[R]` | float16 | stage-1 scale `s1[r]` |
| `hi4_group_scale` | `[R, K/32]` | float8_e4m3fn | stage-2 scale `s2[r,g]` |
| `hi4_rot_signs` | `[K/128, 128]` | int8 (+1/-1) | optional signed-Hadamard mode |
| `hi4_rot` | `[K/128, 128, 128]` | float16 | optional learned mode |

Word layout: for word `i` of row `r`, the code for column `8i + j` (`j` in
`0..7`) is `q = (word >> (4*j)) & 0xF`, interpreted as `q - 16` when
`q >= 8`. Bit order is little-endian within the word.

## 4. Weight quantization (encoder)

1. Stage 1: `s1[r] = std(W[r, :])` (sample std, fp32), rounded to fp16.
2. Normalize: `u[r, k] = W[r, k] / s1[r]`.
3. Optional transform (§6) is applied to `u` (and to the activation side).
4. Stage 2, per group of 32: `s2[r, g] = amax(|u[r, 32g:32g+32]|) / c`,
   `c` in `[7, 8]` chosen by the encoder (output-aware clipping, §9), then
   rounded to `E4M3`.
   **QAD.** After rounding to `E4M3`, re-evaluate the rounded scale and its
   +/-1-ulp `E4M3` neighbours per group, re-quantize with each, and keep the
   one with the lowest output error. Measured on LFM3: +0.45-0.53 dB weight
   SQNR at g32 and +1.0-1.1 dB at g16, encoder-only, zero extra bits.
5. Codes: `q = clamp(round(u / s2), -8, 7)` with round-half-to-even.
6. Decode: `Wq[r, k] = s1[r] * s2[r, k//32] * q[r, k]`.

The decoder never needs `W`, `H`, or the encoder state.

## 5. Activation quantization (runtime)

Per token `m` and group `g` of the current block:

1. `sa[m, g] = (max(a) - min(a)) / 15`, `zp[m, g] = round((max(a) + min(a)) / 2)`
   (or the QAD-tuned pair). The zero point must be the **center** of the group:
   `q in [-8, 7]` with `sa = (max-min)/15` then spans exactly `[min, max]`.
   Anchoring `zp` at `min` (an earlier draft) saturates every value above
   `min + 7*sa`, measured as a 1.6x larger group error.
2. `qa = clamp(round((a - zp) / sa), -8, 7)`; pack 8 per int32 with the
   same little-endian nibble order.
3. `sa`/`zp` are runtime values, not stored in the checkpoint.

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

Per 32-group of `K`:

```
acc = 0
for i in 0..3:                      # 4 words = 32 weights
    acc = v_dot8_i32_i4(a_word[i], w_word[i], acc)
y += s1[r] * s2[r, g] * (sa[m, g] * acc + zp[m, g] * sumq[r, g])
```
`sumq[r, g] = sum of the 32 int4 weight codes of the group` is a per-row-group
constant computed once at load time (`hix2_hi4_prep_sums`); it removes the
activation zero point from the dot product: `sum(w*(sa*q+zp)) =
sa*sum(w*q) + zp*sum(w)`.

`acc` is int32 (32 products of 7-bit values fit exactly). Scales are applied
per group in fp32; `s1` can be hoisted to the epilogue. Decode cost per 8
weights: one dot instruction; no per-weight VALU.

## 8. Rate accounting

| Component | Bits / weight | Note |
| --- | ---: | --- |
| Codes | 4.000 | 4 bits/weight |
| `s2` (g32, E4M3) | 0.250 | 8 bits / 32 weights |
| `s1` (row fp16) | 16 / K | 0.0078 at K=2048, 0.0021 at K=7680 |
| **Total** | **~4.258** | 0.53 GB per 1G weights |

`g16` stage-2 costs 4.508 bpw; `fp16` stage-2 at g32 costs 4.508 as well and
is not recommended. The optional `had` signs cost 128 bytes per 128-column
block (negligible); the `learned` mode costs 2 KB per 128-block (2 MB at
K=7680 per layer).

## 9. Encoder

1. Capture the layer input covariance `H = X^T X / N` on calibration text.
2. Apply the transform, then GPTQ (LDLQ) over 128-column blocks with
   damped `H` (0.01 of the mean diagonal), per-group scales.
3. LWC: at each 32-group choose `c` minimizing the group output error
   `||X_g (u_g - q_g)||` (not the weight MSE — weight-SQNR-optimal clipping
   can worsen the output error).
4. QAD on `s2` (and on the activation `sa`/`zp`) after the transform. For
   `s2`, search the rounded `E4M3` value and its +/-1-ulp neighbours per
   32-group against the group output error (the measured +0.5 dB g32 /
   +1.0 dB g16 win; plain rounding is below raw fp16 scales).
5. Pack codes, round scales to E4M3, store.

Measured on LFM3-1.7B (real activations, 384 calibration / 128 held-out
tokens, 32 output rows): GPTQ+LWC cuts the held-out output relative error
by 14-26 % vs RTN at 4.258 bpw (§ comparison doc). Error feedback without
the Hessian is harmful (-3 dB); GPTQ requires `H`.

## 10. Mixed variant (optional, not v0)

A per-16-row-tile `uint8` selector may switch a tile to a v6.2 trellis codec
or an A8 path. That requires the codec-neutral `row_scale` and the
`tile_code_id` wire from the v6.2 work; it is out of scope for v0.

## 11. Conformance

* Golden pack/unpack vectors, including `q = -8` and all-zero words.
* E4M3 scale round-trip: encode `s2`, decode, and check the dequantized
  weight equals `s1 * round_e4m3(s2) * q`.
* Transform identity: `max |x W^T - (x R)(W R)^T| < 1e-5` for both modes.
* Activation zp edge: `zp` at both ends of the int4 range, all-equal groups
  (`max == min` -> `sa = eps`, codes 0).
* Output-error regression on a held-out slice, not only weight SQNR.
* QAD conformance: for a fixed group, the stored `E4M3` scale equals the
  neighbour-search winner, not the plain `amax/c` rounding.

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
"activation_quant": "per_token_sym_int4", "rotation": "had", "gptq": true}`.
Per-quantized Linear `<prefix>`, the store holds:

| Tensor | Shape | Dtype |
| --- | --- | --- |
| `<prefix>.hi4_weight` | `[R, K/8]` | int32 |
| `<prefix>.hi4_row_scale` | `[R]` | float16 |
| `<prefix>.hi4_group_scale` | `[R, K/32]` | float8_e4m3fn |
| `<prefix>.hi4_rot_signs` | `[K/128, 128]` | int8 (only for `rotation: had`) |

Group size is 32 unless the layer appears in
`quantization_config.layer_group_sizes` (g16 for sensitive layers). The
loader validates `K % 32 == 0`, the tensor shapes, and `version`; it derives
`Wq` on the fly and never needs calibration artifacts. Unquantized tensors
(embeddings, norms, lm_head by policy) keep their original names and dtypes.
