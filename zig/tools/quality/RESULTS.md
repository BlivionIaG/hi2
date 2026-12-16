# LFM3-1.7B HI2 v6.2 quality proof

Status: **FAIL** for both measured checkpoints in the **A16 weight-only**
configuration. This is not an HI2 A8 receipt and not a shipping receipt.

## Activation mode (critical)

This harness runs **A16**: the HI2 weights are canonically dequantized to FP16
and the LFM3 runner uses FP16 activations. It does **not** exercise HI2's A8
per-token activation quantization or the A8 GEMM path. The 2.75/3.0 results
below are therefore a weight-reconstruction diagnostic, not an A8 quality
proof.

A8 adds activation quantization error, so an A16 failure cannot be assumed to
pass at A8. Conversely, an A16 pass would not certify A8. A real A8 gate needs
the LFM3 HI2 runtime (or an explicit A8 activation-quantization simulation),
neither of which exists in this tree yet.

## Harness

- Host: par1-cs25, one Radeon PRO V620 (HIX2 gfx1030 slot 2).
- Base pack: `lfm3-1.7b-base.hix2pack`, payload 3.22 GiB,
  sha256 `e115671dfa4c861b73db8cca5db4daf841e9ea541dcc5bac4bdb31b8a27394b5`.
- Tokenizer: LFM3-1.7B `tokenizer.json`, sha256
  `7e226e34bface23ccf6e495d157bf77186c1c30a7659880e1a8994db528c3701`.
- Corpus: `tools/quality/heldout_corpus.txt`, 9,900 B, 3,246 scored tokens.
- Quant path: 2.75/3.0 HI2 v6.2 safetensors -> canonical
  `hi2_v6.dequantizeLinearV6F64` -> FP16 HF model -> text-only `.lfm3`
  `hix2 pack` -> `hix2 quality`.
- Base-vs-base control: ratio 1.000000, KL 0.000000, top1 1.000000, pass.

## Results

50k-token gate (v2 profiles, 60k truncated corpus):

| arm | PPL base | PPL quant | ratio | ratio 95% CI | mean KL | top1 | gate |
|---|---:|---:|---:|---:|---:|---:|---|
| 2.75 a16 | 4.497030 | 9.319752 | **2.072424** | [2.016059, 2.133606] | 0.809985 | 0.693912 | FAIL (1.10/0.12/0.85) |
| 3.0 a16 | 4.497030 | 5.540082 | **1.231942** | [1.219726, 1.245345] | 0.270518 | 0.816397 | FAIL (1.06/0.08/0.90) |

Earlier 3,246-token diagnostic (superseded by the 50k runs above):

| checkpoint | PPL base | PPL quant | ratio | mean KL | top1 | gate |
|---|---:|---:|---:|---:|---:|---|
| 2.75 bpw | 26.465950 | 69.980516 | **2.644172** | 1.220311 | 0.543130 | FAIL |
| 3.0 bpw | 26.465950 | 40.248609 | **1.520769** | 0.629982 | 0.653728 | FAIL |

Thresholds: PPL ratio <= 1.05, mean KL <= 0.02, top1 agreement >= 0.95.

## Root cause evidence

- Dequant parity was re-checked against canonical
  `hi2_v6.dequantizeLinearV6F64`: a real 16x128 f1 slice matches at relative
  L2 0.000209 (FP16 rounding) and a real 16x256 block-scaled 3.0 slice is
  bit-identical after FP16 cast.
- The dequantized 2.75 weights reproduce the encoder's measured
  `14.9691 dB` weight SQNR; the worst quantized tensor is ~0.2045 relative L2.
- The 50k A16 arm is A16/FP16, so it does not include A8 activation
  quantization error. A8 simulation exists but the 50k A8 run was stopped to
  prioritize the port; there is no A8 receipt yet.
- Therefore the PPL gap is **not** a dequant rotation/scale defect. It is the
  weight/activation fidelity of the current model-level quantizer path.
- `quantize-model` has no per-layer Hessian/GPTQ calibration unless a Hessian
  is supplied; the measured checkpoints used QAD row-scale refinement only.
  This is the leading cause of the large gap.
- A 3.0 bpw checkpoint helps (ratio 1.52 vs 2.64) but still fails by a wide
  margin; bitwidth alone does not repair it.

## Consequence

The Zig/Metal/KFD port, pack path, dequant path, and quality harness are
verified. The quantizer's model-level quality is not: it fails the agreed gate
on both measured points. Do not ship these checkpoints as quality-qualified.
The next required work is Hessian/GPTQ (activation-aware) calibration and a
re-run of this gate.
