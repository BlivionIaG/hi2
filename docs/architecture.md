# How hi2 works (HI2 v6.2 + HI2 v7 draft + Hi4)

`hi2` converts an eligible Hugging Face checkpoint (`K % 128 == 0` on target
linear layers) into a compact checkpoint (`quant_method: "hi2"`). Production
remains **HI2 v6.2**, alongside the **HI2 v7.0** specification/reference
implementation ([specs/hi2-v7.md](specs/hi2-v7.md)) and the companion **Hi4**
W4A4 format.

## HI2 v6.2 production path

```mermaid
flowchart LR
    S["HF/MXFP4 source<br/>body-only view"] --> P["PTQ encode<br/>quantize-model --qad 0"]
    P --> C["HI2 v6.2 checkpoint<br/>per-expert exact widths<br/>attn/shared plain8"]
    C --> Q["Layer-wise QAD<br/>qad-dsv41 / qad-mistral5"]
    K["Calibration corpus<br/>>=524,288 MoE tokens"] --> Q
    Q --> R["QAD output + qad.json report"]
    R --> V["Verifier: coverage, codecs, qad=true"]
```

- **Codec:** 16×16 `u24_trellis` tiles, one codec id per tensor, `plain6` /
  `plain7` / `plain8` for special tensors.
- **Sizes:** exact anchors at 0.25 bpw from 2.00 to 6.00; `plain8` at 8.00.
- **Allocation:** routing + sensitivity -> per-expert widths. The 2.8 file
  target is a 2.737 routed-expert mean with plain8 non-expert lanes.
- **Production order:** PTQ (`--qad 0 --allow-nonproduction`), then
  `qad-dsv41` / `qad-mistral5`; `quantize-model --qad 1` is only a row-scale PTQ finalizer.
- **Calibration floor:** 524,288 MoE tokens; dense floor 262,144. Real
  tokenized text, not generated tokens.
- **QAD defaults:** 200 steps/layer, batch 4, val 8, window 2048, RFS-Act
  0.06, `lr_cb=1e-2`.

## Hi4 companion

Hi4 is the W4A4 int4 `v_dot8` format for RDNA2, optimized for prefill speed.
It shares the tooling and calibration flow but has its own wire and codec
rules; see [specs/hi4-v0.md](specs/hi4-v0.md) and
[specs/v62-vs-hi4.md](specs/v62-vs-hi4.md).

## Module map

| Module | Job |
| --- | --- |
| `zig/src/quantizer/hi2_v62.zig` | v6.2 codec words, dequant, row-scale storage |
| `zig/src/quantizer/port/pipeline.zig` | PTQ orchestration, exact width map, production policy |
| `zig/src/quantizer/port/qad_v6.zig` | Quantized linear/experts forward-backward, RFS-Act, row-scale and cb3 gradients |
| `zig/src/quantizer/port/qad_layerwise.zig` | Validation split, micro-batches, AdamW, cosine LR, clipping, rollback |
| `zig/src/quantizer/port/qad_dsv41_layer.zig` | DSV4.1 layer bridge: sparse MLA, compressor/indexer, mHC seams, shared/routed experts |
| `zig/src/quantizer/port/qad_dsv41_model.zig` | Checkpoint load/capture/export and teacher snapshots |
| `zig/src/quantizer/port/qad_dsv41_run.zig` | `qad-dsv41` orchestration, windows, layer loop, report |
| `zig/tools/quantizer/expert_plan.zig` | Per-expert width allocation |
| `zig/src/loader/safetensors_shards.zig` | Multi-shard streaming (`model.safetensors*` and `consolidated.safetensors*`) |
| `zig/src/loader/tokenizer.zig` | HF BPE + Tekken v15 (`tekken.json`) tokenizer |
| `zig/src/quantizer/port/mistral5_config.zig` | Mistral-5-Nano `params.json` parser, 3.90 bpw normative v6.2 planner, HF `config.json` synth |
| `zig/src/quantizer/port/qad_mistral5_*.zig` | Mistral-5-Nano GDP/DSA/Wide-Residual/Shortcut-MoE layerwise QAD (`qad-mistral5`) |
| `zig/tools/quantizer/kfd_backend.zig` / `kfd_encoder.zig` | Direct `/dev/kfd` AQL HAL (`gfx1030`-filtered multi-GPU worker pool via `--gpus`) |
| `zig/tools/quantizer/main.zig` | CLI: `quantize-model`, `expert-plan`, `qad-dsv41`, `qad-mistral5`, `verify-model` |
| `zig/src/loader/hi2_v6.zig` | v6.2 codec table and checkpoint validation |
| `zig/src/loader/hi2_v6_profiles.zig` | v6.2 codec set and version parsing |
| `zig/src/loader/hi2_v7.zig` | v7.0 (`HI2BLOB7`) codec registry (`CODES_V7`, drops `plain5/6/7`), `input_major` indexing, `OutlierStrip`, `MicroExpU4`, `QadDeltaOverlay`, and reference tile codecs |
| `zig/src/quantizer/hi2_v7.zig` | v7.0 outlier-channel stripper, `u4` micro-exponents, act-order Hessian ranking, and SQNR-verified `quantizeMatrixV7`/`dequantizeMatrixV7` |

## Boundaries

- **One HI2 format:** v6.2. There is no v5/v6.0/v6.1/v4 public path.
- **One production codec set:** `rdna2`; no fast codec ladder in
  production.
- **One codec per tensor:** intra-tensor codec mixing is not decodable with the
  current codec-neutral `row_scale`.
- **Training is tool-only:** calibration, GPTQ and QAD live inside `hi2`; the
  native runtime contains no training logic.
- **Dense verification is not serving verification:** both are required.
