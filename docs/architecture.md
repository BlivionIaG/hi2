# How hi2 works

`hi2` converts eligible local Hugging Face checkpoints into compact low-bit
checkpoints using the Zig `0.17.1` `hi2-zig` toolchain, targeting
[`BlivionIaG/hix2`](https://github.com/BlivionIaG/hix2) (RDNA1/2/3 + Apple
Metal 4) and [`vllm-rdna`](https://github.com/opengfx1030/vllm-rdna) (RDNA2/3).

Supported formats and toolkits:

- **HI2 v6.2** (`hi2v6_*`, `format_version: "6.2"`) — production format.
- **HI2 v7.0** (`HI2BLOB7`, `#166`) — normative spec, loader, and TrellisMX
  Mk2 / QTIP quantizer (Full KFC QAD tracked in active Draft PR `#167`).
- **FITQ 2.0** (`#169`) — native Zig + Metal 4 + Accelerate FP64
  `fitq2-convert` CLI with `--heal`, `--hin`/`--hout`, `--budget-bpw`, and
  streaming sharded output.
- **Hi4** — companion W4A4 int4 `v_dot8` format.
- **Spotlight** (`#168`) — sidecar adapter training, packaging, model-card, and
  evaluation toolkit under `tools/spotlight/`.

## HI2 v6.2 production path

```mermaid
flowchart LR
    S["HF/MXFP4 source<br/>local safetensors"] --> P["PTQ encode<br/>quantize-model --qad 0"]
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
- **Mistral-5 Option C4 (`#164`):** `2.625 bpw` mixed HI2 v6.2 with
  `embed_row_i8`, `HIX2VHB1` vocab head, MTP export, and `qad-mistral5` with
  `FrozenPrefixCache` for trainable `cid=9` `shared_experts`.
- **DSV4.1 `FrozenPrefixCache` (`#165`):** bounded LRU pool with streaming
  spill caching frozen attention/mHC/router/shared projections during
  `qad-dsv41`.
- **Production order:** PTQ (`--qad 0 --allow-nonproduction`), then
  `qad-dsv41` / `qad-mistral5`; `quantize-model --qad 1` is only a row-scale
  PTQ finalizer.
- **Calibration floor:** 524,288 MoE tokens; dense floor 65,536 (PTQ) /
  262,144 (QAD). Real tokenized text, not generated tokens.

## FITQ 2.0 path (`#169`)

- **Codec & format:** `zig/src/quantizer/fitq2_format.zig` (runtime HIP
  decoder lives in [`BlivionIaG/hix2`](https://github.com/BlivionIaG/hix2) at
  `kernels/hip/quant/hix2_kir_fitq2.h`) — all 15 trellis codes
  (`fq0p5`..`fq6`), `plain8`, `int8row`, `input_major` tile order, 256 B tensor
  / 16 KiB shard alignment, float-free `weights_sha256`, and `StreamingWriter`
  (single-group temp shards flushed whenever pending bytes exceed `--shard-gb`).
- **Linear algebra & kernels:** Apple Accelerate IEEE FP64 AMX (`cblas_dsyrk`,
  `cblas_dgemm`, `dpotrf_`, `dtrtri_`, `dtrsm_`) with pure-Zig fallback on
  non-macOS; Metal 4 Viterbi (`fitq2_quantize.metal`, including zero-DRAM
  `fast_v4k8`), FWHT, tile pack, and `+0 B` FP32 `s_row` healing (`--heal`).
- **CLI:** `zig/tools/quantizer/fitq2_convert.zig` (`hi2 fitq2-convert`)
  streams BF16/F16/F32 dense and fused 3-D MoE checkpoints with optional
  `--hin` / `--hout` (`.pt` ZIP or `H2HT` `.bin`), dead-channel masking,
  layer-scoped `H_in` Cholesky eviction, and `--budget-bpw`.

## Hi4 companion

Hi4 is the W4A4 int4 `v_dot8` format for RDNA2, optimized for prefill speed.
It shares the tooling and calibration flow but has its own wire and codec
rules; see [specs/hi4.md](specs/hi4.md) and
[specs/v62-vs-hi4.md](specs/v62-vs-hi4.md).

## Module map

| Module | Job |
| --- | --- |
| `zig/src/quantizer/hi2_v62.zig` | HI2 v6.2 codec words, dequant, row-scale storage |
| `zig/src/quantizer/port/pipeline.zig` | PTQ orchestration, exact width map, production policy |
| `zig/src/quantizer/port/qad_v6.zig` | Quantized linear/experts forward-backward, RFS-Act, row-scale and cb3 gradients |
| `zig/src/quantizer/port/qad_layerwise.zig` | Validation split, micro-batches, AdamW, cosine LR, clipping, rollback |
| `zig/src/quantizer/port/qad_dsv41_layer.zig` | DSV4.1 layer bridge + `FrozenPrefixCache` (`#165`) |
| `zig/src/quantizer/port/qad_dsv41_model.zig` | Checkpoint load/capture/export, teacher snapshots, `FrozenPrefixCache` LRU pool |
| `zig/src/quantizer/port/qad_dsv41_run.zig` | `qad-dsv41` orchestration, windows, layer loop, report |
| `zig/src/quantizer/port/qad_qwen4_engine.zig` | Qwen4-35B-A3B Full-KFC + layerwise QAD (`qad-qwen4`); executes PLE (`pleForwardInplace`) **before** `attn_hc` (`hcSublayerIn`) in forward and reverses (`hcSublayerInBackward` on `s_post_ple` before `pleBackwardInplace`) in backward, matching `hix2/src/model/qwen4/forward.zig:10729-10742`; exports the 251 safe dense + `lm_head` projections (`qwen4_config.isPlain8DenseProjection`) as `hi2v7` `plain8` (`cid=23`, `rot_in=128`, `rot_out=1`, `k_out=0`, `blk_k=0`) and feeds their dequantized values through `FrozenPrefixCache` + MoE QAD; emits per-layer phase timing (`prefix_s`, `hessian_s`, `viterbi_s`, `qad_s`, `export_s`, `prop_s`) |
| `zig/src/quantizer/port/qad_qwen4_layer.zig` | Shared Qwen4/Inkling-2 routed MoE QAD kernel: caches frozen `w13` `gu_raw` (+ optional outlier strip; `2 GiB` cap with fallback to `x_q` cache / on-the-fly), persistent worker pool (`qad_pool.zig`), pre-allocated per-worker scratch, SIMD FWHT/SwiGLU/RFS, and dispatches to `qad_qwen4_metal.zig` when eligible |
| `zig/src/quantizer/port/qad_qwen4_metal.zig` | Zero-link-dep `dlopen` Metal GPU offload (`HI2_QAD_METAL=auto|0|1`) executing fused `w13` scale (+ optional `out_term` for `k_out > 0`) / (softcapped) SwiGLU / FWHT-128 / A8+RFS (`qad_cos_pi_norm_plus_int`), CSR tile-grouped `simdgroup_float8x8` `w2` fwd/bwd GEMMs (`int8` when exact, else `f32`), deterministic MSE + `g_rs`, double-float `w2`/`w13` `grad_row_scale`, and inverse FWHT-128 in one command buffer over `storageModeShared` |
| `zig/src/quantizer/port/qad_inkling2_*.zig` | Inkling-2-Mini HI2 v7 PTQ + 48-visit looped calibration (`qad_pool`) & pooled frozen-code `row_scale` QAD (`qad-inkling2`) via `InklingQadWorkspace` (full-layer `w13` `gu_raw`+`out_term` cache up to `2 GiB` with streaming per-microbatch `qad_pool` fallback, orthogonal `OUTER_SVH` target transform for `w2`, optional Metal offload, per-layer `hessian_s`/`viterbi_s`/`qad_s`/`export_s` telemetry); `plain8` core dense/`lm_head`, preserves `vision.safetensors` & standalone `mtp.safetensors` (excluded from `model.safetensors.index.json` for DSpark), rejects unimplemented `--final-kl`; emits intermediate HI2 v7.0 artifacts pending the companion runtime Inkling HI2 v7 serving loader |
| `zig/src/quantizer/port/mistral5_config.zig` | Mistral-5-Nano `params.json` parser, Option C4 `2.625 bpw` & `3.90 bpw` planners (`#164`) |
| `zig/src/quantizer/port/qad_mistral5_*.zig` | Mistral-5-Nano GDP/DSA/Wide-Residual/Shortcut-MoE layerwise QAD (`qad-mistral5`) |
| `zig/src/loader/hi2_v6.zig` | v6.2 codec table and checkpoint validation |
| `zig/src/loader/hi2_v6_profiles.zig` | v6.2 codec set and version parsing |
| `zig/src/loader/hi2_v7.zig` | v7.0 (`HI2BLOB7`) codec registry (`CODES_V7`), `input_major` indexing, `OutlierStrip`, `MicroExpU4`, `QadDeltaOverlay` (`#166`) |
| `zig/src/quantizer/hi2_v7.zig` | v7.0 outlier-channel stripper, `u4` micro-exponents, act-order Hessian ranking, KFC Fisher curvature |
| `zig/tools/quantizer/eval_v7.zig` | `eval-v7` 6-pillar verification and ablation harness (`--kfc-kl-steps` defaults to `0`, opt-in warning) |
| `zig/src/quantizer/port/qad_eval.zig` | QAD quality gate + shared `final-KL` / `--kfc-kl-steps` opt-in warning helper (`FINAL_KL_OPT_IN_REASON`, `formatFinalKlWarning`, `warnFinalKlOptIn`) |
| `zig/src/quantizer/fitq2_format.zig` | FITQ 2.0 codec/bitpacker, `StreamingWriter`, sharded safetensors & manifest writer (`#169`) |
| `zig/src/quantizer/fitq2_hessian.zig` | FITQ 2.0 Accelerate IEEE FP64 linear algebra + pure-Zig fallback |
| `zig/src/quantizer/fitq2_quantize.zig` | FITQ 2.0 CPU reference + Metal 4 Viterbi/FWHT/heal dispatch |
| `zig/src/quantizer/fitq2_hout.zig` | Streaming `.pt` ZIP and `H2HT` `.bin` Hessian reader |
| `zig/tools/quantizer/fitq2_convert.zig` | `fitq2-convert` CLI with layer-scoped `H_in` cache, `--hout`, `--budget-bpw`, dead-channel masking |
| `zig/kernels/metal/quant/fitq2_quantize.metal` | Metal 4 Viterbi (`fast_v4k8`), FWHT, pack, and `heal_srow` kernels |
| `zig/tools/quantizer/expert_plan.zig` | Per-expert width allocation (`expert-plan`) |
| `zig/src/loader/safetensors_shards.zig` | Multi-shard streaming (`model.safetensors*` and `consolidated.safetensors*`) |
| `zig/src/loader/tokenizer.zig` | HF BPE + Tekken v15 (`tekken.json`) tokenizer |
| `zig/tools/quantizer/kfd_backend.zig` / `kfd_encoder.zig` | Direct `/dev/kfd` AQL HAL (`gfx1030`-filtered multi-GPU worker pool via `--gpus`) |
| `zig/tools/quantizer/main.zig` | Unified `hi2-zig` CLI dispatcher |
| `tools/spotlight/*.py` | Spotlight adapter training, packaging, model-card, and evaluation toolkit (`#168`) |

## Boundaries

- **Legacy formats removed:** no HI2 v5, v6.0, v6.1, or v4 public path.
- **One codec per tensor (HI2 v6.2):** intra-tensor codec mixing is not
  decodable with the current codec-neutral `row_scale`.
- **Training is tool-only:** calibration, GPTQ, `--heal`, and QAD live inside
  `hi2`; target inference runtimes (`hix2`, `vllm-rdna`) contain no training
  logic.
- **Dense verification is not serving verification:** both are required.
