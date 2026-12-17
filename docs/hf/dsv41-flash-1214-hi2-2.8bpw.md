---
library_name: hix2
license: mit
pipeline_tag: image-text-to-text
base_model: deepseek-ai/DeepSeek-V4.1-Flash-1214
tags:
  - safetensors
  - deepseek_v41
  - moe
  - multimodal
  - image-text-to-text
  - text-generation
  - conversational
  - base_model:deepseek-ai/DeepSeek-V4.1-Flash-1214
  - base_model:quantized:deepseek-ai/DeepSeek-V4.1-Flash-1214
  - license:mit
  - hi2
  - hi2-v6
  - hi2-v6.2
  - 2.8-bit
  - amd
---

# DeepSeek-V4.1-Flash-1214-HI2-2.8bpw

A body-only **HI2 v6.2** variable per-expert exact-width checkpoint of
[deepseek-ai/DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214),
produced by [BlivionIaG/hi2](https://github.com/BlivionIaG/hi2) with attention/shared
projections at `plain8`, BF16 embeddings/head/vision/static tensors, and full layer-wise
QAD for AMD RDNA2 (`gfx1030`) serving via
[BlivionIaG/hix2](https://github.com/BlivionIaG/hix2) with hix2-kir.

**Intended repository id:** `BlivionIaG/DeepSeek-V4.1-Flash-1214-HI2-2.8bpw`
(draft only; no repository has been created or uploaded).

**Draft status:** this card is a draft. No production PTQ/QAD checkpoint has been
published yet. Every measured value below is marked `Pending final receipt` and MUST be
filled from the final QAD/verification receipt before publishing. Do not treat any
`pending` cell as a measurement.

## Model

| | |
| --- | --- |
| Source | `deepseek-ai/DeepSeek-V4.1-Flash-1214` (`MIT` license); body-only source view excludes Engram and MTP |
| Base model | `deepseek-ai/DeepSeek-V4.1-Flash-1214` (`model_type: deepseek_v41`, `DeepseekV41ForCausalLM`) |
| Format | HI2 **v6.2** (`quant_method: "hi2"`, `format_version: "6.2"`, slim container, no `blk_scale`) |
| File rate target | **`2.80` bpw ± `0.005`** across the body checkpoint |
| Routed-expert mean | **`2.737` bpw** (unweighted mean over all routed experts) |
| Routing-weighted expert width | **`≤ 2.89` bpw** |
| Expert allocation | Variable per-expert **exact widths**, one codec id per tensor, no fractional widths, no intra-tensor codec mixing. Edge layers `0–1` and `38–39` use `3.50` bpw; middle layers `2–37` are allocated by measured routing mass and sensitivity (`routing * sensitivity` score) |
| Exact codecs in scope | `2.75` = `u24_tri_f1_k2p75_d4` (codec id `5`, `10` VALU/4w); `3.00` = `u24_tri_f1_k3_d3` (`10` VALU/4w); `3.50` = `u24_p3sum_k3p5` (`10` VALU/4w). Every selected codec is `≤ 12` VALU/4w; no 17-VALU codec is used |
| Non-expert lanes | Attention / MLA / indexer / compressor and shared expert: `plain8` (`8.0` bpw). Embeddings / LM head, norms, routers/gates, mHC/static tensors, vision/aligner: **BF16** (source dtype, unchanged) |
| Body-only scope | **No Engram and no MTP tensors** in the body checkpoint. Engram is deferred to a separate `plain8` add-on (see [Engram](#engram)); MTP is excluded from this run |
| Decode cost | Maximum selected codec is `≤ 12` VALU/4w; one codec lookup per 4-weight group |
| Checkpoint size | `Pending final receipt` (fill directory bytes, safetensors shard count, and per-lane payload from the final verification manifest) |
| Tensor counts | `Pending final receipt` (fill quantized tensor count, raw BF16 tensor count, shard count, and SHA-256 manifest count) |
| Quantizer commit | `Pending final receipt` (fill `hi2` commit SHA used for the PTQ and QAD stages) |

Production acceptance invariants (from `docs/rdna2-v62-production.md`):

- `format_version: "6.2"`;
- every quantized tensor uses exactly one codec id from the v6.2 table and has no
  intra-tensor mix;
- maximum decode cost is `≤ 12` VALU/4w and no selected codec is 17 VALU;
- file bpw is `2.80 ± 0.005`;
- routed-expert mean is `2.737` and routing-weighted width is `≤ 2.89`;
- every quantized tensor has a QAD report;
- Engram and MTP tensors are absent from the body checkpoint;
- attention/shared use `plain8`, embeddings/head/vision/static use BF16;
- no source-body weights are required to load or run QAD;
- no `fast`/`quality` profile field is emitted or consumed.

### Quantization and QAD policy

- **PTQ then QAD:** the body is encoded with the frozen v6.2 codec table and the
  per-expert exact-width plan (`--qad 0` PTQ stage), then layer-wise `qad-dsv41` runs on
  the PTQ checkpoint. `quantize-model --qad 1` (row-scale polish) is not accepted.
- **Full QAD is mandatory:** `qad-dsv41` MUST cover every quantized tensor over the full
  curated real calibration corpus `~/models/dsv41-calib/corpus-curated-real.txt`
  (**`67,171,655` bytes**, `1,780,704` lines) with **every training window covered** —
  not a short subset or a 200-step subset. No `--no-qad`, no fast QAD preset, no
  synthetic activations.
- **Post-QAD values:** published `row_scale`, LUTs and `scale_mult` are the post-QAD
  values; every trellis code word remains byte-identical to the PTQ encoding.
- **QAD calibration hash:** `Pending final receipt` (fill SHA-256 of the calibration
  corpus, window count, and token coverage from the QAD report).

## Evaluation

> **Pending final receipt.** No measured KLD, PPL, Top-1, Top-5, acceptance, JSD, or
> throughput values are claimed in this draft. Fill every cell from the final post-QAD
> `qad-dsv41` report and serving receipts before publishing. Keep PTQ, QAD, and A16
> stages labeled separately; never compare stages as if they were the same measurement.

### Pending final receipt — held-out quality vs BF16

Evaluated end-to-end against the original BF16 `deepseek-ai/DeepSeek-V4.1-Flash-1214`
teacher logits on held-out `2048`-token windows disjoint from the QAD calibration corpus.
Required fields per split and pooled:

| Split | Windows | Tokens | KLD vs BF16 (nats/tok) | JSD (nats/tok) | Top-1 Disagreement | Top-5 Agreement | Expected Acceptance | ΔNLL | PPL (BF16 → HI2) | PPL Ratio | Stage |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `wikitext2` | `Pending final receipt` | `Pending final receipt` | `Pending final receipt` | `Pending final receipt` | `Pending final receipt` | `Pending final receipt` | `Pending final receipt` | `Pending final receipt` | `Pending final receipt` | `Pending final receipt` | `QAD` |
| `chat_reasoning` | `Pending final receipt` | `Pending final receipt` | `Pending final receipt` | `Pending final receipt` | `Pending final receipt` | `Pending final receipt` | `Pending final receipt` | `Pending final receipt` | `Pending final receipt` | `Pending final receipt` | `QAD` |
| `agentic_coding` | `Pending final receipt` | `Pending final receipt` | `Pending final receipt` | `Pending final receipt` | `Pending final receipt` | `Pending final receipt` | `Pending final receipt` | `Pending final receipt` | `Pending final receipt` | `Pending final receipt` | `QAD` |
| `tool_use` | `Pending final receipt` | `Pending final receipt` | `Pending final receipt` | `Pending final receipt` | `Pending final receipt` | `Pending final receipt` | `Pending final receipt` | `Pending final receipt` | `Pending final receipt` | `Pending final receipt` | `QAD` |
| `deep_research` | `Pending final receipt` | `Pending final receipt` | `Pending final receipt` | `Pending final receipt` | `Pending final receipt` | `Pending final receipt` | `Pending final receipt` | `Pending final receipt` | `Pending final receipt` | `Pending final receipt` | `QAD` |
| `long_tail` | `Pending final receipt` | `Pending final receipt` | `Pending final receipt` | `Pending final receipt` | `Pending final receipt` | `Pending final receipt` | `Pending final receipt` | `Pending final receipt` | `Pending final receipt` | `Pending final receipt` | `QAD` |
| **Pooled** | `Pending final receipt` | `Pending final receipt` | `Pending final receipt` | `Pending final receipt` | `Pending final receipt` | `Pending final receipt` | `Pending final receipt` | `Pending final receipt` | `Pending final receipt` | `Pending final receipt` | `QAD` |

Required pooled summary fields (fill in prose from the final receipt):

- `KLD = Pending final receipt` nats/tok (`±` standard error `Pending final receipt`);
- `JSD = Pending final receipt` nats/tok;
- Top-1 agreement `Pending final receipt` (`Pending final receipt %` disagreement);
- Top-5 agreement `Pending final receipt`;
- expected token acceptance `Pending final receipt`;
- `ΔNLL = Pending final receipt` (`PPL ratio = Pending final receipt`);
- evaluation logits/activations mode and harness commit `Pending final receipt`.

### Pending final receipt — stage comparison

Label stage explicitly (`PTQ/A8`, `QAD/A8`, or `A16`); do not mix. Rows:

| Checkpoint | Stage / Format & Footprint | KLD vs BF16 | JSD | Top-1 Disagreement | Top-5 Agreement | Expected Acceptance | PPL (Ratio) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `deepseek-ai/DeepSeek-V4.1-Flash-1214` | BF16 teacher | identity (`0`) | identity (`0`) | identity (`0 %`) | identity (`100 %`) | identity (`100 %`) | `Pending final receipt` (ratio `1.0000`) |
| `BlivionIaG/DeepSeek-V4.1-Flash-1214-HI2-2.8bpw` (final QAD) | HI2 v6.2 variable exact-width, body-only | `Pending final receipt` | `Pending final receipt` | `Pending final receipt` | `Pending final receipt` | `Pending final receipt` | `Pending final receipt` |
| HI2 v6.2 PTQ-only (`--qad 0`, before `qad-dsv41`) | HI2 v6.2 variable exact-width, body-only | `Pending final receipt` | `Pending final receipt` | `Pending final receipt` | `Pending final receipt` | `Pending final receipt` | `Pending final receipt` |

## Engram

Engram is **not** part of this body checkpoint. The body source view excludes all Engram
tensors (`model-00047-of-00048.safetensors` and `model-00048-of-00048.safetensors` in the
upstream index), and no Engram tensor is counted in the `2.80` body bpw or in the
`2.737` routed-expert mean.

- **Separate table set:** Engram is published as a separate `plain8` checkpoint table set
  (same HF model repo, separate files under a distinct Engram path/prefix), added to
  `BlivionIaG/DeepSeek-V4.1-Flash-1214-HI2-2.8bpw` **after** the body checkpoint is
  published and verified.
- **Not counted in 2.8 body bpw:** the Engram tables are excluded from the `2.80 ± 0.005`
  body rate and from the routed-expert mean.
- **Engram add-on status:** `Pending final receipt` (fill Engram `plain8` table count,
  byte size, SHA-256 manifest, and add-on publish verification).
- The body checkpoint remains loadable and servable with Engram deferred/disabled; the
  runtime MUST NOT require Engram tables to load the body.

## Verification

> **Pending final receipt.** This section lists the exact verification gates and fields
> the final report must fill. No production checkpoint has been verified yet.

### Pending final receipt — structural and format gates

| Gate | Required result | Observed |
| --- | --- | --- |
| `format_version` | `"6.2"` | `Pending final receipt` |
| Quantized tensor coverage | lhs/tuple coverage matches body view; all quantized tensors have codes, tile ids, and row scale | `Pending final receipt` |
| One codec per tensor | every quantized tensor has one codec id; no intra-tensor mixing | `Pending final receipt` |
| Codec ids / exact widths | only exact anchors from the v6.2 table; selected widths match the allocator plan | `Pending final receipt` |
| Max decode cost | `≤ 12` VALU/4w; no 17-VALU codec | `Pending final receipt` |
| File bpw | `2.80 ± 0.005` | `Pending final receipt` |
| Routed-expert mean | `2.737` | `Pending final receipt` |
| Routing-weighted expert width | `≤ 2.89` | `Pending final receipt` |
| Non-expert lanes | attention/shared = `plain8`; embeddings/head/vision/static = BF16 | `Pending final receipt` |
| Body scope | zero Engram tensors, zero MTP tensors | `Pending final receipt` |
| `blk_scale` | absent (writers must not emit it) | `Pending final receipt` |
| Profiles | no `fast`/`quality`/`v6_profile` field | `Pending final receipt` |
| QAD coverage | every quantized tensor has a QAD report entry; no skipped tensor | `Pending final receipt` |
| QAD calibration | full `corpus-curated-real.txt` (`67,171,655` bytes, `1,780,704` lines), every training window covered, corpus SHA-256 recorded | `Pending final receipt` |
| QAD code invariance | trellis code words byte-identical to PTQ; `row_scale`, LUTs, `scale_mult` post-QAD | `Pending final receipt` |
| Source deletion | source-body weights deleted before QAD; QAD runs with no original body weights present | `Pending final receipt` |
| Tensor digests | tensor SHA-256 manifest matches published shards | `Pending final receipt` |
| Smoke logits | loads on target runtime and produces finite logits for a smoke prompt | `Pending final receipt` |

### Pending final receipt — serving check

Fill from the `hix2` serving receipt (AMD RDNA2 `gfx1030`, hix2-kir v6.2 loader):

| Probe | Required field | Observed |
| --- | --- | --- |
| Weight footprint / GPU | bytes or GiB per GPU, visible device count | `Pending final receipt` |
| KV cache | GiB and token capacity | `Pending final receipt` |
| GPU faults / evictions | fault count, `evicted_ms` | `Pending final receipt` |
| Greedy smoke | prompt, token count, coherence result, `tok/s` | `Pending final receipt` |
| Served PPL parity | served PPL, offline PPL, parity diff | `Pending final receipt` |
| Prefix caching | TTFT cold/warm, hit rate | `Pending final receipt` |
| Concurrency / ITL | `c=1/4/8` decode `tok/s`, aggregate `tok/s`, ITL median | `Pending final receipt` |
| Prefill / TTFT | `1024x512` and `16384x1024` prefill `tok/s`, TTFT | `Pending final receipt` |
| MTP-off serving | MTP disabled / absent confirmed | `Pending final receipt` |
| Engram-off body serving | body loads and runs without Engram tables | `Pending final receipt` |

## Serving

Target runtime: [BlivionIaG/hix2](https://github.com/BlivionIaG/hix2) on AMD
RDNA2 (`gfx1030`) using hix2-kir. The engine's v6.2/DeepSeek-V4.1 loader is
required before this checkpoint can run; the exact `hix2` command line is
therefore `Pending final receipt`.

- Serve the body checkpoint without Engram tables; Engram, when later added as plain8
  tables in the same repo, is an explicit add-on lane.
- MTP is excluded from this checkpoint; do not enable MTP flags.
- Exact tested hix2 commit, TP/EP configuration, GPU model/count, and serving command
  line: `Pending final receipt`.

## References

- Source model: [deepseek-ai/DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) (MIT license, see `LICENSE`).
- Quantizer: [BlivionIaG/hi2](https://github.com/BlivionIaG/hi2).
- Serving engine: [BlivionIaG/hix2](https://github.com/BlivionIaG/hix2) (hix2-kir).
- Production spec: `docs/rdna2-v62-production.md`; execution plan:
  `docs/specs/dsv41-2p8-execution-plan.md`.
