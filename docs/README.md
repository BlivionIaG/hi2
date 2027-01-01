# Documentation index

This repository documents the active quantization formats, target runtimes,
and companion toolkits built on the Zig `0.17.1` `hi2-zig` toolchain:

- **HI2 v6.2** (`hi2v6_*`, `format_version: "6.2"`) — production format and
  quantizer (with `qad-dsv41` and `qad-mistral5`).
- **HI2 v7.0** (`HI2BLOB7`) — normative spec, loader, and TrellisMX Mk2 / QTIP
  quantizer (`#166`; Full KFC QAD tracked in active Draft PR `#167`).
- **FITQ 2.0** — native Zig + Metal 4 + Accelerate FP64 `fitq2-convert` CLI
  with `--heal`, `--hin`/`--hout`, `--budget-bpw`, and streaming sharded output
  (`#169`).
- **Hi4** — companion W4A4 int4 `v_dot8` format kept alongside HI2 v6.2.
- **Spotlight** — sidecar adapter training, packaging, model-card, and
  evaluation toolkit under [`tools/spotlight/`](../tools/spotlight/README.md)
  (`#168`).

Target runtimes are [`BlivionIaG/hix2`](https://github.com/BlivionIaG/hix2)
(RDNA1/2/3 + Apple Metal 4) and
[`vllm-rdna`](https://github.com/opengfx1030/vllm-rdna) (RDNA2/3). Legacy v5,
v6.0, v6.1, and v4 public formats have been removed.

## User journey

| Step | Read |
| --- | --- |
| Start | [Installation and platform boundaries](installation.md), [getting started](getting-started.md) |
| Prepare data | [Separate calibration, training and final-test inputs](evaluation.md#prepare-independent-data) |
| Quantize | [Canonical `hi2-zig` commands and flags](usage.md) |
| Validate | [Coverage, size and metric interpretation](evaluation.md#read-the-results) |
| Recover | [Phase resources, artifacts and troubleshooting](operations.md) |
| Spotlight adapters | [Spotlight adapter toolkit](../tools/spotlight/README.md) |
| Automate locally | [Model Context Protocol (MCP) setup, workspace access and durable jobs](mcp.md) |

Use [usage.md](usage.md) for verified CLI subcommands and defaults. Research
tables and model-specific runbooks record stated runs; they do not replace
`hi2 <command> --help` or guarantee compatibility with every backend.

## Reference

| Document | Content |
| --- | --- |
| [../EVALUATION.md](../EVALUATION.md) | End-to-end quant qualification, model-card checklist, and OpenEvals Index v0.3 reproduction |
| [architecture.md](architecture.md) | Pipeline, module map, and format/runtime boundaries |
| [usage.md](usage.md) | `hi2` / `hi2-zig` CLI commands, flags, calibration, and workflows |
| [format-spec-v6.md](format-spec-v6.md) | Normative HI2 v6.2 (`hi2v6_*`) specification: 16×16 `u24_trellis`, `plain6`/`plain7`/`plain8`, row tables, MoE protection, and QAD |
| [rdna2-v62-production.md](rdna2-v62-production.md) | Normative RDNA2 production policy: exact 0.25 codec grid, per-expert allocation, mandatory QAD |
| [specs/hi2-v7.md](specs/hi2-v7.md) | Normative HI2 v7.0 (`HI2BLOB7`) specification: `input_major` tiling, 3-tier outlier defense, `v7_w4nl_perm`, `v7_mxfp_e2m1`, `v7_draft_u2`, KFC curvature, and 6-pillar eval |
| [specs/hi4.md](specs/hi4.md) | Hi4 W4A4 int4/sdot8/WMMA companion format |
| [specs/v62-vs-hi4.md](specs/v62-vs-hi4.md) | HI2 v6.2 versus Hi4 measurement and trade-offs |
| [moe.md](moe.md) | Mixture-of-experts (MoE) eligibility, stacked storage, and routed-token weighting |
| [inkling-source.md](inkling-source.md) | Reader of stock NVFP4/MXFP8 checkpoints |
| [qad.md](qad.md) | Quantization-aware distillation (QAD), keep-best gating, and final logit-KL behavior |
| [dsv41-expert-distribution.md](dsv41-expert-distribution.md) | Routing/sensitivity-driven per-expert MoE widths and the 2.8 budget solver |
| [dsv41-2p75-production.md](dsv41-2p75-production.md) | Single-process DeepSeek-V4.1-Flash-1214 2.75 bpw HI2 v6.2 recipe |
| [dsv41-2p75-parallel.md](dsv41-2p75-parallel.md) | Parallel DeepSeek-V4.1-Flash-1214 2.75 bpw HI2 v6.2 recipe |
| [dsv41-calibration-corpus.md](dsv41-calibration-corpus.md) | Calibration corpus curation notes for DSV4.1 |
| [dsv41-calibration-research.md](dsv41-calibration-research.md) | DSV4.1 calibration research findings |
| [speed.md](speed.md) | Cache identities, GPU/CPU behavior, and encoding cost |
| [results.md](results.md) | Model/corpus-specific numerical, task and runtime results |
| [design-notes.md](design-notes.md) | Rotation and comparisons with GGUF/EXL3 |
| [inkling-task-eval.md](inkling-task-eval.md) | Paired task-level evaluation of served checkpoints |
| [research/v62-lowbit-2p35bpw-2026-12-13.md](research/v62-lowbit-2p35bpw-2026-12-13.md) | Historical 2.35–2.5 bpw study, not normative |
| [research/hi4-w4a4-int4-2026-12-14.md](research/hi4-w4a4-int4-2026-12-14.md) | Hi4 W4A4 design study for gfx1030 `v_dot8` |
| [../tools/spotlight/README.md](../tools/spotlight/README.md) | Spotlight sidecar adapter training, packaging, model-card, and eval toolkit |
