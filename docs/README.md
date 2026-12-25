# Documentation index

This repository documents exactly two formats:

- **HI2 v6.2** (`hi2v6_*`, `format_version: "6.2"`) - the only supported HI2
  format and the production quantizer.
- **Hi4** - the companion W4A4 int4 `v_dot8` format kept next to HI2 v6.2.

There is no v5/v6.0/v6.1/v4 public format and no separate v6.3 format.

Start with three concepts:

1. **Inputs and quantization:** use eligible local model weights
   (`K % 128 == 0`) and calibration text to produce an HI2 v6.2 checkpoint.
2. **Validation scope:** check structure, dense numerical quality and native
   runtime behavior separately. One does not establish the others.
3. **Execution and recovery:** choose devices, plan resources and keep the
   source, data and work paths needed to resume.

## User journey

| Step | Read |
| --- | --- |
| Start | [Installation and platform boundaries](installation.md), [no-download CPU tutorial](getting-started.md#executed-no-download-cpu-smoke), then [first model and support matrix](getting-started.md) |
| Prepare data | [Separate calibration, training and final-test inputs](evaluation.md#prepare-independent-data) |
| Quantize | [First-model walkthrough](getting-started.md#first-model-walkthrough), [canonical commands and defaults](usage.md) |
| Validate | [Coverage, size and metric interpretation](evaluation.md#read-the-results), [task benchmark setup and safety](../bench/README.md) |
| Recover | [Phase resources, artifacts and troubleshooting](operations.md) |
| Serve or distribute | [Dense export versus native serving](getting-started.md#export-and-native-serving), [portability](operations.md#distribute-a-checkpoint) |
| Automate locally | [Model Context Protocol (MCP) setup, workspace access and durable jobs](mcp.md) |
| Contribute | [Dependency extras, unit/integration tests and full checks](installation.md#contributor-tests-and-checks) |

Use the walkthrough for explicit recipe settings. Use [usage.md](usage.md) for
command-line options and defaults. Research tables describe the stated runs;
they do not replace current help or guarantee installation compatibility.

## Reference

| Document | Content |
| --- | --- |
| [architecture.md](architecture.md) | HI2 v6.2 and Hi4 pipeline, module map, and execution boundaries |
| [format-spec-v6.md](format-spec-v6.md) | Normative HI2 v6.2 (`hi2v6_*`) specification: 16×16 `u24_trellis`, `plain6`/`plain7`/`plain8`, row tables, MoE protection, and QAD |
| [rdna2-v62-production.md](rdna2-v62-production.md) | Normative RDNA2 production policy: exact 0.25 codec grid, per-expert allocation, mandatory QAD |
| [specs/hi2-v7.md](specs/hi2-v7.md) | Normative HI2 v7.0 (`HI2BLOB7`) draft: `input_major` tiling, 3-tier outlier defense, `v7_w4nl_perm`, `v7_mxfp_e2m1`, `v7_draft_u2`, drops `plain5/6/7`, QAD delta overlay |
| [specs/hi4-v0.md](specs/hi4-v0.md) | Hi4 W4A4 int4/sdot8 companion format |
| [specs/v62-vs-hi4.md](specs/v62-vs-hi4.md) | HI2 v6.2 versus Hi4 measurement and trade-offs |
| [moe.md](moe.md) | Mixture-of-experts (MoE) eligibility, stacked storage, and routed-token weighting |
| [inkling-source.md](inkling-source.md) | Reader of stock NVFP4/MXFP8 checkpoints (`hi2/inkling_source.py`) |
| [qad.md](qad.md) | Quantization-aware distillation (QAD), keep-best gating, and final logit-KL behavior |
| [dsv41-expert-distribution.md](dsv41-expert-distribution.md) | Routing/sensitivity-driven per-expert MoE widths and the 2.8 budget solver |
| [speed.md](speed.md) | Cache identities, GPU/CPU behavior, and encoding cost |
| [results.md](results.md) | Model/corpus-specific numerical, task and runtime results |
| [design-notes.md](design-notes.md) | Rotation and comparisons with GGUF/EXL3 |
| [inkling-task-eval.md](inkling-task-eval.md) | Paired task-level evaluation of served checkpoints |
| [research/v62-lowbit-2p35bpw-2026-12-13.md](research/v62-lowbit-2p35bpw-2026-12-13.md) | Historical 2.35-2.5 bpw study, not normative |
| [research/hi4-w4a4-int4-2026-12-14.md](research/hi4-w4a4-int4-2026-12-14.md) | Hi4 W4A4 design study for gfx1030 `v_dot8` |

## Historical maintainer material

[Handover, 2026-10-29](handover.md) records the state of one session, including
then-current runtime blockers and superseded next steps. It is not current
installation, recovery or serving guidance.
