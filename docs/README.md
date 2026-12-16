# Documentation index

Start with three concepts:

1. **Inputs and quantization:** use eligible local model weights (`K % 128 == 0`)
   and calibration text to produce an HI2 checkpoint. **HI2 v6.1** (`hi2v6_*`,
   `--format-version 6.1`) is the default format, and **HI2 v5.0** (`hi2v5_*`,
   `--format-version 5.0`) is supported as the fast scalar-A8 track (legacy v4.x has been removed).
2. **Validation scope:** check structure, dense numerical quality and native
   runtime behavior separately. One does not establish the others.
3. **Execution and recovery:** choose devices, plan resources and keep the source,
   data and work paths needed to resume.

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

## Reference and research

| Document | Content |
| --- | --- |
| [architecture.md](architecture.md) | HI2 pipeline phases (v6.1 and v5.0), module map, and execution boundaries |
| [format-spec-v6.md](format-spec-v6.md) | **Default specification** (`--format-version 6.1`; read-compat `"6.0"`, native runtime `vllm-rdna` `#270`) for HI2 v6.1 (`hi2v6_*`) 16×16 `u24_trellis` 33-codec vector quantization, `blk_k=128` block scales, `plain6`/`plain7`/`plain8`, row tables, MoE protection, and QAD |
| [format-spec-v5.md](format-spec-v5.md) | **Supported fast scalar-A8 specification** (`--format-version 5.0`; native runtime in `vllm-rdna` `#265`/`#268`) for HI2 v5.0 (`hi2v5_*` integer-native `sdot4`/`v_dot2` + `plain8`, `int8row`/`packedrow`, wider `rot_in`/selective `rot_out`, closed-loop GPTQ/QAD & `--plant-fault` conformance) |
| [moe.md](moe.md) | Mixture-of-experts (MoE) eligibility, stacked storage, and routed-token weighting |
| [inkling-source.md](inkling-source.md) | Reader of stock NVFP4/MXFP8 checkpoints (`hi2/inkling_source.py`) used via `checkpoint.source_map` / `open_source` |
| [qad.md](qad.md) | Quantization-aware distillation (QAD), keep-best gating, and final logit-KL behavior |
| [dsv41-expert-distribution.md](dsv41-expert-distribution.md) | Routing/sensitivity-driven per-expert MoE widths, the default 2.0-5.0 ladder, and the 2.75 budget solver |
| [speed.md](speed.md) | Cache identities, GPU/CPU behavior, and encoding cost |
| [results.md](results.md) | Model/corpus-specific numerical, task and runtime results |
| [design-notes.md](design-notes.md) | Rotation and comparisons with GGUF/EXL3 |
| [inkling-task-eval.md](inkling-task-eval.md) | Paired task-level evaluation of served checkpoints: tool calls, executable code, multilingual, long context, math; determinism floor and minimum detectable difference |
| [research/v62-lowbit-2p35bpw-2026-12-13.md](research/v62-lowbit-2p35bpw-2026-12-13.md) | 2.35-2.5 bpw study: container overhead, real-weight SQNR, outlier tail, allocation, v6.2 standard; v7 evaluated and rejected |
| [research/hi4-w4a4-int4-2026-12-14.md](research/hi4-w4a4-int4-2026-12-14.md) | Hi4: W4A4 int4 design for gfx1030 `v_dot8`: NVFP4 scale hierarchy, option table, quality expectation, gates |
| [experiments/README.md](../experiments/README.md) | Scripts and provenance for reported numbers |

## Historical maintainer material

[Handover, 2026-10-29](handover.md) records the state of one session, including
then-current runtime blockers and superseded next steps. It is not current
installation, recovery or serving guidance; later results are linked from its header.
