# Documentation index

Start with three concepts:

1. **Inputs and quantization:** use eligible local model weights (`K % 128 == 0`)
   and calibration text to produce a default-production HI2 v4.1 (`hi2v4_*`)
   checkpoint.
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
| [architecture.md](architecture.md) | HI2 v4.1 phases, module map, and execution boundaries |
| [format-spec-v4.md](format-spec-v4.md) | **Default production** HI2 v4.1 (`hi2v4_*`, `quant_method: "hi2"`) normative specification, architecture/wire diagrams, and RDNA2 `sdot4`/`v_dot2` execution contract |
| [format-spec-v5.md](format-spec-v5.md) | **Future specification** (not yet implemented; `HI2 v4.1` remains the default production format) for HI2 v5.0 (`hi2v5_*` integer-native `sdot4`/`v_dot2` + `plain8`, `int8row`/`packedrow`, wider `rot_in`/selective `rot_out`, closed-loop GPTQ/QAD & `--plant-fault` conformance) and gated `v5.1`/`v5.2` research ([`#121`](https://github.com/BlivionIaG/hi2/issues/121)) |
| [moe.md](moe.md) | Mixture-of-experts (MoE) eligibility, stacked storage, and routed-token weighting |
| [inkling-source.md](inkling-source.md) | Reader of stock NVFP4/MXFP8 checkpoints (`hi2/inkling_source.py`) used via `checkpoint.source_map` / `open_source` |
| [qad.md](qad.md) | Quantization-aware distillation (QAD), keep-best gating, and final logit-KL behavior |
| [speed.md](speed.md) | Cache identities, GPU/CPU behavior, and encoding cost |
| [results.md](results.md) | Model/corpus-specific numerical, task and runtime results |
| [design-notes.md](design-notes.md) | Rotation and comparisons with GGUF/EXL3 |
| [experiments/README.md](../experiments/README.md) | Scripts and provenance for HI2 v4.1 ablations and studies |
