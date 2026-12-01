# Documentation index

Start with three concepts:

1. **Inputs and quantization:** use eligible local model weights (`K % 128 == 0`
   for HI2 v4.1) and calibration text to produce a default-production HI2 v4.1
   (`hi2v4_*`) or legacy v3.2 (`rdna_hint_flex`) low-bit checkpoint.
2. **Validation scope:** check structure, dense numerical quality and native
   runtime behavior separately. One does not establish the others.
3. **Execution and recovery:** choose devices, plan resources and keep the source,
   data and work paths needed to resume.

## User journey

| Step | Read |
| --- | --- |
| Start | [Installation and platform boundaries](installation.md), [no-download CPU tutorial](getting-started.md#executed-no-download-cpu-smoke), then [first model and support matrix](getting-started.md) |
| Prepare data | [Separate calibration, training, tuning and final-test inputs](evaluation.md#prepare-independent-data) |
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
| [architecture.md](architecture.md) | Phases, module map, execution boundaries |
| [architecture-evaluation-roadmap.md](architecture-evaluation-roadmap.md) | Dated architecture assessment, proposed integrated evaluation workflow, ranked tickets and format research gates; not implemented-feature documentation |
| [overview.html](overview.html) | Interactive orientation, format anatomy and educational size estimate; not a quantization result |
| [format-spec-v4.md](format-spec-v4.md) | **Default production** HI2 v4.0/v4.1 (`hi2v4_*`, `quant_method: "hi2"`) normative specification: `1D FWHT-128`, `gauss_lm`, `2+1` INT3, and RDNA2 execution contract |
| [format-spec-v5.md](format-spec-v5.md) | **Future specification** (not yet implemented; `HI2 v4.1` remains the default production format) for HI2 v5.0 (`hi2v5_*` integer-native `sdot4`/`v_dot2`, closed-loop GPTQ/QAD contract) and gated `v5.1` research ([`#121`](https://github.com/BlivionIaG/hi2/issues/121)) |
| [format-spec.md](format-spec.md) | Legacy v3.2 (`rdna_hint_flex`) serialization reference: section 2 is normative for the v3.2 tensor representation; experimental/runtime discussion is separately scoped |
| [moe.md](moe.md) | Mixture-of-experts (MoE) eligibility, current stacked layout, dated OLMoE measurements |
| [inkling-source.md](inkling-source.md) | Optional reader of the stock Inkling-2-Mini NVFP4/MXFP8 checkpoint: layout, dequantization, exactness, a half-precision teacher, weight-only allocation, device decode cost, the decoded source view `hi2 quantize` reads, and what blocks a quantization run |
| [qad.md](qad.md) | Quantization-aware distillation (QAD), exceptions, dated quality and runtime studies |
| [speed.md](speed.md) | Cache identities, fused encoder and measured speed |
| [results.md](results.md) | Model/corpus-specific numerical, task and runtime results |
| [surfaces.md](surfaces.md) | 27B decision guide and completed 2026-10-29/31 measurements |
| [lowbit.md](lowbit.md) | 8-bit integer (INT8) quantization and limited-parameter final-KL studies |
| [design-notes.md](design-notes.md) | Rotation and comparisons with GGUF/EXL3 |
| [experiments/README.md](../experiments/README.md) | Scripts and provenance for reported numbers |

## Historical maintainer material

[Handover, 2026-10-29](handover.md) records the state of one session, including
then-current runtime blockers and superseded next steps. It is not current
installation, recovery or serving guidance; later results are linked from its header.
