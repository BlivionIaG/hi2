# Python → Zig feature parity

This file is the audit for the Zig-only quantizer. A feature is only "ported"
when the Zig path and its tests exist without a Python process.

## Native core (no Python)

| Python module / feature | Zig implementation |
|---|---|
| `format_v5`, `format_v6`, `encode_v5`, `encode_v6` | `src/quantizer/hi2_v62.zig`, `src/quantizer/port/v5.zig`, `codecs_extra.zig` |
| `hessian`, `calib`, `sensitivity`, `datafree`, `qad*` | `src/quantizer/port/calib.zig`, `qad_v6.zig`, `qad_layerwise.zig`, `pipeline.zig` |
| `layerwise`, `streaming_v5/v6`, `executor`, `pipeline` | `src/quantizer/port/pipeline.zig`, `qad_*.zig` |
| `checkpoint`, `export_v5/v6`, `size`, `cache` | `src/quantizer/port/pipeline.zig`, `src/loader/safetensors_shards.zig`, `safetensors_write.zig` |
| `moe`, `model_loader`, `transform` | `src/quantizer/port/moe_transform.zig`, `pipeline.zig` |
| `hi4` / TCQ / A8 escapes | `src/quantizer/port/hi4*.zig` |
| `inkling_source`, DSV/MX source decode | `src/quantizer/port/dsv_source.zig`, `mx_source_decode.zig` |
| `mcp_server`, `mcp_tasks`, `service`, `workspace`, `jobs` | `src/quantizer/port/service.zig`, `hi2-zig mcp` |
| `qad_v6` / DeepSeek layer runner | `src/quantizer/port/qad_*.zig` |
| Metal/NAX preprocessing | `kernels/metal/quant/*.metal`, `tools/kir-metal/metal_batch.m` |
| HIP/KFD encoder | `kernels/hip/quant/*.hip`, `tools/quantizer/kfd_*.zig` |

## Python CLI workflows and Zig surface

| `hi2` command | Zig route | Status |
|---|---|---|
| `quantize` | `hi2-zig quantize-model` / `qad-model` | native |
| `verify` | `hi2-zig verify-model` | native |
| `export-dense` | `hi2-zig dequant-model` | native |
| `inspect` | `hi2-zig inspect` | native |
| `validate` | `hi2-zig verify-model` (full tensor scan) | native |
| `verify-spec` | `zig build test` conformance tests | test-time |
| `eval` / `quality` | `hix2 quality` (runtime PPL/KL gate) | separate native binary |
| `size` | `hi2-zig inspect` headers | header-only |
| `doctor` | `hi2-zig selftest` | native |
| `calib` | calibration corpus builder is not a standalone CLI; `quantize-model --calib` / QAD corpus path | **CLI gap** |
| `cache` | no standalone cache command | **CLI gap** |
| `status`, `jobs`, `recipe` | MCP job store/service has state; no matching subcommands | **CLI gap** |
| `export-portable` | `hi2pack`/pack path exists; no named CLI | **CLI gap** |
| `quantize-engram` | DSV/Engram source classifier exists; no standalone quantization command | **CLI gap** |

Core quantization, QAD, HI4, checkpoint export, calibration, MCP service and
evaluation are native Zig. The remaining gaps are Python CLI conveniences, not
encoder/format paths. They are listed here so they are not silently lost.
