# hi2: HI2 v6.2 + Hi4 quantizer

`hi2` converts a local Hugging Face model into an **HI2 v6.2** checkpoint for
AMD RDNA2 (`gfx1030`) and RDNA3 (`gfx1100`). **HI2 v6.2 is the only supported
HI2 format in this repository; Hi4 is the companion W4A4 format kept next to
it.** There is no v5/v6.0/v6.1/v4 public format.

| Item | Value |
| --- | --- |
| Format | **HI2 v6.2** (`hi2v6_*`, `format_version: "6.2"`) |
| Quantizer | `hi2 quantize SRC DST` and `hi2-zig` |
| Production codec set | `rdna2` ([spec](docs/rdna2-v62-production.md)) |
| Runtime | [`vllm-rdna`](https://github.com/opengfx1030/vllm-rdna) `hi2v6` |
| bpw grid | exact anchors, 0.25 steps from 2.00 to 6.00; `plain8` at 8.00 |
| Companion | **Hi4** W4A4 int4 `v_dot8` format ([spec](docs/specs/hi4-v0.md)) |
| QAD | mandatory for production |

- **HI2 v6.2:** 16×16 tiles with `u24_trellis` vector quantization,
  `plain6`/`plain7`/`plain8`, per-row `row_scale`, `blk_k=128` block scales,
  `outer_svh`, FWHT-{128,256,512}, A8 per-token activations, MoE sensitivity
  controls, and lazy HF shard streaming.
- **Production QAD** is the layer-wise `hi2-zig qad-dsv41` pass. The
  `quantize-model --qad 1` row-scale polish is a PTQ finalizer, not production
  QAD.

Measurements and specs describe specific models and runtime configurations,
not every backend. An allocation target is not a model-quality guarantee.

```mermaid
flowchart LR
    A["Local model + calibration text"] --> B["Transform & collect<br/>FWHT + Hessian"]
    B --> C["Allocate<br/>exact 0.25 widths under --target-bpw"]
    C --> D["Encode<br/>u24 trellis + GPTQ + refine"]
    D --> E["Distill<br/>layer-wise qad-dsv41"]
    E --> F["HI2 v6.2 checkpoint<br/>(quant_method: hi2)"]
    F --> G["vllm-rdna<br/>u24_trellis"]
```

## Quick start

```bash
git clone https://github.com/BlivionIaG/hi2.git
cd hi2
make zig
export PATH="$PWD/bin:$PATH"

hi2 --help
hi2 quantize-model --help
hi2 expert-plan --help
hi2 qad-dsv41 --help
```

- `bin/hi2` is a wrapper for `zig/tools/quantizer/zig-out/bin/hi2-zig`.
- `MODEL` is a local Hugging Face safetensors directory, not a remote model ID.
  Every quantized linear needs `K % rot_in == 0` (128 by default).
- Use mixed-domain calibration and QAD. Calibrated runs refuse `<= 32k`
  tokens; floors are `65,536` dense / `131,072` MoE. `--no-qad`,
  `--allow-short-calib` and data-free rounding are smoke-test modes, not
  production quality.
- Keep `OUT`, `OUT.work` and the cache directory to resume or invalidate runs.
- Production order: PTQ (`--qad 0 --allow-nonproduction`), then
  `hi2 qad-dsv41`.
- Structural validation and dense evaluation do not qualify a native runtime.
  Qualify the served checkpoint separately.

`hi2 --help` and `hi2 COMMAND --help` are the canonical CLI reference.
`bin/hi2` and `bin/hi2-mcp` are the only entry points.

## Documentation

| You want to | Read |
| --- | --- |
| Install and run a first model | [installation.md](docs/installation.md), [getting-started.md](docs/getting-started.md) |
| Prepare data and interpret checks | [evaluation.md](docs/evaluation.md) |
| Run the tool, pick flags | [usage.md](docs/usage.md), `hi2 quantize --help` |
| Plan resources, resume, distribute | [operations.md](docs/operations.md) |
| Automate with recipes, jobs or MCP | [usage.md](docs/usage.md#automation-errors-and-recovery), [mcp.md](docs/mcp.md) |
| Run task benchmarks against a server | [bench/README.md](bench/README.md) |
| Read the HI2 v6.2 spec | [format-spec-v6.md](docs/format-spec-v6.md) |
| Read the production codec set | [rdna2-v62-production.md](docs/rdna2-v62-production.md) |
| Read the Hi4 spec | [hi4-v0.md](docs/specs/hi4-v0.md) |
| Compare v6.2 and Hi4 | [v62-vs-hi4.md](docs/specs/v62-vs-hi4.md) |
| Understand the pipeline | [architecture.md](docs/architecture.md) |
| See measured quality and speed | [results.md](docs/results.md) |
| Quantize a mixture-of-experts model | [moe.md](docs/moe.md) |
| Learn about QAD | [qad.md](docs/qad.md) |
| Learn about the cache and speed | [speed.md](docs/speed.md) |

The full document index is [docs/README.md](docs/README.md).

## Status

- **HI2 v6.2:** `hi2-zig` PTQ (`--format v6.2`) plus the exact layer-wise
  `qad-dsv41` port.
- **HI2 v6.2 Python reference:** `hi2 quantize` and `hi2 verify-spec`.
- **Production:** PTQ followed by `qad-dsv41`, with file-level 2.80 bpw and
  routed-expert 2.737 bpw as the 2.8 target.
- **Hi4:** W4A4 int4 `v_dot8` companion format; independent of HI2 v6.2.
- Legacy v5, v6.0, v6.1 and v4 formats are removed from this repository.

## Development tests

```bash
make test
```

The repository is Zig-only; there is no Python package or Python test suite.
