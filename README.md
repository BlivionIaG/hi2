# hi2: quantizer for HI2 v5.0 weights

`hi2` converts a local Hugging Face model into an HI2 checkpoint for AMD
RDNA2 (`gfx1030`) and RDNA3 (`gfx1100`). **HI2 v5.0 is the current spec**;
v4.1 is legacy; v6.0 is ready for the next checkpoint generation.

| Format | Status | Quantizer | Native runtime |
| --- | --- | --- | --- |
| **HI2 v5.0** (`hi2v5_*`) | current | `hi2 quantize SRC DST --format-version 5.0` | [`vllm-rdna`](https://github.com/opengfx1030/vllm-rdna) `--quantization hi2` (`#265`, `#268`) |
| HI2 v4.1 (`hi2v4_*`) | legacy | `hi2 quantize SRC DST` (default) or `--format-version 4.1` | `vllm-rdna` (`#240`, `#242`) |
| HI2 v6.0 (`hi2v6_*`) | ready | not yet in this release | `vllm-rdna` `format_version="6.0"` (`#270`) |

- **v5.0 (`v5-A8`):** symmetric per-token INT8 activations on `v_dot4c_i32_i8`
  (`sdot4`; RDNA3 `WMMA-INT8`), `v_dot2` A16 fallback, `R_GROUP = 64`
  block-row allocation at `{2,3,4,8}` bits, `gauss_lm_i8` codebooks,
  `plain8`, `int8row`/`packedrow`, `rot_in ∈ {128,256,512}`, optional
  `rot_out = 128`. Closed-loop GPTQ plus layer-wise/looped QAD.
- **v4.1 (legacy):** `1D FWHT-128`, single `fp16` `row_scale`, `gauss_lm`
  codebooks (`cb2`/`cb3`/`cb4`), `2+1` INT3 and mixed `2/3/4`-bit allocation.
- **v6.0 (ready):** 16×16 tiles with `u24_trellis` 33-codec vector
  quantization (1.5–7.0 bpw), `plain6`/`plain7`/`plain8`, per-row `row_scale`,
  `outer_svh`, FWHT-{128,256,512} and A8 per-token activations. The native
  runtime and a published Qwen4-35B-A3B checkpoint exist; the `hi2` quantizer
  does not emit v6.0 yet.

Measurements and specs describe specific models and runtime configurations,
not every backend. An allocation target is not a model-quality guarantee.

```mermaid
flowchart LR
    A["Local model + calibration text"] --> B["Transform & collect<br/>FWHT + Hessian"]
    B --> C["Allocate<br/>2/3/4/8-bit blocks under --target-bpw"]
    C --> D["Encode<br/>gauss_lm_i8 + GPTQ + refine"]
    D --> E["Distill<br/>layer-wise / looped QAD + optional final-KL"]
    E --> F["hi2v5_* checkpoint<br/>(quant_method: hi2)"]
    F --> G["vllm-rdna<br/>A8 sdot4 / A16 v_dot2"]
```

## Quick start

```bash
git clone https://github.com/BlivionIaG/hi2.git
cd hi2
python3.12 -m venv .venv && source .venv/bin/activate
# install PyTorch for your backend first: docs/installation.md
pip install -e .

hi2 calib calib.txt corpus.jsonl --tokenizer MODEL
hi2 quantize MODEL OUT --calib calib.txt --target-bpw 3.5 \
    --format-version 5.0 --dry-run          # inspect the resolved plan
hi2 quantize MODEL OUT --calib calib.txt --target-bpw 3.5 \
    --format-version 5.0
hi2 validate OUT
hi2 eval MODEL OUT --text heldout.txt
```

- `MODEL` is a local Hugging Face safetensors directory, not a remote model ID.
  Every quantized linear needs `K % rot_in == 0` (128 by default).
- Use mixed-domain calibration (default `128 × 2048 = 262,144` tokens) and QAD.
  Calibrated runs refuse `<= 32k` tokens; floors are `65,536` dense /
  `131,072` MoE. `--no-qad`, `--allow-short-calib` and data-free rounding are
  smoke-test modes, not production quality.
- Keep `OUT`, `OUT.work` and the cache directory to resume or invalidate runs.
- Structural validation and dense evaluation do not qualify a native runtime.
  Qualify the served checkpoint separately.

`hi2 --help` and `hi2 COMMAND --help` are the canonical CLI reference.
`python -m hi2 ...` and `hi2 ...` use the same entry point.

## Documentation

| You want to | Read |
| --- | --- |
| Install and run a first model | [installation.md](docs/installation.md), [getting-started.md](docs/getting-started.md) |
| Prepare data and interpret checks | [evaluation.md](docs/evaluation.md) |
| Run the tool, pick flags | [usage.md](docs/usage.md), `hi2 quantize --help` |
| Plan resources, resume, distribute | [operations.md](docs/operations.md) |
| Automate with recipes, jobs or MCP | [usage.md](docs/usage.md#automation-errors-and-recovery), [mcp.md](docs/mcp.md) |
| Run task benchmarks against a server | [bench/README.md](bench/README.md) |
| Read the current v5.0 spec | [format-spec-v5.md](docs/format-spec-v5.md) |
| Read the legacy v4.1 spec | [format-spec-v4.md](docs/format-spec-v4.md) |
| Read the v6.0 format | [hi2_v6_utils.py](https://github.com/opengfx1030/vllm-rdna/blob/rdna_extras/vllm/model_executor/layers/quantization/utils/hi2_v6_utils.py), [`#270`](https://github.com/opengfx1030/vllm-rdna/pull/270) |
| Understand the pipeline | [architecture.md](docs/architecture.md) |
| See measured quality and speed | [results.md](docs/results.md) |
| Quantize a mixture-of-experts model | [moe.md](docs/moe.md) |
| Learn about QAD | [qad.md](docs/qad.md) |
| Learn about the cache and speed | [speed.md](docs/speed.md) |
| Find the script that made a number | [experiments/README.md](experiments/README.md) |

The full document index is [docs/README.md](docs/README.md).

## Status

- **v5.0:** quantizer implemented (`--format-version 5.0`, `hi2 verify-spec`
  conformance vectors); native `gfx1030` runtime in `vllm-rdna` (`#265`,
  `#268`). Verified on
  [`Qwen4-35B-A3B-HI2-4bpw`](https://huggingface.co/BlivionIaG/Qwen4-35B-A3B-HI2-4bpw).
- **v4.1:** legacy, still the `hi2 quantize` default. Verified on
  [`Inkling-2-Mini-HI2-3.5bpw`](https://huggingface.co/BlivionIaG/Inkling-2-Mini-HI2-3.5bpw).
- **v6.0:** format and native runtime ready (`vllm-rdna` `#270`); checkpoint
  [`Qwen4-35B-A3B-HI2-v6-4bpw`](https://huggingface.co/BlivionIaG/Qwen4-35B-A3B-HI2-v6-4bpw).
  Quantizer support is the next step.

## Development tests

```bash
python -m pytest -q
```

Offline environments can set `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1`.
Tests that need a GPU, HIP compiler, multiple GPUs or the optional
`mcp==2.3.0` extra skip when those resources are absent. See
[usage.md](docs/usage.md#development-tests) for the suite layout.

## Credits

- **[`ashhart/TFQ`](https://github.com/ashhart/TFQ)** (Apache-2.0): `1D
  FWHT-128` Knuth hash signs, Wave32 butterfly mapping, data-free MoE heat
  ranking.
- **Quantization and rotation literature:** Lloyd–Max, Knuth hashing, QuIP#,
  QuaRot, SpinQuant, GPTQ, SmoothQuant, AWQ, NF4, STE/LSQ, knowledge
  distillation, OCP MX, SVDQuant.
- **Ecosystem:** [`vllm-project/vllm`](https://github.com/vllm-project/vllm),
  [`opengfx1030/vllm-rdna`](https://github.com/opengfx1030/vllm-rdna),
  ExLlamaV3, `llama.cpp`/GGUF, Hugging Face Transformers/safetensors.

Per-concept attributions are in
[format-spec-v4.md](docs/format-spec-v4.md#0-credits-and-attribution) and
[format-spec-v5.md](docs/format-spec-v5.md#7-credits-attribution--references).
