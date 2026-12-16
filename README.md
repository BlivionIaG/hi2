# hi2: quantizer for HI2 v6.1 & v5.0 weights

`hi2` converts a local Hugging Face model into an HI2 checkpoint for AMD
RDNA2 (`gfx1030`) and RDNA3 (`gfx1100`). **HI2 v6.1 is the default**;
**HI2 v5.0** is supported as the fast scalar-A8 track (legacy v4.x has been removed).

| Format | Status | Quantizer | Native runtime |
| --- | --- | --- | --- |
| **HI2 v6.1** (`hi2v6_*`) | **default** | `hi2 quantize SRC DST` (default) or `--format-version 6.1` | [`vllm-rdna`](https://github.com/opengfx1030/vllm-rdna) (`6.0` runtime in `#270`; `6.1` runtime pending) |
| **HI2 v5.0** (`hi2v5_*`) | supported | `hi2 quantize SRC DST --format-version 5.0` | `vllm-rdna` `--quantization hi2` (`#265`, `#268`) |

- **v6.1 (default):** 16×16 tiles with `u24_trellis` 33-codec vector
  quantization (1.5–8.0 bpw), `blk_k=128` block scales, `plain6`/`plain7`/`plain8`,
  per-row `row_scale`, `outer_svh`, FWHT-{128,256,512}, A8 per-token activations,
  MoE sensitivity controls (`--moe-down-bpw`, `--expert-protect-frac`), and lazy
  HF shard streaming. Quantizer profiles: `--v6-profile fast|quality`.
- **v5.0 (`v5-A8`):** fast scalar-A8 track with symmetric per-token INT8
  activations on `v_dot4c_i32_i8` (`sdot4`; RDNA3 `WMMA-INT8`), `v_dot2` A16 fallback,
  `R_GROUP = 64` block-row allocation at `{2,3,4,8}` bits, `gauss_lm_i8` codebooks,
  `plain8`, `int8row`/`packedrow`, `rot_in ∈ {128,256,512}`, and optional `rot_out = 128`.

Measurements and specs describe specific models and runtime configurations,
not every backend. An allocation target is not a model-quality guarantee.

```mermaid
flowchart LR
    A["Local model + calibration text"] --> B["Transform & collect<br/>FWHT + Hessian"]
    B --> C["Allocate<br/>2/3/4/8-bit blocks under --target-bpw"]
    C --> D["Encode<br/>gauss_lm_i8 + GPTQ + refine"]
    D --> E["Distill<br/>layer-wise / looped QAD + optional final-KL"]
    E --> F["hi2v6_* / hi2v5_* checkpoint<br/>(quant_method: hi2)"]
    F --> G["vllm-rdna<br/>u24_trellis / A8 sdot4"]
```

## Quick start

```bash
git clone https://github.com/BlivionIaG/hi2.git
cd hi2
python3.12 -m venv .venv && source .venv/bin/activate
# install PyTorch for your backend first: docs/installation.md
pip install -e .

hi2 calib calib.txt corpus.jsonl --tokenizer MODEL
hi2 quantize MODEL OUT --calib calib.txt --target-bpw 3.5 --dry-run  # plans HI2 v6.1 (default)
hi2 quantize MODEL OUT --calib calib.txt --target-bpw 3.5            # or add --format-version 5.0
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
- **Production QAD is the layer-wise `hi2-zig qad-dsv41` pass**, ported from
  `hi2/streaming_v6.py` with quality-first 200 steps/layer, batch 4, held-out 8,
  window 2048, RFS-Act 0.06, and `lr_cb=1e-2`. `quantize-model --qad 1` is only
  a closed-form row-scale polish and is not an accepted production result.
  PTQ first (`--qad 0 --allow-nonproduction`), then `qad-dsv41`.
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
| Read the v6.1 / v6.0 spec (default) | [format-spec-v6.md](docs/format-spec-v6.md), runtime [`#270`](https://github.com/opengfx1030/vllm-rdna/pull/270) |
| Read the v5.0 spec | [format-spec-v5.md](docs/format-spec-v5.md) |
| Understand the pipeline | [architecture.md](docs/architecture.md) |
| See measured quality and speed | [results.md](docs/results.md) |
| Quantize a mixture-of-experts model | [moe.md](docs/moe.md) |
| Learn about QAD | [qad.md](docs/qad.md) |
| Learn about the cache and speed | [speed.md](docs/speed.md) |
| Find the script that made a number | [experiments/README.md](experiments/README.md) |

The full document index is [docs/README.md](docs/README.md).

## Status

- **v6.2/v6.3:** `hi2-zig` PTQ (`--format v6.2`) plus the exact layer-wise
  `qad-dsv41` port. `--qad 1` inside `quantize-model` is a PTQ finalizer, not
  production QAD.
- **v6.1 (default):** quantizer (`--format-version 6.1`, default) with `blk_k=128`
  block scales, MoE sensitivity controls, lazy HF shard streaming, and atomic resume.
  Existing `v6.0` checkpoints (`Qwen4-35B-A3B-HI2-v6-4bpw`, `vllm-rdna` `#270`)
  remain readable and validatable.
- **v5.0 (supported):** quantizer (`--format-version 5.0`, `hi2 verify-spec --format-version 5.0`
  conformance vectors); mature native `gfx1030` runtime in `vllm-rdna` (`#265`,
  `#268`). Verified on
  [`Qwen4-35B-A3B-HI2-4bpw`](https://huggingface.co/BlivionIaG/Qwen4-35B-A3B-HI2-4bpw).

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
[format-spec-v5.md](docs/format-spec-v5.md#7-credits-attribution--references).
