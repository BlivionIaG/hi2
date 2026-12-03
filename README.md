# hi2: quantizer for HI2 v4.1 weights

`hi2` converts a local Hugging Face model into a low-bit **HI2 v4.1** checkpoint
(`quant_method: "hi2"`, tensor prefix `hi2v4_*`) targeting AMD RDNA2 (`gfx1030`)
and RDNA3 (`gfx1100`) GPUs:

- **HI2 v4.1 (default production format — `hi2 quantize`, alias `hi2 quantize-v4`):**
  Mandatory `1D FWHT-128`, single `fp16` `row_scale`, Gaussian Lloyd–Max
  (`gauss_lm`) codebooks with per-tensor QAD tables (`cb2`/`cb3`/`cb4`), and
  `2+1` sign-magnitude INT3 + mixed `2/3/4`-bit per-row allocation (`hi2v4_*`).
  Served natively on `gfx1030` via unified INT8 `v_dot4c_i32_i8` (`sdot4`) and
  FP16 `v_dot2_f32_f16` (`v_dot2`) kernels in
  [`opengfx1030/vllm-rdna`](https://github.com/opengfx1030/vllm-rdna).
- **HI2 v5.0 (future specification — not yet implemented):**
  [docs/format-spec-v5.md](docs/format-spec-v5.md) specifies the future
  integer-native `hi2v5_*` container (`R_GROUP = 64`, `0-LDS` `v_perm_b32`
  byte-lane packing + `plain8` `8-bit`, `int8row`/`packedrow` lookup tables,
  `gauss_lm_i8`, wider `rot_in` / selective `rot_out`, closed-loop Full-H GPTQ
  + A8-STE QAD & `--plant-fault` conformance contract) and gated `v5.1`
  (`sdot8`) / `v5.2` research
  ([`#121`](https://github.com/BlivionIaG/hi2/issues/121)). **`HI2 v4.1` remains
  the default production format.**

The [published measurements](docs/results.md) and
[v4.1 specification](docs/format-spec-v4.md) apply to specific models and
runtime configurations, not every backend. Choose a target bit rate, then measure
the checkpoint on independent text: an allocation target is not a model-quality
guarantee.

```mermaid
flowchart LR
    A["Local model + calibration text"] --> B["1 Transform and Collect (1D FWHT-128 + Hessian Sigma)"]
    B --> C["2 Allocate (2/3/4-bit per row under --target-bpw)"]
    C --> D["3 Encode (gauss_lm + GPTQ + refine passes)"]
    D --> E["4 Distill (layer-wise / looped QAD + optional final-KL)"]
    E -->|"hi2 quantize (v4.1 production)"| F4["hi2v4_* checkpoint (quant_method: hi2)"]
    F4 --> VLLM["opengfx1030/vllm-rdna (RDNA2 A8 sdot4 / A16 v_dot2)"]
```

## Start here

1. **Inputs and quantization.** [Install](docs/installation.md), then
   [check model eligibility](docs/getting-started.md#supported-inputs-and-evidence).
   Use a local Hugging Face safetensors directory, not a remote model ID.
   [Prepare separate calibration and final-test data](docs/evaluation.md#prepare-independent-data).
2. **Validation scope.** [Check structure, size and dense numerical quality](docs/evaluation.md)
   separately. Structural validation does not establish model quality.
   Dense evaluation does not qualify a native low-bit runtime.
3. **Execution and recovery.** Start with the [no-download CPU tutorial](docs/getting-started.md#executed-no-download-cpu-smoke),
   then follow the [first-model walkthrough](docs/getting-started.md#first-model-walkthrough).
   Choose explicit devices and plan resources before a full run.
   Keep the source, data and work paths for [safe recovery](docs/operations.md#resume-and-invalidation).
   Choose [dense export or a separately qualified native runtime](docs/getting-started.md#export-and-native-serving)
   only after validation.

With calibration (`--calib`), `hi2 quantize` collects activation Hessians for
GPTQ encoding, runs post-GPTQ code refinement, and by default runs **layer-wise
QAD** against the original model (`--no-qad` selects PTQ only; optional
`--final-kl STEPS` runs whole-network logit-KL distillation when the model fits,
default `0` on Looped/MoE runs). Neither allocation nor QAD guarantees final
divergence (KLD). Without `--calib`, `hi2 quantize` runs data-free nearest
rounding in the `1D FWHT-128` domain.

[usage.md](docs/usage.md) is the canonical command-line interface (CLI) reference.
`python -m hi2 ...` and `hi2 ...` use the same entry point.

## Documentation

| You want to | Read |
| --- | --- |
| Read the **default production** HI2 v4.1 specification, diagrams, and RDNA2 contract | [format-spec-v4.md](docs/format-spec-v4.md) |
| Read the **future specification** for HI2 v5.0 (not yet implemented) | [format-spec-v5.md](docs/format-spec-v5.md) |
| Install and quantize a first model | [installation.md](docs/installation.md), [getting-started.md](docs/getting-started.md) |
| Prepare data and interpret checks | [evaluation.md](docs/evaluation.md) |
| Run the tool, pick flags | [usage.md](docs/usage.md) |
| Plan resources, resume, or distribute output | [operations.md](docs/operations.md) |
| Automate with recipes, durable jobs, or Model Context Protocol (MCP) | [usage.md](docs/usage.md#automation-errors-and-recovery), [mcp.md](docs/mcp.md) |
| Find CPU regression tests and process prerequisites | [usage.md](docs/usage.md#development-tests) |
| Run task benchmarks against a server | [bench/README.md](bench/README.md) |
| Understand how it works | [architecture.md](docs/architecture.md) |
| Review the stock NVFP4/MXFP8 Inkling-2-Mini source reader | [inkling-source.md](docs/inkling-source.md) |
| See measured quality and speed | [docs/results.md](docs/results.md) |
| Quantize a mixture-of-experts model | [docs/moe.md](docs/moe.md) |
| Learn about QAD | [docs/qad.md](docs/qad.md) |
| Learn about the cache and speed | [docs/speed.md](docs/speed.md) |
| Find a script that made a number | [experiments/README.md](experiments/README.md) |

The index of all documents is [docs/README.md](docs/README.md).

## Status

- **HI2 v4.1 (default production format):** `hi2 quantize` (and alias
  `quantize-v4`, emitting `hi2v4_*` and `quant_method: "hi2"`) is shipped and
  verified: `1D FWHT-128`, `gauss_lm` + per-tensor QAD codebooks
  (`cb2`/`cb3`/`cb4`), `2+1` INT3 + mixed `2/3/4`-bit rows, and looped-MoE QAD
  (`hi2/qad_looped_v4.py`). Existing `v4.1` checkpoints run natively on AMD
  RDNA2 (`gfx1030`) in both A8 (`sdot4`) and A16 (`v_dot2`) modes inside
  [`opengfx1030/vllm-rdna`](https://github.com/opengfx1030/vllm-rdna)
  (`PR #240`, `PR #242`) and are validated end-to-end on
  [`BlivionIaG/Inkling-2-Mini-HI2-3.5bpw`](https://huggingface.co/BlivionIaG/Inkling-2-Mini-HI2-3.5bpw)
  (`3.51 bpw` experts, `+0.64%` PPL vs stock NVFP4/MXFP8 across 101 held-out windows).
- **HI2 v5.0 (future specification — not yet implemented):**
  [docs/format-spec-v5.md](docs/format-spec-v5.md) defines the future
  integer-native `hi2v5_*` layout (`R_GROUP = 64`, `0-LDS` `v_perm_b32`
  unpacking, `gauss_lm_i8`, closed-loop Full-H GPTQ & parity gates) and the
  gated `v5.1` (`sdot8`) research track ([`#121`](https://github.com/BlivionIaG/hi2/issues/121)).

Native HIP kernels and the HI2-enabled vLLM loader live outside this repository
(`opengfx1030/vllm-rdna`). Dense numerical evaluation is not native-loader
validation.

## Development tests

Follow the [installation guide](docs/installation.md#checkout-and-virtual-environment)
for the test and optional MCP extras. Run from the checkout with that interpreter:

```bash
python -m pytest -q
```

Tests that use Hugging Face Transformers load local fixtures or cached models only;
offline environments can set `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1`.
Optional MCP tests skip cleanly when the `mcp` extra is absent and run when the
exact `mcp==2.3.0` extra is installed. Tests requiring a GPU, HIP compiler, or
multiple GPUs skip when those resources are not available.
See [usage.md](docs/usage.md#development-tests) for the suite layout.

## Credits & Acknowledgments

`hi2` builds on foundational quantization research and open-source engineering:

- **[`ashhart/TFQ`](https://github.com/ashhart/TFQ) (Ash / `ashhart`, Apache-2.0)** — `1D FWHT-128` Knuth multiplicative-hash signs, coarse-scale metadata elimination after Gaussianization, Wave32 zero-LDS butterfly mapping, and data-free MoE heat ranking.
- **`SergiioB` / [`vllm-hf-int4-g16-xpu`](https://github.com/SergiioB/vllm-hf-int4-g16-xpu)** ([`TECHNICAL-REPORT.md`](https://github.com/SergiioB/vllm-hf-int4-g16-xpu/blob/main/docs/TECHNICAL-REPORT.md)) — per-group GPTQ Hessian damping (`mlp_down = 0.35`), cold-expert `max(64, H)` RTN guard, BOS/chat-template/6-gram calibration hygiene, `<1%` served-vs-offline parity gate, `BiasCorr` scope boundaries, and rotated scalar vs QJL KV findings for the HI2 v5.0 future specification.
- **`Morrowmake` / [`Morrowmake/fitq`](https://github.com/Morrowmake/fitq)** ([`FORMAT.md`](https://github.com/Morrowmake/fitq/blob/main/FORMAT.md)) — `int8row`/`packedrow` row-table compression, wider `rot_in` / selective `rot_out` insights, `--plant-fault` conformance vector design, and split-trellis research inspiration for HI2 v5 (`plain8` restores HI2 v3.2's INT8 linear tier in `sdot4`-native form).
- **Quantization, Rotation & Distillation Literature** — Lloyd–Max optimal scalar quantization (Lloyd 1957/1982; Max 1960), Knuth multiplicative hashing (TAOCP Vol. 3), **QuIP#** (Tseng et al., ICML 2024), **QuaRot** (Ashkboos et al., NeurIPS 2024), **SpinQuant** (Liu et al., ICLR 2025), **GPTQ** (Frantar et al., ICLR 2023), **SmoothQuant** (Xiao et al., ICML 2023), **AWQ** (Lin et al., MLSys 2024), **QLoRA / NF4** (Dettmers et al., NeurIPS 2023), **STE** (Bengio et al., 2013), **LSQ** (Esser et al., ICLR 2020), **RFS** (Chen et al., [`arXiv:2612.00568`](https://arxiv.org/abs/2612.00568), 2026), **Knowledge Distillation** (Hinton et al., 2015), plus **OCP Microscaling (MX)** (Rouhani et al., 2023) and **SVDQuant** (Li et al., ICLR 2025) for the future `v5` specification.
- **Ecosystem & Comparison Baselines** — [`vllm-project/vllm`](https://github.com/vllm-project/vllm), [`opengfx1030/vllm-rdna`](https://github.com/opengfx1030/vllm-rdna) (`PR #240`, `PR #242`), **ExLlamaV3** (`turboderp`), **`llama.cpp` / GGUF** (Georgi Gerganov et al.), Hugging Face (`transformers`, `safetensors`), Qwen2.5/Qwen3.5, and Inkling-2.

Full per-concept attributions and citations are documented in [docs/format-spec-v4.md](docs/format-spec-v4.md#0-credits-and-attribution) and [docs/format-spec-v5.md](docs/format-spec-v5.md#7-credits-attribution--references).

## License

Apache License 2.0, see [LICENSE](LICENSE).
