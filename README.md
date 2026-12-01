# hi2: quantizer for HI2 v4.1 weights

`hi2` converts a local Hugging Face model into a low-bit **HI2 v4.1** checkpoint
(`quant_method: "hi2"`, tensor prefix `hi2v4_*`) targeting AMD RDNA2 (`gfx1030`)
and RDNA3 (`gfx1100`) GPUs:

- **HI2 v4.1 (default production format — `hi2 quantize-v4`):** Mandatory
  `1D FWHT-128`, single `fp16` `row_scale`, Gaussian Lloyd–Max (`gauss_lm`)
  codebooks with per-tensor QAD tables (`cb2`/`cb3`/`cb4`), and `2+1`
  sign-magnitude INT3 + mixed `2/3/4`-bit per-row allocation (`hi2v4_*`).
  Served natively on `gfx1030` via unified INT8 `v_dot4c_i32_i8` (`sdot4`) and
  FP16 `v_dot2_f32_f16` (`v_dot2`) kernels in
  [`opengfx1030/vllm-rdna`](https://github.com/opengfx1030/vllm-rdna).
- **HI2 v5.0 (future specification — not yet implemented):**
  [docs/format-spec-v5.md](docs/format-spec-v5.md) specifies the future
  integer-native `hi2v5_*` container (`R_GROUP = 64`, `0-LDS` `v_perm_b32`
  byte-lane packing, `gauss_lm_i8` codebooks, closed-loop Full-H GPTQ + A8-STE
  QAD contract) and the gated `v5.1` (`sdot8`) research track
  ([`#121`](https://github.com/BlivionIaG/hi2/issues/121)). **`HI2 v4.1` remains
  the default production format.**
- **HI2 v3.2 (legacy `hi2 quantize` / `rdna_hint_flex`):** Retained alongside
  v4.1 on `main` for legacy INT2/INT4/INT8 `rdna_hint_flex` checkpoints.

The [published measurements](docs/results.md) and
[v4.1 specification](docs/format-spec-v4.md) apply to specific models and
runtime configurations, not every backend. Choose an allocation-error budget or
a target bit rate, then measure the checkpoint on independent text: an allocation
target is not a model-quality guarantee.

```mermaid
flowchart LR
    A["Local model + calibration text"] --> B["1 Transform and Collect (1D FWHT-128 + Hessian)"]
    B --> C["2 Allocate (2/3/4-bit per row under target bpw)"]
    C --> D["3 Encode (gauss_lm + GPTQ + refine passes)"]
    D --> E["4 Distill (layer-wise / looped QAD)"]
    E -->|"hi2 quantize-v4 (v4.1 production)"| F4["hi2v4_* checkpoint (quant_method: hi2)"]
    F4 --> VLLM["opengfx1030/vllm-rdna (RDNA2 A8 sdot4 / A16 v_dot2)"]
```

## Start here

1. **Inputs and quantization.** [Install](docs/installation.md), then
   [check model eligibility](docs/getting-started.md#supported-inputs-and-evidence).
   Use a local Hugging Face safetensors directory, not a remote model ID.
   [Prepare separate calibration, tuning and final-test data](docs/evaluation.md#prepare-independent-data).
2. **Validation scope.** [Check structure, size and dense numerical quality](docs/evaluation.md)
   separately. Structural validation does not establish model quality.
   Dense evaluation does not qualify a native low-bit runtime.
3. **Execution and recovery.** Start with the [no-download CPU tutorial](docs/getting-started.md#executed-no-download-cpu-smoke),
   then follow the [first-model walkthrough](docs/getting-started.md#first-model-walkthrough).
   Choose explicit devices and plan resources before a full run.
   Keep the source, data and work paths for [safe recovery](docs/operations.md#resume-and-invalidation).
   Choose [dense export or a separately qualified native runtime](docs/getting-started.md#export-and-native-serving)
   only after validation.

With calibration (`--calib`), quantization starts with **post-training
quantization (PTQ)** (Hessian collection, bit allocation, GPTQ encoding, and
code refinement) and by default runs **layer-wise quantization-aware distillation
(QAD)** against the original model (`--no-qad` selects PTQ only). For `v4.1`
Looped/MoE runs (`hi2 quantize-v4` / `hi2/qad_looped_v4.py`), `final_kl` is off
(`0` steps) by default and can be opted into explicitly when the model fits.
Neither allocation nor QAD guarantees final divergence (KLD).

[usage.md](docs/usage.md) is the canonical command-line interface (CLI) reference.
`python -m hi2 ...` and `hi2 ...` use the same entry point.

## Documentation

| You want to | Read |
| --- | --- |
| Read the **default production** HI2 v4.1 specification | [format-spec-v4.md](docs/format-spec-v4.md) |
| Read the **future specification** for HI2 v5.0 (not yet implemented) | [format-spec-v5.md](docs/format-spec-v5.md) |
| Install and quantize a first model | [installation.md](docs/installation.md), [getting-started.md](docs/getting-started.md) |
| Prepare data and interpret checks | [evaluation.md](docs/evaluation.md) |
| Run the tool, pick flags | [usage.md](docs/usage.md) |
| Plan resources, resume, or distribute output | [operations.md](docs/operations.md) |
| Automate with recipes, durable jobs, or Model Context Protocol (MCP) | [usage.md](docs/usage.md#automation-errors-and-recovery), [mcp.md](docs/mcp.md) |
| Find CPU regression tests and process prerequisites | [usage.md](docs/usage.md#development-tests) |
| Run task benchmarks against a server | [bench/README.md](bench/README.md) |
| Understand how it works | [architecture.md](docs/architecture.md) |
| Review the Inkling-2-Mini NVFP4/MXFP8 reader and production record | [inkling-source.md](docs/inkling-source.md), [inkling-2-mini-production.md](docs/inkling-2-mini-production.md) |
| Explore an interactive orientation and educational size estimate, not a quantization result | [overview.html](docs/overview.html) |
| Read the legacy v3.2 serialization reference (`rdna_hint_flex`) | [format-spec.md](docs/format-spec.md) |
| See measured quality and speed | [docs/results.md](docs/results.md) |
| Quantize a mixture-of-experts model | [docs/moe.md](docs/moe.md) |
| Learn about QAD | [docs/qad.md](docs/qad.md) |
| Learn about the cache and speed | [docs/speed.md](docs/speed.md) |
| Review architecture and evaluation work candidates | [docs/architecture-evaluation-roadmap.md](docs/architecture-evaluation-roadmap.md) |
| See the INT8 and final-KL study | [docs/lowbit.md](docs/lowbit.md) |
| Find a script that made a number | [experiments/README.md](experiments/README.md) |

The index of all documents is [docs/README.md](docs/README.md).

## Status

- **HI2 v4.1 (default production format):** `hi2 quantize-v4` (`hi2v4_*`,
  `quant_method: "hi2"`) is shipped and verified: `1D FWHT-128`, `gauss_lm` +
  per-tensor QAD codebooks (`cb2`/`cb3`/`cb4`), `2+1` INT3 + mixed `2/3/4`-bit
  rows, and looped-MoE QAD (`hi2/qad_looped_v4.py`). Existing `v4.1` checkpoints
  run natively on AMD RDNA2 (`gfx1030`) in both A8 (`sdot4`) and A16 (`v_dot2`)
  modes inside [`opengfx1030/vllm-rdna`](https://github.com/opengfx1030/vllm-rdna)
  and are validated end-to-end on `Inkling-2-Mini-HI2-3.5bpw` (`3.51 bpw`
  experts, `+0.64%` PPL vs stock NVFP4/MXFP8 across 101 held-out windows).
- **HI2 v5.0 (future specification — not yet implemented):**
  [docs/format-spec-v5.md](docs/format-spec-v5.md) defines the future
  integer-native `hi2v5_*` layout (`R_GROUP = 64`, `0-LDS` `v_perm_b32`
  unpacking, `gauss_lm_i8`, closed-loop Full-H GPTQ & parity gates) and the
  gated `v5.1` (`sdot8`) research track ([`#121`](https://github.com/BlivionIaG/hi2/issues/121)).
- **HI2 v3.2 (legacy):** Dense PTQ/QAD (`hi2 quantize`, `rdna_hint_flex`) and
  per-expert MoE PTQ remain intact in the codebase; see the
  [support matrix](docs/getting-started.md#supported-inputs-and-evidence).

Native HIP kernels and the HI2-enabled vLLM loader live outside this repository
(`opengfx1030/vllm-rdna`). Dense numerical evaluation is not native-loader
validation.

## Development tests

Follow the [installation guide](docs/installation.md#checkout-and-virtual-environment)
for the test and optional MCP extras. Run from the checkout with that interpreter:

```bash
python -m pytest -q tests
```

Most tests run on CPU; accelerator-dependent skips are not accelerator acceptance.
MCP tests require the pinned optional SDK: a suite that skips them is not MCP
qualification. Durable-job/MCP tests also need POSIX file locking, signals and real
child processes. See [focused suites and host prerequisites](docs/usage.md#development-tests)
and the [dated MCP compatibility measurements](docs/mcp.md#installation-and-compatibility).
The [CI workflow](.github/workflows/tests.yml) is the executable check definition;
the [recorded environment](docs/installation.md#recorded-environment-and-evidence)
describes previous results, not a fresh run of this checkout.

## Credits & Acknowledgments

`hi2` builds on foundational quantization research and open-source engineering:

- **[`ashhart/TFQ`](https://github.com/ashhart/TFQ) (Ash / `ashhart`, Apache-2.0)** — `1D FWHT-128` Knuth multiplicative-hash signs, coarse-scale metadata elimination after Gaussianization, Wave32 zero-LDS butterfly mapping, and data-free MoE heat ranking.
- **`SergiioB` / [`vllm-hf-int4-g16-xpu`](https://github.com/SergiioB/vllm-hf-int4-g16-xpu)** ([`TECHNICAL-REPORT.md`](https://github.com/SergiioB/vllm-hf-int4-g16-xpu/blob/main/docs/TECHNICAL-REPORT.md)) — per-group GPTQ Hessian damping (`mlp_down = 0.35`), cold-expert `max(64, H)` RTN guard, BOS/chat-template/6-gram calibration hygiene, `<1%` served-vs-offline parity gate, `BiasCorr` scope boundaries, and rotated scalar vs QJL KV findings for the HI2 v5.0 future specification.
- **Quantization, Rotation & Distillation Literature** — Lloyd–Max optimal scalar quantization (Lloyd 1957/1982; Max 1960), Knuth multiplicative hashing (TAOCP Vol. 3), **QuIP#** (Tseng et al., ICML 2024), **QuaRot** (Ashkboos et al., NeurIPS 2024), **SpinQuant** (Liu et al., ICLR 2025), **GPTQ** (Frantar et al., ICLR 2023), **SmoothQuant** (Xiao et al., ICML 2023), **AWQ** (Lin et al., MLSys 2024), **QLoRA / NF4** (Dettmers et al., NeurIPS 2023), **STE** (Bengio et al., 2013), **LSQ** (Esser et al., ICLR 2020), **Knowledge Distillation** (Hinton et al., 2015), **OCP Microscaling (MX)** (Rouhani et al., 2023), and **SVDQuant** (Li et al., ICLR 2025).
- **Ecosystem & Comparison Baselines** — [`vllm-project/vllm`](https://github.com/vllm-project/vllm), [`opengfx1030/vllm-rdna`](https://github.com/opengfx1030/vllm-rdna), **ExLlamaV3** (`turboderp`), **`llama.cpp` / GGUF** (Georgi Gerganov et al.), Hugging Face (`transformers`, `safetensors`), Qwen2.5/Qwen3.5, and Inkling-2.

Full per-concept attributions and citations are documented in [docs/format-spec-v4.md](docs/format-spec-v4.md#0-credits-and-attribution) and [docs/format-spec-v5.md](docs/format-spec-v5.md#7-credits-attribution--references).

## License

Apache License 2.0, see [LICENSE](LICENSE).
