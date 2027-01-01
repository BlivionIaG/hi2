# hi2: Native Zig Quantizer (HI2 v6.2 / v7.0, FITQ 2.0, Hi4 & Spotlight)

`hi2` converts local Hugging Face checkpoints into compact low-bit checkpoints
for **AMD RDNA1/2/3** (`gfx1010`/`gfx1030`/`gfx1100`) and **Apple Metal 4**
using a **Zig `0.17.1`** toolchain with optional **Metal 4**, **direct `/dev/kfd`
AQL**, and **Apple Accelerate IEEE FP64** acceleration.

| Format / Toolkit | Status | Target Runtime | Spec / Docs |
| --- | --- | --- | --- |
| **HI2 v6.2** (`hi2v6_*`, `format_version: "6.2"`) | **Production** | [`hix2`](https://github.com/BlivionIaG/hix2), [`vllm-rdna`](https://github.com/opengfx1030/vllm-rdna) | [format-spec-v6.md](docs/format-spec-v6.md), [rdna2-v62-production.md](docs/rdna2-v62-production.md) |
| **HI2 v7.0** (`HI2BLOB7`) | Spec + loader + quantizer (`#166`; Full KFC QAD in active Draft `#167`) | [`hix2`](https://github.com/BlivionIaG/hix2) (RDNA1/2/3 + Metal 4) | [specs/hi2-v7.md](docs/specs/hi2-v7.md) |
| **FITQ 2.0** (`fq0p5`..`fq6`, `plain8`, `int8row`) | Native Zig + Metal 4 + Accelerate FP64 `convert` + `--heal` (`#169`) | [`hix2`](https://github.com/BlivionIaG/hix2) | `hi2-zig fitq2-convert --help` |
| **Hi4** (W4A4 int4 `v_dot8`) | Companion format | [`vllm-rdna`](https://github.com/opengfx1030/vllm-rdna), [`hix2`](https://github.com/BlivionIaG/hix2) | [specs/hi4.md](docs/specs/hi4.md), [specs/v62-vs-hi4.md](docs/specs/v62-vs-hi4.md) |
| **Spotlight** sidecar adapter toolkit | Training, packaging, model-card & eval (`#168`) | [`hix2`](https://github.com/BlivionIaG/hix2) (`POST /v1/spotlight`) | [tools/spotlight/README.md](tools/spotlight/README.md) |

Legacy HI2 v5, v6.0, v6.1, and v4 public formats have been removed from this
repository.

### Highlights

- **HI2 v6.2 (production):** 16×16 `u24_trellis` tiles, exact 0.25 bpw ladder
  (`2.00`–`6.00`), `plain6`/`plain7`/`plain8`, FWHT-{128,256,512}, A8
  per-token activations, MoE sensitivity allocation (`expert-plan`), and
  layer-wise QAD (`qad-dsv41` with bounded `FrozenPrefixCache` `#165`;
  `qad-mistral5` with Option C4 `2.625 bpw` mixed v6.2 + `embed_row_i8` /
  `HIX2VHB1` / MTP `#164`).
- **HI2 v7.0 (`HI2BLOB7`, `#166`):** `input_major` tiling, 3-tier outlier
  defense, `v7_w4nl_perm`, `v7_mxfp_e2m1`, `v7_draft_u2`, nullspace-preserving
  KFC Fisher curvature, and `eval-v7` 6-pillar verification harness.
- **FITQ 2.0 (`#169`):** native `fitq2-convert` CLI for BF16/F16/F32 dense
  and fused-MoE checkpoints (`--code`, `--expert-code`, `--attn-code`,
  `--budget-bpw`, `--hin`, `--hout`, `--heal`), Accelerate IEEE FP64
  Cholesky/OBS updates, streaming `--shard-gb` writer with layer-scoped `H_in`
  eviction, and zero-DRAM Metal 4 Viterbi (`fast_v4k8`).
- **Spotlight (`#168`):** zero-dependency Python toolkit under
  `tools/spotlight/` for training (`--backend hix2-serve` or optional
  `hf-torch`), packaging, validating, model-card generation, and evaluating
  `spotlight_head.safetensors` adapters.

Measurements and specs describe specific models and runtime configurations,
not every backend. An allocation target is not a model-quality guarantee.

```mermaid
flowchart LR
    A["Local HF checkpoint"] --> B["PTQ encode<br/>quantize-model / fitq2-convert"]
    B --> C["HI2 v6.2 / v7.0 / FITQ 2.0 / Hi4"]
    C --> D["Layer-wise QAD / --heal<br/>qad-dsv41 / qad-mistral5"]
    D --> E["Validate & evaluate<br/>verify-model / eval-v7"]
    E --> F["hix2 (RDNA1/2/3 + Metal 4)<br/>vllm-rdna (RDNA2/3)"]
```

## Quick start

```bash
git clone https://github.com/BlivionIaG/hi2.git
cd hi2
make zig
export PATH="$PWD/bin:$PATH"

hi2 --help
hi2 quantize-model --help
hi2 fitq2-convert --help
hi2 eval-v7 --help
hi2 expert-plan --help
hi2 qad-dsv41 --help
hi2 qad-mistral5 --help
```

- `bin/hi2` wraps `zig/tools/quantizer/zig-out/bin/hi2-zig` (built with Zig `0.17.1`).
- `bin/hi2-mcp` exposes the MCP server interface.
- Input models are local Hugging Face safetensors directories (not remote HF IDs).
- **Production HI2 v6.2 order:** PTQ (`quantize-model --qad 0 --allow-nonproduction`),
  followed by layer-wise QAD (`qad-dsv41` or `qad-mistral5`). Use mixed-domain
  calibration meeting the token floors (`>= 65,536` dense / `>= 524,288` MoE
  for QAD); `--allow-short-calib` and data-free rounding are smoke-test modes.
- **FITQ 2.0 order:** `hi2 fitq2-convert --input MODEL --output OUT --code fq4 [--expert-code fq2] [--hin HIN_DIR] [--hout HOUT_DIR] [--heal]`.
- Structural validation and dense evaluation do not qualify a native runtime.
  Qualify the served checkpoint separately in `hix2` or `vllm-rdna`.

## Documentation

| You want to | Read |
| --- | --- |
| Install and build `hi2-zig` | [installation.md](docs/installation.md), [getting-started.md](docs/getting-started.md) |
| CLI subcommands and flags | [usage.md](docs/usage.md), `hi2 <command> --help` |
| Prepare data and interpret checks | [evaluation.md](docs/evaluation.md) |
| Qualify quants, model cards & Index v0.3 | [EVALUATION.md](EVALUATION.md) |
| Plan resources, resume, distribute | [operations.md](docs/operations.md) |
| HI2 v6.2 spec & RDNA2 production policy | [format-spec-v6.md](docs/format-spec-v6.md), [rdna2-v62-production.md](docs/rdna2-v62-production.md) |
| HI2 v7.0 (`HI2BLOB7`) spec | [specs/hi2-v7.md](docs/specs/hi2-v7.md) |
| Hi4 W4A4 spec & comparison vs v6.2 | [specs/hi4.md](docs/specs/hi4.md), [specs/v62-vs-hi4.md](docs/specs/v62-vs-hi4.md) |
| Spotlight adapter toolkit | [tools/spotlight/README.md](tools/spotlight/README.md) |
| Architecture & module map | [architecture.md](docs/architecture.md) |
| MoE, QAD, cache & speed | [moe.md](docs/moe.md), [qad.md](docs/qad.md), [speed.md](docs/speed.md) |
| MCP server setup | [mcp.md](docs/mcp.md) |
| Measured quality and speed | [results.md](docs/results.md) |

The full document index is [docs/README.md](docs/README.md).

## Development tests

```bash
make test
```

The core quantizer and CLI are pure Zig (`zig/tools/quantizer`, plus optional
Metal 4 Objective-C host bridges on macOS). Standalone helper toolkits under
`tools/spotlight/` are dependency-free Python 3.

## Credits, Citations & Original Work

`hi2` builds on foundational quantization research and open-weight ecosystem
tools. Verified authors, venues, arXiv IDs, public & non-public calibration
source terms, and the breakdown of prior art vs original work live in
[**REFERENCES.md**](REFERENCES.md) (and
[`docs/specs/hi4.md` §8](docs/specs/hi4.md#8-references--attribution) for the
W4A4/HI4 bibliography).

- **Prior art implemented/integrated:** [QuIP](https://arxiv.org/abs/2307.13304) /
  [QuIP#](https://arxiv.org/abs/2402.04396) / [QuaRot](https://arxiv.org/abs/2404.00456)
  (randomized FWHT), [QTIP](https://arxiv.org/abs/2406.11235) & TCQ (Marcellin &
  Fischer, 1990) + Viterbi (1967) + Lloyd–Max (1960/1982),
  [OBQ](https://arxiv.org/abs/2208.11580) / [GPTQ](https://arxiv.org/abs/2210.17323) /
  [GPTAQ](https://arxiv.org/abs/2504.02692) / [Qronos](https://arxiv.org/abs/2505.11695) /
  [CDQuant](https://arxiv.org/abs/2406.17542),
  [SmoothQuant](https://arxiv.org/abs/2211.10438) / [AWQ](https://arxiv.org/abs/2306.00978) /
  [SpQR](https://arxiv.org/abs/2306.03078) / [SqueezeLLM](https://arxiv.org/abs/2306.07629),
  K-FAC (Martens & Grosse, 2015) / [YAQA](https://arxiv.org/abs/2505.22988) /
  [KronQ](https://arxiv.org/abs/2607.07964), [BRECQ](https://arxiv.org/abs/2102.05426),
  [QuEST](https://arxiv.org/abs/2502.05003), [RFS-Act](https://arxiv.org/abs/2612.00568),
  [SignRot](https://arxiv.org/abs/2611.16502), [Block Rotation](https://arxiv.org/abs/2511.04214),
  [APEX4](https://arxiv.org/abs/2606.08761), and [INT v.s. FP](https://arxiv.org/abs/2510.25602).
- **Upstream formats, specs & baselines:**
  [FITQ 2.0](https://github.com/Morrowmake/fitq) (Apache-2.0 code / CC BY 4.0 spec),
  [EXLR8](https://github.com/kindlingai/exlr8) (MIT / Apache-2.0),
  [ExLlamaV3 / EXL3](https://github.com/turboderp-org/exllamav3) (MIT),
  [OCP MX v1.0](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf),
  [`llama.cpp`](https://github.com/ggml-org/llama.cpp) (MIT), and
  [Unsloth Dynamic GGUF](https://unsloth.ai/docs/basics/dynamic-3.0-ggufs).
- **Original to `hi2`:** the zero-mean unsigned `__umul24` (`<= 12 VALU/4w`)
  `u24_tri_*` / `u24_p3sum_*` RDNA2 trellis families, the `HI2BLOB7` container
  with pre-FWHT `K_out` outlier column stripping + `k_out == 0`-guarded
  `OUTER_SVH` + probe-gated `u4` micro-exponents + `sel`-safe `6 VALU/4w`
  `v_perm_b32` LUT16 decode, Wave32 `HI4` (`midrise16` × `sym15` + `hi4_sumq`),
  `int8row` PLE n-gram compression, the native Zig/Metal 4/KFD toolchain, and
  empirical ablations/eval harnesses (`eval-v7`). Two-sided Kronecker-Fisher
  QAD and `fitq2-convert` synthesize prior art (K-FAC/YAQA/KronQ, RFS-Act,
  FITQ 2.0) into `hi2`'s frozen-code pipeline.

## License

Code in this repository is licensed under [Apache-2.0](LICENSE). Derivative
quantized checkpoints and Spotlight adapters inherit the license of their base
model, and calibration datasets carry their own terms (notably `no_robots` is
`CC BY-NC 4.0` — see [REFERENCES.md](REFERENCES.md#3-calibration--evaluation-datasets)).
