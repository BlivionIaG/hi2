# Using hi2 (`hi2-zig`)

This page documents the **actual Zig `0.17.1` CLI** exposed by `bin/hi2`
(`zig/tools/quantizer/zig-out/bin/hi2-zig`). Start with
[installation.md](installation.md) and [getting-started.md](getting-started.md).
Run `hi2 <command> --help` for the complete flag list of any subcommand.

Terms: **PTQ** = post-training quantization. **QAD** = quantization-aware
distillation. **KLD** = Kullback–Leibler divergence between reference and
quantized token distributions. **bpw** = bits per weight.

> The legacy Python CLI (`python -m hi2`, `hi2 quantize`, HI2 v5 / v6.0 / v6.1 / v4)
> has been removed. All quantization runs through `bin/hi2` (`hi2-zig`) and
> `bin/hi2-mcp`.

## Subcommands (`zig/tools/quantizer/main.zig`)

| Subcommand | Purpose |
| --- | --- |
| `quantize-model <src_st> <src_cfg> <out_st> <out_cfg> [flags]` | PTQ convert a local HF safetensors model/directory to **HI2 v6.2** (default) or **Hi4** (`--format hi4`). |
| `qad-dsv41 <hi2v6_dir> <calib_corpus> <out_dir> [flags]` | Production layer-wise QAD for DeepSeek-V4.1 (uses bounded `FrozenPrefixCache`, `#165`). |
| `qad-mistral5 <hi2v6_dir> <calib_corpus> <out_dir> [flags]` | Production layer-wise QAD for Mistral-5-Nano (`#164`, Option C4 `2.625 bpw` mixed v6.2 + `embed_row_i8` / `HIX2VHB1` / MTP). |
| `qad-model ...` | Generic layer-wise QAD entrypoint. |
| `fitq2-convert --input <dir> --output <dir> [flags]` | Native Zig + Metal 4 + Accelerate FP64 **FITQ 2.0** converter with `--heal` (`#169`). |
| `eval-v7 [flags]` | **HI2 v7.0 (`HI2BLOB7`)** 6-pillar verification and ablation harness (`#166`). |
| `expert-plan --scores <json> [flags]` | Routing/sensitivity-driven per-expert MoE width allocation (`expert-plan`). |
| `quantize-engram ...` | Engram table quantization helper. |
| `quantize-tensor ...` | Single-tensor quantization helper. |
| `hessian-accumulate ...` | Streaming activation Hessian accumulation. |
| `inspect <path>` | Read checkpoint metadata and validate structure. |
| `verify-model ...` | Structural and numerical verification of a quantized checkpoint. |
| `dequant-model <quant.safetensors> <out_dir>` | Dequantize a quantized checkpoint for inspection/dense evaluation. |
| `encode-row <path> <tensor> [row] [col]` | Inspect single-row encoding behavior. |
| `bench` | Microbenchmark entrypoint. |
| `selftest` | Run built-in CLI self-tests. |
| `mcp` | Run the Model Context Protocol server (`bin/hi2-mcp`; see [mcp.md](mcp.md)). |

## Build & invoke

```bash
make zig
export PATH="$PWD/bin:$PATH"
hi2 --help
```

## HI2 v6.2 production workflow

1. **Optional per-expert width plan** (MoE models):

```bash
hi2 expert-plan --scores scores.json --target-bpw 2.8 --route-cap 2.95
```

2. **PTQ encode** (positional `<src_st> <src_cfg> <out_st> <out_cfg>`):

```bash
hi2 quantize-model \
  MODEL MODEL/config.json \
  OUT_PTQ OUT_PTQ/config.json \
  --format v6.2 --target-bpw 2.8 --qad 0 --allow-nonproduction
```

3. **Layer-wise QAD** (mandatory for production quality):

```bash
# DeepSeek-V4.1 (bounded FrozenPrefixCache, #165)
hi2 qad-dsv41 OUT_PTQ calib.txt OUT_QAD \
  --teacher MODEL --steps 200 --report OUT_QAD/qad.json

# Mistral-5-Nano (Option C4 2.625 bpw / HIX2VHB1 / MTP, #164)
hi2 qad-mistral5 OUT_PTQ calib.txt OUT_QAD \
  --steps 200 --seq-len 1024 --eval-seqs 8
```

4. **Verify:**

```bash
hi2 verify-model ...
```

Key QAD flags verified against `qad_dsv41_run.zig` / `qad_mistral5_run.zig`:

- `--teacher DIR` (`qad-dsv41`): unquantized source checkpoint for clean teacher targets.
- `--max-windows N` (`qad-dsv41`): cap calibration windows (default with `--teacher`: `<= 180` / `32 GiB`).
- `--max-layers N` (`qad-dsv41`): cap decoder layers processed (useful for 1-layer preflight).
- `--steps N`: layer-wise QAD optimizer steps (default: `200`).
- `--full-corpus`: cover every training window for `--epochs N` (overrides `--steps`).
- `--seq-len N` / `--eval-seqs N` (`qad-mistral5`): calibration window length (default: `1024`) and held-out eval windows (default: `8`).

See [dsv41-2p75-production.md](dsv41-2p75-production.md),
[dsv41-2p75-parallel.md](dsv41-2p75-parallel.md), and [qad.md](qad.md) for
model-specific recipes and calibration floors (`>= 65,536` dense /
`>= 524,288` MoE tokens for QAD).

## FITQ 2.0 (`fitq2-convert`, `#169`)

Converts BF16/F16/F32 dense and fused 3-D MoE Hugging Face checkpoints into
sharded, aligned **FITQ 2.0** checkpoints (compatible with
[`BlivionIaG/hix2`](https://github.com/BlivionIaG/hix2)):

```bash
hi2 fitq2-convert \
  --input MODEL \
  --output OUT_FITQ2 \
  --code fq4 \
  --expert-code fq2 \
  --hin HIN_DIR \
  --hout HOUT_DIR \
  --rot-in 128 \
  --shard-gb 4 \
  --heal --heal-steps 2
```

All flags verified against `zig/tools/quantizer/fitq2_convert.zig`:

| Flag | Default | Description |
| --- | --- | --- |
| `--input <dir>` | required | Source Hugging Face safetensors directory |
| `--output <dir>` | required | Destination directory (refuses non-empty dirs unless `--allow-overwrite`) |
| `--code <fq0p5..fq6>` | `fq4` | Default packed trellis code |
| `--expert-code <fq..>` | unset | Override code for fused 3-D MoE routed experts |
| `--attn-code <fq..>` | unset | Override code for attention projections |
| `--budget-bpw <float>` | unset | Sensitivity-weighted mixed-precision target bpw (includes 2-D linears and 3-D fused experts) |
| `--hout <dir>` | unset | Output Hessian dir (`.pt` ZIP or `H2HT` `.bin`; honored for dense and fused MoE experts) |
| `--hin <dir>` | unset | Optional input Hessian dir (`H2HT` `.bin` or `.pt`; layer-scoped eviction + dead-channel masking) |
| `--rot-in <pow2\|0\|1>` | `128` | Input Hadamard block size (`0` = largest power-of-2 divisor up to `16384`) |
| `--rot-out <pow2\|1>` | `1` | Output Hadamard block size (max `128`) |
| `--starts <1\|2\|4>` | `1` | Cyclic multi-start count |
| `--keep <N>` | `0` | Beam width override (`0` = per-code default) |
| `--effort <1x\|fast>` | `1x` | Effort preset |
| `--damp <f64>` / `--damp-out <f64>` | `0.01` | Relative input / output Hessian damping |
| `--shard-gb <f64>` | `4` | Streaming shard size ceiling in GiB (`0` = single shard) |
| `--heal` / `--heal-steps <N>` | off / `2` | Enable `+0 B` native FP32 `s_row` healing pass |
| `--no-metal` | off | Force CPU reference backend |
| `--msl <path>` | auto | Explicit path to `fitq2_quantize.metal` |
| `--seed <u64>` | `0` | RHT sign seed |
| `--snapshot <2.0\|2.0-dev>` | `2.0` | Manifest snapshot tag |
| `--max-layers <N>` | all | Convert only layers `0..N-1` (smoke testing) |
| `--allow-overwrite` | off | Allow overwriting a non-empty output directory |

## HI2 v7.0 evaluation (`eval-v7`, `#166`)

Runs the normative **HI2 v7.0 (`HI2BLOB7`)** codec sweep, end-to-end eval, and
6-pillar verification harness (see [specs/hi2-v7.md](specs/hi2-v7.md)):

```bash
hi2 eval-v7 --mode sweep|e2e|dsv|all \
  --model MODEL --tok TOKENIZER --corpus CALIB_TXT \
  [--dsv-qad-dir DIR] [--rows N] [--train-windows N] [--eval-windows N] \
  [--seq-len N] [--lm-head-tokens N] [--e2e-cid N] \
  [--v7-damp F] [--v7-beam N] [--v7-scale-iters N]
```

## Spotlight adapter toolkit (`#168`)

Standalone zero-dependency Python toolkit under `tools/spotlight/` for
training, packaging, validating, generating model cards, and evaluating
`spotlight_head.safetensors` sidecar adapters for `hix2` (`POST /v1/spotlight`).
See [../tools/spotlight/README.md](../tools/spotlight/README.md).

## Target runtimes & qualification

- [`BlivionIaG/hix2`](https://github.com/BlivionIaG/hix2) — AMD RDNA1/2/3 and Apple Metal 4.
- [`vllm-rdna`](https://github.com/opengfx1030/vllm-rdna) — AMD RDNA2/3.

Structural validation and offline metrics do not qualify a served checkpoint;
verify inference directly against the target runtime.
