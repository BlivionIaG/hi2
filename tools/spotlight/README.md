# Spotlight Adapter Toolkit (`tools/spotlight/`)

Canonical, model-agnostic tooling to calibrate, train, package, validate, evaluate, and publish **Spotlight** sidecar adapters (`spotlight_head.safetensors`) for `hix2` (`POST /v1/spotlight`).

Repo separation: **`hi2`** owns quantization and Spotlight adapter preparation (`tools/spotlight/`); **`hix2`** owns the inference server runtime.

**Zero third-party Python dependencies** are required for `--dry-run`, `--backend hix2-serve`, dataset loading (`git`, JSONL, `corpus_v7_manifest.json`), head calibration & temperature/bias fitting, bundle validation, model-card rendering, and live evaluation. `numpy` / `torch` / `transformers` / `huggingface_hub` / `safetensors` are strictly optional and lazily imported only inside `--backend hf-torch`.

## Toolkit Layout

| Module | Role |
|---|---|
| `datasets.py` | Shared unified-diff parser (deletion-first localization, pure additions, graded neighbors), chronological multi-file-grouped git extractor with shuffled distractors, JSONL loader, and `tools/calib/corpus_v7_manifest.json` 15-domain loader (strict per-category eval tail holdout + secret redaction reuse). |
| `model_card.py` | Dynamic architecture derivation from HF `config.json` (`derive_arch_from_hf_config`) and live `/v1/spotlight` probe (`probe_arch_from_hix2_serve`), fallback profiles for all 6 model families, stdlib F32 `.safetensors` writer/reader, HF-ready Model Card renderer, and strict bundle validator (`per_head_calibrated`, shapes, SHA-256, finite positive `head_temps`, YAML frontmatter). |
| `calibrate_heads.py` | Multi-depth NIAH retrieval-head ranking (`per_head: true` with auto-discovered `bypass_layer`), optional `--zstd` transport, Stencil roundtrip verification, pure-Python Platt `(logit_scale, logit_bias)` & per-head `head_temps` fitting, and direct `--export-bundle` output to `adapters/<slug>/`. |
| `train_adapter.py` | Universal trainer supporting `--backend hix2-serve` (zero-BF16, sidecar bypass, pooled feature caching) and `--backend hf-torch` (`LFM3-Omni` text-only weight stripping, Q/K-only LoRA on global layers, Option A teacher distillation, Q/K `.pt` cache, differentiable `head_inv_temps`), composite hard/soft BCE + sharpened ListNet KL loss, optional `--fit-calibration`, and HF bundle export. |
| `eval_spotlight.py` | Live wire conformance (`GET 204`, `OPTIONS` CORS, identity + `zstd` POST, 1q/32q, `Stencil-Cost-Usd: 0`, `--concurrent-chat-check`), held-out SWE + `corpus_v7` localization metrics, and multi-depth NIAH with `/v1/models` `max_model_len` auto-cap. |
| `test_spotlight_toolkit.py` | Pure-stdlib unit and mock-server integration test suite covering all modules and all 6 model families. |

## Supported Model Families (Dynamic Config / Probe Resolution)

Architecture shapes are always resolved dynamically in priority order:
1. Explicit CLI overrides (`--n-global-layers`, `--n-q-heads`, `--global-layers`, `--model-family`)
2. `--config-json` or local `--base-model/config.json` via `model_card.derive_arch_from_hf_config(...)`
3. Live `hix2 serve` probe (`GET /v1/models` + `POST /v1/spotlight` `per_head: true`)
4. Compact fallback presets in `model_card.MODEL_ARCH_PRESETS`:

| Family | Attention Schedule | Default Shape (`[n_global, n_q]`) | Total Heads |
|---|---|---:|---:|
| `qwen4` | Hybrid QSA (`full_attention_interval=4`) | `[10, 16]` | 160 |
| `lfm3` | Hybrid conv / sliding / full (`layer_types`) | `[6, 16]` | 96 |
| `inkling2` | Looped 24->48 visits (`n_layers_per_attn_res_block=6`) | `[8, 24]` | 192 |
| `muse_glimmer` | Hybrid SWA-2048 / Global-NoPE (`full_attention_interval=4`) | `[13, 32]` | 416 |
| `mistral5` | Hybrid GDP / DSA (`layer_pattern` `*` markers) | `[8, 16]` | 128 |
| `deepseek41` | Sparse MLA (`kv_lora_rank`, config-derived) | `[50, 64]` | 3200 |

## Per-Adapter Subfolder Convention

```text
adapters/<model-slug>-spotlight-v1/
  spotlight_head.safetensors   # Canonical little-endian F32 sidecar weights
  adapter_config.json          # Schema version, shapes, provenance, SHA-256, calibration flags
  eval_report.json             # Held-out SWE / corpus_v7 / NIAH / calibration / wire report
  README.md                    # HuggingFace-ready Model Card with YAML frontmatter
```

## 1. Calibrate Retrieval Heads & Fit Temperatures (`calibrate_heads.py`)

```bash
python3 tools/spotlight/calibrate_heads.py \
  --url http://127.0.0.1:8000 \
  --model Qwen/Qwen4-35B-A3B \
  --lines 120 --depths 0.1,0.3,0.5,0.7,0.9 \
  --top-k-heads 8 \
  --zstd --verify-stencil \
  --export-bundle --out-root adapters \
  --out adapters/qwen4-35b-a3b-spotlight-v1/spotlight_heads.json
```

Pass `--calib-dir <dir>` (with optional `--corpus-manifest`, `--corpus-public-only`, `--corpus-categories`) to build multi-domain background probes from `tools/calib/corpus_v7_manifest.json`.

## 2. Train & Package an Adapter (`train_adapter.py`)

### Zero-BF16 Mode (`--backend hix2-serve`)

```bash
python3 tools/spotlight/train_adapter.py \
  --backend hix2-serve \
  --url http://127.0.0.1:8000 \
  --base-model Qwen/Qwen4-35B-A3B \
  --from-git-repo /path/to/repo \
  --calib-dir /path/to/dsv41-calib --corpus-public-only \
  --cache-features adapters/qwen4_feats.jsonl \
  --loss-mode listnet --alpha 0.5 --beta-rank 0.35 \
  --fit-calibration \
  --out-root adapters
```

### PyTorch Backbone Mode (`--backend hf-torch`)

```bash
python3 tools/spotlight/train_adapter.py \
  --backend hf-torch \
  --base-model LiquidAI/LFM3-Omni-2B \
  --from-git-repo /path/to/repo \
  --lora-rank 0 \
  --cache-qk adapters/lfm3_qk.pt \
  --option-a-url http://127.0.0.1:8000 \
  --out-root adapters
```

### Offline Dry-Run

```bash
python3 tools/spotlight/train_adapter.py \
  --dry-run \
  --base-model Qwen/Qwen4-35B-A3B \
  --out-root adapters
```

## 3. Evaluate Live Endpoints (`eval_spotlight.py`)

```bash
python3 tools/spotlight/eval_spotlight.py \
  --base-url http://127.0.0.1:8000 \
  --adapter-url http://127.0.0.1:8001 \
  --from-git-repo /path/to/repo \
  --calib-dir /path/to/dsv41-calib --corpus-public-only \
  --niah-lengths 4096,16384,65536 \
  --concurrent-chat-check \
  --update-model-card adapters/qwen4-35b-a3b-spotlight-v1
```

## 4. Validate & Render Model Cards (`model_card.py`)

```bash
python3 tools/spotlight/model_card.py validate adapters/qwen4-35b-a3b-spotlight-v1
python3 tools/spotlight/model_card.py render adapters/qwen4-35b-a3b-spotlight-v1
```

## 5. Run Tests (Zero Third-Party Deps)

```bash
python3 -m unittest discover -s tools/spotlight -p 'test_*.py' -v
python3 -m py_compile tools/spotlight/*.py
```

## Superseded Legacy Scripts in `hix2/tools/`

This toolkit fully consolidates and supersedes the 6 stranded scripts in `hix2/tools/`:
`calibrate_spotlight_heads.py`, `spotlight_dataset.py`, `train_spotlight_lfm3.py`,
`train_spotlight_qwen4.py`, `test_train_spotlight_lfm3.py`, and `test_train_spotlight_qwen4.py`.
