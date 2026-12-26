# Spotlight Adapter Toolkit (`tools/spotlight/`)

Standardized tooling to train, package, validate, evaluate, and publish **Spotlight** sidecar adapters (`spotlight_head.safetensors`) for `hix2` (`POST /v1/spotlight`).

Zero third-party Python dependencies are required for `--dry-run`, `--backend hix2-serve`, bundle validation, model-card rendering, and live evaluation. `numpy` / `torch` / `transformers` are optional and lazily imported only when `--backend hf-torch` is requested.

## Per-Adapter Subfolder Convention

Every adapter lives in its own collision-free subfolder under `adapters/` (gitignored):

```text
adapters/<adapter-slug>/
  spotlight_head.safetensors   # Canonical little-endian F32 sidecar weights
  adapter_config.json          # Schema version, shapes, provenance, SHA-256, UTC timestamp
  eval_report.json             # Optional held-out SWE + NIAH + wire conformance report
  README.md                    # HuggingFace-ready Model Card with YAML frontmatter
```

Recommended naming (auto-slugged by `--base-model` + `--version` when `--adapter-name` is omitted):

- `adapters/qwen4-35b-a3b-spotlight-v1/` (`[10, 16]`, 160 heads)
- `adapters/lfm3-omni-2b-spotlight-v1/` (`[6, 16]`, 96 heads)
- `adapters/lfm3-1.7b-spotlight-v1/` (`[6, 16]`, 96 heads)

## 1. Train & Package an Adapter (`train_adapter.py`)

### Zero-BF16 Mode (`--backend hix2-serve`)

Extracts exact per-head `[n_global_layers, n_q_heads]` attention scores directly from any running `hix2 serve` instance via `POST /v1/spotlight` (`per_head: true`, matching the exact quantized checkpoint being served):

```bash
python3 tools/spotlight/train_adapter.py \
  --backend hix2-serve \
  --url http://127.0.0.1:8000 \
  --base-model Qwen/Qwen4-35B-A3B \
  --from-git-repo /path/to/repo1 \
  --from-git-repo /path/to/repo2 \
  --out-root adapters
```

### PyTorch Backbone Mode (`--backend hf-torch`)

Optional `mps` / `cuda` / `cpu` backbone training with learned per-head softmax temperatures (`head_temps`):

```bash
python3 tools/spotlight/train_adapter.py \
  --backend hf-torch \
  --base-model LiquidAI/LFM3-Omni-2B \
  --from-git-repo /path/to/repo \
  --out-root adapters
```

### Offline Dry-Run

```bash
python3 tools/spotlight/train_adapter.py \
  --dry-run \
  --base-model Qwen/Qwen4-35B-A3B \
  --n-global-layers 10 --n-q-heads 16 \
  --out-root adapters
```

Data splits from `--from-git-repo` are strictly chronological (oldest commits train, newest held out for eval -> zero future leakage) and shuffle distractor file blocks uniformly across start/middle/end positions.

## 2. Evaluate Live Endpoints (`eval_spotlight.py`)

Runs:

1. **Wire & concurrency conformance:** `GET /v1/spotlight` (`204`), `OPTIONS /v1/spotlight` CORS (`content-encoding`, `anthropic-version`, `anthropic-beta`, `x-api-key`), identity & `zstd` `POST /v1/spotlight`, 1-probe & 32-probe multi-question requests, `Stencil-Cost-Usd: 0`, finite `[0.0, 1.0]` scores, and optional `--concurrent-chat-check` against streaming `/v1/chat/completions`.
2. **Held-out SWE localization:** `hit@1`, `hit@3`, `hit@5`, `mrr@10`, `ndcg@10`, `macro_auroc`, `ece`, `tokens_saved@95%_recall`, `tokens_saved@99%_recall`, latency `p50`/`p95`.
3. **Multi-depth NIAH:** varied technical corpus with unique nonce needles across `--niah-lengths` (auto-capped to `/v1/models` `max_model_len` unless `--force-niah-lengths`), reporting needle rank `#1` rate, needle-vs-p95 contrast, calibrated margin, and `tok/s`.

```bash
python3 tools/spotlight/eval_spotlight.py \
  --base-url http://127.0.0.1:8000 \
  --adapter-url http://127.0.0.1:8001 \
  --from-git-repo /path/to/repo \
  --niah-lengths 4096,16384,65536 \
  --concurrent-chat-check \
  --update-model-card adapters/qwen4-35b-a3b-spotlight-v1
```

## 3. Validate & Upload to HuggingFace (`model_card.py`)

Validate any bundle before publishing:

```bash
python3 tools/spotlight/model_card.py validate adapters/qwen4-35b-a3b-spotlight-v1
```

Upload each adapter subfolder to its own HuggingFace model repository:

```bash
huggingface-cli upload <org>/qwen4-35b-a3b-spotlight-v1 \
  adapters/qwen4-35b-a3b-spotlight-v1 . --repo-type model
```

Serve directly with `hix2`:

```bash
hix2 serve Qwen/Qwen4-35B-A3B \
  --spotlight-head adapters/qwen4-35b-a3b-spotlight-v1 \
  --host 127.0.0.1 --port 8001
```

## 4. Run Tests

```bash
python3 tools/spotlight/test_spotlight_toolkit.py
python3 -m py_compile tools/spotlight/*.py
```
