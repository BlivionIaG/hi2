# Evaluation & Release Qualification

End-to-end qualification gate for publishing any **HI2 v6.2**, **HI2 v7.0** (`HI2BLOB7`), or **FITQ 2.0** quantized checkpoint and its Hugging Face model card. This document covers pre-release verification from bitstream audit through native serving and **OpenEvals Local LLM Leaderboard (`Index v0.3`)** reproduction.

For calibration/holdout corpus isolation, token budgets, offsets, and CLI metric definitions, see [`docs/evaluation.md`](docs/evaluation.md).

---

## 1. Pre-Release Quantization & Runtime Qualification (4 Stages)

Every release checkpoint must clear all four stages in order. Structural validation and dense numerical checks do **not** qualify a served checkpoint — native runtime qualification is mandatory.

### Stage 1: Structural, Bitstream & Artifact Audit

Run before loading the checkpoint on a serving engine:

```bash
hi2 inspect <path>                       # metadata & safetensors structure
hi2 verify-model <src_path> <quant_path> # structural & numerical verification
hi2 eval-v7 --mode sweep|e2e|dsv|all ... # HI2 v7.0 6-pillar verification (see docs/usage.md)
```

Confirm all of the following across `HI2 v6.2`, `HI2 v7.0`, and `FITQ 2.0` artifacts:

- **Tensor integrity:** zero corrupt or sentinel blocks (e.g., zero uninitialized `cid=2` trellis blocks in HI2 v7), bounded `scale_mult` values, and `0` `NaN`/`Inf` entries in norms, embeddings, router gates, and LM head.
- **Footprint breakdown:** record exact quantized vs FP16 vs host-resident byte counts and effective bits-per-weight (bpw).
- **Checksums & hygiene:** verify sidecar SHA-256 digests and strip internal QAD/distillation artifacts (e.g., `qad.json`) before uploading to Hugging Face.

### Stage 2: Independent Holdout Numerical Quality

Keep strict zero-overlap isolation between calibration/QAD data and final evaluation holdouts (see [`docs/evaluation.md#prepare-independent-data`](docs/evaluation.md#prepare-independent-data)).

Run dense holdout checks against the unquantized reference (and `hi2 eval-v7` for HI2 v7.0 checkpoints):

- **Core metrics:** Perplexity (**PPL**) and PPL ratio vs reference, logit KL divergence (**KLD**), **Top-1** token agreement, and **Expert Assignment Retention (EAR)** for MoE models.
- **Quantized KV-cache gate** (only when qualifying non-FP16 KV modes; non-lossless `< 60 dB` tiers remain opt-in only):
  - Near-lossless tiers (e.g., `hi2-8b` `lb12` with exact FP16 `k_pe` for MLA) must achieve **SQNR `>= 60 dB`** and **`KL <= 1e-4`**, verified by full-context needle recall.

### Stage 3: Native Runtime Qualification (`hix2`)

Structural validation and dense numerical checks do not qualify a served checkpoint. Qualify every release checkpoint directly on its target runtime (`hix2` or `vllm-rdna`).

**Context-length tiers (strict):**

| Tier | Policy |
| --- | --- |
| `< 64K` (e.g. `4096`) | Disallowed for headline claims |
| `64K` | Bare minimum (not recommended) |
| `128K` | Not production-ready |
| `200K` | Acceptable |
| `262K+` | Target |

**Required serving suite:**

- **Cold prefill & recall sweep:** cold `64K` / `128K` / `200K` / `262K+` prefill over realistic varied text with a unique per-run nonce (preventing prefix-cache reuse), plus exact needle-in-a-haystack verification through the highest tested tier.
- **Decode & concurrency suite:**
  - Sustained `c=1` `512`-token math and code decode.
  - `16K` and `64K` long-context decode (record both speculator-on and `--speculator none` when comparing across engines).
  - Concurrent `c=4` decode and mixed prefill+decode inter-token latency (**ITL**) guards.
- **Coherence & anti-loop battery:** `10/10` pass across math, code, tool calling, multi-turn reasoning, multilingual, and long-generation prompts — verifying clean stop/EOS handling, no repetition loops, and no leaked reasoning markup.
- **Clean-run & efficiency receipts:**
  - Loopback `127.0.0.1`, quiet window, profiling flags disabled on headline runs.
  - `kfd_evicted_ms_delta == 0` (zero KFD VRAM eviction delta).
  - `zero_rocm_maps=true` on pure-KFD HIP runs.
  - Achieved `GB/s` / `TOP/s` and `%` of live GPU hardware ceiling at stock/fixed power cap.

### Stage 4: Hugging Face Model Card Checklist

Before publishing or updating a model card:

- **Exact provenance:** upstream base model revision/SHA, exact `hi2` and `hix2` commit SHAs, format & quantization recipe (effective bpw, attention/shared/routed expert precision, QAD/healing flags).
- **Honest memory accounting:** explicit split between GPU VRAM weights, KV-cache footprint at `64K` / `200K` / `262K`, and any host-RAM-resident tensors (embeddings or offloaded experts).
- **Reproducible serving command:** copy-pasteable `hix2 serve` command (TP/PP topology, KV mode, context length, speculator) plus a basic OpenAI-compatible smoke check.
- **Verified results table:** numerical quality (PPL/KLD/Top-1/EAR), cold prefill & sustained decode (`tok/s`), needle recall, and agentic benchmark scores (`Index v0.3` when run), with hardware and power-cap disclosure. Zero extrapolated or invented figures.
- **Privacy & licensing:** no internal infrastructure references, no leftover calibration/scratch files, proper upstream license and attribution (link [`REFERENCES.md`](REFERENCES.md)).

---

## 2. OpenEvals Local LLM Leaderboard (`Index v0.3`)

To benchmark quantized checkpoints apples-to-apples against [`OpenEvals/local-llm-leaderboard`](https://huggingface.co/spaces/OpenEvals/local-llm-leaderboard), reproduce **Index v0.3** under the exact shared serving profile.

### Formula & Shared Serving Profile

```text
Index v0.3 = (DeepSWE + Terminal-Bench 2.1 + AutomationBench-300) / 3
```

| Setting | Value |
| --- | --- |
| Context length | `262,144` tokens |
| `max_tokens` | `32,768` |
| Reasoning effort | Top tier (`max` for DeepSeek-V4.1 / Mistral-5; `xhigh` for Qwen4 / Muse-Glimmer / Inkling-2) |
| Concurrency | `4` concurrent slots |
| Agent harness | Pi `1.10.0` |

### Benchmarks & How to Run

| Benchmark | Pinned Revision & Scope | Access / Sandbox | Command / Execution |
| --- | --- | --- | --- |
| **AutomationBench-300** | `zapier/AutomationBench @ 6d210543` (`300` tasks, MIT) | No Docker or HF gating | `evals/api/ab_pi.py --base-url http://127.0.0.1:8080/v1 --max-concurrent 4 --max-steps 50` |
| **Terminal-Bench 2.1** | `3e235df` (`88` scored tasks, `2.5×` timeout) | Local Docker (`harbor run` + `PiAgent`) or HF Jobs CPU sandboxes + outbound WebSocket relay (see `OpenEvals/local-llm-leaderboard`'s `docs/MLX.md`, zero GPU cost) | `harbor run` with `PiAgent` against `http://127.0.0.1:8080/v1` |
| **DeepSWE** | `6d6f134` (`113` tasks; fast `40`-task `set:index-40` screen) | One-time gated HF access request; same Docker or HF Jobs CPU sandbox setup | `harbor run` with `PiAgent` against `http://127.0.0.1:8080/v1` |

### `hix2 serve` Preflight Checklist

Verify all three items before launching a full `Index v0.3` run:

1. **Reasoning effort:** accepts `reasoning_effort` (`max` for DSv4.1 / Mistral-5; `xhigh` for Qwen4 / Glimmer / Inkling-2) and emits the exact model-card effort marker (`harbor_hf/reasoning_effort.py`).
2. **Reasoning history:** streams `reasoning_content` **and** preserves echoed prior assistant reasoning turns (`harbor_hf/reasoning_history.py` — dropping prior reasoning costs `~15 pts` on DeepSWE).
3. **Clean tool calling:** emits valid OpenAI `tools` / `tool_calls` payloads without raw markup leakage.

### Publishing & Leaderboard Eligibility

- **Apples-to-apples comparison:** compare exact `Index v0.3`, `speed.json` (`tok/s` median / p10 / p90 measured on `>= 256`-token Terminal-Bench 2.1 replies), and `262K` VRAM footprint directly against `OpenEvals/local-llm-leaderboard`'s `index.json`.
- **Safe publication only:** publish aggregate scores, pinned commit SHAs, serving command, and `health.json` only — **never** publish raw gated task prompts, trajectories, or transcripts.
- **Official Space policy:** `OpenEvals/local-llm-leaderboard` currently restricts official submissions to stock engines, so custom quantization formats (`HI2` / `FITQ 2.0`) are published as independent receipts in model cards and repository docs. Showing a clear, verified Pareto win at `262K` is also the strongest basis for opening a Discussion about a future custom-quant track.
