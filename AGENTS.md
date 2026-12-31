# Agent Instructions — `hi2` Quantizer

Operational rules for contributors and coding agents working on `hi2` (`HI2 v7`, `HI4 v2`, and `hi2-zig`). See [`CONTRIBUTING.md`](./CONTRIBUTING.md) for the contributor workflow, quality gates, and Hugging Face packaging checklist.

## Production Invariants

1. **Layer-Wise Real-Text QAD Is Mandatory (No `--final-kl`, No Synthetic Text):**
   - Production checkpoints run **layer-wise real-text QAD** over every quantized matrix via `hi2-zig` (`qad-dsv41`, `qad-glimmer`, `qad-qwen4`, `qad-mistral5`, `qad-inkling2`, or `qad-model` — matching the external/legacy `hi2-v6` Python reference `hi2/streaming_v6.py`, not in this repo).
   - **`--final-kl` is deprecated and NOT recommended.** Do not rely on it for production checkpoints.
   - `quantize-model --qad 1` is only `qadRefineRowScalesForCodec`, a closed-form row-scale polish for PTQ smoke tests — **never** an accepted production QAD.
   - Production order is PTQ first (`--qad 0 --allow-nonproduction`), then the matching `hi2-zig qad-<family>` command on the PTQ checkpoint.
   - There is **no PTQ-only exception** for `>= 3.0` bpw. High-codec layers use the low-LR (`<= 1e-4`) `scale_mult + norm` heal; low-codec layers use the full LR pass.
   - **Real tokenized text only:** Calibration MUST use real human/code/web/multilingual text — **never** generated tokens or synthetic activations — with a recorded provenance manifest and strict holdout separation from all evaluation prompts.
2. **Calibration Floors & Quality-First Defaults:**
   - MoE QAD requires `>= 524,288` tokens; dense requires `>= 262,144` tokens. `--allow-short-calib` is a research escape hatch, never production.
   - Default `qad-dsv41` settings: `200` steps/layer, batch `4`, held-out `8`, window `2048`, `lr_cb=1e-2`, RFS-Act `rfs_a=0.06`, and `default_qad_lr_v6(target_bpw)` (`5e-4` at `2.75` bpw). Do not lower these without an explicit decision and a recorded quality delta.
3. **Current Format & Rate Plans (`HI2 v7` + `HI4 v2` + `FITQ 2.0` + `hi2-zig`):**
   - Primary formats are **`HI2 v7`** (weight trellis/sdot4 codecs), **`HI4 v2`** (KV/activation formats), and **`FITQ 2.0`** export (`fitq2_convert.zig`), built and evaluated with **`hi2-zig`** (`zig/tools/quantizer`).
   - For DeepSeek-V4.1-Flash-1214 `2.75` body: routed experts use a **discovered per-expert distribution** (never a uniform encode by default; ladder `2.0, 2.5, 2.75, 3.0, 3.5, 4.0, 5.0` constraining routing-weighted bpw separately from mean bpw via `tools/dsv41/expert_distribution.py`); attention/MLA/indexer/compressor/shared expert use `plain8` (`cid=23`); embed/head/router/norms/hc/vision/aligner stay raw `BF16`; Engram deferred; MTP excluded unless explicitly requested.
   - On Mistral-5-Nano (`params.json` + `tekken.json`), `quantize-model` drops `*.qscale_weight` without scaling, splits `mtp_*` into `mtp.safetensors`, synthesizes HF `config.json`, and seeds Stage 2 `hi2-zig qad-mistral5`.
4. **Honest Receipts & Clean HF Artifacts:**
   - A QAD receipt MUST include the layer-wise `--report` JSON, full-vocab KL/PPL vs BF16, tensor coverage, codec IDs (`requires`), and downstream `hix2` `64K–262K` needle verification. Partial worker logs or `qad: true` alone are not receipts.
   - Published Hugging Face repos must **exclude** internal scratch files (`qad.json`, `qad_plan.json`) and ship a crisp, zero-fluff, evidence-backed model card.
5. **Hardware & Safety Hygiene:**
   - Never hardcode private IPs, SSH aliases, or personal paths in docs, code, or configs.
   - Multi-GPU KFD quantization (`--gpus ...`) filters nodes by target arch (e.g., `arch_filter = "gfx1030"`) so runs never touch co-hosted GPUs of another architecture.
   - Store remote run logs outside `/tmp`. Never run `pkill -f` with a pattern present in your own SSH command.
   - Do not edit reference Python implementations solely to make Zig parity tests pass.

## Build & Verification

```bash
cd zig/tools/quantizer
zig build
zig build test --summary all
./zig-out/bin/hi2-zig qad-dsv41 --help
./zig-out/bin/hi2-zig qad-glimmer --help
./zig-out/bin/hi2-zig qad-qwen4 --help
./zig-out/bin/hi2-zig qad-mistral5 --help
./zig-out/bin/hi2-zig qad-inkling2 --help
```

Supported host toolchains include **Apple Silicon (Metal 4 Viterbi/eval)**, **Linux AMD (`/dev/kfd` RDNA1/2/3)**, and **CPU SIMD**.

## Doc Sync, Deduplication & PR Style

- **Mandatory code deduplication (no copy-paste drift):** Never copy-paste kernels, headers, codecs, loaders, or host logic across models, arches, or `hi2`↔`hix2`. Reuse shared primitives (`hix2-kir`, shared Zig quant/eval/codec modules) and migrate touched duplicates instead of cloning.
- **Anti-drift (single source of truth):** Keep one canonical doc home per rule and cross-link instead of duplicating prose walls. Same-PR sync when changing QAD, recipes, or CLI flags: [`docs/architecture.md`](./docs/architecture.md), [`docs/qad.md`](./docs/qad.md), [`docs/dsv41-2p75-production.md`](./docs/dsv41-2p75-production.md), [`docs/dsv41-2p75-parallel.md`](./docs/dsv41-2p75-parallel.md), and update/close linked GitHub issues on merge.
- **PR style (no fluff, facts only):** Use [`.github/pull_request_template.md`](./.github/pull_request_template.md) — 2–3 sentence summary, optional `<= 78`-col ```` ```text ```` schematic, 1 short bullet per change with file paths, and strictly factual verification (mark skipped/unrun checks explicitly; raw logs inside `<details>`).
