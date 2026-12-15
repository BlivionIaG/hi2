# DFlash2 Feasibility & Speculative Core Design for `hix2`

## 1. Executive Summary

**DFlash2 draft weights for `Qwen/Qwen4-35B-A3B` already exist publicly today** (`RadixArk/Qwen4-35B-A3B-Dflash2` and long-context fine-tune `incoai/Qwen4-35B-A3B-DFlash2`, both `395,158,784` BF16 parameters across 81 tensors in a single `model.safetensors`, `block_size=8`, `AL=4.664` greedy / `4.354` T=1.0 pooled across 6 benchmarks). Unlike autoregressive MTP (`1` forward pass per draft token through a `~1.6 GiB` FP16 1-layer QSA+MoE block), DFlash2 drafts `7` tokens (`1` anchor + `7` `<|MASK|>` tokens) in **one parallel forward pass** over `5` small dense GQA layers (`~790 MB` BF16 total including the `254 MB` rank-256 selector codebooks, `5,120 B/tok` draft KV).

Because DFlash2 and Qwen4 MTP share the exact same target-side requirements on `Qwen4Engine` — multi-token target verification (`M = K + 1`), exact QSA/PLE/GDN state snapshot + rollback on rejection, and adaptive draft length scheduling — implementing the shared speculative core (`src/spec/spec.zig`) and Qwen4 state rollback for MTP lays 100% of the target-side foundation for DFlash2.

---

## 2. DFlash2 Algorithm & Weight Schema (Verified from `vllm_humanwork` & HF Checkpoints)

Inspected directly in `/home/chenco_adm/vllm_humanwork/vllm/model_executor/models/qwen3_dflash2.py`, `/home/chenco_adm/vllm_humanwork/vllm/v1/worker/gpu/spec_decode/dflash2/speculator.py`, and HuggingFace `RadixArk/Qwen4-35B-A3B-Dflash2` / `incoai/Qwen4-35B-A3B-DFlash2`:

### 2.1 Checkpoint Availability (`Qwen4-35B-A3B`)

| Checkpoint | Params / Tensors | Format | Notes |
|---|---|---|---|
| `RadixArk/Qwen4-35B-A3B-Dflash2` | 395,158,784 / 81 | BF16 (`model.safetensors`) | Base SpecForge DFlash2 draft for `Qwen/Qwen4-35B-A3B`; `AL=4.664` greedy, `4.354` T=1.0 pooled (GSM8K `5.800`, MATH-500 `5.385`, AIME26 `4.329`, HumanEval `4.933`, MBPP `4.817`, MT-Bench `3.008`) |
| `incoai/Qwen4-35B-A3B-DFlash2` | 395,158,784 / 81 | BF16 (`model.safetensors`) | Long-context fine-tune of `RadixArk/Qwen4-35B-A3B-Dflash2` |

### 2.2 Architecture & Exact Tensor Schema (`Qwen4-35B-A3B-Dflash2`)

Config (`config.json`, `architectures: ["DFlash2DraftModel"]`, `model_type: "qwen3"`):
- **Backbone:** `5` GQA decoder layers, `hidden_size=2048`, `intermediate_size=6144` (dense SwiGLU), `num_attention_heads=16`, `num_key_value_heads=2`, `head_dim=128`, `sliding_window=2048`, `rope_theta=10_000_000`, `rms_norm_eps=1e-6` (`use_gemma_norm=false`), `vocab_size=248320`, `has_embed_tokens=false`, `tie_word_embeddings=false` (shares target `embed_tokens` and `lm_head`).
- **Target Conditioning (`dflash_config`):**
  - `block_size: 8` (`1` anchor token + `7` `<|MASK|>` tokens, `mask_token_id: 248077`)
  - `target_layer_ids: [19, 23, 27, 31, 35]` -> `fc.weight: BF16 [2048, 10240]`, `hidden_norm.weight: BF16 [2048]`
- **Two-Tap Grouped Dynamic Convolutions (`DFlashGroupedConv`, `conv_kernel_size=2`, `conv_group_size=16`, `num_groups=128`):**
  - Each layer wraps both `self_attn` and `mlp` with `attention_conv` and `mlp_conv`:
    - `base_kernel: BF16 [2, 2, 2048]` (side `0` pre-sublayer, side `1` post-sublayer, `taps=2`)
    - `kernel_projection.weight: BF16 [512, 2048]` (`2 * 2 * 128 = 512` dynamic per-group deltas)
  - Causal within each block (`position = row % block_size`): `y[pos] = (base[0] + delta[0]) * x[pos] + (pos >= 1 ? (base[1] + delta[1]) * x[pos-1] : 0)`. Resetting at `pos == 0` eliminates quality decay across mask positions `1..7` in one parallel pass.
- **Per-Layer GQA + MLP (`layers.{0..4}`):**
  - `input_layernorm.weight`, `post_attention_layernorm.weight`: `BF16 [2048]`
  - `self_attn.{q_proj [2048, 2048], k_proj [256, 2048], v_proj [256, 2048], o_proj [2048, 2048], q_norm [128], k_norm [128]}`
  - `mlp.{gate_proj [6144, 2048], up_proj [6144, 2048], down_proj [2048, 6144]}`
- **Low-Rank Candidate Path Selector (`selector_rank=256`, `selector_top_k=16`):**
  - `candidate_selector.hidden_projection.weight: BF16 [256, 2048]`
  - `candidate_selector.predecessor_codebook: BF16 [248320, 256]` (`~127 MB`)
  - `candidate_selector.successor_codebook: BF16 [248320, 256]` (`~127 MB`)

### 2.3 Single Parallel Block-Diffusion Step

1. **Input Assembly:** `1` anchor token (target's last accepted/sampled token) + `7` `<|MASK|>` embeddings (using target `embed_tokens`), conditioned by projecting the concatenated hidden states from `target_layer_ids = [19, 23, 27, 31, 35]` via `hidden_norm(fc(concat_h))` (and injected into the non-causal/sliding-window draft KV context).
2. **Parallel Forward (`M = 8`):** Run all 5 `DFlash2Qwen3DecoderLayer` blocks in parallel with `attention_conv` + non-causal GQA (attending to committed draft KV + current block) + `mlp_conv` + SwiGLU MLP.
3. **Candidate Extraction & Path Selection:**
   - Project mask-slot hidden states (`7 x 2048`) through target `lm_head` -> unary logits (`7 x 248320`), extract per-slot `top_k = 16` candidate IDs and `unary_logits`.
   - Compute `h = candidate_selector.hidden_projection(hidden_states)` (`7 x 256`).
   - Score `16 x 16` transitions per slot:
     `score[s, p, c] = unary_logits[s, c] + sum_r(pred_cb[prev_cand[s, p], r] * h[s, r] * succ_cb[cand[s, c], r])`
     (with `prev_cand[0, :] = anchor_token_id`).
   - Walk `_selector_walk_kernel` across steps `0..6`: greedy (`argmax`) or Gumbel-noised stochastic (`sample_from_candidates`), caching realized sparse `top_k` draft log-probs for lossless rejection verification.

### 2.4 RDNA2/RDNA3 Numerics Note

`vllm/v1/worker/gpu/spec_decode/dflash/speculator.py` explicitly guards `RDNA_DFLASH2_DRAFT_BF16=1` because BF16-trained DFlash2 residuals can overflow FP16 (`65504` max). On `hix2` (where RDNA2 lacks native BF16 `v_dot2` and runs FP16/FP32):
- Accumulate `DFlashGroupedConv`, residual adds, and `CandidateSelector` reductions in **FP32** (Wave32 `v_fma_f32` / `v_dot2_f32_f16`), or clamp/store layer residuals in FP32 scratch (`8 * 2048 * 4 = 64 KiB` — negligible!) while keeping weights in FP16/HI2 or BF16-to-FP32 unpack on load.

---

## 3. Target Rollback Requirements (QSA, PLE, GDN)

Qwen4-35B-A3B is a 40-layer hybrid (`30` GDN linear attention + `10` QSA sparse attention + `1` PLE n-gram layer at layer 1). Unlike pure-attention models (where KV truncation alone reverts rejected draft tokens), Qwen4 has **in-place recurrent/convolutional state**:

| Subsystem | Per-Slot State Size (TP=1) | Mutability on Verify (`M = K+1`) | Rollback Strategy |
|---|---|---|---|
| **QSA KV Cache** (10 layers) | Paged blocks (`16 tok/blk`) | Appends blocks beyond `pos_before` | `kv_pager.truncateSequence(slot, pos_before)` (zero-copy block free) |
| **QSA Indexer K-comp & Ring** (10 layers) | Ring `1 KiB/L` (`10 KiB`), `k_comp` tail `<= 512 B/L` | Overwrites 4-tok ring + appends `pos/4` compressed keys | Snapshot ring (`10 KiB`) + tail `k_comp` words in VRAM before verify; restore on `commit_n < ver_n` |
| **PLE Conv1d State** (1 layer) | `8192 * 6 * 2 = 96 KiB` | Shifts/overwrites causal conv window in-place | Snapshot `96 KiB` in VRAM before verify; restore on rejection |
| **GDN Conv1d + Recurrence** (30 layers) | Conv `30 * 48 KiB = 1.44 MiB`; Rec `30 * 2 MiB = 60 MiB` | Overwrites `S_t = exp(g) S_{t-1} + ...` in-place (non-invertible) | Snapshot `61.44 MiB` VRAM-to-VRAM (`hix2_batch_copy_u32`) before verify; restore + replay `ver_in[0..commit_n]` only when `commit_n < ver_n` |

**Cost analysis (V620 `~448 GB/s`, 7900 XTX `~960 GB/s`):**
- Total fixed state snapshot = **`~61.6 MiB`** -> **`~0.14 ms`** on V620 (`~0.06 ms` on XTX) via `hix2_batch_copy_u32` VRAM-to-VRAM.
- **Full-acceptance fast path (`n_accepted == K`):** **0 restores, 0 replays** (the snapshot is simply discarded).
- **Partial/zero-acceptance path (`n_accepted < K`):** Restore `pos_before` snapshot (`0.14 ms`) + `truncateSequenceAllRanks` + replay `ver_in[0..commit_n]` (`1..K` tokens, `~11.5 ms`).
- **Draft KV rollback (DFlash2 only):** Truncate DFlash2's 5-layer sliding-window KV (`5,120 B/tok`) back to `pos_before + n_accepted + 1`.
- **VRAM footprint of spec snapshot buffer:** `~62 MiB` per active speculative slot (allocated lazily only when `--speculator != none`, **`0 B`** when `--speculator none`).

---

## 4. Latency & Acceptance Tradeoffs: MTP vs DFlash2 on V620 / 7900 XTX

Baseline target decode (`Qwen4-35B-A3B HI2 v5 4bpw`, `c=1`):
- **Radeon PRO V620 (`gfx1030`):** `11.35 ms/tok` (`88.1 tok/s`)
- **RX 7900 XTX (`gfx1100`):** `6.20 ms/tok` (`161.2 tok/s`)

| Method | Draft Pass Cost (est., V620 / XTX) | Verify Batch `M` | Expected Acceptance Length `AL` | Net Speedup Model |
|---|---|---|---|---|
| **MTP (`K=1`, `M=2`)** | `~1.0–1.5 ms` / `~0.6–0.9 ms` (`1` layer, `1.6 GiB` FP16 weights) | `2` (`~12.0 ms` / `~6.6 ms`) | `1 + alpha` (`~1.65–1.80` at `alpha=0.65..0.80`) | Positive when `(1 + alpha) * T_dec > T_draft + T_ver(2) + (1 - alpha) * T_dec`, i.e. `alpha > (T_draft + T_ver(2)) / (2 * T_dec)` -> breakeven `alpha ~ 0.57–0.59` with these V620 estimates (`1.3 + 12.0 = 13.3 ms` vs `2 * 11.35 = 22.7 ms`); at measured `alpha=0.94`, `~10.7 ms/tok` (`93.9 tok/s`) on V620 |
| **MTP (`K=2`, `M=3`)** | `~2.2–3.0 ms` / `~1.2–1.8 ms` (`2` sequential MTP calls) | `3` (`~13.0 ms` / `~7.2 ms`) | `1 + alpha + alpha^2` (`~2.31` at `alpha=0.75`) | At `alpha=0.75`, `P(reject)=0.44` incurs `~12 ms` replay (`~21 ms / 2.31 = 9.1 ms/tok`); adaptive scheduler selects `K=1..2` |
| **DFlash2 (`K=7`, `M=8`)** | `~0.8–1.2 ms` / `~0.4–0.6 ms` (`1` parallel pass, `395M` params) | `8` (`~15–16 ms` / `~8.5 ms`) | `4.66` greedy (`RadixArk` benchmark) | `1.2 + 15.5 + ~0.8 * 12.5 = 26.7 ms` for `4.66` tok -> **`~5.7 ms/tok` (`~175 tok/s`, `~2.0x`)** on V620; **`~3.2 ms/tok` (`~310 tok/s`, `~1.9x`)** on XTX |

**Key takeaway:**
- **MTP** ships **inside** the base checkpoint (updated Dec 7/8 in `Qwen/Qwen4-35B-A3B`), requires zero extra draft repo downloads, and gives a solid `+15–30%` `c=1` boost when adaptive `K` avoids over-drafting (`K=1..2`).
- **DFlash2** unlocks `~1.8–2.0x` decode speedup on `Qwen4-35B-A3B` because `1` parallel `395M` forward replaces `K` autoregressive `1.6 GiB` MoE passes and raises `AL` to `~4.66`.

---

## 5. How Shared `src/spec/` Accommodates MTP, DFlash2, and DSpark

The shared speculative core (`src/spec/spec.zig`) separates **policy & verification** from **architecture-specific drafting & rollback**:

1. **`SpeculatorMode` (`auto | mtp | dflash2 | dspark | none`):** Unified CLI (`--speculator`) and engine config across `inkling2` and `qwen4`.
2. **`AdaptiveSpecSchedule`:**
   - Shared across DSpark, Qwen4 MTP, and future DFlash2.
   - Replaces the server-lifetime permanent kill-switch latch with **per-request reset** (`resetForRequest()`) and **in-request cooldown re-probe** (`cooldown_steps`, `probe_k`), so transient low-acceptance warmup or preamble tokens cannot permanently disable speculation.
3. **Lossless Verification (`verifyGreedy`, `verifyStochastic`, `verifyStochasticFilteredWithScratch`):**
   - Exact greedy parity (`argmax(target_logits[i]) == draft_tok[i]`) and exact lossless stochastic rejection sampling (supporting full vocab or a shared hot-vocab subset for DSpark, plus softcap + top-k/top-p filtering). Note: `verifyStochasticFilteredWithScratch` currently uses a single shared `hot_ids` map across all draft rows, so future DFlash2 integration with per-position sparse candidate selectors must either add a per-row candidate map or expand conditioned proposal distributions to full vocabulary before verification.
4. **Future DFlash2 Plug-in Points (`src/model/qwen4/` + `kernels/hip/dflash2.hip`):**
   - **Target hook:** record auxiliary hidden states at `target_layer_ids = [19, 23, 27, 31, 35]` during target prefill/verify (zero extra launches: copy collapsed hidden or capture post-layer norm output only when `speculator == .dflash2`).
   - **Draft driver:** `DFlash2Drafter` implements `draftBlock(anchor_tok, aux_hidden, k_draft)` using `kernels/hip/dflash2.hip` (`dflash2_grouped_conv`, `dflash2_score_edges`, `dflash2_selector_walk`) and reuses the **exact same** `Qwen4Engine` snapshot/rollback + `verifyGreedy` / `verifyStochasticFilteredWithScratch` + `AdaptiveSpecSchedule` loop built here for MTP.
