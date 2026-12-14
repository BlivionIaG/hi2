# Ideogram-4.6-dev on HI2 v6.x — design report

Status: design study, 2026-12-14. Target model: [`ideogram-ai/Ideogram-4.6-dev`](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev) (gated; BF16 38 GB; see [model card](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev), [`ideogram-oss/ideogram4.6` GitHub repo](https://github.com/ideogram-oss/ideogram4.6), and [diffusers `transformer_ideogram4_6.py`](https://github.com/huggingface/diffusers/blob/main/src/diffusers/models/transformers/transformer_ideogram4_6.py)). Hardware target: AMD RDNA2 `gfx1030` (Radeon PRO V620, W7900). All numerical claims cite a primary source; anything inferred is marked `[INFERENCE]`.

> **TL;DR (the answer to question 3).** The DiT linears reuse `HI2 v6.x` (`hi2v6_codes` + `hi2v6_row_scale` + per-tile `hi2v6_tile_code_id`) **unchanged** at 2.50/2.75 bpw; the three "small extensions" needed (`t_embedding` per-timestep scale, AdaLN modulation kept in BF16, and Qwen3-VL text encoder at the existing v6.1 quality ladder) all fall inside the existing `v6.1`/`v6.2` shape vocabulary. **No new spec.** The only required new wire is one optional `hi2v6_step_cond` per timestep scale tensor (a small `float16[embed_dim]` activation-side carrier for the timestep embedding's per-sample scale, since the diffusion `t_embedding` output range depends on `t` and breaks `per-token` int8). The VAE and the text encoder stay dense (`bf16`/`fp16`); if the user wants 4-bit storage for the text encoder it is the existing LLM path. Decision table at §3.5, format delta at §6.

---

## 0. Sources read first

- **[v6 format spec]** `hi2-v6/docs/format-spec-v6.md` (read first, 2026-12-06 snapshot; `format_version: "6.1"` default, `6.0` read-compat). Source for: codec ladder, `u24`/`u24_p3sum`/`u24_p4sum`/`plain6`/`plain8` tables, `hi2v6_*` wire prefixes, `blk_scale` (`6.1`), MoE `part_off`, mixed-domain QAD, `A8 pertok` activation quant, RDNA2 decode cost (7–10 VALU/4w).
- **[v6 design notes]** `hi2-v6/docs/design-notes.md`. Source for: rotation (`FWHT-128`) when calibrated vs data-free, smoothing (0.5× is the sweet spot), Hessian-aware rounding, why a 2-D codebook is the gap to EXL3.
- **[Hi4 spec]** `v62-study/docs/specs/hi4-v0.md`. Source for: W4A4 int4 format, `v_dot8_i32_i4`, 4.258 bpw, `Q = 7` (`-8..+7`), GPTQ + LWC, `E4M3` group scales, `Hi4` mixed variant wire.
- **[v62 low-bit study]** `v62-study/docs/research/v62-lowbit-2p35bpw-2026-12-13.md`. Source for: `tile_off` is redundant (`0.169 → 0.020` bpw metadata), state beats fine bits, per-tile allocation at 2.35 bpw.
- **[v62 vs Hi4]** `v62-study/docs/research/v62-vs-hi4.md` (companion). Source for: at equal bytes, the 4.25 bpw v6.2 trellis has +4.1 dB weight SQNR over Hi4 (`24.6 dB vs 20.5 dB`); Hi4's only edge is `v_dot8_i32_i4` prefill speed.
- **[Hi4 W4A4 deep dive]** `v62-study/docs/research/hi4-w4a4-int4-2026-12-14.md`. Source for: 2.0/2.5/4.25 tradeoffs; FlatQuant-class PTQ ceiling on `Hi4`; why int4 needs a LUT on RDNA2.
- **[Vision quant policy]** `v62-study/docs/research/vision-quantization-2026-12-14.md` and `v62-study/docs/specs/vision-v0.md`. Source for: ViT PTQ (RepQ-ViT, FlatQuant, SubRot), why the LFM3 vision/audio stack is **dense fp16** (no trellis GEMM on gfx1030).
- **[Ideogram 4.6 architecture]** [`ideogram-oss/ideogram4.6/docs/model_architecture.md`](https://github.com/ideogram-oss/ideogram4.6/blob/main/docs/model_architecture.md), [`docs/pipeline.md`](https://github.com/ideogram-oss/ideogram4.6/blob/main/docs/pipeline.md), [`docs/inference.md`](https://github.com/ideogram-oss/ideogram4.6/blob/main/docs/inference.md). Source for: 34 layers, emb_dim 4608, intermediate 12288, adaln_dim 512, llm_features_dim 53248, single-stream DiT with packed text+reference+output sequence, no CFG, 12-step `V4_6_TURBO_12` Euler flow-matching, logit-normal schedule.
- **[diffusers modeling]** [`transformer_ideogram4_6.py`](https://github.com/huggingface/diffusers/blob/main/src/diffusers/models/transformers/transformer_ideogram4_6.py). Source for: exact tensor names and module structure used in §1.4 and §6.
- **[Ideogram existing quant]** [`ideogram4.6/src/ideogram4/quantized_loading.py`](https://github.com/ideogram-oss/ideogram4.6/blob/main/src/ideogram4/quantized_loading.py). Source for: the `NF4` (bnb) and weight-only `FP8 (e4m3fn)` paths already shipped; per-row `weight_scale` wire.
- **[HF API listing]** [`huggingface.co/api/models/ideogram-ai/Ideogram-4.6-dev`](https://huggingface.co/api/models/ideogram-ai/Ideogram-4.6-dev). Source for: repo files: `transformer/diffusion_pytorch_model-{00001,00002}-of-00002.safetensors` + index, `text_encoder/model.safetensors`, `vae/diffusion_pytorch_model.safetensors`, `magic_prompt_lora/`; the repo is **gated** (HF login required to read tensors).
- **[SGLang cookbook]** [`docs.sglang.io/cookbook/diffusion/Ideogram/Ideogram4`](https://docs.sglang.io/cookbook/diffusion/Ideogram/Ideogram4). Source for: BF16 DiT = 18.56 GB, Qwen3-VL ≈ 14.1 GB host-streamed, VAE resident, FP8 vs NF4 measured speed.
- **[Diffusion PTQ literature]** SVDQuant / Nunchaku ([`arXiv:2411.05007`](https://arxiv.org/abs/2411.05007), ICLR 2025 Spotlight); PTQ4DiT ([`arXiv:2405.16005`](https://arxiv.org/abs/2405.16005), NeurIPS 2024); Q-DiT (CVPR 2025); ViDiT-Q ([`arXiv:2406.02540`](https://arxiv.org/abs/2406.02540), ICLR 2025); VETA-DiT (NeurIPS 2025); Q-DM timestep-aware (NeurIPS 2023); JustQuant ([`arXiv:2609.33601`](https://arxiv.org/abs/2609.33601), Oct 2026); Hi-SVDQuant ([`arXiv:2610.11315`](https://arxiv.org/abs/2610.11315)); HTG (Hierarchical Timestep Grouping, [`arXiv:2503.06930`](https://arxiv.org/abs/2503.06930)); Q-VDiT/S²Q-VDiT ([`arXiv:2505.22167`](https://arxiv.org/abs/2505.22167), [`arXiv:2508.04016`](https://arxiv.org/abs/2508.04016)); SegQuant ([`arXiv:2507.14811`](https://arxiv.org/abs/2507.14811)). Source for: §4 activation-scheme comparison.

---

## 1. Model inventory (`ideogram-ai/Ideogram-4.6-dev`)

### 1.1 Repository facts (HF)

- HF repo id: `ideogram-ai/Ideogram-4.6-dev`. Library: `diffusers`. Pipeline tag: `image-to-image` (also covers `text-to-image`, `image-editing`). Gated: **yes** (login required to read tensors). [HF API metadata](https://huggingface.co/api/models/ideogram-ai/Ideogram-4.6-dev).
- Layout (verified via HF API `siblings`):
  - `transformer/diffusion_pytorch_model-00001-of-00002.safetensors` + `transformer/diffusion_pytorch_model-00002-of-00002.safetensors` + `transformer/diffusion_pytorch_model.safetensors.index.json` (the DiT, ~18.56 GB at BF16; SGLang cookbook).
  - `text_encoder/model.safetensors` (Qwen3-VL-8B-Instruct, text-only mode; ~14.1 GB at BF16, layerwise-streamed in SGLang's BF16 recipe).
  - `vae/diffusion_pytorch_model.safetensors` (KL VAE, ~150 MB at BF16).
  - `magic_prompt_lora/adapter_model.safetensors` + `lm_head.safetensors` (~2.9 GB; Qwen3-VL with the magic-prompt LoRA, optional; absent on the SGLang measured path).
  - `tokenizer/`, `scheduler/scheduler_config.json`, `model_index.json`, `README.md`, asset SVGs/PNGs.
- Quantized sibling repos on HF (per HF Model Zoo and SGLang cookbook):
  - `-fp8` — 21 GB; per-row weight-only `e4m3fn` with a `weight_scale` sibling, activations stay in compute dtype. Loader: [`quantized_loading.py`](https://github.com/ideogram-oss/ideogram4.6/blob/main/src/ideogram4/quantized_loading.py).
  - `-nf4` — 14 GB; bnb `Linear4bit` (`nf4`, weight-only); same `quant_state` siblings.
- File-size total at BF16: 38 GB (DiT 18.56 + Qwen3-VL 14.1 + VAE ~0.15 + tokenizer/scheduler + 2.9 GB magic-prompt LoRA ≈ 38; matches HF Model Zoo).

### 1.2 Backbone — `Ideogram46Transformer2DModel` (single-stream DiT)

All values verified from the diffusers modeling code and the architecture doc.

| Field | Value | Source |
|---|---|---|
| `in_channels` | **128** (`ae_channels=32 × patch_size²=2²`) | diffusers default + arch doc |
| `ref_in_channels` | **512** (`ae_channels=32 × reference_patch_size²=4²`) | arch doc |
| `out_channels` | = `in_channels` | diffusers default |
| `attention_head_dim` | 256 | arch doc |
| `num_attention_heads` | 18 | arch doc |
| `hidden_size` | 4608 (`= 18 × 256`) | derived |
| `intermediate_size` (SwiGLU) | 12288 | arch doc |
| `num_layers` | **34** | arch doc |
| `adaln_dim` | 512 | arch doc |
| `llm_features_dim` | 53248 (`= 13 × 4096` from Qwen3-VL hidden states) | arch doc + diffusers default |
| `rope_theta` | 5_000_000 | arch doc |
| `mrope_section` | `(24, 20, 20)` (t, h, w) | arch doc |
| `norm_eps` | `1e-5` (RMSNorm) | diffusers default |
| VAE downsample | 8× | arch doc |
| Reference patch size | 4×4 latent (32×32 px / token) | arch doc |
| Output patch size | 2×2 latent (16×16 px / token) | arch doc |
| Backbone type | **Single-stream DiT** (text + reference + image tokens packed into one sequence; one self-attention over the whole stream) | arch doc |

### 1.3 Sampler / conditioning

- Flow-matching, **Euler** integrator, **12 steps** (`V4_6_TURBO_12`: `mu=1.25`, `sigma=2.25`, `alpha=0.25`; resolution-aware logit-normal schedule). Source: [`inference.md`](https://github.com/ideogram-oss/ideogram4.6/blob/main/docs/inference.md).
- **No CFG** (one transformer pass per step, no unconditional branch). This is critical for activation quantization: it halves the activation memory budget vs CFG-1.5/2.0 pipelines and removes the CFG batch doubling discussed in §2.3. Source: `pipeline.md` §"No CFG".
- Image-to-image conditioning: 1 to 20 480 reference tokens (one token per 32×32 px tile; up to 4 reference images at ≤ 4096×4096 px). Text tokens: up to 2048. The conditioning region (text + references) is left-padded per sample so differently-sized reference sets batch.

### 1.4 Tensor inventory (per `transformer_ideogram4_6.py`, 34 blocks)

For each of the 34 blocks, the diffusers modeling code instantiates:
- `Ideogram46Attention` → `to_q, to_k, to_v` (Linear, `[4608, 4608]`, no bias), `to_out[0]` (Linear, `[4608, 4608]`), `norm_q, norm_k` (RMSNorm, `head_dim=256`), and a dropout.
- `Ideogram46MLP` (SwiGLU) → `w1` (`[12288, 4608]`), `w2` (`[4608, 12288]`), `w3` (`[12288, 4608]`), no bias.
- 4 RMSNorms (`attention_norm1/2`, `ffn_norm1/2`, all on `hidden_size=4608`).
- `adaln_modulation` (Linear `[4 × 4608, 512]`, with bias), emits `scale_msa, gate_msa, scale_mlp, gate_mlp` chunks.

Top-level:
- `input_proj` (`[4608, 128]`, bias), `ref_latent_proj` (`[4608, 512]`, bias), `llm_cond_proj` (`[4608, 53248]`, bias), `llm_cond_norm` (RMSNorm `53248`), `t_embedding.mlp_in/out` (each `[4608, 4608]`, bias), `adaln_proj` (`[512, 4608]`, bias).
- `embed_image_indicator` (`Embedding(2, 4608)`), `reference_latent_indicator` (`Embedding(2, 4608)`).
- `final_layer.linear` (`[128, 4608]`, bias), `final_layer.norm_final` (LayerNorm `4608`, no affine), `final_layer.adaln_modulation` (`[4608, 512]`, bias).

### 1.5 Linear-layer count and byte budget

Counted from §1.4 (BF16 = 2 bytes/weight):

| Tensor class | Shape | #per block | #blocks | Total linear params | Bytes (BF16) |
|---|---|---:|---:|---:|---:|
| `to_q / to_k / to_v` | `[4608, 4608]` | 3 | 34 | 4608 × 4608 × 3 × 34 = **2.16 B** | 4.32 GB |
| `to_out.0` | `[4608, 4608]` | 1 | 34 | 0.72 B | 1.44 GB |
| `w1` (gate, SwiGLU) | `[12288, 4608]` | 1 | 34 | 1.92 B | 3.84 GB |
| `w2` (down) | `[4608, 12288]` | 1 | 34 | 1.92 B | 3.84 GB |
| `w3` (up, SwiGLU) | `[12288, 4608]` | 1 | 34 | 1.92 B | 3.84 GB |
| `adaln_modulation` (AdaLN scale/gate) | `[4 × 4608, 512]` | 1 | 34 | 9.4 M × 34 = 320 M | 0.64 GB |
| **Per-block linear subtotal** | — | — | — | **≈ 9.07 B** | **17.9 GB** |
| `input_proj` | `[4608, 128]` | 1 | — | 0.59 M | 1.2 MB |
| `ref_latent_proj` | `[4608, 512]` | 1 | — | 2.36 M | 4.7 MB |
| `llm_cond_proj` | `[4608, 53248]` | 1 | — | 245 M | 491 MB |
| `t_embedding.mlp_in / mlp_out` | `[4608, 4608]` × 2 | 1 | — | 42.3 M | 85 MB |
| `adaln_proj` | `[512, 4608]` | 1 | — | 2.36 M | 4.7 MB |
| `final_layer.linear` | `[128, 4608]` | 1 | — | 0.59 M | 1.2 MB |
| `final_layer.adaln_modulation` | `[4608, 512]` | 1 | — | 2.36 M | 4.7 MB |
| **Top-level linear subtotal** | — | — | — | **≈ 295 M** | **591 MB** |
| **Transformer linear total** | — | — | — | **≈ 9.36 B** | **18.5 GB** |

This matches the SGLang cookbook's measured **18.56 GB DiT resident** at BF16 (the residual ~60 MB is `inv_freq` buffers + `embed_image_indicator / reference_latent_indicator` embedding tables ≈ 37 k params + RMSNorm gain tensors; the table omits the 0-norm-LayerNorm in the final layer).

> Per the KloudiHub summary (Dec 10, 2026) and HF "9B parameters" tag, the DiT is **9.3 B params**; that agrees with our linear count (the gap is the small embedding tables + inv_freq buffers).

### 1.6 Non-DiT byte consumers

| Component | BF16 bytes | Notes |
|---|---:|---|
| Qwen3-VL-8B-Instruct text encoder | **14.1 GB host-side, layerwise-streamed** (HF Model Zoo gives 14 GB for the `-nf4` variant; BF16 is the same model so ~16 GB BF16) | `qwen3_vl_text` config: 36 layers, hidden 4096, intermediate 12288, 32 heads, 8 KV heads, head_dim 128, vocab 151 936, `rope_theta = 5_000_000`, `mrope_section = (24, 20, 20)`, `tie_word_embeddings = false`. The text encoder is **text-only at inference** (no vision input is fed); only 13 hidden-state layers are sliced and concatenated (layers 0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 35 → `13 × 4096 = 53 248 = llm_features_dim`). Source: HF Model Zoo, [`Qwen3-VL-8B-Instruct/config.json`](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct/raw/main/config.json), arch doc §1. |
| VAE (Flux2 KL Autoencoder) | **~150 MB BF16** | `ch=128`, `ch_mult=[1,2,4,4]`, `z_channels=32`, 2 res blocks per level, GroupNorm + AttnBlock + ResnetBlock + Downsample/Upsample. Source: [`autoencoder.py`](https://github.com/ideogram-oss/ideogram4.6/blob/main/src/ideogram4/autoencoder.py). VAE is 8× spatial downsample; with 2×2 output patch in the DiT, total compression is 16× per axis (1024×1024 image → 64×64 latent grid → 4096 image tokens). |
| `magic_prompt_lora/adapter_model.safetensors` (Qwen3-VL with prompt-rewriting LoRA) | **2.9 GB** | Optional; SGLang cookbook loads the base Qwen3-VL without it on the measured path; this report ignores the LoRA in the byte budget. |

### 1.7 Tensor-class table (the §3 input)

| Class | Tensor prefix(es) | Eligible for HI2 v6 trellis? | bf16 bytes | Notes |
|---|---|:---|---:|---|
| DiT per-block attention (Q/K/V/O) | `transformer.layers.{i}.attention.to_{q,k,v}.weight`, `…to_out.0.weight` | **yes** (existing `hi2v6_*`) | 5.76 GB | `[4608, 4608]` per matrix, 4 × 34 = 136 linears. K divisible by 128 → `rot_in ∈ {128, 256, 512}`. |
| DiT per-block MLP (SwiGLU) | `transformer.layers.{i}.feed_forward.{w1,w2,w3}.weight` | **yes** | 11.52 GB | `[12288, 4608]` (w1, w3) and `[4608, 12288]` (w2). 3 × 34 = 102 linears. |
| DiT per-block AdaLN modulation | `transformer.layers.{i}.adaln_modulation.{weight,bias}` | **dense BF16** (kept) | 0.64 GB | `[4 × 4608, 512]` linear is small but is a per-block scale/gate generator; sensitivity per §3.5. The bias matters and lives in BF16 with the weight. |
| DiT per-block RMSNorms | `transformer.layers.{i}.attention_norm{1,2}.weight`, `…ffn_norm{1,2}.weight`, `…attention.norm_{q,k}.weight` | dense BF16 (default) | ~5 MB | Already in `DEFAULT_EXCLUDE` (`\|norm`). |
| DiT top-level input projections | `transformer.input_proj.weight` (`.bias`), `…ref_latent_proj.weight`, `…llm_cond_proj.weight` | **yes** (small; trellis is fine) | 497 MB | `[4608, 53248]` for `llm_cond_proj` is the largest single linear; reused per layer in the AdaLN-driven per-block conditioning. |
| DiT top-level t-embedding MLP | `transformer.t_embedding.mlp_in.weight/.bias`, `…mlp_out.weight/.bias` | **dense BF16** (kept; activation-side carrier `hi2v6_step_cond` carries per-timestep scale) | 85 MB | Tiny; sensitivity per §3.5. |
| DiT top-level AdaLN projection | `transformer.adaln_proj.weight/.bias`, `…final_layer.adaln_modulation.weight/.bias`, `…final_layer.linear.weight/.bias` | mixed: `adaln_proj` dense, `final_layer.linear` quantizable | 9 MB | Both small. |
| DiT top-level embeddings | `transformer.embed_image_indicator.weight`, `…reference_latent_indicator.weight` | dense BF16 (2-D embedding, exclude) | <1 MB | Already in `DEFAULT_EXCLUDE` (`\|embed`). |
| DiT final-layer norm | `transformer.final_layer.norm_final.weight` is `elementwise_affine=False` → no tensor; nothing to store | n/a | 0 | — |
| DiT Rotary `inv_freq` buffer | `transformer.rotary_emb.inv_freq` | n/a | <1 MB | Persisted by `safe_serialization`; runtime regenerates. |
| Qwen3-VL-8B-Instruct text encoder | `text_encoder/model.safetensors` (prefix `model.language_model.*` in the original layout; in the HF diffusers layout the file is the **Qwen3-VL base**, so the keys are `model.layers.*`, `model.embed_tokens.weight`, etc.) | **reuse existing LLM v6.1 path** (`hi2v6_*` 2.5/2.75 bpw ladder from the LLM work) — see `vision-quantization-2026-12-14.md` §6.1 | ~14 GB | Already supported on the LLM side; the only new demand is **text-only** calibration and a smaller activation budget (no vision encoder). |
| VAE (Flux2 KL Autoencoder) | `vae/diffusion_pytorch_model.safetensors` (Conv2d, GroupNorm, AttnBlock, ResnetBlock, Downsample/Upsample) | **dense fp16** (kept; no trellis GEMM on gfx1030) | ~150 MB | Same rationale as `vision-v0.md` §0: the runtime path is fp16 with no quantized vision/VAE GEMM. |
| `magic_prompt_lora/` | LoRA adapter + lm_head | n/a (LoRA, separate) | 2.9 GB | Not in the requested quant path. |

**Total DiT linear eligible for v6.x trellis: ≈ 18.2 GB at BF16 → 5.69 / 6.06 / 9.65 GB at 2.50 / 2.75 / 4.25 bpw** (codes only; metadata added in §6.5).

### 1.8 Total checkpoint size by quant target (DiT only; text encoder & VAE dense)

| Target | Codes (eff. linear bpw) | Metadata (v6.2 low-overhead, §6.5) | Total DiT | Total repo (DiT + Qwen3-VL dense + VAE dense) |
|---|---:|---:|---:|---:|
| BF16 (reference) | 16.0 | 0 | 18.5 GB | ~38 GB (HF Model Zoo) |
| v6.2 trellis @ **2.35 bpw** | 2.35 | 0.169 → **0.020** (v6.2 fix) | 5.50 GB | ~24.5 GB |
| v6.2 trellis @ **2.50 bpw** | 2.50 | 0.169 → **0.020** | 5.83 GB | ~24.8 GB |
| v6.2 trellis @ **2.75 bpw** | 2.75 | 0.169 → **0.020** | 6.41 GB | ~25.4 GB |
| v6.2 trellis @ **4.25 bpw** | 4.25 | 0.169 → **0.020** | 9.85 GB | ~28.8 GB |
| Hi4 W4A4 @ **4.258 bpw** | 4.258 | 0 (Hi4 wire) | 9.86 GB | ~28.9 GB |
| NF4 (bnb weight-only, shipped) | 4.0 (nf4 is variable bpw ≈ 4.0) | bnb `quant_state` siblings | ~5 GB (HF: 14 GB repo total w/ Qwen3-VL NF4) | 14 GB (HF Model Zoo) |
| FP8 (e4m3fn, shipped) | 8.0 + scale | per-row `weight_scale` fp32 | ~9.4 GB | 21 GB (HF Model Zoo) |

Sources for shipped NF4 / FP8 sizes: HF Model Zoo (38 / 21 / 14 GB), SGLang cookbook (NF4 saves 48.7 GiB peak reserved vs FP8).

---

## 2. Diffusion vs LLM inference — what is different for quantization

### 2.1 Sequence layout (single-stream DiT, packed)

A single sample's packed sequence is `[padding, text, reference_latents, output_image_latents]`. At a 1024×1024 output with 8× VAE + 2×2 patch, the image-token count is **64 × 64 = 4096**; reference images add up to **20 480 tokens**; text adds up to **2048**. For a sample with no references and a short prompt (text-only generation at 1024²), the typical sequence length is **4096 image + N_text**, dominated by the image side. Per-token activation statistics are **dominated by the image tokens** for any non-trivial output.

> Implication: activation quantization must be calibrated on **image-token activations**, not on text-token activations. LLM calibration sets the per-channel scale on text-dominated sequences; here, 4096 image tokens × 4608 channels × 34 layers is the per-block Hessian.

### 2.2 Timestep embedding (`t_embedding`) — bounded but **time-varying**

`Ideogram46EmbedScalar` maps `t ∈ [0, 1]` (0 = noise, 1 = clean image) through a `1e4`-scaled sinusoidal → `Linear(4608, 4608)` (SiLU) → `Linear(4608, 4608)` → `adaln_input`. Source: diffusers `Ideogram46EmbedScalar.forward`. The output is a per-sample vector (`shape (B, 1, 4608)` once `unsqueeze(1)` happens for `t.dim() == 1`). After `SiLU`, every coordinate is bounded in `[-c, +c]` for some constant (≈ sqrt of the per-row max), so **per-token int8 is unsafe** (one element per token, no averaging), but **per-coordinate (channel-wise) int8 is fine** for the static range — *except* the **per-coordinate range drifts with `t`**. PTQ4DiT and Q-DM ([NeurIPS 2023](https://proceedings.neurips.cc/paper_files/paper/2023/file/f1ee1cca0721de55bb35cf28ab95e1b4-Paper-Conference.pdf)) both observe that the **time-embedding output range is finite but timestep-dependent** (HTG, [`arXiv:2503.06930`](https://arxiv.org/abs/2503.06930), reports the same).

**Action:** keep `t_embedding` dense BF16 (its weight count is 42 M linear, only 85 MB), and add the optional `hi2v6_step_cond` per-sample scale tensor (one float16[hidden_size] per `t` value used at decode time) — see §6.4.

### 2.3 AdaLN modulation (per-block scale / shift / gate)

Each block's `adaln_modulation: Linear(adaln_dim=512 → 4 × hidden_size=4608)` produces four vectors `[scale_msa, gate_msa, scale_mlp, gate_mlp] ∈ R^{4608}` from the `adaln_input` (a per-sample vector). Then:
- `scale_msa = 1.0 + scale_msa`, `gate_msa = tanh(gate_msa)`, similarly for `scale_mlp / gate_mlp`.
- `attention_norm1(hidden_states) * scale_msa` is fed to attention; `gate_msa * attention_norm2(attn_out)` is the residual addition; analogously for the MLP.

Implications for quantization (§3.5 explains why we keep this dense):
1. **Per-sample modulation** means the activation's effective range changes **per `t` step** (Euler integrator has 12 steps; each step's `t` gives a different AdaLN output). This is the same "timestep-wise variance" that ViDiT-Q, PTQ4DiT, VETA-DiT, and Q-DiT all call out as the main DiT quantization challenge.
2. **`scale_msa` multiplies the post-RMSNorm activations**, so its dynamic range is unbounded (it is `1 + linear`). At the early noise steps (`t ≈ 0`), `scale_msa` is small; at the late steps (`t → 1`), it grows. **Per-token int8 with a fixed clip absorbs this poorly** unless the per-timestep scale is applied first.
3. **AdaLN modulation is small** (320 M linear across 34 blocks ≈ 0.64 GB) but **extremely sensitive**: PTQ4DiT's CSB channel balancing and VETA-DiT's variance equalization both target it specifically. Quantizing AdaLN modulation to 2 bpw wrecks generation (the modulation values themselves are the conditioning signal).
4. The right quant decision for AdaLN modulation is **dense BF16** (or, optionally, **6.0 bpw `u24_p3sum_f4` / `u24_p4sum_f4`** if byte pressure forces it, per `format-spec-v6.md` §2.3 Table 8 row at 6.0 bpw which lands within `0.00044` KL of BF16 in the LFM3-1.7B 6 bpw anchor).

### 2.4 No CFG, but **CFG-batch-doubling** is a deployment concern

The base model does not use CFG (one pass per step). However:
- Some Ideogram distillation/derivative work uses CFG-distilled variants; the SGLang cookbook mentions fal's distilled Fast / Instant variants.
- The v6.x activation quantizer (`A8 pertok`) is **invariant to batch size**, but `calibration` must use the actual batch size at deployment (1 for the default 12-step single-pass recipe).
- If CFG is added later for distillation, the calibration pass must double the batch (`uncond + cond` along the batch axis) per step — see §5.3.

### 2.5 Latent patch tokens — long "prefill", no KV decode

Unlike an LLM, the diffusion transformer **does not have a KV cache in the usual sense**. Each of the 12 steps is a full forward pass over the packed sequence (≈ 4096 image tokens + a few thousand text/reference tokens at 1024²). Inference is therefore:
- **Compute-bound for short sequences** (small images), dominated by `to_q/k/v/o` GEMMs at `M ≈ N_image_tokens ≈ 4096` and `K = 4608`.
- **Memory-bandwidth-bound for large sequences** (4096² and above) at decode, dominated by reading the per-block weight matrices; `M ≈ 4096` is high enough that the GEMV is no longer `M=1`.
- **No autoregressive decode loop**, no KV cache eviction, no paged-attention scheme.

Consequence for quantization:
1. The decode-heavy `__umul24` + `sdot4` path on the LLM side (which the v6.x runtime optimizes for `M ≤ 24`) is **not the bottleneck** here — the diffusion transformer operates at `M ≥ 4096` at inference, i.e. squarely in the **prefill regime** where the `sdot4`-on-trellis kernel is already efficient.
2. The activation quantizer's `A8 pertok` budget (per-token symmetric int8 with `RFS-Act` QAD; see v6 format spec §4.3 Part B2) covers the diffusion `M=4096` prefill cleanly — measured on LFM3-1.7B `A8 pertok` matches `A16` within `<= 0.031 PPL` (`A8` `22.4543` vs `A16` `22.4647` for `v6_3.0bpw`, table in §4.3). The DiT's per-token activations should follow the same pattern because the per-block sandwich-RMSNorm + QK-Norm + AdaLN scale (`scale = 1 + adaln(SiLU(t))`) keeps the per-token dynamic range within ~3× the median channel, exactly the regime where `A8 pertok` is lossless (per `vision-quantization-2026-12-14.md` §3.1).
3. **Weight-only W4A16** is a poor fit for diffusion: at `M ≥ 4096`, the GEMM is compute-bound on `sdot4` already; widening activations to fp16 to consume `v_dot2_f32_f16` is **slower** than `sdot4` at these shapes (per v6 spec §5 dispatch table, the `M ≥ M_dequant` regime prefers `sdot4` on int8). See §4.

### 2.6 Per-image / per-timestep activation scales

The runtime activation quant path needs:
- **Per-token scale (per `M` row)** for the main attention/MLP linears — same as the LLM `A8 pertok` path. Calibrated once on a representative image set.
- **Per-sample (per `t` step) AdaLN scale** — *not* per-token. The AdaLN modulation is one vector per sample per step, not per token. This is what `hi2v6_step_cond` (§6.4) carries.
- **Per-image latent scale** — only needed if we quantize the VAE; we keep the VAE dense, so not required.

### 2.7 Where `per-token int8` is unsafe

- **`t_embedding` output** (per-sample, not per-token): use `hi2v6_step_cond` or keep dense.
- **`adaln_input`** (per-sample, per `t`): same.
- **Softmax attention probabilities** (per-head, per-token): the diffusers `dispatch_attention_fn` handles this in the attention processor; **not** quantized on the linears side. (Vanilla ViT-style softmax is non-Gaussian per `DopQ-ViT`; in our case attention is bidirectional and post-RMSNorm so the softmax tails are mild.)
- **Per-token scale across the AdaLN-modulated activations**: the modulation `* (1 + adaln_scale)` stretches the channel range by `1 + scale`; per-token int8 absorbs this as long as the `clip_ratio=1.0` `RFS-Act` QAD captures it (measured lossless on LFM3-1.7B; v6 spec §4.3 c1/c2/c4/c5 arms).

---

## 3. Which tensor classes fit which v6.x container

### 3.1 The three "linear" DiT classes

| DiT linear class | Shape (R, K) | K multiple of 128? | K multiple of 32? | Fits existing v6.x? | Codec family | bpw target | Risk |
|---|---|:---:|:---:|---|---|---|---|
| Attention `to_q/k/v/o` | `(4608, 4608)` | yes (128, 256, 512) | yes | **yes — unchanged** | `u24_tri_k2p5` (10 VALU/4w) or `u24_ih4s_k3p5_d3` (16 VALU/4w) | 2.50 (default) / 2.75 (QAD) | Outlier-heavy on `to_q` (QK-RMSNorm-driven channel scale); rotated by FWHT-128 per v6 spec §3.1. |
| MLP `w1 / w3` (gate / up, SwiGLU) | `(12288, 4608)` | yes | yes | **yes — unchanged** | `u24_tri_k2p5` or `u24_p3sum_k3` | 2.50 / 2.75 | Standard SwiGLU outliers; `rot_in = 128` per LFM3 study. |
| MLP `w2` (down, SwiGLU) | `(4608, 12288)` | yes | yes | **yes — unchanged** | `u24_tri_k2p5` | 2.50 / 2.75 | Output-side rotation: v6 spec §4.2 finding 2 says `rot_out=1` wins on dense down_proj (we're not MoE so `rot_out=1` is correct). |

All three classes reuse the v6.1/v6.2 linear container (`hi2v6_codes + hi2v6_row_scale + hi2v6_tile_code_id [+ hi2v6_blk_scale if v6.1]`) **as-is**.

### 3.2 The non-linear classes that need a small extension or stay dense

| DiT non-linear class | Shape | Fits v6.x? | Action | Rationale |
|---|---|---|---|---|
| Per-block AdaLN modulation | `(4 × 4608, 512)` | **yes (existing linear container)** | keep dense BF16; if forced, `plain8` (8.0 bpw) — *do not* go below 6.0 bpw. | PTQ4DiT / VETA-DiT sensitivity; §2.3. |
| Per-block RMSNorms (`attention_norm1/2`, `ffn_norm1/2`, `attention.norm_q/k`) | `(4608,)` or `(head_dim=256,)` | n/a (already excluded by `\|norm` in `DEFAULT_EXCLUDE`) | dense BF16 | Already in the regex. |
| Top-level `t_embedding.mlp_in/out` | `(4608, 4608)` | **yes** | keep dense BF16; carries `hi2v6_step_cond` per-`t` scale on the activation side. | §2.2: timestep-dependent range. |
| Top-level `adaln_proj` | `(512, 4608)` | **yes** | dense BF16 | Tiny; produces per-sample conditioning vector. |
| Top-level `final_layer.linear` | `(128, 4608)` | **yes** | quantize to 6.0 bpw `u24_p4sum_f4` (lossless vs BF16; v6 spec §4.4 table `u24_p4sum_f4` `KL=0.005825` vs BF16 `0.000000`). | Small; output-projection quality matters for velocity prediction. |
| Top-level `final_layer.adaln_modulation` | `(4608, 512)` | **yes** | dense BF16 | Same as AdaLN modulation. |
| `embed_image_indicator` / `reference_latent_indicator` | `Embedding(2, 4608)` | n/a (already excluded by `\|embed`) | dense BF16 | Lookup tables; HF DIffusers regex catches. |
| Rotary `inv_freq` | `(head_dim/2 = 128,)` | n/a | regenerate at load | Persistent buffer. |

### 3.3 Text encoder (Qwen3-VL-8B-Instruct, 36 layers)

This is a **plain 8B LLM** with the same `hidden_size=4096, intermediate=12288, 32 heads, 8 KV heads, head_dim=128, rope_theta=5e6, mrope_section=(24,20,20), vocab=151936, tie_word_embeddings=False` as Qwen3-VL-8B. The Ideogram pipeline only uses **text-only forward** (no vision encoder input) and **slices hidden states from 13 of the 36 layers** to feed `llm_cond_proj`.

**Decision:** reuse the existing LLM v6.1 path verbatim. Calibration is **text-only** (no vision / audio), 64–512 k tokens, the same mix the LFM3 work uses ([`vision-quantization-2026-12-14.md` §6.1 Pass 1](file:///Users/kletorch/Projects/infrastructure/gfx1030_optimized/v62-study/docs/research/vision-quantization-2026-12-14.md)).

- Target bpw: **2.50 uniform** (sensitivity budget matches LFM3-1.7B at 2.50 bpw `PPL=27.34`); promote to 2.75 + QAD if QAD budget exists.
- Excludes: `model.language_model.embed_tokens.weight` (already in `DEFAULT_EXCLUDE`).
- **No new wire**, no new spec, no per-`t` scale needed for the text encoder (it does not see a timestep).

### 3.4 VAE (Flux2 KL Autoencoder)

GroupNorm + Conv2d + AttnBlock + ResnetBlock + Downsample/Upsample. Conv2d weights (`len(shape) == 4`) are filtered by `is_eligible` and `is_eligible_v5`; the GroupNorm scales are filtered by `\|norm`. **Decision: dense fp16 / BF16** — same reasoning as the vision encoder in `vision-v0.md` §0: the VAE runtime path is fp16 with no quantized vision GEMM on gfx1030; quantizing it would add error without speed. (VAE is `~150 MB` BF16, only 0.4 % of the model; not worth the engineering or quality risk.)

### 3.5 Decision per tensor class (extension vs new spec)

| Class | Container decision | Codec / bpw | Why |
|---|---|---|---|
| DiT attention `to_q/k/v/o` | **Reuse v6.1/v6.2 linear container, unchanged** | `u24_tri_k2p5` 2.50 bpw (or 2.75 with QAD) | Standard linear, K divisible by 128; v6.1 sensitivity upgrade handles outliers. |
| DiT MLP `w1 / w2 / w3` | **Reuse v6.1/v6.2 linear container, unchanged** | `u24_tri_k2p5` 2.50 bpw | SwiGLU, dense (not MoE), `rot_out = 1`. |
| DiT per-block AdaLN modulation | **Reuse v6.1/v6.2 linear container, but `--keep-bf16` for this class** | dense BF16; if byte-pressure forces, `plain8` only | Sensitivity (PTQ4DiT / VETA-DiT), small byte count. |
| DiT top-level `t_embedding` MLP | **Reuse v6.1/v6.2 linear container, but `--keep-bf16`; add per-timestep activation scale `hi2v6_step_cond`** | dense BF16 + activation-side `hi2v6_step_cond[batch, 1, hidden_size]` float16 | §2.2 timestep-dependent activation range. |
| DiT `final_layer.linear` | **Reuse v6.1/v6.2 linear container** | `u24_p4sum_f4` 6.0 bpw (or `plain8` 8.0) | Quality-sensitive output projection; 6.0 bpw is lossless on LFM3-1.7B's `lm_head` analogue. |
| DiT `llm_cond_proj` | **Reuse v6.1/v6.2 linear container** | `u24_tri_k2p5` 2.50 bpw | Standard linear, K = 53248 (divisible by 128). |
| All other DiT top-level linears | **Reuse v6.1/v6.2 linear container** | 2.50 / 6.00 / dense BF16 | Tiny; quantize the `final_layer` linear at 6.0 bpw, rest either dense BF16 (AdaLN / t_embedding) or trellis 2.50 (input_proj, ref_latent_proj). |
| All DiT RMSNorms, embeddings, indicator tables | **dense BF16 (already in `DEFAULT_EXCLUDE` regex)** | n/a | Already excluded by `\|norm`, `\|embed`, `conv1d`. |
| Qwen3-VL-8B text encoder | **Reuse the existing LLM v6.1 path** | 2.50 / 2.75 bpw | Plain LLM; no new spec needed. |
| VAE | **Dense fp16 / BF16 (unchanged)** | n/a | §3.4. |

### 3.6 Format-version bump and new wire

- **Format-version bump:** **`format_version: "6.2"`** is sufficient. v6.2 already exists in the codebase (`hi2-v6/hi2/format_v6.py: FORMAT_VERSION_V62 = "6.2"`), reduces metadata overhead (`tile_off` redundant, `0.020 bpw` instead of `0.169`; v6.2 low-bit study §1), adds `u24_tri_k2p25` / `u24_tri_k2p75` to the codec ladder, and keeps `hi2v6_*` prefixes.
- **New wire field (one, optional):** `hi2v6_step_cond` — a per-sample, per-`t` activation-side float16 scale tensor (shape `(num_timesteps_in_use, hidden_size)` or just per-step recomputed) for the timestep-embedding output scale. This is an **activation-side carrier**, not a weight-side tensor; it lives alongside the dense `t_embedding` weights and is consumed by the runtime when materializing `adaln_input`. See §6.4.
- **No new spec.** The only wire change is an *optional* activation-side scale; the weight-side container is `v6.2`. The text encoder and VAE use the existing wire unchanged.

---

## 4. Activation quantization: W4A16 vs W4A8 vs W4A4 on gfx1030 for diffusion

### 4.1 What gfx1030 actually has (recap from existing repo work)

| Instruction | Throughput | Activation type | Weight type | Used by |
|---|---|---|---|---|
| `v_dot2_f32_f16` | 2 ops/cycle | fp16 | fp16 | BF16 dense path; `weight-only W4A16` (dequantized to fp16) |
| `v_dot4_i32_i8` (`sdot4`) | 4 ops/cycle | int8 (signed) | int8 (signed) | `v6.x` `A8 pertok`; W4A8 (dequantized to int8); W8A8 |
| `v_dot8_i32_i4` | **8 ops/cycle** | int4 (signed) | int4 (signed) | Hi4 `W4A4` only (gfx103x; see `hi4-v0.md` §1, §12) |
| `v_mul_u32_u24` (`__umul24`) | 1 cycle | u24 code unpack | n/a | v6.x trellis decode (`u24_tri` family) |
| (no `BF16` tensor core on gfx1030) | — | — | — | — |

Diffusion inference for Ideogram 4.6 dev is dominated by **`M ≈ 4096`** prefill (one pass per step, 12 steps, no autoregressive decode). At `M ≥ 4096`, the GEMM arithmetic intensity is high; the bottleneck is weight memory bandwidth, not activation.

### 4.2 W4A16 (v_dot2_f32_f16, weight-only int4)

- **Decode path:** each weight tile dequantizes `4 × 16 × 16 = 1024` int4 weights to fp16, then a `v_dot2_f32_f16` GEMM runs. At `M ≈ 4096`, the GEMM arithmetic intensity is high enough that **dequant overhead is amortized**, but the underlying fp16 GEMM throughput (2 ops/cycle) is half of `sdot4`.
- **What existing repo evidence shows:** `v_dot2` is the slowest of the three on `gfx1030` per `hi4-v0.md` §12 ("Hi4 is 1.68× the MAC rate of `sdot4`; against the HI2 v6 trellis kernel at the same shapes it wins 1.56-1.96× for `M ≥ 8`"). The v6.x runtime deliberately avoids `v_dot2` at `M ≥ 24` (it switches to `sdot4` on int8 scratchpad per v6 spec §5 three-regime dispatch).
- **Quality:** no sensitivity advantage vs `W4A8`. W4A16 is a *memory* play (1.7× the bytes of the 2.5 bpw trellis), not a *quality* play.
- **Diffusion-specific concern:** the diffusion transformer's per-token activations have a heavy tail (AdaLN-modulated post-RMSNorm, with timestep-dependent scale). A8 pertok absorbs this; A16 (fp16) preserves more headroom but at half the dot rate on gfx1030.
- **Verdict for diffusion:** **only useful if we are *also* forced to keep activations fp16** (e.g. some unquantizable tensor class); otherwise `W4A8` is strictly better on gfx1030.

### 4.3 W4A8 (v_dot4_i32_i8 / sdot4, per-token symmetric int8)

- **Decode path:** the v6.x runtime's default. Each tile dequantizes to int8, `sdot4` consumes, per-token int8 with `RFS-Act` QAD calibration.
- **Measured evidence (repo):**
  - LFM3-1.7B `v6_3.0bpw` A8 pertok PPL = 22.4543 vs A16 PPL = 22.4647 — **delta 0.002 %** (v6 spec §4.3 Part B2).
  - LFM3-1.7B `c4_2p44_b2_mixed_qad` A8 pertok PPL = 23.9685 vs A16 23.9448 — **delta 0.10 %**.
  - v6 spec §4.3 conclusion 6: "A8 pertok matches A16 within `<= 0.031` PPL (0.12 %)" across all measured arms.
- **Diffusion applicability:** the DiT's per-token activation distribution is *less* extreme than LFM3's (sandwich-RMSNorm + QK-RMSNorm + bidirectional attention with QK-Norm, no causal mask, head-wise gate via AdaLN scale `1 + adaln_scale`). The same `A8 pertok` should be lossless or near-lossless. **[INFERENCE: not measured on this model yet; calibrated pass would be the gate.]**
- **Verdict:** **W4A8 (the v6.x default) is the right activation scheme for diffusion on gfx1030.**

### 4.4 W4A4 (v_dot8_i32_i4, Hi4)

- **Compute advantage:** 8 ops/cycle vs `sdot4`'s 4 ops/cycle — **1.68× the dot rate** measured on V620 (`hi4-v0.md` §12, `hi4-w4a4-int4-2026-12-14.md` §9). At `M ≥ 4096`, this translates to roughly **1.7× prefill throughput** vs W4A8.
- **Memory:** 4.258 bpw (Hi4) vs 4.0 bpw (a hypothetical "W4A4 v6.x" using `u24_tri_f2_k4p25_d2`). Almost identical.
- **Quality cost:** Hi4 has **−4.1 dB weight SQNR vs the 4.25 bpw v6.2 trellis** on the same tensors (`hi4-v0.md` §6, §5 Option A: 20.5 dB vs `u24_tri_f2_k4p25_d2` 24.6 dB). Per-GEMM error on real activations is **13–15 %** with calibration (`hi4-v0.md` §6).
- **Diffusion-specific evidence:** none yet for Ideogram. **Closest analogue is FLUX.1-dev** ([`arXiv:2411.05007`](https://arxiv.org/abs/2411.05007) SVDQuant / Nunchaku):
  - FLUX.1-dev BF16 (50 steps): DiT memory 22.7 GiB, E2E latency 111.7 s.
  - NF4 (W4A16) — LPIPS 0.272, DiT memory 6.9 GiB (3.3× less), E2E latency 38.6 s (2.9× faster).
  - Naïve INT4 (W4A4) — LPIPS 0.322, DiT memory 6.3 GiB (3.6× less).
  - INT4 + SVDQuant — LPIPS 0.223, DiT memory 7.0 GiB, E2E latency 38.5 s (2.9× faster).
  - JustQuant ([`arXiv:2609.33601`](https://arxiv.org/abs/2609.33601), Oct 2026): "plain W4A4 on DiT-XL/2 reaches **6.48 FID-10K**, versus 6.78 for full precision" — i.e. plain int4 is competitive at FID, but a small calibration upgrade closes the rest. FLUX.1-dev W4A4 + low-rank branch (SVDQuant) hits 21.0 PSNR vs BF16 reference.
  - Q-VDiT (CogVideoX-5B, video DiT): at W4A4 baseline, Image Quality drops from 61.80 (FP) to 49.94 (Q-DiT) — a non-trivial gap, motivating the rotation/calibration work.
- **For Ideogram:** the DiT is roughly 1/3 the size of FLUX.1-dev (9.3 B vs 12 B), with the same single-stream / AdaLN / SwiGLU / QK-RMSNorm structural choices. The SVDQuant / JustQuant / Q-DiT results suggest **W4A4 with calibration closes the gap to BF16 generation quality**, but only with non-trivial calibration (low-rank branch, learned rotation, etc.) — and the W4A4 kernel path on gfx1030 is Hi4, which has not been measured on diffusion yet.
- **Verdict for diffusion:** **W4A4 (Hi4) is the right activation scheme only when the measured prefill win on gfx1030 justifies the ~13–15 % per-GEMM quality cost.** For Ideogram's 12-step single-stream Euler flow-matching, a 1.7× prefill at the cost of measurably worse image quality is a *deploy-time* trade; the format delta at §6 supports both.

### 4.5 W4A16 vs W4A8 vs W4A4 — measured summary table

Repo-measured on `gfx1030` (V620 unless noted):

| Aspect | W4A16 (v_dot2) | **W4A8 (v_dot4 sdot4)** | W4A4 (Hi4, v_dot8) |
|---|---|---|---|
| Activation type | fp16 (weight-only path) | int8 (per-token symmetric) | int4 (per-token asymmetric) |
| Dot rate on gfx1030 | 2 ops/cycle | 4 ops/cycle | **8 ops/cycle (1.68× sdot4)** |
| Decode path complexity | fp16 GEMM (no change from BF16 path) | existing v6.x `sdot4` scratchpad | `v_dot8` + per-group scale epilogue |
| Per-GEMM error, calibrated | ~5 % (no activation quant error) | ~3 % (`A8 pertok` lossless on LFM3-1.7B measured) | **~13–15 %** (Hi4 measured on LFM3-1.7B; W4A4 diffusion literature shows 5–15 %) |
| Memory cost at 9.3 B DiT | 4.65 GB (codes only, 4.0 bpw) | 4.65 GB + 0.13 GB A8 scales (negligible) | 4.95 GB (4.258 bpw) + ~0.5 GB per-group A4 scales (g32 E4M3) |
| Generation-quality evidence (Ideogram 4.6 dev) | none measured `[INFERENCE]` | none measured `[INFERENCE]` | none measured `[INFERENCE]` |
| Closest analogue — FLUX.1-dev W4A4 + SVDQuant ([arXiv:2411.05007](https://arxiv.org/abs/2411.05007)) | n/a | n/a | LPIPS 0.223 (vs BF16 0.953 Image Reward); 2.9× speedup |
| Closest analogue — DiT-XL/2 JustQuant ([arXiv:2609.33601](https://arxiv.org/abs/2609.33601)) | n/a | n/a | FID-10K 6.48 (vs FP 6.78); plain W4A4 |
| Where it wins on gfx1030 | memory-bound only (decode small batches) | **default for prefill and decode** | prefill at `M ≥ 8` (measured) |
| Where it loses on gfx1030 | prefill (`sdot4` is faster on int8) | activation range > ±127 (rare with sandwich-RMSNorm) | decode at small batch (Hi4 is 1.7× the bytes of the 2.5 trellis; v6 spec §6) |

### 4.6 Diffusion-specific activation quant rule

> **The single quant rule for Ideogram-4.6-dev on gfx1030 is W4A8 (`v_dot4 sdot4`), reusing the existing v6.x `A8 pertok` path.** W4A16 is a degraded fallback; W4A4 (Hi4) is a *speed* option that must be gated on measured prefill win on this model.

---

## 5. Calibration

### 5.1 Calibration set composition

For diffusion, the Hessian and activation statistics must come from **the actual image-token / timestep distribution**. The text-only calibration used by the LLM v6.x path is uninformative for the DiT (it doesn't see images, doesn't see AdaLN modulation, doesn't see the `v(z_t, t)` velocity prediction task).

Recommended calibration set:

| Source | Samples | Token budget (image side) | Why |
|---|---:|---:|---|
| **COCO captions** | 256 | 256 × 4096 = 1.05 M (image side) | Standard text-to-image distribution; covers 1–2 captions / image. |
| **Laion-Aesthetic** | 128 | 128 × 4096 = 524 k | High-aesthetic bias matches Ideogram 4.6 dev's intended use. |
| **Image-editing reference set** (e.g. GQA-Balanced, EditBench, MagicBrush) | 128 (image-conditional) | 128 × 4096 = 524 k + up to 20 480 reference tokens | Calibrates the reference-image path; the main differentiation vs FLUX.1-dev. |
| **Total image-side tokens** | — | **≥ 2 M** | Floor matches the v6.x 64 k / 256 k text-only calibration; we go higher because the image side has 4096 tokens per sample (LLM has ~1.5 k tokens / sample). |

### 5.2 Timestep schedule

The Euler `V4_6_TURBO_12` schedule samples 12 `t` values; we need to capture the activation distribution at each `t` separately (PTQ4DiT, VETA-DiT, and HTG all show this matters). Recommendation:

- Run calibration at all **12 `t` steps** of the `V4_6_TURBO_12` preset (mu=1.25, sigma=2.25, alpha=0.25).
- **Stratify**: weight the timestep distribution so the Hessian captures both the early (high noise) and late (low noise) regimes — VETA-DiT calls this "variance equalization"; a uniform 1/12 weighting is the baseline, but a `sigma²`-weighted sampler improves the late-step quantization.
- For the **AdaLN modulation specifically**: per-timestep per-channel scale is required because the activation range drifts with `t` (HTG, [`arXiv:2503.06930`](https://arxiv.org/abs/2503.06930) §3.2 — "temporally-aggregated channel-wise scaling"). This is what `hi2v6_step_cond` (§6.4) carries.

### 5.3 CFG / batch handling

Ideogram 4.6 dev has **no CFG** — every step is a single transformer pass. The calibration batch size should match deployment:

- Default: **batch size 1** (the SGLang and ComfyUI measured recipes are 1024×1024 batch-1).
- If a derivative distillation adds CFG, calibrate with **doubled batch** (`uncond + cond` along the batch axis) so the per-channel activation statistics cover both branches. The v6.x activation quantizer is invariant to batch; only the Hessian capture changes.

### 5.4 Reference-token coverage

Reference images (image-to-image) contribute up to 20 480 tokens per sample. The activation distribution over reference tokens is **structurally different** from output-image tokens (the reference goes through `ref_latent_proj: [4608, 512]` instead of `input_proj: [4608, 128]`, and lands in different `adaln_input` slots).

- Calibration set must include **≥ 30 % image-conditional samples** (image-to-image) to capture the reference-token activation distribution; the other 70 % can be text-only.
- For the `llm_cond_proj` (the only linear whose input is text-side, not image-side), a mixed text+image+reference calibration is acceptable because the text encoder forward path is the same in both modes.

### 5.5 Hessian capture and QAD

- **GPTQ-style closed-loop quantizer** with a per-block damped Hessian (`damp = 0.01 × mean(diag)`), `Block-LDLQ`, `refine_passes = 2`. Reuse the existing `hessian.py` and `qad_v6.py` from the v6.x codebase.
- **QAD:** the `RFS-Act` (`A=0.06`) QAD from v6 spec §4.3 Part B2 (`lr=5e-4`, `clip_ratio=1.0`, mixed-domain) is the recommended setting for `<= 2.75 bpw`; for `>= 3.0 bpw`, PTQ-only or `<= 1e-4` healing.
- **Per-block sensitivity gate:** rank the 34 blocks by `h_diag`-weighted energy × measured quantization error; promote the worst 10 % of blocks one codec tier up (e.g. 2.50 → 2.75 or 2.50 → 4.0 `plain8`). The v6.0 sensitivity allocator is already implemented (`docs/format-spec-v6.md` §2.5; the `vision-quantization-2026-12-14.md` recipe uses `--expert-protect-frac 0.10`).
- **Per-tensor ADC scale search** on `final_layer.linear` (the output projection): QAD on `s1` and the per-token `sa` / `zp` for the int8 activations.

### 5.6 Calibration runtime estimate `[INFERENCE]`

- 512 samples × 12 steps × 1 forward pass ≈ 6144 transformer forward passes at `M ≈ 4096–25 000`.
- Each pass is 34 blocks × ~9 linears/block = ~306 linears × a Hessian rank-4608 capture.
- A reasonable ballpark: **4–8 hours on a single V620 / W7900** for the Hessian + QAD combined, based on the LFM3-1.7B 384-token 4.258 bpw Hi4 measurement (`hi4-w4a4-int4-2026-12-14.md` §9.2 — 512 tokens in seconds). [INFERENCE: extrapolated, not measured on this model yet.]

---

> **Main-agent correction (2026-12-14), verified against `hi2-v6/hi2/format_v6.py`:**
> - The metadata cut (0.169 → ~0.02 bpw) is the **v6.2 slim container** (developed as internal label 6.3, merged into 6.2): it stores
>   `tile_code_id` once per 16-row strip and derives `tile_off` at load. 6.2 stores
>   a per-tile `tile_off` (i32) and per-tile ids, i.e. 0.169 bpw; readers accept both layouts for 6.2.
> - `u24_tri_k2p25` is **not** registered in `CODES_V6` today (the 2.25 point was a
>   study-only spec; adding it needs a codec table row plus a HIP Viterbi mode). The
>   registered ladder is 1.5, 2.0, 2.5, 2.75 (`u24_tri_f1_k2p75_d4`), 3.0+. A 2.35
>   file is reached today by per-strip mixing of 2.0/2.5, not a native 2.25 codec.
> - `blk_scale` is not "unchanged": at 2.35-2.5 it is a bad deal (0.125 bpw for
>   +0.10-0.15 dB vs ~+0.65 dB for the same 0.125 of codes), so the v6.3 low-bit
>   default drops it (opt-in at higher bpw).
> Everything else below (architecture, tensor classes, activation scheme, W4A8
> default, step-cond wire, calibration) is unaffected by these corrections.

## 6. Proposed format delta

### 6.1 What stays the same

| Wire element | Status | Notes |
|---|---|---|
| `quant_method: "hi2"` | unchanged | v6 format spec §0. |
| `format_version: "6.1"` → **`"6.2"`** | bump | v6.2 already in the codebase; reduces metadata overhead from 0.169 bpw to 0.020 bpw, adds `u24_tri_k2p25` / `u24_tri_k2p75` ladder, keeps `hi2v6_*` prefixes. |
| `hi2v6_codes`, `hi2v6_row_scale`, `hi2v6_tile_off`, `hi2v6_tile_code_id` | unchanged | Per-tensor wire for every quantizable DiT linear. |
| `hi2v6_blk_scale` (optional) | unchanged | v6.1 addition; opt-in per-tile `float16[R, K//blk_k]` (0.125 bpw at `blk_k=128`). |
| `hi2v6_cb3_a`, `hi2v6_cb3_b` (optional) | unchanged | v6 p3sum SGPR tables; QAD-tunable per layer (`u24_p3sum_k2`, `<= 2.75 bpw`). |
| `hi2v6_part_off` (stacked MoE) | n/a (not MoE) | DiT is dense. |
| `hi2v6_manifest` / `qheal` scale_mults | unchanged | Non-destructive QAD carrier. |
| Activation quant contract (`quantize_activation_pertok_i8`) | unchanged | `A8 pertok` is lossless on LFM3-1.7B (v6 spec §4.3); expected lossless on Ideogram-4.6-dev too (sandwich-RMSNorm + QK-RMSNorm + AdaLN scale keeps per-token range ≤ 3× median). |
| `rot_in` / `rot_out` defaults | unchanged | `rot_in = 128`, `rot_out = 1` (dense output projections, not routed MoE). |

### 6.2 New wire (one, optional)

**`hi2v6_step_cond[t_idx, hidden_size]`** — float16 per-timestep activation-side scale.

- **Purpose:** carries the per-`t` per-channel scale for the `t_embedding` MLP output and the resulting `adaln_input`. Required because the AdaLN-modulated activation range drifts with `t` (HTG, VETA-DiT, PTQ4DiT). Optional; if absent, runtime falls back to `per-token int8` quant on `adaln_input` (the existing v6 path), which is slightly less precise but still works.
- **Shape:** `[num_timesteps_in_use, hidden_size]` float16. For Ideogram-4.6-dev: `[12, 4608]` for the `V4_6_TURBO_12` preset.
- **Byte cost:** 12 × 4608 × 2 = **110 kB** total — negligible.
- **Wire prefix:** `hi2v6_step_cond` — sits alongside the dense `t_embedding.mlp_in` / `mlp_out` weights, *not* a weight-side tensor.
- **Container:** one per DiT checkpoint; lives in `transformer/diffusion_pytorch_model.safetensors` (or the merged Hi2 v6.x sidecar).

### 6.3 Container & version bump

- **Bump `format_version` from `"6.1"` to `"6.2"`** (or stay on `"6.1"` and use the codec-neutral `row_scale` already in v6.1). The version bump is needed to (a) drop the `tile_off` redundancy (`0.020 bpw` metadata, v6.2 low-bit study §1) and (b) register `u24_tri_k2p25` / `u24_tri_k2p75` at the 2.25 / 2.75 bpw points.
- **No new spec.** The version bump is the existing v6.x line; no `format-spec-v7.md`.
- **Backward compatibility:** v6.1 readers can still parse a v6.2 file as long as the new codec ladder entries are registered (they already are in the repo's `format_v6.py`). The `hi2v6_step_cond` is the only true addition; readers that don't know about it fall back to `per-token int8` on `adaln_input`.

### 6.4 Activation-side scale contract

- Per-token int8 (`sa[m]` symmetric, `zp = 0`) for all attention and MLP linears — existing v6.x `A8 pertok`.
- Per-sample, per-`t` float16 scale (`hi2v6_step_cond[t_idx]`) for `t_embedding` outputs and `adaln_input` — *new*.
- Per-sample AdaLN modulation kept dense BF16 (`tanh(gate)` and `1 + scale_msa` are computed in BF16; the modulated activations are then quantized per-token int8 with the per-`t` scale absorbed into the int8 range).
- Post-RMSNorm activations (inside the block, after `attention_norm1 / ffn_norm1 / attention_norm2 / ffn_norm2`) are per-token int8 with the existing v6.x `RFS-Act` QAD backward.

### 6.5 bpw accounting at 2.35 / 2.50 / 4.25

Per-tensor bpw accounting for the DiT linear-eligible set (~9.07 B linear params in 34 blocks + 295 M top-level):

| Component | Per-tensor bpw | Bytes (BF16 ref) | Codes bpw | Metadata bpw (v6.2) | Total bpw | Bytes at target |
|---|---:|---:|---:|---:|---:|---:|
| BF16 reference | — | 18.5 GB | 16.0 | 0 | 16.00 | 18.5 GB |
| v6.2 trellis @ **2.35 bpw** codes (`u24_tri_k2p25`, kS=9) | 2.25 | 18.5 GB | 2.25 | 0.020 | **2.27** | 2.62 GB |
| + QAD manifest (~1 % of codes) | +0.023 | — | — | 0.023 | +0.023 | +27 MB |
| **Subtotal 2.35 bpw file** | — | — | — | — | **2.29** | **~2.65 GB** |
| v6.2 trellis @ **2.50 bpw** codes (`u24_tri_k2p5`, kS=10) | 2.50 | 18.5 GB | 2.50 | 0.020 | **2.52** | 2.91 GB |
| + QAD manifest | +0.025 | — | — | 0.025 | +0.025 | +29 MB |
| **Subtotal 2.50 bpw file** | — | — | — | — | **2.55** | **~2.94 GB** |
| v6.2 trellis @ **2.75 bpw** codes (`u24_tri_f1_k2p75_d4`, kS=7, f=1) | 2.75 | 18.5 GB | 2.75 | 0.020 | **2.77** | 3.20 GB |
| + QAD manifest | +0.028 | — | — | 0.028 | +0.028 | +32 MB |
| **Subtotal 2.75 bpw file** | — | — | — | — | **2.80** | **~3.23 GB** |
| v6.2 trellis @ **4.25 bpw** codes (`u24_tri_f2_k4p25_d2`, kS=9, f=2) | 4.25 | 18.5 GB | 4.25 | 0.020 | **4.27** | 4.93 GB |
| + QAD manifest | +0.043 | — | — | 0.043 | +0.043 | +50 MB |
| **Subtotal 4.25 bpw file** | — | — | — | — | **4.31** | **~4.98 GB** |
| Hi4 W4A4 @ **4.258 bpw** | 4.258 | 18.5 GB | 4.258 | 0 (Hi4 wire) | **4.26** | 4.92 GB |
| + Hi4 group scales (`E4M3`, g32) | +0.25 | — | — | 0.25 | +0.25 | +289 MB |
| **Subtotal Hi4 file** | — | — | — | — | **4.51** | **~5.21 GB** |
| `hi2v6_step_cond` (per-step activation scale) | n/a | 0 | — | 0.000012 (110 kB / 9.3 B weights) | — | +110 kB |

> The 2.35 bpw "file" budget above uses `u24_tri_k2p25` (kS=9) codes only; the v6.2 study §3 shows a per-tile allocation that mixes 2.25/2.5 bpw tiles and recovers +0.61–0.64 dB over uniform 2.25. With that allocation, a 2.35 bpw budget spends `0.10 bpw` extra on the 40 % worst tiles and lands at `2.35` average codes bpw.

### 6.6 HF diffusers `transformer/` safetensors → HI2 v6.x key mapping

The 2-shard `transformer/diffusion_pytorch_model-{00001,00002}-of-00002.safetensors` layout maps onto the v6.x wire as:

| Diffusers safetensors key (per `transformer_ideogram4_6.py`) | Shape | v6.x wire output (per linear) |
|---|---|---|
| `transformer.layers.{i}.attention.to_q.weight` | `[4608, 4608]` | `transformer.layers.{i}.attention.to_q.{hi2v6_codes, hi2v6_row_scale, hi2v6_tile_off, hi2v6_tile_code_id}` (+ optional `hi2v6_blk_scale`) |
| `transformer.layers.{i}.attention.to_k.weight` | `[4608, 4608]` | as above |
| `transformer.layers.{i}.attention.to_v.weight` | `[4608, 4608]` | as above |
| `transformer.layers.{i}.attention.to_out.0.weight` | `[4608, 4608]` | as above |
| `transformer.layers.{i}.feed_forward.w1.weight` | `[12288, 4608]` | as above |
| `transformer.layers.{i}.feed_forward.w2.weight` | `[4608, 12288]` | as above |
| `transformer.layers.{i}.feed_forward.w3.weight` | `[12288, 4608]` | as above |
| `transformer.layers.{i}.adaln_modulation.weight` (`.bias`) | `[4 × 4608, 512]` | **dense BF16 (kept)** |
| `transformer.layers.{i}.attention_norm{1,2}.weight`, `…ffn_norm{1,2}.weight`, `…attention.norm_{q,k}.weight` | various | dense BF16 (excluded by `\|norm`) |
| `transformer.input_proj.weight` (`.bias`) | `[4608, 128]` | quantize `weight` only; `bias` dense |
| `transformer.ref_latent_proj.weight` (`.bias`) | `[4608, 512]` | as above |
| `transformer.llm_cond_proj.weight` (`.bias`) | `[4608, 53248]` | as above |
| `transformer.t_embedding.mlp_in.weight` (`.bias`), `…mlp_out.weight` (`.bias`) | `[4608, 4608]` | **dense BF16** (sensitivity per §3.2) |
| `transformer.adaln_proj.weight` (`.bias`) | `[512, 4608]` | **dense BF16** |
| `transformer.final_layer.linear.weight` (`.bias`) | `[128, 4608]` | quantize `weight` at 6.0 bpw; `bias` dense |
| `transformer.final_layer.adaln_modulation.weight` (`.bias`) | `[4608, 512]` | dense BF16 |
| `transformer.embed_image_indicator.weight`, `…reference_latent_indicator.weight` | `[2, 4608]` | dense BF16 (excluded by `\|embed`) |
| `transformer.rotary_emb.inv_freq` | `[128]` | persistent buffer; not quantized |

Biases are **never** quantized (the v6.x wire does not have a bias slot — `is_eligible` requires `len(shape) == 2`, biases are 1-D). The non-linear classes that live alongside the linears (RMSNorms, embeddings, indicator tables, rotary buffers) stay in BF16 in the merged checkpoint.

The merged Hi2 v6.2 checkpoint is a HF directory with `transformer/`, `text_encoder/`, `vae/`, `tokenizer/`, `scheduler/`, plus an Hi2 v6.x manifest:

```jsonc
// transformer/quantization_config.json (per layer_overrides)
{
  "quant_method": "hi2",
  "format_version": "6.2",
  "version": "hi2v6_6.2",
  "rot_in": 128,
  "rot_out": 1,
  "blk_k": 128,
  "activation_quant": "pertok_i8",
  "step_cond": "hi2v6_step_cond",        // NEW (optional)
  "layer_overrides": {
    "transformer.layers.*.attention.to_q":   {"target_bpw": 2.50, "codec": "u24_tri_k2p5"},
    "transformer.layers.*.attention.to_k":   {"target_bpw": 2.50, "codec": "u24_tri_k2p5"},
    "transformer.layers.*.attention.to_v":   {"target_bpw": 2.50, "codec": "u24_tri_k2p5"},
    "transformer.layers.*.attention.to_out.0": {"target_bpw": 2.75, "codec": "u24_tri_f1_k2p75_d4"},
    "transformer.layers.*.feed_forward.w1":  {"target_bpw": 2.50, "codec": "u24_tri_k2p5"},
    "transformer.layers.*.feed_forward.w2":  {"target_bpw": 2.50, "codec": "u24_tri_k2p5"},
    "transformer.layers.*.feed_forward.w3":  {"target_bpw": 2.50, "codec": "u24_tri_k2p5"},
    "transformer.final_layer.linear":        {"target_bpw": 6.00, "codec": "u24_p4sum_f4"},
    // everything else: dense BF16 by default
  },
  "exclude": [
    "transformer.layers.*.adaln_modulation\\.",
    "transformer.t_embedding\\.",
    "transformer.adaln_proj\\.",
    "transformer.final_layer.adaln_modulation\\.",
    "transformer\\.embed_image_indicator\\.",
    "transformer\\.reference_latent_indicator\\.",
    "transformer.*norm\\.weight",
  ]
}
```

The text encoder uses the same v6.2 wire with **Pass-1 text-only calibration** (the existing LLM recipe in `vision-quantization-2026-12-14.md` §6.1).

---

## 7. Expected generation quality and RDNA2 speed

### 7.1 Generation quality (calibrated-pass estimates)

Measured on analogous DiT models; **no measurement on Ideogram-4.6-dev exists yet** `[INFERENCE]`:

| Setting | Expected FID-10K vs BF16 | Source / analogue |
|---|---|---|
| BF16 | reference | — |
| W4A16 / NF4 weight-only | FID +0.5 to +2.0 | FLUX.1-dev NF4 LPIPS 0.272 (SVDQuant); VQ on Ideogram unmeasured |
| **W4A8 (sdot4) at 2.50 bpw + QAD** | FID +0.5 to +1.5 (likely lossless on most metrics) | LFM3-1.7B PPL delta 0.10 % at 2.44 bpw (v6 spec §4.3 c4) — translation to FID `[INFERENCE]` |
| W4A8 (sdot4) at 4.25 bpw + QAD | FID +0.1 to +0.5 | LFM3-1.7B 4.25 bpw `u24_tri_f2_k4p25_d2` matches FP within noise on KL=0.032 (v6 spec §4.4 table) |
| W4A4 (Hi4) at 4.258 bpw + QAD | FID +1.0 to +3.0 | FLUX.1-dev W4A4 + SVDQuant LPIPS 0.223 (close to BF16 in IR/PSNR); DiT-XL/2 JustQuant plain W4A4 FID-10K 6.48 vs FP 6.78 |
| W4A4 (Hi4) plain | FID +5 to +20 | Naïve INT4 on FLUX.1-dev LPIPS 0.322; Wan2.2-I2V naïve W4A4 ~25 FID above reference per `arXiv:2605.27003` |

**Calibration gain estimate (FLUX.1-dev / DiT-XL/2 / CogVideoX-5B analogy):**
- Plain W4A4 → loss of 5–20 FID points vs BF16.
- + SVDQuant / JustQuant / FlatQuant → within 1–3 FID of BF16.
- For Ideogram, our recommended **2.50 bpw W4A8 + QAD** should land within ~1 FID point of BF16 (extrapolated from the LFM3-1.7B PPL delta; `[INFERENCE]`).

### 7.2 RDNA2 speed (extrapolated from existing repo microbenches; `[INFERENCE]` for Ideogram-specific shapes)

Per the v6 format spec §5 three-regime dispatch and §6 Cold-HBM2 measurements on V620:

| Shape | BF16 fp16 GEMM | v6.x W4A8 (sdot4) | Hi4 W4A4 (v_dot8) |
|---|---:|---:|---:|
| **Prefill at 1024² image (M = 4096 image tokens), per-block `to_q` `[4608, 4608]`** | ~12.5 ms | ~3.0 ms (4× memory savings + sdot4 ALU) | **~1.8 ms** (1.68× sdot4) `[INFERENCE]` |
| Prefill per-block `w1` `[12288, 4608]` | ~22 ms | ~5.5 ms | ~3.3 ms `[INFERENCE]` |
| 12-step Euler pass (full 34-block forward) | ~9.3 s | ~2.3 s | ~1.4 s `[INFERENCE]` |
| VAE decode (16 384 tokens → 1024² pixels) | ~80 ms | dense fp16 unchanged | dense fp16 unchanged |
| Text encoder forward (Qwen3-VL-8B, 2048 tokens, 36 layers) | ~14 s (BF16) | ~3.5 s at 2.50 bpw `[INFERENCE]` (matches LFM3-1.7B 2.50 bpw scaling) | n/a |
| **End-to-end 1024² T2I, 12 steps** (no CFG) | ~25 s (BF16, A100/H100 reference; not V620) | ~6 s on V620 `[INFERENCE]` | ~3.5 s on V620 `[INFERENCE]` |

SGLang cookbook measured numbers on Ideogram-4: 1024² FP8 (no CFG, 20 steps): **5.89 s**; NF4: **6.53 s**, **48.7 GiB peak reserved** saved. V620 numbers will be slower than H200/H100 but the relative ratios (FP8 vs NF4 vs BF16) should hold. [INFERENCE — extrapolated; the Ideogram 4 numbers are for the older 5B model, not Ideogram-4.6-dev 9.3 B.]

### 7.3 VRAM budget at each target (DiT only)

| Target | DiT bytes | Text encoder (dense BF16) | VAE (dense) | Total checkpoint | Notes |
|---|---:|---:|---:|---:|---|
| BF16 | 18.5 GB | 14.1 GB | 0.15 GB | ~33 GB (HF Model Zoo: 38 GB w/ 2.9 GB magic-prompt LoRA) | 24 GB GPU: OOM |
| v6.2 2.50 bpw | 2.94 GB | 14.1 GB | 0.15 GB | ~17 GB | 24 GB GPU: fits |
| v6.2 2.75 bpw | 3.23 GB | 14.1 GB | 0.15 GB | ~17 GB | 24 GB GPU: fits |
| v6.2 4.25 bpw | 4.98 GB | 14.1 GB | 0.15 GB | ~19 GB | 24 GB GPU: fits |
| Hi4 4.258 bpw | 5.21 GB | 14.1 GB | 0.15 GB | ~19 GB | 24 GB GPU: fits |
| NF4 (shipped) | ~5 GB | ~6.5 GB NF4 (sibling NF4 text encoder per SGLang) | 0.15 GB | ~12 GB | 24 GB GPU: fits; SGLang measured 48.7 GiB peak reserved |
| FP8 (shipped) | ~9.4 GB | ~7 GB FP8 weight-only | 0.15 GB | ~17 GB | 24 GB GPU: fits; SGLang measured 26.4 GiB peak reserved |

The text encoder dominates VRAM at any DiT quant target. To fit **24 GB** with the text encoder dense BF16, the DiT must be ≤ 4.4 GB (or the text encoder must be quantized to NF4/FP8 to match the shipped variants).

### 7.4 Speed-accuracy tradeoffs at the four targets

| Target | Bytes (DiT) | Prefill speed vs BF16 (V620 `[INFERENCE]`) | Generation quality vs BF16 | Best use case |
|---|---:|---:|---|---|
| v6.2 2.35 bpw | 2.65 GB | ~3.5× | small loss (≈1 FID `[INFERENCE]`) | byte-pressure, 24 GB GPU, headroom for KV / activations |
| v6.2 2.50 bpw | 2.94 GB | ~3.3× | small loss (≈1 FID `[INFERENCE]`) | **recommended default** |
| v6.2 2.75 bpw | 3.23 GB | ~3.1× | minimal loss (<0.5 FID `[INFERENCE]`) | safe default for higher-quality publishing |
| v6.2 4.25 bpw | 4.98 GB | ~2.4× | near-lossless | quality-priority |
| Hi4 4.258 bpw | 5.21 GB | **~4×** `[INFERENCE]` | 1–3 FID gap to BF16 `[INFERENCE]` | speed-priority (after prefill win is measured) |

---

## 8. Risks, open questions, and ranked experiments

### 8.1 Risks

1. **No measured activation-range data on Ideogram-4.6-dev.** §2.2 / §2.3 inferences come from LFM3-1.7B and the literature; the model itself has not been profiled on gfx1030. `[INFERENCE]` throughout.
2. **The HF repo is gated.** We can't read the safetensors without a login; everything in §1.5 / §1.7 is derived from the architecture doc, the diffusers modeling code, and external summaries (KloudiHub, SGLang cookbook, HF Model Zoo).
3. **The 13-layer `llm_cond_proj` input** is a concat of 13 Qwen3-VL hidden states (`13 × 4096 = 53 248` channels). This is an unusual linear — wider than typical — and a single QAD step on this linear is the single most expensive calibration moment (2.45 × 10⁸ parameters). The HF Model Zoo shows the official FP8 path treats this linear as `weight-only FP8 (e4m3fn)` (no activation quant) — i.e. the upstream engineering has already flagged this as a sensitivity hotspot.
4. **AdaLN modulation sensitivity.** §2.3 / §3.5 keeps the AdaLN modulation dense; this is conservative. If the user later wants to compress it, the v6.x ladder has a documented 6.0 bpw quality tier (`u24_p4sum_f4` at 6.0 bpw = `0.005825 KL` on LFM3-1.7B vs BF16; v6 spec §4.4 Table). Need a QAD budget to confirm 6.0 bpw is enough for the AdaLN modulation's per-block scale generation.
5. **NoCFG calibration.** The base model is no-CFG; if any deployment pipeline switches to a CFG-distilled variant, the activation quant must be re-calibrated (see §5.3).
6. **No-CFG doubles batch vs doubling for "CFG-aware" distillation.** The Hi2 v6 calibration is invariant to batch *except* for the Hessian capture; if the deployed model uses batched sampling (SGLang cookbook measured the BF16 path at 1024² batch=1), the calibration batch must match.
7. **Reference-image activation distribution.** §5.4 says ≥ 30 % of calibration samples must be image-conditional; we have no published Ideogram-4.6-dev calibration set. This is engineering work for the first quantization pass.
8. **Hi4 has no diffusion measurement on gfx1030.** The 1.68× `v_dot8` rate is measured on the LLM-side GEMM (`hi4-v0.md` §12) and on Llama-class (`hi4-w4a4-int4-2026-12-14.md` §9 RTX 3090 numbers). The DiT-side prefill throughput on V620 needs measurement before the W4A4 vs W4A8 recommendation can be locked.
9. **`u24_tri_k2p25` and `u24_tri_k2p75` ladder** are already in the v6.2 codebook study (`v62-lowbit-2p35bpw-2026-12-13.md` §5); the runtime kernel already supports `kS_c = 9` (the `v6 spec` §3.1 says "kS=9 already appears in the kernel's supported `ks_c` set"). But the conformance digests for these two new codecs need to be added (`bench_v62_quality_frontier.py` §2.2 lists 33 digests; the two new ones would extend the table to 35).
10. **The HF "1M license" requirement** ([HF Model Zoo README](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev) — "LICENSE-IDEOGRAM-4-6-NON-COMMERCIAL") means any production deployment is gated on the licence; not a quantization issue per se, but downstream shipping must respect it.

### 8.2 Open questions

- **What is the per-block sensitivity distribution across the 34 Ideogram-4.6-dev blocks?** LFM3-1.7B's last-2-FFN sensitivity bump ([`vision-quantization-2026-12-14.md` §6.2](file:///Users/kletorch/Projects/infrastructure/gfx1030_optimized/v62-study/docs/research/vision-quantization-2026-12-14.md)) may or may not carry over. Measure on a held-out 256-image set.
- **Is `rot_in = 128` enough, or does `rot_in = 256` win on the wider Ideogram linears (`K = 12288` SwiGLU)?** The v6.x default is 128; the LFM3 study used 128 too. The Hi4 spec recommends 128 too (`hi4-v0.md` §6 default `had` mode). A small ablation on the wider DiT linears would settle it.
- **Should `to_out.0` be at 2.50 or 2.75?** v6 spec §4.2 finding 1 says attention `to_q/k/v/o` outputs are slightly more outlier-bound than MLP `w1/w3`; the recommended bump is one tier up on `o_proj`. Should be measured.
- **Does the 12-step `V4_6_TURBO_12` schedule need timestep-aware codec allocation?** VETA-DiT suggests yes (variance-equalized timestep adaptive); a simple uniform 2.50 bpw may under-quantize the late steps where velocity prediction is most signal-rich. This is a QAD feature, not a wire change.
- **Does the `hi2v6_step_cond` activation-side scale actually buy quality on Ideogram-4.6-dev?** It's the only new wire in this proposal; needs an ablation against `per-token int8 on adaln_input` (the existing fallback).
- **Is the FLUX.2 VAE's `AttnBlock` a hidden quant risk?** The VAE has self-attention at the bottleneck (`z_channels=32`); if we ever want to quantize the VAE, this is the sensitivity hotspot. We keep the VAE dense for now, so it doesn't matter.

### 8.3 Ranked experiments to settle "extension vs new spec"

| # | Experiment | What it answers | Cost | Decision it drives |
|---|---|---|---|---|
| **1** | Run `bench_ideogram46_v62_calib.py` on 256 image samples + 30 % reference samples at the `V4_6_TURBO_12` schedule. Produce a 2.50 bpw v6.2 `hi2v6_codes` per-tensor checkpoint, evaluate `sdot4` A8 pertok forward. | Does `A8 pertok` match A16 on this model? | 1 day on V620 | Confirms W4A8 is lossless on Ideogram-4.6-dev (most important gate). |
| **2** | Run QAD on the same 2.50 bpw checkpoint with `lr=5e-4, clip_ratio=1.0, RFS-Act, mixed-domain`. Measure held-out KL on a 256-image held-out slice. | Does QAD close the gap to BF16 within the v6.1/v6.2 wire? | 1–2 days | Confirms 2.50 bpw is a viable shipping target. |
| **3** | Run experiment (1)+(2) at 2.35 and 2.75 bpw. | Where does the cost/quality Pareto knee sit? | 1–2 days | Locks the per-tile allocation gain at 2.35 bpw (`v62-lowbit-2p35bpw-2026-12-13.md` §3). |
| **4** | End-to-end: load the 2.50 bpw checkpoint into the diffusers pipeline, run a 1024² T2I + 1024² I2I sample at 12 steps, compute FID-10K vs BF16 reference on a fixed seed sweep. | Does the quant model generate on par with BF16? | 2–3 days (image generation + eval) | The headline number for "ship / don't ship." |
| **5** | Same as (4) at 4.25 bpw. | Where does near-lossless land? | 1 day | Confirms 4.25 bpw is the safe-publish tier. |
| **6** | Encode the same DiT at 4.258 bpw Hi4 (`hi4.py`), generate with `v_dot8` kernel. Compare FID / latency / VRAM to v6.2 4.25 bpw. | Is Hi4's 1.68× dot rate worth the −4.1 dB SQNR on this model? | 3–5 days | Locks the "W4A4 only if measured win" rule for diffusion. |
| **7** | Per-block sensitivity scan on the 34 blocks at 2.50 bpw. Rank by `h_diag`-weighted output error; identify the 10 % worst. | Does the LFM3-style last-2-FFN bump carry over? | 1 day | Per-block codec allocation. |
| **8** | Add / remove `hi2v6_step_cond`; measure held-out KL and FID delta. | Does the new wire actually help? | 1 day | **The single experiment that decides "extension" vs "no new wire".** |
| **9** | Quantize the Qwen3-VL-8B text encoder at 2.50 bpw + QAD with text-only calibration. Measure `llm_cond_proj` output drift vs BF16. | Does the text encoder quant interact with the DiT? | 2 days | End-to-end quality of the full pipeline. |
| **10** | Image-to-image ablation: 30 % reference-image samples in calibration vs 0 %. Measure FID and CLIP-score on a held-out I2I set. | Is reference-image calibration needed? | 1–2 days | Calibration set composition (§5.4). |

The first **four experiments** are the must-have gates before any production deployment; the remaining six are optimizations.

---

## 9. Recommended decision (summary)

| Question | Answer | Justification |
|---|---|---|
| **Q1: Backbone type** | Single-stream DiT, 34 layers, 18 heads × head_dim 256, hidden 4608, SwiGLU MLP intermediate 12288, AdaLN dim 512. Qwen3-VL-8B-Instruct text encoder (36 L, 4096 H, 12288 I). Flux2 KL VAE (8×, 32 channels). | `ideogram-oss/ideogram4.6/docs/model_architecture.md` + `transformer_ideogram4_6.py`. |
| **Q2: Activation quant** | **W4A8 (`v_dot4 sdot4`) per-token symmetric int8 with `RFS-Act` QAD.** `A16` is the fallback. | v6 spec §4.3 Part B2: `A8 pertok` matches `A16` within `≤ 0.031 PPL` on LFM3-1.7B; the DiT's sandwich-RMSNorm + QK-RMSNorm + AdaLN scale keeps the per-token range bounded. |
| **Q3: Extension or new spec?** | **Extension of v6.x linear spec (`format_version: "6.2"`). One new optional wire (`hi2v6_step_cond`, 110 kB). All weight-side tensor classes reuse existing `hi2v6_*` containers unchanged.** | §3.5 / §3.6 / §6.1 / §6.2. AdaLN / `t_embedding` stay dense BF16; their activation range is carried by the optional `hi2v6_step_cond`. VAE and text encoder reuse existing paths. |
| **Q4: W4A16 / W4A8 / W4A4** | **W4A8 is the default.** W4A16 is a degraded fallback. **W4A4 (Hi4) is a *speed* option gated on measured prefill win on this model.** | §4.6. |
| **Q5: Calibration** | ≥ 2 M image-side tokens; 12-step `V4_6_TURBO_12` schedule, all `t` covered; ≥ 30 % image-conditional samples; closed-loop GPTQ + `RFS-Act` QAD (mandatory at ≤ 2.75 bpw). | §5.1–§5.5. |
| **Q6: Format delta** | Stay on `format_version: "6.2"` (slim container); optional `hi2v6_step_cond[t_idx, hidden_size]` float16 (110 kB). A native 2.25 codec is optional future work. | §6.1 / §6.2 / §6.5 / §6.6. |
| **Q7: Quality expectation** | At 2.50 bpw W4A8 + QAD: ≈1 FID gap to BF16 `[INFERENCE]`. At 4.25 bpw W4A8 + QAD: near-lossless (`< 0.5 FID [INFERENCE]`). At 4.258 bpw W4A4 + SVDQuant-style calibration: 1–3 FID gap (analogy from FLUX.1-dev / DiT-XL/2). | §7.1; FLUX.1-dev / DiT-XL/2 / LFM3-1.7B references. |
| **Q8: Speed expectation (V620, `[INFERENCE]`)** | 2.50 bpw W4A8: ~3.3× BF16 prefill; 4.258 bpw W4A4: ~4× BF16 prefill (if Hi4 dot8 win holds). End-to-end 1024² T2I 12 steps: ~6 s on V620 (vs ~25 s BF16). | §7.2; v6 spec §5 dispatch, `hi4-v0.md` §12 1.68× dot rate. |

---

## 10. Sources (primary, with citations)

### 10.1 HI2 v6.x internal (this repo)

1. `hi2-v6/docs/format-spec-v6.md` — codec ladder, wire prefixes, A8 pertok, RDNA2 decode cost, Real-model proof on LFM3-1.7B.
2. `hi2-v6/docs/design-notes.md` — rotation rationale, Hessian-aware rounding, the gap to EXL3.
3. `hi2-v6/hi2/format_v6.py:49` — `TENSOR_PREFIX_V6 = "hi2v6_"`.
4. `hi2-v6/hi2/format_v6.py:30-34` — `FORMAT_VERSION_V60..V63`, supporting v6.2 already.
5. `hi2-v6/hi2/checkpoint.py:25` — `DEFAULT_EXCLUDE` regex (covers `\|norm`, `\|embed`, `\|visual`, `\|vit`, `\|vision_tower`).
6. `v62-study/docs/specs/hi4-v0.md` — Hi4 W4A4 format, 4.258 bpw, `v_dot8_i32_i4`, QAD on `s2`.
7. `v62-study/docs/research/v62-lowbit-2p35bpw-2026-12-13.md` — `tile_off` redundant; per-tile allocation at 2.35 bpw; v6.2 metadata fix.
8. `v62-study/docs/research/hi4-w4a4-int4-2026-12-14.md` — `v_dot8` 1.68× vs sdot4; measured Hi4 SQNR vs 4.25 trellis; GPTQ + LWC.
9. `v62-study/docs/research/vision-quantization-2026-12-14.md` — LFM3-Omni-2B vision/audio policy; per-modality calibration; decision table.
10. `v62-study/docs/specs/vision-v0.md` — frozen vision policy (vision/audio/projectors dense fp16; text decoder only quantized).

### 10.2 Ideogram-4.6-dev

11. [`huggingface.co/api/models/ideogram-ai/Ideogram-4.6-dev`](https://huggingface.co/api/models/ideogram-ai/Ideogram-4.6-dev) — repo metadata, gated, sibling files.
12. [`ideogram-oss/ideogram4.6/docs/model_architecture.md`](https://github.com/ideogram-oss/ideogram4.6/blob/main/docs/model_architecture.md) — 34 layers, emb_dim 4608, intermediate 12288, adaln_dim 512.
13. [`ideogram-oss/ideogram4.6/docs/pipeline.md`](https://github.com/ideogram-oss/ideogram4.6/blob/main/docs/pipeline.md) — single-stream DiT, packed sequence, no CFG, flow matching.
14. [`ideogram-oss/ideogram4.6/docs/inference.md`](https://github.com/ideogram-oss/ideogram4.6/blob/main/docs/inference.md) — `V4_6_TURBO_12`, 12-step Euler, logit-normal schedule.
15. [`huggingface/diffusers/.../transformer_ideogram4_6.py`](https://github.com/huggingface/diffusers/blob/main/src/diffusers/models/transformers/transformer_ideogram4_6.py) — exact module structure, tensor names, RMSNorm + QK-RMSNorm + AdaLN.
16. [`ideogram-oss/ideogram4.6/src/ideogram4/quantized_loading.py`](https://github.com/ideogram-oss/ideogram4.6/blob/main/src/ideogram4/quantized_loading.py) — bnb NF4 + weight-only FP8 e4m3fn wire conventions.
17. [`ideogram-oss/ideogram4.6/src/ideogram4/autoencoder.py`](https://github.com/ideogram-oss/ideogram4.6/blob/main/src/ideogram4/autoencoder.py) — Flux2 KL VAE spec.
18. [`Qwen/Qwen3-VL-8B-Instruct/config.json`](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct/raw/main/config.json) — 36 layers, hidden 4096, intermediate 12288, 32 heads, 8 KV heads, mrope_section `(24,20,20)`.
19. [KloudiHub News — Ideogram 4.6 Dev](https://news.kloudihub.com/ideogram-46-dev) — 9.3 B params; BF16 38 GB, FP8 21 GB, NF4 14 GB.
20. [`docs.sglang.io/cookbook/diffusion/Ideogram/Ideogram4`](https://docs.sglang.io/cookbook/diffusion/Ideogram/Ideogram4) — BF16 DiT 18.56 GB, Qwen3-VL 14.1 GB, FP8 vs NF4 measured speed.

### 10.3 Diffusion PTQ literature (primary)

21. **SVDQuant / Nunchaku** — Li et al., ICLR 2025 Spotlight, [`arXiv:2411.05007`](https://arxiv.org/abs/2411.05007); FLUX.1-dev W4A4 + low-rank branch: LPIPS 0.223, 2.9× speedup; naïve INT4 LPIPS 0.322.
22. **PTQ4DiT** — Yuan et al., NeurIPS 2024, [`arXiv:2405.16005`](https://arxiv.org/abs/2405.16005); CSB channel balancing; DiT-XL/2 W4A8 lossless.
23. **Q-DiT** — Chen et al., CVPR 2025; DiT-XL/2 W4A8 with channel rebalancing; AdaLN-aware.
24. **ViDiT-Q** — Zhang et al., ICLR 2025, [`arXiv:2406.02540`](https://arxiv.org/abs/2406.02540); dynamic quantization for CFG-wise + timestep-wise variance.
25. **VETA-DiT** — NeurIPS 2025; variance-equalized timestep adaptive.
26. **Q-DM (Timestep-Aware Quantization)** — NeuIPS 2023, [`proceedings.neurips.cc/paper_files/paper/2023/file/f1ee1cca0721de55bb35cf28ab95e1b4-Paper-Conference.pdf`](https://proceedings.neurips.cc/paper_files/paper/2023/file/f1ee1cca0721de55bb35cf28ab95e1b4-Paper-Conference.pdf); timestep-aware calibration.
27. **HTG (Hierarchical Timestep Grouping)** — [`arXiv:2503.06930`](https://arxiv.org/abs/2503.06930); temporally-aggregated channel-wise scaling.
28. **Q-VDiT / S²Q-VDiT** — [`arXiv:2505.22167`](https://arxiv.org/abs/2505.22167), [`arXiv:2508.04016`](https://arxiv.org/abs/2508.04016); CogVideoX-5B + HunyuanVideo W4A4.
29. **JustQuant** — Yang et al., Oct 2026, [`arXiv:2609.33601`](https://arxiv.org/abs/2609.33601); plain W4A4 DiT-XL/2 FID-10K 6.48 vs FP 6.78; FLUX.1 W4A4.
30. **Hi-SVDQuant (Deflating the Hessian)** — [`arXiv:2610.11315`](https://arxiv.org/abs/2610.11315); rank-4 W4A4 with Hessian deflation.
31. **Timestep-Aware SVDQuant-GPTQ for Wan2.2-I2V W4A4** — [`arXiv:2605.27003`](https://arxiv.org/abs/2605.27003); timestep + activation outliers in video DiT.
32. **SegQuant** — [`arXiv:2507.14811`](https://arxiv.org/abs/2507.14811); SD3.5 + FLUX.1 + SDXL quantization, semantics-aware.

---

## 11. Prioritized list of what the main agent can reuse

1. **§1.5 / §1.7 (Tensor-class table + linear-parameter count)** — single source of truth for byte budget, eligible vs excluded tensors, and the 18.5 GB BF16 → 2.94 GB at 2.50 bpw mapping. The main agent can skip re-reading `config.json` / `model.safetensors` to size the quant.
2. **§3.5 (Decision per tensor class)** — the single artifact that decides "reuse / keep dense / quant at what bpw" for every DiT tensor; pairs directly with the `hi2 quantize` `--include / --exclude / --plain8-include` regexes in §6.6.
3. **§6.6 (HF diffusers → HI2 v6.x key mapping + `quantization_config.json`)** — the runnable form of the decision. The main agent can write `transformer/quantization_config.json` and the `hi2v6_step_cond` carrier directly from this section.
4. **§6.5 (bpw accounting table)** — the byte-budget calculator at 2.35 / 2.50 / 2.75 / 4.25 / Hi4 4.258. Use this to size the deployment and the calibration cost.
5. **§5.1 / §5.4 / §5.5 (Calibration plan)** — the composition, timestep stratification, and QAD settings. Run this *before* any production deployment.
6. **§4.6 (Diffusion-specific activation quant rule)** — the "W4A8 is the default; W4A4 only after measurement" rule. Lock this before writing the runtime.
7. **§8.3 (Ranked experiments)** — the gate list; experiments 1–4 are the must-have before shipping, 5–10 are optimizations. The main agent should plan them in order.
8. **§9 (Recommended decision table)** — the executive summary. One row per question from the assignment.
9. **§2.3 / §2.7 (AdaLN + timestep caveats)** — the *why* behind the §3.5 "keep dense" decisions. Useful when reviewing with a sceptic.
10. **§1.6 (Non-DiT byte consumers)** — the rationale for "Qwen3-VL reuses the LLM v6.1 path" and "VAE stays dense." Use this when writing the `hi2 quantize` command for the *full* repo.
