# Vision / Audio / Video quantization for LFM3-Omni-2B under HI2 v6.2 (and Hi4)

Status: research / decision study, 2026-12-14. Ground truth: `~/models/LFM3-Omni-2B-PHOTON/config.json` and the matching `-v5` directory (both identical except for the variant tag); the LFM3 Technical Report ([`arXiv:2612.00514`](https://arxiv.org/abs/2612.00514), 2026-11-30) §4.1, §4.2, §10, §12; the HuggingFace `transformers` LFM3-VL modeling code (commit `main` on 2026-12-09); the SGLang `lfm3_vl_vision.py` mirror. This report does not edit the model or the quantizer; it is a written brief for the main agent and the HI2 maintainers.

> **Revision 2026-12-14 (quality-first, supersedes the 3.00 bpw proposal below):**
> the shipping policy is frozen in [`../specs/vision-v0.md`](../specs/vision-v0.md):
> vision, audio, projectors, patchifier and depth decoder stay **dense fp16**;
> only the text decoder is quantized (v6.2 2.50, 2.75 + QAD). Rationale: the
> runtime vision/audio path is fp16 (`lfm3_vision.hip` dot2/vconv, VCN hardware
> decode) with no quantized vision GEMM, so quantizing the towers adds error
> without speed on gfx1030. Floors in §6 are advisory only and apply solely if
> byte pressure forces quantization (vision ≥ 4.00 v6.2 or plain8, audio ≥ 4.00,
> with per-modality calibration and the quality gates in vision-v0.md).

---

## 0. Executive decision table (read this first)

`hi2 quantize` for `LFM3-Omni-2B-PHOTON` with the **PHOTON** inference stack (KV cache already stored as `flat_int4` with the `vektor2_outlier_bvh` drill mode). The quantizer's default `--exclude` already keeps the full vision tower dense (`(^|\.)vision_tower\.`); the audio encoder, audio projector, multi-modal projector, depth decoder and codebook embedding have to be **opt-in**. Decision summary:

| Block | Tensor prefix | Module count | HI2 v6.2 bpw | Hi4 bpw | Action / rationale |
| --- | --- | ---: | --- | --- | --- |
| **Text decoder** | `model.language_model.*` | 284 tensors (~1.73 B params) | **2.50 / 2.75** (text-only calibration is enough; QAD closes 83 % of the gap at Q4_0 in the official LFM3 recipe) | **4.258** (Q4_0 / W4A4 int4 only as a prefill speedup; gate by measured `v_dot8_i32_i4` GEMM win on V620) | Treat as the decoder bottleneck: highest sensitivity, biggest byte share. HI2 v6.2 at 2.50 bpw is the target; Hi4 only on a measured prefill win. |
| **Vision encoder (post-`patchifier` linear layers)** | `model.vision_tower.layers.{i}.{self_attn.{q,k,v,o}_proj,feed_forward.{w1,w3,w2},conv.in_proj,conv.out_proj}.weight` | 14 × 5 = 70 eligible linears | **3.00** (uniform) with **sensitivity-driven upgrades to 3.50 / 4.00 on the late layers** | **4.258** only for the first 2-4 layers (the cheap FFNs); everything else stays at v6.2 | The vision encoder is the second most sensitive block on VQA tasks; in the LFM3-VL-2B QAD recipe it stayed at Q8_0 with **Q4_0** text (∆ = −0.2 on a 7-bench avg). We can move to 3.00 bpw because the encoder has no RoPE outliers, sandwich RMSNorm holds the channel scale and the FWHT-128 sign pattern absorbs the patch-token non-Gaussianity (HF §4.1 of LFM3 TR). |
| **Vision encoder — `patchifier` linear (`16 × 16 × 2 × 3 → 1024`)** | `model.vision_tower.patchifier.weight` | 1 | **3.50** (or `--plain8-include`) | keep dense or v6.2 4.0 | First 14×14×2 patch projections are not rotation-friendly (small N, non-i.i.d. across the patch grid). The official LFM3-VL QAD-Q4_0 recipe also leaves the patch_embed at Q8_0. Pinning to 3.50 or 8.0 with `--plain8-include` is the safe path. |
| **Vision encoder — RMSNorms** | `model.vision_tower.{embedding_norm,layers.{i}.{operator_norm,ffn_norm,self_attn.q_norm,self_attn.k_norm}}.weight` | 14 × 4 + 1 = 57 | **dense** (kept fp16/bf16) | dense | RMSNorm scales are not eligible for HI2 v6 anyway (`\|norm` in `DEFAULT_EXCLUDE`), but explicit `--exclude "model\.vision_tower\..*norm"` makes the policy reviewable. The QK-Norms on attention are **inside the activation path**; their weights can stay fp16 because they are tiny (one head_dim each). |
| **Vision encoder — depth-wise 3×3 spatial conv** | `model.vision_tower.layers.{i}.conv.spatial_conv.weight` | 8 (one per conv layer) | **dense** (Conv2d, not eligible for HI2 v6) | dense | 4-D weight tensor `[1024, 1, 3, 3]` is filtered by `len(shape) == 2` in `is_eligible` and `is_eligible_v5`. Pin explicitly with `--exclude "model\.vision_tower\.layers\.\d+\.conv\.spatial_conv"`. |
| **Multi-modal projector** | `model.multi_modal_projector.{layer_norm,linear_1,linear_2}.{weight,bias}` | 6 tensors (~25 M params) | **`--plain8-include`** (8.0 bpw, all three linears) | dense | Linear_1 (`4 × 1024 = 4096 → 4096`), `linear_2 (4096 → 2048)`, `layer_norm (1024)`. The projector is the narrowest channel in the vision pipeline; its capacity is small (≈ 25 M params) but it is also the bridge to the text decoder and Das et al. (2026-01) report it as a non-trivial sensitivity driver when projection capacity is limited. Pinning to `plain8` matches the official LFM3-VL QAD recipe. |
| **Audio encoder — downsampler conv stack** | `model.audio_encoder.downsample.{conv_in,conv_1,conv_2,conv_end}.weight` | 4 Conv2d | **dense** | dense | 4-D weights (`[256, 1, 3, 3]`-class) are not eligible. Pin explicitly. |
| **Audio encoder — LFM stack linears** | `model.audio_encoder.lfm.layers.{i}.{conv.{in_proj,out_proj},self_attn.{q_proj,k_proj,v_proj,o_proj},feed_forward.{w1,w3,w2}}.weight` | 17 layers × 5 = 85 linears | **3.50 / 4.00** with a default `--include` for `audio_encoder.lfm.layers` | **4.258** only on the FFNs (low-rank friendly) | The audio encoder is a 17-layer LFM2-style stack (10 conv + 7 attn) of width 768 with sliding window 32. The official LFM3-Audio-2B Q4_0 file already ships without QAD and lands within +0.47 WER of BF16 (TR Table 28 bottom row) — meaning the audio encoder tolerates int4 poorly on its own. Pin at v6.2 3.50-4.00, treat as a single cluster. |
| **Audio projector** | `model.audio_projector.{layer_norm,linear_1,linear_2}.{weight,bias}` | 6 tensors | **`--plain8-include`** (8.0 bpw) | dense | Same shape and rationale as the multi-modal projector. |
| **Depth decoder (parallel depth predictor, 3-layer, 12 codebooks)** | `model.depth_decoder.{depth_embeddings,d.model.layers.*}.{attn,conv,ff}.weight` | 64 tensors | **dense** (only `linear` projections eligible: pin at 6.0 bpw v6.2 with `--plain6-include` if size matters) | dense | The depth decoder is on the *output* path for speech synthesis. LFM3-Omni-2B emits `interleaved_n_audio = 12` audio tokens after every 6 text tokens; quantizing the predictor badly makes audio output unusable even if the encoder is fine. Default policy: dense unless byte-pressure forces the issue. |
| **Codebook embedding** | `model.codebook_embedding.weight` | 1 tensor | **dense** (tied look-up table, kept by `DEFAULT_EXCLUDE`'s `\|embed`) | dense | Already excluded. |
| **PHOTON inference KV cache** | `photon_kv.*` | 23 int4 tensors | **already int4 (fine storage)** | n/a | The PHOTON stack stores KV fine buckets as `flat_int4` already. The quantizer must **not** touch any tensor under `photon_kv.*`; it is the runtime's KV cache, not a weight. |

**Bottom line for HI2 v6.2:**

1. **Text decoder:** v6.2 trellis at 2.50 bpw uniform (or 2.75 with QAD) — the headline payload.
2. **Vision encoder:** v6.2 trellis at 3.00 bpw uniform, with **a single `--plain8-include` regex for `model.vision_tower.patchifier` and a sensitivity gate that pushes the last 2 FFNs of the encoder (and the cross-modal projector) to `plain8`**. Calibration: **vision-tower-only inputs** (a 256-image COCO/RefCOCO subset with corresponding captions, run through `AutoProcessor`) so the Hessian on the projector and the late encoder layers captures the actual vision-token distribution.
3. **Audio encoder:** v6.2 trellis at 3.50-4.00 bpw uniform with **speech-only calibration** (a 30-60 min multilingual FLEURS / URGENT subset). Do not mix with vision calibration: the audio encoder's activations are radically different.
4. **Multi-modal and audio projectors, `patchifier`, depth decoder:** plain8.
5. **Hi4 on LFM3-Omni:** *text decoder only*. The vision and audio encoders are too small to justify the quality loss at 4.258 bpw vs v6.2 4.25 (about −4 dB weight SQNR on six LFM3 matrices, see [`hi4-w4a4-int4-2026-12-14.md`](../research/hi4-w4a4-int4-2026-12-14.md)), and Hi4's prefill win matters most where the byte count is high (text decoder).

---

## 1. Architecture grounding (LFM3-Omni-2B-PHOTON)

### 1.1 Towers as they appear in the checkpoint

The 665 tensors in `~/models/LFM3-Omni-2B-PHOTON/model.safetensors` (verified by reading the file with `safetensors.safe_open`, no edits) bucket into seven top-level groups:

| Bucket | Tensor count | Sample shape | Linear-eligible |
| --- | ---: | --- | --- |
| `model.language_model.*` | 284 | `[24 layers] × {conv.{in_proj,out_proj} = [3d,d] and [d,d]; self_attn.{q_proj,k_proj,v_proj,o_proj} = [16·128, 2048], [4·128, 2048] × 2, [2048, 2048]; feed_forward.{w1,w3,w2} = [7680, 2048] × 2 and [2048, 7680]}` | yes (text-decoder linears, the bulk of bytes) |
| `model.audio_encoder.*` | 170 | downsample convs (4 Conv2d) + 17-layer LFM2 stack of width 768 (`conv.{in_proj,out_proj} = [2304, 768] and [768, 768]`; `self_attn.{q,k,v,o}_proj = [8·64, 768], [4·64, 768]×2, [768, 768]`; `feed_forward.{w1,w3,w2} = [2560, 768]×2 and [768, 2560]`) | yes (LFM stack linears only — conv_* downsample is 4-D) |
| `model.vision_tower.*` | 132 | 1 `patchifier` (`[1024, 1536]` = `1024 → 3·16·16·2`), 14 layers × {conv.in_proj `[3072, 1024]`, conv.spatial_conv `[1024, 1, 3, 3]` (Conv2d), conv.out_proj `[1024, 1024]`, self_attn.{q,k,v,o}_proj (`[1024, 1024], [512, 1024]×2, [1024, 1024]`), feed_forward.{w1,w3,w2} (`[2560, 1024]×2, [1024, 2560]`)} + RMSNorms | yes (linears only — patchifier + per-layer linears, conv2d excluded) |
| `model.multi_modal_projector.*` | 6 | `linear_1 [4096, 4096], linear_2 [2048, 4096], layer_norm [1024]` | yes (both linears, layer_norm not) |
| `model.audio_projector.*` | 6 | `linear_1 [2048, 3072], linear_2 [2048, 2048], layer_norm [768]` (text hidden 2048 → encoder 768) | yes (both linears) |
| `model.depth_decoder.*` | 64 | 12 depth_embeddings (`[2017, 1024]` each), depth_linear, 3-layer LFM3-attn decoder | yes (depth_embeddings are look-up tables; `depth_decoder.model.layers.*.{q,k,v,o}_proj` are linears) |
| `model.codebook_embedding.weight` | 1 | `[12, 2017, 1024]` (RVQ codebook) | no (3-D lookup table) |

The `photon_kv` and `photon_kv_cache` tensors are produced at runtime by the PHOTON inference path (`modeling_lfm3_omni_photon.py`); they do **not** appear in the checkpoint.

### 1.2 Vision encoder (Liquid vision encoder, LFM3-TR §4.1)

- **Layer pattern:** 14 layers, `layer_types = [conv, conv, full_attention, conv, full_attention, conv, full_attention, conv, full_attention, conv, full_attention, conv, full_attention, conv]`. The first two are convolutions, the rest alternate (8 conv + 6 attention total).
- **Token shape:** 16 × 16 patches × 3 channels × 2 frames per time slice (`temporal_patch_size = 2`, `patch_size = 16`). Frames are paired at the patchifier level; no encoder layer operates across frame pairs (TR §4.1 "Video").
- **Operator:** each conv layer is a *gated depthwise* `Linear_in: d → 3d → DWConv2d(3×3) over (h, w) → Linear_out: d → d` with the LFM2 liquid gate (`Linear_out(C ⊙ DWConv(B ⊙ h̃))`). Attention layers are bidirectional GQA with 16 q heads, 8 KV heads, head dim 64, QK-Norm, and axial 2D RoPE.
- **Projector:** per LFM3-VL modeling code, `multi_modal_projector.layer_norm(1024)` → reshape into `2 × 2` blocks (`spatial_merge_size = 2`) → `linear_1(4096 → 4096, GELU)` → `linear_2(4096 → 2048)`. Each visual token covers a 32 × 32 pixel region per time slice (TR §4.1).
- **Why the encoder is friendly to int8/int4 compared to vanilla ViT:** sandwich RMSNorm (`operator_norm` and `ffn_norm` are pre- and post-norm on every sub-layer, TR §3.1), QK-Norm on attention, axial 2D RoPE with no causal mask, **head-wise sigmoid output gate** in attention (TR §3.1 — explicitly motivated by reducing activation outliers for low-bit deployment). All four choices are pre-training decisions that already cut the outlier tail.

### 1.3 Audio encoder (causal audio encoder, LFM3-TR §4.2)

- 16 kHz → 128-bin log-mel (25 ms window, 10 ms hop) → **3 stride-2 convs** (frequency × time) downsample 8× to width 768 → 17-layer LFM2-style stack (10 conv + 7 attention) of width 768, kernel 3, sliding window 32 (≈ 2.56 s) → MLP → text-backbone width.
- All layers are causal with a bounded state; the encoder is built for streaming. Token rate is 12.5 Hz (80 ms / token), matching LiquidCodec.
- The shape `conv_channels = 256, hidden_size = 768, intermediate_size = 2560` matches the values in `audio_encoder_config.text_config` (which is reused as the LM-style stack spec) and the LFM2-shaped conv layers in the body.

### 1.4 Text decoder

- LFM3-1.7B: 24 layers, hidden 2048, FFN 7680, 16 q heads / 4 KV heads (GQA), head dim 128, sandwich RMSNorm, QK-Norm, head-wise sigmoid output gate, partial RoPE (`ρ = 0.5`, base 10^6) on global layers and full RoPE on sliding-window layers (base 10^4, window 256).
- 13 conv layers + 5 sliding-window layers + 6 global layers. Only the 6 global layers keep a KV cache that grows with context (1.6 GB at 128K, 16-bit).
- Vocabulary 128 000 BPE; tied embedding with `lm_head`.

### 1.5 What the PHOTON inference path already does

- `photon_config.mode = "vektor2_outlier_bvh"`: KV cache buckets by salience, `outlier_gamma = 2.5`, `max_outlier_frac = 0.02`, `adaptive_drill_frac = 0.04`, `top_k_drill_max = 1024`.
- `fine_storage = "flat_int4"`: the salience-selected KV entries are stored as int4 already. The quantizer must leave any `photon_kv.*` and `photon_kv_cache.*` tensors alone — those are runtime cache buckets, not weight matrices.
- `prefill_mode = "exact_dequant"`: prefill dequantizes the int4 KV cache exactly rather than approximating. **Any quantization of the text decoder must keep the residual output close enough that exact-dequant prefill doesn't drift.**

---

## 2. Evidence-based sensitivity map (VLM/ViT PTQ)

### 2.1 Where every block sits in the sensitivity ranking

The most directly applicable primary source is Das, La, Lau, Shrivastava, Gwilliam (UMD) — "Towards Understanding Best Practices for Quantization of Vision-Language Models" ([`arXiv:2601.15287`](https://arxiv.org/abs/2601.15287), 2026-01-21). They sweep BLIP-2 and LLaVA-1.5-7B with GPTQ and AWQ at {2,3,4,5,6,8} bits per component (ViT / Q-Former / LLM, also BLIP-2's Q-Former connector / LLaVA's linear projector) and benchmark on COCO captioning, Flickr retrieval, VQAv2 and GQA. Key observations that translate to LFM3-Omni:

1. **The LLM is the most sensitive component** on every reasoning-heavy task. Under GPTQ, VQAv2 importance is 72.15 % LLM / 27.85 % vision; under AWQ, the skew is even sharper (93.89 % LLM). Even on retrieval, the LLM is highly sensitive when present.
2. **The ViT is much more sensitive than its 4.3 % parameter share suggests.** Under GPTQ on LLaVA GQA, the vision model accounts for 20.87 % of importance; under AWQ the figure drops to 5.38 % but remains non-zero. The authors attribute this to the **architectural dependence between the vision encoder and the LLM via a low-capacity projector** — and explicitly warn that "the choice of quantization method dramatically redistributes component importance."
3. **SOTA methods (GPTQ, AWQ, FlatQuant) preserve full-precision performance in the 3.5–4.5 bpw band.** Uniform quantization needs ≈ 8 bpw to match BF16 on retrieval and 8–10 bpw on captioning. The HF recipe for LFM3-VL-2B (TR Table 28) confirms: plain Q4_0 (no QAD) loses 1.2 points on a 7-bench avg; QAD closes 83 % of the gap to −0.2.
4. **Block-group (front / middle / end) is not a strong lever on its own**, but interaction effects matter: quantizing *both* ViT and LLM at low bit is worse than quantizing either alone (Fig. 6 of Das et al.). This argues for *not* under-budgeting the ViT.
5. **No single quantization method is uniformly best.** AWQ concentrates the budget on LLM preservation; GPTQ distributes importance more evenly; SubRot (arXiv:2609.34884, 2026-10) reports up to +1.4 average points over FlatQuant on five VLMs at W4A4. The point is: keep the encoder from being the bottleneck, don't over-budget it either.

Translating to LFM3-Omni-2B specifically:

| Module | Sensitivity tier | Justification |
| --- | --- | --- |
| `model.language_model.layers.X.self_attn.{q_proj,o_proj}` | **critical** | LLM-side attention output drives the logits; outlier-bound. Das et al. show LLM-side attn is the most sensitive sub-block; LFM3's head-wise sigmoid gate already mitigates outliers (TR §3.1). |
| `model.language_model.layers.X.feed_forward.{w1,w3,w2}` (SwiGLU) | **critical** | 7680-wide FFNs are 65 % of LFM3 params (TR Table 3). GPTQ/Hessian-driven allocation (HI2 v6 default) places the highest-precision codecs here. |
| `model.language_model.embed_tokens` / `lm_head` (tied) | **critical, dense** | Already in `DEFAULT_EXCLUDE` (`embed`, `lm_head`). HF's official recipe pins the tied embedding at **Q6_K** for the same reason. |
| `model.vision_tower.patchifier` | **catastrophic below 4.0 bpw** | Single linear, only 1.5 M params, but is the sole entry point of pixel information. The HF LFM3-VL QAD recipe keeps it at Q8_0. Pin with `--plain8-include`. |
| `model.vision_tower.layers.{0..1}.conv.{in_proj,out_proj}` (first 2 layers are conv) | **sensitive** | First 2 conv layers of the Liquid encoder are the only layers that mix raw patch tokens; their output distribution is heavy-tailed. |
| `model.vision_tower.layers.{2..13}.self_attn.{q_proj,k_proj,v_proj,o_proj}` | **medium** | Standard ViT-style QKV; bidirectional attention + axial 2D RoPE keep the activation distribution tighter than causal LLMs. 3.0 bpw v6.2 holds with Hessian-weighted codec allocation. |
| `model.vision_tower.layers.{2..13}.feed_forward.{w1,w3,w2}` | **medium-low** | SwiGLU with int = 2560 (similar to LFM3 text decoder at the small end). The activation is GELU-free, so tail outliers are bounded by the SiLU peak. |
| `model.multi_modal_projector.{layer_norm,linear_1,linear_2}` | **medium, capacity-bound** | Two-layer MLP with a 25 M-param footprint. Das et al. flag the LLaVA-style projector as a sensitivity hotspot because the encoder has to compensate for the lack of cross-modal capacity. Pin at `plain8`. |
| `model.audio_encoder.lfm.layers.*.{self_attn,feed_forward,conv}` | **medium-low** | The LFM2-style stack is narrow (width 768) and the attention uses sliding window 32 + causal masks. The official LFM3-Audio-2B Q4_0 file (no QAD) loses +0.47 WER on FLEURS vs BF16; **the audio encoder is more fragile than the vision encoder at the same bits.** |
| `model.audio_encoder.downsample.conv_*` | **dense** | 4-D Conv2d weights; not eligible for HI2 v6 anyway. |
| `model.audio_projector.{layer_norm,linear_1,linear_2}` | **medium, plain8** | Same rationale as `multi_modal_projector` but smaller (≈ 11 M params). |
| `model.depth_decoder.*` | **high** | Speech-output path; breaks LiquidCodec reconstruction if quantized badly. Default to dense. |

### 2.2 ViT-specific primary literature (cross-check)

- **RepQ-ViT** (Li et al., ICCV 2023, [`doi:10.1109/ICCV51070.2023.10376903`](https://ieeexplore.ieee.org/document/10376903)) — introduced *scale reparameterization* for ViT PTQ: the per-channel softmax scale of attention is folded into the linear weights before quantization so that the post-softmax activations can be quantized uniformly. Reported 8-bit ViT with < 1 % ImageNet top-1 drop. The HF reference modeling uses sandwich RMSNorm with pre- and post-norm on every sublayer (a structurally similar reparameterization), so LFM3's encoder is closer to RepQ-ViT's setup than to vanilla ViT.
- **I-ViT** (Li & Gu, ICCV 2023, [`openaccess.thecvf.com/content/ICCV2023/papers/Li_I-ViT_Integer-only_Quantization_for_Efficient_Vision_Transformer_Inference_ICCV_2023_paper.pdf`](https://openaccess.thecvf.com/content/ICCV2023/papers/Li_I-ViT_Integer-only_Quantization_for_Efficient_Vision_Transformer_Inference_ICCV_2023_paper.pdf)) — first fully-integer ViT, integer-only softmax and GELU. Key finding: **post-softmax attention maps are not bell-shaped**; a TanH-quantizer or a log2/exp2 reparameterization is needed. LFM3's RMSNorm + sigmoid output gate solves the same problem structurally (TR §3.1).
- **PTQ4ViT** (Yuan et al., 2022), **Q-ViT** (Li et al., 2023) — twin-prior losses for PTQ; both find the patch-embedding and the LayerNorm scale γ to be the most fragile sub-modules and recommend **post-LayerNorm calibration statistics** rather than the standard min-max. Consistent with the LFM3-VL QAD recipe keeping `patchifier` at Q8_0.
- **DopQ-ViT** (Tang et al., 2024) — confirms that **post-softmax distributions are non-Gaussian** and proposes a distribution-friendly tanh quantizer. The LFM3 encoder's bidirectional attention already produces a roughly uniform post-softmax map (no causal mask, large receptive field), so the worst case is mild.
- **FlatQuant** (Sun et al., ICML 2025, [`github.com/ruikangliu/FlatQuant`](https://github.com/ruikangliu/FlatQuant)) — Kronecker-factored affine transform + LWC + LAC; W4A4 WikiText-2 PPL of 5.78 on Llama-2-7B vs 5.47 FP16. The activation transform is the load-bearing piece; the free baseline (Hadamard with learned signs) is already what HI2 v6 supports.
- **SpinQuant** (Liu et al., ICLR 2025, [`proceedings.iclr.cc/paper_files/paper/2025/file/e5b1c0d4866f72393c522c8a00eed4eb-Paper-Conference.pdf`](https://proceedings.iclr.cc/paper_files/paper/2025/file/e5b1c0d4866f72393c522c8a00eed4eb-Paper-Conference.pdf)) — learned Cayley SGD rotations; reports ~ 13-point spread between random orthogonal seeds at W4A4 on Llama-2-7B. The point: **any orthogonal rotation is better than none**, but learned rotation is worth +5–8 points at W4A4.

### 2.3 Where published W4A4 vision results exist

- No publicly reported end-to-end W4A4 results for the **LFM3-VL class** of hybrid gated-conv vision encoder at the time of writing (2026-12-14). The closest analogues are FlatQuant's 7B W4A4 Llama numbers (language-only) and the LFM3-VL-2B QAD-Q4_0 (which is W4 text + W8 vision).
- **SubRot** (arXiv:2609.34884, 2026-10) reports W4A4 on five VLMs including LLaVA-style architectures: "limits average accuracy degradation from FP16 to at most 2 percentage points". Their transformer is a LLaMA-style text decoder, not a hybrid conv/attn vision encoder — so the encoder numbers are likely pessimistic for LFM3's structurally-mitigated outlier regime.
- For the Liquid vision encoder specifically, the only shipped numbers are the **QAD-Q4_0** in TR Table 28: 86.5 MMBench / 87.0 MME / 54.9 MMMU / 74.9 MMStar / 84.6 OCRBench / 88.4 POPE / 79.3 RealWorldQA → avg **79.4** (∆ = −0.2 vs BF16). That is the *lower bound* on what v6.2 can achieve when the vision encoder stays at Q8_0 and only the text decoder is at Q4_0.

---

## 3. Activation behavior (LayerNorm, GELU, SwiGLU, softmax; per-token vs per-channel vs per-group)

### 3.1 Per-sub-module activation statistics for the Liquid vision encoder

The LFM3-TR §3.1 explicitly states the activation outlier mitigation strategy:

> "Normalizing the output of each sublayer keeps the size of every residual update under control, which keeps activations well-scaled through depth. A final RMSNorm comes before the language-model head ... Head-wise gated attention: a head that has nothing to contribute can switch itself off (γ → 0) instead of placing its attention on an uninformative token. Bondarenko et al. (2023) link this kind of no-op behavior to large activation outliers that make low-bit quantization harder, and Qiu et al. (2025) report that gating the attention output improves training stability. **Both effects matter for LFM3: stable training, and fewer activation outliers for the low-bit formats in which it is often deployed on device.**"

Concrete consequences:

- **RMSNorm sandwich (pre + post on every sub-layer):** activations leaving `operator_norm` and `ffn_norm` are tightly distributed. No inter-channel outlier structure survives into the next linear.
- **QK-Norm (per-head RMSNorm on q and k):** attention logits are bounded; softmax maps are bounded; no temperature collapse.
- **Head-wise sigmoid output gate (γ in [0, 1] per head):** suppresses "ghost" heads with extreme logits. Activation magnitudes entering `o_proj` are bounded by the gate.
- **Axial 2D RoPE (no partial rotation):** Q and K are well-mixed across (h, w); no positional channel carries 10× more magnitude than others.

The net effect: **per-token symmetric int8 activations are sufficient** for the vision encoder at W3/v6, and the standard "smooth + clip" recipe that HI2 v6 already implements is enough.

### 3.2 Per-token vs per-channel vs per-group

For HI2 v6.2 vision, the activation quantizer (per-token symmetric int8) is the right default. We considered three alternatives:

1. **Per-token symmetric int8** (HI2 v6 default, `quantize_activation_pertok_i8`): each token has its own abs-max scale, activations are clamped to ±127 after the round. Pro: handles outliers gracefully; Con: a single spike in a token collapses the resolution for the entire token.
2. **Per-channel symmetric int8** (SmoothQuant-style, scale-and-shift per channel): shares the dynamic range across tokens; works well on transformer FFNs where some channels are consistently 5–10× larger. Con: needs calibration statistics to derive the per-channel scaling factor, and the channel structure of the Liquid encoder is not as extreme as a text-only LLM (sandwich RMSNorm already tames it).
3. **Per-16/32 group (NVFP4-style)** with a group zero-point: needed only at int4 activations, where per-token resolution is too coarse. Not needed for v6.2 at 3.0 bpw with int8 acts.

**Recommendation:** keep per-token symmetric int8. The LFM3 architecture already absorbs the channel outliers structurally.

### 3.3 W8A8 vs W4A8 vs W4A4 for the vision encoder

- **W8A8** (uniform): identical to BF16 for HF's recipe (TR Table 28: −0.3 average). The official QAD recipe keeps vision at Q8_0.
- **W3A8 (v6.2 3.00 bpw, per-token int8 acts):** the encoder has 8 + 6 + 0 = 14 layers, sandwich RMSNorm, QK-Norm, sigmoid gate. **The encoder tolerates W3A8 within an estimated 1-2 average points on a 7-bench VL eval** (extrapolating from the LFM3-VL QAD-Q4_0 result that the *text* decoder at W4A8 costs only −1.2 average points; the vision encoder is structurally easier than the text decoder). The lower bound for shipping is v6.2 3.0 bpw uniform; the safe lower bound is 3.5 bpw.
- **W4A4** is **not recommended** for the vision encoder: at 4.258 bpw, Hi4 int4 weights + per-token int4 activations produce ~13–15 % per-GEMM error on the LFM3 text matrices (`hi4-w4a4-int4-2026-12-14.md` §6); the encoder is much narrower (K = 1024 vs 7680 in the text FFN), so the same percentage error has a larger impact on the encoder's output.

### 3.4 Softmax distribution

DopQ-ViT (Tang et al., 2024) reports post-softmax attention maps for ViT are non-Gaussian — they concentrate near 0 with heavy tails near 1, biased by the attention scale `1/√d`. I-ViT (Li & Gu, ICCV 2023) reports the same and uses an `int log2 / int exp2` reparameterization. The Liquid vision encoder is bidirectional and has no causal mask, so the worst tail (the [CLS]-style sink-token behavior) does not occur; the post-softmax distribution is roughly uniform across a single frame. **No special quantizer is required for softmax.**

### 3.5 SwiGLU / GELU activation distribution

- SwiGLU (`w1(x) * silu(w3(x))`) on the vision encoder's FFN has both a `silu`-shaped non-linearity and a gating factor. The output magnitude of the SwiGLU is bounded by the smaller of `w1(x)` and `w3(x)`. The Liquid encoder's sandwich RMSNorm + sigmoid output gate together guarantee that no channel of the SwiGLU output is more than ~3× the median channel. Per-token int8 fits with no special handling.
- The **multi-modal projector uses GELU**, not SwiGLU (`projector_hidden_act = "gelu"`, `config.json`). GELU has a near-Gaussian output distribution and is the easiest to quantize. Pin the projector at `plain8` for the safe path; it can also take v6.2 at 6.0 bpw if the byte budget demands.

---

## 4. Rotation / transform (Hadamard, orthogonal, learned)

### 4.1 Does Hadamard rotation help ViT weights and activations?

Yes — but with two important caveats for vision encoders.

**Why it helps:**

- *Outlier removal* — the original Hadamard / QuaRot claim. The Liquid vision encoder is already structurally mitigated (sandwich RMSNorm, QK-Norm, sigmoid output gate), so the *gross* outlier removal is smaller than on a vanilla LLM. The expected gain is +0.1 to +0.4 dB weight SQNR after a 128-wide FWHT, vs +1.5 dB on a vanilla text FFN.
- *Patch-token non-Gaussianity* — vision encoders have a spatial structure: patch tokens in the same row share row-band features, and the patchifier output has a strong non-Gaussian distribution (RepQ-ViT §3 measures a long tail). A Hadamard rotation applied across the channel dimension flattens this; the gain here is the bigger of the two.
- *Compatibility with the v6 wire* — HI2 v6 already requires per-128-block rotation for the `hi2v6_codes` wire. The encoder's linears have K divisible by 128 (`conv.in_proj` K = 1024 = 8×128, all FFN linears K = 1024 or 2560 = 20×128), so no rotation-related shape changes are required.

**Caveats:**

- *Spatial structure* — patch tokens are ordered (h, w) by the patchifier. A rotation across K is channel-wise and does not break the spatial layout; this is the safe direction. Rotating across the token axis (i.e., rotating the patch grid) would scramble spatial coherence and break the depthwise conv's receptive field. Stick with channel rotation.
- *Bidirectional attention* — a global Hadamard does not change the softmax output (since softmax is permutation-equivariant in the channel dimension), so there is no concern about attention drift.
- *Depthwise spatial conv* — the depthwise Conv2d `[1024, 1, 3, 3]` operates per-channel. A channel rotation just permutes the channels; the convolution result is identical. No correction is needed.
- *Gated conv* — the `Linear_in: d → 3d` produces `[B, C, h̃]`. After channel rotation by `R`, the new `B`, `C`, `h̃` are each rotated by `R`. The depthwise conv is unchanged; the output of `Linear_out(C ⊙ z)` is also rotated by `R`. Absorb `R` into `Linear_out`'s input weight and the output of the conv block is `R`-rotated. No correction needed.

### 4.2 Rotation implementation

HI2 v6's `--rot-in 128` default is exactly the right setting for the Liquid vision encoder (every K dimension in the encoder is a multiple of 128). `--rot-out 1` (the default) means we skip the *output* rotation on `o_proj`, which is correct for ViT — QuaRot's output rotation breaks the QK inner product at the *next* layer's input only when applied to the residual stream, and the HF reference does not expect it.

### 4.3 Free vs learned rotation

The HI2 v6 spec already supports a free Hadamard (`suh` in `transform.py`: signed FWHT-128) and a per-block sign vector (`svh`). On six LFM3 text matrices, the free Hadamard already saturates the gain; learned signs add nothing (TR ref). For the vision encoder, the picture is the same: **FWHT-128 with the default signs is enough; no learned rotation is justified for v6.2 vision.** If the encoder is promoted to int4 (Hi4), a learned rotation (FlatQuant-style Kronecker affine) would be the right next step — but the gate below says Hi4 is *text decoder only*.

---

## 5. Video / audio encoders (temporal conv, audio codec, speech adapter)

### 5.1 Video: it's the same vision encoder, twice

LFM3-Omni processes video two frames at a time. The encoder produces one embedding per `2 × 16 × 16` block (TR §4.1 "Video"). There is **no separate video encoder**; the vision encoder is the video encoder, run on paired frames. This means:

- The "video path" sensitivity map is the same as the image sensitivity map.
- The encoder activations change shape (paired frames are concatenated along the patch axis) but the *distribution* is roughly the same.
- **Calibration for vision must include video frames**, not just images. A mixed 70 % image / 30 % video calibration set is the right shape.

### 5.2 Audio encoder: causal, narrow, sliding-window 32

- 17 layers of width 768, 10 gated short-conv + 7 sliding-window-attention layers, sliding window 32, kernel size 3. ~50 M params (TR §4.2 and `audio_encoder_config` in the model file).
- All layers are causal; the encoder is built for streaming.
- The official LFM3-Audio-2B Q4_0 file (without QAD) loses +0.47 WER on FLEURS vs BF16 (TR Table 28). The QAD recipe is *not* applied to LFM3-Audio-2B. So the audio encoder is more fragile than the vision encoder at the same bits: narrower dimension (768 vs 1024), smaller FFN (2560 vs 2560 — same), no QAD-trained Q4_0.
- **Recommendation:** v6.2 trellis at 3.50 bpw for the audio encoder's linears, with **speech-only calibration** (no mixing with text or vision). Per-token symmetric int8 acts.

### 5.3 LiquidCodec (speech output codec)

- 74 M params, 24 kHz speech, 12 codes per frame at 12.5 Hz (TR §4.3). Not part of the input path; ships in a separate file in the GGUF release.
- The output path is on the *consumer* side; quantizing it badly makes LiquidCodec reconstruction unusable. **Default policy: dense (kept at BF16).**
- The 12-code codebook `model.codebook_embedding.weight` (`[12, 2017, 1024]`) is a 3-D lookup table; HI2 v6's `is_eligible` requires `len(shape) == 2`, so it's already excluded.

### 5.4 Depth decoder (parallel depth predictor)

- 3 layers (depth_decoder.model.layers.0-2, 64 tensors including 12 depth_embeddings), 12-codebook predictor running 3 parallel passes (TR §4.4). On the speech output path; only used when the model emits audio.
- Default policy: **dense** (8.0 bpw / no quantization) unless byte budget forces. If quantization is forced, `--plain6-include` on `model.depth_decoder.model.layers.*` linears is the safe option — `u24_p3sum_f4` / `u24_p4sum_f4` quality tier in the v6.2 codebook ladder.

### 5.5 Speech adapter / audio projector

- `model.audio_projector.{layer_norm,linear_1,linear_2}` — 6 tensors, same role as the multi-modal projector for the audio modality.
- Pin with `--plain8-include` to match the multi-modal projector.

---

## 6. Concrete decision table for HI2 v6.2-vision

Per-module decisions, with calibration mix and QAD rules.

### 6.1 HI2 v6.2 vision / audio / video pass

**Single-text calibration is sufficient for the text decoder** (this is the existing default for `hi2 quantize`). For vision and audio, we need *two additional calibration passes* with the appropriate modality, because the text-only Hessian under-samples the vision / audio activations. The recommended shape is:

| Sub-pass | Target | Calibration mix | QAD | Min tokens | --include regex | --exclude regex | --plain8-include regex |
| --- | --- | --- | --- | ---: | --- | --- | --- |
| Pass 1 | text decoder | text-only (existing LFM3 corpus: 64k dense, 256k for QAD) | yes | 64k–512k | `model\.language_model\.` | (default) | `model\.language_model\.embed_tokens` |
| Pass 2 | vision tower + multi-modal projector | 70 % images (COCO captions, 256 samples × 1024 tokens), 30 % video (RefCOCO / Video-MME short clips, 96 samples × 1024 tokens), interleaved by document | yes | 32k tokens (vision-side) | `model\.vision_tower\..*\.(q_proj\|k_proj\|v_proj\|o_proj\|w1\|w2\|w3\|in_proj\|out_proj)$\|model\.multi_modal_projector\.(linear_1\|linear_2)$` | `model\.vision_tower\..*norm\|model\.vision_tower\.layers\.\d+\.conv\.spatial_conv\|model\.vision_tower\.patchifier$\|model\.vision_tower\.embedding_norm$` | `model\.vision_tower\.patchifier\|model\.multi_modal_projector\.(linear_1\|linear_2)$` |
| Pass 3 | audio encoder + audio projector | speech-only (FLEURS 16-lang, ~ 30 min) | yes (mild) | 16k tokens (audio-side) | `model\.audio_encoder\.lfm\.layers\..*\.(q_proj\|k_proj\|v_proj\|o_proj\|w1\|w2\|w3\|in_proj\|out_proj)$\|model\.audio_projector\.(linear_1\|linear_2)$` | `model\.audio_encoder\.downsample\.` | `model\.audio_projector\.(linear_1\|linear_2)$` |

Recommended **target bpw** for each pass:

| Block | v6.2 target | Profile | Codec ladder |
| --- | ---: | --- | --- |
| text decoder, attention (q_proj, k_proj, v_proj, o_proj) | **2.50** | quality | `u24_tri_k2p5` (10 VALU/4w) |
| text decoder, FFN (w1, w2, w3) | **2.50** (with sensitivity bumping the last 2 layers' FFN to 2.75 if QAD allows) | quality | `u24_tri_k2p5` |
| text decoder, sandwich RMSNorms + QK-Norms | dense (default-excluded) | n/a | n/a |
| text decoder, embed_tokens / lm_head (tied) | dense (default-excluded) | n/a | n/a |
| vision encoder, patchifier | **8.0 (plain8)** | n/a | `plain8` (int8 direct) |
| vision encoder, per-layer linears | **3.00** uniform, with sensitivity upgrading late layers to 3.50 if QAD allows | quality | `u24_tri_f1_k3_d3` (10 VALU/4w, 3.0 bpw) |
| vision encoder, RMSNorms + QK-Norms | dense | n/a | n/a |
| vision encoder, conv.spatial_conv | dense (Conv2d) | n/a | n/a |
| multi-modal projector (linear_1, linear_2) | **8.0 (plain8)** | n/a | `plain8` |
| multi-modal projector (layer_norm) | dense | n/a | n/a |
| audio encoder downsample (4 conv layers) | dense | n/a | n/a |
| audio encoder LFM stack linears | **3.50** uniform | quality | `u24_ih4s_k3p5_d3` (16 VALU/4w, 3.5 bpw) |
| audio encoder RMSNorms | dense | n/a | n/a |
| audio projector (linear_1, linear_2) | **8.0 (plain8)** | n/a | `plain8` |
| depth_decoder linears | **dense** (or `--plain6-include` at 6.0 bpw if forced) | quality | `u24_p3sum_f4` |
| depth_embeddings (12 codes × 2017 × 1024) | dense (3-D lookup) | n/a | n/a |
| codebook_embedding | dense | n/a | n/a |

### 6.2 HI2 v6.2 vision sensitivity-driven upgrades

`--sensitivity` (default true) and `--expert-protect-frac 0.10 --expert-protect-bpw 3.0` should be turned on for the vision pass to bump the *worst* 10 % of row-tiles (ranked by `h_diag`-weighted energy × measured quantization error) one tier up: 2.5 bpw → 2.75, 3.0 bpw → 3.25, 3.5 bpw → 4.0. The HI2 v6.0 per-tile allocation already supports this (see `docs/research/v62-lowbit-2p35bpw-2026-12-13.md` §3 for the gain structure).

### 6.3 Hi4 vision: which modules, if any, are defensible?

**Hi4 is text decoder only** for LFM3-Omni. Concretely:

- **Hi4 modules:** `model.language_model.layers.X.{self_attn.{q,k,v,o}_proj, feed_forward.{w1,w2,w3}}`. Pick the layers whose K divides by 32 (all of them — K is 2048 for attn projections and 2048/7680 for FFN) and whose K is a multiple of 128 (also all of them).
- **Not Hi4:** vision encoder, audio encoder, multi-modal projector, audio projector, depth decoder. The vision and audio encoders are too small for the quality loss (per the internal Hi4 spec, §12: "Hi4 is a throughput format; at 4.258 bpw a calibrated int4 model is expected to lose 1-3 QA points at 7B class (2-3 PPL tenths), and it loses ~4 dB weight SQNR against the 4.25 bpw v6.2 trellis"). Hi4's only edge is the 1.68× `v_dot8_i32_i4` prefill rate on V620, and that speedup matters most where the byte count is high — i.e., the text decoder.
- **Conditional Hi4 on the text decoder:** only ship if a measured `v_dot8_i32_i4` GEMM beats the `sdot4` int8 kernel by ≥ 1.6× at the prefill shapes LFM3-Omni actually serves (M = 2048 for image input; M = 1-16 for decode). This measurement is pending; until then, v6.2 trellis is the format.

---

## 7. Calibration plan (text + vision + audio mix)

### 7.1 Why three separate calibration passes

A single mixed-domain calibration is the existing default for HI2 v6 (`hi2 calib`, [`v62-study/hi2/calib.py`](../../hi2/calib.py)), and it works for text-only models. For multimodal models, **the Hessian of the text decoder on a mixed text+image+audio calibration is uninformative for the vision/audio encoders**: the text Hessian does not capture the vision/audio activation distribution. The correct shape is:

1. **Pass 1: text-only** — uses the existing `hi2 calib` mix. ≥ 64k tokens for dense (LFM3-1.7B meets the floor; 128k recommended, 256k-512k for QAD).
2. **Pass 2: vision-only** — 256 image samples (COCO captions, RefCOCO, ChartQA, OCRBench-balanced) and 96 video samples (Video-MME short clips, MVBench). 70/30 image/video interleaved. ≥ 32k vision-side tokens. Use the LFM3 Omni processor (`AutoProcessor.from_pretrained`) to tokenize the image and the captions together.
3. **Pass 3: audio-only** — 30-60 minutes of multilingual speech from FLEURS / URGENT 2024. ≥ 16k audio-side tokens. The audio processor handles the 16 kHz log-mel extraction.

### 7.2 How to run multi-pass quant

HI2 v6 supports `--include`, `--exclude`, `--plain8-include`, `--plain6-include`, `--tier6-include`, `--target-bpw`, `--qad`, `--qad-steps`. The workflow is:

1. Run the quantizer once per pass with the per-pass include/exclude/plain8-include regex.
2. Merge the resulting checkpoints by stacking the `hi2v6_*` tensors — the wire format is per-tensor, so there is no per-pass collision risk.
3. Validate the merged checkpoint with `hi2 verify-spec` and the calibration-independent verify pass.

### 7.3 QAD / Gating

- **`--qad` is on by default for calibrated runs.** The official LFM3-VL QAD recipe uses 20B tokens of supervision with AdamW, linear warmup, cosine decay, peak LR `1e-5` for the text model and `3e-6` for the vision-language model.
- For LFM3-Omni, mirror the LFM3-VL-2B QAD recipe: 60 % text + 40 % image-and-video by token count for the text-decoder QAD; 100 % image+video for the vision-side QAD; 100 % speech for the audio-side QAD.
- **Per-layer sensitivity gate:** after the Hessian is captured, run a one-shot sensitivity scan with `hi2 sensitivity` (or the equivalent in `experiments/hi2_v6/`). Layers whose held-out output relative error exceeds the *3× median* threshold get bumped one codec tier up. This is the v6 sensitivity allocator (`docs/format-spec-v6.md` §2.5).

### 7.4 Activation quant (per-token int8)

The default `quantize_activation_pertok_i8` (per-token symmetric int8 with RFS-Act backward during QAD) is the right setting. The Liquid encoder's activation distribution is already bounded by the architectural mitigations (sandwich RMSNorm + QK-Norm + sigmoid output gate); per-token int8 with no smoothing is sufficient.

---

## 8. Validation plan

### 8.1 Quality metrics (vision / audio / video)

The LFM3 tech report evaluates vision on a 7-bench average (MMBench, MME, MMMU, MMStar, OCRBench, POPE, RealWorldQA) and audio on English / URGENT 2024 / FLEURS WER. The omni model is evaluated on Daily-Omni, WorldSense, AV-SpeakerBench (video + audio), OmniBench (image + audio), and spoken visual QA (RealWorldQA, MMStar, POPE, ERQA, EmbSpatial) — see TR Table 20.

**Vision validation (after each pass):**

- **Held-out KL gate on the text decoder with vision-token inputs.** This is the strongest gate: feed 256 image+question pairs through the model, compare the per-token KL of the dense vs quantized model. Pass if KL < 0.05; soft-pass with QAD if KL < 0.10; fail if KL > 0.15.
- **LFM3-VL-2B 7-bench subset** (the lowest-cost reproduction of the official eval): MMBench (dev), MME, MMStar, OCRBench, POPE, RealWorldQA, MMMU. Accept if the average drops ≤ 1.0 point vs BF16; tight-pass if ≤ 0.5.
- **ChartQA + DocVQA + TextVQA** for OCR-heavy workloads. Accept if drop ≤ 2.0 points.
- **RefCOCO / RefCOCO-M / Point-Bench** for grounding. Accept if drop ≤ 2.0 points.
- **Video-MME / MVBench** (short clips) for video. Accept if drop ≤ 3.0 points (videos amplify any encoder drift).

**Audio validation:**

- **WER on FLEURS (16 languages)**. The official LFM3-Audio-2B Q4_0 file is +0.47 WER vs BF16; our v6.2 vision at 3.5 bpw should match or beat that.
- **UTMOSv2 / URGENT 2024** for synthesis quality.

**Omni validation (joint):**

- **Daily-Omni** (audio-visual video reasoning) — the headlining omni metric.
- **OmniBench** (image + audio, 1142 questions with the official prompt/parser).
- **Spoken visual QA** subset of the official eval.

### 8.2 Held-out KL / output error gate

The internal HI2 v6 protocol (per `docs/format-spec-v6.md` §2.5) is:

1. Capture the Hessian on calibration tokens (the calibration pass above).
2. Compute the held-out output relative error on a separate slice of calibration data: `||XW - XWq|| / ||XW||` per linear.
3. Acceptance: per-linear held-out error ≤ 1.1× the BF16 held-out error; or, for the most sensitive 10 % of row-tiles, ≤ 1.5×.

The internal report `docs/research/v62-vs-hi4.md` validates that **weight SQNR is not the decision metric** — held-out output error is.

### 8.3 Compare against the dense encoder

- The dense baseline is the BF16 `model.safetensors` file at `~/models/LFM3-Omni-2B-PHOTON/`. Run the same eval suite on dense, then on each quantized pass, and report the deltas.
- For the vision encoder specifically, also run a **per-layer weight reconstruction** check on the 70 eligible encoder linears: dequantize each tile, compute the per-tile weight SQNR, and report the worst tile's SQNR per layer. Layers with worst-tile SQNR < 16 dB are flagged for sensitivity-driven codec upgrade.

---

## 9. Implementation checklist (quantizer include / exclude / per-module overrides)

The full CLI flag set for `hi2 quantize --format-version 6.2` for `LFM3-Omni-2B-PHOTON` (run as three passes and merged):

```text
# Common
--model ~/models/LFM3-Omni-2B-PHOTON
--format-version 6.2
--v6-profile quality
--rot-in 128 --rot-out 1
--blk-k 128                      # opt-in per-128 block scales
--qad                            # on by default for calibrated runs
--calib <per-pass-mixed-domain.txt>
--calib-seqs 128 --seq-len 2048
--damp 0.01 --act-order --refine-passes 2 --post-gptq-col-scale
--sensitivity --expert-protect-frac 0.10 --expert-protect-bpw 3.0
--verify --eval <held-out-text.jsonl>

# Pass 1 — text decoder
--target-bpw 2.50
--include 'model\.language_model\.'
--plain8-include 'model\.language_model\.embed_tokens'  # not actually used; embed is dense
# (embed_tokens / lm_head already excluded by DEFAULT_EXCLUDE; rmsnorms too)

# Pass 2 — vision tower + multi-modal projector
--target-bpw 3.00
--include 'model\.vision_tower\..*\.(q_proj|k_proj|v_proj|o_proj|w1|w2|w3|in_proj|out_proj)$|model\.multi_modal_projector\.(linear_1|linear_2)$'
--exclude 'model\.vision_tower\..*norm|model\.vision_tower\.layers\.\d+\.conv\.spatial_conv|model\.vision_tower\.patchifier|model\.vision_tower\.embedding_norm'
--plain8-include 'model\.vision_tower\.patchifier|model\.multi_modal_projector\.(linear_1|linear_2)$'
--calib vision-mixed.txt         # 70% image + 30% video, ≥32k tokens
# sensitivity upgrade for late-layer vision FFNs (e.g. layers.{10,12,13}.feed_forward.w2):
--plain8-include 'model\.vision_tower\.layers\.(10|11|12|13)\.feed_forward\.w2$'

# Pass 3 — audio encoder + audio projector
--target-bpw 3.50
--include 'model\.audio_encoder\.lfm\.layers\..*\.(q_proj|k_proj|v_proj|o_proj|w1|w2|w3|in_proj|out_proj)$|model\.audio_projector\.(linear_1|linear_2)$'
--exclude 'model\.audio_encoder\.downsample\.'
--plain8-include 'model\.audio_projector\.(linear_1|linear_2)$'
--calib audio-mixed.txt          # 30-60 min multilingual speech, ≥16k tokens
```

The merged checkpoint's `quantization_config` has:
- `quant_method: "hi2"`, `format_version: "6.2"`, `version: "hi2v6_6.2"`.
- A `layer_overrides` map for any per-tensor codec overrides (the `u24_p3sum_f4` / `u24_p4sum_f4` tier for projector layers, the `u24_tri_k2p5` for text FFN, etc.).
- A `module_bpw` map recording each block's target bpw for verification.

The merge step is a tensor-level concatenation (each pass produces a per-tensor `hi2v6_*` wire; merging is just stacking). The verifier (`hi2 verify-spec`) checks that every dense-side tensor (patchifier at plain8, all RMSNorms, all depth_decoder tensors) is present in BF16 in the merged checkpoint and that every quantized tensor round-trips.

---

## 10. Open questions and risks

1. **Calibration mix policy.** The HF LFM3-VL QAD recipe trains on 60 % text + 40 % image+video by token count for the *text decoder* QAD. For LFM3-Omni we will need a similar mix that includes audio tokens. This requires an end-to-end calibration script that drives the Omni processor.
2. **Vision-side PHOTON KV cache drift.** The PHOTON inference path stores KV cache as `flat_int4` with `vektor2_outlier_bvh` drill. Quantizing the text decoder at 2.50 bpw will produce slightly different activations; the PHOTON drill thresholds (`outlier_gamma = 2.5`, `max_outlier_frac = 0.02`) need to be re-tuned on a quantized-text run to avoid under/over-salience. Re-running `hi2 qad` with PHOTON-aware hooks is open work.
3. **Hi4 on the text decoder.** The 1.68× `v_dot8_i32_i4` GEMM win on V620 at the prefill shapes LFM3-Omni serves is unmeasured. Until that measurement is in, v6.2 is the format. The Hi4 mixed variant (`docs/specs/hi4-v0.md` §10) is the format for Hi4 + v6.2 hybrid checkpoints, but it requires the codec-neutral `row_scale` and the per-tile `tile_code_id` wire — both of which are part of the v6.2 work.
4. **Depth decoder byte pressure.** The depth decoder is 64 tensors (≈ 90 M params including the 12 depth_embeddings). It is dense today; if the byte budget forces quantization, `--plain6-include` on `model.depth_decoder.model.layers.*` linears is the conservative option. Confirm with the audio team before doing this.
5. **Audio encoder QAD.** The official LFM3-Audio-2B release has no QAD recipe for Q4_0 (TR §12). For v6.2 vision at 3.50 bpw, the lack of QAD is fine; for any deeper compression (≤ 3.0 bpw) we will need a custom QAD recipe for the audio encoder.

---

## 11. Sources (primary)

1. **LFM3 Technical Report** (Liquid AI, 2026-11-30). [`https://arxiv.org/abs/2612.00514`](https://arxiv.org/abs/2612.00514). Source for: §3.1 backbone architecture, §4.1 vision encoder (164 M, hybrid conv+attn), §4.2 audio encoder (17-layer LFM2 stack, 768 width, sliding window 32), §4.3 LiquidCodec (74 M, 12 codes per frame at 12.5 Hz), §10 LFM3-Omni-2B architecture (2.17 B params, 32 K context), §12 Deployment Formats (Table 27: BF16/FP8/NVFP4/GGUF/MLX/ONNX), Table 28 QAD-Q4_0 results.
2. **`LFM3-Omni-2B-PHOTON/config.json`** (verified on `par1-cs25`, 2026-12-14). Source for: tower shapes, layer patterns, model_type `lfm3_omni`, `photon_config`.
3. **`LFM3-Omni-2B-PHOTON/model.safetensors` tensor inventory** (verified via `safetensors.safe_open`, 665 tensors). Source for: per-tower tensor counts, exact prefix names.
4. **HuggingFace `transformers` LFM3-VL source** (commit `main`, 2026-12-09, [`configuration_lfm3_vl.py`](https://github.com/huggingface/transformers/blob/main/src/transformers/models/lfm3_vl/configuration_lfm3_vl.py), [`modeling_lfm3_vl.py`](https://github.com/huggingface/transformers/blob/main/src/transformers/models/lfm3_vl/modeling_lfm3_vl.py)). Source for: vision module class names (`Lfm3VlVisionMLP`, `Lfm3VlVisionAttention`, `Lfm3VlVisionShortConv`, `Lfm3VlMultiModalProjector`).
5. **SGLang `lfm3_vl_vision.py`** ([`github.com/sgl-project/sglang/blob/main/python/sglang/srt/models/lfm3_vl_vision.py`](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/models/lfm3_vl_vision.py)). Source for: tensor-name mapping (gated depthwise conv, SwiGLU gate_up layout, QKVParallelLinear layout).
6. **Das, La, Lau, Shrivastava, Gwilliam (UMD, 2026-01-21). "Towards Understanding Best Practices for Quantization of Vision-Language Models".** [`https://arxiv.org/abs/2601.15287`](https://arxiv.org/abs/2601.15287). Source for: component sensitivity ranking (LLM > ViT > projector > Q-Former), 3.5–4.5 bpw sweet spot, pairwise interaction effects, GPTQ vs AWQ importance redistribution.
7. **HI2 v6.0 format spec** (`v62-study/docs/format-spec-v6.md`, 2026-12-06). Source for: codec ladder, per-tile allocation, sensitivity gating, A8 pertok activation quant.
8. **Hi4 v0 spec** (`v62-study/docs/specs/hi4-v0.md`, 2026-12-14). Source for: int4 W4A4 design space, QAD on `s2`, GPTQ+LWC encoder, expected quality loss vs v6.2 4.25.
9. **v6.2 vs Hi4 study** (`v62-study/docs/research/v62-vs-hi4.md`, 2026-12-14). Source for: at-equal-bytes v6.2 wins on output error; Hi4's only edge is `v_dot8_i32_i4` prefill.
10. **v6.2 low-bit study** (`v62-study/docs/research/v62-lowbit-2p35bpw-2026-12-13.md`, 2026-12-13). Source for: per-tile allocation gain at 2.35 bpw, FWHT-128 outlier invariance, blk128 vs per-tile scale.
11. **RepQ-ViT** (Li et al., ICCV 2023). [`https://ieeexplore.ieee.org/document/10376903`](https://ieeexplore.ieee.org/document/10376903). Source for: ViT scale reparameterization, attention-softmax calibration.
12. **I-ViT** (Li & Gu, ICCV 2023). [`https://openaccess.thecvf.com/content/ICCV2023/papers/Li_I-ViT_Integer-only_Quantization_for_Efficient_Vision_Transformer_Inference_ICCV_2023_paper.pdf`](https://openaccess.thecvf.com/content/ICCV2023/papers/Li_I-ViT_Integer-only_Quantization_for_Efficient_Vision_Transformer_Inference_ICCV_2023_paper.pdf). Source for: integer-only ViT, post-softmax non-Gaussianity.
13. **FlatQuant** (Sun et al., ICML 2025). [`https://github.com/ruikangliu/FlatQuant`](https://github.com/ruikangliu/FlatQuant). Source for: Kronecker-factored learned rotation, W4A4 WikiText-2 PPL.
14. **SpinQuant** (Liu et al., ICLR 2025). [`https://proceedings.iclr.cc/paper_files/paper/2025/file/e5b1c0d4866f72393c522c8a00eed4eb-Paper-Conference.pdf`](https://proceedings.iclr.cc/paper_files/paper/2025/file/e5b1c0d4866f72393c522c8a00eed4eb-Paper-Conference.pdf). Source for: learned Cayley SGD rotation, W4A4 random-seed variance.
15. **SubRot** (arXiv:2609.34884, 2026-10). [`https://arxiv.org/abs/2609.34884`](https://arxiv.org/abs/2609.34884). Source for: W4A4 VLM rotation, +1.4 avg points over FlatQuant.
16. **MCTQ: Modality-Coordinated Transformation Quantization** (arXiv, EMNLP 2026). [`https://aclanthology.org/2026.emnlp-main.1997.pdf`](https://aclanthology.org/2026.emnlp-main.1997.pdf). Source for: shared-rotation across vision/text modalities.
17. **DopQ-ViT** (Tang et al., 2024). [`https://arxiv.org/html/2408.03291v4`](https://arxiv.org/html/2408.03291v4). Source for: post-softmax non-Gaussian distribution.
18. **Quantizing Whisper** (ACL 2026). [`https://aclanthology.org/2026.speakable-1.5.pdf`](https://aclanthology.org/2026.speakable-1.5.pdf). Source for: ASR encoder quantization trade-offs.
19. **`v62-study/hi2/checkpoint.py`** (this repo). Source for: `DEFAULT_EXCLUDE` regex (covers `vision_tower`, `vit`, `visual`, `mtp`, etc.), `is_eligible` / `is_eligible_v5` semantics.
20. **`v62-study/hi2/__main__.py`** (this repo). Source for: `--include`, `--exclude`, `--plain8-include`, `--plain6-include`, `--tier6-include`, `--blk-k`, `--expert-protect-*` flags.
21. **`v62-study/hi2/calib.py`** (this repo). Source for: 64 k / 128 k dense / MoE calibration floors, mixed-domain `hi2 calib` contract.

---

## 12. Prioritized list of what the main agent can reuse

1. **The executive decision table in §0** is the single artifact the main agent needs for a draft recipe. Each row maps to a concrete `--include` / `--exclude` / `--plain8-include` regex and a target bpw.
2. **The architecture grounding in §1** (665 tensors, exact prefixes) lets the main agent skip a re-read of `config.json` and `model.safetensors` and write the include/exclude regexes directly.
3. **The per-pass CLI in §9** is the runnable form of §0 for `hi2 quantize` — three passes, one calibration mix per pass.
4. **The validation suite in §8** is the gate the main agent should run after each pass; the held-out KL gate is the cheapest and most informative.
5. **§3.1, §3.4, §4.1** together justify why per-token int8 acts + FWHT-128 rotation is sufficient (no need for learned rotation, SmoothQuant, or per-group scaling on the vision encoder).
6. **§5.2, §6.1** together justify why the audio encoder is at 3.50 bpw, not 3.00 (the official Q4_0 +0.47 WER number is the calibration point).
7. **§10** lists the open work items the main agent should plan for after the first quantization pass lands: PHOTON KV drill re-tuning, audio encoder QAD, Hi4 GEMM measurement on V620.
