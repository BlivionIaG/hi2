# HY4-Flash (HYV4Flash) HI2 v4.1 Quantization Specification & Serving Plan

> Target hardware: **AMD Radeon PRO V620 (`gfx1030`, RDNA2, 32 GiB VRAM per GPU)** — e.g. `4x V620 (128 GiB)` for serving, `8x V620 (256 GiB)` for quantization.

## 1. Model Architecture Summary (`tencent/Hy4-flash`)

- **Total parameters**: `220.7B` BF16 (`~411 GiB` on disk, `148` safetensors shards)
- **Decoder layers**: `42` (`layers.0`..`41`)
  - Layer `0`: dense SwiGLU MLP
  - Layers `1..41` (`41` layers): latent MoE (`pre_expert_proj` `4096 -> 1536`, `512` routed experts with `K = 1536`, `inter = 1024`, `swiglu_limit = 10.0`, `post_expert_proj` `1536 -> 4096`, shared experts, sandwich norm)
  - Total routed expert weights: `41 * 512 * 3 = 62,976` logical matrices (`148.58B` params)
- **Attention**: Hybrid `sliding_attention` + `indexed_attention` MLA (`q_a_proj`, `q_b_proj`, `kv_a_proj_with_mqa`, `kv_b_proj`, `o_proj`, `gate_proj`, `sinks`, `compressed_indexer`)
- **Engram memory**: Layers `1, 11, 21, 31` (`63.36B` params across `lookup_table` tensors, `~118.02 GiB` BF16, CPU mmap-backed)
- **Other components**: Hyper-Connections (`attn_hc`, `ffn_hc`, `hc_head` in FP32), ViT vision tower (`~0.6B`), `dfly_layers`, `embed_tokens`, `lm_head`, RMSNorms.

## 2. Precision & Kernel Layout (RDNA2 `gfx1030`)

RDNA2 has no native BF16 hardware ALU (`v_dot2_f32_f16` / `v_dot4_i32_i8` only) and `aiter`/CK FlashAttention are CDNA-only. We therefore partition tensors by role:

| Component | Params | Disk Format | Serving Format (`gfx1030`) | Kernel / Notes |
|---|---|---|---|---|
| **Routed MoE experts** (`\.mlp\.experts\.`) | `148.58B` | **HI2 v4.1 @ 3.5 bpw** (`gauss_lm`, `fwht128_1d`, stacked `gate_up`/`down`) | INT2/3/4 weights + **A8 (`sdot4`)** per-token sym INT8 activations | `hi2_rdna2.cu`: `act_mode=2` (`silu(clamp(g, max=10)) * clamp(u, -10, 10)`) |
| **Dense linears** (attn + shared MLP + pre/post expert + ViT) | `6.06B` | **FP16** (`--dense-dtype float16`) | Runtime **W8A8 INT8 (`sdot4`)** via `VLLM_RDNA_DENSE_INT8=1` & `_ONLY=1` | `gemv_i8_rdna2` (decode) / `gemm_w8a8_i8_rdna2` (prefill); `kv_b_proj` **excluded** for MLA absorption |
| **kv_b_proj** | part of `6.06B` | **FP16** | **FP16** (`VLLM_RDNA_DENSE_INT8_EXCLUDE=kv_b_proj`) | Keeps `layer.weight` intact for MLA `W_UK_T` / `W_UV` absorption |
| **Embeds, lm_head, norms, engram_projs, dfly** | `~2.1B` | **FP16** (`--dense-dtype float16`) | **FP16** | `max\|w\| <= 53.0` on weights; verified safe in FP16 |
| **HC params, router `mlp.gate`, `sinks`, indexer pooling** | tiny | **FP32** (preserved untouched) | **FP32** | Hyper-connections and router require FP32 stability |
| **Engram `lookup_table`** (L1/11/21/31) | `63.36B` (`118 GiB` BF16 -> **`60.2 GiB` INT8**) | **Per-row sym INT8** (`weight`) + **FP16** `weight_scale_inv` via `--engram-quant int8` (`NMSE = 3.93e-5`, `44.1 dB`, `min cos >= 0.999923`) | CPU mmap read-only gather -> FP16 | Separate `[N, 96] int8` + `[N] fp16` arrays halve cache lines/lookup (`2.0` vs `3.0`); also supports `--engram-quant none` stock BF16 |

## 3. Empirical Pre-Flight Verification (`tencent/Hy4-flash`)

1. **Weight range audit** (all 42 layers):
   - Global weight `max|w| <= 53.0`; text linears `<= 2.72`; routed experts kurtosis `3.00 - 3.34` (near-Gaussian, ideal for 1D FWHT-128 + `gauss_lm` codebooks).
2. **Live 42-layer activation range probe** (`probe_activation_ranges`, `8 x 512 = 4,096` real tokens on V620):
   - Elapsed: `507.85s` across all 42 layers.
   - `nonfinite_modules`: `[]`
   - `fp16_headroom_warn` (`> 16384`): `[]`
   - Peak activations: `layer out_max = 402.00` (160x below FP16 max `65504`), `mlp out_max = 112.00`, `q_b_proj out_max = 42.75`, attention/shared linear `in_max <= 23.12`.
   - Note: `self_attn.compressed_indexer` reported `3.39e38` solely from the `bfloat16` causal mask fill sentinel (`torch.finfo(bfloat16).min`); its inner `token_key_projection` stayed at `in_max=15.06, out_max=3.20`. In FP16 inference, causal mask fills must use `torch.finfo(torch.float16).min` (`-65504`).
3. **Engram per-row INT8 tail audit** (800,000 stratified rows across L1/11/21/31):
   - Per-row symmetric INT8 + FP16 `weight_scale_inv`: `kurtosis ≈ 2.81-2.82`, `max|w| <= 4.94`, `p50 NMSE = 3.72e-5`, `p99.99 NMSE <= 1.20e-4`, worst observed single-row `NMSE = 1.59e-4`, **`min cosine similarity = 0.999923`** (vs `7.11e-4` NMSE for FP8 E4M3, `6.60e-4` for INT6, `9.43e-3` for INT4 group-32). Cuts Engram footprint from `118.02 GiB` to **`60.24 GiB`** (`59.01 GiB` `int8` + `1.23 GiB` `fp16` scales).

## 4. VRAM Sizing on 4x V620 (`TP4`, `128 GiB` Total)

With `VLLM_RDNA_DENSE_INT8=1` + `VLLM_RDNA_DENSE_INT8_ONLY=1` (`kv_b_proj` excluded) and Engram kept on CPU/mmap:
- **HI2 v4.1 routed experts (3.5 bpw)**: `~16.4 GiB / rank`
- **Dense INT8 shadows + FP16 `kv_b_proj`/norms/embeds**: `~2.2 GiB / rank`
- **Total weights in VRAM**: **~18.6 - 19.2 GiB / GPU** (`~74-77 GiB` across 4 GPUs)
- **Headroom for activations, CUDA graphs & KV cache (`0.90` util = `28.8 GiB`)**: **~9.5 - 10 GiB / GPU** (`~38 - 40 GiB` total KV pool across TP4).

Under MLA (`kv_lora_rank=512`, `qk_rope_head_dim=64` => `576` elements/token across layers, sliding layers capped at `512` tokens), approximate max KV capacity across `TP4` (`~38 GiB` KV pool):
- **FP16 KV cache**: `~220k - 260k` tokens total across full+sliding slots (`~32k - 64k` long context concurrency depending on active sequences).
- **INT8 KV cache**: `~2x` capacity (`~440k - 520k` tokens).
- **INT4 KV cache**: `~4x` capacity (`~880k - 1M` tokens).

## 5. End-to-End Quantization Pipeline (`hi2` Streaming v4.1 + Native QAD)

1. **Phase 1 (Streaming Native-Dtype Calibration)**: Single layer at a time on GPU (`BF16`), Engram `lookup_table` CPU-mmap'd, deduplicated FP32 Hessians (`gate_proj`/`up_proj` shared) + exact layer-average shrinkage for rare experts (`expert_min_tokens=128`), global mixed-width {2,3,4} DP bit allocation at `3.5 bpw`.
2. **Phase 2/3 (Batched HIP GPTQ)**: `gptq_block_v4_kernel` (`hi2/csrc/gptq_v4_hip.hip`, `99.999982%` exact codes vs PyTorch, `2.55x` speedup on `[32, 3072, 1536]`) with `refine_passes=2`, `act_order=True`.
3. **Phase 3.5 (Native Streaming Layer-wise QAD)**:
   - Shards the 512 routed experts across all available GPUs (`FakeQuantFusedExpertsV4` over `devices = cuda:0..cuda:7` -> `64 experts/GPU` = `~4-6 GiB VRAM/GPU` with full FP32 STE latents + AdamW states).
   - Trains per-expert FP32 latents (STE bit flips), `row_scale` multipliers, per-part `cb2/cb3/cb4` codebooks, and `col_scale` (`v41_default_options()`) against the exact BF16 teacher layer output.
   - Keeps any unvisited expert bit-identical to its GPTQ init and accepts a layer's QAD weights only when held-out `val_nmse` strictly improves (`val_after < val_before`).
4. **Phase 4 (Sharded Streaming Export)**:
   - Writes stacked `hi2v4_*` tensors into `4 GiB` shards (`model.safetensors.index.json`).
   - Casts non-quantized BF16 tensors (except FP32 tensors and Engram lookup tables) to `float16` (`--dense-dtype float16`).
   - Hardlinks untouched pure-BF16/Engram shards (`os.link`) and sets `config.json` `torch_dtype = "float16"`.

### Reproducible CLI Recipe

```bash
hi2 quantize \
  --src /path/to/Hy4-flash \
  --dst /path/to/Hy4-flash-HI2-v4.1-3.5bpw \
  --mode streaming \
  --dtype auto \
  --dense-dtype float16 \
  --engram-quant int8 \
  --target-bpw 3.5 \
  --include '\.mlp\.experts\.' \
  --moe-layout stacked \
  --expert-min-tokens 128 \
  --calib /path/to/calib_mix.jsonl \
  --calib-seqs 256 \
  --seq-len 2048 \
  --qad \
  --qad-mode ste \
  --qad-steps 100 \
  --qad-batch 4 \
  --qad-val 8 \
  --devices cuda:0,cuda:1,cuda:2,cuda:3,cuda:4,cuda:5,cuda:6,cuda:7
```

Note: `<= 32k` (`32,768`) calibration tokens are refused by HI2 spec (`MIN_CALIB_TOKENS_MOE = 131,072`); calibrating `512`-expert `Hy4-flash` at `32,768` tokens starved `26,025 / 62,976` (`41.3%`) expert tensors below `expert_min_tokens = 128`. Always prepare a mixed-domain `>= 524k`-token (`256 x 2048`) corpus with `hi2 calib`.

## 6. vLLM RDNA2 Serving Requirements (`opengfx1030/vllm-rdna#252`)

- `hi2_rdna2.cu`: `hi2_moe_swiglu_transform_{rdna2,i8_rdna2}` with `act_mode=2` (`clamped SwiGLU`, limit `10.0`).
- `vllm/models/inkling2_loop/amd/hi2.py`: `_HI2_V4_STACK_RE` accepting both `model.layers.` and `model.language_model.layers.` prefixes.
- `vllm/model_executor/layers/rdna_dense_int8.py`: `VLLM_RDNA_DENSE_INT8=1` + `VLLM_RDNA_DENSE_INT8_ONLY=1` with default `VLLM_RDNA_DENSE_INT8_EXCLUDE=kv_b_proj`.
- `VLLM_ROCM_USE_AITER=0` and `FLASH_ATTENTION_TRITON_AMD_ENABLE=TRUE` (on clean RDNA2 venv without CDNA `aiter`).
