# LFM3-Omni-2B Audio Input Spec

Verified against the HuggingFace reference (`2026-12-06`): `feature_extraction_lfm3_omni.py`, `modeling_lfm3_omni.py` (`Lfm3OmniDownsampler`, `Encoder`, `Projector`, `get_audio_features`, `forward`), `processing_lfm3_omni.py`, `chat_template.jinja`, and `transformers 5.26.0` `models/lfm2/modeling_lfm2.py` (the encoder trunk is the stock `Lfm2Model`, `text_config.model_type = "lfm2"`).

- **Goldens:** [tools/lfm3/golden_audio.py](../../tools/lfm3/golden_audio.py) (all `.npy` arrays `f32` unless noted).
- **Related:** [LFM3-Omni Spec](../LFM3_OMNI.md) · [Speech Output Spec](SPEECH_OUT_SPEC.md)

## Pipeline Order

> Note: The downsampler runs **before** the 17-layer encoder trunk.

```mermaid
flowchart LR
  Wav["16kHz Mono PCM"] --> Mel["Log-Mel 128 Bins"]
  Mel --> Down["3x Stride-2 Downsampler"]
  Down --> Enc["17L LFM2 Encoder"]
  Enc --> Norm["Final RMSNorm 768"]
  Norm --> Proj["MLP Projector 2048"]
  Proj --> Scatter["Scatter at Audio Tokens"]
```

`wav 16 kHz mono f32` -> `log-mel [128, F]` -> `Downsampler (3 stride-2 convs + lin_out) [N, 768]` -> `Lfm2 trunk (17 layers)` -> `final RMSNorm (lfm.embedding_norm) [N, 768]` -> `Projector [N, 2048]` -> `masked_scatter` into LLM `inputs_embeds` at `<|audio|>` (`id 125031`) positions, rows in order. No embedding scale or other op.

## 1. Mel Front End (`Lfm3OmniFeatureExtractor`)

- **Input:** `float32` samples (`int16 / 32768` for the golden). No internal resampling; `sampling_rate` must be `16000`.
- **Padding:** Right zero-pad to `pad_len = 400 if n < 400 else n + ((-(n - 400)) mod 160)`; `F = 1 + (pad_len - 400) // 160`. Golden: `n=51200` -> `pad_len=51280`, `F=319`.
- **STFT:** `torch.stft(n_fft=400, hop=160, win=400, window=torch.hann_window(400) [PERIODIC: 0.5 - 0.5*cos(2*pi*k/400)], center=False, onesided)`. Frame `t = samples[160*t : 160*t + 400] * hann`, `rfft` -> `201` bins. No normalization, no preemphasis, no dither, no DC removal.
- **Mel & log scaling:** `power = |X|^2`; `mel = mel_fb.T @ power` (`[128, 201] x [201, F]`); `log10`, `clamp(min=-12.0)` (no epsilon); `out = (x + 4) / 4`.
- **Filterbank (`mel_fb`):** Transformers `mel_filter_bank(num_frequency_bins=201, num_mel_filters=128, min_frequency=0, max_frequency=8000, sampling_rate=16000, norm="slaney", mel_scale="slaney")` (librosa-equivalent):
  - FFT freqs `linspace(0, 8000, 201)`.
  - Slaney mel: `3*f/200` below `1 kHz`, `15 + 27*ln(f/1000)/ln(6.4)` above; `130` points `linspace(mel(0), mel(8000))` -> Hz.
  - Triangle `k = max(0, min((f - h_k)/(h_{k+1} - h_k), (h_{k+2} - f)/(h_{k+2} - h_{k+1})))`; Slaney norm `*= 2 / (h_{k+2} - h_k)`.
  - Saved as `mel_fb.npy` `[201, 128]` (use directly). Low filters have only 1 non-zero bin, max 9.
- **Outputs:** `input_features` `[B, 128, F]` mel-major (`mel.npy` = `[128, F]`), right-padded with `0.0` to the longest clip; `feature_attention_mask` `[B, F]` `int64` `1=valid` (`a_mask.npy`, all ones here). NumPy `f64` re-derivation matches to `6.8e-5`.

## 2. Downsampler (`model.audio_encoder.downsample.*`, BF16 in Checkpoint)

Input `x[B, 1, 128, F]` (`H=mel`, `W=time`), `C=256`. Every conv uses `kernel 3x3, stride 2, padding 1` (zero, symmetric in both mel and time -> one frame of time look-ahead per stage, **not** causal):

```text
x = x * valid(L)                                     # zero time columns >= L (L = mask.sum)
h = silu(conv_in(x))            conv_in.weight [256,1,3,3] + bias     -> [B,256,64,ceil(F/2)]   a_ds_in
h = h * valid(ceil(L/2))
h = silu(lin_mid(conv_mid(h)))  conv_mid [256,1,3,3] depthwise (groups=256)+bias; lin_mid [256,256,1,1]+bias
                                                                      -> [B,256,32,ceil(F/4)]   a_ds_mid
h = h * valid(ceil(ceil(L/2)/2))
h = silu(lin_end(conv_end(h)))  same shapes as mid                    -> [B,256,16,N]           a_ds_end
o = lin_out(h.flatten(1,2))     row index = c*16 + m (channel-major); lin_out.weight [768,4096,1] + bias [768]
```

- Output `[B, 768, N]` transposed to `[B, N, 768]` (`a_down.npy` `[40, 768]`).
- `N = ceil(F/8)` per clip (lengths propagate as `L -> (L+1)//2 -> (.+1)//2`; `output_lengths = ceil(L/8)`).
- Tokens `>= ceil(L/8)` of a padded clip are dropped after the encoder (`encoded[valid]`), not masked inside the trunk.
- Output size per conv: `floor((W + 2 - 3)/2) + 1 = ceil(W/2)`. Golden: `319 -> 160 -> 80 -> 40`.

## 3. Encoder Trunk (`model.audio_encoder.lfm.*`, Hidden `768`, `17` Layers)

- **Layer types:** `conv conv attn | conv conv attn | ...` -> attention at layers `2, 5, 8, 11, 14, 15, 16`; conv at `0, 1, 3, 4, 6, 7, 9, 10, 12, 13`.
- **Input:** No input norm and no token embedding (`embed_tokens` deleted): layer-0 input = `a_down` (`a_embed.npy == a_down.npy`).
- **Block (pre-norm, no sandwich norm):**
  ```text
  h = h + Op(RMSNorm_op(h));   h = h + w2( silu(w1 RMSNorm_ffn(h)) * w3 RMSNorm_ffn(h) )
  ```
- **RMSNorm (all, incl. Q/K norms and final):** FP32, `w * x * rsqrt(mean(x^2) + 1e-5)`, weight used as is (not `1 + w`; layer-0 `operator_norm` weight mean `0.34`).
- **MLP:** `w1, w3 [1792, 768]`, `w2 [768, 1792]`, no bias (`1792 = auto_adjust(2560)`: `int(2*2560/3) = 1706` rounded up to multiple of `256`).
- **Conv op (`layers.i.conv.*`):**
  - `in_proj.weight [2304, 768]` no bias; `BCx = in_proj(x)` split along output rows into `B=[0:768]`, `C=[768:1536]`, `x=[1536:2304]`.
  - `u = B * x`; `v = causal depthwise conv k=3`, weight `conv.conv.weight [768, 1, 3]`, no bias: `v[t,c] = w[c,0]*u[t-2,c] + w[c,1]*u[t-1,c] + w[c,2]*u[t,c]` (zeros before `t=0`).
  - `y = C * v`; `out_proj.weight [768, 768]` no bias (`B` gates conv input, `C` gates conv output; no activation). Conv layers get `attention_mask = None` (no pad masking).
- **Attention op (`layers.i.self_attn.*`):**
  - `q_proj [768, 768]`, `k_proj [384, 768]`, `v_proj [384, 768]`, `out_proj [768, 768]`, `q_layernorm` / `k_layernorm [96]`; no biases, no output gate.
  - `8` Q heads, `4` KV heads (GQA: Q head `h` uses KV `h // 2`), `head_dim = 96`.
  - Per-head RMSNorm on `q, k` (`eps=1e-5`) **then** RoPE (`theta=1e6`, rotary dim = full `96`, NeoX `rotate_half` pairs `(i, i+48)`, `inv_freq_j = 1e6^(-2j/96)` for `j < 48`, `cos/sin = cat(freqs, freqs)`, positions `0..N-1` absolute from clip start; `a_rope_cos/sin.npy` `[40, 96]`).
  - `scores = q.k * 96^-0.5 + mask`, softmax FP32.
  - **Mask (`a_attn_allowed.npy`):** Causal sliding window; key `j` allowed iff `q - 32 < j <= q` (`32` keys incl. self; golden row `39` attends `8..39`). Applied to all 7 attention layers although named `"full_attention"`.
- **Final norm:** `lfm.embedding_norm` RMSNorm `[768]` -> `a_enc_out.npy`.

## 4. Projector (`model.audio_projector.*`)

`LayerNorm(768, eps=1e-5 [nn.LayerNorm default], weight+bias)` -> `linear_1 [2048, 768]+bias` -> `GELU exact (erf)` -> `linear_2 [2048, 2048]+bias` -> `a_proj.npy` `[N, 2048]`.
(Config fields `projector_layer_norm_eps 1e-6` and `projector_hidden_size` belong to the vision projector, not the audio projector.)

## 5. Prompt & Chat Template

- `apply_chat_template` renders content parts of type `audio`, `audio_url`, and `input_audio` identically as `<|vision_start|><|audio|><|vision_end|>`.
- The processor strips that span and re-expands it to `<|vision_start|>` + `<|audio|>*N` + `<|vision_end|>` with `N = ceil(F/8)` (`audio_markers: true`).
- **Golden prompt (`input_ids.npy`, `58` IDs):** `[124894 <|startoftext|>, 124899 <|im_start|>, 5922 'user', 207 '\n', 125009 <|vision_start|>, 125031 x40, 125010 <|vision_end|>, 6977 'Trans', 95979 'cribe', 532 ' this', 13551 ' audio', 22 '.', 124900 <|im_end|>, 207, 124899, 63514 'assistant', 207, 124901 <think>, 124902 </think>]`.
- **OpenAI API (`{"type":"input_audio","input_audio":{"data":<b64>,"format":"wav"}}`):** Treated as one audio clip; the server must decode it to `16 kHz` mono `float32` itself (decoding/resampling path of the HF loader not verified).
- **Multiple clips:** One span per clip, features right-padded, rows of `a_proj` concatenated clip by clip.
- **Golden greedy answer (`fp32`, `generation_mode="text"`, `32` max):** `"A wind instrument.<|im_end|>"` (IDs in `answer.txt`).

## 6. Numerics

- BF16 weights+activations vs FP32 (weights BF16->F32), relative L2: `a_down 3.5e-3`, layers `5.5e-3..1.08e-2`, `enc_out 4.8e-3`, `a_proj 1.13e-2`.
- Full-model `get_audio_features == a_proj` exactly (`max|diff| = 0`).
- Streaming encoder (`Lfm3OmniEncoder.stream`, 7-frame look-ahead, bounded left context) is not covered by these goldens.
