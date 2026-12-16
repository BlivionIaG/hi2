# LFM3-Omni-2B Speech Output Spec

Verified against the HuggingFace reference (`2026-12-06`, snapshot `8a1db8d1217a2d50931d2b2e65038c9b362e2a83`): `modeling_lfm3_omni.py` (`_generate` lines `1457-1815`, `sample_audio_frame` `1063-1100`, `_sample` `1037-1061`, `Lfm3OmniDepthDecoder` `230-281`), `modeling_liquid_codec.py`, and `modeling_lfm3.py`.

- **Goldens:** [tools/lfm3/golden_speech.py](../../tools/lfm3/golden_speech.py) (CPU FP32 eager, `transformers 5.26.0`, `torch 2.12`). Every check below was run, not inferred, unless marked `[INFERENCE]`.
- **Related:** [LFM3-Omni Spec](../LFM3_OMNI.md) · [Audio Input Spec](AUDIO_IN_SPEC.md)

## Pipeline Overview

```mermaid
flowchart LR
  Hidden["Backbone Hidden h"] --> Depth["Depth Transformer 3L"]
  Depth --> MaskGIT["MaskGIT 12 Codebooks"]
  MaskGIT -->|"Next Slot"| Feedback["Codebook Feedback Embed"]
  Feedback --> Hidden
  MaskGIT -->|"Non-EOS Codes"| FSQ["FSQ + 6x Upsample"]
  FSQ --> Dec["8L Causal LFM3 Decoder"]
  Dec --> ISTFT["iSTFT 1280 Vocoder"]
  ISTFT --> Out["24kHz WAV / PCM16"]
```

## Token IDs & Generation Config

- **Special tokens:** `<|startoftext|>` `124894` (BOS), `<|im_start|>` `124899`, `<|im_end|>` `124900`, `<think>` `124901`, `</think>` `124902`, `<|pad|>` `124893`, `<|audio_start|>` `125012`, `<|text_end|>` `125014`, `<|mixed_start|>` `125015`, `<|audio|>` `125031` (speech input placeholder), `<|audio_out|>` `125032` (one per speech frame), `<|image|>` `125030`, `<|video|>` `125029`.
- **`generation_config`:** `eos_token_id [124900, 125014]`, `pad 124893`, `do_sample false` (text greedy), `audio_temperature 0.4`, `audio_top_k null`, `audio_repetition_penalty 1.2`, `audio_repetition_window 64`, `text_repetition_window 32` (`text repetition_penalty 1.0` = off).
- **Codec / interleave config:** `num_codebooks 12`, `codebook_size 2017` (`2016` codec codes + EOS), `audio_eos_code 2016`, `maskgit_schedule [4, 4, 4]`, `interleaved_n_text 6`, `interleaved_n_audio 12`.

## Enabling Speech Output (Prompt Side)

ChatML prompt template (always includes an empty `<think></think>`):

```text
<|startoftext|><|im_start|>system
{S}<|im_end|>
<|im_start|>user
{U}<|im_end|>
<|im_start|>assistant
<think></think>
```

Modality is selected by (a) the system prompt and (b) an opening marker token appended after `<think></think>`:

- **Interleaved (voice chat):** `S = "Respond with interleaved text and audio."`, marker `<|mixed_start|>` (`125015`).
- **Speech only (TTS):** `S = "Perform TTS in <language> using a <female|male> voice."` (English: `American English` / `British English`), marker `<|audio_start|>` (`125012`).
- **Text:** `S` optional (`"Respond with text."`), no marker.

`generate(generation_mode=...)` appends the marker as part of the prompt (prefilled, consumes a position). Without an explicit mode, mode is inferred from the last prompt token (`<|audio_start|>` / `<|audio_out|>` -> audio, `<|mixed_start|>` -> interleaved, else text), and the model may switch dynamically by emitting a marker. No extra processor flag or tensor is used (the processor only handles `audio_out` clips in the prompt: codec encode -> `audio_out_codes`, one `<|audio_out|>` per frame).

## Generation State Machine

Per row (one "slot" = one backbone position = one text token **or** one speech frame):

- **State:** `mode` in `{TEXT, AUDIO, INTERLEAVED}`, `speaking=false`, `text_done=false`, `slots_left=6`, `finished=false`.
- **Loop (`step = 0 .. max_new_tokens - 1`):** Let `h` = backbone last hidden (after final `embedding_norm`) of the last fed slot:
  1. `inter = (mode == INTERLEAVED)` (snapshotted at step start).
  2. **AUDIO SLOT** (`mode == AUDIO` or `(inter and speaking)`):
     - `codes = sample_audio_frame(h)`.
     - If **any** code `== 2016`: frame is EOS (`codes := all 2016`, `mode := TEXT`). The EOS frame is **not** returned (unless `return_audio_eos`), **not** added to repetition history, and **not** streamed; it **is** fed back (step 4).
     - Else append `codes` to audio history (deque, last `64` frames) and emit the frame.
     - Feed embedding: `sum_k codebook_embedding[c_k + 2017*k]` (single table `[24204, 2048]`).
  3. **TEXT SLOT** (otherwise):
     - `logits = lm_head(h)` (tied to `embed_tokens`); placeholder IDs `{125031, 125032, 125030, 125029}` masked to `-inf` (plus `125015`/`125012` when `generation_mode="text"` is forced or via `suppress_*` flags); greedy argmax by default.
     - Transitions (evaluated in order):
       - `token == <|text_end|>`: if `inter` -> `text_done := true`, `speaking := true` (audio tail runs until an EOS frame); else `finished`.
       - `token` in EOS IDs (`<|im_end|>`): `finished` (in any text slot, interleaved included).
       - `inter`: no other marker transitions (inside an interleaved block `<|audio_start|>`/`<|mixed_start|>` are ordinary text).
       - `token == <|audio_start|>`: `mode := AUDIO`.
       - `token == <|mixed_start|>`: `mode := INTERLEAVED`, `slots_left := 6`, `speaking := false`, `text_done := false`.
     - Feed embedding: `embed_tokens[token]`.
  4. **Block counter:** If `inter and not text_done`: `slots_left -= 1`; at `0`, toggle `speaking` and reload `slots_left := 12 if speaking else 6`. Net cadence: `6` text, `12` audio, `6` text, `12` audio, ... until the text slot emitting `<|text_end|>`, then audio frames until an EOS frame, then text (expected `<|im_end|>`).
  5. **Termination / position:** Stop when `finished` or `max_new_tokens` slots are used (frames count as slots; the final decode step is skipped if nothing consumes it). Otherwise feed the slot's embedding at `position = previous + 1` (attention mask all ones; frames and EOS frames occupy normal positions with no special position or mask handling).

- **AUDIO-only behavior:** Emits frames every slot until an EOS frame, then switches to `TEXT` (normally emitting `<|im_end|>`, though it may re-open with `<|audio_start|>`/`<|mixed_start|>`). An EOS frame mid-block in interleaved mode also returns to `TEXT`.
- **Outputs:** `sequences = prompt + marker`, followed per slot by the text token ID or `125032` per frame; `audio_codes [B, 12, F]` holds non-EOS frames in order, padded with `-1`.
- **Golden trace checks:**
  - Interleaved (`gen_trace.json`): `T*6 A*12 T*5 A*26 T` -> `"Hello! What can I help you"` / `12` frames / `" with today?"` + `<|text_end|>` (slot `22`) / `26` frames incl. EOS at slot `48` / `<|im_end|>` (slot `49`). `37` frames returned.
  - TTS (`gen_trace_audio.json`): `17` audio slots (`16` frames + EOS) then `<|im_end|>`.

## Depthformer + MaskGIT (`h [2048]` -> One Frame)

1. `s = depth_linear(h)` (`[12288, 2048] + bias`) reshaped to `[12, 1024]` (`depth_s.npy`).
2. `order = randperm(12)` (a **new** random permutation per frame, even at temperature `0`), split `[4, 4, 4]`.
3. **Pass `p = 0, 1, 2`:**
   - `z_k = s_k + (mask_embedding if codebook k still hidden else E_k[c_k])`, where `E_k = depth_embeddings.k.embedding [2017, 1024]`.
   - **Trunk:** LFM3 model, `3` full-attention layers, **bidirectional** (no mask, all `12` positions), positions `0..11`.
   - **Layer:** `x += o_proj(gate * Attn(operator_norm(x)))`; `x += w2(silu(w1 n) * w3 n)` with `n = ffn_norm(x)` (no sandwich norms in the depth model).
   - **Attention:** `q_proj [1024->1024]` (`32` heads x `32`), `k/v_proj [1024->256]` (`8` KV heads, GQA `4`), `q_norm`/`k_norm` = RMSNorm over `head_dim 32` (before RoPE), RoPE `theta=1e6` full rotary on `head_dim 32` (`rotate_half` layout, `cos/sin` of `pos * theta^(-2i/32)`), scale `32^-0.5`, softmax FP32, per-head sigmoid output gate `sigmoid(gate_proj(normed input))` `[1024->32]` multiplied before `o_proj`.
   - **Final:** `u = embedding_norm(x)`; `logits_k = RMSNorm_k(u_k) @ E_k^T` (tied, per-codebook norm weight). All RMSNorms: `x * rsqrt(mean(x^2) + 1e-5) * w` (FP32).
4. Each pass recomputes all `12` logits, but only the codebooks in that pass's slice of `order` are sampled (independently from their own logits) and revealed for the next pass.
5. **Per-codebook sampling (`_sample`):** `scores = logits` (FP32); repetition penalty over unique codes **this** codebook emitted in the last `<= 64` non-EOS frames (`s = s*1.2 if s < 0 else s/1.2`); `temperature == 0 -> argmax`, else `s / T` (`top_k` if set) -> `softmax` -> `multinomial`. Defaults: `T=0.4`, penalty `1.2`, no top-k.
6. **EOS:** Frame is end-of-audio if **any** of the `12` sampled codes is `2016` (training uses all-`2016` frames).
7. **Verification:** Hooks vs from-scratch trunk match within `max |d| <= 1.4e-5` on logits per pass; forcing the E2E permutation reproduces the E2E first frame exactly; penalty re-implementation matches HF processor.

## Feedback Embeddings

- `feedback_emb.npy = get_audio_out_embeds(codes) = sum_k codebook_embedding.weight[c_k + 2017*k]`; matches manual sum and slot `6` feedback (`max |d| = 0`).
- `feedback_eos_emb.npy` = all-`2016` EOS frame embedding (fed after an EOS frame).

## LiquidCodec Decode (`codes [12, N]` `int`, `0..2015` -> `24 kHz`, `1920` Samples/Frame)

1. **FSQ:** Levels `[8, 7, 6, 6]`, basis `[1, 8, 56, 336]`: `digit_d = (code // basis_d) % L_d`; `v = (digit - L//2) / (L//2)` (`half = [4, 3, 3, 3]`); flatten codebook-major to `48` (index `4k + d`) -> `fsq_values`.
2. **Projections:** `quantizer.project_out` `Linear 48->256 (+bias)`; `from_quantizer` `Linear 256->512 (+bias)`.
3. **Upsample:** `x6` nearest-exact (repeat each frame `6` times -> `75 Hz` tokens, `upsampled [6N, 512]`).
4. **Decoder LFM3:** `8` layers, width `512`, layer types `[conv, conv, sliding_attn, conv, sliding_attn, conv, sliding_attn, conv]`, **sandwich norms** (`post_operator_norm`, `post_ffn_norm`), norm `eps 1e-5`, no biases:
   - **Conv:** `in_proj 512->1536` -> `B, C, x`; `y = C * causal_depthwise_conv7(B * x)`; `out_proj`.
   - **Attention:** `8` heads x `64`, `2` KV heads, Q/K RMSNorm, RoPE `theta=1e6` full, sigmoid head gate, causal sliding window `30` (keys `q-29..q` incl. self).
   - **FFN:** `512->2304` SwiGLU; final `embedding_norm`.
5. **Spectral head:** `lin Linear 512->1282 (+bias)`, transpose; channels `0..640` = log-magnitude, `641..1281` = phase angle.
6. **iSTFT & OLA:** `spec = exp(logmag) * e^{i angle}`; `frames = irfft(spec, n=1280, norm="backward") * window`, where `window = decoder.istft.window` F32 (`== torch.hann_window(1280)` periodic within `6e-8`); overlap-add with `hop=320` into `(6N - 1)*320 + 1280` samples; `envelope = overlap-add(window^2)`; trim `480` samples per side; `wav = audio / envelope`. Interior envelope = `1.5`, first/last kept sample envelope = `0.75` (edges are normalized, not tapered). NumPy matches PyTorch to `5.9e-8`. Golden `N=37` frames -> `71040` samples (`2.96 s`), RMS `0.053`.

## Streaming

- The decoder is strictly causal (zero look-ahead). After frame `i` is known, global output samples up to `1920*(i + 1) - 480` (trimmed index) are final; the trailing `960` untrimmed samples are an unfinished overlap-add tail held back.
- HF streaming (`LiquidCodecStreamingCache`: KV keeps last `29` tokens per attention layer, conv keeps `6`, plus the `960`-sample OLA tail) emits `1440` samples for the first frame, `1920` per subsequent frame, and `+480` on final flush. Chunked cached decode differs from full decode by `<= 3.7e-6` (matmul reduction order).
- Left receptive field: `5 conv * 6 + 3 attn * 29 = 117` tokens (`19.5` frames), so cache-less re-decode of `codes[i-20..i]` reproduces frame `i` (`max |d|` vs full decode by context frames: `0: 6.0e-4`, `5: 3.4e-5`, `10: 9.0e-6`, `15: 7.1e-7`, `19: 4.7e-9`, `20: 9.9e-10`, `25: 1.4e-9`). Bit-compatibility requires the state-carrying streaming path with identical reduction order; RoPE uses absolute positions.

## OpenAI-Compatible API (`[INFERENCE: recommendation, not from the source]`)

- **Request:** `modalities: ["text", "audio"]` -> interleaved (`"Respond with interleaved text and audio."` + `<|mixed_start|>`); audio-only/TTS -> TTS prompt + `<|audio_start|>`, with `audio.voice` selecting female/male.
- **Response:** `message.content` / `message.audio.transcript` = decoded text tokens skipping specials (`<|text_end|>`, `<|im_end|>`, `125032`); `message.audio.data` = base64 `24 kHz` audio (`wav` or `pcm16`); `finish_reason` `"stop"` on `<|im_end|>` or `"length"` on max slots.
- **Streaming:** Text deltas as tokens arrive; `delta.audio.data` chunks per decoded frame (`1920` samples after the first). `usage.completion_tokens` counts slots (frames included, since each occupies a KV position).
