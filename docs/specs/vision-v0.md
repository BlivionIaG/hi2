# Vision / VCN quantization policy for LFM3-Omni-2B — v0 (quality-first)

Status: frozen policy, 2026-12-14. Supersedes the aggressive 3.0 bpw proposal in
[`../research/vision-quantization-2026-12-14.md`](../research/vision-quantization-2026-12-14.md)
for shipping decisions. This is a policy spec, not a new wire format: the text
decoder uses HI2 v6.2 unchanged.

## 0. Decision

**Vision, audio, projectors, depth decoder, patchifier: keep dense (fp16).**
Quantize the text decoder only (HI2 v6.2, 2.50 bpw; 2.75 with QAD). Hi4 remains
text-only.

|Block|Policy|bpw|Reason|
|---|---|---|---|
|VCN JPEG/video decode|untouched|n/a|Hardware path (`vcn_vision_pool.zig` → NV12/PRIME). Never quantize pixels or buffers.|
|`vision_tower` linears (70)|**dense fp16**|16|Quality first; runtime executes fp16 `v_dot2`/`vconv` (`kernels/hip/lfm3/lfm3_vision.hip`), so quantized weights would not speed it up — only add error.|
|`patchifier`|dense|16|Small, rotation-unfriendly, high sensitivity.|
|Vision norms / 3×3 spatial convs|dense|16|Not linear-eligible; part of the activation path.|
|`multi_modal_projector`|dense|16|Narrow bridge to the decoder; 25 M params total.|
|`audio_encoder` (85 linears)|**dense fp16**|16|The runtime's audio encoder path is fp16; the official LFM3-Audio Q4_0 file already loses WER.|
|`audio_projector`|dense|16|Same as the multi-modal projector.|
|`depth_decoder`|dense|16|Output path for speech; 64 small tensors.|
|`codebook_embedding`|dense|n/a|Tied lookup, excluded already.|
|`photon_kv.*`|untouched|n/a|Runtime KV cache, not weights.|
|Text decoder `model.language_model.*`|HI2 v6.2|2.50 (2.75 + QAD)|The only byte-heavy, decode-bound block.|

## 1. If vision quantization is ever forced

Only under explicit byte pressure, and never below these floors:

|Block|Floor|Notes|
|---|---|---|
|Vision encoder linears|**4.00** (v6.2) or `--plain8-include`|3.50 only for layers proven insensitive on held-out VQA; 3.00 rejected.|
|Patchifier / projectors|plain8|No trellis.|
|Audio encoder|4.00 / plain8|Speech-only calibration.|
|Depth decoder|dense or plain8|Never trellis.|

Requirements:
1. **Dequant-at-load**: the hix2 vision/audio kernels are fp16; ship quantized
   storage only if it is expanded to fp16 at load. No new vision kernels.
2. **Per-modality calibration**: vision-only images+captions, audio-only speech.
   Never mix with text calibration.
3. **Quality gates** (must pass before shipping):
   - VQA: TextVQA, DocVQA, ChartQA — no more than **1.0 point** below fp16 each.
   - Caption KL / first-divergence on 256 held-out images: KL ratio ≤ **1.10**.
   - Audio WER: ≤ **+0.2** absolute vs fp16.
   - Depth: ≤ 2 % relative error on the held-out set.
4. Any failure reverts that block to dense; there is no retry with lower bpw.

## 2. Why dense vision is the hardware-optimal choice

- The runtime vision path is **VCN hardware JPEG → NV12 → fp16 dot2/vconv**
  (`lfm3_vision.hip`, `vcn_vision_pool.zig`). It has no trellis/int8 vision GEMM,
  so quantization cannot accelerate it on gfx1030.
- Vision parameters are ~100–150 M vs ~1.73 B text; quantizing them saves little
  memory and no measured time, while risking the most quality-sensitive block.
- VCN-decoded frames are already codec-lossy; stacking weight-quantization error
  on top is the wrong trade.
- The text decoder is where both bytes and decode time live; that is where
  v6.2 2.50 bpw pays off.

## 3. Operational commands

Text-only (current production shape):
```bash
hi2 quantize SRC OUT --format-version 6.2 --target-bpw 2.5 \
  --include 'model\.language_model\.' --qad
```
Explicit safety excludes (already implied by `--include`, but reviewable):
```bash
--exclude 'model\.vision_tower\.'
--exclude 'model\.multi_modal_projector\.'
--exclude 'model\.audio_encoder\.'
--exclude 'model\.audio_projector\.'
--exclude 'model\.depth_decoder\.'
--exclude 'photon_kv\.'
```

## 4. Non-goals

- No change to VCN decode, NV12/PRIME buffers, or the vision runtime kernels.
- No new BPW variant for vision in this version.
- No Hi4 vision.
