# Plan: use the fixed-function units (VCN, ray accelerators, texture/3D) and real media I/O

Status: plan, 2026-12-05. Nothing here is implemented. Scope: hix2 on gfx1030 (V620, Navi21),
driven first by LFM3-Omni-2B (see `LFM3_OMNI.md`), but each stage is model-independent.
Policy kept: zero ROCm in production runtime, no SDMA, fp32 accumulation, `evicted_ms=0` gate,
GPUs HIP 2-5 on par1-cs25 (HIP 1 for single-card microbenchmarks only).

## 0. Facts established (and what is still unknown)

| Unit | Known | Unknown / to measure first |
|---|---|---|
| VCN 3.0 decode | Navi21 = VCN 3.0: H.264, HEVC, VP9, AV1 decode (Wikipedia/Phoronix/AMF tables); kernel exposes 2 decode rings on Navi21 reports; hix2 already submits JPEG IBs and imports the surface via PRIME dma-buf | exact ring count and codec caps on *our* V620 (`VcnProbeInfo`), AV1 on V620 specifically, DPB tier (Mesa "dynamic dpb tier 2" for VP9/AV1 on Sienna Cichlid+), firmware file used |
| VCN encode | VCN 3.0 has encode rings; not needed for LFM3 input | out of scope (could serve audio-visual output later) |
| Ray accelerators | 1 per CU (72 on V620); `image_bvh_intersect_ray` / `bvh64` present on gfx103x, BVH4 box/triangle test, FP32; shares the TA/TD path with loads | box tests/s, latency, interference with `buffer_load`, usable node format, whether LLVM `-mcpu=gfx1030` inline asm assembles in our HIP-less toolchain |
| Texture units (TMU) | 4 per CU; usable from *compute* with `image_sample` / `image_gather4` / `image_load` and T# + S# descriptors (no GFX pipe needed) | throughput vs hand-written bilinear in VALU, descriptor setup cost via KFD |
| Rasterizer / ROPs ("3D") | need the GFX ring (DRM CS, PM4 state setup); `ARCHITECTURE.md` excludes them because entering the GFX pipe forces cache flushes and breaks the KFD user-queue model | whether any stage here benefits; default answer is no |
| SDMA (copy engine) | 2 engines on Navi21 (`SDMA0/1`), KFD exposes them as `KFD_IOC_QUEUE_TYPE_SDMA` queues with their own packet format; hix2 today creates only `COMPUTE_AQL` queues and does H2D/D2D/P2P with shader copies (`hix2_blit_copy`, BAR stores). Ban evidence: one 54-minute hang with `HSA_ENABLE_SDMA=1` through the ROCm runtime (2026-11-16), and an unconfirmed attribution of `ring:40` faults in vLLM cudagraph replay; neither involved a hix2-owned SDMA queue | whether a hix2-owned SDMA queue works on this kernel/firmware, copy bandwidth vs shader copy, effect on concurrent decode, P2P behaviour through the PEX switch |
| Audio | no fixed-function audio block on the GPU. "Audio" = demux + decode (CPU or compute) + resample + mel (compute) | n/a |

Everything marked "measure" is a gate: no kernel work for a unit before its microbenchmark shows a win.

## 1. Real video decode on VCN (the biggest item)

Current state: `src/hal/vcn.zig` is JPEG-only (direct register IBs on the JPEG ring, 0x4000.. table).
Target: H.264, HEVC, VP9, AV1 elementary-stream decode on `AMDGPU_HW_IP_VCN_DEC`, NV12/P010 out,
zero host pixel copies, feeding the existing `hix2_vit_nv12_to_cells` kernel.

Pipeline (all CPU work in pure Zig, no libva/ffmpeg):
1. **Demux**: ISO-BMFF (mp4/mov), Matroska/WebM, Annex-B/OBU raw streams. Output: access units + timestamps + codec config (avcC/hvcC/av1C).
2. **Bitstream parse**: SPS/PPS/VPS + slice header (H.264/HEVC), sequence/frame headers (AV1), VP9 uncompressed header. VCN does entropy decoding in hardware, but the driver must hand it parsed parameter structures, reference lists and the DPB layout.
3. **DPB manager**: reference picture marking, output order (POC/frame order), surface pool in VRAM.
4. **VCN submission**: build the decode message buffer + feedback/session/context buffers and the ring commands, `DRM_IOCTL_AMDGPU_CS` on the DEC ring (both instances, round-robin per request), fence wait, PRIME export, KFD import (path already exists for JPEG).
5. **Frame sampling policy** (LFM3: 2 fps, 4-384 frames, max 768 video tokens): decode only the needed GOPs; seek to keyframes; skip B-frame output where references allow (decode must still run for references).

Reference for the message/IB formats: Mesa `radeon_vcn_dec*.c` (MIT) and the kernel `vcn_v3_0.c` / `amdgpu_vcn.c` message validation. Reimplement from the format, with attribution, do not paste. The kernel validates the decode message (size, buffers), so a bad message is rejected instead of hanging in most cases, but `ring vcn_dec timeout` GPU resets are reported on Navi21 in the wild: run decode spikes on a single pinned card with the eBPF/`evicted_ms` watchers on.

Gates:
- G1 probe: dump `VcnProbeInfo` + per-codec caps (`AMDGPU_INFO_VIDEO_CAPS`) on a V620. If AV1/VP9 are absent, drop them from the plan.
- G2 H.264 intra-only stream decodes bit-exact against a software reference (CPU decode of the same stream in the test tool).
- G3 H.264 IPB, HEVC main/main10, then AV1/VP9 if caps allow. Bit-exact vs reference per frame (hardware decode is deterministic; compare NV12).
- G4 throughput: frames/s per ring, both rings concurrently, with LLM decode running (no `evicted_ms`, no ITL regression).
- G5 end to end: mp4 in `/v1/chat/completions` -> tokens, with VCN time overlapped with prefill.

Fallback ladder for unsupported streams: MJPEG (exists) -> VCN codec -> CPU Zig decoder for baseline H.264 only if ever needed. No silent fallback: return a clear error naming the codec.

## 2. Audio

1. **Containers/codecs on CPU (Zig, zero deps)**: WAV/PCM, FLAC, then Opus and MP3, AAC for mp4 soundtracks. These are bitstream-serial, not GPU material; keep them on dedicated threads off the scheduler thread.
2. **Resample + mel on GPU (compute)**: polyphase resampler to 16 kHz and the LFM3 front-end (n_fft 400, hop 160, 128 slaney mels, log10 floor -12, (x+4)/4). STFT as a GEMM on the `v_dot2_f32_f16` path; **fp32 accumulate** and a golden check against the HF extractor, since log-mel is precision-sensitive.
3. **Streaming**: chunked mel -> causal encoder (window 32) so prefill overlaps speech arrival (the model's 50 ms time-to-first-token claim).
4. **Speech out**: codec decode on a separate queue; PCM/WAV out; Opus encode on CPU only if a client asks for compressed streaming.
5. **Video soundtrack**: demuxed audio tracks feed the same path (LFM3 `use_audio_in_video` splits audio tokens per video group at 0.08 s per token).

## 3. Texture units from compute (low risk, probably worth it)

Where hardware sampling replaces hand-written VALU code:
- Image resize / aspect-preserving downscale for the ViT (bilinear/area), NV12 chroma upsampling and colour conversion after VCN: `image_sample` with T#/S# descriptors on the NV12 plane images instead of the current VALU quadrant math.
- ViT patch gather (`image_gather4`/`image_load`) to build cells.
Gate: microbenchmark vs the existing `hix2_vit_nv12_to_cells`/`rgb_to_cells` kernels. Existing kernels are bit-exact tested; the TMU path must reproduce the same results or document a tolerance. Keep the `flat_load_` ban for ViT cell-packing (image instructions are not `flat_`).

## 4. Ray accelerators (experiment, gated)

Not part of the LFM3 PRs. Run as `feat/ra-microbench`:
1. Microbenchmark on HIP 1: inline-asm `image_bvh_intersect_ray` loop, one wave per SIMD, measure box tests/s per CU, latency, and the slowdown of a concurrent `buffer_load` stream (shared TA path).
2. Build a minimal BVH4 node buffer in the hardware format; verify intersect results against a CPU reference.
3. Candidate workloads, ranked by plausibility (my inference, none proven on AMD):
   a. Top-k / range selection over low-dimensional keys (Qwen4 indexer-style) by projecting to 3D and treating "within radius" as ray/box queries (RTNN/JUNO-style, 3D only, L2 only).
   b. Block-sparse attention block selection (box = block bounds, ray = query direction proxy). Weak.
   c. Radix-tree/prefix lookups: no.
4. Go/no-go: adopt only if a candidate beats the `v_dot2` implementation end to end at equal quality; otherwise record the measured peak and close.

## 5. Rasterizer / ROPs ("3D")

Default: not used. Re-evaluate only if section 3 shows the TMUs are the bottleneck and a graphics-pipe job (e.g. resize via a blit) wins over compute `image_sample` by a margin that pays for PM4 setup and the cache-flush cost. Requires a GFX-ring submission path in `hal/` that does not exist.

## 6. Ordering, ownership, risk

| Order | Item | Why this order | Main risk |
|---|---|---|---|
| 1 | G1 VCN capability probe + ray-accelerator microbenchmark (HIP 1) | 1 day each, decides scope | none (read-only / single card) |
| 2 | LFM3 PR 1 (foundation + text) | unblocks everything else | see `LFM3_OMNI.md` |
| 3 | Audio CPU decoders + GPU mel | needed for audio in, independent of VCN | mel precision |
| 4 | VCN H.264 then HEVC | largest HAL work | firmware/ring hangs; message format correctness |
| 5 | TMU compute sampling | small, after VCN output exists | bit-exactness vs existing kernels |
| 6 | AV1/VP9 | only if caps allow | DPB tier-2 handling |
| 7 | RA candidates / GFX pipe | research | may end as "no" |
| 1b | SDMA spike (section 7) | small, isolated, decides whether copies leave the CUs | hang; run only under the safety protocol |

Each stage ships as its own Draft PR with: ISA audit (`wave=32`, `scratch=0B`), golden/bit-exact tests, `kfd_evicted_ms_delta=0`, throughput numbers with the four reporting columns (prefill tok/s, decode tok/s/req, TTFT, ITL) where the LLM is involved, and a README/ARCHITECTURE update that corrects the VCN claims to what is actually implemented.

## 7. SDMA (explore, do not enable by default)

Why look: every H2D, D2D and P2P transfer in hix2 is a shader copy, so it takes CU time and
queue slots from decode. SDMA moves bytes with zero CU use and runs concurrently with compute.
Candidate wins, in order of expected value:
1. **TP push-writes between GPUs** (13.6 GB/s per pair measured with SDMA off on the PEX880xx tree):
   does an SDMA copy match it without occupying CUs, and does it beat the CU-driven BAR store at 64 KiB-4 MiB sizes the all-reduce uses?
2. **Weight/expert/PLE-table streaming** from pinned host memory and KV/radix snapshot save/restore, overlapped with decode.
3. **Video/audio staging**: PCM and parsed-bitstream uploads, and VCN output surface moves between GPUs.

Approach: add an optional SDMA queue to `kfd_aql.zig` via `IOC_CREATE_QUEUE` with
`queue_type = KFD_IOC_QUEUE_TYPE_SDMA`, a small packet writer for `COPY_LINEAR`, `FENCE`/`POLL_REGMEM`
(completion), and `ATOMIC`. Queue-less builds and `--no-sdma` stay the default; the HAL gets a
`copyAsyncSdma` that falls back to the shader copy when the queue is absent.

Safety protocol (the reason it was banned; follow it exactly):
- Single card only, HIP 1 (or one b4 card), never during another agent's measured window; kill by pid-file process group, no `pkill`.
- Every wait has a hard timeout (5 s) that abandons the queue and reports; a watchdog thread runs outside the SDMA path.
- Start with a 4 KiB host-to-VRAM copy with a fence, then sizes up to 1 GiB, then VRAM-to-VRAM, then peer-to-peer over the PEX switch, one step per run, reading `dmesg`-free signals (`evicted_ms`, eBPF monitor) between runs.
- Include the existing `drainVmInitSdma` ordering in every run; do not create SDMA queues before `IOC_ACQUIRE_VM` settles.
- Keep `HSA_ENABLE_SDMA=0` for any ROCm/torch process on the same box; this experiment is hix2-only.

Gates: S1 correctness (byte-exact copies across sizes); S2 bandwidth vs shader copy at 4 KiB-1 GiB,
host-to-device and peer; S3 concurrent test: decode ITL with SDMA copies in flight vs shader copies,
and CU occupancy freed; S4 24 h soak with no hangs, no faults, `evicted_ms=0`. Adoption only if S2/S3
show a measurable win and S4 is clean; otherwise document the measured numbers and keep the ban,
rewording `ARCHITECTURE.md` to what was actually observed.
