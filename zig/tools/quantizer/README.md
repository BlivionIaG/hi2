# Native HI2 v6.2 / HI4 quantizer (Zig)

Full Python-free quantizer path. It lives next to the hix2 runtime and reuses
`src/loader/hi2_v6.zig` for the v6 code specs, the `u24` constants, and decode
validation. No Python runtime is imported or executed by the quantizer.

## Layout

Core modules live in the runtime tree, not in this tool:

- `src/quantizer/hi2_v62.zig` — encoder, block scales, QAD polish
- `src/quantizer/hi2_hessian.zig` — Hessian/GPTQ core
- `src/loader/safetensors_portable.zig` and `safetensors_write.zig`
- this directory is only the CLI/build/README.

## What works

- Portable read-only safetensors reader (`std.posix.mmap`; no Linux syscalls).
  `inspect` lists every tensor, dtype, shape and byte range.
- Exact `u24_tri` tile decoder via hix2's `decodeTileV6`.
- Native top-128 tail-biting Viterbi encoder for `u24_tri_k2` (16 words,
  2.0 bpw) and `u24_tri_k2p5` (20 words, 2.5 bpw), ported from
  `hi2/csrc/viterbi_v6_hip.hip`.
- 1D FWHT-128 input rotation with the HI2 column signs.
- `encode-row` quantizes one 256-weight tile from a real safetensors row and
  reports the normalized MSE.
- `quantize-tensor` writes the v6.2 slim fields (`codes`, `tile_code_id`,
  `row_scale`) for one weight.
- `quantize-model` writes a single-shard checkpoint plus an injected
  `quantization_config`; non-quantized tensors are copied byte-for-byte.
  The output loads through `hi2.format_v6.from_tensors_v6` and decodes finite.
- Optional `--blk 128` emits v6.1 `hi2v6_blk_scale` and `blk_k` in the config.
- `hi2_hessian.zig`: full `sum x x^T` accumulator, damped inverse factor, and
  the GPTQ remaining-column error update, wired to the calibration/Hessian path.
- Closed-form QAD row-scale polish after encoding (`QAD=1`, default).
- GPTQ block error propagation via `encodeMatrixGptq` and the CLI Hessian slot.
  The Hessian file is raw row-major F32 `[K,K]` in the already-rotated input
  basis; an identity inverse reproduces the RTN bitstream exactly.
  `u24` has a fixed global `K0`, so there is no per-layer codebook field in
  v6.2; QAD there is scale-only by format design. Per-layer LUT refinement
  would need new wire fields, not just an encoder change.

## Commands

```bash
zig build -Doptimize=ReleaseFast
./zig-out/bin/hi2-zig inspect MODEL.safetensors
./zig-out/bin/hi2-zig encode-row MODEL.safetensors TENSOR ROW COL
./zig-out/bin/hi2-zig quantize-tensor MODEL.safetensors TENSOR OUT.safetensors
./zig-out/bin/hi2-zig quantize-model MODEL.safetensors config.json OUT.safetensors OUT.json [BLK_K] [QAD]
./zig-out/bin/hi2-zig quantize-tensor MODEL.safetensors TENSOR OUT.safetensors [BLK_K] [QAD] [HESS_F32]
./zig-out/bin/hi2-zig bench 256
zig build test
```

`encode-row` uses RMS normalization, not the Python quantizer's
`inner_scale`/`rel_blk` policy; it is an encoder/format bring-up path, not a
quality-equivalent checkpoint producer yet.

## Ported surface

- Checkpoint pipeline: single/multi-shard safetensors and index writer,
  `hi2pack` blob layout, reports and manifests, auxiliary-file copy.
- Calibration-driven GPTQ/LDLQ, QAD row-scale polish, sensitivity allocation,
  mixed codecs and continuous `2.0-8.0` bpw planning.
- `u24` trellis families, fine-bit codecs, `u24_p3sum`/`ih4s`, plain6/7/8,
  MoE and vision tensor layouts.
- HI4 W4A4 export/verify/pack, calibrated Hessian maps, activation QAD.
- KFD batch encoder, Metal/NAX preprocessing and Viterbi kernels, and the
  CPU fallback.
- MCP service/workspace/job-store surface (`hi2-zig mcp`), verify/dequant/bench.

## M5u Metal path (no Python)

```bash
cd tools/quantizer && zig build
HI2_METAL=1 ./zig-out/bin/hi2-zig quantize-model SRC.safetensors CONFIG.json OUT.safetensors OUT_CONFIG.json \
  --target-bpw 2.75 --allow-nonproduction --qad 1
```

2.75 -> `u24_tri_f1_k2p75_d4` (ks=7, nw=22); 3.0 -> `u24_tri_f1_k3_d3` (ks=8, nw=24).
The Metal ABI is C/Objective-C (`tools/kir-metal/metal_batch.m`); there is no Python runtime path.

Multi-shard output: append `--shard-bytes N` and pass a directory as OUT path. The writer emits
`model-0000N-of-0000M.safetensors` plus `model.safetensors.index.json`; the payload budget is
counted per tensor payload, and a tensor larger than the budget is rejected rather than split.

## PTQ profiling

Set `HI2_PTQ_PROFILE=1` to log per-tensor `source read_ns`, `decode_ns`, and
`encode ns` lines to stderr. Unset, it adds no timing calls. Use it before
changing worker count, Metal buffer lifetime, or streaming output: the split
tells you whether the run is decode/copy-bound or Viterbi-bound.

Build mode matters. `zig build` defaults to Debug; production binaries should be
built explicitly with `zig build -Doptimize=ReleaseFast` (or `ReleaseSafe` when
bit-stable float behavior is required). Do not assume a binary handed to a run is
optimized; record its mode/hash in the run manifest.
