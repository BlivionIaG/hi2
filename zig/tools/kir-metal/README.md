# HIX2-KIR-METAL

Sibling of `hix2-kir` for Apple Metal 4. It shares the quantizer schema and
test vectors, not the AMD planner/emitter.

## Current slice

- Apple target capabilities (`targets.zig`).
- `kernels/metal/quant/fwht128.metal`: FWHT-128 input rotation with HI2
  column signs.
- `kernels/metal/quant/viterbi_u24_k2p5.metal`: 256-thread threadgroup,
  top-64 tail-biting Viterbi for one 16×16 tile, 20 packed words.
- `tools/kir-metal/test_viterbi.swift`: Metal runtime harness, writes q/words
  and checks the packed bitstream.

## Verified on M5u

```text
xcrun -sdk macosx metal -c fwht128.metal -o /tmp/fwht128.air   OK
xcrun -sdk macosx metal -c viterbi_u24_k2p5.metal -o /tmp/viterbi.air OK
swift tools/kir-metal/test_viterbi.swift ...                    OK
decoded words == q                                              diff 0
MSE 0.768 vs Python CPU beam16 0.939 on the same tile
```

## Not here

- No HIP/HSACO, no KFD, no ROCm.
- No PyTorch/MPS/MLX runtime shim.
- No Zig Metal host yet, no NAX GEMM planner, no MSL emitter.
- K0 constants are currently literals in MSL; the emitter must generate them
  from the shared codec table before this is considered duplication-free.

## M5u 3.0bpw Metal path

Build and run the Zig quantizer on macOS:

```bash
cd tools/quantizer
zig build
HI2_METAL=1 \
HI2_METAL_MSL=../../kernels/metal/quant/viterbi_u24_k2p5.metal \
./zig-out/bin/hi2-zig quantize-model SRC.safetensors CONFIG.json OUT.safetensors OUT_CONFIG.json \
  --target-bpw 3.0 --allow-nonproduction --qad 0
```

`--target-bpw 3.0` selects `u24_tri_k3` (ks=12, nw=24); `--target-bpw 2.75` selects `u24_tri_f1_k2p75_d4` (ks=7, nw=22). The Metal batch is a C/Objective-C
ABI in `metal_batch.m`; it dispatches one 256-thread threadgroup per 16x16 tile. `HI2_METAL_MSL`
must point at `viterbi_u24_k2p5.metal`; the `KIR_KS`/`KIR_NW` macros are supplied per codec.
`batch_decode_check.zig` verifies that Metal `words` decode to the Metal `q` for ks=10 and ks=12.
