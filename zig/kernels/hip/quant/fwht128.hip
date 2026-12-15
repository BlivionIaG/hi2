// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the hix2 project
//
// HIX2-KIR-HIP: quantizer FWHT-128 input rotation (V620 / gfx1030).
//
// Plain AMDGCN/HIP-source kernel: no ROCm/HIP runtime headers and no runtime
// API calls. Compiled offline to a standalone HSACO loaded through hix2's
// direct KFD/AQL loader.
//
// Layout matches kernels/metal/quant/fwht128.metal:
//   src: contiguous F32 [num_tiles * 128], one 128-wide block per tile.
//   dst: contiguous F32 [num_tiles * 128]; may alias src (in-place is safe).
//   One 128-thread workgroup per tile.
// Sign rule matches hi2_v6.colSign / Metal:
//   h = (seed ^ (col_off + idx)) * 2654435761u,
//   sign = (h >> 31) ? -1.0f : +1.0f.
// With col_off = 0 and seed = 0x12345678 the output is the same as the Metal
// kernel: FWHT-128 followed by scale 1/sqrt(128).

struct KirHipFwht128Args {
    unsigned long long src_va;
    unsigned long long dst_va;
    unsigned int num_tiles;
    unsigned int col_off;
    unsigned int seed;
    unsigned int pad;
};
static_assert(sizeof(KirHipFwht128Args) == 32, "KirHipFwht128Args must be 32 bytes");

#define KIR_FWHT_TILE 128u
#define KIR_HASH_MUL 2654435761u
#define KIR_INV_SQRT128 0.08838834764831845f

#if defined(__HIP_DEVICE_COMPILE__)
#define KIR_GLOBAL_PTR(T) T __attribute__((address_space(1))) *
#define KIR_GLOBAL_CPTR(T) const T __attribute__((address_space(1))) *
#else
#define KIR_GLOBAL_PTR(T) T*
#define KIR_GLOBAL_CPTR(T) const T*
#endif

extern "C" __global__ __launch_bounds__(128)
void kir_hip_fwht128(KirHipFwht128Args args) {
    const unsigned int tile = static_cast<unsigned int>(blockIdx.x);
    if (tile >= args.num_tiles) {
        return;
    }

    const unsigned int tid = static_cast<unsigned int>(threadIdx.x);
    __shared__ __attribute__((aligned(16))) float s[KIR_FWHT_TILE];

    KIR_GLOBAL_CPTR(float) src = reinterpret_cast<KIR_GLOBAL_CPTR(float)>(args.src_va);
    KIR_GLOBAL_PTR(float) dst = reinterpret_cast<KIR_GLOBAL_PTR(float)>(args.dst_va);

    const unsigned int base = tile * KIR_FWHT_TILE;
    const unsigned int col = args.col_off + base + tid;
    const unsigned int h = (args.seed ^ col) * KIR_HASH_MUL;
    s[tid] = src[base + tid] * ((h >> 31) != 0u ? -1.0f : 1.0f);
    __syncthreads();

#pragma unroll
    for (unsigned int n = 1u; n < KIR_FWHT_TILE; n <<= 1) {
        const unsigned int span = n << 1;
        if ((tid & (span - 1u)) < n) {
            const unsigned int i = (tid / span) * span + (tid & (n - 1u));
            const float a = s[i];
            const float b = s[i + n];
            s[i] = a + b;
            s[i + n] = a - b;
        }
        __syncthreads();
    }

    dst[base + tid] = s[tid] * KIR_INV_SQRT128;
}
