// HIX2-KIR-METAL: quantizer FWHT-128 input rotation.
// One threadgroup per 128-wide block; global column signs match hi2 SEED_COL.
#include <metal_stdlib>
using namespace metal;

constant uint KIR_HASH_MUL = 2654435761u;
constant uint KIR_SEED_COL = 0x12345678u;

static inline float kir_col_sign(uint idx, uint seed) {
    uint h = (seed ^ idx) * KIR_HASH_MUL;
    return (h >> 31) ? -1.0f : 1.0f;
}

kernel void kir_metal_fwht128(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    uint tid [[thread_position_in_threadgroup]],
    uint gid [[threadgroup_position_in_grid]])
{
    threadgroup float s[128];
    const uint base = gid * 128u;
    s[tid] = src[base + tid] * kir_col_sign(base + tid, KIR_SEED_COL);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint n = 1u; n < 128u; n <<= 1) {
        const uint span = n << 1;
        if ((tid & (span - 1u)) < n) {
            const uint i = (tid / span) * span + (tid & (n - 1u));
            const float a = s[i];
            const float b = s[i + n];
            s[i] = a + b;
            s[i + n] = a - b;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float scale = 1.0f / sqrt(128.0f);
    dst[base + tid] = s[tid] * scale;
}
