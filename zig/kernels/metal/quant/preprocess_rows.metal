// HIX2-KIR-METAL: quantizer per-row FWHT-128 + column signs + RMS/sigma norm.
//
// One 128-thread threadgroup per input row. Consumes raw f32 rows [rows, cols]
// (cols a multiple of 128, rows a multiple of 16), applies the exact encoder
// transform (rot1d per 128-wide block with SEED_COL column signs, then the
// per-row scale = rms / sigma_c), and writes normalized f32 targets in the
// 16x16 tile layout consumed by the batch Viterbi kernels.
//
// buffer(0): src device const float* [rows, cols] row-major raw f32
// buffer(1): targets device float* [n_tiles, 256] 16x16 tile-major normalized
// buffer(2): row_scale device float* [rows] (rms / sigma_c, zero row -> 1.0)
// buffer(3): blk_scale device half* [rows, n_blk] when blk_k != 0
// buffer(4): constant KirPreprocessRowsParams& { rows, cols, blk_k, n_blk,
//            sigma_c, reserved }
//
// Threadgroup grid: (rows, 1, 1), 128 threads per threadgroup.
// The row RMS uses a per-thread Kahan sum followed by a threadgroup reduction
// to stay within FP32 noise of the CPU f64 accumulator.
//
// Benchmark note (Apple M4 Pro, 20-core, macOS 27.2, synthetic 7680x2048 f32
// matrix, 2.75 bpw cid 5 u24_tri_f1_k2p75_d4, blk_k=0, QAD off, ReleaseFast;
// median of 3 alternating runs of `quantize-tensor`, including safetensors
// I/O, shader compilation, preprocess and Viterbi):
//   before (CPU per-row rot1d/RMS + Metal Viterbi batch):
//     5.95 s wall, 0.72 s user
//   after  (one kir_metal_preprocess_rows dispatch + Metal Viterbi batch):
//     5.40 s wall, 0.20 s user  (-0.55 s wall / -9.2%, -72% user CPU)
//   kir_metal_preprocess_rows alone on the same matrix: ~17 ms warm
//     (includes H2D/D2H shared-buffer copies), ~55 ms cold with compilation.
#include <metal_stdlib>
using namespace metal;

struct KirPreprocessRowsParams {
    uint rows;
    uint cols;
    uint blk_k;
    uint n_blk;
    float sigma_c;
    uint reserved;
};

constant uint KIR_HASH_MUL = 2654435761u;
constant uint KIR_SEED_COL = 0x12345678u;
constant float KIR_INV_SQRT128 = 0.08838834764831845f;

static inline float kir_col_sign(uint idx) {
    const uint h = (KIR_SEED_COL ^ idx) * KIR_HASH_MUL;
    return (h >> 31u) ? -1.0f : 1.0f;
}

static inline size_t kir_target_offset(uint row, uint col, uint n_kt) {
    const uint rt = row >> 4u;
    const uint rr = row & 15u;
    const uint kt = col >> 4u;
    const uint cc = col & 15u;
    const size_t tile_idx = (size_t)rt * (size_t)n_kt + (size_t)kt;
    return tile_idx * 256u + (size_t)(rr * 16u + cc);
}

// Sum one value per thread across a 128-thread threadgroup. The trailing
// barrier keeps the scratch array reusable by the next reduction.
static inline float kir_reduce_128(threadgroup float* red, float value, uint tid) {
    red[tid] = value;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = 64u; stride > 0u; stride >>= 1u) {
        if (tid < stride) red[tid] += red[tid + stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float total = red[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return total;
}

kernel void kir_metal_preprocess_rows(
    device const float* src [[buffer(0)]],
    device float* targets [[buffer(1)]],
    device float* row_scale [[buffer(2)]],
    device half* blk_scale [[buffer(3)]],
    constant KirPreprocessRowsParams& args [[buffer(4)]],
    uint tid [[thread_position_in_threadgroup]],
    uint row [[threadgroup_position_in_grid]])
{
    if (row >= args.rows || tid >= 128u) return;

    const uint cols = args.cols;
    const uint n_kt = cols >> 4u;
    const uint n_blocks = cols >> 7u;
    const size_t row_base = (size_t)row * (size_t)cols;

    threadgroup float s[128];
    threadgroup float red[128];

    // Pass 1: rotate each 128-wide block, write the unnormalized rotated
    // values to their final tile positions, and accumulate the row RMS sum.
    float sum_sq = 0.0f;
    float sum_comp = 0.0f;
    for (uint block = 0u; block < n_blocks; block++) {
        const uint col = (block << 7u) + tid;
        s[tid] = src[row_base + (size_t)col] * kir_col_sign(col);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint n = 1u; n < 128u; n <<= 1u) {
            if ((tid & n) == 0u) {
                const float a = s[tid];
                const float b = s[tid + n];
                s[tid] = a + b;
                s[tid + n] = a - b;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        const float v = s[tid] * KIR_INV_SQRT128;
        targets[kir_target_offset(row, col, n_kt)] = v;

        const float sq = v * v;
        const float y = sq - sum_comp;
        const float t = sum_sq + y;
        sum_comp = (t - sum_sq) - y;
        sum_sq = t;
    }

    const float total_sq = kir_reduce_128(red, sum_sq, tid);
    const float rms = sqrt(total_sq / (float)cols);
    float scale = 1.0f;
    if (rms > 0.0f && args.sigma_c > 0.0f) {
        scale = rms / args.sigma_c;
    }
    if (tid == 0u) row_scale[row] = scale;

    // Pass 2: normalize in place (each thread reads only its own targets).
    if (args.blk_k == 0u) {
        for (uint block = 0u; block < n_blocks; block++) {
            const uint col = (block << 7u) + tid;
            const size_t off = kir_target_offset(row, col, n_kt);
            targets[off] = targets[off] / scale;
        }
        return;
    }

    const uint blk_k = args.blk_k;
    const uint blocks_per_blk = blk_k >> 7u;
    for (uint b = 0u; b < args.n_blk; b++) {
        const uint block0 = b * blocks_per_blk;
        float blk_sum = 0.0f;
        float blk_comp = 0.0f;
        for (uint bi = 0u; bi < blocks_per_blk; bi++) {
            const uint col = ((block0 + bi) << 7u) + tid;
            const float v = targets[kir_target_offset(row, col, n_kt)];
            const float sq = v * v;
            const float y = sq - blk_comp;
            const float t = blk_sum + y;
            blk_comp = (t - blk_sum) - y;
            blk_sum = t;
        }
        const float blk_total = kir_reduce_128(red, blk_sum, tid);
        const float brms = sqrt(blk_total / (float)blk_k);
        float rel = 1.0f;
        if (rms != 0.0f && brms != 0.0f) {
            rel = brms / rms;
        }
        const half rel_h = (half)rel;
        if (tid == 0u) {
            blk_scale[(size_t)row * (size_t)args.n_blk + (size_t)b] = rel_h;
        }
        const float sc = scale * (float)rel_h;
        for (uint bi = 0u; bi < blocks_per_blk; bi++) {
            const uint col = ((block0 + bi) << 7u) + tid;
            const size_t off = kir_target_offset(row, col, n_kt);
            targets[off] = targets[off] / sc;
        }
    }
}
