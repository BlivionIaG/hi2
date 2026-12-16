// HIX2-KIR-METAL: quantizer per-row FWHT-128 + column signs + RMS/sigma norm.
//
// One 128-thread threadgroup per output row. Consumes raw f32 rows
// [src_rows, cols] (cols a multiple of 128, rows a multiple of 16), applies the
// exact encoder transform (rot1d per 128-wide block with SEED_COL column signs,
// then the per-row scale = rms / sigma_c), and writes normalized f32 targets in
// the 16x16 tile layout consumed by the batch Viterbi kernels.
//
// The transform and RMS accumulation use double-float (two f32 limbs) because
// the CPU fallback uses f64 intermediates before rounding to f32. Double-float
// keeps the GPU result byte-identical to the CPU `kir_compute.rot1d` /
// `rowRms` path for the normative encoder bytes.
//
// buffer(0): src device const float* [src_rows, cols] row-major raw f32
// buffer(1): targets device float* [n_tiles, 256] 16x16 tile-major normalized
//            (output rows remain group rows, in `row_map` group order)
// buffer(2): row_scale device float* [rows] (rms / sigma_c, zero row -> 1.0)
// buffer(3): blk_scale device half* [rows, n_blk] when blk_k != 0
// buffer(4): constant KirPreprocessRowsParams& { rows, cols, blk_k, n_blk,
//            sigma_c, reserved }
// buffer(5): device const uint* row_map [rows] when reserved != 0; source row
//            for output row `row` is `row_map[row]` in the original
//            `src_rows x cols` matrix. When reserved == 0, source row == row.
//
// Threadgroup grid: (rows, 1, 1), 128 threads per threadgroup.
//
// Historical benchmark note (Apple M4 Pro, 20-core, macOS 27.2, synthetic
// 7680x2048 f32 matrix, 2.75 bpw cid 5 u24_tri_f1_k2p75_d4, blk_k=0, QAD off,
// ReleaseFast; measured with the older f32-Kahan emitter, retained as context;
// re-measure before citing with the double-float emitter above):
//   before (CPU per-row rot1d/RMS + Metal Viterbi batch):
//     5.95 s wall, 0.72 s user
//   after  (one kir_metal_preprocess_rows dispatch + Metal Viterbi batch):
//     5.40 s wall, 0.20 s user  (-0.55 s wall / -9.2%, -72% user CPU)
//   older emitter alone on the same matrix: ~17 ms warm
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

// Double-float representation of f64(1 / sqrt(128)).
constant float KIR_INV_SQRT128_HI = 0.0883883461356163f;
constant float KIR_INV_SQRT128_LO = 1.512702185735293e-09f;

struct kir_dd {
    float hi;
    float lo;
};

static inline kir_dd kir_dd_make(float hi, float lo) {
    kir_dd r;
    r.hi = hi;
    r.lo = lo;
    return r;
}

static inline kir_dd kir_dd_from_float(float x) {
    return kir_dd_make(x, 0.0f);
}

// Error-free transformation: s + e == a + b exactly in real arithmetic.
static inline kir_dd kir_dd_two_sum(float a, float b) {
    const float s = a + b;
    const float bb = s - a;
    const float e = (a - (s - bb)) + (b - bb);
    return kir_dd_make(s, e);
}

static inline kir_dd kir_dd_add(kir_dd a, kir_dd b) {
    kir_dd s = kir_dd_two_sum(a.hi, b.hi);
    kir_dd t = kir_dd_two_sum(a.lo, b.lo);
    s = kir_dd_two_sum(s.hi, s.lo + t.hi);
    s = kir_dd_two_sum(s.hi, s.lo + t.lo);
    return s;
}

static inline kir_dd kir_dd_sub(kir_dd a, kir_dd b) {
    return kir_dd_add(a, kir_dd_make(-b.hi, -b.lo));
}

// Exact product of two f32 values split into hi + lo.
static inline kir_dd kir_dd_two_prod(float a, float b) {
    const float p = a * b;
    const float e = fma(a, b, -p);
    return kir_dd_make(p, e);
}

static inline kir_dd kir_dd_mul(kir_dd a, kir_dd b) {
    kir_dd p = kir_dd_two_prod(a.hi, b.hi);
    const float cross = fma(a.hi, b.lo, a.lo * b.hi);
    p = kir_dd_two_sum(p.hi, p.lo + cross);
    return p;
}

static inline float kir_dd_to_float(kir_dd a) {
    return a.hi + a.lo;
}

static inline kir_dd kir_dd_recip(kir_dd b) {
    const float bf = kir_dd_to_float(b);
    if (!(bf > 0.0f) && !(bf < 0.0f)) return kir_dd_from_float(0.0f);
    kir_dd r = kir_dd_from_float(1.0f / bf);
    const kir_dd two = kir_dd_from_float(2.0f);
    for (int i = 0; i < 2; i++) {
        const kir_dd br = kir_dd_mul(b, r);
        r = kir_dd_mul(r, kir_dd_sub(two, br));
    }
    return r;
}

static inline kir_dd kir_dd_div(kir_dd a, kir_dd b) {
    return kir_dd_mul(a, kir_dd_recip(b));
}

// High-precision sqrt for nonnegative inputs; returns hi + lo rounded f32
// through kir_dd_to_float.
static inline kir_dd kir_dd_sqrt(kir_dd x) {
    const float xf = kir_dd_to_float(x);
    if (!(xf > 0.0f)) return kir_dd_from_float(0.0f);
    kir_dd z = kir_dd_from_float(1.0f / sqrt(xf));
    const kir_dd half_val = kir_dd_from_float(0.5f);
    const kir_dd three_half = kir_dd_from_float(1.5f);
    for (int i = 0; i < 3; i++) {
        const kir_dd z2 = kir_dd_mul(z, z);
        const kir_dd xz2 = kir_dd_mul(x, z2);
        const kir_dd term = kir_dd_sub(three_half, kir_dd_mul(half_val, xz2));
        z = kir_dd_mul(z, term);
    }
    return kir_dd_mul(x, z);
}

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

// Sum one double-float value per thread across a 128-thread threadgroup with a
// tree reduction. The trailing barrier keeps the scratch arrays reusable.
static inline kir_dd kir_reduce_128_dd(
    threadgroup float* red_hi,
    threadgroup float* red_lo,
    kir_dd value,
    uint tid)
{
    red_hi[tid] = value.hi;
    red_lo[tid] = value.lo;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = 64u; stride > 0u; stride >>= 1u) {
        if (tid < stride) {
            const kir_dd a = kir_dd_make(red_hi[tid], red_lo[tid]);
            const kir_dd b = kir_dd_make(red_hi[tid + stride], red_lo[tid + stride]);
            const kir_dd s = kir_dd_add(a, b);
            red_hi[tid] = s.hi;
            red_lo[tid] = s.lo;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const kir_dd total = kir_dd_make(red_hi[0], red_lo[0]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return total;
}

kernel void kir_metal_preprocess_rows(
    device const float* src [[buffer(0)]],
    device float* targets [[buffer(1)]],
    device float* row_scale [[buffer(2)]],
    device half* blk_scale [[buffer(3)]],
    constant KirPreprocessRowsParams& args [[buffer(4)]],
    device const uint* row_map [[buffer(5)]],
    uint tid [[thread_position_in_threadgroup]],
    uint row [[threadgroup_position_in_grid]])
{
    if (row >= args.rows || tid >= 128u) return;

    const uint cols = args.cols;
    const uint n_kt = cols >> 4u;
    const uint n_blocks = cols >> 7u;
    const uint src_row = (args.reserved != 0u) ? row_map[row] : row;
    const size_t row_base = (size_t)src_row * (size_t)cols;

    threadgroup float s_hi[128];
    threadgroup float s_lo[128];
    threadgroup float red_hi[128];
    threadgroup float red_lo[128];

    const kir_dd inv_sqrt = kir_dd_make(KIR_INV_SQRT128_HI, KIR_INV_SQRT128_LO);

    // Pass 1: rotate each 128-wide block, write the unnormalized rotated f32
    // values to their final tile positions, and accumulate the row sum of
    // squares in double-float.
    kir_dd sum_sq = kir_dd_from_float(0.0f);
    for (uint block = 0u; block < n_blocks; block++) {
        const uint col = (block << 7u) + tid;
        const float x = src[row_base + (size_t)col] * kir_col_sign(col);
        s_hi[tid] = x;
        s_lo[tid] = 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint n = 1u; n < 128u; n <<= 1u) {
            if ((tid & n) == 0u) {
                const kir_dd a = kir_dd_make(s_hi[tid], s_lo[tid]);
                const kir_dd b = kir_dd_make(s_hi[tid + n], s_lo[tid + n]);
                const kir_dd s = kir_dd_add(a, b);
                const kir_dd d = kir_dd_sub(a, b);
                s_hi[tid] = s.hi;
                s_lo[tid] = s.lo;
                s_hi[tid + n] = d.hi;
                s_lo[tid + n] = d.lo;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        const kir_dd scaled = kir_dd_mul(kir_dd_make(s_hi[tid], s_lo[tid]), inv_sqrt);
        const float v = kir_dd_to_float(scaled);
        targets[kir_target_offset(row, col, n_kt)] = v;
        sum_sq = kir_dd_add(sum_sq, kir_dd_two_prod(v, v));
    }

    const kir_dd total_sq = kir_reduce_128_dd(red_hi, red_lo, sum_sq, tid);
    const kir_dd row_avg = kir_dd_div(total_sq, kir_dd_from_float((float)cols));
    const kir_dd rms_dd = kir_dd_sqrt(row_avg);
    const float rms = kir_dd_to_float(rms_dd);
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
    const bool zero_row = (total_sq.hi == 0.0f && total_sq.lo == 0.0f);
    for (uint b = 0u; b < args.n_blk; b++) {
        const uint block0 = b * blocks_per_blk;
        kir_dd blk_sum = kir_dd_from_float(0.0f);
        for (uint bi = 0u; bi < blocks_per_blk; bi++) {
            const uint col = ((block0 + bi) << 7u) + tid;
            const float v = targets[kir_target_offset(row, col, n_kt)];
            blk_sum = kir_dd_add(blk_sum, kir_dd_two_prod(v, v));
        }
        const kir_dd blk_total = kir_reduce_128_dd(red_hi, red_lo, blk_sum, tid);
        const kir_dd blk_avg = kir_dd_div(blk_total, kir_dd_from_float((float)blk_k));
        const kir_dd brms_dd = kir_dd_sqrt(blk_avg);
        const bool zero_blk = (blk_total.hi == 0.0f && blk_total.lo == 0.0f);
        float rel = 1.0f;
        if (!zero_row && !zero_blk) {
            rel = kir_dd_to_float(kir_dd_div(brms_dd, rms_dd));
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
