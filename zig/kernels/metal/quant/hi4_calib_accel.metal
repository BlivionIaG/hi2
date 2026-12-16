// HIX2-KIR-METAL HI4 calibration accelerator kernels.
// Shared ABI with src/quantizer/port/hi4_calib_accel.m.
//
// Kernels:
//   kir_hi4_rotate_rows_dd   - sign + normalized FWHT-128 on f64-split rows
//   kir_hi4_rotate_weights_dd- sign + normalized FWHT-128 on f32 weighted rows
//   kir_hi4_transpose_dd     - 16x16 tiled transpose of hi/lo f32 matrices
//   kir_hi4_group_search     - HI4 Hessian-weighted group-scale search (one warp per row)
//   kir_hi4_gptq_update      - in-place GPTQ rank-group update on padded work f32
//
// All arithmetic is FP32/FP32-pair (double-float) Metal; no f64 is used on GPU.
#include <metal_stdlib>
using namespace metal;

struct Hi4RotArgs {
    uint rows;
    uint cols;
    uint seed;
    uint col_off;
};

struct Hi4TransposeArgs {
    uint rows;
    uint cols;
};

struct Hi4GroupSearchArgs {
    uint rows;
    uint cols;
    uint group;
    uint ng;
    uint g0;
    uint group_index;
    int qmin;
    int qmax;
    float clips[3];
    uint nclips;
    uint qad;
    uint has_h;
};

struct Hi4UpdateArgs {
    uint rows;
    uint cols;
    uint k;
    uint group;
    uint g0;
    uint start_col;
    uint width;
};

// ---------------------------------------------------------------------------
// Double-float helpers (48-bit effective precision on top of FP32)
// ---------------------------------------------------------------------------
struct Hi4Dd {
    float hi;
    float lo;
};

inline Hi4Dd hi4_dd_add(Hi4Dd a, Hi4Dd b) {
    float s = a.hi + b.hi;
    float v = s - a.hi;
    float e = (a.hi - (s - v)) + (b.hi - v);
    e += a.lo + b.lo;
    float hi = s + e;
    float lo = e - (hi - s);
    return {hi, lo};
}

inline Hi4Dd hi4_dd_sub(Hi4Dd a, Hi4Dd b) {
    return hi4_dd_add(a, {-b.hi, -b.lo});
}

inline Hi4Dd hi4_dd_mul_f32(Hi4Dd a, float b) {
    float p = a.hi * b;
    float e = fma(a.hi, b, -p) + a.lo * b;
    float hi = p + e;
    float lo = e - (hi - p);
    return {hi, lo};
}

inline Hi4Dd hi4_dd_mul(Hi4Dd a, Hi4Dd b) {
    float p = a.hi * b.hi;
    float e = fma(a.hi, b.hi, -p) + a.hi * b.lo + a.lo * b.hi;
    float hi = p + e;
    float lo = e - (hi - p);
    return {hi, lo};
}

constant Hi4Dd HI4_INV_SQRT128 = {0x1.6a09e6p-4f, 0x1.9fcef4p-30f};

inline float hi4_col_sign(uint seed, uint idx) {
    uint h = (seed ^ idx) * 2654435761u;
    return ((h >> 31) != 0u) ? -1.0f : 1.0f;
}

// ---------------------------------------------------------------------------
// Hessian row rotation in double-float: dst = sign * normalized_FWHT(src)
// src_hi/src_lo carry the host f64 split. Grid: (cols/128, rows, 1), 128 threads.
// ---------------------------------------------------------------------------
kernel void kir_hi4_rotate_rows_dd(
    device const float* src_hi [[buffer(0)]],
    device const float* src_lo [[buffer(1)]],
    device float* dst_hi [[buffer(2)]],
    device float* dst_lo [[buffer(3)]],
    constant Hi4RotArgs& args [[buffer(4)]],
    uint tgx [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]])
{
    if (lid >= 128u) return;
    threadgroup float sh_hi[128];
    threadgroup float sh_lo[128];
    const uint blocks = args.cols / 128u;
    const uint row = tgx / blocks;
    const uint block = tgx % blocks;
    if (row >= args.rows || block * 128u >= args.cols) return;
    const uint idx = row * args.cols + block * 128u + lid;
    const uint sign_idx = args.col_off + block * 128u + lid;
    const float sign = hi4_col_sign(args.seed, sign_idx);
    Hi4Dd v = {src_hi[idx] * sign, src_lo[idx] * sign};
    sh_hi[lid] = v.hi;
    sh_lo[lid] = v.lo;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint stride = 1u; stride < 128u; stride <<= 1u) {
        Hi4Dd a = {sh_hi[lid], sh_lo[lid]};
        Hi4Dd b = {sh_hi[lid ^ stride], sh_lo[lid ^ stride]};
        Hi4Dd c = ((lid & stride) == 0u) ? hi4_dd_add(a, b) : hi4_dd_sub(b, a);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        sh_hi[lid] = c.hi;
        sh_lo[lid] = c.lo;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    Hi4Dd out = hi4_dd_mul({sh_hi[lid], sh_lo[lid]}, HI4_INV_SQRT128);
    dst_hi[idx] = out.hi;
    dst_lo[idx] = out.lo;
}

// ---------------------------------------------------------------------------
// Weight row rotation: input f32 normalized by row_scale (f32 division,
// matching kir.rot1dSeed), signs + FWHT in double-float, output f32.
// Grid: (cols/128, rows, 1), 128 threads.
// ---------------------------------------------------------------------------
kernel void kir_hi4_rotate_weights_dd(
    device const float* src [[buffer(0)]],
    device const float* row_scale [[buffer(1)]],
    device float* dst [[buffer(2)]],
    constant Hi4RotArgs& args [[buffer(3)]],
    uint tgx [[threadgroup_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]])
{
    if (lid >= 128u) return;
    threadgroup float sh_hi[128];
    threadgroup float sh_lo[128];
    const uint blocks = args.cols / 128u;
    const uint row = tgx / blocks;
    const uint block = tgx % blocks;
    if (row >= args.rows || block * 128u >= args.cols) return;
    const uint idx = row * args.cols + block * 128u + lid;
    const uint sign_idx = args.col_off + block * 128u + lid;
    const float sign = hi4_col_sign(args.seed, sign_idx);
    float v = src[idx] / row_scale[row];
    v *= sign;
    sh_hi[lid] = v;
    sh_lo[lid] = 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint stride = 1u; stride < 128u; stride <<= 1u) {
        Hi4Dd a = {sh_hi[lid], sh_lo[lid]};
        Hi4Dd b = {sh_hi[lid ^ stride], sh_lo[lid ^ stride]};
        Hi4Dd c = ((lid & stride) == 0u) ? hi4_dd_add(a, b) : hi4_dd_sub(b, a);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        sh_hi[lid] = c.hi;
        sh_lo[lid] = c.lo;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    Hi4Dd out = hi4_dd_mul({sh_hi[lid], sh_lo[lid]}, HI4_INV_SQRT128);
    dst[idx] = out.hi + out.lo;
}

// ---------------------------------------------------------------------------
// Tiled transpose of hi/lo matrices. Grid: (ceil(cols/16), ceil(rows/16)).
// Threadgroup: 256 threads, tile 16x16.
// ---------------------------------------------------------------------------
kernel void kir_hi4_transpose_dd(
    device const float* src_hi [[buffer(0)]],
    device const float* src_lo [[buffer(1)]],
    device float* dst_hi [[buffer(2)]],
    device float* dst_lo [[buffer(3)]],
    constant Hi4TransposeArgs& args [[buffer(4)]],
    uint tgx [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]])
{
    threadgroup float sh_hi[16][16];
    threadgroup float sh_lo[16][16];
    const uint tiles_x = (args.cols + 15u) / 16u;
    const uint tile_x = tgx % tiles_x;
    const uint tile_y = tgx / tiles_x;
    const uint tx = tid & 15u;
    const uint ty = tid >> 4;
    const uint x = tile_x * 16u + tx;
    const uint y = tile_y * 16u + ty;
    if (x < args.cols && y < args.rows) {
        const uint idx = y * args.cols + x;
        sh_hi[ty][tx] = src_hi[idx];
        sh_lo[ty][tx] = src_lo[idx];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint ox = tile_y * 16u + tx;
    const uint oy = tile_x * 16u + ty;
    if (ox < args.rows && oy < args.cols) {
        const uint idx = oy * args.rows + ox;
        dst_hi[idx] = sh_hi[tx][ty];
        dst_lo[idx] = sh_lo[tx][ty];
    }
}

// ---------------------------------------------------------------------------
// E4M3 round (exact port of hi4.e4m3FromF32/e4m3ToF32) and round-half-even.
// ---------------------------------------------------------------------------
inline float hi4_e4m3_round_f32(float x) {
    uint bits = as_type<uint>(x);
    uint sign = (bits >> 31) & 1u;
    uint sign_bit = sign << 7;
    uint exp_bits = (bits >> 23) & 0xFFu;
    uint mant_bits = bits & 0x7FFFFFu;
    uint code = 0u;

    if (exp_bits == 0xFFu) {
        code = sign_bit | ((mant_bits != 0u) ? 0x7Fu : 0x7Eu);
    } else if (exp_bits == 0u) {
        code = sign_bit;
    } else {
        uint ax_bits = bits & 0x7FFFFFFFu;
        float ax = as_type<float>(ax_bits);
        if (ax >= 448.0f) {
            code = sign_bit | 0x7Eu;
        } else if (ax < 0.015625f) {
            float scaled = ax * 512.0f;
            float fl = floor(scaled);
            int m = (int)fl;
            float frac = scaled - fl;
            if (frac > 0.5f || (frac == 0.5f && (m & 1) != 0)) m += 1;
            if (m >= 8) {
                code = sign_bit | 0x08u;
            } else {
                code = sign_bit | (uint)m;
            }
        } else {
            int exp_unbiased = (int)exp_bits - 127;
            uint q = mant_bits >> 20;
            uint rem = mant_bits & 0xFFFFFu;
            int sig = 8 + (int)q;
            if (rem > 0x80000u || (rem == 0x80000u && (sig & 1) != 0)) sig += 1;
            int e_biased = exp_unbiased + 7;
            if (sig == 16) {
                sig = 8;
                e_biased += 1;
            }
            if (e_biased > 15 || (e_biased == 15 && sig > 14)) {
                code = sign_bit | 0x7Eu;
            } else if (e_biased < 1) {
                code = sign_bit;
            } else {
                code = sign_bit | (((uint)e_biased) << 3) | ((uint)(sig - 8));
            }
        }
    }
    // Decode E4M3.
    uint dsign = (code >> 7) << 31;
    uint dexp = (code >> 3) & 0xFu;
    uint dman = code & 0x7u;
    if (dexp == 0xFu && dman == 0x7u) {
        return as_type<float>(dsign | 0x7FC00000u);
    }
    if (dexp == 0u) {
        float mag = (float)dman * (1.0f / 512.0f);
        return (dsign != 0u) ? -mag : mag;
    }
    uint fbits = dsign | ((dexp + 120u) << 23) | (dman << 20);
    return as_type<float>(fbits);
}

inline float hi4_round_half_even(float x) {
    if (!isfinite(x)) return x;
    float f = floor(x);
    if (x - f == 0.5f) {
        int fi = (int)f;
        return ((fi & 1) == 0) ? f : f + 1.0f;
    }
    return rint(x);
}

// ---------------------------------------------------------------------------
// HI4 Hessian-weighted group-scale search.
// Inputs:
//   work      [rows, cols] f32 (current permuted GPTQ work matrix)
//   hgg_all   [ng, group, group] f32 (permuted Hessian diagonal blocks)
//   q_out     [rows, group] i8
//   e_out     [rows, group] f32 (blk - q * best_scale)
//   scale_out [rows] f32
// Grid: (ceil(rows / 8), 1, 1), 256 threads (8 simdgroups of 32).
// ---------------------------------------------------------------------------
kernel void kir_hi4_group_search(
    device const float* work [[buffer(0)]],
    device const float* hgg_all [[buffer(1)]],
    device char* q_out [[buffer(2)]],
    device float* e_out [[buffer(3)]],
    device float* scale_out [[buffer(4)]],
    constant Hi4GroupSearchArgs& args [[buffer(5)]],
    uint tgx [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]])
{
    threadgroup float s_hgg[32 * 32];
    const uint group = args.group;
    const uint hgg_elems = group * group;
    const uint tid = simd_id * 32u + lane;
    for (uint i = tid; i < hgg_elems; i += 256u) {
        s_hgg[i] = args.has_h != 0u ? hgg_all[args.group_index * hgg_elems + i] : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint row = tgx * 8u + simd_id;
    if (row >= args.rows) return;
    const bool active = lane < group;
    float blk = 0.0f;
    if (active) {
        blk = work[(size_t)row * (size_t)args.cols + (size_t)args.g0 + (size_t)lane];
    }
    float amax = simd_max(fabs(blk));
    if (!(amax > 1e-12f)) amax = 1e-12f;

    const float qmin_f = (float)args.qmin;
    const float qmax_f = (float)args.qmax;
    float best_cost = INFINITY;
    float best_s = 0.0f;
    int best_q = 0;
    const uint nscales = (args.qad != 0u) ? 3u : 1u;

    for (uint ci = 0; ci < args.nclips; ci++) {
        float c = args.clips[ci];
        float s8 = hi4_e4m3_round_f32(amax / c);
        for (uint si = 0; si < nscales; si++) {
            float s = s8;
            if (si == 1u) s = hi4_e4m3_round_f32(s8 * 1.125f);
            else if (si == 2u) s = hi4_e4m3_round_f32(s8 * 0.875f);
            float s_div = (s < 1e-30f) ? 1e-30f : s;
            float ratio = blk / s_div;
            float qf = hi4_round_half_even(ratio);
            if (qf < qmin_f) qf = qmin_f;
            if (qf > qmax_f) qf = qmax_f;
            int qi = (int)qf;
            float err = active ? (blk - qf * s) : 0.0f;
            float cost_lane = 0.0f;
            if (args.has_h != 0u) {
                float he = 0.0f;
                if (active) {
                    const uint row_base = lane * group;
                    for (uint j = 0; j < group; j++) {
                        float ej = simd_shuffle(err, j);
                        he = fma(s_hgg[row_base + j], ej, he);
                    }
                    cost_lane = err * he;
                }
            } else {
                cost_lane = err * err;
            }
            float cost = simd_sum(cost_lane);
            if (cost < best_cost) {
                best_cost = cost;
                best_s = s;
                best_q = qi;
            }
        }
    }

    if (active) {
        q_out[(size_t)row * (size_t)group + (size_t)lane] = (char)best_q;
        e_out[(size_t)row * (size_t)group + (size_t)lane] = blk - (float)best_q * best_s;
    }
    if (lane == 0u) {
        scale_out[row] = best_s;
    }
}

// ---------------------------------------------------------------------------
// GPTQ rank-group work update:
//   work[row, start_col + col] -= sum_i e_buf[row, i] * p_buf[col, i]
// Grid: (ceil(width/16), ceil(rows/16), 1), threadgroup 16x16 = 256.
// ---------------------------------------------------------------------------
kernel void kir_hi4_gptq_update(
    device float* work [[buffer(0)]],
    device const float* e_buf [[buffer(1)]],
    device const float* p_buf [[buffer(2)]],
    constant Hi4UpdateArgs& args [[buffer(3)]],
    uint tgx [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]])
{
    threadgroup float s_e[16][32];
    threadgroup float s_p[16][32];
    const uint tx = tid & 15u;
    const uint ty = tid >> 4;
    const uint group = args.group;
    const uint tiles_x = (args.width + 15u) / 16u;
    const uint tile_x = tgx % tiles_x;
    const uint tile_y = tgx / tiles_x;
    const uint row0 = tile_y * 16u;
    const uint col_tile0 = tile_x * 16u;
    const uint row_base = row0 + ty;
    const uint col_base = col_tile0 + ty;

    // Load E rows: thread (ty,tx) loads group element tx and tx+16 for its row.
    if (row_base < args.rows) {
        s_e[ty][tx] = (tx < group) ? e_buf[(size_t)row_base * (size_t)group + (size_t)tx] : 0.0f;
        if (tx + 16u < group) {
            s_e[ty][tx + 16u] = e_buf[(size_t)row_base * (size_t)group + (size_t)(tx + 16u)];
        }
    } else {
        s_e[ty][tx] = 0.0f;
        if (tx + 16u < group) s_e[ty][tx + 16u] = 0.0f;
    }
    // Load P rows: thread (ty,tx) loads group element tx and tx+16 for column col_base.
    if (col_base < args.width) {
        s_p[ty][tx] = (tx < group) ? p_buf[(size_t)col_base * (size_t)group + (size_t)tx] : 0.0f;
        if (tx + 16u < group) {
            s_p[ty][tx + 16u] = p_buf[(size_t)col_base * (size_t)group + (size_t)(tx + 16u)];
        }
    } else {
        s_p[ty][tx] = 0.0f;
        if (tx + 16u < group) s_p[ty][tx + 16u] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint row = row0 + ty;
    const uint col = col_tile0 + tx;
    if (row < args.rows && col < args.width) {
        float acc = 0.0f;
        for (uint i = 0; i < group; i++) {
            acc = fma(s_e[ty][i], s_p[tx][i], acc);
        }
        const size_t idx = (size_t)row * (size_t)args.k + (size_t)args.start_col + (size_t)col;
        work[idx] -= acc;
    }
}
