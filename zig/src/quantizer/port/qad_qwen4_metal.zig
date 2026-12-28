// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the hix2 project
//! Self-contained Metal GPU accelerator for Qwen4/Inkling-2 routed MoE QAD.
//!
//! Executes the entire post-`w13` microbatch step in ONE command buffer on Apple
//! Silicon using `storageModeShared` unified memory and FP32 `simdgroup_matrix`
//! GEMMs:
//!   1. `qad_w13_swiglu_fwht_a8`      - fused `gu_raw * rs_w13` -> SwiGLU -> FWHT-128 -> A8 (+ RFS)
//!   2. `qad_w2_fwd_gemm_{i8,f32}`    - CSR tile-grouped `mid_q @ w2^T` (`simdgroup_float8x8`)
//!   3. `qad_reduce_mse_grad`         - deterministic `top_k` combine + weighted MSE + `g_rs`
//!   4. `qad_w2_bwd_grad_rs`          - double-float `w2.grad_row_scale` + `gy_sc = rw * g_rs * rs_w2`
//!   5. `qad_w2_bwd_gemm_{i8,f32}`    - CSR tile-grouped `gy_sc @ w2` (`simdgroup_float8x8`)
//!   6. `qad_w2_invfwht_bwd`          - `g_mid *= mid_g` -> inverse FWHT-128
//!   7. `qad_swiglu_bwd_w13_grs`      - fused SwiGLU backward + double-float `w13.grad_row_scale`
//!
//! Uses the exact same zero-link-dependency `dlopen` Metal/Objective-C bridge
//! as `qad_refine_metal.zig`, so Linux builds and non-Metal hosts compile with
//! zero extra linker flags and cleanly fall back to CPU.
//!
//! Controlled by `HI2_QAD_METAL=auto|0|1` (default `auto` on macOS Metal).
//! Exact `int8` weight packing is used whenever all `w2.q_unit` entries are
//! exact integers in `[-127, 127]` (`4x` less DRAM bandwidth, bit-exact);
//! otherwise exact `f32` weights are uploaded.

const std = @import("std");
const builtin = @import("builtin");
const Allocator = std.mem.Allocator;

const TILE_BM: usize = 32;
const TILE_BN: usize = 64;
const TILE_BK: usize = 32;
const MIN_PAIRS_AUTO: usize = 256;

pub const Mode = enum { auto, off, on };

const MSL_SOURCE =
    \\#include <metal_stdlib>
    \\#include <metal_simdgroup_matrix>
    \\using namespace metal;
    \\
    \\constant float QAD_INV_SQRT128 = 0.08838834764831845f; // 1/sqrt(128)
    \\constant float QAD_ACT_AMAX_MIN = 1.0e-12f;
    \\constant float QAD_RFS_MEAN_MIN = 1.0e-3f;
    \\constant float QAD_PI_F = 3.14159265358979323846f;
    \\
    \\struct Dd {
    \\    float hi;
    \\    float lo;
    \\};
    \\
    \\inline Dd dd_add(Dd a, Dd b) {
    \\    float s = a.hi + b.hi;
    \\    float v = s - a.hi;
    \\    float e = (a.hi - (s - v)) + (b.hi - v);
    \\    e += a.lo + b.lo;
    \\    float hi = s + e;
    \\    float lo = e - (hi - s);
    \\    return {hi, lo};
    \\}
    \\
    \\inline Dd dd_add_f32(Dd a, float b) {
    \\    float s = a.hi + b;
    \\    float v = s - a.hi;
    \\    float e = (a.hi - (s - v)) + (b - v) + a.lo;
    \\    float hi = s + e;
    \\    float lo = e - (hi - s);
    \\    return {hi, lo};
    \\}
    \\
    \\inline Dd dd_mul_f32(float a, float b) {
    \\    float p = a * b;
    \\    float e = fma(a, b, -p);
    \\    return {p, e};
    \\}
    \\
    \\inline float qad_pw_sgn(uint col, uint seed) {
    \\    uint x = (col * 0x9E3779B1u) ^ (seed * 0x85EBCA77u);
    \\    x ^= x >> 15;
    \\    x *= 0x2C1B3C6Du;
    \\    x ^= x >> 12;
    \\    x *= 0x297A2D39u;
    \\    x ^= x >> 15;
    \\    return ((x & 1u) != 0u) ? -1.0f : 1.0f;
    \\}
    \\
    \\inline float qad_sigmoid_stable(float x) {
    \\    float e = exp(-fabs(x));
    \\    return (x >= 0.0f) ? (1.0f / (1.0f + e)) : (e / (1.0f + e));
    \\}
    \\
    \\inline void fwht128_tg(threadgroup float* sh, uint lid) {
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    for (uint h = 1u; h < 128u; h <<= 1u) {
    \\        float a = sh[lid];
    \\        float b = sh[lid ^ h];
    \\        float c = ((lid & h) == 0u) ? (a + b) : (b - a);
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\        sh[lid] = c;
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    }
    \\}
    \\
    \\inline float qad_cos_pi_norm_plus_int(float x_norm, float q) {
    \\    float t = QAD_PI_F * (x_norm - 0.5f);
    \\    float t2 = t * t;
    \\    float p = fma(t2, fma(t2, fma(t2, fma(t2, fma(t2,
    \\        -1.0f / 39916800.0f, 1.0f / 362880.0f),
    \\        -1.0f / 5040.0f), 1.0f / 120.0f), -1.0f / 6.0f), 1.0f);
    \\    float s = t * p;
    \\    int q_i = (int)q;
    \\    return ((q_i & 1) == 0) ? -s : s;
    \\}
    \\
    \\struct StepArgs {
    \\    uint n_exp;
    \\    uint total_tok;
    \\    uint total_pairs;
    \\    uint t_len;
    \\    uint h;
    \\    uint inter;
    \\    uint top_k;
    \\    uint compute_grad;
    \\    float rfs_a;
    \\    float rfs_c;
    \\    float inv_tok;
    \\    float two_inv_loss_scale;
    \\    uint n_tiles_m;
    \\    uint n_tiles_n_fwd;
    \\    uint n_tiles_n_bwd;
    \\    uint has_w13_out;
    \\    float gate_cap;
    \\    float up_cap;
    \\    uint pad0;
    \\    uint pad1;
    \\};
    \\
    \\struct TileDesc {
    \\    uint exp_id;
    \\    uint p_start;
    \\    uint m_len;
    \\    uint reserved;
    \\};
    \\
    \\// 1. Fused w13 scale + SwiGLU + FWHT-128 + A8 (+ optional RFS gain).
    \\// One threadgroup (128 threads) per routed pair p in [0, total_pairs).
    \\kernel void qad_w13_swiglu_fwht_a8(
    \\    device const float* gu_raw [[buffer(0)]],
    \\    device const float* w13_rs [[buffer(1)]],
    \\    device const uint* pair_src [[buffer(2)]],
    \\    device const uint* pair_exp [[buffer(3)]],
    \\    device const float* sgn_i [[buffer(4)]],
    \\    device float* mid_q [[buffer(5)]],
    \\    device float* mid_g [[buffer(6)]],
    \\    constant StepArgs& args [[buffer(7)]],
    \\    device const float* out_term [[buffer(8)]],
    \\    uint p [[threadgroup_position_in_grid]],
    \\    uint lid [[thread_position_in_threadgroup]])
    \\{
    \\    if (p >= args.total_pairs) return;
    \\    const uint inter = args.inter;
    \\    const uint i2 = inter * 2u;
    \\    const uint n_blk = inter / 128u;
    \\    const uint sp = pair_src[p];
    \\    const uint eid = pair_exp[p];
    \\    device const float* gr_row = gu_raw + (ulong)sp * i2;
    \\    device const float* ot_row = (args.has_w13_out != 0u) ? (out_term + (ulong)sp * i2) : nullptr;
    \\    device const float* rs_row = w13_rs + (ulong)eid * i2;
    \\    device float* mq_row = mid_q + (ulong)p * inter;
    \\    device float* mg_row = mid_g + (ulong)p * inter;
    \\
    \\    threadgroup float sh[128];
    \\    threadgroup float red_hi[128];
    \\    threadgroup float red_lo[128];
    \\
    \\    // Keep rotated values in registers for typical inter <= 1024 (n_blk <= 8).
    \\    float reg_rot[16];
    \\    float local_amax = 0.0f;
    \\    bool use_regs = (n_blk <= 16u);
    \\
    \\    for (uint b = 0u; b < n_blk; b++) {
    \\        uint j = b * 128u + lid;
    \\        float gv = gr_row[j] * rs_row[j];
    \\        float uv = gr_row[inter + j] * rs_row[inter + j];
    \\        if (args.has_w13_out != 0u) {
    \\            gv += ot_row[j];
    \\            uv += ot_row[inter + j];
    \\        }
    \\        float md;
    \\        if (args.gate_cap > 0.0f) {
    \\            float tg = tanh(gv / args.gate_cap);
    \\            float tu = tanh(uv / args.up_cap);
    \\            float sig = qad_sigmoid_stable(gv);
    \\            md = (args.gate_cap * tg) * sig * (args.up_cap * tu);
    \\        } else {
    \\            float sig = qad_sigmoid_stable(gv);
    \\            md = (gv * sig) * uv;
    \\        }
    \\        sh[lid] = md * sgn_i[j];
    \\        fwht128_tg(sh, lid);
    \\        float rot_v = sh[lid] * QAD_INV_SQRT128;
    \\        if (use_regs) reg_rot[b] = rot_v;
    \\        else mq_row[j] = rot_v;
    \\        local_amax = fmax(local_amax, fabs(rot_v));
    \\    }
    \\
    \\    red_hi[lid] = local_amax;
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    for (uint s = 64u; s > 0u; s >>= 1u) {
    \\        if (lid < s) red_hi[lid] = fmax(red_hi[lid], red_hi[lid + s]);
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    }
    \\    float amax = red_hi[0];
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    if (!isfinite(amax)) {
    \\        for (uint b = 0u; b < n_blk; b++) {
    \\            uint j = b * 128u + lid;
    \\            mq_row[j] = NAN;
    \\            if (args.compute_grad != 0u) mg_row[j] = NAN;
    \\        }
    \\        return;
    \\    }
    \\    amax = fmax(amax, QAD_ACT_AMAX_MIN);
    \\    float dx = amax / 127.0f;
    \\
    \\    if (args.compute_grad == 0u) {
    \\        for (uint b = 0u; b < n_blk; b++) {
    \\            uint j = b * 128u + lid;
    \\            float v = use_regs ? reg_rot[b] : mq_row[j];
    \\            float z = v / dx;
    \\            float zc = clamp(z, -127.0f, 127.0f);
    \\            mq_row[j] = rint(zc) * dx;
    \\        }
    \\        return;
    \\    }
    \\
    \\    if (args.rfs_a <= 0.0f) {
    \\        for (uint b = 0u; b < n_blk; b++) {
    \\            uint j = b * 128u + lid;
    \\            float v = use_regs ? reg_rot[b] : mq_row[j];
    \\            float z = v / dx;
    \\            float zc = clamp(z, -127.0f, 127.0f);
    \\            mq_row[j] = rint(zc) * dx;
    \\            mg_row[j] = (fabs(z) <= 127.5f) ? 1.0f : 0.0f;
    \\        }
    \\        return;
    \\    }
    \\
    \\    Dd sum_g = {0.0f, 0.0f};
    \\    for (uint b = 0u; b < n_blk; b++) {
    \\        uint j = b * 128u + lid;
    \\        float v = use_regs ? reg_rot[b] : mq_row[j];
    \\        float z = v / dx;
    \\        float zc = clamp(z, -127.0f, 127.0f);
    \\        float q = rint(zc);
    \\        mq_row[j] = q * dx;
    \\        float x_norm = z - floor(z);
    \\        float cs = qad_cos_pi_norm_plus_int(x_norm, q);
    \\        float g = (1.0f - args.rfs_c * cs) / (1.0f + args.rfs_c * cs);
    \\        mg_row[j] = g;
    \\        sum_g = dd_add_f32(sum_g, g);
    \\    }
    \\    red_hi[lid] = sum_g.hi;
    \\    red_lo[lid] = sum_g.lo;
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    for (uint s = 64u; s > 0u; s >>= 1u) {
    \\        if (lid < s) {
    \\            Dd a = {red_hi[lid], red_lo[lid]};
    \\            Dd b2 = {red_hi[lid + s], red_lo[lid + s]};
    \\            Dd c = dd_add(a, b2);
    \\            red_hi[lid] = c.hi;
    \\            red_lo[lid] = c.lo;
    \\        }
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    }
    \\    float mean = (red_hi[0] + red_lo[0]) / (float)inter;
    \\    float denom = fmax(mean, QAD_RFS_MEAN_MIN);
    \\    for (uint b = 0u; b < n_blk; b++) {
    \\        uint j = b * 128u + lid;
    \\        float v = use_regs ? reg_rot[b] : mq_row[j];
    \\        float z = v / dx;
    \\        float in_r = (fabs(z) <= 127.5f) ? 1.0f : 0.0f;
    \\        mg_row[j] = (mg_row[j] / denom) * in_r;
    \\    }
    \\}
    \\
    \\// 2a. Forward w2 GEMM: y_raw[p_start + r, n] = mid_q[p_start + r, :] @ w2[e, n, :]^T
    \\// Tile: BM=32, BN=64, BK=32, 4 simdgroups (128 threads), each computes 16x32 (2x4 8x8 tiles).
    \\// Uses vectorized float4/char4 loads, 32-bit offsets, direct device simdgroup_store on full
    \\// tiles, and reuses Bs as scratch on tail tiles (12 KiB total threadgroup memory).
    \\inline void load_b_fwd_4(threadgroup float* dst, device const char* src) {
    \\    char4 v = *((device const char4*)src);
    \\    dst[0] = (float)v.x; dst[1] = (float)v.y; dst[2] = (float)v.z; dst[3] = (float)v.w;
    \\}
    \\inline void load_b_fwd_4(threadgroup float* dst, device const float* src) {
    \\    *((threadgroup float4*)dst) = *((device const float4*)src);
    \\}
    \\
    \\template <typename WT>
    \\inline void qad_w2_fwd_gemm_impl(
    \\    device const float* mid_q,
    \\    device const WT* w2_q,
    \\    device float* y_raw,
    \\    device const TileDesc* tiles,
    \\    constant StepArgs& args,
    \\    threadgroup float As[32][32],
    \\    threadgroup float Bs[64][32],
    \\    uint2 tgid,
    \\    uint tid,
    \\    uint sg_id)
    \\{
    \\    uint n_blk_idx = tgid.x;
    \\    uint m_tile_idx = tgid.y;
    \\    if (n_blk_idx >= args.n_tiles_n_fwd || m_tile_idx >= args.n_tiles_m) return;
    \\    TileDesc td = tiles[m_tile_idx];
    \\    const uint H = args.h;
    \\    const uint I = args.inter;
    \\    const uint n0 = n_blk_idx * 64u;
    \\    const uint p0 = td.p_start;
    \\    const uint m_len = td.m_len;
    \\    device const WT* W = w2_q + (ulong)td.exp_id * (H * I) + n0 * I;
    \\    device const float* A = mid_q + (ulong)p0 * I;
    \\
    \\    uint sg_m = (sg_id >> 1u) * 16u;
    \\    uint sg_n = (sg_id & 1u) * 32u;
    \\    simdgroup_float8x8 acc[2][4];
    \\    for (uint mi = 0u; mi < 2u; mi++)
    \\        for (uint ni = 0u; ni < 4u; ni++)
    \\            acc[mi][ni] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    \\
    \\    // 128 threads: A is 32x32 (2 float4/thr), B is 64x32 (4 vec4/thr).
    \\    uint ar0 = (tid >> 3u);
    \\    uint ac = (tid & 7u) * 4u;
    \\    for (uint k0 = 0u; k0 < I; k0 += 32u) {
    \\        float4 a0 = (ar0 < m_len) ? *((device const float4*)(A + ar0 * I + k0 + ac)) : float4(0.0f);
    \\        float4 a1 = (ar0 + 16u < m_len) ? *((device const float4*)(A + (ar0 + 16u) * I + k0 + ac)) : float4(0.0f);
    \\        *((threadgroup float4*)&As[ar0][ac]) = a0;
    \\        *((threadgroup float4*)&As[ar0 + 16u][ac]) = a1;
    \\        load_b_fwd_4(&Bs[ar0][ac], W + ar0 * I + k0 + ac);
    \\        load_b_fwd_4(&Bs[ar0 + 16u][ac], W + (ar0 + 16u) * I + k0 + ac);
    \\        load_b_fwd_4(&Bs[ar0 + 32u][ac], W + (ar0 + 32u) * I + k0 + ac);
    \\        load_b_fwd_4(&Bs[ar0 + 48u][ac], W + (ar0 + 48u) * I + k0 + ac);
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\        #pragma unroll
    \\        for (uint ks = 0u; ks < 32u; ks += 8u) {
    \\            simdgroup_float8x8 a_frag[2];
    \\            simdgroup_float8x8 b_frag[4];
    \\            #pragma unroll
    \\            for (uint mi = 0u; mi < 2u; mi++)
    \\                simdgroup_load(a_frag[mi], &As[sg_m + mi * 8u][ks], 32u);
    \\            #pragma unroll
    \\            for (uint ni = 0u; ni < 4u; ni++)
    \\                simdgroup_load(b_frag[ni], &Bs[sg_n + ni * 8u][ks], 32u, ulong2(0, 0), true);
    \\            #pragma unroll
    \\            for (uint mi = 0u; mi < 2u; mi++)
    \\                #pragma unroll
    \\                for (uint ni = 0u; ni < 4u; ni++)
    \\                    simdgroup_multiply_accumulate(acc[mi][ni], a_frag[mi], b_frag[ni], acc[mi][ni]);
    \\        }
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    }
    \\
    \\    device float* Y = y_raw + (ulong)p0 * H + n0;
    \\    if (m_len == 32u) {
    \\        #pragma unroll
    \\        for (uint mi = 0u; mi < 2u; mi++)
    \\            #pragma unroll
    \\            for (uint ni = 0u; ni < 4u; ni++)
    \\                simdgroup_store(acc[mi][ni], Y + (sg_m + mi * 8u) * H + (sg_n + ni * 8u), H);
    \\    } else {
    \\        threadgroup float* Cs = &Bs[0][0]; // 2048 floats = 32x64
    \\        for (uint mi = 0u; mi < 2u; mi++)
    \\            for (uint ni = 0u; ni < 4u; ni++)
    \\                simdgroup_store(acc[mi][ni], Cs + (sg_m + mi * 8u) * 64u + (sg_n + ni * 8u), 64u);
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\        uint r0 = (tid >> 4u);
    \\        uint c = (tid & 15u) * 4u;
    \\        for (uint rr = r0; rr < 32u; rr += 8u) {
    \\            if (rr < m_len) *((device float4*)(Y + rr * H + c)) = *((threadgroup float4*)(Cs + rr * 64u + c));
    \\        }
    \\    }
    \\}
    \\
    \\kernel void qad_w2_fwd_gemm_i8(
    \\    device const float* mid_q [[buffer(0)]],
    \\    device const char* w2_q [[buffer(1)]],
    \\    device float* y_raw [[buffer(2)]],
    \\    device const TileDesc* tiles [[buffer(3)]],
    \\    constant StepArgs& args [[buffer(4)]],
    \\    uint2 tgid [[threadgroup_position_in_grid]],
    \\    uint tid [[thread_index_in_threadgroup]],
    \\    uint sg_id [[simdgroup_index_in_threadgroup]])
    \\{
    \\    threadgroup float As[32][32];
    \\    threadgroup float Bs[64][32];
    \\    qad_w2_fwd_gemm_impl<char>(mid_q, w2_q, y_raw, tiles, args, As, Bs, tgid, tid, sg_id);
    \\}
    \\
    \\kernel void qad_w2_fwd_gemm_f32(
    \\    device const float* mid_q [[buffer(0)]],
    \\    device const float* w2_q [[buffer(1)]],
    \\    device float* y_raw [[buffer(2)]],
    \\    device const TileDesc* tiles [[buffer(3)]],
    \\    constant StepArgs& args [[buffer(4)]],
    \\    uint2 tgid [[threadgroup_position_in_grid]],
    \\    uint tid [[thread_index_in_threadgroup]],
    \\    uint sg_id [[simdgroup_index_in_threadgroup]])
    \\{
    \\    threadgroup float As[32][32];
    \\    threadgroup float Bs[64][32];
    \\    qad_w2_fwd_gemm_impl<float>(mid_q, w2_q, y_raw, tiles, args, As, Bs, tgid, tid, sg_id);
    \\}
    \\
    \\// 3. Deterministic top_k gather + weighted MSE + g_rs.
    \\// One threadgroup (256 threads) per token flat_t in [0, total_tok).
    \\kernel void qad_reduce_mse_grad(
    \\    device const float* y_raw [[buffer(0)]],
    \\    device const float* w2_rs [[buffer(1)]],
    \\    device const uint* tok_dst_p [[buffer(2)]],
    \\    device const uint* tok_exp [[buffer(3)]],
    \\    device const float* tok_rw [[buffer(4)]],
    \\    device const float* y_star [[buffer(5)]],
    \\    device const float* alpha_sum [[buffer(6)]],
    \\    device float* g_rs [[buffer(7)]],
    \\    device float* loss_hi [[buffer(8)]],
    \\    device float* loss_lo [[buffer(9)]],
    \\    constant StepArgs& args [[buffer(10)]],
    \\    uint flat_t [[threadgroup_position_in_grid]],
    \\    uint lid [[thread_position_in_threadgroup]])
    \\{
    \\    if (flat_t >= args.total_tok) return;
    \\    const uint H = args.h;
    \\    const uint K = args.top_k;
    \\    const float asum = alpha_sum[flat_t];
    \\    const float w_loss = asum * args.inv_tok;
    \\    const float w_grad = asum * args.two_inv_loss_scale;
    \\    device const float* ys = y_star + (ulong)flat_t * H;
    \\    device float* gr = g_rs + (ulong)flat_t * H;
    \\    uint t_base = flat_t * K;
    \\
    \\    Dd acc_l = {0.0f, 0.0f};
    \\    for (uint d = lid; d < H; d += 256u) {
    \\        Dd rsum = {0.0f, 0.0f};
    \\        for (uint k = 0u; k < K; k++) {
    \\            uint p = tok_dst_p[t_base + k];
    \\            uint eid = tok_exp[t_base + k];
    \\            float rw = tok_rw[t_base + k];
    \\            float yr = y_raw[(ulong)p * H + d];
    \\            float rs = w2_rs[(ulong)eid * H + d];
    \\            float term = rw * (yr * rs);
    \\            rsum = dd_add_f32(rsum, term);
    \\        }
    \\        float diff = (rsum.hi + rsum.lo) - ys[d];
    \\        acc_l = dd_add_f32(acc_l, w_loss * diff * diff);
    \\        if (args.compute_grad != 0u) gr[d] = w_grad * diff;
    \\    }
    \\
    \\    threadgroup float red_hi[256];
    \\    threadgroup float red_lo[256];
    \\    red_hi[lid] = acc_l.hi;
    \\    red_lo[lid] = acc_l.lo;
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    for (uint s = 128u; s > 0u; s >>= 1u) {
    \\        if (lid < s) {
    \\            Dd c = dd_add({red_hi[lid], red_lo[lid]}, {red_hi[lid + s], red_lo[lid + s]});
    \\            red_hi[lid] = c.hi;
    \\            red_lo[lid] = c.lo;
    \\        }
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    }
    \\    if (lid == 0u) {
    \\        loss_hi[flat_t] = red_hi[0];
    \\        loss_lo[flat_t] = red_lo[0];
    \\    }
    \\}
    \\
    \\// 4a. Double-float w2.grad_row_scale + gy_sc[p, d] = rw * g_rs[flat_t, d] * w2_rs[e, d].
    \\// Grid: (ceil(H/256), n_exp), threadgroup = 256.
    \\kernel void qad_w2_bwd_grad_rs(
    \\    device const float* y_raw [[buffer(0)]],
    \\    device const float* w2_rs [[buffer(1)]],
    \\    device const float* g_rs [[buffer(2)]],
    \\    device const uint* offsets [[buffer(3)]],
    \\    device const uint* counts [[buffer(4)]],
    \\    device const uint* tok_idx [[buffer(5)]],
    \\    device const float* pair_rw [[buffer(6)]],
    \\    device const uchar* w2_train [[buffer(7)]],
    \\    device const uchar* w13_train [[buffer(8)]],
    \\    device float* w2_grad_rs [[buffer(9)]],
    \\    device float* gy_sc [[buffer(10)]],
    \\    constant StepArgs& args [[buffer(11)]],
    \\    uint2 gid [[thread_position_in_grid]])
    \\{
    \\    uint d = gid.x;
    \\    uint eid = gid.y;
    \\    const uint H = args.h;
    \\    if (d >= H || eid >= args.n_exp) return;
    \\    uint cnt = counts[eid];
    \\    if (cnt == 0u) return;
    \\    bool tr_w2 = (w2_train[eid] != 0u);
    \\    bool tr_w13 = (w13_train[eid] != 0u);
    \\    if (!tr_w2 && !tr_w13) return;
    \\    uint p0 = offsets[eid];
    \\    float rs = w2_rs[(ulong)eid * H + d];
    \\    Dd acc = {0.0f, 0.0f};
    \\    for (uint i = 0u; i < cnt; i++) {
    \\        uint p = p0 + i;
    \\        uint flat_t = tok_idx[p];
    \\        float rw = pair_rw[p];
    \\        float gy = rw * g_rs[(ulong)flat_t * H + d];
    \\        if (tr_w2) {
    \\            float yr = y_raw[(ulong)p * H + d];
    \\            acc = dd_add(acc, dd_mul_f32(gy, yr));
    \\        }
    \\        if (tr_w13) {
    \\            gy_sc[(ulong)p * H + d] = gy * rs;
    \\        }
    \\    }
    \\    if (tr_w2) {
    \\        float prev = w2_grad_rs[(ulong)eid * H + d];
    \\        Dd tot = dd_add_f32(acc, prev);
    \\        w2_grad_rs[(ulong)eid * H + d] = tot.hi + tot.lo;
    \\    }
    \\}
    \\
    \\// 5. Backward w2 GEMM: g_mid[p_start + r, n] = gy_sc[p_start + r, :] @ w2[e, :, n]
    \\// Tile: BM=32, BN=64, BK=32, 4 simdgroups (128 threads), vectorized float4/char4 loads.
    \\template <typename WT>
    \\inline void qad_w2_bwd_gemm_impl(
    \\    device const float* gy_sc,
    \\    device const WT* w2_q,
    \\    device const uchar* w13_train,
    \\    device float* g_mid,
    \\    device const TileDesc* tiles,
    \\    constant StepArgs& args,
    \\    threadgroup float As[32][32],
    \\    threadgroup float Bs[32][64],
    \\    uint2 tgid,
    \\    uint tid,
    \\    uint sg_id)
    \\{
    \\    uint n_blk_idx = tgid.x;
    \\    uint m_tile_idx = tgid.y;
    \\    if (n_blk_idx >= args.n_tiles_n_bwd || m_tile_idx >= args.n_tiles_m) return;
    \\    TileDesc td = tiles[m_tile_idx];
    \\    if (w13_train[td.exp_id] == 0u) return;
    \\    const uint H = args.h;
    \\    const uint I = args.inter;
    \\    const uint n0 = n_blk_idx * 64u;
    \\    const uint p0 = td.p_start;
    \\    const uint m_len = td.m_len;
    \\    device const WT* W = w2_q + (ulong)td.exp_id * (H * I) + n0;
    \\    device const float* A = gy_sc + (ulong)p0 * H;
    \\
    \\    uint sg_m = (sg_id >> 1u) * 16u;
    \\    uint sg_n = (sg_id & 1u) * 32u;
    \\    simdgroup_float8x8 acc[2][4];
    \\    for (uint mi = 0u; mi < 2u; mi++)
    \\        for (uint ni = 0u; ni < 4u; ni++)
    \\            acc[mi][ni] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    \\
    \\    uint ar0 = (tid >> 3u);
    \\    uint ac = (tid & 7u) * 4u;
    \\    uint bk0 = (tid >> 4u);
    \\    uint bn = (tid & 15u) * 4u;
    \\    for (uint k0 = 0u; k0 < H; k0 += 32u) {
    \\        float4 a0 = (ar0 < m_len) ? *((device const float4*)(A + ar0 * H + k0 + ac)) : float4(0.0f);
    \\        float4 a1 = (ar0 + 16u < m_len) ? *((device const float4*)(A + (ar0 + 16u) * H + k0 + ac)) : float4(0.0f);
    \\        *((threadgroup float4*)&As[ar0][ac]) = a0;
    \\        *((threadgroup float4*)&As[ar0 + 16u][ac]) = a1;
    \\        load_b_fwd_4(&Bs[bk0][bn], W + (k0 + bk0) * I + bn);
    \\        load_b_fwd_4(&Bs[bk0 + 8u][bn], W + (k0 + bk0 + 8u) * I + bn);
    \\        load_b_fwd_4(&Bs[bk0 + 16u][bn], W + (k0 + bk0 + 16u) * I + bn);
    \\        load_b_fwd_4(&Bs[bk0 + 24u][bn], W + (k0 + bk0 + 24u) * I + bn);
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\        #pragma unroll
    \\        for (uint ks = 0u; ks < 32u; ks += 8u) {
    \\            simdgroup_float8x8 a_frag[2];
    \\            simdgroup_float8x8 b_frag[4];
    \\            #pragma unroll
    \\            for (uint mi = 0u; mi < 2u; mi++)
    \\                simdgroup_load(a_frag[mi], &As[sg_m + mi * 8u][ks], 32u);
    \\            #pragma unroll
    \\            for (uint ni = 0u; ni < 4u; ni++)
    \\                simdgroup_load(b_frag[ni], &Bs[ks][sg_n + ni * 8u], 64u, ulong2(0, 0), false);
    \\            #pragma unroll
    \\            for (uint mi = 0u; mi < 2u; mi++)
    \\                #pragma unroll
    \\                for (uint ni = 0u; ni < 4u; ni++)
    \\                    simdgroup_multiply_accumulate(acc[mi][ni], a_frag[mi], b_frag[ni], acc[mi][ni]);
    \\        }
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    }
    \\
    \\    device float* G = g_mid + (ulong)p0 * I + n0;
    \\    if (m_len == 32u) {
    \\        #pragma unroll
    \\        for (uint mi = 0u; mi < 2u; mi++)
    \\            #pragma unroll
    \\            for (uint ni = 0u; ni < 4u; ni++)
    \\                simdgroup_store(acc[mi][ni], G + (sg_m + mi * 8u) * I + (sg_n + ni * 8u), I);
    \\    } else {
    \\        threadgroup float* Cs = &Bs[0][0]; // 2048 floats = 32x64
    \\        for (uint mi = 0u; mi < 2u; mi++)
    \\            for (uint ni = 0u; ni < 4u; ni++)
    \\                simdgroup_store(acc[mi][ni], Cs + (sg_m + mi * 8u) * 64u + (sg_n + ni * 8u), 64u);
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\        uint r0 = (tid >> 4u);
    \\        uint c = (tid & 15u) * 4u;
    \\        for (uint rr = r0; rr < 32u; rr += 8u) {
    \\            if (rr < m_len) *((device float4*)(G + rr * I + c)) = *((threadgroup float4*)(Cs + rr * 64u + c));
    \\        }
    \\    }
    \\}
    \\
    \\kernel void qad_w2_bwd_gemm_i8(
    \\    device const float* gy_sc [[buffer(0)]],
    \\    device const char* w2_q [[buffer(1)]],
    \\    device const uchar* w13_train [[buffer(2)]],
    \\    device float* g_mid [[buffer(3)]],
    \\    device const TileDesc* tiles [[buffer(4)]],
    \\    constant StepArgs& args [[buffer(5)]],
    \\    uint2 tgid [[threadgroup_position_in_grid]],
    \\    uint tid [[thread_index_in_threadgroup]],
    \\    uint sg_id [[simdgroup_index_in_threadgroup]])
    \\{
    \\    threadgroup float As[32][32];
    \\    threadgroup float Bs[32][64];
    \\    qad_w2_bwd_gemm_impl<char>(gy_sc, w2_q, w13_train, g_mid, tiles, args, As, Bs, tgid, tid, sg_id);
    \\}
    \\
    \\kernel void qad_w2_bwd_gemm_f32(
    \\    device const float* gy_sc [[buffer(0)]],
    \\    device const float* w2_q [[buffer(1)]],
    \\    device const uchar* w13_train [[buffer(2)]],
    \\    device float* g_mid [[buffer(3)]],
    \\    device const TileDesc* tiles [[buffer(4)]],
    \\    constant StepArgs& args [[buffer(5)]],
    \\    uint2 tgid [[threadgroup_position_in_grid]],
    \\    uint tid [[thread_index_in_threadgroup]],
    \\    uint sg_id [[simdgroup_index_in_threadgroup]])
    \\{
    \\    threadgroup float As[32][32];
    \\    threadgroup float Bs[32][64];
    \\    qad_w2_bwd_gemm_impl<float>(gy_sc, w2_q, w13_train, g_mid, tiles, args, As, Bs, tgid, tid, sg_id);
    \\}
    \\
    \\// 6. Multiply by mid_g and apply inverse FWHT-128 in place on g_mid.
    \\kernel void qad_w2_invfwht_bwd(
    \\    device float* g_mid [[buffer(0)]],
    \\    device const float* mid_g [[buffer(1)]],
    \\    device const uint* pair_exp [[buffer(2)]],
    \\    device const uchar* w13_train [[buffer(3)]],
    \\    device const float* sgn_i [[buffer(4)]],
    \\    constant StepArgs& args [[buffer(5)]],
    \\    uint p [[threadgroup_position_in_grid]],
    \\    uint lid [[thread_position_in_threadgroup]])
    \\{
    \\    if (p >= args.total_pairs) return;
    \\    if (w13_train[pair_exp[p]] == 0u) return;
    \\    const uint I = args.inter;
    \\    const uint n_blk = I / 128u;
    \\    device float* gm = g_mid + (ulong)p * I;
    \\    device const float* mg = mid_g + (ulong)p * I;
    \\    threadgroup float sh[128];
    \\    for (uint b = 0u; b < n_blk; b++) {
    \\        uint j = b * 128u + lid;
    \\        sh[lid] = gm[j] * mg[j];
    \\        fwht128_tg(sh, lid);
    \\        gm[j] = sh[lid] * QAD_INV_SQRT128 * sgn_i[j];
    \\    }
    \\}
    \\
    \\// 7. Fused SwiGLU backward + double-float w13.grad_row_scale reduction.
    \\kernel void qad_swiglu_bwd_w13_grs(
    \\    device const float* gu_raw [[buffer(0)]],
    \\    device const float* w13_rs [[buffer(1)]],
    \\    device const float* g_mid [[buffer(2)]],
    \\    device const uint* offsets [[buffer(3)]],
    \\    device const uint* counts [[buffer(4)]],
    \\    device const uint* pair_src [[buffer(5)]],
    \\    device const uchar* w13_train [[buffer(6)]],
    \\    device float* w13_grad_rs [[buffer(7)]],
    \\    constant StepArgs& args [[buffer(8)]],
    \\    device const float* out_term [[buffer(9)]],
    \\    uint2 gid [[thread_position_in_grid]])
    \\{
    \\    uint j = gid.x;
    \\    uint eid = gid.y;
    \\    const uint I = args.inter;
    \\    if (j >= I || eid >= args.n_exp) return;
    \\    if (w13_train[eid] == 0u) return;
    \\    uint cnt = counts[eid];
    \\    if (cnt == 0u) return;
    \\    const uint i2 = I * 2u;
    \\    uint p0 = offsets[eid];
    \\    float rs_g = w13_rs[(ulong)eid * i2 + j];
    \\    float rs_u = w13_rs[(ulong)eid * i2 + I + j];
    \\    Dd acc_g = {0.0f, 0.0f};
    \\    Dd acc_u = {0.0f, 0.0f};
    \\    for (uint i = 0u; i < cnt; i++) {
    \\        uint p = p0 + i;
    \\        uint sp = pair_src[p];
    \\        float gr = gu_raw[(ulong)sp * i2 + j];
    \\        float ur = gu_raw[(ulong)sp * i2 + I + j];
    \\        float gm = g_mid[(ulong)p * I + j];
    \\        float gv = gr * rs_g;
    \\        float uv = ur * rs_u;
    \\        if (args.has_w13_out != 0u) {
    \\            gv += out_term[(ulong)sp * i2 + j];
    \\            uv += out_term[(ulong)sp * i2 + I + j];
    \\        }
    \\        float dg;
    \\        float du;
    \\        if (args.gate_cap > 0.0f) {
    \\            float tg = tanh(gv / args.gate_cap);
    \\            float tu = tanh(uv / args.up_cap);
    \\            float sig = qad_sigmoid_stable(gv);
    \\            float cg = args.gate_cap * tg;
    \\            float cu = args.up_cap * tu;
    \\            float dg_act = (1.0f - tg * tg) * sig + cg * sig * (1.0f - sig);
    \\            float du_act = 1.0f - tu * tu;
    \\            dg = gm * dg_act * cu;
    \\            du = gm * cg * sig * du_act;
    \\        } else {
    \\            float sig = qad_sigmoid_stable(gv);
    \\            float sgrad = sig * (1.0f + gv * (1.0f - sig));
    \\            dg = gm * uv * sgrad;
    \\            du = gm * (gv * sig);
    \\        }
    \\        acc_g = dd_add(acc_g, dd_mul_f32(dg, gr));
    \\        acc_u = dd_add(acc_u, dd_mul_f32(du, ur));
    \\    }
    \\    float pg = w13_grad_rs[(ulong)eid * i2 + j];
    \\    float pu = w13_grad_rs[(ulong)eid * i2 + I + j];
    \\    Dd tg = dd_add_f32(acc_g, pg);
    \\    Dd tu = dd_add_f32(acc_u, pu);
    \\    w13_grad_rs[(ulong)eid * i2 + j] = tg.hi + tg.lo;
    \\    w13_grad_rs[(ulong)eid * i2 + I + j] = tu.hi + tu.lo;
    \\}
;

const MetalDl = if (builtin.os.tag == .macos) struct {
    extern fn dlopen(path: ?[*:0]const u8, mode: c_int) ?*anyopaque;
    extern fn dlsym(handle: ?*anyopaque, symbol: [*:0]const u8) ?*anyopaque;
} else struct {
    pub fn dlopen(_: ?[*:0]const u8, _: c_int) ?*anyopaque {
        return null;
    }
    pub fn dlsym(_: ?*anyopaque, _: [*:0]const u8) ?*anyopaque {
        return null;
    }
};

const MtlSize = extern struct {
    width: usize,
    height: usize,
    depth: usize,
};

pub const StepArgs = extern struct {
    n_exp: u32,
    total_tok: u32,
    total_pairs: u32,
    t_len: u32,
    h: u32,
    inter: u32,
    top_k: u32,
    compute_grad: u32,
    rfs_a: f32,
    rfs_c: f32,
    inv_tok: f32,
    two_inv_loss_scale: f32,
    n_tiles_m: u32,
    n_tiles_n_fwd: u32,
    n_tiles_n_bwd: u32,
    has_w13_out: u32 = 0,
    gate_cap: f32 = 0.0,
    up_cap: f32 = 0.0,
    pad0: u32 = 0,
    pad1: u32 = 0,
};

pub const TileDesc = extern struct {
    exp_id: u32,
    p_start: u32,
    m_len: u32,
    reserved: u32 = 0,
};

const Selectors = struct {
    alloc: *anyopaque,
    init: *anyopaque,
    initWith_utf8: *anyopaque,
    release: *anyopaque,
    new_command_queue: *anyopaque,
    command_buffer: *anyopaque,
    compute_encoder: *anyopaque,
    set_pipeline: *anyopaque,
    set_buffer: *anyopaque,
    set_bytes: *anyopaque,
    dispatch: *anyopaque,
    end_encoding: *anyopaque,
    commit: *anyopaque,
    wait_completed: *anyopaque,
    status: *anyopaque,
    contents: *anyopaque,
    new_library: *anyopaque,
    new_function: *anyopaque,
    new_pipeline: *anyopaque,
    new_buffer_bytes: *anyopaque,
    new_buffer_len: *anyopaque,
    set_math_mode: *anyopaque,
    set_math_fp: *anyopaque,
    set_fast_math: *anyopaque,
    responds: *anyopaque,
};

const Bridge = struct {
    device: *anyopaque,
    queue: *anyopaque,
    p_w13: *anyopaque,
    p_w2_fwd_i8: *anyopaque,
    p_w2_fwd_f32: *anyopaque,
    p_mse: *anyopaque,
    p_w2_bwd_rs: *anyopaque,
    p_w2_bwd_i8: *anyopaque,
    p_w2_bwd_f32: *anyopaque,
    p_inv_fwht: *anyopaque,
    p_swiglu_bwd: *anyopaque,
    msg_send: *anyopaque,
    sels: Selectors,
    class_ns_string: *anyopaque,
    class_compile_options: *anyopaque,
    pool_push: *const fn () callconv(.c) ?*anyopaque,
    pool_pop: *const fn (?*anyopaque) callconv(.c) void,
};

var g_attempted: bool = false;
var g_bridge: ?Bridge = null;
var g_calls: usize = 0;

fn castSym(comptime T: type, raw: *anyopaque) T {
    return @ptrCast(@alignCast(raw));
}

fn findSymbol(name: [*:0]const u8, handles: []const ?*anyopaque) ?*anyopaque {
    for (handles) |mh| {
        const h = mh orelse continue;
        if (MetalDl.dlsym(h, name)) |sym| return sym;
    }
    return null;
}

fn sendId0(b: *const Bridge, obj: ?*anyopaque, sel: *anyopaque) ?*anyopaque {
    const Fn = *const fn (?*anyopaque, ?*anyopaque) callconv(.c) ?*anyopaque;
    return castSym(Fn, b.msg_send)(obj, sel);
}

fn sendVoid0(b: *const Bridge, obj: ?*anyopaque, sel: *anyopaque) void {
    const Fn = *const fn (?*anyopaque, ?*anyopaque) callconv(.c) void;
    castSym(Fn, b.msg_send)(obj, sel);
}

fn sendIdObj(b: *const Bridge, obj: ?*anyopaque, sel: *anyopaque, arg: ?*anyopaque) ?*anyopaque {
    const Fn = *const fn (?*anyopaque, ?*anyopaque, ?*anyopaque) callconv(.c) ?*anyopaque;
    return castSym(Fn, b.msg_send)(obj, sel, arg);
}

fn sendVoidObj(b: *const Bridge, obj: ?*anyopaque, sel: *anyopaque, arg: ?*anyopaque) void {
    const Fn = *const fn (?*anyopaque, ?*anyopaque, ?*anyopaque) callconv(.c) void;
    castSym(Fn, b.msg_send)(obj, sel, arg);
}

fn sendStr(b: *const Bridge, obj: ?*anyopaque, sel: *anyopaque, text: [*:0]const u8) ?*anyopaque {
    const Fn = *const fn (?*anyopaque, ?*anyopaque, [*:0]const u8) callconv(.c) ?*anyopaque;
    return castSym(Fn, b.msg_send)(obj, sel, text);
}

fn sendSetBuffer(b: *const Bridge, enc: ?*anyopaque, buffer: ?*anyopaque, offset: usize, index: usize) void {
    const Fn = *const fn (?*anyopaque, ?*anyopaque, ?*anyopaque, usize, usize) callconv(.c) void;
    castSym(Fn, b.msg_send)(enc, b.sels.set_buffer, buffer, offset, index);
}

fn sendSetBytes(b: *const Bridge, enc: ?*anyopaque, bytes: *const anyopaque, len: usize, index: usize) void {
    const Fn = *const fn (?*anyopaque, ?*anyopaque, *const anyopaque, usize, usize) callconv(.c) void;
    castSym(Fn, b.msg_send)(enc, b.sels.set_bytes, bytes, len, index);
}

fn sendDispatch(b: *const Bridge, enc: ?*anyopaque, grid: MtlSize, threads: MtlSize) void {
    const Fn = *const fn (?*anyopaque, ?*anyopaque, MtlSize, MtlSize) callconv(.c) void;
    castSym(Fn, b.msg_send)(enc, b.sels.dispatch, grid, threads);
}

fn sendSetInt(b: *const Bridge, obj: ?*anyopaque, sel: *anyopaque, value: isize) void {
    const Fn = *const fn (?*anyopaque, ?*anyopaque, isize) callconv(.c) void;
    castSym(Fn, b.msg_send)(obj, sel, value);
}

fn sendSetBool(b: *const Bridge, obj: ?*anyopaque, sel: *anyopaque, value: u8) void {
    const Fn = *const fn (?*anyopaque, ?*anyopaque, u8) callconv(.c) void;
    castSym(Fn, b.msg_send)(obj, sel, value);
}

fn sendStatus(b: *const Bridge, obj: ?*anyopaque) isize {
    const Fn = *const fn (?*anyopaque, ?*anyopaque) callconv(.c) isize;
    return castSym(Fn, b.msg_send)(obj, b.sels.status);
}

fn sendResponds(b: *const Bridge, obj: ?*anyopaque, target: *anyopaque) bool {
    const Fn = *const fn (?*anyopaque, ?*anyopaque, ?*anyopaque) callconv(.c) u8;
    return castSym(Fn, b.msg_send)(obj, b.sels.responds, target) != 0;
}

fn printNsErr(b: *const Bridge, label: []const u8, err_obj: ?*anyopaque) void {
    const eo = err_obj orelse return;
    const sel_desc = castSym(*const fn ([*:0]const u8) callconv(.c) ?*anyopaque, findSymbol("sel_registerName", &.{MetalDl.dlopen("/usr/lib/libobjc.A.dylib", 2)}).?)("localizedDescription") orelse return;
    const sel_utf8 = castSym(*const fn ([*:0]const u8) callconv(.c) ?*anyopaque, findSymbol("sel_registerName", &.{MetalDl.dlopen("/usr/lib/libobjc.A.dylib", 2)}).?)("UTF8String") orelse return;
    const ns_str = sendIdObj(b, eo, sel_desc, null) orelse return;
    const Fn = *const fn (?*anyopaque, ?*anyopaque) callconv(.c) ?[*:0]const u8;
    const cstr = castSym(Fn, b.msg_send)(ns_str, sel_utf8) orelse return;
    std.debug.print("[metal] {s}: {s}\n", .{ label, std.mem.span(cstr) });
}

fn sendNewLibrary(b: *const Bridge, device: ?*anyopaque, source: ?*anyopaque, options: ?*anyopaque) ?*anyopaque {
    const Fn = *const fn (?*anyopaque, ?*anyopaque, ?*anyopaque, ?*anyopaque, ?*?*anyopaque) callconv(.c) ?*anyopaque;
    var err_obj: ?*anyopaque = null;
    const res = castSym(Fn, b.msg_send)(device, b.sels.new_library, source, options, &err_obj);
    if (res == null) printNsErr(b, "newLibrary", err_obj);
    return res;
}

fn sendNewPipeline(b: *const Bridge, device: ?*anyopaque, function: ?*anyopaque) ?*anyopaque {
    const Fn = *const fn (?*anyopaque, ?*anyopaque, ?*anyopaque, ?*?*anyopaque) callconv(.c) ?*anyopaque;
    var err_obj: ?*anyopaque = null;
    const res = castSym(Fn, b.msg_send)(device, b.sels.new_pipeline, function, &err_obj);
    if (res == null) printNsErr(b, "newPipeline", err_obj);
    return res;
}

fn sendNewBufferBytes(b: *const Bridge, src: *const anyopaque, len: usize) ?*anyopaque {
    const Fn = *const fn (?*anyopaque, ?*anyopaque, *const anyopaque, usize, usize) callconv(.c) ?*anyopaque;
    return castSym(Fn, b.msg_send)(b.device, b.sels.new_buffer_bytes, src, len, 0);
}

fn sendNewBufferLen(b: *const Bridge, len: usize) ?*anyopaque {
    const Fn = *const fn (?*anyopaque, ?*anyopaque, usize, usize) callconv(.c) ?*anyopaque;
    return castSym(Fn, b.msg_send)(b.device, b.sels.new_buffer_len, @max(len, 16), 0);
}

fn nsString(b: *const Bridge, text: [*:0]const u8) ?*anyopaque {
    const alloced = sendId0(b, b.class_ns_string, b.sels.alloc) orelse return null;
    return sendStr(b, alloced, b.sels.initWith_utf8, text) orelse {
        sendVoid0(b, alloced, b.sels.release);
        return null;
    };
}

fn releaseObj(b: *const Bridge, obj: ?*anyopaque) void {
    if (obj) |v| sendVoid0(b, v, b.sels.release);
}

fn buildPipeline(b: *const Bridge, library: *anyopaque, name: [*:0]const u8) ?*anyopaque {
    const fn_name = nsString(b, name) orelse return null;
    defer releaseObj(b, fn_name);
    const func = sendIdObj(b, library, b.sels.new_function, fn_name) orelse return null;
    defer releaseObj(b, func);
    return sendNewPipeline(b, b.device, func);
}

fn initBridge() ?Bridge {
    if (comptime builtin.os.tag != .macos) return null;
    const metal_lib = MetalDl.dlopen("/System/Library/Frameworks/Metal.framework/Metal", 2) orelse return null;
    const foundation_lib = MetalDl.dlopen("/System/Library/Frameworks/Foundation.framework/Foundation", 2);
    const objc_lib = MetalDl.dlopen("/usr/lib/libobjc.A.dylib", 2);
    const main_lib = MetalDl.dlopen(null, 2);
    const handles = [_]?*anyopaque{ objc_lib, foundation_lib, metal_lib, main_lib };

    const create_sym = MetalDl.dlsym(metal_lib, "MTLCreateSystemDefaultDevice") orelse return null;
    const CreateDevice = *const fn () callconv(.c) ?*anyopaque;
    const device = castSym(CreateDevice, create_sym)() orelse return null;

    const msg_send = findSymbol("objc_msgSend", &handles) orelse return null;
    const get_class = castSym(*const fn ([*:0]const u8) callconv(.c) ?*anyopaque, findSymbol("objc_getClass", &handles) orelse return null);
    const sel_reg = castSym(*const fn ([*:0]const u8) callconv(.c) ?*anyopaque, findSymbol("sel_registerName", &handles) orelse return null);
    const pool_push = castSym(*const fn () callconv(.c) ?*anyopaque, findSymbol("objc_autoreleasePoolPush", &handles) orelse return null);
    const pool_pop = castSym(*const fn (?*anyopaque) callconv(.c) void, findSymbol("objc_autoreleasePoolPop", &handles) orelse return null);

    const sels = Selectors{
        .alloc = sel_reg("alloc") orelse return null,
        .init = sel_reg("init") orelse return null,
        .initWith_utf8 = sel_reg("initWithUTF8String:") orelse return null,
        .release = sel_reg("release") orelse return null,
        .new_command_queue = sel_reg("newCommandQueue") orelse return null,
        .command_buffer = sel_reg("commandBuffer") orelse return null,
        .compute_encoder = sel_reg("computeCommandEncoder") orelse return null,
        .set_pipeline = sel_reg("setComputePipelineState:") orelse return null,
        .set_buffer = sel_reg("setBuffer:offset:atIndex:") orelse return null,
        .set_bytes = sel_reg("setBytes:length:atIndex:") orelse return null,
        .dispatch = sel_reg("dispatchThreadgroups:threadsPerThreadgroup:") orelse return null,
        .end_encoding = sel_reg("endEncoding") orelse return null,
        .commit = sel_reg("commit") orelse return null,
        .wait_completed = sel_reg("waitUntilCompleted") orelse return null,
        .status = sel_reg("status") orelse return null,
        .contents = sel_reg("contents") orelse return null,
        .new_library = sel_reg("newLibraryWithSource:options:error:") orelse return null,
        .new_function = sel_reg("newFunctionWithName:") orelse return null,
        .new_pipeline = sel_reg("newComputePipelineStateWithFunction:error:") orelse return null,
        .new_buffer_bytes = sel_reg("newBufferWithBytes:length:options:") orelse return null,
        .new_buffer_len = sel_reg("newBufferWithLength:options:") orelse return null,
        .set_math_mode = sel_reg("setMathMode:") orelse return null,
        .set_math_fp = sel_reg("setMathFloatingPointFunctions:") orelse return null,
        .set_fast_math = sel_reg("setFastMathEnabled:") orelse return null,
        .responds = sel_reg("respondsToSelector:") orelse return null,
    };

    var b = Bridge{
        .device = device,
        .queue = device,
        .p_w13 = device,
        .p_w2_fwd_i8 = device,
        .p_w2_fwd_f32 = device,
        .p_mse = device,
        .p_w2_bwd_rs = device,
        .p_w2_bwd_i8 = device,
        .p_w2_bwd_f32 = device,
        .p_inv_fwht = device,
        .p_swiglu_bwd = device,
        .msg_send = msg_send,
        .sels = sels,
        .class_ns_string = get_class("NSString") orelse return null,
        .class_compile_options = get_class("MTLCompileOptions") orelse return null,
        .pool_push = pool_push,
        .pool_pop = pool_pop,
    };

    const pool = b.pool_push();
    defer b.pool_pop(pool);

    const opt_alloc = sendId0(&b, b.class_compile_options, sels.alloc) orelse return null;
    const opts = sendId0(&b, opt_alloc, sels.init) orelse {
        releaseObj(&b, opt_alloc);
        return null;
    };
    defer releaseObj(&b, opts);
    if (sendResponds(&b, opts, sels.set_math_mode)) {
        sendSetInt(&b, opts, sels.set_math_mode, 0);
        if (sendResponds(&b, opts, sels.set_math_fp)) {
            sendSetInt(&b, opts, sels.set_math_fp, 1);
        }
    } else if (sendResponds(&b, opts, sels.set_fast_math)) {
        sendSetBool(&b, opts, sels.set_fast_math, 0);
    }

    const src = nsString(&b, MSL_SOURCE) orelse return null;
    defer releaseObj(&b, src);
    const lib = sendNewLibrary(&b, device, src, opts) orelse return null;
    defer releaseObj(&b, lib);

    b.p_w13 = buildPipeline(&b, lib, "qad_w13_swiglu_fwht_a8") orelse return null;
    errdefer releaseObj(&b, b.p_w13);
    b.p_w2_fwd_i8 = buildPipeline(&b, lib, "qad_w2_fwd_gemm_i8") orelse return null;
    b.p_w2_fwd_f32 = buildPipeline(&b, lib, "qad_w2_fwd_gemm_f32") orelse return null;
    b.p_mse = buildPipeline(&b, lib, "qad_reduce_mse_grad") orelse return null;
    b.p_w2_bwd_rs = buildPipeline(&b, lib, "qad_w2_bwd_grad_rs") orelse return null;
    b.p_w2_bwd_i8 = buildPipeline(&b, lib, "qad_w2_bwd_gemm_i8") orelse return null;
    b.p_w2_bwd_f32 = buildPipeline(&b, lib, "qad_w2_bwd_gemm_f32") orelse return null;
    b.p_inv_fwht = buildPipeline(&b, lib, "qad_w2_invfwht_bwd") orelse return null;
    b.p_swiglu_bwd = buildPipeline(&b, lib, "qad_swiglu_bwd_w13_grs") orelse return null;
    b.queue = sendId0(&b, device, sels.new_command_queue) orelse return null;
    return b;
}

fn ensureBridge() ?*const Bridge {
    if (comptime builtin.os.tag != .macos) return null;
    if (!g_attempted) {
        g_attempted = true;
        g_bridge = initBridge();
        if (g_bridge == null) std.debug.print("[metal] initBridge returned null\n", .{});
    }
    if (g_bridge) |*b| return b;
    return null;
}

pub fn envMode() Mode {
    const raw = std.c.getenv("HI2_QAD_METAL") orelse return .auto;
    const s = std.mem.span(raw);
    if (s.len == 0) return .auto;
    if (std.mem.eql(u8, s, "0") or std.ascii.eqlIgnoreCase(s, "off") or std.ascii.eqlIgnoreCase(s, "false") or std.ascii.eqlIgnoreCase(s, "cpu")) return .off;
    if (std.mem.eql(u8, s, "1") or std.ascii.eqlIgnoreCase(s, "on") or std.ascii.eqlIgnoreCase(s, "true") or std.ascii.eqlIgnoreCase(s, "gpu")) return .on;
    return .auto;
}

pub fn metalCalls() usize {
    return g_calls;
}

pub fn resetMetalCalls() void {
    g_calls = 0;
}

pub fn metalAvailable() bool {
    if (comptime builtin.os.tag != .macos) return false;
    return ensureBridge() != null;
}

pub fn shouldTry(total_pairs: usize, h: usize, inter: usize) bool {
    if (comptime builtin.os.tag != .macos) return false;
    if (h == 0 or inter == 0 or inter > 2048 or (h % 64) != 0 or (inter % 64) != 0 or (inter % 128) != 0) return false;
    const mode = envMode();
    if (mode == .off) return false;
    if (mode == .auto and total_pairs < MIN_PAIRS_AUTO) return false;
    return ensureBridge() != null;
}

const Buf = struct {
    obj: ?*anyopaque = null,
    cap: usize = 0,

    fn deinit(self: *Buf, b: *const Bridge) void {
        if (self.obj) |o| releaseObj(b, o);
        self.obj = null;
        self.cap = 0;
    }

    fn ensure(self: *Buf, b: *const Bridge, need_bytes: usize) bool {
        if (self.obj != null and self.cap >= need_bytes) return true;
        self.deinit(b);
        const cap = @max(need_bytes, 64);
        self.obj = sendNewBufferLen(b, cap) orelse return false;
        self.cap = cap;
        return true;
    }

    fn ptr(self: *const Buf, b: *const Bridge, comptime T: type) [*]T {
        const raw = sendId0(b, self.obj, b.sels.contents).?;
        return @ptrCast(@alignCast(raw));
    }
};

/// Persistent `storageModeShared` buffer state scoped to one MoE layer.
pub const MetalQadState = struct {
    valid_static: bool = false,
    w2_is_i8: bool = false,
    n_exp: usize = 0,
    h: usize = 0,
    inter: usize = 0,
    w13_gu_raw_buf: Buf = .{},
    w13_out_term_buf: Buf = .{},
    has_w13_out: bool = false,
    w2_q_buf: Buf = .{},
    sgn_i_buf: Buf = .{},
    w13_train_buf: Buf = .{},
    w2_train_buf: Buf = .{},
    // Per-step dynamic buffers (reused across all 200 steps + evals).
    w13_rs_buf: Buf = .{},
    w2_rs_buf: Buf = .{},
    w13_grad_buf: Buf = .{},
    w2_grad_buf: Buf = .{},
    pair_src_buf: Buf = .{},
    pair_exp_buf: Buf = .{},
    pair_rw_buf: Buf = .{},
    tok_idx_buf: Buf = .{},
    offsets_buf: Buf = .{},
    counts_buf: Buf = .{},
    tiles_buf: Buf = .{},
    tok_dst_p_buf: Buf = .{},
    tok_exp_buf: Buf = .{},
    tok_rw_buf: Buf = .{},
    y_star_buf: Buf = .{},
    alpha_sum_buf: Buf = .{},
    mid_q_buf: Buf = .{},
    mid_g_buf: Buf = .{},
    y_raw_buf: Buf = .{},
    g_rs_buf: Buf = .{},
    gy_sc_buf: Buf = .{},
    g_mid_buf: Buf = .{},
    loss_hi_buf: Buf = .{},
    loss_lo_buf: Buf = .{},

    pub fn deinit(self: *MetalQadState) void {
        if (comptime builtin.os.tag != .macos) {
            self.* = .{};
            return;
        }
        if (g_bridge) |*b| {
            self.w13_gu_raw_buf.deinit(b);
            self.w13_out_term_buf.deinit(b);
            self.w2_q_buf.deinit(b);
            self.sgn_i_buf.deinit(b);
            self.w13_train_buf.deinit(b);
            self.w2_train_buf.deinit(b);
            self.w13_rs_buf.deinit(b);
            self.w2_rs_buf.deinit(b);
            self.w13_grad_buf.deinit(b);
            self.w2_grad_buf.deinit(b);
            self.pair_src_buf.deinit(b);
            self.pair_exp_buf.deinit(b);
            self.pair_rw_buf.deinit(b);
            self.tok_idx_buf.deinit(b);
            self.offsets_buf.deinit(b);
            self.counts_buf.deinit(b);
            self.tiles_buf.deinit(b);
            self.tok_dst_p_buf.deinit(b);
            self.tok_exp_buf.deinit(b);
            self.tok_rw_buf.deinit(b);
            self.y_star_buf.deinit(b);
            self.alpha_sum_buf.deinit(b);
            self.mid_q_buf.deinit(b);
            self.mid_g_buf.deinit(b);
            self.y_raw_buf.deinit(b);
            self.g_rs_buf.deinit(b);
            self.gy_sc_buf.deinit(b);
            self.g_mid_buf.deinit(b);
            self.loss_hi_buf.deinit(b);
            self.loss_lo_buf.deinit(b);
        }
        self.* = .{};
    }

    pub fn invalidateStatic(self: *MetalQadState) void {
        self.valid_static = false;
    }

    /// Uploads frozen `w13_gu_raw`, `w2.q_unit` (bit-exact `i8` when integer-valued, else `f32`),
    /// FWHT signs, and trainable flags ONCE per layer.
    pub fn ensureStatic(
        self: *MetalQadState,
        w13_gu_raw: []const f32,
        n_exp: usize,
        h: usize,
        inter: usize,
        sgn_i: []const f32,
        w2_q_units: []const []const f32,
        w13_trainable: []const u8,
        w2_trainable: []const u8,
    ) bool {
        return self.ensureStaticWithOutTerm(w13_gu_raw, null, n_exp, h, inter, sgn_i, w2_q_units, w13_trainable, w2_trainable);
    }

    pub fn ensureStaticWithOutTerm(
        self: *MetalQadState,
        w13_gu_raw: []const f32,
        w13_out_term: ?[]const f32,
        n_exp: usize,
        h: usize,
        inter: usize,
        sgn_i: []const f32,
        w2_q_units: []const []const f32,
        w13_trainable: []const u8,
        w2_trainable: []const u8,
    ) bool {
        if (comptime builtin.os.tag != .macos) return false;
        const b = ensureBridge() orelse return false;
        if (self.valid_static and self.n_exp == n_exp and self.h == h and self.inter == inter) return true;

        const pool = b.pool_push();
        defer b.pool_pop(pool);

        if (w13_gu_raw.len > 0) {
            const gu_bytes = w13_gu_raw.len * @sizeOf(f32);
            if (!self.w13_gu_raw_buf.ensure(b, gu_bytes)) return false;
            @memcpy(std.mem.sliceAsBytes(self.w13_gu_raw_buf.ptr(b, f32)[0..w13_gu_raw.len]), std.mem.sliceAsBytes(w13_gu_raw));
        } else {
            if (!self.w13_gu_raw_buf.ensure(b, 64)) return false;
        }
        if (w13_out_term) |ot| {
            if (ot.len > 0) {
                const ot_bytes = ot.len * @sizeOf(f32);
                if (!self.w13_out_term_buf.ensure(b, ot_bytes)) return false;
                @memcpy(std.mem.sliceAsBytes(self.w13_out_term_buf.ptr(b, f32)[0..ot.len]), std.mem.sliceAsBytes(ot));
                self.has_w13_out = true;
            } else {
                if (!self.w13_out_term_buf.ensure(b, 64)) return false;
                self.has_w13_out = false;
            }
        } else {
            if (!self.w13_out_term_buf.ensure(b, 64)) return false;
            self.has_w13_out = false;
        }

        if (!self.sgn_i_buf.ensure(b, sgn_i.len * @sizeOf(f32))) return false;
        @memcpy(std.mem.sliceAsBytes(self.sgn_i_buf.ptr(b, f32)[0..sgn_i.len]), std.mem.sliceAsBytes(sgn_i));

        if (!self.w13_train_buf.ensure(b, n_exp)) return false;
        @memcpy(self.w13_train_buf.ptr(b, u8)[0..n_exp], w13_trainable);
        if (!self.w2_train_buf.ensure(b, n_exp)) return false;
        @memcpy(self.w2_train_buf.ptr(b, u8)[0..n_exp], w2_trainable);

        // Check if every w2.q_unit entry is an exact signed integer in [-127, 127].
        var all_i8 = true;
        outer: for (w2_q_units) |q| {
            for (q) |v| {
                if (v < -127.0 or v > 127.0 or @trunc(v) != v) {
                    all_i8 = false;
                    break :outer;
                }
            }
        }
        const one_w2 = h * inter;
        if (all_i8) {
            const total_bytes = n_exp * one_w2;
            if (!self.w2_q_buf.ensure(b, total_bytes)) return false;
            const dst = self.w2_q_buf.ptr(b, i8);
            for (w2_q_units, 0..) |q, e| {
                const edst = dst[e * one_w2 ..][0..one_w2];
                for (q, 0..) |v, idx| edst[idx] = @intFromFloat(v);
            }
            self.w2_is_i8 = true;
        } else {
            const total_elems = n_exp * one_w2;
            if (!self.w2_q_buf.ensure(b, total_elems * @sizeOf(f32))) return false;
            const dst = self.w2_q_buf.ptr(b, f32);
            for (w2_q_units, 0..) |q, e| {
                @memcpy(dst[e * one_w2 ..][0..one_w2], q);
            }
            self.w2_is_i8 = false;
        }

        // Pre-allocate small per-expert row_scale / grad buffers.
        if (!self.w13_rs_buf.ensure(b, n_exp * 2 * inter * @sizeOf(f32))) return false;
        if (!self.w2_rs_buf.ensure(b, n_exp * h * @sizeOf(f32))) return false;
        if (!self.w13_grad_buf.ensure(b, n_exp * 2 * inter * @sizeOf(f32))) return false;
        if (!self.w2_grad_buf.ensure(b, n_exp * h * @sizeOf(f32))) return false;
        if (!self.offsets_buf.ensure(b, (n_exp + 1) * @sizeOf(u32))) return false;
        if (!self.counts_buf.ensure(b, n_exp * @sizeOf(u32))) return false;

        self.n_exp = n_exp;
        self.h = h;
        self.inter = inter;
        self.valid_static = true;
        return true;
    }

    pub fn updateW13Batch(self: *MetalQadState, w13_gu_raw: []const f32, w13_out_term: ?[]const f32) bool {
        if (comptime builtin.os.tag != .macos) return false;
        const b = ensureBridge() orelse return false;
        const pool = b.pool_push();
        defer b.pool_pop(pool);
        if (!self.w13_gu_raw_buf.ensure(b, @max(w13_gu_raw.len * @sizeOf(f32), 64))) return false;
        if (w13_gu_raw.len > 0) {
            @memcpy(std.mem.sliceAsBytes(self.w13_gu_raw_buf.ptr(b, f32)[0..w13_gu_raw.len]), std.mem.sliceAsBytes(w13_gu_raw));
        }
        if (w13_out_term) |ot| {
            if (!self.w13_out_term_buf.ensure(b, @max(ot.len * @sizeOf(f32), 64))) return false;
            if (ot.len > 0) {
                @memcpy(std.mem.sliceAsBytes(self.w13_out_term_buf.ptr(b, f32)[0..ot.len]), std.mem.sliceAsBytes(ot));
            }
            self.has_w13_out = (ot.len > 0);
        } else {
            if (!self.w13_out_term_buf.ensure(b, 64)) return false;
            self.has_w13_out = false;
        }
        return true;
    }

    pub fn ensureYStarTarget(self: *MetalQadState, seqs_y: []const []const f32, seqs_a: []const []const f32, idxs: []const usize, t_len: usize, h: usize) bool {
        if (comptime builtin.os.tag != .macos) return false;
        const b = ensureBridge() orelse return false;
        const pool = b.pool_push();
        defer b.pool_pop(pool);
        const total_tok = idxs.len * t_len;
        if (!self.y_star_buf.ensure(b, total_tok * h * @sizeOf(f32))) return false;
        if (!self.alpha_sum_buf.ensure(b, total_tok * @sizeOf(f32))) return false;
        const ys_dst = self.y_star_buf.ptr(b, f32);
        const as_dst = self.alpha_sum_buf.ptr(b, f32);
        for (idxs, 0..) |si, bi| {
            const base_tok = bi * t_len;
            @memcpy(ys_dst[base_tok * h ..][0 .. t_len * h], seqs_y[si]);
            @memcpy(as_dst[base_tok..][0..t_len], seqs_a[si]);
        }
        return true;
    }

    pub const RunParams = struct {
        n_exp: usize,
        total_tok: usize,
        total_pairs: usize,
        t_len: usize,
        h: usize,
        inter: usize,
        top_k: usize,
        rfs_a: f64,
        loss_scale: f64,
        compute_grad: bool,
        counts: []const usize,
        offsets: []const usize,
        tok_idx: []const u32,
        pair_src: []const u32,
        pair_exp: []const u32,
        pair_rw: []const f32,
        tok_dst_p: []const u32,
        tok_exp: []const u32,
        tok_rw: []const f32,
        tiles: []const TileDesc,
        y_star: ?[]const f32 = null,
        alpha_sum: ?[]const f32 = null,
        w13_rs_flat: []const f32,
        w2_rs_flat: []const f32,
        w13_grad_flat: []f32,
        w2_grad_flat: []f32,
        gate_cap: f64 = 0.0,
        up_cap: f64 = 0.0,
    };

    /// Dispatches the full microbatch step in ONE Metal command buffer.
    /// Returns the total loss (`loss * loss_scale`), or `null` to fall back to CPU.
    pub fn runStep(self: *MetalQadState, p: RunParams) ?f64 {
        if (comptime builtin.os.tag != .macos) return null;
        if (!self.valid_static) return null;
        const b = ensureBridge() orelse return null;
        const pool = b.pool_push();
        defer b.pool_pop(pool);

        const n_exp = p.n_exp;
        const total_tok = p.total_tok;
        const total_pairs = p.total_pairs;
        const h = p.h;
        const inter = p.inter;
        const inter2 = 2 * inter;

        if (!self.pair_src_buf.ensure(b, total_pairs * @sizeOf(u32))) return null;
        if (!self.pair_exp_buf.ensure(b, total_pairs * @sizeOf(u32))) return null;
        if (!self.pair_rw_buf.ensure(b, total_pairs * @sizeOf(f32))) return null;
        if (!self.tok_idx_buf.ensure(b, total_pairs * @sizeOf(u32))) return null;
        if (!self.tiles_buf.ensure(b, @max(p.tiles.len, 1) * @sizeOf(TileDesc))) return null;
        if (!self.tok_dst_p_buf.ensure(b, total_tok * p.top_k * @sizeOf(u32))) return null;
        if (!self.tok_exp_buf.ensure(b, total_tok * p.top_k * @sizeOf(u32))) return null;
        if (!self.tok_rw_buf.ensure(b, total_tok * p.top_k * @sizeOf(f32))) return null;
        if (p.y_star) |ys| {
            if (!self.y_star_buf.ensure(b, total_tok * h * @sizeOf(f32))) return null;
            @memcpy(self.y_star_buf.ptr(b, f32)[0 .. total_tok * h], ys);
        }
        if (p.alpha_sum) |as| {
            if (!self.alpha_sum_buf.ensure(b, total_tok * @sizeOf(f32))) return null;
            @memcpy(self.alpha_sum_buf.ptr(b, f32)[0..total_tok], as);
        }
        if (!self.mid_q_buf.ensure(b, total_pairs * inter * @sizeOf(f32))) return null;
        if (!self.mid_g_buf.ensure(b, if (p.compute_grad) total_pairs * inter * @sizeOf(f32) else 16)) return null;
        if (!self.y_raw_buf.ensure(b, total_pairs * h * @sizeOf(f32))) return null;
        if (!self.g_rs_buf.ensure(b, if (p.compute_grad) total_tok * h * @sizeOf(f32) else 16)) return null;
        if (!self.gy_sc_buf.ensure(b, if (p.compute_grad) total_pairs * h * @sizeOf(f32) else 16)) return null;
        if (!self.g_mid_buf.ensure(b, if (p.compute_grad) total_pairs * inter * @sizeOf(f32) else 16)) return null;
        if (!self.loss_hi_buf.ensure(b, total_tok * @sizeOf(f32))) return null;
        if (!self.loss_lo_buf.ensure(b, total_tok * @sizeOf(f32))) return null;

        // Upload compact per-step descriptors & row scales (storageModeShared memcpy).
        @memcpy(self.w13_rs_buf.ptr(b, f32)[0 .. n_exp * inter2], p.w13_rs_flat);
        @memcpy(self.w2_rs_buf.ptr(b, f32)[0 .. n_exp * h], p.w2_rs_flat);
        if (p.compute_grad) {
            @memcpy(self.w13_grad_buf.ptr(b, f32)[0 .. n_exp * inter2], p.w13_grad_flat);
            @memcpy(self.w2_grad_buf.ptr(b, f32)[0 .. n_exp * h], p.w2_grad_flat);
        }
        const off_u = self.offsets_buf.ptr(b, u32);
        const cnt_u = self.counts_buf.ptr(b, u32);
        for (0..n_exp) |e| {
            off_u[e] = @intCast(p.offsets[e]);
            cnt_u[e] = @intCast(p.counts[e]);
        }
        off_u[n_exp] = @intCast(p.offsets[n_exp]);
        @memcpy(self.tok_idx_buf.ptr(b, u32)[0..total_pairs], p.tok_idx);
        @memcpy(self.pair_src_buf.ptr(b, u32)[0..total_pairs], p.pair_src);
        @memcpy(self.pair_exp_buf.ptr(b, u32)[0..total_pairs], p.pair_exp);
        @memcpy(self.pair_rw_buf.ptr(b, f32)[0..total_pairs], p.pair_rw);
        if (p.tiles.len > 0) @memcpy(self.tiles_buf.ptr(b, TileDesc)[0..p.tiles.len], p.tiles);
        @memcpy(self.tok_dst_p_buf.ptr(b, u32)[0 .. total_tok * p.top_k], p.tok_dst_p);
        @memcpy(self.tok_exp_buf.ptr(b, u32)[0 .. total_tok * p.top_k], p.tok_exp);
        @memcpy(self.tok_rw_buf.ptr(b, f32)[0 .. total_tok * p.top_k], p.tok_rw);

        const inv_tok: f64 = 1.0 / @as(f64, @floatFromInt(p.t_len * h));
        const args = StepArgs{
            .n_exp = @intCast(n_exp),
            .total_tok = @intCast(total_tok),
            .total_pairs = @intCast(total_pairs),
            .t_len = @intCast(p.t_len),
            .h = @intCast(h),
            .inter = @intCast(inter),
            .top_k = @intCast(p.top_k),
            .compute_grad = if (p.compute_grad) 1 else 0,
            .rfs_a = @floatCast(p.rfs_a),
            .rfs_c = @floatCast(@sqrt(2.0) * std.math.pi * p.rfs_a),
            .inv_tok = @floatCast(inv_tok),
            .two_inv_loss_scale = @floatCast(2.0 * inv_tok * p.loss_scale),
            .n_tiles_m = @intCast(p.tiles.len),
            .n_tiles_n_fwd = @intCast((h + TILE_BN - 1) / TILE_BN),
            .n_tiles_n_bwd = @intCast((inter + TILE_BN - 1) / TILE_BN),
            .has_w13_out = if (self.has_w13_out) 1 else 0,
            .gate_cap = @floatCast(p.gate_cap),
            .up_cap = @floatCast(p.up_cap),
        };
        const args_ptr: *const anyopaque = @ptrCast(&args);

        const cb = sendId0(b, b.queue, b.sels.command_buffer) orelse return null;
        const enc = sendId0(b, cb, b.sels.compute_encoder) orelse return null;

        // 1. Fused w13 scale + SwiGLU + FWHT-128 + A8 (+ RFS)
        sendVoidObj(b, enc, b.sels.set_pipeline, b.p_w13);
        sendSetBuffer(b, enc, self.w13_gu_raw_buf.obj, 0, 0);
        sendSetBuffer(b, enc, self.w13_rs_buf.obj, 0, 1);
        sendSetBuffer(b, enc, self.pair_src_buf.obj, 0, 2);
        sendSetBuffer(b, enc, self.pair_exp_buf.obj, 0, 3);
        sendSetBuffer(b, enc, self.sgn_i_buf.obj, 0, 4);
        sendSetBuffer(b, enc, self.mid_q_buf.obj, 0, 5);
        sendSetBuffer(b, enc, self.mid_g_buf.obj, 0, 6);
        sendSetBytes(b, enc, args_ptr, @sizeOf(StepArgs), 7);
        sendSetBuffer(b, enc, self.w13_out_term_buf.obj, 0, 8);
        sendDispatch(b, enc, .{ .width = total_pairs, .height = 1, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });

        // 2. Forward w2 GEMM
        sendVoidObj(b, enc, b.sels.set_pipeline, if (self.w2_is_i8) b.p_w2_fwd_i8 else b.p_w2_fwd_f32);
        sendSetBuffer(b, enc, self.mid_q_buf.obj, 0, 0);
        sendSetBuffer(b, enc, self.w2_q_buf.obj, 0, 1);
        sendSetBuffer(b, enc, self.y_raw_buf.obj, 0, 2);
        sendSetBuffer(b, enc, self.tiles_buf.obj, 0, 3);
        sendSetBytes(b, enc, args_ptr, @sizeOf(StepArgs), 4);
        sendDispatch(
            b,
            enc,
            .{ .width = args.n_tiles_n_fwd, .height = args.n_tiles_m, .depth = 1 },
            .{ .width = 128, .height = 1, .depth = 1 },
        );

        // 3. Deterministic top_k reduce + MSE + g_rs
        sendVoidObj(b, enc, b.sels.set_pipeline, b.p_mse);
        sendSetBuffer(b, enc, self.y_raw_buf.obj, 0, 0);
        sendSetBuffer(b, enc, self.w2_rs_buf.obj, 0, 1);
        sendSetBuffer(b, enc, self.tok_dst_p_buf.obj, 0, 2);
        sendSetBuffer(b, enc, self.tok_exp_buf.obj, 0, 3);
        sendSetBuffer(b, enc, self.tok_rw_buf.obj, 0, 4);
        sendSetBuffer(b, enc, self.y_star_buf.obj, 0, 5);
        sendSetBuffer(b, enc, self.alpha_sum_buf.obj, 0, 6);
        sendSetBuffer(b, enc, self.g_rs_buf.obj, 0, 7);
        sendSetBuffer(b, enc, self.loss_hi_buf.obj, 0, 8);
        sendSetBuffer(b, enc, self.loss_lo_buf.obj, 0, 9);
        sendSetBytes(b, enc, args_ptr, @sizeOf(StepArgs), 10);
        sendDispatch(b, enc, .{ .width = total_tok, .height = 1, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });

        if (p.compute_grad) {
            // 4. w2 grad_row_scale + gy_sc
            sendVoidObj(b, enc, b.sels.set_pipeline, b.p_w2_bwd_rs);
            sendSetBuffer(b, enc, self.y_raw_buf.obj, 0, 0);
            sendSetBuffer(b, enc, self.w2_rs_buf.obj, 0, 1);
            sendSetBuffer(b, enc, self.g_rs_buf.obj, 0, 2);
            sendSetBuffer(b, enc, self.offsets_buf.obj, 0, 3);
            sendSetBuffer(b, enc, self.counts_buf.obj, 0, 4);
            sendSetBuffer(b, enc, self.tok_idx_buf.obj, 0, 5);
            sendSetBuffer(b, enc, self.pair_rw_buf.obj, 0, 6);
            sendSetBuffer(b, enc, self.w2_train_buf.obj, 0, 7);
            sendSetBuffer(b, enc, self.w13_train_buf.obj, 0, 8);
            sendSetBuffer(b, enc, self.w2_grad_buf.obj, 0, 9);
            sendSetBuffer(b, enc, self.gy_sc_buf.obj, 0, 10);
            sendSetBytes(b, enc, args_ptr, @sizeOf(StepArgs), 11);
            sendDispatch(b, enc, .{ .width = (h + 255) / 256, .height = n_exp, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });

            // 5. Backward w2 GEMM
            sendVoidObj(b, enc, b.sels.set_pipeline, if (self.w2_is_i8) b.p_w2_bwd_i8 else b.p_w2_bwd_f32);
            sendSetBuffer(b, enc, self.gy_sc_buf.obj, 0, 0);
            sendSetBuffer(b, enc, self.w2_q_buf.obj, 0, 1);
            sendSetBuffer(b, enc, self.w13_train_buf.obj, 0, 2);
            sendSetBuffer(b, enc, self.g_mid_buf.obj, 0, 3);
            sendSetBuffer(b, enc, self.tiles_buf.obj, 0, 4);
            sendSetBytes(b, enc, args_ptr, @sizeOf(StepArgs), 5);
            sendDispatch(
                b,
                enc,
                .{ .width = args.n_tiles_n_bwd, .height = args.n_tiles_m, .depth = 1 },
                .{ .width = 128, .height = 1, .depth = 1 },
            );

            // 6. g_mid *= mid_g -> inverse FWHT-128
            sendVoidObj(b, enc, b.sels.set_pipeline, b.p_inv_fwht);
            sendSetBuffer(b, enc, self.g_mid_buf.obj, 0, 0);
            sendSetBuffer(b, enc, self.mid_g_buf.obj, 0, 1);
            sendSetBuffer(b, enc, self.pair_exp_buf.obj, 0, 2);
            sendSetBuffer(b, enc, self.w13_train_buf.obj, 0, 3);
            sendSetBuffer(b, enc, self.sgn_i_buf.obj, 0, 4);
            sendSetBytes(b, enc, args_ptr, @sizeOf(StepArgs), 5);
            sendDispatch(b, enc, .{ .width = total_pairs, .height = 1, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });

            // 7. Fused SwiGLU backward + w13 grad_row_scale reduction
            sendVoidObj(b, enc, b.sels.set_pipeline, b.p_swiglu_bwd);
            sendSetBuffer(b, enc, self.w13_gu_raw_buf.obj, 0, 0);
            sendSetBuffer(b, enc, self.w13_rs_buf.obj, 0, 1);
            sendSetBuffer(b, enc, self.g_mid_buf.obj, 0, 2);
            sendSetBuffer(b, enc, self.offsets_buf.obj, 0, 3);
            sendSetBuffer(b, enc, self.counts_buf.obj, 0, 4);
            sendSetBuffer(b, enc, self.pair_src_buf.obj, 0, 5);
            sendSetBuffer(b, enc, self.w13_train_buf.obj, 0, 6);
            sendSetBuffer(b, enc, self.w13_grad_buf.obj, 0, 7);
            sendSetBytes(b, enc, args_ptr, @sizeOf(StepArgs), 8);
            sendSetBuffer(b, enc, self.w13_out_term_buf.obj, 0, 9);
            sendDispatch(b, enc, .{ .width = (inter + 127) / 128, .height = n_exp, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
        }

        sendVoid0(b, enc, b.sels.end_encoding);
        sendVoid0(b, cb, b.sels.commit);
        sendVoid0(b, cb, b.sels.wait_completed);
        if (sendStatus(b, cb) != 4) return null;

        const lhi = self.loss_hi_buf.ptr(b, f32);
        const llo = self.loss_lo_buf.ptr(b, f32);
        var total_loss: f64 = 0.0;
        for (0..total_tok) |t| total_loss += @as(f64, lhi[t]) + @as(f64, llo[t]);
        if (p.compute_grad) {
            @memcpy(p.w13_grad_flat, self.w13_grad_buf.ptr(b, f32)[0 .. n_exp * inter2]);
            @memcpy(p.w2_grad_flat, self.w2_grad_buf.ptr(b, f32)[0 .. n_exp * h]);
        }
        g_calls += 1;
        return total_loss * p.loss_scale;
    }
};
