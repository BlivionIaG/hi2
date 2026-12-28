// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the hi2 project
//! Inkling-2-Mini reference CPU operators for HI2 v7 PTQ/QAD.
//!
//! Reuses `qad_ops_common.zig` and `qad_qwen4_ops.zig` for BLAS/fallback matmuls,
//! plain RMSNorm, sigmoid, and test utilities. Adds only Inkling-2-specific ops
//! matching `hix2/src/model/inkling2/layer0.zig`:
//! - Attention-Residual (`attnResMix`)
//! - Cross-pass message gate (`msgGateMix`, `tanh` forget/message gates)
//! - Static/dynamic depthwise causal short conv1d (`causalSconv`)
//! - L2-clipping normalization (`l2ClipInplace`)
//! - Softcapped SwiGLU forward + exact analytic backward (`mlp_gate_softcap=4, mlp_up_softcap=25`)
//! - Sigmoid + bias top-k router scaled by `route_scale=8.0` (`sigmoidRouterTopk`)
//! - Final logit softcapping (`cap * tanh(x / cap)`, `cap=30.0`)

const std = @import("std");
const builtin = @import("builtin");
const Allocator = std.mem.Allocator;
const common = @import("qad_ops_common.zig");
const q4_ops = @import("qad_qwen4_ops.zig");

const use_vforce = (builtin.os.tag == .macos);
extern fn vvexpf(out: [*]f32, in: [*]const f32, n: *const c_int) void;
extern fn vvtanhf(out: [*]f32, in: [*]const f32, n: *const c_int) void;

pub const matmulNt = q4_ops.matmulNt;
pub const matmulNn = q4_ops.matmulNn;
pub const matmulTnAccum = q4_ops.matmulTnAccum;
pub const plainRmsNorm = q4_ops.plainRmsNorm;
pub const sigmoidF64 = common.sigmoidF64;
pub const sigmoidF32 = common.sigmoidF32;

/// Unit RMSNorm with no learnable gamma (`x / sqrt(mean(x^2) + eps)`).
pub fn unitRmsNorm(x: []const f32, out: []f32, eps: f32) void {
    std.debug.assert(x.len == out.len and x.len > 0);
    const inv = 1.0 / @sqrt(common.sumSqF64(x) / @as(f64, @floatFromInt(x.len)) + @as(f64, eps));
    for (0..x.len) |i| out[i] = @floatCast(@as(f64, x[i]) * inv);
}

/// Scales vector in-place by `min(1, clip / (||x||_2 + 1e-6))`.
pub fn l2ClipInplace(x: []f32, clip: f32) void {
    const norm = @sqrt(common.sumSqF64(x));
    const scale = @min(1.0, @as(f64, clip) / (norm + 1.0e-6));
    if (scale < 1.0) {
        for (x) |*v| v.* = @floatCast(@as(f64, v.*) * scale);
    }
}

/// Attention-Residual weighted mix matching `hix2/src/model/inkling2/layer0.zig:evalAttnResF64`.
/// Evaluates over `n_states = blocks.len + 1` states (`blocks[0..n_blocks]` followed by `partial`):
/// - `inv_rms[s] = 1 / sqrt(mean(st[s]^2) + eps)`
/// - `score[s] = dot(query, st[s]) * inv_rms[s] * (1 / sqrt(dim))`
/// - `out[d] = sum_s softmax(score)[s] * inv_rms[s] * st[s, d]`
pub fn attnResMix(
    allocator: Allocator,
    blocks: []const []const f32,
    partial: []const f32,
    query: []const f32,
    out: []f32,
    m: usize,
    dim: usize,
    eps: f32,
) !void {
    const nb = blocks.len;
    const ns = nb + 1;
    std.debug.assert(query.len == dim and partial.len == m * dim and out.len == m * dim);
    const inv_rmses = try allocator.alloc(f64, ns);
    defer allocator.free(inv_rmses);
    const scores = try allocator.alloc(f64, ns);
    defer allocator.free(scores);
    const scaling = 1.0 / @sqrt(@as(f64, @floatFromInt(dim)));
    const eps_f64: f64 = eps;
    for (0..m) |t| {
        const off = t * dim;
        for (0..ns) |s| {
            const st = if (s < nb) blocks[s][off..][0..dim] else partial[off..][0..dim];
            var sq: f64 = 0.0;
            for (st) |xv| {
                const v: f64 = xv;
                sq += v * v;
            }
            inv_rmses[s] = 1.0 / @sqrt(sq / @as(f64, @floatFromInt(dim)) + eps_f64);
        }
        var max_l: f64 = -std.math.inf(f64);
        for (0..ns) |s| {
            const st = if (s < nb) blocks[s][off..][0..dim] else partial[off..][0..dim];
            var dot: f64 = 0.0;
            for (0..dim) |d| dot += @as(f64, query[d]) * @as(f64, st[d]);
            const sc = dot * inv_rmses[s] * scaling;
            scores[s] = sc;
            if (sc > max_l) max_l = sc;
        }
        var sum_e: f64 = 0.0;
        for (0..ns) |s| {
            scores[s] = @exp(scores[s] - max_l);
            sum_e += scores[s];
        }
        const inv_e = 1.0 / sum_e;
        const dst = out[off..][0..dim];
        for (0..dim) |d| {
            var acc: f64 = 0.0;
            for (0..ns) |s| {
                const st = if (s < nb) blocks[s][off..][0..dim] else partial[off..][0..dim];
                acc += (scores[s] * inv_e) * inv_rmses[s] * @as(f64, st[d]);
            }
            dst[d] = @floatCast(acc);
        }
    }
}

/// Computes the 4 cross-pass loop messages (`[0]=q/attn, [1]=k, [2]=v, [3]=mlp`)
/// for loop layer `loop_offset = l - loop_start` using `middle_cycle_cross_pass_queries`
/// (rows `2*j` = q, `2*j+1` = mlp) and `middle_cycle_cross_pass_kv_queries` (rows `2*j` = k, `2*j+1` = v).
pub fn assembleCrossPassMessages(
    allocator: Allocator,
    prev_blocks: []const []const f32,
    prev_hidden: []const f32,
    cross_pass_q: []const f32,
    cross_pass_kv_q: []const f32,
    loop_offset: usize,
    out_msgs: [4][]f32,
    m: usize,
    dim: usize,
    eps: f32,
) !void {
    const q_row = cross_pass_q[(2 * loop_offset) * dim ..][0..dim];
    const m_row = cross_pass_q[(2 * loop_offset + 1) * dim ..][0..dim];
    const k_row = cross_pass_kv_q[(2 * loop_offset) * dim ..][0..dim];
    const v_row = cross_pass_kv_q[(2 * loop_offset + 1) * dim ..][0..dim];
    try attnResMix(allocator, prev_blocks, prev_hidden, q_row, out_msgs[0], m, dim, eps);
    try attnResMix(allocator, prev_blocks, prev_hidden, k_row, out_msgs[1], m, dim, eps);
    try attnResMix(allocator, prev_blocks, prev_hidden, v_row, out_msgs[2], m, dim, eps);
    try attnResMix(allocator, prev_blocks, prev_hidden, m_row, out_msgs[3], m, dim, eps);
}

/// Cross-pass loop message gate matching `hix2/src/model/inkling2/layer0.zig:evalMsgGateF64`:
/// `out = (1 - tanh(w_forget @ g_low)) * hidden + tanh(w_msg @ g_low) * msg`.
pub fn msgGateMix(
    allocator: Allocator,
    hidden: []const f32,
    msg: []const f32,
    w_down: []const f32, // [rank, 2 * dim]
    w_forget: []const f32, // [dim, rank]
    w_msg: []const f32, // [dim, rank]
    out: []f32,
    m: usize,
    dim: usize,
    rank: usize,
    eps: f32,
) !void {
    const cat = try allocator.alloc(f32, m * 2 * dim);
    defer allocator.free(cat);
    for (0..m) |t| {
        unitRmsNorm(hidden[t * dim ..][0..dim], cat[t * 2 * dim ..][0..dim], eps);
        unitRmsNorm(msg[t * dim ..][0..dim], cat[t * 2 * dim + dim ..][0..dim], eps);
    }
    const g_low = try allocator.alloc(f32, m * rank);
    defer allocator.free(g_low);
    matmulNt(cat, w_down, g_low, m, rank, 2 * dim);
    const df = try allocator.alloc(f32, m * dim);
    defer allocator.free(df);
    const dm = try allocator.alloc(f32, m * dim);
    defer allocator.free(dm);
    matmulNt(g_low, w_forget, df, m, dim, rank);
    matmulNt(g_low, w_msg, dm, m, dim, rank);
    for (0..m * dim) |i| {
        const fg = std.math.tanh(@as(f64, df[i]));
        const mg = std.math.tanh(@as(f64, dm[i]));
        out[i] = @floatCast((1.0 - fg) * @as(f64, hidden[i]) + mg * @as(f64, msg[i]));
    }
}

/// Static depthwise causal short convolution (`k = 4`, residual `+ x`, scaled by `1/sqrt(5)`),
/// matching `hix2/src/model/inkling2/layer0.zig:evalSconvF64`.
pub fn staticCausalSconv(
    x: []const f32,
    w: []const f32, // [channels, 4] (oldest..newest)
    out: []f32,
    m: usize,
    channels: usize,
) void {
    const inv_denom: f64 = 1.0 / @sqrt(5.0);
    for (0..m) |t| {
        for (0..channels) |c| {
            const x0: f64 = x[t * channels + c];
            const h1: f64 = if (t >= 1) x[(t - 1) * channels + c] else 0.0;
            const h2: f64 = if (t >= 2) x[(t - 2) * channels + c] else 0.0;
            const h3: f64 = if (t >= 3) x[(t - 3) * channels + c] else 0.0;
            const conv = (x0 * w[c * 4 + 3] + h1 * w[c * 4 + 2] + h2 * w[c * 4 + 1] + h3 * w[c * 4 + 0] + x0) * inv_denom;
            out[t * channels + c] = @floatCast(conv);
        }
    }
}

/// Dynamic depthwise causal short convolution (`k = 4`, residual `+ x`, scaled by `1/3`)
/// for full-attention layers, matching `hix2/src/model/inkling2/layer0.zig:evalSconvF64`.
pub fn dynamicCausalSconv(
    x: []const f32,
    static_w: []const f32, // [4, channels] (newest..oldest)
    dyn_w: []const f32, // [m, num_heads, 4]
    out: []f32,
    m: usize,
    channels: usize,
    num_heads: usize,
) void {
    const head_dim = if (num_heads > 0) channels / num_heads else channels;
    const inv_denom: f64 = 1.0 / 3.0;
    for (0..m) |t| {
        for (0..channels) |c| {
            const head = if (head_dim > 0) c / head_dim else 0;
            const dw = dyn_w[(t * num_heads + head) * 4 ..];
            const x0: f64 = x[t * channels + c];
            const h1: f64 = if (t >= 1) x[(t - 1) * channels + c] else 0.0;
            const h2: f64 = if (t >= 2) x[(t - 2) * channels + c] else 0.0;
            const h3: f64 = if (t >= 3) x[(t - 3) * channels + c] else 0.0;
            const w0: f64 = @as(f64, static_w[0 * channels + c]) + @as(f64, dw[0]);
            const w1: f64 = @as(f64, static_w[1 * channels + c]) + @as(f64, dw[1]);
            const w2: f64 = @as(f64, static_w[2 * channels + c]) + @as(f64, dw[2]);
            const w3: f64 = @as(f64, static_w[3 * channels + c]) + @as(f64, dw[3]);
            out[t * channels + c] = @floatCast((x0 * w0 + h1 * w1 + h2 * w2 + h3 * w3 + x0) * inv_denom);
        }
    }
}

/// Inkling-2 relative-position GQA attention with L2-clipped Q/K/rel, unit-RMS-normed V,
/// optional log scaling (full attention when `window == 0`), attention sinks, and sigmoid gate.
/// Uses head-major tiled BLAS (`matmulNt`/`matmulNn`, Accelerate `cblas_sgemm` on macOS)
/// matching `hix2/src/model/inkling2/layer0.zig:evalKvPrep` + `evalRelAttnF64`.
pub fn relAttnForward(
    allocator: Allocator,
    q_raw: []const f32, // [m, nh * hd]
    k_conv: []const f32, // [m, nkv * hd]
    v_conv: []const f32, // [m, nkv * hd]
    q_scale: []const f32, // [nh * hd]
    rel_raw: []const f32, // [m, nh * d_rel]
    rel_scale: []const f32, // [nh * d_rel]
    rel_proj_t: []const f32, // [rel_extent, d_rel]
    sinks: []const f32, // [m, nh]
    gate_raw: []const f32, // [m, nh * hd]
    out: []f32, // [m, nh * hd]
    m: usize,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    d_rel: usize,
    rel_extent: usize,
    window: usize,
    qk_clip: f32,
    rel_clip: f32,
    log_alpha: f32,
    log_n_floor: f32,
    rms_eps: f32,
) !void {
    if (m == 0) return;
    const groups = num_heads / num_kv_heads;
    const attn_scale: f64 = 1.0 / @sqrt(@as(f64, @floatFromInt(head_dim)));
    const qkc: f64 = qk_clip;
    const rlc: f64 = rel_clip;
    const eps: f64 = rms_eps;

    // Head-major prepared Q, R, K, V buffers.
    const q_hm = try allocator.alloc(f32, num_heads * m * head_dim);
    defer allocator.free(q_hm);
    const r_hm = try allocator.alloc(f32, num_heads * m * d_rel);
    defer allocator.free(r_hm);
    const k_hm = try allocator.alloc(f32, num_kv_heads * m * head_dim);
    defer allocator.free(k_hm);
    const v_hm = try allocator.alloc(f32, num_kv_heads * m * head_dim);
    defer allocator.free(v_hm);

    for (0..m) |t| {
        const tau: f64 = if (window == 0)
            1.0 + @as(f64, log_alpha) * @log(@max(@as(f64, @floatFromInt(t + 1)) / @as(f64, log_n_floor), 1.0))
        else
            1.0;
        for (0..num_kv_heads) |kh| {
            const off = (t * num_kv_heads + kh) * head_dim;
            const dst = (kh * m + t) * head_dim;
            var k_sq: f64 = 0.0;
            var v_sq: f64 = 0.0;
            for (0..head_dim) |d| {
                const kv: f64 = k_conv[off + d];
                const vv: f64 = v_conv[off + d];
                k_sq += kv * kv;
                v_sq += vv * vv;
            }
            const ks = @min(1.0, qkc / (@sqrt(k_sq) + 1.0e-6));
            const vi = 1.0 / @sqrt(v_sq / @as(f64, @floatFromInt(head_dim)) + eps);
            for (0..head_dim) |d| {
                k_hm[dst + d] = @floatCast(@as(f64, k_conv[off + d]) * ks);
                v_hm[dst + d] = @floatCast(@as(f64, v_conv[off + d]) * vi);
            }
        }
        for (0..num_heads) |qh| {
            const q_off = (t * num_heads + qh) * head_dim;
            const qs_off = qh * head_dim;
            const q_dst = (qh * m + t) * head_dim;
            var q_sq: f64 = 0.0;
            for (0..head_dim) |d| {
                const v = @as(f64, q_raw[q_off + d]) * @as(f64, q_scale[qs_off + d]);
                q_hm[q_dst + d] = @floatCast(v);
                q_sq += v * v;
            }
            const qm = @min(1.0, qkc / (@sqrt(q_sq) + 1.0e-6)) * tau * attn_scale;
            for (0..head_dim) |d| q_hm[q_dst + d] = @floatCast(@as(f64, q_hm[q_dst + d]) * qm);

            const r_off = (t * num_heads + qh) * d_rel;
            const rs_off = qh * d_rel;
            const r_dst = (qh * m + t) * d_rel;
            var r_sq: f64 = 0.0;
            for (0..d_rel) |d| {
                const v = @as(f64, rel_raw[r_off + d]) * @as(f64, rel_scale[rs_off + d]);
                r_hm[r_dst + d] = @floatCast(v);
                r_sq += v * v;
            }
            const rm = @min(1.0, rlc / (@sqrt(r_sq) + 1.0e-6)) * tau;
            for (0..d_rel) |d| r_hm[r_dst + d] = @floatCast(@as(f64, r_hm[r_dst + d]) * rm);
        }
    }

    const q_blk: usize = @min(m, 256);
    const max_k_len: usize = if (window > 0) @min(m, window + q_blk) else m;
    const scores = try allocator.alloc(f32, q_blk * max_k_len);
    defer allocator.free(scores);
    const max_rel_span: usize = @min(rel_extent, max_k_len);
    const r_bias = try allocator.alloc(f32, if (max_rel_span > 0) q_blk * max_rel_span else 1);
    defer allocator.free(r_bias);
    const o_blk = try allocator.alloc(f32, q_blk * head_dim);
    defer allocator.free(o_blk);

    for (0..num_heads) |qh| {
        const kh = qh / groups;
        const q_h = q_hm[qh * m * head_dim ..][0 .. m * head_dim];
        const r_h = r_hm[qh * m * d_rel ..][0 .. m * d_rel];
        const k_h = k_hm[kh * m * head_dim ..][0 .. m * head_dim];
        const v_h = v_hm[kh * m * head_dim ..][0 .. m * head_dim];

        var t0: usize = 0;
        while (t0 < m) : (t0 += q_blk) {
            const bm = @min(q_blk, m - t0);
            const lo_blk: usize = if (window > 0 and t0 >= window) t0 - window + 1 else 0;
            const hi_blk: usize = t0 + bm;
            const k_len: usize = hi_blk - lo_blk;
            const q_sub = q_h[t0 * head_dim ..][0 .. bm * head_dim];
            const k_sub = k_h[lo_blk * head_dim ..][0 .. k_len * head_dim];
            const v_sub = v_h[lo_blk * head_dim ..][0 .. k_len * head_dim];
            const s_sub = scores[0 .. bm * k_len];

            matmulNt(q_sub, k_sub, s_sub, bm, k_len, head_dim);

            const rel_span: usize = @min(rel_extent, k_len);
            if (rel_span > 0 and d_rel > 0) {
                const r_sub = r_h[t0 * d_rel ..][0 .. bm * d_rel];
                const rp_sub = rel_proj_t[0 .. rel_span * d_rel];
                matmulNt(r_sub, rp_sub, r_bias[0 .. bm * rel_span], bm, rel_span, d_rel);
            }

            for (0..bm) |i| {
                const t = t0 + i;
                const lo_t: usize = if (window > 0 and t >= window) t - window + 1 else 0;
                const row = s_sub[i * k_len ..][0..k_len];
                const sink_v: f64 = sinks[t * num_heads + qh];
                var m_max: f64 = sink_v;
                const c0 = lo_t - lo_blk;
                const c1 = t - lo_blk + 1;
                for (c0..c1) |c| {
                    const p = lo_blk + c;
                    const dist = t - p;
                    var sc: f64 = row[c];
                    if (dist < rel_span) sc += r_bias[i * rel_span + dist];
                    row[c] = @floatCast(sc);
                    if (sc > m_max) m_max = sc;
                }
                var l_sum: f64 = @exp(sink_v - m_max);
                for (0..c0) |c| row[c] = 0.0;
                for (c0..c1) |c| {
                    const ev = @exp(@as(f64, row[c]) - m_max);
                    row[c] = @floatCast(ev);
                    l_sum += ev;
                }
                for (c1..k_len) |c| row[c] = 0.0;
                const inv_l: f64 = 1.0 / l_sum;
                for (c0..c1) |c| row[c] = @floatCast(@as(f64, row[c]) * inv_l);
            }

            const o_sub = o_blk[0 .. bm * head_dim];
            matmulNn(s_sub, v_sub, o_sub, bm, head_dim, k_len);
            for (0..bm) |i| {
                const t = t0 + i;
                const o_off = (t * num_heads + qh) * head_dim;
                for (0..head_dim) |d| {
                    const g = sigmoidF64(gate_raw[o_off + d]);
                    out[o_off + d] = @floatCast(@as(f64, o_sub[i * head_dim + d]) * g);
                }
            }
        }
    }
}

/// Scalar f64 reference for `relAttnForward` parity verification.
fn relAttnForwardScalarRef(
    allocator: Allocator,
    q_raw: []const f32,
    k_conv: []const f32,
    v_conv: []const f32,
    q_scale: []const f32,
    rel_raw: []const f32,
    rel_scale: []const f32,
    rel_proj_t: []const f32,
    sinks: []const f32,
    gate_raw: []const f32,
    out: []f32,
    m: usize,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    d_rel: usize,
    rel_extent: usize,
    window: usize,
    qk_clip: f32,
    rel_clip: f32,
    log_alpha: f32,
    log_n_floor: f32,
    rms_eps: f32,
) !void {
    const groups = num_heads / num_kv_heads;
    const attn_scale: f64 = 1.0 / @sqrt(@as(f64, @floatFromInt(head_dim)));
    const qkc: f64 = qk_clip;
    const rlc: f64 = rel_clip;
    const eps: f64 = rms_eps;

    const k_prep = try allocator.alloc(f32, m * num_kv_heads * head_dim);
    defer allocator.free(k_prep);
    const v_prep = try allocator.alloc(f32, m * num_kv_heads * head_dim);
    defer allocator.free(v_prep);
    for (0..m) |t| {
        for (0..num_kv_heads) |kh| {
            const off = (t * num_kv_heads + kh) * head_dim;
            var k_sq: f64 = 0.0;
            var v_sq: f64 = 0.0;
            for (0..head_dim) |d| {
                const kv: f64 = k_conv[off + d];
                const vv: f64 = v_conv[off + d];
                k_sq += kv * kv;
                v_sq += vv * vv;
            }
            const ks = @min(1.0, qkc / (@sqrt(k_sq) + 1.0e-6));
            const vi = 1.0 / @sqrt(v_sq / @as(f64, @floatFromInt(head_dim)) + eps);
            for (0..head_dim) |d| {
                k_prep[off + d] = @floatCast(@as(f64, k_conv[off + d]) * ks);
                v_prep[off + d] = @floatCast(@as(f64, v_conv[off + d]) * vi);
            }
        }
    }

    const q_vec = try allocator.alloc(f64, head_dim);
    defer allocator.free(q_vec);
    const r_vec = try allocator.alloc(f64, d_rel);
    defer allocator.free(r_vec);
    const o_vec = try allocator.alloc(f64, head_dim);
    defer allocator.free(o_vec);

    for (0..m) |t| {
        const tau: f64 = if (window == 0)
            1.0 + @as(f64, log_alpha) * @log(@max(@as(f64, @floatFromInt(t + 1)) / @as(f64, log_n_floor), 1.0))
        else
            1.0;
        const lo: usize = if (window > 0 and t >= window) t - window + 1 else 0;
        for (0..num_heads) |qh| {
            const kh = qh / groups;
            const q_off = (t * num_heads + qh) * head_dim;
            const qs_off = qh * head_dim;
            var q_sq: f64 = 0.0;
            for (0..head_dim) |d| {
                const v = @as(f64, q_raw[q_off + d]) * @as(f64, q_scale[qs_off + d]);
                q_vec[d] = v;
                q_sq += v * v;
            }
            const qm = @min(1.0, qkc / (@sqrt(q_sq) + 1.0e-6)) * tau;
            for (0..head_dim) |d| q_vec[d] *= qm;

            const r_off = (t * num_heads + qh) * d_rel;
            const rs_off = qh * d_rel;
            var r_sq: f64 = 0.0;
            for (0..d_rel) |d| {
                const v = @as(f64, rel_raw[r_off + d]) * @as(f64, rel_scale[rs_off + d]);
                r_vec[d] = v;
                r_sq += v * v;
            }
            const rm = @min(1.0, rlc / (@sqrt(r_sq) + 1.0e-6)) * tau;
            for (0..d_rel) |d| r_vec[d] *= rm;

            var m_max: f64 = sinks[t * num_heads + qh];
            var l_sum: f64 = 1.0;
            @memset(o_vec, 0.0);
            for (lo..t + 1) |p| {
                const kv_off = (p * num_kv_heads + kh) * head_dim;
                var dot_qk: f64 = 0.0;
                for (0..head_dim) |d| dot_qk += q_vec[d] * @as(f64, k_prep[kv_off + d]);
                var score = dot_qk * attn_scale;
                const dist = t - p;
                if (dist < rel_extent) {
                    var rb: f64 = 0.0;
                    for (0..d_rel) |d| rb += r_vec[d] * @as(f64, rel_proj_t[dist * d_rel + d]);
                    score += rb;
                }
                const new_m = @max(m_max, score);
                const alpha = @exp(m_max - new_m);
                const pv = @exp(score - new_m);
                l_sum = l_sum * alpha + pv;
                for (0..head_dim) |d| {
                    o_vec[d] = o_vec[d] * alpha + pv * @as(f64, v_prep[kv_off + d]);
                }
                m_max = new_m;
            }
            const inv_l = 1.0 / l_sum;
            for (0..head_dim) |d| {
                const g = sigmoidF64(gate_raw[q_off + d]);
                out[q_off + d] = @floatCast((o_vec[d] * inv_l) * g);
            }
        }
    }
}

/// Softcapped SwiGLU activation: `(g_cap * tanh(g/g_cap)) * sigmoid(g) * (u_cap * tanh(u/u_cap))`.
pub fn softcappedSwiGlu(gate: f64, up: f64, gate_cap: f64, up_cap: f64) f64 {
    const tg = std.math.tanh(gate / gate_cap);
    const tu = std.math.tanh(up / up_cap);
    const sg = sigmoidF64(gate);
    return (gate_cap * tg) * sg * (up_cap * tu);
}

/// Forward + exact analytic backward for Inkling-2 softcapped SwiGLU.
/// Uses L1-resident Accelerate `vvtanhf`/`vvexpf` on macOS (portable f64 fallback elsewhere).
pub fn softcappedSwiGluBackward(
    gate: []const f32,
    up: []const f32,
    grad_out: []const f32,
    grad_gate: []f32,
    grad_up: []f32,
    gate_cap: f32,
    up_cap: f32,
) void {
    std.debug.assert(gate.len == up.len and gate.len == grad_out.len and
        gate.len == grad_gate.len and gate.len == grad_up.len);
    if (comptime use_vforce) {
        const CHUNK: usize = 1024;
        var tg_b: [CHUNK]f32 = undefined;
        var tu_b: [CHUNK]f32 = undefined;
        var eg_b: [CHUNK]f32 = undefined;
        const inv_gc: f32 = 1.0 / gate_cap;
        const inv_uc: f32 = 1.0 / up_cap;
        var idx0: usize = 0;
        while (idx0 < gate.len) : (idx0 += CHUNK) {
            const n = @min(CHUNK, gate.len - idx0);
            for (0..n) |k| {
                const g = gate[idx0 + k];
                tg_b[k] = g * inv_gc;
                tu_b[k] = up[idx0 + k] * inv_uc;
                eg_b[k] = std.math.clamp(-g, -88.0, 88.0);
            }
            const nc: c_int = @intCast(n);
            vvtanhf(&tg_b, &tg_b, &nc);
            vvtanhf(&tu_b, &tu_b, &nc);
            vvexpf(&eg_b, &eg_b, &nc);
            for (0..n) |k| {
                const tg = tg_b[k];
                const tu = tu_b[k];
                const sg = 1.0 / (1.0 + eg_b[k]);
                const cg = gate_cap * tg;
                const cu = up_cap * tu;
                const go = grad_out[idx0 + k];
                const dg_act = (1.0 - tg * tg) * sg + cg * sg * (1.0 - sg);
                const du_act = 1.0 - tu * tu;
                grad_gate[idx0 + k] = go * dg_act * cu;
                grad_up[idx0 + k] = go * cg * sg * du_act;
            }
        }
        return;
    }
    const gc: f64 = gate_cap;
    const uc: f64 = up_cap;
    for (0..gate.len) |i| {
        const g: f64 = gate[i];
        const u: f64 = up[i];
        const go: f64 = grad_out[i];
        const tg = std.math.tanh(g / gc);
        const tu = std.math.tanh(u / uc);
        const sg = sigmoidF64(g);
        const cg = gc * tg;
        const cu = uc * tu;
        const dg_act = (1.0 - tg * tg) * sg + cg * sg * (1.0 - sg);
        const du_act = 1.0 - tu * tu;
        grad_gate[i] = @floatCast(go * dg_act * cu);
        grad_up[i] = @floatCast(go * cg * sg * du_act);
    }
}

/// Softcapped SwiGLU forward on interleaved `[m, 2 * inter]` rows (`[gate; up]` layout).
/// Uses L1-resident Accelerate `vvtanhf`/`vvexpf` on macOS (portable f64 fallback elsewhere).
pub fn softcappedSwiGluForwardSplit(
    gate_up: []const f32, // [m, 2 * inter], first half gate, second half up
    out: []f32, // [m, inter]
    m: usize,
    inter: usize,
    gate_cap: f32,
    up_cap: f32,
) void {
    if (comptime use_vforce) {
        const CHUNK: usize = 1024;
        var tg_b: [CHUNK]f32 = undefined;
        var tu_b: [CHUNK]f32 = undefined;
        var eg_b: [CHUNK]f32 = undefined;
        const inv_gc: f32 = 1.0 / gate_cap;
        const inv_uc: f32 = 1.0 / up_cap;
        for (0..m) |t| {
            const g = gate_up[t * 2 * inter ..][0..inter];
            const u = gate_up[t * 2 * inter + inter ..][0..inter];
            const dst = out[t * inter ..][0..inter];
            var j0: usize = 0;
            while (j0 < inter) : (j0 += CHUNK) {
                const n = @min(CHUNK, inter - j0);
                for (0..n) |k| {
                    const gv = g[j0 + k];
                    tg_b[k] = gv * inv_gc;
                    tu_b[k] = u[j0 + k] * inv_uc;
                    eg_b[k] = std.math.clamp(-gv, -88.0, 88.0);
                }
                const nc: c_int = @intCast(n);
                vvtanhf(&tg_b, &tg_b, &nc);
                vvtanhf(&tu_b, &tu_b, &nc);
                vvexpf(&eg_b, &eg_b, &nc);
                for (0..n) |k| {
                    const sg = 1.0 / (1.0 + eg_b[k]);
                    dst[j0 + k] = (gate_cap * tg_b[k]) * sg * (up_cap * tu_b[k]);
                }
            }
        }
        return;
    }
    const gc: f64 = gate_cap;
    const uc: f64 = up_cap;
    for (0..m) |t| {
        const g = gate_up[t * 2 * inter ..][0..inter];
        const u = gate_up[t * 2 * inter + inter ..][0..inter];
        const dst = out[t * inter ..][0..inter];
        for (0..inter) |j| {
            dst[j] = @floatCast(softcappedSwiGlu(g[j], u[j], gc, uc));
        }
    }
}

/// Fused scaled softcapped SwiGLU forward for cached `w13` `gu_raw` (+ optional additive outlier term):
/// computes `gv = gr * rs_g + ot_g`, `uv = ur * rs_u + ot_u`, then `(gc * tanh(gv/gc)) * sig(gv) * (uc * tanh(uv/uc))`.
pub fn softcappedSwiGluFwdScaledRow(
    gr: []const f32,
    ur: []const f32,
    ot_g: ?[]const f32,
    ot_u: ?[]const f32,
    rs_g: []const f32,
    rs_u: []const f32,
    dst: []f32,
    gate_cap: f32,
    up_cap: f32,
) void {
    const n_tot = gr.len;
    if (comptime use_vforce) {
        const CHUNK: usize = 1024;
        var tg_b: [CHUNK]f32 = undefined;
        var tu_b: [CHUNK]f32 = undefined;
        var eg_b: [CHUNK]f32 = undefined;
        const inv_gc: f32 = 1.0 / gate_cap;
        const inv_uc: f32 = 1.0 / up_cap;
        var j0: usize = 0;
        while (j0 < n_tot) : (j0 += CHUNK) {
            const n = @min(CHUNK, n_tot - j0);
            for (0..n) |k| {
                const idx = j0 + k;
                const gv = gr[idx] * rs_g[idx] + if (ot_g) |og| og[idx] else 0.0;
                const uv = ur[idx] * rs_u[idx] + if (ot_u) |ou| ou[idx] else 0.0;
                tg_b[k] = gv * inv_gc;
                tu_b[k] = uv * inv_uc;
                eg_b[k] = std.math.clamp(-gv, -88.0, 88.0);
            }
            const nc: c_int = @intCast(n);
            vvtanhf(&tg_b, &tg_b, &nc);
            vvtanhf(&tu_b, &tu_b, &nc);
            vvexpf(&eg_b, &eg_b, &nc);
            for (0..n) |k| {
                const sg = 1.0 / (1.0 + eg_b[k]);
                dst[j0 + k] = (gate_cap * tg_b[k]) * sg * (up_cap * tu_b[k]);
            }
        }
        return;
    }
    const gc: f64 = gate_cap;
    const uc: f64 = up_cap;
    for (0..n_tot) |j| {
        const gv: f64 = @as(f64, gr[j]) * @as(f64, rs_g[j]) + if (ot_g) |og| @as(f64, og[j]) else 0.0;
        const uv: f64 = @as(f64, ur[j]) * @as(f64, rs_u[j]) + if (ot_u) |ou| @as(f64, ou[j]) else 0.0;
        dst[j] = @floatCast(softcappedSwiGlu(gv, uv, gc, uc));
    }
}

/// Fused scaled softcapped SwiGLU backward + `f64` `w13.grad_row_scale` accumulation
/// (`acc_g[j] += dg * gr[j]`, `acc_u[j] += du * ur[j]`) with zero intermediate `d_gu` buffer.
pub fn softcappedSwiGluBwdAccumScaledRow(
    gr: []const f32,
    ur: []const f32,
    ot_g: ?[]const f32,
    ot_u: ?[]const f32,
    rs_g: []const f32,
    rs_u: []const f32,
    gm: []const f32,
    acc_g: []f64,
    acc_u: []f64,
    gate_cap: f32,
    up_cap: f32,
) void {
    const n_tot = gr.len;
    if (comptime use_vforce) {
        const CHUNK: usize = 1024;
        var tg_b: [CHUNK]f32 = undefined;
        var tu_b: [CHUNK]f32 = undefined;
        var eg_b: [CHUNK]f32 = undefined;
        const inv_gc: f32 = 1.0 / gate_cap;
        const inv_uc: f32 = 1.0 / up_cap;
        var j0: usize = 0;
        while (j0 < n_tot) : (j0 += CHUNK) {
            const n = @min(CHUNK, n_tot - j0);
            for (0..n) |k| {
                const idx = j0 + k;
                const gv = gr[idx] * rs_g[idx] + if (ot_g) |og| og[idx] else 0.0;
                const uv = ur[idx] * rs_u[idx] + if (ot_u) |ou| ou[idx] else 0.0;
                tg_b[k] = gv * inv_gc;
                tu_b[k] = uv * inv_uc;
                eg_b[k] = std.math.clamp(-gv, -88.0, 88.0);
            }
            const nc: c_int = @intCast(n);
            vvtanhf(&tg_b, &tg_b, &nc);
            vvtanhf(&tu_b, &tu_b, &nc);
            vvexpf(&eg_b, &eg_b, &nc);
            for (0..n) |k| {
                const idx = j0 + k;
                const tg = tg_b[k];
                const tu = tu_b[k];
                const sg = 1.0 / (1.0 + eg_b[k]);
                const cg = gate_cap * tg;
                const cu = up_cap * tu;
                const go = gm[idx];
                const dg_act = (1.0 - tg * tg) * sg + cg * sg * (1.0 - sg);
                const du_act = 1.0 - tu * tu;
                acc_g[idx] += @as(f64, go * dg_act * cu) * @as(f64, gr[idx]);
                acc_u[idx] += @as(f64, go * cg * sg * du_act) * @as(f64, ur[idx]);
            }
        }
        return;
    }
    const gc: f64 = gate_cap;
    const uc: f64 = up_cap;
    for (0..n_tot) |j| {
        const gv: f64 = @as(f64, gr[j]) * @as(f64, rs_g[j]) + if (ot_g) |og| @as(f64, og[j]) else 0.0;
        const uv: f64 = @as(f64, ur[j]) * @as(f64, rs_u[j]) + if (ot_u) |ou| @as(f64, ou[j]) else 0.0;
        const go: f64 = gm[j];
        const tg = std.math.tanh(gv / gc);
        const tu = std.math.tanh(uv / uc);
        const sg = sigmoidF64(gv);
        const cg = gc * tg;
        const cu = uc * tu;
        const dg_act = (1.0 - tg * tg) * sg + cg * sg * (1.0 - sg);
        const du_act = 1.0 - tu * tu;
        acc_g[j] += (go * dg_act * cu) * @as(f64, gr[j]);
        acc_u[j] += (go * cg * sg * du_act) * @as(f64, ur[j]);
    }
}

/// Sigmoid + `e_score_correction_bias` top-k router scaled by `route_scale` (`8.0`),
/// matching `hix2/src/model/inkling2/layer0.zig:evalRouterTopK8F64`.
pub fn sigmoidRouterTopk(
    allocator: Allocator,
    x: []const f32,
    w_router: []const f32,
    bias: []const f32,
    out_ids: []u16,
    out_wts: []f32,
    m: usize,
    hidden: usize,
    n_experts: usize,
    top_k: usize,
    route_scale: f32,
) !void {
    const logits = try allocator.alloc(f32, m * n_experts);
    defer allocator.free(logits);
    const scores = try allocator.alloc(f64, n_experts);
    defer allocator.free(scores);
    const used = try allocator.alloc(bool, n_experts);
    defer allocator.free(used);

    matmulNt(x, w_router, logits, m, n_experts, hidden);
    const rs: f64 = route_scale;
    for (0..m) |t| {
        const lr = logits[t * n_experts ..][0..n_experts];
        for (0..n_experts) |e| {
            scores[e] = sigmoidF64(lr[e]);
            used[e] = false;
        }
        var sum_w: f64 = 0.0;
        for (0..top_k) |kk| {
            var bv: f64 = -std.math.inf(f64);
            var bi: usize = 0;
            for (0..n_experts) |e| {
                if (used[e]) continue;
                const v = scores[e] + @as(f64, bias[e]);
                if (v > bv) {
                    bv = v;
                    bi = e;
                }
            }
            used[bi] = true;
            out_ids[t * top_k + kk] = @intCast(bi);
            out_wts[t * top_k + kk] = @floatCast(scores[bi]);
            sum_w += scores[bi];
        }
        const inv = rs / (sum_w + 1.0e-20);
        for (0..top_k) |kk| {
            out_wts[t * top_k + kk] = @floatCast(@as(f64, out_wts[t * top_k + kk]) * inv);
        }
    }
}

/// Applies final logit softcapping (`cap * tanh(x / cap)`) in place.
pub fn applyLogitSoftcapInplace(logits: []f32, cap: f32) void {
    const c: f64 = cap;
    const inv_c: f64 = 1.0 / c;
    for (logits) |*v| v.* = @floatCast(c * std.math.tanh(@as(f64, v.*) * inv_c));
}

test "softcappedSwiGluBackward matches finite differences and router sums to route_scale" {
    var rng = common.TestRng{};
    const n = 16;
    var gate: [n]f32 = undefined;
    var up: [n]f32 = undefined;
    var go: [n]f32 = undefined;
    var gg: [n]f32 = undefined;
    var gu: [n]f32 = undefined;
    rng.fill(&gate, -3.5, 3.5);
    rng.fill(&up, -8.0, 8.0);
    rng.fill(&go, -1.0, 1.0);

    softcappedSwiGluBackward(&gate, &up, &go, &gg, &gu, 4.0, 25.0);
    const eps: f64 = 1e-4;
    for (0..n) |i| {
        const lpg = softcappedSwiGlu(@as(f64, gate[i]) + eps, up[i], 4.0, 25.0) * go[i];
        const lmg = softcappedSwiGlu(@as(f64, gate[i]) - eps, up[i], 4.0, 25.0) * go[i];
        const fd_g = (lpg - lmg) / (2.0 * eps);
        try std.testing.expectApproxEqAbs(fd_g, @as(f64, gg[i]), 5e-4);

        const lpu = softcappedSwiGlu(gate[i], @as(f64, up[i]) + eps, 4.0, 25.0) * go[i];
        const lmu = softcappedSwiGlu(gate[i], @as(f64, up[i]) - eps, 4.0, 25.0) * go[i];
        const fd_u = (lpu - lmu) / (2.0 * eps);
        try std.testing.expectApproxEqAbs(fd_u, @as(f64, gu[i]), 5e-4);
    }

    // Router weights must sum strictly to route_scale (8.0) and respect bias ordering.
    const x = [_]f32{ 0.2, -0.4, 0.7, 0.1 };
    const w = [_]f32{
        0.1, 0.2, 0.3, 0.4,
        0.0, 0.0, 0.0, 0.0,
        -0.5, -0.5, -0.5, -0.5,
        0.3, -0.1, 0.2, 0.0,
    };
    const bias = [_]f32{ 0.0, 2.0, 0.0, 0.0 };
    var ids: [2]u16 = undefined;
    var wts: [2]f32 = undefined;
    try sigmoidRouterTopk(std.testing.allocator, &x, &w, &bias, &ids, &wts, 1, 4, 4, 2, 8.0);
    try std.testing.expectEqual(@as(u16, 1), ids[0]); // boosted by bias=2.0
    try std.testing.expectApproxEqAbs(@as(f32, 8.0), wts[0] + wts[1], 1e-4);

    // Final logit softcap bounds strictly inside (-30, 30).
    var logits = [_]f32{ -1000.0, 0.0, 1000.0 };
    applyLogitSoftcapInplace(&logits, 30.0);
    try std.testing.expectApproxEqAbs(@as(f32, -30.0), logits[0], 1e-3);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), logits[1], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 30.0), logits[2], 1e-3);
}

test "relAttnForward tiled BLAS matches scalar f64 reference (sliding and full)" {
    const alloc = std.testing.allocator;
    var rng = common.TestRng{};
    const m: usize = 300; // > q_blk=256 to exercise multi-tile sliding + causal boundaries
    const nh: usize = 4;
    const nkv: usize = 2;
    const hd: usize = 16;
    const d_rel: usize = 8;
    const rel_ext: usize = 48;

    const q_raw = try alloc.alloc(f32, m * nh * hd);
    defer alloc.free(q_raw);
    const k_conv = try alloc.alloc(f32, m * nkv * hd);
    defer alloc.free(k_conv);
    const v_conv = try alloc.alloc(f32, m * nkv * hd);
    defer alloc.free(v_conv);
    const q_scale = try alloc.alloc(f32, nh * hd);
    defer alloc.free(q_scale);
    const rel_raw = try alloc.alloc(f32, m * nh * d_rel);
    defer alloc.free(rel_raw);
    const rel_scale = try alloc.alloc(f32, nh * d_rel);
    defer alloc.free(rel_scale);
    const rel_proj_t = try alloc.alloc(f32, rel_ext * d_rel);
    defer alloc.free(rel_proj_t);
    const sinks = try alloc.alloc(f32, m * nh);
    defer alloc.free(sinks);
    const gate_raw = try alloc.alloc(f32, m * nh * hd);
    defer alloc.free(gate_raw);
    const out_fast = try alloc.alloc(f32, m * nh * hd);
    defer alloc.free(out_fast);
    const out_ref = try alloc.alloc(f32, m * nh * hd);
    defer alloc.free(out_ref);

    rng.fill(q_raw, -1.5, 1.5);
    rng.fill(k_conv, -1.5, 1.5);
    rng.fill(v_conv, -1.5, 1.5);
    rng.fill(q_scale, 0.5, 1.5);
    rng.fill(rel_raw, -1.0, 1.0);
    rng.fill(rel_scale, 0.5, 1.5);
    rng.fill(rel_proj_t, -0.5, 0.5);
    rng.fill(sinks, -2.0, 1.0);
    rng.fill(gate_raw, -2.0, 2.0);

    for ([_]usize{ 32, 0 }) |win| {
        try relAttnForward(alloc, q_raw, k_conv, v_conv, q_scale, rel_raw, rel_scale, rel_proj_t, sinks, gate_raw, out_fast, m, nh, nkv, hd, d_rel, rel_ext, win, 4.0, 2.0, 0.1, 64.0, 1e-6);
        try relAttnForwardScalarRef(alloc, q_raw, k_conv, v_conv, q_scale, rel_raw, rel_scale, rel_proj_t, sinks, gate_raw, out_ref, m, nh, nkv, hd, d_rel, rel_ext, win, 4.0, 2.0, 0.1, 64.0, 1e-6);
        for (0..out_fast.len) |i| {
            try std.testing.expectApproxEqAbs(out_ref[i], out_fast[i], 1e-4);
        }
    }
}
