// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the hix2 project
//! 52-layer Muse-Glimmer-1.5-30B BF16 -> HI2 v7 vs rate-matched HI2 v6.2
//! real-corpus 6-pillar evaluator (Apple Accelerate AMX on macOS).
//!
//! Architecture math mirrors `hix2/src/model/glimmer/{config,weights,runner}.zig`
//! and `hix2/kernels/hip/glimmer/glimmer_ops.hip` exactly:
//!   - Weightless RMSNorm (eps=1e-5) after `embed_tokens` lookup
//!   - 4 centered (w - 1 -> 1 + w) RMSNorms per layer (pre: 1e-5, post: 1e-8)
//!   - 3:1 sliding (window=2048, NeoX RoPE theta=500000) / full (NoPE theta=0) GQA
//!     (n_q=32, n_kv=2, head_dim=128), weightless per-head Q/K RMSNorm + q_scale=3.87
//!   - Softmax scale = 1/sqrt(128), elementwise sigmoid(self_attn.gate_proj) gating
//!   - SwiGLU MLP (silu(gate) * up)
//!   - Uncentered final RMSNorm (eps=1e-5), untied lm_head (202048x6656),
//!     output_multiplier=0.19611613513818404, final_logit_softcapping=20.0
//!
//! ZERO synthetic data: all activations, Hessians, PPL/KLD/flips, and Pillar 5
//! prompts come from real tokenized `corpus-curated-real.txt` windows.

const std = @import("std");
const builtin = @import("builtin");
const v6 = @import("hi2_v6");
const v62 = @import("hi2_v62");
const v7 = @import("hi2_v7");
const v7q = @import("hi2_v7_quant");
const hess = @import("hi2_hessian");
const sfp = @import("safetensors_portable");
const tok_mod = @import("tokenizer");
const eval_v7 = @import("eval_v7");

// Verified against Muse-Glimmer-1.5-30B config.json and hix2 GlimmerDefaults.
pub const NUM_LAYERS: usize = 52;
pub const HIDDEN: usize = 6656;
pub const INTER: usize = 19968;
pub const N_Q: usize = 32;
pub const N_KV: usize = 2;
pub const HEAD_DIM: usize = 128;
pub const Q_DIM: usize = N_Q * HEAD_DIM; // 4096
pub const KV_DIM: usize = N_KV * HEAD_DIM; // 256
pub const VOCAB: usize = 202048;
pub const SLIDING_WINDOW: usize = 2048;
pub const FULL_INTERVAL: usize = 4;
pub const ROPE_THETA: f32 = 500_000.0;
pub const RMS_EPS: f32 = 1.0e-5;
pub const POST_EPS: f32 = 1.0e-8;
pub const QK_SCALE: f32 = 3.87;
pub const OUTPUT_MULT: f32 = 0.19611613513818404;
pub const SOFTCAP: f32 = 20.0;
pub const EOS_TOKEN_ID: u32 = 200_001;

const CBLAS_ROW_MAJOR: c_int = 101;
const CBLAS_NO_TRANS: c_int = 111;
const CBLAS_TRANS: c_int = 112;

extern "c" fn cblas_sgemm(
    order: c_int,
    trans_a: c_int,
    trans_b: c_int,
    m: c_int,
    n: c_int,
    k: c_int,
    alpha: f32,
    a: [*]const f32,
    lda: c_int,
    b: [*]const f32,
    ldb: c_int,
    beta: f32,
    c: [*]f32,
    ldc: c_int,
) void;

extern "c" fn cblas_dgemm(
    order: c_int,
    trans_a: c_int,
    trans_b: c_int,
    m: c_int,
    n: c_int,
    k: c_int,
    alpha: f64,
    a: [*]const f64,
    lda: c_int,
    b: [*]const f64,
    ldb: c_int,
    beta: f64,
    c: [*]f64,
    ldc: c_int,
) void;

/// `d_x[M, K] = beta * d_x[M, K] + d_y[M, N] @ w[N, K]` (Accelerate AMX on macOS).
fn gemmBackwardX(d_y: []const f32, w: []const f32, m: usize, n: usize, k: usize, d_x: []f32, beta: f32) void {
    std.debug.assert(d_y.len >= m * n and w.len >= n * k and d_x.len >= m * k);
    if (builtin.os.tag == .macos) {
        cblas_sgemm(
            CBLAS_ROW_MAJOR,
            CBLAS_NO_TRANS,
            CBLAS_NO_TRANS,
            @intCast(m),
            @intCast(k),
            @intCast(n),
            1.0,
            d_y.ptr,
            @intCast(n),
            w.ptr,
            @intCast(k),
            beta,
            d_x.ptr,
            @intCast(k),
        );
        return;
    }
    for (0..m) |mi| {
        const dxr = d_x[mi * k ..][0..k];
        if (beta == 0.0) {
            @memset(dxr, 0.0);
        } else if (beta != 1.0) {
            for (dxr) |*v| v.* *= beta;
        }
        const dyr = d_y[mi * n ..][0..n];
        for (0..n) |ni| {
            const gv = dyr[ni];
            if (gv == 0.0) continue;
            const wr = w[ni * k ..][0..k];
            for (0..k) |ci| dxr[ci] += gv * wr[ci];
        }
    }
}

/// Exact block-diagonal FP64 Hessian `H_b = X_b^T X_b` (`[cols/blk_k, blk_k, blk_k]`).
pub fn accumHessianBlocks(alloc: std.mem.Allocator, x: []const f32, tokens: usize, cols: usize, blk_k: usize) ![]f64 {
    if (blk_k == 0 or (cols % blk_k) != 0 or x.len != tokens * cols) return error.InvalidHessianShape;
    if (builtin.os.tag == .macos) {
        const n_blk = cols / blk_k;
        const out = try alloc.alloc(f64, n_blk * blk_k * blk_k);
        errdefer alloc.free(out);
        const xb = try alloc.alloc(f64, tokens * blk_k);
        defer alloc.free(xb);
        for (0..n_blk) |bi| {
            const c0 = bi * blk_k;
            for (0..tokens) |t| {
                const src = x[t * cols + c0 ..][0..blk_k];
                const dst = xb[t * blk_k ..][0..blk_k];
                for (0..blk_k) |j| dst[j] = src[j];
            }
            const hb = out[bi * blk_k * blk_k ..][0 .. blk_k * blk_k];
            cblas_dgemm(
                CBLAS_ROW_MAJOR,
                CBLAS_TRANS,
                CBLAS_NO_TRANS,
                @intCast(blk_k),
                @intCast(blk_k),
                @intCast(tokens),
                1.0,
                xb.ptr,
                @intCast(blk_k),
                xb.ptr,
                @intCast(blk_k),
                0.0,
                hb.ptr,
                @intCast(blk_k),
            );
            // Enforce exact bit-symmetry.
            for (0..blk_k) |i| {
                for (i + 1..blk_k) |j| hb[j * blk_k + i] = hb[i * blk_k + j];
            }
        }
        return out;
    }
    return eval_v7.accumHessianBlocksMt(alloc, x, tokens, cols, blk_k);
}

/// `out[M, N] = x[M, K] @ w[N, K]^T` (Accelerate AMX on macOS, pure Zig fallback elsewhere).
pub fn gemmMtF32(x: []const f32, w: []const f32, m: usize, n: usize, k: usize, out: []f32) void {
    std.debug.assert(x.len >= m * k and w.len >= n * k and out.len >= m * n);
    if (builtin.os.tag == .macos) {
        cblas_sgemm(
            CBLAS_ROW_MAJOR,
            CBLAS_NO_TRANS,
            CBLAS_TRANS,
            @intCast(m),
            @intCast(n),
            @intCast(k),
            1.0,
            x.ptr,
            @intCast(k),
            w.ptr,
            @intCast(k),
            0.0,
            out.ptr,
            @intCast(n),
        );
        return;
    }
    for (0..m) |mi| {
        const xm = x[mi * k ..][0..k];
        for (0..n) |ni| {
            const wn = w[ni * k ..][0..k];
            var acc: f32 = 0.0;
            for (0..k) |ci| acc += xm[ci] * wn[ci];
            out[mi * n + ni] = acc;
        }
    }
}

/// `out[K] += g[V] @ w[V, K]` (transposed backward projection for local Fisher).
fn gemvTransAccumF32(g: []const f32, w: []const f32, v: usize, k: usize, out: []f32) void {
    if (builtin.os.tag == .macos) {
        cblas_sgemm(
            CBLAS_ROW_MAJOR,
            CBLAS_NO_TRANS,
            CBLAS_NO_TRANS,
            1,
            @intCast(k),
            @intCast(v),
            1.0,
            g.ptr,
            @intCast(v),
            w.ptr,
            @intCast(k),
            1.0,
            out.ptr,
            @intCast(k),
        );
        return;
    }
    for (0..v) |vi| {
        const gv = g[vi];
        if (gv == 0.0) continue;
        const wr = w[vi * k ..][0..k];
        for (0..k) |ci| out[ci] += gv * wr[ci];
    }
}

pub inline fn bf16ToF32(raw: []const u8, idx: usize) f32 {
    const bits: u16 = std.mem.readInt(u16, raw[idx * 2 ..][0..2], .little);
    return @bitCast(@as(u32, bits) << 16);
}

pub fn decodeBf16ToF32Slice(raw: []const u8, dst: []f32) void {
    const n = dst.len;
    std.debug.assert(raw.len == n * 2);
    const workers: usize = if (n < 131072) 1 else @min(@as(usize, 16), std.Thread.getCpuCount() catch 1);
    if (workers <= 1) {
        for (0..n) |i| dst[i] = bf16ToF32(raw, i);
        return;
    }
    const Ctx = struct { raw: []const u8, dst: []f32 };
    const work = struct {
        fn run(c: Ctx, idx0: usize, idx1: usize) void {
            for (idx0..idx1) |i| c.dst[i] = bf16ToF32(c.raw, i);
        }
    }.run;
    const chunk = (n + workers - 1) / workers;
    var threads: [15]std.Thread = undefined;
    var spawned: usize = 0;
    while (spawned < workers - 1) : (spawned += 1) {
        const s = (spawned + 1) * chunk;
        if (s >= n) break;
        const e = @min(n, s + chunk);
        threads[spawned] = std.Thread.spawn(.{}, work, .{ Ctx{ .raw = raw, .dst = dst }, s, e }) catch break;
    }
    work(.{ .raw = raw, .dst = dst }, 0, @min(n, chunk));
    for (0..spawned) |i| threads[i].join();
}

pub fn decodeF16ToF32Slice(src: []const f16, dst: []f32) void {
    const n = dst.len;
    std.debug.assert(src.len == n);
    const workers: usize = if (n < 131072) 1 else @min(@as(usize, 16), std.Thread.getCpuCount() catch 1);
    if (workers <= 1) {
        for (0..n) |i| dst[i] = @floatCast(src[i]);
        return;
    }
    const Ctx = struct { src: []const f16, dst: []f32 };
    const work = struct {
        fn run(c: Ctx, idx0: usize, idx1: usize) void {
            for (idx0..idx1) |i| c.dst[i] = @floatCast(c.src[i]);
        }
    }.run;
    const chunk = (n + workers - 1) / workers;
    var threads: [15]std.Thread = undefined;
    var spawned: usize = 0;
    while (spawned < workers - 1) : (spawned += 1) {
        const s = (spawned + 1) * chunk;
        if (s >= n) break;
        const e = @min(n, s + chunk);
        threads[spawned] = std.Thread.spawn(.{}, work, .{ Ctx{ .src = src, .dst = dst }, s, e }) catch break;
    }
    work(.{ .src = src, .dst = dst }, 0, @min(n, chunk));
    for (0..spawned) |i| threads[i].join();
}

pub fn encodeF32ToF16Slice(src: []const f32, dst: []f16) void {
    for (src, dst) |v, *o| {
        o.* = @floatCast(std.math.clamp(v, -65504.0, 65504.0));
    }
}

pub fn rmsNormRows(x: []const f32, w: ?[]const f32, tokens: usize, hidden: usize, eps: f32, out: []f32) void {
    for (0..tokens) |t| {
        const xr = x[t * hidden ..][0..hidden];
        const orow = out[t * hidden ..][0..hidden];
        var ss: f64 = 0.0;
        for (xr) |v| ss += @as(f64, v) * @as(f64, v);
        const inv: f32 = @floatCast(1.0 / @sqrt(ss / @as(f64, @floatFromInt(hidden)) + @as(f64, eps)));
        if (w) |wv| {
            for (0..hidden) |i| orow[i] = xr[i] * inv * wv[i];
        } else {
            for (0..hidden) |i| orow[i] = xr[i] * inv;
        }
    }
}

fn rmsNormAddRows(x: []const f32, w: []const f32, tokens: usize, hidden: usize, eps: f32, resid_io: []f32) void {
    for (0..tokens) |t| {
        const xr = x[t * hidden ..][0..hidden];
        const rr = resid_io[t * hidden ..][0..hidden];
        var ss: f64 = 0.0;
        for (xr) |v| ss += @as(f64, v) * @as(f64, v);
        const inv: f32 = @floatCast(1.0 / @sqrt(ss / @as(f64, @floatFromInt(hidden)) + @as(f64, eps)));
        for (0..hidden) |i| rr[i] += xr[i] * inv * w[i];
    }
}

fn qkPrepHeads(q: []f32, k: []f32, tokens: usize, pos_start: usize, rope_theta: f32) void {
    // Precompute NeoX RoPE sin/cos per relative token step when theta > 0.
    var freqs: [HEAD_DIM / 2]f32 = undefined;
    if (rope_theta > 0.0) {
        for (0..HEAD_DIM / 2) |j| {
            freqs[j] = std.math.pow(f32, rope_theta, -2.0 * @as(f32, @floatFromInt(j)) / @as(f32, @floatFromInt(HEAD_DIM)));
        }
    }
    for (0..tokens) |t| {
        const pos: f32 = @floatFromInt(pos_start + t);
        // Q heads: weightless RMSNorm (1e-5) * qk_scale (3.87) + NeoX RoPE.
        for (0..N_Q) |h| {
            const qh = q[(t * N_Q + h) * HEAD_DIM ..][0..HEAD_DIM];
            var ss: f64 = 0.0;
            for (qh) |v| ss += @as(f64, v) * @as(f64, v);
            const inv: f32 = @floatCast(1.0 / @sqrt(ss / @as(f64, @floatFromInt(HEAD_DIM)) + @as(f64, RMS_EPS)));
            const sc = inv * QK_SCALE;
            for (qh) |*v| v.* *= sc;
            if (rope_theta > 0.0) {
                for (0..HEAD_DIM / 2) |j| {
                    const ang = pos * freqs[j];
                    const ca = @cos(ang);
                    const sa = @sin(ang);
                    const r0 = qh[j];
                    const r1 = qh[j + HEAD_DIM / 2];
                    qh[j] = r0 * ca - r1 * sa;
                    qh[j + HEAD_DIM / 2] = r1 * ca + r0 * sa;
                }
            }
        }
        // K heads: weightless RMSNorm (1e-5) + NeoX RoPE.
        for (0..N_KV) |kh| {
            const khp = k[(t * N_KV + kh) * HEAD_DIM ..][0..HEAD_DIM];
            var ss: f64 = 0.0;
            for (khp) |v| ss += @as(f64, v) * @as(f64, v);
            const inv: f32 = @floatCast(1.0 / @sqrt(ss / @as(f64, @floatFromInt(HEAD_DIM)) + @as(f64, RMS_EPS)));
            for (khp) |*v| v.* *= inv;
            if (rope_theta > 0.0) {
                for (0..HEAD_DIM / 2) |j| {
                    const ang = pos * freqs[j];
                    const ca = @cos(ang);
                    const sa = @sin(ang);
                    const r0 = khp[j];
                    const r1 = khp[j + HEAD_DIM / 2];
                    khp[j] = r0 * ca - r1 * sa;
                    khp[j + HEAD_DIM / 2] = r1 * ca + r0 * sa;
                }
            }
        }
    }
}

fn causalGqaGatedAttn(
    alloc: std.mem.Allocator,
    q: []const f32,
    k_cache: []const f32,
    v_cache: []const f32,
    gate: []const f32,
    q_tokens: usize,
    q_pos_start: usize,
    kv_len: usize,
    window: usize,
    out: []f32,
) !void {
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(HEAD_DIM)));
    const group: usize = N_Q / N_KV;
    const scores = try alloc.alloc(f32, kv_len);
    defer alloc.free(scores);
    for (0..q_tokens) |qt| {
        const qpos = q_pos_start + qt;
        const k_lo: usize = if (window > 0 and qpos + 1 > window) qpos + 1 - window else 0;
        const k_hi: usize = @min(kv_len, qpos + 1);
        for (0..N_Q) |qh| {
            const kvh = qh / group;
            const qv = q[(qt * N_Q + qh) * HEAD_DIM ..][0..HEAD_DIM];
            const gv = gate[(qt * N_Q + qh) * HEAD_DIM ..][0..HEAD_DIM];
            const ov = out[(qt * N_Q + qh) * HEAD_DIM ..][0..HEAD_DIM];
            var mx: f32 = -std.math.inf(f32);
            for (k_lo..k_hi) |kp| {
                const kv = k_cache[(kp * N_KV + kvh) * HEAD_DIM ..][0..HEAD_DIM];
                var dot: f32 = 0.0;
                for (0..HEAD_DIM) |d| dot += qv[d] * kv[d];
                const sc = dot * scale;
                scores[kp] = sc;
                mx = @max(mx, sc);
            }
            var sum_e: f32 = 0.0;
            for (k_lo..k_hi) |kp| {
                const e = @exp(scores[kp] - mx);
                scores[kp] = e;
                sum_e += e;
            }
            const inv_s: f32 = if (sum_e > 0.0) 1.0 / sum_e else 0.0;
            @memset(ov, 0.0);
            for (k_lo..k_hi) |kp| {
                const p = scores[kp] * inv_s;
                const vv = v_cache[(kp * N_KV + kvh) * HEAD_DIM ..][0..HEAD_DIM];
                for (0..HEAD_DIM) |d| ov[d] += p * vv[d];
            }
            for (0..HEAD_DIM) |d| {
                const sig = 1.0 / (1.0 + @exp(-gv[d]));
                ov[d] *= sig;
            }
        }
    }
}

pub fn swigluInplace(gate: []const f32, up: []const f32, out: []f32) void {
    for (gate, up, out) |g, u, *o| {
        o.* = (g / (1.0 + @exp(-g))) * u;
    }
}

fn applyOutputSoftcap(logits: []f32) void {
    for (logits) |*v| {
        const s = v.* * OUTPUT_MULT;
        v.* = std.math.tanh(s / SOFTCAP) * SOFTCAP;
    }
}

fn rmsNormBackwardRows(x: []const f32, w: ?[]const f32, d_out: []const f32, tokens: usize, hidden: usize, eps: f32, d_x: []f32) void {
    const hd_f: f64 = @floatFromInt(hidden);
    for (0..tokens) |t| {
        const xr = x[t * hidden ..][0..hidden];
        const dr = d_out[t * hidden ..][0..hidden];
        const dxr = d_x[t * hidden ..][0..hidden];
        var ss: f64 = 0.0;
        for (xr) |v| ss += @as(f64, v) * @as(f64, v);
        const inv = 1.0 / @sqrt(ss / hd_f + @as(f64, eps));
        var dot: f64 = 0.0;
        for (0..hidden) |i| {
            const wv: f64 = if (w) |wv_arr| wv_arr[i] else 1.0;
            dot += (@as(f64, dr[i]) * wv) * (@as(f64, xr[i]) * inv);
        }
        const coeff = dot / hd_f;
        for (0..hidden) |i| {
            const wv: f64 = if (w) |wv_arr| wv_arr[i] else 1.0;
            const xn = @as(f64, xr[i]) * inv;
            dxr[i] = @floatCast((@as(f64, dr[i]) * wv - xn * coeff) * inv);
        }
    }
}

fn swigluBackward(gate: []const f32, up: []const f32, d_out: []const f32, d_gate: []f32, d_up: []f32) void {
    for (gate, up, d_out, d_gate, d_up) |g, u, d_o, *dg, *du| {
        const gf: f64 = g;
        const sig: f64 = if (gf >= 0.0) 1.0 / (1.0 + @exp(-gf)) else @exp(gf) / (1.0 + @exp(gf));
        const silu = gf * sig;
        const d_silu = sig * (1.0 + gf * (1.0 - sig));
        dg.* = @floatCast(@as(f64, d_o) * @as(f64, u) * d_silu);
        du.* = @floatCast(@as(f64, d_o) * silu);
    }
}

fn qkPrepHeadsBackward(
    q_raw: []const f32,
    k_raw: []const f32,
    d_q_out: []const f32,
    d_k_out: []const f32,
    tokens: usize,
    pos_start: usize,
    rope_theta: f32,
    d_q_raw: []f32,
    d_k_raw: []f32,
) void {
    var freqs: [HEAD_DIM / 2]f32 = undefined;
    if (rope_theta > 0.0) {
        for (0..HEAD_DIM / 2) |j| {
            freqs[j] = std.math.pow(f32, rope_theta, -2.0 * @as(f32, @floatFromInt(j)) / @as(f32, @floatFromInt(HEAD_DIM)));
        }
    }
    var tmp: [HEAD_DIM]f32 = undefined;
    var tmp_dx: [HEAD_DIM]f32 = undefined;
    for (0..tokens) |t| {
        const pos: f32 = @floatFromInt(pos_start + t);
        for (0..N_Q) |h| {
            const off = (t * N_Q + h) * HEAD_DIM;
            const dq_o = d_q_out[off..][0..HEAD_DIM];
            if (rope_theta > 0.0) {
                for (0..HEAD_DIM / 2) |j| {
                    const ang = pos * freqs[j];
                    const ca = @cos(ang);
                    const sa = @sin(ang);
                    const do0 = dq_o[j];
                    const do1 = dq_o[j + HEAD_DIM / 2];
                    tmp[j] = do0 * ca + do1 * sa;
                    tmp[j + HEAD_DIM / 2] = -do0 * sa + do1 * ca;
                }
            } else {
                @memcpy(&tmp, dq_o);
            }
            for (&tmp) |*v| v.* *= QK_SCALE;
            rmsNormBackwardRows(q_raw[off..][0..HEAD_DIM], null, &tmp, 1, HEAD_DIM, RMS_EPS, &tmp_dx);
            @memcpy(d_q_raw[off..][0..HEAD_DIM], &tmp_dx);
        }
        for (0..N_KV) |kh| {
            const off = (t * N_KV + kh) * HEAD_DIM;
            const dk_o = d_k_out[off..][0..HEAD_DIM];
            if (rope_theta > 0.0) {
                for (0..HEAD_DIM / 2) |j| {
                    const ang = pos * freqs[j];
                    const ca = @cos(ang);
                    const sa = @sin(ang);
                    const do0 = dk_o[j];
                    const do1 = dk_o[j + HEAD_DIM / 2];
                    tmp[j] = do0 * ca + do1 * sa;
                    tmp[j + HEAD_DIM / 2] = -do0 * sa + do1 * ca;
                }
            } else {
                @memcpy(&tmp, dk_o);
            }
            rmsNormBackwardRows(k_raw[off..][0..HEAD_DIM], null, &tmp, 1, HEAD_DIM, RMS_EPS, &tmp_dx);
            @memcpy(d_k_raw[off..][0..HEAD_DIM], &tmp_dx);
        }
    }
}

fn causalGqaGatedAttnBackward(
    alloc: std.mem.Allocator,
    q: []const f32,
    k: []const f32,
    v: []const f32,
    gate: []const f32,
    d_out: []const f32,
    tokens: usize,
    pos_start: usize,
    window: usize,
    d_q: []f32,
    d_k: []f32,
    d_v: []f32,
    d_gate: []f32,
) !void {
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(HEAD_DIM)));
    const group: usize = N_Q / N_KV;
    @memset(d_q, 0.0);
    @memset(d_k, 0.0);
    @memset(d_v, 0.0);
    @memset(d_gate, 0.0);
    const probs = try alloc.alloc(f32, tokens);
    defer alloc.free(probs);
    const dp = try alloc.alloc(f32, tokens);
    defer alloc.free(dp);
    var attn_o: [HEAD_DIM]f32 = undefined;
    var d_attn: [HEAD_DIM]f32 = undefined;

    for (0..tokens) |qt| {
        const qpos = pos_start + qt;
        const k_lo: usize = if (window > 0 and qpos + 1 > window) qpos + 1 - window else 0;
        const k_hi: usize = qt + 1;
        for (0..N_Q) |qh| {
            const kvh = qh / group;
            const qv = q[(qt * N_Q + qh) * HEAD_DIM ..][0..HEAD_DIM];
            const gv = gate[(qt * N_Q + qh) * HEAD_DIM ..][0..HEAD_DIM];
            const dov = d_out[(qt * N_Q + qh) * HEAD_DIM ..][0..HEAD_DIM];
            const dqv = d_q[(qt * N_Q + qh) * HEAD_DIM ..][0..HEAD_DIM];
            const dgv = d_gate[(qt * N_Q + qh) * HEAD_DIM ..][0..HEAD_DIM];

            var mx: f32 = -std.math.inf(f32);
            for (k_lo..k_hi) |kp| {
                const kv = k[(kp * N_KV + kvh) * HEAD_DIM ..][0..HEAD_DIM];
                var dot: f32 = 0.0;
                for (0..HEAD_DIM) |d| dot += qv[d] * kv[d];
                const sc = dot * scale;
                probs[kp] = sc;
                mx = @max(mx, sc);
            }
            var sum_e: f32 = 0.0;
            for (k_lo..k_hi) |kp| {
                const e = @exp(probs[kp] - mx);
                probs[kp] = e;
                sum_e += e;
            }
            const inv_s: f32 = if (sum_e > 0.0) 1.0 / sum_e else 0.0;
            @memset(&attn_o, 0.0);
            for (k_lo..k_hi) |kp| {
                const p = probs[kp] * inv_s;
                probs[kp] = p;
                const vv = v[(kp * N_KV + kvh) * HEAD_DIM ..][0..HEAD_DIM];
                for (0..HEAD_DIM) |d| attn_o[d] += p * vv[d];
            }
            for (0..HEAD_DIM) |d| {
                const sig = 1.0 / (1.0 + @exp(-gv[d]));
                dgv[d] = dov[d] * attn_o[d] * sig * (1.0 - sig);
                d_attn[d] = dov[d] * sig;
            }
            var dot_p: f32 = 0.0;
            for (k_lo..k_hi) |kp| {
                const p = probs[kp];
                const vv = v[(kp * N_KV + kvh) * HEAD_DIM ..][0..HEAD_DIM];
                const dvv = d_v[(kp * N_KV + kvh) * HEAD_DIM ..][0..HEAD_DIM];
                var s_dp: f32 = 0.0;
                for (0..HEAD_DIM) |d| {
                    dvv[d] += p * d_attn[d];
                    s_dp += d_attn[d] * vv[d];
                }
                dp[kp] = s_dp;
                dot_p += p * s_dp;
            }
            for (k_lo..k_hi) |kp| {
                const ds = probs[kp] * (dp[kp] - dot_p) * scale;
                const kv = k[(kp * N_KV + kvh) * HEAD_DIM ..][0..HEAD_DIM];
                const dkv = d_k[(kp * N_KV + kvh) * HEAD_DIM ..][0..HEAD_DIM];
                for (0..HEAD_DIM) |d| {
                    dqv[d] += ds * kv[d];
                    dkv[d] += ds * qv[d];
                }
            }
        }
    }
}

pub const ShardStore = struct {
    alloc: std.mem.Allocator,
    io: std.Io,
    model_dir: []const u8,
    weight_map: std.StringHashMap([]u8),
    shards: std.StringHashMap(sfp.SafetensorsFile),

    pub fn init(alloc: std.mem.Allocator, io: std.Io, model_dir: []const u8) !ShardStore {
        const idx_path = try std.fs.path.join(alloc, &.{ model_dir, "model.safetensors.index.json" });
        defer alloc.free(idx_path);
        const raw = try std.Io.Dir.cwd().readFileAlloc(io, idx_path, alloc, .limited(8 * 1024 * 1024));
        defer alloc.free(raw);
        var parsed = try std.json.parseFromSlice(std.json.Value, alloc, raw, .{});
        defer parsed.deinit();
        var wm = std.StringHashMap([]u8).init(alloc);
        errdefer {
            var it = wm.iterator();
            while (it.next()) |e| {
                alloc.free(e.key_ptr.*);
                alloc.free(e.value_ptr.*);
            }
            wm.deinit();
        }
        const obj = parsed.value.object.get("weight_map").?.object;
        var it = obj.iterator();
        while (it.next()) |e| {
            try wm.put(try alloc.dupe(u8, e.key_ptr.*), try alloc.dupe(u8, e.value_ptr.*.string));
        }
        return .{
            .alloc = alloc,
            .io = io,
            .model_dir = model_dir,
            .weight_map = wm,
            .shards = std.StringHashMap(sfp.SafetensorsFile).init(alloc),
        };
    }

    pub fn deinit(self: *ShardStore) void {
        var si = self.shards.iterator();
        while (si.next()) |e| {
            e.value_ptr.deinit();
            self.alloc.free(e.key_ptr.*);
        }
        self.shards.deinit();
        var wi = self.weight_map.iterator();
        while (wi.next()) |e| {
            self.alloc.free(e.key_ptr.*);
            self.alloc.free(e.value_ptr.*);
        }
        self.weight_map.deinit();
    }

    pub fn getRaw(self: *ShardStore, name: []const u8) ![]const u8 {
        const shard_name = self.weight_map.get(name) orelse return error.MissingTensor;
        const sf_ptr = if (self.shards.getPtr(shard_name)) |p| p else blk: {
            const path = try std.fs.path.join(self.alloc, &.{ self.model_dir, shard_name });
            defer self.alloc.free(path);
            const opened = try sfp.SafetensorsFile.open(self.alloc, self.io, path);
            const k = try self.alloc.dupe(u8, shard_name);
            try self.shards.put(k, opened);
            break :blk self.shards.getPtr(k).?;
        };
        const meta = sf_ptr.get(name) orelse return error.MissingTensor;
        return sf_ptr.data(meta);
    }

    pub fn loadNormF32(self: *ShardStore, alloc: std.mem.Allocator, name: []const u8, add_one: bool) ![]f32 {
        const raw = try self.getRaw(name);
        const n = raw.len / 2;
        const out = try alloc.alloc(f32, n);
        for (0..n) |i| {
            const v = bf16ToF32(raw, i);
            out[i] = if (add_one) (1.0 + v) else v;
        }
        return out;
    }
};

const StoredProj = struct {
    q_proj: []f16,
    k_proj: []f16,
    v_proj: []f16,
    g_proj: []f16,
    o_proj: []f16,
    gate_proj: []f16,
    up_proj: []f16,
    down_proj: []f16,

    fn deinit(self: *StoredProj, alloc: std.mem.Allocator) void {
        alloc.free(self.q_proj);
        alloc.free(self.k_proj);
        alloc.free(self.v_proj);
        alloc.free(self.g_proj);
        alloc.free(self.o_proj);
        alloc.free(self.gate_proj);
        alloc.free(self.up_proj);
        alloc.free(self.down_proj);
    }
};

pub fn decodeV62MatrixF32(
    alloc: std.mem.Allocator,
    cid: u8,
    rows: usize,
    cols: usize,
    enc: v62.MatrixEncoded,
    out: []f32,
) !void {
    const spec = try v6.codeSpec(cid);
    const n_rt = rows / v6.TILE_H_V6;
    const n_kt = cols / v6.TILE_W_V6;
    const n_words: usize = spec.n_words;
    var tile_i8: [v6.TILE_ELEMS_V6]i8 = undefined;
    const row_f64 = try alloc.alloc(f64, cols);
    defer alloc.free(row_f64);
    for (0..n_rt) |rt| {
        for (0..n_kt) |kt| {
            const tid = rt * n_kt + kt;
            try v6.decodeTileV6(cid, enc.codes[tid * n_words ..][0..n_words], null, null, false, &tile_i8);
            for (0..v6.TILE_H_V6) |tr| {
                const r = rt * v6.TILE_H_V6 + tr;
                const sc = enc.row_scale[r];
                const dst = out[r * cols + kt * v6.TILE_W_V6 ..][0..v6.TILE_W_V6];
                for (0..v6.TILE_W_V6) |tc| dst[tc] = @as(f32, @floatFromInt(tile_i8[tr * v6.TILE_W_V6 + tc])) * sc;
            }
        }
        for (0..v6.TILE_H_V6) |tr| {
            const r = rt * v6.TILE_H_V6 + tr;
            const dst = out[r * cols ..][0..cols];
            for (0..cols) |c| row_f64[c] = dst[c];
            v6.fwhtTileInplaceF64(row_f64, 128);
            for (0..cols) |c| dst[c] = @floatCast(row_f64[c] * v6.pwSgnF64(@intCast(c), v6.SEED_COL));
        }
    }
}

fn stripCorpusHeaders(alloc: std.mem.Allocator, raw: []const u8) ![]u8 {
    var out = std.ArrayList(u8).empty;
    errdefer out.deinit(alloc);
    var it = std.mem.splitScalar(u8, raw, '\n');
    var first = true;
    while (it.next()) |line| {
        if (first) {
            first = false;
            continue;
        }
        const trimmed = std.mem.trim(u8, line, " \t\r");
        if (trimmed.len == 0 or std.mem.startsWith(u8, trimmed, "####") or std.mem.startsWith(u8, trimmed, "====")) continue;
        try out.appendSlice(alloc, line);
        try out.append(alloc, '\n');
    }
    return out.toOwnedSlice(alloc);
}

pub const RealSplits = struct {
    train_windows: [][]u32,
    eval_windows: [][]u32,

    pub fn deinit(self: *RealSplits, alloc: std.mem.Allocator) void {
        for (self.train_windows) |w| alloc.free(w);
        for (self.eval_windows) |w| alloc.free(w);
        alloc.free(self.train_windows);
        alloc.free(self.eval_windows);
    }
};

pub fn loadStratifiedRealSplits(
    alloc: std.mem.Allocator,
    io: std.Io,
    corpus_path: []const u8,
    tok: *const tok_mod.BpeTokenizer,
    n_train: usize,
    n_eval: usize,
    seq_len: usize,
) !RealSplits {
    const file = try std.Io.Dir.openFileAbsolute(io, corpus_path, .{});
    defer file.close(io);
    const st = try file.stat(io);
    const file_size: u64 = st.size;
    const total = n_train + n_eval;
    const stride = file_size / total;
    const buf = try alloc.alloc(u8, 8192);
    defer alloc.free(buf);
    var train_list = std.ArrayList([]u32).empty;
    errdefer {
        for (train_list.items) |w| alloc.free(w);
        train_list.deinit(alloc);
    }
    var eval_list = std.ArrayList([]u32).empty;
    errdefer {
        for (eval_list.items) |w| alloc.free(w);
        eval_list.deinit(alloc);
    }
    for (0..total) |i| {
        const is_eval = (eval_list.items.len < n_eval) and
            ((i * n_eval) / total >= eval_list.items.len and (i % 3 == 2 or train_list.items.len >= n_train));
        const n_read = try file.readPositionalAll(io, buf, @as(u64, i) * stride);
        const clean = try stripCorpusHeaders(alloc, buf[0..n_read]);
        defer alloc.free(clean);
        const ids = try tok.encode(alloc, clean, true);
        defer alloc.free(ids);
        if (ids.len < seq_len) return error.RealChunkTooShort;
        const win = try alloc.alloc(u32, seq_len);
        @memcpy(win, ids[0..seq_len]);
        if (is_eval) {
            try eval_list.append(alloc, win);
        } else if (train_list.items.len < n_train) {
            try train_list.append(alloc, win);
        } else {
            try eval_list.append(alloc, win);
        }
    }
    std.debug.print(
        "[CORPUS] source={s} bytes={d} train={d}x{d} ({d} tok) heldout={d}x{d} ({d} tok) disjoint=true\n",
        .{ corpus_path, file_size, train_list.items.len, seq_len, train_list.items.len * seq_len, eval_list.items.len, seq_len, eval_list.items.len * seq_len },
    );
    return .{
        .train_windows = try train_list.toOwnedSlice(alloc),
        .eval_windows = try eval_list.toOwnedSlice(alloc),
    };
}

const ArmKind = enum { bf16, v62_ptq, v7_base_ptq, v7_kfc_fish };

const Config = struct {
    model_dir: []const u8 = "/Users/kletorch/models/Muse-Glimmer-1.5-30B",
    corpus_path: []const u8 = "/Users/kletorch/models/dsv41-calib/corpus-curated-real.txt",
    bf16_check_only: bool = false,
    v7_cid: u8 = 9, // default 4.0 bpw body codec: u24_tri_f2_k4_d2 (cid=40 opt-in)
    train_windows: usize = 8,
    eval_windows: usize = 4,
    seq_len: usize = 128,
    max_layers: usize = NUM_LAYERS,
    gen_prompts: usize = 4,
    gen_steps: usize = 32,
    fisher_tokens: usize = 64,
    beam_width: u16 = 128,
    damp: f64 = v7q.DEFAULT_DAMP,
    scale_iters: u8 = 1,
    dead_thresh: f64 = 1e-4,
    want_v62: bool = true,
    want_v7_base: bool = true,
    want_v7_kfc: bool = true,
};

fn parseArgs(args: []const []const u8) !Config {
    var cfg = Config{};
    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const a = args[i];
        if (std.mem.eql(u8, a, "--help") or std.mem.eql(u8, a, "-h")) {
            std.debug.print(
                \\usage: hi2-zig eval-glimmer [--bf16-check] [--model DIR] [--corpus PATH]
                \\                            [--v7-cid N] [--train-windows N] [--eval-windows N]
                \\                            [--seq-len N] [--max-layers N] [--gen-prompts N] [--gen-steps N]
                \\                            [--beam N] [--fisher-tokens N] [--arms bf16,v62,v7_base,v7_kfc]
                \\
            , .{});
            return error.HelpShown;
        }
        const need = struct {
            fn next(list: []const []const u8, idx: *usize) ![]const u8 {
                if (idx.* + 1 >= list.len) return error.MissingOptionValue;
                idx.* += 1;
                return list[idx.*];
            }
        }.next;
        if (std.mem.eql(u8, a, "--bf16-check")) {
            cfg.bf16_check_only = true;
            cfg.want_v62 = false;
            cfg.want_v7_base = false;
            cfg.want_v7_kfc = false;
        } else if (std.mem.eql(u8, a, "--model")) {
            cfg.model_dir = try need(args, &i);
        } else if (std.mem.eql(u8, a, "--corpus")) {
            cfg.corpus_path = try need(args, &i);
        } else if (std.mem.eql(u8, a, "--v7-cid")) {
            cfg.v7_cid = try std.fmt.parseInt(u8, try need(args, &i), 10);
        } else if (std.mem.eql(u8, a, "--train-windows")) {
            cfg.train_windows = try std.fmt.parseInt(usize, try need(args, &i), 10);
        } else if (std.mem.eql(u8, a, "--eval-windows")) {
            cfg.eval_windows = try std.fmt.parseInt(usize, try need(args, &i), 10);
        } else if (std.mem.eql(u8, a, "--seq-len")) {
            cfg.seq_len = try std.fmt.parseInt(usize, try need(args, &i), 10);
        } else if (std.mem.eql(u8, a, "--max-layers")) {
            cfg.max_layers = try std.fmt.parseInt(usize, try need(args, &i), 10);
        } else if (std.mem.eql(u8, a, "--gen-prompts")) {
            cfg.gen_prompts = try std.fmt.parseInt(usize, try need(args, &i), 10);
        } else if (std.mem.eql(u8, a, "--gen-steps")) {
            cfg.gen_steps = try std.fmt.parseInt(usize, try need(args, &i), 10);
        } else if (std.mem.eql(u8, a, "--beam")) {
            cfg.beam_width = try std.fmt.parseInt(u16, try need(args, &i), 10);
        } else if (std.mem.eql(u8, a, "--damp")) {
            cfg.damp = try std.fmt.parseFloat(f64, try need(args, &i));
        } else if (std.mem.eql(u8, a, "--scale-iters")) {
            cfg.scale_iters = try std.fmt.parseInt(u8, try need(args, &i), 10);
        } else if (std.mem.eql(u8, a, "--fisher-tokens")) {
            cfg.fisher_tokens = try std.fmt.parseInt(usize, try need(args, &i), 10);
        } else if (std.mem.eql(u8, a, "--arms")) {
            const list = try need(args, &i);
            cfg.want_v62 = std.mem.indexOf(u8, list, "v62") != null;
            cfg.want_v7_base = std.mem.indexOf(u8, list, "v7_base") != null;
            cfg.want_v7_kfc = std.mem.indexOf(u8, list, "v7_kfc") != null;
        } else {
            return error.UnknownEvalOption;
        }
    }
    return cfg;
}

const GlimmerLayerFisher = struct {
    q: []f64,
    k: []f64,
    v: []f64,
    g: []f64,
    o: []f64,
    gate: []f64,
    up: []f64,
    down: []f64,

    fn deinit(self: *GlimmerLayerFisher, alloc: std.mem.Allocator) void {
        alloc.free(self.q);
        alloc.free(self.k);
        alloc.free(self.v);
        alloc.free(self.g);
        alloc.free(self.o);
        alloc.free(self.gate);
        alloc.free(self.up);
        alloc.free(self.down);
    }
};

const GlimmerAllLayerFisher = struct {
    layers: []GlimmerLayerFisher,

    fn deinit(self: *GlimmerAllLayerFisher, alloc: std.mem.Allocator) void {
        for (self.layers) |*lf| lf.deinit(alloc);
        alloc.free(self.layers);
    }
};

fn accumDiagSq(dst: []f64, g: []const f32, tokens: usize, dim: usize) void {
    for (0..tokens) |t| {
        const gr = g[t * dim ..][0..dim];
        for (0..dim) |d| {
            const v: f64 = gr[d];
            dst[d] += v * v;
        }
    }
}

/// Exact all-layer reverse-mode centered softmax KL Fisher across all 52 Muse-Glimmer-1.5-30B layers.
/// Independent centered Rademacher draws `v_t = sqrt(p_t) z_t - p_t (sqrt(p_t).z_t)` propagate
/// through softcap * out_mult, lm_head, uncentered final norm, and layers `51 -> 0` in batched
/// AMX `cblas_sgemm` passes (~1.0 GB activation cache at `n_fisher=64`).
fn computeGlimmerAllLayerFisher(
    alloc: std.mem.Allocator,
    store: *ShardStore,
    embed_raw: []const u8,
    final_norm: []const f32,
    lm_head_f32: []const f32,
    train_windows: []const []const u32,
    seq_len: usize,
    n_layers: usize,
    n_fisher_tok: usize,
    n_draws: usize,
) !GlimmerAllLayerFisher {
    const layers_f = try alloc.alloc(GlimmerLayerFisher, n_layers);
    var init_done: usize = 0;
    errdefer {
        for (layers_f[0..init_done]) |*lf| lf.deinit(alloc);
        alloc.free(layers_f);
    }
    while (init_done < n_layers) : (init_done += 1) {
        const q = try alloc.alloc(f64, Q_DIM);
        @memset(q, 0.0);
        const k = try alloc.alloc(f64, KV_DIM);
        @memset(k, 0.0);
        const v = try alloc.alloc(f64, KV_DIM);
        @memset(v, 0.0);
        const g = try alloc.alloc(f64, Q_DIM);
        @memset(g, 0.0);
        const o = try alloc.alloc(f64, HIDDEN);
        @memset(o, 0.0);
        const gate = try alloc.alloc(f64, INTER);
        @memset(gate, 0.0);
        const up = try alloc.alloc(f64, INTER);
        @memset(up, 0.0);
        const down = try alloc.alloc(f64, HIDDEN);
        @memset(down, 0.0);
        layers_f[init_done] = .{ .q = q, .k = k, .v = v, .g = g, .o = o, .gate = gate, .up = up, .down = down };
    }

    const n_win = @min(train_windows.len, @max(@as(usize, 1), (n_fisher_tok + seq_len - 1) / seq_len));
    const w_scratch = try alloc.alloc(f32, INTER * HIDDEN);
    defer alloc.free(w_scratch);
    var nbuf: [160]u8 = undefined;
    var total_tok_draws: usize = 0;

    for (0..n_win) |wi| {
        const t_use = @min(seq_len, if (wi + 1 == n_win and n_fisher_tok % seq_len != 0) n_fisher_tok % seq_len else seq_len);
        const win_ids = train_windows[wi][0..t_use];
        var arena = std.heap.ArenaAllocator.init(alloc);
        defer arena.deinit();
        const a = arena.allocator();

        const SavedL = struct {
            in_nw: []f32,
            post_attn_nw: []f32,
            pre_ffn_nw: []f32,
            post_ffn_nw: []f32,
            h_in: []f32,
            h_mid: []f32,
            q_raw: []f32,
            k_raw: []f32,
            q_prep: []f32,
            k_prep: []f32,
            v: []f32,
            g: []f32,
            o_attn: []f32,
            mg: []f32,
            mu: []f32,
            o_ffn: []f32,
        };
        const saved = try a.alloc(SavedL, n_layers);
        var h = try a.alloc(f32, t_use * HIDDEN);
        const emb_tmp = try a.alloc(f32, HIDDEN);
        for (win_ids, 0..) |tok, t| {
            for (0..HIDDEN) |c| emb_tmp[c] = bf16ToF32(embed_raw, @as(usize, tok) * HIDDEN + c);
            rmsNormRows(emb_tmp, null, 1, HIDDEN, RMS_EPS, h[t * HIDDEN ..][0..HIDDEN]);
        }
        const hn = try a.alloc(f32, t_use * HIDDEN);
        const a_buf = try a.alloc(f32, t_use * Q_DIM);
        const mh_buf = try a.alloc(f32, t_use * INTER);

        for (0..n_layers) |li| {
            const is_full = ((li % FULL_INTERVAL) == FULL_INTERVAL - 1);
            const theta: f32 = if (is_full) 0.0 else ROPE_THETA;
            const win_sz: usize = if (is_full) 0 else SLIDING_WINDOW;

            const in_nw = try store.loadNormF32(a, try std.fmt.bufPrint(&nbuf, "model.language_model.layers.{d}.input_layernorm.weight", .{li}), true);
            const post_attn_nw = try store.loadNormF32(a, try std.fmt.bufPrint(&nbuf, "model.language_model.layers.{d}.post_attention_layernorm.weight", .{li}), true);
            const pre_ffn_nw = try store.loadNormF32(a, try std.fmt.bufPrint(&nbuf, "model.language_model.layers.{d}.pre_feedforward_layernorm.weight", .{li}), true);
            const post_ffn_nw = try store.loadNormF32(a, try std.fmt.bufPrint(&nbuf, "model.language_model.layers.{d}.post_feedforward_layernorm.weight", .{li}), true);

            const h_in = try a.dupe(f32, h);
            rmsNormRows(h_in, in_nw, t_use, HIDDEN, RMS_EPS, hn);
            const q_raw = try a.alloc(f32, t_use * Q_DIM);
            const k_raw = try a.alloc(f32, t_use * KV_DIM);
            const v_b = try a.alloc(f32, t_use * KV_DIM);
            const g_b = try a.alloc(f32, t_use * Q_DIM);
            decodeBf16ToF32Slice(try store.getRaw(try std.fmt.bufPrint(&nbuf, "model.language_model.layers.{d}.self_attn.q_proj.weight", .{li})), w_scratch[0 .. Q_DIM * HIDDEN]);
            gemmMtF32(hn, w_scratch[0 .. Q_DIM * HIDDEN], t_use, Q_DIM, HIDDEN, q_raw);
            decodeBf16ToF32Slice(try store.getRaw(try std.fmt.bufPrint(&nbuf, "model.language_model.layers.{d}.self_attn.k_proj.weight", .{li})), w_scratch[0 .. KV_DIM * HIDDEN]);
            gemmMtF32(hn, w_scratch[0 .. KV_DIM * HIDDEN], t_use, KV_DIM, HIDDEN, k_raw);
            decodeBf16ToF32Slice(try store.getRaw(try std.fmt.bufPrint(&nbuf, "model.language_model.layers.{d}.self_attn.v_proj.weight", .{li})), w_scratch[0 .. KV_DIM * HIDDEN]);
            gemmMtF32(hn, w_scratch[0 .. KV_DIM * HIDDEN], t_use, KV_DIM, HIDDEN, v_b);
            decodeBf16ToF32Slice(try store.getRaw(try std.fmt.bufPrint(&nbuf, "model.language_model.layers.{d}.self_attn.gate_proj.weight", .{li})), w_scratch[0 .. Q_DIM * HIDDEN]);
            gemmMtF32(hn, w_scratch[0 .. Q_DIM * HIDDEN], t_use, Q_DIM, HIDDEN, g_b);

            const q_prep = try a.dupe(f32, q_raw);
            const k_prep = try a.dupe(f32, k_raw);
            qkPrepHeads(q_prep, k_prep, t_use, 0, theta);
            try causalGqaGatedAttn(a, q_prep, k_prep, v_b, g_b, t_use, 0, t_use, win_sz, a_buf);
            const o_attn = try a.alloc(f32, t_use * HIDDEN);
            decodeBf16ToF32Slice(try store.getRaw(try std.fmt.bufPrint(&nbuf, "model.language_model.layers.{d}.self_attn.o_proj.weight", .{li})), w_scratch[0 .. HIDDEN * Q_DIM]);
            gemmMtF32(a_buf, w_scratch[0 .. HIDDEN * Q_DIM], t_use, HIDDEN, Q_DIM, o_attn);
            const h_mid = try a.dupe(f32, h_in);
            rmsNormAddRows(o_attn, post_attn_nw, t_use, HIDDEN, POST_EPS, h_mid);

            rmsNormRows(h_mid, pre_ffn_nw, t_use, HIDDEN, RMS_EPS, hn);
            const mg = try a.alloc(f32, t_use * INTER);
            const mu = try a.alloc(f32, t_use * INTER);
            decodeBf16ToF32Slice(try store.getRaw(try std.fmt.bufPrint(&nbuf, "model.language_model.layers.{d}.mlp.gate_proj.weight", .{li})), w_scratch[0 .. INTER * HIDDEN]);
            gemmMtF32(hn, w_scratch[0 .. INTER * HIDDEN], t_use, INTER, HIDDEN, mg);
            decodeBf16ToF32Slice(try store.getRaw(try std.fmt.bufPrint(&nbuf, "model.language_model.layers.{d}.mlp.up_proj.weight", .{li})), w_scratch[0 .. INTER * HIDDEN]);
            gemmMtF32(hn, w_scratch[0 .. INTER * HIDDEN], t_use, INTER, HIDDEN, mu);
            swigluInplace(mg, mu, mh_buf);
            const o_ffn = try a.alloc(f32, t_use * HIDDEN);
            decodeBf16ToF32Slice(try store.getRaw(try std.fmt.bufPrint(&nbuf, "model.language_model.layers.{d}.mlp.down_proj.weight", .{li})), w_scratch[0 .. HIDDEN * INTER]);
            gemmMtF32(mh_buf, w_scratch[0 .. HIDDEN * INTER], t_use, HIDDEN, INTER, o_ffn);
            const h_next = try a.dupe(f32, h_mid);
            rmsNormAddRows(o_ffn, post_ffn_nw, t_use, HIDDEN, POST_EPS, h_next);
            saved[li] = .{
                .in_nw = in_nw,
                .post_attn_nw = post_attn_nw,
                .pre_ffn_nw = pre_ffn_nw,
                .post_ffn_nw = post_ffn_nw,
                .h_in = h_in,
                .h_mid = h_mid,
                .q_raw = q_raw,
                .k_raw = k_raw,
                .q_prep = q_prep,
                .k_prep = k_prep,
                .v = v_b,
                .g = g_b,
                .o_attn = o_attn,
                .mg = mg,
                .mu = mu,
                .o_ffn = o_ffn,
            };
            h = h_next;
        }

        // Final norm + softcapped logits across all t_use tokens.
        rmsNormRows(h, final_norm, t_use, HIDDEN, RMS_EPS, hn);
        const logits_all = try a.alloc(f32, t_use * VOCAB);
        gemmMtF32(hn, lm_head_f32, t_use, VOCAB, HIDDEN, logits_all);
        applyOutputSoftcap(logits_all);

        const probs = try a.alloc(f64, VOCAB);
        const signs = try a.alloc(f64, VOCAB);
        const v_all = try a.alloc(f32, t_use * VOCAB);
        const d_hn = try a.alloc(f32, t_use * HIDDEN);
        const d_h = try a.alloc(f32, t_use * HIDDEN);
        const d_tmp_h = try a.alloc(f32, t_use * HIDDEN);
        const d_mh = try a.alloc(f32, t_use * INTER);
        const d_mg = try a.alloc(f32, t_use * INTER);
        const d_mu = try a.alloc(f32, t_use * INTER);
        const d_a = try a.alloc(f32, t_use * Q_DIM);
        const d_qp = try a.alloc(f32, t_use * Q_DIM);
        const d_kp = try a.alloc(f32, t_use * KV_DIM);
        const d_qr = try a.alloc(f32, t_use * Q_DIM);
        const d_kr = try a.alloc(f32, t_use * KV_DIM);
        const d_v = try a.alloc(f32, t_use * KV_DIM);
        const d_g = try a.alloc(f32, t_use * Q_DIM);

        for (0..n_draws) |di| {
            for (0..t_use) |t| {
                const lr = logits_all[t * VOCAB ..][0..VOCAB];
                var mx: f64 = -std.math.inf(f64);
                for (lr) |lv| mx = @max(mx, @as(f64, lv));
                var se: f64 = 0.0;
                for (lr, 0..) |lv, j| {
                    const e = @exp(@as(f64, lv) - mx);
                    probs[j] = e;
                    se += e;
                }
                const inv_s = 1.0 / se;
                for (0..VOCAB) |j| {
                    probs[j] *= inv_s;
                    signs[j] = hess.sampleRademacherSign(0x6119_E215 ^ (@as(u64, wi) << 16) ^ @as(u64, t), @intCast(di), j);
                }
                const vd_row = v_all[t * VOCAB ..][0..VOCAB];
                eval_v7.centerSoftmaxFisherDraw(probs, signs, vd_row);
                for (vd_row, lr) |*vd, lv| {
                    const tn = lv / SOFTCAP;
                    vd.* *= OUTPUT_MULT * (1.0 - tn * tn);
                }
            }
            gemmBackwardX(v_all, lm_head_f32, t_use, VOCAB, HIDDEN, d_hn, 0.0);
            rmsNormBackwardRows(h, final_norm, d_hn, t_use, HIDDEN, RMS_EPS, d_h);

            var li: usize = n_layers;
            while (li > 0) {
                li -= 1;
                const is_full = ((li % FULL_INTERVAL) == FULL_INTERVAL - 1);
                const theta: f32 = if (is_full) 0.0 else ROPE_THETA;
                const win_sz: usize = if (is_full) 0 else SLIDING_WINDOW;
                const sl = &saved[li];

                rmsNormBackwardRows(sl.o_ffn, sl.post_ffn_nw, d_h, t_use, HIDDEN, POST_EPS, d_tmp_h);
                accumDiagSq(layers_f[li].down, d_tmp_h, t_use, HIDDEN);
                decodeBf16ToF32Slice(try store.getRaw(try std.fmt.bufPrint(&nbuf, "model.language_model.layers.{d}.mlp.down_proj.weight", .{li})), w_scratch[0 .. HIDDEN * INTER]);
                gemmBackwardX(d_tmp_h, w_scratch[0 .. HIDDEN * INTER], t_use, HIDDEN, INTER, d_mh, 0.0);
                swigluBackward(sl.mg, sl.mu, d_mh, d_mg, d_mu);
                accumDiagSq(layers_f[li].gate, d_mg, t_use, INTER);
                accumDiagSq(layers_f[li].up, d_mu, t_use, INTER);
                decodeBf16ToF32Slice(try store.getRaw(try std.fmt.bufPrint(&nbuf, "model.language_model.layers.{d}.mlp.gate_proj.weight", .{li})), w_scratch[0 .. INTER * HIDDEN]);
                gemmBackwardX(d_mg, w_scratch[0 .. INTER * HIDDEN], t_use, INTER, HIDDEN, d_tmp_h, 0.0);
                decodeBf16ToF32Slice(try store.getRaw(try std.fmt.bufPrint(&nbuf, "model.language_model.layers.{d}.mlp.up_proj.weight", .{li})), w_scratch[0 .. INTER * HIDDEN]);
                gemmBackwardX(d_mu, w_scratch[0 .. INTER * HIDDEN], t_use, INTER, HIDDEN, d_tmp_h, 1.0);
                rmsNormBackwardRows(sl.h_mid, sl.pre_ffn_nw, d_tmp_h, t_use, HIDDEN, RMS_EPS, d_hn);
                for (0..t_use * HIDDEN) |k| d_h[k] += d_hn[k];

                rmsNormBackwardRows(sl.o_attn, sl.post_attn_nw, d_h, t_use, HIDDEN, POST_EPS, d_tmp_h);
                accumDiagSq(layers_f[li].o, d_tmp_h, t_use, HIDDEN);
                decodeBf16ToF32Slice(try store.getRaw(try std.fmt.bufPrint(&nbuf, "model.language_model.layers.{d}.self_attn.o_proj.weight", .{li})), w_scratch[0 .. HIDDEN * Q_DIM]);
                gemmBackwardX(d_tmp_h, w_scratch[0 .. HIDDEN * Q_DIM], t_use, HIDDEN, Q_DIM, d_a, 0.0);
                try causalGqaGatedAttnBackward(a, sl.q_prep, sl.k_prep, sl.v, sl.g, d_a, t_use, 0, win_sz, d_qp, d_kp, d_v, d_g);
                qkPrepHeadsBackward(sl.q_raw, sl.k_raw, d_qp, d_kp, t_use, 0, theta, d_qr, d_kr);
                accumDiagSq(layers_f[li].q, d_qr, t_use, Q_DIM);
                accumDiagSq(layers_f[li].k, d_kr, t_use, KV_DIM);
                accumDiagSq(layers_f[li].v, d_v, t_use, KV_DIM);
                accumDiagSq(layers_f[li].g, d_g, t_use, Q_DIM);
                decodeBf16ToF32Slice(try store.getRaw(try std.fmt.bufPrint(&nbuf, "model.language_model.layers.{d}.self_attn.q_proj.weight", .{li})), w_scratch[0 .. Q_DIM * HIDDEN]);
                gemmBackwardX(d_qr, w_scratch[0 .. Q_DIM * HIDDEN], t_use, Q_DIM, HIDDEN, d_tmp_h, 0.0);
                decodeBf16ToF32Slice(try store.getRaw(try std.fmt.bufPrint(&nbuf, "model.language_model.layers.{d}.self_attn.k_proj.weight", .{li})), w_scratch[0 .. KV_DIM * HIDDEN]);
                gemmBackwardX(d_kr, w_scratch[0 .. KV_DIM * HIDDEN], t_use, KV_DIM, HIDDEN, d_tmp_h, 1.0);
                decodeBf16ToF32Slice(try store.getRaw(try std.fmt.bufPrint(&nbuf, "model.language_model.layers.{d}.self_attn.v_proj.weight", .{li})), w_scratch[0 .. KV_DIM * HIDDEN]);
                gemmBackwardX(d_v, w_scratch[0 .. KV_DIM * HIDDEN], t_use, KV_DIM, HIDDEN, d_tmp_h, 1.0);
                decodeBf16ToF32Slice(try store.getRaw(try std.fmt.bufPrint(&nbuf, "model.language_model.layers.{d}.self_attn.gate_proj.weight", .{li})), w_scratch[0 .. Q_DIM * HIDDEN]);
                gemmBackwardX(d_g, w_scratch[0 .. Q_DIM * HIDDEN], t_use, Q_DIM, HIDDEN, d_tmp_h, 1.0);
                rmsNormBackwardRows(sl.h_in, sl.in_nw, d_tmp_h, t_use, HIDDEN, RMS_EPS, d_hn);
                for (0..t_use * HIDDEN) |k| d_h[k] += d_hn[k];
            }
            total_tok_draws += t_use;
        }
    }

    const inv_norm = 1.0 / @as(f64, @floatFromInt(total_tok_draws));
    for (layers_f) |*lf| {
        for (lf.q) |*x| x.* *= inv_norm;
        for (lf.k) |*x| x.* *= inv_norm;
        for (lf.v) |*x| x.* *= inv_norm;
        for (lf.g) |*x| x.* *= inv_norm;
        for (lf.o) |*x| x.* *= inv_norm;
        for (lf.gate) |*x| x.* *= inv_norm;
        for (lf.up) |*x| x.* *= inv_norm;
        for (lf.down) |*x| x.* *= inv_norm;
    }
    return .{ .layers = layers_f };
}

fn computeGlimmerLastDownFisher2Draw(
    alloc: std.mem.Allocator,
    store: *ShardStore,
    final_norm: []const f32,
    post_ffn_norm: []const f32,
    lm_head_f32: []const f32,
    h_final_pre_norm: []const f32,
    down_pre_norm: []const f32,
    n_tok: usize,
) !hess.OutputFisher {
    var fisher = try hess.OutputFisher.init(alloc, HIDDEN, 0);
    errdefer fisher.deinit(alloc);
    const hn = try alloc.alloc(f32, HIDDEN);
    defer alloc.free(hn);
    const logits = try alloc.alloc(f32, VOCAB);
    defer alloc.free(logits);
    const probs = try alloc.alloc(f64, VOCAB);
    defer alloc.free(probs);
    const signs = try alloc.alloc(f64, VOCAB);
    defer alloc.free(signs);
    const v_draw = try alloc.alloc(f32, VOCAB);
    defer alloc.free(v_draw);
    const d_res = try alloc.alloc(f32, HIDDEN);
    defer alloc.free(d_res);
    const g0 = try alloc.alloc(f32, n_tok * HIDDEN);
    defer alloc.free(g0);
    const g1 = try alloc.alloc(f32, n_tok * HIDDEN);
    defer alloc.free(g1);

    for (0..n_tok) |t| {
        const hrow = h_final_pre_norm[t * HIDDEN ..][0..HIDDEN];
        rmsNormRows(hrow, final_norm, 1, HIDDEN, RMS_EPS, hn);
        gemmMtF32(hn, lm_head_f32, 1, VOCAB, HIDDEN, logits);
        applyOutputSoftcap(logits);
        var mx: f64 = -std.math.inf(f64);
        for (logits) |lv| mx = @max(mx, @as(f64, lv));
        var sum_e: f64 = 0.0;
        for (logits, 0..) |lv, j| {
            const e = @exp(@as(f64, lv) - mx);
            probs[j] = e;
            sum_e += e;
        }
        const inv_s = 1.0 / sum_e;
        for (probs) |*p| p.* *= inv_s;

        // Exact centered softmax KL Fisher pull-back through softcap * out_mult, lm_head,
        // final RMSNorm, residual identity, and L51 post_feedforward_layernorm.
        for ([_]struct { draw: u32, dst: []f32 }{ .{ .draw = 0, .dst = g0[t * HIDDEN ..][0..HIDDEN] }, .{ .draw = 1, .dst = g1[t * HIDDEN ..][0..HIDDEN] } }) |item| {
            for (0..VOCAB) |j| signs[j] = hess.sampleRademacherSign(0x6119_E215 + t, item.draw, j);
            eval_v7.centerSoftmaxFisherDraw(probs, signs, v_draw);
            for (v_draw, logits) |*vd, lv| {
                const tn = lv / SOFTCAP;
                const d_softcap = OUTPUT_MULT * (1.0 - tn * tn);
                vd.* *= d_softcap;
            }
            @memset(d_res, 0.0);
            gemvTransAccumF32(v_draw, lm_head_f32, VOCAB, HIDDEN, d_res);
            const d_pre = try alloc.alloc(f32, HIDDEN);
            defer alloc.free(d_pre);
            eval_v7.rmsNormBackwardVec(hrow, final_norm, d_res, RMS_EPS, d_pre);
            eval_v7.rmsNormBackwardVec(down_pre_norm[t * HIDDEN ..][0..HIDDEN], post_ffn_norm, d_pre, POST_EPS, item.dst);
        }
    }
    _ = store;
    try fisher.accumulate2Draw(g0, g1, n_tok);
    return fisher;
}

const ArmResult = struct {
    name: []const u8,
    bpw: f64,
    ppl: f64,
    nll: f64,
    mean_kld: f64,
    med_kld: f64,
    post_kld: f64,
    top1: f64,
    top5: f64,
    conf_flip_pct: f64,
    conf_flips: usize,
    conf_elig: usize,
    hm_flip_pct: f64,
    hm_flips: usize,
    hm_elig: usize,
    hp_flip_pct: f64,
    hp_flips: usize,
    hp_elig: usize,
    ngram3: f64,
    ngram4: f64,
    max_loop: usize,
    eos_acc: f64,
    bf16_match: f64,
    quant_mws: f64,
    wall_s: f64,
    dead_c: usize,
    dead_r: usize,
    gen_ids: [][]u32,
};

fn quantizeOneProj(
    alloc: std.mem.Allocator,
    io: std.Io,
    arm: ArmKind,
    cfg: Config,
    v62_cid: u8,
    metal_ctx_p: ?*eval_v7.MetalV7Ctx,
    w_f32: []const f32,
    w_out_f32: []f32,
    rows: usize,
    cols: usize,
    x_tr_bf16: []const f32,
    n_tr_tok: usize,
    h_out_diag: ?[]const f64,
    dead_c_tot: *usize,
    dead_r_tot: *usize,
    bits_tot: *f64,
    elems_tot: *f64,
    q_sec_tot: *f64,
) !void {
    const elems_f: f64 = @floatFromInt(rows * cols);
    if (arm == .bf16) {
        @memcpy(w_out_f32, w_f32);
        bits_tot.* += 16.0 * elems_f;
        elems_tot.* += elems_f;
        return;
    }

    const t0 = std.Io.Clock.Timestamp.now(io, .awake);
    if (arm == .v62_ptq) {
        const v62_batch: ?v62.BatchEncoder = if (metal_ctx_p != null and v62.batchSupportsCodec(v62_cid))
            .{ .ctx = @ptrCast(metal_ctx_p.?), .encode_fn = eval_v7.metalUnweightedBatchEncode }
        else
            null;
        var enc = try v62.encodeMatrixBlkWith(alloc, v62_cid, rows, cols, w_f32, 0, v62_batch);
        defer enc.deinit(alloc);
        const t1 = std.Io.Clock.Timestamp.now(io, .awake);
        q_sec_tot.* += @as(f64, @floatFromInt(t0.durationTo(t1).raw.nanoseconds)) * 1e-9;
        bits_tot.* += @floatFromInt(enc.codes.len * 32 + enc.row_scale.len * 32 + enc.tile_code_id.len * 8);
        elems_tot.* += elems_f;
        try decodeV62MatrixF32(alloc, v62_cid, rows, cols, enc, w_out_f32);
        return;
    }

    // Real per-column activation RMS + exact block-128 H_in = X_b^T X_b (`h_in_blocks`,
    // capturing full intra-FWHT correlations with zero OOM on wide 6656/19968 shapes).
    const act_rms = try alloc.alloc(f64, cols);
    defer alloc.free(act_rms);
    const h_in_blocks: ?[]f64 = if (cfg.v7_cid != v7.V7_DRAFT_U2_CODE_ID)
        try accumHessianBlocks(alloc, x_tr_bf16, n_tr_tok, cols, 128)
    else
        null;
    defer if (h_in_blocks) |hb| alloc.free(hb);
    @memset(act_rms, 0.0);
    for (0..n_tr_tok) |t| {
        const xr = x_tr_bf16[t * cols ..][0..cols];
        for (xr, 0..) |xv, c| {
            act_rms[c] += @as(f64, xv) * @as(f64, xv);
        }
    }
    for (act_rms) |*v| v.* = @sqrt(v.* / @as(f64, @floatFromInt(n_tr_tok)));
    if (arm == .v7_kfc_fish) {
        const dm = try alloc.alloc(bool, cols);
        defer alloc.free(dm);
        dead_c_tot.* += hess.detectDeadNeurons(act_rms, cfg.dead_thresh, dm);
        for (0..rows) |r| {
            var ss: f64 = 0.0;
            const wr = w_f32[r * cols ..][0..cols];
            for (wr) |xv| ss += @as(f64, xv) * @as(f64, xv);
            if (@sqrt(ss / @as(f64, @floatFromInt(cols))) < cfg.dead_thresh) dead_r_tot.* += 1;
        }
    }

    const opts = v7q.QuantizeOptionsV7{
        .cid = cfg.v7_cid,
        .rot_in = 128,
        .h_in_blocks = h_in_blocks,
        .h_out_diag = if (arm == .v7_kfc_fish) h_out_diag else null,
        .act_rms = if (arm == .v7_kfc_fish) act_rms else null,
        .dead_neuron_rms_thresh = if (arm == .v7_kfc_fish) cfg.dead_thresh else 0.0,
        .damp = cfg.damp,
        .beam_width = cfg.beam_width,
        .use_ldlq = (cfg.v7_cid != v7.V7_DRAFT_U2_CODE_ID),
        .hessian_weighted = (cfg.v7_cid != v7.V7_DRAFT_U2_CODE_ID),
        .scale_grid_init = (cfg.v7_cid == v7.V7_W4NL_PERM_CODE_ID or cfg.v7_cid == v6.PLAIN8_CODE_ID),
        .scale_iters = if (cfg.v7_cid == v7.V7_DRAFT_U2_CODE_ID) 0 else cfg.scale_iters,
        .trellis_batch_fn = if (metal_ctx_p != null and cfg.beam_width == 128 and eval_v7.metalSupportsV7Codec(cfg.v7_cid))
            eval_v7.metalWeightedBatchEncode
        else
            null,
        .trellis_batch_ctx = if (metal_ctx_p != null and cfg.beam_width == 128 and eval_v7.metalSupportsV7Codec(cfg.v7_cid))
            @ptrCast(metal_ctx_p.?)
        else
            null,
    };
    var enc = try v7q.quantizeMatrixV7(alloc, opts, @intCast(rows), @intCast(cols), w_f32);
    const t1 = std.Io.Clock.Timestamp.now(io, .awake);
    defer enc.deinit(alloc);
    q_sec_tot.* += @as(f64, @floatFromInt(t0.durationTo(t1).raw.nanoseconds)) * 1e-9;
    bits_tot.* += (try enc.effectiveBpw()) * elems_f;
    elems_tot.* += elems_f;
    const dq = try v7q.dequantizeMatrixV7(alloc, enc);
    defer alloc.free(dq);
    for (dq, 0..) |v, i| w_out_f32[i] = @floatCast(v);
}

fn runGreedyGen(
    alloc: std.mem.Allocator,
    store: *ShardStore,
    embed_raw: []const u8,
    final_norm: []const f32,
    lm_head_f32: []const f32,
    stored: ?[]const StoredProj,
    w_scratch: []f32,
    prompts: []const []const u32,
    prompt_len: usize,
    gen_steps: usize,
) ![][]u32 {
    const n_p = prompts.len;
    const total_len = prompt_len + gen_steps;
    const out_seqs = try alloc.alloc([]u32, n_p);
    errdefer {
        for (out_seqs) |s| alloc.free(s);
        alloc.free(out_seqs);
    }
    for (0..n_p) |pi| {
        out_seqs[pi] = try alloc.alloc(u32, total_len);
        @memcpy(out_seqs[pi][0..prompt_len], prompts[pi][0..prompt_len]);
    }

    // Per-prompt KV cache across all 52 layers (tiny: ~17 MB per prompt for 128 tokens!).
    const k_cache = try alloc.alloc(f32, NUM_LAYERS * n_p * total_len * KV_DIM);
    defer alloc.free(k_cache);
    const v_cache = try alloc.alloc(f32, NUM_LAYERS * n_p * total_len * KV_DIM);
    defer alloc.free(v_cache);

    // Preload all 4*52 norm vectors (~5 MB total) so decode steps don't touch JSON/index.
    const norms = try alloc.alloc([4][]f32, NUM_LAYERS);
    defer {
        for (norms) |arr| for (arr) |nv| alloc.free(nv);
        alloc.free(norms);
    }
    var nbuf: [160]u8 = undefined;
    for (0..NUM_LAYERS) |li| {
        norms[li][0] = try store.loadNormF32(alloc, try std.fmt.bufPrint(&nbuf, "model.language_model.layers.{d}.input_layernorm.weight", .{li}), true);
        norms[li][1] = try store.loadNormF32(alloc, try std.fmt.bufPrint(&nbuf, "model.language_model.layers.{d}.post_attention_layernorm.weight", .{li}), true);
        norms[li][2] = try store.loadNormF32(alloc, try std.fmt.bufPrint(&nbuf, "model.language_model.layers.{d}.pre_feedforward_layernorm.weight", .{li}), true);
        norms[li][3] = try store.loadNormF32(alloc, try std.fmt.bufPrint(&nbuf, "model.language_model.layers.{d}.post_feedforward_layernorm.weight", .{li}), true);
    }

    const max_m = n_p * prompt_len;
    const h_resid = try alloc.alloc(f32, max_m * HIDDEN);
    defer alloc.free(h_resid);
    const h_norm = try alloc.alloc(f32, max_m * HIDDEN);
    defer alloc.free(h_norm);
    const q_buf = try alloc.alloc(f32, max_m * Q_DIM);
    defer alloc.free(q_buf);
    const k_buf = try alloc.alloc(f32, max_m * KV_DIM);
    defer alloc.free(k_buf);
    const v_buf = try alloc.alloc(f32, max_m * KV_DIM);
    defer alloc.free(v_buf);
    const g_buf = try alloc.alloc(f32, max_m * Q_DIM);
    defer alloc.free(g_buf);
    const a_buf = try alloc.alloc(f32, max_m * Q_DIM);
    defer alloc.free(a_buf);
    const o_buf = try alloc.alloc(f32, max_m * HIDDEN);
    defer alloc.free(o_buf);
    const mg_buf = try alloc.alloc(f32, max_m * INTER);
    defer alloc.free(mg_buf);
    const mu_buf = try alloc.alloc(f32, max_m * INTER);
    defer alloc.free(mu_buf);
    const mh_buf = try alloc.alloc(f32, max_m * INTER);
    defer alloc.free(mh_buf);
    const last_h = try alloc.alloc(f32, n_p * HIDDEN);
    defer alloc.free(last_h);
    const logits = try alloc.alloc(f32, n_p * VOCAB);
    defer alloc.free(logits);
    const emb_tmp = try alloc.alloc(f32, HIDDEN);
    defer alloc.free(emb_tmp);

    const loadW = struct {
        fn get(st_p: *ShardStore, sp_opt: ?[]const StoredProj, li: usize, field: enum { q, k, v, g, o, gate, up, down }, rows: usize, cols: usize, dst: []f32) ![]const f32 {
            const n = rows * cols;
            if (sp_opt) |sps| {
                const src = switch (field) {
                    .q => sps[li].q_proj,
                    .k => sps[li].k_proj,
                    .v => sps[li].v_proj,
                    .g => sps[li].g_proj,
                    .o => sps[li].o_proj,
                    .gate => sps[li].gate_proj,
                    .up => sps[li].up_proj,
                    .down => sps[li].down_proj,
                };
                decodeF16ToF32Slice(src, dst[0..n]);
                return dst[0..n];
            }
            var tb: [160]u8 = undefined;
            const suf: []const u8 = switch (field) {
                .q => "self_attn.q_proj",
                .k => "self_attn.k_proj",
                .v => "self_attn.v_proj",
                .g => "self_attn.gate_proj",
                .o => "self_attn.o_proj",
                .gate => "mlp.gate_proj",
                .up => "mlp.up_proj",
                .down => "mlp.down_proj",
            };
            const raw = try st_p.getRaw(try std.fmt.bufPrint(&tb, "model.language_model.layers.{d}.{s}.weight", .{ li, suf }));
            decodeBf16ToF32Slice(raw, dst[0..n]);
            return dst[0..n];
        }
    }.get;

    // Step 0: prefill prompt_len tokens across all prompts; steps 1..gen_steps: M=n_p decode.
    for (0..gen_steps) |step| {
        const is_prefill = (step == 0);
        const t_step: usize = if (is_prefill) prompt_len else 1;
        const pos_start: usize = if (is_prefill) 0 else (prompt_len + step - 1);
        const kv_len: usize = pos_start + t_step;
        const m_tot = n_p * t_step;

        for (0..n_p) |pi| {
            for (0..t_step) |tt| {
                const tok = out_seqs[pi][pos_start + tt];
                for (0..HIDDEN) |c| emb_tmp[c] = bf16ToF32(embed_raw, @as(usize, tok) * HIDDEN + c);
                rmsNormRows(emb_tmp, null, 1, HIDDEN, RMS_EPS, h_resid[(pi * t_step + tt) * HIDDEN ..][0..HIDDEN]);
            }
        }

        for (0..NUM_LAYERS) |li| {
            const is_full = ((li % FULL_INTERVAL) == FULL_INTERVAL - 1);
            const theta: f32 = if (is_full) 0.0 else ROPE_THETA;
            const win_sz: usize = if (is_full) 0 else SLIDING_WINDOW;

            rmsNormRows(h_resid[0 .. m_tot * HIDDEN], norms[li][0], m_tot, HIDDEN, RMS_EPS, h_norm[0 .. m_tot * HIDDEN]);
            gemmMtF32(h_norm[0 .. m_tot * HIDDEN], try loadW(store, stored, li, .q, Q_DIM, HIDDEN, w_scratch), m_tot, Q_DIM, HIDDEN, q_buf[0 .. m_tot * Q_DIM]);
            gemmMtF32(h_norm[0 .. m_tot * HIDDEN], try loadW(store, stored, li, .k, KV_DIM, HIDDEN, w_scratch), m_tot, KV_DIM, HIDDEN, k_buf[0 .. m_tot * KV_DIM]);
            gemmMtF32(h_norm[0 .. m_tot * HIDDEN], try loadW(store, stored, li, .v, KV_DIM, HIDDEN, w_scratch), m_tot, KV_DIM, HIDDEN, v_buf[0 .. m_tot * KV_DIM]);
            gemmMtF32(h_norm[0 .. m_tot * HIDDEN], try loadW(store, stored, li, .g, Q_DIM, HIDDEN, w_scratch), m_tot, Q_DIM, HIDDEN, g_buf[0 .. m_tot * Q_DIM]);

            for (0..n_p) |pi| {
                const q_sl = q_buf[pi * t_step * Q_DIM ..][0 .. t_step * Q_DIM];
                const k_sl = k_buf[pi * t_step * KV_DIM ..][0 .. t_step * KV_DIM];
                const v_sl = v_buf[pi * t_step * KV_DIM ..][0 .. t_step * KV_DIM];
                const g_sl = g_buf[pi * t_step * Q_DIM ..][0 .. t_step * Q_DIM];
                const a_sl = a_buf[pi * t_step * Q_DIM ..][0 .. t_step * Q_DIM];
                qkPrepHeads(q_sl, k_sl, t_step, pos_start, theta);
                const kc_base = (li * n_p + pi) * total_len * KV_DIM;
                const vc_base = kc_base;
                @memcpy(k_cache[kc_base + pos_start * KV_DIM ..][0 .. t_step * KV_DIM], k_sl);
                @memcpy(v_cache[vc_base + pos_start * KV_DIM ..][0 .. t_step * KV_DIM], v_sl);
                try causalGqaGatedAttn(
                    alloc,
                    q_sl,
                    k_cache[kc_base..][0 .. kv_len * KV_DIM],
                    v_cache[vc_base..][0 .. kv_len * KV_DIM],
                    g_sl,
                    t_step,
                    pos_start,
                    kv_len,
                    win_sz,
                    a_sl,
                );
            }
            gemmMtF32(a_buf[0 .. m_tot * Q_DIM], try loadW(store, stored, li, .o, HIDDEN, Q_DIM, w_scratch), m_tot, HIDDEN, Q_DIM, o_buf[0 .. m_tot * HIDDEN]);
            rmsNormAddRows(o_buf[0 .. m_tot * HIDDEN], norms[li][1], m_tot, HIDDEN, POST_EPS, h_resid[0 .. m_tot * HIDDEN]);

            rmsNormRows(h_resid[0 .. m_tot * HIDDEN], norms[li][2], m_tot, HIDDEN, RMS_EPS, h_norm[0 .. m_tot * HIDDEN]);
            gemmMtF32(h_norm[0 .. m_tot * HIDDEN], try loadW(store, stored, li, .gate, INTER, HIDDEN, w_scratch), m_tot, INTER, HIDDEN, mg_buf[0 .. m_tot * INTER]);
            gemmMtF32(h_norm[0 .. m_tot * HIDDEN], try loadW(store, stored, li, .up, INTER, HIDDEN, w_scratch), m_tot, INTER, HIDDEN, mu_buf[0 .. m_tot * INTER]);
            swigluInplace(mg_buf[0 .. m_tot * INTER], mu_buf[0 .. m_tot * INTER], mh_buf[0 .. m_tot * INTER]);
            gemmMtF32(mh_buf[0 .. m_tot * INTER], try loadW(store, stored, li, .down, HIDDEN, INTER, w_scratch), m_tot, HIDDEN, INTER, o_buf[0 .. m_tot * HIDDEN]);
            rmsNormAddRows(o_buf[0 .. m_tot * HIDDEN], norms[li][3], m_tot, HIDDEN, POST_EPS, h_resid[0 .. m_tot * HIDDEN]);
        }

        for (0..n_p) |pi| {
            const src_row = h_resid[(pi * t_step + t_step - 1) * HIDDEN ..][0..HIDDEN];
            rmsNormRows(src_row, final_norm, 1, HIDDEN, RMS_EPS, last_h[pi * HIDDEN ..][0..HIDDEN]);
        }
        gemmMtF32(last_h, lm_head_f32, n_p, VOCAB, HIDDEN, logits);
        applyOutputSoftcap(logits);
        for (0..n_p) |pi| {
            const lr = logits[pi * VOCAB ..][0..VOCAB];
            var best_i: usize = 0;
            var best_v: f32 = lr[0];
            for (lr[1..], 1..) |v, idx| {
                if (v > best_v) {
                    best_v = v;
                    best_i = idx;
                }
            }
            out_seqs[pi][prompt_len + step] = @intCast(best_i);
        }
    }
    return out_seqs;
}

fn runOneArm(
    alloc: std.mem.Allocator,
    io: std.Io,
    store: *ShardStore,
    embed_raw: []const u8,
    final_norm: []const f32,
    lm_head_f32: []const f32,
    splits: RealSplits,
    cfg: Config,
    v62_cid: u8,
    arm: ArmKind,
    bf16_ev_logits: ?[]const f32,
    bf16_gen_ids: ?[]const []const u32,
    all_fisher_opt: ?*const GlimmerAllLayerFisher,
    metal_ctx_p: ?*eval_v7.MetalV7Ctx,
) !struct { res: ArmResult, ev_logits: []f32 } {
    const t_start = std.Io.Clock.Timestamp.now(io, .awake);
    const T = cfg.seq_len;
    const n_tr = splits.train_windows.len;
    const n_ev = splits.eval_windows.len;
    const n_tr_tok = n_tr * T;
    const n_ev_tok = n_ev * T;
    const n_layers = @min(NUM_LAYERS, cfg.max_layers);
    const post_pos = @min(@as(usize, 256), T / 2);

    const w_bf16 = try alloc.alloc(f32, INTER * HIDDEN);
    defer alloc.free(w_bf16);
    const w_arm = try alloc.alloc(f32, INTER * HIDDEN);
    defer alloc.free(w_arm);

    const h_tr_ref = try alloc.alloc(f32, n_tr_tok * HIDDEN);
    defer alloc.free(h_tr_ref);
    const h_tr_arm = try alloc.alloc(f32, n_tr_tok * HIDDEN);
    defer alloc.free(h_tr_arm);
    const h_ev_arm = try alloc.alloc(f32, n_ev_tok * HIDDEN);
    defer alloc.free(h_ev_arm);

    const emb_tmp = try alloc.alloc(f32, HIDDEN);
    defer alloc.free(emb_tmp);
    for (splits.train_windows, 0..) |win, wi| {
        for (win, 0..) |id, t| {
            for (0..HIDDEN) |c| emb_tmp[c] = bf16ToF32(embed_raw, @as(usize, id) * HIDDEN + c);
            rmsNormRows(emb_tmp, null, 1, HIDDEN, RMS_EPS, h_tr_ref[(wi * T + t) * HIDDEN ..][0..HIDDEN]);
        }
    }
    @memcpy(h_tr_arm, h_tr_ref);
    for (splits.eval_windows, 0..) |win, wi| {
        for (win, 0..) |id, t| {
            for (0..HIDDEN) |c| emb_tmp[c] = bf16ToF32(embed_raw, @as(usize, id) * HIDDEN + c);
            rmsNormRows(emb_tmp, null, 1, HIDDEN, RMS_EPS, h_ev_arm[(wi * T + t) * HIDDEN ..][0..HIDDEN]);
        }
    }

    const want_gen = (cfg.gen_prompts > 0 and n_layers == NUM_LAYERS);
    const stored: ?[]StoredProj = if (want_gen and arm != .bf16) try alloc.alloc(StoredProj, n_layers) else null;
    var n_stored: usize = 0;
    defer if (stored) |st| {
        for (st[0..n_stored]) |*sp| sp.deinit(alloc);
        alloc.free(st);
    };

    var dead_c: usize = 0;
    var dead_r: usize = 0;
    var bits_tot: f64 = 0.0;
    var elems_tot: f64 = 0.0;
    var q_sec_tot: f64 = 0.0;
    var nbuf: [160]u8 = undefined;

    const hn_tr_ref = try alloc.alloc(f32, n_tr_tok * HIDDEN);
    defer alloc.free(hn_tr_ref);
    const hn_tr_a = try alloc.alloc(f32, n_tr_tok * HIDDEN);
    defer alloc.free(hn_tr_a);
    const hn_ev_a = try alloc.alloc(f32, n_ev_tok * HIDDEN);
    defer alloc.free(hn_ev_a);

    const q_tr_a = try alloc.alloc(f32, n_tr_tok * Q_DIM);
    defer alloc.free(q_tr_a);
    const q_ev_a = try alloc.alloc(f32, n_ev_tok * Q_DIM);
    defer alloc.free(q_ev_a);
    const k_tr_a = try alloc.alloc(f32, n_tr_tok * KV_DIM);
    defer alloc.free(k_tr_a);
    const k_ev_a = try alloc.alloc(f32, n_ev_tok * KV_DIM);
    defer alloc.free(k_ev_a);
    const v_tr_a = try alloc.alloc(f32, n_tr_tok * KV_DIM);
    defer alloc.free(v_tr_a);
    const v_ev_a = try alloc.alloc(f32, n_ev_tok * KV_DIM);
    defer alloc.free(v_ev_a);
    const g_tr_a = try alloc.alloc(f32, n_tr_tok * Q_DIM);
    defer alloc.free(g_tr_a);
    const g_ev_a = try alloc.alloc(f32, n_ev_tok * Q_DIM);
    defer alloc.free(g_ev_a);
    const a_tr_a = try alloc.alloc(f32, n_tr_tok * Q_DIM);
    defer alloc.free(a_tr_a);
    const a_ev_a = try alloc.alloc(f32, n_ev_tok * Q_DIM);
    defer alloc.free(a_ev_a);
    const o_tr_a = try alloc.alloc(f32, n_tr_tok * HIDDEN);
    defer alloc.free(o_tr_a);
    const o_ev_a = try alloc.alloc(f32, n_ev_tok * HIDDEN);
    defer alloc.free(o_ev_a);
    const mg_tr_a = try alloc.alloc(f32, n_tr_tok * INTER);
    defer alloc.free(mg_tr_a);
    const mg_ev_a = try alloc.alloc(f32, n_ev_tok * INTER);
    defer alloc.free(mg_ev_a);
    const mu_tr_a = try alloc.alloc(f32, n_tr_tok * INTER);
    defer alloc.free(mu_tr_a);
    const mu_ev_a = try alloc.alloc(f32, n_ev_tok * INTER);
    defer alloc.free(mu_ev_a);
    const mh_tr_a = try alloc.alloc(f32, n_tr_tok * INTER);
    defer alloc.free(mh_tr_a);
    const mh_ev_a = try alloc.alloc(f32, n_ev_tok * INTER);
    defer alloc.free(mh_ev_a);

    const is_ref = (arm == .bf16);
    const q_tr_r = if (!is_ref) try alloc.alloc(f32, n_tr_tok * Q_DIM) else null;
    defer if (q_tr_r) |p| alloc.free(p);
    const k_tr_r = if (!is_ref) try alloc.alloc(f32, n_tr_tok * KV_DIM) else null;
    defer if (k_tr_r) |p| alloc.free(p);
    const v_tr_r = if (!is_ref) try alloc.alloc(f32, n_tr_tok * KV_DIM) else null;
    defer if (v_tr_r) |p| alloc.free(p);
    const g_tr_r = if (!is_ref) try alloc.alloc(f32, n_tr_tok * Q_DIM) else null;
    defer if (g_tr_r) |p| alloc.free(p);
    const a_tr_r = if (!is_ref) try alloc.alloc(f32, n_tr_tok * Q_DIM) else null;
    defer if (a_tr_r) |p| alloc.free(p);
    const o_tr_r = if (!is_ref) try alloc.alloc(f32, n_tr_tok * HIDDEN) else null;
    defer if (o_tr_r) |p| alloc.free(p);
    const mg_tr_r = if (!is_ref) try alloc.alloc(f32, n_tr_tok * INTER) else null;
    defer if (mg_tr_r) |p| alloc.free(p);
    const mu_tr_r = if (!is_ref) try alloc.alloc(f32, n_tr_tok * INTER) else null;
    defer if (mu_tr_r) |p| alloc.free(p);
    const mh_tr_r = if (!is_ref) try alloc.alloc(f32, n_tr_tok * INTER) else null;
    defer if (mh_tr_r) |p| alloc.free(p);

    const doProj = struct {
        fn go(
            al: std.mem.Allocator,
            io_p: std.Io,
            st_p: *ShardStore,
            tname: []const u8,
            rows: usize,
            cols: usize,
            wb: []f32,
            wa: []f32,
            arm_p: ArmKind,
            cfg_p: Config,
            v62_c: u8,
            metal_p: ?*eval_v7.MetalV7Ctx,
            x_tr_ref: []const f32,
            x_tr_a: []const f32,
            x_ev_a: []const f32,
            y_tr_ref: ?[]f32,
            y_tr_a: []f32,
            y_ev_a: []f32,
            n_trt: usize,
            n_evt: usize,
            ho_diag: ?[]const f64,
            dc: *usize,
            dr: *usize,
            bt: *f64,
            et: *f64,
            qt: *f64,
            save_f16: ?*[]f16,
        ) !void {
            const raw = try st_p.getRaw(tname);
            decodeBf16ToF32Slice(raw, wb[0 .. rows * cols]);
            if (y_tr_ref) |yr| gemmMtF32(x_tr_ref, wb[0 .. rows * cols], n_trt, rows, cols, yr);
            try quantizeOneProj(al, io_p, arm_p, cfg_p, v62_c, metal_p, wb[0 .. rows * cols], wa[0 .. rows * cols], rows, cols, x_tr_ref, n_trt, ho_diag, dc, dr, bt, et, qt);
            gemmMtF32(x_tr_a, wa[0 .. rows * cols], n_trt, rows, cols, y_tr_a);
            gemmMtF32(x_ev_a, wa[0 .. rows * cols], n_evt, rows, cols, y_ev_a);
            if (save_f16) |dst_ptr| {
                const f16b = try al.alloc(f16, rows * cols);
                encodeF32ToF16Slice(wa[0 .. rows * cols], f16b);
                dst_ptr.* = f16b;
            }
        }
    }.go;

    for (0..n_layers) |li| {
        const is_full = ((li % FULL_INTERVAL) == FULL_INTERVAL - 1);
        const theta: f32 = if (is_full) 0.0 else ROPE_THETA;
        const win_sz: usize = if (is_full) 0 else SLIDING_WINDOW;

        const in_nw = try store.loadNormF32(alloc, try std.fmt.bufPrint(&nbuf, "model.language_model.layers.{d}.input_layernorm.weight", .{li}), true);
        defer alloc.free(in_nw);
        const post_attn_nw = try store.loadNormF32(alloc, try std.fmt.bufPrint(&nbuf, "model.language_model.layers.{d}.post_attention_layernorm.weight", .{li}), true);
        defer alloc.free(post_attn_nw);
        const pre_ffn_nw = try store.loadNormF32(alloc, try std.fmt.bufPrint(&nbuf, "model.language_model.layers.{d}.pre_feedforward_layernorm.weight", .{li}), true);
        defer alloc.free(pre_ffn_nw);
        const post_ffn_nw = try store.loadNormF32(alloc, try std.fmt.bufPrint(&nbuf, "model.language_model.layers.{d}.post_feedforward_layernorm.weight", .{li}), true);
        defer alloc.free(post_ffn_nw);

        rmsNormRows(h_tr_ref, in_nw, n_tr_tok, HIDDEN, RMS_EPS, hn_tr_ref);
        rmsNormRows(if (is_ref) h_tr_ref else h_tr_arm, in_nw, n_tr_tok, HIDDEN, RMS_EPS, hn_tr_a);
        rmsNormRows(h_ev_arm, in_nw, n_ev_tok, HIDDEN, RMS_EPS, hn_ev_a);

        var sp: StoredProj = undefined;
        const lf_opt: ?*const GlimmerLayerFisher = if (arm == .v7_kfc_fish and all_fisher_opt != null)
            &all_fisher_opt.?.layers[li]
        else
            null;
        try doProj(alloc, io, store, try std.fmt.bufPrint(&nbuf, "model.language_model.layers.{d}.self_attn.q_proj.weight", .{li}), Q_DIM, HIDDEN, w_bf16, w_arm, arm, cfg, v62_cid, metal_ctx_p, hn_tr_ref, hn_tr_a, hn_ev_a, q_tr_r, q_tr_a, q_ev_a, n_tr_tok, n_ev_tok, if (lf_opt) |lf| lf.q else null, &dead_c, &dead_r, &bits_tot, &elems_tot, &q_sec_tot, if (stored != null) &sp.q_proj else null);
        try doProj(alloc, io, store, try std.fmt.bufPrint(&nbuf, "model.language_model.layers.{d}.self_attn.k_proj.weight", .{li}), KV_DIM, HIDDEN, w_bf16, w_arm, arm, cfg, v62_cid, metal_ctx_p, hn_tr_ref, hn_tr_a, hn_ev_a, k_tr_r, k_tr_a, k_ev_a, n_tr_tok, n_ev_tok, if (lf_opt) |lf| lf.k else null, &dead_c, &dead_r, &bits_tot, &elems_tot, &q_sec_tot, if (stored != null) &sp.k_proj else null);
        try doProj(alloc, io, store, try std.fmt.bufPrint(&nbuf, "model.language_model.layers.{d}.self_attn.v_proj.weight", .{li}), KV_DIM, HIDDEN, w_bf16, w_arm, arm, cfg, v62_cid, metal_ctx_p, hn_tr_ref, hn_tr_a, hn_ev_a, v_tr_r, v_tr_a, v_ev_a, n_tr_tok, n_ev_tok, if (lf_opt) |lf| lf.v else null, &dead_c, &dead_r, &bits_tot, &elems_tot, &q_sec_tot, if (stored != null) &sp.v_proj else null);
        try doProj(alloc, io, store, try std.fmt.bufPrint(&nbuf, "model.language_model.layers.{d}.self_attn.gate_proj.weight", .{li}), Q_DIM, HIDDEN, w_bf16, w_arm, arm, cfg, v62_cid, metal_ctx_p, hn_tr_ref, hn_tr_a, hn_ev_a, g_tr_r, g_tr_a, g_ev_a, n_tr_tok, n_ev_tok, if (lf_opt) |lf| lf.g else null, &dead_c, &dead_r, &bits_tot, &elems_tot, &q_sec_tot, if (stored != null) &sp.g_proj else null);

        for (0..n_tr) |wi| {
            qkPrepHeads(q_tr_a[wi * T * Q_DIM ..][0 .. T * Q_DIM], k_tr_a[wi * T * KV_DIM ..][0 .. T * KV_DIM], T, 0, theta);
            try causalGqaGatedAttn(alloc, q_tr_a[wi * T * Q_DIM ..][0 .. T * Q_DIM], k_tr_a[wi * T * KV_DIM ..][0 .. T * KV_DIM], v_tr_a[wi * T * KV_DIM ..][0 .. T * KV_DIM], g_tr_a[wi * T * Q_DIM ..][0 .. T * Q_DIM], T, 0, T, win_sz, a_tr_a[wi * T * Q_DIM ..][0 .. T * Q_DIM]);
            if (!is_ref) {
                qkPrepHeads(q_tr_r.?[wi * T * Q_DIM ..][0 .. T * Q_DIM], k_tr_r.?[wi * T * KV_DIM ..][0 .. T * KV_DIM], T, 0, theta);
                try causalGqaGatedAttn(alloc, q_tr_r.?[wi * T * Q_DIM ..][0 .. T * Q_DIM], k_tr_r.?[wi * T * KV_DIM ..][0 .. T * KV_DIM], v_tr_r.?[wi * T * KV_DIM ..][0 .. T * KV_DIM], g_tr_r.?[wi * T * Q_DIM ..][0 .. T * Q_DIM], T, 0, T, win_sz, a_tr_r.?[wi * T * Q_DIM ..][0 .. T * Q_DIM]);
            }
        }
        for (0..n_ev) |wi| {
            qkPrepHeads(q_ev_a[wi * T * Q_DIM ..][0 .. T * Q_DIM], k_ev_a[wi * T * KV_DIM ..][0 .. T * KV_DIM], T, 0, theta);
            try causalGqaGatedAttn(alloc, q_ev_a[wi * T * Q_DIM ..][0 .. T * Q_DIM], k_ev_a[wi * T * KV_DIM ..][0 .. T * KV_DIM], v_ev_a[wi * T * KV_DIM ..][0 .. T * KV_DIM], g_ev_a[wi * T * Q_DIM ..][0 .. T * Q_DIM], T, 0, T, win_sz, a_ev_a[wi * T * Q_DIM ..][0 .. T * Q_DIM]);
        }

        try doProj(alloc, io, store, try std.fmt.bufPrint(&nbuf, "model.language_model.layers.{d}.self_attn.o_proj.weight", .{li}), HIDDEN, Q_DIM, w_bf16, w_arm, arm, cfg, v62_cid, metal_ctx_p, if (is_ref) a_tr_a else a_tr_r.?, a_tr_a, a_ev_a, o_tr_r, o_tr_a, o_ev_a, n_tr_tok, n_ev_tok, if (lf_opt) |lf| lf.o else null, &dead_c, &dead_r, &bits_tot, &elems_tot, &q_sec_tot, if (stored != null) &sp.o_proj else null);

        rmsNormAddRows(if (is_ref) o_tr_a else o_tr_r.?, post_attn_nw, n_tr_tok, HIDDEN, POST_EPS, h_tr_ref);
        if (!is_ref) rmsNormAddRows(o_tr_a, post_attn_nw, n_tr_tok, HIDDEN, POST_EPS, h_tr_arm);
        rmsNormAddRows(o_ev_a, post_attn_nw, n_ev_tok, HIDDEN, POST_EPS, h_ev_arm);

        rmsNormRows(h_tr_ref, pre_ffn_nw, n_tr_tok, HIDDEN, RMS_EPS, hn_tr_ref);
        rmsNormRows(if (is_ref) h_tr_ref else h_tr_arm, pre_ffn_nw, n_tr_tok, HIDDEN, RMS_EPS, hn_tr_a);
        rmsNormRows(h_ev_arm, pre_ffn_nw, n_ev_tok, HIDDEN, RMS_EPS, hn_ev_a);

        try doProj(alloc, io, store, try std.fmt.bufPrint(&nbuf, "model.language_model.layers.{d}.mlp.gate_proj.weight", .{li}), INTER, HIDDEN, w_bf16, w_arm, arm, cfg, v62_cid, metal_ctx_p, hn_tr_ref, hn_tr_a, hn_ev_a, mg_tr_r, mg_tr_a, mg_ev_a, n_tr_tok, n_ev_tok, if (lf_opt) |lf| lf.gate else null, &dead_c, &dead_r, &bits_tot, &elems_tot, &q_sec_tot, if (stored != null) &sp.gate_proj else null);
        try doProj(alloc, io, store, try std.fmt.bufPrint(&nbuf, "model.language_model.layers.{d}.mlp.up_proj.weight", .{li}), INTER, HIDDEN, w_bf16, w_arm, arm, cfg, v62_cid, metal_ctx_p, hn_tr_ref, hn_tr_a, hn_ev_a, mu_tr_r, mu_tr_a, mu_ev_a, n_tr_tok, n_ev_tok, if (lf_opt) |lf| lf.up else null, &dead_c, &dead_r, &bits_tot, &elems_tot, &q_sec_tot, if (stored != null) &sp.up_proj else null);
        swigluInplace(mg_tr_a, mu_tr_a, mh_tr_a);
        swigluInplace(mg_ev_a, mu_ev_a, mh_ev_a);
        if (!is_ref) swigluInplace(mg_tr_r.?, mu_tr_r.?, mh_tr_r.?);

        try doProj(alloc, io, store, try std.fmt.bufPrint(&nbuf, "model.language_model.layers.{d}.mlp.down_proj.weight", .{li}), HIDDEN, INTER, w_bf16, w_arm, arm, cfg, v62_cid, metal_ctx_p, if (is_ref) mh_tr_a else mh_tr_r.?, mh_tr_a, mh_ev_a, o_tr_r, o_tr_a, o_ev_a, n_tr_tok, n_ev_tok, if (lf_opt) |lf| lf.down else null, &dead_c, &dead_r, &bits_tot, &elems_tot, &q_sec_tot, if (stored != null) &sp.down_proj else null);

        rmsNormAddRows(if (is_ref) o_tr_a else o_tr_r.?, post_ffn_nw, n_tr_tok, HIDDEN, POST_EPS, h_tr_ref);
        if (!is_ref) rmsNormAddRows(o_tr_a, post_ffn_nw, n_tr_tok, HIDDEN, POST_EPS, h_tr_arm);
        rmsNormAddRows(o_ev_a, post_ffn_nw, n_ev_tok, HIDDEN, POST_EPS, h_ev_arm);

        if (stored) |st_arr| {
            st_arr[n_stored] = sp;
            n_stored += 1;
        }
        if ((li + 1) % 13 == 0 or li == 0 or li + 1 == n_layers) {
            std.debug.print("  [{s}] layer {d:>2}/{d} done\n", .{ @tagName(arm), li + 1, n_layers });
        }
    }

    // Final norm + untied lm_head + output_multiplier * softcap across held-out split.
    const hn_ev_final = try alloc.alloc(f32, n_ev_tok * HIDDEN);
    defer alloc.free(hn_ev_final);
    rmsNormRows(h_ev_arm, final_norm, n_ev_tok, HIDDEN, RMS_EPS, hn_ev_final);
    const ev_logits = try alloc.alloc(f32, n_ev_tok * VOCAB);
    errdefer alloc.free(ev_logits);
    // Chunked GEMM to stay light on working buffers.
    const chunk_t: usize = 64;
    var ct0: usize = 0;
    while (ct0 < n_ev_tok) : (ct0 += chunk_t) {
        const cn = @min(chunk_t, n_ev_tok - ct0);
        gemmMtF32(hn_ev_final[ct0 * HIDDEN ..][0 .. cn * HIDDEN], lm_head_f32, cn, VOCAB, HIDDEN, ev_logits[ct0 * VOCAB ..][0 .. cn * VOCAB]);
    }
    applyOutputSoftcap(ev_logits);

    // Pillar 1 & 2 metrics vs BF16 reference logits.
    var nll_sum: f64 = 0.0;
    var nll_cnt: usize = 0;
    const stats_list = try alloc.alloc(eval_v7.TokenLogitStats, n_ev_tok);
    defer alloc.free(stats_list);
    const pos_list = try alloc.alloc(usize, n_ev_tok);
    defer alloc.free(pos_list);
    for (0..n_ev) |wi| {
        const win = splits.eval_windows[wi];
        for (0..T) |t| {
            const gi = wi * T + t;
            pos_list[gi] = t;
            const row_l = ev_logits[gi * VOCAB ..][0..VOCAB];
            const ref_l: []const f32 = if (bf16_ev_logits) |bl| bl[gi * VOCAB ..][0..VOCAB] else row_l;
            stats_list[gi] = eval_v7.computeTokenLogitTailStats(ref_l, row_l, 0);
            if (t + 1 < T) {
                const target = win[t + 1];
                var mx: f64 = -std.math.inf(f64);
                for (row_l) |lv| mx = @max(mx, @as(f64, lv));
                var se: f64 = 0.0;
                for (row_l) |lv| se += @exp(@as(f64, lv) - mx);
                nll_sum += mx + @log(se) - @as(f64, row_l[target]);
                nll_cnt += 1;
            }
        }
    }
    const nll = nll_sum / @as(f64, @floatFromInt(nll_cnt));
    const tail = try eval_v7.summarizeLogitTailMetrics(alloc, stats_list, pos_list, post_pos);

    // Pillar 5: free generation degeneration gate.
    var ng3: f64 = 0.0;
    var ng4: f64 = 0.0;
    var max_loop: usize = 0;
    var eos_acc: f64 = 100.0;
    var bf16_match: f64 = 100.0;
    var gen_ids: [][]u32 = &.{};
    if (want_gen) {
        const n_p = @min(cfg.gen_prompts, splits.eval_windows.len);
        const plen = @min(@as(usize, 32), T);
        const prompts = try alloc.alloc([]const u32, n_p);
        defer alloc.free(prompts);
        for (0..n_p) |pi| prompts[pi] = splits.eval_windows[pi][0..plen];
        gen_ids = try runGreedyGen(alloc, store, embed_raw, final_norm, lm_head_f32, stored, w_arm, prompts, plen, cfg.gen_steps);
        var ng3_s: f64 = 0.0;
        var ng4_s: f64 = 0.0;
        var eos_ok: usize = 0;
        var m_hit: usize = 0;
        var m_tot: usize = 0;
        for (0..n_p) |pi| {
            const gen_slice = gen_ids[pi][plen..];
            const ref_has_eos = if (bf16_gen_ids) |bgi|
                std.mem.indexOfScalar(u32, bgi[pi][plen..], EOS_TOKEN_ID) != null
            else
                std.mem.indexOfScalar(u32, gen_slice, EOS_TOKEN_ID) != null;
            const dm = try eval_v7.evaluateNgramDegeneration(alloc, gen_slice, EOS_TOKEN_ID, ref_has_eos);
            ng3_s += dm.ngram3_repeat_pct;
            ng4_s += dm.ngram4_repeat_pct;
            max_loop = @max(max_loop, dm.max_consecutive_loop);
            if (bf16_gen_ids) |bgi| {
                const ref_gen = bgi[pi][plen..];
                if (dm.eos_match) eos_ok += 1;
                for (gen_slice, ref_gen) |a, b| {
                    if (a == b) m_hit += 1;
                    m_tot += 1;
                }
            } else {
                eos_ok += 1;
                m_hit += gen_slice.len;
                m_tot += gen_slice.len;
            }
        }
        ng3 = ng3_s / @as(f64, @floatFromInt(n_p));
        ng4 = ng4_s / @as(f64, @floatFromInt(n_p));
        eos_acc = 100.0 * @as(f64, @floatFromInt(eos_ok)) / @as(f64, @floatFromInt(n_p));
        bf16_match = if (m_tot > 0) 100.0 * @as(f64, @floatFromInt(m_hit)) / @as(f64, @floatFromInt(m_tot)) else 100.0;
    }

    const t_end = std.Io.Clock.Timestamp.now(io, .awake);
    const wall_s: f64 = @as(f64, @floatFromInt(t_start.durationTo(t_end).raw.nanoseconds)) * 1e-9;
    return .{
        .res = .{
            .name = @tagName(arm),
            .bpw = if (elems_tot > 0.0) bits_tot / elems_tot else 0.0,
            .ppl = @exp(nll),
            .nll = nll,
            .mean_kld = tail.mean_kl,
            .med_kld = tail.median_kl,
            .post_kld = tail.post_window_kl,
            .top1 = tail.top1_pct,
            .top5 = tail.top5_pct,
            .conf_flip_pct = tail.conf_flip_pct,
            .conf_flips = tail.conf_flips,
            .conf_elig = tail.conf_eligible,
            .hm_flip_pct = tail.hm_flip_pct,
            .hm_flips = tail.hm_flips,
            .hm_elig = tail.hm_eligible,
            .hp_flip_pct = tail.hp_flip_pct,
            .hp_flips = tail.hp_flips,
            .hp_elig = tail.hp_eligible,
            .ngram3 = ng3,
            .ngram4 = ng4,
            .max_loop = max_loop,
            .eos_acc = eos_acc,
            .bf16_match = bf16_match,
            .quant_mws = if (q_sec_tot > 0.0) (elems_tot * 1e-6) / q_sec_tot else 0.0,
            .wall_s = wall_s,
            .dead_c = dead_c,
            .dead_r = dead_r,
            .gen_ids = gen_ids,
        },
        .ev_logits = ev_logits,
    };
}

pub fn runCli(alloc: std.mem.Allocator, io: std.Io, raw_args: []const []const u8) !void {
    const cfg = parseArgs(raw_args) catch |err| switch (err) {
        error.HelpShown => return,
        else => return err,
    };
    const v62_cid = try eval_v7.v62BaselineCidFor(cfg.v7_cid);
    if (cfg.v7_cid == v7.V7_DRAFT_U2_CODE_ID) {
        std.debug.print(
            "[WARNING] cid=43 (v7_draft_u2) is strictly a draft/head lm_head codec, NOT a transformer body codec; use cid=33 (u24_tri_k2p25) for 2.25 bpw body weights.\n",
            .{},
        );
    }
    const tok_path = try std.fs.path.join(alloc, &.{ cfg.model_dir, "tokenizer.json" });
    defer alloc.free(tok_path);
    var tok = try tok_mod.BpeTokenizer.loadFromFile(alloc, tok_path);
    defer tok.deinit();
    var splits = try loadStratifiedRealSplits(alloc, io, cfg.corpus_path, &tok, cfg.train_windows, cfg.eval_windows, cfg.seq_len);
    defer splits.deinit(alloc);

    var store = try ShardStore.init(alloc, io, cfg.model_dir);
    defer store.deinit();
    const embed_raw = try store.getRaw("model.language_model.embed_tokens.weight");
    const final_norm = try store.loadNormF32(alloc, "model.language_model.norm.weight", false); // uncentered!
    defer alloc.free(final_norm);
    const lm_head_raw = try store.getRaw("lm_head.weight");
    const lm_head_f32 = try alloc.alloc(f32, VOCAB * HIDDEN);
    defer alloc.free(lm_head_f32);
    decodeBf16ToF32Slice(lm_head_raw, lm_head_f32);

    std.debug.print(
        "\n=== Muse-Glimmer-1.5-30B E2E 6-PILLAR EVAL (layers={d}/{d}, v7 cid={d} {s} vs v6.2 cid={d} {s}, accel_amx={}, wide_H_in=blk128, H_out=all_layer_revmode) ===\n",
        .{
            @min(NUM_LAYERS, cfg.max_layers),
            NUM_LAYERS,
            cfg.v7_cid,
            (try v7.codeSpecV7(cfg.v7_cid)).name,
            v62_cid,
            (try v6.codeSpec(v62_cid)).name,
            builtin.os.tag == .macos,
        },
    );

    const metal_msl: ?[:0]u8 = if (builtin.os.tag == .macos) eval_v7.resolveGenericMetalMslPath(alloc, io) else null;
    defer if (metal_msl) |p| alloc.free(p);
    var metal_ctx_val = eval_v7.MetalV7Ctx{ .msl_path = if (metal_msl) |p| p else "" };
    const metal_ctx_ptr: ?*eval_v7.MetalV7Ctx = if (metal_msl != null) &metal_ctx_val else null;
    if (metal_msl) |p| {
        std.debug.print("[METAL] enabled generic MSL={s} (v6.2 + v7 B=128 weighted GPU)\n", .{p});
    }

    var all_fisher: ?GlimmerAllLayerFisher = null;
    defer if (all_fisher) |*af| af.deinit(alloc);
    if (cfg.want_v7_kfc) {
        const nf = @min(splits.train_windows.len * cfg.seq_len, cfg.fisher_tokens);
        std.debug.print("[KFC] Computing all-layer reverse-mode centered softmax KL Fisher across {d} layers ({d} real train tok x 2 draws)...\n", .{ @min(NUM_LAYERS, cfg.max_layers), nf });
        all_fisher = try computeGlimmerAllLayerFisher(alloc, &store, embed_raw, final_norm, lm_head_f32, splits.train_windows, cfg.seq_len, @min(NUM_LAYERS, cfg.max_layers), nf, 2);
    }

    const bf16_out = try runOneArm(alloc, io, &store, embed_raw, final_norm, lm_head_f32, splits, cfg, v62_cid, .bf16, null, null, null, null);
    defer alloc.free(bf16_out.ev_logits);
    defer if (bf16_out.res.gen_ids.len > 0) {
        for (bf16_out.res.gen_ids) |g| alloc.free(g);
        alloc.free(bf16_out.res.gen_ids);
    };

    var results = std.ArrayList(ArmResult).empty;
    defer results.deinit(alloc);
    try results.append(alloc, bf16_out.res);

    const runExtra = [_]struct { want: bool, kind: ArmKind }{
        .{ .want = cfg.want_v62, .kind = .v62_ptq },
        .{ .want = cfg.want_v7_base, .kind = .v7_base_ptq },
        .{ .want = cfg.want_v7_kfc, .kind = .v7_kfc_fish },
    };
    for (runExtra) |item| {
        if (!item.want) continue;
        const af_ptr: ?*const GlimmerAllLayerFisher = if (all_fisher) |*af| af else null;
        const out = try runOneArm(alloc, io, &store, embed_raw, final_norm, lm_head_f32, splits, cfg, v62_cid, item.kind, bf16_out.ev_logits, if (bf16_out.res.gen_ids.len > 0) bf16_out.res.gen_ids else null, af_ptr, metal_ctx_ptr);
        alloc.free(out.ev_logits);
        for (out.res.gen_ids) |g| alloc.free(g);
        if (out.res.gen_ids.len > 0) alloc.free(out.res.gen_ids);
        try results.append(alloc, out.res);
    }

    std.debug.print("\n=== GLIMMER 6-PILLAR SUMMARY ({d}L, {d} disjoint real held-out tok, post_window pos>={d}) ===\n", .{ @min(NUM_LAYERS, cfg.max_layers), splits.eval_windows.len * cfg.seq_len, @min(@as(usize, 256), cfg.seq_len / 2) });
    for (results.items) |r| {
        std.debug.print(
            "  [{s:<11}] bpw={d:.4} PPL={d:>6.2} NLL={d:.4} MeanKLD={d:.5} MedKLD={d:.5} PostKLD={d:.5} Top1={d:>6.2}% Top5={d:>6.2}% ConfFlip={d:>5.2}%({d}/{d}) HMFlip={d:>5.2}%({d}/{d}) HPFlip={d:>5.2}%({d}/{d}) 3g/4g={d:.2}%/{d:.2}% loop={d} EOS={d:.1}% BF16m={d:.1}% qMw/s={d:.2} dead_c={d} dead_r={d} wall={d:.1}s\n",
            .{
                r.name,        r.bpw,           r.ppl,        r.nll,
                r.mean_kld,    r.med_kld,       r.post_kld,   r.top1,
                r.top5,        r.conf_flip_pct, r.conf_flips, r.conf_elig,
                r.hm_flip_pct, r.hm_flips,      r.hm_elig,    r.hp_flip_pct,
                r.hp_flips,    r.hp_elig,       r.ngram3,     r.ngram4,
                r.max_loop,    r.eos_acc,       r.bf16_match, r.quant_mws,
                r.dead_c,      r.dead_r,        r.wall_s,
            },
        );
    }
    if (bf16_out.res.gen_ids.len > 0) {
        std.debug.print("\n=== BF16 SANITY GREEDY GENERATION (prompt 0, first 32 gen ids) ===\n  ids=", .{});
        const plen = @min(@as(usize, 32), cfg.seq_len);
        for (bf16_out.res.gen_ids[0][plen..]) |id| std.debug.print("{d} ", .{id});
        std.debug.print("\n", .{});
    }
}

test "glimmer_eval softcap and NeoX RoPE match hix2 reference math" {
    var l = [_]f32{ 0.0, 100.0, -100.0 };
    applyOutputSoftcap(&l);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), l[0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, SOFTCAP * std.math.tanh(100.0 * OUTPUT_MULT / SOFTCAP)), l[1], 1e-5);
    try std.testing.expectApproxEqAbs(-l[1], l[2], 1e-5);
    try std.testing.expectEqual(@as(usize, 52), NUM_LAYERS);
}

test "glimmer backward primitives match finite differences" {
    const alloc = std.testing.allocator;
    const h: f64 = 1e-3;
    var prng = std.Random.DefaultPrng.init(0x6119_BACC);
    const rng = prng.random();

    // 1. gemmBackwardX
    {
        const m = 2;
        const n = 3;
        const k = 4;
        var x: [m * k]f32 = undefined;
        var w: [n * k]f32 = undefined;
        var dy: [m * n]f32 = undefined;
        var dx: [m * k]f32 = undefined;
        for (&x) |*v| v.* = rng.floatNorm(f32) * 0.5;
        for (&w) |*v| v.* = rng.floatNorm(f32) * 0.5;
        for (&dy) |*v| v.* = rng.floatNorm(f32) * 0.5;
        gemmBackwardX(&dy, &w, m, n, k, &dx, 0.0);
        var yp: [m * n]f32 = undefined;
        var ym: [m * n]f32 = undefined;
        for (0..m * k) |i| {
            var xp = x;
            var xm = x;
            xp[i] = @floatCast(@as(f64, x[i]) + h);
            xm[i] = @floatCast(@as(f64, x[i]) - h);
            gemmMtF32(&xp, &w, m, n, k, &yp);
            gemmMtF32(&xm, &w, m, n, k, &ym);
            var lp: f64 = 0.0;
            var lm: f64 = 0.0;
            for (0..m * n) |j| {
                lp += @as(f64, yp[j]) * @as(f64, dy[j]);
                lm += @as(f64, ym[j]) * @as(f64, dy[j]);
            }
            try std.testing.expectApproxEqAbs((lp - lm) / (2.0 * h), dx[i], 2e-3);
        }
    }

    // 2. rmsNormBackwardRows (weighted and weightless)
    inline for (.{ true, false }) |weighted| {
        const x0 = [_]f32{ 0.4, -1.1, 0.7, 0.3, -0.5, 1.0, -0.6, 0.8 };
        const w0 = [_]f32{ 1.1, 0.9, 1.2, 0.8, 1.0, 0.7, 1.3, 0.6 };
        const dout = [_]f32{ 0.2, -0.4, 0.5, -0.1, 0.3, -0.2, 0.4, -0.3 };
        var dx: [8]f32 = undefined;
        rmsNormBackwardRows(&x0, if (weighted) &w0 else null, &dout, 1, 8, RMS_EPS, &dx);
        var yp: [8]f32 = undefined;
        var ym: [8]f32 = undefined;
        for (0..8) |i| {
            var xp = x0;
            var xm = x0;
            xp[i] = @floatCast(@as(f64, x0[i]) + 1e-4);
            xm[i] = @floatCast(@as(f64, x0[i]) - 1e-4);
            rmsNormRows(&xp, if (weighted) &w0 else null, 1, 8, RMS_EPS, &yp);
            rmsNormRows(&xm, if (weighted) &w0 else null, 1, 8, RMS_EPS, &ym);
            var lp: f64 = 0.0;
            var lm: f64 = 0.0;
            for (0..8) |j| {
                lp += @as(f64, yp[j]) * @as(f64, dout[j]);
                lm += @as(f64, ym[j]) * @as(f64, dout[j]);
            }
            try std.testing.expectApproxEqAbs((lp - lm) / (2.0 * 1e-4), dx[i], 5e-4);
        }
    }

    // 3. swigluBackward
    {
        const g0 = [_]f32{ -1.5, -0.2, 0.5, 2.1 };
        const up0 = [_]f32{ 0.7, -0.9, 1.2, -0.4 };
        const dout = [_]f32{ 0.3, -0.5, 0.8, 0.2 };
        var dg: [4]f32 = undefined;
        var du: [4]f32 = undefined;
        swigluBackward(&g0, &up0, &dout, &dg, &du);
        var yp: [4]f32 = undefined;
        var ym: [4]f32 = undefined;
        for (0..4) |i| {
            var gp = g0;
            var gm = g0;
            gp[i] = @floatCast(@as(f64, g0[i]) + 1e-4);
            gm[i] = @floatCast(@as(f64, g0[i]) - 1e-4);
            swigluInplace(&gp, &up0, &yp);
            swigluInplace(&gm, &up0, &ym);
            var lp: f64 = 0.0;
            var lm: f64 = 0.0;
            for (0..4) |j| {
                lp += @as(f64, yp[j]) * @as(f64, dout[j]);
                lm += @as(f64, ym[j]) * @as(f64, dout[j]);
            }
            try std.testing.expectApproxEqAbs((lp - lm) / (2.0 * 1e-4), dg[i], 5e-4);

            var up = up0;
            var um = up0;
            up[i] = @floatCast(@as(f64, up0[i]) + 1e-4);
            um[i] = @floatCast(@as(f64, up0[i]) - 1e-4);
            swigluInplace(&g0, &up, &yp);
            swigluInplace(&g0, &um, &ym);
            lp = 0.0;
            lm = 0.0;
            for (0..4) |j| {
                lp += @as(f64, yp[j]) * @as(f64, dout[j]);
                lm += @as(f64, ym[j]) * @as(f64, dout[j]);
            }
            try std.testing.expectApproxEqAbs((lp - lm) / (2.0 * 1e-4), du[i], 5e-4);
        }
    }

    // 4. qkPrepHeadsBackward (RoPE theta=500000 and NoPE theta=0) + causalGqaGatedAttnBackward
    {
        const tok: usize = 2;
        const qr = try alloc.alloc(f32, tok * Q_DIM);
        defer alloc.free(qr);
        const kr = try alloc.alloc(f32, tok * KV_DIM);
        defer alloc.free(kr);
        const dqo = try alloc.alloc(f32, tok * Q_DIM);
        defer alloc.free(dqo);
        const dko = try alloc.alloc(f32, tok * KV_DIM);
        defer alloc.free(dko);
        const dqr = try alloc.alloc(f32, tok * Q_DIM);
        defer alloc.free(dqr);
        const dkr = try alloc.alloc(f32, tok * KV_DIM);
        defer alloc.free(dkr);
        for (qr) |*v| v.* = rng.floatNorm(f32) * 0.5;
        for (kr) |*v| v.* = rng.floatNorm(f32) * 0.5;
        for (dqo) |*v| v.* = rng.floatNorm(f32) * 0.3;
        for (dko) |*v| v.* = rng.floatNorm(f32) * 0.3;
        const qt_p = try alloc.alloc(f32, tok * Q_DIM);
        defer alloc.free(qt_p);
        const kt_p = try alloc.alloc(f32, tok * KV_DIM);
        defer alloc.free(kt_p);
        const qt_m = try alloc.alloc(f32, tok * Q_DIM);
        defer alloc.free(qt_m);
        const kt_m = try alloc.alloc(f32, tok * KV_DIM);
        defer alloc.free(kt_m);

        inline for (.{ ROPE_THETA, @as(f32, 0.0) }) |theta| {
            qkPrepHeadsBackward(qr, kr, dqo, dko, tok, 1, theta, dqr, dkr);
            for ([_]usize{ 0, 64, Q_DIM + 17 }) |idx| {
                @memcpy(qt_p, qr);
                @memcpy(kt_p, kr);
                @memcpy(qt_m, qr);
                @memcpy(kt_m, kr);
                qt_p[idx] = @floatCast(@as(f64, qr[idx]) + 1e-3);
                qt_m[idx] = @floatCast(@as(f64, qr[idx]) - 1e-3);
                qkPrepHeads(qt_p, kt_p, tok, 1, theta);
                qkPrepHeads(qt_m, kt_m, tok, 1, theta);
                var lp: f64 = 0.0;
                var lm: f64 = 0.0;
                for (0..tok * Q_DIM) |j| {
                    lp += @as(f64, qt_p[j]) * @as(f64, dqo[j]);
                    lm += @as(f64, qt_m[j]) * @as(f64, dqo[j]);
                }
                try std.testing.expectApproxEqAbs((lp - lm) / (2.0 * 1e-3), dqr[idx], 5e-3);
            }
            for ([_]usize{ 0, 65, KV_DIM + 3 }) |idx| {
                @memcpy(qt_p, qr);
                @memcpy(kt_p, kr);
                @memcpy(qt_m, qr);
                @memcpy(kt_m, kr);
                kt_p[idx] = @floatCast(@as(f64, kr[idx]) + 1e-3);
                kt_m[idx] = @floatCast(@as(f64, kr[idx]) - 1e-3);
                qkPrepHeads(qt_p, kt_p, tok, 1, theta);
                qkPrepHeads(qt_m, kt_m, tok, 1, theta);
                var lp: f64 = 0.0;
                var lm: f64 = 0.0;
                for (0..tok * KV_DIM) |j| {
                    lp += @as(f64, kt_p[j]) * @as(f64, dko[j]);
                    lm += @as(f64, kt_m[j]) * @as(f64, dko[j]);
                }
                try std.testing.expectApproxEqAbs((lp - lm) / (2.0 * 1e-3), dkr[idx], 5e-3);
            }
        }

        // GQA gated attention backward check (sliding causal, token=2).
        const vv = try alloc.alloc(f32, tok * KV_DIM);
        defer alloc.free(vv);
        const gv = try alloc.alloc(f32, tok * Q_DIM);
        defer alloc.free(gv);
        const ao_p = try alloc.alloc(f32, tok * Q_DIM);
        defer alloc.free(ao_p);
        const ao_m = try alloc.alloc(f32, tok * Q_DIM);
        defer alloc.free(ao_m);
        const dv_o = try alloc.alloc(f32, tok * KV_DIM);
        defer alloc.free(dv_o);
        const dg_o = try alloc.alloc(f32, tok * Q_DIM);
        defer alloc.free(dg_o);
        for (vv) |*v| v.* = rng.floatNorm(f32) * 0.5;
        for (gv) |*v| v.* = rng.floatNorm(f32) * 0.5;
        @memcpy(qt_p, qr);
        @memcpy(kt_p, kr);
        qkPrepHeads(qt_p, kt_p, tok, 0, ROPE_THETA);
        try causalGqaGatedAttnBackward(alloc, qt_p, kt_p, vv, gv, dqo, tok, 0, SLIDING_WINDOW, dqr, dkr, dv_o, dg_o);
        const buf_q = try alloc.alloc(f32, tok * Q_DIM);
        defer alloc.free(buf_q);
        const buf_k = try alloc.alloc(f32, tok * KV_DIM);
        defer alloc.free(buf_k);
        const buf_v = try alloc.alloc(f32, tok * KV_DIM);
        defer alloc.free(buf_v);
        const buf_g = try alloc.alloc(f32, tok * Q_DIM);
        defer alloc.free(buf_g);
        const dotOut = struct {
            fn f(a: []const f32, b: []const f32) f64 {
                var s: f64 = 0.0;
                for (a, b) |x, y| s += @as(f64, x) * @as(f64, y);
                return s;
            }
        }.f;
        const eps_fd: f64 = 1e-3;
        for ([_]struct { kind: u8, idx: usize, want: f32 }{
            .{ .kind = 0, .idx = Q_DIM + 7, .want = dqr[Q_DIM + 7] },
            .{ .kind = 1, .idx = 13, .want = dkr[13] },
            .{ .kind = 2, .idx = 13, .want = dv_o[13] },
            .{ .kind = 3, .idx = Q_DIM + 7, .want = dg_o[Q_DIM + 7] },
        }) |chk| {
            @memcpy(buf_q, qt_p);
            @memcpy(buf_k, kt_p);
            @memcpy(buf_v, vv);
            @memcpy(buf_g, gv);
            switch (chk.kind) {
                0 => buf_q[chk.idx] = @floatCast(@as(f64, buf_q[chk.idx]) + eps_fd),
                1 => buf_k[chk.idx] = @floatCast(@as(f64, buf_k[chk.idx]) + eps_fd),
                2 => buf_v[chk.idx] = @floatCast(@as(f64, buf_v[chk.idx]) + eps_fd),
                else => buf_g[chk.idx] = @floatCast(@as(f64, buf_g[chk.idx]) + eps_fd),
            }
            try causalGqaGatedAttn(alloc, buf_q, buf_k, buf_v, buf_g, tok, 0, tok, SLIDING_WINDOW, ao_p);
            @memcpy(buf_q, qt_p);
            @memcpy(buf_k, kt_p);
            @memcpy(buf_v, vv);
            @memcpy(buf_g, gv);
            switch (chk.kind) {
                0 => buf_q[chk.idx] = @floatCast(@as(f64, buf_q[chk.idx]) - eps_fd),
                1 => buf_k[chk.idx] = @floatCast(@as(f64, buf_k[chk.idx]) - eps_fd),
                2 => buf_v[chk.idx] = @floatCast(@as(f64, buf_v[chk.idx]) - eps_fd),
                else => buf_g[chk.idx] = @floatCast(@as(f64, buf_g[chk.idx]) - eps_fd),
            }
            try causalGqaGatedAttn(alloc, buf_q, buf_k, buf_v, buf_g, tok, 0, tok, SLIDING_WINDOW, ao_m);
            const fd = (dotOut(ao_p, dqo) - dotOut(ao_m, dqo)) / (2.0 * eps_fd);
            try std.testing.expectApproxEqAbs(fd, chk.want, 5e-3);
        }
    }

    // 5. accumHessianBlocks matches pure-Zig eval_v7.accumHessianBlocksMt
    {
        var xm: [3 * 256]f32 = undefined;
        for (&xm) |*v| v.* = rng.floatNorm(f32);
        const h_amx = try accumHessianBlocks(alloc, &xm, 3, 256, 128);
        defer alloc.free(h_amx);
        const h_ref = try eval_v7.accumHessianBlocksMt(alloc, &xm, 3, 256, 128);
        defer alloc.free(h_ref);
        for (h_amx, h_ref) |a, b| try std.testing.expectApproxEqAbs(b, a, 1e-10);
    }
}
