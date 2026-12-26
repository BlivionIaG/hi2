// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the hix2 project
//! Reference CPU operators for Qwen4-35B-A3B HI2 v7 PTQ/QAD.
//!
//! Matches `src/model/qwen4/test_ops.zig` and `src/model/qwen4/ngram.zig` 1:1:
//! - Gemma RMSNorm `(1 + w) * x / rms(x)` (`hc_norm`, `q_norm`, `k_norm`, `idx_*`, `ple.norm_*`)
//! - Plain RMSNorm `w * x / rms(x)` (`gdn.norm`)
//! - 4-stream HyperConnections (`hcExpand`, `hcSublayerIn`, `hcCombine`, `hcFinalMix`)
//! - PLE n-gram dilated causal conv1d + signed-sqrt sigmoid gate
//! - Gated DeltaNet (`conv1d(k=4)+SiLU`, L2-norm `q`/`k`, softplus decay, sigmoid/silu gate)
//! - QSA full attention (`q_gate` sigmoid, partial NeoX RoPE, causal attention)
//! - Softmax top-k router (`norm_topk_prob=true`) and sigmoid-gated shared expert
//! - SwiGLU forward + exact backward (`routedExpertBackward`) for QAD training
//!
//! Uses macOS Accelerate `cblas_sgemm` when available, with portable f64 fallback.

const std = @import("std");
const builtin = @import("builtin");
const Allocator = std.mem.Allocator;

const use_cblas = (builtin.os.tag == .macos);
const CblasRowMajor: c_int = 101;
const CblasNoTrans: c_int = 111;
const CblasTrans: c_int = 112;

extern fn cblas_sgemm(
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

extern fn vvexpf(out: [*]f32, in: [*]const f32, n: *const c_int) void;

pub inline fn sigmoidF64(x: f64) f64 {
    if (x >= 0.0) return 1.0 / (1.0 + @exp(-x));
    const e = @exp(x);
    return e / (1.0 + e);
}

pub inline fn siluF64(x: f64) f64 {
    return x * sigmoidF64(x);
}

pub inline fn siluGradF64(x: f64) f64 {
    const s = sigmoidF64(x);
    return s * (1.0 + x * (1.0 - s));
}

pub inline fn sigmoidF32(x: f32) f32 {
    if (x >= 0.0) return 1.0 / (1.0 + @exp(-x));
    const e = @exp(x);
    return e / (1.0 + e);
}

pub inline fn siluF32(x: f32) f32 {
    return x * sigmoidF32(x);
}

pub inline fn siluGradF32(x: f32) f32 {
    const s = sigmoidF32(x);
    return s * (1.0 + x * (1.0 - s));
}

/// Computes `y = x @ w^T` (`x: [m, k]`, `w: [n, k]`, `y: [m, n]`).
pub fn matmulNt(
    x: []const f32,
    w: []const f32,
    out: []f32,
    m: usize,
    n: usize,
    k: usize,
) void {
    std.debug.assert(x.len == m * k and w.len == n * k and out.len == m * n);
    if (m == 0 or n == 0 or k == 0) return;
    if (comptime use_cblas) {
        cblas_sgemm(
            CblasRowMajor,
            CblasNoTrans,
            CblasTrans,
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
        const xr = x[mi * k ..][0..k];
        const yr = out[mi * n ..][0..n];
        for (0..n) |ni| {
            const wr = w[ni * k ..][0..k];
            var acc: f64 = 0.0;
            for (0..k) |ki| acc += @as(f64, xr[ki]) * @as(f64, wr[ki]);
            yr[ni] = @floatCast(acc);
        }
    }
}

/// Computes `y = x @ w` (`x: [m, k]`, `w: [k, n]`, `y: [m, n]`).
pub fn matmulNn(
    x: []const f32,
    w: []const f32,
    out: []f32,
    m: usize,
    n: usize,
    k: usize,
) void {
    std.debug.assert(x.len == m * k and w.len == k * n and out.len == m * n);
    if (m == 0 or n == 0 or k == 0) return;
    if (comptime use_cblas) {
        cblas_sgemm(
            CblasRowMajor,
            CblasNoTrans,
            CblasNoTrans,
            @intCast(m),
            @intCast(n),
            @intCast(k),
            1.0,
            x.ptr,
            @intCast(k),
            w.ptr,
            @intCast(n),
            0.0,
            out.ptr,
            @intCast(n),
        );
        return;
    }
    for (0..m) |mi| {
        const xr = x[mi * k ..][0..k];
        const yr = out[mi * n ..][0..n];
        for (0..n) |ni| {
            var acc: f64 = 0.0;
            for (0..k) |ki| acc += @as(f64, xr[ki]) * @as(f64, w[ki * n + ni]);
            yr[ni] = @floatCast(acc);
        }
    }
}

/// Computes `y = x^T @ w` (`x: [m, k]`, `w: [m, n]`, `y: [k, n]`) accumulated into `out`.
pub fn matmulTnAccum(
    x: []const f32,
    w: []const f32,
    out: []f32,
    m: usize,
    n: usize,
    k: usize,
) void {
    std.debug.assert(x.len == m * k and w.len == m * n and out.len == k * n);
    if (m == 0 or n == 0 or k == 0) return;
    if (comptime use_cblas) {
        cblas_sgemm(
            CblasRowMajor,
            CblasTrans,
            CblasNoTrans,
            @intCast(k),
            @intCast(n),
            @intCast(m),
            1.0,
            x.ptr,
            @intCast(k),
            w.ptr,
            @intCast(n),
            1.0,
            out.ptr,
            @intCast(n),
        );
        return;
    }
    for (0..m) |mi| {
        const xr = x[mi * k ..][0..k];
        const wr = w[mi * n ..][0..n];
        for (0..k) |ki| {
            const xv: f64 = xr[ki];
            for (0..n) |ni| {
                out[ki * n + ni] = @floatCast(@as(f64, out[ki * n + ni]) + xv * @as(f64, wr[ni]));
            }
        }
    }
}

/// Gemma RMSNorm: `(1 + w[i]) * x[i] / sqrt(mean(x^2) + eps)`.
pub fn gemmaRmsNorm(x: []const f32, w: []const f32, out: []f32, eps: f32) void {
    std.debug.assert(x.len == w.len and x.len == out.len and x.len > 0);
    var sq: f64 = 0.0;
    for (x) |v| sq += @as(f64, v) * @as(f64, v);
    const inv = 1.0 / @sqrt(sq / @as(f64, @floatFromInt(x.len)) + @as(f64, eps));
    for (0..x.len) |i| {
        out[i] = @floatCast(@as(f64, x[i]) * inv * (1.0 + @as(f64, w[i])));
    }
}

/// Plain RMSNorm: `w[i] * x[i] / sqrt(mean(x^2) + eps)`.
pub fn plainRmsNorm(x: []const f32, w: []const f32, out: []f32, eps: f32) void {
    std.debug.assert(x.len == w.len and x.len == out.len and x.len > 0);
    var sq: f64 = 0.0;
    for (x) |v| sq += @as(f64, v) * @as(f64, v);
    const inv = 1.0 / @sqrt(sq / @as(f64, @floatFromInt(x.len)) + @as(f64, eps));
    for (0..x.len) |i| {
        out[i] = @floatCast(@as(f64, x[i]) * inv * @as(f64, w[i]));
    }
}

/// Backward for Gemma RMSNorm accumulating into `grad_x` and optional `grad_w`.
pub fn gemmaRmsNormBackward(
    x: []const f32,
    w: []const f32,
    grad_out: []const f32,
    grad_x: []f32,
    grad_w: ?[]f32,
    eps: f32,
) void {
    const n = x.len;
    std.debug.assert(n == w.len and n == grad_out.len and n == grad_x.len and n > 0);
    var sq: f64 = 0.0;
    for (x) |v| sq += @as(f64, v) * @as(f64, v);
    const inv = 1.0 / @sqrt(sq / @as(f64, @floatFromInt(n)) + @as(f64, eps));
    const inv3_n = (inv * inv * inv) / @as(f64, @floatFromInt(n));
    var dot_gx_w: f64 = 0.0;
    for (0..n) |i| {
        const gw = 1.0 + @as(f64, w[i]);
        const go = @as(f64, grad_out[i]);
        const xv = @as(f64, x[i]);
        dot_gx_w += go * gw * xv;
        if (grad_w) |gw_out| gw_out[i] += @floatCast(go * xv * inv);
    }
    for (0..n) |i| {
        const gw = 1.0 + @as(f64, w[i]);
        const go = @as(f64, grad_out[i]);
        const xv = @as(f64, x[i]);
        grad_x[i] += @floatCast(go * gw * inv - xv * dot_gx_w * inv3_n);
    }
}

/// Partial NeoX RoPE in-place matching `qwen4/test_ops.zig`.
pub fn partialNeoxRopeInplace(x: []f32, pos: usize, rotary_dim: usize, rope_theta: f32) void {
    const half = rotary_dim / 2;
    const pf: f64 = @floatFromInt(pos);
    const rdf: f64 = @floatFromInt(rotary_dim);
    const th: f64 = rope_theta;
    for (0..half) |j| {
        const freq = std.math.pow(f64, th, -2.0 * @as(f64, @floatFromInt(j)) / rdf);
        const ang = pf * freq;
        const cs = @cos(ang);
        const sn = @sin(ang);
        const a: f64 = x[j];
        const b: f64 = x[j + half];
        x[j] = @floatCast(a * cs - b * sn);
        x[j + half] = @floatCast(a * sn + b * cs);
    }
}

/// Expands `[m, hidden]` into `hc_count` identical residual streams `[m, hc_count * hidden]`.
pub fn hcExpand(x: []const f32, out: []f32, m: usize, hidden: usize, hc_count: usize) void {
    const hch = hc_count * hidden;
    std.debug.assert(x.len == m * hidden and out.len == m * hch);
    for (0..m) |t| {
        const src = x[t * hidden ..][0..hidden];
        for (0..hc_count) |c| {
            @memcpy(out[(t * hc_count + c) * hidden ..][0..hidden], src);
        }
    }
}

pub const HcSublayerOut = struct {
    allocator: Allocator,
    s_hat: []f32, // [m, hc*h]
    blk_in: []f32, // [m, h]
    inj_alpha: []f32, // [m, hc] (2 * sigmoid(inj * inv_hc))

    pub fn deinit(self: *HcSublayerOut) void {
        self.allocator.free(self.s_hat);
        self.allocator.free(self.blk_in);
        self.allocator.free(self.inj_alpha);
        self.* = undefined;
    }
};

/// HyperConnection sublayer input mixer: `hc_norm -> down -> silu(u*inv_hc) -> up -> gate_mix`.
/// When `w_inj` is null (final mixer), `inj_alpha` is zeroed.
pub fn hcSublayerIn(
    allocator: Allocator,
    s: []const f32,
    norm_w: []const f32,
    w_down: []const f32,
    w_up: []const f32,
    w_inj: ?[]const f32,
    m: usize,
    hidden: usize,
    hc_count: usize,
    r_hc: usize,
    eps: f32,
) !HcSublayerOut {
    const hch = hc_count * hidden;
    const inv_hc: f64 = 1.0 / @as(f64, @floatFromInt(hc_count));
    const s_hat = try allocator.alloc(f32, m * hch);
    errdefer allocator.free(s_hat);
    const blk_in = try allocator.alloc(f32, m * hidden);
    errdefer allocator.free(blk_in);
    const inj_alpha = try allocator.alloc(f32, m * hc_count);
    errdefer allocator.free(inj_alpha);

    for (0..m) |t| {
        for (0..hc_count) |c| {
            const off = (t * hc_count + c) * hidden;
            gemmaRmsNorm(s[off..][0..hidden], norm_w[c * hidden ..][0..hidden], s_hat[off..][0..hidden], eps);
        }
    }

    const u = try allocator.alloc(f32, m * r_hc);
    defer allocator.free(u);
    matmulNt(s_hat, w_down, u, m, r_hc, hch);
    for (u) |*v| v.* = @floatCast(siluF64(@as(f64, v.*) * inv_hc));

    const g_log = try allocator.alloc(f32, m * hch);
    defer allocator.free(g_log);
    matmulNt(u, w_up, g_log, m, hch, r_hc);

    for (0..m) |t| {
        for (0..hidden) |i| {
            var acc: f64 = 0.0;
            for (0..hc_count) |c| {
                const idx = (t * hc_count + c) * hidden + i;
                acc += sigmoidF64(g_log[idx]) * @as(f64, s_hat[idx]);
            }
            blk_in[t * hidden + i] = @floatCast(acc * inv_hc);
        }
    }

    if (w_inj) |wi| {
        const inj_log = try allocator.alloc(f32, m * hc_count);
        defer allocator.free(inj_log);
        matmulNt(s_hat, wi, inj_log, m, hc_count, hch);
        for (0..m * hc_count) |idx| {
            inj_alpha[idx] = @floatCast(2.0 * sigmoidF64(@as(f64, inj_log[idx]) * inv_hc));
        }
    } else {
        @memset(inj_alpha, 0.0);
    }

    return .{
        .allocator = allocator,
        .s_hat = s_hat,
        .blk_in = blk_in,
        .inj_alpha = inj_alpha,
    };
}

/// Residual stream injection: `s[t,c,:] += inj_alpha[t,c] * sub_out[t,:]`.
pub fn hcCombineInplace(
    s: []f32,
    sub_out: []const f32,
    inj_alpha: []const f32,
    m: usize,
    hidden: usize,
    hc_count: usize,
) void {
    for (0..m) |t| {
        const sr = sub_out[t * hidden ..][0..hidden];
        for (0..hc_count) |c| {
            const a: f64 = inj_alpha[t * hc_count + c];
            const dst = s[(t * hc_count + c) * hidden ..][0..hidden];
            for (0..hidden) |i| dst[i] = @floatCast(@as(f64, dst[i]) + a * @as(f64, sr[i]));
        }
    }
}

/// PLE gate + dilated depthwise causal conv1d (`dilation = 3`, `k = 4`) + SiLU residual add.
pub fn pleForwardInplace(
    allocator: Allocator,
    h_io: []f32,
    ple_e: []const f32,
    key_proj: []const f32,
    val_proj: []const f32,
    norm_key: []const f32,
    norm_query: []const f32,
    norm_conv: []const f32,
    conv_w: []const f32,
    m: usize,
    hidden: usize,
    hc_count: usize,
    ple_dim: usize,
    k_conv: usize,
    dilation: usize,
    eps: f32,
) !void {
    const hch = hc_count * hidden;
    const keys = try allocator.alloc(f32, m * hch);
    defer allocator.free(keys);
    const vals = try allocator.alloc(f32, m * hidden);
    defer allocator.free(vals);
    matmulNt(ple_e, key_proj, keys, m, hch, ple_dim);
    matmulNt(ple_e, val_proj, vals, m, hidden, ple_dim);

    const gated = try allocator.alloc(f32, m * hch);
    defer allocator.free(gated);
    const cin = try allocator.alloc(f32, m * hch);
    defer allocator.free(cin);
    const kn = try allocator.alloc(f32, hidden);
    defer allocator.free(kn);
    const qn = try allocator.alloc(f32, hidden);
    defer allocator.free(qn);
    const inv_sqrt_h = 1.0 / @sqrt(@as(f64, @floatFromInt(hidden)));

    for (0..m) |t| {
        for (0..hc_count) |c| {
            const off = (t * hc_count + c) * hidden;
            gemmaRmsNorm(keys[off..][0..hidden], norm_key[c * hidden ..][0..hidden], kn, eps);
            gemmaRmsNorm(h_io[off..][0..hidden], norm_query[c * hidden ..][0..hidden], qn, eps);
            var dot: f64 = 0.0;
            for (0..hidden) |i| dot += @as(f64, kn[i]) * @as(f64, qn[i]);
            const d = dot * inv_sqrt_h;
            const sgn: f64 = if (d > 0.0) 1.0 else if (d < 0.0) -1.0 else 0.0;
            const g = sigmoidF64(sgn * @sqrt(@max(@abs(d), 1.0e-6)));
            for (0..hidden) |i| gated[off + i] = @floatCast(g * @as(f64, vals[t * hidden + i]));
            gemmaRmsNorm(gated[off..][0..hidden], norm_conv[c * hidden ..][0..hidden], cin[off..][0..hidden], eps);
        }
    }

    for (0..m) |t| {
        for (0..hch) |ch| {
            var y: f64 = 0.0;
            for (0..k_conv) |kk| {
                const lag = (k_conv - 1 - kk) * dilation;
                if (t >= lag) {
                    y += @as(f64, conv_w[ch * k_conv + kk]) * @as(f64, cin[(t - lag) * hch + ch]);
                }
            }
            const idx = t * hch + ch;
            h_io[idx] = @floatCast(@as(f64, h_io[idx]) + @as(f64, gated[idx]) + siluF64(y));
        }
    }
}

/// Gated DeltaNet forward matching `qwen4/test_ops.zig` (`conv1d+SiLU`, L2 q/k, delta rule, plain RMSNorm, gate).
pub fn gdnForward(
    allocator: Allocator,
    qkv_in: []const f32,
    z_in: []const f32,
    a_in: []const f32,
    b_in: []const f32,
    conv_w: []const f32,
    a_log: []const f32,
    dt_bias: []const f32,
    norm_w: []const f32,
    out_v: []f32,
    m: usize,
    n_k_heads: usize,
    n_v_heads: usize,
    head_dim: usize,
    k_conv: usize,
    gate_is_silu: bool,
    eps: f32,
) !void {
    const kdim = n_k_heads * head_dim;
    const vdim = n_v_heads * head_dim;
    const c_tot = 2 * kdim + vdim;
    const g_ratio = n_v_heads / n_k_heads;
    std.debug.assert(qkv_in.len == m * c_tot and z_in.len == m * vdim and out_v.len == m * vdim);

    const qkv_conv = try allocator.alloc(f32, m * c_tot);
    defer allocator.free(qkv_conv);
    for (0..m) |t| {
        for (0..c_tot) |ch| {
            var y: f64 = 0.0;
            for (0..k_conv) |kk| {
                const lag = k_conv - 1 - kk;
                if (t >= lag) y += @as(f64, conv_w[ch * k_conv + kk]) * @as(f64, qkv_in[(t - lag) * c_tot + ch]);
            }
            qkv_conv[t * c_tot + ch] = @floatCast(siluF64(y));
        }
    }

    // Use f32 state matching Qwen4's `mamba_ssm_dtype: "float32"` with SIMD inner loop.
    const state = try allocator.alloc(f32, n_v_heads * head_dim * head_dim);
    defer allocator.free(state);
    @memset(state, 0.0);
    const qh = try allocator.alloc(f32, head_dim);
    defer allocator.free(qh);
    const kh = try allocator.alloc(f32, head_dim);
    defer allocator.free(kh);
    const yv = try allocator.alloc(f32, head_dim);
    defer allocator.free(yv);
    const yn = try allocator.alloc(f32, head_dim);
    defer allocator.free(yn);
    const inv_sqrt_d = 1.0 / @sqrt(@as(f64, @floatFromInt(head_dim)));
    const V8 = @Vector(8, f32);

    // Precompute per-head decay and beta terms, then step across t inside each head
    // so `state[hv]` stays hot in L1/L2 cache (32x better locality!).
    for (0..n_v_heads) |hv| {
        const hk = hv / g_ratio;
        const sm = state[hv * head_dim * head_dim ..][0 .. head_dim * head_dim];
        const neg_exp_a = -@exp(@as(f64, a_log[hv]));
        const dtb: f64 = dt_bias[hv];
        for (0..m) |t| {
            const q_src = qkv_conv[t * c_tot + hk * head_dim ..][0..head_dim];
            const k_src = qkv_conv[t * c_tot + kdim + hk * head_dim ..][0..head_dim];
            var sq_q: f64 = 0.0;
            var sq_k: f64 = 0.0;
            for (0..head_dim) |i| {
                const qv: f64 = q_src[i];
                const kv: f64 = k_src[i];
                sq_q += qv * qv;
                sq_k += kv * kv;
            }
            const iq: f32 = @floatCast(inv_sqrt_d / @sqrt(sq_q + @as(f64, eps)));
            const ik: f32 = @floatCast(1.0 / @sqrt(sq_k + @as(f64, eps)));
            for (0..head_dim) |i| {
                qh[i] = q_src[i] * iq;
                kh[i] = k_src[i] * ik;
            }
            const x_dt = @as(f64, a_in[t * n_v_heads + hv]) + dtb;
            const sp = if (x_dt > 20.0) x_dt else std.math.log1p(@exp(x_dt));
            const decay: f32 = @floatCast(@exp(neg_exp_a * sp));
            const beta: f32 = @floatCast(sigmoidF64(b_in[t * n_v_heads + hv]));
            const v_src = qkv_conv[t * c_tot + 2 * kdim + hv * head_dim ..][0..head_dim];
            const d_vec: V8 = @splat(decay);

            for (0..head_dim) |j| {
                const row = sm[j * head_dim ..][0..head_dim];
                var col: usize = 0;
                var vp_v: V8 = @splat(0.0);
                while (col + 8 <= head_dim) : (col += 8) {
                    const rv: V8 = row[col..][0..8].*;
                    const scaled = rv * d_vec;
                    row[col..][0..8].* = scaled;
                    const kv_v: V8 = kh[col..][0..8].*;
                    vp_v += scaled * kv_v;
                }
                var vp: f32 = @reduce(.Add, vp_v);
                while (col < head_dim) : (col += 1) {
                    const scaled = row[col] * decay;
                    row[col] = scaled;
                    vp += scaled * kh[col];
                }
                const delta: f32 = beta * (v_src[j] - vp);
                const dl_v: V8 = @splat(delta);
                col = 0;
                var yj_v: V8 = @splat(0.0);
                while (col + 8 <= head_dim) : (col += 8) {
                    const kv_v: V8 = kh[col..][0..8].*;
                    const rv: V8 = row[col..][0..8].*;
                    const upd = rv + dl_v * kv_v;
                    row[col..][0..8].* = upd;
                    const qv_v: V8 = qh[col..][0..8].*;
                    yj_v += upd * qv_v;
                }
                var yj: f32 = @reduce(.Add, yj_v);
                while (col < head_dim) : (col += 1) {
                    const upd = row[col] + delta * kh[col];
                    row[col] = upd;
                    yj += upd * qh[col];
                }
                yv[j] = yj;
            }
            plainRmsNorm(yv, norm_w, yn, eps);
            const z_src = z_in[t * vdim + hv * head_dim ..][0..head_dim];
            const o_dst = out_v[t * vdim + hv * head_dim ..][0..head_dim];
            for (0..head_dim) |i| {
                const zv: f64 = z_src[i];
                const gate = if (gate_is_silu) siluF64(zv) else sigmoidF64(zv);
                o_dst[i] = @floatCast(@as(f64, yn[i]) * gate);
            }
        }
    }
}

/// QSA causal attention with `q_gate` interleaved `[q, gate]` layout per head,
/// Gemma `q_norm`/`k_norm`, partial NeoX RoPE, and sigmoid output gate.
/// Uses head-major layout, causal-trapezoid tiled `cblas_sgemm` (`q_blk=256`),
/// and SIMD/Accelerate `vvexpf` row softmax (portable `f32` fallback off macOS).
pub fn qsaAttnForward(
    allocator: Allocator,
    q_gate: []const f32,
    k_in: []const f32,
    v_in: []const f32,
    q_norm: []const f32,
    k_norm: []const f32,
    out: []f32,
    m: usize,
    n_q_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    rotary_dim: usize,
    rope_theta: f32,
    eps: f32,
) !void {
    if (m == 0) return;
    const g_ratio = n_q_heads / n_kv_heads;
    const q_hm = try allocator.alloc(f32, n_q_heads * m * head_dim);
    defer allocator.free(q_hm);
    const k_hm = try allocator.alloc(f32, n_kv_heads * m * head_dim);
    defer allocator.free(k_hm);
    const v_hm = try allocator.alloc(f32, n_kv_heads * m * head_dim);
    defer allocator.free(v_hm);

    const inv_sqrt_d: f32 = @floatCast(1.0 / @sqrt(@as(f64, @floatFromInt(head_dim))));

    for (0..m) |t| {
        for (0..n_q_heads) |h| {
            const q_src = q_gate[(t * n_q_heads + h) * 2 * head_dim ..][0..head_dim];
            const q_dst = q_hm[(h * m + t) * head_dim ..][0..head_dim];
            gemmaRmsNorm(q_src, q_norm, q_dst, eps);
            partialNeoxRopeInplace(q_dst, t, rotary_dim, rope_theta);
        }
        for (0..n_kv_heads) |h| {
            const k_src = k_in[(t * n_kv_heads + h) * head_dim ..][0..head_dim];
            const k_dst = k_hm[(h * m + t) * head_dim ..][0..head_dim];
            gemmaRmsNorm(k_src, k_norm, k_dst, eps);
            partialNeoxRopeInplace(k_dst, t, rotary_dim, rope_theta);
            const v_src = v_in[(t * n_kv_heads + h) * head_dim ..][0..head_dim];
            const v_dst = v_hm[(h * m + t) * head_dim ..][0..head_dim];
            @memcpy(v_dst, v_src);
        }
    }

    const q_blk: usize = @min(m, 256);
    const scores = try allocator.alloc(f32, q_blk * m);
    defer allocator.free(scores);
    const o_blk = try allocator.alloc(f32, q_blk * head_dim);
    defer allocator.free(o_blk);
    const Vec8 = @Vector(8, f32);

    for (0..n_q_heads) |h| {
        const hk = h / g_ratio;
        const q_h = q_hm[h * m * head_dim ..][0 .. m * head_dim];
        const k_h = k_hm[hk * m * head_dim ..][0 .. m * head_dim];
        const v_h = v_hm[hk * m * head_dim ..][0 .. m * head_dim];

        var t0: usize = 0;
        while (t0 < m) : (t0 += q_blk) {
            const bm = @min(q_blk, m - t0);
            const k_len = t0 + bm;
            const q_sub = q_h[t0 * head_dim ..][0 .. bm * head_dim];
            const k_sub = k_h[0 .. k_len * head_dim];
            const v_sub = v_h[0 .. k_len * head_dim];
            const s_sub = scores[0 .. bm * k_len];

            if (comptime use_cblas) {
                cblas_sgemm(
                    CblasRowMajor,
                    CblasNoTrans,
                    CblasTrans,
                    @intCast(bm),
                    @intCast(k_len),
                    @intCast(head_dim),
                    inv_sqrt_d,
                    q_sub.ptr,
                    @intCast(head_dim),
                    k_sub.ptr,
                    @intCast(head_dim),
                    0.0,
                    s_sub.ptr,
                    @intCast(k_len),
                );
            } else {
                for (0..bm) |i| {
                    const qv = q_sub[i * head_dim ..][0..head_dim];
                    const row = s_sub[i * k_len ..][0..k_len];
                    for (0..t0 + i + 1) |s_pos| {
                        const kv = k_sub[s_pos * head_dim ..][0..head_dim];
                        var dot: f32 = 0.0;
                        for (0..head_dim) |d| dot += qv[d] * kv[d];
                        row[s_pos] = dot * inv_sqrt_d;
                    }
                }
            }

            for (0..bm) |i| {
                const valid = t0 + i + 1;
                const row = s_sub[i * k_len ..][0..k_len];
                var max_v: Vec8 = @splat(-std.math.inf(f32));
                var j: usize = 0;
                while (j + 8 <= valid) : (j += 8) {
                    max_v = @max(max_v, @as(Vec8, row[j..][0..8].*));
                }
                var max_s: f32 = @reduce(.Max, max_v);
                while (j < valid) : (j += 1) max_s = @max(max_s, row[j]);

                const max_splat: Vec8 = @splat(max_s);
                j = 0;
                while (j + 8 <= valid) : (j += 8) {
                    const vv: Vec8 = row[j..][0..8].*;
                    row[j..][0..8].* = vv - max_splat;
                }
                while (j < valid) : (j += 1) row[j] -= max_s;

                if (comptime use_cblas) {
                    const n_c: c_int = @intCast(valid);
                    vvexpf(row.ptr, row.ptr, &n_c);
                } else {
                    for (row[0..valid]) |*e| e.* = @exp(e.*);
                }

                var sum_v: Vec8 = @splat(0.0);
                j = 0;
                while (j + 8 <= valid) : (j += 8) {
                    sum_v += @as(Vec8, row[j..][0..8].*);
                }
                var sum_e: f32 = @reduce(.Add, sum_v);
                while (j < valid) : (j += 1) sum_e += row[j];
                const inv_e: f32 = if (sum_e > 0.0) 1.0 / sum_e else 0.0;
                const inv_splat: Vec8 = @splat(inv_e);
                j = 0;
                while (j + 8 <= valid) : (j += 8) {
                    const vv: Vec8 = row[j..][0..8].*;
                    row[j..][0..8].* = vv * inv_splat;
                }
                while (j < valid) : (j += 1) row[j] *= inv_e;
                if (valid < k_len) @memset(row[valid..k_len], 0.0);
            }

            const o_sub = o_blk[0 .. bm * head_dim];
            if (comptime use_cblas) {
                cblas_sgemm(
                    CblasRowMajor,
                    CblasNoTrans,
                    CblasNoTrans,
                    @intCast(bm),
                    @intCast(head_dim),
                    @intCast(k_len),
                    1.0,
                    s_sub.ptr,
                    @intCast(k_len),
                    v_sub.ptr,
                    @intCast(head_dim),
                    0.0,
                    o_sub.ptr,
                    @intCast(head_dim),
                );
            } else {
                @memset(o_sub, 0.0);
                for (0..bm) |i| {
                    const row = s_sub[i * k_len ..][0..k_len];
                    const dst = o_sub[i * head_dim ..][0..head_dim];
                    for (0..t0 + i + 1) |s_pos| {
                        const wt = row[s_pos];
                        const vv = v_sub[s_pos * head_dim ..][0..head_dim];
                        for (0..head_dim) |d| dst[d] += wt * vv[d];
                    }
                }
            }

            for (0..bm) |i| {
                const t = t0 + i;
                const gate_src = q_gate[((t * n_q_heads + h) * 2 + 1) * head_dim ..][0..head_dim];
                const src = o_sub[i * head_dim ..][0..head_dim];
                const dst = out[(t * n_q_heads + h) * head_dim ..][0..head_dim];
                for (0..head_dim) |d| {
                    dst[d] = @floatCast(@as(f64, src[d]) * sigmoidF64(gate_src[d]));
                }
            }
        }
    }
}

/// Softmax top-k router matching `qwen4/test_ops.zig` (`norm_topk_prob=true`).
pub fn routerTopkForward(
    allocator: Allocator,
    x: []const f32,
    gate_w: []const f32,
    out_ids: []u16,
    out_wts: []f32,
    m: usize,
    hidden: usize,
    n_experts: usize,
    top_k: usize,
    norm_topk_prob: bool,
) !void {
    const logits = try allocator.alloc(f32, m * n_experts);
    defer allocator.free(logits);
    const used = try allocator.alloc(bool, n_experts);
    defer allocator.free(used);
    const probs = try allocator.alloc(f64, n_experts);
    defer allocator.free(probs);
    matmulNt(x, gate_w, logits, m, n_experts, hidden);

    for (0..m) |t| {
        const lr = logits[t * n_experts ..][0..n_experts];
        var max_l: f64 = -std.math.inf(f64);
        for (lr) |v| max_l = @max(max_l, @as(f64, v));
        var sum_e: f64 = 0.0;
        for (lr, 0..) |v, e| {
            const ev = @exp(@as(f64, v) - max_l);
            probs[e] = ev;
            sum_e += ev;
        }
        const inv_e = if (sum_e > 0.0) 1.0 / sum_e else 0.0;
        for (probs) |*p| p.* *= inv_e;
        @memset(used, false);
        var sum_w: f64 = 0.0;
        for (0..top_k) |kk| {
            var bv: f64 = -1.0;
            var bi: usize = 0;
            for (0..n_experts) |e| {
                if (!used[e] and probs[e] > bv) {
                    bv = probs[e];
                    bi = e;
                }
            }
            used[bi] = true;
            out_ids[t * top_k + kk] = @intCast(bi);
            out_wts[t * top_k + kk] = @floatCast(bv);
            sum_w += bv;
        }
        if (norm_topk_prob and sum_w > 0.0) {
            const inv_w = 1.0 / sum_w;
            for (0..top_k) |kk| {
                out_wts[t * top_k + kk] = @floatCast(@as(f64, out_wts[t * top_k + kk]) * inv_w);
            }
        }
    }
}

/// Exact collapsed MoE target under token-varying HC write gains `alpha[t, c]`:
/// `sum_c ||base_s[t,c] + alpha[t,c]*r - target_s[t,c]||^2 = alpha_sum[t]*||r - y_star[t]||^2 + c_const`.
pub fn computeCollapsedTargetsHc(
    base_s: []const f32,
    target_s: []const f32,
    inj_alpha: []const f32,
    y_star_out: []f32,
    alpha_sum_out: []f32,
    m: usize,
    hidden: usize,
    hc_count: usize,
) f64 {
    var c_const: f64 = 0.0;
    for (0..m) |t| {
        var asum: f64 = 0.0;
        for (0..hc_count) |c| {
            const a: f64 = inj_alpha[t * hc_count + c];
            asum += a * a;
        }
        alpha_sum_out[t] = @floatCast(asum);
        const ys = y_star_out[t * hidden ..][0..hidden];
        if (asum <= 0.0) {
            @memset(ys, 0.0);
            continue;
        }
        const inv_asum = 1.0 / asum;
        for (0..hidden) |i| {
            var num: f64 = 0.0;
            var dsq: f64 = 0.0;
            for (0..hc_count) |c| {
                const idx = (t * hc_count + c) * hidden + i;
                const diff = @as(f64, target_s[idx]) - @as(f64, base_s[idx]);
                const a: f64 = inj_alpha[t * hc_count + c];
                num += a * diff;
                dsq += diff * diff;
            }
            const yv = num * inv_asum;
            ys[i] = @floatCast(yv);
            c_const += dsq - asum * yv * yv;
        }
    }
    return c_const;
}

/// SwiGLU expert forward: `h = silu(x @ w1^T) * (x @ w3^T)`, `y = h @ w2^T`.
pub fn swigluExpertForward(
    allocator: Allocator,
    x: []const f32,
    w13: []const f32,
    w2: []const f32,
    hidden: usize,
    inter: usize,
    mid_out: []f32,
    y_out: []f32,
) !void {
    const gu = try allocator.alloc(f32, 2 * inter);
    defer allocator.free(gu);
    matmulNt(x, w13, gu, 1, 2 * inter, hidden);
    for (0..inter) |i| {
        mid_out[i] = @floatCast(siluF64(gu[i]) * @as(f64, gu[inter + i]));
    }
    matmulNt(mid_out, w2, y_out, 1, hidden, inter);
}

/// SwiGLU expert backward returning `grad_w13` (`[2*inter, hidden]`) and `grad_w2` (`[hidden, inter]`).
pub fn swigluExpertBackward(
    allocator: Allocator,
    x: []const f32,
    w13: []const f32,
    w2: []const f32,
    grad_y: []const f32,
    hidden: usize,
    inter: usize,
    grad_w13_accum: []f32,
    grad_w2_accum: []f32,
) !void {
    const gu = try allocator.alloc(f32, 2 * inter);
    defer allocator.free(gu);
    const mid = try allocator.alloc(f32, inter);
    defer allocator.free(mid);
    const grad_mid = try allocator.alloc(f32, inter);
    defer allocator.free(grad_mid);
    const grad_gu = try allocator.alloc(f32, 2 * inter);
    defer allocator.free(grad_gu);

    matmulNt(x, w13, gu, 1, 2 * inter, hidden);
    for (0..inter) |i| {
        mid[i] = @floatCast(siluF64(gu[i]) * @as(f64, gu[inter + i]));
    }
    // grad_w2 += grad_y^T @ mid
    for (0..hidden) |r| {
        const gy: f64 = grad_y[r];
        const row = grad_w2_accum[r * inter ..][0..inter];
        for (0..inter) |c| row[c] = @floatCast(@as(f64, row[c]) + gy * @as(f64, mid[c]));
    }
    // grad_mid = grad_y @ w2
    matmulNn(grad_y, w2, grad_mid, 1, inter, hidden);
    for (0..inter) |i| {
        const g: f64 = gu[i];
        const u: f64 = gu[inter + i];
        const gm: f64 = grad_mid[i];
        grad_gu[i] = @floatCast(gm * u * siluGradF64(g));
        grad_gu[inter + i] = @floatCast(gm * siluF64(g));
    }
    // grad_w13 += grad_gu^T @ x
    for (0..2 * inter) |r| {
        const gg: f64 = grad_gu[r];
        const row = grad_w13_accum[r * hidden ..][0..hidden];
        for (0..hidden) |c| row[c] = @floatCast(@as(f64, row[c]) + gg * @as(f64, x[c]));
    }
}

test "qad_qwen4_ops collapsed HC target identity and SwiGLU finite-diff (unit math only)" {
    const alloc = std.testing.allocator;
    // Verify collapsed HC target identity: exact equality to full HC MSE.
    const m: usize = 3;
    const h: usize = 8;
    const hc: usize = 4;
    var base_s: [m * hc * h]f32 = undefined;
    var tgt_s: [m * hc * h]f32 = undefined;
    var alpha: [m * hc]f32 = undefined;
    var r_out: [m * h]f32 = undefined;
    var y_star: [m * h]f32 = undefined;
    var alpha_sum: [m]f32 = undefined;
    var prng = std.Random.DefaultPrng.init(0x9E4A);
    const rng = prng.random();
    for (&base_s) |*v| v.* = rng.floatNorm(f32);
    for (&tgt_s) |*v| v.* = rng.floatNorm(f32);
    for (&alpha) |*v| v.* = 0.2 + rng.float(f32) * 1.6;
    for (&r_out) |*v| v.* = rng.floatNorm(f32);

    const c_const = computeCollapsedTargetsHc(&base_s, &tgt_s, &alpha, &y_star, &alpha_sum, m, h, hc);
    var full_loss: f64 = 0.0;
    var coll_loss: f64 = c_const;
    for (0..m) |t| {
        for (0..hc) |c| {
            for (0..h) |i| {
                const idx = (t * hc + c) * h + i;
                const d = @as(f64, base_s[idx]) + @as(f64, alpha[t * hc + c]) * @as(f64, r_out[t * h + i]) - @as(f64, tgt_s[idx]);
                full_loss += d * d;
            }
        }
        for (0..h) |i| {
            const d = @as(f64, r_out[t * h + i]) - @as(f64, y_star[t * h + i]);
            coll_loss += @as(f64, alpha_sum[t]) * d * d;
        }
    }
    try std.testing.expectApproxEqAbs(full_loss, coll_loss, 1e-4);

    // Finite-difference check for swigluExpertBackward.
    const hid: usize = 6;
    const inter: usize = 4;
    var x: [hid]f32 = undefined;
    var w13: [2 * inter * hid]f32 = undefined;
    var w2: [hid * inter]f32 = undefined;
    var gy: [hid]f32 = undefined;
    var mid: [inter]f32 = undefined;
    var y: [hid]f32 = undefined;
    var gw13: [2 * inter * hid]f32 = @splat(0.0);
    var gw2: [hid * inter]f32 = @splat(0.0);
    for (&x) |*v| v.* = rng.floatNorm(f32) * 0.4;
    for (&w13) |*v| v.* = rng.floatNorm(f32) * 0.4;
    for (&w2) |*v| v.* = rng.floatNorm(f32) * 0.4;
    for (&gy) |*v| v.* = rng.floatNorm(f32) * 0.4;
    try swigluExpertBackward(alloc, &x, &w13, &w2, &gy, hid, inter, &gw13, &gw2);

    const eps: f32 = 1e-3;
    for (0..w13.len) |idx| {
        const orig = w13[idx];
        w13[idx] = orig + eps;
        try swigluExpertForward(alloc, &x, &w13, &w2, hid, inter, &mid, &y);
        var lp: f64 = 0.0;
        for (0..hid) |i| lp += @as(f64, y[i]) * @as(f64, gy[i]);
        w13[idx] = orig - eps;
        try swigluExpertForward(alloc, &x, &w13, &w2, hid, inter, &mid, &y);
        var lm: f64 = 0.0;
        for (0..hid) |i| lm += @as(f64, y[i]) * @as(f64, gy[i]);
        w13[idx] = orig;
        const fd = (lp - lm) / (2.0 * eps);
        try std.testing.expectApproxEqAbs(fd, @as(f64, gw13[idx]), 2e-3);
    }
    for (0..w2.len) |idx| {
        const orig = w2[idx];
        w2[idx] = orig + eps;
        try swigluExpertForward(alloc, &x, &w13, &w2, hid, inter, &mid, &y);
        var lp: f64 = 0.0;
        for (0..hid) |i| lp += @as(f64, y[i]) * @as(f64, gy[i]);
        w2[idx] = orig - eps;
        try swigluExpertForward(alloc, &x, &w13, &w2, hid, inter, &mid, &y);
        var lm: f64 = 0.0;
        for (0..hid) |i| lm += @as(f64, y[i]) * @as(f64, gy[i]);
        w2[idx] = orig;
        const fd = (lp - lm) / (2.0 * eps);
        try std.testing.expectApproxEqAbs(fd, @as(f64, gw2[idx]), 2e-3);
    }
}

test "qsaAttnForward tiled cblas_sgemm matches scalar f64 reference" {
    const alloc = std.testing.allocator;
    const m: usize = 291; // Crosses `q_blk=256` boundary cleanly.
    const n_qh: usize = 8;
    const n_kvh: usize = 2;
    const hd: usize = 32;
    const rot: usize = 16;
    const eps: f32 = 1e-6;
    const theta: f32 = 10000.0;
    var prng = std.Random.DefaultPrng.init(0xA77E4D01);
    const rng = prng.random();

    const q_gate = try alloc.alloc(f32, m * n_qh * 2 * hd);
    defer alloc.free(q_gate);
    const k_in = try alloc.alloc(f32, m * n_kvh * hd);
    defer alloc.free(k_in);
    const v_in = try alloc.alloc(f32, m * n_kvh * hd);
    defer alloc.free(v_in);
    const qn = try alloc.alloc(f32, hd);
    defer alloc.free(qn);
    const kn = try alloc.alloc(f32, hd);
    defer alloc.free(kn);
    const out_fast = try alloc.alloc(f32, m * n_qh * hd);
    defer alloc.free(out_fast);
    const out_ref = try alloc.alloc(f32, m * n_qh * hd);
    defer alloc.free(out_ref);
    for (q_gate) |*v| v.* = rng.floatNorm(f32) * 0.5;
    for (k_in) |*v| v.* = rng.floatNorm(f32) * 0.5;
    for (v_in) |*v| v.* = rng.floatNorm(f32) * 0.5;
    for (qn) |*v| v.* = rng.floatNorm(f32) * 0.2;
    for (kn) |*v| v.* = rng.floatNorm(f32) * 0.2;

    try qsaAttnForward(alloc, q_gate, k_in, v_in, qn, kn, out_fast, m, n_qh, n_kvh, hd, rot, theta, eps);

    // Scalar f64 reference matching pre-optimization loop.
    const q_buf = try alloc.alloc(f32, m * n_qh * hd);
    defer alloc.free(q_buf);
    const k_buf = try alloc.alloc(f32, m * n_kvh * hd);
    defer alloc.free(k_buf);
    const scores = try alloc.alloc(f64, m);
    defer alloc.free(scores);
    const g_ratio = n_qh / n_kvh;
    const inv_sqrt_d = 1.0 / @sqrt(@as(f64, @floatFromInt(hd)));
    for (0..m) |t| {
        for (0..n_qh) |h| {
            const dst = q_buf[(t * n_qh + h) * hd ..][0..hd];
            gemmaRmsNorm(q_gate[(t * n_qh + h) * 2 * hd ..][0..hd], qn, dst, eps);
            partialNeoxRopeInplace(dst, t, rot, theta);
        }
        for (0..n_kvh) |h| {
            const dst = k_buf[(t * n_kvh + h) * hd ..][0..hd];
            gemmaRmsNorm(k_in[(t * n_kvh + h) * hd ..][0..hd], kn, dst, eps);
            partialNeoxRopeInplace(dst, t, rot, theta);
        }
    }
    for (0..m) |t| {
        for (0..n_qh) |h| {
            const hk = h / g_ratio;
            const qv = q_buf[(t * n_qh + h) * hd ..][0..hd];
            var max_s: f64 = -std.math.inf(f64);
            for (0..t + 1) |sp| {
                const kv = k_buf[(sp * n_kvh + hk) * hd ..][0..hd];
                var dot: f64 = 0.0;
                for (0..hd) |d| dot += @as(f64, qv[d]) * @as(f64, kv[d]);
                scores[sp] = dot * inv_sqrt_d;
                max_s = @max(max_s, scores[sp]);
            }
            var sum_e: f64 = 0.0;
            for (0..t + 1) |sp| {
                scores[sp] = @exp(scores[sp] - max_s);
                sum_e += scores[sp];
            }
            const inv_e = 1.0 / sum_e;
            const gs = q_gate[((t * n_qh + h) * 2 + 1) * hd ..][0..hd];
            const dst = out_ref[(t * n_qh + h) * hd ..][0..hd];
            for (0..hd) |d| {
                var acc: f64 = 0.0;
                for (0..t + 1) |sp| acc += scores[sp] * inv_e * @as(f64, v_in[(sp * n_kvh + hk) * hd + d]);
                dst[d] = @floatCast(acc * sigmoidF64(gs[d]));
            }
        }
    }

    var max_err: f32 = 0.0;
    for (out_ref, out_fast) |a, b| max_err = @max(max_err, @abs(a - b));
    try std.testing.expect(max_err < 1e-5);
}
