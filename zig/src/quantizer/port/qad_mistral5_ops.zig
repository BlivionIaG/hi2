// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the hix2 project
//! Reference CPU differentiable operators for Mistral-5-Nano (NemoChonk) QAD.
//!
//! Covers every operator needed by `qad_mistral5_layer`:
//! - RMSNorm (`norm_eps = 1e-5`) and LayerNorm (`norm_eps = 1e-6` with bias)
//! - 3-Stream Wide Residual read (`sigmoid(read_logit)`) and write
//!   (`retention = 1 - max_forget * sigmoid(-retention_logit)`, `write = 2 * sigmoid(write_logit)`)
//! - Clamped Squared ReLU (`relu(scale * tanh(x / scale))^2`, `scale = 16.0`)
//! - Causal depthwise conv1d (`k = 4`) + SiLU (no bias)
//! - Gated DeltaProduct (GDP) with `num_householder = 3`, `q_scale = d_k^-0.5`,
//!   softplus decay (`-exp(A_log) * softplus(a_raw + dt_bias)`), per-head
//!   output RMSNorm (`group_size = v_head_dim`), and SiLU output gate
//! - DSA Indexer (`ReLU(q . k)` * weighted sum) top-k causal selection +
//!   Sparse MQA (`NoPE`, `scale = head_dim^-0.5`) forward/backward
//! - Biased normalized sigmoid top-k routing (`bias_space = "score"`,
//!   `routed_scale = 3.16`) forward/backward
//!
//! Precision: tensors and caches are f32; dot products, reductions, softmax,
//! and backward accumulations use f64 intermediates cast back to f32.
//!
//! Standalone gate:
//!   zig test src/quantizer/port/qad_mistral5_ops.zig

const std = @import("std");
const Allocator = std.mem.Allocator;

inline fn toF64(x: f32) f64 {
    return @floatCast(x);
}

inline fn toF32(x: f64) f32 {
    return @floatCast(x);
}

fn sigmoidF64(x: f64) f64 {
    if (x >= 0.0) return 1.0 / (1.0 + @exp(-x));
    const e = @exp(x);
    return e / (1.0 + e);
}

fn siluF64(x: f64) f64 {
    return x * sigmoidF64(x);
}

fn siluGradF64(x: f64) f64 {
    const s = sigmoidF64(x);
    return s * (1.0 + x * (1.0 - s));
}

fn softplusF64(x: f64) f64 {
    if (x > 20.0) return x;
    return std.math.log1p(@exp(x));
}

fn freeOptF32(allocator: Allocator, opt: ?[]f32) void {
    if (opt) |s| allocator.free(s);
}

// ---------------------------------------------------------------------------
// Dense Linear (y = x @ w^T + b)
// ---------------------------------------------------------------------------

pub const LinearCache = struct {
    allocator: Allocator,
    rows: usize,
    in_dim: usize,
    out_dim: usize,
    has_bias: bool,
    x: []f32,
    w: []f32,

    pub fn deinit(self: *LinearCache) void {
        self.allocator.free(self.x);
        self.allocator.free(self.w);
        self.* = undefined;
    }
};

pub const LinearForward = struct {
    out: []f32,
    cache: LinearCache,

    pub fn deinit(self: *LinearForward) void {
        self.cache.allocator.free(self.out);
        self.cache.deinit();
        self.* = undefined;
    }
};

pub const LinearGrads = struct {
    allocator: Allocator,
    grad_x: []f32,
    grad_w: []f32,
    grad_b: ?[]f32,

    pub fn deinit(self: *LinearGrads) void {
        self.allocator.free(self.grad_x);
        self.allocator.free(self.grad_w);
        freeOptF32(self.allocator, self.grad_b);
        self.* = undefined;
    }
};

pub fn linearForward(
    allocator: Allocator,
    x: []const f32,
    w: []const f32,
    bias: ?[]const f32,
    rows: usize,
    in_dim: usize,
    out_dim: usize,
) !LinearForward {
    if (in_dim == 0 or out_dim == 0) return error.InvalidShape;
    if (x.len != rows * in_dim) return error.InvalidShape;
    if (w.len != out_dim * in_dim) return error.InvalidShape;
    if (bias) |b| {
        if (b.len != out_dim) return error.InvalidShape;
    }

    const out = try allocator.alloc(f32, rows * out_dim);
    errdefer allocator.free(out);
    const x_copy = try allocator.dupe(f32, x);
    errdefer allocator.free(x_copy);
    const w_copy = try allocator.dupe(f32, w);
    errdefer allocator.free(w_copy);

    for (0..rows) |r| {
        const xr = x[r * in_dim ..][0..in_dim];
        for (0..out_dim) |o| {
            const wr = w[o * in_dim ..][0..in_dim];
            var acc: f64 = if (bias) |b| toF64(b[o]) else 0.0;
            for (0..in_dim) |k| {
                acc += toF64(xr[k]) * toF64(wr[k]);
            }
            out[r * out_dim + o] = toF32(acc);
        }
    }

    return .{
        .out = out,
        .cache = .{
            .allocator = allocator,
            .rows = rows,
            .in_dim = in_dim,
            .out_dim = out_dim,
            .has_bias = bias != null,
            .x = x_copy,
            .w = w_copy,
        },
    };
}

pub fn linearBackward(
    allocator: Allocator,
    cache: *const LinearCache,
    grad_out: []const f32,
) !LinearGrads {
    if (grad_out.len != cache.rows * cache.out_dim) return error.InvalidShape;
    const grad_x = try allocator.alloc(f32, cache.rows * cache.in_dim);
    errdefer allocator.free(grad_x);
    const grad_w = try allocator.alloc(f32, cache.out_dim * cache.in_dim);
    errdefer allocator.free(grad_w);
    const grad_b: ?[]f32 = if (cache.has_bias) try allocator.alloc(f32, cache.out_dim) else null;
    errdefer freeOptF32(allocator, grad_b);

    for (0..cache.rows) |r| {
        const gr = grad_out[r * cache.out_dim ..][0..cache.out_dim];
        for (0..cache.in_dim) |k| {
            var acc: f64 = 0.0;
            for (0..cache.out_dim) |o| {
                acc += toF64(gr[o]) * toF64(cache.w[o * cache.in_dim + k]);
            }
            grad_x[r * cache.in_dim + k] = toF32(acc);
        }
    }

    for (0..cache.out_dim) |o| {
        var b_acc: f64 = 0.0;
        for (0..cache.in_dim) |k| {
            var acc: f64 = 0.0;
            for (0..cache.rows) |r| {
                acc += toF64(grad_out[r * cache.out_dim + o]) * toF64(cache.x[r * cache.in_dim + k]);
            }
            grad_w[o * cache.in_dim + k] = toF32(acc);
        }
        if (grad_b) |gb| {
            for (0..cache.rows) |r| {
                b_acc += toF64(grad_out[r * cache.out_dim + o]);
            }
            gb[o] = toF32(b_acc);
        }
    }

    return .{
        .allocator = allocator,
        .grad_x = grad_x,
        .grad_w = grad_w,
        .grad_b = grad_b,
    };
}

// ---------------------------------------------------------------------------
// RMSNorm
// ---------------------------------------------------------------------------

pub const RmsNormCache = struct {
    allocator: Allocator,
    rows: usize,
    cols: usize,
    eps: f32,
    x: []f32,
    w: []f32,

    pub fn deinit(self: *RmsNormCache) void {
        self.allocator.free(self.x);
        self.allocator.free(self.w);
        self.* = undefined;
    }
};

pub const RmsNormForward = struct {
    out: []f32,
    cache: RmsNormCache,

    pub fn deinit(self: *RmsNormForward) void {
        self.cache.allocator.free(self.out);
        self.cache.deinit();
        self.* = undefined;
    }
};

pub const RmsNormGrads = struct {
    allocator: Allocator,
    grad_x: []f32,
    grad_w: []f32,

    pub fn deinit(self: *RmsNormGrads) void {
        self.allocator.free(self.grad_x);
        self.allocator.free(self.grad_w);
        self.* = undefined;
    }
};

pub fn rmsNormForward(
    allocator: Allocator,
    x: []const f32,
    w: []const f32,
    rows: usize,
    cols: usize,
    eps: f32,
) !RmsNormForward {
    if (cols == 0) return error.InvalidShape;
    if (x.len != rows * cols or w.len != cols) return error.InvalidShape;

    const out = try allocator.alloc(f32, x.len);
    errdefer allocator.free(out);
    const x_copy = try allocator.dupe(f32, x);
    errdefer allocator.free(x_copy);
    const w_copy = try allocator.dupe(f32, w);
    errdefer allocator.free(w_copy);

    const eps_f = toF64(eps);
    const cols_f: f64 = @floatFromInt(cols);
    for (0..rows) |r| {
        const row = x[r * cols ..][0..cols];
        var sq: f64 = 0.0;
        for (row) |v| {
            const vf = toF64(v);
            sq += vf * vf;
        }
        const inv = 1.0 / @sqrt(sq / cols_f + eps_f);
        for (0..cols) |i| {
            out[r * cols + i] = toF32(toF64(row[i]) * inv * toF64(w[i]));
        }
    }

    return .{
        .out = out,
        .cache = .{
            .allocator = allocator,
            .rows = rows,
            .cols = cols,
            .eps = eps,
            .x = x_copy,
            .w = w_copy,
        },
    };
}

pub fn rmsNormBackward(
    allocator: Allocator,
    cache: *const RmsNormCache,
    grad_y: []const f32,
) !RmsNormGrads {
    if (grad_y.len != cache.rows * cache.cols) return error.InvalidShape;
    const grad_x = try allocator.alloc(f32, cache.x.len);
    errdefer allocator.free(grad_x);
    const grad_w = try allocator.alloc(f32, cache.cols);
    errdefer allocator.free(grad_w);
    const grad_w64 = try allocator.alloc(f64, cache.cols);
    defer allocator.free(grad_w64);
    @memset(grad_w64, 0.0);

    const eps_f = toF64(cache.eps);
    const cols_f: f64 = @floatFromInt(cache.cols);
    for (0..cache.rows) |r| {
        const xrow = cache.x[r * cache.cols ..][0..cache.cols];
        const grow = grad_y[r * cache.cols ..][0..cache.cols];
        var sq: f64 = 0.0;
        for (xrow) |v| {
            const vf = toF64(v);
            sq += vf * vf;
        }
        const inv = 1.0 / @sqrt(sq / cols_f + eps_f);
        const inv2 = inv * inv;
        var dot: f64 = 0.0;
        for (0..cache.cols) |i| {
            const gwi = toF64(grow[i]) * toF64(cache.w[i]);
            dot += gwi * toF64(xrow[i]);
            grad_w64[i] += toF64(grow[i]) * toF64(xrow[i]) * inv;
        }
        const scale_term = dot * inv2 / cols_f;
        for (0..cache.cols) |i| {
            const gwi = toF64(grow[i]) * toF64(cache.w[i]);
            grad_x[r * cache.cols + i] = toF32(inv * (gwi - toF64(xrow[i]) * scale_term));
        }
    }
    for (0..cache.cols) |i| grad_w[i] = toF32(grad_w64[i]);

    return .{
        .allocator = allocator,
        .grad_x = grad_x,
        .grad_w = grad_w,
    };
}

// ---------------------------------------------------------------------------
// LayerNorm (with weight + optional bias)
// ---------------------------------------------------------------------------

pub const LayerNormCache = struct {
    allocator: Allocator,
    rows: usize,
    cols: usize,
    eps: f32,
    has_bias: bool,
    x: []f32,
    w: []f32,

    pub fn deinit(self: *LayerNormCache) void {
        self.allocator.free(self.x);
        self.allocator.free(self.w);
        self.* = undefined;
    }
};

pub const LayerNormForward = struct {
    out: []f32,
    cache: LayerNormCache,

    pub fn deinit(self: *LayerNormForward) void {
        self.cache.allocator.free(self.out);
        self.cache.deinit();
        self.* = undefined;
    }
};

pub const LayerNormGrads = struct {
    allocator: Allocator,
    grad_x: []f32,
    grad_w: []f32,
    grad_b: ?[]f32,

    pub fn deinit(self: *LayerNormGrads) void {
        self.allocator.free(self.grad_x);
        self.allocator.free(self.grad_w);
        freeOptF32(self.allocator, self.grad_b);
        self.* = undefined;
    }
};

pub fn layerNormForward(
    allocator: Allocator,
    x: []const f32,
    w: []const f32,
    bias: ?[]const f32,
    rows: usize,
    cols: usize,
    eps: f32,
) !LayerNormForward {
    if (cols == 0) return error.InvalidShape;
    if (x.len != rows * cols or w.len != cols) return error.InvalidShape;
    if (bias) |b| {
        if (b.len != cols) return error.InvalidShape;
    }

    const out = try allocator.alloc(f32, x.len);
    errdefer allocator.free(out);
    const x_copy = try allocator.dupe(f32, x);
    errdefer allocator.free(x_copy);
    const w_copy = try allocator.dupe(f32, w);
    errdefer allocator.free(w_copy);

    const eps_f = toF64(eps);
    const cols_f: f64 = @floatFromInt(cols);
    for (0..rows) |r| {
        const row = x[r * cols ..][0..cols];
        var sum: f64 = 0.0;
        for (row) |v| sum += toF64(v);
        const mean = sum / cols_f;
        var var_sum: f64 = 0.0;
        for (row) |v| {
            const d = toF64(v) - mean;
            var_sum += d * d;
        }
        const inv = 1.0 / @sqrt(var_sum / cols_f + eps_f);
        for (0..cols) |i| {
            const norm = (toF64(row[i]) - mean) * inv;
            const b_i = if (bias) |b| toF64(b[i]) else 0.0;
            out[r * cols + i] = toF32(norm * toF64(w[i]) + b_i);
        }
    }

    return .{
        .out = out,
        .cache = .{
            .allocator = allocator,
            .rows = rows,
            .cols = cols,
            .eps = eps,
            .has_bias = bias != null,
            .x = x_copy,
            .w = w_copy,
        },
    };
}

pub fn layerNormBackward(
    allocator: Allocator,
    cache: *const LayerNormCache,
    grad_y: []const f32,
) !LayerNormGrads {
    if (grad_y.len != cache.rows * cache.cols) return error.InvalidShape;
    const grad_x = try allocator.alloc(f32, cache.x.len);
    errdefer allocator.free(grad_x);
    const grad_w = try allocator.alloc(f32, cache.cols);
    errdefer allocator.free(grad_w);
    const grad_b: ?[]f32 = if (cache.has_bias) try allocator.alloc(f32, cache.cols) else null;
    errdefer freeOptF32(allocator, grad_b);

    const grad_w64 = try allocator.alloc(f64, cache.cols);
    defer allocator.free(grad_w64);
    @memset(grad_w64, 0.0);
    const grad_b64 = if (cache.has_bias) try allocator.alloc(f64, cache.cols) else null;
    defer if (grad_b64) |gb| allocator.free(gb);
    if (grad_b64) |gb| @memset(gb, 0.0);

    const eps_f = toF64(cache.eps);
    const cols_f: f64 = @floatFromInt(cache.cols);
    for (0..cache.rows) |r| {
        const xrow = cache.x[r * cache.cols ..][0..cache.cols];
        const grow = grad_y[r * cache.cols ..][0..cache.cols];
        var sum: f64 = 0.0;
        for (xrow) |v| sum += toF64(v);
        const mean = sum / cols_f;
        var var_sum: f64 = 0.0;
        for (xrow) |v| {
            const d = toF64(v) - mean;
            var_sum += d * d;
        }
        const inv = 1.0 / @sqrt(var_sum / cols_f + eps_f);

        var sum_dy_w: f64 = 0.0;
        var sum_dy_w_xhat: f64 = 0.0;
        for (0..cache.cols) |i| {
            const xhat = (toF64(xrow[i]) - mean) * inv;
            const dy = toF64(grow[i]);
            const dy_w = dy * toF64(cache.w[i]);
            sum_dy_w += dy_w;
            sum_dy_w_xhat += dy_w * xhat;
            grad_w64[i] += dy * xhat;
            if (grad_b64) |gb| gb[i] += dy;
        }
        for (0..cache.cols) |i| {
            const xhat = (toF64(xrow[i]) - mean) * inv;
            const dy_w = toF64(grow[i]) * toF64(cache.w[i]);
            grad_x[r * cache.cols + i] = toF32((inv / cols_f) * (cols_f * dy_w - sum_dy_w - xhat * sum_dy_w_xhat));
        }
    }
    for (0..cache.cols) |i| grad_w[i] = toF32(grad_w64[i]);
    if (grad_b) |gb| {
        for (0..cache.cols) |i| gb[i] = toF32(grad_b64.?[i]);
    }

    return .{
        .allocator = allocator,
        .grad_x = grad_x,
        .grad_w = grad_w,
        .grad_b = grad_b,
    };
}

// ---------------------------------------------------------------------------
// 3-Stream Wide Residual Read & Write
// ---------------------------------------------------------------------------

pub const WideReadCache = struct {
    allocator: Allocator,
    tokens: usize,
    num_residuals: usize,
    dim: usize,
    streams: []f32,
    read_logit: []f32,

    pub fn deinit(self: *WideReadCache) void {
        self.allocator.free(self.streams);
        self.allocator.free(self.read_logit);
        self.* = undefined;
    }
};

pub const WideReadForward = struct {
    out: []f32, // [tokens, dim]
    cache: WideReadCache,

    pub fn deinit(self: *WideReadForward) void {
        self.cache.allocator.free(self.out);
        self.cache.deinit();
        self.* = undefined;
    }
};

pub const WideReadGrads = struct {
    allocator: Allocator,
    grad_streams: []f32,
    grad_read_logit: []f32,

    pub fn deinit(self: *WideReadGrads) void {
        self.allocator.free(self.grad_streams);
        self.allocator.free(self.grad_read_logit);
        self.* = undefined;
    }
};

fn fillWideResidualReadOut(
    out: []f32,
    streams: []const f32,
    read_logit: []const f32,
    tokens: usize,
    num_residuals: usize,
    dim: usize,
    allocator: Allocator,
) !void {
    var fac_stack: [16]f64 = undefined;
    var fac_heap: ?[]f64 = null;
    defer if (fac_heap) |buf| allocator.free(buf);
    const factors: []f64 = if (num_residuals <= fac_stack.len)
        fac_stack[0..num_residuals]
    else blk: {
        fac_heap = try allocator.alloc(f64, num_residuals);
        break :blk fac_heap.?;
    };
    for (0..num_residuals) |s| factors[s] = sigmoidF64(toF64(read_logit[s]));

    const Worker = struct {
        out: []f32,
        streams: []const f32,
        factors: []const f64,
        tokens: usize,
        num_residuals: usize,
        dim: usize,
        next_t: std.atomic.Value(usize),

        fn run(st: *@This()) void {
            while (true) {
                const t0 = st.next_t.fetchAdd(16, .monotonic);
                if (t0 >= st.tokens) break;
                const t1 = @min(st.tokens, t0 + 16);
                for (t0..t1) |t| {
                    const t_base = t * st.num_residuals * st.dim;
                    for (0..st.dim) |d| {
                        var acc: f64 = 0.0;
                        for (0..st.num_residuals) |s| {
                            acc += st.factors[s] * toF64(st.streams[t_base + s * st.dim + d]);
                        }
                        st.out[t * st.dim + d] = toF32(acc);
                    }
                }
            }
        }
    };

    var st = Worker{
        .out = out,
        .streams = streams,
        .factors = factors,
        .tokens = tokens,
        .num_residuals = num_residuals,
        .dim = dim,
        .next_t = std.atomic.Value(usize).init(0),
    };
    const cpu_n = @min(@as(usize, 24), std.Thread.getCpuCount() catch 4);
    if (tokens * dim < 1_048_576 or tokens < 32 or cpu_n <= 1) {
        st.run();
        return;
    }
    var threads: [24]std.Thread = undefined;
    var spawned: usize = 0;
    for (0..cpu_n - 1) |_| {
        threads[spawned] = std.Thread.spawn(.{}, Worker.run, .{&st}) catch break;
        spawned += 1;
    }
    st.run();
    for (threads[0..spawned]) |th| th.join();
}

pub fn wideResidualReadForward(
    allocator: Allocator,
    streams: []const f32,
    read_logit: []const f32,
    tokens: usize,
    num_residuals: usize,
    dim: usize,
) !WideReadForward {
    if (num_residuals == 0 or dim == 0) return error.InvalidShape;
    if (streams.len != tokens * num_residuals * dim or read_logit.len != num_residuals) {
        return error.InvalidShape;
    }
    const out = try allocator.alloc(f32, tokens * dim);
    errdefer allocator.free(out);
    const streams_copy = try allocator.dupe(f32, streams);
    errdefer allocator.free(streams_copy);
    const logit_copy = try allocator.dupe(f32, read_logit);
    errdefer allocator.free(logit_copy);

    try fillWideResidualReadOut(out, streams, read_logit, tokens, num_residuals, dim, allocator);

    return .{
        .out = out,
        .cache = .{
            .allocator = allocator,
            .tokens = tokens,
            .num_residuals = num_residuals,
            .dim = dim,
            .streams = streams_copy,
            .read_logit = logit_copy,
        },
    };
}

/// No-grad variant of wideResidualReadForward that avoids duplicating `streams` and `read_logit`.
pub fn wideResidualReadForwardNoGrad(
    allocator: Allocator,
    streams: []const f32,
    read_logit: []const f32,
    tokens: usize,
    num_residuals: usize,
    dim: usize,
) ![]f32 {
    if (num_residuals == 0 or dim == 0) return error.InvalidShape;
    if (streams.len != tokens * num_residuals * dim or read_logit.len != num_residuals) {
        return error.InvalidShape;
    }
    const out = try allocator.alloc(f32, tokens * dim);
    errdefer allocator.free(out);
    try fillWideResidualReadOut(out, streams, read_logit, tokens, num_residuals, dim, allocator);
    return out;
}

pub fn wideResidualReadBackward(
    allocator: Allocator,
    cache: *const WideReadCache,
    grad_out: []const f32,
) !WideReadGrads {
    if (grad_out.len != cache.tokens * cache.dim) return error.InvalidShape;
    const grad_streams = try allocator.alloc(f32, cache.streams.len);
    errdefer allocator.free(grad_streams);
    const grad_logit = try allocator.alloc(f32, cache.num_residuals);
    errdefer allocator.free(grad_logit);

    const factors = try allocator.alloc(f64, cache.num_residuals);
    defer allocator.free(factors);
    const d_factor = try allocator.alloc(f64, cache.num_residuals);
    defer allocator.free(d_factor);
    for (0..cache.num_residuals) |s| {
        factors[s] = sigmoidF64(toF64(cache.read_logit[s]));
        d_factor[s] = 0.0;
    }

    for (0..cache.tokens) |t| {
        const t_base = t * cache.num_residuals * cache.dim;
        for (0..cache.num_residuals) |s| {
            const f = factors[s];
            var df: f64 = 0.0;
            for (0..cache.dim) |d| {
                const go = toF64(grad_out[t * cache.dim + d]);
                grad_streams[t_base + s * cache.dim + d] = toF32(go * f);
                df += go * toF64(cache.streams[t_base + s * cache.dim + d]);
            }
            d_factor[s] += df;
        }
    }

    for (0..cache.num_residuals) |s| {
        const f = factors[s];
        grad_logit[s] = toF32(d_factor[s] * f * (1.0 - f));
    }

    return .{
        .allocator = allocator,
        .grad_streams = grad_streams,
        .grad_read_logit = grad_logit,
    };
}

pub const WideWriteCache = struct {
    allocator: Allocator,
    tokens: usize,
    num_residuals: usize,
    dim: usize,
    max_forget: f32,
    streams: []f32,
    update: []f32,
    write_logit: []f32,
    retention_logit: []f32,

    pub fn deinit(self: *WideWriteCache) void {
        self.allocator.free(self.streams);
        self.allocator.free(self.update);
        self.allocator.free(self.write_logit);
        self.allocator.free(self.retention_logit);
        self.* = undefined;
    }
};

pub const WideWriteForward = struct {
    out: []f32, // [tokens, num_residuals, dim]
    cache: WideWriteCache,

    pub fn deinit(self: *WideWriteForward) void {
        self.cache.allocator.free(self.out);
        self.cache.deinit();
        self.* = undefined;
    }
};

pub const WideWriteGrads = struct {
    allocator: Allocator,
    grad_streams: []f32,
    grad_update: []f32,
    grad_write_logit: []f32,
    grad_retention_logit: []f32,

    pub fn deinit(self: *WideWriteGrads) void {
        self.allocator.free(self.grad_streams);
        self.allocator.free(self.grad_update);
        self.allocator.free(self.grad_write_logit);
        self.allocator.free(self.grad_retention_logit);
        self.* = undefined;
    }
};

fn fillWideResidualWriteOut(
    out: []f32,
    streams: []const f32,
    update: []const f32,
    write_logit: []const f32,
    retention_logit: []const f32,
    tokens: usize,
    num_residuals: usize,
    dim: usize,
    max_forget: f32,
    allocator: Allocator,
) !void {
    var w_stack: [16]f64 = undefined;
    var r_stack: [16]f64 = undefined;
    var w_heap: ?[]f64 = null;
    defer if (w_heap) |buf| allocator.free(buf);
    var r_heap: ?[]f64 = null;
    defer if (r_heap) |buf| allocator.free(buf);

    const w_fac: []f64 = if (num_residuals <= w_stack.len)
        w_stack[0..num_residuals]
    else blk: {
        w_heap = try allocator.alloc(f64, num_residuals);
        break :blk w_heap.?;
    };
    const r_fac: []f64 = if (num_residuals <= r_stack.len)
        r_stack[0..num_residuals]
    else blk: {
        r_heap = try allocator.alloc(f64, num_residuals);
        break :blk r_heap.?;
    };

    const mf = toF64(max_forget);
    for (0..num_residuals) |s| {
        w_fac[s] = 2.0 * sigmoidF64(toF64(write_logit[s]));
        r_fac[s] = 1.0 - mf * sigmoidF64(-toF64(retention_logit[s]));
    }

    const Worker = struct {
        out: []f32,
        streams: []const f32,
        update: []const f32,
        w_fac: []const f64,
        r_fac: []const f64,
        tokens: usize,
        num_residuals: usize,
        dim: usize,
        next_t: std.atomic.Value(usize),

        fn run(st: *@This()) void {
            while (true) {
                const t0 = st.next_t.fetchAdd(16, .monotonic);
                if (t0 >= st.tokens) break;
                const t1 = @min(st.tokens, t0 + 16);
                for (t0..t1) |t| {
                    const t_base = t * st.num_residuals * st.dim;
                    const urow = st.update[t * st.dim ..][0..st.dim];
                    for (0..st.num_residuals) |s| {
                        const rf = st.r_fac[s];
                        const wf = st.w_fac[s];
                        for (0..st.dim) |d| {
                            const idx = t_base + s * st.dim + d;
                            st.out[idx] = toF32(rf * toF64(st.streams[idx]) + wf * toF64(urow[d]));
                        }
                    }
                }
            }
        }
    };

    var st = Worker{
        .out = out,
        .streams = streams,
        .update = update,
        .w_fac = w_fac,
        .r_fac = r_fac,
        .tokens = tokens,
        .num_residuals = num_residuals,
        .dim = dim,
        .next_t = std.atomic.Value(usize).init(0),
    };
    const cpu_n = @min(@as(usize, 24), std.Thread.getCpuCount() catch 4);
    if (tokens * num_residuals * dim < 1_048_576 or tokens < 32 or cpu_n <= 1) {
        st.run();
        return;
    }
    var threads: [24]std.Thread = undefined;
    var spawned: usize = 0;
    for (0..cpu_n - 1) |_| {
        threads[spawned] = std.Thread.spawn(.{}, Worker.run, .{&st}) catch break;
        spawned += 1;
    }
    st.run();
    for (threads[0..spawned]) |th| th.join();
}

pub fn wideResidualWriteForward(
    allocator: Allocator,
    streams: []const f32,
    update: []const f32,
    write_logit: []const f32,
    retention_logit: []const f32,
    tokens: usize,
    num_residuals: usize,
    dim: usize,
    max_forget: f32,
) !WideWriteForward {
    if (num_residuals == 0 or dim == 0) return error.InvalidShape;
    if (streams.len != tokens * num_residuals * dim or update.len != tokens * dim or
        write_logit.len != num_residuals or retention_logit.len != num_residuals)
    {
        return error.InvalidShape;
    }
    const out = try allocator.alloc(f32, streams.len);
    errdefer allocator.free(out);
    const streams_copy = try allocator.dupe(f32, streams);
    errdefer allocator.free(streams_copy);
    const update_copy = try allocator.dupe(f32, update);
    errdefer allocator.free(update_copy);
    const wl_copy = try allocator.dupe(f32, write_logit);
    errdefer allocator.free(wl_copy);
    const rl_copy = try allocator.dupe(f32, retention_logit);
    errdefer allocator.free(rl_copy);

    try fillWideResidualWriteOut(out, streams, update, write_logit, retention_logit, tokens, num_residuals, dim, max_forget, allocator);

    return .{
        .out = out,
        .cache = .{
            .allocator = allocator,
            .tokens = tokens,
            .num_residuals = num_residuals,
            .dim = dim,
            .max_forget = max_forget,
            .streams = streams_copy,
            .update = update_copy,
            .write_logit = wl_copy,
            .retention_logit = rl_copy,
        },
    };
}

/// No-grad variant of wideResidualWriteForward that skips retaining backward cache copies.
pub fn wideResidualWriteForwardNoGrad(
    allocator: Allocator,
    streams: []const f32,
    update: []const f32,
    write_logit: []const f32,
    retention_logit: []const f32,
    tokens: usize,
    num_residuals: usize,
    dim: usize,
    max_forget: f32,
) ![]f32 {
    if (num_residuals == 0 or dim == 0) return error.InvalidShape;
    if (streams.len != tokens * num_residuals * dim or update.len != tokens * dim or
        write_logit.len != num_residuals or retention_logit.len != num_residuals)
    {
        return error.InvalidShape;
    }
    const out = try allocator.alloc(f32, streams.len);
    errdefer allocator.free(out);
    try fillWideResidualWriteOut(out, streams, update, write_logit, retention_logit, tokens, num_residuals, dim, max_forget, allocator);
    return out;
}

pub fn wideResidualWriteBackward(
    allocator: Allocator,
    cache: *const WideWriteCache,
    grad_out: []const f32,
) !WideWriteGrads {
    if (grad_out.len != cache.streams.len) return error.InvalidShape;
    const grad_streams = try allocator.alloc(f32, cache.streams.len);
    errdefer allocator.free(grad_streams);
    const grad_update = try allocator.alloc(f32, cache.update.len);
    errdefer allocator.free(grad_update);
    const grad_wl = try allocator.alloc(f32, cache.num_residuals);
    errdefer allocator.free(grad_wl);
    const grad_rl = try allocator.alloc(f32, cache.num_residuals);
    errdefer allocator.free(grad_rl);

    const w_sig = try allocator.alloc(f64, cache.num_residuals);
    defer allocator.free(w_sig);
    const r_sig_neg = try allocator.alloc(f64, cache.num_residuals);
    defer allocator.free(r_sig_neg);
    const w_fac = try allocator.alloc(f64, cache.num_residuals);
    defer allocator.free(w_fac);
    const r_fac = try allocator.alloc(f64, cache.num_residuals);
    defer allocator.free(r_fac);
    const d_wf = try allocator.alloc(f64, cache.num_residuals);
    defer allocator.free(d_wf);
    const d_rf = try allocator.alloc(f64, cache.num_residuals);
    defer allocator.free(d_rf);

    const mf = toF64(cache.max_forget);
    for (0..cache.num_residuals) |s| {
        w_sig[s] = sigmoidF64(toF64(cache.write_logit[s]));
        r_sig_neg[s] = sigmoidF64(-toF64(cache.retention_logit[s]));
        w_fac[s] = 2.0 * w_sig[s];
        r_fac[s] = 1.0 - mf * r_sig_neg[s];
        d_wf[s] = 0.0;
        d_rf[s] = 0.0;
    }

    for (0..cache.tokens) |t| {
        const t_base = t * cache.num_residuals * cache.dim;
        const urow = cache.update[t * cache.dim ..][0..cache.dim];
        for (0..cache.dim) |d| {
            var gu: f64 = 0.0;
            for (0..cache.num_residuals) |s| {
                const idx = t_base + s * cache.dim + d;
                const go = toF64(grad_out[idx]);
                grad_streams[idx] = toF32(go * r_fac[s]);
                gu += go * w_fac[s];
                d_rf[s] += go * toF64(cache.streams[idx]);
                d_wf[s] += go * toF64(urow[d]);
            }
            grad_update[t * cache.dim + d] = toF32(gu);
        }
    }

    for (0..cache.num_residuals) |s| {
        grad_wl[s] = toF32(d_wf[s] * 2.0 * w_sig[s] * (1.0 - w_sig[s]));
        // retention = 1 - mf * sigmoid(-rl) => d(retention)/d(rl) = +mf * sig_neg * (1 - sig_neg)
        grad_rl[s] = toF32(d_rf[s] * mf * r_sig_neg[s] * (1.0 - r_sig_neg[s]));
    }

    return .{
        .allocator = allocator,
        .grad_streams = grad_streams,
        .grad_update = grad_update,
        .grad_write_logit = grad_wl,
        .grad_retention_logit = grad_rl,
    };
}

// ---------------------------------------------------------------------------
// Clamped Squared ReLU: relu(scale * tanh(x / scale))^2
// ---------------------------------------------------------------------------

pub inline fn clampedRelu2Scalar(x: f64, clamp_scale: f64) f64 {
    if (x <= 0.0) return 0.0;
    const z = clamp_scale * std.math.tanh(x / clamp_scale);
    return z * z;
}

pub inline fn clampedRelu2GradScalar(x: f64, clamp_scale: f64) f64 {
    if (x <= 0.0) return 0.0;
    const t = std.math.tanh(x / clamp_scale);
    return 2.0 * clamp_scale * t * (1.0 - t * t);
}

pub const ClampedRelu2Cache = struct {
    allocator: Allocator,
    clamp_scale: f32,
    x: []f32,

    pub fn deinit(self: *ClampedRelu2Cache) void {
        self.allocator.free(self.x);
        self.* = undefined;
    }
};

pub const ClampedRelu2Forward = struct {
    out: []f32,
    cache: ClampedRelu2Cache,

    pub fn deinit(self: *ClampedRelu2Forward) void {
        self.cache.allocator.free(self.out);
        self.cache.deinit();
        self.* = undefined;
    }
};

fn fillClampedRelu2Out(x: []const f32, out: []f32, clamp_scale: f32) !void {
    if (!(clamp_scale > 0.0) or !std.math.isFinite(clamp_scale)) return error.InvalidConfig;
    const cs = toF64(clamp_scale);
    if (x.len < 1_048_576) {
        for (x, out) |v, *o| {
            o.* = toF32(clampedRelu2Scalar(toF64(v), cs));
        }
        return;
    }
    const cpu_n = @min(@as(usize, 24), std.Thread.getCpuCount() catch 4);
    const n_workers = @min(cpu_n, x.len / 4096);
    if (n_workers <= 1) {
        for (x, out) |v, *o| {
            o.* = toF32(clampedRelu2Scalar(toF64(v), cs));
        }
        return;
    }
    const State = struct {
        x: []const f32,
        out: []f32,
        cs: f64,
        chunk: usize,
        fn entry(st: *@This(), wi: usize) void {
            const lo = wi * st.chunk;
            if (lo >= st.x.len) return;
            const hi = @min(st.x.len, lo + st.chunk);
            for (st.x[lo..hi], st.out[lo..hi]) |v, *o| {
                o.* = toF32(clampedRelu2Scalar(toF64(v), st.cs));
            }
        }
    };
    var st = State{
        .x = x,
        .out = out,
        .cs = cs,
        .chunk = (x.len + n_workers - 1) / n_workers,
    };
    var threads: [24]std.Thread = undefined;
    var spawned: usize = 0;
    for (1..n_workers) |wi| {
        threads[spawned] = std.Thread.spawn(.{}, State.entry, .{ &st, wi }) catch break;
        spawned += 1;
    }
    st.entry(0);
    for (threads[0..spawned]) |th| th.join();
    if (spawned + 1 < n_workers) {
        const covered = (spawned + 1) * st.chunk;
        if (covered < x.len) {
            for (x[covered..], out[covered..]) |v, *o| {
                o.* = toF32(clampedRelu2Scalar(toF64(v), cs));
            }
        }
    }
}

pub fn clampedRelu2Forward(
    allocator: Allocator,
    x: []const f32,
    clamp_scale: f32,
) !ClampedRelu2Forward {
    if (!(clamp_scale > 0.0) or !std.math.isFinite(clamp_scale)) return error.InvalidConfig;
    const out = try allocator.alloc(f32, x.len);
    errdefer allocator.free(out);
    const x_copy = try allocator.dupe(f32, x);
    errdefer allocator.free(x_copy);
    try fillClampedRelu2Out(x, out, clamp_scale);
    return .{
        .out = out,
        .cache = .{
            .allocator = allocator,
            .clamp_scale = clamp_scale,
            .x = x_copy,
        },
    };
}

/// No-grad variant of clampedRelu2Forward that avoids allocating/copying `x`.
pub fn clampedRelu2ForwardNoGrad(
    allocator: Allocator,
    x: []const f32,
    clamp_scale: f32,
) ![]f32 {
    if (!(clamp_scale > 0.0) or !std.math.isFinite(clamp_scale)) return error.InvalidConfig;
    const out = try allocator.alloc(f32, x.len);
    errdefer allocator.free(out);
    try fillClampedRelu2Out(x, out, clamp_scale);
    return out;
}

pub fn clampedRelu2Backward(
    allocator: Allocator,
    cache: *const ClampedRelu2Cache,
    grad_out: []const f32,
) ![]f32 {
    if (grad_out.len != cache.x.len) return error.InvalidShape;
    const grad_x = try allocator.alloc(f32, cache.x.len);
    const cs = toF64(cache.clamp_scale);
    for (cache.x, grad_out, 0..) |xv, gv, i| {
        grad_x[i] = toF32(toF64(gv) * clampedRelu2GradScalar(toF64(xv), cs));
    }
    return grad_x;
}

// ---------------------------------------------------------------------------
// Causal Depthwise Conv1d + SiLU (no bias)
// ---------------------------------------------------------------------------

pub const CausalConv1dCache = struct {
    allocator: Allocator,
    tokens: usize,
    channels: usize,
    k_size: usize,
    x: []f32,
    w: []f32,
    conv_pre_act: []f32,

    pub fn deinit(self: *CausalConv1dCache) void {
        self.allocator.free(self.x);
        self.allocator.free(self.w);
        self.allocator.free(self.conv_pre_act);
        self.* = undefined;
    }
};

pub const CausalConv1dForward = struct {
    out: []f32,
    cache: CausalConv1dCache,

    pub fn deinit(self: *CausalConv1dForward) void {
        self.cache.allocator.free(self.out);
        self.cache.deinit();
        self.* = undefined;
    }
};

pub const CausalConv1dGrads = struct {
    allocator: Allocator,
    grad_x: []f32,
    grad_w: []f32,

    pub fn deinit(self: *CausalConv1dGrads) void {
        self.allocator.free(self.grad_x);
        self.allocator.free(self.grad_w);
        self.* = undefined;
    }
};

/// `x` is `[tokens, channels]`, `w` is `[channels, k_size]`.
/// `conv[t, c] = sum_{k=0}^{k_size-1} w[c, k] * x[t - (k_size - 1 - k), c]`
/// followed by `silu(conv[t, c])`.
pub fn causalConv1dSiluForward(
    allocator: Allocator,
    x: []const f32,
    w: []const f32,
    tokens: usize,
    channels: usize,
    k_size: usize,
) !CausalConv1dForward {
    if (channels == 0 or k_size == 0) return error.InvalidShape;
    if (x.len != tokens * channels or w.len != channels * k_size) return error.InvalidShape;

    const out = try allocator.alloc(f32, x.len);
    errdefer allocator.free(out);
    const x_copy = try allocator.dupe(f32, x);
    errdefer allocator.free(x_copy);
    const w_copy = try allocator.dupe(f32, w);
    errdefer allocator.free(w_copy);
    const pre = try allocator.alloc(f32, x.len);
    errdefer allocator.free(pre);

    for (0..tokens) |t| {
        for (0..channels) |c| {
            var acc: f64 = 0.0;
            for (0..k_size) |k| {
                const lag = k_size - 1 - k;
                if (t >= lag) {
                    acc += toF64(w[c * k_size + k]) * toF64(x[(t - lag) * channels + c]);
                }
            }
            pre[t * channels + c] = toF32(acc);
            out[t * channels + c] = toF32(siluF64(acc));
        }
    }

    return .{
        .out = out,
        .cache = .{
            .allocator = allocator,
            .tokens = tokens,
            .channels = channels,
            .k_size = k_size,
            .x = x_copy,
            .w = w_copy,
            .conv_pre_act = pre,
        },
    };
}

pub fn causalConv1dSiluBackward(
    allocator: Allocator,
    cache: *const CausalConv1dCache,
    grad_out: []const f32,
) !CausalConv1dGrads {
    if (grad_out.len != cache.tokens * cache.channels) return error.InvalidShape;
    const grad_x = try allocator.alloc(f32, cache.x.len);
    errdefer allocator.free(grad_x);
    const grad_w = try allocator.alloc(f32, cache.w.len);
    errdefer allocator.free(grad_w);

    const grad_x64 = try allocator.alloc(f64, cache.x.len);
    defer allocator.free(grad_x64);
    @memset(grad_x64, 0.0);
    const grad_w64 = try allocator.alloc(f64, cache.w.len);
    defer allocator.free(grad_w64);
    @memset(grad_w64, 0.0);

    for (0..cache.tokens) |t| {
        for (0..cache.channels) |c| {
            const d_pre = toF64(grad_out[t * cache.channels + c]) *
                siluGradF64(toF64(cache.conv_pre_act[t * cache.channels + c]));
            for (0..cache.k_size) |k| {
                const lag = cache.k_size - 1 - k;
                if (t >= lag) {
                    const src_t = t - lag;
                    grad_w64[c * cache.k_size + k] += d_pre * toF64(cache.x[src_t * cache.channels + c]);
                    grad_x64[src_t * cache.channels + c] += d_pre * toF64(cache.w[c * cache.k_size + k]);
                }
            }
        }
    }
    for (grad_x, grad_x64) |*dst, v| dst.* = toF32(v);
    for (grad_w, grad_w64) |*dst, v| dst.* = toF32(v);

    return .{
        .allocator = allocator,
        .grad_x = grad_x,
        .grad_w = grad_w,
    };
}

// ---------------------------------------------------------------------------
// Gated DeltaProduct (GDP) with num_householder steps (default 3)
// ---------------------------------------------------------------------------

pub const GdpOptions = struct {
    tokens: usize,
    n_qk_heads: usize = 24,
    n_v_heads: usize = 24,
    d_k: usize = 128,
    d_v: usize = 64,
    num_householder: usize = 3,
    q_scale: f32 = 1.0 / @sqrt(128.0),
    l2_eps: f32 = 1e-6,
    norm_eps: f32 = 1e-5,
    checkpoint_stride: usize = 16,
};

pub const GdpCache = struct {
    allocator: Allocator,
    opts: GdpOptions,
    stride: usize,
    num_chunks: usize,
    state_elems: usize,
    q_raw: []f32,
    k_raw: []f32,
    v: []f32,
    z: []f32,
    a_raw: []f32,
    b_raw: []f32,
    a_log: []f32,
    dt_bias: []f32,
    norm_w: []f32,
    y_raw: []f32,
    checkpoints: []f32,

    pub fn deinit(self: *GdpCache) void {
        self.allocator.free(self.q_raw);
        self.allocator.free(self.k_raw);
        self.allocator.free(self.v);
        self.allocator.free(self.z);
        self.allocator.free(self.a_raw);
        self.allocator.free(self.b_raw);
        self.allocator.free(self.a_log);
        self.allocator.free(self.dt_bias);
        self.allocator.free(self.norm_w);
        self.allocator.free(self.y_raw);
        self.allocator.free(self.checkpoints);
        self.* = undefined;
    }
};

pub const GdpForward = struct {
    out: []f32, // [tokens, n_v_heads, d_v]
    final_state: []f32, // [n_v_heads, d_v, d_k]
    cache: GdpCache,

    pub fn deinit(self: *GdpForward) void {
        self.cache.allocator.free(self.out);
        self.cache.allocator.free(self.final_state);
        self.cache.deinit();
        self.* = undefined;
    }
};

pub const GdpGrads = struct {
    allocator: Allocator,
    grad_q_raw: []f32,
    grad_k_raw: []f32,
    grad_v: []f32,
    grad_z: []f32,
    grad_a_raw: []f32,
    grad_b_raw: []f32,
    grad_a_log: []f32,
    grad_dt_bias: []f32,
    grad_norm_w: []f32,
    grad_state_init: []f32,

    pub fn deinit(self: *GdpGrads) void {
        self.allocator.free(self.grad_q_raw);
        self.allocator.free(self.grad_k_raw);
        self.allocator.free(self.grad_v);
        self.allocator.free(self.grad_z);
        self.allocator.free(self.grad_a_raw);
        self.allocator.free(self.grad_b_raw);
        self.allocator.free(self.grad_a_log);
        self.allocator.free(self.grad_dt_bias);
        self.allocator.free(self.grad_norm_w);
        self.allocator.free(self.grad_state_init);
        self.* = undefined;
    }
};

fn sumSqF64(xs: []const f32) f64 {
    var sq: f64 = 0.0;
    for (xs) |v| {
        const vf = toF64(v);
        sq += vf * vf;
    }
    return sq;
}

fn gdpDeltaStepRow(state_row: []f32, kn: []const f64, v_j: f64, decay: f64, beta: f64) void {
    const V4 = @Vector(4, f64);
    const V4f32 = @Vector(4, f32);
    const decay_v: V4 = @splat(decay);
    var dot_v: V4 = @splat(0.0);
    var i: usize = 0;
    while (i + 4 <= state_row.len) : (i += 4) {
        const s_f32: V4f32 = state_row[i..][0..4].*;
        const s_dec: V4 = @as(V4, @floatCast(s_f32)) * decay_v;
        const k_v: V4 = kn[i..][0..4].*;
        const s_out: V4f32 = @floatCast(s_dec);
        state_row[i..][0..4].* = s_out;
        dot_v += s_dec * k_v;
    }
    var dot: f64 = @reduce(.Add, dot_v);
    while (i < state_row.len) : (i += 1) {
        const s_dec = toF64(state_row[i]) * decay;
        state_row[i] = toF32(s_dec);
        dot += s_dec * kn[i];
    }

    const bd_v: V4 = @splat(beta * (v_j - dot));
    const bd = beta * (v_j - dot);
    i = 0;
    while (i + 4 <= state_row.len) : (i += 4) {
        const s_f32: V4f32 = state_row[i..][0..4].*;
        const k_v: V4 = kn[i..][0..4].*;
        const updated: V4 = @as(V4, @floatCast(s_f32)) + bd_v * k_v;
        const updated_f32: V4f32 = @floatCast(updated);
        state_row[i..][0..4].* = updated_f32;
    }
    while (i < state_row.len) : (i += 1) {
        state_row[i] = toF32(toF64(state_row[i]) + bd * kn[i]);
    }
}

fn gdpDotRowF64(state_row: []const f32, qn: []const f64) f64 {
    const V4 = @Vector(4, f64);
    const V4f32 = @Vector(4, f32);
    var acc_v: V4 = @splat(0.0);
    var i: usize = 0;
    while (i + 4 <= state_row.len) : (i += 4) {
        const s_f32: V4f32 = state_row[i..][0..4].*;
        const q_v: V4 = qn[i..][0..4].*;
        acc_v += @as(V4, @floatCast(s_f32)) * q_v;
    }
    var acc: f64 = @reduce(.Add, acc_v);
    while (i < state_row.len) : (i += 1) {
        acc += toF64(state_row[i]) * qn[i];
    }
    return acc;
}

fn l2NormBackwardAdd(
    raw: []const f32,
    d_norm: []const f64,
    scale: f64,
    eps: f64,
    grad_raw_out: []f32,
) void {
    const inv = 1.0 / @sqrt(sumSqF64(raw) + eps);
    const inv3 = inv * inv * inv;
    var dot: f64 = 0.0;
    for (raw, d_norm) |rv, dv| dot += toF64(rv) * dv;
    for (raw, d_norm, grad_raw_out) |rv, dv, *g| {
        const d_in = scale * (dv * inv - toF64(rv) * dot * inv3);
        g.* = toF32(toF64(g.*) + d_in);
    }
}

inline fn gdpStepTokenHead(
    t: usize,
    hv: usize,
    out: []f32,
    state_head: []f32,
    y_raw_all: ?[]f32,
    q_raw: []const f32,
    k_raw: []const f32,
    v: []const f32,
    z: []const f32,
    a_raw: []const f32,
    b_raw: []const f32,
    a_log: []const f32,
    dt_bias: []const f32,
    norm_w: []const f32,
    opts: GdpOptions,
    qn: []f64,
    kn: []f64,
    y_head_scratch: []f32,
) void {
    const n_qk = opts.n_qk_heads;
    const n_v = opts.n_v_heads;
    const d_k = opts.d_k;
    const d_v = opts.d_v;
    const hh_n = opts.num_householder;
    const group = n_v / n_qk;
    const l2_eps = toF64(opts.l2_eps);
    const norm_eps = toF64(opts.norm_eps);
    const q_scale_f = toF64(opts.q_scale);
    const dv_f: f64 = @floatFromInt(d_v);

    const hk = hv / group;
    const q_src = q_raw[(t * n_qk + hk) * d_k ..][0..d_k];
    const inv_q = 1.0 / @sqrt(sumSqF64(q_src) + l2_eps);
    const c_q = inv_q * q_scale_f;
    for (q_src, 0..) |val, i| qn[i] = toF64(val) * c_q;

    const x_dt = toF64(a_raw[t * n_v + hv]) + toF64(dt_bias[hv]);
    const sp = softplusF64(x_dt);
    const exp_a = @exp(toF64(a_log[hv]));
    const decay_t = @exp(-exp_a * sp);

    for (0..hh_n) |hh| {
        const k_src = k_raw[((t * n_qk + hk) * hh_n + hh) * d_k ..][0..d_k];
        const inv_k = 1.0 / @sqrt(sumSqF64(k_src) + l2_eps);
        for (k_src, 0..) |val, i| kn[i] = toF64(val) * inv_k;

        const beta = sigmoidF64(toF64(b_raw[(t * n_v + hv) * hh_n + hh]));
        const decay = if (hh == 0) decay_t else 1.0;
        const v_base = ((t * n_v + hv) * hh_n + hh) * d_v;
        for (0..d_v) |j| {
            const row = j * d_k;
            gdpDeltaStepRow(state_head[row .. row + d_k], kn, toF64(v[v_base + j]), decay, beta);
        }
    }

    const y_base = (t * n_v + hv) * d_v;
    const y_head: []f32 = if (y_raw_all) |yr| yr[y_base..][0..d_v] else y_head_scratch;
    for (0..d_v) |j| {
        const row = j * d_k;
        y_head[j] = toF32(gdpDotRowF64(state_head[row .. row + d_k], qn));
    }

    var sq_y: f64 = 0.0;
    for (0..d_v) |j| {
        const yv = toF64(y_head[j]);
        sq_y += yv * yv;
    }
    const inv_rms = 1.0 / @sqrt(sq_y / dv_f + norm_eps);
    const nw_base = hv * d_v;
    for (0..d_v) |j| {
        const normed = toF64(y_head[j]) * inv_rms * toF64(norm_w[nw_base + j]);
        const zv = toF64(z[y_base + j]);
        out[y_base + j] = toF32(normed * siluF64(zv));
    }
}

fn gdpRunTokenLoop(
    out: []f32,
    state: []f32,
    y_raw_all: ?[]f32,
    checkpoints: ?[]f32,
    stride: usize,
    num_chunks: usize,
    q_raw: []const f32,
    k_raw: []const f32,
    v: []const f32,
    z: []const f32,
    a_raw: []const f32,
    b_raw: []const f32,
    a_log: []const f32,
    dt_bias: []const f32,
    norm_w: []const f32,
    opts: GdpOptions,
    qn: []f64,
    kn: []f64,
    y_head_scratch: []f32,
) void {
    const T = opts.tokens;
    const n_v = opts.n_v_heads;
    const head_state_elems = opts.d_v * opts.d_k;
    const state_elems = n_v * head_state_elems;

    for (0..T) |t| {
        for (0..n_v) |hv| {
            const st_head = state[hv * head_state_elems ..][0..head_state_elems];
            gdpStepTokenHead(
                t,
                hv,
                out,
                st_head,
                y_raw_all,
                q_raw,
                k_raw,
                v,
                z,
                a_raw,
                b_raw,
                a_log,
                dt_bias,
                norm_w,
                opts,
                qn,
                kn,
                y_head_scratch,
            );
        }
        if (checkpoints) |cp| {
            if ((t + 1) % stride == 0) {
                const c = (t + 1) / stride;
                if (c < num_chunks) {
                    @memcpy(cp[c * state_elems .. (c + 1) * state_elems], state);
                }
            }
        }
    }
}

/// Evaluates a single value head `hv` over `t = 0..T`, keeping its `[d_v, d_k]` state L1-resident.
pub fn gdpForwardNoGradHead(
    hv: usize,
    out: []f32,
    state_head: []f32,
    q_raw: []const f32,
    k_raw: []const f32,
    v: []const f32,
    z: []const f32,
    a_raw: []const f32,
    b_raw: []const f32,
    a_log: []const f32,
    dt_bias: []const f32,
    norm_w: []const f32,
    opts: GdpOptions,
    qn: []f64,
    kn: []f64,
    y_head_scratch: []f32,
) void {
    for (0..opts.tokens) |t| {
        gdpStepTokenHead(
            t,
            hv,
            out,
            state_head,
            null,
            q_raw,
            k_raw,
            v,
            z,
            a_raw,
            b_raw,
            a_log,
            dt_bias,
            norm_w,
            opts,
            qn,
            kn,
            y_head_scratch,
        );
    }
}

pub fn gdpForward(
    allocator: Allocator,
    q_raw: []const f32,
    k_raw: []const f32,
    v: []const f32,
    z: []const f32,
    a_raw: []const f32,
    b_raw: []const f32,
    a_log: []const f32,
    dt_bias: []const f32,
    norm_w: []const f32,
    state_init: []const f32,
    opts: GdpOptions,
) !GdpForward {
    if (opts.d_k == 0 or opts.d_v == 0 or opts.n_qk_heads == 0 or opts.n_v_heads == 0 or opts.num_householder == 0) {
        return error.InvalidShape;
    }
    if (opts.n_v_heads % opts.n_qk_heads != 0) return error.InvalidShape;
    const T = opts.tokens;
    const n_qk = opts.n_qk_heads;
    const n_v = opts.n_v_heads;
    const d_k = opts.d_k;
    const d_v = opts.d_v;
    const hh_n = opts.num_householder;
    const state_elems = n_v * d_v * d_k;

    if (q_raw.len != T * n_qk * d_k) return error.InvalidShape;
    if (k_raw.len != T * n_qk * hh_n * d_k) return error.InvalidShape;
    if (v.len != T * n_v * hh_n * d_v) return error.InvalidShape;
    if (z.len != T * n_v * d_v) return error.InvalidShape;
    if (a_raw.len != T * n_v) return error.InvalidShape;
    if (b_raw.len != T * n_v * hh_n) return error.InvalidShape;
    if (a_log.len != n_v or dt_bias.len != n_v) return error.InvalidShape;
    if (norm_w.len != n_v * d_v) return error.InvalidShape;
    if (state_init.len != state_elems) return error.InvalidShape;

    const stride = if (opts.checkpoint_stride == 0) 16 else opts.checkpoint_stride;
    const num_chunks = @max(@as(usize, 1), (T + stride - 1) / stride);

    const out = try allocator.alloc(f32, T * n_v * d_v);
    errdefer allocator.free(out);
    const final_state = try allocator.alloc(f32, state_elems);
    errdefer allocator.free(final_state);

    const q_copy = try allocator.dupe(f32, q_raw);
    errdefer allocator.free(q_copy);
    const k_copy = try allocator.dupe(f32, k_raw);
    errdefer allocator.free(k_copy);
    const v_copy = try allocator.dupe(f32, v);
    errdefer allocator.free(v_copy);
    const z_copy = try allocator.dupe(f32, z);
    errdefer allocator.free(z_copy);
    const a_copy = try allocator.dupe(f32, a_raw);
    errdefer allocator.free(a_copy);
    const b_copy = try allocator.dupe(f32, b_raw);
    errdefer allocator.free(b_copy);
    const alog_copy = try allocator.dupe(f32, a_log);
    errdefer allocator.free(alog_copy);
    const dtb_copy = try allocator.dupe(f32, dt_bias);
    errdefer allocator.free(dtb_copy);
    const nw_copy = try allocator.dupe(f32, norm_w);
    errdefer allocator.free(nw_copy);
    const y_raw = try allocator.alloc(f32, T * n_v * d_v);
    errdefer allocator.free(y_raw);
    const checkpoints = try allocator.alloc(f32, num_chunks * state_elems);
    errdefer allocator.free(checkpoints);

    const state = try allocator.alloc(f32, state_elems);
    defer allocator.free(state);
    @memcpy(state, state_init);
    @memcpy(checkpoints[0..state_elems], state_init);

    const qn = try allocator.alloc(f64, d_k);
    defer allocator.free(qn);
    const kn = try allocator.alloc(f64, d_k);
    defer allocator.free(kn);

    gdpRunTokenLoop(
        out,
        state,
        y_raw,
        checkpoints,
        stride,
        num_chunks,
        q_copy,
        k_copy,
        v_copy,
        z_copy,
        a_copy,
        b_copy,
        alog_copy,
        dtb_copy,
        nw_copy,
        opts,
        qn,
        kn,
        &.{},
    );
    @memcpy(final_state, state);

    return .{
        .out = out,
        .final_state = final_state,
        .cache = .{
            .allocator = allocator,
            .opts = opts,
            .stride = stride,
            .num_chunks = num_chunks,
            .state_elems = state_elems,
            .q_raw = q_copy,
            .k_raw = k_copy,
            .v = v_copy,
            .z = z_copy,
            .a_raw = a_copy,
            .b_raw = b_copy,
            .a_log = alog_copy,
            .dt_bias = dtb_copy,
            .norm_w = nw_copy,
            .y_raw = y_raw,
            .checkpoints = checkpoints,
        },
    };
}

/// No-grad variant of gdpForward that avoids backward cache copies, checkpoints, and `y_raw`.
pub fn gdpForwardNoGrad(
    allocator: Allocator,
    q_raw: []const f32,
    k_raw: []const f32,
    v: []const f32,
    z: []const f32,
    a_raw: []const f32,
    b_raw: []const f32,
    a_log: []const f32,
    dt_bias: []const f32,
    norm_w: []const f32,
    state_init: []const f32,
    opts: GdpOptions,
) ![]f32 {
    if (opts.d_k == 0 or opts.d_v == 0 or opts.n_qk_heads == 0 or opts.n_v_heads == 0 or opts.num_householder == 0) {
        return error.InvalidShape;
    }
    if (opts.n_v_heads % opts.n_qk_heads != 0) return error.InvalidShape;
    const T = opts.tokens;
    const n_qk = opts.n_qk_heads;
    const n_v = opts.n_v_heads;
    const d_k = opts.d_k;
    const d_v = opts.d_v;
    const hh_n = opts.num_householder;
    const state_elems = n_v * d_v * d_k;

    if (q_raw.len != T * n_qk * d_k) return error.InvalidShape;
    if (k_raw.len != T * n_qk * hh_n * d_k) return error.InvalidShape;
    if (v.len != T * n_v * hh_n * d_v) return error.InvalidShape;
    if (z.len != T * n_v * d_v) return error.InvalidShape;
    if (a_raw.len != T * n_v) return error.InvalidShape;
    if (b_raw.len != T * n_v * hh_n) return error.InvalidShape;
    if (a_log.len != n_v or dt_bias.len != n_v) return error.InvalidShape;
    if (norm_w.len != n_v * d_v) return error.InvalidShape;
    if (state_init.len != state_elems) return error.InvalidShape;

    const out = try allocator.alloc(f32, T * n_v * d_v);
    errdefer allocator.free(out);
    const head_state_elems = d_v * d_k;
    const state_head = try allocator.alloc(f32, head_state_elems);
    defer allocator.free(state_head);

    var qn_stack: [256]f64 = undefined;
    var kn_stack: [256]f64 = undefined;
    var y_stack: [256]f32 = undefined;
    var qn_heap: ?[]f64 = null;
    defer if (qn_heap) |buf| allocator.free(buf);
    var kn_heap: ?[]f64 = null;
    defer if (kn_heap) |buf| allocator.free(buf);
    var y_heap: ?[]f32 = null;
    defer if (y_heap) |buf| allocator.free(buf);

    const qn: []f64 = if (d_k <= qn_stack.len) qn_stack[0..d_k] else blk: {
        qn_heap = try allocator.alloc(f64, d_k);
        break :blk qn_heap.?;
    };
    const kn: []f64 = if (d_k <= kn_stack.len) kn_stack[0..d_k] else blk: {
        kn_heap = try allocator.alloc(f64, d_k);
        break :blk kn_heap.?;
    };
    const y_head: []f32 = if (d_v <= y_stack.len) y_stack[0..d_v] else blk: {
        y_heap = try allocator.alloc(f32, d_v);
        break :blk y_heap.?;
    };

    for (0..n_v) |hv| {
        @memcpy(state_head, state_init[hv * head_state_elems ..][0..head_state_elems]);
        gdpForwardNoGradHead(
            hv,
            out,
            state_head,
            q_raw,
            k_raw,
            v,
            z,
            a_raw,
            b_raw,
            a_log,
            dt_bias,
            norm_w,
            opts,
            qn,
            kn,
            y_head,
        );
    }
    return out;
}

pub fn gdpBackward(
    allocator: Allocator,
    cache: *const GdpCache,
    grad_out: []const f32,
    grad_final_state: ?[]const f32,
) !GdpGrads {
    const opts = cache.opts;
    const T = opts.tokens;
    const n_qk = opts.n_qk_heads;
    const n_v = opts.n_v_heads;
    const d_k = opts.d_k;
    const d_v = opts.d_v;
    const hh_n = opts.num_householder;
    const group = n_v / n_qk;
    const l2_eps = toF64(opts.l2_eps);
    const norm_eps = toF64(opts.norm_eps);
    const q_scale_f = toF64(opts.q_scale);
    const dv_f: f64 = @floatFromInt(d_v);
    const state_elems = cache.state_elems;
    const head_state_elems = d_v * d_k;

    if (grad_out.len != T * n_v * d_v) return error.InvalidShape;
    if (grad_final_state) |gfs| {
        if (gfs.len != state_elems) return error.InvalidShape;
    }

    const grad_q_raw = try allocator.alloc(f32, T * n_qk * d_k);
    errdefer allocator.free(grad_q_raw);
    @memset(grad_q_raw, 0.0);
    const grad_k_raw = try allocator.alloc(f32, T * n_qk * hh_n * d_k);
    errdefer allocator.free(grad_k_raw);
    @memset(grad_k_raw, 0.0);
    const grad_v = try allocator.alloc(f32, T * n_v * hh_n * d_v);
    errdefer allocator.free(grad_v);
    @memset(grad_v, 0.0);
    const grad_z = try allocator.alloc(f32, T * n_v * d_v);
    errdefer allocator.free(grad_z);
    @memset(grad_z, 0.0);
    const grad_a_raw = try allocator.alloc(f32, T * n_v);
    errdefer allocator.free(grad_a_raw);
    @memset(grad_a_raw, 0.0);
    const grad_b_raw = try allocator.alloc(f32, T * n_v * hh_n);
    errdefer allocator.free(grad_b_raw);
    @memset(grad_b_raw, 0.0);
    const grad_a_log = try allocator.alloc(f32, n_v);
    errdefer allocator.free(grad_a_log);
    const grad_dt_bias = try allocator.alloc(f32, n_v);
    errdefer allocator.free(grad_dt_bias);
    const grad_norm_w = try allocator.alloc(f32, n_v * d_v);
    errdefer allocator.free(grad_norm_w);
    const grad_state_init = try allocator.alloc(f32, state_elems);
    errdefer allocator.free(grad_state_init);

    const grad_a_log64 = try allocator.alloc(f64, n_v);
    defer allocator.free(grad_a_log64);
    @memset(grad_a_log64, 0.0);
    const grad_dt_bias64 = try allocator.alloc(f64, n_v);
    defer allocator.free(grad_dt_bias64);
    @memset(grad_dt_bias64, 0.0);
    const grad_norm_w64 = try allocator.alloc(f64, n_v * d_v);
    defer allocator.free(grad_norm_w64);
    @memset(grad_norm_w64, 0.0);

    const dS = try allocator.alloc(f64, state_elems);
    defer allocator.free(dS);
    if (grad_final_state) |gfs| {
        for (dS, gfs) |*dst, g| dst.* = toF64(g);
    } else {
        @memset(dS, 0.0);
    }

    const chunk_buf = try allocator.alloc(f32, (cache.stride + 1) * state_elems);
    defer allocator.free(chunk_buf);
    const hh_states = try allocator.alloc(f32, (hh_n + 1) * head_state_elems);
    defer allocator.free(hh_states);

    const qn = try allocator.alloc(f64, d_k);
    defer allocator.free(qn);
    const kn = try allocator.alloc(f64, d_k);
    defer allocator.free(kn);
    const dqn = try allocator.alloc(f64, d_k);
    defer allocator.free(dqn);
    const dkn = try allocator.alloc(f64, d_k);
    defer allocator.free(dkn);
    const gy = try allocator.alloc(f64, d_v);
    defer allocator.free(gy);

    var ci: usize = cache.num_chunks;
    while (ci > 0) {
        ci -= 1;
        const t_start = ci * cache.stride;
        if (t_start >= T) continue;
        const t_end = @min(T, t_start + cache.stride);
        const len = t_end - t_start;

        @memcpy(chunk_buf[0..state_elems], cache.checkpoints[ci * state_elems ..][0..state_elems]);
        for (0..len) |l| {
            const t = t_start + l;
            const prev_slice = chunk_buf[l * state_elems ..][0..state_elems];
            const next_slice = chunk_buf[(l + 1) * state_elems ..][0..state_elems];
            @memcpy(next_slice, prev_slice);
            for (0..n_v) |hv| {
                const hk = hv / group;
                const x_dt = toF64(cache.a_raw[t * n_v + hv]) + toF64(cache.dt_bias[hv]);
                const sp = softplusF64(x_dt);
                const exp_a = @exp(toF64(cache.a_log[hv]));
                const decay_t = @exp(-exp_a * sp);
                const st_base = hv * head_state_elems;
                for (0..hh_n) |hh| {
                    const k_src = cache.k_raw[((t * n_qk + hk) * hh_n + hh) * d_k ..][0..d_k];
                    const inv_k = 1.0 / @sqrt(sumSqF64(k_src) + l2_eps);
                    for (k_src, 0..) |val, i| kn[i] = toF64(val) * inv_k;
                    const beta = sigmoidF64(toF64(cache.b_raw[(t * n_v + hv) * hh_n + hh]));
                    const decay = if (hh == 0) decay_t else 1.0;
                    const v_base = ((t * n_v + hv) * hh_n + hh) * d_v;
                    for (0..d_v) |j| {
                        const row = st_base + j * d_k;
                        gdpDeltaStepRow(next_slice[row .. row + d_k], kn, toF64(cache.v[v_base + j]), decay, beta);
                    }
                }
            }
        }

        var l_rev: usize = len;
        while (l_rev > 0) {
            l_rev -= 1;
            const t = t_start + l_rev;
            const s_prev_all = chunk_buf[l_rev * state_elems ..][0..state_elems];
            const s_after_all = chunk_buf[(l_rev + 1) * state_elems ..][0..state_elems];

            for (0..n_v) |hv| {
                const hk = hv / group;
                const st_base = hv * head_state_elems;
                const y_base = (t * n_v + hv) * d_v;
                const nw_base = hv * d_v;

                // 1. Output gate + per-head RMSNorm backward
                var sq_y: f64 = 0.0;
                for (0..d_v) |j| {
                    const yv = toF64(cache.y_raw[y_base + j]);
                    sq_y += yv * yv;
                }
                const inv_rms = 1.0 / @sqrt(sq_y / dv_f + norm_eps);
                const inv_rms2 = inv_rms * inv_rms;
                var dot_gn: f64 = 0.0;
                for (0..d_v) |j| {
                    const go = toF64(grad_out[y_base + j]);
                    const zv = toF64(cache.z[y_base + j]);
                    const gate = siluF64(zv);
                    const yv = toF64(cache.y_raw[y_base + j]);
                    const normed = yv * inv_rms * toF64(cache.norm_w[nw_base + j]);
                    grad_z[y_base + j] = toF32(go * normed * siluGradF64(zv));
                    const d_normed = go * gate;
                    grad_norm_w64[nw_base + j] += d_normed * yv * inv_rms;
                    const gwi = d_normed * toF64(cache.norm_w[nw_base + j]);
                    gy[j] = gwi;
                    dot_gn += gwi * yv;
                }
                const rms_scale_term = dot_gn * inv_rms2 / dv_f;
                for (0..d_v) |j| {
                    gy[j] = inv_rms * (gy[j] - toF64(cache.y_raw[y_base + j]) * rms_scale_term);
                }

                // 2. Readout backward: y_raw[j] = S_after[j] . qn
                const q_src = cache.q_raw[(t * n_qk + hk) * d_k ..][0..d_k];
                const inv_q = 1.0 / @sqrt(sumSqF64(q_src) + l2_eps);
                const c_q = inv_q * q_scale_f;
                for (q_src, 0..) |val, i| qn[i] = toF64(val) * c_q;

                const s_after = s_after_all[st_base..][0..head_state_elems];
                const dS_h = dS[st_base..][0..head_state_elems];
                @memset(dqn, 0.0);
                for (0..d_v) |j| {
                    const gyj = gy[j];
                    for (0..d_k) |i| {
                        dqn[i] += gyj * toF64(s_after[j * d_k + i]);
                        dS_h[j * d_k + i] += gyj * qn[i];
                    }
                }
                l2NormBackwardAdd(
                    q_src,
                    dqn,
                    q_scale_f,
                    l2_eps,
                    grad_q_raw[(t * n_qk + hk) * d_k ..][0..d_k],
                );

                // 3. Reconstruct per-Householder intermediate states for (t, hv)
                const x_dt = toF64(cache.a_raw[t * n_v + hv]) + toF64(cache.dt_bias[hv]);
                const sp = softplusF64(x_dt);
                const exp_a = @exp(toF64(cache.a_log[hv]));
                const decay_t = @exp(-exp_a * sp);
                const s_prev = s_prev_all[st_base..][0..head_state_elems];
                // hh_states[0] = decay_t * s_prev
                for (0..head_state_elems) |idx| {
                    hh_states[idx] = toF32(toF64(s_prev[idx]) * decay_t);
                }
                for (0..hh_n) |hh| {
                    const cur_in = hh_states[hh * head_state_elems ..][0..head_state_elems];
                    const cur_out = hh_states[(hh + 1) * head_state_elems ..][0..head_state_elems];
                    @memcpy(cur_out, cur_in);
                    const k_src = cache.k_raw[((t * n_qk + hk) * hh_n + hh) * d_k ..][0..d_k];
                    const inv_k = 1.0 / @sqrt(sumSqF64(k_src) + l2_eps);
                    for (k_src, 0..) |val, i| kn[i] = toF64(val) * inv_k;
                    const beta = sigmoidF64(toF64(cache.b_raw[(t * n_v + hv) * hh_n + hh]));
                    const v_base = ((t * n_v + hv) * hh_n + hh) * d_v;
                    for (0..d_v) |j| {
                        gdpDeltaStepRow(cur_out[j * d_k ..][0..d_k], kn, toF64(cache.v[v_base + j]), 1.0, beta);
                    }
                }

                // 4. Reverse Householder steps hh = hh_n - 1 .. 0
                var hh_rev: usize = hh_n;
                while (hh_rev > 0) {
                    hh_rev -= 1;
                    const s_in = hh_states[hh_rev * head_state_elems ..][0..head_state_elems];
                    const k_src = cache.k_raw[((t * n_qk + hk) * hh_n + hh_rev) * d_k ..][0..d_k];
                    const inv_k = 1.0 / @sqrt(sumSqF64(k_src) + l2_eps);
                    for (k_src, 0..) |val, i| kn[i] = toF64(val) * inv_k;
                    const beta = sigmoidF64(toF64(cache.b_raw[(t * n_v + hv) * hh_n + hh_rev]));
                    const v_base = ((t * n_v + hv) * hh_n + hh_rev) * d_v;

                    @memset(dkn, 0.0);
                    var d_beta: f64 = 0.0;
                    for (0..d_v) |j| {
                        var dot_dS_kn: f64 = 0.0;
                        var dot_S_kn: f64 = 0.0;
                        for (0..d_k) |i| {
                            dot_dS_kn += dS_h[j * d_k + i] * kn[i];
                            dot_S_kn += toF64(s_in[j * d_k + i]) * kn[i];
                        }
                        const v_delta = toF64(cache.v[v_base + j]) - dot_S_kn;
                        d_beta += dot_dS_kn * v_delta;
                        const dv_j = beta * dot_dS_kn;
                        grad_v[v_base + j] = toF32(dv_j);
                        const d_dot_S_kn = -dv_j;
                        for (0..d_k) |i| {
                            dkn[i] += dS_h[j * d_k + i] * beta * v_delta + d_dot_S_kn * toF64(s_in[j * d_k + i]);
                            dS_h[j * d_k + i] += d_dot_S_kn * kn[i];
                        }
                    }
                    grad_b_raw[(t * n_v + hv) * hh_n + hh_rev] = toF32(d_beta * beta * (1.0 - beta));
                    l2NormBackwardAdd(
                        k_src,
                        dkn,
                        1.0,
                        l2_eps,
                        grad_k_raw[((t * n_qk + hk) * hh_n + hh_rev) * d_k ..][0..d_k],
                    );
                }

                // 5. Decay backward across hh=0 entry: s_dec = decay_t * s_prev
                var d_decay: f64 = 0.0;
                for (0..head_state_elems) |idx| {
                    d_decay += dS_h[idx] * toF64(s_prev[idx]);
                    dS_h[idx] *= decay_t;
                }
                const d_log_decay = d_decay * decay_t;
                const d_sp = -d_log_decay * exp_a;
                const sig_dt = sigmoidF64(x_dt);
                grad_a_raw[t * n_v + hv] = toF32(d_sp * sig_dt);
                grad_dt_bias64[hv] += d_sp * sig_dt;
                grad_a_log64[hv] += -d_log_decay * exp_a * sp;
            }
        }
    }

    for (grad_a_log, grad_a_log64) |*dst, v_acc| dst.* = toF32(v_acc);
    for (grad_dt_bias, grad_dt_bias64) |*dst, v_acc| dst.* = toF32(v_acc);
    for (grad_norm_w, grad_norm_w64) |*dst, v_acc| dst.* = toF32(v_acc);
    for (grad_state_init, dS) |*dst, v_acc| dst.* = toF32(v_acc);

    return .{
        .allocator = allocator,
        .grad_q_raw = grad_q_raw,
        .grad_k_raw = grad_k_raw,
        .grad_v = grad_v,
        .grad_z = grad_z,
        .grad_a_raw = grad_a_raw,
        .grad_b_raw = grad_b_raw,
        .grad_a_log = grad_a_log,
        .grad_dt_bias = grad_dt_bias,
        .grad_norm_w = grad_norm_w,
        .grad_state_init = grad_state_init,
    };
}

// ---------------------------------------------------------------------------
// DSA Indexer Top-K Selection + Sparse MQA (NoPE)
// ---------------------------------------------------------------------------

const ScoredKey = struct {
    idx: usize,
    score: f64,
};

fn scoredKeyBefore(a: ScoredKey, b: ScoredKey) bool {
    if (a.score != b.score) return a.score > b.score;
    return a.idx < b.idx;
}

/// Select top-k causal key indices (`<= t`) using the DSA indexer score:
/// `s[t, s] = sum_h (w_raw[t, h] * scale) * max(0, dot(q_idx[t, h], k_idx[s]))`
/// where `scale = 1 / sqrt(idx_dim * n_idx_heads)`.
pub fn dsaIndexerSelect(
    allocator: Allocator,
    q_idx: []const f32, // [T, n_idx_heads, idx_dim]
    k_idx: []const f32, // [T, idx_dim]
    w_raw: []const f32, // [T, n_idx_heads]
    tokens: usize,
    n_idx_heads: usize,
    idx_dim: usize,
    topk: usize,
) ![]i32 {
    if (n_idx_heads == 0 or idx_dim == 0) return error.InvalidShape;
    if (q_idx.len != tokens * n_idx_heads * idx_dim or
        k_idx.len != tokens * idx_dim or
        w_raw.len != tokens * n_idx_heads)
    {
        return error.InvalidShape;
    }

    const out = try allocator.alloc(i32, tokens * topk);
    errdefer allocator.free(out);
    @memset(out, -1);
    if (topk == 0 or tokens == 0) return out;

    // Fast path when sequence length <= topk: every causal key 0..t fits.
    if (tokens <= topk) {
        for (0..tokens) |t| {
            for (0..t + 1) |s| {
                out[t * topk + s] = @intCast(s);
            }
        }
        return out;
    }

    const w_scale = 1.0 / (@sqrt(@as(f64, @floatFromInt(idx_dim))) * @sqrt(@as(f64, @floatFromInt(n_idx_heads))));
    const cands = try allocator.alloc(ScoredKey, tokens);
    defer allocator.free(cands);

    for (0..tokens) |t| {
        const n_vis = t + 1;
        if (n_vis <= topk) {
            for (0..n_vis) |s| out[t * topk + s] = @intCast(s);
            continue;
        }
        for (0..n_vis) |s| {
            const krow = k_idx[s * idx_dim ..][0..idx_dim];
            var total: f64 = 0.0;
            for (0..n_idx_heads) |h| {
                const qrow = q_idx[(t * n_idx_heads + h) * idx_dim ..][0..idx_dim];
                var dot: f64 = 0.0;
                for (qrow, krow) |qv, kv| dot += toF64(qv) * toF64(kv);
                if (dot > 0.0) {
                    total += (toF64(w_raw[t * n_idx_heads + h]) * w_scale) * dot;
                }
            }
            cands[s] = .{ .idx = s, .score = total };
        }
        std.mem.sort(ScoredKey, cands[0..n_vis], {}, struct {
            fn lt(_: void, lhs: ScoredKey, rhs: ScoredKey) bool {
                return scoredKeyBefore(lhs, rhs);
            }
        }.lt);
        for (0..topk) |k| {
            out[t * topk + k] = @intCast(cands[k].idx);
        }
    }
    return out;
}

pub const SparseMqaCache = struct {
    allocator: Allocator,
    tokens: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    topk: usize,
    scale: f32,
    q: []f32,
    k: []f32,
    v: []f32,
    indices: ?[]i32, // [tokens, topk] or null for full causal

    pub fn deinit(self: *SparseMqaCache) void {
        self.allocator.free(self.q);
        self.allocator.free(self.k);
        self.allocator.free(self.v);
        if (self.indices) |idx| self.allocator.free(idx);
        self.* = undefined;
    }
};

pub const SparseMqaForward = struct {
    out: []f32, // [tokens, n_heads, head_dim]
    cache: SparseMqaCache,

    pub fn deinit(self: *SparseMqaForward) void {
        self.cache.allocator.free(self.out);
        self.cache.deinit();
        self.* = undefined;
    }
};

pub const SparseMqaGrads = struct {
    allocator: Allocator,
    grad_q: []f32,
    grad_k: []f32,
    grad_v: []f32,

    pub fn deinit(self: *SparseMqaGrads) void {
        self.allocator.free(self.grad_q);
        self.allocator.free(self.grad_k);
        self.allocator.free(self.grad_v);
        self.* = undefined;
    }
};

pub fn sparseMqaForward(
    allocator: Allocator,
    q: []const f32,
    k: []const f32,
    v: []const f32,
    topk_indices: ?[]const i32,
    tokens: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    topk: usize,
    scale_override: ?f32,
) !SparseMqaForward {
    if (n_heads == 0 or n_kv_heads == 0 or head_dim == 0 or n_heads % n_kv_heads != 0) {
        return error.InvalidShape;
    }
    if (q.len != tokens * n_heads * head_dim or
        k.len != tokens * n_kv_heads * head_dim or
        v.len != tokens * n_kv_heads * head_dim)
    {
        return error.InvalidShape;
    }
    if (topk_indices) |idx| {
        if (idx.len != tokens * topk) return error.InvalidShape;
    }

    const scale: f32 = scale_override orelse @floatCast(1.0 / @sqrt(@as(f64, @floatFromInt(head_dim))));
    const scale_f = toF64(scale);
    const group = n_heads / n_kv_heads;

    const out = try allocator.alloc(f32, q.len);
    errdefer allocator.free(out);
    const q_copy = try allocator.dupe(f32, q);
    errdefer allocator.free(q_copy);
    const k_copy = try allocator.dupe(f32, k);
    errdefer allocator.free(k_copy);
    const v_copy = try allocator.dupe(f32, v);
    errdefer allocator.free(v_copy);
    const idx_copy: ?[]i32 = if (topk_indices) |idx| try allocator.dupe(i32, idx) else null;
    errdefer if (idx_copy) |ic| allocator.free(ic);

    const max_cand = if (topk_indices != null) topk else tokens;
    const scores = try allocator.alloc(f64, @max(max_cand, 1));
    defer allocator.free(scores);
    const sel_s = try allocator.alloc(usize, @max(max_cand, 1));
    defer allocator.free(sel_s);

    var acc_stack: [512]f64 = undefined;
    var acc_heap: ?[]f64 = null;
    defer if (acc_heap) |buf| allocator.free(buf);
    const acc_buf: []f64 = if (head_dim <= acc_stack.len) acc_stack[0..head_dim] else blk: {
        acc_heap = try allocator.alloc(f64, head_dim);
        break :blk acc_heap.?;
    };
    const V4 = @Vector(4, f64);
    const V4f32 = @Vector(4, f32);

    for (0..tokens) |t| {
        var n_sel: usize = 0;
        if (topk_indices) |idx| {
            for (0..topk) |ki| {
                const raw_s = idx[t * topk + ki];
                if (raw_s >= 0 and @as(usize, @intCast(raw_s)) <= t) {
                    sel_s[n_sel] = @intCast(raw_s);
                    n_sel += 1;
                }
            }
        } else {
            for (0..t + 1) |s| {
                sel_s[n_sel] = s;
                n_sel += 1;
            }
        }

        for (0..n_heads) |h| {
            const kvh = h / group;
            const qrow = q[(t * n_heads + h) * head_dim ..][0..head_dim];
            const orow = out[(t * n_heads + h) * head_dim ..][0..head_dim];
            if (n_sel == 0) {
                @memset(orow, 0.0);
                continue;
            }
            var max_sc: f64 = -std.math.inf(f64);
            for (0..n_sel) |ci| {
                const s = sel_s[ci];
                const krow = k[(s * n_kv_heads + kvh) * head_dim ..][0..head_dim];
                var dot: f64 = 0.0;
                for (qrow, krow) |qv, kv| dot += toF64(qv) * toF64(kv);
                const sc = dot * scale_f;
                scores[ci] = sc;
                if (sc > max_sc) max_sc = sc;
            }
            var sum_exp: f64 = 0.0;
            for (0..n_sel) |ci| {
                const p = @exp(scores[ci] - max_sc);
                scores[ci] = p;
                sum_exp += p;
            }
            const inv_sum = 1.0 / sum_exp;
            for (0..n_sel) |ci| scores[ci] *= inv_sum;

            @memset(acc_buf, 0.0);
            for (0..n_sel) |ci| {
                const s = sel_s[ci];
                const p = scores[ci];
                const pv: V4 = @splat(p);
                const vrow = v[(s * n_kv_heads + kvh) * head_dim ..][0..head_dim];
                var d: usize = 0;
                while (d + 4 <= head_dim) : (d += 4) {
                    const vf32: V4f32 = vrow[d..][0..4].*;
                    const vf64: V4 = @floatCast(vf32);
                    const av: V4 = acc_buf[d..][0..4].*;
                    acc_buf[d..][0..4].* = @mulAdd(V4, pv, vf64, av);
                }
                while (d < head_dim) : (d += 1) {
                    acc_buf[d] += p * toF64(vrow[d]);
                }
            }
            for (0..head_dim) |d| orow[d] = toF32(acc_buf[d]);
        }
    }

    return .{
        .out = out,
        .cache = .{
            .allocator = allocator,
            .tokens = tokens,
            .n_heads = n_heads,
            .n_kv_heads = n_kv_heads,
            .head_dim = head_dim,
            .topk = topk,
            .scale = scale,
            .q = q_copy,
            .k = k_copy,
            .v = v_copy,
            .indices = idx_copy,
        },
    };
}

inline fn vecDotF32(a: []const f32, b: []const f32) f32 {
    const V8f32 = @Vector(8, f32);
    var dot_v: V8f32 = @splat(0.0);
    var d: usize = 0;
    while (d + 8 <= a.len) : (d += 8) {
        const av: V8f32 = a[d..][0..8].*;
        const bv: V8f32 = b[d..][0..8].*;
        dot_v = @mulAdd(V8f32, av, bv, dot_v);
    }
    var sum: f32 = @reduce(.Add, dot_v);
    while (d < a.len) : (d += 1) {
        sum += a[d] * b[d];
    }
    return sum;
}

/// No-grad single-head sparse/causal MQA forward using 8-query tiling and SIMD dot/PV.
/// Writes directly into head `h` of `out` (`[tokens, n_heads, head_dim]`).
pub fn sparseMqaForwardNoGradHead(
    allocator: Allocator,
    q: []const f32,
    k: []const f32,
    v: []const f32,
    topk_indices: ?[]const i32,
    out: []f32,
    tokens: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    topk: usize,
    h: usize,
    scale_override: ?f32,
) !void {
    if (n_heads == 0 or n_kv_heads == 0 or head_dim == 0 or n_heads % n_kv_heads != 0 or h >= n_heads) {
        return error.InvalidShape;
    }
    if (q.len != tokens * n_heads * head_dim or
        out.len != q.len or
        k.len != tokens * n_kv_heads * head_dim or
        v.len != k.len)
    {
        return error.InvalidShape;
    }
    if (topk_indices) |idx| {
        if (idx.len != tokens * topk) return error.InvalidShape;
    }
    if (tokens == 0) return;

    const scale_f32: f32 = scale_override orelse @floatCast(1.0 / @sqrt(@as(f64, @floatFromInt(head_dim))));
    const scale_f64 = toF64(scale_f32);
    const kvh = h / (n_heads / n_kv_heads);
    const V8f32 = @Vector(8, f32);

    if (topk_indices) |idx| {
        const scores = try allocator.alloc(f64, @max(topk, 1));
        defer allocator.free(scores);
        const probs = try allocator.alloc(f32, @max(topk, 1));
        defer allocator.free(probs);
        const sel_s = try allocator.alloc(usize, @max(topk, 1));
        defer allocator.free(sel_s);

        var acc_stack: [512]f32 = undefined;
        var acc_heap: ?[]f32 = null;
        defer if (acc_heap) |buf| allocator.free(buf);
        const acc: []f32 = if (head_dim <= acc_stack.len) acc_stack[0..head_dim] else blk: {
            acc_heap = try allocator.alloc(f32, head_dim);
            break :blk acc_heap.?;
        };

        for (0..tokens) |t| {
            var n_sel: usize = 0;
            for (0..topk) |ki| {
                const raw_s = idx[t * topk + ki];
                if (raw_s >= 0 and @as(usize, @intCast(raw_s)) <= t) {
                    sel_s[n_sel] = @intCast(raw_s);
                    n_sel += 1;
                }
            }
            const orow = out[(t * n_heads + h) * head_dim ..][0..head_dim];
            if (n_sel == 0) {
                @memset(orow, 0.0);
                continue;
            }
            const qrow = q[(t * n_heads + h) * head_dim ..][0..head_dim];
            var max_sc: f64 = -std.math.inf(f64);
            for (0..n_sel) |ci| {
                const s = sel_s[ci];
                const krow = k[(s * n_kv_heads + kvh) * head_dim ..][0..head_dim];
                const sc = @as(f64, vecDotF32(qrow, krow)) * scale_f64;
                scores[ci] = sc;
                if (sc > max_sc) max_sc = sc;
            }
            var sum_exp: f64 = 0.0;
            for (0..n_sel) |ci| {
                const p = @exp(scores[ci] - max_sc);
                scores[ci] = p;
                sum_exp += p;
            }
            const inv_sum = 1.0 / sum_exp;
            for (0..n_sel) |ci| probs[ci] = @floatCast(scores[ci] * inv_sum);

            @memset(acc, 0.0);
            for (0..n_sel) |ci| {
                const s = sel_s[ci];
                const p = probs[ci];
                const pv: V8f32 = @splat(p);
                const vrow = v[(s * n_kv_heads + kvh) * head_dim ..][0..head_dim];
                var d: usize = 0;
                while (d + 8 <= head_dim) : (d += 8) {
                    const vv: V8f32 = vrow[d..][0..8].*;
                    const av: V8f32 = acc[d..][0..8].*;
                    acc[d..][0..8].* = @mulAdd(V8f32, pv, vv, av);
                }
                while (d < head_dim) : (d += 1) {
                    acc[d] += p * vrow[d];
                }
            }
            @memcpy(orow, acc);
        }
        return;
    }

    // Dense causal path: reuse K/V loads across QB=8 query tokens in L1.
    const QB: usize = 8;
    const scores_flat = try allocator.alloc(f64, QB * tokens);
    defer allocator.free(scores_flat);
    const probs_flat = try allocator.alloc(f32, QB * tokens);
    defer allocator.free(probs_flat);

    var acc_stack: [QB * 512]f32 = undefined;
    var acc_heap: ?[]f32 = null;
    defer if (acc_heap) |buf| allocator.free(buf);
    const acc: []f32 = if (head_dim <= 512) acc_stack[0 .. QB * head_dim] else blk: {
        acc_heap = try allocator.alloc(f32, QB * head_dim);
        break :blk acc_heap.?;
    };

    var t0: usize = 0;
    while (t0 < tokens) : (t0 += QB) {
        const tb = @min(QB, tokens - t0);
        const max_s = t0 + tb;

        if (tb == QB) {
            var qptrs: [QB][]const f32 = undefined;
            inline for (0..QB) |bi| {
                qptrs[bi] = q[((t0 + bi) * n_heads + h) * head_dim ..][0..head_dim];
            }
            for (0..max_s) |s| {
                const krow = k[(s * n_kv_heads + kvh) * head_dim ..][0..head_dim];
                var dots: [QB]V8f32 = @splat(@as(V8f32, @splat(0.0)));
                var d: usize = 0;
                while (d + 8 <= head_dim) : (d += 8) {
                    const kv: V8f32 = krow[d..][0..8].*;
                    inline for (0..QB) |bi| {
                        const qv: V8f32 = qptrs[bi][d..][0..8].*;
                        dots[bi] = @mulAdd(V8f32, qv, kv, dots[bi]);
                    }
                }
                var tails: [QB]f32 = @splat(0.0);
                while (d < head_dim) : (d += 1) {
                    const ks = krow[d];
                    inline for (0..QB) |bi| tails[bi] += qptrs[bi][d] * ks;
                }
                inline for (0..QB) |bi| {
                    const dot_f32 = @reduce(.Add, dots[bi]) + tails[bi];
                    scores_flat[bi * max_s + s] = @as(f64, dot_f32) * scale_f64;
                }
            }
        } else {
            var qptrs_tail: [QB][]const f32 = undefined;
            for (0..tb) |bi| {
                qptrs_tail[bi] = q[((t0 + bi) * n_heads + h) * head_dim ..][0..head_dim];
            }
            for (0..max_s) |s| {
                const krow = k[(s * n_kv_heads + kvh) * head_dim ..][0..head_dim];
                for (0..tb) |bi| {
                    const dot_f32 = vecDotF32(qptrs_tail[bi], krow);
                    scores_flat[bi * max_s + s] = @as(f64, dot_f32) * scale_f64;
                }
            }
        }

        for (0..tb) |bi| {
            const valid_len = t0 + bi + 1;
            const srow = scores_flat[bi * max_s ..][0..max_s];
            const prow = probs_flat[bi * max_s ..][0..max_s];
            var max_sc: f64 = -std.math.inf(f64);
            for (srow[0..valid_len]) |sc| {
                if (sc > max_sc) max_sc = sc;
            }
            var sum_exp: f64 = 0.0;
            for (0..valid_len) |s| {
                const p = @exp(srow[s] - max_sc);
                srow[s] = p;
                sum_exp += p;
            }
            const inv_sum = 1.0 / sum_exp;
            for (0..valid_len) |s| {
                prow[s] = @floatCast(srow[s] * inv_sum);
            }
            @memset(prow[valid_len..max_s], 0.0);
        }

        @memset(acc[0 .. tb * head_dim], 0.0);
        if (tb == QB) {
            for (0..max_s) |s| {
                const vrow = v[(s * n_kv_heads + kvh) * head_dim ..][0..head_dim];
                var p_vecs: [QB]V8f32 = undefined;
                var p_scals: [QB]f32 = undefined;
                inline for (0..QB) |bi| {
                    const ps = probs_flat[bi * max_s + s];
                    p_scals[bi] = ps;
                    p_vecs[bi] = @splat(ps);
                }
                var d: usize = 0;
                while (d + 8 <= head_dim) : (d += 8) {
                    const vv: V8f32 = vrow[d..][0..8].*;
                    inline for (0..QB) |bi| {
                        const a_slice = acc[bi * head_dim + d ..][0..8];
                        const av: V8f32 = a_slice.*;
                        a_slice.* = @mulAdd(V8f32, p_vecs[bi], vv, av);
                    }
                }
                while (d < head_dim) : (d += 1) {
                    const vs = vrow[d];
                    inline for (0..QB) |bi| {
                        acc[bi * head_dim + d] += p_scals[bi] * vs;
                    }
                }
            }
        } else {
            for (0..max_s) |s| {
                const vrow = v[(s * n_kv_heads + kvh) * head_dim ..][0..head_dim];
                for (0..tb) |bi| {
                    const p = probs_flat[bi * max_s + s];
                    if (p == 0.0) continue;
                    const pv: V8f32 = @splat(p);
                    const arow = acc[bi * head_dim ..][0..head_dim];
                    var d: usize = 0;
                    while (d + 8 <= head_dim) : (d += 8) {
                        const vv: V8f32 = vrow[d..][0..8].*;
                        const av: V8f32 = arow[d..][0..8].*;
                        arow[d..][0..8].* = @mulAdd(V8f32, pv, vv, av);
                    }
                    while (d < head_dim) : (d += 1) {
                        arow[d] += p * vrow[d];
                    }
                }
            }
        }

        for (0..tb) |bi| {
            const orow = out[((t0 + bi) * n_heads + h) * head_dim ..][0..head_dim];
            @memcpy(orow, acc[bi * head_dim ..][0..head_dim]);
        }
    }
}

/// No-grad sparse/causal MQA forward over all heads (calls `sparseMqaForwardNoGradHead`).
pub fn sparseMqaForwardNoGrad(
    allocator: Allocator,
    q: []const f32,
    k: []const f32,
    v: []const f32,
    topk_indices: ?[]const i32,
    tokens: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    topk: usize,
    scale_override: ?f32,
) ![]f32 {
    if (n_heads == 0 or n_kv_heads == 0 or head_dim == 0 or n_heads % n_kv_heads != 0) {
        return error.InvalidShape;
    }
    const out = try allocator.alloc(f32, q.len);
    errdefer allocator.free(out);
    for (0..n_heads) |h| {
        try sparseMqaForwardNoGradHead(allocator, q, k, v, topk_indices, out, tokens, n_heads, n_kv_heads, head_dim, topk, h, scale_override);
    }
    return out;
}

pub fn sparseMqaBackward(
    allocator: Allocator,
    cache: *const SparseMqaCache,
    grad_out: []const f32,
) !SparseMqaGrads {
    if (grad_out.len != cache.q.len) return error.InvalidShape;
    const T = cache.tokens;
    const n_heads = cache.n_heads;
    const n_kv = cache.n_kv_heads;
    const hd = cache.head_dim;
    const group = n_heads / n_kv;
    const scale_f = toF64(cache.scale);

    const grad_q = try allocator.alloc(f32, cache.q.len);
    errdefer allocator.free(grad_q);
    @memset(grad_q, 0.0);
    const grad_k = try allocator.alloc(f32, cache.k.len);
    errdefer allocator.free(grad_k);
    const grad_v = try allocator.alloc(f32, cache.v.len);
    errdefer allocator.free(grad_v);

    const gk64 = try allocator.alloc(f64, cache.k.len);
    defer allocator.free(gk64);
    @memset(gk64, 0.0);
    const gv64 = try allocator.alloc(f64, cache.v.len);
    defer allocator.free(gv64);
    @memset(gv64, 0.0);

    const max_cand = if (cache.indices != null) cache.topk else T;
    const probs = try allocator.alloc(f64, @max(max_cand, 1));
    defer allocator.free(probs);
    const dprobs = try allocator.alloc(f64, @max(max_cand, 1));
    defer allocator.free(dprobs);
    const sel_s = try allocator.alloc(usize, @max(max_cand, 1));
    defer allocator.free(sel_s);

    for (0..T) |t| {
        var n_sel: usize = 0;
        if (cache.indices) |idx| {
            for (0..cache.topk) |ki| {
                const raw_s = idx[t * cache.topk + ki];
                if (raw_s >= 0 and @as(usize, @intCast(raw_s)) <= t) {
                    sel_s[n_sel] = @intCast(raw_s);
                    n_sel += 1;
                }
            }
        } else {
            for (0..t + 1) |s| {
                sel_s[n_sel] = s;
                n_sel += 1;
            }
        }
        if (n_sel == 0) continue;

        for (0..n_heads) |h| {
            const kvh = h / group;
            const qrow = cache.q[(t * n_heads + h) * hd ..][0..hd];
            const gorow = grad_out[(t * n_heads + h) * hd ..][0..hd];
            const gqrow = grad_q[(t * n_heads + h) * hd ..][0..hd];

            var max_sc: f64 = -std.math.inf(f64);
            for (0..n_sel) |ci| {
                const s = sel_s[ci];
                const krow = cache.k[(s * n_kv + kvh) * hd ..][0..hd];
                var dot: f64 = 0.0;
                for (qrow, krow) |qv, kv| dot += toF64(qv) * toF64(kv);
                const sc = dot * scale_f;
                probs[ci] = sc;
                if (sc > max_sc) max_sc = sc;
            }
            var sum_exp: f64 = 0.0;
            for (0..n_sel) |ci| {
                probs[ci] = @exp(probs[ci] - max_sc);
                sum_exp += probs[ci];
            }
            const inv_sum = 1.0 / sum_exp;
            for (0..n_sel) |ci| probs[ci] *= inv_sum;

            var dot_p_dp: f64 = 0.0;
            for (0..n_sel) |ci| {
                const s = sel_s[ci];
                const vbase = (s * n_kv + kvh) * hd;
                var dp: f64 = 0.0;
                for (0..hd) |d| {
                    const go = toF64(gorow[d]);
                    dp += go * toF64(cache.v[vbase + d]);
                    gv64[vbase + d] += probs[ci] * go;
                }
                dprobs[ci] = dp;
                dot_p_dp += probs[ci] * dp;
            }

            for (0..hd) |d| {
                var gqd: f64 = 0.0;
                for (0..n_sel) |ci| {
                    const s = sel_s[ci];
                    const d_sc = probs[ci] * (dprobs[ci] - dot_p_dp) * scale_f;
                    gqd += d_sc * toF64(cache.k[(s * n_kv + kvh) * hd + d]);
                    gk64[(s * n_kv + kvh) * hd + d] += d_sc * toF64(qrow[d]);
                }
                gqrow[d] = toF32(gqd);
            }
        }
    }

    for (grad_k, gk64) |*dst, v_acc| dst.* = toF32(v_acc);
    for (grad_v, gv64) |*dst, v_acc| dst.* = toF32(v_acc);
    return .{
        .allocator = allocator,
        .grad_q = grad_q,
        .grad_k = grad_k,
        .grad_v = grad_v,
    };
}

// ---------------------------------------------------------------------------
// Biased Normalized Sigmoid Top-K Routing (`bias_space = "score"`)
// ---------------------------------------------------------------------------

pub const SigmoidRouteCache = struct {
    allocator: Allocator,
    tokens: usize,
    num_experts: usize,
    top_k: usize,
    routed_scale: f32,
    scores: []f32, // [tokens, num_experts]
    ids: []u32, // [tokens, top_k]

    pub fn deinit(self: *SigmoidRouteCache) void {
        self.allocator.free(self.scores);
        self.allocator.free(self.ids);
        self.* = undefined;
    }
};

pub const SigmoidRouteForward = struct {
    ids: []u32, // [tokens, top_k]
    weights: []f32, // [tokens, top_k]
    cache: SigmoidRouteCache,

    pub fn deinit(self: *SigmoidRouteForward) void {
        self.cache.allocator.free(self.ids);
        self.cache.allocator.free(self.weights);
        self.cache.deinit();
        self.* = undefined;
    }
};

const RankedExpert = struct {
    idx: usize,
    sel_score: f64,
};

pub fn sigmoidTopkRouteForward(
    allocator: Allocator,
    logits: []const f32, // [tokens, num_experts]
    biases: ?[]const f32, // [num_experts] in score space
    tokens: usize,
    num_experts: usize,
    top_k: usize,
    routed_scale: f32,
) !SigmoidRouteForward {
    if (num_experts == 0 or top_k == 0 or top_k > num_experts) return error.InvalidShape;
    if (logits.len != tokens * num_experts) return error.InvalidShape;
    if (biases) |b| {
        if (b.len != num_experts) return error.InvalidShape;
    }

    const ids_out = try allocator.alloc(u32, tokens * top_k);
    errdefer allocator.free(ids_out);
    const weights = try allocator.alloc(f32, tokens * top_k);
    errdefer allocator.free(weights);
    const scores = try allocator.alloc(f32, tokens * num_experts);
    errdefer allocator.free(scores);
    const ids_cache = try allocator.alloc(u32, tokens * top_k);
    errdefer allocator.free(ids_cache);

    const rscale = toF64(routed_scale);
    const Worker = struct {
        allocator: Allocator,
        logits: []const f32,
        biases: ?[]const f32,
        scores: []f32,
        ids_out: []u32,
        ids_cache: []u32,
        weights: []f32,
        tokens: usize,
        num_experts: usize,
        top_k: usize,
        rscale: f64,
        next_t: std.atomic.Value(usize) = std.atomic.Value(usize).init(0),
        err_lock: std.atomic.Value(u32) = std.atomic.Value(u32).init(0),
        first_err: ?anyerror = null,

        fn run(st: *@This()) void {
            var ranked_stack: [1024]RankedExpert = undefined;
            var ranked_heap: ?[]RankedExpert = null;
            defer if (ranked_heap) |buf| st.allocator.free(buf);
            const ranked: []RankedExpert = if (st.num_experts <= ranked_stack.len)
                ranked_stack[0..st.num_experts]
            else blk: {
                ranked_heap = st.allocator.alloc(RankedExpert, st.num_experts) catch |err| {
                    st.recordErr(err);
                    return;
                };
                break :blk ranked_heap.?;
            };

            while (true) {
                const t0 = st.next_t.fetchAdd(16, .monotonic);
                if (t0 >= st.tokens) break;
                const t1 = @min(st.tokens, t0 + 16);
                for (t0..t1) |t| {
                    const lrow = st.logits[t * st.num_experts ..][0..st.num_experts];
                    const srow = st.scores[t * st.num_experts ..][0..st.num_experts];
                    for (0..st.num_experts) |e| {
                        const sc = sigmoidF64(toF64(lrow[e]));
                        srow[e] = toF32(sc);
                        const b = if (st.biases) |bs| toF64(bs[e]) else 0.0;
                        ranked[e] = .{ .idx = e, .sel_score = sc + b };
                    }
                    std.mem.sort(RankedExpert, ranked, {}, struct {
                        fn lt(_: void, a: RankedExpert, b: RankedExpert) bool {
                            if (a.sel_score != b.sel_score) return a.sel_score > b.sel_score;
                            return a.idx < b.idx;
                        }
                    }.lt);
                    var sum_sel: f64 = 0.0;
                    for (0..st.top_k) |ki| {
                        const e = ranked[ki].idx;
                        st.ids_out[t * st.top_k + ki] = @intCast(e);
                        st.ids_cache[t * st.top_k + ki] = @intCast(e);
                        sum_sel += toF64(srow[e]);
                    }
                    for (0..st.top_k) |ki| {
                        const sc = toF64(srow[@as(usize, st.ids_out[t * st.top_k + ki])]);
                        st.weights[t * st.top_k + ki] = if (sum_sel > 0.0) toF32((sc / sum_sel) * st.rscale) else 0.0;
                    }
                }
            }
        }

        fn recordErr(st: *@This(), err: anyerror) void {
            while (st.err_lock.cmpxchgWeak(0, 1, .acquire, .monotonic) != null) {}
            defer st.err_lock.store(0, .release);
            if (st.first_err == null) st.first_err = err;
        }
    };

    var st = Worker{
        .allocator = allocator,
        .logits = logits,
        .biases = biases,
        .scores = scores,
        .ids_out = ids_out,
        .ids_cache = ids_cache,
        .weights = weights,
        .tokens = tokens,
        .num_experts = num_experts,
        .top_k = top_k,
        .rscale = rscale,
    };
    const cpu_n = @min(@as(usize, 24), std.Thread.getCpuCount() catch 4);
    if (tokens < 128 or cpu_n <= 1) {
        st.run();
    } else {
        var threads: [24]std.Thread = undefined;
        var spawned: usize = 0;
        for (0..cpu_n - 1) |_| {
            threads[spawned] = std.Thread.spawn(.{}, Worker.run, .{&st}) catch break;
            spawned += 1;
        }
        st.run();
        for (threads[0..spawned]) |th| th.join();
    }
    if (st.first_err) |err| return err;

    return .{
        .ids = ids_out,
        .weights = weights,
        .cache = .{
            .allocator = allocator,
            .tokens = tokens,
            .num_experts = num_experts,
            .top_k = top_k,
            .routed_scale = routed_scale,
            .scores = scores,
            .ids = ids_cache,
        },
    };
}

pub fn sigmoidTopkRouteBackward(
    allocator: Allocator,
    cache: *const SigmoidRouteCache,
    grad_weights: []const f32,
) ![]f32 {
    if (grad_weights.len != cache.tokens * cache.top_k) return error.InvalidShape;
    const grad_logits = try allocator.alloc(f32, cache.tokens * cache.num_experts);
    @memset(grad_logits, 0.0);

    const rscale = toF64(cache.routed_scale);
    for (0..cache.tokens) |t| {
        const srow = cache.scores[t * cache.num_experts ..][0..cache.num_experts];
        const ids = cache.ids[t * cache.top_k ..][0..cache.top_k];
        const gw = grad_weights[t * cache.top_k ..][0..cache.top_k];

        var sum_sel: f64 = 0.0;
        var sum_gw_s: f64 = 0.0;
        for (0..cache.top_k) |ki| {
            const sc = toF64(srow[@as(usize, ids[ki])]);
            sum_sel += sc;
            sum_gw_s += toF64(gw[ki]) * sc;
        }
        if (sum_sel <= 0.0) continue;
        const inv_sum = 1.0 / sum_sel;
        const inv_sum2 = inv_sum * inv_sum;

        for (0..cache.top_k) |ki| {
            const e: usize = ids[ki];
            const sc = toF64(srow[e]);
            const d_sc = rscale * (toF64(gw[ki]) * inv_sum - sum_gw_s * inv_sum2);
            grad_logits[t * cache.num_experts + e] = toF32(d_sc * sc * (1.0 - sc));
        }
    }
    return grad_logits;
}

// ---------------------------------------------------------------------------
// Finite-difference tests
// ---------------------------------------------------------------------------

const testing = std.testing;

const FdTarget = struct {
    name: []const u8,
    param: []f32,
    analytic: []const f32,
};

fn checkFiniteDiff(
    comptime Ctx: type,
    ctx: *Ctx,
    targets: []const FdTarget,
    eps: f32,
    tol: f32,
) !void {
    for (targets) |tgt| {
        try testing.expectEqual(tgt.param.len, tgt.analytic.len);
        for (tgt.param, 0..) |orig, i| {
            tgt.param[i] = orig + eps;
            const lp = try ctx.loss();
            tgt.param[i] = orig - eps;
            const lm = try ctx.loss();
            tgt.param[i] = orig;
            const fd: f32 = @floatCast((lp - lm) / (2.0 * @as(f64, eps)));
            const diff = @abs(fd - tgt.analytic[i]);
            if (diff > tol) {
                std.debug.print("FD mismatch {s}[{d}]: analytic={d} fd={d} diff={d}\n", .{
                    tgt.name, i, tgt.analytic[i], fd, diff,
                });
                return error.FiniteDiffMismatch;
            }
        }
    }
}

fn dotLoss(xs: []const f32, w: []const f32) f64 {
    var acc: f64 = 0.0;
    for (xs, w) |x, g| acc += toF64(x) * toF64(g);
    return acc;
}

test "wide residual read/write and clamped relu2 backward match finite differences" {
    const alloc = testing.allocator;

    // 1. Wide residual read + write
    const WideCtx = struct {
        alloc: Allocator,
        streams: [2 * 3 * 4]f32 = .{
            0.2,  -0.4, 0.7,  0.1,  -0.3, 0.5,  -0.2, 0.8,  0.9,  -0.1, 0.3,  -0.6,
            -0.5, 0.6,  -0.8, 0.4,  0.1,  -0.7, 0.3,  0.2,  -0.4, 0.8,  -0.1, 0.5,
        },
        read_logit: [3]f32 = .{ 0.3, -0.5, 0.8 },
        write_logit: [3]f32 = .{ -0.2, 0.4, -0.7 },
        retention_logit: [3]f32 = .{ 1.5, 2.2, 0.9 },
        update: [2 * 4]f32 = .{ 0.4, -0.6, 0.2, 0.9, -0.3, 0.7, -0.5, 0.1 },
        g_out: [2 * 3 * 4]f32 = .{
            0.5,  -0.2, 0.3,  0.7,  -0.4, 0.1,  0.6,  -0.8, 0.2,  0.9,  -0.1, 0.4,
            -0.3, 0.8,  -0.5, 0.2,  0.7,  -0.6, 0.1,  0.4,  -0.9, 0.3,  0.5,  -0.2,
        },
        g_read: [2 * 4]f32 = .{ 0.3, -0.4, 0.8, -0.1, 0.6, -0.2, 0.5, 0.7 },

        fn loss(self: *@This()) !f64 {
            var rf = try wideResidualReadForward(self.alloc, &self.streams, &self.read_logit, 2, 3, 4);
            defer rf.deinit();
            var wf = try wideResidualWriteForward(self.alloc, &self.streams, &self.update, &self.write_logit, &self.retention_logit, 2, 3, 4, 0.1);
            defer wf.deinit();
            return dotLoss(rf.out, &self.g_read) + dotLoss(wf.out, &self.g_out);
        }
    };
    var wctx = WideCtx{ .alloc = alloc };
    var rf = try wideResidualReadForward(alloc, &wctx.streams, &wctx.read_logit, 2, 3, 4);
    defer rf.deinit();
    var rbw = try wideResidualReadBackward(alloc, &rf.cache, &wctx.g_read);
    defer rbw.deinit();
    var wf = try wideResidualWriteForward(alloc, &wctx.streams, &wctx.update, &wctx.write_logit, &wctx.retention_logit, 2, 3, 4, 0.1);
    defer wf.deinit();
    var wbw = try wideResidualWriteBackward(alloc, &wf.cache, &wctx.g_out);
    defer wbw.deinit();
    var sum_streams: [24]f32 = undefined;
    for (0..24) |i| sum_streams[i] = rbw.grad_streams[i] + wbw.grad_streams[i];

    try checkFiniteDiff(WideCtx, &wctx, &.{
        .{ .name = "wide.streams", .param = &wctx.streams, .analytic = &sum_streams },
        .{ .name = "wide.read_logit", .param = &wctx.read_logit, .analytic = rbw.grad_read_logit },
        .{ .name = "wide.write_logit", .param = &wctx.write_logit, .analytic = wbw.grad_write_logit },
        .{ .name = "wide.retention_logit", .param = &wctx.retention_logit, .analytic = wbw.grad_retention_logit },
        .{ .name = "wide.update", .param = &wctx.update, .analytic = wbw.grad_update },
    }, 1e-3, 1e-3);

    // 2. Clamped ReLU^2 + LayerNorm
    const ActLnCtx = struct {
        alloc: Allocator,
        x: [8]f32 = .{ -0.7, 0.3, 1.5, 8.2, -2.1, 0.9, 4.4, 22.0 },
        w: [4]f32 = .{ 1.1, 0.8, -0.5, 1.3 },
        b: [4]f32 = .{ 0.1, -0.2, 0.4, -0.3 },
        g_out: [8]f32 = .{ 0.3, -0.6, 0.9, -0.2, 0.7, 0.1, -0.5, 0.8 },

        fn loss(self: *@This()) !f64 {
            var ln = try layerNormForward(self.alloc, &self.x, &self.w, &self.b, 2, 4, 1e-6);
            defer ln.deinit();
            var act = try clampedRelu2Forward(self.alloc, ln.out, 16.0);
            defer act.deinit();
            return dotLoss(act.out, &self.g_out);
        }
    };
    var actx = ActLnCtx{ .alloc = alloc };
    var ln = try layerNormForward(alloc, &actx.x, &actx.w, &actx.b, 2, 4, 1e-6);
    defer ln.deinit();
    var act = try clampedRelu2Forward(alloc, ln.out, 16.0);
    defer act.deinit();
    const g_act = try clampedRelu2Backward(alloc, &act.cache, &actx.g_out);
    defer alloc.free(g_act);
    var lnbw = try layerNormBackward(alloc, &ln.cache, g_act);
    defer lnbw.deinit();

    try checkFiniteDiff(ActLnCtx, &actx, &.{
        .{ .name = "ln_act.x", .param = &actx.x, .analytic = lnbw.grad_x },
        .{ .name = "ln_act.w", .param = &actx.w, .analytic = lnbw.grad_w },
        .{ .name = "ln_act.b", .param = &actx.b, .analytic = lnbw.grad_b.? },
    }, 1e-3, 3e-3);
}

test "causal conv1d silu and GDP Householder=3 backward match finite differences" {
    const alloc = testing.allocator;

    // 1. Causal conv1d + SiLU
    const ConvCtx = struct {
        alloc: Allocator,
        x: [5 * 3]f32 = .{
            0.3,  -0.2, 0.7,  -0.5, 0.8, 0.1, -0.4, 0.6,
            -0.3, 0.9,  -0.1, 0.4,  0.2, 0.5, -0.6,
        },
        w: [3 * 4]f32 = .{
            0.2,  -0.3, 0.5,  0.8,
            -0.4, 0.1,  0.7,  -0.2,
            0.6,  -0.5, -0.1, 0.9,
        },
        g_out: [5 * 3]f32 = .{
            0.4, -0.7, 0.2,  0.9,  -0.1, 0.5, -0.3, 0.8,
            0.6, -0.2, -0.4, 0.3,  0.7,  0.1, -0.5,
        },
        fn loss(self: *@This()) !f64 {
            var fwd = try causalConv1dSiluForward(self.alloc, &self.x, &self.w, 5, 3, 4);
            defer fwd.deinit();
            return dotLoss(fwd.out, &self.g_out);
        }
    };
    var cctx = ConvCtx{ .alloc = alloc };
    var cfwd = try causalConv1dSiluForward(alloc, &cctx.x, &cctx.w, 5, 3, 4);
    defer cfwd.deinit();
    var cbw = try causalConv1dSiluBackward(alloc, &cfwd.cache, &cctx.g_out);
    defer cbw.deinit();
    try checkFiniteDiff(ConvCtx, &cctx, &.{
        .{ .name = "conv.x", .param = &cctx.x, .analytic = cbw.grad_x },
        .{ .name = "conv.w", .param = &cctx.w, .analytic = cbw.grad_w },
    }, 1e-3, 1e-3);

    // 2. GDP Householder=3
    const GdpCtx = struct {
        alloc: Allocator,
        // T=4, n_qk=2, n_v=2, d_k=4, d_v=3, hh=3
        q_raw: [4 * 2 * 4]f32,
        k_raw: [4 * 2 * 3 * 4]f32,
        v: [4 * 2 * 3 * 3]f32,
        z: [4 * 2 * 3]f32,
        a_raw: [4 * 2]f32,
        b_raw: [4 * 2 * 3]f32,
        a_log: [2]f32 = .{ -0.7, -0.2 },
        dt_bias: [2]f32 = .{ 0.3, -0.4 },
        norm_w: [2 * 3]f32 = .{ 0.9, 1.1, 0.7, 1.2, 0.8, 1.0 },
        state_init: [2 * 3 * 4]f32,
        g_out: [4 * 2 * 3]f32,
        g_state: [2 * 3 * 4]f32,

        fn opts() GdpOptions {
            return .{
                .tokens = 4,
                .n_qk_heads = 2,
                .n_v_heads = 2,
                .d_k = 4,
                .d_v = 3,
                .num_householder = 3,
                .q_scale = 0.5,
                .checkpoint_stride = 2,
            };
        }

        fn loss(self: *@This()) !f64 {
            var fwd = try gdpForward(
                self.alloc,
                &self.q_raw,
                &self.k_raw,
                &self.v,
                &self.z,
                &self.a_raw,
                &self.b_raw,
                &self.a_log,
                &self.dt_bias,
                &self.norm_w,
                &self.state_init,
                opts(),
            );
            defer fwd.deinit();
            return dotLoss(fwd.out, &self.g_out) + dotLoss(fwd.final_state, &self.g_state);
        }
    };
    var gctx = GdpCtx{
        .alloc = alloc,
        .q_raw = undefined,
        .k_raw = undefined,
        .v = undefined,
        .z = undefined,
        .a_raw = undefined,
        .b_raw = undefined,
        .state_init = undefined,
        .g_out = undefined,
        .g_state = undefined,
    };
    for (&gctx.q_raw, 0..) |*x, i| x.* = 0.25 * @sin(@as(f32, @floatFromInt(i + 1)) * 0.7);
    for (&gctx.k_raw, 0..) |*x, i| x.* = 0.30 * @cos(@as(f32, @floatFromInt(i + 2)) * 0.5);
    for (&gctx.v, 0..) |*x, i| x.* = 0.35 * @sin(@as(f32, @floatFromInt(i + 3)) * 0.4);
    for (&gctx.z, 0..) |*x, i| x.* = 0.40 * @cos(@as(f32, @floatFromInt(i + 4)) * 0.6);
    for (&gctx.a_raw, 0..) |*x, i| x.* = 0.30 * @sin(@as(f32, @floatFromInt(i + 5)) * 0.9);
    for (&gctx.b_raw, 0..) |*x, i| x.* = 0.50 * @cos(@as(f32, @floatFromInt(i + 6)) * 0.8);
    for (&gctx.state_init, 0..) |*x, i| x.* = 0.20 * @sin(@as(f32, @floatFromInt(i + 7)) * 0.3);
    for (&gctx.g_out, 0..) |*x, i| x.* = 0.45 * @cos(@as(f32, @floatFromInt(i + 8)) * 0.5);
    for (&gctx.g_state, 0..) |*x, i| x.* = 0.25 * @sin(@as(f32, @floatFromInt(i + 9)) * 0.4);

    var gfwd = try gdpForward(
        alloc,
        &gctx.q_raw,
        &gctx.k_raw,
        &gctx.v,
        &gctx.z,
        &gctx.a_raw,
        &gctx.b_raw,
        &gctx.a_log,
        &gctx.dt_bias,
        &gctx.norm_w,
        &gctx.state_init,
        GdpCtx.opts(),
    );
    defer gfwd.deinit();
    var gbw = try gdpBackward(alloc, &gfwd.cache, &gctx.g_out, &gctx.g_state);
    defer gbw.deinit();

    try checkFiniteDiff(GdpCtx, &gctx, &.{
        .{ .name = "gdp.q_raw", .param = &gctx.q_raw, .analytic = gbw.grad_q_raw },
        .{ .name = "gdp.k_raw", .param = &gctx.k_raw, .analytic = gbw.grad_k_raw },
        .{ .name = "gdp.v", .param = &gctx.v, .analytic = gbw.grad_v },
        .{ .name = "gdp.z", .param = &gctx.z, .analytic = gbw.grad_z },
        .{ .name = "gdp.a_raw", .param = &gctx.a_raw, .analytic = gbw.grad_a_raw },
        .{ .name = "gdp.b_raw", .param = &gctx.b_raw, .analytic = gbw.grad_b_raw },
        .{ .name = "gdp.a_log", .param = &gctx.a_log, .analytic = gbw.grad_a_log },
        .{ .name = "gdp.dt_bias", .param = &gctx.dt_bias, .analytic = gbw.grad_dt_bias },
        .{ .name = "gdp.norm_w", .param = &gctx.norm_w, .analytic = gbw.grad_norm_w },
        .{ .name = "gdp.state_init", .param = &gctx.state_init, .analytic = gbw.grad_state_init },
    }, 1e-3, 3e-3);
}

test "DSA indexer selection, sparse MQA, and sigmoid top-k routing match finite differences" {
    const alloc = testing.allocator;

    // 1. DSA indexer top-k + sparse MQA
    const T = 5;
    const idx_q = [_]f32{
        1.0, 0.0, 0.0, 1.0,
        0.5, 0.5, -0.5, 0.5,
        0.2, 0.8, 0.3, -0.1,
        0.9, -0.2, 0.1, 0.7,
        0.4, 0.6, 0.8, -0.3,
    };
    const idx_k = [_]f32{
        1.0, 0.0,
        0.0, 1.0,
        0.9, 0.1,
        -0.5, 0.5,
        0.5, 0.5,
    };
    const idx_w = [_]f32{
        1.0, 0.5,
        0.5, 1.0,
        0.8, 0.3,
        1.2, 0.4,
        0.7, 0.9,
    };
    const topk_idx = try dsaIndexerSelect(alloc, &idx_q, &idx_k, &idx_w, T, 2, 2, 2);
    defer alloc.free(topk_idx);
    // Token 0 sees [0, -1], Token 4 selects top-2 from 0..4
    try testing.expectEqual(@as(i32, 0), topk_idx[0]);
    try testing.expectEqual(@as(i32, -1), topk_idx[1]);
    try testing.expect(topk_idx[4 * 2 + 0] >= 0 and topk_idx[4 * 2 + 0] <= 4);
    try testing.expect(topk_idx[4 * 2 + 1] >= 0 and topk_idx[4 * 2 + 1] <= 4);

    const MqaCtx = struct {
        alloc: Allocator,
        q: [5 * 2 * 4]f32,
        k: [5 * 1 * 4]f32,
        v: [5 * 1 * 4]f32,
        indices: []const i32,
        g_out: [5 * 2 * 4]f32,

        fn loss(self: *@This()) !f64 {
            var fwd = try sparseMqaForward(self.alloc, &self.q, &self.k, &self.v, self.indices, 5, 2, 1, 4, 2, null);
            defer fwd.deinit();
            return dotLoss(fwd.out, &self.g_out);
        }
    };
    var mctx = MqaCtx{
        .alloc = alloc,
        .q = undefined,
        .k = undefined,
        .v = undefined,
        .indices = topk_idx,
        .g_out = undefined,
    };
    for (&mctx.q, 0..) |*x, i| x.* = 0.3 * @sin(@as(f32, @floatFromInt(i + 1)) * 0.5);
    for (&mctx.k, 0..) |*x, i| x.* = 0.3 * @cos(@as(f32, @floatFromInt(i + 2)) * 0.4);
    for (&mctx.v, 0..) |*x, i| x.* = 0.4 * @sin(@as(f32, @floatFromInt(i + 3)) * 0.7);
    for (&mctx.g_out, 0..) |*x, i| x.* = 0.5 * @cos(@as(f32, @floatFromInt(i + 4)) * 0.3);

    var mfwd = try sparseMqaForward(alloc, &mctx.q, &mctx.k, &mctx.v, topk_idx, 5, 2, 1, 4, 2, null);
    defer mfwd.deinit();
    var mbw = try sparseMqaBackward(alloc, &mfwd.cache, &mctx.g_out);
    defer mbw.deinit();

    try checkFiniteDiff(MqaCtx, &mctx, &.{
        .{ .name = "mqa.q", .param = &mctx.q, .analytic = mbw.grad_q },
        .{ .name = "mqa.k", .param = &mctx.k, .analytic = mbw.grad_k },
        .{ .name = "mqa.v", .param = &mctx.v, .analytic = mbw.grad_v },
    }, 1e-3, 1e-3);

    // 2. Sigmoid top-k routing
    const RouteCtx = struct {
        alloc: Allocator,
        logits: [2 * 5]f32 = .{ 0.4, -1.2, 0.9, 0.1, -0.3, -0.5, 0.8, 0.2, 1.3, -0.9 },
        biases: [5]f32 = .{ 0.05, -0.02, 0.01, -0.03, 0.04 },
        g_w: [2 * 2]f32 = .{ 0.7, -0.4, 0.3, 0.9 },

        fn loss(self: *@This()) !f64 {
            var rf = try sigmoidTopkRouteForward(self.alloc, &self.logits, &self.biases, 2, 5, 2, 3.16);
            defer rf.deinit();
            return dotLoss(rf.weights, &self.g_w);
        }
    };
    var rctx = RouteCtx{ .alloc = alloc };
    var rfwd = try sigmoidTopkRouteForward(alloc, &rctx.logits, &rctx.biases, 2, 5, 2, 3.16);
    defer rfwd.deinit();
    // Verify sum of weights == routed_scale (3.16)
    try testing.expectApproxEqAbs(@as(f32, 3.16), rfwd.weights[0] + rfwd.weights[1], 1e-5);
    const g_logits = try sigmoidTopkRouteBackward(alloc, &rfwd.cache, &rctx.g_w);
    defer alloc.free(g_logits);

    try checkFiniteDiff(RouteCtx, &rctx, &.{
        .{ .name = "route.logits", .param = &rctx.logits, .analytic = g_logits },
    }, 1e-3, 1e-3);
}

test "qad_mistral5_ops no-grad forward helpers match cache-producing variants" {
    const alloc = testing.allocator;

    // 1. wideResidualWriteForwardNoGrad
    const streams = [_]f32{ 0.3, -0.7, 1.1, -0.2, 0.5, 0.9, -1.3, 0.4 };
    const update = [_]f32{ -0.4, 0.8, 0.2, -0.6 };
    const wl = [_]f32{ 0.25, -0.5 };
    const rl = [_]f32{ 1.5, -1.0 };
    var ww_ref = try wideResidualWriteForward(alloc, &streams, &update, &wl, &rl, 2, 2, 2, 0.1);
    defer ww_ref.deinit();
    const ww_ng = try wideResidualWriteForwardNoGrad(alloc, &streams, &update, &wl, &rl, 2, 2, 2, 0.1);
    defer alloc.free(ww_ng);
    for (ww_ref.out, ww_ng) |a, b| try testing.expectApproxEqAbs(a, b, 1e-6);

    // 2. clampedRelu2ForwardNoGrad
    const x = [_]f32{ -2.0, 0.0, 0.5, 4.0, 12.0 };
    var cr_ref = try clampedRelu2Forward(alloc, &x, 16.0);
    defer cr_ref.deinit();
    const cr_ng = try clampedRelu2ForwardNoGrad(alloc, &x, 16.0);
    defer alloc.free(cr_ng);
    for (cr_ref.out, cr_ng) |a, b| try testing.expectApproxEqAbs(a, b, 1e-6);

    // 3. gdpForwardNoGrad (exercises @Vector(4, f64) with d_k=6 -> 4+2 tail)
    const T_gdp: usize = 3;
    const n_qk: usize = 2;
    const n_v: usize = 2;
    const d_k: usize = 6;
    const d_v: usize = 3;
    const hh_n: usize = 2;
    var q_buf: [T_gdp * n_qk * d_k]f32 = undefined;
    var k_buf: [T_gdp * n_qk * hh_n * d_k]f32 = undefined;
    var v_buf: [T_gdp * n_v * hh_n * d_v]f32 = undefined;
    var z_buf: [T_gdp * n_v * d_v]f32 = undefined;
    var a_buf: [T_gdp * n_v]f32 = undefined;
    var b_buf: [T_gdp * n_v * hh_n]f32 = undefined;
    var alog_buf: [n_v]f32 = .{ -0.4, -0.7 };
    var dtb_buf: [n_v]f32 = .{ 0.1, -0.2 };
    var nw_buf: [n_v * d_v]f32 = undefined;
    var st0_buf: [n_v * d_v * d_k]f32 = undefined;
    for (&q_buf, 0..) |*v_p, i| v_p.* = 0.25 * @sin(@as(f32, @floatFromInt(i + 1)) * 0.37);
    for (&k_buf, 0..) |*v_p, i| v_p.* = 0.22 * @cos(@as(f32, @floatFromInt(i + 2)) * 0.29);
    for (&v_buf, 0..) |*v_p, i| v_p.* = 0.31 * @sin(@as(f32, @floatFromInt(i + 3)) * 0.41);
    for (&z_buf, 0..) |*v_p, i| v_p.* = 0.28 * @cos(@as(f32, @floatFromInt(i + 4)) * 0.19);
    for (&a_buf, 0..) |*v_p, i| v_p.* = 0.15 * @sin(@as(f32, @floatFromInt(i + 5)) * 0.53);
    for (&b_buf, 0..) |*v_p, i| v_p.* = -0.18 * @cos(@as(f32, @floatFromInt(i + 6)) * 0.61);
    for (&nw_buf, 0..) |*v_p, i| v_p.* = 0.9 + 0.05 * @sin(@as(f32, @floatFromInt(i + 1)));
    for (&st0_buf, 0..) |*v_p, i| v_p.* = 0.05 * @cos(@as(f32, @floatFromInt(i + 2)));

    const opts = GdpOptions{
        .tokens = T_gdp,
        .n_qk_heads = n_qk,
        .n_v_heads = n_v,
        .d_k = d_k,
        .d_v = d_v,
        .num_householder = hh_n,
        .q_scale = 0.4,
    };
    var gf_ref = try gdpForward(alloc, &q_buf, &k_buf, &v_buf, &z_buf, &a_buf, &b_buf, &alog_buf, &dtb_buf, &nw_buf, &st0_buf, opts);
    defer gf_ref.deinit();
    const gf_ng = try gdpForwardNoGrad(alloc, &q_buf, &k_buf, &v_buf, &z_buf, &a_buf, &b_buf, &alog_buf, &dtb_buf, &nw_buf, &st0_buf, opts);
    defer alloc.free(gf_ng);
    for (gf_ref.out, gf_ng) |a, b| try testing.expectApproxEqAbs(a, b, 1e-6);

    // 4. gdpForwardNoGradHead direct head-by-head parity
    var head_out: [T_gdp * n_v * d_v]f32 = undefined;
    var state_head: [d_v * d_k]f32 = undefined;
    var qn_head: [d_k]f64 = undefined;
    var kn_head: [d_k]f64 = undefined;
    var y_head: [d_v]f32 = undefined;
    for (0..n_v) |hv| {
        @memcpy(&state_head, st0_buf[hv * d_v * d_k ..][0 .. d_v * d_k]);
        gdpForwardNoGradHead(hv, &head_out, &state_head, &q_buf, &k_buf, &v_buf, &z_buf, &a_buf, &b_buf, &alog_buf, &dtb_buf, &nw_buf, opts, &qn_head, &kn_head, &y_head);
    }
    for (gf_ref.out, head_out) |a, b| try testing.expectApproxEqAbs(a, b, 1e-6);

    // 5. sparseMqaForwardNoGrad parity:
    // (a) dense causal non-multiple-of-8 tokens (exercises QB=8 fast path + tb<8 tail)
    {
        const T_mqa: usize = 19;
        const nh: usize = 4;
        const nkvh: usize = 1;
        const hd: usize = 64;
        var qm: [T_mqa * nh * hd]f32 = undefined;
        var km: [T_mqa * nkvh * hd]f32 = undefined;
        var vm: [T_mqa * nkvh * hd]f32 = undefined;
        for (&qm, 0..) |*vp, i| vp.* = 0.25 * @sin(@as(f32, @floatFromInt(i + 1)) * 0.13);
        for (&km, 0..) |*vp, i| vp.* = 0.25 * @cos(@as(f32, @floatFromInt(i + 2)) * 0.17);
        for (&vm, 0..) |*vp, i| vp.* = 0.35 * @sin(@as(f32, @floatFromInt(i + 3)) * 0.11);
        var ref = try sparseMqaForward(alloc, &qm, &km, &vm, null, T_mqa, nh, nkvh, hd, 2048, null);
        defer ref.deinit();
        const ng = try sparseMqaForwardNoGrad(alloc, &qm, &km, &vm, null, T_mqa, nh, nkvh, hd, 2048, null);
        defer alloc.free(ng);
        for (ref.out, ng) |a, b| try testing.expectApproxEqAbs(a, b, 1e-5);
    }

    // (b) dense causal non-multiple-of-8 head_dim (exercises SIMD remainder loop)
    {
        const T_mqa: usize = 11;
        const nh: usize = 2;
        const nkvh: usize = 1;
        const hd: usize = 13;
        var qm: [T_mqa * nh * hd]f32 = undefined;
        var km: [T_mqa * nkvh * hd]f32 = undefined;
        var vm: [T_mqa * nkvh * hd]f32 = undefined;
        for (&qm, 0..) |*vp, i| vp.* = 0.3 * @sin(@as(f32, @floatFromInt(i + 5)) * 0.29);
        for (&km, 0..) |*vp, i| vp.* = 0.3 * @cos(@as(f32, @floatFromInt(i + 7)) * 0.23);
        for (&vm, 0..) |*vp, i| vp.* = 0.4 * @sin(@as(f32, @floatFromInt(i + 9)) * 0.31);
        var ref = try sparseMqaForward(alloc, &qm, &km, &vm, null, T_mqa, nh, nkvh, hd, 2048, null);
        defer ref.deinit();
        const ng = try sparseMqaForwardNoGrad(alloc, &qm, &km, &vm, null, T_mqa, nh, nkvh, hd, 2048, null);
        defer alloc.free(ng);
        for (ref.out, ng) |a, b| try testing.expectApproxEqAbs(a, b, 1e-5);
    }

    // (c) sparse path with explicit topk_indices
    {
        const T_mqa: usize = 10;
        const nh: usize = 4;
        const nkvh: usize = 2;
        const hd: usize = 16;
        const topk_mqa: usize = 4;
        var qm: [T_mqa * nh * hd]f32 = undefined;
        var km: [T_mqa * nkvh * hd]f32 = undefined;
        var vm: [T_mqa * nkvh * hd]f32 = undefined;
        var idxm: [T_mqa * topk_mqa]i32 = undefined;
        for (&qm, 0..) |*vp, i| vp.* = 0.2 * @sin(@as(f32, @floatFromInt(i + 1)) * 0.41);
        for (&km, 0..) |*vp, i| vp.* = 0.2 * @cos(@as(f32, @floatFromInt(i + 2)) * 0.37);
        for (&vm, 0..) |*vp, i| vp.* = 0.3 * @sin(@as(f32, @floatFromInt(i + 3)) * 0.19);
        for (0..T_mqa) |t| {
            for (0..topk_mqa) |ki| {
                idxm[t * topk_mqa + ki] = if (ki <= t) @intCast(t - ki) else -1;
            }
        }
        var ref = try sparseMqaForward(alloc, &qm, &km, &vm, &idxm, T_mqa, nh, nkvh, hd, topk_mqa, null);
        defer ref.deinit();
        const ng = try sparseMqaForwardNoGrad(alloc, &qm, &km, &vm, &idxm, T_mqa, nh, nkvh, hd, topk_mqa, null);
        defer alloc.free(ng);
        for (ref.out, ng) |a, b| try testing.expectApproxEqAbs(a, b, 1e-5);
    }

    // 6. wideResidualReadForwardNoGrad parity
    {
        const wr_streams = [_]f32{ 0.3, -0.7, 1.1, -0.2, 0.5, 0.9, -1.3, 0.4 };
        const wr_rl = [_]f32{ 0.75, -1.25 };
        var wr_ref = try wideResidualReadForward(alloc, &wr_streams, &wr_rl, 2, 2, 2);
        defer wr_ref.deinit();
        const wr_ng = try wideResidualReadForwardNoGrad(alloc, &wr_streams, &wr_rl, 2, 2, 2);
        defer alloc.free(wr_ng);
        for (wr_ref.out, wr_ng) |a, b| try testing.expectApproxEqAbs(a, b, 1e-6);
    }
}
