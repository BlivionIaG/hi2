// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the hix2 project
//! Reference CPU differentiable operators for full QAD on LFM3-family models.
//!
//! Every operator takes plain f32 slices/shapes, returns a forward result that
//! owns a saved-context cache, and exposes a matching backward that maps an
//! upstream f32 gradient to input/parameter gradients. Nothing here depends on
//! an external autograd engine; the module imports only `std`, so it can be
//! tested directly with `zig test src/quantizer/port/qad_lfm3_ops.zig`.
//!
//! Operators covered:
//! - RMSNorm (LFM3 sandwich / head norms) with grad_x and grad_w.
//! - Linear projection, token embedding gather/scatter, tied lm_head.
//! - LFM3 partial/full half-split RoPE (zero-tail pairs, full head_dim freq denom).
//! - GQA causal/sliding-window SDPA with per-head sigmoid output gate.
//! - SwiGLU activation, SwiGLU MLP, gated LFM3 short conv.
//! - Qwen4-style GDN conv+SiLU and gated delta-rule linear-attention state (BPTT).
//! - PLE/ngram gather, Engram multi-head embedding gather.
//! - MoE softmax top-k routing, expert combine (shared sigmoid gate), and a full
//!   routed expert SwiGLU MoE block with differentiable top-k weights.
//! - QKV projection, LFM3 attention core (qk-norm + RoPE + SDPA + gate), and a
//!   full LFM3 attention layer (QKV, core, o_proj).
//!
//! Precision: tensors/caches are f32; dot products, reductions, and backward
//! accumulations use f64 intermediates cast back to f32 at f32 tensor writes,
//! matching a strictly more accurate CPU reference of the FP16 GPU kernels.
//!
//! Saved-context ownership convention:
//! - Simple forward results own `out` and free it plus the cache in `deinit`.
//! - Composite forward results alias child outputs owned by their cache, so
//!   their `deinit` frees the cache (which frees child results) only.
//! - Backward results own every gradient slice they return.

const std = @import("std");

// ---------------------------------------------------------------------------
// Scalar helpers
// ---------------------------------------------------------------------------

inline fn toF64(x: f32) f64 {
    return @floatCast(x);
}

inline fn toF32(x: f64) f32 {
    return @floatCast(x);
}

fn sigmoidF64(x: f64) f64 {
    // Numerically stable sigmoid.
    if (x >= 0.0) {
        const e = @exp(-x);
        return 1.0 / (1.0 + e);
    }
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
    // log1p(exp(x)), stable for large x (same cutoff as the GDN kernel).
    if (x > 20.0) return x;
    return std.math.log1p(@exp(x));
}

fn copyF32(allocator: std.mem.Allocator, src: []const f32) ![]f32 {
    return allocator.dupe(f32, src);
}

fn freeOptF32(allocator: std.mem.Allocator, opt: ?[]f32) void {
    if (opt) |s| allocator.free(s);
}

// ---------------------------------------------------------------------------
// RMSNorm
// ---------------------------------------------------------------------------

pub const RmsNormCache = struct {
    allocator: std.mem.Allocator,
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
    allocator: std.mem.Allocator,
    grad_x: []f32,
    grad_w: []f32,

    pub fn deinit(self: *RmsNormGrads) void {
        self.allocator.free(self.grad_x);
        self.allocator.free(self.grad_w);
        self.* = undefined;
    }
};

/// y[t, i] = x[t, i] * w[i] / sqrt(mean_i(x[t, i]^2) + eps).
pub fn rmsNormForward(
    allocator: std.mem.Allocator,
    x: []const f32,
    w: []const f32,
    rows: usize,
    cols: usize,
    eps: f32,
) !RmsNormForward {
    if (cols == 0) return error.InvalidShape;
    if (x.len != rows * cols) return error.InvalidShape;
    if (w.len != cols) return error.InvalidShape;

    var out = try allocator.alloc(f32, x.len);
    errdefer allocator.free(out);
    const x_copy = try copyF32(allocator, x);
    errdefer allocator.free(x_copy);
    const w_copy = try copyF32(allocator, w);
    errdefer allocator.free(w_copy);

    const eps_f = toF64(eps);
    const cols_f: f64 = @floatFromInt(cols);
    for (0..rows) |r| {
        const row = x[r * cols .. (r + 1) * cols];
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
    allocator: std.mem.Allocator,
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
    const w = cache.w;
    const x = cache.x;

    for (0..cache.rows) |r| {
        const xrow = x[r * cache.cols .. (r + 1) * cache.cols];
        const grow = grad_y[r * cache.cols .. (r + 1) * cache.cols];
        var sq: f64 = 0.0;
        for (xrow) |v| {
            const vf = toF64(v);
            sq += vf * vf;
        }
        const inv = 1.0 / @sqrt(sq / cols_f + eps_f);
        const inv2 = inv * inv;
        var dot: f64 = 0.0;
        for (0..cache.cols) |i| {
            dot += toF64(grow[i]) * toF64(w[i]) * toF64(xrow[i]);
        }
        for (0..cache.cols) |i| {
            const gi = toF64(grow[i]);
            const xi = toF64(xrow[i]);
            const wi = toF64(w[i]);
            grad_x[r * cache.cols + i] = toF32(inv * (gi * wi - xi * inv2 * dot / cols_f));
            grad_w64[i] += gi * xi * inv;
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
// Linear projection (weights [out_features, in_features], optional bias)
// ---------------------------------------------------------------------------

pub const LinearCache = struct {
    allocator: std.mem.Allocator,
    tokens: usize,
    in_features: usize,
    out_features: usize,
    x: []f32,
    w: []f32,
    bias: ?[]f32,

    pub fn deinit(self: *LinearCache) void {
        self.allocator.free(self.x);
        self.allocator.free(self.w);
        freeOptF32(self.allocator, self.bias);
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
    allocator: std.mem.Allocator,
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

/// y[t, o] = bias[o] + sum_i x[t, i] * w[o, i].
pub fn linearForward(
    allocator: std.mem.Allocator,
    x: []const f32,
    w: []const f32,
    bias: ?[]const f32,
    tokens: usize,
    in_features: usize,
    out_features: usize,
) !LinearForward {
    if (in_features == 0 or out_features == 0) return error.InvalidShape;
    if (x.len != tokens * in_features) return error.InvalidShape;
    if (w.len != out_features * in_features) return error.InvalidShape;
    if (bias) |b| {
        if (b.len != out_features) return error.InvalidShape;
    }

    var out = try allocator.alloc(f32, tokens * out_features);
    errdefer allocator.free(out);
    const x_copy = try copyF32(allocator, x);
    errdefer allocator.free(x_copy);
    const w_copy = try copyF32(allocator, w);
    errdefer allocator.free(w_copy);
    const b_copy: ?[]f32 = if (bias) |b| try copyF32(allocator, b) else null;
    errdefer freeOptF32(allocator, b_copy);

    for (0..tokens) |t| {
        const xrow = x[t * in_features .. (t + 1) * in_features];
        for (0..out_features) |o| {
            const wrow = w[o * in_features .. (o + 1) * in_features];
            var acc: f64 = 0.0;
            for (0..in_features) |i| {
                acc += toF64(xrow[i]) * toF64(wrow[i]);
            }
            if (bias) |b| acc += toF64(b[o]);
            out[t * out_features + o] = toF32(acc);
        }
    }

    return .{
        .out = out,
        .cache = .{
            .allocator = allocator,
            .tokens = tokens,
            .in_features = in_features,
            .out_features = out_features,
            .x = x_copy,
            .w = w_copy,
            .bias = b_copy,
        },
    };
}

pub fn linearBackward(
    allocator: std.mem.Allocator,
    cache: *const LinearCache,
    grad_y: []const f32,
) !LinearGrads {
    if (grad_y.len != cache.tokens * cache.out_features) return error.InvalidShape;
    var grad_x = try allocator.alloc(f32, cache.tokens * cache.in_features);
    errdefer allocator.free(grad_x);
    var grad_w = try allocator.alloc(f32, cache.out_features * cache.in_features);
    errdefer allocator.free(grad_w);
    @memset(grad_w, 0.0);
    var grad_b: ?[]f32 = null;
    if (cache.bias != null) {
        const gb = try allocator.alloc(f32, cache.out_features);
        @memset(gb, 0.0);
        grad_b = gb;
    }
    errdefer freeOptF32(allocator, grad_b);

    // grad_x[t, i] = sum_o grad_y[t, o] * w[o, i]
    for (0..cache.tokens) |t| {
        const grow = grad_y[t * cache.out_features .. (t + 1) * cache.out_features];
        const gxrow = grad_x[t * cache.in_features .. (t + 1) * cache.in_features];
        for (0..cache.in_features) |i| {
            var acc: f64 = 0.0;
            for (0..cache.out_features) |o| {
                acc += toF64(grow[o]) * toF64(cache.w[o * cache.in_features + i]);
            }
            gxrow[i] = toF32(acc);
        }
    }

    // grad_w[o, i] = sum_t grad_y[t, o] * x[t, i], f64 accumulation.
    if (cache.tokens == 1) {
        const xrow = cache.x[0..cache.in_features];
        const grow = grad_y[0..cache.out_features];
        for (0..cache.out_features) |o| {
            const go = toF64(grow[o]);
            for (0..cache.in_features) |i| {
                grad_w[o * cache.in_features + i] = toF32(go * toF64(xrow[i]));
            }
        }
    } else {
        const acc_buf = try allocator.alloc(f64, cache.in_features);
        defer allocator.free(acc_buf);
        for (0..cache.out_features) |o| {
            @memset(acc_buf, 0.0);
            for (0..cache.tokens) |t| {
                const go = toF64(grad_y[t * cache.out_features + o]);
                const xrow = cache.x[t * cache.in_features .. (t + 1) * cache.in_features];
                for (0..cache.in_features) |i| {
                    acc_buf[i] += go * toF64(xrow[i]);
                }
            }
            for (0..cache.in_features) |i| {
                grad_w[o * cache.in_features + i] = toF32(acc_buf[i]);
            }
        }
    }

    if (grad_b) |gb| {
        for (0..cache.out_features) |o| {
            var acc: f64 = 0.0;
            for (0..cache.tokens) |t| acc += toF64(grad_y[t * cache.out_features + o]);
            gb[o] = toF32(acc);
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
// Token embedding gather / scatter and lm_head
// ---------------------------------------------------------------------------

pub const EmbeddingCache = struct {
    allocator: std.mem.Allocator,
    tokens: usize,
    vocab: usize,
    hidden: usize,
    ids: []u32,

    pub fn deinit(self: *EmbeddingCache) void {
        self.allocator.free(self.ids);
        self.* = undefined;
    }
};

pub const EmbeddingForward = struct {
    out: []f32,
    cache: EmbeddingCache,

    pub fn deinit(self: *EmbeddingForward) void {
        self.cache.allocator.free(self.out);
        self.cache.deinit();
        self.* = undefined;
    }
};

pub const EmbeddingGrads = struct {
    allocator: std.mem.Allocator,
    grad_table: []f32,

    pub fn deinit(self: *EmbeddingGrads) void {
        self.allocator.free(self.grad_table);
        self.* = undefined;
    }
};

/// out[t, :] = table[ids[t], :]. `table` is [vocab, hidden].
pub fn embeddingForward(
    allocator: std.mem.Allocator,
    table: []const f32,
    ids: []const u32,
    vocab: usize,
    hidden: usize,
) !EmbeddingForward {
    if (hidden == 0) return error.InvalidShape;
    if (table.len != vocab * hidden) return error.InvalidShape;
    for (ids) |id| {
        if (id >= vocab) return error.InvalidRowIndex;
    }
    var out = try allocator.alloc(f32, ids.len * hidden);
    errdefer allocator.free(out);
    const ids_copy = try allocator.alloc(u32, ids.len);
    errdefer allocator.free(ids_copy);
    @memcpy(ids_copy, ids);
    for (ids, 0..) |id, t| {
        const src = table[@as(usize, id) * hidden .. (@as(usize, id) + 1) * hidden];
        @memcpy(out[t * hidden .. (t + 1) * hidden], src);
    }
    return .{
        .out = out,
        .cache = .{
            .allocator = allocator,
            .tokens = ids.len,
            .vocab = vocab,
            .hidden = hidden,
            .ids = ids_copy,
        },
    };
}

/// Scatter-add `grad_out[t, :]` into every selected table row (repeated ids sum).
pub fn embeddingBackward(
    allocator: std.mem.Allocator,
    cache: *const EmbeddingCache,
    grad_out: []const f32,
) !EmbeddingGrads {
    if (grad_out.len != cache.tokens * cache.hidden) return error.InvalidShape;
    const grad_table = try allocator.alloc(f32, cache.vocab * cache.hidden);
    @memset(grad_table, 0.0);
    for (0..cache.tokens) |t| {
        const id = @as(usize, cache.ids[t]);
        const grow = grad_out[t * cache.hidden .. (t + 1) * cache.hidden];
        const dst = grad_table[id * cache.hidden .. (id + 1) * cache.hidden];
        for (0..cache.hidden) |i| dst[i] += grow[i];
    }
    return .{ .allocator = allocator, .grad_table = grad_table };
}

/// lm_head logits[t, v] = sum_d x[t, d] * w[v, d], w is [vocab, hidden].
pub const LmHeadForward = LinearForward;
pub const LmHeadCache = LinearCache;
pub const LmHeadGrads = LinearGrads;

pub fn lmHeadForward(
    allocator: std.mem.Allocator,
    x: []const f32,
    w: []const f32,
    tokens: usize,
    hidden: usize,
    vocab: usize,
) !LmHeadForward {
    return linearForward(allocator, x, w, null, tokens, hidden, vocab);
}

pub fn lmHeadBackward(
    allocator: std.mem.Allocator,
    cache: *const LmHeadCache,
    grad_logits: []const f32,
) !LmHeadGrads {
    return linearBackward(allocator, cache, grad_logits);
}

// ---------------------------------------------------------------------------
// RoPE (LFM3 half-split rotate_half, zero-tail partial rotation)
// ---------------------------------------------------------------------------

pub const RopeOptions = struct {
    n_heads: usize,
    head_dim: usize,
    positions: []const u32,
    /// Number of rotated pairs (i < rope_angles). 0 means head_dim / 2 (full).
    rope_angles: usize = 0,
    theta: f32 = 10_000.0,
};

pub const RopeCache = struct {
    allocator: std.mem.Allocator,
    tokens: usize,
    n_heads: usize,
    head_dim: usize,
    n_angles: usize,
    cos: []f32, // [tokens, n_angles]
    sin: []f32, // [tokens, n_angles]

    pub fn deinit(self: *RopeCache) void {
        self.allocator.free(self.cos);
        self.allocator.free(self.sin);
        self.* = undefined;
    }
};

pub const RopeForward = struct {
    out: []f32,
    cache: RopeCache,

    pub fn deinit(self: *RopeForward) void {
        self.cache.allocator.free(self.out);
        self.cache.deinit();
        self.* = undefined;
    }
};

pub const RopeGrads = struct {
    allocator: std.mem.Allocator,
    grad_x: []f32,

    pub fn deinit(self: *RopeGrads) void {
        self.allocator.free(self.grad_x);
        self.* = undefined;
    }
};

/// x/out/backward layout: [tokens, n_heads, head_dim].
pub fn ropeForward(
    allocator: std.mem.Allocator,
    x: []const f32,
    opts: RopeOptions,
) !RopeForward {
    if (opts.n_heads == 0 or opts.head_dim == 0 or (opts.head_dim & 1) != 0) return error.InvalidShape;
    const tokens = opts.positions.len;
    if (x.len != tokens * opts.n_heads * opts.head_dim) return error.InvalidShape;
    const half = opts.head_dim / 2;
    const n_angles = if (opts.rope_angles == 0) half else opts.rope_angles;
    if (n_angles > half) return error.InvalidShape;

    var out = try allocator.alloc(f32, x.len);
    errdefer allocator.free(out);
    var cos_tab = try allocator.alloc(f32, tokens * n_angles);
    errdefer allocator.free(cos_tab);
    var sin_tab = try allocator.alloc(f32, tokens * n_angles);
    errdefer allocator.free(sin_tab);

    const theta: f64 = toF64(opts.theta);
    const hd_f: f64 = @floatFromInt(opts.head_dim);
    for (0..tokens) |t| {
        const pos_f: f64 = @floatFromInt(opts.positions[t]);
        for (0..n_angles) |i| {
            const exp_arg = -2.0 * @as(f64, @floatFromInt(i)) / hd_f;
            const freq = std.math.pow(f64, theta, exp_arg);
            const ang = pos_f * freq;
            cos_tab[t * n_angles + i] = toF32(@cos(ang));
            sin_tab[t * n_angles + i] = toF32(@sin(ang));
        }
    }

    const hd = opts.head_dim;
    for (0..tokens) |t| {
        for (0..opts.n_heads) |h| {
            const base = (t * opts.n_heads + h) * hd;
            for (0..half) |i| {
                const x0 = x[base + i];
                const x1 = x[base + i + half];
                const c: f32 = if (i < n_angles) cos_tab[t * n_angles + i] else 1.0;
                const s: f32 = if (i < n_angles) sin_tab[t * n_angles + i] else 0.0;
                out[base + i] = toF32(toF64(x0) * toF64(c) - toF64(x1) * toF64(s));
                out[base + i + half] = toF32(toF64(x1) * toF64(c) + toF64(x0) * toF64(s));
            }
        }
    }

    return .{
        .out = out,
        .cache = .{
            .allocator = allocator,
            .tokens = tokens,
            .n_heads = opts.n_heads,
            .head_dim = opts.head_dim,
            .n_angles = n_angles,
            .cos = cos_tab,
            .sin = sin_tab,
        },
    };
}

pub fn ropeBackward(
    allocator: std.mem.Allocator,
    cache: *const RopeCache,
    grad_out: []const f32,
) !RopeGrads {
    const hd = cache.head_dim;
    if (grad_out.len != cache.tokens * cache.n_heads * hd) return error.InvalidShape;
    const grad_x = try allocator.alloc(f32, grad_out.len);
    const half = hd / 2;
    for (0..cache.tokens) |t| {
        for (0..cache.n_heads) |h| {
            const base = (t * cache.n_heads + h) * hd;
            for (0..half) |i| {
                const g0 = grad_out[base + i];
                const g1 = grad_out[base + i + half];
                const c: f32 = if (i < cache.n_angles) cache.cos[t * cache.n_angles + i] else 1.0;
                const s: f32 = if (i < cache.n_angles) cache.sin[t * cache.n_angles + i] else 0.0;
                grad_x[base + i] = toF32(toF64(g0) * toF64(c) + toF64(g1) * toF64(s));
                grad_x[base + i + half] = toF32(-toF64(g0) * toF64(s) + toF64(g1) * toF64(c));
            }
        }
    }
    return .{ .allocator = allocator, .grad_x = grad_x };
}

// ---------------------------------------------------------------------------
// GQA causal/windowed SDPA with optional per-head sigmoid output gate
// ---------------------------------------------------------------------------

pub const SdpaOptions = struct {
    tokens: usize,
    n_q: usize,
    n_kv: usize,
    head_dim: usize,
    causal: bool = true,
    /// Sliding window on the causal mask: key k visible iff k >= t + 1 - window.
    /// 0 disables the window. Ignored when causal == false.
    window: usize = 0,
    /// 0 => 1 / sqrt(head_dim).
    scale: f32 = 0.0,
};

pub const SdpaCache = struct {
    allocator: std.mem.Allocator,
    tokens: usize,
    n_q: usize,
    n_kv: usize,
    head_dim: usize,
    causal: bool,
    window: usize,
    scale: f32,
    q: []f32,
    k: []f32,
    v: []f32,
    gate: ?[]f32,
    out_pre: []f32, // attention output before sigmoid gate [tokens, n_q, head_dim]

    pub fn deinit(self: *SdpaCache) void {
        self.allocator.free(self.q);
        self.allocator.free(self.k);
        self.allocator.free(self.v);
        freeOptF32(self.allocator, self.gate);
        self.allocator.free(self.out_pre);
        self.* = undefined;
    }
};

pub const SdpaForward = struct {
    out: []f32,
    cache: SdpaCache,

    pub fn deinit(self: *SdpaForward) void {
        self.cache.allocator.free(self.out);
        self.cache.deinit();
        self.* = undefined;
    }
};

pub const SdpaGrads = struct {
    allocator: std.mem.Allocator,
    grad_q: []f32,
    grad_k: []f32,
    grad_v: []f32,
    grad_gate: ?[]f32,

    pub fn deinit(self: *SdpaGrads) void {
        self.allocator.free(self.grad_q);
        self.allocator.free(self.grad_k);
        self.allocator.free(self.grad_v);
        freeOptF32(self.allocator, self.grad_gate);
        self.* = undefined;
    }
};

fn sdpaValidate(
    q: []const f32,
    k: []const f32,
    v: []const f32,
    gate: ?[]const f32,
    opts: SdpaOptions,
) !void {
    if (opts.head_dim == 0 or opts.n_q == 0 or opts.n_kv == 0) return error.InvalidShape;
    if (opts.n_q % opts.n_kv != 0) return error.InvalidShape;
    const tok_q = opts.tokens * opts.n_q * opts.head_dim;
    const tok_kv = opts.tokens * opts.n_kv * opts.head_dim;
    if (q.len != tok_q or k.len != tok_kv or v.len != tok_kv) return error.InvalidShape;
    if (gate) |g| {
        if (g.len != opts.tokens * opts.n_q) return error.InvalidShape;
    }
}

inline fn sdpaVisibleRange(opts: SdpaOptions, t: usize) struct { lo: usize, hi: usize } {
    if (!opts.causal) return .{ .lo = 0, .hi = opts.tokens };
    var lo: usize = 0;
    if (opts.window > 0 and t + 1 > opts.window) lo = t + 1 - opts.window;
    return .{ .lo = lo, .hi = t + 1 };
}

pub fn sdpaForward(
    allocator: std.mem.Allocator,
    q: []const f32,
    k: []const f32,
    v: []const f32,
    gate: ?[]const f32,
    opts: SdpaOptions,
) !SdpaForward {
    try sdpaValidate(q, k, v, gate, opts);
    const hd = opts.head_dim;
    const group = opts.n_q / opts.n_kv;
    const scale: f32 = if (opts.scale == 0.0) toF32(1.0 / @sqrt(@as(f64, @floatFromInt(hd)))) else opts.scale;
    const scale_f = toF64(scale);

    var out = try allocator.alloc(f32, opts.tokens * opts.n_q * hd);
    errdefer allocator.free(out);
    var out_pre = try allocator.alloc(f32, out.len);
    errdefer allocator.free(out_pre);
    const q_copy = try copyF32(allocator, q);
    errdefer allocator.free(q_copy);
    const k_copy = try copyF32(allocator, k);
    errdefer allocator.free(k_copy);
    const v_copy = try copyF32(allocator, v);
    errdefer allocator.free(v_copy);
    const gate_copy: ?[]f32 = if (gate) |g| try copyF32(allocator, g) else null;
    errdefer freeOptF32(allocator, gate_copy);

    var probs = try allocator.alloc(f64, opts.tokens);
    defer allocator.free(probs);

    for (0..opts.tokens) |t| {
        const range = sdpaVisibleRange(opts, t);
        for (0..opts.n_q) |qh| {
            const kvh = qh / group;
            const q_off = (t * opts.n_q + qh) * hd;
            var max_s: f64 = -std.math.inf(f64);
            for (range.lo..range.hi) |kk| {
                const k_off = (kk * opts.n_kv + kvh) * hd;
                var dot: f64 = 0.0;
                for (0..hd) |d| dot += toF64(q[q_off + d]) * toF64(k[k_off + d]);
                const s = dot * scale_f;
                if (s > max_s) max_s = s;
            }
            var sum_p: f64 = 0.0;
            for (range.lo..range.hi) |kk| {
                const k_off = (kk * opts.n_kv + kvh) * hd;
                var dot: f64 = 0.0;
                for (0..hd) |d| dot += toF64(q[q_off + d]) * toF64(k[k_off + d]);
                const p = @exp(dot * scale_f - max_s);
                probs[kk] = p;
                sum_p += p;
            }
            const inv_sum = if (sum_p > 0.0) 1.0 / sum_p else 0.0;
            for (range.lo..range.hi) |kk| probs[kk] *= inv_sum;

            for (0..hd) |d| {
                var acc: f64 = 0.0;
                for (range.lo..range.hi) |kk| {
                    const v_off = (kk * opts.n_kv + kvh) * hd;
                    acc += probs[kk] * toF64(v[v_off + d]);
                }
                out_pre[q_off + d] = toF32(acc);
            }
            if (gate) |g| {
                const gv = sigmoidF64(toF64(g[t * opts.n_q + qh]));
                for (0..hd) |d| {
                    out[q_off + d] = toF32(toF64(out_pre[q_off + d]) * gv);
                }
            } else {
                @memcpy(out[q_off .. q_off + hd], out_pre[q_off .. q_off + hd]);
            }
        }
    }

    return .{
        .out = out,
        .cache = .{
            .allocator = allocator,
            .tokens = opts.tokens,
            .n_q = opts.n_q,
            .n_kv = opts.n_kv,
            .head_dim = opts.head_dim,
            .causal = opts.causal,
            .window = opts.window,
            .scale = scale,
            .q = q_copy,
            .k = k_copy,
            .v = v_copy,
            .gate = gate_copy,
            .out_pre = out_pre,
        },
    };
}

pub fn sdpaBackward(
    allocator: std.mem.Allocator,
    cache: *const SdpaCache,
    grad_out: []const f32,
) !SdpaGrads {
    const hd = cache.head_dim;
    if (grad_out.len != cache.tokens * cache.n_q * hd) return error.InvalidShape;
    const opts = SdpaOptions{
        .tokens = cache.tokens,
        .n_q = cache.n_q,
        .n_kv = cache.n_kv,
        .head_dim = hd,
        .causal = cache.causal,
        .window = cache.window,
        .scale = cache.scale,
    };
    const scale_f = toF64(cache.scale);
    const group = cache.n_q / cache.n_kv;

    var grad_q = try allocator.alloc(f32, cache.q.len);
    errdefer allocator.free(grad_q);
    @memset(grad_q, 0.0);
    var grad_k = try allocator.alloc(f32, cache.k.len);
    errdefer allocator.free(grad_k);
    @memset(grad_k, 0.0);
    var grad_v = try allocator.alloc(f32, cache.v.len);
    errdefer allocator.free(grad_v);
    @memset(grad_v, 0.0);
    var grad_gate: ?[]f32 = if (cache.gate != null) try allocator.alloc(f32, cache.tokens * cache.n_q) else null;
    if (grad_gate) |gg| @memset(gg, 0.0);
    errdefer freeOptF32(allocator, grad_gate);

    const probs = try allocator.alloc(f64, cache.tokens);
    defer allocator.free(probs);
    const dp_buf = try allocator.alloc(f64, cache.tokens);
    defer allocator.free(dp_buf);
    const dpre = try allocator.alloc(f64, hd);
    defer allocator.free(dpre);
    const dq_row = try allocator.alloc(f64, hd);
    defer allocator.free(dq_row);

    for (0..cache.tokens) |t| {
        const range = sdpaVisibleRange(opts, t);
        for (0..cache.n_q) |qh| {
            const kvh = qh / group;
            const q_off = (t * cache.n_q + qh) * hd;
            const g_out = grad_out[q_off .. q_off + hd];
            var g: f64 = 1.0;
            if (cache.gate) |gate| {
                const gv = sigmoidF64(toF64(gate[t * cache.n_q + qh]));
                g = gv;
                var dg_acc: f64 = 0.0;
                for (0..hd) |d| {
                    dg_acc += toF64(g_out[d]) * toF64(cache.out_pre[q_off + d]) * gv * (1.0 - gv);
                }
                grad_gate.?[t * cache.n_q + qh] = toF32(dg_acc);
            }
            for (0..hd) |d| dpre[d] = toF64(g_out[d]) * g;

            // Recompute softmax probabilities exactly as in forward.
            var max_s: f64 = -std.math.inf(f64);
            for (range.lo..range.hi) |kk| {
                const k_off = (kk * cache.n_kv + kvh) * hd;
                var dot: f64 = 0.0;
                for (0..hd) |d| dot += toF64(cache.q[q_off + d]) * toF64(cache.k[k_off + d]);
                const s = dot * scale_f;
                if (s > max_s) max_s = s;
            }
            var sum_p: f64 = 0.0;
            for (range.lo..range.hi) |kk| {
                const k_off = (kk * cache.n_kv + kvh) * hd;
                var dot: f64 = 0.0;
                for (0..hd) |d| dot += toF64(cache.q[q_off + d]) * toF64(cache.k[k_off + d]);
                const p = @exp(dot * scale_f - max_s);
                probs[kk] = p;
                sum_p += p;
            }
            const inv_sum = if (sum_p > 0.0) 1.0 / sum_p else 0.0;
            for (range.lo..range.hi) |kk| probs[kk] *= inv_sum;

            // dP[k] = dpre . V[k]; D = sum_k P[k] * dP[k].
            var d_sum: f64 = 0.0;
            for (range.lo..range.hi) |kk| {
                const v_off = (kk * cache.n_kv + kvh) * hd;
                var dp: f64 = 0.0;
                for (0..hd) |d| dp += dpre[d] * toF64(cache.v[v_off + d]);
                dp_buf[kk] = dp;
                d_sum += probs[kk] * dp;
            }

            @memset(dq_row, 0.0);
            for (range.lo..range.hi) |kk| {
                const k_off = (kk * cache.n_kv + kvh) * hd;
                const v_off = (kk * cache.n_kv + kvh) * hd;
                const p = probs[kk];
                const ds = p * (dp_buf[kk] - d_sum);
                const dq_scale = scale_f * ds;
                for (0..hd) |d| {
                    dq_row[d] += dq_scale * toF64(cache.k[k_off + d]);
                    grad_k[k_off + d] += toF32(dq_scale * toF64(cache.q[q_off + d]));
                    grad_v[v_off + d] += toF32(p * dpre[d]);
                }
            }
            for (0..hd) |d| grad_q[q_off + d] = toF32(dq_row[d]);
        }
    }

    return .{
        .allocator = allocator,
        .grad_q = grad_q,
        .grad_k = grad_k,
        .grad_v = grad_v,
        .grad_gate = grad_gate,
    };
}

// ---------------------------------------------------------------------------
// SwiGLU activation and SwiGLU MLP block
// ---------------------------------------------------------------------------

pub const SwiGluCache = struct {
    allocator: std.mem.Allocator,
    gate: []f32,
    up: []f32,

    pub fn deinit(self: *SwiGluCache) void {
        self.allocator.free(self.gate);
        self.allocator.free(self.up);
        self.* = undefined;
    }
};

pub const SwiGluForward = struct {
    out: []f32,
    cache: SwiGluCache,

    pub fn deinit(self: *SwiGluForward) void {
        self.cache.allocator.free(self.out);
        self.cache.deinit();
        self.* = undefined;
    }
};

pub const SwiGluGrads = struct {
    allocator: std.mem.Allocator,
    grad_gate: []f32,
    grad_up: []f32,

    pub fn deinit(self: *SwiGluGrads) void {
        self.allocator.free(self.grad_gate);
        self.allocator.free(self.grad_up);
        self.* = undefined;
    }
};

/// out[i] = silu(gate[i]) * up[i].
pub fn swigluForward(
    allocator: std.mem.Allocator,
    gate: []const f32,
    up: []const f32,
) !SwiGluForward {
    if (gate.len != up.len) return error.InvalidShape;
    var out = try allocator.alloc(f32, gate.len);
    errdefer allocator.free(out);
    const gate_copy = try copyF32(allocator, gate);
    errdefer allocator.free(gate_copy);
    const up_copy = try copyF32(allocator, up);
    errdefer allocator.free(up_copy);
    for (gate, up, 0..) |g, u, i| {
        out[i] = toF32(siluF64(toF64(g)) * toF64(u));
    }
    return .{
        .out = out,
        .cache = .{ .allocator = allocator, .gate = gate_copy, .up = up_copy },
    };
}

pub fn swigluBackward(
    allocator: std.mem.Allocator,
    cache: *const SwiGluCache,
    grad_out: []const f32,
) !SwiGluGrads {
    if (grad_out.len != cache.gate.len) return error.InvalidShape;
    var grad_gate = try allocator.alloc(f32, cache.gate.len);
    errdefer allocator.free(grad_gate);
    var grad_up = try allocator.alloc(f32, cache.up.len);
    errdefer allocator.free(grad_up);
    for (cache.gate, cache.up, grad_out, 0..) |g, u, go, i| {
        const gf = toF64(g);
        const uf = toF64(u);
        const gof = toF64(go);
        grad_gate[i] = toF32(gof * uf * siluGradF64(gf));
        grad_up[i] = toF32(gof * siluF64(gf));
    }
    return .{
        .allocator = allocator,
        .grad_gate = grad_gate,
        .grad_up = grad_up,
    };
}

pub const SwiGluMlpWeights = struct {
    norm_w: []const f32, // [hidden]
    w1: []const f32, // [inter, hidden] gate projection
    w3: []const f32, // [inter, hidden] up projection
    w2: []const f32, // [hidden, inter] down projection
};

pub const SwiGluMlpOptions = struct {
    tokens: usize,
    hidden: usize,
    inter: usize,
    eps: f32,
};

pub const SwiGluMlpCache = struct {
    allocator: std.mem.Allocator,
    tokens: usize,
    hidden: usize,
    inter: usize,
    rms: RmsNormForward,
    gate_lin: LinearForward,
    up_lin: LinearForward,
    act: SwiGluForward,
    down_lin: LinearForward,

    pub fn deinit(self: *SwiGluMlpCache) void {
        self.rms.deinit();
        self.gate_lin.deinit();
        self.up_lin.deinit();
        self.act.deinit();
        self.down_lin.deinit();
        self.* = undefined;
    }
};

pub const SwiGluMlpForward = struct {
    out: []f32, // aliases cache.down_lin.out
    cache: SwiGluMlpCache,

    pub fn deinit(self: *SwiGluMlpForward) void {
        self.cache.deinit();
        self.* = undefined;
    }
};

pub const SwiGluMlpGrads = struct {
    allocator: std.mem.Allocator,
    grad_x: []f32,
    grad_norm_w: []f32,
    grad_w1: []f32,
    grad_w3: []f32,
    grad_w2: []f32,

    pub fn deinit(self: *SwiGluMlpGrads) void {
        self.allocator.free(self.grad_x);
        self.allocator.free(self.grad_norm_w);
        self.allocator.free(self.grad_w1);
        self.allocator.free(self.grad_w3);
        self.allocator.free(self.grad_w2);
        self.* = undefined;
    }
};

/// LFM3 MLP: h = rmsnorm(x, norm_w); y = w2(silu(w1 h) * w3 h).
pub fn swigluMlpForward(
    allocator: std.mem.Allocator,
    x: []const f32,
    weights: SwiGluMlpWeights,
    opts: SwiGluMlpOptions,
) !SwiGluMlpForward {
    if (opts.hidden == 0 or opts.inter == 0) return error.InvalidShape;
    if (x.len != opts.tokens * opts.hidden) return error.InvalidShape;
    if (weights.norm_w.len != opts.hidden) return error.InvalidShape;
    if (weights.w1.len != opts.inter * opts.hidden or
        weights.w3.len != opts.inter * opts.hidden or
        weights.w2.len != opts.hidden * opts.inter)
    {
        return error.InvalidShape;
    }

    var rms = try rmsNormForward(allocator, x, weights.norm_w, opts.tokens, opts.hidden, opts.eps);
    errdefer rms.deinit();
    var gate_lin = try linearForward(allocator, rms.out, weights.w1, null, opts.tokens, opts.hidden, opts.inter);
    errdefer gate_lin.deinit();
    var up_lin = try linearForward(allocator, rms.out, weights.w3, null, opts.tokens, opts.hidden, opts.inter);
    errdefer up_lin.deinit();
    var act = try swigluForward(allocator, gate_lin.out, up_lin.out);
    errdefer act.deinit();
    var down_lin = try linearForward(allocator, act.out, weights.w2, null, opts.tokens, opts.inter, opts.hidden);
    errdefer down_lin.deinit();

    return .{
        .out = down_lin.out,
        .cache = .{
            .allocator = allocator,
            .tokens = opts.tokens,
            .hidden = opts.hidden,
            .inter = opts.inter,
            .rms = rms,
            .gate_lin = gate_lin,
            .up_lin = up_lin,
            .act = act,
            .down_lin = down_lin,
        },
    };
}

pub fn swigluMlpBackward(
    allocator: std.mem.Allocator,
    cache: *const SwiGluMlpCache,
    grad_out: []const f32,
) !SwiGluMlpGrads {
    if (grad_out.len != cache.tokens * cache.hidden) return error.InvalidShape;

    var down_bw = try linearBackward(allocator, &cache.down_lin.cache, grad_out);
    defer down_bw.deinit();
    var act_bw = try swigluBackward(allocator, &cache.act.cache, down_bw.grad_x);
    defer act_bw.deinit();
    var gate_bw = try linearBackward(allocator, &cache.gate_lin.cache, act_bw.grad_gate);
    defer gate_bw.deinit();
    var up_bw = try linearBackward(allocator, &cache.up_lin.cache, act_bw.grad_up);
    defer up_bw.deinit();

    const grad_h = try allocator.alloc(f32, cache.tokens * cache.hidden);
    for (grad_h, gate_bw.grad_x, up_bw.grad_x) |*dst, a, b| {
        dst.* = toF32(toF64(a) + toF64(b));
    }
    var rms_bw = rmsNormBackward(allocator, &cache.rms.cache, grad_h) catch |err| {
        allocator.free(grad_h);
        return err;
    };
    defer rms_bw.deinit();
    allocator.free(grad_h);

    const grad_x = try copyF32(allocator, rms_bw.grad_x);
    errdefer allocator.free(grad_x);
    const grad_norm_w = try copyF32(allocator, rms_bw.grad_w);
    errdefer allocator.free(grad_norm_w);
    const grad_w1 = try copyF32(allocator, gate_bw.grad_w);
    errdefer allocator.free(grad_w1);
    const grad_w3 = try copyF32(allocator, up_bw.grad_w);
    errdefer allocator.free(grad_w3);
    const grad_w2 = try copyF32(allocator, down_bw.grad_w);
    errdefer allocator.free(grad_w2);

    return .{
        .allocator = allocator,
        .grad_x = grad_x,
        .grad_norm_w = grad_norm_w,
        .grad_w1 = grad_w1,
        .grad_w3 = grad_w3,
        .grad_w2 = grad_w2,
    };
}

// ---------------------------------------------------------------------------
// LFM3 gated causal short conv
// ---------------------------------------------------------------------------

pub const ShortConvOptions = struct {
    tokens: usize,
    hidden: usize,
    ksize: usize,
    /// Previous `ksize - 1` u values of shape [hidden, ksize - 1].
    initialState: ?[]const f32 = null,
};

pub const ShortConvCache = struct {
    allocator: std.mem.Allocator,
    tokens: usize,
    hidden: usize,
    ksize: usize,
    has_state: bool,
    bcx: []f32, // [tokens, 3 * hidden] B | C | X
    w: []f32, // [hidden, ksize]
    initial_state: ?[]f32, // [hidden, ksize - 1]
    u: []f32, // [tokens, hidden] = B * X
    conv_out: []f32, // [tokens, hidden] = causal depthwise conv of u

    pub fn deinit(self: *ShortConvCache) void {
        self.allocator.free(self.bcx);
        self.allocator.free(self.w);
        freeOptF32(self.allocator, self.initial_state);
        self.allocator.free(self.u);
        self.allocator.free(self.conv_out);
        self.* = undefined;
    }
};

pub const ShortConvForward = struct {
    out: []f32, // [tokens, hidden]
    final_state: []f32, // [hidden, ksize - 1]
    cache: ShortConvCache,

    pub fn deinit(self: *ShortConvForward) void {
        self.cache.allocator.free(self.out);
        self.cache.allocator.free(self.final_state);
        self.cache.deinit();
        self.* = undefined;
    }
};

pub const ShortConvGrads = struct {
    allocator: std.mem.Allocator,
    grad_bcx: []f32, // [tokens, 3 * hidden]
    grad_w: []f32, // [hidden, ksize]
    grad_init_state: ?[]f32, // [hidden, ksize - 1] when initialState was provided

    pub fn deinit(self: *ShortConvGrads) void {
        self.allocator.free(self.grad_bcx);
        self.allocator.free(self.grad_w);
        freeOptF32(self.allocator, self.grad_init_state);
        self.* = undefined;
    }
};

fn historyValue(
    u: []const f32,
    state: ?[]const f32,
    hidden: usize,
    ksize: usize,
    c: usize,
    t: usize,
    k: usize,
) f32 {
    // u[t - (ksize - 1) + k, c] with negative times read initial_state.
    const k_e: isize = @intCast(k);
    const km1: isize = @intCast(ksize - 1);
    const t_e: isize = @intCast(t);
    const src_t = t_e - km1 + k_e;
    if (src_t >= 0) {
        return u[@as(usize, @intCast(src_t)) * hidden + c];
    }
    if (state) |st| {
        const old_idx = km1 + src_t;
        if (old_idx >= 0) return st[c * (ksize - 1) + @as(usize, @intCast(old_idx))];
    }
    return 0.0;
}

/// Gated short conv: bcx = [B | C | X] per token (3 * hidden wide), u = B * X,
/// y[t, c] = C[t, c] * sum_k w[c, k] * u[t - (ksize - 1) + k, c].
pub fn shortConvForward(
    allocator: std.mem.Allocator,
    bcx: []const f32,
    w: []const f32,
    opts: ShortConvOptions,
) !ShortConvForward {
    if (opts.hidden == 0 or opts.ksize < 2) return error.InvalidShape;
    if (bcx.len != opts.tokens * 3 * opts.hidden) return error.InvalidShape;
    if (w.len != opts.hidden * opts.ksize) return error.InvalidShape;
    if (opts.initialState) |st| {
        if (st.len != opts.hidden * (opts.ksize - 1)) return error.InvalidShape;
    }

    const hidden = opts.hidden;
    const ksize = opts.ksize;
    const hist = ksize - 1;

    var out = try allocator.alloc(f32, opts.tokens * hidden);
    errdefer allocator.free(out);
    var final_state = try allocator.alloc(f32, hidden * hist);
    errdefer allocator.free(final_state);
    const bcx_copy = try copyF32(allocator, bcx);
    errdefer allocator.free(bcx_copy);
    const w_copy = try copyF32(allocator, w);
    errdefer allocator.free(w_copy);
    const st_copy: ?[]f32 = if (opts.initialState) |st| try copyF32(allocator, st) else null;
    errdefer freeOptF32(allocator, st_copy);
    var u = try allocator.alloc(f32, opts.tokens * hidden);
    errdefer allocator.free(u);
    var conv_out = try allocator.alloc(f32, opts.tokens * hidden);
    errdefer allocator.free(conv_out);

    for (0..opts.tokens) |t| {
        const base = t * 3 * hidden;
        for (0..hidden) |c| {
            const b = bcx_copy[base + c];
            const x = bcx_copy[base + 2 * hidden + c];
            u[t * hidden + c] = toF32(toF64(b) * toF64(x));
        }
    }

    for (0..opts.tokens) |t| {
        const base = t * 3 * hidden;
        for (0..hidden) |c| {
            const cv = bcx_copy[base + hidden + c];
            var acc: f64 = 0.0;
            for (0..ksize) |k| {
                const uv = historyValue(u, st_copy, hidden, ksize, c, t, k);
                acc += toF64(w_copy[c * ksize + k]) * toF64(uv);
            }
            conv_out[t * hidden + c] = toF32(acc);
            out[t * hidden + c] = toF32(toF64(cv) * acc);
        }
    }

    // final_state[c, j] = value at logical position tokens - (ksize - 1) + j.
    const tokens_i: isize = @intCast(opts.tokens);
    const hist_i: isize = @intCast(hist);
    for (0..hidden) |c| {
        for (0..hist) |j| {
            const pos = tokens_i - hist_i + @as(isize, @intCast(j));
            if (pos >= 0) {
                final_state[c * hist + j] = u[@as(usize, @intCast(pos)) * hidden + c];
            } else if (st_copy) |st| {
                const old_idx = tokens_i + @as(isize, @intCast(j));
                if (old_idx >= 0) {
                    final_state[c * hist + j] = st[c * hist + @as(usize, @intCast(old_idx))];
                } else {
                    final_state[c * hist + j] = 0.0;
                }
            } else {
                final_state[c * hist + j] = 0.0;
            }
        }
    }

    return .{
        .out = out,
        .final_state = final_state,
        .cache = .{
            .allocator = allocator,
            .tokens = opts.tokens,
            .hidden = hidden,
            .ksize = ksize,
            .has_state = st_copy != null,
            .bcx = bcx_copy,
            .w = w_copy,
            .initial_state = st_copy,
            .u = u,
            .conv_out = conv_out,
        },
    };
}

pub fn shortConvBackward(
    allocator: std.mem.Allocator,
    cache: *const ShortConvCache,
    grad_out: []const f32,
    grad_final_state: ?[]const f32,
) !ShortConvGrads {
    const hidden = cache.hidden;
    const ksize = cache.ksize;
    const hist = ksize - 1;
    if (grad_out.len != cache.tokens * hidden) return error.InvalidShape;
    if (grad_final_state) |gfs| {
        if (gfs.len != hidden * hist) return error.InvalidShape;
    }
    if (grad_final_state != null and !cache.has_state) {
        // final_state is still well-defined without an initial state, so propagate.
    }

    var grad_bcx = try allocator.alloc(f32, cache.tokens * 3 * hidden);
    errdefer allocator.free(grad_bcx);
    @memset(grad_bcx, 0.0);
    var grad_w = try allocator.alloc(f32, hidden * ksize);
    errdefer allocator.free(grad_w);
    @memset(grad_w, 0.0);
    const grad_init_state: ?[]f32 = if (cache.has_state) try allocator.alloc(f32, hidden * hist) else null;
    if (grad_init_state) |gs| @memset(gs, 0.0);
    errdefer freeOptF32(allocator, grad_init_state);

    var grad_u = try allocator.alloc(f64, cache.tokens * hidden);
    defer allocator.free(grad_u);
    @memset(grad_u, 0.0);

    // Direct path through out = C * conv(u).
    for (0..cache.tokens) |t| {
        const base = t * 3 * hidden;
        for (0..hidden) |c| {
            const g = toF64(grad_out[t * hidden + c]);
            const cv = toF64(cache.bcx[base + hidden + c]);
            const dacc = g * cv;
            // grad_C[t, c]
            grad_bcx[base + hidden + c] += toF32(g * toF64(cache.conv_out[t * hidden + c]));
            // grad through conv(u): weights and u/state history.
            for (0..ksize) |k| {
                const src_val = historyValue(cache.u, cache.initial_state, hidden, ksize, c, t, k);
                grad_w[c * ksize + k] += toF32(dacc * toF64(src_val));
                const k_e: isize = @intCast(k);
                const km1: isize = @intCast(ksize - 1);
                const src_t = @as(isize, @intCast(t)) - km1 + k_e;
                if (src_t >= 0) {
                    grad_u[@as(usize, @intCast(src_t)) * hidden + c] +=
                        dacc * toF64(cache.w[c * ksize + k]);
                } else if (grad_init_state) |gs| {
                    const old_idx = km1 + src_t;
                    if (old_idx >= 0) {
                        gs[c * hist + @as(usize, @intCast(old_idx))] +=
                            toF32(dacc * toF64(cache.w[c * ksize + k]));
                    }
                }
            }
        }
    }

    // Optional adjoint through final_state.
    if (grad_final_state) |gfs| {
        const tokens_i: isize = @intCast(cache.tokens);
        const hist_i: isize = @intCast(hist);
        for (0..hidden) |c| {
            for (0..hist) |j| {
                const g = toF64(gfs[c * hist + j]);
                const pos = tokens_i - hist_i + @as(isize, @intCast(j));
                if (pos >= 0) {
                    grad_u[@as(usize, @intCast(pos)) * hidden + c] += g;
                } else if (grad_init_state) |gs| {
                    const old_idx = tokens_i + @as(isize, @intCast(j));
                    if (old_idx >= 0) {
                        gs[c * hist + @as(usize, @intCast(old_idx))] += toF32(g);
                    }
                }
            }
        }
    }

    // Residual grads through u = B * X.
    for (0..cache.tokens) |t| {
        const base = t * 3 * hidden;
        for (0..hidden) |c| {
            const gu = toF32(grad_u[t * hidden + c]);
            const b = cache.bcx[base + c];
            const x = cache.bcx[base + 2 * hidden + c];
            grad_bcx[base + c] += toF32(toF64(gu) * toF64(x));
            grad_bcx[base + 2 * hidden + c] += toF32(toF64(gu) * toF64(b));
        }
    }

    return .{
        .allocator = allocator,
        .grad_bcx = grad_bcx,
        .grad_w = grad_w,
        .grad_init_state = grad_init_state,
    };
}

// ---------------------------------------------------------------------------
// Qwen4-style GDN depthwise causal conv + SiLU
// ---------------------------------------------------------------------------

pub const DepthwiseConvSiluOptions = struct {
    tokens: usize,
    channels: usize,
    ksize: usize,
    initialState: ?[]const f32 = null, // [channels, ksize - 1]
};

pub const DepthwiseConvSiluCache = struct {
    allocator: std.mem.Allocator,
    tokens: usize,
    channels: usize,
    ksize: usize,
    has_state: bool,
    x: []f32,
    w: []f32,
    initial_state: ?[]f32,
    conv_out: []f32,

    pub fn deinit(self: *DepthwiseConvSiluCache) void {
        self.allocator.free(self.x);
        self.allocator.free(self.w);
        freeOptF32(self.allocator, self.initial_state);
        self.allocator.free(self.conv_out);
        self.* = undefined;
    }
};

pub const DepthwiseConvSiluForward = struct {
    out: []f32,
    final_state: []f32, // [channels, ksize - 1] last x values
    cache: DepthwiseConvSiluCache,

    pub fn deinit(self: *DepthwiseConvSiluForward) void {
        self.cache.allocator.free(self.out);
        self.cache.allocator.free(self.final_state);
        self.cache.deinit();
        self.* = undefined;
    }
};

pub const DepthwiseConvSiluGrads = struct {
    allocator: std.mem.Allocator,
    grad_x: []f32,
    grad_w: []f32,
    grad_init_state: ?[]f32,

    pub fn deinit(self: *DepthwiseConvSiluGrads) void {
        self.allocator.free(self.grad_x);
        self.allocator.free(self.grad_w);
        freeOptF32(self.allocator, self.grad_init_state);
        self.* = undefined;
    }
};

/// out[t, c] = silu(sum_k w[c, k] * x[t - (ksize - 1) + k, c]).
pub fn depthwiseConvSiluForward(
    allocator: std.mem.Allocator,
    x: []const f32,
    w: []const f32,
    opts: DepthwiseConvSiluOptions,
) !DepthwiseConvSiluForward {
    if (opts.channels == 0 or opts.ksize < 2) return error.InvalidShape;
    if (x.len != opts.tokens * opts.channels) return error.InvalidShape;
    if (w.len != opts.channels * opts.ksize) return error.InvalidShape;
    if (opts.initialState) |st| {
        if (st.len != opts.channels * (opts.ksize - 1)) return error.InvalidShape;
    }
    const channels = opts.channels;
    const ksize = opts.ksize;
    const hist = ksize - 1;

    const out = try allocator.alloc(f32, opts.tokens * channels);
    errdefer allocator.free(out);
    const final_state = try allocator.alloc(f32, channels * hist);
    errdefer allocator.free(final_state);
    const x_copy = try copyF32(allocator, x);
    errdefer allocator.free(x_copy);
    const w_copy = try copyF32(allocator, w);
    errdefer allocator.free(w_copy);
    const st_copy: ?[]f32 = if (opts.initialState) |st| try copyF32(allocator, st) else null;
    errdefer freeOptF32(allocator, st_copy);
    const conv_out = try allocator.alloc(f32, opts.tokens * channels);
    errdefer allocator.free(conv_out);

    for (0..opts.tokens) |t| {
        for (0..channels) |c| {
            var acc: f64 = 0.0;
            for (0..ksize) |k| {
                const xv = historyValue(x_copy, st_copy, channels, ksize, c, t, k);
                acc += toF64(w_copy[c * ksize + k]) * toF64(xv);
            }
            conv_out[t * channels + c] = toF32(acc);
            out[t * channels + c] = toF32(siluF64(acc));
        }
    }

    const tokens_i: isize = @intCast(opts.tokens);
    const hist_i: isize = @intCast(hist);
    for (0..channels) |c| {
        for (0..hist) |j| {
            const pos = tokens_i - hist_i + @as(isize, @intCast(j));
            if (pos >= 0) {
                final_state[c * hist + j] = x_copy[@as(usize, @intCast(pos)) * channels + c];
            } else if (st_copy) |st| {
                const old_idx = tokens_i + @as(isize, @intCast(j));
                if (old_idx >= 0) {
                    final_state[c * hist + j] = st[c * hist + @as(usize, @intCast(old_idx))];
                } else {
                    final_state[c * hist + j] = 0.0;
                }
            } else {
                final_state[c * hist + j] = 0.0;
            }
        }
    }

    return .{
        .out = out,
        .final_state = final_state,
        .cache = .{
            .allocator = allocator,
            .tokens = opts.tokens,
            .channels = channels,
            .ksize = ksize,
            .has_state = st_copy != null,
            .x = x_copy,
            .w = w_copy,
            .initial_state = st_copy,
            .conv_out = conv_out,
        },
    };
}

pub fn depthwiseConvSiluBackward(
    allocator: std.mem.Allocator,
    cache: *const DepthwiseConvSiluCache,
    grad_out: []const f32,
    grad_final_state: ?[]const f32,
) !DepthwiseConvSiluGrads {
    const channels = cache.channels;
    const ksize = cache.ksize;
    const hist = ksize - 1;
    if (grad_out.len != cache.tokens * channels) return error.InvalidShape;
    if (grad_final_state) |gfs| {
        if (gfs.len != channels * hist) return error.InvalidShape;
    }

    const grad_x = try allocator.alloc(f32, cache.tokens * channels);
    errdefer allocator.free(grad_x);
    @memset(grad_x, 0.0);
    const grad_w = try allocator.alloc(f32, channels * ksize);
    errdefer allocator.free(grad_w);
    @memset(grad_w, 0.0);
    const grad_init_state: ?[]f32 = if (cache.has_state) try allocator.alloc(f32, channels * hist) else null;
    if (grad_init_state) |gs| @memset(gs, 0.0);
    errdefer freeOptF32(allocator, grad_init_state);
    const grad_x64 = try allocator.alloc(f64, cache.tokens * channels);
    defer allocator.free(grad_x64);
    @memset(grad_x64, 0.0);

    for (0..cache.tokens) |t| {
        for (0..channels) |c| {
            const go = toF64(grad_out[t * channels + c]);
            const dconv = go * siluGradF64(toF64(cache.conv_out[t * channels + c]));
            for (0..ksize) |k| {
                const src_val = historyValue(cache.x, cache.initial_state, channels, ksize, c, t, k);
                grad_w[c * ksize + k] += toF32(dconv * toF64(src_val));
                const k_e: isize = @intCast(k);
                const km1: isize = @intCast(ksize - 1);
                const src_t = @as(isize, @intCast(t)) - km1 + k_e;
                if (src_t >= 0) {
                    grad_x64[@as(usize, @intCast(src_t)) * channels + c] +=
                        dconv * toF64(cache.w[c * ksize + k]);
                } else if (grad_init_state) |gs| {
                    const old_idx = km1 + src_t;
                    if (old_idx >= 0) {
                        gs[c * hist + @as(usize, @intCast(old_idx))] +=
                            toF32(dconv * toF64(cache.w[c * ksize + k]));
                    }
                }
            }
        }
    }

    if (grad_final_state) |gfs| {
        const tokens_i: isize = @intCast(cache.tokens);
        const hist_i: isize = @intCast(hist);
        for (0..channels) |c| {
            for (0..hist) |j| {
                const g = toF64(gfs[c * hist + j]);
                const pos = tokens_i - hist_i + @as(isize, @intCast(j));
                if (pos >= 0) {
                    grad_x64[@as(usize, @intCast(pos)) * channels + c] += g;
                } else if (grad_init_state) |gs| {
                    const old_idx = tokens_i + @as(isize, @intCast(j));
                    if (old_idx >= 0) {
                        gs[c * hist + @as(usize, @intCast(old_idx))] += toF32(g);
                    }
                }
            }
        }
    }

    for (grad_x, grad_x64) |*dst, v| dst.* = toF32(v);
    return .{
        .allocator = allocator,
        .grad_x = grad_x,
        .grad_w = grad_w,
        .grad_init_state = grad_init_state,
    };
}

// ---------------------------------------------------------------------------
// Gated DeltaNet (GDN) linear-attention state
// ---------------------------------------------------------------------------

pub const GdnOutputGateKind = enum { sigmoid, silu };

pub const GdnOptions = struct {
    tokens: usize,
    n_k_heads: usize,
    n_v_heads: usize,
    d_k: usize,
    d_v: usize,
    q_scale: f32,
    eps: f32,
    gate_kind: GdnOutputGateKind = .sigmoid,
    /// State checkpoint interval for BPTT recomputation (memory/CPU tradeoff).
    checkpoint_stride: usize = 16,
};

fn gdnStateStepRow(state_row: []f32, kn: []const f64, v_j: f64, decay: f64, beta: f64) void {
    var vpred: f64 = 0.0;
    for (state_row, kn) |s, k| {
        vpred += decay * toF64(s) * k;
    }
    const delta = beta * (v_j - vpred);
    for (state_row, kn) |*s, k| {
        s.* = toF32(decay * toF64(s.*) + delta * k);
    }
}

fn sumSqF64(xs: []const f32) f64 {
    var sq: f64 = 0.0;
    for (xs) |v| {
        const vf = toF64(v);
        sq += vf * vf;
    }
    return sq;
}

pub const GdnCache = struct {
    allocator: std.mem.Allocator,
    opts: GdnOptions,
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
    y_raw: []f32, // [tokens, n_v_heads, d_v]
    checkpoints: []f32, // [num_chunks, state_elems]

    pub fn deinit(self: *GdnCache) void {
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

pub const GdnForward = struct {
    out: []f32, // [tokens, n_v_heads, d_v]
    final_state: []f32, // [n_v_heads, d_v, d_k]
    cache: GdnCache,

    pub fn deinit(self: *GdnForward) void {
        self.cache.allocator.free(self.out);
        self.cache.allocator.free(self.final_state);
        self.cache.deinit();
        self.* = undefined;
    }
};

pub const GdnGrads = struct {
    allocator: std.mem.Allocator,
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

    pub fn deinit(self: *GdnGrads) void {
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

/// GDN recurrent step matching `qwen4_gdn.hip`:
///   qn = L2norm(q_raw)*q_scale, kn = L2norm(k_raw),
///   sp = softplus(a + dt_bias), decay = exp(-exp(a_log)*sp), beta = sigmoid(b),
///   S_t = decay*S_{t-1} + beta*(v - decay*S_{t-1} kn) kn^T,
///   y = S_t qn, out = RMSNorm(y, norm_w) * gate(z) (no +1 on norm_w).
pub fn gdnForward(
    allocator: std.mem.Allocator,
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
    opts: GdnOptions,
) !GdnForward {
    if (opts.d_k == 0 or opts.d_v == 0 or opts.n_k_heads == 0 or opts.n_v_heads == 0) return error.InvalidShape;
    if (opts.n_v_heads % opts.n_k_heads != 0) return error.InvalidShape;
    const tokens = opts.tokens;
    const n_k = opts.n_k_heads;
    const n_v = opts.n_v_heads;
    const d_k = opts.d_k;
    const d_v = opts.d_v;
    if (q_raw.len != tokens * n_k * d_k) return error.InvalidShape;
    if (k_raw.len != tokens * n_k * d_k) return error.InvalidShape;
    if (v.len != tokens * n_v * d_v) return error.InvalidShape;
    if (z.len != tokens * n_v * d_v) return error.InvalidShape;
    if (a_raw.len != tokens * n_v) return error.InvalidShape;
    if (b_raw.len != tokens * n_v) return error.InvalidShape;
    if (a_log.len != n_v or dt_bias.len != n_v) return error.InvalidShape;
    if (norm_w.len != d_v) return error.InvalidShape;
    const state_elems = n_v * d_v * d_k;
    if (state_init.len != state_elems) return error.InvalidShape;

    const stride = if (opts.checkpoint_stride == 0) 16 else opts.checkpoint_stride;
    const num_chunks = (tokens + stride - 1) / stride;

    const out = try allocator.alloc(f32, tokens * n_v * d_v);
    errdefer allocator.free(out);
    const final_state = try allocator.alloc(f32, state_elems);
    errdefer allocator.free(final_state);

    const q_copy = try copyF32(allocator, q_raw);
    errdefer allocator.free(q_copy);
    const k_copy = try copyF32(allocator, k_raw);
    errdefer allocator.free(k_copy);
    const v_copy = try copyF32(allocator, v);
    errdefer allocator.free(v_copy);
    const z_copy = try copyF32(allocator, z);
    errdefer allocator.free(z_copy);
    const a_copy = try copyF32(allocator, a_raw);
    errdefer allocator.free(a_copy);
    const b_copy = try copyF32(allocator, b_raw);
    errdefer allocator.free(b_copy);
    const alog_copy = try copyF32(allocator, a_log);
    errdefer allocator.free(alog_copy);
    const dtb_copy = try copyF32(allocator, dt_bias);
    errdefer allocator.free(dtb_copy);
    const nw_copy = try copyF32(allocator, norm_w);
    errdefer allocator.free(nw_copy);
    const y_raw = try allocator.alloc(f32, tokens * n_v * d_v);
    errdefer allocator.free(y_raw);
    const checkpoints = try allocator.alloc(f32, @max(num_chunks, 1) * state_elems);
    errdefer allocator.free(checkpoints);

    const state = try allocator.alloc(f32, state_elems);
    defer allocator.free(state);
    @memcpy(state, state_init);
    @memcpy(checkpoints[0..state_elems], state_init);

    const qn = try allocator.alloc(f64, d_k);
    defer allocator.free(qn);
    const kn = try allocator.alloc(f64, d_k);
    defer allocator.free(kn);

    const group = n_v / n_k;
    const eps_f = toF64(opts.eps);
    const q_scale_f = toF64(opts.q_scale);
    const dv_f: f64 = @floatFromInt(d_v);

    for (0..tokens) |t| {
        for (0..n_v) |hv| {
            const hk = hv / group;
            const q_src = q_copy[(t * n_k + hk) * d_k .. (t * n_k + hk + 1) * d_k];
            const k_src = k_copy[(t * n_k + hk) * d_k .. (t * n_k + hk + 1) * d_k];
            const inv_q = 1.0 / @sqrt(sumSqF64(q_src) + eps_f);
            const c_q = inv_q * q_scale_f;
            for (q_src, 0..) |val, i| qn[i] = toF64(val) * c_q;
            const inv_k = 1.0 / @sqrt(sumSqF64(k_src) + eps_f);
            for (k_src, 0..) |val, i| kn[i] = toF64(val) * inv_k;

            const x_dt = toF64(a_copy[t * n_v + hv]) + toF64(dtb_copy[hv]);
            const sp = softplusF64(x_dt);
            const exp_a = @exp(toF64(alog_copy[hv]));
            const decay = @exp(-exp_a * sp);
            const beta = sigmoidF64(toF64(b_copy[t * n_v + hv]));

            const v_base = (t * n_v + hv) * d_v;
            const y_base = (t * n_v + hv) * d_v;
            const st_base = hv * d_v * d_k;
            for (0..d_v) |j| {
                const row = st_base + j * d_k;
                gdnStateStepRow(state[row .. row + d_k], kn, toF64(v_copy[v_base + j]), decay, beta);
                var yj: f64 = 0.0;
                for (0..d_k) |i| yj += toF64(state[row + i]) * qn[i];
                y_raw[y_base + j] = toF32(yj);
            }

            var sq_y: f64 = 0.0;
            for (0..d_v) |j| {
                const yv = toF64(y_raw[y_base + j]);
                sq_y += yv * yv;
            }
            const inv_rms = 1.0 / @sqrt(sq_y / dv_f + eps_f);
            const z_base = (t * n_v + hv) * d_v;
            for (0..d_v) |i| {
                const normed = toF64(y_raw[y_base + i]) * inv_rms * toF64(nw_copy[i]);
                const zv = toF64(z_copy[z_base + i]);
                const gate = if (opts.gate_kind == .sigmoid) sigmoidF64(zv) else siluF64(zv);
                out[y_base + i] = toF32(normed * gate);
            }
        }
        if ((t + 1) % stride == 0) {
            const c = (t + 1) / stride;
            if (c < num_chunks) {
                @memcpy(checkpoints[c * state_elems .. (c + 1) * state_elems], state);
            }
        }
    }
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

pub fn gdnBackward(
    allocator: std.mem.Allocator,
    cache: *const GdnCache,
    grad_out: []const f32,
    grad_final_state: ?[]const f32,
) !GdnGrads {
    const opts = cache.opts;
    const tokens = opts.tokens;
    const n_k = opts.n_k_heads;
    const n_v = opts.n_v_heads;
    const d_k = opts.d_k;
    const d_v = opts.d_v;
    const group = n_v / n_k;
    const eps_f = toF64(opts.eps);
    const q_scale_f = toF64(opts.q_scale);
    const dv_f: f64 = @floatFromInt(d_v);
    const state_elems = cache.state_elems;

    if (grad_out.len != tokens * n_v * d_v) return error.InvalidShape;
    if (grad_final_state) |gfs| {
        if (gfs.len != state_elems) return error.InvalidShape;
    }

    const grad_q_raw = try allocator.alloc(f32, tokens * n_k * d_k);
    errdefer allocator.free(grad_q_raw);
    @memset(grad_q_raw, 0.0);
    const grad_k_raw = try allocator.alloc(f32, tokens * n_k * d_k);
    errdefer allocator.free(grad_k_raw);
    @memset(grad_k_raw, 0.0);
    const grad_v = try allocator.alloc(f32, tokens * n_v * d_v);
    errdefer allocator.free(grad_v);
    @memset(grad_v, 0.0);
    const grad_z = try allocator.alloc(f32, tokens * n_v * d_v);
    errdefer allocator.free(grad_z);
    @memset(grad_z, 0.0);
    const grad_a_raw = try allocator.alloc(f32, tokens * n_v);
    errdefer allocator.free(grad_a_raw);
    @memset(grad_a_raw, 0.0);
    const grad_b_raw = try allocator.alloc(f32, tokens * n_v);
    errdefer allocator.free(grad_b_raw);
    @memset(grad_b_raw, 0.0);
    const grad_a_log = try allocator.alloc(f32, n_v);
    errdefer allocator.free(grad_a_log);
    @memset(grad_a_log, 0.0);
    const grad_dt_bias = try allocator.alloc(f32, n_v);
    errdefer allocator.free(grad_dt_bias);
    @memset(grad_dt_bias, 0.0);
    const grad_norm_w = try allocator.alloc(f32, d_v);
    errdefer allocator.free(grad_norm_w);
    @memset(grad_norm_w, 0.0);
    const grad_state_init = try allocator.alloc(f32, state_elems);
    errdefer allocator.free(grad_state_init);
    @memset(grad_state_init, 0.0);

    const grad_a_log64 = try allocator.alloc(f64, n_v);
    defer allocator.free(grad_a_log64);
    @memset(grad_a_log64, 0.0);
    const grad_dt_bias64 = try allocator.alloc(f64, n_v);
    defer allocator.free(grad_dt_bias64);
    @memset(grad_dt_bias64, 0.0);
    const grad_norm_w64 = try allocator.alloc(f64, d_v);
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

    const qn = try allocator.alloc(f64, d_k);
    defer allocator.free(qn);
    const kn = try allocator.alloc(f64, d_k);
    defer allocator.free(kn);
    const gy = try allocator.alloc(f64, d_v);
    defer allocator.free(gy);
    const q_coef = try allocator.alloc(f64, d_v);
    defer allocator.free(q_coef);
    const dqn_tok = try allocator.alloc(f64, n_k * d_k);
    defer allocator.free(dqn_tok);
    const dkn_tok = try allocator.alloc(f64, n_k * d_k);
    defer allocator.free(dkn_tok);

    var ci: usize = cache.num_chunks;
    while (ci > 0) {
        ci -= 1;
        const t_start = ci * cache.stride;
        const t_end = @min(tokens, t_start + cache.stride);
        const len = t_end - t_start;

        // Load chunk-start checkpoint and recompute per-token states exactly as forward.
        @memcpy(chunk_buf[0..state_elems], cache.checkpoints[ci * state_elems .. (ci + 1) * state_elems]);
        for (0..len) |l| {
            const t = t_start + l;
            const prev_slice = chunk_buf[l * state_elems .. (l + 1) * state_elems];
            const next_slice = chunk_buf[(l + 1) * state_elems .. (l + 2) * state_elems];
            @memcpy(next_slice, prev_slice);
            for (0..n_v) |hv| {
                const hk = hv / group;
                const k_src = cache.k_raw[(t * n_k + hk) * d_k .. (t * n_k + hk + 1) * d_k];
                var sq_k: f64 = 0.0;
                for (k_src) |val| {
                    const vf = toF64(val);
                    sq_k += vf * vf;
                }
                const inv_k = 1.0 / @sqrt(sq_k + eps_f);
                for (k_src, 0..) |val, i| kn[i] = toF64(val) * inv_k;
                const x_dt = toF64(cache.a_raw[t * n_v + hv]) + toF64(cache.dt_bias[hv]);
                const sp = softplusF64(x_dt);
                const exp_a = @exp(toF64(cache.a_log[hv]));
                const decay = @exp(-exp_a * sp);
                const beta = sigmoidF64(toF64(cache.b_raw[t * n_v + hv]));
                const v_base = (t * n_v + hv) * d_v;
                const st_base = hv * d_v * d_k;
                for (0..d_v) |j| {
                    const row = st_base + j * d_k;
                    gdnStateStepRow(
                        next_slice[row .. row + d_k],
                        kn,
                        toF64(cache.v[v_base + j]),
                        decay,
                        beta,
                    );
                }
            }
        }

        // Reverse-time pass within chunk.
        var l_rev: usize = len;
        while (l_rev > 0) {
            l_rev -= 1;
            const l = l_rev;
            const t = t_start + l;
            @memset(dqn_tok, 0.0);
            @memset(dkn_tok, 0.0);

            for (0..n_v) |hv| {
                const hk = hv / group;
                const q_src = cache.q_raw[(t * n_k + hk) * d_k .. (t * n_k + hk + 1) * d_k];
                const k_src = cache.k_raw[(t * n_k + hk) * d_k .. (t * n_k + hk + 1) * d_k];
                var sq_q: f64 = 0.0;
                for (q_src) |val| {
                    const vf = toF64(val);
                    sq_q += vf * vf;
                }
                const inv_q = 1.0 / @sqrt(sq_q + eps_f);
                const c_q = inv_q * q_scale_f;
                for (q_src, 0..) |val, i| qn[i] = toF64(val) * c_q;
                var sq_k: f64 = 0.0;
                for (k_src) |val| {
                    const vf = toF64(val);
                    sq_k += vf * vf;
                }
                const inv_k = 1.0 / @sqrt(sq_k + eps_f);
                for (k_src, 0..) |val, i| kn[i] = toF64(val) * inv_k;

                const x_dt = toF64(cache.a_raw[t * n_v + hv]) + toF64(cache.dt_bias[hv]);
                const sp = softplusF64(x_dt);
                const exp_a = @exp(toF64(cache.a_log[hv]));
                const decay = @exp(-exp_a * sp);
                const beta = sigmoidF64(toF64(cache.b_raw[t * n_v + hv]));

                const y_base = (t * n_v + hv) * d_v;
                const z_base = (t * n_v + hv) * d_v;
                const go_base = (t * n_v + hv) * d_v;
                const y_row = cache.y_raw[y_base .. y_base + d_v];
                var sq_y: f64 = 0.0;
                for (y_row) |val| {
                    const vf = toF64(val);
                    sq_y += vf * vf;
                }
                const inv_rms = 1.0 / @sqrt(sq_y / dv_f + eps_f);
                for (0..d_v) |i| {
                    const yv = toF64(y_row[i]);
                    const zv = toF64(cache.z[z_base + i]);
                    const nw = toF64(cache.norm_w[i]);
                    const go = toF64(grad_out[go_base + i]);
                    const gate = if (opts.gate_kind == .sigmoid) sigmoidF64(zv) else siluF64(zv);
                    const gate_deriv = if (opts.gate_kind == .sigmoid)
                        gate * (1.0 - gate)
                    else
                        siluGradF64(zv);
                    const normed = yv * inv_rms * nw;
                    grad_z[go_base + i] = toF32(go * normed * gate_deriv);
                    grad_norm_w64[i] += go * (yv * inv_rms) * gate;
                    q_coef[i] = go * gate * nw;
                }
                var sum_qy: f64 = 0.0;
                for (0..d_v) |i| sum_qy += q_coef[i] * toF64(y_row[i]);
                const inv_rms2 = inv_rms * inv_rms;
                for (0..d_v) |i| {
                    gy[i] = inv_rms * (q_coef[i] - toF64(y_row[i]) * inv_rms2 * sum_qy / dv_f);
                }

                const st_base = hv * d_v * d_k;
                const prev_state = chunk_buf[l * state_elems .. (l + 1) * state_elems];
                const cur_state = chunk_buf[(l + 1) * state_elems .. (l + 2) * state_elems];

                // y = S_t qn contributions to dS and dqn.
                for (0..d_v) |j| {
                    const row = st_base + j * d_k;
                    const gyj = gy[j];
                    for (0..d_k) |i| {
                        dS[row + i] += gyj * qn[i];
                        dqn_tok[hk * d_k + i] += gyj * toF64(cur_state[row + i]);
                    }
                }

                // Recurrence adjoint per v row.
                var d_beta_t: f64 = 0.0;
                var d_decay_t: f64 = 0.0;
                const v_base = (t * n_v + hv) * d_v;
                for (0..d_v) |j| {
                    const row = st_base + j * d_k;
                    const prev_row = prev_state[row .. row + d_k];
                    const cur_row = cur_state[row .. row + d_k];
                    var dot_prev: f64 = 0.0;
                    for (0..d_k) |i| dot_prev += toF64(prev_row[i]) * kn[i];
                    const vpred = decay * dot_prev;
                    const v_minus_pred = toF64(cache.v[v_base + j]) - vpred;
                    const delta = beta * v_minus_pred;

                    var ddelta: f64 = 0.0;
                    for (0..d_k) |i| ddelta += dS[row + i] * kn[i];
                    d_beta_t += ddelta * v_minus_pred;
                    grad_v[v_base + j] = toF32(ddelta * beta);
                    const d_vpred = -ddelta * beta;
                    for (0..d_k) |i| {
                        const dS_t_i = dS[row + i];
                        const s_decay_i = decay * toF64(prev_row[i]);
                        const dS_decay_i = dS_t_i + d_vpred * kn[i];
                        dkn_tok[hk * d_k + i] += delta * dS_t_i + d_vpred * s_decay_i;
                        d_decay_t += dS_decay_i * toF64(prev_row[i]);
                        dS[row + i] = decay * dS_decay_i;
                    }
                    _ = cur_row;
                }

                const beta_deriv = beta * (1.0 - beta);
                grad_b_raw[t * n_v + hv] = toF32(d_beta_t * beta_deriv);
                const sp_deriv = sigmoidF64(x_dt);
                const d_sp = d_decay_t * decay * (-exp_a);
                const d_xdt = d_sp * sp_deriv;
                grad_a_raw[t * n_v + hv] = toF32(d_xdt);
                grad_dt_bias64[hv] += d_xdt;
                grad_a_log64[hv] += d_decay_t * decay * (-exp_a * sp);
            }

            // Convert per-head normalized q/k gradients back to raw projections.
            for (0..n_k) |hk| {
                const q_src = cache.q_raw[(t * n_k + hk) * d_k .. (t * n_k + hk + 1) * d_k];
                const k_src = cache.k_raw[(t * n_k + hk) * d_k .. (t * n_k + hk + 1) * d_k];
                var sq_q: f64 = 0.0;
                for (q_src) |val| {
                    const vf = toF64(val);
                    sq_q += vf * vf;
                }
                const inv_q = 1.0 / @sqrt(sq_q + eps_f);
                const c_q = inv_q * q_scale_f;
                var dot_qn: f64 = 0.0;
                for (0..d_k) |i| dot_qn += dqn_tok[hk * d_k + i] * (toF64(q_src[i]) * c_q);
                var sq_k: f64 = 0.0;
                for (k_src) |val| {
                    const vf = toF64(val);
                    sq_k += vf * vf;
                }
                const inv_k = 1.0 / @sqrt(sq_k + eps_f);
                var dot_kn: f64 = 0.0;
                for (0..d_k) |i| dot_kn += dkn_tok[hk * d_k + i] * (toF64(k_src[i]) * inv_k);
                for (0..d_k) |i| {
                    grad_q_raw[(t * n_k + hk) * d_k + i] = toF32(
                        c_q * dqn_tok[hk * d_k + i] - inv_q * inv_q * toF64(q_src[i]) * dot_qn,
                    );
                    grad_k_raw[(t * n_k + hk) * d_k + i] = toF32(
                        inv_k * dkn_tok[hk * d_k + i] - inv_k * inv_k * toF64(k_src[i]) * dot_kn,
                    );
                }
            }
        }
    }

    for (0..n_v) |hv| {
        grad_a_log[hv] = toF32(grad_a_log64[hv]);
        grad_dt_bias[hv] = toF32(grad_dt_bias64[hv]);
    }
    for (0..d_v) |i| grad_norm_w[i] = toF32(grad_norm_w64[i]);
    for (grad_state_init, dS) |*dst, v| dst.* = toF32(v);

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
// Token/row gather (embedding, PLE ngram gather, Engram multi-head embedding)
// ---------------------------------------------------------------------------

pub const GatherCache = struct {
    allocator: std.mem.Allocator,
    num_rows: usize,
    row_dim: usize,
    row_ids: []u32,

    pub fn deinit(self: *GatherCache) void {
        self.allocator.free(self.row_ids);
        self.* = undefined;
    }
};

pub const GatherForward = struct {
    out: []f32,
    cache: GatherCache,

    pub fn deinit(self: *GatherForward) void {
        self.cache.allocator.free(self.out);
        self.cache.deinit();
        self.* = undefined;
    }
};

pub const GatherGrads = struct {
    allocator: std.mem.Allocator,
    grad_table: []f32,

    pub fn deinit(self: *GatherGrads) void {
        self.allocator.free(self.grad_table);
        self.* = undefined;
    }
};

/// out[i, :] = table[row_ids[i], :]. Backward scatter-adds into the table.
pub fn gatherForward(
    allocator: std.mem.Allocator,
    table: []const f32,
    row_ids: []const u32,
    num_rows: usize,
    row_dim: usize,
) !GatherForward {
    if (row_dim == 0) return error.InvalidShape;
    if (table.len != num_rows * row_dim) return error.InvalidShape;
    for (row_ids) |rid| {
        if (rid >= num_rows) return error.InvalidRowIndex;
    }
    const out = try allocator.alloc(f32, row_ids.len * row_dim);
    errdefer allocator.free(out);
    const ids_copy = try allocator.alloc(u32, row_ids.len);
    errdefer allocator.free(ids_copy);
    @memcpy(ids_copy, row_ids);
    for (row_ids, 0..) |rid, i| {
        const r = @as(usize, rid);
        @memcpy(out[i * row_dim .. (i + 1) * row_dim], table[r * row_dim .. (r + 1) * row_dim]);
    }
    return .{
        .out = out,
        .cache = .{
            .allocator = allocator,
            .num_rows = num_rows,
            .row_dim = row_dim,
            .row_ids = ids_copy,
        },
    };
}

pub fn gatherBackward(
    allocator: std.mem.Allocator,
    cache: *const GatherCache,
    grad_out: []const f32,
) !GatherGrads {
    if (grad_out.len != cache.row_ids.len * cache.row_dim) return error.InvalidShape;
    const grad_table = try allocator.alloc(f32, cache.num_rows * cache.row_dim);
    @memset(grad_table, 0.0);
    for (cache.row_ids, 0..) |rid, i| {
        const r = @as(usize, rid);
        const grow = grad_out[i * cache.row_dim .. (i + 1) * cache.row_dim];
        const dst = grad_table[r * cache.row_dim .. (r + 1) * cache.row_dim];
        for (0..cache.row_dim) |d| dst[d] += grow[d];
    }
    return .{ .allocator = allocator, .grad_table = grad_table };
}

/// PLE ngram gather: row_ids is [tokens, num_heads] flattened with global row ids;
/// output is [tokens, num_heads * head_dim] (concatenated heads, matching `ple_e`).
pub fn pleGatherForward(
    allocator: std.mem.Allocator,
    table: []const f32,
    row_ids: []const u32,
    num_rows: usize,
    num_heads: usize,
    head_dim: usize,
) !GatherForward {
    if (num_heads == 0 or row_ids.len % num_heads != 0) return error.InvalidShape;
    return gatherForward(allocator, table, row_ids, num_rows, head_dim);
}

pub const PleGatherBackward = GatherGrads;

pub fn pleGatherBackward(
    allocator: std.mem.Allocator,
    cache: *const GatherCache,
    grad_out: []const f32,
) !PleGatherBackward {
    return gatherBackward(allocator, cache, grad_out);
}

/// Pure integer PLE/ngram row-id hash (matches `src/model/qwen4/ngram.zig`).
/// Computes `total_heads = (ngram_size - 1) * heads_per_ngram` row ids per token
/// into `out_row_ids` (`count * total_heads`).
pub fn ngramRowIdsFromHistory(
    history: []const u32,
    start_pos: usize,
    count: usize,
    eos_token_id: u32,
    ngram_size: u32,
    heads_per_ngram: u32,
    multipliers: []const i64,
    head_vocab_sizes: []const i64,
    head_offsets: []const i64,
    out_row_ids: []u64,
) !void {
    if (ngram_size < 2 or heads_per_ngram == 0) return error.InvalidShape;
    if (start_pos > history.len or count > history.len - start_pos) return error.OutOfBounds;
    const total_heads: usize = @as(usize, ngram_size - 1) * @as(usize, heads_per_ngram);
    if (multipliers.len != @as(usize, ngram_size) or head_vocab_sizes.len != total_heads or head_offsets.len != total_heads) {
        return error.InvalidShape;
    }
    if (out_row_ids.len != count * total_heads) return error.InvalidShape;
    if (ngram_size > 16) return error.UnsupportedDimensions;

    var ctx_toks: [16]i64 = undefined;
    const hpn: usize = @intCast(heads_per_ngram);
    const ng: usize = @intCast(ngram_size);
    for (0..count) |rel_t| {
        const abs_t = start_pos + rel_t;
        ctx_toks[0] = @intCast(history[abs_t]);
        var crossed = false;
        var shift: usize = 1;
        while (shift < ng) : (shift += 1) {
            if (crossed or abs_t < shift) {
                ctx_toks[shift] = @intCast(eos_token_id);
                if (abs_t < shift) crossed = true;
            } else {
                const prev_tok = history[abs_t - shift];
                if (prev_tok == eos_token_id) crossed = true;
                ctx_toks[shift] = @intCast(prev_tok);
            }
        }
        const base = rel_t * total_heads;
        for (0..total_heads) |g| {
            const order: usize = (g / hpn) + 2;
            var mixed: i64 = ctx_toks[0] *% multipliers[0];
            var k: usize = 1;
            while (k < order) : (k += 1) {
                mixed ^= ctx_toks[k] *% multipliers[k];
            }
            const sz = head_vocab_sizes[g];
            var rem = @rem(mixed, sz);
            if (rem < 0) rem += sz;
            out_row_ids[base + g] = @intCast(rem + head_offsets[g]);
        }
    }
}

pub const EngramCache = struct {
    allocator: std.mem.Allocator,
    tokens: usize,
    num_heads: usize,
    head_dim: usize,
    num_rows: usize,
    row_ids: []u32, // [tokens, num_heads]
    head_weights: ?[]f32, // [num_heads]
    table: ?[]f32, // retained only when head_weights is present

    pub fn deinit(self: *EngramCache) void {
        self.allocator.free(self.row_ids);
        freeOptF32(self.allocator, self.head_weights);
        freeOptF32(self.allocator, self.table);
        self.* = undefined;
    }
};

pub const EngramForward = struct {
    out: []f32, // [tokens, head_dim]
    cache: EngramCache,

    pub fn deinit(self: *EngramForward) void {
        self.cache.allocator.free(self.out);
        self.cache.deinit();
        self.* = undefined;
    }
};

pub const EngramGrads = struct {
    allocator: std.mem.Allocator,
    grad_table: []f32, // [num_rows, head_dim]
    grad_head_weights: ?[]f32, // [num_heads]

    pub fn deinit(self: *EngramGrads) void {
        self.allocator.free(self.grad_table);
        freeOptF32(self.allocator, self.grad_head_weights);
        self.* = undefined;
    }
};

/// Engram multi-head embedding gather with optional per-head weights and sum across heads:
///   out[t, d] = sum_h hw[h] * table[row_ids[t, h], d].
pub fn engramGatherForward(
    allocator: std.mem.Allocator,
    table: []const f32,
    row_ids: []const u32,
    head_weights: ?[]const f32,
    tokens: usize,
    num_heads: usize,
    head_dim: usize,
    num_rows: usize,
) !EngramForward {
    if (num_heads == 0 or head_dim == 0) return error.InvalidShape;
    if (row_ids.len != tokens * num_heads) return error.InvalidShape;
    if (table.len != num_rows * head_dim) return error.InvalidShape;
    if (head_weights) |hw| {
        if (hw.len != num_heads) return error.InvalidShape;
    }
    for (row_ids) |rid| {
        if (rid >= num_rows) return error.InvalidRowIndex;
    }
    const out = try allocator.alloc(f32, tokens * head_dim);
    errdefer allocator.free(out);
    @memset(out, 0.0);
    for (0..tokens) |t| {
        for (0..head_dim) |d| {
            var acc: f64 = 0.0;
            for (0..num_heads) |h| {
                const rid = @as(usize, row_ids[t * num_heads + h]);
                const scale: f64 = if (head_weights) |hw| toF64(hw[h]) else 1.0;
                acc += scale * toF64(table[rid * head_dim + d]);
            }
            out[t * head_dim + d] = toF32(acc);
        }
    }
    const ids_copy = try allocator.alloc(u32, row_ids.len);
    errdefer allocator.free(ids_copy);
    @memcpy(ids_copy, row_ids);
    const hw_copy: ?[]f32 = if (head_weights) |hw| try copyF32(allocator, hw) else null;
    errdefer freeOptF32(allocator, hw_copy);
    const table_copy: ?[]f32 = if (head_weights != null) try copyF32(allocator, table) else null;
    errdefer freeOptF32(allocator, table_copy);
    return .{
        .out = out,
        .cache = .{
            .allocator = allocator,
            .tokens = tokens,
            .num_heads = num_heads,
            .head_dim = head_dim,
            .num_rows = num_rows,
            .row_ids = ids_copy,
            .head_weights = hw_copy,
            .table = table_copy,
        },
    };
}

pub fn engramGatherBackward(
    allocator: std.mem.Allocator,
    cache: *const EngramCache,
    grad_out: []const f32,
) !EngramGrads {
    if (grad_out.len != cache.tokens * cache.head_dim) return error.InvalidShape;
    const grad_table = try allocator.alloc(f32, cache.num_rows * cache.head_dim);
    errdefer allocator.free(grad_table);
    @memset(grad_table, 0.0);
    var grad_hw: ?[]f32 = null;
    if (cache.head_weights != null) {
        const g = try allocator.alloc(f32, cache.num_heads);
        @memset(g, 0.0);
        grad_hw = g;
    }
    errdefer freeOptF32(allocator, grad_hw);
    var grad_hw64: ?[]f64 = null;
    if (cache.head_weights != null) {
        grad_hw64 = try allocator.alloc(f64, cache.num_heads);
        @memset(grad_hw64.?, 0.0);
    }
    defer freeOptF64(allocator, grad_hw64);

    for (0..cache.tokens) |t| {
        const grow = grad_out[t * cache.head_dim .. (t + 1) * cache.head_dim];
        for (0..cache.num_heads) |h| {
            const rid = @as(usize, cache.row_ids[t * cache.num_heads + h]);
            const scale: f64 = if (cache.head_weights) |hw| toF64(hw[h]) else 1.0;
            const dst = grad_table[rid * cache.head_dim .. (rid + 1) * cache.head_dim];
            if (cache.head_weights != null) {
                const table = cache.table.?;
                const trow = table[rid * cache.head_dim .. (rid + 1) * cache.head_dim];
                var hw_acc: f64 = 0.0;
                for (0..cache.head_dim) |d| {
                    const g = toF64(grow[d]);
                    dst[d] += toF32(g * scale);
                    hw_acc += g * toF64(trow[d]);
                }
                grad_hw64.?[h] += hw_acc;
            } else {
                for (0..cache.head_dim) |d| dst[d] += grow[d];
            }
        }
    }
    if (grad_hw) |g| {
        for (0..cache.num_heads) |h| g[h] = toF32(grad_hw64.?[h]);
    }
    return .{
        .allocator = allocator,
        .grad_table = grad_table,
        .grad_head_weights = grad_hw,
    };
}

fn freeOptF64(allocator: std.mem.Allocator, opt: ?[]f64) void {
    if (opt) |s| allocator.free(s);
}

// ---------------------------------------------------------------------------
// MoE routing (softmax top-k with tie-break by smaller expert index)
// ---------------------------------------------------------------------------

pub const MoeRouteOptions = struct {
    tokens: usize,
    num_experts: usize,
    top_k: usize,
    norm_topk_prob: bool = true,
    route_scale: f32 = 1.0,
};

pub const MoeRouteCache = struct {
    allocator: std.mem.Allocator,
    tokens: usize,
    num_experts: usize,
    top_k: usize,
    norm_topk_prob: bool,
    route_scale: f32,
    probs: []f32, // [tokens, num_experts]
    ids: []u32, // [tokens, top_k]

    pub fn deinit(self: *MoeRouteCache) void {
        self.allocator.free(self.probs);
        self.allocator.free(self.ids);
        self.* = undefined;
    }
};

pub const MoeRouteForward = struct {
    ids: []u32,
    weights: []f32,
    cache: MoeRouteCache,

    pub fn deinit(self: *MoeRouteForward) void {
        self.cache.allocator.free(self.ids);
        self.cache.allocator.free(self.weights);
        self.cache.deinit();
        self.* = undefined;
    }
};

pub const MoeRouteGrads = struct {
    allocator: std.mem.Allocator,
    grad_logits: []f32,

    pub fn deinit(self: *MoeRouteGrads) void {
        self.allocator.free(self.grad_logits);
        self.* = undefined;
    }
};

pub fn moeRouteForward(
    allocator: std.mem.Allocator,
    logits: []const f32,
    opts: MoeRouteOptions,
) !MoeRouteForward {
    if (opts.num_experts == 0 or opts.top_k == 0 or opts.top_k > opts.num_experts) return error.InvalidShape;
    if (logits.len != opts.tokens * opts.num_experts) return error.InvalidShape;
    const tokens = opts.tokens;
    const ne = opts.num_experts;
    const k = opts.top_k;

    const probs = try allocator.alloc(f32, tokens * ne);
    errdefer allocator.free(probs);
    const ids_out = try allocator.alloc(u32, tokens * k);
    errdefer allocator.free(ids_out);
    const ids_cache = try allocator.alloc(u32, tokens * k);
    errdefer allocator.free(ids_cache);
    const weights = try allocator.alloc(f32, tokens * k);
    errdefer allocator.free(weights);
    const used = try allocator.alloc(bool, ne);
    defer allocator.free(used);

    for (0..tokens) |t| {
        const row = logits[t * ne .. (t + 1) * ne];
        var max_l: f32 = -std.math.inf(f32);
        for (row) |v| {
            if (v > max_l) max_l = v;
        }
        var sum_e: f64 = 0.0;
        for (row, 0..) |v, e| {
            const ex = @exp(toF64(v) - toF64(max_l));
            probs[t * ne + e] = toF32(ex);
            sum_e += ex;
        }
        const inv_sum = if (sum_e > 0.0) 1.0 / sum_e else 0.0;
        for (0..ne) |e| probs[t * ne + e] = toF32(toF64(probs[t * ne + e]) * inv_sum);

        // Select top_k over softmax probabilities, tie-break smaller expert index.
        @memset(used, false);
        for (0..k) |ki| {
            var best_p: f32 = -std.math.inf(f32);
            var best_e: usize = ne;
            for (0..ne) |e| {
                if (used[e]) continue;
                const p = probs[t * ne + e];
                if (p > best_p or (p == best_p and e < best_e)) {
                    best_p = p;
                    best_e = e;
                }
            }
            used[best_e] = true;
            ids_out[t * k + ki] = @intCast(best_e);
            ids_cache[t * k + ki] = @intCast(best_e);
        }

        if (opts.norm_topk_prob) {
            var sum_sel: f64 = 0.0;
            for (0..k) |ki| sum_sel += toF64(probs[t * ne + @as(usize, ids_out[t * k + ki])]);
            for (0..k) |ki| {
                const p = toF64(probs[t * ne + @as(usize, ids_out[t * k + ki])]);
                weights[t * k + ki] = if (sum_sel > 0.0)
                    toF32(toF64(opts.route_scale) * p / sum_sel)
                else
                    0.0;
            }
        } else {
            for (0..k) |ki| {
                const p = toF64(probs[t * ne + @as(usize, ids_out[t * k + ki])]);
                weights[t * k + ki] = toF32(toF64(opts.route_scale) * p);
            }
        }
    }

    return .{
        .ids = ids_out,
        .weights = weights,
        .cache = .{
            .allocator = allocator,
            .tokens = tokens,
            .num_experts = ne,
            .top_k = k,
            .norm_topk_prob = opts.norm_topk_prob,
            .route_scale = opts.route_scale,
            .probs = probs,
            .ids = ids_cache,
        },
    };
}

/// Differentiable through the softmax probabilities / top-k weights; the
/// discrete expert selection is treated as locally constant.
pub fn moeRouteBackward(
    allocator: std.mem.Allocator,
    cache: *const MoeRouteCache,
    grad_weights: []const f32,
) !MoeRouteGrads {
    const tokens = cache.tokens;
    const ne = cache.num_experts;
    const k = cache.top_k;
    if (grad_weights.len != tokens * k) return error.InvalidShape;
    const grad_logits = try allocator.alloc(f32, tokens * ne);
    const dp = try allocator.alloc(f64, k);
    defer allocator.free(dp);

    for (0..tokens) |t| {
        const prow = cache.probs[t * ne .. (t + 1) * ne];
        const ids = cache.ids[t * k .. (t + 1) * k];
        const gw = grad_weights[t * k .. (t + 1) * k];
        if (cache.norm_topk_prob) {
            var sum_sel: f64 = 0.0;
            var gs: f64 = 0.0;
            for (0..k) |ki| {
                const p = toF64(prow[@as(usize, ids[ki])]);
                sum_sel += p;
                gs += toF64(gw[ki]) * p;
            }
            for (0..k) |ki| {
                const g = toF64(gw[ki]);
                dp[ki] = if (sum_sel > 0.0)
                    toF64(cache.route_scale) * (g / sum_sel - gs / (sum_sel * sum_sel))
                else
                    0.0;
            }
        } else {
            for (0..k) |ki| dp[ki] = toF64(cache.route_scale) * toF64(gw[ki]);
        }
        var dot: f64 = 0.0;
        for (0..k) |ki| {
            const p = toF64(prow[@as(usize, ids[ki])]);
            dot += p * dp[ki];
        }
        for (0..ne) |e| {
            grad_logits[t * ne + e] = toF32(-toF64(prow[e]) * dot);
        }
        for (0..k) |ki| {
            const e = @as(usize, ids[ki]);
            const p = toF64(prow[e]);
            grad_logits[t * ne + e] = toF32(p * (dp[ki] - dot));
        }
    }
    return .{ .allocator = allocator, .grad_logits = grad_logits };
}

// ---------------------------------------------------------------------------
// MoE expert combine (routed weights + optional shared expert with sigmoid gate)
// ---------------------------------------------------------------------------

pub const MoeCombineCache = struct {
    allocator: std.mem.Allocator,
    tokens: usize,
    top_k: usize,
    hidden: usize,
    has_shared: bool,
    routed_outs: []f32, // [tokens, top_k, hidden]
    weights: []f32, // [tokens, top_k]
    x: ?[]f32, // [tokens, hidden]
    shared_gate_w: ?[]f32, // [hidden]
    shared_out: ?[]f32, // [tokens, hidden]
    shared_gate: ?[]f32, // [tokens]

    pub fn deinit(self: *MoeCombineCache) void {
        self.allocator.free(self.routed_outs);
        self.allocator.free(self.weights);
        freeOptF32(self.allocator, self.x);
        freeOptF32(self.allocator, self.shared_gate_w);
        freeOptF32(self.allocator, self.shared_out);
        freeOptF32(self.allocator, self.shared_gate);
        self.* = undefined;
    }
};

pub const MoeCombineForward = struct {
    out: []f32, // [tokens, hidden]
    cache: MoeCombineCache,

    pub fn deinit(self: *MoeCombineForward) void {
        self.cache.allocator.free(self.out);
        self.cache.deinit();
        self.* = undefined;
    }
};

pub const MoeCombineGrads = struct {
    allocator: std.mem.Allocator,
    grad_routed_outs: []f32, // [tokens, top_k, hidden]
    grad_weights: []f32, // [tokens, top_k]
    grad_shared_out: ?[]f32, // [tokens, hidden]
    grad_shared_gate_w: ?[]f32, // [hidden]
    grad_x: ?[]f32, // [tokens, hidden] through shared gate

    pub fn deinit(self: *MoeCombineGrads) void {
        self.allocator.free(self.grad_routed_outs);
        self.allocator.free(self.grad_weights);
        freeOptF32(self.allocator, self.grad_shared_out);
        freeOptF32(self.allocator, self.grad_shared_gate_w);
        freeOptF32(self.allocator, self.grad_x);
        self.* = undefined;
    }
};

pub fn moeCombineForward(
    allocator: std.mem.Allocator,
    routed_outs: []const f32,
    weights: []const f32,
    x: ?[]const f32,
    shared_gate_w: ?[]const f32,
    shared_out: ?[]const f32,
    tokens: usize,
    top_k: usize,
    hidden: usize,
) !MoeCombineForward {
    if (top_k == 0 or hidden == 0) return error.InvalidShape;
    if (routed_outs.len != tokens * top_k * hidden) return error.InvalidShape;
    if (weights.len != tokens * top_k) return error.InvalidShape;
    const has_shared = shared_gate_w != null;
    if (has_shared) {
        if (shared_out == null or x == null) return error.InvalidShape;
        if (shared_gate_w.?.len != hidden) return error.InvalidShape;
        if (shared_out.?.len != tokens * hidden) return error.InvalidShape;
        if (x.?.len != tokens * hidden) return error.InvalidShape;
    } else if (shared_out != null or x != null) {
        return error.InvalidShape;
    }

    const out = try allocator.alloc(f32, tokens * hidden);
    errdefer allocator.free(out);
    const routed_copy = try copyF32(allocator, routed_outs);
    errdefer allocator.free(routed_copy);
    const weights_copy = try copyF32(allocator, weights);
    errdefer allocator.free(weights_copy);
    const x_copy: ?[]f32 = if (has_shared) try copyF32(allocator, x.?) else null;
    errdefer freeOptF32(allocator, x_copy);
    const sgw_copy: ?[]f32 = if (has_shared) try copyF32(allocator, shared_gate_w.?) else null;
    errdefer freeOptF32(allocator, sgw_copy);
    const sout_copy: ?[]f32 = if (has_shared) try copyF32(allocator, shared_out.?) else null;
    errdefer freeOptF32(allocator, sout_copy);
    const sgate: ?[]f32 = if (has_shared) try allocator.alloc(f32, tokens) else null;
    errdefer freeOptF32(allocator, sgate);

    if (has_shared) {
        for (0..tokens) |t| {
            var dot: f64 = 0.0;
            for (0..hidden) |d| {
                dot += toF64(x.?[t * hidden + d]) * toF64(shared_gate_w.?[d]);
            }
            sgate.?[t] = toF32(sigmoidF64(dot));
        }
    }

    for (0..tokens) |t| {
        for (0..hidden) |d| {
            var acc: f64 = 0.0;
            for (0..top_k) |k| {
                const w = toF64(weights[t * top_k + k]);
                acc += w * toF64(routed_outs[(t * top_k + k) * hidden + d]);
            }
            if (has_shared) {
                acc += toF64(sgate.?[t]) * toF64(shared_out.?[t * hidden + d]);
            }
            out[t * hidden + d] = toF32(acc);
        }
    }

    return .{
        .out = out,
        .cache = .{
            .allocator = allocator,
            .tokens = tokens,
            .top_k = top_k,
            .hidden = hidden,
            .has_shared = has_shared,
            .routed_outs = routed_copy,
            .weights = weights_copy,
            .x = x_copy,
            .shared_gate_w = sgw_copy,
            .shared_out = sout_copy,
            .shared_gate = sgate,
        },
    };
}

pub fn moeCombineBackward(
    allocator: std.mem.Allocator,
    cache: *const MoeCombineCache,
    grad_out: []const f32,
) !MoeCombineGrads {
    const tokens = cache.tokens;
    const top_k = cache.top_k;
    const hidden = cache.hidden;
    if (grad_out.len != tokens * hidden) return error.InvalidShape;

    const grad_routed = try allocator.alloc(f32, cache.routed_outs.len);
    errdefer allocator.free(grad_routed);
    const grad_weights = try allocator.alloc(f32, tokens * top_k);
    errdefer allocator.free(grad_weights);
    var grad_shared_out: ?[]f32 = null;
    errdefer freeOptF32(allocator, grad_shared_out);
    var grad_sgw: ?[]f32 = null;
    errdefer freeOptF32(allocator, grad_sgw);
    var grad_x: ?[]f32 = null;
    errdefer freeOptF32(allocator, grad_x);

    if (cache.has_shared) {
        grad_shared_out = try allocator.alloc(f32, tokens * hidden);
        grad_sgw = try allocator.alloc(f32, hidden);
        @memset(grad_sgw.?, 0.0);
        grad_x = try allocator.alloc(f32, tokens * hidden);
        @memset(grad_x.?, 0.0);
    }
    const grad_sgw64 = if (cache.has_shared) try allocator.alloc(f64, hidden) else null;
    defer freeOptF64(allocator, grad_sgw64);
    if (grad_sgw64) |g| @memset(g, 0.0);

    for (0..tokens) |t| {
        const gout = grad_out[t * hidden .. (t + 1) * hidden];
        for (0..top_k) |k| {
            const w = toF64(cache.weights[t * top_k + k]);
            var gw_acc: f64 = 0.0;
            for (0..hidden) |d| {
                const go = toF64(gout[d]);
                grad_routed[(t * top_k + k) * hidden + d] = toF32(go * w);
                gw_acc += go * toF64(cache.routed_outs[(t * top_k + k) * hidden + d]);
            }
            grad_weights[t * top_k + k] = toF32(gw_acc);
        }
        if (cache.has_shared) {
            const sg = toF64(cache.shared_gate.?[t]);
            const gso = cache.shared_out.?;
            const gx = cache.x.?;
            var dgate: f64 = 0.0;
            for (0..hidden) |d| {
                const go = toF64(gout[d]);
                grad_shared_out.?[t * hidden + d] = toF32(go * sg);
                dgate += go * toF64(gso[t * hidden + d]) * sg * (1.0 - sg);
            }
            for (0..hidden) |d| {
                grad_x.?[t * hidden + d] = toF32(dgate * toF64(cache.shared_gate_w.?[d]));
                grad_sgw64.?[d] += dgate * toF64(gx[t * hidden + d]);
            }
        }
    }
    if (grad_sgw) |g| {
        for (0..hidden) |d| g[d] = toF32(grad_sgw64.?[d]);
    }
    return .{
        .allocator = allocator,
        .grad_routed_outs = grad_routed,
        .grad_weights = grad_weights,
        .grad_shared_out = grad_shared_out,
        .grad_shared_gate_w = grad_sgw,
        .grad_x = grad_x,
    };
}

// ---------------------------------------------------------------------------
// SwiGLU expert MLP (no norm) and full routed MoE block
// ---------------------------------------------------------------------------

pub const SwiGluExpertCache = struct {
    allocator: std.mem.Allocator,
    tokens: usize,
    hidden: usize,
    inter: usize,
    gate_lin: LinearForward,
    up_lin: LinearForward,
    act: SwiGluForward,
    down_lin: LinearForward,

    pub fn deinit(self: *SwiGluExpertCache) void {
        self.gate_lin.deinit();
        self.up_lin.deinit();
        self.act.deinit();
        self.down_lin.deinit();
        self.* = undefined;
    }
};

pub const SwiGluExpertForward = struct {
    out: []f32, // aliases cache.down_lin.out
    cache: SwiGluExpertCache,

    pub fn deinit(self: *SwiGluExpertForward) void {
        self.cache.deinit();
        self.* = undefined;
    }
};

pub const SwiGluExpertGrads = struct {
    allocator: std.mem.Allocator,
    grad_x: []f32,
    grad_w_gate: []f32,
    grad_w_up: []f32,
    grad_w_down: []f32,

    pub fn deinit(self: *SwiGluExpertGrads) void {
        self.allocator.free(self.grad_x);
        self.allocator.free(self.grad_w_gate);
        self.allocator.free(self.grad_w_up);
        self.allocator.free(self.grad_w_down);
        self.* = undefined;
    }
};

/// out = w_down(silu(w_gate x) * w_up x), weights [out, in].
pub fn swiGluExpertForward(
    allocator: std.mem.Allocator,
    x: []const f32,
    w_gate: []const f32,
    w_up: []const f32,
    w_down: []const f32,
    tokens: usize,
    hidden: usize,
    inter: usize,
) !SwiGluExpertForward {
    if (x.len != tokens * hidden) return error.InvalidShape;
    if (w_gate.len != inter * hidden or w_up.len != inter * hidden or w_down.len != hidden * inter) {
        return error.InvalidShape;
    }
    var gate_lin = try linearForward(allocator, x, w_gate, null, tokens, hidden, inter);
    errdefer gate_lin.deinit();
    var up_lin = try linearForward(allocator, x, w_up, null, tokens, hidden, inter);
    errdefer up_lin.deinit();
    var act = try swigluForward(allocator, gate_lin.out, up_lin.out);
    errdefer act.deinit();
    var down_lin = try linearForward(allocator, act.out, w_down, null, tokens, inter, hidden);
    errdefer down_lin.deinit();
    return .{
        .out = down_lin.out,
        .cache = .{
            .allocator = allocator,
            .tokens = tokens,
            .hidden = hidden,
            .inter = inter,
            .gate_lin = gate_lin,
            .up_lin = up_lin,
            .act = act,
            .down_lin = down_lin,
        },
    };
}

pub fn swiGluExpertBackward(
    allocator: std.mem.Allocator,
    cache: *const SwiGluExpertCache,
    grad_out: []const f32,
) !SwiGluExpertGrads {
    if (grad_out.len != cache.tokens * cache.hidden) return error.InvalidShape;
    var down_bw = try linearBackward(allocator, &cache.down_lin.cache, grad_out);
    defer down_bw.deinit();
    var act_bw = try swigluBackward(allocator, &cache.act.cache, down_bw.grad_x);
    defer act_bw.deinit();
    var gate_bw = try linearBackward(allocator, &cache.gate_lin.cache, act_bw.grad_gate);
    defer gate_bw.deinit();
    var up_bw = try linearBackward(allocator, &cache.up_lin.cache, act_bw.grad_up);
    defer up_bw.deinit();

    const grad_x = try allocator.alloc(f32, cache.tokens * cache.hidden);
    errdefer allocator.free(grad_x);
    for (grad_x, gate_bw.grad_x, up_bw.grad_x) |*dst, a, b| {
        dst.* = toF32(toF64(a) + toF64(b));
    }
    const gw_gate = try copyF32(allocator, gate_bw.grad_w);
    errdefer allocator.free(gw_gate);
    const gw_up = try copyF32(allocator, up_bw.grad_w);
    errdefer allocator.free(gw_up);
    const gw_down = try copyF32(allocator, down_bw.grad_w);
    errdefer allocator.free(gw_down);
    return .{
        .allocator = allocator,
        .grad_x = grad_x,
        .grad_w_gate = gw_gate,
        .grad_w_up = gw_up,
        .grad_w_down = gw_down,
    };
}

pub const MoeExpertWeights = struct {
    w_gate: []const f32, // [inter, hidden]
    w_up: []const f32, // [inter, hidden]
    w_down: []const f32, // [hidden, inter]
};

pub const MoeBlockOptions = struct {
    tokens: usize,
    hidden: usize,
    inter: usize,
    num_experts: usize,
    top_k: usize,
    norm_topk_prob: bool = true,
    route_scale: f32 = 1.0,
};

pub const MoeBlockCache = struct {
    allocator: std.mem.Allocator,
    opts: MoeBlockOptions,
    x: []f32,
    router_lin: LinearForward,
    route: MoeRouteForward,
    expert_fwds: []SwiGluExpertForward, // [tokens, top_k]
    combine: MoeCombineForward,

    pub fn deinit(self: *MoeBlockCache) void {
        self.allocator.free(self.x);
        self.router_lin.deinit();
        self.route.deinit();
        for (self.expert_fwds) |*ef| ef.deinit();
        self.allocator.free(self.expert_fwds);
        self.combine.deinit();
        self.* = undefined;
    }
};

pub const MoeBlockForward = struct {
    out: []f32, // aliases cache.combine.out
    cache: MoeBlockCache,

    pub fn deinit(self: *MoeBlockForward) void {
        self.cache.deinit();
        self.* = undefined;
    }
};

pub const MoeExpertGrads = struct {
    w_gate: []f32,
    w_up: []f32,
    w_down: []f32,
};

pub const MoeBlockGrads = struct {
    allocator: std.mem.Allocator,
    grad_x: []f32,
    grad_router_w: []f32,
    expert_grads: []MoeExpertGrads,

    pub fn deinit(self: *MoeBlockGrads) void {
        self.allocator.free(self.grad_x);
        self.allocator.free(self.grad_router_w);
        for (self.expert_grads) |*eg| {
            self.allocator.free(eg.w_gate);
            self.allocator.free(eg.w_up);
            self.allocator.free(eg.w_down);
        }
        self.allocator.free(self.expert_grads);
        self.* = undefined;
    }
};

/// Routed MoE block: logits = x W_router^T; top-k softmax weights; each token
/// dispatches each selected expert SwiGLU on x[t]; out = sum_k w_k * expert_k(x).
pub fn moeBlockForward(
    allocator: std.mem.Allocator,
    x: []const f32,
    router_w: []const f32,
    experts: []const MoeExpertWeights,
    opts: MoeBlockOptions,
) !MoeBlockForward {
    if (opts.num_experts == 0 or experts.len != opts.num_experts) return error.InvalidShape;
    if (opts.hidden == 0 or opts.inter == 0) return error.InvalidShape;
    if (x.len != opts.tokens * opts.hidden) return error.InvalidShape;
    if (router_w.len != opts.num_experts * opts.hidden) return error.InvalidShape;
    for (experts) |ew| {
        if (ew.w_gate.len != opts.inter * opts.hidden or
            ew.w_up.len != opts.inter * opts.hidden or
            ew.w_down.len != opts.hidden * opts.inter)
        {
            return error.InvalidShape;
        }
    }

    const x_copy = try copyF32(allocator, x);
    errdefer allocator.free(x_copy);
    var router_lin = try linearForward(allocator, x, router_w, null, opts.tokens, opts.hidden, opts.num_experts);
    errdefer router_lin.deinit();
    var route = try moeRouteForward(allocator, router_lin.out, .{
        .tokens = opts.tokens,
        .num_experts = opts.num_experts,
        .top_k = opts.top_k,
        .norm_topk_prob = opts.norm_topk_prob,
        .route_scale = opts.route_scale,
    });
    errdefer route.deinit();

    const pairs = opts.tokens * opts.top_k;
    const expert_fwds = try allocator.alloc(SwiGluExpertForward, pairs);
    var built: usize = 0;
    errdefer {
        for (expert_fwds[0..built]) |*ef| ef.deinit();
        allocator.free(expert_fwds);
    }
    const routed_outs = try allocator.alloc(f32, pairs * opts.hidden);
    errdefer allocator.free(routed_outs);

    for (0..opts.tokens) |t| {
        const xrow = x_copy[t * opts.hidden .. (t + 1) * opts.hidden];
        for (0..opts.top_k) |ki| {
            const idx = t * opts.top_k + ki;
            const e = @as(usize, route.ids[idx]);
            const ew = experts[e];
            const ef = try swiGluExpertForward(
                allocator,
                xrow,
                ew.w_gate,
                ew.w_up,
                ew.w_down,
                1,
                opts.hidden,
                opts.inter,
            );
            expert_fwds[idx] = ef;
            built += 1;
            @memcpy(routed_outs[idx * opts.hidden .. (idx + 1) * opts.hidden], ef.out);
        }
    }

    var combine = try moeCombineForward(
        allocator,
        routed_outs,
        route.weights,
        null,
        null,
        null,
        opts.tokens,
        opts.top_k,
        opts.hidden,
    );
    errdefer combine.deinit();
    allocator.free(routed_outs);

    return .{
        .out = combine.out,
        .cache = .{
            .allocator = allocator,
            .opts = opts,
            .x = x_copy,
            .router_lin = router_lin,
            .route = route,
            .expert_fwds = expert_fwds,
            .combine = combine,
        },
    };
}

pub fn moeBlockBackward(
    allocator: std.mem.Allocator,
    cache: *const MoeBlockCache,
    grad_out: []const f32,
) !MoeBlockGrads {
    const opts = cache.opts;
    if (grad_out.len != opts.tokens * opts.hidden) return error.InvalidShape;

    var combine_bw = try moeCombineBackward(allocator, &cache.combine.cache, grad_out);
    defer combine_bw.deinit();
    var route_bw = try moeRouteBackward(allocator, &cache.route.cache, combine_bw.grad_weights);
    defer route_bw.deinit();
    var router_bw = try linearBackward(allocator, &cache.router_lin.cache, route_bw.grad_logits);
    defer router_bw.deinit();

    const grad_x = try allocator.alloc(f32, opts.tokens * opts.hidden);
    errdefer allocator.free(grad_x);
    @memcpy(grad_x, router_bw.grad_x);

    const grad_router_w = try copyF32(allocator, router_bw.grad_w);
    errdefer allocator.free(grad_router_w);

    const expert_grads = try allocator.alloc(MoeExpertGrads, opts.num_experts);
    var eg_built: usize = 0;
    errdefer {
        for (expert_grads[0..eg_built]) |*eg| {
            allocator.free(eg.w_gate);
            allocator.free(eg.w_up);
            allocator.free(eg.w_down);
        }
        allocator.free(expert_grads);
    }
    for (0..opts.num_experts) |e| {
        const wg = try allocator.alloc(f32, opts.inter * opts.hidden);
        const wu = allocator.alloc(f32, opts.inter * opts.hidden) catch |err| {
            allocator.free(wg);
            return err;
        };
        const wd = allocator.alloc(f32, opts.hidden * opts.inter) catch |err| {
            allocator.free(wg);
            allocator.free(wu);
            return err;
        };
        @memset(wg, 0.0);
        @memset(wu, 0.0);
        @memset(wd, 0.0);
        expert_grads[e] = .{ .w_gate = wg, .w_up = wu, .w_down = wd };
        eg_built += 1;
    }

    for (0..opts.tokens) |t| {
        const gxrow = grad_x[t * opts.hidden .. (t + 1) * opts.hidden];
        for (0..opts.top_k) |ki| {
            const idx = t * opts.top_k + ki;
            const e = @as(usize, cache.route.ids[idx]);
            const grad_pair = combine_bw.grad_routed_outs[idx * opts.hidden .. (idx + 1) * opts.hidden];
            var pair_bw = try swiGluExpertBackward(allocator, &cache.expert_fwds[idx].cache, grad_pair);
            defer pair_bw.deinit();
            for (gxrow, pair_bw.grad_x) |*dst, src| dst.* = toF32(toF64(dst.*) + toF64(src));
            const eg = &expert_grads[e];
            for (eg.w_gate, pair_bw.grad_w_gate) |*dst, src| dst.* = toF32(toF64(dst.*) + toF64(src));
            for (eg.w_up, pair_bw.grad_w_up) |*dst, src| dst.* = toF32(toF64(dst.*) + toF64(src));
            for (eg.w_down, pair_bw.grad_w_down) |*dst, src| dst.* = toF32(toF64(dst.*) + toF64(src));
        }
    }

    return .{
        .allocator = allocator,
        .grad_x = grad_x,
        .grad_router_w = grad_router_w,
        .expert_grads = expert_grads,
    };
}

// ---------------------------------------------------------------------------
// QKV projection composite
// ---------------------------------------------------------------------------

pub const QkvOptions = struct {
    tokens: usize,
    hidden: usize,
    n_q: usize,
    n_kv: usize,
    head_dim: usize,
};

pub const QkvWeights = struct {
    q_w: []const f32, // [n_q * head_dim, hidden]
    k_w: []const f32, // [n_kv * head_dim, hidden]
    v_w: []const f32, // [n_kv * head_dim, hidden]
    gate_w: ?[]const f32 = null, // [n_q, hidden]
};

pub const QkvCache = struct {
    allocator: std.mem.Allocator,
    tokens: usize,
    hidden: usize,
    n_q: usize,
    n_kv: usize,
    head_dim: usize,
    has_gate: bool,
    q_lin: LinearForward,
    k_lin: LinearForward,
    v_lin: LinearForward,
    gate_lin: ?LinearForward,

    pub fn deinit(self: *QkvCache) void {
        self.q_lin.deinit();
        self.k_lin.deinit();
        self.v_lin.deinit();
        if (self.gate_lin) |*g| g.deinit();
        self.* = undefined;
    }
};

pub const QkvForward = struct {
    q: []f32, // aliases cache.q_lin.out
    k: []f32, // aliases cache.k_lin.out
    v: []f32, // aliases cache.v_lin.out
    gate: ?[]f32, // aliases cache.gate_lin.?.out
    cache: QkvCache,

    pub fn deinit(self: *QkvForward) void {
        self.cache.deinit();
        self.* = undefined;
    }
};

pub const QkvGrads = struct {
    allocator: std.mem.Allocator,
    grad_x: []f32,
    grad_q_w: []f32,
    grad_k_w: []f32,
    grad_v_w: []f32,
    grad_gate_w: ?[]f32,

    pub fn deinit(self: *QkvGrads) void {
        self.allocator.free(self.grad_x);
        self.allocator.free(self.grad_q_w);
        self.allocator.free(self.grad_k_w);
        self.allocator.free(self.grad_v_w);
        freeOptF32(self.allocator, self.grad_gate_w);
        self.* = undefined;
    }
};

pub fn qkvProjectForward(
    allocator: std.mem.Allocator,
    x: []const f32,
    weights: QkvWeights,
    opts: QkvOptions,
) !QkvForward {
    if (opts.head_dim == 0 or opts.hidden == 0 or opts.n_q == 0 or opts.n_kv == 0) return error.InvalidShape;
    if (x.len != opts.tokens * opts.hidden) return error.InvalidShape;
    const q_out = opts.n_q * opts.head_dim;
    const kv_out = opts.n_kv * opts.head_dim;
    if (weights.q_w.len != q_out * opts.hidden) return error.InvalidShape;
    if (weights.k_w.len != kv_out * opts.hidden or weights.v_w.len != kv_out * opts.hidden) return error.InvalidShape;
    if (weights.gate_w) |gw| {
        if (gw.len != opts.n_q * opts.hidden) return error.InvalidShape;
    }

    var q_lin = try linearForward(allocator, x, weights.q_w, null, opts.tokens, opts.hidden, q_out);
    errdefer q_lin.deinit();
    var k_lin = try linearForward(allocator, x, weights.k_w, null, opts.tokens, opts.hidden, kv_out);
    errdefer k_lin.deinit();
    var v_lin = try linearForward(allocator, x, weights.v_w, null, opts.tokens, opts.hidden, kv_out);
    errdefer v_lin.deinit();
    var gate_lin: ?LinearForward = null;
    if (weights.gate_w) |gw| {
        gate_lin = try linearForward(allocator, x, gw, null, opts.tokens, opts.hidden, opts.n_q);
    }
    errdefer if (gate_lin) |*g| g.deinit();

    return .{
        .q = q_lin.out,
        .k = k_lin.out,
        .v = v_lin.out,
        .gate = if (gate_lin) |g| g.out else null,
        .cache = .{
            .allocator = allocator,
            .tokens = opts.tokens,
            .hidden = opts.hidden,
            .n_q = opts.n_q,
            .n_kv = opts.n_kv,
            .head_dim = opts.head_dim,
            .has_gate = gate_lin != null,
            .q_lin = q_lin,
            .k_lin = k_lin,
            .v_lin = v_lin,
            .gate_lin = gate_lin,
        },
    };
}

pub fn qkvProjectBackward(
    allocator: std.mem.Allocator,
    cache: *const QkvCache,
    grad_q: []const f32,
    grad_k: []const f32,
    grad_v: []const f32,
    grad_gate: ?[]const f32,
) !QkvGrads {
    const q_out = cache.n_q * cache.head_dim;
    const kv_out = cache.n_kv * cache.head_dim;
    if (grad_q.len != cache.tokens * q_out) return error.InvalidShape;
    if (grad_k.len != cache.tokens * kv_out or grad_v.len != cache.tokens * kv_out) return error.InvalidShape;
    if (cache.has_gate) {
        if (grad_gate == null or grad_gate.?.len != cache.tokens * cache.n_q) return error.InvalidShape;
    } else if (grad_gate != null) {
        return error.InvalidShape;
    }

    var q_bw = try linearBackward(allocator, &cache.q_lin.cache, grad_q);
    defer q_bw.deinit();
    var k_bw = try linearBackward(allocator, &cache.k_lin.cache, grad_k);
    defer k_bw.deinit();
    var v_bw = try linearBackward(allocator, &cache.v_lin.cache, grad_v);
    defer v_bw.deinit();
    var gate_bw: ?LinearGrads = null;
    if (cache.gate_lin != null) {
        gate_bw = try linearBackward(allocator, &cache.gate_lin.?.cache, grad_gate.?);
    }
    defer if (gate_bw) |*g| g.deinit();

    const grad_x = try allocator.alloc(f32, cache.tokens * cache.hidden);
    errdefer allocator.free(grad_x);
    for (grad_x, q_bw.grad_x, k_bw.grad_x, v_bw.grad_x) |*dst, a, b, c| {
        dst.* = toF32(toF64(a) + toF64(b) + toF64(c));
    }
    if (gate_bw) |g| {
        for (grad_x, g.grad_x) |*dst, gv| dst.* = toF32(toF64(dst.*) + toF64(gv));
    }

    const grad_q_w = try copyF32(allocator, q_bw.grad_w);
    errdefer allocator.free(grad_q_w);
    const grad_k_w = try copyF32(allocator, k_bw.grad_w);
    errdefer allocator.free(grad_k_w);
    const grad_v_w = try copyF32(allocator, v_bw.grad_w);
    errdefer allocator.free(grad_v_w);
    var grad_gate_w: ?[]f32 = null;
    if (gate_bw) |g| {
        grad_gate_w = try copyF32(allocator, g.grad_w);
    }
    errdefer freeOptF32(allocator, grad_gate_w);

    return .{
        .allocator = allocator,
        .grad_x = grad_x,
        .grad_q_w = grad_q_w,
        .grad_k_w = grad_k_w,
        .grad_v_w = grad_v_w,
        .grad_gate_w = grad_gate_w,
    };
}

// ---------------------------------------------------------------------------
// LFM3 attention core (per-head qk RMSNorm -> partial RoPE -> causal SDPA -> gate)
// ---------------------------------------------------------------------------

pub const Lfm3AttnCoreOptions = struct {
    tokens: usize,
    n_q: usize,
    n_kv: usize,
    head_dim: usize,
    causal: bool = true,
    window: usize = 0,
    rope_angles: usize = 0,
    rope_theta: f32 = 10_000.0,
    eps: f32 = 1e-5,
    positions: []const u32,
};

pub const Lfm3AttnCoreCache = struct {
    allocator: std.mem.Allocator,
    tokens: usize,
    n_q: usize,
    n_kv: usize,
    head_dim: usize,
    q_rms: RmsNormForward,
    k_rms: RmsNormForward,
    q_rope: RopeForward,
    k_rope: RopeForward,
    sdpa: SdpaForward,

    pub fn deinit(self: *Lfm3AttnCoreCache) void {
        self.q_rms.deinit();
        self.k_rms.deinit();
        self.q_rope.deinit();
        self.k_rope.deinit();
        self.sdpa.deinit();
        self.* = undefined;
    }
};

pub const Lfm3AttnCoreForward = struct {
    out: []f32, // aliases cache.sdpa.out [tokens, n_q, head_dim]
    cache: Lfm3AttnCoreCache,

    pub fn deinit(self: *Lfm3AttnCoreForward) void {
        self.cache.deinit();
        self.* = undefined;
    }
};

pub const Lfm3AttnCoreGrads = struct {
    allocator: std.mem.Allocator,
    grad_q_raw: []f32,
    grad_k_raw: []f32,
    grad_v: []f32,
    grad_gate: ?[]f32,
    grad_q_norm_w: []f32,
    grad_k_norm_w: []f32,

    pub fn deinit(self: *Lfm3AttnCoreGrads) void {
        self.allocator.free(self.grad_q_raw);
        self.allocator.free(self.grad_k_raw);
        self.allocator.free(self.grad_v);
        freeOptF32(self.allocator, self.grad_gate);
        self.allocator.free(self.grad_q_norm_w);
        self.allocator.free(self.grad_k_norm_w);
        self.* = undefined;
    }
};

pub fn lfm3AttnCoreForward(
    allocator: std.mem.Allocator,
    q_raw: []const f32,
    k_raw: []const f32,
    v: []const f32,
    gate: ?[]const f32,
    q_norm_w: []const f32,
    k_norm_w: []const f32,
    opts: Lfm3AttnCoreOptions,
) !Lfm3AttnCoreForward {
    if (opts.positions.len != opts.tokens) return error.InvalidShape;
    if (opts.head_dim == 0 or opts.n_q == 0 or opts.n_kv == 0) return error.InvalidShape;
    if (q_norm_w.len != opts.head_dim or k_norm_w.len != opts.head_dim) return error.InvalidShape;
    if (q_raw.len != opts.tokens * opts.n_q * opts.head_dim) return error.InvalidShape;
    if (k_raw.len != opts.tokens * opts.n_kv * opts.head_dim) return error.InvalidShape;
    if (v.len != opts.tokens * opts.n_kv * opts.head_dim) return error.InvalidShape;

    var q_rms = try rmsNormForward(allocator, q_raw, q_norm_w, opts.tokens * opts.n_q, opts.head_dim, opts.eps);
    errdefer q_rms.deinit();
    var k_rms = try rmsNormForward(allocator, k_raw, k_norm_w, opts.tokens * opts.n_kv, opts.head_dim, opts.eps);
    errdefer k_rms.deinit();
    var q_rope = try ropeForward(allocator, q_rms.out, .{
        .n_heads = opts.n_q,
        .head_dim = opts.head_dim,
        .positions = opts.positions,
        .rope_angles = opts.rope_angles,
        .theta = opts.rope_theta,
    });
    errdefer q_rope.deinit();
    var k_rope = try ropeForward(allocator, k_rms.out, .{
        .n_heads = opts.n_kv,
        .head_dim = opts.head_dim,
        .positions = opts.positions,
        .rope_angles = opts.rope_angles,
        .theta = opts.rope_theta,
    });
    errdefer k_rope.deinit();
    var sdpa = try sdpaForward(allocator, q_rope.out, k_rope.out, v, gate, .{
        .tokens = opts.tokens,
        .n_q = opts.n_q,
        .n_kv = opts.n_kv,
        .head_dim = opts.head_dim,
        .causal = opts.causal,
        .window = opts.window,
        .scale = 0.0,
    });
    errdefer sdpa.deinit();
    return .{
        .out = sdpa.out,
        .cache = .{
            .allocator = allocator,
            .tokens = opts.tokens,
            .n_q = opts.n_q,
            .n_kv = opts.n_kv,
            .head_dim = opts.head_dim,
            .q_rms = q_rms,
            .k_rms = k_rms,
            .q_rope = q_rope,
            .k_rope = k_rope,
            .sdpa = sdpa,
        },
    };
}

pub fn lfm3AttnCoreBackward(
    allocator: std.mem.Allocator,
    cache: *const Lfm3AttnCoreCache,
    grad_out: []const f32,
) !Lfm3AttnCoreGrads {
    const hd = cache.head_dim;
    if (grad_out.len != cache.tokens * cache.n_q * hd) return error.InvalidShape;

    var sdpa_bw = try sdpaBackward(allocator, &cache.sdpa.cache, grad_out);
    defer sdpa_bw.deinit();
    var q_rope_bw = try ropeBackward(allocator, &cache.q_rope.cache, sdpa_bw.grad_q);
    defer q_rope_bw.deinit();
    var k_rope_bw = try ropeBackward(allocator, &cache.k_rope.cache, sdpa_bw.grad_k);
    defer k_rope_bw.deinit();
    var q_rms_bw = try rmsNormBackward(allocator, &cache.q_rms.cache, q_rope_bw.grad_x);
    defer q_rms_bw.deinit();
    var k_rms_bw = try rmsNormBackward(allocator, &cache.k_rms.cache, k_rope_bw.grad_x);
    defer k_rms_bw.deinit();

    const grad_q_raw = try copyF32(allocator, q_rms_bw.grad_x);
    errdefer allocator.free(grad_q_raw);
    const grad_k_raw = try copyF32(allocator, k_rms_bw.grad_x);
    errdefer allocator.free(grad_k_raw);
    const grad_v = try copyF32(allocator, sdpa_bw.grad_v);
    errdefer allocator.free(grad_v);
    const grad_gate: ?[]f32 = if (sdpa_bw.grad_gate) |gg| try copyF32(allocator, gg) else null;
    errdefer freeOptF32(allocator, grad_gate);
    const grad_q_norm_w = try copyF32(allocator, q_rms_bw.grad_w);
    errdefer allocator.free(grad_q_norm_w);
    const grad_k_norm_w = try copyF32(allocator, k_rms_bw.grad_w);
    errdefer allocator.free(grad_k_norm_w);

    return .{
        .allocator = allocator,
        .grad_q_raw = grad_q_raw,
        .grad_k_raw = grad_k_raw,
        .grad_v = grad_v,
        .grad_gate = grad_gate,
        .grad_q_norm_w = grad_q_norm_w,
        .grad_k_norm_w = grad_k_norm_w,
    };
}

// ---------------------------------------------------------------------------
// Full LFM3 gated GQA attention layer (QKV projections + core + o_proj)
// ---------------------------------------------------------------------------

pub const Lfm3AttnWeights = struct {
    q_w: []const f32,
    k_w: []const f32,
    v_w: []const f32,
    o_w: []const f32, // [hidden, n_q * head_dim]
    gate_w: ?[]const f32 = null, // [n_q, hidden]
    q_norm_w: []const f32, // [head_dim]
    k_norm_w: []const f32, // [head_dim]
};

pub const Lfm3AttnOptions = struct {
    tokens: usize,
    hidden: usize,
    n_q: usize,
    n_kv: usize,
    head_dim: usize,
    causal: bool = true,
    window: usize = 0,
    rope_angles: usize = 0,
    rope_theta: f32 = 10_000.0,
    eps: f32 = 1e-5,
    positions: []const u32,
};

pub const Lfm3AttnCache = struct {
    allocator: std.mem.Allocator,
    tokens: usize,
    qkv: QkvForward,
    core: Lfm3AttnCoreForward,
    o_lin: LinearForward,

    pub fn deinit(self: *Lfm3AttnCache) void {
        self.qkv.deinit();
        self.core.deinit();
        self.o_lin.deinit();
        self.* = undefined;
    }
};

pub const Lfm3AttnForward = struct {
    out: []f32, // aliases cache.o_lin.out [tokens, hidden]
    cache: Lfm3AttnCache,

    pub fn deinit(self: *Lfm3AttnForward) void {
        self.cache.deinit();
        self.* = undefined;
    }
};

pub const Lfm3AttnGrads = struct {
    allocator: std.mem.Allocator,
    grad_x: []f32,
    grad_q_w: []f32,
    grad_k_w: []f32,
    grad_v_w: []f32,
    grad_gate_w: ?[]f32,
    grad_o_w: []f32,
    grad_q_norm_w: []f32,
    grad_k_norm_w: []f32,

    pub fn deinit(self: *Lfm3AttnGrads) void {
        self.allocator.free(self.grad_x);
        self.allocator.free(self.grad_q_w);
        self.allocator.free(self.grad_k_w);
        self.allocator.free(self.grad_v_w);
        freeOptF32(self.allocator, self.grad_gate_w);
        self.allocator.free(self.grad_o_w);
        self.allocator.free(self.grad_q_norm_w);
        self.allocator.free(self.grad_k_norm_w);
        self.* = undefined;
    }
};

pub fn lfm3AttentionForward(
    allocator: std.mem.Allocator,
    x: []const f32,
    weights: Lfm3AttnWeights,
    opts: Lfm3AttnOptions,
) !Lfm3AttnForward {
    if (opts.positions.len != opts.tokens) return error.InvalidShape;
    if (opts.hidden == 0 or opts.head_dim == 0 or opts.n_q == 0 or opts.n_kv == 0) return error.InvalidShape;
    if (x.len != opts.tokens * opts.hidden) return error.InvalidShape;
    if (weights.o_w.len != opts.hidden * opts.n_q * opts.head_dim) return error.InvalidShape;
    if (weights.q_norm_w.len != opts.head_dim or weights.k_norm_w.len != opts.head_dim) return error.InvalidShape;

    var qkv = try qkvProjectForward(allocator, x, .{
        .q_w = weights.q_w,
        .k_w = weights.k_w,
        .v_w = weights.v_w,
        .gate_w = weights.gate_w,
    }, .{
        .tokens = opts.tokens,
        .hidden = opts.hidden,
        .n_q = opts.n_q,
        .n_kv = opts.n_kv,
        .head_dim = opts.head_dim,
    });
    errdefer qkv.deinit();
    var core = try lfm3AttnCoreForward(
        allocator,
        qkv.q,
        qkv.k,
        qkv.v,
        qkv.gate,
        weights.q_norm_w,
        weights.k_norm_w,
        .{
            .tokens = opts.tokens,
            .n_q = opts.n_q,
            .n_kv = opts.n_kv,
            .head_dim = opts.head_dim,
            .causal = opts.causal,
            .window = opts.window,
            .rope_angles = opts.rope_angles,
            .rope_theta = opts.rope_theta,
            .eps = opts.eps,
            .positions = opts.positions,
        },
    );
    errdefer core.deinit();
    const attn_dim = opts.n_q * opts.head_dim;
    var o_lin = try linearForward(allocator, core.out, weights.o_w, null, opts.tokens, attn_dim, opts.hidden);
    errdefer o_lin.deinit();

    return .{
        .out = o_lin.out,
        .cache = .{
            .allocator = allocator,
            .tokens = opts.tokens,
            .qkv = qkv,
            .core = core,
            .o_lin = o_lin,
        },
    };
}

pub fn lfm3AttentionBackward(
    allocator: std.mem.Allocator,
    cache: *const Lfm3AttnCache,
    grad_out: []const f32,
) !Lfm3AttnGrads {
    if (grad_out.len != cache.tokens * cache.o_lin.cache.out_features) return error.InvalidShape;
    var o_bw = try linearBackward(allocator, &cache.o_lin.cache, grad_out);
    defer o_bw.deinit();
    var core_bw = try lfm3AttnCoreBackward(allocator, &cache.core.cache, o_bw.grad_x);
    defer core_bw.deinit();
    var qkv_bw = try qkvProjectBackward(
        allocator,
        &cache.qkv.cache,
        core_bw.grad_q_raw,
        core_bw.grad_k_raw,
        core_bw.grad_v,
        core_bw.grad_gate,
    );
    defer qkv_bw.deinit();

    const grad_x = try copyF32(allocator, qkv_bw.grad_x);
    errdefer allocator.free(grad_x);
    const grad_q_w = try copyF32(allocator, qkv_bw.grad_q_w);
    errdefer allocator.free(grad_q_w);
    const grad_k_w = try copyF32(allocator, qkv_bw.grad_k_w);
    errdefer allocator.free(grad_k_w);
    const grad_v_w = try copyF32(allocator, qkv_bw.grad_v_w);
    errdefer allocator.free(grad_v_w);
    const grad_gate_w: ?[]f32 = if (qkv_bw.grad_gate_w) |g| try copyF32(allocator, g) else null;
    errdefer freeOptF32(allocator, grad_gate_w);
    const grad_o_w = try copyF32(allocator, o_bw.grad_w);
    errdefer allocator.free(grad_o_w);
    const grad_q_norm_w = try copyF32(allocator, core_bw.grad_q_norm_w);
    errdefer allocator.free(grad_q_norm_w);
    const grad_k_norm_w = try copyF32(allocator, core_bw.grad_k_norm_w);
    errdefer allocator.free(grad_k_norm_w);

    return .{
        .allocator = allocator,
        .grad_x = grad_x,
        .grad_q_w = grad_q_w,
        .grad_k_w = grad_k_w,
        .grad_v_w = grad_v_w,
        .grad_gate_w = grad_gate_w,
        .grad_o_w = grad_o_w,
        .grad_q_norm_w = grad_q_norm_w,
        .grad_k_norm_w = grad_k_norm_w,
    };
}

// ---------------------------------------------------------------------------
// Tests: finite-difference checks and LFM3 block smoke test
// ---------------------------------------------------------------------------

const testing = std.testing;

const TestRng = struct {
    state: u64 = 0x9e3779b97f4a7c15,

    fn nextU32(self: *TestRng) u32 {
        var x = self.state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.state = x;
        const r: u64 = x *% 0x2545F4914F6CDD1D;
        return @truncate(r >> 32);
    }

    fn nextF32(self: *TestRng, lo: f32, hi: f32) f32 {
        const u = self.nextU32();
        const t = @as(f32, @floatFromInt(u)) / 4294967296.0;
        return lo + (hi - lo) * t;
    }

    fn fill(self: *TestRng, slice: []f32, lo: f32, hi: f32) void {
        for (slice) |*v| v.* = self.nextF32(lo, hi);
    }
};

fn dotLoss(a: []const f32, w: []const f32) !f64 {
    if (a.len != w.len) return error.LengthMismatch;
    var s: f64 = 0.0;
    for (a, w) |av, wv| s += toF64(av) * toF64(wv);
    return s;
}

const FdTarget = struct {
    name: []const u8,
    param: []f32,
    analytic: []const f32,
};

fn checkFiniteDiff(comptime Ctx: type, ctx: *Ctx, targets: []const FdTarget, eps: f64, tol: f64) !void {
    const eps_f: f32 = @floatCast(eps);
    for (targets) |target| {
        try testing.expectEqual(target.param.len, target.analytic.len);
        for (target.param, target.analytic) |*p, ana| {
            const orig = p.*;
            p.* = orig + eps_f;
            const lp = try ctx.loss();
            p.* = orig - eps_f;
            const lm = try ctx.loss();
            p.* = orig;
            const fd = (lp - lm) / (2.0 * eps);
            const ana_f = toF64(ana);
            const diff = @abs(fd - ana_f);
            const scale = @max(1.0, @max(@abs(fd), @abs(ana_f)));
            if (diff > tol * scale) {
                std.debug.print("FD mismatch {s}: fd={d:.8} ana={d:.8} diff={d:.8} (tol={d})\n", .{
                    target.name, fd, ana_f, diff, tol,
                });
                return error.FiniteDiffMismatch;
            }
        }
    }
}

const TestRmsNormCtx = struct {
    x: [3 * 5]f32,
    w: [5]f32,
    g: [3 * 5]f32,

    fn loss(self: *TestRmsNormCtx) !f64 {
        var f = try rmsNormForward(std.testing.allocator, self.x[0..], self.w[0..], 3, 5, 1e-5);
        defer f.deinit();
        return dotLoss(f.out, self.g[0..]);
    }
};

test "rmsNorm forward backward matches finite differences" {
    var rng = TestRng{};
    var ctx = TestRmsNormCtx{ .x = undefined, .w = undefined, .g = undefined };
    rng.fill(ctx.x[0..], -1.2, 1.2);
    rng.fill(ctx.w[0..], -1.0, 1.0);
    rng.fill(ctx.g[0..], -1.0, 1.0);

    var fwd = try rmsNormForward(std.testing.allocator, ctx.x[0..], ctx.w[0..], 3, 5, 1e-5);
    defer fwd.deinit();
    var bw = try rmsNormBackward(std.testing.allocator, &fwd.cache, ctx.g[0..]);
    defer bw.deinit();

    const targets = [_]FdTarget{
        .{ .name = "x", .param = ctx.x[0..], .analytic = bw.grad_x },
        .{ .name = "w", .param = ctx.w[0..], .analytic = bw.grad_w },
    };
    try checkFiniteDiff(TestRmsNormCtx, &ctx, &targets, 1e-3, 2e-3);
}

const TestLinearCtx = struct {
    x: [2 * 3]f32,
    w: [4 * 3]f32,
    b: [4]f32,
    g: [2 * 4]f32,

    fn loss(self: *TestLinearCtx) !f64 {
        var f = try linearForward(std.testing.allocator, self.x[0..], self.w[0..], self.b[0..], 2, 3, 4);
        defer f.deinit();
        return dotLoss(f.out, self.g[0..]);
    }
};

const TestEmbeddingCtx = struct {
    table: [5 * 3]f32,
    g: [3 * 3]f32,
    const ids = [_]u32{ 2, 0, 2 };

    fn loss(self: *TestEmbeddingCtx) !f64 {
        var f = try embeddingForward(std.testing.allocator, self.table[0..], &ids, 5, 3);
        defer f.deinit();
        return dotLoss(f.out, self.g[0..]);
    }
};

const TestLmHeadCtx = struct {
    x: [2 * 3]f32,
    w: [5 * 3]f32,
    g: [2 * 5]f32,

    fn loss(self: *TestLmHeadCtx) !f64 {
        var f = try lmHeadForward(std.testing.allocator, self.x[0..], self.w[0..], 2, 3, 5);
        defer f.deinit();
        return dotLoss(f.out, self.g[0..]);
    }
};

test "linear embedding and lm_head backward match finite differences" {
    var rng = TestRng{};

    {
        var ctx = TestLinearCtx{ .x = undefined, .w = undefined, .b = undefined, .g = undefined };
        rng.fill(ctx.x[0..], -1.0, 1.0);
        rng.fill(ctx.w[0..], -0.8, 0.8);
        rng.fill(ctx.b[0..], -0.5, 0.5);
        rng.fill(ctx.g[0..], -1.0, 1.0);
        var fwd = try linearForward(std.testing.allocator, ctx.x[0..], ctx.w[0..], ctx.b[0..], 2, 3, 4);
        defer fwd.deinit();
        var bw = try linearBackward(std.testing.allocator, &fwd.cache, ctx.g[0..]);
        defer bw.deinit();
        const targets = [_]FdTarget{
            .{ .name = "linear.x", .param = ctx.x[0..], .analytic = bw.grad_x },
            .{ .name = "linear.w", .param = ctx.w[0..], .analytic = bw.grad_w },
            .{ .name = "linear.b", .param = ctx.b[0..], .analytic = bw.grad_b.? },
        };
        try checkFiniteDiff(TestLinearCtx, &ctx, &targets, 1e-3, 2e-3);
    }

    {
        var ctx = TestEmbeddingCtx{ .table = undefined, .g = undefined };
        rng.fill(ctx.table[0..], -1.0, 1.0);
        rng.fill(ctx.g[0..], -1.0, 1.0);
        var fwd = try embeddingForward(std.testing.allocator, ctx.table[0..], &TestEmbeddingCtx.ids, 5, 3);
        defer fwd.deinit();
        var bw = try embeddingBackward(std.testing.allocator, &fwd.cache, ctx.g[0..]);
        defer bw.deinit();
        // Repeated id 2 must accumulate both token gradients.
        for (0..3) |d| {
            const expect_val = ctx.g[2 * 3 + d] + ctx.g[0 * 3 + d];
            try testing.expectApproxEqAbs(@as(f64, expect_val), @as(f64, bw.grad_table[2 * 3 + d]), 1e-6);
        }
        const targets = [_]FdTarget{
            .{ .name = "embedding.table", .param = ctx.table[0..], .analytic = bw.grad_table },
        };
        try checkFiniteDiff(TestEmbeddingCtx, &ctx, &targets, 1e-3, 2e-3);
    }

    {
        var ctx = TestLmHeadCtx{ .x = undefined, .w = undefined, .g = undefined };
        rng.fill(ctx.x[0..], -1.0, 1.0);
        rng.fill(ctx.w[0..], -0.8, 0.8);
        rng.fill(ctx.g[0..], -1.0, 1.0);
        var fwd = try lmHeadForward(std.testing.allocator, ctx.x[0..], ctx.w[0..], 2, 3, 5);
        defer fwd.deinit();
        var bw = try lmHeadBackward(std.testing.allocator, &fwd.cache, ctx.g[0..]);
        defer bw.deinit();
        const targets = [_]FdTarget{
            .{ .name = "lm_head.x", .param = ctx.x[0..], .analytic = bw.grad_x },
            .{ .name = "lm_head.w", .param = ctx.w[0..], .analytic = bw.grad_w },
        };
        try checkFiniteDiff(TestLmHeadCtx, &ctx, &targets, 1e-3, 2e-3);
    }
}

const TestRopeCtx = struct {
    x: [3 * 2 * 6]f32,
    g: [3 * 2 * 6]f32,
    const positions = [_]u32{ 0, 2, 5 };

    fn loss(self: *TestRopeCtx) !f64 {
        var f = try ropeForward(std.testing.allocator, self.x[0..], .{
            .n_heads = 2,
            .head_dim = 6,
            .positions = &positions,
            .rope_angles = 2,
            .theta = 10000.0,
        });
        defer f.deinit();
        return dotLoss(f.out, self.g[0..]);
    }
};

test "rope partial half-split backward matches finite differences" {
    var rng = TestRng{};
    var ctx = TestRopeCtx{ .x = undefined, .g = undefined };
    rng.fill(ctx.x[0..], -1.0, 1.0);
    rng.fill(ctx.g[0..], -1.0, 1.0);

    var fwd = try ropeForward(std.testing.allocator, ctx.x[0..], .{
        .n_heads = 2,
        .head_dim = 6,
        .positions = &TestRopeCtx.positions,
        .rope_angles = 2,
        .theta = 10000.0,
    });
    defer fwd.deinit();
    // Pairs at i >= rope_angles must pass through unrotated.
    const hd = 6;
    for (0..3) |t| {
        for (0..2) |h| {
            const base = (t * 2 + h) * hd;
            for (2..3) |i| {
                try testing.expectEqual(ctx.x[base + i], fwd.out[base + i]);
                try testing.expectEqual(ctx.x[base + i + 3], fwd.out[base + i + 3]);
            }
        }
    }
    var bw = try ropeBackward(std.testing.allocator, &fwd.cache, ctx.g[0..]);
    defer bw.deinit();
    const targets = [_]FdTarget{
        .{ .name = "rope.x", .param = ctx.x[0..], .analytic = bw.grad_x },
    };
    try checkFiniteDiff(TestRopeCtx, &ctx, &targets, 1e-3, 2e-3);
}

const TestSdpaCtx = struct {
    q: [4 * 2 * 3]f32,
    k: [4 * 1 * 3]f32,
    v: [4 * 1 * 3]f32,
    gate: [4 * 2]f32,
    g: [4 * 2 * 3]f32,
    causal: bool = true,
    window: usize = 0,
    gate_on: bool = true,

    fn loss(self: *TestSdpaCtx) !f64 {
        var f = try sdpaForward(
            std.testing.allocator,
            self.q[0..],
            self.k[0..],
            self.v[0..],
            if (self.gate_on) self.gate[0..] else null,
            .{
                .tokens = 4,
                .n_q = 2,
                .n_kv = 1,
                .head_dim = 3,
                .causal = self.causal,
                .window = self.window,
            },
        );
        defer f.deinit();
        return dotLoss(f.out, self.g[0..]);
    }
};

test "causal sdpa with sliding window and gate matches finite differences" {
    var rng = TestRng{};
    var ctx = TestSdpaCtx{ .q = undefined, .k = undefined, .v = undefined, .gate = undefined, .g = undefined };
    rng.fill(ctx.q[0..], -1.0, 1.0);
    rng.fill(ctx.k[0..], -1.0, 1.0);
    rng.fill(ctx.v[0..], -1.0, 1.0);
    rng.fill(ctx.gate[0..], -1.0, 1.0);
    rng.fill(ctx.g[0..], -1.0, 1.0);

    var fwd = try sdpaForward(
        std.testing.allocator,
        ctx.q[0..],
        ctx.k[0..],
        ctx.v[0..],
        ctx.gate[0..],
        .{ .tokens = 4, .n_q = 2, .n_kv = 1, .head_dim = 3, .causal = true, .window = 0 },
    );
    defer fwd.deinit();
    var bw = try sdpaBackward(std.testing.allocator, &fwd.cache, ctx.g[0..]);
    defer bw.deinit();

    const targets = [_]FdTarget{
        .{ .name = "sdpa.q", .param = ctx.q[0..], .analytic = bw.grad_q },
        .{ .name = "sdpa.k", .param = ctx.k[0..], .analytic = bw.grad_k },
        .{ .name = "sdpa.v", .param = ctx.v[0..], .analytic = bw.grad_v },
        .{ .name = "sdpa.gate", .param = ctx.gate[0..], .analytic = bw.grad_gate.? },
    };
    try checkFiniteDiff(TestSdpaCtx, &ctx, &targets, 1e-3, 2e-3);

    // Causal masking: a future key/value cannot change earlier outputs.
    var ctx_future = ctx;
    ctx_future.k[3 * 3 + 0] += 2.5;
    ctx_future.k[3 * 3 + 2] -= 1.7;
    ctx_future.v[3 * 3 + 1] += 3.0;
    var fwd_future = try sdpaForward(
        std.testing.allocator,
        ctx_future.q[0..],
        ctx_future.k[0..],
        ctx_future.v[0..],
        ctx_future.gate[0..],
        .{ .tokens = 4, .n_q = 2, .n_kv = 1, .head_dim = 3, .causal = true, .window = 0 },
    );
    defer fwd_future.deinit();
    for (0..3) |t| {
        for (0..2) |h| {
            const base = (t * 2 + h) * 3;
            for (0..3) |d| {
                try testing.expectEqual(fwd.out[base + d], fwd_future.out[base + d]);
            }
        }
    }
    // Same for the backward: loss only on token 0 -> zero grad for future k/v.
    var g0: [4 * 2 * 3]f32 = @splat(0.0);
    g0[0] = 1.0;
    g0[1] = -0.5;
    g0[2] = 0.25;
    var bw0 = try sdpaBackward(std.testing.allocator, &fwd.cache, &g0);
    defer bw0.deinit();
    for (1..4) |t| {
        for (0..3) |d| {
            try testing.expectEqual(@as(f32, 0.0), bw0.grad_k[t * 3 + d]);
            try testing.expectEqual(@as(f32, 0.0), bw0.grad_v[t * 3 + d]);
        }
    }

    // Sliding window = 1: each query sees only its own key, so output = V[t] * sigmoid(gate).
    var fwd_w1 = try sdpaForward(
        std.testing.allocator,
        ctx.q[0..],
        ctx.k[0..],
        ctx.v[0..],
        ctx.gate[0..],
        .{ .tokens = 4, .n_q = 2, .n_kv = 1, .head_dim = 3, .causal = true, .window = 1 },
    );
    defer fwd_w1.deinit();
    for (0..4) |t| {
        for (0..2) |h| {
            const gv = sigmoidF64(toF64(ctx.gate[t * 2 + h]));
            for (0..3) |d| {
                const expected = toF32(toF64(ctx.v[t * 3 + d]) * gv);
                try testing.expectApproxEqAbs(@as(f64, expected), @as(f64, fwd_w1.out[(t * 2 + h) * 3 + d]), 1e-6);
            }
        }
    }
}

const TestSwiGluCtx = struct {
    gate: [8]f32,
    up: [8]f32,
    g: [8]f32,

    fn loss(self: *TestSwiGluCtx) !f64 {
        var f = try swigluForward(std.testing.allocator, self.gate[0..], self.up[0..]);
        defer f.deinit();
        return dotLoss(f.out, self.g[0..]);
    }
};

const TestMlpCtx = struct {
    x: [2 * 3]f32,
    norm_w: [3]f32,
    w1: [4 * 3]f32,
    w3: [4 * 3]f32,
    w2: [3 * 4]f32,
    g: [2 * 3]f32,

    fn loss(self: *TestMlpCtx) !f64 {
        var f = try swigluMlpForward(
            std.testing.allocator,
            self.x[0..],
            .{
                .norm_w = self.norm_w[0..],
                .w1 = self.w1[0..],
                .w3 = self.w3[0..],
                .w2 = self.w2[0..],
            },
            .{ .tokens = 2, .hidden = 3, .inter = 4, .eps = 1e-5 },
        );
        defer f.deinit();
        return dotLoss(f.out, self.g[0..]);
    }
};

test "swiglu and swiglu mlp backward match finite differences" {
    var rng = TestRng{};
    {
        var ctx = TestSwiGluCtx{ .gate = undefined, .up = undefined, .g = undefined };
        rng.fill(ctx.gate[0..], -1.5, 1.5);
        rng.fill(ctx.up[0..], -1.0, 1.0);
        rng.fill(ctx.g[0..], -1.0, 1.0);
        var fwd = try swigluForward(std.testing.allocator, ctx.gate[0..], ctx.up[0..]);
        defer fwd.deinit();
        var bw = try swigluBackward(std.testing.allocator, &fwd.cache, ctx.g[0..]);
        defer bw.deinit();
        const targets = [_]FdTarget{
            .{ .name = "swiglu.gate", .param = ctx.gate[0..], .analytic = bw.grad_gate },
            .{ .name = "swiglu.up", .param = ctx.up[0..], .analytic = bw.grad_up },
        };
        try checkFiniteDiff(TestSwiGluCtx, &ctx, &targets, 1e-3, 2e-3);
    }
    {
        var ctx = TestMlpCtx{ .x = undefined, .norm_w = undefined, .w1 = undefined, .w3 = undefined, .w2 = undefined, .g = undefined };
        rng.fill(ctx.x[0..], -1.0, 1.0);
        rng.fill(ctx.norm_w[0..], -0.5, 1.0);
        rng.fill(ctx.w1[0..], -0.7, 0.7);
        rng.fill(ctx.w3[0..], -0.7, 0.7);
        rng.fill(ctx.w2[0..], -0.7, 0.7);
        rng.fill(ctx.g[0..], -1.0, 1.0);
        var fwd = try swigluMlpForward(
            std.testing.allocator,
            ctx.x[0..],
            .{
                .norm_w = ctx.norm_w[0..],
                .w1 = ctx.w1[0..],
                .w3 = ctx.w3[0..],
                .w2 = ctx.w2[0..],
            },
            .{ .tokens = 2, .hidden = 3, .inter = 4, .eps = 1e-5 },
        );
        defer fwd.deinit();
        var bw = try swigluMlpBackward(std.testing.allocator, &fwd.cache, ctx.g[0..]);
        defer bw.deinit();
        const targets = [_]FdTarget{
            .{ .name = "mlp.x", .param = ctx.x[0..], .analytic = bw.grad_x },
            .{ .name = "mlp.norm_w", .param = ctx.norm_w[0..], .analytic = bw.grad_norm_w },
            .{ .name = "mlp.w1", .param = ctx.w1[0..], .analytic = bw.grad_w1 },
            .{ .name = "mlp.w3", .param = ctx.w3[0..], .analytic = bw.grad_w3 },
            .{ .name = "mlp.w2", .param = ctx.w2[0..], .analytic = bw.grad_w2 },
        };
        try checkFiniteDiff(TestMlpCtx, &ctx, &targets, 1e-3, 2e-3);
    }
}

const TestShortConvCtx = struct {
    bcx: [4 * 3 * 3]f32,
    w: [3 * 3]f32,
    state: [3 * 2]f32,
    g_out: [4 * 3]f32,
    g_state: [3 * 2]f32,

    fn loss(self: *TestShortConvCtx) !f64 {
        var f = try shortConvForward(std.testing.allocator, self.bcx[0..], self.w[0..], .{
            .tokens = 4,
            .hidden = 3,
            .ksize = 3,
            .initialState = self.state[0..],
        });
        defer f.deinit();
        return (try dotLoss(f.out, self.g_out[0..])) + (try dotLoss(f.final_state, self.g_state[0..]));
    }
};

test "short conv forward backward matches finite differences" {
    var rng = TestRng{};
    var ctx = TestShortConvCtx{ .bcx = undefined, .w = undefined, .state = undefined, .g_out = undefined, .g_state = undefined };
    rng.fill(ctx.bcx[0..], -1.0, 1.0);
    rng.fill(ctx.w[0..], -0.8, 0.8);
    rng.fill(ctx.state[0..], -1.0, 1.0);
    rng.fill(ctx.g_out[0..], -1.0, 1.0);
    rng.fill(ctx.g_state[0..], -1.0, 1.0);

    var fwd = try shortConvForward(std.testing.allocator, ctx.bcx[0..], ctx.w[0..], .{
        .tokens = 4,
        .hidden = 3,
        .ksize = 3,
        .initialState = ctx.state[0..],
    });
    defer fwd.deinit();
    var bw = try shortConvBackward(std.testing.allocator, &fwd.cache, ctx.g_out[0..], ctx.g_state[0..]);
    defer bw.deinit();
    const targets = [_]FdTarget{
        .{ .name = "shortconv.bcx", .param = ctx.bcx[0..], .analytic = bw.grad_bcx },
        .{ .name = "shortconv.w", .param = ctx.w[0..], .analytic = bw.grad_w },
        .{ .name = "shortconv.state", .param = ctx.state[0..], .analytic = bw.grad_init_state.? },
    };
    try checkFiniteDiff(TestShortConvCtx, &ctx, &targets, 1e-3, 2e-3);
}

const TestDepthwiseConvSiluCtx = struct {
    x: [3 * 2]f32,
    w: [2 * 4]f32,
    state: [2 * 3]f32,
    g_out: [3 * 2]f32,
    g_state: [2 * 3]f32,

    fn loss(self: *TestDepthwiseConvSiluCtx) !f64 {
        var f = try depthwiseConvSiluForward(std.testing.allocator, self.x[0..], self.w[0..], .{
            .tokens = 3,
            .channels = 2,
            .ksize = 4,
            .initialState = self.state[0..],
        });
        defer f.deinit();
        return (try dotLoss(f.out, self.g_out[0..])) + (try dotLoss(f.final_state, self.g_state[0..]));
    }
};

const TestGdnCtx = struct {
    q_raw: [3 * 1 * 2]f32,
    k_raw: [3 * 1 * 2]f32,
    v: [3 * 2 * 2]f32,
    z: [3 * 2 * 2]f32,
    a_raw: [3 * 2]f32,
    b_raw: [3 * 2]f32,
    a_log: [2]f32,
    dt_bias: [2]f32,
    norm_w: [2]f32,
    state_init: [2 * 2 * 2]f32,
    g_out: [3 * 2 * 2]f32,
    g_state: [2 * 2 * 2]f32,
    gate_kind: GdnOutputGateKind = .sigmoid,

    fn loss(self: *TestGdnCtx) !f64 {
        var f = try gdnForward(
            std.testing.allocator,
            self.q_raw[0..],
            self.k_raw[0..],
            self.v[0..],
            self.z[0..],
            self.a_raw[0..],
            self.b_raw[0..],
            self.a_log[0..],
            self.dt_bias[0..],
            self.norm_w[0..],
            self.state_init[0..],
            .{
                .tokens = 3,
                .n_k_heads = 1,
                .n_v_heads = 2,
                .d_k = 2,
                .d_v = 2,
                .q_scale = 0.70710678,
                .eps = 1e-5,
                .gate_kind = self.gate_kind,
                .checkpoint_stride = 2,
            },
        );
        defer f.deinit();
        return (try dotLoss(f.out, self.g_out[0..])) + (try dotLoss(f.final_state, self.g_state[0..]));
    }
};

fn testGdnFiniteDiff(kind: GdnOutputGateKind) !void {
    var rng = TestRng{};
    var ctx = TestGdnCtx{
        .q_raw = undefined,
        .k_raw = undefined,
        .v = undefined,
        .z = undefined,
        .a_raw = undefined,
        .b_raw = undefined,
        .a_log = undefined,
        .dt_bias = undefined,
        .norm_w = undefined,
        .state_init = undefined,
        .g_out = undefined,
        .g_state = undefined,
        .gate_kind = kind,
    };
    rng.fill(ctx.q_raw[0..], -1.0, 1.0);
    rng.fill(ctx.k_raw[0..], -1.0, 1.0);
    rng.fill(ctx.v[0..], -1.0, 1.0);
    rng.fill(ctx.z[0..], -1.0, 1.0);
    rng.fill(ctx.a_raw[0..], -0.5, 0.5);
    rng.fill(ctx.b_raw[0..], -0.5, 0.5);
    rng.fill(ctx.a_log[0..], -0.4, 0.4);
    rng.fill(ctx.dt_bias[0..], -0.4, 0.4);
    rng.fill(ctx.norm_w[0..], -1.0, 1.0);
    rng.fill(ctx.state_init[0..], -0.4, 0.4);
    rng.fill(ctx.g_out[0..], -1.0, 1.0);
    rng.fill(ctx.g_state[0..], -1.0, 1.0);

    var fwd = try gdnForward(
        std.testing.allocator,
        ctx.q_raw[0..],
        ctx.k_raw[0..],
        ctx.v[0..],
        ctx.z[0..],
        ctx.a_raw[0..],
        ctx.b_raw[0..],
        ctx.a_log[0..],
        ctx.dt_bias[0..],
        ctx.norm_w[0..],
        ctx.state_init[0..],
        .{
            .tokens = 3,
            .n_k_heads = 1,
            .n_v_heads = 2,
            .d_k = 2,
            .d_v = 2,
            .q_scale = 0.70710678,
            .eps = 1e-5,
            .gate_kind = kind,
            .checkpoint_stride = 2,
        },
    );
    defer fwd.deinit();
    var bw = try gdnBackward(std.testing.allocator, &fwd.cache, ctx.g_out[0..], ctx.g_state[0..]);
    defer bw.deinit();

    const targets = [_]FdTarget{
        .{ .name = "gdn.q_raw", .param = ctx.q_raw[0..], .analytic = bw.grad_q_raw },
        .{ .name = "gdn.k_raw", .param = ctx.k_raw[0..], .analytic = bw.grad_k_raw },
        .{ .name = "gdn.v", .param = ctx.v[0..], .analytic = bw.grad_v },
        .{ .name = "gdn.z", .param = ctx.z[0..], .analytic = bw.grad_z },
        .{ .name = "gdn.a_raw", .param = ctx.a_raw[0..], .analytic = bw.grad_a_raw },
        .{ .name = "gdn.b_raw", .param = ctx.b_raw[0..], .analytic = bw.grad_b_raw },
        .{ .name = "gdn.a_log", .param = ctx.a_log[0..], .analytic = bw.grad_a_log },
        .{ .name = "gdn.dt_bias", .param = ctx.dt_bias[0..], .analytic = bw.grad_dt_bias },
        .{ .name = "gdn.norm_w", .param = ctx.norm_w[0..], .analytic = bw.grad_norm_w },
        .{ .name = "gdn.state_init", .param = ctx.state_init[0..], .analytic = bw.grad_state_init },
    };
    try checkFiniteDiff(TestGdnCtx, &ctx, &targets, 1e-3, 2e-3);
}

test "gdn conv silu and recurrence backward match finite differences" {
    var rng = TestRng{};
    {
        var ctx = TestDepthwiseConvSiluCtx{ .x = undefined, .w = undefined, .state = undefined, .g_out = undefined, .g_state = undefined };
        rng.fill(ctx.x[0..], -1.0, 1.0);
        rng.fill(ctx.w[0..], -0.8, 0.8);
        rng.fill(ctx.state[0..], -1.0, 1.0);
        rng.fill(ctx.g_out[0..], -1.0, 1.0);
        rng.fill(ctx.g_state[0..], -1.0, 1.0);
        var fwd = try depthwiseConvSiluForward(std.testing.allocator, ctx.x[0..], ctx.w[0..], .{
            .tokens = 3,
            .channels = 2,
            .ksize = 4,
            .initialState = ctx.state[0..],
        });
        defer fwd.deinit();
        var bw = try depthwiseConvSiluBackward(std.testing.allocator, &fwd.cache, ctx.g_out[0..], ctx.g_state[0..]);
        defer bw.deinit();
        const targets = [_]FdTarget{
            .{ .name = "conv.x", .param = ctx.x[0..], .analytic = bw.grad_x },
            .{ .name = "conv.w", .param = ctx.w[0..], .analytic = bw.grad_w },
            .{ .name = "conv.state", .param = ctx.state[0..], .analytic = bw.grad_init_state.? },
        };
        try checkFiniteDiff(TestDepthwiseConvSiluCtx, &ctx, &targets, 1e-3, 2e-3);
    }
    try testGdnFiniteDiff(.sigmoid);
    try testGdnFiniteDiff(.silu);
}

const TestGatherCtx = struct {
    table: [5 * 3]f32,
    g: [3 * 3]f32,
    const ids = [_]u32{ 4, 1, 4 };

    fn loss(self: *TestGatherCtx) !f64 {
        var f = try gatherForward(std.testing.allocator, self.table[0..], &ids, 5, 3);
        defer f.deinit();
        return dotLoss(f.out, self.g[0..]);
    }
};

const TestPleGatherCtx = struct {
    table: [4 * 2]f32,
    g: [2 * 2 * 2]f32,
    const ids = [_]u32{ 1, 3, 0, 3 };

    fn loss(self: *TestPleGatherCtx) !f64 {
        var f = try pleGatherForward(std.testing.allocator, self.table[0..], &ids, 4, 2, 2);
        defer f.deinit();
        return dotLoss(f.out, self.g[0..]);
    }
};

const TestEngramCtx = struct {
    table: [4 * 2]f32,
    hw: [2]f32,
    g: [2 * 2]f32,
    const ids = [_]u32{ 2, 2, 0, 3 };

    fn loss(self: *TestEngramCtx) !f64 {
        var f = try engramGatherForward(
            std.testing.allocator,
            self.table[0..],
            &ids,
            self.hw[0..],
            2,
            2,
            2,
            4,
        );
        defer f.deinit();
        return dotLoss(f.out, self.g[0..]);
    }
};

test "ple engram gather and ngram row ids match finite differences" {
    var rng = TestRng{};
    {
        var ctx = TestGatherCtx{ .table = undefined, .g = undefined };
        rng.fill(ctx.table[0..], -1.0, 1.0);
        rng.fill(ctx.g[0..], -1.0, 1.0);
        var fwd = try gatherForward(std.testing.allocator, ctx.table[0..], &TestGatherCtx.ids, 5, 3);
        defer fwd.deinit();
        var bw = try gatherBackward(std.testing.allocator, &fwd.cache, ctx.g[0..]);
        defer bw.deinit();
        const targets = [_]FdTarget{
            .{ .name = "gather.table", .param = ctx.table[0..], .analytic = bw.grad_table },
        };
        try checkFiniteDiff(TestGatherCtx, &ctx, &targets, 1e-3, 2e-3);
    }
    {
        var ctx = TestPleGatherCtx{ .table = undefined, .g = undefined };
        rng.fill(ctx.table[0..], -1.0, 1.0);
        rng.fill(ctx.g[0..], -1.0, 1.0);
        var fwd = try pleGatherForward(std.testing.allocator, ctx.table[0..], &TestPleGatherCtx.ids, 4, 2, 2);
        defer fwd.deinit();
        var bw = try pleGatherBackward(std.testing.allocator, &fwd.cache, ctx.g[0..]);
        defer bw.deinit();
        const targets = [_]FdTarget{
            .{ .name = "ple.table", .param = ctx.table[0..], .analytic = bw.grad_table },
        };
        try checkFiniteDiff(TestPleGatherCtx, &ctx, &targets, 1e-3, 2e-3);
    }
    {
        var ctx = TestEngramCtx{ .table = undefined, .hw = undefined, .g = undefined };
        rng.fill(ctx.table[0..], -1.0, 1.0);
        rng.fill(ctx.hw[0..], -1.0, 1.0);
        rng.fill(ctx.g[0..], -1.0, 1.0);
        var fwd = try engramGatherForward(
            std.testing.allocator,
            ctx.table[0..],
            &TestEngramCtx.ids,
            ctx.hw[0..],
            2,
            2,
            2,
            4,
        );
        defer fwd.deinit();
        var bw = try engramGatherBackward(std.testing.allocator, &fwd.cache, ctx.g[0..]);
        defer bw.deinit();
        // Unweighted path sums rows across heads.
        var fwd_plain = try engramGatherForward(
            std.testing.allocator,
            ctx.table[0..],
            &TestEngramCtx.ids,
            null,
            2,
            2,
            2,
            4,
        );
        defer fwd_plain.deinit();
        for (0..2) |t| {
            for (0..2) |d| {
                const e0 = ctx.table[@as(usize, TestEngramCtx.ids[t * 2]) * 2 + d];
                const e1 = ctx.table[@as(usize, TestEngramCtx.ids[t * 2 + 1]) * 2 + d];
                try testing.expectApproxEqAbs(@as(f64, e0 + e1), @as(f64, fwd_plain.out[t * 2 + d]), 1e-6);
            }
        }
        const targets = [_]FdTarget{
            .{ .name = "engram.table", .param = ctx.table[0..], .analytic = bw.grad_table },
            .{ .name = "engram.hw", .param = ctx.hw[0..], .analytic = bw.grad_head_weights.? },
        };
        try checkFiniteDiff(TestEngramCtx, &ctx, &targets, 1e-3, 2e-3);
    }
    {
        const history = [_]u32{ 2, 3 };
        const mults = [_]i64{ 5, 11 };
        const vsizes = [_]i64{ 10, 10 };
        const offs = [_]i64{ 0, 10 };
        var out: [4]u64 = undefined;
        try ngramRowIdsFromHistory(&history, 0, 2, 1, 2, 2, &mults, &vsizes, &offs, &out);
        try testing.expectEqualSlices(u64, &.{ 1, 11, 5, 15 }, &out);

        // EOS crossing masks earlier n-gram slots with eos_token_id.
        const history2 = [_]u32{ 4, 1, 6 };
        const mults3 = [_]i64{ 5, 11, 7 };
        const vsizes3 = [_]i64{ 10, 10 };
        const offs3 = [_]i64{ 0, 10 };
        var out2: [2]u64 = undefined;
        try ngramRowIdsFromHistory(&history2, 2, 1, 1, 3, 1, &mults3, &vsizes3, &offs3, &out2);
        try testing.expectEqualSlices(u64, &.{ 1, 18 }, &out2);
    }
}

const TestMoeRouteCtx = struct {
    logits: [2 * 4]f32,
    g: [2 * 2]f32,
    norm_topk_prob: bool = true,
    route_scale: f32 = 1.3,

    fn loss(self: *TestMoeRouteCtx) !f64 {
        var f = try moeRouteForward(std.testing.allocator, self.logits[0..], .{
            .tokens = 2,
            .num_experts = 4,
            .top_k = 2,
            .norm_topk_prob = self.norm_topk_prob,
            .route_scale = self.route_scale,
        });
        defer f.deinit();
        return dotLoss(f.weights, self.g[0..]);
    }
};

const TestMoeCombineCtx = struct {
    routed_outs: [2 * 2 * 3]f32,
    weights: [2 * 2]f32,
    x: [2 * 3]f32,
    shared_gate_w: [3]f32,
    shared_out: [2 * 3]f32,
    g: [2 * 3]f32,

    fn loss(self: *TestMoeCombineCtx) !f64 {
        var f = try moeCombineForward(
            std.testing.allocator,
            self.routed_outs[0..],
            self.weights[0..],
            self.x[0..],
            self.shared_gate_w[0..],
            self.shared_out[0..],
            2,
            2,
            3,
        );
        defer f.deinit();
        return dotLoss(f.out, self.g[0..]);
    }
};

const TestMoeBlockCtx = struct {
    x: [3 * 2]f32,
    router_w: [3 * 2]f32,
    e_gate: [3][3 * 2]f32,
    e_up: [3][3 * 2]f32,
    e_down: [3][2 * 3]f32,
    loss_w: [3 * 2]f32,

    fn expertWeights(self: *TestMoeBlockCtx) [3]MoeExpertWeights {
        return .{
            .{ .w_gate = self.e_gate[0][0..], .w_up = self.e_up[0][0..], .w_down = self.e_down[0][0..] },
            .{ .w_gate = self.e_gate[1][0..], .w_up = self.e_up[1][0..], .w_down = self.e_down[1][0..] },
            .{ .w_gate = self.e_gate[2][0..], .w_up = self.e_up[2][0..], .w_down = self.e_down[2][0..] },
        };
    }

    fn loss(self: *TestMoeBlockCtx) !f64 {
        const experts = self.expertWeights();
        var f = try moeBlockForward(
            std.testing.allocator,
            self.x[0..],
            self.router_w[0..],
            experts[0..],
            .{
                .tokens = 3,
                .hidden = 2,
                .inter = 3,
                .num_experts = 3,
                .top_k = 2,
                .norm_topk_prob = true,
                .route_scale = 1.0,
            },
        );
        defer f.deinit();
        return dotLoss(f.out, self.loss_w[0..]);
    }
};

test "moe routing top-k and combine match finite differences" {
    var rng = TestRng{};
    // Known top-k selection and tie-break by smaller expert index.
    {
        const logits = [_]f32{ 0.1, 2.0, -1.0, 1.0, 0.0, 0.0, 0.0, 0.0 };
        var r_norm = try moeRouteForward(std.testing.allocator, &logits, .{
            .tokens = 2,
            .num_experts = 4,
            .top_k = 2,
            .norm_topk_prob = true,
            .route_scale = 1.0,
        });
        defer r_norm.deinit();
        try testing.expectEqual(@as(u32, 1), r_norm.ids[0]);
        try testing.expectEqual(@as(u32, 3), r_norm.ids[1]);
        try testing.expectEqual(@as(u32, 0), r_norm.ids[2]);
        try testing.expectEqual(@as(u32, 1), r_norm.ids[3]);
        try testing.expectApproxEqAbs(@as(f64, 1.0), @as(f64, r_norm.weights[0] + r_norm.weights[1]), 1e-6);
        try testing.expect(r_norm.weights[0] > r_norm.weights[1]);
        try testing.expectApproxEqAbs(@as(f64, 0.5), @as(f64, r_norm.weights[2]), 1e-6);
        try testing.expectApproxEqAbs(@as(f64, 0.5), @as(f64, r_norm.weights[3]), 1e-6);

        var r_plain = try moeRouteForward(std.testing.allocator, &logits, .{
            .tokens = 2,
            .num_experts = 4,
            .top_k = 2,
            .norm_topk_prob = false,
            .route_scale = 2.0,
        });
        defer r_plain.deinit();
        try testing.expectEqual(@as(u32, 1), r_plain.ids[0]);
        try testing.expectEqual(@as(u32, 3), r_plain.ids[1]);
        try testing.expectApproxEqAbs(@as(f64, 0.5), @as(f64, r_plain.weights[2]), 1e-6);
        try testing.expectApproxEqAbs(@as(f64, 0.5), @as(f64, r_plain.weights[3]), 1e-6);
        const ratio = @as(f64, r_plain.weights[0]) / @as(f64, r_plain.weights[1]);
        try testing.expectApproxEqAbs(@exp(@as(f64, 1.0)), ratio, 1e-5);
    }

    // Routing backward finite differences, both normalization modes.
    inline for (.{ true, false }) |norm_flag| {
        var ctx = TestMoeRouteCtx{
            .logits = undefined,
            .g = undefined,
            .norm_topk_prob = norm_flag,
            .route_scale = 1.3,
        };
        rng.fill(ctx.logits[0..], -1.0, 1.0);
        rng.fill(ctx.g[0..], -1.0, 1.0);
        var fwd = try moeRouteForward(std.testing.allocator, ctx.logits[0..], .{
            .tokens = 2,
            .num_experts = 4,
            .top_k = 2,
            .norm_topk_prob = norm_flag,
            .route_scale = 1.3,
        });
        defer fwd.deinit();
        var bw = try moeRouteBackward(std.testing.allocator, &fwd.cache, ctx.g[0..]);
        defer bw.deinit();
        const targets = [_]FdTarget{
            .{ .name = "route.logits", .param = ctx.logits[0..], .analytic = bw.grad_logits },
        };
        try checkFiniteDiff(TestMoeRouteCtx, &ctx, &targets, 1e-3, 2e-3);
    }

    // Combine with shared expert + sigmoid shared gate.
    {
        var ctx = TestMoeCombineCtx{
            .routed_outs = undefined,
            .weights = undefined,
            .x = undefined,
            .shared_gate_w = undefined,
            .shared_out = undefined,
            .g = undefined,
        };
        rng.fill(ctx.routed_outs[0..], -1.0, 1.0);
        rng.fill(ctx.weights[0..], -1.0, 1.0);
        rng.fill(ctx.x[0..], -1.0, 1.0);
        rng.fill(ctx.shared_gate_w[0..], -1.0, 1.0);
        rng.fill(ctx.shared_out[0..], -1.0, 1.0);
        rng.fill(ctx.g[0..], -1.0, 1.0);
        var fwd = try moeCombineForward(
            std.testing.allocator,
            ctx.routed_outs[0..],
            ctx.weights[0..],
            ctx.x[0..],
            ctx.shared_gate_w[0..],
            ctx.shared_out[0..],
            2,
            2,
            3,
        );
        defer fwd.deinit();
        var bw = try moeCombineBackward(std.testing.allocator, &fwd.cache, ctx.g[0..]);
        defer bw.deinit();
        const targets = [_]FdTarget{
            .{ .name = "combine.routed", .param = ctx.routed_outs[0..], .analytic = bw.grad_routed_outs },
            .{ .name = "combine.weights", .param = ctx.weights[0..], .analytic = bw.grad_weights },
            .{ .name = "combine.x", .param = ctx.x[0..], .analytic = bw.grad_x.? },
            .{ .name = "combine.shared_w", .param = ctx.shared_gate_w[0..], .analytic = bw.grad_shared_gate_w.? },
            .{ .name = "combine.shared_out", .param = ctx.shared_out[0..], .analytic = bw.grad_shared_out.? },
        };
        try checkFiniteDiff(TestMoeCombineCtx, &ctx, &targets, 1e-3, 2e-3);

        // Routed-only combine matches the manual weighted sum and has no shared grads.
        var plain = try moeCombineForward(
            std.testing.allocator,
            ctx.routed_outs[0..],
            ctx.weights[0..],
            null,
            null,
            null,
            2,
            2,
            3,
        );
        defer plain.deinit();
        var plain_bw = try moeCombineBackward(std.testing.allocator, &plain.cache, ctx.g[0..]);
        defer plain_bw.deinit();
        try testing.expect(plain_bw.grad_x == null);
        try testing.expect(plain_bw.grad_shared_gate_w == null);
        try testing.expect(plain_bw.grad_shared_out == null);
        for (0..2) |t| {
            for (0..3) |d| {
                var acc: f32 = 0.0;
                for (0..2) |k| {
                    acc += ctx.weights[t * 2 + k] * ctx.routed_outs[(t * 2 + k) * 3 + d];
                }
                try testing.expectApproxEqAbs(@as(f64, acc), @as(f64, plain.out[t * 3 + d]), 1e-6);
            }
        }
    }

    // Full routed MoE block (router linear + top-k + per-token expert SwiGLU + combine).
    {
        var ctx = TestMoeBlockCtx{
            .x = .{ 0.5, -0.2, -0.3, 0.4, 0.1, -0.1 },
            .router_w = .{ 3.0, 1.0, 1.0, 3.0, -2.0, -2.0 },
            .e_gate = undefined,
            .e_up = undefined,
            .e_down = undefined,
            .loss_w = undefined,
        };
        for (0..3) |e| {
            rng.fill(ctx.e_gate[e][0..], -0.6, 0.6);
            rng.fill(ctx.e_up[e][0..], -0.6, 0.6);
            rng.fill(ctx.e_down[e][0..], -0.6, 0.6);
        }
        rng.fill(ctx.loss_w[0..], -1.0, 1.0);

        const experts = ctx.expertWeights();
        var fwd = try moeBlockForward(
            std.testing.allocator,
            ctx.x[0..],
            ctx.router_w[0..],
            experts[0..],
            .{
                .tokens = 3,
                .hidden = 2,
                .inter = 3,
                .num_experts = 3,
                .top_k = 2,
                .norm_topk_prob = true,
                .route_scale = 1.0,
            },
        );
        defer fwd.deinit();
        var bw = try moeBlockBackward(std.testing.allocator, &fwd.cache, ctx.loss_w[0..]);
        defer bw.deinit();

        var targets: [2 + 9]FdTarget = undefined;
        var ti: usize = 0;
        targets[ti] = .{ .name = "moe_block.x", .param = ctx.x[0..], .analytic = bw.grad_x };
        ti += 1;
        targets[ti] = .{ .name = "moe_block.router_w", .param = ctx.router_w[0..], .analytic = bw.grad_router_w };
        ti += 1;
        for (0..3) |e| {
            targets[ti] = .{ .name = "moe_block.gate", .param = ctx.e_gate[e][0..], .analytic = bw.expert_grads[e].w_gate };
            ti += 1;
            targets[ti] = .{ .name = "moe_block.up", .param = ctx.e_up[e][0..], .analytic = bw.expert_grads[e].w_up };
            ti += 1;
            targets[ti] = .{ .name = "moe_block.down", .param = ctx.e_down[e][0..], .analytic = bw.expert_grads[e].w_down };
            ti += 1;
        }
        try checkFiniteDiff(TestMoeBlockCtx, &ctx, targets[0..ti], 1e-3, 2e-3);
    }
}

const TestQkvCtx = struct {
    x: [2 * 3]f32,
    q_w: [4 * 3]f32,
    k_w: [2 * 3]f32,
    v_w: [2 * 3]f32,
    gate_w: [2 * 3]f32,
    gq: [2 * 4]f32,
    gk: [2 * 2]f32,
    gv: [2 * 2]f32,
    gg: [2 * 2]f32,

    fn loss(self: *TestQkvCtx) !f64 {
        var f = try qkvProjectForward(std.testing.allocator, self.x[0..], .{
            .q_w = self.q_w[0..],
            .k_w = self.k_w[0..],
            .v_w = self.v_w[0..],
            .gate_w = self.gate_w[0..],
        }, .{ .tokens = 2, .hidden = 3, .n_q = 2, .n_kv = 1, .head_dim = 2 });
        defer f.deinit();
        return (try dotLoss(f.q, self.gq[0..])) +
            (try dotLoss(f.k, self.gk[0..])) +
            (try dotLoss(f.v, self.gv[0..])) +
            (try dotLoss(f.gate.?, self.gg[0..]));
    }
};

test "qkv projection and lfm3 attention core match finite differences" {
    var rng = TestRng{};
    {
        var ctx = TestQkvCtx{
            .x = undefined,
            .q_w = undefined,
            .k_w = undefined,
            .v_w = undefined,
            .gate_w = undefined,
            .gq = undefined,
            .gk = undefined,
            .gv = undefined,
            .gg = undefined,
        };
        rng.fill(ctx.x[0..], -1.0, 1.0);
        rng.fill(ctx.q_w[0..], -0.6, 0.6);
        rng.fill(ctx.k_w[0..], -0.6, 0.6);
        rng.fill(ctx.v_w[0..], -0.6, 0.6);
        rng.fill(ctx.gate_w[0..], -0.6, 0.6);
        rng.fill(ctx.gq[0..], -1.0, 1.0);
        rng.fill(ctx.gk[0..], -1.0, 1.0);
        rng.fill(ctx.gv[0..], -1.0, 1.0);
        rng.fill(ctx.gg[0..], -1.0, 1.0);
        var fwd = try qkvProjectForward(std.testing.allocator, ctx.x[0..], .{
            .q_w = ctx.q_w[0..],
            .k_w = ctx.k_w[0..],
            .v_w = ctx.v_w[0..],
            .gate_w = ctx.gate_w[0..],
        }, .{ .tokens = 2, .hidden = 3, .n_q = 2, .n_kv = 1, .head_dim = 2 });
        defer fwd.deinit();
        var bw = try qkvProjectBackward(
            std.testing.allocator,
            &fwd.cache,
            ctx.gq[0..],
            ctx.gk[0..],
            ctx.gv[0..],
            ctx.gg[0..],
        );
        defer bw.deinit();
        const targets = [_]FdTarget{
            .{ .name = "qkv.x", .param = ctx.x[0..], .analytic = bw.grad_x },
            .{ .name = "qkv.q_w", .param = ctx.q_w[0..], .analytic = bw.grad_q_w },
            .{ .name = "qkv.k_w", .param = ctx.k_w[0..], .analytic = bw.grad_k_w },
            .{ .name = "qkv.v_w", .param = ctx.v_w[0..], .analytic = bw.grad_v_w },
            .{ .name = "qkv.gate_w", .param = ctx.gate_w[0..], .analytic = bw.grad_gate_w.? },
        };
        try checkFiniteDiff(TestQkvCtx, &ctx, &targets, 1e-3, 2e-3);

        // Optional gate projection absent.
        var no_gate = try qkvProjectForward(std.testing.allocator, ctx.x[0..], .{
            .q_w = ctx.q_w[0..],
            .k_w = ctx.k_w[0..],
            .v_w = ctx.v_w[0..],
        }, .{ .tokens = 2, .hidden = 3, .n_q = 2, .n_kv = 1, .head_dim = 2 });
        defer no_gate.deinit();
        try testing.expect(no_gate.gate == null);
        var no_gate_bw = try qkvProjectBackward(
            std.testing.allocator,
            &no_gate.cache,
            ctx.gq[0..],
            ctx.gk[0..],
            ctx.gv[0..],
            null,
        );
        defer no_gate_bw.deinit();
        try testing.expect(no_gate_bw.grad_gate_w == null);
    }

    // Attention core: qk RMSNorm + partial RoPE + causal SDPA with sigmoid gate.
    {
        const positions = [_]u32{ 0, 1, 2 };
        const core_opts = Lfm3AttnCoreOptions{
            .tokens = 3,
            .n_q = 2,
            .n_kv = 1,
            .head_dim = 4,
            .causal = true,
            .window = 0,
            .rope_angles = 1,
            .rope_theta = 10000.0,
            .eps = 1e-5,
            .positions = &positions,
        };
        var q_raw: [3 * 2 * 4]f32 = undefined;
        var k_raw: [3 * 1 * 4]f32 = undefined;
        var v: [3 * 1 * 4]f32 = undefined;
        var gate: [3 * 2]f32 = undefined;
        var qnw: [4]f32 = undefined;
        var knw: [4]f32 = undefined;
        var g_out: [3 * 2 * 4]f32 = undefined;
        rng.fill(q_raw[0..], -1.0, 1.0);
        rng.fill(k_raw[0..], -1.0, 1.0);
        rng.fill(v[0..], -1.0, 1.0);
        rng.fill(gate[0..], -1.0, 1.0);
        rng.fill(qnw[0..], 0.5, 1.5);
        rng.fill(knw[0..], 0.5, 1.5);
        rng.fill(g_out[0..], -1.0, 1.0);

        var fwd = try lfm3AttnCoreForward(std.testing.allocator, q_raw[0..], k_raw[0..], v[0..], gate[0..], qnw[0..], knw[0..], core_opts);
        defer fwd.deinit();
        var bw = try lfm3AttnCoreBackward(std.testing.allocator, &fwd.cache, g_out[0..]);
        defer bw.deinit();
        const targets = [_]FdTarget{
            .{ .name = "core.q_raw", .param = q_raw[0..], .analytic = bw.grad_q_raw },
            .{ .name = "core.k_raw", .param = k_raw[0..], .analytic = bw.grad_k_raw },
            .{ .name = "core.v", .param = v[0..], .analytic = bw.grad_v },
            .{ .name = "core.gate", .param = gate[0..], .analytic = bw.grad_gate.? },
            .{ .name = "core.q_norm_w", .param = qnw[0..], .analytic = bw.grad_q_norm_w },
            .{ .name = "core.k_norm_w", .param = knw[0..], .analytic = bw.grad_k_norm_w },
        };

        // Check FD with an inline context that calls the same core op.
        const CoreCheck = struct {
            q_raw: []f32,
            k_raw: []f32,
            v: []f32,
            gate: []f32,
            qnw: []f32,
            knw: []f32,
            g_out: []f32,
            positions: []const u32,
            fn loss(self: *@This()) !f64 {
                var f = try lfm3AttnCoreForward(
                    std.testing.allocator,
                    self.q_raw,
                    self.k_raw,
                    self.v,
                    self.gate,
                    self.qnw,
                    self.knw,
                    .{
                        .tokens = 3,
                        .n_q = 2,
                        .n_kv = 1,
                        .head_dim = 4,
                        .causal = true,
                        .window = 0,
                        .rope_angles = 1,
                        .rope_theta = 10000.0,
                        .eps = 1e-5,
                        .positions = self.positions,
                    },
                );
                defer f.deinit();
                return dotLoss(f.out, self.g_out);
            }
        };
        var check_ctx = CoreCheck{
            .q_raw = q_raw[0..],
            .k_raw = k_raw[0..],
            .v = v[0..],
            .gate = gate[0..],
            .qnw = qnw[0..],
            .knw = knw[0..],
            .g_out = g_out[0..],
            .positions = &positions,
        };
        try checkFiniteDiff(CoreCheck, &check_ctx, &targets, 1e-3, 2e-3);

        // Causal forward: changing the last token cannot affect earlier token outputs.
        var q2 = q_raw;
        var k2 = k_raw;
        var v2 = v;
        var gate2 = gate;
        for (0..8) |d| {
            q2[2 * 8 + d] += 0.7;
        }
        for (0..4) |d| {
            k2[2 * 4 + d] += 0.9;
            v2[2 * 4 + d] -= 1.1;
        }
        gate2[5] += 0.8;
        var fwd2 = try lfm3AttnCoreForward(std.testing.allocator, q2[0..], k2[0..], v2[0..], gate2[0..], qnw[0..], knw[0..], core_opts);
        defer fwd2.deinit();
        for (0..2 * 2 * 4) |i| {
            try testing.expectApproxEqAbs(@as(f64, fwd.out[i]), @as(f64, fwd2.out[i]), 1e-6);
        }
        // Causal backward: only token 0 receives loss -> future k/v/gate grads are exactly zero.
        var g_only0: [3 * 2 * 4]f32 = @splat(0.0);
        g_only0[0] = 1.0;
        g_only0[1] = -0.3;
        g_only0[2] = 0.5;
        g_only0[3] = 0.2;
        var bw_causal = try lfm3AttnCoreBackward(std.testing.allocator, &fwd.cache, g_only0[0..]);
        defer bw_causal.deinit();
        for (1 * 4..3 * 4) |i| {
            try testing.expectEqual(@as(f32, 0.0), bw_causal.grad_k_raw[i]);
            try testing.expectEqual(@as(f32, 0.0), bw_causal.grad_v[i]);
        }
        for (1 * 2..3 * 2) |i| {
            try testing.expectEqual(@as(f32, 0.0), bw_causal.grad_gate.?[i]);
        }
        // Sliding window 1: each query only sees itself.
        const win_opts = Lfm3AttnCoreOptions{
            .tokens = 3,
            .n_q = 2,
            .n_kv = 1,
            .head_dim = 4,
            .causal = true,
            .window = 1,
            .rope_angles = 1,
            .rope_theta = 10000.0,
            .eps = 1e-5,
            .positions = &positions,
        };
        var fwd_win = try lfm3AttnCoreForward(std.testing.allocator, q_raw[0..], k_raw[0..], v[0..], gate[0..], qnw[0..], knw[0..], win_opts);
        defer fwd_win.deinit();
        for (0..3) |t| {
            for (0..2) |qh| {
                const gv = 1.0 / (1.0 + @exp(-@as(f64, gate[t * 2 + qh])));
                for (0..4) |d| {
                    const expected = @as(f64, v[t * 4 + d]) * gv;
                    try testing.expectApproxEqAbs(expected, @as(f64, fwd_win.out[(t * 2 + qh) * 4 + d]), 1e-5);
                }
            }
        }
    }
}

const TestFullAttnCtx = struct {
    x: [3 * 4]f32,
    q_w: [4 * 4]f32,
    k_w: [2 * 4]f32,
    v_w: [2 * 4]f32,
    gate_w: [2 * 4]f32,
    o_w: [4 * 4]f32,
    q_norm_w: [2]f32,
    k_norm_w: [2]f32,
    g: [3 * 4]f32,
    const positions = [_]u32{ 0, 1, 2 };

    fn loss(self: *TestFullAttnCtx) !f64 {
        var f = try lfm3AttentionForward(
            std.testing.allocator,
            self.x[0..],
            .{
                .q_w = self.q_w[0..],
                .k_w = self.k_w[0..],
                .v_w = self.v_w[0..],
                .gate_w = self.gate_w[0..],
                .o_w = self.o_w[0..],
                .q_norm_w = self.q_norm_w[0..],
                .k_norm_w = self.k_norm_w[0..],
            },
            .{
                .tokens = 3,
                .hidden = 4,
                .n_q = 2,
                .n_kv = 1,
                .head_dim = 2,
                .causal = true,
                .window = 0,
                .rope_angles = 1,
                .rope_theta = 10000.0,
                .eps = 1e-5,
                .positions = &positions,
            },
        );
        defer f.deinit();
        return dotLoss(f.out, self.g[0..]);
    }
};

test "full lfm3 attention layer matches finite differences" {
    var rng = TestRng{};
    var ctx = TestFullAttnCtx{
        .x = undefined,
        .q_w = undefined,
        .k_w = undefined,
        .v_w = undefined,
        .gate_w = undefined,
        .o_w = undefined,
        .q_norm_w = undefined,
        .k_norm_w = undefined,
        .g = undefined,
    };
    rng.fill(ctx.x[0..], -0.8, 0.8);
    rng.fill(ctx.q_w[0..], -0.5, 0.5);
    rng.fill(ctx.k_w[0..], -0.5, 0.5);
    rng.fill(ctx.v_w[0..], -0.5, 0.5);
    rng.fill(ctx.gate_w[0..], -0.5, 0.5);
    rng.fill(ctx.o_w[0..], -0.5, 0.5);
    rng.fill(ctx.q_norm_w[0..], 0.5, 1.5);
    rng.fill(ctx.k_norm_w[0..], 0.5, 1.5);
    rng.fill(ctx.g[0..], -1.0, 1.0);
    var fwd = try lfm3AttentionForward(
        std.testing.allocator,
        ctx.x[0..],
        .{
            .q_w = ctx.q_w[0..],
            .k_w = ctx.k_w[0..],
            .v_w = ctx.v_w[0..],
            .gate_w = ctx.gate_w[0..],
            .o_w = ctx.o_w[0..],
            .q_norm_w = ctx.q_norm_w[0..],
            .k_norm_w = ctx.k_norm_w[0..],
        },
        .{
            .tokens = 3,
            .hidden = 4,
            .n_q = 2,
            .n_kv = 1,
            .head_dim = 2,
            .causal = true,
            .window = 0,
            .rope_angles = 1,
            .rope_theta = 10000.0,
            .eps = 1e-5,
            .positions = &TestFullAttnCtx.positions,
        },
    );
    defer fwd.deinit();
    var bw = try lfm3AttentionBackward(std.testing.allocator, &fwd.cache, ctx.g[0..]);
    defer bw.deinit();
    const targets = [_]FdTarget{
        .{ .name = "attn.x", .param = ctx.x[0..], .analytic = bw.grad_x },
        .{ .name = "attn.q_w", .param = ctx.q_w[0..], .analytic = bw.grad_q_w },
        .{ .name = "attn.k_w", .param = ctx.k_w[0..], .analytic = bw.grad_k_w },
        .{ .name = "attn.v_w", .param = ctx.v_w[0..], .analytic = bw.grad_v_w },
        .{ .name = "attn.gate_w", .param = ctx.gate_w[0..], .analytic = bw.grad_gate_w.? },
        .{ .name = "attn.o_w", .param = ctx.o_w[0..], .analytic = bw.grad_o_w },
        .{ .name = "attn.q_norm_w", .param = ctx.q_norm_w[0..], .analytic = bw.grad_q_norm_w },
        .{ .name = "attn.k_norm_w", .param = ctx.k_norm_w[0..], .analytic = bw.grad_k_norm_w },
    };
    try checkFiniteDiff(TestFullAttnCtx, &ctx, &targets, 1e-3, 2e-3);
}

const TestBlockCtx = struct {
    x: [3 * 4]f32,
    op_norm_w: [4]f32,
    q_w: [4 * 4]f32,
    k_w: [2 * 4]f32,
    v_w: [2 * 4]f32,
    gate_w: [2 * 4]f32,
    o_w: [4 * 4]f32,
    q_norm_w: [2]f32,
    k_norm_w: [2]f32,
    post_op_norm_w: [4]f32,
    ffn_norm_w: [4]f32,
    w1: [5 * 4]f32,
    w3: [5 * 4]f32,
    w2: [4 * 5]f32,
    post_ffn_norm_w: [4]f32,
    loss_w: [3 * 4]f32,
    const positions = [_]u32{ 0, 1, 2 };

    fn loss(self: *TestBlockCtx) !f64 {
        var h1 = try rmsNormForward(std.testing.allocator, self.x[0..], self.op_norm_w[0..], 3, 4, 1e-5);
        defer h1.deinit();
        var attn = try lfm3AttentionForward(
            std.testing.allocator,
            h1.out,
            .{
                .q_w = self.q_w[0..],
                .k_w = self.k_w[0..],
                .v_w = self.v_w[0..],
                .gate_w = self.gate_w[0..],
                .o_w = self.o_w[0..],
                .q_norm_w = self.q_norm_w[0..],
                .k_norm_w = self.k_norm_w[0..],
            },
            .{
                .tokens = 3,
                .hidden = 4,
                .n_q = 2,
                .n_kv = 1,
                .head_dim = 2,
                .causal = true,
                .window = 0,
                .rope_angles = 1,
                .rope_theta = 10000.0,
                .eps = 1e-5,
                .positions = &positions,
            },
        );
        defer attn.deinit();
        var post1 = try rmsNormForward(std.testing.allocator, attn.out, self.post_op_norm_w[0..], 3, 4, 1e-5);
        defer post1.deinit();
        var x1: [3 * 4]f32 = undefined;
        for (x1[0..], self.x[0..], post1.out) |*o, a, b| o.* = a + b;
        var mlp = try swigluMlpForward(
            std.testing.allocator,
            x1[0..],
            .{
                .norm_w = self.ffn_norm_w[0..],
                .w1 = self.w1[0..],
                .w3 = self.w3[0..],
                .w2 = self.w2[0..],
            },
            .{ .tokens = 3, .hidden = 4, .inter = 5, .eps = 1e-5 },
        );
        defer mlp.deinit();
        var post2 = try rmsNormForward(std.testing.allocator, mlp.out, self.post_ffn_norm_w[0..], 3, 4, 1e-5);
        defer post2.deinit();
        var out: [3 * 4]f32 = undefined;
        for (out[0..], x1[0..], post2.out) |*o, a, b| o.* = a + b;
        return dotLoss(out[0..], self.loss_w[0..]);
    }
};

test "one-block lfm3 forward backward smoke test" {
    var rng = TestRng{};
    var ctx = TestBlockCtx{
        .x = undefined,
        .op_norm_w = undefined,
        .q_w = undefined,
        .k_w = undefined,
        .v_w = undefined,
        .gate_w = undefined,
        .o_w = undefined,
        .q_norm_w = undefined,
        .k_norm_w = undefined,
        .post_op_norm_w = undefined,
        .ffn_norm_w = undefined,
        .w1 = undefined,
        .w3 = undefined,
        .w2 = undefined,
        .post_ffn_norm_w = undefined,
        .loss_w = undefined,
    };
    rng.fill(ctx.x[0..], -0.8, 0.8);
    rng.fill(ctx.op_norm_w[0..], 0.5, 1.5);
    rng.fill(ctx.q_w[0..], -0.5, 0.5);
    rng.fill(ctx.k_w[0..], -0.5, 0.5);
    rng.fill(ctx.v_w[0..], -0.5, 0.5);
    rng.fill(ctx.gate_w[0..], -0.5, 0.5);
    rng.fill(ctx.o_w[0..], -0.5, 0.5);
    rng.fill(ctx.q_norm_w[0..], 0.5, 1.5);
    rng.fill(ctx.k_norm_w[0..], 0.5, 1.5);
    rng.fill(ctx.post_op_norm_w[0..], 0.5, 1.5);
    rng.fill(ctx.ffn_norm_w[0..], 0.5, 1.5);
    rng.fill(ctx.w1[0..], -0.5, 0.5);
    rng.fill(ctx.w3[0..], -0.5, 0.5);
    rng.fill(ctx.w2[0..], -0.5, 0.5);
    rng.fill(ctx.post_ffn_norm_w[0..], 0.5, 1.5);
    rng.fill(ctx.loss_w[0..], -1.0, 1.0);

    var h1 = try rmsNormForward(std.testing.allocator, ctx.x[0..], ctx.op_norm_w[0..], 3, 4, 1e-5);
    defer h1.deinit();
    var attn = try lfm3AttentionForward(
        std.testing.allocator,
        h1.out,
        .{
            .q_w = ctx.q_w[0..],
            .k_w = ctx.k_w[0..],
            .v_w = ctx.v_w[0..],
            .gate_w = ctx.gate_w[0..],
            .o_w = ctx.o_w[0..],
            .q_norm_w = ctx.q_norm_w[0..],
            .k_norm_w = ctx.k_norm_w[0..],
        },
        .{
            .tokens = 3,
            .hidden = 4,
            .n_q = 2,
            .n_kv = 1,
            .head_dim = 2,
            .causal = true,
            .window = 0,
            .rope_angles = 1,
            .rope_theta = 10000.0,
            .eps = 1e-5,
            .positions = &TestBlockCtx.positions,
        },
    );
    defer attn.deinit();
    var post1 = try rmsNormForward(std.testing.allocator, attn.out, ctx.post_op_norm_w[0..], 3, 4, 1e-5);
    defer post1.deinit();
    var x1: [3 * 4]f32 = undefined;
    for (x1[0..], ctx.x[0..], post1.out) |*o, a, b| o.* = a + b;
    var mlp = try swigluMlpForward(
        std.testing.allocator,
        x1[0..],
        .{
            .norm_w = ctx.ffn_norm_w[0..],
            .w1 = ctx.w1[0..],
            .w3 = ctx.w3[0..],
            .w2 = ctx.w2[0..],
        },
        .{ .tokens = 3, .hidden = 4, .inter = 5, .eps = 1e-5 },
    );
    defer mlp.deinit();
    var post2 = try rmsNormForward(std.testing.allocator, mlp.out, ctx.post_ffn_norm_w[0..], 3, 4, 1e-5);
    defer post2.deinit();
    var out: [3 * 4]f32 = undefined;
    for (out[0..], x1[0..], post2.out) |*o, a, b| o.* = a + b;
    _ = try dotLoss(out[0..], ctx.loss_w[0..]);

    // Backward through the whole block.
    var post2_bw = try rmsNormBackward(std.testing.allocator, &post2.cache, ctx.loss_w[0..]);
    defer post2_bw.deinit();
    var mlp_bw = try swigluMlpBackward(std.testing.allocator, &mlp.cache, post2_bw.grad_x);
    defer mlp_bw.deinit();
    var grad_x1: [3 * 4]f32 = undefined;
    for (grad_x1[0..], ctx.loss_w[0..], mlp_bw.grad_x) |*o, a, b| o.* = toF32(toF64(a) + toF64(b));
    var post1_bw = try rmsNormBackward(std.testing.allocator, &post1.cache, grad_x1[0..]);
    defer post1_bw.deinit();
    var attn_bw = try lfm3AttentionBackward(std.testing.allocator, &attn.cache, post1_bw.grad_x);
    defer attn_bw.deinit();
    var h1_bw = try rmsNormBackward(std.testing.allocator, &h1.cache, attn_bw.grad_x);
    defer h1_bw.deinit();
    var grad_x: [3 * 4]f32 = undefined;
    for (grad_x[0..], grad_x1[0..], h1_bw.grad_x) |*o, a, b| o.* = toF32(toF64(a) + toF64(b));

    const targets = [_]FdTarget{
        .{ .name = "block.x", .param = ctx.x[0..], .analytic = grad_x[0..] },
        .{ .name = "block.op_norm", .param = ctx.op_norm_w[0..], .analytic = h1_bw.grad_w },
        .{ .name = "block.q_w", .param = ctx.q_w[0..], .analytic = attn_bw.grad_q_w },
        .{ .name = "block.k_w", .param = ctx.k_w[0..], .analytic = attn_bw.grad_k_w },
        .{ .name = "block.v_w", .param = ctx.v_w[0..], .analytic = attn_bw.grad_v_w },
        .{ .name = "block.gate_w", .param = ctx.gate_w[0..], .analytic = attn_bw.grad_gate_w.? },
        .{ .name = "block.o_w", .param = ctx.o_w[0..], .analytic = attn_bw.grad_o_w },
        .{ .name = "block.q_norm_w", .param = ctx.q_norm_w[0..], .analytic = attn_bw.grad_q_norm_w },
        .{ .name = "block.k_norm_w", .param = ctx.k_norm_w[0..], .analytic = attn_bw.grad_k_norm_w },
        .{ .name = "block.post_op_norm", .param = ctx.post_op_norm_w[0..], .analytic = post1_bw.grad_w },
        .{ .name = "block.ffn_norm", .param = ctx.ffn_norm_w[0..], .analytic = mlp_bw.grad_norm_w },
        .{ .name = "block.w1", .param = ctx.w1[0..], .analytic = mlp_bw.grad_w1 },
        .{ .name = "block.w3", .param = ctx.w3[0..], .analytic = mlp_bw.grad_w3 },
        .{ .name = "block.w2", .param = ctx.w2[0..], .analytic = mlp_bw.grad_w2 },
        .{ .name = "block.post_ffn_norm", .param = ctx.post_ffn_norm_w[0..], .analytic = post2_bw.grad_w },
    };
    try checkFiniteDiff(TestBlockCtx, &ctx, &targets, 1e-3, 2e-3);
}
