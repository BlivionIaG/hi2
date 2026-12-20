// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the hix2 project
//! Reference CPU differentiable operators for DeepSeek-V4.1 layer QAD.
//!
//! Every operator takes plain f32 slices/shapes, returns a forward result that
//! owns a saved-context cache, and exposes a matching backward that takes
//! explicit upstream f32 gradient slices and returns explicit input/parameter
//! gradient buffers. Nothing here depends on an external autograd engine or
//! any other project module; this file imports only `std` and can be tested
//! directly with:
//!
//!   zig test src/quantizer/port/qad_dsv41_ops.zig
//!
//! Operators covered (matching the DeepSeek-V4.1 config):
//! - Interleaved (GPT-J) partial RoPE over the last `rope_dim` of each head
//!   (last 64 of 512 for attention and 128 for the indexer), YaRN factor 16
//!   beta_fast 32 / beta_slow 1 over original_max_position_embeddings 65536,
//!   compress theta 160000, plain theta 10000 for SWA layers, plus inverse
//!   RoPE and backward (transpose rotation).
//! - mHC pre (`hc_mult` 4, 20 Sinkhorn iterations, eps 1e-6): flatten streams,
//!   RMS-scale the projection mixes, sigmoid pre/post gates, row-softmax +
//!   Sinkhorn comb matrix, collapse to the layer input stream wiring, and the
//!   post residual update `comb^T @ residual + post * x`.
//! - KV compressor ratio 1/2: per-channel softmax-gated pooling over the
//!   group rows, then RMSNorm (`rms_norm_eps` 1e-20 in the real config; any
//!   supplied eps is honored).
//! - Sparse MLA: 64 query heads / 1 shared latent KV head / 512 dims over a
//!   causal sliding window of 128 SWA rows plus external top-k compressed KV
//!   indices, with a per-head attention sink and full backward.
//! - Grouped attention output projection `wo_a` (8 groups x 8 heads) and
//!   `wo_b`, both differentiable.
//! - `sqrtsoftplus` `noaux_tc` biased top-k router (`top_k` 6, normalized
//!   weights scaled by 1.5, unbiased selected scores, bias steering selection
//!   only) with `dL/dlogits`.
//! - Clamped SwiGLU (`swiglu_limit` 10: gate clamped above +limit, up clamped
//!   to [-limit, +limit]).
//! - Engram n-gram hash, frozen in-memory row gather (no mmap / no table
//!   gradient), and gated residual forward/backward with the training kernel's
//!   signed-sqrt sigmoid gate.
//!
//! Precision: tensors and caches are f32; dot products, reductions, softmax,
//! Sinkhorn stages, and backward accumulations use f64 intermediates cast
//! back to f32 at tensor writes.

const std = @import("std");
const builtin = @import("builtin");
const Allocator = std.mem.Allocator;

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
    if (x >= 0.0) {
        return 1.0 / (1.0 + @exp(-x));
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

fn copyF32(allocator: Allocator, src: []const f32) ![]f32 {
    return allocator.dupe(f32, src);
}

fn copyOptF32(allocator: Allocator, src: ?[]const f32) !?[]f32 {
    if (src) |s| {
        const c = try copyF32(allocator, s);
        return c;
    }
    return null;
}

fn freeOptF32(allocator: Allocator, opt: ?[]f32) void {
    if (opt) |s| allocator.free(s);
}

fn expectFiniteSlice(slice: []const f32) !void {
    for (slice) |v| {
        if (!std.math.isFinite(v)) return error.NonFiniteOutput;
    }
}

// ---------------------------------------------------------------------------
// Interleaved partial RoPE with YaRN scaling + inverse + backward
// ---------------------------------------------------------------------------

pub const RopeScaling = struct {
    /// RoPE base theta.
    theta: f32 = 10_000.0,
    /// YaRN scaling factor; 1.0 disables interpolation (plain RoPE).
    factor: f32 = 1.0,
    /// YaRN correction range bounds (in rotations).
    beta_fast: f32 = 32.0,
    beta_slow: f32 = 1.0,
    /// Original context length for YaRN correction dims.
    original_max_position_embeddings: usize = 65_536,
    /// Magnitude multiplier applied to cos/sin. DeepSeek-V4.1 sets
    /// mscale/mscale_all_dim to 0, which evaluates to 1.0.
    magnitude: f32 = 1.0,

    /// DeepSeek-V4.1 SWA-only layer (compress_ratio == 0): plain RoPE.
    pub const dsv41_plain = RopeScaling{
        .theta = 10_000.0,
        .factor = 1.0,
        .beta_fast = 32.0,
        .beta_slow = 1.0,
        .original_max_position_embeddings = 1_048_576,
        .magnitude = 1.0,
    };

    /// DeepSeek-V4.1 compressed-KV layer (compress_ratio 1 or 2).
    pub const dsv41_compress = RopeScaling{
        .theta = 160_000.0,
        .factor = 16.0,
        .beta_fast = 32.0,
        .beta_slow = 1.0,
        .original_max_position_embeddings = 65_536,
        .magnitude = 1.0,
    };
};

pub const RopeOptions = struct {
    n_heads: usize,
    /// Full per-head width (512 attention / 128 indexer).
    head_dim: usize,
    /// Rotated tail width (64 in DeepSeek-V4.1).
    rope_dim: usize = 64,
    /// Absolute position per token.
    positions: []const u32,
    /// False = forward rotation, true = inverse rotation (negated sin).
    inverse: bool = false,
    scaling: RopeScaling = .{},
};

pub const RopeCache = struct {
    allocator: Allocator,
    tokens: usize,
    n_heads: usize,
    head_dim: usize,
    rope_dim: usize,
    inverse: bool,
    cos: []f32, // [tokens, rope_dim / 2]
    sin: []f32, // [tokens, rope_dim / 2]

    pub fn deinit(self: *RopeCache) void {
        self.allocator.free(self.cos);
        self.allocator.free(self.sin);
        self.* = undefined;
    }
};

pub const RopeForward = struct {
    out: []f32, // [tokens, n_heads, head_dim]
    cache: RopeCache,

    pub fn deinit(self: *RopeForward) void {
        self.cache.allocator.free(self.out);
        self.cache.deinit();
        self.* = undefined;
    }
};

pub const RopeGrads = struct {
    allocator: Allocator,
    grad_x: []f32, // [tokens, n_heads, head_dim]

    pub fn deinit(self: *RopeGrads) void {
        self.allocator.free(self.grad_x);
        self.* = undefined;
    }
};

fn yarnFindCorrectionDim(
    num_rotations: f64,
    dim: f64,
    base: f64,
    max_position_embeddings: f64,
) f64 {
    return (dim * @log(max_position_embeddings / (num_rotations * 2.0 * std.math.pi))) /
        (2.0 * @log(base));
}

fn ropeInvFreq(out: []f64, scaling: RopeScaling) !void {
    if (out.len == 0) return error.InvalidShape;
    if (!std.math.isFinite(scaling.theta) or scaling.theta <= 1.0) return error.InvalidConfig;
    if (!std.math.isFinite(scaling.factor) or scaling.factor <= 0.0) return error.InvalidConfig;
    if (!std.math.isFinite(scaling.beta_fast) or scaling.beta_fast <= 0.0) return error.InvalidConfig;
    if (!std.math.isFinite(scaling.beta_slow) or scaling.beta_slow <= 0.0) return error.InvalidConfig;
    if (!std.math.isFinite(scaling.magnitude)) return error.InvalidConfig;
    if (scaling.original_max_position_embeddings == 0) return error.InvalidConfig;

    const pairs = out.len;
    const dim_f: f64 = @floatFromInt(pairs * 2);
    const theta = toF64(scaling.theta);
    const factor = toF64(scaling.factor);
    const max_pos: f64 = @floatFromInt(scaling.original_max_position_embeddings);

    // Mirrors vLLM's yarn_find_correction_range(truncate=True):
    // low = floor(find(beta_fast)), high = ceil(find(beta_slow)),
    // then clamped to [0, rot_dim - 1].
    var low = @floor(yarnFindCorrectionDim(toF64(scaling.beta_fast), dim_f, theta, max_pos));
    var high = @ceil(yarnFindCorrectionDim(toF64(scaling.beta_slow), dim_f, theta, max_pos));
    low = @max(low, 0.0);
    high = @min(high, dim_f - 1.0);
    if (low == high) high += 0.001;

    for (0..pairs) |i| {
        const exp = 2.0 * @as(f64, @floatFromInt(i)) / dim_f;
        const pos_freq = std.math.pow(f64, theta, exp);
        const extrap = 1.0 / pos_freq;
        const interp = 1.0 / (factor * pos_freq);
        const linear = (@as(f64, @floatFromInt(i)) - low) / (high - low);
        const ramp = @min(@max(linear, 0.0), 1.0);
        // inv_freq_mask = 1 - ramp; inv_freq = interp*(1 - mask) + extrap*mask
        const inv_freq_mask = 1.0 - ramp;
        out[i] = interp * (1.0 - inv_freq_mask) + extrap * inv_freq_mask;
    }
}

fn buildRopeCosSin(
    allocator: Allocator,
    positions: []const u32,
    rope_dim: usize,
    scaling: RopeScaling,
) !struct { cos: []f32, sin: []f32 } {
    const pairs = rope_dim / 2;
    const tokens = positions.len;
    const inv_freq = try allocator.alloc(f64, pairs);
    defer allocator.free(inv_freq);
    try ropeInvFreq(inv_freq, scaling);

    const cos = try allocator.alloc(f32, tokens * pairs);
    errdefer allocator.free(cos);
    const sin = try allocator.alloc(f32, tokens * pairs);
    errdefer allocator.free(sin);
    const magnitude = toF64(scaling.magnitude);
    for (0..tokens) |t| {
        const pos: f64 = @floatFromInt(positions[t]);
        for (0..pairs) |i| {
            const angle = pos * inv_freq[i];
            cos[t * pairs + i] = toF32(@cos(angle) * magnitude);
            sin[t * pairs + i] = toF32(@sin(angle) * magnitude);
        }
    }
    return .{ .cos = cos, .sin = sin };
}

fn ropeApply(
    allocator: Allocator,
    x: []const f32,
    opts: RopeOptions,
    inverse: bool,
) !RopeForward {
    if (opts.n_heads == 0 or opts.head_dim == 0) return error.InvalidShape;
    if (opts.rope_dim == 0 or (opts.rope_dim & 1) != 0) return error.InvalidShape;
    if (opts.rope_dim > opts.head_dim) return error.InvalidShape;
    const tokens = opts.positions.len;
    if (tokens == 0) return error.InvalidShape;
    if (x.len != tokens * opts.n_heads * opts.head_dim) return error.InvalidShape;

    const built = try buildRopeCosSin(allocator, opts.positions, opts.rope_dim, opts.scaling);
    errdefer {
        allocator.free(built.cos);
        allocator.free(built.sin);
    }
    const out = try allocator.alloc(f32, x.len);
    errdefer allocator.free(out);

    const pairs = opts.rope_dim / 2;
    const offset = opts.head_dim - opts.rope_dim;
    for (0..tokens) |t| {
        for (0..opts.n_heads) |h| {
            const base = (t * opts.n_heads + h) * opts.head_dim;
            @memcpy(out[base .. base + offset], x[base .. base + offset]);
            for (0..pairs) |p| {
                const even = base + offset + 2 * p;
                const odd = even + 1;
                const xe = toF64(x[even]);
                const xo = toF64(x[odd]);
                const c = toF64(built.cos[t * pairs + p]);
                const s_raw = toF64(built.sin[t * pairs + p]);
                const s = if (inverse) -s_raw else s_raw;
                out[even] = toF32(xe * c - xo * s);
                out[odd] = toF32(xe * s + xo * c);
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
            .rope_dim = opts.rope_dim,
            .inverse = inverse,
            .cos = built.cos,
            .sin = built.sin,
        },
    };
}

/// Interleaved (GPT-J) partial RoPE over the last `rope_dim` dims.
pub fn ropeForward(allocator: Allocator, x: []const f32, opts: RopeOptions) !RopeForward {
    return ropeApply(allocator, x, opts, opts.inverse);
}

/// Inverse interleaved partial RoPE (rotates by the negated angle).
pub fn inverseRopeForward(allocator: Allocator, x: []const f32, opts: RopeOptions) !RopeForward {
    return ropeApply(allocator, x, opts, true);
}

/// Backward of `ropeForward` / `inverseRopeForward`: the transpose rotation.
pub fn ropeBackward(
    allocator: Allocator,
    cache: *const RopeCache,
    grad_out: []const f32,
) !RopeGrads {
    const expected = cache.tokens * cache.n_heads * cache.head_dim;
    if (grad_out.len != expected) return error.InvalidShape;
    const grad_x = try allocator.alloc(f32, expected);
    errdefer allocator.free(grad_x);

    const pairs = cache.rope_dim / 2;
    const offset = cache.head_dim - cache.rope_dim;
    for (0..cache.tokens) |t| {
        for (0..cache.n_heads) |h| {
            const base = (t * cache.n_heads + h) * cache.head_dim;
            @memcpy(grad_x[base .. base + offset], grad_out[base .. base + offset]);
            for (0..pairs) |p| {
                const even = base + offset + 2 * p;
                const odd = even + 1;
                const ge = toF64(grad_out[even]);
                const go = toF64(grad_out[odd]);
                const c = toF64(cache.cos[t * pairs + p]);
                const s_raw = toF64(cache.sin[t * pairs + p]);
                const s = if (cache.inverse) -s_raw else s_raw;
                grad_x[even] = toF32(ge * c + go * s);
                grad_x[odd] = toF32(-ge * s + go * c);
            }
        }
    }
    return .{ .allocator = allocator, .grad_x = grad_x };
}

// ---------------------------------------------------------------------------
// mHC pre / Sinkhorn / post / collapse / final head collapse
// ---------------------------------------------------------------------------

pub const MhcPreOptions = struct {
    tokens: usize,
    hc_mult: usize = 4,
    hidden_size: usize,
    rms_eps: f32 = 1e-20,
    /// Added after the sigmoid on pre_mix (DeepSeek-V4.1 hc_eps = 1e-6).
    pre_eps: f32 = 1e-6,
    /// Sinkhorn epsilon (DeepSeek-V4.1 hc_eps = 1e-6).
    sinkhorn_eps: f32 = 1e-6,
    /// Multiplier on the sigmoid post_mix (2.0 in DeepSeek-V4.1).
    post_mult: f32 = 2.0,
    sinkhorn_iters: usize = 20,
};

pub const MhcPreCache = struct {
    allocator: Allocator,
    opts: MhcPreOptions,
    residual: []f32, // [T, hc, hidden]
    fn_mat: []f32, // [mix_hc, hc * hidden]
    hc_scale: []f32, // [3]
    hc_base: []f32, // [mix_hc]
    pre_mix: []f32, // [T, hc]
    post_mix: []f32, // [T, hc]
    comb_mix: []f32, // [T, hc, hc]

    pub fn deinit(self: *MhcPreCache) void {
        self.allocator.free(self.residual);
        self.allocator.free(self.fn_mat);
        self.allocator.free(self.hc_scale);
        self.allocator.free(self.hc_base);
        self.allocator.free(self.pre_mix);
        self.allocator.free(self.post_mix);
        self.allocator.free(self.comb_mix);
        self.* = undefined;
    }
};

pub const MhcPreForward = struct {
    post_mix: []f32, // [T, hc]
    comb_mix: []f32, // [T, hc, hc]
    layer_input: []f32, // [T, hidden]
    cache: MhcPreCache,

    pub fn deinit(self: *MhcPreForward) void {
        self.cache.allocator.free(self.post_mix);
        self.cache.allocator.free(self.comb_mix);
        self.cache.allocator.free(self.layer_input);
        self.cache.deinit();
        self.* = undefined;
    }
};

pub const MhcPreOutputGrads = struct {
    grad_post: []const f32, // [T, hc]
    grad_comb: []const f32, // [T, hc, hc]
    grad_layer_input: []const f32, // [T, hidden]
};

pub const MhcPreGrads = struct {
    allocator: Allocator,
    grad_residual: []f32, // [T, hc, hidden]
    grad_fn: []f32, // [mix_hc, hc * hidden]
    grad_hc_scale: []f32, // [3]
    grad_hc_base: []f32, // [mix_hc]

    pub fn deinit(self: *MhcPreGrads) void {
        self.allocator.free(self.grad_residual);
        self.allocator.free(self.grad_fn);
        self.allocator.free(self.grad_hc_scale);
        self.allocator.free(self.grad_hc_base);
        self.* = undefined;
    }
};

fn mhcMixCount(hc: usize) usize {
    return 2 * hc + hc * hc;
}

fn sinkhornForwardFromLogits(
    comb_logits: []const f64,
    out: []f64,
    hc: usize,
    iters: usize,
    eps: f64,
    sums: []f64,
) void {
    // Row softmax (dim = -1) + eps.
    for (0..hc) |r| {
        var max_v: f64 = -std.math.inf(f64);
        for (0..hc) |c| max_v = @max(max_v, comb_logits[r * hc + c]);
        var sum_e: f64 = 0.0;
        for (0..hc) |c| {
            const e = @exp(comb_logits[r * hc + c] - max_v);
            out[r * hc + c] = e;
            sum_e += e;
        }
        const inv = 1.0 / sum_e;
        for (0..hc) |c| out[r * hc + c] = out[r * hc + c] * inv + eps;
    }
    // Initial column normalization (dim = -2 = rows).
    for (0..hc) |c| {
        var s: f64 = 0.0;
        for (0..hc) |r| s += out[r * hc + c];
        sums[c] = s + eps;
    }
    for (0..hc) |r| {
        for (0..hc) |c| out[r * hc + c] /= sums[c];
    }
    // Remaining iterations: row normalization then column normalization.
    for (1..iters) |_| {
        for (0..hc) |r| {
            var s: f64 = 0.0;
            for (0..hc) |c| s += out[r * hc + c];
            sums[r] = s + eps;
        }
        for (0..hc) |r| {
            for (0..hc) |c| out[r * hc + c] /= sums[r];
        }
        for (0..hc) |c| {
            var s: f64 = 0.0;
            for (0..hc) |r| s += out[r * hc + c];
            sums[c] = s + eps;
        }
        for (0..hc) |r| {
            for (0..hc) |c| out[r * hc + c] /= sums[c];
        }
    }
}

fn sinkhornBackwardFromLogits(
    comb_logits: []const f64,
    grad_comb: []const f64,
    hc: usize,
    iters: usize,
    eps: f64,
    stages: []f64, // [2 * iters, hc * hc]
    gy: []f64, // [hc * hc]
    sums: []f64, // [hc]
    grad_logits: []f64, // [hc * hc]
) void {
    const mat = hc * hc;
    // Stage 0: row softmax (without the +eps).
    for (0..hc) |r| {
        var max_v: f64 = -std.math.inf(f64);
        for (0..hc) |c| max_v = @max(max_v, comb_logits[r * hc + c]);
        var sum_e: f64 = 0.0;
        for (0..hc) |c| {
            const e = @exp(comb_logits[r * hc + c] - max_v);
            stages[r * hc + c] = e;
            sum_e += e;
        }
        const inv = 1.0 / sum_e;
        for (0..hc) |c| stages[r * hc + c] *= inv;
    }
    // Stage 1: column normalization of (stage0 + eps).
    for (0..hc) |c| {
        var s: f64 = 0.0;
        for (0..hc) |r| s += stages[r * hc + c] + eps;
        sums[c] = s + eps;
    }
    for (0..hc) |r| {
        for (0..hc) |c| {
            stages[mat + r * hc + c] = (stages[r * hc + c] + eps) / sums[c];
        }
    }
    var stage_idx: usize = 1;
    for (1..iters) |_| {
        const next_row = stage_idx + 1;
        for (0..hc) |r| {
            var s: f64 = 0.0;
            for (0..hc) |c| s += stages[stage_idx * mat + r * hc + c];
            sums[r] = s + eps;
        }
        for (0..hc) |r| {
            for (0..hc) |c| {
                stages[next_row * mat + r * hc + c] =
                    stages[stage_idx * mat + r * hc + c] / sums[r];
            }
        }
        const next_col = next_row + 1;
        for (0..hc) |c| {
            var s: f64 = 0.0;
            for (0..hc) |r| s += stages[next_row * mat + r * hc + c];
            sums[c] = s + eps;
        }
        for (0..hc) |r| {
            for (0..hc) |c| {
                stages[next_col * mat + r * hc + c] =
                    stages[next_row * mat + r * hc + c] / sums[c];
            }
        }
        stage_idx = next_col;
    }

    @memcpy(gy[0..mat], grad_comb[0..mat]);
    var step: usize = 2 * iters;
    while (step > 1) {
        step -= 1;
        const out_mat = stages[step * mat ..][0..mat];
        const is_col = (step & 1) == 1;
        if (is_col) {
            for (0..hc) |c| {
                var s: f64 = 0.0;
                if (step == 1) {
                    for (0..hc) |r| s += stages[r * hc + c] + eps;
                } else {
                    const in_mat = stages[(step - 1) * mat ..][0..mat];
                    for (0..hc) |r| s += in_mat[r * hc + c];
                }
                s += eps;
                var dot: f64 = 0.0;
                for (0..hc) |r| dot += gy[r * hc + c] * out_mat[r * hc + c];
                for (0..hc) |r| gy[r * hc + c] = (gy[r * hc + c] - dot) / s;
            }
        } else {
            const in_mat = stages[(step - 1) * mat ..][0..mat];
            for (0..hc) |r| {
                var s: f64 = 0.0;
                for (0..hc) |c| s += in_mat[r * hc + c];
                s += eps;
                var dot: f64 = 0.0;
                for (0..hc) |c| dot += gy[r * hc + c] * out_mat[r * hc + c];
                for (0..hc) |c| gy[r * hc + c] = (gy[r * hc + c] - dot) / s;
            }
        }
    }
    // Stage 0 gradient is the softmax gradient.
    for (0..hc) |r| {
        var dot: f64 = 0.0;
        for (0..hc) |c| dot += gy[r * hc + c] * stages[r * hc + c];
        for (0..hc) |c| {
            grad_logits[r * hc + c] = stages[r * hc + c] * (gy[r * hc + c] - dot);
        }
    }
}

fn mhcPreValidate(
    residual: []const f32,
    fn_mat: []const f32,
    hc_scale: []const f32,
    hc_base: []const f32,
    opts: MhcPreOptions,
) !void {
    if (opts.tokens == 0 or opts.hc_mult == 0 or opts.hidden_size == 0) return error.InvalidShape;
    if (opts.sinkhorn_iters == 0) return error.InvalidConfig;
    if (!std.math.isFinite(opts.rms_eps) or opts.rms_eps <= 0.0) return error.InvalidConfig;
    if (!std.math.isFinite(opts.pre_eps) or opts.pre_eps < 0.0) return error.InvalidConfig;
    if (!std.math.isFinite(opts.sinkhorn_eps) or opts.sinkhorn_eps < 0.0) return error.InvalidConfig;
    if (!std.math.isFinite(opts.post_mult)) return error.InvalidConfig;
    const hc = opts.hc_mult;
    const n = hc * opts.hidden_size;
    const mix = mhcMixCount(hc);
    if (residual.len != opts.tokens * n) return error.InvalidShape;
    if (fn_mat.len != mix * n) return error.InvalidShape;
    if (hc_scale.len != 3) return error.InvalidShape;
    if (hc_base.len != mix) return error.InvalidShape;
}

/// mHC pre block: computes pre/post gates and the Sinkhorn comb matrix from
/// the flattened HC residual streams, and collapses the streams into the
/// sublayer input: layer_input[t] = sum_h pre_mix[t,h] * residual[t,h].
pub fn mhcPreForward(
    allocator: Allocator,
    residual: []const f32,
    fn_mat: []const f32,
    hc_scale: []const f32,
    hc_base: []const f32,
    opts: MhcPreOptions,
) !MhcPreForward {
    try mhcPreValidate(residual, fn_mat, hc_scale, hc_base, opts);
    const T = opts.tokens;
    const hc = opts.hc_mult;
    const D = opts.hidden_size;
    const n = hc * D;
    const mix = mhcMixCount(hc);
    const mat = hc * hc;

    const post_out = try allocator.alloc(f32, T * hc);
    errdefer allocator.free(post_out);
    const comb_out = try allocator.alloc(f32, T * mat);
    errdefer allocator.free(comb_out);
    const layer_input = try allocator.alloc(f32, T * D);
    errdefer allocator.free(layer_input);

    const residual_copy = try copyF32(allocator, residual);
    errdefer allocator.free(residual_copy);
    const fn_copy = try copyF32(allocator, fn_mat);
    errdefer allocator.free(fn_copy);
    const scale_copy = try copyF32(allocator, hc_scale);
    errdefer allocator.free(scale_copy);
    const base_copy = try copyF32(allocator, hc_base);
    errdefer allocator.free(base_copy);
    const pre_cache = try allocator.alloc(f32, T * hc);
    errdefer allocator.free(pre_cache);
    const post_cache = try allocator.alloc(f32, T * hc);
    errdefer allocator.free(post_cache);
    const comb_cache = try allocator.alloc(f32, T * mat);
    errdefer allocator.free(comb_cache);

    const mixes = try allocator.alloc(f64, mix);
    defer allocator.free(mixes);
    const comb_logits = try allocator.alloc(f64, mat);
    defer allocator.free(comb_logits);
    const comb_scratch = try allocator.alloc(f64, mat);
    defer allocator.free(comb_scratch);
    const sums = try allocator.alloc(f64, hc);
    defer allocator.free(sums);

    const eps_f = toF64(opts.sinkhorn_eps);
    const n_f: f64 = @floatFromInt(n);
    const rms_eps = toF64(opts.rms_eps);
    const pre_eps = toF64(opts.pre_eps);
    const post_mult = toF64(opts.post_mult);
    const s0 = toF64(scale_copy[0]);
    const s1 = toF64(scale_copy[1]);
    const s2 = toF64(scale_copy[2]);

    for (0..T) |t| {
        const x = residual[t * n ..][0..n];
        var sq: f64 = 0.0;
        for (x) |v| {
            const vf = toF64(v);
            sq += vf * vf;
        }
        const inv_rms = 1.0 / @sqrt(sq / n_f + rms_eps);
        for (0..mix) |m| {
            const frow = fn_mat[m * n ..][0..n];
            var dot: f64 = 0.0;
            for (x, frow) |xv, fv| dot += toF64(xv) * toF64(fv);
            const scale_g = if (m < hc) s0 else if (m < 2 * hc) s1 else s2;
            mixes[m] = dot * inv_rms * scale_g + toF64(hc_base[m]);
        }
        for (0..hc) |h| {
            const pre_v = toF32(sigmoidF64(mixes[h]) + pre_eps);
            pre_cache[t * hc + h] = pre_v;
            const post_v = toF32(sigmoidF64(mixes[hc + h]) * post_mult);
            post_cache[t * hc + h] = post_v;
            post_out[t * hc + h] = post_v;
        }
        for (0..mat) |idx| comb_logits[idx] = mixes[2 * hc + idx];
        sinkhornForwardFromLogits(comb_logits, comb_scratch, hc, opts.sinkhorn_iters, eps_f, sums);
        for (0..mat) |idx| {
            const v = toF32(comb_scratch[idx]);
            comb_cache[t * mat + idx] = v;
            comb_out[t * mat + idx] = v;
        }
        for (0..D) |d| {
            var acc: f64 = 0.0;
            for (0..hc) |h| {
                acc += toF64(pre_cache[t * hc + h]) * toF64(residual[(t * hc + h) * D + d]);
            }
            layer_input[t * D + d] = toF32(acc);
        }
    }

    return .{
        .post_mix = post_out,
        .comb_mix = comb_out,
        .layer_input = layer_input,
        .cache = .{
            .allocator = allocator,
            .opts = opts,
            .residual = residual_copy,
            .fn_mat = fn_copy,
            .hc_scale = scale_copy,
            .hc_base = base_copy,
            .pre_mix = pre_cache,
            .post_mix = post_cache,
            .comb_mix = comb_cache,
        },
    };
}

/// Backward for `mhcPreForward`. `grad_post`, `grad_comb`, and
/// `grad_layer_input` are the upstream gradients for the three forward
/// outputs (pass zero-filled slices when an output is unused).
pub fn mhcPreBackward(
    allocator: Allocator,
    cache: *const MhcPreCache,
    grads_out: MhcPreOutputGrads,
) !MhcPreGrads {
    const opts = cache.opts;
    const T = opts.tokens;
    const hc = opts.hc_mult;
    const D = opts.hidden_size;
    const n = hc * D;
    const mix = mhcMixCount(hc);
    const mat = hc * hc;
    if (grads_out.grad_post.len != T * hc) return error.InvalidShape;
    if (grads_out.grad_comb.len != T * mat) return error.InvalidShape;
    if (grads_out.grad_layer_input.len != T * D) return error.InvalidShape;

    const grad_residual = try allocator.alloc(f32, T * n);
    errdefer allocator.free(grad_residual);
    const grad_fn = try allocator.alloc(f32, mix * n);
    errdefer allocator.free(grad_fn);
    const grad_hc_scale = try allocator.alloc(f32, 3);
    errdefer allocator.free(grad_hc_scale);
    const grad_hc_base = try allocator.alloc(f32, mix);
    errdefer allocator.free(grad_hc_base);

    const grad_fn_acc = try allocator.alloc(f64, mix * n);
    defer allocator.free(grad_fn_acc);
    @memset(grad_fn_acc, 0.0);
    const grad_scale_acc = try allocator.alloc(f64, 3);
    defer allocator.free(grad_scale_acc);
    @memset(grad_scale_acc, 0.0);
    const grad_base_acc = try allocator.alloc(f64, mix);
    defer allocator.free(grad_base_acc);
    @memset(grad_base_acc, 0.0);

    const raw_dot = try allocator.alloc(f64, mix);
    defer allocator.free(raw_dot);
    const mixes = try allocator.alloc(f64, mix);
    defer allocator.free(mixes);
    const d_mixes = try allocator.alloc(f64, mix);
    defer allocator.free(d_mixes);
    const dx = try allocator.alloc(f64, n);
    defer allocator.free(dx);
    const comb_logits = try allocator.alloc(f64, mat);
    defer allocator.free(comb_logits);
    const grad_comb64 = try allocator.alloc(f64, mat);
    defer allocator.free(grad_comb64);
    const stages = try allocator.alloc(f64, 2 * opts.sinkhorn_iters * mat);
    defer allocator.free(stages);
    const gy = try allocator.alloc(f64, mat);
    defer allocator.free(gy);
    const grad_logits = try allocator.alloc(f64, mat);
    defer allocator.free(grad_logits);
    const sums = try allocator.alloc(f64, hc);
    defer allocator.free(sums);

    const eps_f = toF64(opts.sinkhorn_eps);
    const n_f: f64 = @floatFromInt(n);
    const rms_eps = toF64(opts.rms_eps);
    const post_mult = toF64(opts.post_mult);
    const s0 = toF64(cache.hc_scale[0]);
    const s1 = toF64(cache.hc_scale[1]);
    const s2 = toF64(cache.hc_scale[2]);

    for (0..T) |t| {
        const x = cache.residual[t * n ..][0..n];
        var sq: f64 = 0.0;
        for (x) |v| {
            const vf = toF64(v);
            sq += vf * vf;
        }
        const inv_rms = 1.0 / @sqrt(sq / n_f + rms_eps);
        for (0..mix) |m| {
            const frow = cache.fn_mat[m * n ..][0..n];
            var dot: f64 = 0.0;
            for (x, frow) |xv, fv| dot += toF64(xv) * toF64(fv);
            raw_dot[m] = dot;
            const scale_g = if (m < hc) s0 else if (m < 2 * hc) s1 else s2;
            mixes[m] = dot * inv_rms * scale_g + toF64(cache.hc_base[m]);
        }

        @memset(d_mixes, 0.0);
        @memset(dx, 0.0);
        for (0..D) |d| {
            const gl = toF64(grads_out.grad_layer_input[t * D + d]);
            for (0..hc) |h| {
                const pm = toF64(cache.pre_mix[t * hc + h]);
                dx[h * D + d] += pm * gl;
            }
        }
        for (0..hc) |h| {
            // pre gate
            const sig_pre = sigmoidF64(mixes[h]);
            var dpre_mix: f64 = 0.0;
            for (0..D) |d| {
                dpre_mix += toF64(grads_out.grad_layer_input[t * D + d]) *
                    toF64(cache.residual[(t * hc + h) * D + d]);
            }
            d_mixes[h] = dpre_mix * sig_pre * (1.0 - sig_pre);
            // post gate
            const sig_post = sigmoidF64(mixes[hc + h]);
            const dpost = toF64(grads_out.grad_post[t * hc + h]);
            d_mixes[hc + h] = dpost * post_mult * sig_post * (1.0 - sig_post);
        }

        for (0..mat) |idx| {
            comb_logits[idx] = mixes[2 * hc + idx];
            grad_comb64[idx] = toF64(grads_out.grad_comb[t * mat + idx]);
        }
        sinkhornBackwardFromLogits(
            comb_logits,
            grad_comb64,
            hc,
            opts.sinkhorn_iters,
            eps_f,
            stages,
            gy,
            sums,
            grad_logits,
        );
        for (0..mat) |idx| d_mixes[2 * hc + idx] = grad_logits[idx];

        var d_inv_rms: f64 = 0.0;
        for (0..mix) |m| {
            const dm = d_mixes[m];
            if (dm == 0.0) continue;
            const scale_g: usize = if (m < hc) 0 else if (m < 2 * hc) 1 else 2;
            const scale_val = toF64(cache.hc_scale[scale_g]);
            const norm_dot = raw_dot[m] * inv_rms;
            grad_base_acc[m] += dm;
            grad_scale_acc[scale_g] += dm * norm_dot;
            const draw = dm * scale_val * inv_rms;
            const fn_off = m * n;
            for (0..n) |k| {
                const xf = toF64(x[k]);
                grad_fn_acc[fn_off + k] += draw * xf;
                dx[k] += draw * toF64(cache.fn_mat[fn_off + k]);
            }
            d_inv_rms += dm * scale_val * raw_dot[m];
        }
        // inv_rms = rsqrt(sq / n + rms_eps); dinv/dx_k = -inv^3 * x_k / n
        const inv_coeff = -d_inv_rms * inv_rms * inv_rms * inv_rms / n_f;
        for (0..n) |k| {
            dx[k] += inv_coeff * toF64(x[k]);
            grad_residual[t * n + k] = toF32(dx[k]);
        }
    }

    for (0..mix * n) |i| grad_fn[i] = toF32(grad_fn_acc[i]);
    for (0..3) |i| grad_hc_scale[i] = toF32(grad_scale_acc[i]);
    for (0..mix) |i| grad_hc_base[i] = toF32(grad_base_acc[i]);

    return .{
        .allocator = allocator,
        .grad_residual = grad_residual,
        .grad_fn = grad_fn,
        .grad_hc_scale = grad_hc_scale,
        .grad_hc_base = grad_hc_base,
    };
}

// ---------------------------------------------------------------------------
// mHC post residual update and collapse
// ---------------------------------------------------------------------------

pub const MhcPostOptions = struct {
    tokens: usize,
    hc_mult: usize = 4,
    hidden_size: usize,
};

pub const MhcPostCache = struct {
    allocator: Allocator,
    opts: MhcPostOptions,
    x: []f32, // [T, hidden]
    residual: []f32, // [T, hc, hidden]
    post_mix: []f32, // [T, hc]
    comb_mix: []f32, // [T, hc, hc]

    pub fn deinit(self: *MhcPostCache) void {
        self.allocator.free(self.x);
        self.allocator.free(self.residual);
        self.allocator.free(self.post_mix);
        self.allocator.free(self.comb_mix);
        self.* = undefined;
    }
};

pub const MhcPostForward = struct {
    out: []f32, // [T, hc, hidden]
    cache: MhcPostCache,

    pub fn deinit(self: *MhcPostForward) void {
        self.cache.allocator.free(self.out);
        self.cache.deinit();
        self.* = undefined;
    }
};

pub const MhcPostGrads = struct {
    allocator: Allocator,
    grad_x: []f32, // [T, hidden]
    grad_residual: []f32, // [T, hc, hidden]
    grad_post: []f32, // [T, hc]
    grad_comb: []f32, // [T, hc, hc]

    pub fn deinit(self: *MhcPostGrads) void {
        self.allocator.free(self.grad_x);
        self.allocator.free(self.grad_residual);
        self.allocator.free(self.grad_post);
        self.allocator.free(self.grad_comb);
        self.* = undefined;
    }
};

fn mhcPostValidate(
    x: []const f32,
    residual: []const f32,
    post_mix: []const f32,
    comb_mix: []const f32,
    opts: MhcPostOptions,
) !void {
    if (opts.tokens == 0 or opts.hc_mult == 0 or opts.hidden_size == 0) return error.InvalidShape;
    const T = opts.tokens;
    const hc = opts.hc_mult;
    const D = opts.hidden_size;
    if (x.len != T * D) return error.InvalidShape;
    if (residual.len != T * hc * D) return error.InvalidShape;
    if (post_mix.len != T * hc) return error.InvalidShape;
    if (comb_mix.len != T * hc * hc) return error.InvalidShape;
}

/// mHC post residual:
///   out[t, j, d] = post_{t,j} * x_{t,d} + sum_i comb_{t,i,j} * residual_{t,i,d}
pub fn mhcPostForward(
    allocator: Allocator,
    x: []const f32,
    residual: []const f32,
    post_mix: []const f32,
    comb_mix: []const f32,
    opts: MhcPostOptions,
) !MhcPostForward {
    try mhcPostValidate(x, residual, post_mix, comb_mix, opts);
    const T = opts.tokens;
    const hc = opts.hc_mult;
    const D = opts.hidden_size;

    const out = try allocator.alloc(f32, T * hc * D);
    errdefer allocator.free(out);
    for (0..T) |t| {
        for (0..hc) |j| {
            const post_v = toF64(post_mix[t * hc + j]);
            for (0..D) |d| {
                var acc = post_v * toF64(x[t * D + d]);
                for (0..hc) |i| {
                    acc += toF64(comb_mix[t * hc * hc + i * hc + j]) *
                        toF64(residual[(t * hc + i) * D + d]);
                }
                out[(t * hc + j) * D + d] = toF32(acc);
            }
        }
    }
    const x_copy = try copyF32(allocator, x);
    errdefer allocator.free(x_copy);
    const residual_copy = try copyF32(allocator, residual);
    errdefer allocator.free(residual_copy);
    const post_copy = try copyF32(allocator, post_mix);
    errdefer allocator.free(post_copy);
    const comb_copy = try copyF32(allocator, comb_mix);
    errdefer allocator.free(comb_copy);

    return .{
        .out = out,
        .cache = .{
            .allocator = allocator,
            .opts = opts,
            .x = x_copy,
            .residual = residual_copy,
            .post_mix = post_copy,
            .comb_mix = comb_copy,
        },
    };
}

pub fn mhcPostBackward(
    allocator: Allocator,
    cache: *const MhcPostCache,
    grad_out: []const f32,
) !MhcPostGrads {
    const opts = cache.opts;
    const T = opts.tokens;
    const hc = opts.hc_mult;
    const D = opts.hidden_size;
    if (grad_out.len != T * hc * D) return error.InvalidShape;

    const grad_x = try allocator.alloc(f32, T * D);
    errdefer allocator.free(grad_x);
    const grad_residual = try allocator.alloc(f32, T * hc * D);
    errdefer allocator.free(grad_residual);
    const grad_post = try allocator.alloc(f32, T * hc);
    errdefer allocator.free(grad_post);
    const grad_comb = try allocator.alloc(f32, T * hc * hc);
    errdefer allocator.free(grad_comb);

    for (0..T) |t| {
        for (0..D) |d| {
            var gx: f64 = 0.0;
            for (0..hc) |j| {
                gx += toF64(cache.post_mix[t * hc + j]) *
                    toF64(grad_out[(t * hc + j) * D + d]);
            }
            grad_x[t * D + d] = toF32(gx);
        }
        for (0..hc) |j| {
            var gp: f64 = 0.0;
            for (0..D) |d| {
                gp += toF64(grad_out[(t * hc + j) * D + d]) * toF64(cache.x[t * D + d]);
            }
            grad_post[t * hc + j] = toF32(gp);
        }
        for (0..hc) |i| {
            for (0..D) |d| {
                var gr: f64 = 0.0;
                for (0..hc) |j| {
                    gr += toF64(cache.comb_mix[t * hc * hc + i * hc + j]) *
                        toF64(grad_out[(t * hc + j) * D + d]);
                }
                grad_residual[(t * hc + i) * D + d] = toF32(gr);
            }
        }
        for (0..hc) |i| {
            for (0..hc) |j| {
                var gc: f64 = 0.0;
                for (0..D) |d| {
                    gc += toF64(grad_out[(t * hc + j) * D + d]) *
                        toF64(cache.residual[(t * hc + i) * D + d]);
                }
                grad_comb[t * hc * hc + i * hc + j] = toF32(gc);
            }
        }
    }

    return .{
        .allocator = allocator,
        .grad_x = grad_x,
        .grad_residual = grad_residual,
        .grad_post = grad_post,
        .grad_comb = grad_comb,
    };
}

pub const MhcCollapseOptions = struct {
    tokens: usize,
    hc_mult: usize = 4,
    hidden_size: usize,
};

pub const MhcCollapseCache = struct {
    allocator: Allocator,
    opts: MhcCollapseOptions,
    residual: []f32, // [T, hc, hidden]
    pre_mix: []f32, // [T, hc]

    pub fn deinit(self: *MhcCollapseCache) void {
        self.allocator.free(self.residual);
        self.allocator.free(self.pre_mix);
        self.* = undefined;
    }
};

pub const MhcCollapseForward = struct {
    out: []f32, // [T, hidden]
    cache: MhcCollapseCache,

    pub fn deinit(self: *MhcCollapseForward) void {
        self.cache.allocator.free(self.out);
        self.cache.deinit();
        self.* = undefined;
    }
};

pub const MhcCollapseGrads = struct {
    allocator: Allocator,
    grad_residual: []f32, // [T, hc, hidden]
    grad_pre_mix: []f32, // [T, hc]

    pub fn deinit(self: *MhcCollapseGrads) void {
        self.allocator.free(self.grad_residual);
        self.allocator.free(self.grad_pre_mix);
        self.* = undefined;
    }
};

/// Collapse HC streams: out[t, d] = sum_h pre_mix[t, h] * residual[t, h, d].
pub fn mhcCollapseForward(
    allocator: Allocator,
    residual: []const f32,
    pre_mix: []const f32,
    opts: MhcCollapseOptions,
) !MhcCollapseForward {
    if (opts.tokens == 0 or opts.hc_mult == 0 or opts.hidden_size == 0) return error.InvalidShape;
    const T = opts.tokens;
    const hc = opts.hc_mult;
    const D = opts.hidden_size;
    if (residual.len != T * hc * D or pre_mix.len != T * hc) return error.InvalidShape;

    const out = try allocator.alloc(f32, T * D);
    errdefer allocator.free(out);
    for (0..T) |t| {
        for (0..D) |d| {
            var acc: f64 = 0.0;
            for (0..hc) |h| {
                acc += toF64(pre_mix[t * hc + h]) * toF64(residual[(t * hc + h) * D + d]);
            }
            out[t * D + d] = toF32(acc);
        }
    }
    const residual_copy = try copyF32(allocator, residual);
    errdefer allocator.free(residual_copy);
    const pre_copy = try copyF32(allocator, pre_mix);
    errdefer allocator.free(pre_copy);
    return .{
        .out = out,
        .cache = .{
            .allocator = allocator,
            .opts = opts,
            .residual = residual_copy,
            .pre_mix = pre_copy,
        },
    };
}

pub fn mhcCollapseBackward(
    allocator: Allocator,
    cache: *const MhcCollapseCache,
    grad_out: []const f32,
) !MhcCollapseGrads {
    const opts = cache.opts;
    const T = opts.tokens;
    const hc = opts.hc_mult;
    const D = opts.hidden_size;
    if (grad_out.len != T * D) return error.InvalidShape;
    const grad_residual = try allocator.alloc(f32, T * hc * D);
    errdefer allocator.free(grad_residual);
    const grad_pre = try allocator.alloc(f32, T * hc);
    errdefer allocator.free(grad_pre);

    for (0..T) |t| {
        for (0..hc) |h| {
            const pm = toF64(cache.pre_mix[t * hc + h]);
            var gp: f64 = 0.0;
            for (0..D) |d| {
                const go = toF64(grad_out[t * D + d]);
                grad_residual[(t * hc + h) * D + d] = toF32(pm * go);
                gp += go * toF64(cache.residual[(t * hc + h) * D + d]);
            }
            grad_pre[t * hc + h] = toF32(gp);
        }
    }
    return .{
        .allocator = allocator,
        .grad_residual = grad_residual,
        .grad_pre_mix = grad_pre,
    };
}

pub const HcHeadOptions = struct {
    tokens: usize,
    hc_mult: usize = 4,
    hidden_size: usize,
    rms_eps: f32 = 1e-20,
    hc_eps: f32 = 1e-6,
};

pub const HcHeadCache = struct {
    allocator: Allocator,
    opts: HcHeadOptions,
    residual: []f32, // [T, hc, hidden]
    fn_mat: []f32, // [hc, hc * hidden]
    hc_scale: []f32, // [1]
    hc_base: []f32, // [hc]
    pre_mix: []f32, // [T, hc]

    pub fn deinit(self: *HcHeadCache) void {
        self.allocator.free(self.residual);
        self.allocator.free(self.fn_mat);
        self.allocator.free(self.hc_scale);
        self.allocator.free(self.hc_base);
        self.allocator.free(self.pre_mix);
        self.* = undefined;
    }
};

pub const HcHeadForward = struct {
    out: []f32, // [T, hidden]
    cache: HcHeadCache,

    pub fn deinit(self: *HcHeadForward) void {
        self.cache.allocator.free(self.out);
        self.cache.deinit();
        self.* = undefined;
    }
};

pub const HcHeadGrads = struct {
    allocator: Allocator,
    grad_residual: []f32, // [T, hc, hidden]
    grad_fn: []f32, // [hc, hc * hidden]
    grad_hc_scale: []f32, // [1]
    grad_hc_base: []f32, // [hc]

    pub fn deinit(self: *HcHeadGrads) void {
        self.allocator.free(self.grad_residual);
        self.allocator.free(self.grad_fn);
        self.allocator.free(self.grad_hc_scale);
        self.allocator.free(self.grad_hc_base);
        self.* = undefined;
    }
};

/// Final HC head collapse: normalize the flattened streams, project with
/// `fn` (hc rows), sigmoid(+hc_eps), and take the weighted sum of streams.
pub fn hcHeadForward(
    allocator: Allocator,
    residual: []const f32,
    fn_mat: []const f32,
    hc_scale: []const f32,
    hc_base: []const f32,
    opts: HcHeadOptions,
) !HcHeadForward {
    if (opts.tokens == 0 or opts.hc_mult == 0 or opts.hidden_size == 0) return error.InvalidShape;
    if (!std.math.isFinite(opts.rms_eps) or opts.rms_eps <= 0.0) return error.InvalidConfig;
    if (!std.math.isFinite(opts.hc_eps) or opts.hc_eps < 0.0) return error.InvalidConfig;
    const T = opts.tokens;
    const hc = opts.hc_mult;
    const D = opts.hidden_size;
    const n = hc * D;
    if (residual.len != T * n) return error.InvalidShape;
    if (fn_mat.len != hc * n) return error.InvalidShape;
    if (hc_scale.len != 1) return error.InvalidShape;
    if (hc_base.len != hc) return error.InvalidShape;

    const out = try allocator.alloc(f32, T * D);
    errdefer allocator.free(out);
    const pre_cache = try allocator.alloc(f32, T * hc);
    errdefer allocator.free(pre_cache);
    const n_f: f64 = @floatFromInt(n);
    const rms_eps = toF64(opts.rms_eps);
    const hc_eps = toF64(opts.hc_eps);
    const scale0 = toF64(hc_scale[0]);

    for (0..T) |t| {
        const x = residual[t * n ..][0..n];
        var sq: f64 = 0.0;
        for (x) |v| {
            const vf = toF64(v);
            sq += vf * vf;
        }
        const inv = 1.0 / @sqrt(sq / n_f + rms_eps);
        for (0..hc) |h| {
            const frow = fn_mat[h * n ..][0..n];
            var dot: f64 = 0.0;
            for (x, frow) |xv, fv| dot += toF64(xv) * toF64(fv);
            const pre = sigmoidF64(dot * inv * scale0 + toF64(hc_base[h])) + hc_eps;
            pre_cache[t * hc + h] = toF32(pre);
        }
        for (0..D) |d| {
            var acc: f64 = 0.0;
            for (0..hc) |h| {
                acc += toF64(pre_cache[t * hc + h]) * toF64(residual[(t * hc + h) * D + d]);
            }
            out[t * D + d] = toF32(acc);
        }
    }
    const residual_copy = try copyF32(allocator, residual);
    errdefer allocator.free(residual_copy);
    const fn_copy = try copyF32(allocator, fn_mat);
    errdefer allocator.free(fn_copy);
    const scale_copy = try copyF32(allocator, hc_scale);
    errdefer allocator.free(scale_copy);
    const base_copy = try copyF32(allocator, hc_base);
    errdefer allocator.free(base_copy);
    return .{
        .out = out,
        .cache = .{
            .allocator = allocator,
            .opts = opts,
            .residual = residual_copy,
            .fn_mat = fn_copy,
            .hc_scale = scale_copy,
            .hc_base = base_copy,
            .pre_mix = pre_cache,
        },
    };
}

pub fn hcHeadBackward(
    allocator: Allocator,
    cache: *const HcHeadCache,
    grad_out: []const f32,
) !HcHeadGrads {
    const opts = cache.opts;
    const T = opts.tokens;
    const hc = opts.hc_mult;
    const D = opts.hidden_size;
    const n = hc * D;
    if (grad_out.len != T * D) return error.InvalidShape;

    const grad_residual = try allocator.alloc(f32, T * n);
    errdefer allocator.free(grad_residual);
    const grad_fn = try allocator.alloc(f32, hc * n);
    errdefer allocator.free(grad_fn);
    const grad_scale = try allocator.alloc(f32, 1);
    errdefer allocator.free(grad_scale);
    const grad_base = try allocator.alloc(f32, hc);
    errdefer allocator.free(grad_base);
    const grad_fn_acc = try allocator.alloc(f64, hc * n);
    defer allocator.free(grad_fn_acc);
    @memset(grad_fn_acc, 0.0);
    const grad_base_acc = try allocator.alloc(f64, hc);
    defer allocator.free(grad_base_acc);
    @memset(grad_base_acc, 0.0);
    var grad_scale_acc: f64 = 0.0;

    const dx = try allocator.alloc(f64, n);
    defer allocator.free(dx);
    const raw_dot = try allocator.alloc(f64, hc);
    defer allocator.free(raw_dot);

    const n_f: f64 = @floatFromInt(n);
    const rms_eps = toF64(opts.rms_eps);
    const scale0 = toF64(cache.hc_scale[0]);

    for (0..T) |t| {
        @memset(dx, 0.0);
        const x = cache.residual[t * n ..][0..n];
        var sq: f64 = 0.0;
        for (x) |v| {
            const vf = toF64(v);
            sq += vf * vf;
        }
        const inv = 1.0 / @sqrt(sq / n_f + rms_eps);
        for (0..D) |d| {
            const go = toF64(grad_out[t * D + d]);
            for (0..hc) |h| {
                const pre = toF64(cache.pre_mix[t * hc + h]);
                dx[h * D + d] += pre * go;
            }
        }
        var d_inv: f64 = 0.0;
        for (0..hc) |h| {
            const frow = cache.fn_mat[h * n ..][0..n];
            var dot: f64 = 0.0;
            for (x, frow) |xv, fv| dot += toF64(xv) * toF64(fv);
            raw_dot[h] = dot;
            const sig_pre = sigmoidF64(dot * inv * scale0 + toF64(cache.hc_base[h]));
            var dpre_mix: f64 = 0.0;
            for (0..D) |d| {
                dpre_mix += toF64(grad_out[t * D + d]) *
                    toF64(cache.residual[(t * hc + h) * D + d]);
            }
            const dpre_logit = dpre_mix * sig_pre * (1.0 - sig_pre);
            grad_base_acc[h] += dpre_logit;
            grad_scale_acc += dpre_logit * dot * inv;
            const ddot = dpre_logit * scale0;
            const draw = ddot * inv;
            const fn_off = h * n;
            for (0..n) |k| {
                grad_fn_acc[fn_off + k] += draw * toF64(x[k]);
                dx[k] += draw * toF64(frow[k]);
            }
            d_inv += dpre_logit * scale0 * dot;
        }
        const inv_coeff = -d_inv * inv * inv * inv / n_f;
        for (0..n) |k| {
            dx[k] += inv_coeff * toF64(x[k]);
            grad_residual[t * n + k] = toF32(dx[k]);
        }
    }
    for (0..hc * n) |i| grad_fn[i] = toF32(grad_fn_acc[i]);
    grad_scale[0] = toF32(grad_scale_acc);
    for (0..hc) |i| grad_base[i] = toF32(grad_base_acc[i]);

    return .{
        .allocator = allocator,
        .grad_residual = grad_residual,
        .grad_fn = grad_fn,
        .grad_hc_scale = grad_scale,
        .grad_hc_base = grad_base,
    };
}

// ---------------------------------------------------------------------------
// KV compressor ratio 1/2: gated pooling + RMSNorm
// ---------------------------------------------------------------------------

pub const CompressorOptions = struct {
    /// Number of pooled groups (output rows).
    groups: usize,
    /// Token-groups per pooled latent: 1 (no pooling) or 2 (pair pooling).
    ratio: usize = 2,
    head_dim: usize = 512,
    rms_eps: f32 = 1e-20,
};

pub const CompressorCache = struct {
    allocator: Allocator,
    opts: CompressorOptions,
    kv: []f32, // [groups, ratio, head_dim]
    gate: ?[]f32, // [groups, ratio, head_dim] (null for ratio 1 without gate)
    weight: []f32, // [head_dim]

    pub fn deinit(self: *CompressorCache) void {
        self.allocator.free(self.kv);
        freeOptF32(self.allocator, self.gate);
        self.allocator.free(self.weight);
        self.* = undefined;
    }
};

pub const CompressorForward = struct {
    out: []f32, // [groups, head_dim]
    cache: CompressorCache,

    pub fn deinit(self: *CompressorForward) void {
        self.cache.allocator.free(self.out);
        self.cache.deinit();
        self.* = undefined;
    }
};

pub const CompressorGrads = struct {
    allocator: Allocator,
    grad_kv: []f32, // [groups, ratio, head_dim]
    grad_gate: ?[]f32, // [groups, ratio, head_dim] when gate was provided
    grad_weight: []f32, // [head_dim]

    pub fn deinit(self: *CompressorGrads) void {
        self.allocator.free(self.grad_kv);
        freeOptF32(self.allocator, self.grad_gate);
        self.allocator.free(self.grad_weight);
        self.* = undefined;
    }
};

/// Compressor forward.
///
/// Input layout is grouped explicitly: `kv` is `[groups, ratio, head_dim]` and
/// optional `gate_logits` has the same layout. For ratio 2, each group holds
/// one pair of consecutive tokens (positions 2g, 2g+1 in a full sequence);
/// each channel performs a softmax over the `ratio` rows of `gate_logits` and
/// pools the matching `kv` rows. For ratio 1 the pooled vector is the single
/// row (gate optional / ignored weight = 1). The pooled latent then goes
/// through RMSNorm with `norm_weight` and `opts.rms_eps`.
///
/// The output is the post-RMSNorm latent before RoPE; compressed-KV layers
/// apply RoPE afterwards at compressed position `g * ratio`.
pub fn compressorForward(
    allocator: Allocator,
    kv: []const f32,
    gate_logits: ?[]const f32,
    norm_weight: []const f32,
    opts: CompressorOptions,
) !CompressorForward {
    if (opts.groups == 0 or opts.head_dim == 0) return error.InvalidShape;
    if (opts.ratio != 1 and opts.ratio != 2) return error.InvalidConfig;
    if (!std.math.isFinite(opts.rms_eps) or opts.rms_eps <= 0.0) return error.InvalidConfig;
    const G = opts.groups;
    const R = opts.ratio;
    const D = opts.head_dim;
    if (kv.len != G * R * D) return error.InvalidShape;
    if (norm_weight.len != D) return error.InvalidShape;
    if (gate_logits) |gl| {
        if (gl.len != G * R * D) return error.InvalidShape;
    } else if (R == 2) {
        return error.InvalidShape;
    }

    const out = try allocator.alloc(f32, G * D);
    errdefer allocator.free(out);
    const pooled = try allocator.alloc(f64, D);
    defer allocator.free(pooled);
    const probs = try allocator.alloc(f64, R);
    defer allocator.free(probs);

    const D_f: f64 = @floatFromInt(D);
    const rms_eps = toF64(opts.rms_eps);

    for (0..G) |g| {
        for (0..D) |d| {
            if (gate_logits) |gl| {
                var max_v: f64 = -std.math.inf(f64);
                for (0..R) |r| {
                    max_v = @max(max_v, toF64(gl[(g * R + r) * D + d]));
                }
                var sum_e: f64 = 0.0;
                for (0..R) |r| {
                    const e = @exp(toF64(gl[(g * R + r) * D + d]) - max_v);
                    probs[r] = e;
                    sum_e += e;
                }
                var acc: f64 = 0.0;
                for (0..R) |r| {
                    const p = probs[r] / sum_e;
                    acc += p * toF64(kv[(g * R + r) * D + d]);
                }
                pooled[d] = acc;
            } else {
                pooled[d] = toF64(kv[g * D + d]);
            }
        }
        var sq: f64 = 0.0;
        for (pooled) |v| sq += v * v;
        const inv = 1.0 / @sqrt(sq / D_f + rms_eps);
        for (0..D) |d| {
            out[g * D + d] = toF32(pooled[d] * inv * toF64(norm_weight[d]));
        }
    }

    const kv_copy = try copyF32(allocator, kv);
    errdefer allocator.free(kv_copy);
    const gate_copy = try copyOptF32(allocator, gate_logits);
    errdefer freeOptF32(allocator, gate_copy);
    const weight_copy = try copyF32(allocator, norm_weight);
    errdefer allocator.free(weight_copy);
    return .{
        .out = out,
        .cache = .{
            .allocator = allocator,
            .opts = opts,
            .kv = kv_copy,
            .gate = gate_copy,
            .weight = weight_copy,
        },
    };
}

pub fn compressorBackward(
    allocator: Allocator,
    cache: *const CompressorCache,
    grad_out: []const f32,
) !CompressorGrads {
    const opts = cache.opts;
    const G = opts.groups;
    const R = opts.ratio;
    const D = opts.head_dim;
    if (grad_out.len != G * D) return error.InvalidShape;

    const grad_kv = try allocator.alloc(f32, G * R * D);
    errdefer allocator.free(grad_kv);
    const grad_gate = if (cache.gate != null) try allocator.alloc(f32, G * R * D) else null;
    errdefer freeOptF32(allocator, grad_gate);
    const grad_weight = try allocator.alloc(f32, D);
    errdefer allocator.free(grad_weight);

    const grad_weight_acc = try allocator.alloc(f64, D);
    defer allocator.free(grad_weight_acc);
    @memset(grad_weight_acc, 0.0);
    const pooled = try allocator.alloc(f64, D);
    defer allocator.free(pooled);
    const probs = try allocator.alloc(f64, R * D);
    defer allocator.free(probs);
    const dp = try allocator.alloc(f64, R);
    defer allocator.free(dp);

    const D_f: f64 = @floatFromInt(D);
    const rms_eps = toF64(opts.rms_eps);

    for (0..G) |g| {
        if (cache.gate) |gl| {
            for (0..D) |d| {
                var max_v: f64 = -std.math.inf(f64);
                for (0..R) |r| {
                    max_v = @max(max_v, toF64(gl[(g * R + r) * D + d]));
                }
                var sum_e: f64 = 0.0;
                for (0..R) |r| {
                    const e = @exp(toF64(gl[(g * R + r) * D + d]) - max_v);
                    probs[r * D + d] = e;
                    sum_e += e;
                }
                var acc: f64 = 0.0;
                for (0..R) |r| {
                    const p = probs[r * D + d] / sum_e;
                    probs[r * D + d] = p;
                    acc += p * toF64(cache.kv[(g * R + r) * D + d]);
                }
                pooled[d] = acc;
            }
        } else {
            for (0..D) |d| pooled[d] = toF64(cache.kv[g * D + d]);
        }
        var sq: f64 = 0.0;
        for (pooled) |v| sq += v * v;
        const inv = 1.0 / @sqrt(sq / D_f + rms_eps);
        var dot_gw: f64 = 0.0;
        for (0..D) |d| {
            dot_gw += toF64(grad_out[g * D + d]) * toF64(cache.weight[d]) * pooled[d];
        }
        for (0..D) |d| {
            const go = toF64(grad_out[g * D + d]);
            const w = toF64(cache.weight[d]);
            grad_weight_acc[d] += go * pooled[d] * inv;
            const d_pooled = go * inv * w - dot_gw * inv * inv * inv * pooled[d] / D_f;
            if (cache.gate != null) {
                var sum_pdp: f64 = 0.0;
                for (0..R) |r| {
                    const p = probs[r * D + d];
                    const kvv = toF64(cache.kv[(g * R + r) * D + d]);
                    dp[r] = d_pooled * kvv;
                    sum_pdp += p * dp[r];
                }
                for (0..R) |r| {
                    const p = probs[r * D + d];
                    grad_kv[(g * R + r) * D + d] = toF32(d_pooled * p);
                    dp[r] = p * (dp[r] - sum_pdp);
                    grad_gate.?[(g * R + r) * D + d] = toF32(dp[r]);
                }
            } else {
                // Ratio 1 without gate: single row receives all gradient.
                grad_kv[g * D + d] = toF32(d_pooled);
            }
        }
    }
    for (0..D) |d| grad_weight[d] = toF32(grad_weight_acc[d]);

    return .{
        .allocator = allocator,
        .grad_kv = grad_kv,
        .grad_gate = grad_gate,
        .grad_weight = grad_weight,
    };
}

// ---------------------------------------------------------------------------
// Sparse MLA: SWA window + external top-k compressed KV + causal mask + sink
// ---------------------------------------------------------------------------

pub const SparseMlaOptions = struct {
    tokens: usize,
    n_heads: usize = 64,
    head_dim: usize = 512,
    /// Sliding-window size in SWA tokens (128 in DeepSeek-V4.1); 0 = full causal.
    window: usize = 128,
    /// Number of external top-k entries per token (0 = SWA only).
    topk: usize = 0,
    /// Rows available in `kv_ext` (indexed by `topk_indices`).
    ext_rows: usize = 0,
    /// Compressive group size of the external KV rows. A compressed row `j`
    /// is causally visible at query position `t` when `(j + 1) * compress_ratio
    /// <= t + 1` (ratio 1 => j <= t; ratio 2 => full pairs only).
    compress_ratio: usize = 1,
    /// Attention score scale; 0 selects the DeepSeek-V4.1 default
    /// `1 / sqrt(head_dim)`.
    scale: f32 = 0.0,
};

pub const SparseMlaCache = struct {
    allocator: Allocator,
    opts: SparseMlaOptions,
    scale_val: f64,
    q: []f32, // [T, H, D]
    kv_swa: []f32, // [T, D]
    kv_ext: []f32, // [ext_rows, D]
    topk_indices: []i32, // [T, topk]
    sink: ?[]f32, // [H]
    lse: []f64, // [T, H]

    pub fn deinit(self: *SparseMlaCache) void {
        self.allocator.free(self.q);
        self.allocator.free(self.kv_swa);
        self.allocator.free(self.kv_ext);
        self.allocator.free(self.topk_indices);
        freeOptF32(self.allocator, self.sink);
        self.allocator.free(self.lse);
        self.* = undefined;
    }
};

pub const SparseMlaForward = struct {
    out: []f32, // [T, H, D]
    cache: SparseMlaCache,

    pub fn deinit(self: *SparseMlaForward) void {
        self.cache.allocator.free(self.out);
        self.cache.deinit();
        self.* = undefined;
    }
};

pub const SparseMlaGrads = struct {
    allocator: Allocator,
    grad_q: []f32, // [T, H, D]
    grad_kv_swa: []f32, // [T, D]
    grad_kv_ext: []f32, // [ext_rows, D]
    grad_sink: ?[]f32, // [H] when sink was provided

    pub fn deinit(self: *SparseMlaGrads) void {
        self.allocator.free(self.grad_q);
        self.allocator.free(self.grad_kv_swa);
        self.allocator.free(self.grad_kv_ext);
        freeOptF32(self.allocator, self.grad_sink);
        self.* = undefined;
    }
};

inline fn sparseSwaLo(t: usize, window: usize) usize {
    if (window == 0 or t + 1 <= window) return 0;
    return t + 1 - window;
}

inline fn sparseExtIndex(
    topk_indices: []const i32,
    t: usize,
    topk: usize,
    slot: usize,
    ext_rows: usize,
    compress_ratio: usize,
) ?usize {
    const raw = topk_indices[t * topk + slot];
    if (raw < 0) return null;
    const idx: usize = @intCast(raw);
    if (idx >= ext_rows) return null;
    const need = (idx + 1) * compress_ratio;
    if (need > t + 1) return null;
    return idx;
}

fn sparseMlaValidate(
    q: []const f32,
    kv_swa: []const f32,
    kv_ext: []const f32,
    topk_indices: []const i32,
    sink: ?[]const f32,
    opts: SparseMlaOptions,
) !void {
    const T = opts.tokens;
    const H = opts.n_heads;
    const D = opts.head_dim;
    if (T == 0 or H == 0 or D == 0) return error.InvalidShape;
    if (opts.compress_ratio == 0 and opts.topk != 0) return error.InvalidConfig;
    if (q.len != T * H * D) return error.InvalidShape;
    if (kv_swa.len != T * D) return error.InvalidShape;
    if (kv_ext.len != opts.ext_rows * D) return error.InvalidShape;
    if (topk_indices.len != T * opts.topk) return error.InvalidShape;
    if (!std.math.isFinite(opts.scale)) return error.InvalidConfig;
    if (sink) |s| {
        if (s.len != H) return error.InvalidShape;
        for (s) |v| {
            if (std.math.isNan(v)) return error.InvalidConfig;
        }
    }
}

const SPARSE_MLA_PAR_THRESHOLD: usize = 131072;
const SPARSE_SIMD_LEN: usize = 8;
const SparseVec = @Vector(SPARSE_SIMD_LEN, f32);

inline fn simdDotF32(a: []const f32, b: []const f32) f32 {
    var acc0: SparseVec = @splat(0.0);
    var acc1: SparseVec = @splat(0.0);
    var i: usize = 0;
    while (i + SPARSE_SIMD_LEN * 2 <= a.len) : (i += SPARSE_SIMD_LEN * 2) {
        const va0: SparseVec = a[i..][0..SPARSE_SIMD_LEN].*;
        const vb0: SparseVec = b[i..][0..SPARSE_SIMD_LEN].*;
        const va1: SparseVec = a[i + SPARSE_SIMD_LEN ..][0..SPARSE_SIMD_LEN].*;
        const vb1: SparseVec = b[i + SPARSE_SIMD_LEN ..][0..SPARSE_SIMD_LEN].*;
        acc0 = @mulAdd(SparseVec, va0, vb0, acc0);
        acc1 = @mulAdd(SparseVec, va1, vb1, acc1);
    }
    while (i + SPARSE_SIMD_LEN <= a.len) : (i += SPARSE_SIMD_LEN) {
        const va: SparseVec = a[i..][0..SPARSE_SIMD_LEN].*;
        const vb: SparseVec = b[i..][0..SPARSE_SIMD_LEN].*;
        acc0 = @mulAdd(SparseVec, va, vb, acc0);
    }
    var sum: f32 = @reduce(.Add, acc0 + acc1);
    while (i < a.len) : (i += 1) {
        sum += a[i] * b[i];
    }
    return sum;
}

inline fn simdDot4F32(
    q0: []const f32,
    q1: []const f32,
    q2: []const f32,
    q3: []const f32,
    kv: []const f32,
) [4]f32 {
    var a0: SparseVec = @splat(0.0);
    var a1: SparseVec = @splat(0.0);
    var a2: SparseVec = @splat(0.0);
    var a3: SparseVec = @splat(0.0);
    var i: usize = 0;
    while (i + SPARSE_SIMD_LEN <= kv.len) : (i += SPARSE_SIMD_LEN) {
        const vkv: SparseVec = kv[i..][0..SPARSE_SIMD_LEN].*;
        a0 = @mulAdd(SparseVec, q0[i..][0..SPARSE_SIMD_LEN].*, vkv, a0);
        a1 = @mulAdd(SparseVec, q1[i..][0..SPARSE_SIMD_LEN].*, vkv, a1);
        a2 = @mulAdd(SparseVec, q2[i..][0..SPARSE_SIMD_LEN].*, vkv, a2);
        a3 = @mulAdd(SparseVec, q3[i..][0..SPARSE_SIMD_LEN].*, vkv, a3);
    }
    var s0 = @reduce(.Add, a0);
    var s1 = @reduce(.Add, a1);
    var s2 = @reduce(.Add, a2);
    var s3 = @reduce(.Add, a3);
    while (i < kv.len) : (i += 1) {
        const k = kv[i];
        s0 += q0[i] * k;
        s1 += q1[i] * k;
        s2 += q2[i] * k;
        s3 += q3[i] * k;
    }
    return .{ s0, s1, s2, s3 };
}

inline fn simdAxpyF32(acc: []f32, x: []const f32, w: f32) void {
    const vw: SparseVec = @splat(w);
    var i: usize = 0;
    while (i + SPARSE_SIMD_LEN * 2 <= acc.len) : (i += SPARSE_SIMD_LEN * 2) {
        const x0: SparseVec = x[i..][0..SPARSE_SIMD_LEN].*;
        const x1: SparseVec = x[i + SPARSE_SIMD_LEN ..][0..SPARSE_SIMD_LEN].*;
        const y0: SparseVec = acc[i..][0..SPARSE_SIMD_LEN].*;
        const y1: SparseVec = acc[i + SPARSE_SIMD_LEN ..][0..SPARSE_SIMD_LEN].*;
        acc[i..][0..SPARSE_SIMD_LEN].* = @mulAdd(SparseVec, vw, x0, y0);
        acc[i + SPARSE_SIMD_LEN ..][0..SPARSE_SIMD_LEN].* = @mulAdd(SparseVec, vw, x1, y1);
    }
    while (i + SPARSE_SIMD_LEN <= acc.len) : (i += SPARSE_SIMD_LEN) {
        const x0: SparseVec = x[i..][0..SPARSE_SIMD_LEN].*;
        const y0: SparseVec = acc[i..][0..SPARSE_SIMD_LEN].*;
        acc[i..][0..SPARSE_SIMD_LEN].* = @mulAdd(SparseVec, vw, x0, y0);
    }
    while (i < acc.len) : (i += 1) {
        acc[i] += w * x[i];
    }
}

inline fn simdAxpy4F32(
    acc0: []f32,
    acc1: []f32,
    acc2: []f32,
    acc3: []f32,
    kv: []const f32,
    w0: f32,
    w1: f32,
    w2: f32,
    w3: f32,
) void {
    const vw0: SparseVec = @splat(w0);
    const vw1: SparseVec = @splat(w1);
    const vw2: SparseVec = @splat(w2);
    const vw3: SparseVec = @splat(w3);
    var i: usize = 0;
    while (i + SPARSE_SIMD_LEN <= kv.len) : (i += SPARSE_SIMD_LEN) {
        const vkv: SparseVec = kv[i..][0..SPARSE_SIMD_LEN].*;
        acc0[i..][0..SPARSE_SIMD_LEN].* = @mulAdd(SparseVec, vw0, vkv, acc0[i..][0..SPARSE_SIMD_LEN].*);
        acc1[i..][0..SPARSE_SIMD_LEN].* = @mulAdd(SparseVec, vw1, vkv, acc1[i..][0..SPARSE_SIMD_LEN].*);
        acc2[i..][0..SPARSE_SIMD_LEN].* = @mulAdd(SparseVec, vw2, vkv, acc2[i..][0..SPARSE_SIMD_LEN].*);
        acc3[i..][0..SPARSE_SIMD_LEN].* = @mulAdd(SparseVec, vw3, vkv, acc3[i..][0..SPARSE_SIMD_LEN].*);
    }
    while (i < kv.len) : (i += 1) {
        const k = kv[i];
        acc0[i] += w0 * k;
        acc1[i] += w1 * k;
        acc2[i] += w2 * k;
        acc3[i] += w3 * k;
    }
}

inline fn simdDotPairF32(q: []const f32, go: []const f32, kv: []const f32) struct { qk: f32, gk: f32 } {
    var aq: SparseVec = @splat(0.0);
    var ag: SparseVec = @splat(0.0);
    var i: usize = 0;
    while (i + SPARSE_SIMD_LEN <= kv.len) : (i += SPARSE_SIMD_LEN) {
        const vkv: SparseVec = kv[i..][0..SPARSE_SIMD_LEN].*;
        aq = @mulAdd(SparseVec, q[i..][0..SPARSE_SIMD_LEN].*, vkv, aq);
        ag = @mulAdd(SparseVec, go[i..][0..SPARSE_SIMD_LEN].*, vkv, ag);
    }
    var sq = @reduce(.Add, aq);
    var sg = @reduce(.Add, ag);
    while (i < kv.len) : (i += 1) {
        const k = kv[i];
        sq += q[i] * k;
        sg += go[i] * k;
    }
    return .{ .qk = sq, .gk = sg };
}

inline fn simdDotPair4F32(
    q0: []const f32,
    q1: []const f32,
    q2: []const f32,
    q3: []const f32,
    go0: []const f32,
    go1: []const f32,
    go2: []const f32,
    go3: []const f32,
    kv: []const f32,
) struct { qk: [4]f32, gk: [4]f32 } {
    var aq0: SparseVec = @splat(0.0);
    var aq1: SparseVec = @splat(0.0);
    var aq2: SparseVec = @splat(0.0);
    var aq3: SparseVec = @splat(0.0);
    var ag0: SparseVec = @splat(0.0);
    var ag1: SparseVec = @splat(0.0);
    var ag2: SparseVec = @splat(0.0);
    var ag3: SparseVec = @splat(0.0);
    var i: usize = 0;
    while (i + SPARSE_SIMD_LEN <= kv.len) : (i += SPARSE_SIMD_LEN) {
        const vkv: SparseVec = kv[i..][0..SPARSE_SIMD_LEN].*;
        aq0 = @mulAdd(SparseVec, q0[i..][0..SPARSE_SIMD_LEN].*, vkv, aq0);
        aq1 = @mulAdd(SparseVec, q1[i..][0..SPARSE_SIMD_LEN].*, vkv, aq1);
        aq2 = @mulAdd(SparseVec, q2[i..][0..SPARSE_SIMD_LEN].*, vkv, aq2);
        aq3 = @mulAdd(SparseVec, q3[i..][0..SPARSE_SIMD_LEN].*, vkv, aq3);
        ag0 = @mulAdd(SparseVec, go0[i..][0..SPARSE_SIMD_LEN].*, vkv, ag0);
        ag1 = @mulAdd(SparseVec, go1[i..][0..SPARSE_SIMD_LEN].*, vkv, ag1);
        ag2 = @mulAdd(SparseVec, go2[i..][0..SPARSE_SIMD_LEN].*, vkv, ag2);
        ag3 = @mulAdd(SparseVec, go3[i..][0..SPARSE_SIMD_LEN].*, vkv, ag3);
    }
    var qk = [_]f32{ @reduce(.Add, aq0), @reduce(.Add, aq1), @reduce(.Add, aq2), @reduce(.Add, aq3) };
    var gk = [_]f32{ @reduce(.Add, ag0), @reduce(.Add, ag1), @reduce(.Add, ag2), @reduce(.Add, ag3) };
    while (i < kv.len) : (i += 1) {
        const k = kv[i];
        qk[0] += q0[i] * k;
        qk[1] += q1[i] * k;
        qk[2] += q2[i] * k;
        qk[3] += q3[i] * k;
        gk[0] += go0[i] * k;
        gk[1] += go1[i] * k;
        gk[2] += go2[i] * k;
        gk[3] += go3[i] * k;
    }
    return .{ .qk = qk, .gk = gk };
}

inline fn simdAccumBwdRow4(
    dq0: []f32,
    dq1: []f32,
    dq2: []f32,
    dq3: []f32,
    kv_grad: []f32,
    kv: []const f32,
    go0: []const f32,
    go1: []const f32,
    go2: []const f32,
    go3: []const f32,
    q0: []const f32,
    q1: []const f32,
    q2: []const f32,
    q3: []const f32,
    p: [4]f32,
    ds: [4]f32,
) void {
    const vp0: SparseVec = @splat(p[0]);
    const vp1: SparseVec = @splat(p[1]);
    const vp2: SparseVec = @splat(p[2]);
    const vp3: SparseVec = @splat(p[3]);
    const vds0: SparseVec = @splat(ds[0]);
    const vds1: SparseVec = @splat(ds[1]);
    const vds2: SparseVec = @splat(ds[2]);
    const vds3: SparseVec = @splat(ds[3]);
    var i: usize = 0;
    while (i + SPARSE_SIMD_LEN <= kv.len) : (i += SPARSE_SIMD_LEN) {
        const vkv: SparseVec = kv[i..][0..SPARSE_SIMD_LEN].*;
        dq0[i..][0..SPARSE_SIMD_LEN].* = @mulAdd(SparseVec, vds0, vkv, dq0[i..][0..SPARSE_SIMD_LEN].*);
        dq1[i..][0..SPARSE_SIMD_LEN].* = @mulAdd(SparseVec, vds1, vkv, dq1[i..][0..SPARSE_SIMD_LEN].*);
        dq2[i..][0..SPARSE_SIMD_LEN].* = @mulAdd(SparseVec, vds2, vkv, dq2[i..][0..SPARSE_SIMD_LEN].*);
        dq3[i..][0..SPARSE_SIMD_LEN].* = @mulAdd(SparseVec, vds3, vkv, dq3[i..][0..SPARSE_SIMD_LEN].*);

        var kg: SparseVec = kv_grad[i..][0..SPARSE_SIMD_LEN].*;
        kg = @mulAdd(SparseVec, vp0, go0[i..][0..SPARSE_SIMD_LEN].*, kg);
        kg = @mulAdd(SparseVec, vds0, q0[i..][0..SPARSE_SIMD_LEN].*, kg);
        kg = @mulAdd(SparseVec, vp1, go1[i..][0..SPARSE_SIMD_LEN].*, kg);
        kg = @mulAdd(SparseVec, vds1, q1[i..][0..SPARSE_SIMD_LEN].*, kg);
        kg = @mulAdd(SparseVec, vp2, go2[i..][0..SPARSE_SIMD_LEN].*, kg);
        kg = @mulAdd(SparseVec, vds2, q2[i..][0..SPARSE_SIMD_LEN].*, kg);
        kg = @mulAdd(SparseVec, vp3, go3[i..][0..SPARSE_SIMD_LEN].*, kg);
        kg = @mulAdd(SparseVec, vds3, q3[i..][0..SPARSE_SIMD_LEN].*, kg);
        kv_grad[i..][0..SPARSE_SIMD_LEN].* = kg;
    }
    while (i < kv.len) : (i += 1) {
        const k = kv[i];
        dq0[i] += ds[0] * k;
        dq1[i] += ds[1] * k;
        dq2[i] += ds[2] * k;
        dq3[i] += ds[3] * k;
        kv_grad[i] += (p[0] * go0[i] + ds[0] * q0[i]) +
            (p[1] * go1[i] + ds[1] * q1[i]) +
            (p[2] * go2[i] + ds[2] * q2[i]) +
            (p[3] * go3[i] + ds[3] * q3[i]);
    }
}

inline fn simdAccumBwdRow(
    dq: []f32,
    kv_grad: []f32,
    kv: []const f32,
    go: []const f32,
    q: []const f32,
    p_f32: f32,
    ds_scale: f32,
) void {
    const vp: SparseVec = @splat(p_f32);
    const vds: SparseVec = @splat(ds_scale);
    var i: usize = 0;
    while (i + SPARSE_SIMD_LEN <= dq.len) : (i += SPARSE_SIMD_LEN) {
        const vkv: SparseVec = kv[i..][0..SPARSE_SIMD_LEN].*;
        const vgo: SparseVec = go[i..][0..SPARSE_SIMD_LEN].*;
        const vq: SparseVec = q[i..][0..SPARSE_SIMD_LEN].*;
        dq[i..][0..SPARSE_SIMD_LEN].* = @mulAdd(SparseVec, vds, vkv, dq[i..][0..SPARSE_SIMD_LEN].*);
        var kg: SparseVec = kv_grad[i..][0..SPARSE_SIMD_LEN].*;
        kg = @mulAdd(SparseVec, vp, vgo, kg);
        kg = @mulAdd(SparseVec, vds, vq, kg);
        kv_grad[i..][0..SPARSE_SIMD_LEN].* = kg;
    }
    while (i < dq.len) : (i += 1) {
        dq[i] += ds_scale * kv[i];
        kv_grad[i] += p_f32 * go[i] + ds_scale * q[i];
    }
}

const SparseFwdWorker = struct {
    q: []const f32,
    kv_swa: []const f32,
    kv_ext: []const f32,
    topk_indices: []const i32,
    sink: ?[]const f32,
    opts: SparseMlaOptions,
    scale_val: f64,
    max_swa: usize,
    out: []f32,
    lse: []f64,
    next_t: *std.atomic.Value(usize),
    err: ?Allocator.Error = null,
    allocator: Allocator,

    fn run(self: *SparseFwdWorker) void {
        self.runImpl() catch |e| {
            self.err = e;
        };
    }

    fn runImpl(self: *SparseFwdWorker) Allocator.Error!void {
        const T = self.opts.tokens;
        const H = self.opts.n_heads;
        const D = self.opts.head_dim;
        const K = self.opts.topk;
        const scale_val = self.scale_val;

        const alloc = if (builtin.link_libc) std.heap.c_allocator else std.heap.page_allocator;
        const swa_w = try alloc.alloc(f32, 4 * self.max_swa);
        defer alloc.free(swa_w);
        const ext_w = try alloc.alloc(f32, 4 * K);
        defer alloc.free(ext_w);
        const valid_ext = try alloc.alloc(usize, K);
        defer alloc.free(valid_ext);
        const acc = try alloc.alloc(f32, 4 * D);
        defer alloc.free(acc);
        const sc_swa = try alloc.alloc(f64, 4 * self.max_swa);
        defer alloc.free(sc_swa);
        const sc_ext = try alloc.alloc(f64, 4 * K);
        defer alloc.free(sc_ext);

        const chunk_t: usize = 2;
        while (true) {
            const t_start = self.next_t.fetchAdd(chunk_t, .monotonic);
            if (t_start >= T) break;
            const t_end = @min(T, t_start + chunk_t);
            for (t_start..t_end) |t| {
                const lo = sparseSwaLo(t, self.opts.window);
                const swa_count = t - lo + 1;
                var n_ext: usize = 0;
                for (0..K) |slot| {
                    if (sparseExtIndex(self.topk_indices, t, K, slot, self.opts.ext_rows, self.opts.compress_ratio)) |idx| {
                        valid_ext[n_ext] = idx;
                        n_ext += 1;
                    }
                }

                var h: usize = 0;
                while (h + 4 <= H) : (h += 4) {
                    const q0 = self.q[(t * H + h + 0) * D ..][0..D];
                    const q1 = self.q[(t * H + h + 1) * D ..][0..D];
                    const q2 = self.q[(t * H + h + 2) * D ..][0..D];
                    const q3 = self.q[(t * H + h + 3) * D ..][0..D];

                    var max_sc = [_]f64{ -std.math.inf(f64), -std.math.inf(f64), -std.math.inf(f64), -std.math.inf(f64) };
                    for (0..swa_count) |ci| {
                        const kv_row = self.kv_swa[(lo + ci) * D ..][0..D];
                        const dots = simdDot4F32(q0, q1, q2, q3, kv_row);
                        inline for (0..4) |j| {
                            const sc = @as(f64, dots[j]) * scale_val;
                            sc_swa[j * self.max_swa + ci] = sc;
                            max_sc[j] = @max(max_sc[j], sc);
                        }
                    }
                    for (0..n_ext) |ei| {
                        const kv_row = self.kv_ext[valid_ext[ei] * D ..][0..D];
                        const dots = simdDot4F32(q0, q1, q2, q3, kv_row);
                        inline for (0..4) |j| {
                            const sc = @as(f64, dots[j]) * scale_val;
                            sc_ext[j * K + ei] = sc;
                            max_sc[j] = @max(max_sc[j], sc);
                        }
                    }

                    inline for (0..4) |j| {
                        const sink_v: f64 = if (self.sink) |s| toF64(s[h + j]) else -std.math.inf(f64);
                        const q_off = (t * H + h + j) * D;
                        if (sink_v == std.math.inf(f64)) {
                            @memset(self.out[q_off..][0..D], 0.0);
                            self.lse[t * H + h + j] = std.math.inf(f64);
                            @memset(swa_w[j * self.max_swa ..][0..swa_count], 0.0);
                            @memset(ext_w[j * K ..][0..n_ext], 0.0);
                        } else {
                            const m = @max(max_sc[j], sink_v);
                            var denom: f64 = 0.0;
                            const s_base = j * self.max_swa;
                            const sw_base = swa_w[s_base..][0..swa_count];
                            for (0..swa_count) |ci| {
                                const e = @exp(sc_swa[s_base + ci] - m);
                                denom += e;
                                sw_base[ci] = @floatCast(e);
                            }
                            const e_base = j * K;
                            const ew_base = ext_w[e_base..][0..n_ext];
                            for (0..n_ext) |ei| {
                                const e = @exp(sc_ext[e_base + ei] - m);
                                denom += e;
                                ew_base[ei] = @floatCast(e);
                            }
                            if (self.sink != null and sink_v > -std.math.inf(f64)) {
                                denom += @exp(sink_v - m);
                            }
                            self.lse[t * H + h + j] = m + @log(denom);
                            const inv_d: f32 = @floatCast(1.0 / denom);
                            for (sw_base) |*v| v.* *= inv_d;
                            for (ew_base) |*v| v.* *= inv_d;
                        }
                    }

                    @memset(acc, 0.0);
                    const a0 = acc[0..D];
                    const a1 = acc[D .. 2 * D];
                    const a2 = acc[2 * D .. 3 * D];
                    const a3 = acc[3 * D .. 4 * D];
                    for (0..swa_count) |ci| {
                        const kv_row = self.kv_swa[(lo + ci) * D ..][0..D];
                        simdAxpy4F32(
                            a0,
                            a1,
                            a2,
                            a3,
                            kv_row,
                            swa_w[0 * self.max_swa + ci],
                            swa_w[1 * self.max_swa + ci],
                            swa_w[2 * self.max_swa + ci],
                            swa_w[3 * self.max_swa + ci],
                        );
                    }
                    for (0..n_ext) |ei| {
                        const kv_row = self.kv_ext[valid_ext[ei] * D ..][0..D];
                        simdAxpy4F32(
                            a0,
                            a1,
                            a2,
                            a3,
                            kv_row,
                            ext_w[0 * K + ei],
                            ext_w[1 * K + ei],
                            ext_w[2 * K + ei],
                            ext_w[3 * K + ei],
                        );
                    }
                    inline for (0..4) |j| {
                        const sink_v: f64 = if (self.sink) |s| toF64(s[h + j]) else -std.math.inf(f64);
                        if (sink_v != std.math.inf(f64)) {
                            const q_off = (t * H + h + j) * D;
                            @memcpy(self.out[q_off..][0..D], acc[j * D ..][0..D]);
                        }
                    }
                }

                while (h < H) : (h += 1) {
                    const q_off = (t * H + h) * D;
                    const q_row = self.q[q_off..][0..D];
                    var max_score: f64 = -std.math.inf(f64);
                    for (0..swa_count) |ci| {
                        const sc = @as(f64, simdDotF32(q_row, self.kv_swa[(lo + ci) * D ..][0..D])) * scale_val;
                        sc_swa[ci] = sc;
                        max_score = @max(max_score, sc);
                    }
                    for (0..n_ext) |ei| {
                        const sc = @as(f64, simdDotF32(q_row, self.kv_ext[valid_ext[ei] * D ..][0..D])) * scale_val;
                        sc_ext[ei] = sc;
                        max_score = @max(max_score, sc);
                    }
                    const sink_v: f64 = if (self.sink) |s| toF64(s[h]) else -std.math.inf(f64);
                    if (sink_v == std.math.inf(f64)) {
                        @memset(self.out[q_off..][0..D], 0.0);
                        self.lse[t * H + h] = std.math.inf(f64);
                        continue;
                    }
                    const m = @max(max_score, sink_v);
                    var denom: f64 = 0.0;
                    for (0..swa_count) |ci| {
                        const e = @exp(sc_swa[ci] - m);
                        denom += e;
                        swa_w[ci] = @floatCast(e);
                    }
                    for (0..n_ext) |ei| {
                        const e = @exp(sc_ext[ei] - m);
                        denom += e;
                        ext_w[ei] = @floatCast(e);
                    }
                    if (self.sink != null and sink_v > -std.math.inf(f64)) {
                        denom += @exp(sink_v - m);
                    }
                    self.lse[t * H + h] = m + @log(denom);
                    const inv_d: f32 = @floatCast(1.0 / denom);
                    const a0 = acc[0..D];
                    @memset(a0, 0.0);
                    for (0..swa_count) |ci| {
                        simdAxpyF32(a0, self.kv_swa[(lo + ci) * D ..][0..D], swa_w[ci] * inv_d);
                    }
                    for (0..n_ext) |ei| {
                        simdAxpyF32(a0, self.kv_ext[valid_ext[ei] * D ..][0..D], ext_w[ei] * inv_d);
                    }
                    @memcpy(self.out[q_off..][0..D], a0);
                }
            }
        }
    }
};

fn sparseMlaForwardParallelSimd(
    allocator: Allocator,
    q: []const f32,
    kv_swa: []const f32,
    kv_ext: []const f32,
    topk_indices: []const i32,
    sink: ?[]const f32,
    opts: SparseMlaOptions,
    scale_val: f64,
    out: []f32,
    lse: []f64,
) !void {
    const T = opts.tokens;
    var max_swa: usize = if (opts.window == 0) T else @min(T, opts.window);
    if (max_swa == 0) max_swa = 1;
    const cpus = @min(std.Thread.getCpuCount() catch 1, 32);
    const want_workers = @min(T, @max(@as(usize, 1), cpus));
    var next_t = std.atomic.Value(usize).init(0);
    var workers: [32]SparseFwdWorker = undefined;
    var threads: [31]std.Thread = undefined;
    for (0..want_workers) |wi| {
        workers[wi] = .{
            .q = q,
            .kv_swa = kv_swa,
            .kv_ext = kv_ext,
            .topk_indices = topk_indices,
            .sink = sink,
            .opts = opts,
            .scale_val = scale_val,
            .max_swa = max_swa,
            .out = out,
            .lse = lse,
            .next_t = &next_t,
            .allocator = allocator,
        };
    }
    var spawned: usize = 0;
    for (1..want_workers) |wi| {
        threads[spawned] = std.Thread.spawn(.{}, SparseFwdWorker.run, .{&workers[wi]}) catch break;
        spawned += 1;
    }
    SparseFwdWorker.run(&workers[0]);
    for (threads[0..spawned]) |th| th.join();
    for (0..want_workers) |wi| {
        if (workers[wi].err) |e| return e;
    }
}

fn sparseMlaForwardScalar(
    allocator: Allocator,
    q: []const f32,
    kv_swa: []const f32,
    kv_ext: []const f32,
    topk_indices: []const i32,
    sink: ?[]const f32,
    opts: SparseMlaOptions,
    scale_val: f64,
    out: []f32,
    lse: []f64,
) !void {
    const T = opts.tokens;
    const H = opts.n_heads;
    const D = opts.head_dim;
    const K = opts.topk;

    var max_swa: usize = if (opts.window == 0) T else @min(T, opts.window);
    if (max_swa == 0) max_swa = 1;
    const swa_scores = try allocator.alloc(f64, max_swa);
    defer allocator.free(swa_scores);
    const ext_scores = try allocator.alloc(f64, K);
    defer allocator.free(ext_scores);
    const acc = try allocator.alloc(f64, D);
    defer allocator.free(acc);

    for (0..T) |t| {
        const lo = sparseSwaLo(t, opts.window);
        const swa_count = t - lo + 1;
        for (0..H) |h| {
            const q_off = (t * H + h) * D;
            var max_score: f64 = -std.math.inf(f64);
            for (0..swa_count) |ci| {
                const k = lo + ci;
                var dot: f64 = 0.0;
                for (0..D) |d| {
                    dot += toF64(q[q_off + d]) * toF64(kv_swa[k * D + d]);
                }
                const sc = dot * scale_val;
                swa_scores[ci] = sc;
                max_score = @max(max_score, sc);
            }
            for (0..K) |slot| {
                if (sparseExtIndex(topk_indices, t, K, slot, opts.ext_rows, opts.compress_ratio)) |idx| {
                    var dot: f64 = 0.0;
                    for (0..D) |d| {
                        dot += toF64(q[q_off + d]) * toF64(kv_ext[idx * D + d]);
                    }
                    const sc = dot * scale_val;
                    ext_scores[slot] = sc;
                    max_score = @max(max_score, sc);
                } else {
                    ext_scores[slot] = -std.math.inf(f64);
                }
            }
            const sink_v: f64 = if (sink) |s| toF64(s[h]) else -std.math.inf(f64);
            if (sink_v == std.math.inf(f64)) {
                // A +inf sink wins the entire softmax with value 0.
                for (0..D) |d| out[q_off + d] = 0.0;
                lse[t * H + h] = std.math.inf(f64);
                continue;
            }
            const m = @max(max_score, sink_v);
            var denom: f64 = 0.0;
            for (0..swa_count) |ci| denom += @exp(swa_scores[ci] - m);
            for (0..K) |slot| {
                if (sparseExtIndex(topk_indices, t, K, slot, opts.ext_rows, opts.compress_ratio) != null) {
                    denom += @exp(ext_scores[slot] - m);
                }
            }
            if (sink != null and sink_v > -std.math.inf(f64)) {
                denom += @exp(sink_v - m);
            }
            lse[t * H + h] = m + @log(denom);
            @memset(acc, 0.0);
            for (0..swa_count) |ci| {
                const w = @exp(swa_scores[ci] - m) / denom;
                const k = lo + ci;
                for (0..D) |d| acc[d] += w * toF64(kv_swa[k * D + d]);
            }
            for (0..K) |slot| {
                if (sparseExtIndex(topk_indices, t, K, slot, opts.ext_rows, opts.compress_ratio)) |idx| {
                    const w = @exp(ext_scores[slot] - m) / denom;
                    for (0..D) |d| acc[d] += w * toF64(kv_ext[idx * D + d]);
                }
            }
            for (0..D) |d| out[q_off + d] = toF32(acc[d]);
        }
    }
}

/// Sparse MLA forward over shared latent KV (`V = K = kv row`, one KV head).
///
/// Query `q` is `[tokens, n_heads, head_dim]`. `kv_swa` is `[tokens, head_dim]`
/// and each token causally attends to the SWA rows in
/// `[max(0, t+1-window), t]`. `topk_indices` is `[tokens, topk]` with signed
/// indices into `kv_ext` (`-1` ignores the slot); entries outside `ext_rows`
/// are ignored, and causal masking hides entries whose compressed group is not
/// complete at the query token. `sink` (optional, `[n_heads]`) is a per-head
/// logit of a virtual zero-value key: it increases the softmax denominator
/// without contributing a value vector. The returned `out` is
/// `[tokens, n_heads, head_dim]`.
pub fn sparseMlaForward(
    allocator: Allocator,
    q: []const f32,
    kv_swa: []const f32,
    kv_ext: []const f32,
    topk_indices: []const i32,
    sink: ?[]const f32,
    opts: SparseMlaOptions,
) !SparseMlaForward {
    try sparseMlaValidate(q, kv_swa, kv_ext, topk_indices, sink, opts);
    const T = opts.tokens;
    const H = opts.n_heads;
    const D = opts.head_dim;
    const K = opts.topk;
    const scale_val: f64 = if (opts.scale == 0.0)
        1.0 / @sqrt(@as(f64, @floatFromInt(D)))
    else
        toF64(opts.scale);

    const out = try allocator.alloc(f32, T * H * D);
    errdefer allocator.free(out);
    const lse = try allocator.alloc(f64, T * H);
    errdefer allocator.free(lse);

    var max_swa: usize = if (opts.window == 0) T else @min(T, opts.window);
    if (max_swa == 0) max_swa = 1;
    const work = T *| H *| (max_swa +| K) *| D;
    if (work >= SPARSE_MLA_PAR_THRESHOLD) {
        try sparseMlaForwardParallelSimd(allocator, q, kv_swa, kv_ext, topk_indices, sink, opts, scale_val, out, lse);
    } else {
        try sparseMlaForwardScalar(allocator, q, kv_swa, kv_ext, topk_indices, sink, opts, scale_val, out, lse);
    }

    const q_copy = try copyF32(allocator, q);
    errdefer allocator.free(q_copy);
    const kv_swa_copy = try copyF32(allocator, kv_swa);
    errdefer allocator.free(kv_swa_copy);
    const kv_ext_copy = try copyF32(allocator, kv_ext);
    errdefer allocator.free(kv_ext_copy);
    const topk_copy = try allocator.alloc(i32, topk_indices.len);
    errdefer allocator.free(topk_copy);
    @memcpy(topk_copy, topk_indices);
    const sink_copy = try copyOptF32(allocator, sink);
    errdefer freeOptF32(allocator, sink_copy);

    return .{
        .out = out,
        .cache = .{
            .allocator = allocator,
            .opts = opts,
            .scale_val = scale_val,
            .q = q_copy,
            .kv_swa = kv_swa_copy,
            .kv_ext = kv_ext_copy,
            .topk_indices = topk_copy,
            .sink = sink_copy,
            .lse = lse,
        },
    };
}

const SparseBwdWorker = struct {
    cache: *const SparseMlaCache,
    grad_out: []const f32,
    grad_q: []f32,
    kv_swa_buf: []f32,
    kv_ext_buf: []f32,
    sink_buf: []f32,
    max_swa: usize,
    next_t: *std.atomic.Value(usize),
    err: ?Allocator.Error = null,
    allocator: Allocator,

    fn run(self: *SparseBwdWorker) void {
        self.runImpl() catch |e| {
            self.err = e;
        };
    }

    fn runImpl(self: *SparseBwdWorker) Allocator.Error!void {
        const opts = self.cache.opts;
        const T = opts.tokens;
        const H = opts.n_heads;
        const D = opts.head_dim;
        const K = opts.topk;
        const scale_val = self.cache.scale_val;

        const alloc = if (builtin.link_libc) std.heap.c_allocator else std.heap.page_allocator;
        const p_swa = try alloc.alloc(f64, 4 * self.max_swa);
        defer alloc.free(p_swa);
        const dp_swa = try alloc.alloc(f64, 4 * self.max_swa);
        defer alloc.free(dp_swa);
        const p_ext = try alloc.alloc(f64, 4 * K);
        defer alloc.free(p_ext);
        const dp_ext = try alloc.alloc(f64, 4 * K);
        defer alloc.free(dp_ext);
        const valid_ext = try alloc.alloc(usize, K);
        defer alloc.free(valid_ext);
        const dq = try alloc.alloc(f32, 4 * D);
        defer alloc.free(dq);

        const chunk_t: usize = 2;
        while (true) {
            const t_start = self.next_t.fetchAdd(chunk_t, .monotonic);
            if (t_start >= T) break;
            const t_end = @min(T, t_start + chunk_t);
            for (t_start..t_end) |t| {
                const lo = sparseSwaLo(t, opts.window);
                const swa_count = t - lo + 1;
                var n_ext: usize = 0;
                for (0..K) |slot| {
                    if (sparseExtIndex(self.cache.topk_indices, t, K, slot, opts.ext_rows, opts.compress_ratio)) |idx| {
                        valid_ext[n_ext] = idx;
                        n_ext += 1;
                    }
                }
                var h: usize = 0;
                while (h + 4 <= H) : (h += 4) {
                    const lse0 = self.cache.lse[t * H + h + 0];
                    const lse1 = self.cache.lse[t * H + h + 1];
                    const lse2 = self.cache.lse[t * H + h + 2];
                    const lse3 = self.cache.lse[t * H + h + 3];
                    const fin0 = std.math.isFinite(lse0);
                    const fin1 = std.math.isFinite(lse1);
                    const fin2 = std.math.isFinite(lse2);
                    const fin3 = std.math.isFinite(lse3);
                    const lses = [_]f64{ lse0, lse1, lse2, lse3 };
                    const fins = [_]bool{ fin0, fin1, fin2, fin3 };
                    if (!(fin0 and fin1 and fin2 and fin3)) {
                        // Fall back to per-head if any head in the 4-group has +inf sink.
                        break;
                    }
                    const q0 = self.cache.q[(t * H + h + 0) * D ..][0..D];
                    const q1 = self.cache.q[(t * H + h + 1) * D ..][0..D];
                    const q2 = self.cache.q[(t * H + h + 2) * D ..][0..D];
                    const q3 = self.cache.q[(t * H + h + 3) * D ..][0..D];
                    const go0 = self.grad_out[(t * H + h + 0) * D ..][0..D];
                    const go1 = self.grad_out[(t * H + h + 1) * D ..][0..D];
                    const go2 = self.grad_out[(t * H + h + 2) * D ..][0..D];
                    const go3 = self.grad_out[(t * H + h + 3) * D ..][0..D];

                    var d_total = [_]f64{ 0.0, 0.0, 0.0, 0.0 };
                    for (0..swa_count) |ci| {
                        const kv_row = self.cache.kv_swa[(lo + ci) * D ..][0..D];
                        const dots = simdDotPair4F32(q0, q1, q2, q3, go0, go1, go2, go3, kv_row);
                        inline for (0..4) |j| {
                            const p = @exp(@as(f64, dots.qk[j]) * scale_val - lses[j]);
                            const dp: f64 = dots.gk[j];
                            p_swa[j * self.max_swa + ci] = p;
                            dp_swa[j * self.max_swa + ci] = dp;
                            d_total[j] += p * dp;
                        }
                    }
                    for (0..n_ext) |ei| {
                        const kv_row = self.cache.kv_ext[valid_ext[ei] * D ..][0..D];
                        const dots = simdDotPair4F32(q0, q1, q2, q3, go0, go1, go2, go3, kv_row);
                        inline for (0..4) |j| {
                            const p = @exp(@as(f64, dots.qk[j]) * scale_val - lses[j]);
                            const dp: f64 = dots.gk[j];
                            p_ext[j * K + ei] = p;
                            dp_ext[j * K + ei] = dp;
                            d_total[j] += p * dp;
                        }
                    }

                    @memset(dq, 0.0);
                    const dq0 = dq[0..D];
                    const dq1 = dq[D .. 2 * D];
                    const dq2 = dq[2 * D .. 3 * D];
                    const dq3 = dq[3 * D .. 4 * D];
                    for (0..swa_count) |ci| {
                        const k_off = (lo + ci) * D;
                        const p4 = [_]f32{
                            @floatCast(p_swa[0 * self.max_swa + ci]),
                            @floatCast(p_swa[1 * self.max_swa + ci]),
                            @floatCast(p_swa[2 * self.max_swa + ci]),
                            @floatCast(p_swa[3 * self.max_swa + ci]),
                        };
                        const ds4 = [_]f32{
                            @floatCast(p_swa[0 * self.max_swa + ci] * (dp_swa[0 * self.max_swa + ci] - d_total[0]) * scale_val),
                            @floatCast(p_swa[1 * self.max_swa + ci] * (dp_swa[1 * self.max_swa + ci] - d_total[1]) * scale_val),
                            @floatCast(p_swa[2 * self.max_swa + ci] * (dp_swa[2 * self.max_swa + ci] - d_total[2]) * scale_val),
                            @floatCast(p_swa[3 * self.max_swa + ci] * (dp_swa[3 * self.max_swa + ci] - d_total[3]) * scale_val),
                        };
                        simdAccumBwdRow4(
                            dq0,
                            dq1,
                            dq2,
                            dq3,
                            self.kv_swa_buf[k_off..][0..D],
                            self.cache.kv_swa[k_off..][0..D],
                            go0,
                            go1,
                            go2,
                            go3,
                            q0,
                            q1,
                            q2,
                            q3,
                            p4,
                            ds4,
                        );
                    }
                    for (0..n_ext) |ei| {
                        const e_off = valid_ext[ei] * D;
                        const p4 = [_]f32{
                            @floatCast(p_ext[0 * K + ei]),
                            @floatCast(p_ext[1 * K + ei]),
                            @floatCast(p_ext[2 * K + ei]),
                            @floatCast(p_ext[3 * K + ei]),
                        };
                        const ds4 = [_]f32{
                            @floatCast(p_ext[0 * K + ei] * (dp_ext[0 * K + ei] - d_total[0]) * scale_val),
                            @floatCast(p_ext[1 * K + ei] * (dp_ext[1 * K + ei] - d_total[1]) * scale_val),
                            @floatCast(p_ext[2 * K + ei] * (dp_ext[2 * K + ei] - d_total[2]) * scale_val),
                            @floatCast(p_ext[3 * K + ei] * (dp_ext[3 * K + ei] - d_total[3]) * scale_val),
                        };
                        simdAccumBwdRow4(
                            dq0,
                            dq1,
                            dq2,
                            dq3,
                            self.kv_ext_buf[e_off..][0..D],
                            self.cache.kv_ext[e_off..][0..D],
                            go0,
                            go1,
                            go2,
                            go3,
                            q0,
                            q1,
                            q2,
                            q3,
                            p4,
                            ds4,
                        );
                    }
                    inline for (0..4) |j| {
                        const q_off = (t * H + h + j) * D;
                        @memcpy(self.grad_q[q_off..][0..D], dq[j * D ..][0..D]);
                        if (self.cache.sink) |s| {
                            const sv = toF64(s[h + j]);
                            if (sv > -std.math.inf(f64) and sv < std.math.inf(f64)) {
                                const p_sink = @exp(sv - lses[j]);
                                self.sink_buf[h + j] += @floatCast(-p_sink * d_total[j]);
                            }
                        }
                    }
                    _ = fins;
                }
                while (h < H) : (h += 1) {
                    const lse = self.cache.lse[t * H + h];
                    const q_off = (t * H + h) * D;
                    if (!std.math.isFinite(lse)) {
                        @memset(self.grad_q[q_off..][0..D], 0.0);
                        continue;
                    }
                    const q_row = self.cache.q[q_off..][0..D];
                    const go = self.grad_out[q_off..][0..D];
                    var d_total: f64 = 0.0;
                    for (0..swa_count) |ci| {
                        const k = lo + ci;
                        const kv_row = self.cache.kv_swa[k * D ..][0..D];
                        const dots = simdDotPairF32(q_row, go, kv_row);
                        const p = @exp(@as(f64, dots.qk) * scale_val - lse);
                        const dp: f64 = dots.gk;
                        p_swa[ci] = p;
                        dp_swa[ci] = dp;
                        d_total += p * dp;
                    }
                    for (0..n_ext) |ei| {
                        const idx = valid_ext[ei];
                        const kv_row = self.cache.kv_ext[idx * D ..][0..D];
                        const dots = simdDotPairF32(q_row, go, kv_row);
                        const p = @exp(@as(f64, dots.qk) * scale_val - lse);
                        const dp: f64 = dots.gk;
                        p_ext[ei] = p;
                        dp_ext[ei] = dp;
                        d_total += p * dp;
                    }

                    const dq0 = dq[0..D];
                    @memset(dq0, 0.0);
                    for (0..swa_count) |ci| {
                        const k = lo + ci;
                        const k_off = k * D;
                        const p = p_swa[ci];
                        const ds_sc: f32 = @floatCast(p * (dp_swa[ci] - d_total) * scale_val);
                        const p_f32: f32 = @floatCast(p);
                        simdAccumBwdRow(dq0, self.kv_swa_buf[k_off..][0..D], self.cache.kv_swa[k_off..][0..D], go, q_row, p_f32, ds_sc);
                    }
                    for (0..n_ext) |ei| {
                        const e_off = valid_ext[ei] * D;
                        const p = p_ext[ei];
                        const ds_sc: f32 = @floatCast(p * (dp_ext[ei] - d_total) * scale_val);
                        const p_f32: f32 = @floatCast(p);
                        simdAccumBwdRow(dq0, self.kv_ext_buf[e_off..][0..D], self.cache.kv_ext[e_off..][0..D], go, q_row, p_f32, ds_sc);
                    }
                    @memcpy(self.grad_q[q_off..][0..D], dq0);

                    if (self.cache.sink) |s| {
                        const sv = toF64(s[h]);
                        if (sv > -std.math.inf(f64) and sv < std.math.inf(f64)) {
                            const p_sink = @exp(sv - lse);
                            self.sink_buf[h] += @floatCast(-p_sink * d_total);
                        }
                    }
                }
            }
        }
    }
};

fn sparseMlaBackwardParallelSimd(
    allocator: Allocator,
    cache: *const SparseMlaCache,
    grad_out: []const f32,
    grad_q: []f32,
    grad_kv_swa: []f32,
    grad_kv_ext: []f32,
    grad_sink: ?[]f32,
) !void {
    const opts = cache.opts;
    const T = opts.tokens;
    const H = opts.n_heads;
    const D = opts.head_dim;
    var max_swa: usize = if (opts.window == 0) T else @min(T, opts.window);
    if (max_swa == 0) max_swa = 1;

    @memset(grad_kv_swa, 0.0);
    @memset(grad_kv_ext, 0.0);
    if (grad_sink) |gs| @memset(gs, 0.0);

    const per_worker_elems = T * D + opts.ext_rows * D + H;
    const per_worker_bytes = @max(@as(usize, 1), per_worker_elems * @sizeOf(f32));
    const max_by_mem = @max(@as(usize, 1), (512 * 1024 * 1024) / per_worker_bytes);
    const cpus = @min(std.Thread.getCpuCount() catch 1, 32);
    const want_workers = @min(T, @min(cpus, max_by_mem));

    var next_t = std.atomic.Value(usize).init(0);
    if (want_workers <= 1) {
        var sink_dummy: [64]f32 = undefined;
        const sink_slice: []f32 = if (grad_sink) |gs| gs else sink_dummy[0..@min(H, sink_dummy.len)];
        const extra_sink = if (grad_sink == null and H > sink_dummy.len)
            try allocator.alloc(f32, H)
        else
            null;
        defer if (extra_sink) |es| allocator.free(es);
        var w = SparseBwdWorker{
            .cache = cache,
            .grad_out = grad_out,
            .grad_q = grad_q,
            .kv_swa_buf = grad_kv_swa,
            .kv_ext_buf = grad_kv_ext,
            .sink_buf = if (extra_sink) |es| es else sink_slice,
            .max_swa = max_swa,
            .next_t = &next_t,
            .allocator = allocator,
        };
        w.run();
        if (w.err) |e| return e;
        return;
    }

    var extra_swa: [31][]f32 = undefined;
    var extra_ext: [31][]f32 = undefined;
    var extra_sink: [31][]f32 = undefined;
    var alloc_count: usize = 0;
    errdefer {
        for (0..alloc_count) |i| {
            allocator.free(extra_swa[i]);
            allocator.free(extra_ext[i]);
            allocator.free(extra_sink[i]);
        }
    }
    while (alloc_count + 1 < want_workers) : (alloc_count += 1) {
        extra_swa[alloc_count] = try allocator.alloc(f32, T * D);
        errdefer allocator.free(extra_swa[alloc_count]);
        extra_ext[alloc_count] = try allocator.alloc(f32, opts.ext_rows * D);
        errdefer allocator.free(extra_ext[alloc_count]);
        extra_sink[alloc_count] = try allocator.alloc(f32, H);
        @memset(extra_swa[alloc_count], 0.0);
        @memset(extra_ext[alloc_count], 0.0);
        @memset(extra_sink[alloc_count], 0.0);
    }

    var w0_sink_fallback: ?[]f32 = null;
    defer if (w0_sink_fallback) |s| allocator.free(s);
    const w0_sink = if (grad_sink) |gs| gs else blk: {
        const s = try allocator.alloc(f32, H);
        @memset(s, 0.0);
        w0_sink_fallback = s;
        break :blk s;
    };

    var workers: [32]SparseBwdWorker = undefined;
    workers[0] = .{
        .cache = cache,
        .grad_out = grad_out,
        .grad_q = grad_q,
        .kv_swa_buf = grad_kv_swa,
        .kv_ext_buf = grad_kv_ext,
        .sink_buf = w0_sink,
        .max_swa = max_swa,
        .next_t = &next_t,
        .allocator = allocator,
    };
    var threads: [31]std.Thread = undefined;
    var spawned: usize = 0;
    for (1..want_workers) |wi| {
        workers[wi] = .{
            .cache = cache,
            .grad_out = grad_out,
            .grad_q = grad_q,
            .kv_swa_buf = extra_swa[wi - 1],
            .kv_ext_buf = extra_ext[wi - 1],
            .sink_buf = extra_sink[wi - 1],
            .max_swa = max_swa,
            .next_t = &next_t,
            .allocator = allocator,
        };
        threads[spawned] = std.Thread.spawn(.{}, SparseBwdWorker.run, .{&workers[wi]}) catch break;
        spawned += 1;
    }
    SparseBwdWorker.run(&workers[0]);
    for (threads[0..spawned]) |th| th.join();
    for (0..spawned + 1) |wi| {
        if (workers[wi].err) |e| return e;
    }
    for (0..spawned) |si| {
        simdAxpyF32(grad_kv_swa, extra_swa[si], 1.0);
        simdAxpyF32(grad_kv_ext, extra_ext[si], 1.0);
        if (grad_sink) |gs| {
            for (0..H) |h| gs[h] += extra_sink[si][h];
        }
    }
    for (0..alloc_count) |i| {
        allocator.free(extra_swa[i]);
        allocator.free(extra_ext[i]);
        allocator.free(extra_sink[i]);
    }
}

fn sparseMlaBackwardScalar(
    allocator: Allocator,
    cache: *const SparseMlaCache,
    grad_out: []const f32,
    grad_q: []f32,
    grad_kv_swa: []f32,
    grad_kv_ext: []f32,
    grad_sink: ?[]f32,
) !void {
    const opts = cache.opts;
    const T = opts.tokens;
    const H = opts.n_heads;
    const D = opts.head_dim;
    const K = opts.topk;

    const kv_swa_acc = try allocator.alloc(f64, T * D);
    defer allocator.free(kv_swa_acc);
    @memset(kv_swa_acc, 0.0);
    const kv_ext_acc = try allocator.alloc(f64, opts.ext_rows * D);
    defer allocator.free(kv_ext_acc);
    @memset(kv_ext_acc, 0.0);
    const sink_acc = try allocator.alloc(f64, H);
    defer allocator.free(sink_acc);
    @memset(sink_acc, 0.0);

    var max_swa: usize = if (opts.window == 0) T else @min(T, opts.window);
    if (max_swa == 0) max_swa = 1;
    const p_swa = try allocator.alloc(f64, max_swa);
    defer allocator.free(p_swa);
    const dp_swa = try allocator.alloc(f64, max_swa);
    defer allocator.free(dp_swa);
    const p_ext = try allocator.alloc(f64, K);
    defer allocator.free(p_ext);
    const dp_ext = try allocator.alloc(f64, K);
    defer allocator.free(dp_ext);
    const dq = try allocator.alloc(f64, D);
    defer allocator.free(dq);

    const scale_val = cache.scale_val;
    for (0..T) |t| {
        const lo = sparseSwaLo(t, opts.window);
        const swa_count = t - lo + 1;
        for (0..H) |h| {
            const lse = cache.lse[t * H + h];
            const q_off = (t * H + h) * D;
            if (!std.math.isFinite(lse)) {
                for (0..D) |d| grad_q[q_off + d] = 0.0;
                continue;
            }
            const go = grad_out[q_off..][0..D];
            var d_total: f64 = 0.0;
            for (0..swa_count) |ci| {
                const k = lo + ci;
                const k_off = k * D;
                var dot_qk: f64 = 0.0;
                var dp: f64 = 0.0;
                for (0..D) |d| {
                    const qv = toF64(cache.q[q_off + d]);
                    const kvv = toF64(cache.kv_swa[k_off + d]);
                    dot_qk += qv * kvv;
                    dp += toF64(go[d]) * kvv;
                }
                const p = @exp(dot_qk * scale_val - lse);
                p_swa[ci] = p;
                dp_swa[ci] = dp;
                d_total += p * dp;
            }
            for (0..K) |slot| {
                if (sparseExtIndex(cache.topk_indices, t, K, slot, opts.ext_rows, opts.compress_ratio)) |idx| {
                    const e_off = idx * D;
                    var dot_qk: f64 = 0.0;
                    var dp: f64 = 0.0;
                    for (0..D) |d| {
                        const qv = toF64(cache.q[q_off + d]);
                        const kvv = toF64(cache.kv_ext[e_off + d]);
                        dot_qk += qv * kvv;
                        dp += toF64(go[d]) * kvv;
                    }
                    const p = @exp(dot_qk * scale_val - lse);
                    p_ext[slot] = p;
                    dp_ext[slot] = dp;
                    d_total += p * dp;
                } else {
                    p_ext[slot] = 0.0;
                    dp_ext[slot] = 0.0;
                }
            }

            @memset(dq, 0.0);
            for (0..swa_count) |ci| {
                const k = lo + ci;
                const k_off = k * D;
                const p = p_swa[ci];
                const ds = p * (dp_swa[ci] - d_total);
                for (0..D) |d| {
                    const qv = toF64(cache.q[q_off + d]);
                    const kvv = toF64(cache.kv_swa[k_off + d]);
                    dq[d] += ds * scale_val * kvv;
                    kv_swa_acc[k_off + d] += p * toF64(go[d]) + ds * scale_val * qv;
                }
            }
            for (0..K) |slot| {
                if (sparseExtIndex(cache.topk_indices, t, K, slot, opts.ext_rows, opts.compress_ratio)) |idx| {
                    const e_off = idx * D;
                    const p = p_ext[slot];
                    const ds = p * (dp_ext[slot] - d_total);
                    for (0..D) |d| {
                        const qv = toF64(cache.q[q_off + d]);
                        const kvv = toF64(cache.kv_ext[e_off + d]);
                        dq[d] += ds * scale_val * kvv;
                        kv_ext_acc[e_off + d] += p * toF64(go[d]) + ds * scale_val * qv;
                    }
                }
            }
            for (0..D) |d| grad_q[q_off + d] = toF32(dq[d]);

            if (cache.sink) |s| {
                const sv = toF64(s[h]);
                if (sv > -std.math.inf(f64) and sv < std.math.inf(f64)) {
                    const p_sink = @exp(sv - lse);
                    sink_acc[h] += -p_sink * d_total;
                }
            }
        }
    }

    for (0..T * D) |i| grad_kv_swa[i] = toF32(kv_swa_acc[i]);
    for (0..opts.ext_rows * D) |i| grad_kv_ext[i] = toF32(kv_ext_acc[i]);
    if (grad_sink) |gs| {
        for (0..H) |h| gs[h] = toF32(sink_acc[h]);
    }
}

pub fn sparseMlaBackward(
    allocator: Allocator,
    cache: *const SparseMlaCache,
    grad_out: []const f32,
) !SparseMlaGrads {
    const opts = cache.opts;
    const T = opts.tokens;
    const H = opts.n_heads;
    const D = opts.head_dim;
    const K = opts.topk;
    if (grad_out.len != T * H * D) return error.InvalidShape;

    const grad_q = try allocator.alloc(f32, T * H * D);
    errdefer allocator.free(grad_q);
    const grad_kv_swa = try allocator.alloc(f32, T * D);
    errdefer allocator.free(grad_kv_swa);
    const grad_kv_ext = try allocator.alloc(f32, opts.ext_rows * D);
    errdefer allocator.free(grad_kv_ext);
    const grad_sink = if (cache.sink != null) try allocator.alloc(f32, H) else null;
    errdefer freeOptF32(allocator, grad_sink);

    var max_swa: usize = if (opts.window == 0) T else @min(T, opts.window);
    if (max_swa == 0) max_swa = 1;
    const work = T *| H *| (max_swa +| K) *| D;
    if (work >= SPARSE_MLA_PAR_THRESHOLD) {
        try sparseMlaBackwardParallelSimd(allocator, cache, grad_out, grad_q, grad_kv_swa, grad_kv_ext, grad_sink);
    } else {
        try sparseMlaBackwardScalar(allocator, cache, grad_out, grad_q, grad_kv_swa, grad_kv_ext, grad_sink);
    }

    return .{
        .allocator = allocator,
        .grad_q = grad_q,
        .grad_kv_swa = grad_kv_swa,
        .grad_kv_ext = grad_kv_ext,
        .grad_sink = grad_sink,
    };
}

// ---------------------------------------------------------------------------
// Grouped attention output projection wo_a (8 groups x 8 heads) + wo_b
// ---------------------------------------------------------------------------

pub const WoAOptions = struct {
    tokens: usize,
    n_groups: usize = 8,
    heads_per_group: usize = 8,
    head_dim: usize = 512,
    o_lora_rank: usize = 1024,
};

pub const WoACache = struct {
    allocator: Allocator,
    opts: WoAOptions,
    o: []f32, // [T, H, D]
    wo_a: []f32, // [G * o_lora, heads_per_group * D]

    pub fn deinit(self: *WoACache) void {
        self.allocator.free(self.o);
        self.allocator.free(self.wo_a);
        self.* = undefined;
    }
};

pub const WoAForward = struct {
    out: []f32, // [T, G * o_lora]
    cache: WoACache,

    pub fn deinit(self: *WoAForward) void {
        self.cache.allocator.free(self.out);
        self.cache.deinit();
        self.* = undefined;
    }
};

pub const WoAGrads = struct {
    allocator: Allocator,
    grad_o: []f32, // [T, H, D]
    grad_wo_a: []f32, // [G * o_lora, heads_per_group * D]

    pub fn deinit(self: *WoAGrads) void {
        self.allocator.free(self.grad_o);
        self.allocator.free(self.grad_wo_a);
        self.* = undefined;
    }
};

/// Grouped attention output projection: `o` is `[T, G * heads_per_group,
/// head_dim]`; each group g owns the consecutive head slice flattened to
/// `group_in = heads_per_group * head_dim`, and rows
/// `[g * o_lora_rank, (g+1) * o_lora_rank)` of `wo_a` project it to
/// `o_lora_rank` channels. Output is `[T, G * o_lora_rank]`.
pub fn woAForward(
    allocator: Allocator,
    o: []const f32,
    wo_a: []const f32,
    opts: WoAOptions,
) !WoAForward {
    if (opts.tokens == 0 or opts.n_groups == 0 or opts.heads_per_group == 0 or
        opts.head_dim == 0 or opts.o_lora_rank == 0) return error.InvalidShape;
    const T = opts.tokens;
    const G = opts.n_groups;
    const Hg = opts.heads_per_group;
    const D = opts.head_dim;
    const O = opts.o_lora_rank;
    const n_heads = G * Hg;
    const group_in = Hg * D;
    if (o.len != T * n_heads * D) return error.InvalidShape;
    if (wo_a.len != G * O * group_in) return error.InvalidShape;

    const out = try allocator.alloc(f32, T * G * O);
    errdefer allocator.free(out);
    for (0..T) |t| {
        for (0..G) |g| {
            const o_group = o[t * n_heads * D + g * group_in ..][0..group_in];
            for (0..O) |r| {
                const wrow = wo_a[(g * O + r) * group_in ..][0..group_in];
                var acc: f64 = 0.0;
                for (o_group, wrow) |ov, wv| acc += toF64(ov) * toF64(wv);
                out[t * G * O + g * O + r] = toF32(acc);
            }
        }
    }
    const o_copy = try copyF32(allocator, o);
    errdefer allocator.free(o_copy);
    const w_copy = try copyF32(allocator, wo_a);
    errdefer allocator.free(w_copy);
    return .{
        .out = out,
        .cache = .{
            .allocator = allocator,
            .opts = opts,
            .o = o_copy,
            .wo_a = w_copy,
        },
    };
}

pub fn woABackward(
    allocator: Allocator,
    cache: *const WoACache,
    grad_out: []const f32,
) !WoAGrads {
    const opts = cache.opts;
    const T = opts.tokens;
    const G = opts.n_groups;
    const Hg = opts.heads_per_group;
    const D = opts.head_dim;
    const O = opts.o_lora_rank;
    const n_heads = G * Hg;
    const group_in = Hg * D;
    if (grad_out.len != T * G * O) return error.InvalidShape;

    const grad_o = try allocator.alloc(f32, T * n_heads * D);
    errdefer allocator.free(grad_o);
    const grad_wo_a = try allocator.alloc(f32, G * O * group_in);
    errdefer allocator.free(grad_wo_a);
    const grad_w_acc = try allocator.alloc(f64, G * O * group_in);
    defer allocator.free(grad_w_acc);
    @memset(grad_w_acc, 0.0);
    const go_group = try allocator.alloc(f64, group_in);
    defer allocator.free(go_group);

    for (0..T) |t| {
        for (0..G) |g| {
            @memset(go_group, 0.0);
            for (0..O) |r| {
                const go = toF64(grad_out[t * G * O + g * O + r]);
                const wrow = cache.wo_a[(g * O + r) * group_in ..][0..group_in];
                for (0..group_in) |k| {
                    go_group[k] += go * toF64(wrow[k]);
                }
                const o_group = cache.o[t * n_heads * D + g * group_in ..][0..group_in];
                const wacc = grad_w_acc[(g * O + r) * group_in ..][0..group_in];
                for (0..group_in) |k| {
                    wacc[k] += go * toF64(o_group[k]);
                }
            }
            const grad_slice = grad_o[t * n_heads * D + g * group_in ..][0..group_in];
            for (0..group_in) |k| grad_slice[k] = toF32(go_group[k]);
        }
    }
    for (0..G * O * group_in) |i| grad_wo_a[i] = toF32(grad_w_acc[i]);

    return .{
        .allocator = allocator,
        .grad_o = grad_o,
        .grad_wo_a = grad_wo_a,
    };
}

pub const WoBOptions = struct {
    tokens: usize,
    o_groups: usize = 8,
    o_lora_rank: usize = 1024,
    hidden_size: usize = 5120,
};

pub const WoBCache = struct {
    allocator: Allocator,
    opts: WoBOptions,
    z: []f32, // [T, G * o_lora]
    wo_b: []f32, // [hidden, G * o_lora]

    pub fn deinit(self: *WoBCache) void {
        self.allocator.free(self.z);
        self.allocator.free(self.wo_b);
        self.* = undefined;
    }
};

pub const WoBForward = struct {
    out: []f32, // [T, hidden]
    cache: WoBCache,

    pub fn deinit(self: *WoBForward) void {
        self.cache.allocator.free(self.out);
        self.cache.deinit();
        self.* = undefined;
    }
};

pub const WoBGrads = struct {
    allocator: Allocator,
    grad_z: []f32, // [T, G * o_lora]
    grad_wo_b: []f32, // [hidden, G * o_lora]

    pub fn deinit(self: *WoBGrads) void {
        self.allocator.free(self.grad_z);
        self.allocator.free(self.grad_wo_b);
        self.* = undefined;
    }
};

/// Full-rank output projection `out = z @ wo_b^T`, with `z` [T, G*o_lora]
/// and `wo_b` [hidden, G*o_lora].
pub fn woBForward(
    allocator: Allocator,
    z: []const f32,
    wo_b: []const f32,
    opts: WoBOptions,
) !WoBForward {
    if (opts.tokens == 0 or opts.o_groups == 0 or opts.o_lora_rank == 0 or
        opts.hidden_size == 0) return error.InvalidShape;
    const T = opts.tokens;
    const in_dim = opts.o_groups * opts.o_lora_rank;
    const H = opts.hidden_size;
    if (z.len != T * in_dim) return error.InvalidShape;
    if (wo_b.len != H * in_dim) return error.InvalidShape;

    const out = try allocator.alloc(f32, T * H);
    errdefer allocator.free(out);
    for (0..T) |t| {
        const zrow = z[t * in_dim ..][0..in_dim];
        for (0..H) |h| {
            const wrow = wo_b[h * in_dim ..][0..in_dim];
            var acc: f64 = 0.0;
            for (zrow, wrow) |zv, wv| acc += toF64(zv) * toF64(wv);
            out[t * H + h] = toF32(acc);
        }
    }
    const z_copy = try copyF32(allocator, z);
    errdefer allocator.free(z_copy);
    const w_copy = try copyF32(allocator, wo_b);
    errdefer allocator.free(w_copy);
    return .{
        .out = out,
        .cache = .{
            .allocator = allocator,
            .opts = opts,
            .z = z_copy,
            .wo_b = w_copy,
        },
    };
}

pub fn woBBackward(
    allocator: Allocator,
    cache: *const WoBCache,
    grad_out: []const f32,
) !WoBGrads {
    const opts = cache.opts;
    const T = opts.tokens;
    const in_dim = opts.o_groups * opts.o_lora_rank;
    const H = opts.hidden_size;
    if (grad_out.len != T * H) return error.InvalidShape;

    const grad_z = try allocator.alloc(f32, T * in_dim);
    errdefer allocator.free(grad_z);
    const grad_wo_b = try allocator.alloc(f32, H * in_dim);
    errdefer allocator.free(grad_wo_b);
    const grad_w_acc = try allocator.alloc(f64, H * in_dim);
    defer allocator.free(grad_w_acc);
    @memset(grad_w_acc, 0.0);
    const gz = try allocator.alloc(f64, in_dim);
    defer allocator.free(gz);

    for (0..T) |t| {
        @memset(gz, 0.0);
        const zrow = cache.z[t * in_dim ..][0..in_dim];
        for (0..H) |h| {
            const go = toF64(grad_out[t * H + h]);
            const wrow = cache.wo_b[h * in_dim ..][0..in_dim];
            const wacc = grad_w_acc[h * in_dim ..][0..in_dim];
            for (0..in_dim) |k| {
                gz[k] += go * toF64(wrow[k]);
                wacc[k] += go * toF64(zrow[k]);
            }
        }
        const gz_out = grad_z[t * in_dim ..][0..in_dim];
        for (0..in_dim) |k| gz_out[k] = toF32(gz[k]);
    }
    for (0..H * in_dim) |i| grad_wo_b[i] = toF32(grad_w_acc[i]);

    return .{
        .allocator = allocator,
        .grad_z = grad_z,
        .grad_wo_b = grad_wo_b,
    };
}

// ---------------------------------------------------------------------------
// Router: sqrtsoftplus / noaux_tc biased top-k + dL/dlogits
// ---------------------------------------------------------------------------

pub const RouterScoring = enum { sqrtsoftplus, sigmoid };

pub const RouterOptions = struct {
    tokens: usize,
    num_experts: usize,
    top_k: usize = 6,
    scoring: RouterScoring = .sqrtsoftplus,
    norm_topk_prob: bool = true,
    routed_scaling_factor: f32 = 1.5,
};

pub const RouterCache = struct {
    allocator: Allocator,
    opts: RouterOptions,
    logits: []f32, // [T, E]
    indices: []u32, // [T, K]
    weights: []f32, // [T, K]

    pub fn deinit(self: *RouterCache) void {
        self.allocator.free(self.logits);
        self.allocator.free(self.indices);
        self.allocator.free(self.weights);
        self.* = undefined;
    }
};

pub const RouterForward = struct {
    indices: []u32, // [T, K]
    weights: []f32, // [T, K]
    cache: RouterCache,

    pub fn deinit(self: *RouterForward) void {
        self.cache.allocator.free(self.indices);
        self.cache.allocator.free(self.weights);
        self.cache.deinit();
        self.* = undefined;
    }
};

pub const RouterGrads = struct {
    allocator: Allocator,
    grad_logits: []f32, // [T, E]

    pub fn deinit(self: *RouterGrads) void {
        self.allocator.free(self.grad_logits);
        self.* = undefined;
    }
};

fn sqrtSoftplusF64(x: f64) f64 {
    if (x > 20.0) return @sqrt(x);
    if (x < -15.0) return @exp(x * 0.5);
    return @sqrt(std.math.log1p(@exp(x)));
}

fn sqrtSoftplusDerivF64(x: f64) f64 {
    if (x > 20.0) return 0.5 / @sqrt(x);
    if (x < -15.0) return 0.5 * @exp(x * 0.5);
    const sp = std.math.log1p(@exp(x));
    return sigmoidF64(x) / (2.0 * @sqrt(sp));
}

fn routerScoreF64(scoring: RouterScoring, x: f64) f64 {
    return switch (scoring) {
        .sqrtsoftplus => sqrtSoftplusF64(x),
        .sigmoid => sigmoidF64(x),
    };
}

fn routerScoreDerivF64(scoring: RouterScoring, x: f64) f64 {
    return switch (scoring) {
        .sqrtsoftplus => sqrtSoftplusDerivF64(x),
        .sigmoid => {
            const s = sigmoidF64(x);
            return s * (1.0 - s);
        },
    };
}

/// Router forward for DeepSeek-V4.1 `noaux_tc` / `sqrtsoftplus` routing:
/// scores = sqrt(softplus(logits)); top-k selection is ranked by
/// `score + e_score_correction_bias` (bias steers selection only, with
/// deterministic lower-expert-index tie breaking); selected weights use the
/// unbiased scores, optionally normalized to 1 and multiplied by
/// `routed_scaling_factor` (1.5 in DeepSeek-V4.1). `top_k` defaults to 6.
pub fn routerForward(
    allocator: Allocator,
    logits: []const f32,
    e_score_correction_bias: ?[]const f32,
    opts: RouterOptions,
) !RouterForward {
    if (opts.tokens == 0 or opts.num_experts == 0) return error.InvalidShape;
    if (opts.top_k == 0 or opts.top_k > opts.num_experts) return error.InvalidConfig;
    if (!std.math.isFinite(opts.routed_scaling_factor)) return error.InvalidConfig;
    const T = opts.tokens;
    const E = opts.num_experts;
    const K = opts.top_k;
    if (logits.len != T * E) return error.InvalidShape;
    if (e_score_correction_bias) |b| {
        if (b.len != E) return error.InvalidShape;
    }

    const out_indices = try allocator.alloc(u32, T * K);
    errdefer allocator.free(out_indices);
    const out_weights = try allocator.alloc(f32, T * K);
    errdefer allocator.free(out_weights);
    const cache_indices = try allocator.alloc(u32, T * K);
    errdefer allocator.free(cache_indices);
    const cache_weights = try allocator.alloc(f32, T * K);
    errdefer allocator.free(cache_weights);

    const scores = try allocator.alloc(f64, E);
    defer allocator.free(scores);
    const used = try allocator.alloc(u8, E);
    defer allocator.free(used);
    const sel_scores = try allocator.alloc(f64, K);
    defer allocator.free(sel_scores);

    const scale = toF64(opts.routed_scaling_factor);
    for (0..T) |t| {
        @memset(used, 0);
        for (0..E) |e| {
            const logit = toF64(logits[t * E + e]);
            scores[e] = routerScoreF64(opts.scoring, logit);
        }
        for (0..K) |slot| {
            var best_e: usize = 0;
            var best_v: f64 = -std.math.inf(f64);
            var found = false;
            for (0..E) |e| {
                if (used[e] != 0) continue;
                const bias_v: f64 = if (e_score_correction_bias) |b| toF64(b[e]) else 0.0;
                const choice = scores[e] + bias_v;
                if (!found or choice > best_v) {
                    found = true;
                    best_v = choice;
                    best_e = e;
                }
            }
            used[best_e] = 1;
            out_indices[t * K + slot] = @intCast(best_e);
            cache_indices[t * K + slot] = @intCast(best_e);
            sel_scores[slot] = scores[best_e];
        }
        if (opts.norm_topk_prob) {
            var sum_s: f64 = 0.0;
            for (sel_scores) |s| sum_s += s;
            const inv = if (sum_s > 0.0) scale / sum_s else 0.0;
            for (0..K) |slot| {
                const w = toF32(sel_scores[slot] * inv);
                out_weights[t * K + slot] = w;
                cache_weights[t * K + slot] = w;
            }
        } else {
            for (0..K) |slot| {
                const w = toF32(sel_scores[slot] * scale);
                out_weights[t * K + slot] = w;
                cache_weights[t * K + slot] = w;
            }
        }
    }

    const logits_copy = try copyF32(allocator, logits);
    errdefer allocator.free(logits_copy);
    return .{
        .indices = out_indices,
        .weights = out_weights,
        .cache = .{
            .allocator = allocator,
            .opts = opts,
            .logits = logits_copy,
            .indices = cache_indices,
            .weights = cache_weights,
        },
    };
}

/// Backward for `routerForward`: maps `grad_weights` [T, K] to `grad_logits`
/// [T, E]. Non-selected logits have zero gradient (hard top-k selection);
/// selection bias is piecewise constant and has zero derivative almost
/// everywhere, so only `dL/dlogits` is returned.
pub fn routerBackward(
    allocator: Allocator,
    cache: *const RouterCache,
    grad_weights: []const f32,
) !RouterGrads {
    const opts = cache.opts;
    const T = opts.tokens;
    const E = opts.num_experts;
    const K = opts.top_k;
    if (grad_weights.len != T * K) return error.InvalidShape;

    const grad_logits = try allocator.alloc(f32, T * E);
    errdefer allocator.free(grad_logits);
    @memset(grad_logits, 0.0);
    const sel_scores = try allocator.alloc(f64, K);
    defer allocator.free(sel_scores);
    const ds = try allocator.alloc(f64, K);
    defer allocator.free(ds);
    const scale = toF64(opts.routed_scaling_factor);

    for (0..T) |t| {
        var sum_s: f64 = 0.0;
        for (0..K) |slot| {
            const e = cache.indices[t * K + slot];
            const logit = toF64(cache.logits[t * E + e]);
            const s = routerScoreF64(opts.scoring, logit);
            sel_scores[slot] = s;
            sum_s += s;
        }
        if (opts.norm_topk_prob) {
            var sum_gw: f64 = 0.0;
            for (0..K) |slot| {
                sum_gw += toF64(grad_weights[t * K + slot]) * toF64(cache.weights[t * K + slot]);
            }
            if (sum_s > 0.0) {
                for (0..K) |slot| {
                    ds[slot] = (scale * toF64(grad_weights[t * K + slot]) - sum_gw) / sum_s;
                }
            } else {
                @memset(ds, 0.0);
            }
        } else {
            for (0..K) |slot| ds[slot] = scale * toF64(grad_weights[t * K + slot]);
        }
        for (0..K) |slot| {
            const e: usize = @intCast(cache.indices[t * K + slot]);
            const logit = toF64(cache.logits[t * E + e]);
            const deriv = routerScoreDerivF64(opts.scoring, logit);
            grad_logits[t * E + e] = toF32(ds[slot] * deriv);
        }
    }
    return .{ .allocator = allocator, .grad_logits = grad_logits };
}

// ---------------------------------------------------------------------------
// Clamped SwiGLU (swiglu_limit 10): gate max-clamped, up clamped to [-L, L]
// ---------------------------------------------------------------------------

pub const SwiGluClampOptions = struct {
    rows: usize,
    dim: usize,
    limit: f32 = 10.0,
};

pub const SwiGluClampCache = struct {
    allocator: Allocator,
    opts: SwiGluClampOptions,
    x: []f32, // [rows, 2 * dim]

    pub fn deinit(self: *SwiGluClampCache) void {
        self.allocator.free(self.x);
        self.* = undefined;
    }
};

pub const SwiGluClampForward = struct {
    out: []f32, // [rows, dim]
    cache: SwiGluClampCache,

    pub fn deinit(self: *SwiGluClampForward) void {
        self.cache.allocator.free(self.out);
        self.cache.deinit();
        self.* = undefined;
    }
};

pub const SwiGluClampGrads = struct {
    allocator: Allocator,
    grad_x: []f32, // [rows, 2 * dim]

    pub fn deinit(self: *SwiGluClampGrads) void {
        self.allocator.free(self.grad_x);
        self.* = undefined;
    }
};

/// Clamped SwiGLU forward. Input `x` is `[rows, 2 * dim]` with the gate half
/// first and the up half second. Matches vLLM's `SiluAndMulWithClamp`:
///   g = min(gate, limit)             (no lower clamp on the gate)
///   u = clamp(up, -limit, limit)
///   out = silu(g) * u
pub fn swiGluClampForward(
    allocator: Allocator,
    x: []const f32,
    opts: SwiGluClampOptions,
) !SwiGluClampForward {
    if (opts.rows == 0 or opts.dim == 0) return error.InvalidShape;
    if (!std.math.isFinite(opts.limit) or opts.limit < 0.0) return error.InvalidConfig;
    const rows = opts.rows;
    const dim = opts.dim;
    if (x.len != rows * 2 * dim) return error.InvalidShape;

    const out = try allocator.alloc(f32, rows * dim);
    errdefer allocator.free(out);
    const limit = toF64(opts.limit);
    for (0..rows) |r| {
        const xrow = x[r * 2 * dim ..][0 .. 2 * dim];
        for (0..dim) |i| {
            const gate_raw = toF64(xrow[i]);
            const up_raw = toF64(xrow[dim + i]);
            const g = @min(gate_raw, limit);
            const u = @min(@max(up_raw, -limit), limit);
            out[r * dim + i] = toF32(siluF64(g) * u);
        }
    }
    const x_copy = try copyF32(allocator, x);
    errdefer allocator.free(x_copy);
    return .{
        .out = out,
        .cache = .{
            .allocator = allocator,
            .opts = opts,
            .x = x_copy,
        },
    };
}

pub fn swiGluClampBackward(
    allocator: Allocator,
    cache: *const SwiGluClampCache,
    grad_out: []const f32,
) !SwiGluClampGrads {
    const opts = cache.opts;
    const rows = opts.rows;
    const dim = opts.dim;
    if (grad_out.len != rows * dim) return error.InvalidShape;
    const grad_x = try allocator.alloc(f32, rows * 2 * dim);
    errdefer allocator.free(grad_x);
    const limit = toF64(opts.limit);
    for (0..rows) |r| {
        const xrow = cache.x[r * 2 * dim ..][0 .. 2 * dim];
        for (0..dim) |i| {
            const gate_raw = toF64(xrow[i]);
            const up_raw = toF64(xrow[dim + i]);
            const g = @min(gate_raw, limit);
            const u = @min(@max(up_raw, -limit), limit);
            const go = toF64(grad_out[r * dim + i]);
            const mask_g: f64 = if (gate_raw <= limit) 1.0 else 0.0;
            const mask_u: f64 = if (up_raw >= -limit and up_raw <= limit) 1.0 else 0.0;
            grad_x[r * 2 * dim + i] = toF32(go * mask_g * siluGradF64(g) * u);
            grad_x[r * 2 * dim + dim + i] = toF32(go * mask_u * siluF64(g));
        }
    }
    return .{ .allocator = allocator, .grad_x = grad_x };
}

// ---------------------------------------------------------------------------
// Engram: n-gram hash, frozen table gather, gated residual forward/backward
// ---------------------------------------------------------------------------

pub const EngramHashOptions = struct {
    max_ngram_size: usize = 4,
    n_heads: usize = 8,
    /// Pad id in the compressed token id space (`token_map[pad_token_id]` in
    /// the reference); synthetic sequences may use it directly.
    pad_id: u32 = 2,
};

/// Engram n-gram hash ids.
///
/// `token_ids` are the compressed token ids for one contiguous sequence
/// starting at position 0. For each position t and n-gram size `shift + 1`
/// (shift 1..max-1) the rolling hash is
/// `xor_{s=0..shift} value(t-s) * multipliers[s]`, where missing history
/// (`t - s < 0`) or any dead token in the window forces `value = pad_id` from
/// that shift onward. Each hash column uses `rolling % primes[col] +
/// offsets[col]`. `multipliers` has one u64 entry per n-gram shift
/// (layer-specific), and `primes` / `offsets` have
/// `(max_ngram_size - 1) * n_heads` entries. Returns `[tokens, n_hash_cols]`
/// row ids suitable for `engramGatherForward`.
pub fn engramHashForward(
    allocator: Allocator,
    token_ids: []const u32,
    dead_mask: ?[]const u8,
    multipliers: []const u64,
    primes: []const u32,
    offsets: []const u32,
    opts: EngramHashOptions,
) ![]u32 {
    if (opts.max_ngram_size < 2 or opts.n_heads == 0) return error.InvalidConfig;
    const tokens = token_ids.len;
    if (dead_mask) |dm| {
        if (dm.len != tokens) return error.InvalidShape;
    }
    const n_hash_cols = (opts.max_ngram_size - 1) * opts.n_heads;
    if (multipliers.len < opts.max_ngram_size) return error.InvalidShape;
    if (primes.len != n_hash_cols or offsets.len != n_hash_cols) return error.InvalidShape;
    for (primes) |p| {
        if (p == 0) return error.InvalidLayout;
    }

    const out = try allocator.alloc(u32, tokens * n_hash_cols);
    errdefer allocator.free(out);
    const pad: u64 = opts.pad_id;
    for (0..tokens) |t| {
        var rolling: u64 = 0;
        var blocked = false;
        for (0..opts.max_ngram_size) |shift| {
            if (shift > t) blocked = true;
            if (!blocked) {
                const idx = t - shift;
                if (dead_mask) |dm| {
                    if (dm[idx] != 0) blocked = true;
                }
            }
            const value: u64 = if (blocked) pad else @as(u64, token_ids[t - shift]);
            rolling ^= value * multipliers[shift];
            if (shift > 0) {
                for (0..opts.n_heads) |head| {
                    const col = (shift - 1) * opts.n_heads + head;
                    const prime = primes[col];
                    const offset = offsets[col];
                    const h64 = (rolling % @as(u64, prime)) + @as(u64, offset);
                    if (h64 > std.math.maxInt(u32)) return error.HashOverflow;
                    out[t * n_hash_cols + col] = @intCast(h64);
                }
            }
        }
    }
    return out;
}

/// Gather frozen Engram rows: `table` is an ordinary in-memory slice
/// `[num_rows, head_dim]` (no mmap, no table gradient). `hash_ids` is
/// `[tokens, n_hash_cols]`; output is flattened per token to
/// `[tokens, n_hash_cols * head_dim]` in hash-column order.
pub fn engramGatherForward(
    allocator: Allocator,
    table: []const f32,
    hash_ids: []const u32,
    n_hash_cols: usize,
    head_dim: usize,
    num_rows: usize,
) ![]f32 {
    if (n_hash_cols == 0 or head_dim == 0) return error.InvalidShape;
    if (hash_ids.len % n_hash_cols != 0) return error.InvalidShape;
    if (table.len != num_rows * head_dim) return error.InvalidShape;
    const tokens = hash_ids.len / n_hash_cols;
    const out = try allocator.alloc(f32, tokens * n_hash_cols * head_dim);
    errdefer allocator.free(out);
    for (0..tokens) |t| {
        for (0..n_hash_cols) |col| {
            const row = hash_ids[t * n_hash_cols + col];
            if (row >= num_rows) return error.InvalidRowIndex;
            const src = table[@as(usize, row) * head_dim ..][0..head_dim];
            const dst = out[(t * n_hash_cols + col) * head_dim ..][0..head_dim];
            @memcpy(dst, src);
        }
    }
    return out;
}

pub const EngramGatedOptions = struct {
    tokens: usize,
    hc_mult: usize = 4,
    hidden_size: usize,
    eps: f32 = 1e-20,
    clamp_value: f32 = 1e-6,
};

pub const EngramGatedCache = struct {
    allocator: Allocator,
    opts: EngramGatedOptions,
    hidden: []f32, // [T, hc, D]
    kv: []f32, // [T, (hc + 1), D]
    q_weight: []f32, // [hc, D]
    k_weight: []f32, // [hc, D]
    token_mask: ?[]u8, // [T]

    pub fn deinit(self: *EngramGatedCache) void {
        self.allocator.free(self.hidden);
        self.allocator.free(self.kv);
        self.allocator.free(self.q_weight);
        self.allocator.free(self.k_weight);
        if (self.token_mask) |m| self.allocator.free(m);
        self.* = undefined;
    }
};

pub const EngramGatedForward = struct {
    out: []f32, // [T, hc, D]
    cache: EngramGatedCache,

    pub fn deinit(self: *EngramGatedForward) void {
        self.cache.allocator.free(self.out);
        self.cache.deinit();
        self.* = undefined;
    }
};

pub const EngramGatedGrads = struct {
    allocator: Allocator,
    grad_hidden: []f32, // [T, hc, D]
    grad_kv: []f32, // [T, (hc + 1), D]
    grad_q_weight: []f32, // [hc, D]
    grad_k_weight: []f32, // [hc, D]

    pub fn deinit(self: *EngramGatedGrads) void {
        self.allocator.free(self.grad_hidden);
        self.allocator.free(self.grad_kv);
        self.allocator.free(self.grad_q_weight);
        self.allocator.free(self.grad_k_weight);
        self.* = undefined;
    }
};

/// Engram gated residual forward.
///
/// For each token t, HC stream h, and channel d:
///   hidden_rms = rsqrt(mean(hidden_h^2) + eps)
///   key_rms    = rsqrt(mean(kv_h^2) + eps)
///   dot        = sum_d(hidden_h * q_h * k_h * kv_h) * hidden_rms * key_rms
///                * rsqrt(D)
///   gate_input = sign(dot) * sqrt(max(|dot|, clamp_value))
///   gate       = sigmoid(gate_input)  (forced to 0 when token_mask[t] == 0)
///   out_h      = hidden_h + gate * kv_value
/// where `kv[t]` stores `[hc keys of D, 1 shared value of D]`.
pub fn engramGatedResidualForward(
    allocator: Allocator,
    hidden: []const f32,
    kv: []const f32,
    q_weight: []const f32,
    k_weight: []const f32,
    token_mask: ?[]const u8,
    opts: EngramGatedOptions,
) !EngramGatedForward {
    if (opts.tokens == 0 or opts.hc_mult == 0 or opts.hidden_size == 0) return error.InvalidShape;
    if (!std.math.isFinite(opts.eps) or opts.eps <= 0.0) return error.InvalidConfig;
    if (!std.math.isFinite(opts.clamp_value) or opts.clamp_value < 0.0) return error.InvalidConfig;
    const T = opts.tokens;
    const hc = opts.hc_mult;
    const D = opts.hidden_size;
    const kv_width = (hc + 1) * D;
    if (hidden.len != T * hc * D) return error.InvalidShape;
    if (kv.len != T * kv_width) return error.InvalidShape;
    if (q_weight.len != hc * D or k_weight.len != hc * D) return error.InvalidShape;
    if (token_mask) |m| {
        if (m.len != T) return error.InvalidShape;
    }

    const out = try allocator.alloc(f32, T * hc * D);
    errdefer allocator.free(out);
    const D_f: f64 = @floatFromInt(D);
    const eps = toF64(opts.eps);
    const clamp_value = toF64(opts.clamp_value);
    const inv_sqrt_d = 1.0 / @sqrt(D_f);

    for (0..T) |t| {
        const active = if (token_mask) |m| m[t] != 0 else true;
        const kv_row = kv[t * kv_width ..][0..kv_width];
        const value_row = kv_row[hc * D ..][0..D];
        for (0..hc) |h| {
            const hidden_row = hidden[(t * hc + h) * D ..][0..D];
            const key_row = kv_row[h * D ..][0..D];
            const q_row = q_weight[h * D ..][0..D];
            const k_row = k_weight[h * D ..][0..D];
            var sq_h: f64 = 0.0;
            var sq_k: f64 = 0.0;
            for (0..D) |d| {
                const hv = toF64(hidden_row[d]);
                const kvv = toF64(key_row[d]);
                sq_h += hv * hv;
                sq_k += kvv * kvv;
            }
            const inv_h = 1.0 / @sqrt(sq_h / D_f + eps);
            const inv_k = 1.0 / @sqrt(sq_k / D_f + eps);
            var raw: f64 = 0.0;
            for (0..D) |d| {
                raw += toF64(hidden_row[d]) * toF64(q_row[d]) * toF64(k_row[d]) * toF64(key_row[d]);
            }
            const dot = raw * inv_h * inv_k * inv_sqrt_d;
            const gate_in_abs = @sqrt(@max(@abs(dot), clamp_value));
            const gate_input = if (dot < 0.0) -gate_in_abs else gate_in_abs;
            var gate = sigmoidF64(gate_input);
            if (!active) gate = 0.0;
            const out_row = out[(t * hc + h) * D ..][0..D];
            for (0..D) |d| {
                out_row[d] = toF32(toF64(hidden_row[d]) + gate * toF64(value_row[d]));
            }
        }
    }

    const hidden_copy = try copyF32(allocator, hidden);
    errdefer allocator.free(hidden_copy);
    const kv_copy = try copyF32(allocator, kv);
    errdefer allocator.free(kv_copy);
    const q_copy = try copyF32(allocator, q_weight);
    errdefer allocator.free(q_copy);
    const k_copy = try copyF32(allocator, k_weight);
    errdefer allocator.free(k_copy);
    var mask_copy: ?[]u8 = null;
    if (token_mask) |m| {
        const mc = try allocator.alloc(u8, T);
        errdefer allocator.free(mc);
        for (0..T) |i| mc[i] = if (m[i] != 0) 1 else 0;
        mask_copy = mc;
    }
    return .{
        .out = out,
        .cache = .{
            .allocator = allocator,
            .opts = opts,
            .hidden = hidden_copy,
            .kv = kv_copy,
            .q_weight = q_copy,
            .k_weight = k_copy,
            .token_mask = mask_copy,
        },
    };
}

pub fn engramGatedResidualBackward(
    allocator: Allocator,
    cache: *const EngramGatedCache,
    grad_out: []const f32,
) !EngramGatedGrads {
    const opts = cache.opts;
    const T = opts.tokens;
    const hc = opts.hc_mult;
    const D = opts.hidden_size;
    const kv_width = (hc + 1) * D;
    if (grad_out.len != T * hc * D) return error.InvalidShape;

    const grad_hidden = try allocator.alloc(f32, T * hc * D);
    errdefer allocator.free(grad_hidden);
    const grad_kv = try allocator.alloc(f32, T * kv_width);
    errdefer allocator.free(grad_kv);
    const grad_q_weight = try allocator.alloc(f32, hc * D);
    errdefer allocator.free(grad_q_weight);
    const grad_k_weight = try allocator.alloc(f32, hc * D);
    errdefer allocator.free(grad_k_weight);

    const q_acc = try allocator.alloc(f64, hc * D);
    defer allocator.free(q_acc);
    @memset(q_acc, 0.0);
    const k_acc = try allocator.alloc(f64, hc * D);
    defer allocator.free(k_acc);
    @memset(k_acc, 0.0);
    const value_acc = try allocator.alloc(f64, D);
    defer allocator.free(value_acc);

    const D_f: f64 = @floatFromInt(D);
    const eps = toF64(opts.eps);
    const clamp_value = toF64(opts.clamp_value);
    const inv_sqrt_d = 1.0 / @sqrt(D_f);

    for (0..T) |t| {
        @memset(value_acc, 0.0);
        const active = if (cache.token_mask) |m| m[t] != 0 else true;
        const kv_row = cache.kv[t * kv_width ..][0..kv_width];
        const value_row = kv_row[hc * D ..][0..D];
        for (0..hc) |h| {
            const hidden_row = cache.hidden[(t * hc + h) * D ..][0..D];
            const key_row = kv_row[h * D ..][0..D];
            const q_row = cache.q_weight[h * D ..][0..D];
            const k_row = cache.k_weight[h * D ..][0..D];
            const go_row = grad_out[(t * hc + h) * D ..][0..D];
            var sq_h: f64 = 0.0;
            var sq_k: f64 = 0.0;
            for (0..D) |d| {
                const hv = toF64(hidden_row[d]);
                const kvv = toF64(key_row[d]);
                sq_h += hv * hv;
                sq_k += kvv * kvv;
            }
            const inv_h = 1.0 / @sqrt(sq_h / D_f + eps);
            const inv_k = 1.0 / @sqrt(sq_k / D_f + eps);
            var raw: f64 = 0.0;
            for (0..D) |d| {
                raw += toF64(hidden_row[d]) * toF64(q_row[d]) * toF64(k_row[d]) * toF64(key_row[d]);
            }
            const dot = raw * inv_h * inv_k * inv_sqrt_d;
            const gate_in_abs = @sqrt(@max(@abs(dot), clamp_value));
            const gate_input = if (dot < 0.0) -gate_in_abs else gate_in_abs;
            var gate = sigmoidF64(gate_input);
            if (!active) gate = 0.0;

            var d_dot: f64 = 0.0;
            if (active) {
                var d_gate: f64 = 0.0;
                for (0..D) |d| d_gate += toF64(go_row[d]) * toF64(value_row[d]);
                const d_gate_input = d_gate * gate * (1.0 - gate);
                if (@abs(dot) > clamp_value) {
                    d_dot = d_gate_input / (2.0 * @sqrt(@abs(dot)));
                }
            }

            const factor_a = d_dot * inv_h * inv_k * inv_sqrt_d;
            const inv_h3 = inv_h * inv_h * inv_h;
            const inv_k3 = inv_k * inv_k * inv_k;
            const factor_inv_h = d_dot * raw * inv_k * inv_sqrt_d;
            const factor_inv_k = d_dot * raw * inv_h * inv_sqrt_d;

            const gh_row = grad_hidden[(t * hc + h) * D ..][0..D];
            const gk_row = grad_kv[t * kv_width + h * D ..][0..D];
            for (0..D) |d| {
                const hv = toF64(hidden_row[d]);
                const kvv = toF64(key_row[d]);
                const qv = toF64(q_row[d]);
                const kdv = toF64(k_row[d]);
                const go = toF64(go_row[d]);
                const dh_score = factor_a * qv * kdv * kvv -
                    factor_inv_h * inv_h3 * hv / D_f;
                gh_row[d] = toF32(go + dh_score);
                const dkey = factor_a * hv * qv * kdv -
                    factor_inv_k * inv_k3 * kvv / D_f;
                gk_row[d] = toF32(dkey);
                q_acc[h * D + d] += factor_a * hv * kdv * kvv;
                k_acc[h * D + d] += factor_a * hv * qv * kvv;
                value_acc[d] += gate * go;
            }
        }
        const gv_row = grad_kv[t * kv_width + hc * D ..][0..D];
        for (0..D) |d| gv_row[d] = toF32(value_acc[d]);
    }
    for (0..hc * D) |i| {
        grad_q_weight[i] = toF32(q_acc[i]);
        grad_k_weight[i] = toF32(k_acc[i]);
    }

    return .{
        .allocator = allocator,
        .grad_hidden = grad_hidden,
        .grad_kv = grad_kv,
        .grad_q_weight = grad_q_weight,
        .grad_k_weight = grad_k_weight,
    };
}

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

// ---------------------------------------------------------------------------
// RoPE tests
// ---------------------------------------------------------------------------

const TestRopeCtx = struct {
    x: [3 * 2 * 8]f32,
    g: [3 * 2 * 8]f32,
    positions: [3]u32 = .{ 0, 1, 17 },
    inverse: bool = false,

    fn loss(self: *TestRopeCtx) !f64 {
        var f = try ropeForward(testing.allocator, self.x[0..], .{
            .n_heads = 2,
            .head_dim = 8,
            .rope_dim = 4,
            .positions = self.positions[0..],
            .inverse = self.inverse,
            .scaling = .{
                .theta = 10_000.0,
                .factor = 1.0,
                .beta_fast = 32.0,
                .beta_slow = 1.0,
                .original_max_position_embeddings = 65_536,
            },
        });
        defer f.deinit();
        return dotLoss(f.out, self.g[0..]);
    }
};

test "dsv41 rope partial interleaved inverse yarn and finite-difference backward" {
    var rng = TestRng{};
    for ([_]bool{ false, true }) |inv| {
        var ctx = TestRopeCtx{ .x = undefined, .g = undefined, .inverse = inv };
        rng.fill(ctx.x[0..], -1.0, 1.0);
        rng.fill(ctx.g[0..], -1.0, 1.0);
        var fwd = try ropeForward(testing.allocator, ctx.x[0..], .{
            .n_heads = 2,
            .head_dim = 8,
            .rope_dim = 4,
            .positions = ctx.positions[0..],
            .inverse = inv,
            .scaling = .{
                .theta = 10_000.0,
                .factor = 1.0,
                .beta_fast = 32.0,
                .beta_slow = 1.0,
                .original_max_position_embeddings = 65_536,
            },
        });
        defer fwd.deinit();
        try expectFiniteSlice(fwd.out);
        var bw = try ropeBackward(testing.allocator, &fwd.cache, ctx.g[0..]);
        defer bw.deinit();
        try expectFiniteSlice(bw.grad_x);
        const targets = [_]FdTarget{
            .{ .name = "rope.x", .param = ctx.x[0..], .analytic = bw.grad_x },
        };
        try checkFiniteDiff(TestRopeCtx, &ctx, &targets, 1e-3, 1e-3);
    }

    // Interleaved pair formula on the rotated tail, prefix untouched.
    const positions = [_]u32{ 0, 1, 5 };
    var x: [3 * 1 * 8]f32 = @splat(0.0);
    for (0..3) |t| {
        for (0..8) |d| x[t * 8 + d] = @as(f32, @floatFromInt(t * 10 + d)) * 0.125;
    }
    x[1 * 8 + 4] = 0.5;
    x[1 * 8 + 5] = -1.0;
    x[1 * 8 + 6] = 2.0;
    x[1 * 8 + 7] = 0.25;
    const plain_opts = RopeOptions{
        .n_heads = 1,
        .head_dim = 8,
        .rope_dim = 4,
        .positions = positions[0..],
        .scaling = RopeScaling.dsv41_plain,
    };
    var fwd = try ropeForward(testing.allocator, x[0..], plain_opts);
    defer fwd.deinit();
    for (0..3) |t| {
        for (0..4) |d| try testing.expectApproxEqAbs(x[t * 8 + d], fwd.out[t * 8 + d], 1e-7);
    }
    // t=0 is identity; t=1 matches manually computed pair rotation.
    for (0..8) |d| try testing.expectApproxEqAbs(x[d], fwd.out[d], 1e-6);
    const inv0: f64 = 1.0;
    const inv1: f64 = std.math.pow(f64, 10_000.0, -2.0 / 4.0);
    const c0 = @cos(inv0);
    const s0 = @sin(inv0);
    const c1 = @cos(inv1);
    const s1 = @sin(inv1);
    try testing.expectApproxEqAbs(@as(f32, @floatCast(0.5 * c0 - (-1.0) * s0)), fwd.out[8 + 4], 1e-5);
    try testing.expectApproxEqAbs(@as(f32, @floatCast(0.5 * s0 + (-1.0) * c0)), fwd.out[8 + 5], 1e-5);
    try testing.expectApproxEqAbs(@as(f32, @floatCast(2.0 * c1 - 0.25 * s1)), fwd.out[8 + 6], 1e-5);
    try testing.expectApproxEqAbs(@as(f32, @floatCast(2.0 * s1 + 0.25 * c1)), fwd.out[8 + 7], 1e-5);

    // Inverse RoPE undoes forward RoPE.
    var inv_fwd = try inverseRopeForward(testing.allocator, fwd.out, plain_opts);
    defer inv_fwd.deinit();
    for (0..x.len) |i| try testing.expectApproxEqAbs(x[i], inv_fwd.out[i], 1e-5);

    // DeepSeek-V4.1 YaRN inv_freq: factor 16, beta 32/1, original 65536,
    // compress theta 160000. Plain SWA layers use factor 1, theta 10000.
    const pairs = 32;
    const freq_plain = try testing.allocator.alloc(f64, pairs);
    defer testing.allocator.free(freq_plain);
    const freq_compress = try testing.allocator.alloc(f64, pairs);
    defer testing.allocator.free(freq_compress);
    try ropeInvFreq(freq_plain, RopeScaling.dsv41_plain);
    try ropeInvFreq(freq_compress, RopeScaling.dsv41_compress);

    for (0..pairs) |i| {
        const expected_plain = std.math.pow(f64, 10_000.0, -2.0 * @as(f64, @floatFromInt(i)) / 64.0);
        try testing.expectApproxEqAbs(expected_plain, freq_plain[i], 1e-12);
    }
    const low = @max(@floor(yarnFindCorrectionDim(32.0, 64.0, 160_000.0, 65_536.0)), 0.0);
    const high = @min(@ceil(yarnFindCorrectionDim(1.0, 64.0, 160_000.0, 65_536.0)), 63.0);
    try testing.expectApproxEqAbs(15.0, low, 1e-9);
    try testing.expectApproxEqAbs(25.0, high, 1e-9);
    const extrap0 = 1.0;
    try testing.expectApproxEqAbs(extrap0, freq_compress[0], 1e-12);
    const extrap1 = std.math.pow(f64, 160_000.0, -2.0 / 64.0);
    try testing.expectApproxEqAbs(extrap1, freq_compress[1], 1e-12);
    try testing.expect(@abs(freq_compress[1] - freq_plain[1]) > 1e-5);
    const extrap31 = std.math.pow(f64, 160_000.0, -62.0 / 64.0);
    try testing.expectApproxEqAbs(extrap31 / 16.0, freq_compress[31], 1e-12);
    const ramp20 = (20.0 - low) / (high - low);
    const ex20 = std.math.pow(f64, 160_000.0, -40.0 / 64.0);
    const interp20 = ex20 / 16.0;
    const expected_mid = interp20 * ramp20 + ex20 * (1.0 - ramp20);
    try testing.expectApproxEqAbs(expected_mid, freq_compress[20], 1e-12);

    // cos/sin table uses positions * inv_freq and magnitude 1.
    var one_vec: [64]f32 = @splat(1.0);
    var one_pos = [_]u32{1};
    var c_fwd = try ropeForward(testing.allocator, one_vec[0..], .{
        .n_heads = 1,
        .head_dim = 64,
        .rope_dim = 64,
        .positions = one_pos[0..],
        .scaling = RopeScaling.dsv41_compress,
    });
    defer c_fwd.deinit();
    try testing.expectApproxEqAbs(@as(f32, @floatCast(@cos(
        @as(f64, @floatFromInt(one_pos[0])) * freq_compress[0],
    ))), c_fwd.cache.cos[0], 1e-6);
    try testing.expectApproxEqAbs(@as(f32, @floatCast(@sin(
        @as(f64, @floatFromInt(one_pos[0])) * freq_compress[31],
    ))), c_fwd.cache.sin[31], 1e-6);

    // Partial RoPE on the real head widths: last 64 of 512 and last 64 of 128.
    {
        const big_positions = [_]u32{ 3, 777 };
        var big_x: [2 * 2 * 512]f32 = undefined;
        rng.fill(big_x[0..], -1.0, 1.0);
        var big_fwd = try ropeForward(testing.allocator, big_x[0..], .{
            .n_heads = 2,
            .head_dim = 512,
            .rope_dim = 64,
            .positions = big_positions[0..],
            .scaling = RopeScaling.dsv41_compress,
        });
        defer big_fwd.deinit();
        for (0..2) |t| {
            for (0..2) |h| {
                const base = (t * 2 + h) * 512;
                for (0..448) |d| try testing.expectEqual(big_x[base + d], big_fwd.out[base + d]);
                var in_sq: f64 = 0.0;
                var out_sq: f64 = 0.0;
                for (448..512) |d| {
                    in_sq += toF64(big_x[base + d]) * toF64(big_x[base + d]);
                    out_sq += toF64(big_fwd.out[base + d]) * toF64(big_fwd.out[base + d]);
                }
                try testing.expectApproxEqAbs(in_sq, out_sq, 1e-3);
            }
        }
        var big_inv = try inverseRopeForward(testing.allocator, big_fwd.out, .{
            .n_heads = 2,
            .head_dim = 512,
            .rope_dim = 64,
            .positions = big_positions[0..],
            .scaling = RopeScaling.dsv41_compress,
        });
        defer big_inv.deinit();
        for (0..big_x.len) |i| try testing.expectApproxEqAbs(big_x[i], big_inv.out[i], 1e-4);
    }
    {
        const idx_positions = [_]u32{1};
        var idx_x: [1 * 1 * 128]f32 = undefined;
        rng.fill(idx_x[0..], -1.0, 1.0);
        var idx_fwd = try ropeForward(testing.allocator, idx_x[0..], .{
            .n_heads = 1,
            .head_dim = 128,
            .rope_dim = 64,
            .positions = idx_positions[0..],
            .scaling = RopeScaling.dsv41_compress,
        });
        defer idx_fwd.deinit();
        for (0..64) |d| try testing.expectEqual(idx_x[d], idx_fwd.out[d]);
        var changed = false;
        for (64..128) |d| {
            if (@abs(idx_fwd.out[d] - idx_x[d]) > 1e-6) changed = true;
        }
        try testing.expect(changed);
    }
}

// ---------------------------------------------------------------------------
// mHC tests
// ---------------------------------------------------------------------------

const TestMhcPreCtx = struct {
    residual: [8]f32,
    fn_mat: [24 * 8]f32,
    scale: [3]f32,
    base: [24]f32,
    gp: [4]f32,
    gc: [16]f32,
    gl: [2]f32,
    opts: MhcPreOptions = .{
        .tokens = 1,
        .hc_mult = 4,
        .hidden_size = 2,
        .rms_eps = 1e-5,
        .pre_eps = 1e-6,
        .sinkhorn_eps = 1e-6,
        .post_mult = 2.0,
        .sinkhorn_iters = 20,
    },

    fn loss(self: *TestMhcPreCtx) !f64 {
        var f = try mhcPreForward(
            testing.allocator,
            self.residual[0..],
            self.fn_mat[0..],
            self.scale[0..],
            self.base[0..],
            self.opts,
        );
        defer f.deinit();
        const a = try dotLoss(f.post_mix, self.gp[0..]);
        const b = try dotLoss(f.comb_mix, self.gc[0..]);
        const c = try dotLoss(f.layer_input, self.gl[0..]);
        return a + b + c;
    }
};

test "dsv41 mhc pre sinkhorn finite-difference backward" {
    var rng = TestRng{};
    var ctx = TestMhcPreCtx{
        .residual = undefined,
        .fn_mat = undefined,
        .scale = .{ 0.7, 0.5, 0.8 },
        .base = undefined,
        .gp = undefined,
        .gc = undefined,
        .gl = undefined,
    };
    rng.fill(ctx.residual[0..], -1.0, 1.0);
    rng.fill(ctx.fn_mat[0..], -0.5, 0.5);
    rng.fill(ctx.base[0..], -0.3, 0.3);
    rng.fill(ctx.gp[0..], -1.0, 1.0);
    rng.fill(ctx.gc[0..], -1.0, 1.0);
    rng.fill(ctx.gl[0..], -1.0, 1.0);

    var fwd = try mhcPreForward(
        testing.allocator,
        ctx.residual[0..],
        ctx.fn_mat[0..],
        ctx.scale[0..],
        ctx.base[0..],
        ctx.opts,
    );
    defer fwd.deinit();
    try expectFiniteSlice(fwd.post_mix);
    try expectFiniteSlice(fwd.comb_mix);
    try expectFiniteSlice(fwd.layer_input);
    for (fwd.post_mix) |v| {
        try testing.expect(v >= 0.0 and v <= 2.0);
    }
    // Doubly-stochastic-ish after 20 Sinkhorn iterations: column sums ~ 1.
    for (0..4) |c| {
        var s: f64 = 0.0;
        for (0..4) |r| s += toF64(fwd.comb_mix[r * 4 + c]);
        try testing.expectApproxEqAbs(1.0, s, 1e-4);
    }
    for (fwd.comb_mix) |v| try testing.expect(v >= 0.0);

    var bw = try mhcPreBackward(testing.allocator, &fwd.cache, .{
        .grad_post = ctx.gp[0..],
        .grad_comb = ctx.gc[0..],
        .grad_layer_input = ctx.gl[0..],
    });
    defer bw.deinit();
    try expectFiniteSlice(bw.grad_residual);
    try expectFiniteSlice(bw.grad_fn);
    try expectFiniteSlice(bw.grad_hc_scale);
    try expectFiniteSlice(bw.grad_hc_base);

    const targets = [_]FdTarget{
        .{ .name = "mhc_pre.residual", .param = ctx.residual[0..], .analytic = bw.grad_residual },
        .{ .name = "mhc_pre.fn", .param = ctx.fn_mat[0..], .analytic = bw.grad_fn },
        .{ .name = "mhc_pre.scale", .param = ctx.scale[0..], .analytic = bw.grad_hc_scale },
        .{ .name = "mhc_pre.base", .param = ctx.base[0..], .analytic = bw.grad_hc_base },
    };
    try checkFiniteDiff(TestMhcPreCtx, &ctx, &targets, 1e-3, 1e-3);
}

const TestMhcPostCtx = struct {
    x: [2 * 2]f32,
    residual: [2 * 4 * 2]f32,
    post: [2 * 4]f32,
    comb: [2 * 4 * 4]f32,
    g: [2 * 4 * 2]f32,
    opts: MhcPostOptions = .{ .tokens = 2, .hc_mult = 4, .hidden_size = 2 },

    fn loss(self: *TestMhcPostCtx) !f64 {
        var f = try mhcPostForward(
            testing.allocator,
            self.x[0..],
            self.residual[0..],
            self.post[0..],
            self.comb[0..],
            self.opts,
        );
        defer f.deinit();
        return dotLoss(f.out, self.g[0..]);
    }
};

const TestMhcCollapseCtx = struct {
    residual: [2 * 4 * 3]f32,
    pre: [2 * 4]f32,
    g: [2 * 3]f32,
    opts: MhcCollapseOptions = .{ .tokens = 2, .hc_mult = 4, .hidden_size = 3 },

    fn loss(self: *TestMhcCollapseCtx) !f64 {
        var f = try mhcCollapseForward(testing.allocator, self.residual[0..], self.pre[0..], self.opts);
        defer f.deinit();
        return dotLoss(f.out, self.g[0..]);
    }
};

const TestHcHeadCtx = struct {
    residual: [1 * 4 * 2]f32,
    fn_mat: [4 * 8]f32,
    scale: [1]f32,
    base: [4]f32,
    g: [1 * 2]f32,
    opts: HcHeadOptions = .{ .tokens = 1, .hc_mult = 4, .hidden_size = 2, .rms_eps = 1e-5, .hc_eps = 1e-6 },

    fn loss(self: *TestHcHeadCtx) !f64 {
        var f = try hcHeadForward(
            testing.allocator,
            self.residual[0..],
            self.fn_mat[0..],
            self.scale[0..],
            self.base[0..],
            self.opts,
        );
        defer f.deinit();
        return dotLoss(f.out, self.g[0..]);
    }
};

test "dsv41 mhc post collapse head finite-difference backward" {
    var rng = TestRng{};
    {
        var ctx = TestMhcPostCtx{
            .x = undefined,
            .residual = undefined,
            .post = undefined,
            .comb = undefined,
            .g = undefined,
        };
        rng.fill(ctx.x[0..], -1.0, 1.0);
        rng.fill(ctx.residual[0..], -1.0, 1.0);
        rng.fill(ctx.post[0..], -1.0, 1.0);
        rng.fill(ctx.comb[0..], -0.5, 0.5);
        rng.fill(ctx.g[0..], -1.0, 1.0);
        var fwd = try mhcPostForward(
            testing.allocator,
            ctx.x[0..],
            ctx.residual[0..],
            ctx.post[0..],
            ctx.comb[0..],
            ctx.opts,
        );
        defer fwd.deinit();
        try expectFiniteSlice(fwd.out);
        var bw = try mhcPostBackward(testing.allocator, &fwd.cache, ctx.g[0..]);
        defer bw.deinit();
        try expectFiniteSlice(bw.grad_x);
        const targets = [_]FdTarget{
            .{ .name = "mhc_post.x", .param = ctx.x[0..], .analytic = bw.grad_x },
            .{ .name = "mhc_post.residual", .param = ctx.residual[0..], .analytic = bw.grad_residual },
            .{ .name = "mhc_post.post", .param = ctx.post[0..], .analytic = bw.grad_post },
            .{ .name = "mhc_post.comb", .param = ctx.comb[0..], .analytic = bw.grad_comb },
        };
        try checkFiniteDiff(TestMhcPostCtx, &ctx, &targets, 1e-3, 1e-3);
    }
    {
        var ctx = TestMhcCollapseCtx{ .residual = undefined, .pre = undefined, .g = undefined };
        rng.fill(ctx.residual[0..], -1.0, 1.0);
        rng.fill(ctx.pre[0..], -0.8, 0.8);
        rng.fill(ctx.g[0..], -1.0, 1.0);
        var fwd = try mhcCollapseForward(testing.allocator, ctx.residual[0..], ctx.pre[0..], ctx.opts);
        defer fwd.deinit();
        try expectFiniteSlice(fwd.out);
        var bw = try mhcCollapseBackward(testing.allocator, &fwd.cache, ctx.g[0..]);
        defer bw.deinit();
        const targets = [_]FdTarget{
            .{ .name = "mhc_collapse.residual", .param = ctx.residual[0..], .analytic = bw.grad_residual },
            .{ .name = "mhc_collapse.pre", .param = ctx.pre[0..], .analytic = bw.grad_pre_mix },
        };
        try checkFiniteDiff(TestMhcCollapseCtx, &ctx, &targets, 1e-3, 1e-3);
    }
    {
        var ctx = TestHcHeadCtx{
            .residual = undefined,
            .fn_mat = undefined,
            .scale = .{0.9},
            .base = undefined,
            .g = undefined,
        };
        rng.fill(ctx.residual[0..], -1.0, 1.0);
        rng.fill(ctx.fn_mat[0..], -0.5, 0.5);
        rng.fill(ctx.base[0..], -0.3, 0.3);
        rng.fill(ctx.g[0..], -1.0, 1.0);
        var fwd = try hcHeadForward(
            testing.allocator,
            ctx.residual[0..],
            ctx.fn_mat[0..],
            ctx.scale[0..],
            ctx.base[0..],
            ctx.opts,
        );
        defer fwd.deinit();
        try expectFiniteSlice(fwd.out);
        var bw = try hcHeadBackward(testing.allocator, &fwd.cache, ctx.g[0..]);
        defer bw.deinit();
        const targets = [_]FdTarget{
            .{ .name = "hc_head.residual", .param = ctx.residual[0..], .analytic = bw.grad_residual },
            .{ .name = "hc_head.fn", .param = ctx.fn_mat[0..], .analytic = bw.grad_fn },
            .{ .name = "hc_head.scale", .param = ctx.scale[0..], .analytic = bw.grad_hc_scale },
            .{ .name = "hc_head.base", .param = ctx.base[0..], .analytic = bw.grad_hc_base },
        };
        try checkFiniteDiff(TestHcHeadCtx, &ctx, &targets, 1e-3, 1e-3);
    }
}

// ---------------------------------------------------------------------------
// Compressor tests
// ---------------------------------------------------------------------------

const TestCompressor1Ctx = struct {
    kv: [2 * 1 * 3]f32,
    w: [3]f32,
    g: [2 * 3]f32,
    opts: CompressorOptions = .{ .groups = 2, .ratio = 1, .head_dim = 3, .rms_eps = 1e-5 },

    fn loss(self: *TestCompressor1Ctx) !f64 {
        var f = try compressorForward(testing.allocator, self.kv[0..], null, self.w[0..], self.opts);
        defer f.deinit();
        return dotLoss(f.out, self.g[0..]);
    }
};

const TestCompressor2Ctx = struct {
    kv: [2 * 2 * 3]f32,
    gate: [2 * 2 * 3]f32,
    w: [3]f32,
    g: [2 * 3]f32,
    opts: CompressorOptions = .{ .groups = 2, .ratio = 2, .head_dim = 3, .rms_eps = 1e-5 },

    fn loss(self: *TestCompressor2Ctx) !f64 {
        var f = try compressorForward(testing.allocator, self.kv[0..], self.gate[0..], self.w[0..], self.opts);
        defer f.deinit();
        return dotLoss(f.out, self.g[0..]);
    }
};

test "dsv41 compressor ratio 1 and 2 pooling gate rmsnorm backward" {
    var rng = TestRng{};
    {
        var ctx = TestCompressor1Ctx{ .kv = undefined, .w = undefined, .g = undefined };
        rng.fill(ctx.kv[0..], -1.0, 1.0);
        rng.fill(ctx.w[0..], 0.5, 1.5);
        rng.fill(ctx.g[0..], -1.0, 1.0);
        var fwd = try compressorForward(
            testing.allocator,
            ctx.kv[0..],
            null,
            ctx.w[0..],
            ctx.opts,
        );
        defer fwd.deinit();
        try expectFiniteSlice(fwd.out);
        var bw = try compressorBackward(testing.allocator, &fwd.cache, ctx.g[0..]);
        defer bw.deinit();
        try testing.expect(bw.grad_gate == null);
        const targets = [_]FdTarget{
            .{ .name = "compressor1.kv", .param = ctx.kv[0..], .analytic = bw.grad_kv },
            .{ .name = "compressor1.w", .param = ctx.w[0..], .analytic = bw.grad_weight },
        };
        try checkFiniteDiff(TestCompressor1Ctx, &ctx, &targets, 1e-3, 1e-3);
    }
    {
        var ctx = TestCompressor2Ctx{ .kv = undefined, .gate = undefined, .w = undefined, .g = undefined };
        rng.fill(ctx.kv[0..], -1.0, 1.0);
        rng.fill(ctx.gate[0..], -1.0, 1.0);
        rng.fill(ctx.w[0..], 0.5, 1.5);
        rng.fill(ctx.g[0..], -1.0, 1.0);
        var fwd = try compressorForward(
            testing.allocator,
            ctx.kv[0..],
            ctx.gate[0..],
            ctx.w[0..],
            ctx.opts,
        );
        defer fwd.deinit();
        try expectFiniteSlice(fwd.out);
        var bw = try compressorBackward(testing.allocator, &fwd.cache, ctx.g[0..]);
        defer bw.deinit();
        try testing.expect(bw.grad_gate != null);
        const targets = [_]FdTarget{
            .{ .name = "compressor2.kv", .param = ctx.kv[0..], .analytic = bw.grad_kv },
            .{ .name = "compressor2.gate", .param = ctx.gate[0..], .analytic = bw.grad_gate.? },
            .{ .name = "compressor2.w", .param = ctx.w[0..], .analytic = bw.grad_weight },
        };
        try checkFiniteDiff(TestCompressor2Ctx, &ctx, &targets, 1e-3, 1e-3);
    }

    // Symmetric gate logits (all zero => p=0.5) gives pair mean pooling; RMSNorm
    // with weight 1 yields unit mean-square (modulo eps).
    var kv = [_]f32{ 1.0, 2.0, 3.0, 3.0, 4.0, 5.0 };
    var gate: [6]f32 = @splat(0.0);
    var w = [_]f32{ 1.0, 1.0, 1.0 };
    var out_f = try compressorForward(
        testing.allocator,
        kv[0..],
        gate[0..],
        w[0..],
        .{ .groups = 1, .ratio = 2, .head_dim = 3, .rms_eps = 1e-5 },
    );
    defer out_f.deinit();
    const pooled = [_]f32{ 2.0, 3.0, 4.0 };
    var sq: f64 = 0.0;
    for (pooled) |v| sq += @as(f64, v) * @as(f64, v);
    const inv = 1.0 / @sqrt(sq / 3.0 + 1e-5);
    for (0..3) |d| {
        try testing.expectApproxEqAbs(@as(f32, @floatCast(@as(f64, pooled[d]) * inv)), out_f.out[d], 1e-6);
    }
    // Per-channel softmax gate: channel 2 strongly prefers row 0.
    // channel 0 and 1 use mean pooling (2 and 3); channel 2 uses ~1.0*3
    // (row 0) instead of mean 4 (row 0 is 3, row 1 is 5).
    var kv_gate = [_]f32{ 1.0, 2.0, 3.0, 3.0, 4.0, 5.0 };
    var gate2 = [_]f32{ 0.0, 0.0, 10.0, 0.0, 0.0, 0.0 };
    var out_g = try compressorForward(
        testing.allocator,
        kv_gate[0..],
        gate2[0..],
        w[0..],
        .{ .groups = 1, .ratio = 2, .head_dim = 3, .rms_eps = 1e-5 },
    );
    defer out_g.deinit();
    const p0 = 1.0 / (1.0 + @exp(-10.0));
    const p1 = 1.0 - p0;
    const pooled_g = [_]f64{ 0.5 * 1.0 + 0.5 * 3.0, 0.5 * 2.0 + 0.5 * 4.0, p0 * 3.0 + p1 * 5.0 };
    var sq_g: f64 = 0.0;
    for (pooled_g) |v| sq_g += v * v;
    const inv_g = 1.0 / @sqrt(sq_g / 3.0 + 1e-5);
    for (0..3) |d| {
        try testing.expectApproxEqAbs(@as(f32, @floatCast(pooled_g[d] * inv_g)), out_g.out[d], 1e-5);
    }
}

// ---------------------------------------------------------------------------
// Sparse MLA tests
// ---------------------------------------------------------------------------

const TestSparseCtx = struct {
    q: [3 * 2 * 3]f32,
    kv_swa: [3 * 3]f32,
    kv_ext: [2 * 3]f32,
    topk: [3 * 2]i32 = .{ -1, 1, 0, -1, 1, 0 },
    sink: [2]f32,
    g: [3 * 2 * 3]f32,
    opts: SparseMlaOptions = .{
        .tokens = 3,
        .n_heads = 2,
        .head_dim = 3,
        .window = 2,
        .topk = 2,
        .ext_rows = 2,
        .compress_ratio = 1,
        .scale = 0.0,
    },

    fn loss(self: *TestSparseCtx) !f64 {
        var f = try sparseMlaForward(
            testing.allocator,
            self.q[0..],
            self.kv_swa[0..],
            self.kv_ext[0..],
            self.topk[0..],
            self.sink[0..],
            self.opts,
        );
        defer f.deinit();
        return dotLoss(f.out, self.g[0..]);
    }
};

test "dsv41 sparse mla masks topk causal sink backward" {
    var rng = TestRng{};
    var ctx = TestSparseCtx{
        .q = undefined,
        .kv_swa = undefined,
        .kv_ext = undefined,
        .sink = undefined,
        .g = undefined,
    };
    rng.fill(ctx.q[0..], -1.0, 1.0);
    rng.fill(ctx.kv_swa[0..], -1.0, 1.0);
    rng.fill(ctx.kv_ext[0..], -1.0, 1.0);
    rng.fill(ctx.sink[0..], -0.5, 0.5);
    rng.fill(ctx.g[0..], -1.0, 1.0);

    var fwd = try sparseMlaForward(
        testing.allocator,
        ctx.q[0..],
        ctx.kv_swa[0..],
        ctx.kv_ext[0..],
        ctx.topk[0..],
        ctx.sink[0..],
        ctx.opts,
    );
    defer fwd.deinit();
    try expectFiniteSlice(fwd.out);
    var bw = try sparseMlaBackward(testing.allocator, &fwd.cache, ctx.g[0..]);
    defer bw.deinit();
    try expectFiniteSlice(bw.grad_q);
    try expectFiniteSlice(bw.grad_kv_swa);
    try expectFiniteSlice(bw.grad_kv_ext);
    try testing.expect(bw.grad_sink != null);
    try expectFiniteSlice(bw.grad_sink.?);

    const targets = [_]FdTarget{
        .{ .name = "mla.q", .param = ctx.q[0..], .analytic = bw.grad_q },
        .{ .name = "mla.kv_swa", .param = ctx.kv_swa[0..], .analytic = bw.grad_kv_swa },
        .{ .name = "mla.kv_ext", .param = ctx.kv_ext[0..], .analytic = bw.grad_kv_ext },
        .{ .name = "mla.sink", .param = ctx.sink[0..], .analytic = bw.grad_sink.? },
    };
    try checkFiniteDiff(TestSparseCtx, &ctx, &targets, 1e-3, 1e-3);

    // Sliding window / causal mask: token 3 with window 2 sees SWA rows 2 and
    // 3 only; token 0 sees only row 0.
    {
        const T = 4;
        const H = 1;
        const D = 2;
        var q = [_]f32{ 0.5, -0.25, 0.7, 0.1, -0.3, 0.8, 0.2, 0.6 };
        var kv = [_]f32{ 1.0, 0.2, -0.4, 0.7, 0.3, -0.9, 0.8, 0.5 };
        const topk_empty: [0]i32 = .{};
        const opts = SparseMlaOptions{
            .tokens = T,
            .n_heads = H,
            .head_dim = D,
            .window = 2,
            .topk = 0,
            .ext_rows = 0,
        };
        var base_fwd = try sparseMlaForward(testing.allocator, q[0..], kv[0..], &.{}, topk_empty[0..], null, opts);
        defer base_fwd.deinit();
        // Changing SWA row 1 (outside token 3's window) leaves token 3 unchanged.
        var kv2 = kv;
        kv2[1 * D + 0] += 3.0;
        var f2 = try sparseMlaForward(testing.allocator, q[0..], kv2[0..], &.{}, topk_empty[0..], null, opts);
        defer f2.deinit();
        for (0..D) |d| {
            try testing.expectApproxEqAbs(base_fwd.out[3 * H * D + 0 * D + d], f2.out[3 * H * D + 0 * D + d], 1e-6);
        }
        // Changing SWA row 2 (inside token 3's window) changes token 3.
        var kv3 = kv;
        kv3[2 * D + 0] += 3.0;
        var f3 = try sparseMlaForward(testing.allocator, q[0..], kv3[0..], &.{}, topk_empty[0..], null, opts);
        defer f3.deinit();
        var changed = false;
        for (0..D) |d| {
            if (@abs(base_fwd.out[3 * H * D + d] - f3.out[3 * H * D + d]) > 1e-6) changed = true;
        }
        try testing.expect(changed);
        // Causal: changing future SWA row 1 does not change token 0.
        for (0..D) |d| {
            try testing.expectApproxEqAbs(base_fwd.out[d], f2.out[d], 1e-6);
        }
    }

    // External top-k + causal compressed visibility (compress_ratio 2).
    {
        const T = 4;
        const D = 2;
        const topk_idx = [_]i32{ 0, 1, 0, 1, 0, 1, 0, 1 };
        const q = [_]f32{ 1.0, 0.5, 0.8, -0.2, 0.3, 0.9, -0.4, 0.7 };
        const swa = [_]f32{ 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8 };
        const ext = [_]f32{ 1.0, -1.0, 2.0, 0.5, 4.0, 3.0 };
        const opts = SparseMlaOptions{
            .tokens = T,
            .n_heads = 1,
            .head_dim = D,
            .window = 1,
            .topk = 2,
            .ext_rows = 3,
            .compress_ratio = 2,
        };
        var base_fwd = try sparseMlaForward(testing.allocator, q[0..], swa[0..], ext[0..], topk_idx[0..], null, opts);
        defer base_fwd.deinit();
        // t=0/t=1 cannot see compressed row 1 (needs 2 full groups => t>=3).
        var ext2 = ext;
        ext2[1 * D + 0] += 5.0;
        var f2 = try sparseMlaForward(testing.allocator, q[0..], swa[0..], ext2[0..], topk_idx[0..], null, opts);
        defer f2.deinit();
        for (0..2) |t| {
            for (0..D) |d| {
                try testing.expectApproxEqAbs(base_fwd.out[t * D + d], f2.out[t * D + d], 1e-6);
            }
        }
        // t=3 does see compressed row 1.
        var changed = false;
        for (0..D) |d| {
            if (@abs(base_fwd.out[3 * D + d] - f2.out[3 * D + d]) > 1e-6) changed = true;
        }
        try testing.expect(changed);
        // Row 2 is never indexed by topk_indices: changing it changes nothing.
        var ext3 = ext;
        ext3[2 * D + 0] += 10.0;
        var f3 = try sparseMlaForward(testing.allocator, q[0..], swa[0..], ext3[0..], topk_idx[0..], null, opts);
        defer f3.deinit();
        for (0..T * D) |i| try testing.expectApproxEqAbs(base_fwd.out[i], f3.out[i], 1e-6);
    }

    // Attention sink formula: q=0 => all key logits 0; one key + sink gives
    // out = v / (1 + exp(sink)). No sink gives out = v.
    {
        const q0 = [_]f32{ 0.0, 0.0 };
        const v0 = [_]f32{ 2.0, -4.0 };
        const sink0 = [_]f32{0.0};
        var f_sink = try sparseMlaForward(
            testing.allocator,
            q0[0..],
            v0[0..],
            &.{},
            &.{},
            sink0[0..],
            .{ .tokens = 1, .n_heads = 1, .head_dim = 2, .window = 128, .topk = 0, .ext_rows = 0 },
        );
        defer f_sink.deinit();
        for (0..2) |d| try testing.expectApproxEqAbs(v0[d] * 0.5, f_sink.out[d], 1e-6);
        var f_nosink = try sparseMlaForward(
            testing.allocator,
            q0[0..],
            v0[0..],
            &.{},
            &.{},
            null,
            .{ .tokens = 1, .n_heads = 1, .head_dim = 2, .window = 128, .topk = 0, .ext_rows = 0 },
        );
        defer f_nosink.deinit();
        for (0..2) |d| try testing.expectApproxEqAbs(v0[d], f_nosink.out[d], 1e-6);
        const neg_inf = [_]f32{-std.math.inf(f32)};
        var f_neginf = try sparseMlaForward(
            testing.allocator,
            q0[0..],
            v0[0..],
            &.{},
            &.{},
            neg_inf[0..],
            .{ .tokens = 1, .n_heads = 1, .head_dim = 2, .window = 128, .topk = 0, .ext_rows = 0 },
        );
        defer f_neginf.deinit();
        for (0..2) |d| try testing.expectApproxEqAbs(v0[d], f_neginf.out[d], 1e-6);
    }

    // Real geometry (64 query heads, 1 latent KV head, 512 dims).
    {
        const T = 1;
        const H = 64;
        const D = 512;
        const q_big = try testing.allocator.alloc(f32, T * H * D);
        defer testing.allocator.free(q_big);
        rng.fill(q_big, -0.5, 0.5);
        const kv_swa_big = try testing.allocator.alloc(f32, T * D);
        defer testing.allocator.free(kv_swa_big);
        rng.fill(kv_swa_big, -0.5, 0.5);
        const kv_ext_big = try testing.allocator.alloc(f32, 2 * D);
        defer testing.allocator.free(kv_ext_big);
        rng.fill(kv_ext_big, -0.5, 0.5);
        const topk_big = [_]i32{ 0, -1 };
        const sink_big = try testing.allocator.alloc(f32, H);
        defer testing.allocator.free(sink_big);
        rng.fill(sink_big, -0.5, 0.5);
        const opts = SparseMlaOptions{
            .tokens = T,
            .n_heads = H,
            .head_dim = D,
            .window = 128,
            .topk = 2,
            .ext_rows = 2,
            .compress_ratio = 1,
        };
        var fwd_big = try sparseMlaForward(
            testing.allocator,
            q_big,
            kv_swa_big,
            kv_ext_big,
            topk_big[0..],
            sink_big,
            opts,
        );
        defer fwd_big.deinit();
        try testing.expectEqual(T * H * D, fwd_big.out.len);
        try expectFiniteSlice(fwd_big.out);
        const g_big = try testing.allocator.alloc(f32, T * H * D);
        defer testing.allocator.free(g_big);
        rng.fill(g_big, -1.0, 1.0);
        var bw_big = try sparseMlaBackward(testing.allocator, &fwd_big.cache, g_big);
        defer bw_big.deinit();
        try expectFiniteSlice(bw_big.grad_q);
        try expectFiniteSlice(bw_big.grad_kv_swa);
        try expectFiniteSlice(bw_big.grad_kv_ext);
        try expectFiniteSlice(bw_big.grad_sink.?);
    }
}

test "dsv41 sparse mla parallel SIMD matches scalar reference" {
    var rng = TestRng{};
    const T: usize = 36;
    const H: usize = 10; // exercises both 4-head SIMD blocks and scalar head remainder
    const D: usize = 70; // exercises both SIMD vector chunks and scalar tail
    const K: usize = 4;
    const ext_rows: usize = 16;
    const opts = SparseMlaOptions{
        .tokens = T,
        .n_heads = H,
        .head_dim = D,
        .window = 12,
        .topk = K,
        .ext_rows = ext_rows,
        .compress_ratio = 2,
        .scale = 0.0,
    };
    const scale_val = 1.0 / @sqrt(@as(f64, @floatFromInt(D)));

    const q = try testing.allocator.alloc(f32, T * H * D);
    defer testing.allocator.free(q);
    const kv_swa = try testing.allocator.alloc(f32, T * D);
    defer testing.allocator.free(kv_swa);
    const kv_ext = try testing.allocator.alloc(f32, ext_rows * D);
    defer testing.allocator.free(kv_ext);
    const topk = try testing.allocator.alloc(i32, T * K);
    defer testing.allocator.free(topk);
    const sink = try testing.allocator.alloc(f32, H);
    defer testing.allocator.free(sink);
    const grad_out = try testing.allocator.alloc(f32, T * H * D);
    defer testing.allocator.free(grad_out);

    rng.fill(q, -0.5, 0.5);
    rng.fill(kv_swa, -0.5, 0.5);
    rng.fill(kv_ext, -0.5, 0.5);
    rng.fill(sink, -0.4, 0.4);
    sink[3] = std.math.inf(f32);
    sink[9] = -std.math.inf(f32);
    rng.fill(grad_out, -0.5, 0.5);
    for (0..T) |t| {
        for (0..K) |s| {
            topk[t * K + s] = if ((t + s) % 3 == 0) -1 else @intCast((t * 3 + s) % (ext_rows + 2));
        }
    }

    const out_ref = try testing.allocator.alloc(f32, T * H * D);
    defer testing.allocator.free(out_ref);
    const lse_ref = try testing.allocator.alloc(f64, T * H);
    defer testing.allocator.free(lse_ref);
    try sparseMlaForwardScalar(testing.allocator, q, kv_swa, kv_ext, topk, sink, opts, scale_val, out_ref, lse_ref);

    var fwd_par = try sparseMlaForward(testing.allocator, q, kv_swa, kv_ext, topk, sink, opts);
    defer fwd_par.deinit();

    for (out_ref, fwd_par.out) |r, p| {
        try testing.expectApproxEqAbs(r, p, 1e-4);
    }
    for (lse_ref, fwd_par.cache.lse) |r, p| {
        if (std.math.isInf(r)) {
            try testing.expect(std.math.isInf(p) and (r > 0) == (p > 0));
        } else {
            try testing.expectApproxEqAbs(r, p, 1e-4);
        }
    }

    const gq_ref = try testing.allocator.alloc(f32, T * H * D);
    defer testing.allocator.free(gq_ref);
    const gswa_ref = try testing.allocator.alloc(f32, T * D);
    defer testing.allocator.free(gswa_ref);
    const gext_ref = try testing.allocator.alloc(f32, ext_rows * D);
    defer testing.allocator.free(gext_ref);
    const gsink_ref = try testing.allocator.alloc(f32, H);
    defer testing.allocator.free(gsink_ref);
    const ref_cache = SparseMlaCache{
        .allocator = testing.allocator,
        .opts = opts,
        .scale_val = scale_val,
        .q = q,
        .kv_swa = kv_swa,
        .kv_ext = kv_ext,
        .topk_indices = topk,
        .sink = sink,
        .lse = lse_ref,
    };
    try sparseMlaBackwardScalar(testing.allocator, &ref_cache, grad_out, gq_ref, gswa_ref, gext_ref, gsink_ref);

    var bw_par = try sparseMlaBackward(testing.allocator, &fwd_par.cache, grad_out);
    defer bw_par.deinit();

    for (gq_ref, bw_par.grad_q) |r, p| try testing.expectApproxEqAbs(r, p, 1e-4);
    for (gswa_ref, bw_par.grad_kv_swa) |r, p| try testing.expectApproxEqAbs(r, p, 1e-4);
    for (gext_ref, bw_par.grad_kv_ext) |r, p| try testing.expectApproxEqAbs(r, p, 1e-4);
    for (gsink_ref, bw_par.grad_sink.?) |r, p| try testing.expectApproxEqAbs(r, p, 1e-4);
}

// ---------------------------------------------------------------------------
// wo_a / wo_b tests
// ---------------------------------------------------------------------------

const TestWoACtx = struct {
    o: [2 * 4 * 2]f32,
    wo_a: [4 * 4]f32,
    g: [2 * 2 * 2]f32,
    opts: WoAOptions = .{
        .tokens = 2,
        .n_groups = 2,
        .heads_per_group = 2,
        .head_dim = 2,
        .o_lora_rank = 2,
    },

    fn loss(self: *TestWoACtx) !f64 {
        var f = try woAForward(testing.allocator, self.o[0..], self.wo_a[0..], self.opts);
        defer f.deinit();
        return dotLoss(f.out, self.g[0..]);
    }
};

const TestWoBCtx = struct {
    z: [2 * 4]f32,
    wo_b: [3 * 4]f32,
    g: [2 * 3]f32,
    opts: WoBOptions = .{ .tokens = 2, .o_groups = 2, .o_lora_rank = 2, .hidden_size = 3 },

    fn loss(self: *TestWoBCtx) !f64 {
        var f = try woBForward(testing.allocator, self.z[0..], self.wo_b[0..], self.opts);
        defer f.deinit();
        return dotLoss(f.out, self.g[0..]);
    }
};

test "dsv41 grouped wo_a and wo_b finite-difference backward" {
    var rng = TestRng{};
    {
        var ctx = TestWoACtx{ .o = undefined, .wo_a = undefined, .g = undefined };
        rng.fill(ctx.o[0..], -1.0, 1.0);
        rng.fill(ctx.wo_a[0..], -0.8, 0.8);
        rng.fill(ctx.g[0..], -1.0, 1.0);
        var fwd = try woAForward(testing.allocator, ctx.o[0..], ctx.wo_a[0..], ctx.opts);
        defer fwd.deinit();
        try expectFiniteSlice(fwd.out);
        var bw = try woABackward(testing.allocator, &fwd.cache, ctx.g[0..]);
        defer bw.deinit();
        const targets = [_]FdTarget{
            .{ .name = "wo_a.o", .param = ctx.o[0..], .analytic = bw.grad_o },
            .{ .name = "wo_a.w", .param = ctx.wo_a[0..], .analytic = bw.grad_wo_a },
        };
        try checkFiniteDiff(TestWoACtx, &ctx, &targets, 1e-3, 1e-3);

        // Group isolation: group 1 inputs do not touch group 0 outputs.
        var o2 = ctx.o;
        for (0..4) |k| o2[1 * 4 * 2 + 1 * 4 + k] += 0.75;
        var f2 = try woAForward(testing.allocator, o2[0..], ctx.wo_a[0..], ctx.opts);
        defer f2.deinit();
        for (0..2) |t| {
            for (0..2) |r| {
                try testing.expectApproxEqAbs(fwd.out[t * 4 + r], f2.out[t * 4 + r], 1e-7);
            }
        }
    }
    {
        var ctx = TestWoBCtx{ .z = undefined, .wo_b = undefined, .g = undefined };
        rng.fill(ctx.z[0..], -1.0, 1.0);
        rng.fill(ctx.wo_b[0..], -0.8, 0.8);
        rng.fill(ctx.g[0..], -1.0, 1.0);
        var fwd = try woBForward(testing.allocator, ctx.z[0..], ctx.wo_b[0..], ctx.opts);
        defer fwd.deinit();
        try expectFiniteSlice(fwd.out);
        var bw = try woBBackward(testing.allocator, &fwd.cache, ctx.g[0..]);
        defer bw.deinit();
        const targets = [_]FdTarget{
            .{ .name = "wo_b.z", .param = ctx.z[0..], .analytic = bw.grad_z },
            .{ .name = "wo_b.w", .param = ctx.wo_b[0..], .analytic = bw.grad_wo_b },
        };
        try checkFiniteDiff(TestWoBCtx, &ctx, &targets, 1e-3, 1e-3);
    }
}

// ---------------------------------------------------------------------------
// Router + clamped SwiGLU tests
// ---------------------------------------------------------------------------

const TestRouterCtx = struct {
    logits: [2 * 8]f32,
    bias: [8]f32,
    g: [2 * 6]f32,
    opts: RouterOptions = .{
        .tokens = 2,
        .num_experts = 8,
        .top_k = 6,
        .scoring = .sqrtsoftplus,
        .norm_topk_prob = true,
        .routed_scaling_factor = 1.5,
    },

    fn loss(self: *TestRouterCtx) !f64 {
        var f = try routerForward(testing.allocator, self.logits[0..], self.bias[0..], self.opts);
        defer f.deinit();
        return dotLoss(f.weights, self.g[0..]);
    }
};

test "dsv41 router sqrtsoftplus noaux_tc top6 weights and grad logits" {
    var rng = TestRng{};
    {
        var ctx = TestRouterCtx{ .logits = undefined, .bias = undefined, .g = undefined };
        rng.fill(ctx.logits[0..], -1.0, 1.0);
        rng.fill(ctx.bias[0..], -0.2, 0.2);
        rng.fill(ctx.g[0..], -1.0, 1.0);
        var fwd = try routerForward(testing.allocator, ctx.logits[0..], ctx.bias[0..], ctx.opts);
        defer fwd.deinit();
        try expectFiniteSlice(fwd.weights);
        var bw = try routerBackward(testing.allocator, &fwd.cache, ctx.g[0..]);
        defer bw.deinit();
        try expectFiniteSlice(bw.grad_logits);
        const targets = [_]FdTarget{
            .{ .name = "router.logits", .param = ctx.logits[0..], .analytic = bw.grad_logits },
        };
        try checkFiniteDiff(TestRouterCtx, &ctx, &targets, 1e-3, 1e-3);
    }

    // Clear gaps for finite-difference stability and bias-only selection check.
    {
        var ctx = TestRouterCtx{ .logits = .{
            2.0,  1.5,  1.0,  0.5, 0.0, -0.5, -1.0, -1.5,
            -1.5, -1.0, -0.5, 0.0, 0.5, 1.0,  1.5,  2.0,
        }, .bias = .{ 0.02, -0.03, 0.01, 0.04, -0.02, 0.03, -0.01, 0.05 }, .g = undefined };
        rng.fill(ctx.g[0..], -1.0, 1.0);
        var fwd = try routerForward(testing.allocator, ctx.logits[0..], ctx.bias[0..], ctx.opts);
        defer fwd.deinit();
        var bw = try routerBackward(testing.allocator, &fwd.cache, ctx.g[0..]);
        defer bw.deinit();
        const targets = [_]FdTarget{
            .{ .name = "router.logits2", .param = ctx.logits[0..], .analytic = bw.grad_logits },
        };
        try checkFiniteDiff(TestRouterCtx, &ctx, &targets, 1e-3, 1e-3);
    }

    // Bias steers top-k with lower-index tie breaking; weights use unbiased
    // sqrtsoftplus scores and sum to routed_scaling_factor (1.5).
    {
        var logits: [16]f32 = @splat(0.0);
        var bias = [_]f32{ 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 2.0 };
        // Row 1: expert 7 has the largest unbiased score; bias[7] is huge.
        logits[8 + 7] = 3.0;
        bias[7] = 100.0;
        var fwd = try routerForward(testing.allocator, logits[0..], bias[0..], .{
            .tokens = 2,
            .num_experts = 8,
            .top_k = 6,
            .scoring = .sqrtsoftplus,
            .norm_topk_prob = true,
            .routed_scaling_factor = 1.5,
        });
        defer fwd.deinit();
        const expected_row0 = [_]u32{ 7, 6, 0, 1, 2, 3 };
        for (0..6) |slot| {
            try testing.expectEqual(expected_row0[slot], fwd.indices[slot]);
            try testing.expectApproxEqAbs(@as(f32, 1.5 / 6.0), fwd.weights[slot], 1e-6);
        }
        const s0 = @sqrt(std.math.log1p(@exp(@as(f64, 0.0))));
        const s7 = @sqrt(std.math.log1p(@exp(@as(f64, 3.0))));
        const denom = s7 + 5.0 * s0;
        try testing.expectEqual(@as(u32, 7), fwd.indices[6]);
        try testing.expectApproxEqAbs(@as(f32, @floatCast(1.5 * s7 / denom)), fwd.weights[6], 1e-5);
        for (1..6) |slot| {
            try testing.expectApproxEqAbs(@as(f32, @floatCast(1.5 * s0 / denom)), fwd.weights[6 + slot], 1e-5);
        }
        var sum_w: f64 = 0.0;
        for (fwd.weights[6..12]) |w| sum_w += toF64(w);
        try testing.expectApproxEqAbs(1.5, sum_w, 1e-5);

        // Same selection without the huge bias gives identical unbiased weights.
        var bias2 = bias;
        bias2[7] = 0.5;
        var fwd2 = try routerForward(testing.allocator, logits[0..], bias2[0..], .{
            .tokens = 2,
            .num_experts = 8,
            .top_k = 6,
            .scoring = .sqrtsoftplus,
            .norm_topk_prob = true,
            .routed_scaling_factor = 1.5,
        });
        defer fwd2.deinit();
        for (6..12) |i| try testing.expectApproxEqAbs(fwd.weights[i], fwd2.weights[i], 1e-6);
        for (0..6) |slot| try testing.expectEqual(fwd.indices[6 + slot], fwd2.indices[6 + slot]);
    }
}

const TestSwiGluCtx = struct {
    x: [2 * 2 * 3]f32,
    g: [2 * 3]f32,
    opts: SwiGluClampOptions = .{ .rows = 2, .dim = 3, .limit = 10.0 },

    fn loss(self: *TestSwiGluCtx) !f64 {
        var f = try swiGluClampForward(testing.allocator, self.x[0..], self.opts);
        defer f.deinit();
        return dotLoss(f.out, self.g[0..]);
    }
};

test "dsv41 clamped swiglu forward mask and finite-difference backward" {
    var rng = TestRng{};
    {
        var ctx = TestSwiGluCtx{ .x = undefined, .g = undefined };
        rng.fill(ctx.x[0..], -3.0, 3.0);
        rng.fill(ctx.g[0..], -1.0, 1.0);
        var fwd = try swiGluClampForward(testing.allocator, ctx.x[0..], ctx.opts);
        defer fwd.deinit();
        try expectFiniteSlice(fwd.out);
        var bw = try swiGluClampBackward(testing.allocator, &fwd.cache, ctx.g[0..]);
        defer bw.deinit();
        const targets = [_]FdTarget{
            .{ .name = "swiglu.x", .param = ctx.x[0..], .analytic = bw.grad_x },
        };
        try checkFiniteDiff(TestSwiGluCtx, &ctx, &targets, 1e-3, 1e-3);
    }
    {
        // Row 0: gate=12 (clamped to 10), up=2 (interior), other dims neutral.
        // Row 1: gate=-12 (NOT lower-clamped), up=-12 (clamped to -10).
        var x = [_]f32{
            12.0,  1.0, 2.0,
            2.0,   1.0, 2.0,
            -12.0, 1.0, 2.0,
            -12.0, 1.0, 2.0,
        };
        const g: [6]f32 = @splat(1.0);
        var fwd = try swiGluClampForward(testing.allocator, x[0..], .{ .rows = 2, .dim = 3, .limit = 10.0 });
        defer fwd.deinit();
        var bw = try swiGluClampBackward(testing.allocator, &fwd.cache, g[0..]);
        defer bw.deinit();
        // Row 0, dim 0: gate 12 clamped to 10, up=2 interior.
        try testing.expectApproxEqAbs(@as(f32, @floatCast(siluF64(10.0) * 2.0)), fwd.out[0], 1e-5);
        try testing.expectApproxEqAbs(@as(f32, 0.0), bw.grad_x[0], 1e-7);
        try testing.expectApproxEqAbs(@as(f32, @floatCast(siluF64(10.0))), bw.grad_x[3], 1e-5);
        // Row 1, dim 0: negative gate -12 preserved; up -12 clamped to -10.
        try testing.expectApproxEqAbs(@as(f32, @floatCast(siluF64(-12.0) * -10.0)), fwd.out[1 * 3 + 0], 1e-5);
        try testing.expectApproxEqAbs(@as(f32, 0.0), bw.grad_x[1 * 6 + 3 + 0], 1e-7);
        try testing.expectApproxEqAbs(@as(f32, @floatCast(siluGradF64(-12.0) * -10.0)), bw.grad_x[1 * 6 + 0], 1e-5);
        // Gate negative beyond -10 is not clamped: changing -12 to -20 changes output.
        var x2 = x;
        x2[1 * 6 + 0] = -20.0;
        var f2 = try swiGluClampForward(testing.allocator, x2[0..], .{ .rows = 2, .dim = 3, .limit = 10.0 });
        defer f2.deinit();
        try testing.expect(@abs(f2.out[1 * 3 + 0] - fwd.out[1 * 3 + 0]) > 1e-4);
    }
}

// ---------------------------------------------------------------------------
// Engram tests
// ---------------------------------------------------------------------------

const TestEngramCtx = struct {
    hidden: [2 * 2 * 2]f32,
    kv: [2 * 3 * 2]f32,
    qw: [2 * 2]f32,
    kw: [2 * 2]f32,
    mask: [2]u8 = .{ 1, 1 },
    g: [2 * 2 * 2]f32,
    opts: EngramGatedOptions = .{
        .tokens = 2,
        .hc_mult = 2,
        .hidden_size = 2,
        .eps = 1e-5,
        .clamp_value = 1e-6,
    },

    fn loss(self: *TestEngramCtx) !f64 {
        var f = try engramGatedResidualForward(
            testing.allocator,
            self.hidden[0..],
            self.kv[0..],
            self.qw[0..],
            self.kw[0..],
            self.mask[0..],
            self.opts,
        );
        defer f.deinit();
        return dotLoss(f.out, self.g[0..]);
    }
};

test "dsv41 engram hash gather gated residual" {
    // Hash ids with exact hand-computed values for the first two tokens.
    {
        const token_ids = [_]u32{ 5, 7, 11, 13 };
        const multipliers = [_]u64{ 3, 5, 7 };
        const primes = [_]u32{ 101, 103, 107, 109 };
        const offsets = [_]u32{ 0, 101, 204, 311 };
        const ids = try engramHashForward(
            testing.allocator,
            token_ids[0..],
            null,
            multipliers[0..],
            primes[0..],
            offsets[0..],
            .{ .max_ngram_size = 3, .n_heads = 2, .pad_id = 2 },
        );
        defer testing.allocator.free(ids);
        try testing.expectEqual(@as(usize, 4 * 4), ids.len);
        try testing.expectEqualSlices(u32, &.{ 5, 106, 215, 322 }, ids[0..4]);
        try testing.expectEqualSlices(u32, &.{ 12, 113, 206, 313 }, ids[4..8]);
        for (0..4) |t| {
            for (0..4) |col| {
                const v = ids[t * 4 + col];
                try testing.expect(v >= offsets[col] and v < offsets[col] + primes[col]);
            }
        }
        // Dead token at t=0 blocks both its 2-gram and 3-gram contributions.
        const dead = [_]u8{ 1, 0, 0, 0 };
        const ids_dead = try engramHashForward(
            testing.allocator,
            token_ids[0..],
            dead[0..],
            multipliers[0..],
            primes[0..],
            offsets[0..],
            .{ .max_ngram_size = 3, .n_heads = 2, .pad_id = 2 },
        );
        defer testing.allocator.free(ids_dead);
        try testing.expectEqualSlices(u32, &.{ 31, 132, 221, 328 }, ids_dead[4..8]);
    }

    // Gather frozen table rows into per-token flattened hash columns.
    {
        var table: [5 * 3]f32 = undefined;
        for (0..15) |i| table[i] = @floatFromInt(i);
        const hash_ids = [_]u32{ 2, 0, 4, 1 };
        const gathered = try engramGatherForward(
            testing.allocator,
            table[0..],
            hash_ids[0..],
            2,
            3,
            5,
        );
        defer testing.allocator.free(gathered);
        try testing.expectEqualSlices(f32, &.{ 6, 7, 8, 0, 1, 2, 12, 13, 14, 3, 4, 5 }, gathered);
        const bad_ids = [_]u32{ 5, 0 };
        try testing.expectError(error.InvalidRowIndex, engramGatherForward(
            testing.allocator,
            table[0..],
            bad_ids[0..],
            1,
            3,
            5,
        ));
    }

    // Gated residual finite-difference backward (active tokens).
    var rng = TestRng{};
    {
        var ctx = TestEngramCtx{ .hidden = undefined, .kv = undefined, .qw = undefined, .kw = undefined, .g = undefined };
        // Positive values keep |dot| well above clamp_value for smooth FD.
        rng.fill(ctx.hidden[0..], 0.2, 1.2);
        rng.fill(ctx.kv[0..], 0.2, 1.2);
        rng.fill(ctx.qw[0..], 0.2, 1.2);
        rng.fill(ctx.kw[0..], 0.2, 1.2);
        rng.fill(ctx.g[0..], -1.0, 1.0);
        var fwd = try engramGatedResidualForward(
            testing.allocator,
            ctx.hidden[0..],
            ctx.kv[0..],
            ctx.qw[0..],
            ctx.kw[0..],
            ctx.mask[0..],
            ctx.opts,
        );
        defer fwd.deinit();
        try expectFiniteSlice(fwd.out);
        var bw = try engramGatedResidualBackward(testing.allocator, &fwd.cache, ctx.g[0..]);
        defer bw.deinit();
        try expectFiniteSlice(bw.grad_hidden);
        try expectFiniteSlice(bw.grad_kv);
        try expectFiniteSlice(bw.grad_q_weight);
        try expectFiniteSlice(bw.grad_k_weight);
        const targets = [_]FdTarget{
            .{ .name = "engram.hidden", .param = ctx.hidden[0..], .analytic = bw.grad_hidden },
            .{ .name = "engram.kv", .param = ctx.kv[0..], .analytic = bw.grad_kv },
            .{ .name = "engram.qw", .param = ctx.qw[0..], .analytic = bw.grad_q_weight },
            .{ .name = "engram.kw", .param = ctx.kw[0..], .analytic = bw.grad_k_weight },
        };
        try checkFiniteDiff(TestEngramCtx, &ctx, &targets, 1e-3, 1e-3);

        // Masked token: gate forced to 0 -> output = hidden and no KV/QK grads.
        var mask_off = [_]u8{ 0, 1 };
        var fwd_m = try engramGatedResidualForward(
            testing.allocator,
            ctx.hidden[0..],
            ctx.kv[0..],
            ctx.qw[0..],
            ctx.kw[0..],
            mask_off[0..],
            ctx.opts,
        );
        defer fwd_m.deinit();
        for (0..4) |i| try testing.expectApproxEqAbs(ctx.hidden[i], fwd_m.out[i], 1e-7);
        var bw_m = try engramGatedResidualBackward(testing.allocator, &fwd_m.cache, ctx.g[0..]);
        defer bw_m.deinit();
        for (0..4) |i| {
            try testing.expectApproxEqAbs(ctx.g[i], bw_m.grad_hidden[i], 1e-6);
            try testing.expectApproxEqAbs(@as(f32, 0.0), bw_m.grad_kv[i], 1e-7);
        }
    }
}
