// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the hix2 project
//! Full-model KL QAD orchestration for the native HI2 quantizer port.
//!
//! This module owns the training/run layer around the per-layer QAD math:
//!   - model construction and loading hooks with explicit layer shapes;
//!   - calibration token windows with explicit empty/short validation;
//!   - whole-model forward/backward driven through a supplied engine
//!     interface, with per-layer RFS-Act activation quantization and
//!     differentiable LUT/row-scale reconstruction wired through qad_engine
//!     Graph nodes;
//!   - qad_engine clamped-log-softmax KL loss and leaf gradient extraction;
//!   - qad_engine AdamW + cosine learning-rate schedule, gradient clipping,
//!     bounded parameters and non-finite skip/rollback;
//!   - explicit LUT/scale freeze rules and frozen bitstream invariance checks;
//!   - resumable binary checkpoints (parameters, optimizer state, step state);
//!   - final model export and JSON report.
//!
//! The module uses the shared `qad_engine.zig` reverse-mode graph for all
//! differentiable model/KL math and its AdamW updater for row-scale/LUT
//! updates. Numerical conventions mirror `qad_v6.zig`: f32
//! parameter/activation tensors, f64 reductions for KL/norm/row-scale
//! initialization, and banker's rounding inside RFS-Act.

const std = @import("std");
const qe = @import("qad_engine.zig");

pub const QAD_RFS_A: f64 = 0.06;
pub const QAD_LR_LOW_BPW: f64 = 5e-4;
pub const QAD_LR_HIGH_BPW: f64 = 1e-4;
pub const QAD_LR_BPW_THRESHOLD: f64 = 2.75;
pub const QAD_LR_ETA_MIN_FRAC: f64 = 0.1;
pub const QAD_ADAM_BETA1: f32 = qe.QAD_ADAM_BETA1;
pub const QAD_ADAM_BETA2: f32 = qe.QAD_ADAM_BETA2;
pub const QAD_ADAM_EPS: f32 = qe.QAD_ADAM_EPS;
pub const QAD_WEIGHT_DECAY: f32 = qe.QAD_WEIGHT_DECAY;
pub const QAD_CLIP_NORM: f32 = qe.QAD_CLIP_NORM;
pub const QAD_SCALE_MIN: f32 = qe.QAD_SCALE_MIN;
pub const QAD_SCALE_MAX: f32 = qe.QAD_SCALE_MAX;
pub const QAD_RFS_MEAN_MIN: f32 = 1e-6;
pub const QAD_ACT_AMAX_MIN: f32 = 1e-12;
pub const QAD_LOG_SOFTMAX_CLAMP_MIN: f32 = -100.0;
pub const QAD_LOG_WINDOW: usize = 16;
pub const QAD_MIN_CALIB_TOKENS_DENSE: usize = 262_144;
pub const QAD_MIN_CALIB_TOKENS_MOE: usize = 524_288;
pub const LUT_SIZE: usize = 256;
pub const MAX_ROTATION_TILE: usize = 512;
pub const CHECKPOINT_MAGIC: []const u8 = "QADRUN1\x00";
pub const CHECKPOINT_VERSION: u32 = 1;
const MAX_CHECKPOINT_BYTES: usize = 256 * 1024 * 1024;

// ---------------------------------------------------------------------------
// Scalar helpers
// ---------------------------------------------------------------------------

/// Torch `torch.clamp(x, min, max)` order: min(max(x, lo), hi).
pub fn clampF32(x: f32, lo: f32, hi: f32) f32 {
    return @min(@max(x, lo), hi);
}

fn mulSize(a: usize, b: usize) !usize {
    return std.math.mul(usize, a, b) catch error.InvalidShape;
}

fn isFiniteF32(x: f32) bool {
    return std.math.isFinite(x);
}

fn isFiniteF64(x: f64) bool {
    return std.math.isFinite(x);
}

pub fn isFiniteSlice(xs: []const f32) bool {
    for (xs) |x| {
        if (!std.math.isFinite(x)) return false;
    }
    return true;
}

/// Banker's rounding (half-to-even), matching `torch.round` / Python `round`.
pub fn roundHalfEvenF64(x: f64) f64 {
    if (!std.math.isFinite(x)) return x;
    const fl = @floor(x);
    const diff = x - fl;
    if (diff < 0.5) return fl;
    if (diff > 0.5) return fl + 1.0;
    return if (@rem(fl, 2.0) == 0.0) fl else fl + 1.0;
}

pub fn roundHalfEvenF32(x: f32) f32 {
    return @floatCast(roundHalfEvenF64(@floatCast(x)));
}

/// Bitrate-adaptive QAD LR: `5e-4` <= 2.75 bpw, `1e-4` above.
pub fn defaultQadLrV6(target_bpw: f64) f64 {
    return if (target_bpw <= QAD_LR_BPW_THRESHOLD) QAD_LR_LOW_BPW else QAD_LR_HIGH_BPW;
}

// ---------------------------------------------------------------------------
// Activation rotation and RFS-Act
// ---------------------------------------------------------------------------

fn validateRotationTile(tile: usize) !void {
    if (tile < 2 or tile > MAX_ROTATION_TILE or !std.math.isPowerOfTwo(tile)) {
        return error.InvalidRotationTile;
    }
}

/// Deterministic +/-1 sign derived from (index, seed). The sign map is shared
/// by forward and backward paths, preserving the orthogonal transform.
fn rotSign(idx: u32, seed: u32) f32 {
    var z: u64 = (@as(u64, idx) << 32) ^ @as(u64, seed) ^ 0x9e3779b97f4a7c15;
    z = (z ^ (z >> 30)) *% 0xbf58476d1ce4e5b9;
    z = (z ^ (z >> 27)) *% 0x94d049bb133111eb;
    z ^= z >> 31;
    return if ((z & 1) == 0) 1.0 else -1.0;
}

fn fwhtNormalizedF64(buf: []f64) void {
    const n = buf.len;
    std.debug.assert(std.math.isPowerOfTwo(n));
    var h: usize = 1;
    while (h < n) : (h <<= 1) {
        var i: usize = 0;
        while (i < n) : (i += h * 2) {
            for (0..h) |j| {
                const a = buf[i + j];
                const b = buf[i + j + h];
                buf[i + j] = a + b;
                buf[i + j + h] = a - b;
            }
        }
    }
    const scale: f64 = 1.0 / @sqrt(@as(f64, @floatFromInt(n)));
    for (buf) |*v| v.* *= scale;
}

/// Forward activation rotation: column signs then normalized FWHT per tile.
pub fn rotateActivationInPlace(
    x: []f32,
    rows: usize,
    cols: usize,
    col_seed: u32,
    col_off: u32,
    tile: usize,
) !void {
    if (x.len != try mulSize(rows, cols)) return error.InvalidInputShape;
    try validateRotationTile(tile);
    if (cols % tile != 0) return error.InvalidRotationLength;
    var tmp: [MAX_ROTATION_TILE]f64 = undefined;
    for (0..rows) |r| {
        const row = x[r * cols ..][0..cols];
        var base: usize = 0;
        while (base < cols) : (base += tile) {
            for (0..tile) |j| {
                const idx: u32 = col_off +% @as(u32, @intCast(base + j));
                tmp[j] = @as(f64, row[base + j]) * @as(f64, rotSign(idx, col_seed));
            }
            fwhtNormalizedF64(tmp[0..tile]);
            for (0..tile) |j| row[base + j] = @floatCast(tmp[j]);
        }
    }
}

/// Backward transpose of `rotateActivationInPlace`: FWHT then column signs.
pub fn rotateActivationBackwardInPlace(
    grad: []f32,
    rows: usize,
    cols: usize,
    col_seed: u32,
    col_off: u32,
    tile: usize,
) !void {
    if (grad.len != try mulSize(rows, cols)) return error.InvalidInputShape;
    try validateRotationTile(tile);
    if (cols % tile != 0) return error.InvalidRotationLength;
    var tmp: [MAX_ROTATION_TILE]f64 = undefined;
    for (0..rows) |r| {
        const row = grad[r * cols ..][0..cols];
        var base: usize = 0;
        while (base < cols) : (base += tile) {
            for (0..tile) |j| tmp[j] = @as(f64, row[base + j]);
            fwhtNormalizedF64(tmp[0..tile]);
            for (0..tile) |j| {
                const idx: u32 = col_off +% @as(u32, @intCast(base + j));
                row[base + j] = @floatCast(tmp[j] * @as(f64, rotSign(idx, col_seed)));
            }
        }
    }
}

/// Per-token symmetric int8 activation quantization with the mean-normalized
/// RFS-Act backward multiplier. `out_q` receives quantized-dequantized values
/// `q * dx`; `out_g` receives the saved backward multiplier.
/// Exact f32 `cos(pi * (x_norm + q))` for `x_norm = z - floor(z) in [0, 1)` and integer `q`.
/// Matches `qad_v6.fastCosPiNormPlusInt` across platforms (max error `< 6e-8`).
inline fn fastCosPiNormPlusInt(x_norm: f32, q: f32, pi_f32: f32) f32 {
    const t: f32 = pi_f32 * (x_norm - 0.5);
    const t2: f32 = t * t;
    const p: f32 = @mulAdd(f32, t2, @mulAdd(f32, t2, @mulAdd(f32, t2, @mulAdd(f32, t2, @mulAdd(f32, t2, -1.0 / 39916800.0, 1.0 / 362880.0), -1.0 / 5040.0), 1.0 / 120.0), -1.0 / 6.0), 1.0);
    const s: f32 = t * p;
    const q_i: i32 = @intFromFloat(q);
    return if ((q_i & 1) == 0) -s else s;
}

test "qad_run fastCosPiNormPlusInt matches f64 cos to < 1e-6 across signs and boundaries" {
    const pi_f32: f32 = @floatCast(std.math.pi);
    for ([_]f32{ -128.7, -127.0, -3.25, -0.9, -0.5, -0.01, 0.0, 0.25, 0.5, 0.9, 1.5, 42.3, 127.0, 129.4 }) |z| {
        const q = roundHalfEvenF32(clampF32(z, -127.0, 127.0));
        const x_norm = z - @floor(z);
        const got: f64 = fastCosPiNormPlusInt(x_norm, q, pi_f32);
        const ref: f64 = @cos(std.math.pi * (@as(f64, x_norm) + @as(f64, q)));
        try std.testing.expectApproxEqAbs(ref, got, 1e-6);
    }
}

pub fn rfsActPertokForward(
    x_rot: []const f32,
    rows: usize,
    cols: usize,
    rfs_a: f64,
    out_q: []f32,
    out_g: []f32,
) !void {
    if (cols == 0 and rows != 0) return error.InvalidInputShape;
    const total = try mulSize(rows, cols);
    if (x_rot.len != total or out_q.len != total or out_g.len != total) {
        return error.InvalidInputShape;
    }
    if (!isFiniteF64(rfs_a) or rfs_a < 0.0) return error.InvalidRfsA;
    const c: f32 = @floatCast(@sqrt(2.0) * std.math.pi * rfs_a);
    const pi_f32: f32 = @floatCast(std.math.pi);
    for (0..rows) |r| {
        const row = x_rot[r * cols ..][0..cols];
        const q_row = out_q[r * cols ..][0..cols];
        const g_row = out_g[r * cols ..][0..cols];
        var amax: f32 = 0.0;
        for (row) |v| amax = @max(amax, @abs(v));
        if (!std.math.isFinite(amax)) {
            const nan = std.math.nan(f32);
            for (q_row) |*q| q.* = nan;
            for (g_row) |*g| g.* = nan;
            continue;
        }
        amax = @max(amax, QAD_ACT_AMAX_MIN);
        const dx: f32 = amax / 127.0;
        var sum_g: f64 = 0.0;
        for (row, 0..) |v, i| {
            const z: f32 = v / dx;
            const z_clamped: f32 = clampF32(z, -127.0, 127.0);
            const q: f32 = roundHalfEvenF32(z_clamped);
            const in_range: f32 = if (@abs(z) <= 127.5) 1.0 else 0.0;
            q_row[i] = q * dx;
            if (rfs_a > 0.0) {
                const x_norm: f32 = z - @floor(z);
                const cs: f32 = fastCosPiNormPlusInt(x_norm, q, pi_f32);
                const g: f32 = (1.0 - c * cs) / (1.0 + c * cs);
                g_row[i] = g;
                sum_g += @as(f64, g);
            } else {
                g_row[i] = in_range;
            }
        }
        if (rfs_a > 0.0) {
            const mean: f32 = @floatCast(sum_g / @as(f64, @floatFromInt(cols)));
            const denom: f32 = @max(mean, QAD_RFS_MEAN_MIN);
            for (0..cols) |i| {
                const z: f32 = row[i] / dx;
                const in_range: f32 = if (@abs(z) <= 127.5) 1.0 else 0.0;
                g_row[i] = (g_row[i] / denom) * in_range;
            }
        }
    }
}

pub fn rfsActPertokBackward(grad_out: []const f32, g_saved: []const f32, out: []f32) !void {
    if (grad_out.len != g_saved.len or out.len != grad_out.len) {
        return error.InvalidInputShape;
    }
    for (grad_out, g_saved, out) |g, s, *o| o.* = g * s;
}

// ---------------------------------------------------------------------------
// Model construction/loading hooks and layer state
// ---------------------------------------------------------------------------

fn validateLayerSpec(spec: LayerLoadSpec) !void {
    if (spec.rows == 0 or spec.cols == 0) return error.InvalidLayerShape;
    const cells = try mulSize(spec.rows, spec.cols);
    if (spec.codes.len != cells) return error.InvalidLayerShape;
    if (spec.row_scale.len != spec.rows) return error.InvalidLayerShape;
    if (spec.scale_mult) |sm| {
        if (sm.len != spec.rows) return error.InvalidLayerShape;
    }
    if (spec.lut) |lut| {
        if (lut.len != LUT_SIZE) return error.InvalidLayerShape;
    }
    if (!isFiniteF32(spec.lut_lo) or !isFiniteF32(spec.lut_hi) or spec.lut_lo > spec.lut_hi) {
        return error.InvalidLayerBounds;
    }
    if (!isFiniteF64(spec.rfs_a) or spec.rfs_a < 0.0) return error.InvalidRfsA;
    if (!isFiniteSlice(spec.row_scale)) return error.NonFiniteLayerData;
    if (spec.scale_mult) |sm| {
        if (!isFiniteSlice(sm)) return error.NonFiniteLayerData;
    }
    if (spec.lut) |lut| {
        if (!isFiniteSlice(lut)) return error.NonFiniteLayerData;
    }
    if (spec.rot_in > 1) {
        try validateRotationTile(spec.rot_in);
        if (spec.cols % spec.rot_in != 0) return error.InvalidRotationLength;
    }
}

pub const LayerLoadSpec = struct {
    rows: usize,
    cols: usize,
    codes: []const i8,
    row_scale: []const f32,
    scale_mult: ?[]const f32 = null,
    lut: ?[]const f32 = null,
    lut_lo: f32 = -8.0,
    lut_hi: f32 = 8.0,
    lut_trainable: bool = true,
    scale_trainable: bool = true,
    rot_in: usize = 0,
    col_seed: u32 = 0,
    col_off: u32 = 0,
    rfs_a: f64 = QAD_RFS_A,
};

pub const ModelHooks = struct {
    ctx: *anyopaque,
    layer_count: usize,
    /// Construct or load one layer; returned slices are borrowed and copied by
    /// the model builder before the hook returns to the next layer.
    loadLayer: *const fn (ctx: *anyopaque, layer_index: usize) anyerror!LayerLoadSpec,
    /// Optional post-construction validation hook.
    afterBuild: ?*const fn (ctx: *anyopaque, model: *const Model) anyerror!void = null,
};

pub const Layer = struct {
    allocator: std.mem.Allocator,
    rows: usize,
    cols: usize,
    /// Frozen bitstream codes. Never trained; covered by invariance checks.
    codes: []i8,
    /// Frozen base row scale. Never trained; covered by invariance checks.
    row_scale: []f32,
    /// Trainable row multiplier (subject to freeze rules).
    scale_mult: []f32,
    /// Optional trainable codebook LUT indexed by bitcast byte of `codes`.
    lut: ?[]f32,
    lut_lo: f32,
    lut_hi: f32,
    lut_trainable: bool,
    scale_trainable: bool,
    rot_in: usize,
    col_seed: u32,
    col_off: u32,
    rfs_a: f64,
    grad_scale_mult: []f32,
    grad_lut: []f32,

    pub fn initFromSpec(allocator: std.mem.Allocator, spec: LayerLoadSpec) !Layer {
        try validateLayerSpec(spec);
        const codes = try allocator.dupe(i8, spec.codes);
        errdefer allocator.free(codes);
        const row_scale = try allocator.dupe(f32, spec.row_scale);
        errdefer allocator.free(row_scale);
        const scale_mult = try allocator.alloc(f32, spec.rows);
        errdefer allocator.free(scale_mult);
        if (spec.scale_mult) |sm| {
            @memcpy(scale_mult, sm);
        } else {
            @memset(scale_mult, 1.0);
        }
        var lut: ?[]f32 = null;
        errdefer if (lut) |copy| allocator.free(copy);
        if (spec.lut) |src| {
            lut = try allocator.dupe(f32, src);
        }
        const grad_scale_mult = try allocator.alloc(f32, spec.rows);
        errdefer allocator.free(grad_scale_mult);
        @memset(grad_scale_mult, 0.0);
        const grad_lut = try allocator.alloc(f32, if (lut != null) LUT_SIZE else 0);
        errdefer allocator.free(grad_lut);
        @memset(grad_lut, 0.0);
        return Layer{
            .allocator = allocator,
            .rows = spec.rows,
            .cols = spec.cols,
            .codes = codes,
            .row_scale = row_scale,
            .scale_mult = scale_mult,
            .lut = lut,
            .lut_lo = spec.lut_lo,
            .lut_hi = spec.lut_hi,
            .lut_trainable = spec.lut_trainable,
            .scale_trainable = spec.scale_trainable,
            .rot_in = spec.rot_in,
            .col_seed = spec.col_seed,
            .col_off = spec.col_off,
            .rfs_a = spec.rfs_a,
            .grad_scale_mult = grad_scale_mult,
            .grad_lut = grad_lut,
        };
    }

    pub fn deinit(self: *Layer) void {
        self.allocator.free(self.codes);
        self.allocator.free(self.row_scale);
        self.allocator.free(self.scale_mult);
        if (self.lut) |lut| self.allocator.free(lut);
        self.allocator.free(self.grad_scale_mult);
        self.allocator.free(self.grad_lut);
        self.* = undefined;
    }

    pub fn validate(self: *const Layer) !void {
        if (self.rows == 0 or self.cols == 0) return error.InvalidLayerShape;
        const cells = try mulSize(self.rows, self.cols);
        if (self.codes.len != cells or self.row_scale.len != self.rows or self.scale_mult.len != self.rows) {
            return error.InvalidLayerShape;
        }
        if (self.lut) |lut| {
            if (lut.len != LUT_SIZE) return error.InvalidLayerShape;
            if (!isFiniteSlice(lut)) return error.NonFiniteLayerData;
        }
        if (!isFiniteSlice(self.row_scale) or !isFiniteSlice(self.scale_mult)) {
            return error.NonFiniteLayerData;
        }
        if (self.grad_scale_mult.len != self.rows) return error.InvalidLayerShape;
        const expect_lut_grad: usize = if (self.lut != null) LUT_SIZE else 0;
        if (self.grad_lut.len != expect_lut_grad) return error.InvalidLayerShape;
        if (self.rot_in > 1) {
            try validateRotationTile(self.rot_in);
            if (self.cols % self.rot_in != 0) return error.InvalidRotationLength;
        }
        if (!isFiniteF64(self.rfs_a) or self.rfs_a < 0.0) return error.InvalidRfsA;
        if (!isFiniteF32(self.lut_lo) or !isFiniteF32(self.lut_hi) or self.lut_lo > self.lut_hi) {
            return error.InvalidLayerBounds;
        }
    }

    pub fn codeIndexAt(self: *const Layer, r: usize, c: usize) usize {
        const code = self.codes[r * self.cols + c];
        return @as(usize, @as(u8, @bitCast(code)));
    }

    /// Frozen-row/decoded base weight `row_scale[r] * decode(codes[r, c])`.
    /// The trainable `scale_mult` multiplier is applied by the qad_engine
    /// graph so its gradient comes directly from Graph.mul backward.
    pub fn fillBaseWeight(self: *const Layer, out: []f32) !void {
        const cells = try mulSize(self.rows, self.cols);
        if (out.len != cells) return error.InvalidInputShape;
        if (self.lut) |lut| {
            for (0..self.rows) |r| {
                const rs = self.row_scale[r];
                const row = out[r * self.cols ..][0..self.cols];
                for (0..self.cols) |c| {
                    row[c] = rs * lut[self.codeIndexAt(r, c)];
                }
            }
        } else {
            for (0..self.rows) |r| {
                const rs = self.row_scale[r];
                const row = out[r * self.cols ..][0..self.cols];
                for (0..self.cols) |c| {
                    row[c] = rs * @as(f32, @floatFromInt(self.codes[r * self.cols + c]));
                }
            }
        }
    }

    pub fn buildEffectiveWeight(self: *const Layer, out: []f32) !void {
        try self.fillBaseWeight(out);
        for (0..self.rows) |r| {
            const sm = self.scale_mult[r];
            const row = out[r * self.cols ..][0..self.cols];
            for (row) |*v| v.* *= sm;
        }
    }

    pub fn bitstreamChecksum(self: *const Layer) i64 {
        var sum: i64 = 0;
        for (self.codes) |code| sum +%= @as(i64, code);
        return sum;
    }

    fn hashBitstream(self: *const Layer, h: *std.hash.Wyhash) void {
        mixU32(h, @intCast(self.rows));
        mixU32(h, @intCast(self.cols));
        h.update(std.mem.sliceAsBytes(self.codes));
        for (self.row_scale) |v| mixF32Bits(h, v);
    }
};

pub const Model = struct {
    allocator: std.mem.Allocator,
    layers: []Layer,
    bitstream_checksum_at_build: i64,
    bitstream_hash_at_build: u64,

    pub fn initWithSpecs(allocator: std.mem.Allocator, specs: []const LayerLoadSpec) !Model {
        if (specs.len == 0) return error.EmptyModel;
        const layers = try allocator.alloc(Layer, specs.len);
        errdefer allocator.free(layers);
        var built: usize = 0;
        errdefer for (layers[0..built]) |*layer| layer.deinit();
        for (specs, 0..) |spec, i| {
            layers[i] = try Layer.initFromSpec(allocator, spec);
            built += 1;
        }
        var model = Model{
            .allocator = allocator,
            .layers = layers,
            .bitstream_checksum_at_build = 0,
            .bitstream_hash_at_build = 0,
        };
        model.bitstream_checksum_at_build = model.bitstreamChecksum();
        model.bitstream_hash_at_build = model.bitstreamHash();
        return model;
    }

    /// Model construction/loading entry point: invokes `hooks.loadLayer` for
    /// every layer in order and copies the loaded data into owned layer state.
    /// Any hook error aborts construction; all layers are required.
    pub fn fromHooks(allocator: std.mem.Allocator, hooks: ModelHooks) !Model {
        if (hooks.layer_count == 0) return error.EmptyModel;
        const layers = blk: {
            const out = try allocator.alloc(Layer, hooks.layer_count);
            errdefer allocator.free(out);
            var built: usize = 0;
            errdefer for (out[0..built]) |*layer| layer.deinit();
            for (0..hooks.layer_count) |i| {
                const spec = try hooks.loadLayer(hooks.ctx, i);
                out[i] = try Layer.initFromSpec(allocator, spec);
                built += 1;
            }
            break :blk out;
        };
        var model = Model{
            .allocator = allocator,
            .layers = layers,
            .bitstream_checksum_at_build = 0,
            .bitstream_hash_at_build = 0,
        };
        model.bitstream_checksum_at_build = model.bitstreamChecksum();
        model.bitstream_hash_at_build = model.bitstreamHash();
        if (hooks.afterBuild) |hook| {
            hook(hooks.ctx, &model) catch |err| {
                model.deinit();
                return err;
            };
        }
        return model;
    }

    pub fn deinit(self: *Model) void {
        for (self.layers) |*layer| layer.deinit();
        self.allocator.free(self.layers);
        self.* = undefined;
    }

    pub fn layerCount(self: *const Model) usize {
        return self.layers.len;
    }

    pub fn validate(self: *const Model) !void {
        if (self.layers.len == 0) return error.EmptyModel;
        for (self.layers) |*layer| try layer.validate();
    }

    pub const BitstreamState = struct {
        checksum: i64,
        hash: u64,
    };

    /// Single-pass frozen bitstream checksum + hash.
    pub fn bitstreamState(self: *const Model) BitstreamState {
        var sum: i64 = 0;
        var h = std.hash.Wyhash.init(0x51A7D1A7);
        mixU32(&h, @intCast(self.layers.len));
        for (self.layers) |*layer| {
            sum +%= layer.bitstreamChecksum();
            layer.hashBitstream(&h);
        }
        return .{ .checksum = sum, .hash = h.final() };
    }

    pub fn bitstreamChecksum(self: *const Model) i64 {
        return self.bitstreamState().checksum;
    }

    pub fn bitstreamHash(self: *const Model) u64 {
        return self.bitstreamState().hash;
    }

    pub fn verifyBitstream(self: *const Model) !void {
        const state = self.bitstreamState();
        if (state.checksum != self.bitstream_checksum_at_build or
            state.hash != self.bitstream_hash_at_build)
        {
            return error.BitstreamInvarianceViolated;
        }
    }
};

// ---------------------------------------------------------------------------
// Hash mixing helpers
// ---------------------------------------------------------------------------

fn mixU8(h: *std.hash.Wyhash, v: u8) void {
    const b = [1]u8{v};
    h.update(&b);
}

fn mixU32(h: *std.hash.Wyhash, v: u32) void {
    const b = [4]u8{
        @truncate(v),
        @truncate(v >> 8),
        @truncate(v >> 16),
        @truncate(v >> 24),
    };
    h.update(&b);
}

fn mixU64(h: *std.hash.Wyhash, v: u64) void {
    const b = [8]u8{
        @truncate(v),
        @truncate(v >> 8),
        @truncate(v >> 16),
        @truncate(v >> 24),
        @truncate(v >> 32),
        @truncate(v >> 40),
        @truncate(v >> 48),
        @truncate(v >> 56),
    };
    h.update(&b);
}

fn mixF32Bits(h: *std.hash.Wyhash, v: f32) void {
    mixU32(h, @bitCast(v));
}

fn mixF64Bits(h: *std.hash.Wyhash, v: f64) void {
    mixU64(h, @bitCast(v));
}

// ---------------------------------------------------------------------------
// Calibration windows
// ---------------------------------------------------------------------------

pub const Calibration = struct {
    /// Flat token ids for the student model, length N.
    tokens: []const u32,
    /// Teacher log-probabilities, shape [N, vocab] row-major.
    teacher_logp: []const f32,
    vocab: usize,
    seq_len: usize,
    /// Minimum total tokens required; 0 means "at least one full window".
    min_tokens: usize = 0,
    seed: u64 = 0,
};

pub const CalibrationWindow = struct {
    index: usize,
    tokens: []const u32,
    teacher_logp: []const f32,
};

/// Validate calibration and return the number of complete `seq_len` windows.
/// Empty calibration and calibration shorter than one window or `min_tokens`
/// fail explicitly.
pub fn validateCalibration(cal: Calibration) !usize {
    if (cal.tokens.len == 0) return error.EmptyCalibration;
    if (cal.vocab == 0) return error.InvalidCalibrationShape;
    if (cal.seq_len == 0) return error.InvalidCalibrationShape;
    if (cal.teacher_logp.len == 0) return error.InvalidCalibrationShape;
    const expected = std.math.mul(usize, cal.tokens.len, cal.vocab) catch return error.InvalidCalibrationShape;
    if (cal.teacher_logp.len != expected) return error.InvalidCalibrationShape;
    if (cal.tokens.len < cal.seq_len) return error.CalibrationTooShort;
    const min_tokens = if (cal.min_tokens == 0) cal.seq_len else @max(cal.min_tokens, cal.seq_len);
    if (cal.tokens.len < min_tokens) return error.CalibrationTooShort;
    const windows = cal.tokens.len / cal.seq_len;
    if (windows == 0) return error.CalibrationTooShort;
    return windows;
}

pub fn calibrationWindowAt(cal: Calibration, window_index: usize) !CalibrationWindow {
    const windows = try validateCalibration(cal);
    if (window_index >= windows) return error.InvalidWindowIndex;
    const t_start = try mulSize(window_index, cal.seq_len);
    const l_start = try mulSize(t_start, cal.vocab);
    const t_len = cal.seq_len;
    const l_len = try mulSize(t_len, cal.vocab);
    return .{
        .index = window_index,
        .tokens = cal.tokens[t_start .. t_start + t_len],
        .teacher_logp = cal.teacher_logp[l_start .. l_start + l_len],
    };
}

/// Deterministic window cycling from the training step index; no mutable RNG
/// state is required, so checkpoint resumption selects the same next window.
pub fn selectWindowIndex(step: usize, window_count: usize, seed: u64) usize {
    if (window_count <= 1) return 0;
    const off: usize = @intCast(seed % @as(u64, @intCast(window_count)));
    return (step + off) % window_count;
}

// ---------------------------------------------------------------------------
// Engine interface (plain slices/shapes)
// ---------------------------------------------------------------------------

pub const LayerOps = struct {
    ctx: *anyopaque,
    layer_count: usize,
    /// Run forward for one quantized layer:
    /// `x` [tokens, in_dim] -> `out` [tokens, out_dim].
    forwardFn: *const fn (
        ctx: *anyopaque,
        layer_index: usize,
        x: []const f32,
        tokens: usize,
        in_dim: usize,
        out: []f32,
        out_dim: usize,
    ) anyerror!void,
    /// Run backward for one quantized layer:
    /// `grad_out` [tokens, out_dim] -> `grad_x` [tokens, in_dim].
    backwardFn: *const fn (
        ctx: *anyopaque,
        layer_index: usize,
        grad_out: []const f32,
        tokens: usize,
        out_dim: usize,
        grad_x: []f32,
    ) anyerror!void,
};

pub const Engine = struct {
    ctx: *anyopaque,
    /// Run the whole model forward from token ids to logits [tokens, vocab],
    /// invoking `ops.forwardFn` for every quantized layer exactly once.
    forwardFn: *const fn (
        ctx: *anyopaque,
        token_ids: []const u32,
        tokens: usize,
        logits_out: []f32,
        vocab: usize,
        ops: LayerOps,
    ) anyerror!void,
    /// Run the whole model backward from `grad_logits` [tokens, vocab],
    /// invoking `ops.backwardFn` for every quantized layer exactly once.
    backwardFn: *const fn (
        ctx: *anyopaque,
        token_ids: []const u32,
        tokens: usize,
        grad_logits: []const f32,
        vocab: usize,
        ops: LayerOps,
    ) anyerror!void,
};

// ---------------------------------------------------------------------------
// Run config, freeze rules, report and export
// ---------------------------------------------------------------------------

pub const FreezeRules = struct {
    /// Freeze every trainable `scale_mult` tensor.
    freeze_scales: bool = false,
    /// Freeze every LUT tensor (even when `lr_cb > 0`).
    freeze_lut: bool = false,
    // Bitstream codes and base row scales are always frozen by contract.
};

pub const RunConfig = struct {
    target_bpw: f64 = 2.75,
    steps: usize = 128,
    lr_scale: ?f64 = null,
    lr_cb: f64 = 1e-2,
    adam_beta1: f32 = QAD_ADAM_BETA1,
    adam_beta2: f32 = QAD_ADAM_BETA2,
    adam_eps: f32 = QAD_ADAM_EPS,
    weight_decay: f32 = QAD_WEIGHT_DECAY,
    clip_norm: f32 = QAD_CLIP_NORM,
    eta_min_frac: f64 = QAD_LR_ETA_MIN_FRAC,
    seed: u64 = 0,
    resume_path: ?[]const u8 = null,
    checkpoint_path: ?[]const u8 = null,
    checkpoint_every: usize = 0,
    report_path: ?[]const u8 = null,
};

pub fn effectiveLrScale(cfg: RunConfig) f64 {
    return cfg.lr_scale orelse defaultQadLrV6(cfg.target_bpw);
}

fn validateConfig(cfg: RunConfig) !void {
    if (cfg.steps == 0) return error.InvalidConfig;
    if (!isFiniteF64(cfg.target_bpw) or cfg.target_bpw < 1.5 or cfg.target_bpw > 8.0) {
        return error.InvalidConfig;
    }
    const lr = effectiveLrScale(cfg);
    if (!isFiniteF64(lr) or lr < 0.0) return error.InvalidConfig;
    if (!isFiniteF64(cfg.lr_cb) or cfg.lr_cb < 0.0) return error.InvalidConfig;
    const lr_cb_f: f32 = @floatCast(cfg.lr_cb);
    if (!isFiniteF32(lr_cb_f)) return error.InvalidConfig;
    if (!isFiniteF32(cfg.adam_beta1) or !isFiniteF32(cfg.adam_beta2) or
        cfg.adam_beta1 < 0.0 or cfg.adam_beta1 >= 1.0 or
        cfg.adam_beta2 < 0.0 or cfg.adam_beta2 >= 1.0)
    {
        return error.InvalidConfig;
    }
    if (!isFiniteF32(cfg.adam_eps) or cfg.adam_eps <= 0.0) return error.InvalidConfig;
    if (!isFiniteF32(cfg.weight_decay) or cfg.weight_decay < 0.0) return error.InvalidConfig;
    if (!isFiniteF32(cfg.clip_norm) or cfg.clip_norm <= 0.0) return error.InvalidConfig;
    if (!isFiniteF64(cfg.eta_min_frac) or cfg.eta_min_frac < 0.0) return error.InvalidConfig;
}

pub fn isScaleTrainable(layer: *const Layer, freeze: FreezeRules) bool {
    return layer.scale_trainable and !freeze.freeze_scales;
}

pub fn isLutTrainable(layer: *const Layer, freeze: FreezeRules, cfg: RunConfig) bool {
    return layer.lut != null and layer.lut_trainable and !freeze.freeze_lut and cfg.lr_cb > 0.0;
}

fn computeFrozenDigest(model: *const Model, freeze: FreezeRules, cfg: RunConfig) u64 {
    var h = std.hash.Wyhash.init(0xF20E5EED);
    mixU32(&h, @intCast(model.layers.len));
    for (model.layers) |*layer| {
        mixU32(&h, @intCast(layer.rows));
        mixU32(&h, @intCast(layer.cols));
        mixU32(&h, @intCast(layer.rot_in));
        mixU32(&h, layer.col_seed);
        mixU32(&h, layer.col_off);
        mixF64Bits(&h, layer.rfs_a);
        mixF32Bits(&h, layer.lut_lo);
        mixF32Bits(&h, layer.lut_hi);
        mixU8(&h, if (layer.lut != null) 1 else 0);
        h.update(std.mem.sliceAsBytes(layer.codes));
        for (layer.row_scale) |v| mixF32Bits(&h, v);
        if (!isScaleTrainable(layer, freeze)) {
            for (layer.scale_mult) |v| mixF32Bits(&h, v);
        }
        if (!isLutTrainable(layer, freeze, cfg)) {
            if (layer.lut) |lut| {
                for (lut) |v| mixF32Bits(&h, v);
            }
        }
    }
    return h.final();
}

pub const RunReport = struct {
    ran: bool,
    steps: usize,
    completed_steps: usize,
    adam_steps: u64,
    lr_scale: f64,
    first_kl: f32,
    last_kl: f32,
    skipped_loss: usize,
    skipped_grad: usize,
    rolled_back: usize,
    bitstream_checksum_before: i64,
    bitstream_checksum_after: i64,
    bitstream_hash_before: u64,
    bitstream_hash_after: u64,
    frozen_digest: u64,
    layer_count: usize,
    calibration_windows: usize,
    calibration_tokens: usize,
    bitstream_preserved: bool,
};

pub const StepResult = struct {
    step: usize,
    window_index: usize,
    loss: f32,
    updated: bool,
    skipped_loss: bool,
    skipped_grad: bool,
    rolled_back: bool,
    grad_norm: f32,
    adam_step: u64,
};

pub const LayerExport = struct {
    rows: usize,
    cols: usize,
    codes: []i8,
    row_scale: []f32,
    scale_mult: []f32,
    effective_row_scale: []f32,
    lut: ?[]f32,
    bitstream_checksum: i64,
    lut_lo: f32,
    lut_hi: f32,
    lut_trainable: bool,
    scale_trainable: bool,
    rot_in: usize,
    col_seed: u32,
    col_off: u32,
    rfs_a: f64,
};

pub const ModelExport = struct {
    allocator: std.mem.Allocator,
    layers: []LayerExport,
    bitstream_checksum: i64,
    bitstream_hash: u64,
    frozen_digest: u64,

    pub fn deinit(self: *ModelExport) void {
        for (self.layers) |*layer| {
            self.allocator.free(layer.codes);
            self.allocator.free(layer.row_scale);
            self.allocator.free(layer.scale_mult);
            self.allocator.free(layer.effective_row_scale);
            if (layer.lut) |lut| self.allocator.free(lut);
        }
        self.allocator.free(self.layers);
        self.* = undefined;
    }

    pub fn layerCount(self: *const ModelExport) usize {
        return self.layers.len;
    }
};

// ---------------------------------------------------------------------------
// Trainer state
// ---------------------------------------------------------------------------

const ParamKind = enum(u8) { scale = 0, lut = 1 };

const ParamRef = struct {
    layer_index: usize,
    kind: ParamKind,
};

const LayerCache = struct {
    x_act: []f32,
    g_saved: []f32,
    work: []f32,
    base_w: []f32,
    grad_base: []f32,
    graph: qe.Graph,
    graph_scale_leaf: ?qe.NodeId = null,
    graph_base_leaf: ?qe.NodeId = null,
    graph_x_leaf: ?qe.NodeId = null,
    graph_y_node: ?qe.NodeId = null,
    graph_valid: bool = false,
};

fn allocLayerCache(
    allocator: std.mem.Allocator,
    layer: *const Layer,
    max_tokens: usize,
) !LayerCache {
    const x_len = try mulSize(max_tokens, layer.cols);
    const w_len = try mulSize(layer.rows, layer.cols);
    const x_act = try allocator.alloc(f32, x_len);
    errdefer allocator.free(x_act);
    const g_saved = try allocator.alloc(f32, x_len);
    errdefer allocator.free(g_saved);
    const work = try allocator.alloc(f32, x_len);
    errdefer allocator.free(work);
    const base_w = try allocator.alloc(f32, w_len);
    errdefer allocator.free(base_w);
    // Only LUT layers need an expanded base-gradient scratch for the
    // shared-index LUT reduction.
    const grad_base = try allocator.alloc(f32, if (layer.lut != null) w_len else 0);
    errdefer allocator.free(grad_base);
    @memset(x_act, 0.0);
    @memset(g_saved, 0.0);
    @memset(work, 0.0);
    @memset(base_w, 0.0);
    @memset(grad_base, 0.0);
    return LayerCache{
        .x_act = x_act,
        .g_saved = g_saved,
        .work = work,
        .base_w = base_w,
        .grad_base = grad_base,
        .graph = qe.Graph.init(allocator),
    };
}

fn freeLayerCache(allocator: std.mem.Allocator, cache: *LayerCache) void {
    cache.graph.deinit();
    allocator.free(cache.x_act);
    allocator.free(cache.g_saved);
    allocator.free(cache.work);
    allocator.free(cache.base_w);
    allocator.free(cache.grad_base);
}

pub const Trainer = struct {
    allocator: std.mem.Allocator,
    model: *Model,
    engine: Engine,
    calibration: Calibration,
    cfg: RunConfig,
    freeze: FreezeRules,
    window_count: usize,
    adamw: qe.AdamW,
    param_meta: []ParamRef,
    caches: []LayerCache,
    logits: []f32,
    grad_logits: []f32,

    train_step: usize,
    first_kl: f32,
    last_kl: f32,
    skipped_loss: usize,
    skipped_grad: usize,
    rolled_back: usize,

    initial_bitstream_checksum: i64,
    initial_bitstream_hash: u64,
    initial_frozen_digest: u64,

    snap_data: []f32,
    snap_m: []f32,
    snap_v: []f32,
    snap_adam_step: u64,

    forward_visited: []u8,
    backward_visited: []u8,
    forward_count: usize,
    backward_count: usize,
    active_tokens: usize,

    pub fn init(
        allocator: std.mem.Allocator,
        model: *Model,
        engine: Engine,
        calibration: Calibration,
        cfg: RunConfig,
        freeze: FreezeRules,
    ) !Trainer {
        try validateConfig(cfg);
        try model.validate();
        try model.verifyBitstream();
        const window_count = try validateCalibration(calibration);

        var n_params: usize = 0;
        for (model.layers) |*layer| {
            if (isScaleTrainable(layer, freeze)) n_params += 1;
            if (isLutTrainable(layer, freeze, cfg)) n_params += 1;
        }
        if (n_params == 0) return error.NoTrainableParameters;

        const lr_scale = effectiveLrScale(cfg);
        const scale_base_lr: f32 = @floatCast(lr_scale);
        const lut_base_lr: f32 = @floatCast(cfg.lr_cb);

        const specs = try allocator.alloc(qe.ParamSpec, n_params);
        defer allocator.free(specs);
        const param_meta = try allocator.alloc(ParamRef, n_params);
        errdefer allocator.free(param_meta);
        var total_param_elems: usize = 0;
        var next_param: usize = 0;
        for (model.layers, 0..) |*layer, layer_index| {
            if (isScaleTrainable(layer, freeze)) {
                specs[next_param] = .{
                    .name = "scale",
                    .kind = .row_scale,
                    .data = layer.scale_mult,
                    .grad = layer.grad_scale_mult,
                    .lr = scale_base_lr,
                    .min_value = QAD_SCALE_MIN,
                    .max_value = QAD_SCALE_MAX,
                };
                param_meta[next_param] = .{ .layer_index = layer_index, .kind = .scale };
                next_param += 1;
                total_param_elems += layer.scale_mult.len;
            }
            if (isLutTrainable(layer, freeze, cfg)) {
                const lut = layer.lut.?;
                specs[next_param] = .{
                    .name = "lut",
                    .kind = .lut,
                    .data = lut,
                    .grad = layer.grad_lut,
                    .lr = lut_base_lr,
                    .min_value = layer.lut_lo,
                    .max_value = layer.lut_hi,
                };
                param_meta[next_param] = .{ .layer_index = layer_index, .kind = .lut };
                next_param += 1;
                total_param_elems += lut.len;
            }
        }
        std.debug.assert(next_param == n_params);

        var adamw = try qe.AdamW.init(allocator, specs, .{
            .beta1 = cfg.adam_beta1,
            .beta2 = cfg.adam_beta2,
            .eps = cfg.adam_eps,
            .weight_decay = cfg.weight_decay,
        });
        errdefer adamw.deinit();

        const seq_len = calibration.seq_len;
        const vocab = calibration.vocab;
        const n_logits = try mulSize(seq_len, vocab);
        const logits = try allocator.alloc(f32, n_logits);
        errdefer allocator.free(logits);
        const grad_logits = try allocator.alloc(f32, n_logits);
        errdefer allocator.free(grad_logits);
        @memset(logits, 0.0);
        @memset(grad_logits, 0.0);

        const caches = try allocator.alloc(LayerCache, model.layers.len);
        errdefer allocator.free(caches);
        var built_caches: usize = 0;
        errdefer for (caches[0..built_caches]) |*cache| freeLayerCache(allocator, cache);
        for (model.layers, 0..) |*layer, i| {
            caches[i] = try allocLayerCache(allocator, layer, seq_len);
            built_caches += 1;
        }

        const snap_data = try allocator.alloc(f32, total_param_elems);
        errdefer allocator.free(snap_data);
        const snap_m = try allocator.alloc(f32, total_param_elems);
        errdefer allocator.free(snap_m);
        const snap_v = try allocator.alloc(f32, total_param_elems);
        errdefer allocator.free(snap_v);
        @memset(snap_data, 0.0);
        @memset(snap_m, 0.0);
        @memset(snap_v, 0.0);

        const forward_visited = try allocator.alloc(u8, model.layers.len);
        errdefer allocator.free(forward_visited);
        const backward_visited = try allocator.alloc(u8, model.layers.len);
        errdefer allocator.free(backward_visited);
        @memset(forward_visited, 0);
        @memset(backward_visited, 0);

        const initial_state = model.bitstreamState();
        const initial_bitstream_checksum = initial_state.checksum;
        const initial_bitstream_hash = initial_state.hash;
        const initial_frozen_digest = computeFrozenDigest(model, freeze, cfg);

        return Trainer{
            .allocator = allocator,
            .model = model,
            .engine = engine,
            .calibration = calibration,
            .cfg = cfg,
            .freeze = freeze,
            .window_count = window_count,
            .adamw = adamw,
            .param_meta = param_meta,
            .caches = caches,
            .logits = logits,
            .grad_logits = grad_logits,
            .train_step = 0,
            .first_kl = 0.0,
            .last_kl = 0.0,
            .skipped_loss = 0,
            .skipped_grad = 0,
            .rolled_back = 0,
            .initial_bitstream_checksum = initial_bitstream_checksum,
            .initial_bitstream_hash = initial_bitstream_hash,
            .initial_frozen_digest = initial_frozen_digest,
            .snap_data = snap_data,
            .snap_m = snap_m,
            .snap_v = snap_v,
            .snap_adam_step = 0,
            .forward_visited = forward_visited,
            .backward_visited = backward_visited,
            .forward_count = 0,
            .backward_count = 0,
            .active_tokens = 0,
        };
    }

    pub fn deinit(self: *Trainer) void {
        self.adamw.deinit();
        self.allocator.free(self.param_meta);
        for (self.caches) |*cache| freeLayerCache(self.allocator, cache);
        self.allocator.free(self.caches);
        self.allocator.free(self.logits);
        self.allocator.free(self.grad_logits);
        self.allocator.free(self.snap_data);
        self.allocator.free(self.snap_m);
        self.allocator.free(self.snap_v);
        self.allocator.free(self.forward_visited);
        self.allocator.free(self.backward_visited);
        self.* = undefined;
    }

    pub fn completedSteps(self: *const Trainer) usize {
        return self.train_step;
    }

    pub fn adamSteps(self: *const Trainer) u64 {
        return self.adamw.step_index;
    }

    pub fn lrScale(self: *const Trainer) f64 {
        return effectiveLrScale(self.cfg);
    }

    pub fn verifyInvariants(self: *const Trainer) !void {
        try self.model.verifyBitstream();
        const digest = computeFrozenDigest(self.model, self.freeze, self.cfg);
        if (digest != self.initial_frozen_digest) return error.FrozenParameterViolation;
    }

    fn setCosineLrs(self: *Trainer, step_idx: usize) void {
        const base_scale = effectiveLrScale(self.cfg);
        const eta_min: f32 = @floatCast(base_scale * self.cfg.eta_min_frac);
        self.adamw.setCosineLrs(step_idx, self.cfg.steps, eta_min);
    }

    fn zeroGrads(self: *Trainer) void {
        self.adamw.zeroGrad();
    }

    fn resetVisits(self: *Trainer) void {
        @memset(self.forward_visited, 0);
        @memset(self.backward_visited, 0);
        self.forward_count = 0;
        self.backward_count = 0;
    }

    fn verifyPass(self: *const Trainer, visited: []const u8, count: usize) !void {
        if (count != self.model.layers.len) return error.LayerSkipped;
        for (visited) |v| {
            if (v == 0) return error.LayerSkipped;
        }
    }

    fn onLayerForward(
        self: *Trainer,
        layer_index: usize,
        x: []const f32,
        tokens: usize,
        in_dim: usize,
        out: []f32,
        out_dim: usize,
    ) !void {
        if (layer_index >= self.model.layers.len) return error.InvalidLayerIndex;
        if (self.forward_visited[layer_index] != 0) return error.LayerCalledMultipleTimes;
        if (tokens == 0 or tokens != self.active_tokens) return error.InvalidTokenCount;
        const layer = &self.model.layers[layer_index];
        if (in_dim != layer.cols or out_dim != layer.rows) return error.LayerShapeMismatch;
        const n_in = try mulSize(tokens, in_dim);
        const n_out = try mulSize(tokens, out_dim);
        if (x.len != n_in or out.len != n_out) return error.InvalidInputShape;
        const cache = &self.caches[layer_index];
        cache.graph.deinit();
        cache.graph = qe.Graph.init(self.allocator);
        cache.graph_scale_leaf = null;
        cache.graph_base_leaf = null;
        cache.graph_x_leaf = null;
        cache.graph_y_node = null;
        cache.graph_valid = false;

        const x_rot = cache.work[0..n_in];
        @memcpy(x_rot, x);
        if (layer.rot_in > 1) {
            try rotateActivationInPlace(x_rot, tokens, in_dim, layer.col_seed, layer.col_off, layer.rot_in);
        }
        const x_act = cache.x_act[0..n_in];
        const g_saved = cache.g_saved[0..n_in];
        try rfsActPertokForward(x_rot, tokens, in_dim, layer.rfs_a, x_act, g_saved);

        try layer.fillBaseWeight(cache.base_w);
        const scale_trainable = isScaleTrainable(layer, self.freeze);
        const lut_trainable = isLutTrainable(layer, self.freeze, self.cfg);
        const base_leaf = try cache.graph.leafF32(
            cache.base_w,
            &[_]usize{ out_dim, in_dim },
            lut_trainable,
        );
        const scale_leaf = try cache.graph.leafF32(
            layer.scale_mult,
            &[_]usize{ out_dim, 1 },
            scale_trainable,
        );
        const w_node = try cache.graph.mul(base_leaf, scale_leaf);
        const x_leaf = try cache.graph.leafF32(
            x_act,
            &[_]usize{ tokens, in_dim },
            true,
        );
        const y_node = try cache.graph.matmul(x_leaf, w_node, .{ .transpose_b = true });
        const y_data = try cache.graph.outputF32(y_node);
        if (y_data.len != n_out) return error.InvalidInputShape;
        @memcpy(out, y_data);

        cache.graph_scale_leaf = scale_leaf;
        cache.graph_base_leaf = base_leaf;
        cache.graph_x_leaf = x_leaf;
        cache.graph_y_node = y_node;
        cache.graph_valid = true;
        self.forward_visited[layer_index] = 1;
        self.forward_count += 1;
    }

    fn onLayerBackward(
        self: *Trainer,
        layer_index: usize,
        grad_out: []const f32,
        tokens: usize,
        out_dim: usize,
        grad_x: []f32,
    ) !void {
        if (layer_index >= self.model.layers.len) return error.InvalidLayerIndex;
        if (self.backward_visited[layer_index] != 0) return error.LayerCalledMultipleTimes;
        if (self.forward_visited[layer_index] == 0) return error.InvalidLayerOrder;
        if (tokens == 0 or tokens != self.active_tokens) return error.InvalidTokenCount;
        const layer = &self.model.layers[layer_index];
        if (out_dim != layer.rows) return error.LayerShapeMismatch;
        const in_dim = layer.cols;
        const n_in = try mulSize(tokens, in_dim);
        const n_out = try mulSize(tokens, out_dim);
        if (grad_out.len != n_out or grad_x.len != n_in) return error.InvalidInputShape;
        const cache = &self.caches[layer_index];
        if (!cache.graph_valid) return error.LayerBackwardWithoutForward;
        const y_node = cache.graph_y_node orelse return error.LayerBackwardWithoutForward;
        try cache.graph.backwardWithGrad(y_node, grad_out);

        const scale_trainable = isScaleTrainable(layer, self.freeze);
        const lut_trainable = isLutTrainable(layer, self.freeze, self.cfg);
        if (scale_trainable) {
            const scale_leaf = cache.graph_scale_leaf orelse return error.GradUnavailable;
            try cache.graph.accumulateGradInto(scale_leaf, layer.grad_scale_mult);
        }
        if (lut_trainable) {
            const base_leaf = cache.graph_base_leaf orelse return error.GradUnavailable;
            const n_base = try mulSize(out_dim, in_dim);
            @memset(cache.grad_base[0..n_base], 0.0);
            try cache.graph.accumulateGradInto(base_leaf, cache.grad_base[0..n_base]);
            for (0..out_dim) |r| {
                const rs = layer.row_scale[r];
                for (0..in_dim) |c| {
                    const idx = layer.codeIndexAt(r, c);
                    layer.grad_lut[idx] += cache.grad_base[r * in_dim + c] * rs;
                }
            }
        }

        const x_leaf = cache.graph_x_leaf orelse return error.GradUnavailable;
        const work = cache.work[0..n_in];
        @memset(work, 0.0);
        try cache.graph.accumulateGradInto(x_leaf, work);
        const g_saved = cache.g_saved[0..n_in];
        for (0..n_in) |i| work[i] *= g_saved[i];
        if (layer.rot_in > 1) {
            try rotateActivationBackwardInPlace(
                work,
                tokens,
                in_dim,
                layer.col_seed,
                layer.col_off,
                layer.rot_in,
            );
        }
        @memcpy(grad_x, work);

        cache.graph.deinit();
        cache.graph = qe.Graph.init(self.allocator);
        cache.graph_scale_leaf = null;
        cache.graph_base_leaf = null;
        cache.graph_x_leaf = null;
        cache.graph_y_node = null;
        cache.graph_valid = false;
        self.backward_visited[layer_index] = 1;
        self.backward_count += 1;
    }

    fn layerForwardCb(
        ctx: *anyopaque,
        layer_index: usize,
        x: []const f32,
        tokens: usize,
        in_dim: usize,
        out: []f32,
        out_dim: usize,
    ) anyerror!void {
        const self: *Trainer = @ptrCast(@alignCast(ctx));
        return self.onLayerForward(layer_index, x, tokens, in_dim, out, out_dim);
    }

    fn layerBackwardCb(
        ctx: *anyopaque,
        layer_index: usize,
        grad_out: []const f32,
        tokens: usize,
        out_dim: usize,
        grad_x: []f32,
    ) anyerror!void {
        const self: *Trainer = @ptrCast(@alignCast(ctx));
        return self.onLayerBackward(layer_index, grad_out, tokens, out_dim, grad_x);
    }

    fn anyNonFiniteGrad(self: *const Trainer) bool {
        for (self.adamw.params) |p| {
            if (!isFiniteSlice(p.grad)) return true;
        }
        return false;
    }

    fn anyNonFiniteData(self: *const Trainer) bool {
        for (self.adamw.params) |p| {
            if (!isFiniteSlice(p.data)) return true;
        }
        return false;
    }

    fn snapshotState(self: *Trainer) void {
        var pos: usize = 0;
        for (self.adamw.params) |p| {
            const n = p.data.len;
            @memcpy(self.snap_data[pos .. pos + n], p.data);
            @memcpy(self.snap_m[pos .. pos + n], p.exp_avg);
            @memcpy(self.snap_v[pos .. pos + n], p.exp_avg_sq);
            pos += n;
        }
        self.snap_adam_step = self.adamw.step_index;
    }

    fn restoreState(self: *Trainer) void {
        var pos: usize = 0;
        for (self.adamw.params) |p| {
            const n = p.data.len;
            @memcpy(p.data, self.snap_data[pos .. pos + n]);
            @memcpy(p.exp_avg, self.snap_m[pos .. pos + n]);
            @memcpy(p.exp_avg_sq, self.snap_v[pos .. pos + n]);
            pos += n;
        }
        self.adamw.step_index = self.snap_adam_step;
    }

    pub fn step(self: *Trainer) !StepResult {
        if (self.train_step >= self.cfg.steps) return error.RunComplete;
        try self.verifyInvariants();
        const step_idx = self.train_step;
        self.setCosineLrs(step_idx);
        self.zeroGrads();

        const window_seed = self.cfg.seed ^ self.calibration.seed;
        const window_idx = selectWindowIndex(step_idx, self.window_count, window_seed);
        const window = try calibrationWindowAt(self.calibration, window_idx);
        const tokens = self.calibration.seq_len;
        const vocab = self.calibration.vocab;
        const n_logits = try mulSize(tokens, vocab);
        self.active_tokens = tokens;
        self.resetVisits();
        const ops = LayerOps{
            .ctx = self,
            .layer_count = self.model.layers.len,
            .forwardFn = layerForwardCb,
            .backwardFn = layerBackwardCb,
        };

        try self.engine.forwardFn(
            self.engine.ctx,
            window.tokens,
            tokens,
            self.logits[0..n_logits],
            vocab,
            ops,
        );
        try self.verifyPass(self.forward_visited, self.forward_count);

        if (!isFiniteSlice(self.logits[0..n_logits])) {
            self.zeroGrads();
            self.skipped_loss += 1;
            self.train_step += 1;
            return .{
                .step = step_idx,
                .window_index = window_idx,
                .loss = std.math.nan(f32),
                .updated = false,
                .skipped_loss = true,
                .skipped_grad = false,
                .rolled_back = false,
                .grad_norm = 0.0,
                .adam_step = self.adamw.step_index,
            };
        }

        var loss: f32 = std.math.nan(f32);
        {
            var graph = qe.Graph.init(self.allocator);
            defer graph.deinit();
            const student_leaf = try graph.leafF32(
                self.logits[0..n_logits],
                &[_]usize{ tokens, vocab },
                true,
            );
            const teacher_leaf = try graph.leafF32(
                window.teacher_logp,
                &[_]usize{ tokens, vocab },
                false,
            );
            const student_logp = try graph.logSoftmaxClamped(student_leaf, QAD_LOG_SOFTMAX_CLAMP_MIN);
            const loss_node = try graph.klDivLogTargetBatchmean(
                student_logp,
                teacher_leaf,
                1,
                tokens,
                vocab,
            );
            loss = try graph.scalarValue(loss_node);
            if (isFiniteF32(loss)) {
                try graph.backward(loss_node);
                @memset(self.grad_logits[0..n_logits], 0.0);
                try graph.accumulateGradInto(student_leaf, self.grad_logits[0..n_logits]);
            }
        }
        if (!isFiniteF32(loss)) {
            self.zeroGrads();
            self.skipped_loss += 1;
            self.train_step += 1;
            return .{
                .step = step_idx,
                .window_index = window_idx,
                .loss = loss,
                .updated = false,
                .skipped_loss = true,
                .skipped_grad = false,
                .rolled_back = false,
                .grad_norm = 0.0,
                .adam_step = self.adamw.step_index,
            };
        }
        if (!isFiniteSlice(self.grad_logits[0..n_logits])) {
            self.zeroGrads();
            self.skipped_grad += 1;
            self.train_step += 1;
            return .{
                .step = step_idx,
                .window_index = window_idx,
                .loss = loss,
                .updated = false,
                .skipped_loss = false,
                .skipped_grad = true,
                .rolled_back = false,
                .grad_norm = 0.0,
                .adam_step = self.adamw.step_index,
            };
        }

        try self.engine.backwardFn(
            self.engine.ctx,
            window.tokens,
            tokens,
            self.grad_logits[0..n_logits],
            vocab,
            ops,
        );
        try self.verifyPass(self.backward_visited, self.backward_count);

        if (self.anyNonFiniteGrad()) {
            self.zeroGrads();
            self.skipped_grad += 1;
            self.train_step += 1;
            return .{
                .step = step_idx,
                .window_index = window_idx,
                .loss = loss,
                .updated = false,
                .skipped_loss = false,
                .skipped_grad = true,
                .rolled_back = false,
                .grad_norm = 0.0,
                .adam_step = self.adamw.step_index,
            };
        }
        const grad_norm = self.adamw.clipGradNorm(self.cfg.clip_norm);
        if (!isFiniteF32(grad_norm)) {
            self.zeroGrads();
            self.skipped_grad += 1;
            self.train_step += 1;
            return .{
                .step = step_idx,
                .window_index = window_idx,
                .loss = loss,
                .updated = false,
                .skipped_loss = false,
                .skipped_grad = true,
                .rolled_back = false,
                .grad_norm = 0.0,
                .adam_step = self.adamw.step_index,
            };
        }

        self.snapshotState();
        self.adamw.step();
        if (self.anyNonFiniteData()) {
            self.restoreState();
            self.zeroGrads();
            self.rolled_back += 1;
            self.train_step += 1;
            return .{
                .step = step_idx,
                .window_index = window_idx,
                .loss = loss,
                .updated = false,
                .skipped_loss = false,
                .skipped_grad = false,
                .rolled_back = true,
                .grad_norm = grad_norm,
                .adam_step = self.adamw.step_index,
            };
        }
        try self.verifyInvariants();

        if (step_idx == 0) self.first_kl = loss;
        self.last_kl = loss;
        self.train_step += 1;
        return .{
            .step = step_idx,
            .window_index = window_idx,
            .loss = loss,
            .updated = true,
            .skipped_loss = false,
            .skipped_grad = false,
            .rolled_back = false,
            .grad_norm = grad_norm,
            .adam_step = self.adamw.step_index,
        };
    }

    pub fn runToCompletion(self: *Trainer) !void {
        while (self.train_step < self.cfg.steps) {
            _ = try self.step();
        }
        try self.verifyInvariants();
    }

    pub fn report(self: *const Trainer) !RunReport {
        try self.verifyInvariants();
        const state_after = self.model.bitstreamState();
        const checksum_after = state_after.checksum;
        const hash_after = state_after.hash;
        return .{
            .ran = self.cfg.steps > 0,
            .steps = self.cfg.steps,
            .completed_steps = self.train_step,
            .adam_steps = self.adamw.step_index,
            .lr_scale = effectiveLrScale(self.cfg),
            .first_kl = self.first_kl,
            .last_kl = self.last_kl,
            .skipped_loss = self.skipped_loss,
            .skipped_grad = self.skipped_grad,
            .rolled_back = self.rolled_back,
            .bitstream_checksum_before = self.initial_bitstream_checksum,
            .bitstream_checksum_after = checksum_after,
            .bitstream_hash_before = self.initial_bitstream_hash,
            .bitstream_hash_after = hash_after,
            .frozen_digest = self.initial_frozen_digest,
            .layer_count = self.model.layers.len,
            .calibration_windows = self.window_count,
            .calibration_tokens = self.window_count * self.calibration.seq_len,
            .bitstream_preserved = self.initial_bitstream_checksum == checksum_after and
                self.initial_bitstream_hash == hash_after,
        };
    }

    pub fn reportJson(self: *const Trainer, allocator: std.mem.Allocator) ![]u8 {
        const rep = try self.report();
        var out = std.Io.Writer.Allocating.init(allocator);
        defer out.deinit();
        const w = &out.writer;
        try w.print(
            "{{\n" ++
                "  \"schema\": \"qad_run_v1\",\n" ++
                "  \"ran\": {},\n" ++
                "  \"steps\": {d},\n" ++
                "  \"completed_steps\": {d},\n" ++
                "  \"adam_steps\": {d},\n" ++
                "  \"lr_scale\": {d},\n" ++
                "  \"first_kl\": {d},\n" ++
                "  \"last_kl\": {d},\n" ++
                "  \"skipped_loss\": {d},\n" ++
                "  \"skipped_grad\": {d},\n" ++
                "  \"rolled_back\": {d},\n" ++
                "  \"bitstream_checksum_before\": {d},\n" ++
                "  \"bitstream_checksum_after\": {d},\n" ++
                "  \"bitstream_hash_before\": {d},\n" ++
                "  \"bitstream_hash_after\": {d},\n" ++
                "  \"frozen_digest\": {d},\n" ++
                "  \"layer_count\": {d},\n" ++
                "  \"calibration_windows\": {d},\n" ++
                "  \"calibration_tokens\": {d},\n" ++
                "  \"bitstream_preserved\": {}\n" ++
                "}}\n",
            .{
                rep.ran,
                rep.steps,
                rep.completed_steps,
                rep.adam_steps,
                rep.lr_scale,
                rep.first_kl,
                rep.last_kl,
                rep.skipped_loss,
                rep.skipped_grad,
                rep.rolled_back,
                rep.bitstream_checksum_before,
                rep.bitstream_checksum_after,
                rep.bitstream_hash_before,
                rep.bitstream_hash_after,
                rep.frozen_digest,
                rep.layer_count,
                rep.calibration_windows,
                rep.calibration_tokens,
                rep.bitstream_preserved,
            },
        );
        return allocator.dupe(u8, out.written());
    }

    pub fn writeReportJson(
        self: *const Trainer,
        io: std.Io,
        allocator: std.mem.Allocator,
        path: []const u8,
    ) !void {
        const bytes = try self.reportJson(allocator);
        defer allocator.free(bytes);
        try writeBytesPath(io, path, bytes);
    }

    pub fn exportModel(self: *const Trainer, allocator: std.mem.Allocator) !ModelExport {
        try self.verifyInvariants();
        const layers = try allocator.alloc(LayerExport, self.model.layers.len);
        var built: usize = 0;
        errdefer {
            for (layers[0..built]) |*le| freeLayerExport(allocator, le);
            allocator.free(layers);
        }
        for (self.model.layers) |*layer| {
            layers[built] = try exportLayer(allocator, layer);
            built += 1;
        }
        return .{
            .allocator = allocator,
            .layers = layers,
            .bitstream_checksum = self.model.bitstreamChecksum(),
            .bitstream_hash = self.model.bitstreamHash(),
            .frozen_digest = computeFrozenDigest(self.model, self.freeze, self.cfg),
        };
    }

    // -----------------------------------------------------------------------
    // Resumable checkpoints
    // -----------------------------------------------------------------------

    pub fn saveCheckpoint(
        self: *const Trainer,
        io: std.Io,
        allocator: std.mem.Allocator,
        path: []const u8,
    ) !void {
        try self.verifyInvariants();
        const fp = try trainingFingerprint(self.model, self.calibration, self.cfg, self.freeze);
        var buf = std.ArrayList(u8).empty;
        defer buf.deinit(allocator);
        try buf.appendSlice(allocator, CHECKPOINT_MAGIC);
        try appendU32(&buf, allocator, CHECKPOINT_VERSION);
        try appendU64(&buf, allocator, fp);
        try appendU64(&buf, allocator, @intCast(self.train_step));
        try appendU64(&buf, allocator, self.adamw.step_index);
        try appendU64(&buf, allocator, @intCast(self.cfg.steps));
        try appendU64(&buf, allocator, @intCast(self.skipped_loss));
        try appendU64(&buf, allocator, @intCast(self.skipped_grad));
        try appendU64(&buf, allocator, @intCast(self.rolled_back));
        try appendF32(&buf, allocator, self.first_kl);
        try appendF32(&buf, allocator, self.last_kl);
        try appendI64(&buf, allocator, self.initial_bitstream_checksum);
        try appendU64(&buf, allocator, self.initial_bitstream_hash);
        try appendU64(&buf, allocator, self.initial_frozen_digest);
        try appendU32(&buf, allocator, @intCast(self.adamw.params.len));
        for (self.adamw.params, self.param_meta) |p, meta| {
            try appendU32(&buf, allocator, @intCast(meta.layer_index));
            try buf.append(allocator, @backingInt(meta.kind));
            try appendU32(&buf, allocator, @intCast(p.data.len));
            for (p.data) |v| try appendF32(&buf, allocator, v);
            for (p.exp_avg) |v| try appendF32(&buf, allocator, v);
            for (p.exp_avg_sq) |v| try appendF32(&buf, allocator, v);
        }

        const tmp_path = try std.fmt.allocPrint(allocator, "{s}.tmp", .{path});
        defer allocator.free(tmp_path);
        writeBytesPath(io, tmp_path, buf.items) catch |err| {
            deletePath(io, tmp_path) catch {};
            return err;
        };
        renamePath(io, tmp_path, path) catch |err| {
            deletePath(io, tmp_path) catch {};
            return err;
        };
    }

    pub fn loadCheckpoint(
        self: *Trainer,
        io: std.Io,
        allocator: std.mem.Allocator,
        path: []const u8,
    ) !void {
        try self.verifyInvariants();
        const bytes = try readBytesPath(io, allocator, path, MAX_CHECKPOINT_BYTES);
        defer allocator.free(bytes);
        var cursor = ByteCursor{ .bytes = bytes, .pos = 0 };

        const magic = try cursor.take(CHECKPOINT_MAGIC.len);
        if (!std.mem.eql(u8, magic, CHECKPOINT_MAGIC)) return error.InvalidCheckpoint;
        const version = try cursor.readU32();
        if (version != CHECKPOINT_VERSION) return error.UnsupportedCheckpointVersion;
        const stored_fp = try cursor.readU64();
        const expected_fp = try trainingFingerprint(self.model, self.calibration, self.cfg, self.freeze);
        if (stored_fp != expected_fp) return error.CheckpointMismatch;

        const stored_train_step = try cursor.readU64();
        if (stored_train_step > self.cfg.steps) return error.CheckpointMismatch;
        const stored_adam_step = try cursor.readU64();
        const stored_steps = try cursor.readU64();
        if (stored_steps != self.cfg.steps) return error.CheckpointMismatch;
        const stored_skipped_loss = try cursor.readU64();
        const stored_skipped_grad = try cursor.readU64();
        const stored_rolled_back = try cursor.readU64();
        if (stored_adam_step > stored_train_step or
            stored_skipped_loss > stored_train_step or
            stored_skipped_grad > stored_train_step or
            stored_rolled_back > stored_train_step)
        {
            return error.InvalidCheckpoint;
        }
        const stored_first_kl = try cursor.readF32();
        const stored_last_kl = try cursor.readF32();
        const stored_checksum = try cursor.readI64();
        const stored_hash = try cursor.readU64();
        const stored_frozen_digest = try cursor.readU64();
        const stored_param_count = try cursor.readU32();
        if (stored_param_count != self.adamw.params.len) return error.CheckpointMismatch;
        if (stored_checksum != self.initial_bitstream_checksum or
            stored_hash != self.initial_bitstream_hash or
            stored_frozen_digest != self.initial_frozen_digest)
        {
            return error.CheckpointMismatch;
        }
        if (!isFiniteF32(stored_first_kl) or !isFiniteF32(stored_last_kl)) {
            return error.InvalidCheckpoint;
        }

        // Stage parameter/optimizer state in snapshot buffers before committing
        // so malformed checkpoints cannot partially mutate the trainer.
        var pos: usize = 0;
        for (self.adamw.params, self.param_meta) |p, meta| {
            const layer_index = try cursor.readU32();
            const kind_byte = try cursor.readU8();
            const len = try cursor.readU32();
            if (layer_index != meta.layer_index or kind_byte != @backingInt(meta.kind) or
                len != p.data.len)
            {
                return error.CheckpointMismatch;
            }
            const n: usize = @intCast(len);
            if (pos + n > self.snap_data.len) return error.InvalidCheckpoint;
            for (0..n) |i| {
                const dv = try cursor.readF32();
                if (!isFiniteF32(dv)) return error.InvalidCheckpoint;
                self.snap_data[pos + i] = dv;
            }
            for (0..n) |i| {
                const mv = try cursor.readF32();
                if (!isFiniteF32(mv)) return error.InvalidCheckpoint;
                self.snap_m[pos + i] = mv;
            }
            for (0..n) |i| {
                const vv = try cursor.readF32();
                if (!isFiniteF32(vv) or vv < 0.0) return error.InvalidCheckpoint;
                self.snap_v[pos + i] = vv;
            }
            pos += n;
        }
        if (cursor.pos != cursor.bytes.len) return error.InvalidCheckpoint;
        if (pos != self.snap_data.len) return error.InvalidCheckpoint;

        var restore_pos: usize = 0;
        for (self.adamw.params) |p| {
            const n = p.data.len;
            @memcpy(p.data, self.snap_data[restore_pos .. restore_pos + n]);
            @memcpy(p.exp_avg, self.snap_m[restore_pos .. restore_pos + n]);
            @memcpy(p.exp_avg_sq, self.snap_v[restore_pos .. restore_pos + n]);
            restore_pos += n;
        }
        self.train_step = @intCast(stored_train_step);
        self.adamw.step_index = stored_adam_step;
        self.skipped_loss = @intCast(stored_skipped_loss);
        self.skipped_grad = @intCast(stored_skipped_grad);
        self.rolled_back = @intCast(stored_rolled_back);
        self.first_kl = stored_first_kl;
        self.last_kl = stored_last_kl;
        self.snap_adam_step = stored_adam_step;
        self.resetVisits();
        self.active_tokens = 0;
        try self.verifyInvariants();
    }
};

fn freeLayerExport(allocator: std.mem.Allocator, le: *LayerExport) void {
    allocator.free(le.codes);
    allocator.free(le.row_scale);
    allocator.free(le.scale_mult);
    allocator.free(le.effective_row_scale);
    if (le.lut) |lut| allocator.free(lut);
}

fn exportLayer(allocator: std.mem.Allocator, layer: *const Layer) !LayerExport {
    const cells = try mulSize(layer.rows, layer.cols);
    if (layer.codes.len != cells or layer.row_scale.len != layer.rows or layer.scale_mult.len != layer.rows) {
        return error.InvalidLayerShape;
    }
    const codes = try allocator.dupe(i8, layer.codes);
    errdefer allocator.free(codes);
    const row_scale = try allocator.dupe(f32, layer.row_scale);
    errdefer allocator.free(row_scale);
    const scale_mult = try allocator.dupe(f32, layer.scale_mult);
    errdefer allocator.free(scale_mult);
    const effective = try allocator.alloc(f32, layer.rows);
    errdefer allocator.free(effective);
    for (0..layer.rows) |r| effective[r] = layer.row_scale[r] * layer.scale_mult[r];
    const lut: ?[]f32 = if (layer.lut) |src| blk: {
        const copy = try allocator.dupe(f32, src);
        errdefer allocator.free(copy);
        break :blk copy;
    } else null;
    return .{
        .rows = layer.rows,
        .cols = layer.cols,
        .codes = codes,
        .row_scale = row_scale,
        .scale_mult = scale_mult,
        .effective_row_scale = effective,
        .lut = lut,
        .bitstream_checksum = layer.bitstreamChecksum(),
        .lut_lo = layer.lut_lo,
        .lut_hi = layer.lut_hi,
        .lut_trainable = layer.lut_trainable,
        .scale_trainable = layer.scale_trainable,
        .rot_in = layer.rot_in,
        .col_seed = layer.col_seed,
        .col_off = layer.col_off,
        .rfs_a = layer.rfs_a,
    };
}

// ---------------------------------------------------------------------------
// Training fingerprint, checkpoint encoding, path helpers
// ---------------------------------------------------------------------------

fn trainingFingerprint(
    model: *const Model,
    calibration: Calibration,
    cfg: RunConfig,
    freeze: FreezeRules,
) !u64 {
    var h = std.hash.Wyhash.init(0x7A11BEEF);
    mixU64(&h, cfg.seed);
    mixF64Bits(&h, cfg.target_bpw);
    mixF64Bits(&h, effectiveLrScale(cfg));
    mixU32(&h, @intCast(cfg.steps));
    mixF64Bits(&h, cfg.lr_cb);
    mixF32Bits(&h, cfg.adam_beta1);
    mixF32Bits(&h, cfg.adam_beta2);
    mixF32Bits(&h, cfg.adam_eps);
    mixF32Bits(&h, cfg.weight_decay);
    mixF32Bits(&h, cfg.clip_norm);
    mixF64Bits(&h, cfg.eta_min_frac);
    mixU8(&h, if (freeze.freeze_scales) 1 else 0);
    mixU8(&h, if (freeze.freeze_lut) 1 else 0);

    mixU32(&h, @intCast(model.layers.len));
    mixI64(&h, model.bitstreamChecksum());
    mixU64(&h, model.bitstreamHash());
    mixU64(&h, computeFrozenDigest(model, freeze, cfg));
    for (model.layers) |*layer| {
        mixU32(&h, @intCast(layer.rows));
        mixU32(&h, @intCast(layer.cols));
        mixU32(&h, @intCast(layer.rot_in));
        mixU32(&h, layer.col_seed);
        mixU32(&h, layer.col_off);
        mixF64Bits(&h, layer.rfs_a);
        mixF32Bits(&h, layer.lut_lo);
        mixF32Bits(&h, layer.lut_hi);
        mixU8(&h, if (layer.scale_trainable) 1 else 0);
        mixU8(&h, if (layer.lut_trainable) 1 else 0);
        mixU8(&h, if (layer.lut != null) 1 else 0);
    }

    mixU64(&h, calibration.seed);
    mixU32(&h, @intCast(calibration.seq_len));
    mixU32(&h, @intCast(calibration.vocab));
    mixU32(&h, @intCast(calibration.min_tokens));
    mixU64(&h, @intCast(calibration.tokens.len));
    var tok_h = std.hash.Wyhash.init(0x70B1);
    tok_h.update(std.mem.sliceAsBytes(calibration.tokens));
    mixU64(&h, tok_h.final());
    var teach_h = std.hash.Wyhash.init(0x7EAC);
    teach_h.update(std.mem.sliceAsBytes(calibration.teacher_logp));
    mixU64(&h, teach_h.final());
    return h.final();
}

fn appendU8(buf: *std.ArrayList(u8), allocator: std.mem.Allocator, v: u8) !void {
    try buf.append(allocator, v);
}

fn appendU32(buf: *std.ArrayList(u8), allocator: std.mem.Allocator, v: u32) !void {
    const b = [4]u8{
        @truncate(v),
        @truncate(v >> 8),
        @truncate(v >> 16),
        @truncate(v >> 24),
    };
    try buf.appendSlice(allocator, &b);
}

fn appendU64(buf: *std.ArrayList(u8), allocator: std.mem.Allocator, v: u64) !void {
    const b = [8]u8{
        @truncate(v),
        @truncate(v >> 8),
        @truncate(v >> 16),
        @truncate(v >> 24),
        @truncate(v >> 32),
        @truncate(v >> 40),
        @truncate(v >> 48),
        @truncate(v >> 56),
    };
    try buf.appendSlice(allocator, &b);
}

fn appendI64(buf: *std.ArrayList(u8), allocator: std.mem.Allocator, v: i64) !void {
    try appendU64(buf, allocator, @bitCast(v));
}

fn appendF32(buf: *std.ArrayList(u8), allocator: std.mem.Allocator, v: f32) !void {
    try appendU32(buf, allocator, @bitCast(v));
}

fn mixI64(h: *std.hash.Wyhash, v: i64) void {
    mixU64(h, @bitCast(v));
}

const ByteCursor = struct {
    bytes: []const u8,
    pos: usize,

    fn take(self: *ByteCursor, n: usize) ![]const u8 {
        if (self.pos > self.bytes.len or n > self.bytes.len - self.pos) {
            return error.InvalidCheckpoint;
        }
        const out = self.bytes[self.pos .. self.pos + n];
        self.pos += n;
        return out;
    }

    fn readU8(self: *ByteCursor) !u8 {
        const b = try self.take(1);
        return b[0];
    }

    fn readU32(self: *ByteCursor) !u32 {
        const b = try self.take(4);
        return @as(u32, b[0]) |
            (@as(u32, b[1]) << 8) |
            (@as(u32, b[2]) << 16) |
            (@as(u32, b[3]) << 24);
    }

    fn readU64(self: *ByteCursor) !u64 {
        const b = try self.take(8);
        var out: u64 = 0;
        for (0..8) |i| out |= (@as(u64, b[i]) << @intCast(i * 8));
        return out;
    }

    fn readI64(self: *ByteCursor) !i64 {
        return @bitCast(try self.readU64());
    }

    fn readF32(self: *ByteCursor) !f32 {
        return @bitCast(try self.readU32());
    }
};

fn writeBytesPath(io: std.Io, path: []const u8, bytes: []const u8) !void {
    const file = if (std.fs.path.isAbsolute(path))
        try std.Io.Dir.createFileAbsolute(io, path, .{})
    else
        try std.Io.Dir.cwd().createFile(io, path, .{});
    defer file.close(io);
    try file.writeStreamingAll(io, bytes);
}

fn readBytesPath(
    io: std.Io,
    allocator: std.mem.Allocator,
    path: []const u8,
    max_bytes: usize,
) ![]u8 {
    const file = if (std.fs.path.isAbsolute(path))
        try std.Io.Dir.openFileAbsolute(io, path, .{})
    else
        try std.Io.Dir.cwd().openFile(io, path, .{});
    defer file.close(io);
    var file_reader = file.reader(io, &.{});
    return file_reader.interface.allocRemaining(allocator, .limited(max_bytes)) catch |err| switch (err) {
        error.ReadFailed => return file_reader.err.?,
        error.OutOfMemory, error.StreamTooLong => |e| return e,
    };
}

fn deletePath(io: std.Io, path: []const u8) !void {
    if (std.fs.path.isAbsolute(path)) {
        try std.Io.Dir.deleteFileAbsolute(io, path);
    } else {
        try std.Io.Dir.cwd().deleteFile(io, path);
    }
}

fn renamePath(io: std.Io, old_path: []const u8, new_path: []const u8) !void {
    if (std.fs.path.isAbsolute(old_path) and std.fs.path.isAbsolute(new_path)) {
        try std.Io.Dir.renameAbsolute(old_path, new_path, io);
    } else {
        try std.Io.Dir.cwd().rename(old_path, std.Io.Dir.cwd(), new_path, io);
    }
}

// ---------------------------------------------------------------------------
// One-shot orchestration entry point
// ---------------------------------------------------------------------------

pub const RunOutcome = struct {
    report: RunReport,
    model_export: ModelExport,

    pub fn deinit(self: *RunOutcome) void {
        self.model_export.deinit();
        self.* = undefined;
    }
};

/// Construct trainer state, resume if configured, run all configured steps,
/// checkpoint/report if configured, and return the final report and export.
pub fn runQad(
    allocator: std.mem.Allocator,
    io: std.Io,
    model: *Model,
    engine: Engine,
    calibration: Calibration,
    cfg: RunConfig,
    freeze: FreezeRules,
) !RunOutcome {
    var trainer = try Trainer.init(allocator, model, engine, calibration, cfg, freeze);
    defer trainer.deinit();
    if (cfg.resume_path) |path| {
        try trainer.loadCheckpoint(io, allocator, path);
    }
    while (trainer.train_step < cfg.steps) {
        _ = try trainer.step();
        if (cfg.checkpoint_path) |cp| {
            if (cfg.checkpoint_every > 0 and trainer.train_step < cfg.steps and
                trainer.train_step % cfg.checkpoint_every == 0)
            {
                try trainer.saveCheckpoint(io, allocator, cp);
            }
        }
    }
    try trainer.verifyInvariants();
    if (cfg.checkpoint_path) |cp| {
        try trainer.saveCheckpoint(io, allocator, cp);
    }
    const rep = try trainer.report();
    if (cfg.report_path) |rp| {
        try trainer.writeReportJson(io, allocator, rp);
    }
    const exported = try trainer.exportModel(allocator);
    return .{ .report = rep, .model_export = exported };
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

const testing = std.testing;

const TEST_DIM: usize = 6;
const TEST_VOCAB: usize = 8;
const TEST_MAX_TOKENS: usize = 16;

const TinyEngineCtx = struct {
    embed: [TEST_VOCAB * TEST_DIM]f32,
    x_in: [TEST_MAX_TOKENS * TEST_DIM]f32 = undefined,
    h0: [TEST_MAX_TOKENS * TEST_DIM]f32 = undefined,
    act: [TEST_MAX_TOKENS * TEST_DIM]f32 = undefined,
    grad_h1: [TEST_MAX_TOKENS * TEST_DIM]f32 = undefined,
    grad_h0: [TEST_MAX_TOKENS * TEST_DIM]f32 = undefined,
    forward_layer_calls: usize = 0,
    backward_layer_calls: usize = 0,
    skip_forward_layer: ?usize = null,
    skip_backward_layer: ?usize = null,
    nan_logits: bool = false,

    fn init() TinyEngineCtx {
        var ctx = TinyEngineCtx{
            .embed = undefined,
        };
        for (0..TEST_VOCAB) |v| {
            for (0..TEST_DIM) |d| {
                const raw: i32 = @intCast((v * 5 + d * 3 + 2) % 11);
                ctx.embed[v * TEST_DIM + d] = (@as(f32, @floatFromInt(raw)) - 5.0) * 0.15;
            }
        }
        return ctx;
    }
};

fn tinyForward(
    ctx_opaque: *anyopaque,
    token_ids: []const u32,
    tokens: usize,
    logits_out: []f32,
    vocab: usize,
    ops: LayerOps,
) anyerror!void {
    const ctx: *TinyEngineCtx = @ptrCast(@alignCast(ctx_opaque));
    if (vocab != TEST_VOCAB) return error.TestVocabMismatch;
    if (tokens == 0 or tokens > TEST_MAX_TOKENS) return error.TestTokenCount;
    if (token_ids.len != tokens or logits_out.len != tokens * vocab) return error.TestShape;
    if (ops.layer_count != 2) return error.TestLayerCount;
    for (0..tokens) |t| {
        const id: usize = @intCast(token_ids[t]);
        if (id >= TEST_VOCAB) return error.TestTokenId;
        @memcpy(ctx.x_in[t * TEST_DIM ..][0..TEST_DIM], ctx.embed[id * TEST_DIM ..][0..TEST_DIM]);
    }
    if (ctx.skip_forward_layer != @as(?usize, 0)) {
        try ops.forwardFn(
            ops.ctx,
            0,
            ctx.x_in[0 .. tokens * TEST_DIM],
            tokens,
            TEST_DIM,
            ctx.h0[0 .. tokens * TEST_DIM],
            TEST_DIM,
        );
        ctx.forward_layer_calls += 1;
    }
    for (0..tokens * TEST_DIM) |i| ctx.act[i] = std.math.tanh(ctx.h0[i]);
    if (ctx.skip_forward_layer != @as(?usize, 1)) {
        try ops.forwardFn(
            ops.ctx,
            1,
            ctx.act[0 .. tokens * TEST_DIM],
            tokens,
            TEST_DIM,
            logits_out,
            vocab,
        );
        ctx.forward_layer_calls += 1;
    }
    if (ctx.nan_logits) logits_out[0] = std.math.nan(f32);
}

fn tinyBackwardChained(
    ctx_opaque: *anyopaque,
    token_ids: []const u32,
    tokens: usize,
    grad_logits: []const f32,
    vocab: usize,
    ops: LayerOps,
) anyerror!void {
    const ctx: *TinyEngineCtx = @ptrCast(@alignCast(ctx_opaque));
    if (vocab != TEST_VOCAB) return error.TestVocabMismatch;
    if (tokens == 0 or tokens > TEST_MAX_TOKENS) return error.TestTokenCount;
    if (token_ids.len != tokens or grad_logits.len != tokens * vocab) return error.TestShape;
    if (ops.layer_count != 2) return error.TestLayerCount;
    if (ctx.skip_backward_layer != @as(?usize, 1)) {
        try ops.backwardFn(
            ops.ctx,
            1,
            grad_logits,
            tokens,
            vocab,
            ctx.grad_h1[0 .. tokens * TEST_DIM],
        );
        ctx.backward_layer_calls += 1;
    }
    for (0..tokens * TEST_DIM) |i| {
        ctx.grad_h1[i] *= 1.0 - ctx.act[i] * ctx.act[i];
    }
    if (ctx.skip_backward_layer != @as(?usize, 0)) {
        try ops.backwardFn(
            ops.ctx,
            0,
            ctx.grad_h1[0 .. tokens * TEST_DIM],
            tokens,
            TEST_DIM,
            ctx.grad_h0[0 .. tokens * TEST_DIM],
        );
        ctx.backward_layer_calls += 1;
    }
}

const TinyModelBacking = struct {
    codes0: []i8,
    row_scale0: []f32,
    lut0: []f32,
    scale_mult0: []f32,
    codes1: []i8,
    row_scale1: []f32,
    scale_mult1: []f32,

    fn init(allocator: std.mem.Allocator) !TinyModelBacking {
        var b = TinyModelBacking{
            .codes0 = &.{},
            .row_scale0 = &.{},
            .lut0 = &.{},
            .scale_mult0 = &.{},
            .codes1 = &.{},
            .row_scale1 = &.{},
            .scale_mult1 = &.{},
        };
        errdefer b.deinit(allocator);
        b.codes0 = try allocator.alloc(i8, TEST_DIM * TEST_DIM);
        for (0..TEST_DIM * TEST_DIM) |i| b.codes0[i] = @intCast(i % 16);
        b.row_scale0 = try allocator.alloc(f32, TEST_DIM);
        @memset(b.row_scale0, 1.0);
        b.lut0 = try allocator.alloc(f32, LUT_SIZE);
        for (0..LUT_SIZE) |i| {
            const fi: f64 = @floatFromInt(i);
            b.lut0[i] = @floatCast(@sin(fi * 0.37) * 0.6 + 0.1);
        }
        b.scale_mult0 = try allocator.alloc(f32, TEST_DIM);
        @memset(b.scale_mult0, 1.0);
        b.codes1 = try allocator.alloc(i8, TEST_VOCAB * TEST_DIM);
        for (0..TEST_VOCAB) |r| {
            for (0..TEST_DIM) |c| {
                const raw: i32 = @intCast((r * 7 + c * 5 + 3) % 25);
                b.codes1[r * TEST_DIM + c] = @intCast(raw - 12);
            }
        }
        b.row_scale1 = try allocator.alloc(f32, TEST_VOCAB);
        @memset(b.row_scale1, 0.12);
        b.scale_mult1 = try allocator.alloc(f32, TEST_VOCAB);
        @memset(b.scale_mult1, 1.0);
        return b;
    }

    fn deinit(self: *TinyModelBacking, allocator: std.mem.Allocator) void {
        if (self.codes0.len != 0) allocator.free(self.codes0);
        if (self.row_scale0.len != 0) allocator.free(self.row_scale0);
        if (self.lut0.len != 0) allocator.free(self.lut0);
        if (self.scale_mult0.len != 0) allocator.free(self.scale_mult0);
        if (self.codes1.len != 0) allocator.free(self.codes1);
        if (self.row_scale1.len != 0) allocator.free(self.row_scale1);
        if (self.scale_mult1.len != 0) allocator.free(self.scale_mult1);
        self.* = undefined;
    }

    fn specs(self: *const TinyModelBacking) [2]LayerLoadSpec {
        return .{
            .{
                .rows = TEST_DIM,
                .cols = TEST_DIM,
                .codes = self.codes0,
                .row_scale = self.row_scale0,
                .scale_mult = self.scale_mult0,
                .lut = self.lut0,
                .lut_trainable = true,
                .scale_trainable = true,
                .rot_in = 0,
            },
            .{
                .rows = TEST_VOCAB,
                .cols = TEST_DIM,
                .codes = self.codes1,
                .row_scale = self.row_scale1,
                .scale_mult = self.scale_mult1,
                .lut = null,
                .scale_trainable = true,
            },
        };
    }
};

const TinyHookCtx = struct {
    specs: [2]LayerLoadSpec,
    calls: usize = 0,
    fail_at: ?usize = null,

    fn loadLayer(ctx_opaque: *anyopaque, index: usize) anyerror!LayerLoadSpec {
        const ctx: *TinyHookCtx = @ptrCast(@alignCast(ctx_opaque));
        if (ctx.fail_at) |f| {
            if (f == index) return error.TestHookFailure;
        }
        if (index >= ctx.specs.len) return error.TestHookIndex;
        ctx.calls += 1;
        return ctx.specs[index];
    }
};

fn tinyAfterBuild(ctx_opaque: *anyopaque, model: *const Model) anyerror!void {
    _ = ctx_opaque;
    if (model.layers.len != 2) return error.TestHookLayerCount;
}

fn tinyModel(allocator: std.mem.Allocator, via_hooks: bool) !Model {
    var backing = try TinyModelBacking.init(allocator);
    defer backing.deinit(allocator);
    const specs = backing.specs();
    if (!via_hooks) return Model.initWithSpecs(allocator, &specs);
    var hook_ctx = TinyHookCtx{ .specs = specs };
    return Model.fromHooks(allocator, .{
        .ctx = &hook_ctx,
        .layer_count = 2,
        .loadLayer = TinyHookCtx.loadLayer,
        .afterBuild = tinyAfterBuild,
    });
}

fn tinyTeacherLogp(
    allocator: std.mem.Allocator,
    tokens: []const u32,
    vocab: usize,
) ![]f32 {
    const n = tokens.len * vocab;
    const logits = try allocator.alloc(f32, n);
    defer allocator.free(logits);
    for (tokens, 0..) |id, t| {
        const idf: f32 = @floatFromInt(id);
        for (0..vocab) |j| {
            const jf: f32 = @floatFromInt(j);
            logits[t * vocab + j] = @sin(idf * 0.7 + jf * 0.9) + 0.3 * @cos(idf * 1.3 - jf * 0.5);
        }
    }
    const logp = try allocator.alloc(f32, n);
    errdefer allocator.free(logp);
    var graph = qe.Graph.init(allocator);
    defer graph.deinit();
    const logits_leaf = try graph.leafF32(logits, &[_]usize{ tokens.len, vocab }, false);
    const logp_node = try graph.logSoftmaxClamped(logits_leaf, QAD_LOG_SOFTMAX_CLAMP_MIN);
    const logp_data = try graph.outputF32(logp_node);
    if (logp_data.len != n) return error.TestTeacherShape;
    @memcpy(logp, logp_data);
    return logp;
}

fn compareFloatBits(a: f32, b: f32) bool {
    return @as(u32, @bitCast(a)) == @as(u32, @bitCast(b));
}

fn compareModelsBitEqual(a: *const Model, b: *const Model) !void {
    try testing.expectEqual(a.layers.len, b.layers.len);
    for (a.layers, b.layers) |*la, *lb| {
        try testing.expectEqual(la.rows, lb.rows);
        try testing.expectEqual(la.cols, lb.cols);
        try testing.expectEqualSlices(i8, la.codes, lb.codes);
        try testing.expectEqualSlices(f32, la.row_scale, lb.row_scale);
        for (la.scale_mult, lb.scale_mult) |x, y| {
            try testing.expect(compareFloatBits(x, y));
        }
        if (la.lut != null or lb.lut != null) {
            try testing.expect(la.lut != null and lb.lut != null);
            for (la.lut.?, lb.lut.?) |x, y| {
                try testing.expect(compareFloatBits(x, y));
            }
        }
    }
}

fn testTokens() [12]u32 {
    return .{ 0, 1, 2, 3, 4, 5, 6, 7, 2, 4, 1, 3 };
}

test "rfs-act and rotation preserve transpose and quantize activations" {
    const x_orig = [_]f32{ 0.2, -1.5, 3.0, 0.25, -0.5, 0.75, -2.0, 1.25 };
    var u = x_orig;
    var v = [_]f32{ 1.0, -2.0, 0.5, 0.25, -0.75, 1.5, -0.5, 2.0 };
    var u_rot = u;
    var v_back = v;
    try rotateActivationInPlace(&u_rot, 2, 4, 17, 128, 4);
    try rotateActivationBackwardInPlace(&v_back, 2, 4, 17, 128, 4);
    var dot_rot: f64 = 0.0;
    var dot_orig: f64 = 0.0;
    for (u_rot, v) |a, b| dot_rot += @as(f64, a) * @as(f64, b);
    for (u, v_back) |a, b| dot_orig += @as(f64, a) * @as(f64, b);
    try testing.expectApproxEqAbs(dot_rot, dot_orig, 1e-5);
    _ = &u;
    _ = &v;

    var out_q: [8]f32 = undefined;
    var out_g: [8]f32 = undefined;
    try rfsActPertokForward(&x_orig, 2, 4, QAD_RFS_A, &out_q, &out_g);
    try testing.expect(isFiniteSlice(&out_q));
    try testing.expect(isFiniteSlice(&out_g));
    // Quantized values are multiples of per-row dx = amax / 127.
    try testing.expectApproxEqAbs(out_q[2], 3.0, 1e-5);
    // A non-representable activation value is actually quantized.
    try testing.expect(!compareFloatBits(out_q[0], x_orig[0]));
    try testing.expectApproxEqAbs(out_q[0], 8.0 * (3.0 / 127.0), 1e-6);
    var grad_out = [_]f32{ 1.0, -2.0, 0.5, 0.25, 0.75, -1.5, 2.0, -0.25 };
    var grad_in: [8]f32 = undefined;
    try rfsActPertokBackward(&grad_out, &out_g, &grad_in);
    for (grad_out, out_g, grad_in) |g, s, o| try testing.expect(compareFloatBits(o, g * s));
}

test "calibration validation fails explicitly for empty and short data" {
    const tokens = testTokens();
    const teacher = try tinyTeacherLogp(testing.allocator, &tokens, TEST_VOCAB);
    defer testing.allocator.free(teacher);
    const cal = Calibration{
        .tokens = &tokens,
        .teacher_logp = teacher,
        .vocab = TEST_VOCAB,
        .seq_len = 4,
    };
    try testing.expectEqual(@as(usize, 3), try validateCalibration(cal));
    try testing.expectError(error.EmptyCalibration, validateCalibration(.{
        .tokens = &.{},
        .teacher_logp = teacher,
        .vocab = TEST_VOCAB,
        .seq_len = 4,
    }));
    try testing.expectError(error.CalibrationTooShort, validateCalibration(.{
        .tokens = tokens[0..3],
        .teacher_logp = teacher[0 .. 3 * TEST_VOCAB],
        .vocab = TEST_VOCAB,
        .seq_len = 4,
    }));
    try testing.expectError(error.CalibrationTooShort, validateCalibration(.{
        .tokens = &tokens,
        .teacher_logp = teacher,
        .vocab = TEST_VOCAB,
        .seq_len = 4,
        .min_tokens = 16,
    }));
    try testing.expectError(error.InvalidCalibrationShape, validateCalibration(.{
        .tokens = &tokens,
        .teacher_logp = teacher[0..5],
        .vocab = TEST_VOCAB,
        .seq_len = 4,
    }));

    var model = try tinyModel(testing.allocator, true);
    defer model.deinit();
    var engine_ctx = TinyEngineCtx.init();
    const engine = Engine{ .ctx = &engine_ctx, .forwardFn = tinyForward, .backwardFn = tinyBackwardChained };
    try testing.expectError(error.EmptyCalibration, Trainer.init(testing.allocator, &model, engine, .{
        .tokens = &.{},
        .teacher_logp = teacher,
        .vocab = TEST_VOCAB,
        .seq_len = 4,
    }, .{ .steps = 1 }, .{}));
    try testing.expectError(error.CalibrationTooShort, Trainer.init(testing.allocator, &model, engine, .{
        .tokens = tokens[0..3],
        .teacher_logp = teacher[0 .. 3 * TEST_VOCAB],
        .vocab = TEST_VOCAB,
        .seq_len = 4,
    }, .{ .steps = 1 }, .{}));
}

test "tiny two-layer model reduces KL and preserves bitstream checksum" {
    const allocator = testing.allocator;
    const tokens = testTokens();
    const teacher = try tinyTeacherLogp(allocator, &tokens, TEST_VOCAB);
    defer allocator.free(teacher);
    const cal = Calibration{
        .tokens = &tokens,
        .teacher_logp = teacher,
        .vocab = TEST_VOCAB,
        .seq_len = 4,
        .min_tokens = 8,
        .seed = 0,
    };

    var model = try tinyModel(allocator, true);
    defer model.deinit();
    const checksum_before = model.bitstreamChecksum();
    const hash_before = model.bitstreamHash();

    var engine_ctx = TinyEngineCtx.init();
    const engine = Engine{ .ctx = &engine_ctx, .forwardFn = tinyForward, .backwardFn = tinyBackwardChained };
    const steps = 24;
    const cfg = RunConfig{
        .target_bpw = 2.5,
        .steps = steps,
        .lr_scale = 0.05,
        .lr_cb = 0.05,
        .seed = 0,
    };

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir_len = try tmp.dir.realPath(testing.io, &path_buf);
    const report_path = try std.fmt.allocPrint(allocator, "{s}/report.json", .{path_buf[0..dir_len]});
    defer allocator.free(report_path);
    var cfg_with_report = cfg;
    cfg_with_report.report_path = report_path;

    var outcome = try runQad(allocator, testing.io, &model, engine, cal, cfg_with_report, .{});
    defer outcome.deinit();

    try testing.expect(outcome.report.ran);
    try testing.expectEqual(steps, outcome.report.completed_steps);
    try testing.expectEqual(@as(usize, 0), outcome.report.skipped_loss);
    try testing.expectEqual(@as(usize, 0), outcome.report.skipped_grad);
    try testing.expectEqual(@as(usize, 0), outcome.report.rolled_back);
    try testing.expect(outcome.report.last_kl < outcome.report.first_kl);
    try testing.expect(outcome.report.bitstream_preserved);
    try testing.expectEqual(checksum_before, outcome.report.bitstream_checksum_after);
    try testing.expectEqual(hash_before, outcome.report.bitstream_hash_after);
    try testing.expectEqual(checksum_before, outcome.model_export.bitstream_checksum);
    try testing.expectEqual(@as(usize, 2), outcome.model_export.layerCount());
    try testing.expectEqual(steps * 2, engine_ctx.forward_layer_calls);
    try testing.expectEqual(steps * 2, engine_ctx.backward_layer_calls);

    try model.verifyBitstream();
    try testing.expectEqual(checksum_before, model.bitstreamChecksum());
    try testing.expectEqual(hash_before, model.bitstreamHash());

    // Weight parameters actually moved (scale and LUT), and activations were
    // quantized inside each layer's forward path.
    var any_scale_changed = false;
    var any_lut_changed = false;
    for (model.layers) |*layer| {
        for (layer.scale_mult) |v| {
            if (!compareFloatBits(v, 1.0)) any_scale_changed = true;
        }
    }
    // Check layer0 LUT changed relative to deterministic initial formula.
    if (model.layers[0].lut) |lut| {
        for (lut, 0..) |v, i| {
            const fi: f64 = @floatFromInt(i);
            const init_v: f32 = @floatCast(@sin(fi * 0.37) * 0.6 + 0.1);
            if (!compareFloatBits(v, init_v)) any_lut_changed = true;
        }
    }
    try testing.expect(any_scale_changed);
    try testing.expect(any_lut_changed);

    const report_bytes = try readBytesPath(testing.io, allocator, report_path, 1 << 20);
    defer allocator.free(report_bytes);
    try testing.expect(std.mem.indexOf(u8, report_bytes, "\"bitstream_preserved\": true") != null);
    try testing.expect(std.mem.indexOf(u8, report_bytes, "\"completed_steps\": 24") != null);
    try testing.expect(std.mem.indexOf(u8, report_bytes, "\"layer_count\": 2") != null);
    var parsed = try std.json.parseFromSlice(std.json.Value, allocator, report_bytes, .{});
    defer parsed.deinit();
    const report_obj = parsed.value.object;
    try testing.expectEqual(true, report_obj.get("bitstream_preserved").?.bool);
    try testing.expectEqual(@as(i64, 24), report_obj.get("completed_steps").?.integer);
    try testing.expectEqual(@as(i64, 2), report_obj.get("layer_count").?.integer);
    try testing.expect(report_obj.get("last_kl") != null);
    try testing.expect(report_obj.get("first_kl") != null);
}

test "resume from checkpoint yields identical next-step state" {
    const allocator = testing.allocator;
    const tokens = testTokens();
    const teacher = try tinyTeacherLogp(allocator, &tokens, TEST_VOCAB);
    defer allocator.free(teacher);
    const cal = Calibration{
        .tokens = &tokens,
        .teacher_logp = teacher,
        .vocab = TEST_VOCAB,
        .seq_len = 4,
        .min_tokens = 8,
        .seed = 0,
    };
    const cfg = RunConfig{
        .target_bpw = 2.5,
        .steps = 12,
        .lr_scale = 0.04,
        .lr_cb = 0.04,
        .seed = 3,
    };
    const freeze = FreezeRules{};

    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir_len = try tmp.dir.realPath(testing.io, &path_buf);
    const ckpt_path = try std.fmt.allocPrint(allocator, "{s}/qad.ckpt", .{path_buf[0..dir_len]});
    defer allocator.free(ckpt_path);

    // Run A: k steps, save checkpoint, then take one more step.
    var model_a = try tinyModel(allocator, true);
    defer model_a.deinit();
    var ctx_a = TinyEngineCtx.init();
    var trainer_a = try Trainer.init(
        allocator,
        &model_a,
        .{ .ctx = &ctx_a, .forwardFn = tinyForward, .backwardFn = tinyBackwardChained },
        cal,
        cfg,
        freeze,
    );
    defer trainer_a.deinit();
    const k = 5;
    for (0..k) |_| {
        const r = try trainer_a.step();
        try testing.expect(r.updated);
    }
    try trainer_a.saveCheckpoint(testing.io, allocator, ckpt_path);
    const next_a = try trainer_a.step();
    try testing.expect(next_a.updated);
    try testing.expectEqual(k + 1, trainer_a.completedSteps());

    // Run B: fresh model/trainer, load checkpoint, take the identical next step.
    var model_b = try tinyModel(allocator, true);
    defer model_b.deinit();
    var ctx_b = TinyEngineCtx.init();
    var trainer_b = try Trainer.init(
        allocator,
        &model_b,
        .{ .ctx = &ctx_b, .forwardFn = tinyForward, .backwardFn = tinyBackwardChained },
        cal,
        cfg,
        freeze,
    );
    defer trainer_b.deinit();
    try trainer_b.loadCheckpoint(testing.io, allocator, ckpt_path);
    try testing.expectEqual(@as(usize, k), trainer_b.completedSteps());
    try testing.expectEqual(trainer_a.adamSteps() - 1, trainer_b.adamSteps());
    const next_b = try trainer_b.step();
    try testing.expect(next_b.updated);
    try testing.expectEqual(next_a.step, next_b.step);
    try testing.expectEqual(next_a.window_index, next_b.window_index);
    try testing.expect(compareFloatBits(next_a.loss, next_b.loss));
    try testing.expect(compareFloatBits(next_a.grad_norm, next_b.grad_norm));
    try testing.expectEqual(next_a.adam_step, next_b.adam_step);
    try testing.expectEqual(trainer_a.completedSteps(), trainer_b.completedSteps());
    try testing.expectEqual(trainer_a.skipped_loss, trainer_b.skipped_loss);
    try testing.expectEqual(trainer_a.skipped_grad, trainer_b.skipped_grad);
    try testing.expectEqual(trainer_a.rolled_back, trainer_b.rolled_back);
    try testing.expect(compareFloatBits(trainer_a.first_kl, trainer_b.first_kl));
    try testing.expect(compareFloatBits(trainer_a.last_kl, trainer_b.last_kl));
    try compareModelsBitEqual(&model_a, &model_b);

    const rep_a = try trainer_a.report();
    const rep_b = try trainer_b.report();
    try testing.expectEqual(rep_a.bitstream_checksum_after, rep_b.bitstream_checksum_after);
    try testing.expectEqual(rep_a.bitstream_hash_after, rep_b.bitstream_hash_after);
    try testing.expectEqual(rep_a.frozen_digest, rep_b.frozen_digest);

    // A checkpoint cannot be loaded into a trainer with a different schedule.
    var model_c = try tinyModel(allocator, true);
    defer model_c.deinit();
    var ctx_c = TinyEngineCtx.init();
    var bad_cfg = cfg;
    bad_cfg.steps = 11;
    var trainer_c = try Trainer.init(
        allocator,
        &model_c,
        .{ .ctx = &ctx_c, .forwardFn = tinyForward, .backwardFn = tinyBackwardChained },
        cal,
        bad_cfg,
        freeze,
    );
    defer trainer_c.deinit();
    try testing.expectError(error.CheckpointMismatch, trainer_c.loadCheckpoint(testing.io, allocator, ckpt_path));
}

test "freeze rules, skipped layers and bitstream invariance are enforced" {
    const allocator = testing.allocator;
    const tokens = testTokens();
    const teacher = try tinyTeacherLogp(allocator, &tokens, TEST_VOCAB);
    defer allocator.free(teacher);
    const cal = Calibration{
        .tokens = &tokens,
        .teacher_logp = teacher,
        .vocab = TEST_VOCAB,
        .seq_len = 4,
    };
    const cfg = RunConfig{
        .target_bpw = 2.5,
        .steps = 3,
        .lr_scale = 0.05,
        .lr_cb = 0.05,
        .seed = 0,
    };
    const eps = 1e-6;

    // freeze_lut: LUT bits unchanged, scales update.
    {
        var model = try tinyModel(allocator, false);
        defer model.deinit();
        const initial_lut = try allocator.dupe(f32, model.layers[0].lut.?);
        defer allocator.free(initial_lut);
        const initial_scale = try allocator.dupe(f32, model.layers[1].scale_mult);
        defer allocator.free(initial_scale);
        var ctx = TinyEngineCtx.init();
        var trainer = try Trainer.init(
            allocator,
            &model,
            .{ .ctx = &ctx, .forwardFn = tinyForward, .backwardFn = tinyBackwardChained },
            cal,
            cfg,
            .{ .freeze_lut = true },
        );
        defer trainer.deinit();
        try trainer.runToCompletion();
        for (initial_lut, model.layers[0].lut.?) |a, b| try testing.expect(compareFloatBits(a, b));
        var changed = false;
        for (initial_scale, model.layers[1].scale_mult) |a, b| {
            if (!compareFloatBits(a, b)) changed = true;
        }
        try testing.expect(changed);
    }

    // freeze_scales: scale bits unchanged, LUT updates.
    {
        var model = try tinyModel(allocator, true);
        defer model.deinit();
        const initial_scale = try allocator.dupe(f32, model.layers[0].scale_mult);
        defer allocator.free(initial_scale);
        const initial_lut = try allocator.dupe(f32, model.layers[0].lut.?);
        defer allocator.free(initial_lut);
        var ctx = TinyEngineCtx.init();
        var trainer = try Trainer.init(
            allocator,
            &model,
            .{ .ctx = &ctx, .forwardFn = tinyForward, .backwardFn = tinyBackwardChained },
            cal,
            cfg,
            .{ .freeze_scales = true },
        );
        defer trainer.deinit();
        try trainer.runToCompletion();
        for (initial_scale, model.layers[0].scale_mult) |a, b| try testing.expect(compareFloatBits(a, b));
        var changed = false;
        for (initial_lut, model.layers[0].lut.?) |a, b| {
            if (!compareFloatBits(a, b)) changed = true;
        }
        try testing.expect(changed);
    }

    // lr_cb == 0 effectively freezes LUT.
    {
        var model = try tinyModel(allocator, true);
        defer model.deinit();
        const initial_lut = try allocator.dupe(f32, model.layers[0].lut.?);
        defer allocator.free(initial_lut);
        var ctx = TinyEngineCtx.init();
        var zero_cb_cfg = cfg;
        zero_cb_cfg.lr_cb = 0.0;
        var trainer = try Trainer.init(
            allocator,
            &model,
            .{ .ctx = &ctx, .forwardFn = tinyForward, .backwardFn = tinyBackwardChained },
            cal,
            zero_cb_cfg,
            .{},
        );
        defer trainer.deinit();
        try trainer.runToCompletion();
        for (initial_lut, model.layers[0].lut.?) |a, b| try testing.expect(compareFloatBits(a, b));
    }

    // All-frozen models cannot train and fail explicitly.
    {
        var model = try tinyModel(allocator, true);
        defer model.deinit();
        var ctx = TinyEngineCtx.init();
        try testing.expectError(error.NoTrainableParameters, Trainer.init(
            allocator,
            &model,
            .{ .ctx = &ctx, .forwardFn = tinyForward, .backwardFn = tinyBackwardChained },
            cal,
            cfg,
            .{ .freeze_scales = true, .freeze_lut = true },
        ));
    }

    // Construction hook failure propagates and releases all loaded layers.
    {
        var backing = try TinyModelBacking.init(allocator);
        defer backing.deinit(allocator);
        var hook_ctx = TinyHookCtx{ .specs = backing.specs(), .fail_at = 1 };
        try testing.expectError(error.TestHookFailure, Model.fromHooks(allocator, .{
            .ctx = &hook_ctx,
            .layer_count = 2,
            .loadLayer = TinyHookCtx.loadLayer,
        }));
        try testing.expectEqual(@as(usize, 1), hook_ctx.calls);
    }

    // Engine skipping a layer fails explicitly.
    {
        var model = try tinyModel(allocator, true);
        defer model.deinit();
        var ctx = TinyEngineCtx.init();
        ctx.skip_forward_layer = 1;
        var trainer = try Trainer.init(
            allocator,
            &model,
            .{ .ctx = &ctx, .forwardFn = tinyForward, .backwardFn = tinyBackwardChained },
            cal,
            cfg,
            .{},
        );
        defer trainer.deinit();
        try testing.expectError(error.LayerSkipped, trainer.step());
        try testing.expectEqual(@as(usize, 0), trainer.completedSteps());
    }
    {
        var model = try tinyModel(allocator, true);
        defer model.deinit();
        var ctx = TinyEngineCtx.init();
        ctx.skip_backward_layer = 0;
        var trainer = try Trainer.init(
            allocator,
            &model,
            .{ .ctx = &ctx, .forwardFn = tinyForward, .backwardFn = tinyBackwardChained },
            cal,
            cfg,
            .{},
        );
        defer trainer.deinit();
        try testing.expectError(error.LayerSkipped, trainer.step());
    }

    // Mutating frozen bitstream or frozen LUT is detected.
    {
        var model = try tinyModel(allocator, true);
        defer model.deinit();
        var ctx = TinyEngineCtx.init();
        var trainer = try Trainer.init(
            allocator,
            &model,
            .{ .ctx = &ctx, .forwardFn = tinyForward, .backwardFn = tinyBackwardChained },
            cal,
            cfg,
            .{},
        );
        defer trainer.deinit();
        model.layers[0].codes[0] = model.layers[0].codes[0] +% 1;
        try testing.expectError(error.BitstreamInvarianceViolated, trainer.step());
    }
    {
        var model = try tinyModel(allocator, true);
        defer model.deinit();
        var ctx = TinyEngineCtx.init();
        var trainer = try Trainer.init(
            allocator,
            &model,
            .{ .ctx = &ctx, .forwardFn = tinyForward, .backwardFn = tinyBackwardChained },
            cal,
            cfg,
            .{ .freeze_lut = true },
        );
        defer trainer.deinit();
        model.layers[0].lut.?[0] += eps;
        try testing.expectError(error.FrozenParameterViolation, trainer.step());
    }
}

test "non-finite loss is skipped without corrupting state" {
    const allocator = testing.allocator;
    const tokens = testTokens();
    const teacher = try tinyTeacherLogp(allocator, &tokens, TEST_VOCAB);
    defer allocator.free(teacher);
    const cal = Calibration{
        .tokens = &tokens,
        .teacher_logp = teacher,
        .vocab = TEST_VOCAB,
        .seq_len = 4,
    };
    var model = try tinyModel(allocator, true);
    defer model.deinit();
    const initial_codes = try allocator.dupe(i8, model.layers[0].codes);
    defer allocator.free(initial_codes);
    var ctx = TinyEngineCtx.init();
    var trainer = try Trainer.init(
        allocator,
        &model,
        .{ .ctx = &ctx, .forwardFn = tinyForward, .backwardFn = tinyBackwardChained },
        cal,
        .{ .steps = 2, .lr_scale = 0.05, .lr_cb = 0.05 },
        .{},
    );
    defer trainer.deinit();
    ctx.nan_logits = true;
    const skip = try trainer.step();
    try testing.expect(!skip.updated);
    try testing.expect(skip.skipped_loss);
    try testing.expectEqual(@as(u64, 0), trainer.adamSteps());
    ctx.nan_logits = false;
    const ok = try trainer.step();
    try testing.expect(ok.updated);
    try testing.expectEqual(@as(u64, 1), trainer.adamSteps());
    try model.verifyBitstream();
    try testing.expectEqualSlices(i8, initial_codes, model.layers[0].codes);
}
