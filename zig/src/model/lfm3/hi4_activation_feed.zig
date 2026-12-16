// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the hix2 project
//! Real LFM3 activation capture for HI4 calibration.
//!
//! This is the calibration side of the LFM3 text backbone: it loads a real HF
//! LFM3 checkpoint (config + safetensors), tokenizes the calibration corpus with
//! the checkpoint tokenizer, runs the LFM3 forward over the calibration token
//! windows, and emits each linear projection's input activations under its
//! canonical layer key (`layers.<i>.<projection>`). The quantizer feeds those
//! rows into `hi4_calib` per-layer Hessians / GPTQ / act-order / group-QAD and
//! `hi4_act_qad` activation-QAD.
//!
//! No synthetic or random activations are produced here: every emission is the
//! exact input of a projection computed from checkpoint weights and real
//! calibration token ids. Width mismatches and missing/mis-shaped weights are
//! explicit errors.

const std = @import("std");
const Allocator = std.mem.Allocator;
const sfp = @import("safetensors_portable");
const tokenizer = @import("tokenizer");

pub const LayerKind = enum { conv, full_attention, sliding_attention };

pub const ModelConfig = struct {
    vocab_size: usize,
    hidden_size: usize,
    num_layers: usize,
    intermediate_size: usize,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    head_dim: usize,
    conv_ksize: usize,
    sliding_window: usize,
    eps: f32,
    full_rope_angles: usize,
    sliding_rope_angles: usize,
    full_rope_theta: f32,
    sliding_rope_theta: f32,
    use_sandwich_norm: bool,
    tie_word_embeddings: bool,
    layer_kinds: []LayerKind,

    pub fn deinit(self: *ModelConfig, allocator: Allocator) void {
        allocator.free(self.layer_kinds);
        self.* = undefined;
    }
};

fn jsonInt(obj: std.json.ObjectMap, key: []const u8) ?i64 {
    const v = obj.get(key) orelse return null;
    return switch (v) {
        .integer => |i| i,
        .float => |f| @intFromFloat(f),
        else => null,
    };
}

fn jsonFloat(obj: std.json.ObjectMap, key: []const u8) ?f64 {
    const v = obj.get(key) orelse return null;
    return switch (v) {
        .integer => |i| @floatFromInt(i),
        .float => |f| f,
        else => null,
    };
}

fn jsonBool(obj: std.json.ObjectMap, key: []const u8) ?bool {
    const v = obj.get(key) orelse return null;
    return switch (v) {
        .bool => |b| b,
        else => null,
    };
}

fn jsonString(obj: std.json.ObjectMap, key: []const u8) ?[]const u8 {
    const v = obj.get(key) orelse return null;
    return switch (v) {
        .string => |s| s,
        else => null,
    };
}

fn jsonObject(obj: std.json.ObjectMap, key: []const u8) ?std.json.ObjectMap {
    const v = obj.get(key) orelse return null;
    return switch (v) {
        .object => |o| o,
        else => null,
    };
}

fn ropeAnglesFromFactor(factor: f64, head_dim: usize) !usize {
    if (!std.math.isFinite(factor) or factor < 0.0 or factor > 1.0) {
        return error.InvalidRopeConfig;
    }
    const scaled_f = factor * @as(f64, @floatFromInt(head_dim));
    const scaled: usize = @intFromFloat(scaled_f);
    const pairs = try std.math.divTrunc(usize, scaled, 2);
    if (pairs > head_dim / 2) return error.InvalidRopeConfig;
    return pairs;
}

pub fn parseConfig(allocator: Allocator, json_bytes: []const u8) !ModelConfig {
    const parsed = try std.json.parseFromSlice(std.json.Value, allocator, json_bytes, .{});
    defer parsed.deinit();
    const root = switch (parsed.value) {
        .object => |o| o,
        else => return error.InvalidModelConfig,
    };

    const model_type = jsonString(root, "model_type") orelse return error.InvalidModelConfig;
    if (!std.mem.eql(u8, model_type, "lfm3") and !std.mem.eql(u8, model_type, "lfm3_omni")) {
        return error.UnsupportedLfm3ModelType;
    }

    var src = root;
    if (jsonObject(root, "text_config")) |text_obj| {
        if (jsonInt(root, "hidden_size") == null) src = text_obj;
    }

    const vocab_i = jsonInt(src, "vocab_size") orelse jsonInt(root, "vocab_size") orelse return error.InvalidModelConfig;
    const hidden_i = jsonInt(src, "hidden_size") orelse return error.InvalidModelConfig;
    const layers_i = jsonInt(src, "num_hidden_layers") orelse return error.InvalidModelConfig;
    const inter_i = jsonInt(src, "intermediate_size") orelse return error.InvalidModelConfig;
    const n_q_i = jsonInt(src, "num_attention_heads") orelse return error.InvalidModelConfig;
    const n_kv_i = jsonInt(src, "num_key_value_heads") orelse return error.InvalidModelConfig;
    const hd_i = jsonInt(src, "head_dim") orelse return error.InvalidModelConfig;
    if (vocab_i <= 0 or hidden_i <= 0 or layers_i <= 0 or inter_i <= 0 or
        n_q_i <= 0 or n_kv_i <= 0 or hd_i <= 0)
    {
        return error.InvalidModelConfig;
    }
    const vocab_size: usize = @intCast(vocab_i);
    const hidden: usize = @intCast(hidden_i);
    const num_layers: usize = @intCast(layers_i);
    const inter: usize = @intCast(inter_i);
    const n_q: usize = @intCast(n_q_i);
    const n_kv: usize = @intCast(n_kv_i);
    const head_dim: usize = @intCast(hd_i);
    if (hidden != n_q * head_dim) return error.UnsupportedHiddenGeometry;
    if (n_q % n_kv != 0) return error.InvalidModelConfig;
    if (head_dim == 0 or (head_dim & 1) != 0) return error.InvalidModelConfig;

    const conv_k_i = jsonInt(src, "conv_L_cache") orelse jsonInt(root, "conv_L_cache") orelse 7;
    const sliding_i = jsonInt(src, "sliding_window") orelse jsonInt(root, "sliding_window") orelse 256;
    if (conv_k_i < 2 or sliding_i <= 0) return error.InvalidModelConfig;
    const eps_f = jsonFloat(src, "norm_eps") orelse jsonFloat(root, "norm_eps") orelse 1e-5;
    if (!std.math.isFinite(eps_f) or eps_f <= 0.0) return error.InvalidModelConfig;

    const layer_arr = switch (src.get("layer_types") orelse root.get("layer_types") orelse return error.InvalidModelConfig) {
        .array => |a| a,
        else => return error.InvalidModelConfig,
    };
    if (layer_arr.items.len != num_layers) return error.InvalidModelConfig;
    const kinds = try allocator.alloc(LayerKind, num_layers);
    errdefer allocator.free(kinds);
    for (layer_arr.items, 0..) |item, i| {
        const name = switch (item) {
            .string => |s| s,
            else => return error.InvalidModelConfig,
        };
        kinds[i] = if (std.mem.eql(u8, name, "conv"))
            .conv
        else if (std.mem.eql(u8, name, "full_attention"))
            .full_attention
        else if (std.mem.eql(u8, name, "sliding_attention"))
            .sliding_attention
        else
            return error.UnsupportedLfm3LayerType;
    }

    var full_theta: f64 = 1.0e6;
    var full_factor: f64 = 0.5;
    var sliding_theta: f64 = 10_000.0;
    var sliding_factor: f64 = 1.0;
    const rope_obj = jsonObject(src, "rope_parameters") orelse jsonObject(root, "rope_parameters");
    if (rope_obj) |rp| {
        if (jsonObject(rp, "full_attention")) |fo| {
            if (jsonFloat(fo, "rope_theta")) |v| full_theta = v;
            if (jsonFloat(fo, "partial_rotary_factor")) |v| full_factor = v;
        }
        if (jsonObject(rp, "sliding_attention")) |so| {
            if (jsonFloat(so, "rope_theta")) |v| sliding_theta = v;
            if (jsonFloat(so, "partial_rotary_factor")) |v| sliding_factor = v;
        }
    }
    if (!std.math.isFinite(full_theta) or full_theta <= 0.0 or
        !std.math.isFinite(sliding_theta) or sliding_theta <= 0.0)
    {
        return error.InvalidRopeConfig;
    }

    return .{
        .vocab_size = vocab_size,
        .hidden_size = hidden,
        .num_layers = num_layers,
        .intermediate_size = inter,
        .num_attention_heads = n_q,
        .num_key_value_heads = n_kv,
        .head_dim = head_dim,
        .conv_ksize = @intCast(conv_k_i),
        .sliding_window = @intCast(sliding_i),
        .eps = @floatCast(eps_f),
        .full_rope_angles = try ropeAnglesFromFactor(full_factor, head_dim),
        .sliding_rope_angles = try ropeAnglesFromFactor(sliding_factor, head_dim),
        .full_rope_theta = @floatCast(full_theta),
        .sliding_rope_theta = @floatCast(sliding_theta),
        .use_sandwich_norm = jsonBool(src, "use_sandwich_norm") orelse jsonBool(root, "use_sandwich_norm") orelse true,
        .tie_word_embeddings = jsonBool(src, "tie_word_embeddings") orelse jsonBool(root, "tie_word_embeddings") orelse true,
        .layer_kinds = kinds,
    };
}

// ---------------------------------------------------------------------------
// Layer key canonicalization and real activation collection
// ---------------------------------------------------------------------------

/// Canonical activation key for a checkpoint tensor name:
/// `model.layers.0.self_attn.q_proj.weight` and
/// `model.language_model.layers.0.self_attn.q_proj.weight` both map to
/// `layers.0.self_attn.q_proj`.
pub fn canonicalLayerKey(name: []const u8) []const u8 {
    var s = name;
    if (std.mem.endsWith(u8, s, ".weight")) s = s[0 .. s.len - ".weight".len];
    if (std.mem.startsWith(u8, s, "model.language_model.")) {
        s = s["model.language_model.".len..];
    } else if (std.mem.startsWith(u8, s, "model.")) {
        s = s["model.".len..];
    } else if (std.mem.startsWith(u8, s, "language_model.")) {
        s = s["language_model.".len..];
    }
    return s;
}

pub const ActivationHandler = struct {
    ctx: *anyopaque,
    func: *const fn (
        ctx: *anyopaque,
        layer_key: []const u8,
        cols: usize,
        rows: usize,
        data: []const f32,
    ) anyerror!void,

    pub fn emit(
        self: ActivationHandler,
        layer_key: []const u8,
        cols: usize,
        rows: usize,
        data: []const f32,
    ) !void {
        try self.func(self.ctx, layer_key, cols, rows, data);
    }
};

const MAX_SAMPLE_ROWS: usize = 32;

const HessianAccum = struct {
    cols: usize,
    sum: []f64,
    row_f64: []f64,
    n: usize = 0,

    fn init(allocator: Allocator, cols: usize) !HessianAccum {
        const tri_elems = std.math.mul(usize, cols, cols + 1) catch return error.InvalidHessianShape;
        const elems = tri_elems / 2;
        const sum = try allocator.alloc(f64, elems);
        errdefer allocator.free(sum);
        @memset(sum, 0.0);
        const row_f64 = try allocator.alloc(f64, cols);
        return .{ .cols = cols, .sum = sum, .row_f64 = row_f64 };
    }

    fn deinit(self: *HessianAccum, allocator: Allocator) void {
        if (self.sum.len != 0) allocator.free(self.sum);
        if (self.row_f64.len != 0) allocator.free(self.row_f64);
        self.* = undefined;
    }

    fn updateF32(self: *HessianAccum, data: []const f32, rows: usize) !void {
        const need = std.math.mul(usize, rows, self.cols) catch return error.InvalidShape;
        if (data.len != need) return error.InvalidShape;
        const V = @Vector(4, f64);
        const K = self.cols;
        for (0..rows) |r| {
            const x = data[r * K ..][0..K];
            for (0..K) |i| self.row_f64[i] = @floatCast(x[i]);
            var off: usize = 0;
            for (0..K) |i| {
                const xi = self.row_f64[i];
                if (xi != 0.0) {
                    const xv_slice = self.row_f64[i..K];
                    const xi_v: V = @splat(xi);
                    var d: usize = 0;
                    const len = K - i;
                    while (d + 4 <= len) : (d += 4) {
                        const xv: V = xv_slice[d..][0..4].*;
                        const sv: V = self.sum[off + d ..][0..4].*;
                        self.sum[off + d ..][0..4].* = @mulAdd(V, xv, xi_v, sv);
                    }
                    while (d < len) : (d += 1) {
                        self.sum[off + d] += xi * xv_slice[d];
                    }
                }
                off += K - i;
            }
        }
        self.n += rows;
    }

    fn meanInto(self: *const HessianAccum, out: []f64) !void {
        const K = self.cols;
        if (out.len != K * K) return error.InvalidShape;
        const inv: f64 = 1.0 / @as(f64, @floatFromInt(@max(self.n, 1)));
        var off: usize = 0;
        for (0..K) |i| {
            const len = K - i;
            for (0..len) |d| {
                const v = self.sum[off + d] * inv;
                const j = i + d;
                out[i * K + j] = v;
                if (j != i) out[j * K + i] = v;
            }
            off += len;
        }
    }

    fn traceAndFrobSq(self: *const HessianAccum) struct { trace: f64, frob_sq: f64 } {
        if (self.n == 0) return .{ .trace = 0.0, .frob_sq = 0.0 };
        const inv: f64 = 1.0 / @as(f64, @floatFromInt(self.n));
        var trace: f64 = 0.0;
        var frob_sq: f64 = 0.0;
        const K = self.cols;
        var off: usize = 0;
        for (0..K) |i| {
            const len = K - i;
            const diag = self.sum[off] * inv;
            trace += diag;
            frob_sq += diag * diag;
            var d: usize = 1;
            while (d < len) : (d += 1) {
                const v = self.sum[off + d] * inv;
                frob_sq += 2.0 * v * v;
            }
            off += len;
        }
        return .{ .trace = trace, .frob_sq = frob_sq };
    }
};

const LayerAccum = struct {
    cols: usize,
    stats: HessianAccum,
    sample: []f32 = &.{},
    sample_rows: usize = 0,
    total_rows: usize = 0,

    fn deinit(self: *LayerAccum, allocator: Allocator) void {
        self.stats.deinit(allocator);
        if (self.sample.len != 0) allocator.free(self.sample);
        self.* = undefined;
    }
};

pub const LayerSummary = struct {
    cols: usize,
    samples: usize,
    trace: f64,
    mean_diag: f64,
    frobenius: f64,
};

pub const ActivationSample = struct {
    cols: usize,
    rows: usize,
    data: []const f32,
};

/// Collects per-layer activation Hessians and a bounded real-activation sample
/// for activation-QAD. Only layers explicitly registered via `expectLayer` are
/// accumulated; every expected layer must be observed with the exact width and
/// a nonzero Hessian before `validate` succeeds.
pub const ActivationCollector = struct {
    allocator: Allocator,
    expected: std.StringHashMapUnmanaged(usize) = .empty,
    accum: std.StringHashMapUnmanaged(LayerAccum) = .empty,

    pub fn init(allocator: Allocator) ActivationCollector {
        return .{ .allocator = allocator };
    }

    pub fn deinit(self: *ActivationCollector) void {
        var eit = self.expected.iterator();
        while (eit.next()) |entry| {
            self.allocator.free(entry.key_ptr.*);
        }
        self.expected.deinit(self.allocator);

        var ait = self.accum.iterator();
        while (ait.next()) |entry| {
            self.allocator.free(entry.key_ptr.*);
            entry.value_ptr.deinit(self.allocator);
        }
        self.accum.deinit(self.allocator);
        self.* = undefined;
    }

    pub fn expectLayer(self: *ActivationCollector, name_or_key: []const u8, cols: usize) !void {
        if (cols == 0) return error.InvalidActivationWidth;
        const key = canonicalLayerKey(name_or_key);
        if (key.len == 0) return error.InvalidLayerName;
        if (self.expected.get(key)) |existing| {
            if (existing != cols) return error.Hi4ActivationWidthMismatch;
            return;
        }
        const key_dup = try self.allocator.dupe(u8, key);
        errdefer self.allocator.free(key_dup);
        try self.expected.put(self.allocator, key_dup, cols);
    }

    pub fn expectedCount(self: *const ActivationCollector) usize {
        return self.expected.count();
    }

    pub fn capturedCount(self: *const ActivationCollector) usize {
        return self.accum.count();
    }

    pub fn handler(self: *ActivationCollector) ActivationHandler {
        return .{ .ctx = @ptrCast(self), .func = &onActivationCb };
    }

    fn onActivationCb(
        ctx: *anyopaque,
        layer_key: []const u8,
        cols: usize,
        rows: usize,
        data: []const f32,
    ) anyerror!void {
        const self: *ActivationCollector = @ptrCast(@alignCast(ctx));
        return self.observe(layer_key, cols, rows, data);
    }

    pub fn observe(
        self: *ActivationCollector,
        layer_key: []const u8,
        cols: usize,
        rows: usize,
        data: []const f32,
    ) !void {
        const expected_cols = self.expected.get(layer_key) orelse return;
        if (expected_cols != cols) return error.Hi4ActivationWidthMismatch;
        if (rows == 0) return error.EmptyCalibrationActivations;
        const need = std.math.mul(usize, rows, cols) catch return error.InvalidActivationShape;
        if (data.len != need) return error.InvalidActivationShape;
        for (data) |v| {
            if (!std.math.isFinite(v)) return error.NonFiniteCalibrationActivations;
        }

        if (self.accum.getPtr(layer_key)) |entry| {
            if (entry.cols != cols) return error.Hi4ActivationWidthMismatch;
            try entry.stats.updateF32(data, rows);
            self.appendSample(entry, data, rows);
            entry.total_rows += rows;
            return;
        }

        const key_dup = try self.allocator.dupe(u8, layer_key);
        errdefer self.allocator.free(key_dup);
        var stats = try HessianAccum.init(self.allocator, cols);
        errdefer stats.deinit(self.allocator);
        try stats.updateF32(data, rows);
        const sample_cap = @min(MAX_SAMPLE_ROWS, rows) * cols;
        const sample_buf = try self.allocator.alloc(f32, sample_cap);
        errdefer self.allocator.free(sample_buf);
        const copy_rows = @min(MAX_SAMPLE_ROWS, rows);
        @memcpy(sample_buf[0 .. copy_rows * cols], data[0 .. copy_rows * cols]);
        try self.accum.put(self.allocator, key_dup, .{
            .cols = cols,
            .stats = stats,
            .sample = sample_buf,
            .sample_rows = copy_rows,
            .total_rows = rows,
        });
    }

    fn appendSample(self: *ActivationCollector, entry: *LayerAccum, data: []const f32, rows: usize) void {
        _ = self;
        if (entry.sample_rows >= MAX_SAMPLE_ROWS) return;
        const copy_rows = @min(MAX_SAMPLE_ROWS - entry.sample_rows, rows);
        const dst_off = entry.sample_rows * entry.cols;
        const n = copy_rows * entry.cols;
        @memcpy(entry.sample[dst_off .. dst_off + n], data[0..n]);
        entry.sample_rows += copy_rows;
    }

    pub fn validate(self: *const ActivationCollector) !void {
        var it = self.expected.iterator();
        while (it.next()) |entry| {
            const key = entry.key_ptr.*;
            const cols = entry.value_ptr.*;
            const acc = self.accum.getPtr(key) orelse return error.Hi4MissingLayerActivation;
            if (acc.cols != cols) return error.Hi4ActivationWidthMismatch;
            if (acc.total_rows == 0 or acc.stats.n == 0) return error.EmptyCalibrationActivations;
            if (acc.sample_rows == 0) return error.EmptyCalibrationActivations;
            const tf = acc.stats.traceAndFrobSq();
            if (!std.math.isFinite(tf.trace) or !std.math.isFinite(tf.frob_sq)) {
                return error.InvalidCalibrationHessian;
            }
            if (!(tf.trace > 0.0) or !(tf.frob_sq > 0.0)) {
                return error.Hi4ZeroLayerHessian;
            }
        }
    }

    pub fn meanHessianAlloc(self: *const ActivationCollector, allocator: Allocator, name_or_key: []const u8) ![]f64 {
        const key = canonicalLayerKey(name_or_key);
        const acc = self.accum.getPtr(key) orelse return error.Hi4MissingLayerActivation;
        const elems = std.math.mul(usize, acc.cols, acc.cols) catch return error.InvalidHessianShape;
        const out = try allocator.alloc(f64, elems);
        errdefer allocator.free(out);
        try acc.stats.meanInto(out);
        return out;
    }

    pub fn summary(self: *const ActivationCollector, name_or_key: []const u8) !LayerSummary {
        const key = canonicalLayerKey(name_or_key);
        const acc = self.accum.getPtr(key) orelse return error.Hi4MissingLayerActivation;
        const cols = acc.cols;
        const tf = acc.stats.traceAndFrobSq();
        if (!std.math.isFinite(tf.trace) or !std.math.isFinite(tf.frob_sq)) {
            return error.InvalidCalibrationHessian;
        }
        return .{
            .cols = cols,
            .samples = acc.total_rows,
            .trace = tf.trace,
            .mean_diag = tf.trace / @as(f64, @floatFromInt(cols)),
            .frobenius = @sqrt(tf.frob_sq),
        };
    }

    pub fn sample(self: *const ActivationCollector, name_or_key: []const u8) !ActivationSample {
        const key = canonicalLayerKey(name_or_key);
        const acc = self.accum.getPtr(key) orelse return error.Hi4MissingLayerActivation;
        if (acc.sample_rows == 0) return error.EmptyCalibrationActivations;
        return .{
            .cols = acc.cols,
            .rows = acc.sample_rows,
            .data = acc.sample[0 .. acc.sample_rows * acc.cols],
        };
    }
};

// ---------------------------------------------------------------------------
// Portable weight store over one or more safetensors shards
// ---------------------------------------------------------------------------

const TensorLoc = struct { file_idx: usize, tensor_idx: usize };

const WeightStore = struct {
    allocator: Allocator,
    files: std.ArrayList(sfp.SafetensorsFile) = .empty,
    locs: std.StringHashMapUnmanaged(TensorLoc) = .empty,

    fn deinit(self: *WeightStore) void {
        self.locs.deinit(self.allocator);
        for (self.files.items) |*f| f.deinit();
        self.files.deinit(self.allocator);
        self.* = undefined;
    }

    fn addFile(self: *WeightStore, io: std.Io, path: []const u8) !void {
        var sf = try sfp.SafetensorsFile.open(self.allocator, io, path);
        errdefer sf.deinit();
        const file_idx = self.files.items.len;
        try self.files.ensureUnusedCapacity(self.allocator, 1);
        for (sf.tensors, 0..) |*tm, tensor_idx| {
            const gop = try self.locs.getOrPut(self.allocator, tm.name);
            if (gop.found_existing) return error.DuplicateTensorName;
            gop.value_ptr.* = .{ .file_idx = file_idx, .tensor_idx = tensor_idx };
        }
        self.files.appendAssumeCapacity(sf);
    }

    fn has(self: *const WeightStore, name: []const u8) bool {
        return self.locs.contains(name);
    }

    fn loc(self: *const WeightStore, name: []const u8) !TensorLoc {
        return self.locs.get(name) orelse error.MissingLfm3Weight;
    }

    fn tensorMeta(self: *const WeightStore, name: []const u8) !*const sfp.TensorMeta {
        const l = try self.loc(name);
        return &self.files.items[l.file_idx].tensors[l.tensor_idx];
    }

    fn raw(self: *const WeightStore, name: []const u8) ![]const u8 {
        const l = try self.loc(name);
        const file = &self.files.items[l.file_idx];
        const meta = &file.tensors[l.tensor_idx];
        return file.data(meta);
    }

    fn loadMatrix(self: *const WeightStore, allocator: Allocator, name: []const u8, rows: usize, cols: usize) ![]f32 {
        const meta = try self.tensorMeta(name);
        if (meta.ndim != 2 or meta.shape[0] != rows or meta.shape[1] != cols) {
            return error.Lfm3WeightShapeMismatch;
        }
        return decodeF32(allocator, try self.raw(name), meta.dtype, rows * cols);
    }

    fn loadVector(self: *const WeightStore, allocator: Allocator, name: []const u8, n: usize) ![]f32 {
        const meta = try self.tensorMeta(name);
        if (meta.numel() != n) return error.Lfm3WeightShapeMismatch;
        return decodeF32(allocator, try self.raw(name), meta.dtype, n);
    }

    fn loadFlat(self: *const WeightStore, allocator: Allocator, name: []const u8, n: usize) ![]f32 {
        const meta = try self.tensorMeta(name);
        if (meta.numel() != n) return error.Lfm3WeightShapeMismatch;
        return decodeF32(allocator, try self.raw(name), meta.dtype, n);
    }

    fn decodeRow(self: *const WeightStore, name: []const u8, row: usize, cols: usize, out: []f32) !void {
        const l = try self.loc(name);
        const file = &self.files.items[l.file_idx];
        const meta = &file.tensors[l.tensor_idx];
        if (meta.ndim != 2 or meta.shape[1] != cols) return error.Lfm3WeightShapeMismatch;
        if (row >= meta.shape[0]) return error.InvalidTokenId;
        if (out.len != cols) return error.InvalidShape;
        const raw_bytes = file.data(meta);
        switch (meta.dtype) {
            .f32 => {
                const off = row * cols;
                for (0..cols) |i| {
                    out[i] = @bitCast(std.mem.readInt(u32, raw_bytes[(off + i) * 4 ..][0..4], .little));
                }
            },
            .f16 => {
                const off = row * cols;
                for (0..cols) |i| {
                    const bits = std.mem.readInt(u16, raw_bytes[(off + i) * 2 ..][0..2], .little);
                    const h: f16 = @bitCast(bits);
                    out[i] = @floatCast(h);
                }
            },
            .bf16 => {
                const off = row * cols;
                for (0..cols) |i| {
                    const bits: u32 = @as(u32, std.mem.readInt(u16, raw_bytes[(off + i) * 2 ..][0..2], .little)) << 16;
                    out[i] = @bitCast(bits);
                }
            },
            .f64 => {
                const off = row * cols;
                for (0..cols) |i| {
                    const bits = std.mem.readInt(u64, raw_bytes[(off + i) * 8 ..][0..8], .little);
                    const d: f64 = @bitCast(bits);
                    out[i] = @floatCast(d);
                }
            },
            else => return error.UnsupportedTensorDType,
        }
    }
};

fn decodeF32(allocator: Allocator, raw_bytes: []const u8, dtype: sfp.DType, n: usize) ![]f32 {
    const out = try allocator.alloc(f32, n);
    errdefer allocator.free(out);
    switch (dtype) {
        .f32 => {
            if (raw_bytes.len != n * 4) return error.InvalidSafetensors;
            for (0..n) |i| {
                out[i] = @bitCast(std.mem.readInt(u32, raw_bytes[i * 4 ..][0..4], .little));
            }
        },
        .f16 => {
            if (raw_bytes.len != n * 2) return error.InvalidSafetensors;
            for (0..n) |i| {
                const bits = std.mem.readInt(u16, raw_bytes[i * 2 ..][0..2], .little);
                const h: f16 = @bitCast(bits);
                out[i] = @floatCast(h);
            }
        },
        .bf16 => {
            if (raw_bytes.len != n * 2) return error.InvalidSafetensors;
            for (0..n) |i| {
                const bits: u32 = @as(u32, std.mem.readInt(u16, raw_bytes[i * 2 ..][0..2], .little)) << 16;
                out[i] = @bitCast(bits);
            }
        },
        .f64 => {
            if (raw_bytes.len != n * 8) return error.InvalidSafetensors;
            for (0..n) |i| {
                const bits = std.mem.readInt(u64, raw_bytes[i * 8 ..][0..8], .little);
                const d: f64 = @bitCast(bits);
                out[i] = @floatCast(d);
            }
        },
        else => return error.UnsupportedTensorDType,
    }
    return out;
}

fn pathJoin(allocator: Allocator, a: []const u8, b: []const u8) ![]u8 {
    if (a.len == 0) return allocator.dupe(u8, b);
    if (std.mem.eql(u8, a, "/")) return std.fmt.allocPrint(allocator, "/{s}", .{b});
    return std.fmt.allocPrint(allocator, "{s}/{s}", .{ a, b });
}

fn readFileAlloc(io: std.Io, allocator: Allocator, path: []const u8, limit: usize) ![]u8 {
    return std.Io.Dir.cwd().readFileAlloc(io, path, allocator, .limited(limit));
}

fn fileExists(io: std.Io, path: []const u8) bool {
    const f = if (std.fs.path.isAbsolute(path))
        std.Io.Dir.openFileAbsolute(io, path, .{}) catch return false
    else
        std.Io.Dir.cwd().openFile(io, path, .{}) catch return false;
    f.close(io);
    return true;
}

fn openStoreFromDir(allocator: Allocator, io: std.Io, dir: []const u8) !WeightStore {
    var store = WeightStore{ .allocator = allocator };
    errdefer store.deinit();
    const idx_path = try pathJoin(allocator, dir, "model.safetensors.index.json");
    defer allocator.free(idx_path);
    if (fileExists(io, idx_path)) {
        const idx_bytes = try readFileAlloc(io, allocator, idx_path, 256 * 1024 * 1024);
        defer allocator.free(idx_bytes);
        const parsed = try std.json.parseFromSlice(std.json.Value, allocator, idx_bytes, .{});
        defer parsed.deinit();
        const root = switch (parsed.value) {
            .object => |o| o,
            else => return error.InvalidSafetensorsIndex,
        };
        const wm = jsonObject(root, "weight_map") orelse return error.InvalidSafetensorsIndex;
        var shard_names = std.ArrayList([]const u8).empty;
        defer shard_names.deinit(allocator);
        var seen = std.StringHashMap(void).init(allocator);
        defer seen.deinit();
        var it = wm.iterator();
        while (it.next()) |entry| {
            const shard = switch (entry.value_ptr.*) {
                .string => |s| s,
                else => return error.InvalidSafetensorsIndex,
            };
            if (shard.len == 0 or std.mem.indexOf(u8, shard, "..") != null) {
                return error.InvalidSafetensorsIndex;
            }
            if (seen.contains(shard)) continue;
            try seen.put(shard, {});
            try shard_names.append(allocator, shard);
        }
        if (shard_names.items.len == 0) return error.InvalidSafetensorsIndex;
        std.mem.sort([]const u8, shard_names.items, {}, struct {
            fn lt(_: void, a: []const u8, b: []const u8) bool {
                return std.mem.order(u8, a, b) == .lt;
            }
        }.lt);
        for (shard_names.items) |shard| {
            const shard_path = try pathJoin(allocator, dir, shard);
            defer allocator.free(shard_path);
            try store.addFile(io, shard_path);
        }
    } else {
        const st_path = try pathJoin(allocator, dir, "model.safetensors");
        defer allocator.free(st_path);
        try store.addFile(io, st_path);
    }
    return store;
}

fn openStoreFromFile(allocator: Allocator, io: std.Io, path: []const u8) !WeightStore {
    var store = WeightStore{ .allocator = allocator };
    errdefer store.deinit();
    try store.addFile(io, path);
    return store;
}

// ---------------------------------------------------------------------------
// Loaded LFM3 weights
// ---------------------------------------------------------------------------

const ConvWeights = struct {
    in_proj: []f32 = &.{},
    conv_w: []f32 = &.{},
    out_proj: []f32 = &.{},

    fn deinit(self: *ConvWeights, allocator: Allocator) void {
        if (self.in_proj.len != 0) allocator.free(self.in_proj);
        if (self.conv_w.len != 0) allocator.free(self.conv_w);
        if (self.out_proj.len != 0) allocator.free(self.out_proj);
        self.* = undefined;
    }
};

const AttnWeights = struct {
    q_proj: []f32 = &.{},
    k_proj: []f32 = &.{},
    v_proj: []f32 = &.{},
    gate_proj: []f32 = &.{},
    o_proj: []f32 = &.{},
    q_norm: []f32 = &.{},
    k_norm: []f32 = &.{},

    fn deinit(self: *AttnWeights, allocator: Allocator) void {
        if (self.q_proj.len != 0) allocator.free(self.q_proj);
        if (self.k_proj.len != 0) allocator.free(self.k_proj);
        if (self.v_proj.len != 0) allocator.free(self.v_proj);
        if (self.gate_proj.len != 0) allocator.free(self.gate_proj);
        if (self.o_proj.len != 0) allocator.free(self.o_proj);
        if (self.q_norm.len != 0) allocator.free(self.q_norm);
        if (self.k_norm.len != 0) allocator.free(self.k_norm);
        self.* = undefined;
    }
};

const LayerWeights = struct {
    op_norm: []f32 = &.{},
    post_op_norm: []f32 = &.{},
    ffn_norm: []f32 = &.{},
    post_ffn_norm: []f32 = &.{},
    conv: ?ConvWeights = null,
    attn: ?AttnWeights = null,
    w1: []f32 = &.{},
    w2: []f32 = &.{},
    w3: []f32 = &.{},

    fn deinit(self: *LayerWeights, allocator: Allocator) void {
        if (self.op_norm.len != 0) allocator.free(self.op_norm);
        if (self.post_op_norm.len != 0) allocator.free(self.post_op_norm);
        if (self.ffn_norm.len != 0) allocator.free(self.ffn_norm);
        if (self.post_ffn_norm.len != 0) allocator.free(self.post_ffn_norm);
        if (self.conv) |*c| c.deinit(allocator);
        if (self.attn) |*a| a.deinit(allocator);
        if (self.w1.len != 0) allocator.free(self.w1);
        if (self.w2.len != 0) allocator.free(self.w2);
        if (self.w3.len != 0) allocator.free(self.w3);
        self.* = .{};
    }
};

pub const Model = struct {
    allocator: Allocator,
    cfg: ModelConfig,
    store: WeightStore,
    base_prefix: []u8,
    layer_prefix: []u8,
    embed_name: []u8,
    tokenizer_path: []u8,
    layers: []LayerWeights,

    pub fn deinit(self: *Model) void {
        for (self.layers) |*layer| layer.deinit(self.allocator);
        self.allocator.free(self.layers);
        self.store.deinit();
        self.allocator.free(self.base_prefix);
        self.allocator.free(self.layer_prefix);
        self.allocator.free(self.embed_name);
        self.allocator.free(self.tokenizer_path);
        self.cfg.deinit(self.allocator);
        self.* = undefined;
    }

    fn loadLayerWeights(self: *Model, layer_idx: usize) !void {
        const cfg = &self.cfg;
        const hidden = cfg.hidden_size;
        const inter = cfg.intermediate_size;
        const head_dim = cfg.head_dim;
        const q_dim = cfg.num_attention_heads * head_dim;
        const kv_dim = cfg.num_key_value_heads * head_dim;
        const kind = cfg.layer_kinds[layer_idx];
        const layer: *LayerWeights = &self.layers[layer_idx];
        layer.* = .{};

        var name_buf: [256]u8 = undefined;
        const name = struct {
            fn make(buf: []u8, prefix: []const u8, idx: usize, suffix: []const u8) ![]const u8 {
                return std.fmt.bufPrint(buf, "{s}{d}.{s}", .{ prefix, idx, suffix });
            }
        }.make;

        layer.op_norm = try self.store.loadVector(self.allocator, try name(&name_buf, self.layer_prefix, layer_idx, "operator_norm.weight"), hidden);
        if (cfg.use_sandwich_norm) {
            layer.post_op_norm = try self.store.loadVector(self.allocator, try name(&name_buf, self.layer_prefix, layer_idx, "post_operator_norm.weight"), hidden);
        }
        layer.ffn_norm = try self.store.loadVector(self.allocator, try name(&name_buf, self.layer_prefix, layer_idx, "ffn_norm.weight"), hidden);
        if (cfg.use_sandwich_norm) {
            layer.post_ffn_norm = try self.store.loadVector(self.allocator, try name(&name_buf, self.layer_prefix, layer_idx, "post_ffn_norm.weight"), hidden);
        }

        layer.w1 = try self.store.loadMatrix(self.allocator, try name(&name_buf, self.layer_prefix, layer_idx, "feed_forward.w1.weight"), inter, hidden);
        layer.w3 = try self.store.loadMatrix(self.allocator, try name(&name_buf, self.layer_prefix, layer_idx, "feed_forward.w3.weight"), inter, hidden);
        layer.w2 = try self.store.loadMatrix(self.allocator, try name(&name_buf, self.layer_prefix, layer_idx, "feed_forward.w2.weight"), hidden, inter);

        switch (kind) {
            .conv => {
                var cw = ConvWeights{};
                errdefer cw.deinit(self.allocator);
                cw.in_proj = try self.store.loadMatrix(self.allocator, try name(&name_buf, self.layer_prefix, layer_idx, "conv.in_proj.weight"), 3 * hidden, hidden);
                cw.conv_w = try self.store.loadFlat(self.allocator, try name(&name_buf, self.layer_prefix, layer_idx, "conv.conv.weight"), hidden * cfg.conv_ksize);
                cw.out_proj = try self.store.loadMatrix(self.allocator, try name(&name_buf, self.layer_prefix, layer_idx, "conv.out_proj.weight"), hidden, hidden);
                layer.conv = cw;
            },
            .full_attention, .sliding_attention => {
                var aw = AttnWeights{};
                errdefer aw.deinit(self.allocator);
                aw.q_proj = try self.store.loadMatrix(self.allocator, try name(&name_buf, self.layer_prefix, layer_idx, "self_attn.q_proj.weight"), q_dim, hidden);
                aw.k_proj = try self.store.loadMatrix(self.allocator, try name(&name_buf, self.layer_prefix, layer_idx, "self_attn.k_proj.weight"), kv_dim, hidden);
                aw.v_proj = try self.store.loadMatrix(self.allocator, try name(&name_buf, self.layer_prefix, layer_idx, "self_attn.v_proj.weight"), kv_dim, hidden);
                aw.gate_proj = try self.store.loadMatrix(self.allocator, try name(&name_buf, self.layer_prefix, layer_idx, "self_attn.gate_proj.weight"), cfg.num_attention_heads, hidden);
                aw.o_proj = try self.store.loadMatrix(self.allocator, try name(&name_buf, self.layer_prefix, layer_idx, "self_attn.o_proj.weight"), hidden, q_dim);
                aw.q_norm = try self.store.loadVector(self.allocator, try name(&name_buf, self.layer_prefix, layer_idx, "self_attn.q_norm.weight"), head_dim);
                aw.k_norm = try self.store.loadVector(self.allocator, try name(&name_buf, self.layer_prefix, layer_idx, "self_attn.k_norm.weight"), head_dim);
                layer.attn = aw;
            },
        }
    }

    fn detectPrefix(store: *const WeightStore, allocator: Allocator) !struct { base: []u8, layer_prefix: []u8, embed_name: []u8 } {
        const candidates = [_][]const u8{ "model.language_model", "model", "language_model", "" };
        for (candidates) |base| {
            const embed_name = if (base.len == 0)
                try allocator.dupe(u8, "embed_tokens.weight")
            else
                try std.fmt.allocPrint(allocator, "{s}.embed_tokens.weight", .{base});
            if (store.has(embed_name)) {
                const base_dup = try allocator.dupe(u8, base);
                errdefer allocator.free(base_dup);
                const layer_prefix = if (base.len == 0)
                    try allocator.dupe(u8, "layers.")
                else
                    try std.fmt.allocPrint(allocator, "{s}.layers.", .{base});
                return .{ .base = base_dup, .layer_prefix = layer_prefix, .embed_name = embed_name };
            }
            allocator.free(embed_name);
        }
        return error.MissingLfm3Embedding;
    }

    pub fn runWindow(self: *Model, tokens: []const u32, handler: ActivationHandler) !void {
        const cfg = &self.cfg;
        const T = tokens.len;
        if (T == 0) return error.EmptyCalibrationWindow;
        const H = cfg.hidden_size;
        const inter = cfg.intermediate_size;
        const n_q = cfg.num_attention_heads;
        const n_kv = cfg.num_key_value_heads;
        const hd = cfg.head_dim;
        const q_dim = n_q * hd;
        const kv_dim = n_kv * hd;
        const eps = cfg.eps;

        for (tokens) |id| {
            if (id >= cfg.vocab_size) return error.InvalidTokenId;
        }

        const h_a = try self.allocator.alloc(f32, T * H);
        defer self.allocator.free(h_a);
        const h_b = try self.allocator.alloc(f32, T * H);
        defer self.allocator.free(h_b);
        var h = h_a;
        var h_next = h_b;

        // Embedding rows from the mapped checkpoint (no synthetic vectors).
        {
            const row_buf = try self.allocator.alloc(f32, H);
            defer self.allocator.free(row_buf);
            for (tokens, 0..) |id, t| {
                try self.store.decodeRow(self.embed_name, id, H, row_buf);
                @memcpy(h[t * H ..][0..H], row_buf);
            }
        }

        var layer_arena = std.heap.ArenaAllocator.init(self.allocator);
        defer layer_arena.deinit();

        for (0..cfg.num_layers) |li| {
            _ = layer_arena.reset(.retain_capacity);
            const a = layer_arena.allocator();
            const lw = &self.layers[li];
            const kind = cfg.layer_kinds[li];

            const op_norm = try rmsNorm(a, h, T, H, lw.op_norm, eps);
            const op_out = try a.alloc(f32, T * H);
            var key_buf: [128]u8 = undefined;

            switch (kind) {
                .conv => {
                    const cw = lw.conv orelse return error.MissingLfm3Weight;
                    try emitHandler(handler, &key_buf, li, "conv.in_proj", H, T, op_norm);
                    const bcx = try matmul(a, op_norm, T, H, cw.in_proj, 3 * H);
                    const conv_out = try a.alloc(f32, T * H);
                    try shortConv(bcx, conv_out, T, H, cfg.conv_ksize, cw.conv_w);
                    try emitHandler(handler, &key_buf, li, "conv.out_proj", H, T, conv_out);
                    const op_proj = try matmul(a, conv_out, T, H, cw.out_proj, H);
                    @memcpy(op_out, op_proj);
                },
                .full_attention, .sliding_attention => {
                    const aw = lw.attn orelse return error.MissingLfm3Weight;
                    try emitHandler(handler, &key_buf, li, "self_attn.q_proj", H, T, op_norm);
                    try emitHandler(handler, &key_buf, li, "self_attn.k_proj", H, T, op_norm);
                    try emitHandler(handler, &key_buf, li, "self_attn.v_proj", H, T, op_norm);
                    try emitHandler(handler, &key_buf, li, "self_attn.gate_proj", H, T, op_norm);

                    const q = try matmul(a, op_norm, T, H, aw.q_proj, q_dim);
                    const k = try matmul(a, op_norm, T, H, aw.k_proj, kv_dim);
                    const v = try matmul(a, op_norm, T, H, aw.v_proj, kv_dim);
                    const gate = try matmul(a, op_norm, T, H, aw.gate_proj, n_q);

                    try headRmsNorm(q, T * n_q, hd, aw.q_norm, eps);
                    try headRmsNorm(k, T * n_kv, hd, aw.k_norm, eps);

                    const sliding = kind == .sliding_attention;
                    const rope_angles = if (sliding) cfg.sliding_rope_angles else cfg.full_rope_angles;
                    const rope_theta = if (sliding) cfg.sliding_rope_theta else cfg.full_rope_theta;
                    try applyRope(a, q, T, n_q, hd, rope_angles, rope_theta);
                    try applyRope(a, k, T, n_kv, hd, rope_angles, rope_theta);

                    const core_out = try a.alloc(f32, T * q_dim);
                    try attentionCore(
                        q,
                        k,
                        v,
                        gate,
                        core_out,
                        T,
                        n_q,
                        n_kv,
                        hd,
                        if (sliding) cfg.sliding_window else 0,
                    );
                    try emitHandler(handler, &key_buf, li, "self_attn.o_proj", q_dim, T, core_out);
                    const op_proj = try matmul(a, core_out, T, q_dim, aw.o_proj, H);
                    @memcpy(op_out, op_proj);
                },
            }

            const op_eff = if (cfg.use_sandwich_norm)
                try rmsNorm(a, op_out, T, H, lw.post_op_norm, eps)
            else
                op_out;
            for (0..T * H) |i| h_next[i] = h[i] + op_eff[i];

            const ffn_in = try rmsNorm(a, h_next, T, H, lw.ffn_norm, eps);
            try emitHandler(handler, &key_buf, li, "feed_forward.w1", H, T, ffn_in);
            try emitHandler(handler, &key_buf, li, "feed_forward.w3", H, T, ffn_in);
            const w1_out = try matmul(a, ffn_in, T, H, lw.w1, inter);
            const w3_out = try matmul(a, ffn_in, T, H, lw.w3, inter);
            const swiglu = try a.alloc(f32, T * inter);
            for (w1_out, w3_out, 0..) |g, u, i| {
                swiglu[i] = siluF32(g) * u;
            }
            try emitHandler(handler, &key_buf, li, "feed_forward.w2", inter, T, swiglu);
            const down = try matmul(a, swiglu, T, inter, lw.w2, H);
            const ffn_eff = if (cfg.use_sandwich_norm)
                try rmsNorm(a, down, T, H, lw.post_ffn_norm, eps)
            else
                down;
            for (0..T * H) |i| h_next[i] += ffn_eff[i];

            const tmp = h;
            h = h_next;
            h_next = tmp;
        }
    }

    pub fn runCalibration(
        self: *Model,
        collector: *ActivationCollector,
        tokens: []const u32,
        window_len: usize,
    ) !void {
        if (window_len == 0) return error.InvalidCalibrationWindowShape;
        if (tokens.len == 0) return error.EmptyCalibrationCorpus;
        var start: usize = 0;
        while (start < tokens.len) {
            const end = @min(tokens.len, start + window_len);
            try self.runWindow(tokens[start..end], collector.handler());
            start = end;
        }
    }
};

fn emitHandler(
    handler: ActivationHandler,
    key_buf: []u8,
    layer_idx: usize,
    suffix: []const u8,
    cols: usize,
    rows: usize,
    data: []const f32,
) !void {
    const key = std.fmt.bufPrint(key_buf, "layers.{d}.{s}", .{ layer_idx, suffix }) catch
        return error.LayerNameTooLong;
    try handler.emit(key, cols, rows, data);
}

fn createModelShell(
    allocator: Allocator,
    cfg: ModelConfig,
    store: WeightStore,
    tokenizer_path: []const u8,
) !Model {
    var cfg_owned = cfg;
    errdefer cfg_owned.deinit(allocator);
    var store_owned = store;
    errdefer store_owned.deinit();
    const pref = try Model.detectPrefix(&store_owned, allocator);
    errdefer {
        allocator.free(pref.base);
        allocator.free(pref.layer_prefix);
        allocator.free(pref.embed_name);
    }
    const tok_path = try allocator.dupe(u8, tokenizer_path);
    errdefer allocator.free(tok_path);
    const layers = try allocator.alloc(LayerWeights, cfg_owned.num_layers);
    errdefer allocator.free(layers);
    for (layers) |*l| l.* = .{};
    return .{
        .allocator = allocator,
        .cfg = cfg_owned,
        .store = store_owned,
        .base_prefix = pref.base,
        .layer_prefix = pref.layer_prefix,
        .embed_name = pref.embed_name,
        .tokenizer_path = tok_path,
        .layers = layers,
    };
}

fn loadModelWithStore(allocator: Allocator, io: std.Io, cfg: ModelConfig, store: WeightStore, tokenizer_path: []const u8) !Model {
    _ = io;
    var model = try createModelShell(allocator, cfg, store, tokenizer_path);
    errdefer model.deinit();
    for (0..model.cfg.num_layers) |li| {
        try model.loadLayerWeights(li);
    }
    return model;
}

pub fn loadCheckpointDir(allocator: Allocator, io: std.Io, dir: []const u8) !Model {
    const config_path = try pathJoin(allocator, dir, "config.json");
    defer allocator.free(config_path);
    const cfg_bytes = try readFileAlloc(io, allocator, config_path, 64 * 1024 * 1024);
    defer allocator.free(cfg_bytes);
    var cfg = try parseConfig(allocator, cfg_bytes);
    var cfg_owned = true;
    errdefer if (cfg_owned) cfg.deinit(allocator);
    const tok_path = try pathJoin(allocator, dir, "tokenizer.json");
    defer allocator.free(tok_path);
    if (!fileExists(io, tok_path)) return error.MissingLfm3Tokenizer;
    var store = try openStoreFromDir(allocator, io, dir);
    var store_owned = true;
    errdefer if (store_owned) store.deinit();
    cfg_owned = false;
    store_owned = false;
    return loadModelWithStore(allocator, io, cfg, store, tok_path);
}

pub fn loadCheckpointFiles(
    allocator: Allocator,
    io: std.Io,
    weights_path: []const u8,
    config_path: []const u8,
) !Model {
    const cfg_bytes = try readFileAlloc(io, allocator, config_path, 64 * 1024 * 1024);
    defer allocator.free(cfg_bytes);
    var cfg = try parseConfig(allocator, cfg_bytes);
    var cfg_owned = true;
    errdefer if (cfg_owned) cfg.deinit(allocator);
    const cfg_dir = std.fs.path.dirname(config_path) orelse ".";
    const tok_path = try pathJoin(allocator, cfg_dir, "tokenizer.json");
    defer allocator.free(tok_path);
    if (!fileExists(io, tok_path)) return error.MissingLfm3Tokenizer;
    var store = try openStoreFromFile(allocator, io, weights_path);
    var store_owned = true;
    errdefer if (store_owned) store.deinit();
    cfg_owned = false;
    store_owned = false;
    return loadModelWithStore(allocator, io, cfg, store, tok_path);
}

// ---------------------------------------------------------------------------
// Real calibration corpus tokenization
// ---------------------------------------------------------------------------

pub const Corpus = struct {
    allocator: Allocator,
    tokens: []u32,
    hash: [64]u8,
    file_count: usize,

    pub fn deinit(self: *Corpus) void {
        self.allocator.free(self.tokens);
        self.* = undefined;
    }
};

const CorpusScan = struct {
    allocator: Allocator,
    tok: *const tokenizer.BpeTokenizer,
    tokens: *std.ArrayList(u32),
    max_tokens: usize,

    fn appendEncoded(self: *CorpusScan, text: []const u8) !void {
        if (text.len == 0) return;
        if (self.max_tokens != 0 and self.tokens.items.len >= self.max_tokens) return error.CorpusScanDone;
        const ids = try self.tok.encode(self.allocator, text, true);
        defer self.allocator.free(ids);
        const remaining = if (self.max_tokens == 0) ids.len else self.max_tokens - self.tokens.items.len;
        if (remaining == 0) return error.CorpusScanDone;
        const take = @min(ids.len, remaining);
        if (take != 0) try self.tokens.appendSlice(self.allocator, ids[0..take]);
        if (self.max_tokens != 0 and self.tokens.items.len >= self.max_tokens) return error.CorpusScanDone;
    }

    fn visitDocument(ctx_ptr: ?*anyopaque, text: []const u8) anyerror!void {
        const self: *CorpusScan = @ptrCast(@alignCast(ctx_ptr.?));
        try self.appendEncoded(text);
    }
};

fn pathSuffix(path: []const u8) []const u8 {
    const base = std.fs.path.basename(path);
    const dot = std.mem.lastIndexOfScalar(u8, base, '.') orelse return "";
    return base[dot..];
}

fn appendJsonRecordText(record: std.json.Value, scan: *CorpusScan) !void {
    switch (record) {
        .string => |s| try scan.appendEncoded(s),
        .object => |obj| {
            const keys = [_][]const u8{ "text", "content", "prompt" };
            for (keys) |key| {
                if (obj.get(key)) |v| {
                    if (v == .string and v.string.len != 0) {
                        try scan.appendEncoded(v.string);
                        return;
                    }
                }
            }
        },
        else => {},
    }
}

fn forEachCorpusDocument(
    allocator: Allocator,
    suffix: []const u8,
    content: []const u8,
    scan: *CorpusScan,
) !void {
    if (std.mem.eql(u8, suffix, ".jsonl")) {
        var lines = std.mem.splitScalar(u8, content, '\n');
        while (lines.next()) |line| {
            const trimmed = std.mem.trim(u8, line, " \t\r\n");
            if (trimmed.len == 0) continue;
            var parsed = try std.json.parseFromSlice(std.json.Value, allocator, trimmed, .{});
            defer parsed.deinit();
            try appendJsonRecordText(parsed.value, scan);
            if (scan.max_tokens != 0 and scan.tokens.items.len >= scan.max_tokens) {
                return error.CorpusScanDone;
            }
        }
        return;
    }
    var parsed = try std.json.parseFromSlice(std.json.Value, allocator, content, .{});
    defer parsed.deinit();
    switch (parsed.value) {
        .array => |arr| {
            for (arr.items) |record| {
                try appendJsonRecordText(record, scan);
                if (scan.max_tokens != 0 and scan.tokens.items.len >= scan.max_tokens) {
                    return error.CorpusScanDone;
                }
            }
        },
        else => try appendJsonRecordText(parsed.value, scan),
    }
}

pub fn tokenizeCorpusFiles(
    allocator: Allocator,
    io: std.Io,
    tokenizer_path: []const u8,
    corpus_paths: []const []const u8,
    max_tokens: usize,
) !Corpus {
    if (corpus_paths.len == 0) return error.EmptyCalibrationCorpus;
    const tok_bytes = try readFileAlloc(io, allocator, tokenizer_path, 512 * 1024 * 1024);
    defer allocator.free(tok_bytes);
    var tok = try tokenizer.BpeTokenizer.loadFromSlice(allocator, tok_bytes);
    defer tok.deinit();
    if (tok.bos_id == null) {
        if (tok.vocab.get("<|startoftext|>")) |id| tok.bos_id = id;
    }
    if (tok.bos_id == null) {
        if (tok.vocab.get("<s>")) |id| tok.bos_id = id;
    }

    var tokens = std.ArrayList(u32).empty;
    errdefer tokens.deinit(allocator);
    var hasher = std.crypto.hash.sha2.Sha256.init(.{});

    for (corpus_paths, 0..) |path, idx| {
        if (idx > 0) hasher.update("\n\n");
        const content = try readFileAlloc(io, allocator, path, 1 << 31);
        defer allocator.free(content);
        hasher.update(content);
        if (content.len == 0) continue;
        var scan = CorpusScan{
            .allocator = allocator,
            .tok = &tok,
            .tokens = &tokens,
            .max_tokens = max_tokens,
        };
        const suffix = pathSuffix(path);
        if (std.mem.eql(u8, suffix, ".jsonl") or std.mem.eql(u8, suffix, ".json")) {
            forEachCorpusDocument(allocator, suffix, content, &scan) catch |err| switch (err) {
                error.CorpusScanDone => {},
                else => return err,
            };
        } else {
            scan.appendEncoded(content) catch |err| switch (err) {
                error.CorpusScanDone => {},
                else => return err,
            };
        }
        if (max_tokens != 0 and tokens.items.len >= max_tokens) break;
    }

    if (tokens.items.len == 0) return error.EmptyCalibrationCorpus;
    if (max_tokens != 0 and tokens.items.len > max_tokens) {
        tokens.shrinkRetainingCapacity(max_tokens);
    }
    const digest = hasher.finalResult();
    return .{
        .allocator = allocator,
        .tokens = try tokens.toOwnedSlice(allocator),
        .hash = std.fmt.bytesToHex(digest, .lower),
        .file_count = corpus_paths.len,
    };
}

// ---------------------------------------------------------------------------
// Forward-only LFM3 math (mirrors runner.zig / HF LFM3)
// ---------------------------------------------------------------------------

fn rmsNorm(
    allocator: Allocator,
    x: []const f32,
    rows: usize,
    cols: usize,
    w: []const f32,
    eps: f32,
) ![]f32 {
    if (x.len != rows * cols or w.len != cols) return error.InvalidShape;
    const out = try allocator.alloc(f32, x.len);
    errdefer allocator.free(out);
    const cols_f: f64 = @floatFromInt(cols);
    const eps_f: f64 = @floatCast(eps);
    for (0..rows) |r| {
        const row = x[r * cols ..][0..cols];
        var sq: f64 = 0.0;
        for (row) |v| {
            const vf: f64 = @floatCast(v);
            sq += vf * vf;
        }
        const inv = 1.0 / @sqrt(sq / cols_f + eps_f);
        const orow = out[r * cols ..][0..cols];
        for (0..cols) |i| {
            orow[i] = @floatCast(@as(f64, @floatCast(row[i])) * inv * @as(f64, @floatCast(w[i])));
        }
    }
    return out;
}

fn headRmsNorm(x: []f32, rows_heads: usize, head_dim: usize, w: []const f32, eps: f32) !void {
    if (x.len != rows_heads * head_dim or w.len != head_dim) return error.InvalidShape;
    const hd_f: f64 = @floatFromInt(head_dim);
    const eps_f: f64 = @floatCast(eps);
    for (0..rows_heads) |h| {
        const row = x[h * head_dim ..][0..head_dim];
        var sq: f64 = 0.0;
        for (row) |v| {
            const vf: f64 = @floatCast(v);
            sq += vf * vf;
        }
        const inv = 1.0 / @sqrt(sq / hd_f + eps_f);
        for (0..head_dim) |i| {
            row[i] = @floatCast(@as(f64, @floatCast(row[i])) * inv * @as(f64, @floatCast(w[i])));
        }
    }
}

fn siluF32(x: f32) f32 {
    const xf: f64 = @floatCast(x);
    return @floatCast(xf / (1.0 + @exp(-xf)));
}

/// y[t, n] = sum_k x[t, k] * w[n, k]. Uses a transposed token-blocked
/// f32 vector inner loop so each weight row is read once per 8 tokens.
fn matmul(
    allocator: Allocator,
    x: []const f32,
    tokens: usize,
    in_cols: usize,
    w: []const f32,
    out_rows: usize,
) ![]f32 {
    if (tokens == 0 or in_cols == 0 or out_rows == 0) return error.InvalidShape;
    if (x.len != tokens * in_cols) return error.InvalidShape;
    if (w.len != out_rows * in_cols) return error.InvalidShape;

    const out = try allocator.alloc(f32, tokens * out_rows);
    errdefer allocator.free(out);
    const Tp = (tokens + 7) / 8 * 8;
    const xT = try allocator.alloc(f32, in_cols * Tp);
    defer allocator.free(xT);
    const outT = try allocator.alloc(f32, out_rows * Tp);
    defer allocator.free(outT);

    @memset(xT, 0.0);
    for (0..tokens) |t| {
        const xrow = x[t * in_cols ..][0..in_cols];
        for (0..in_cols) |k| xT[k * Tp + t] = xrow[k];
    }

    const V = @Vector(8, f32);
    for (0..out_rows) |n| {
        const wrow = w[n * in_cols ..][0..in_cols];
        var b: usize = 0;
        while (b < Tp) : (b += 8) {
            var acc: V = @splat(0.0);
            for (0..in_cols) |k| {
                const xv: V = xT[k * Tp + b ..][0..8].*;
                const wv: V = @splat(wrow[k]);
                acc = @mulAdd(V, xv, wv, acc);
            }
            outT[n * Tp + b ..][0..8].* = acc;
        }
    }

    for (0..tokens) |t| {
        const orow = out[t * out_rows ..][0..out_rows];
        for (0..out_rows) |n| orow[n] = outT[n * Tp + t];
    }
    return out;
}

fn shortConv(
    bcx: []const f32,
    out: []f32,
    tokens: usize,
    hidden: usize,
    ksize: usize,
    w: []const f32,
) !void {
    if (bcx.len != tokens * 3 * hidden) return error.InvalidShape;
    if (out.len != tokens * hidden) return error.InvalidShape;
    if (w.len != hidden * ksize) return error.InvalidShape;
    for (0..tokens) |t| {
        const base = t * 3 * hidden;
        for (0..hidden) |c| {
            const cv = bcx[base + hidden + c];
            var acc: f64 = 0.0;
            for (0..ksize) |k| {
                const tt = @as(isize, @intCast(t)) - @as(isize, @intCast(ksize - 1)) + @as(isize, @intCast(k));
                if (tt < 0) continue;
                const ut = @as(usize, @intCast(tt));
                const b = bcx[ut * 3 * hidden + c];
                const x = bcx[ut * 3 * hidden + 2 * hidden + c];
                acc += @as(f64, @floatCast(w[c * ksize + k])) * @as(f64, @floatCast(b)) * @as(f64, @floatCast(x));
            }
            out[t * hidden + c] = @floatCast(@as(f64, @floatCast(cv)) * acc);
        }
    }
}

fn applyRope(
    allocator: Allocator,
    x: []f32,
    tokens: usize,
    n_heads: usize,
    head_dim: usize,
    rope_angles: usize,
    theta: f32,
) !void {
    if (rope_angles == 0) return;
    if (rope_angles > head_dim / 2) return error.InvalidRopeConfig;
    const cos_tab = try allocator.alloc(f32, tokens * rope_angles);
    defer allocator.free(cos_tab);
    const sin_tab = try allocator.alloc(f32, tokens * rope_angles);
    defer allocator.free(sin_tab);
    const theta_f: f64 = @floatCast(theta);
    const hd_f: f64 = @floatFromInt(head_dim);
    for (0..rope_angles) |i| {
        const freq = std.math.pow(f64, theta_f, -2.0 * @as(f64, @floatFromInt(i)) / hd_f);
        for (0..tokens) |t| {
            const ang = @as(f64, @floatFromInt(t)) * freq;
            cos_tab[t * rope_angles + i] = @floatCast(@cos(ang));
            sin_tab[t * rope_angles + i] = @floatCast(@sin(ang));
        }
    }
    const half = head_dim / 2;
    for (0..tokens) |t| {
        for (0..n_heads) |h| {
            const base = (t * n_heads + h) * head_dim;
            for (0..rope_angles) |i| {
                const x0 = x[base + i];
                const x1 = x[base + i + half];
                const c = cos_tab[t * rope_angles + i];
                const s = sin_tab[t * rope_angles + i];
                x[base + i] = @floatCast(@as(f64, @floatCast(x0)) * @as(f64, @floatCast(c)) - @as(f64, @floatCast(x1)) * @as(f64, @floatCast(s)));
                x[base + i + half] = @floatCast(@as(f64, @floatCast(x1)) * @as(f64, @floatCast(c)) + @as(f64, @floatCast(x0)) * @as(f64, @floatCast(s)));
            }
        }
    }
}

fn attentionCore(
    q: []const f32,
    k: []const f32,
    v: []const f32,
    gate: []const f32,
    out: []f32,
    tokens: usize,
    n_q: usize,
    n_kv: usize,
    head_dim: usize,
    window: usize,
) !void {
    if (n_kv == 0 or n_q % n_kv != 0) return error.InvalidShape;
    if (q.len != tokens * n_q * head_dim) return error.InvalidShape;
    if (k.len != tokens * n_kv * head_dim or v.len != tokens * n_kv * head_dim) return error.InvalidShape;
    if (gate.len != tokens * n_q or out.len != tokens * n_q * head_dim) return error.InvalidShape;
    const group = n_q / n_kv;
    const scale: f64 = 1.0 / @sqrt(@as(f64, @floatFromInt(head_dim)));
    const max_t = tokens;
    const probs = try std.heap.page_allocator.alloc(f64, max_t);
    defer std.heap.page_allocator.free(probs);

    for (0..tokens) |t| {
        const lo = if (window > 0 and t + 1 > window) t + 1 - window else 0;
        const hi = t + 1;
        for (0..n_q) |qh| {
            const kvh = qh / group;
            const q_off = (t * n_q + qh) * head_dim;
            var max_s: f64 = -std.math.inf(f64);
            for (lo..hi) |kk| {
                const k_off = (kk * n_kv + kvh) * head_dim;
                var dot: f64 = 0.0;
                for (0..head_dim) |d| {
                    dot += @as(f64, @floatCast(q[q_off + d])) * @as(f64, @floatCast(k[k_off + d]));
                }
                const s = dot * scale;
                if (s > max_s) max_s = s;
            }
            var sum_p: f64 = 0.0;
            for (lo..hi) |kk| {
                const k_off = (kk * n_kv + kvh) * head_dim;
                var dot: f64 = 0.0;
                for (0..head_dim) |d| {
                    dot += @as(f64, @floatCast(q[q_off + d])) * @as(f64, @floatCast(k[k_off + d]));
                }
                const p = @exp(dot * scale - max_s);
                probs[kk] = p;
                sum_p += p;
            }
            const inv_sum = if (sum_p > 0.0) 1.0 / sum_p else 0.0;
            const g = sigmoidF64(@as(f64, @floatCast(gate[t * n_q + qh])));
            for (0..head_dim) |d| {
                var acc: f64 = 0.0;
                for (lo..hi) |kk| {
                    const v_off = (kk * n_kv + kvh) * head_dim;
                    acc += probs[kk] * inv_sum * @as(f64, @floatCast(v[v_off + d]));
                }
                out[q_off + d] = @floatCast(acc * g);
            }
        }
    }
}

fn sigmoidF64(x: f64) f64 {
    return 1.0 / (1.0 + @exp(-x));
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

test "canonical layer keys strip checkpoint prefixes" {
    const expectEqualStrings = std.testing.expectEqualStrings;
    try expectEqualStrings(
        "layers.0.self_attn.q_proj",
        canonicalLayerKey("model.layers.0.self_attn.q_proj.weight"),
    );
    try expectEqualStrings(
        "layers.12.conv.in_proj",
        canonicalLayerKey("model.language_model.layers.12.conv.in_proj.weight"),
    );
    try expectEqualStrings(
        "layers.3.feed_forward.w2",
        canonicalLayerKey("language_model.layers.3.feed_forward.w2.weight"),
    );
}

test "activation collector rejects width mismatch and missing layers" {
    const allocator = std.testing.allocator;
    var collector = ActivationCollector.init(allocator);
    defer collector.deinit();
    try collector.expectLayer("layers.0.self_attn.q_proj", 8);
    var bad = [_]f32{ 1, 2, 3, 4, 5, 6, 7, 8 };
    try std.testing.expectError(
        error.Hi4ActivationWidthMismatch,
        collector.observe("layers.0.self_attn.q_proj", 4, 1, bad[0..4]),
    );
    // No observation => explicit missing activation.
    try std.testing.expectError(error.Hi4MissingLayerActivation, collector.validate());
    // Real observation with the expected width succeeds.
    try collector.observe("layers.0.self_attn.q_proj", 8, 1, bad[0..8]);
    try collector.validate();
    const sum = try collector.summary("layers.0.self_attn.q_proj");
    try std.testing.expectEqual(@as(usize, 8), sum.cols);
    try std.testing.expect(sum.trace > 0.0);
    try std.testing.expect(sum.frobenius > 0.0);
    // Zero activations must fail nonzero Hessian validation.
    var zero_collector = ActivationCollector.init(allocator);
    defer zero_collector.deinit();
    try zero_collector.expectLayer("layers.0.feed_forward.w2", 8);
    const zeros: [8]f32 = @splat(0.0);
    try zero_collector.observe("layers.0.feed_forward.w2", 8, 1, zeros[0..8]);
    try std.testing.expectError(error.Hi4ZeroLayerHessian, zero_collector.validate());
}

test "parseConfig reads LFM3-1.7B geometry and layer pattern" {
    const allocator = std.testing.allocator;
    const json =
        \\{
        \\  "model_type": "lfm3",
        \\  "vocab_size": 128000,
        \\  "hidden_size": 2048,
        \\  "intermediate_size": 7680,
        \\  "num_hidden_layers": 2,
        \\  "num_attention_heads": 16,
        \\  "num_key_value_heads": 4,
        \\  "head_dim": 128,
        \\  "conv_L_cache": 7,
        \\  "sliding_window": 256,
        \\  "norm_eps": 1e-5,
        \\  "use_sandwich_norm": true,
        \\  "layer_types": ["conv", "full_attention"],
        \\  "rope_parameters": {
        \\    "full_attention": {"partial_rotary_factor": 0.5, "rope_theta": 1000000},
        \\    "sliding_attention": {"rope_theta": 10000}
        \\  }
        \\}
    ;
    var cfg = try parseConfig(allocator, json);
    defer cfg.deinit(allocator);
    try std.testing.expectEqual(@as(usize, 2048), cfg.hidden_size);
    try std.testing.expectEqual(@as(usize, 2), cfg.num_layers);
    try std.testing.expectEqual(@as(usize, 32), cfg.full_rope_angles);
    try std.testing.expectEqual(@as(usize, 64), cfg.sliding_rope_angles);
    try std.testing.expectEqual(LayerKind.conv, cfg.layer_kinds[0]);
    try std.testing.expectEqual(LayerKind.full_attention, cfg.layer_kinds[1]);
}

test "parseConfig rejects non-LFM3 model configs" {
    const allocator = std.testing.allocator;
    try std.testing.expectError(
        error.UnsupportedLfm3ModelType,
        parseConfig(allocator, "{\"model_type\":\"qwen3\",\"hidden_size\":128}"),
    );
}
