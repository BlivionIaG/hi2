// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the hix2 project
//! Complete LFM3 (LFM3-1.7B family) model assembly for native QAD.
//!
//! This module owns the bridge between a real LFM3 checkpoint and the generic
//! QAD training loop in `qad_run.zig`:
//! - config parsing for `model_type == "lfm3"` (flat HF keys);
//! - portable safetensors reader supporting dense (BF16/F16/F32) checkpoints
//!   and HI2 v6 quantized checkpoints (`*.hi2v6_codes/row_scale/tile_code_id`);
//! - per-projection QAD layer construction: every eligible linear projection
//!   (q/k/v/gate/o, conv in/out, SwiGLU w1/w2/w3) becomes a `qad_run.Layer`
//!   with frozen code bitstream, frozen base row scale, trainable row scale
//!   multiplier and a trainable 256-entry LUT;
//! - complete forward graph: embedding, sandwich RMSNorm layers, gated short
//!   conv, qk-norm + partial/full RoPE + GQA causal/sliding SDPA + sigmoid
//!   output gate, SwiGLU MLP, final embedding norm and tied `lm_head`;
//! - reverse-mode backward through the model layers using `qad_lfm3_ops` and
//!   the `qad_run.LayerOps` callbacks, so gradients reach every trainable QAD
//!   scale and LUT;
//! - a dense (non-A8, non-quantized-forward) logits path for pre-QAD parity
//!   against the HIX2 inference runner on the same weights and prompt;
//! - HI2 v6 QAD checkpoint export: folds `scale_mult` into `row_scale`, maps
//!   trained p3sum LUTs onto custom `hi2v6_cb3_a/b` codebooks when exactly
//!   representable, preserves packed codes/tile metadata byte-for-byte, writes
//!   safetensors + config + QAD report, and rejects unrepresentable LUTs.
//!
//! The file is std-only besides its sibling port modules, so it can be tested
//! directly with `zig test src/quantizer/port/qad_lfm3_model.zig`.
//!
//! Real-checkpoint integration tests are env-gated:
//! - `QAD_LFM3_CHECKPOINT=<dir containing config.json + model.safetensors>`
//! - optional `QAD_LFM3_GOLDEN_OUT=<dir>` dumps HIX2 golden `.npy` files for
//!   `hix2 test lfm3 --model <pack> --golden-dir <dir>`.
//! - run the real-checkpoint test with `--test-filter "lfm3 real checkpoint"`.
const std = @import("std");
const Allocator = std.mem.Allocator;
const ops = @import("qad_lfm3_ops.zig");
const qad = @import("qad_run.zig");

pub const CheckpointKind = enum { dense, hi2_v6 };
pub const LayerKind = enum { conv, full_attention, sliding_attention };

const TILE_H: usize = 16;
const TILE_W: usize = 16;
const TILE_ELEMS: usize = TILE_H * TILE_W;
const SEED_COL: u32 = 0x12345678;
const SEED_ROW: u32 = 0x9E3779B9;
const LUT_SIZE: usize = qad.LUT_SIZE;

const IDENTITY_LUT: [LUT_SIZE]f32 = blk: {
    var out: [LUT_SIZE]f32 = undefined;
    for (0..LUT_SIZE) |i| {
        const signed: i8 = @bitCast(@as(u8, @intCast(i)));
        out[i] = @floatFromInt(signed);
    }
    break :blk out;
};

// ---------------------------------------------------------------------------
// HF LFM3 config
// ---------------------------------------------------------------------------
pub const Lfm3ModelConfig = struct {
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
    outer_svh: bool = true,
    rot_in: usize = 128,
    col_seed: u32 = SEED_COL,
    col_off: u32 = 0,
    row_seed: u32 = SEED_ROW,
    qad: bool = false,
    qad_model: bool = false,

    pub fn deinit(self: *Lfm3ModelConfig, allocator: Allocator) void {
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
    if (!std.math.isFinite(factor) or factor < 0.0 or factor > 1.0) return error.InvalidRopeConfig;
    const scaled: usize = @intFromFloat(factor * @as(f64, @floatFromInt(head_dim)));
    const pairs = try std.math.divTrunc(usize, scaled, 2);
    if (pairs > head_dim / 2) return error.InvalidRopeConfig;
    return pairs;
}

pub fn parseConfig(allocator: Allocator, json_bytes: []const u8) !Lfm3ModelConfig {
    const parsed = try std.json.parseFromSlice(std.json.Value, allocator, json_bytes, .{});
    defer parsed.deinit();
    const root = switch (parsed.value) {
        .object => |o| o,
        else => return error.InvalidConfig,
    };
    if (jsonString(root, "model_type")) |mt| {
        if (!std.mem.eql(u8, mt, "lfm3")) return error.UnsupportedModelType;
    } else return error.InvalidConfig;

    const vocab_i = jsonInt(root, "vocab_size") orelse return error.InvalidConfig;
    const hidden_i = jsonInt(root, "hidden_size") orelse return error.InvalidConfig;
    const layers_i = jsonInt(root, "num_hidden_layers") orelse return error.InvalidConfig;
    const inter_i = jsonInt(root, "intermediate_size") orelse return error.InvalidConfig;
    const n_q_i = jsonInt(root, "num_attention_heads") orelse return error.InvalidConfig;
    const n_kv_i = jsonInt(root, "num_key_value_heads") orelse return error.InvalidConfig;
    const hd_i = jsonInt(root, "head_dim") orelse return error.InvalidConfig;
    if (vocab_i <= 0 or hidden_i <= 0 or layers_i <= 0 or inter_i <= 0 or
        n_q_i <= 0 or n_kv_i <= 0 or hd_i <= 0)
    {
        return error.InvalidConfig;
    }
    const vocab_size: usize = @intCast(vocab_i);
    const hidden: usize = @intCast(hidden_i);
    const num_layers: usize = @intCast(layers_i);
    const inter: usize = @intCast(inter_i);
    const n_q: usize = @intCast(n_q_i);
    const n_kv: usize = @intCast(n_kv_i);
    const head_dim: usize = @intCast(hd_i);
    if (n_q % n_kv != 0) return error.InvalidConfig;
    if (hidden != n_q * head_dim) return error.UnsupportedHiddenGeometry;

    const conv_k_i = jsonInt(root, "conv_L_cache") orelse 7;
    const sliding_i = jsonInt(root, "sliding_window") orelse 256;
    if (conv_k_i < 2 or sliding_i <= 0) return error.InvalidConfig;
    const eps_f = jsonFloat(root, "norm_eps") orelse 1e-5;
    if (!std.math.isFinite(eps_f) or eps_f <= 0.0) return error.InvalidConfig;

    const layer_arr = switch (root.get("layer_types") orelse return error.InvalidConfig) {
        .array => |a| a,
        else => return error.InvalidConfig,
    };
    if (layer_arr.items.len != num_layers) return error.InvalidConfig;
    const layer_kinds = try allocator.alloc(LayerKind, num_layers);
    errdefer allocator.free(layer_kinds);
    for (layer_arr.items, 0..) |item, i| {
        const name = switch (item) {
            .string => |s| s,
            else => return error.InvalidConfig,
        };
        layer_kinds[i] = if (std.mem.eql(u8, name, "conv"))
            .conv
        else if (std.mem.eql(u8, name, "full_attention"))
            .full_attention
        else if (std.mem.eql(u8, name, "sliding_attention"))
            .sliding_attention
        else
            return error.UnsupportedLayerType;
    }

    var full_theta: f64 = 1.0e6;
    var full_factor: f64 = 0.5;
    var sliding_theta: f64 = 10_000.0;
    var sliding_factor: f64 = 1.0;
    if (jsonObject(root, "rope_parameters")) |rp| {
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

    var outer_svh = true;
    var rot_in: usize = 128;
    var col_seed: u32 = SEED_COL;
    var col_off: u32 = 0;
    var row_seed: u32 = SEED_ROW;
    var qad_cfg = false;
    var qad_model_cfg = false;
    if (jsonObject(root, "quantization_config")) |qc| {
        if (jsonBool(qc, "outer_svh")) |b| outer_svh = b;
        if (jsonBool(qc, "qad")) |b| qad_cfg = b;
        if (jsonBool(qc, "qad_model")) |b| qad_model_cfg = b;
        if (jsonInt(qc, "rot_in")) |v| {
            if (v <= 0) return error.InvalidQuantConfig;
            rot_in = @intCast(v);
        }
        if (jsonInt(qc, "rot_out")) |v| {
            if (v != 1) return error.UnsupportedQuantRotation;
        }
        if (jsonInt(qc, "col_seed")) |v| col_seed = @truncate(@as(u64, @bitCast(v)));
        if (jsonInt(qc, "col_off")) |v| col_off = @truncate(@as(u64, @bitCast(v)));
        if (jsonInt(qc, "row_seed")) |v| row_seed = @truncate(@as(u64, @bitCast(v)));
        if (jsonString(qc, "activation_quant")) |aq| {
            if (!std.mem.eql(u8, aq, "pertok_sym_int8")) return error.UnsupportedActivationQuant;
        }
        if (qc.get("tile")) |tile_v| {
            switch (tile_v) {
                .array => |ta| {
                    if (ta.items.len != 2) return error.InvalidQuantConfig;
                    const th = switch (ta.items[0]) {
                        .integer => |v| v,
                        else => return error.InvalidQuantConfig,
                    };
                    const tw = switch (ta.items[1]) {
                        .integer => |v| v,
                        else => return error.InvalidQuantConfig,
                    };
                    if (th != TILE_H or tw != TILE_W) return error.InvalidQuantConfig;
                },
                else => return error.InvalidQuantConfig,
            }
        }
    }
    if (outer_svh) {
        if (!std.math.isPowerOfTwo(rot_in) or rot_in > qad.MAX_ROTATION_TILE) return error.UnsupportedQuantRotation;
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
        .use_sandwich_norm = jsonBool(root, "use_sandwich_norm") orelse true,
        .tie_word_embeddings = jsonBool(root, "tie_word_embeddings") orelse true,
        .layer_kinds = layer_kinds,
        .outer_svh = outer_svh,
        .rot_in = rot_in,
        .col_seed = col_seed,
        .col_off = col_off,
        .row_seed = row_seed,
        .qad = qad_cfg,
        .qad_model = qad_model_cfg,
    };
}

// ---------------------------------------------------------------------------
// Portable read-only safetensors reader (std.posix mmap, Mac + Linux)
// ---------------------------------------------------------------------------
const DType = enum {
    f16,
    bf16,
    f32,
    f64,
    i8,
    u8,
    i16,
    u16,
    i32,
    u32,
    i64,
    u64,

    fn fromStr(s: []const u8) !DType {
        if (std.mem.eql(u8, s, "F16")) return .f16;
        if (std.mem.eql(u8, s, "BF16")) return .bf16;
        if (std.mem.eql(u8, s, "F32")) return .f32;
        if (std.mem.eql(u8, s, "F64")) return .f64;
        if (std.mem.eql(u8, s, "I8")) return .i8;
        if (std.mem.eql(u8, s, "U8")) return .u8;
        if (std.mem.eql(u8, s, "I16")) return .i16;
        if (std.mem.eql(u8, s, "U16")) return .u16;
        if (std.mem.eql(u8, s, "I32")) return .i32;
        if (std.mem.eql(u8, s, "U32")) return .u32;
        if (std.mem.eql(u8, s, "I64")) return .i64;
        if (std.mem.eql(u8, s, "U64")) return .u64;
        return error.UnsupportedDType;
    }

    fn byteSize(self: DType) usize {
        return switch (self) {
            .i8, .u8 => 1,
            .f16, .bf16, .i16, .u16 => 2,
            .f32, .i32, .u32 => 4,
            .f64, .i64, .u64 => 8,
        };
    }
};

const TensorMeta = struct {
    name: []u8,
    dtype: DType,
    shape: [8]usize,
    ndim: u8,
    data_off_start: usize,
    data_off_end: usize,

    fn shapeSlice(self: *const TensorMeta) []const usize {
        return self.shape[0..self.ndim];
    }

    fn numel(self: *const TensorMeta) usize {
        var n: usize = 1;
        for (self.shape[0..self.ndim]) |d| n *= d;
        return n;
    }
};

const SafetensorsFile = struct {
    allocator: Allocator,
    mapped: []align(std.heap.page_size_min) const u8,
    payload_start: usize,
    tensors: []TensorMeta,
    name_map: std.StringHashMap(usize),

    fn open(allocator: Allocator, io: std.Io, path: []const u8) !SafetensorsFile {
        const file = if (std.fs.path.isAbsolute(path))
            try std.Io.Dir.openFileAbsolute(io, path, .{})
        else
            try std.Io.Dir.cwd().openFile(io, path, .{});
        defer file.close(io);

        const st = try file.stat(io);
        if (st.size < 8) return error.InvalidSafetensors;
        const file_size: usize = @intCast(st.size);
        const mapped = try std.posix.mmap(
            null,
            file_size,
            .{ .READ = true },
            .{ .TYPE = .PRIVATE },
            file.handle,
            0,
        );
        errdefer std.posix.munmap(mapped);

        const header_len = std.mem.readInt(u64, mapped[0..8], .little);
        if (header_len > file_size - 8) return error.InvalidSafetensors;
        const payload_start: usize = 8 + @as(usize, @intCast(header_len));
        const payload_len = file_size - payload_start;

        const parsed = try std.json.parseFromSlice(std.json.Value, allocator, mapped[8..payload_start], .{});
        defer parsed.deinit();
        const root = switch (parsed.value) {
            .object => |obj| obj,
            else => return error.InvalidSafetensors,
        };

        var list = std.ArrayList(TensorMeta).empty;
        errdefer {
            for (list.items) |tm| allocator.free(tm.name);
            list.deinit(allocator);
        }
        var name_map = std.StringHashMap(usize).init(allocator);
        errdefer name_map.deinit();

        var it = root.iterator();
        while (it.next()) |entry| {
            const name = entry.key_ptr.*;
            if (std.mem.eql(u8, name, "__metadata__")) continue;
            const obj = switch (entry.value_ptr.*) {
                .object => |o| o,
                else => return error.InvalidSafetensors,
            };
            const dtype = try DType.fromStr(switch (obj.get("dtype") orelse return error.InvalidSafetensors) {
                .string => |s| s,
                else => return error.InvalidSafetensors,
            });
            const shape_arr = switch (obj.get("shape") orelse return error.InvalidSafetensors) {
                .array => |a| a,
                else => return error.InvalidSafetensors,
            };
            if (shape_arr.items.len > 8) return error.UnsupportedShapeRank;
            var shape: [8]usize = @splat(0);
            for (shape_arr.items, 0..) |dim_v, idx| {
                const dim_i = switch (dim_v) {
                    .integer => |v| v,
                    else => return error.InvalidSafetensors,
                };
                if (dim_i < 0) return error.InvalidSafetensors;
                shape[idx] = @intCast(dim_i);
            }
            const off_arr = switch (obj.get("data_offsets") orelse return error.InvalidSafetensors) {
                .array => |a| a,
                else => return error.InvalidSafetensors,
            };
            if (off_arr.items.len != 2) return error.InvalidSafetensors;
            const off0_i = switch (off_arr.items[0]) {
                .integer => |v| v,
                else => return error.InvalidSafetensors,
            };
            const off1_i = switch (off_arr.items[1]) {
                .integer => |v| v,
                else => return error.InvalidSafetensors,
            };
            if (off0_i < 0 or off1_i < off0_i) return error.InvalidSafetensors;
            const off0: usize = @intCast(off0_i);
            const off1: usize = @intCast(off1_i);
            if (off1 > payload_len) return error.InvalidSafetensors;

            const name_dup = try allocator.dupe(u8, name);
            errdefer allocator.free(name_dup);
            try list.append(allocator, .{
                .name = name_dup,
                .dtype = dtype,
                .shape = shape,
                .ndim = @intCast(shape_arr.items.len),
                .data_off_start = off0,
                .data_off_end = off1,
            });
            try name_map.put(name_dup, list.items.len - 1);
        }

        return .{
            .allocator = allocator,
            .mapped = mapped,
            .payload_start = payload_start,
            .tensors = try list.toOwnedSlice(allocator),
            .name_map = name_map,
        };
    }

    fn deinit(self: *SafetensorsFile) void {
        self.name_map.deinit();
        for (self.tensors) |tm| self.allocator.free(tm.name);
        self.allocator.free(self.tensors);
        std.posix.munmap(self.mapped);
        self.* = undefined;
    }

    fn get(self: *const SafetensorsFile, name: []const u8) ?*const TensorMeta {
        const idx = self.name_map.get(name) orelse return null;
        return &self.tensors[idx];
    }

    fn data(self: *const SafetensorsFile, meta: *const TensorMeta) []const u8 {
        const start = self.payload_start + meta.data_off_start;
        const end = self.payload_start + meta.data_off_end;
        return self.mapped[start..end];
    }
};

fn readFileAlloc(io: std.Io, allocator: Allocator, path: []const u8, max_bytes: usize) ![]u8 {
    const file = if (std.fs.path.isAbsolute(path))
        try std.Io.Dir.openFileAbsolute(io, path, .{})
    else
        try std.Io.Dir.cwd().openFile(io, path, .{});
    defer file.close(io);
    var fr = file.reader(io, &.{});
    return fr.interface.allocRemaining(allocator, .limited(max_bytes)) catch |err| switch (err) {
        error.ReadFailed => return fr.err.?,
        error.OutOfMemory, error.StreamTooLong => |e| return e,
    };
}

fn tensorReadElemF32(sf: *const SafetensorsFile, meta: *const TensorMeta, idx: usize) f32 {
    const raw = sf.data(meta);
    switch (meta.dtype) {
        .f32 => {
            const off = idx * 4;
            return @bitCast(std.mem.readInt(u32, raw[off..][0..4], .little));
        },
        .f16 => {
            const off = idx * 2;
            const bits = std.mem.readInt(u16, raw[off..][0..2], .little);
            const h: f16 = @bitCast(bits);
            return @floatCast(h);
        },
        .bf16 => {
            const off = idx * 2;
            const bits: u32 = @as(u32, std.mem.readInt(u16, raw[off..][0..2], .little)) << 16;
            return @bitCast(bits);
        },
        .f64 => {
            const off = idx * 8;
            const d: f64 = @bitCast(std.mem.readInt(u64, raw[off..][0..8], .little));
            return @floatCast(d);
        },
        else => unreachable,
    }
}

fn tensorIsFloat(meta: *const TensorMeta) bool {
    return switch (meta.dtype) {
        .f32, .f16, .bf16, .f64 => true,
        else => false,
    };
}

fn loadTensorF32(allocator: Allocator, sf: *const SafetensorsFile, meta: *const TensorMeta) ![]f32 {
    if (!tensorIsFloat(meta)) return error.UnsupportedTensorDType;
    const n = meta.numel();
    const out = try allocator.alloc(f32, n);
    errdefer allocator.free(out);
    for (0..n) |i| out[i] = tensorReadElemF32(sf, meta, i);
    return out;
}

fn loadTensorI8(allocator: Allocator, sf: *const SafetensorsFile, meta: *const TensorMeta) ![]i8 {
    if (meta.dtype != .i8) return error.UnsupportedTensorDType;
    const raw = sf.data(meta);
    if (raw.len != meta.numel()) return error.InvalidSafetensors;
    const out = try allocator.alloc(i8, raw.len);
    for (raw, 0..) |b, i| out[i] = @bitCast(b);
    return out;
}

// ---------------------------------------------------------------------------
// HI2 v6 codec decode (u24 / plain families) for quantized checkpoints
// ---------------------------------------------------------------------------
const FAM_U24_TRI: u8 = 0;
const FAM_U24_IH4S: u8 = 1;
const FAM_U24_Q2Z: u8 = 2;
const FAM_U24_P3SUM: u8 = 3;
const FAM_U24_P4SUM: u8 = 4;
const FAM_PLAIN6: u8 = 5;
const FAM_PLAIN7: u8 = 7;
const FAM_PLAIN8: u8 = 6;

const U24_K0: [4]u32 = .{ 0x9C08B7, 0x21C301, 0xBE79B1, 0x93FDED };
const U24_K1: [4]u32 = .{ 0xA3BAE7, 0x541CA5, 0x64AA37, 0xB0A0D3 };
const DEFAULT_CB3_A: [8]i8 = .{ -38, -20, -10, -3, 3, 10, 20, 38 };
const DEFAULT_CB3_B: [8]i8 = .{ -21, -11, -5, -1, 1, 5, 11, 21 };
const DEFAULT_CB4_A: [16]i8 = .{ -54, -40, -30, -23, -17, -12, -7, -2, 2, 7, 12, 17, 23, 30, 40, 54 };
const DEFAULT_CB4_B: [16]i8 = .{ -26, -18, -14, -10, -7, -5, -3, -1, 1, 3, 5, 7, 10, 14, 18, 26 };

const CodeSpec = struct {
    code_id: u8,
    name: []const u8,
    n_words: u16,
    ks_c: u8,
    f_bits: u8,
    fam: u8,
    delta: u8,
    bpw_x100: u16,
    cb_pct: u16,
};

const CODES_V6 = [_]CodeSpec{
    .{ .code_id = 0, .name = "u24_tri_k1p5", .n_words = 12, .ks_c = 6, .f_bits = 0, .fam = 0, .delta = 0, .bpw_x100 = 150, .cb_pct = 100 },
    .{ .code_id = 1, .name = "u24_tri_k2", .n_words = 16, .ks_c = 8, .f_bits = 0, .fam = 0, .delta = 0, .bpw_x100 = 200, .cb_pct = 100 },
    .{ .code_id = 2, .name = "u24_tri_k2p5", .n_words = 20, .ks_c = 10, .f_bits = 0, .fam = 0, .delta = 0, .bpw_x100 = 250, .cb_pct = 100 },
    .{ .code_id = 3, .name = "u24_tri_f1_k2p5", .n_words = 20, .ks_c = 6, .f_bits = 1, .fam = 0, .delta = 4, .bpw_x100 = 250, .cb_pct = 100 },
    .{ .code_id = 4, .name = "u24_tri_f1_k2p5_d6", .n_words = 20, .ks_c = 6, .f_bits = 1, .fam = 0, .delta = 6, .bpw_x100 = 250, .cb_pct = 100 },
    .{ .code_id = 5, .name = "u24_tri_f1_k2p75_d4", .n_words = 22, .ks_c = 7, .f_bits = 1, .fam = 0, .delta = 4, .bpw_x100 = 275, .cb_pct = 100 },
    .{ .code_id = 6, .name = "u24_tri_f1_k3_d3", .n_words = 24, .ks_c = 8, .f_bits = 1, .fam = 0, .delta = 3, .bpw_x100 = 300, .cb_pct = 100 },
    .{ .code_id = 7, .name = "u24_tri_f1_k3", .n_words = 24, .ks_c = 8, .f_bits = 1, .fam = 0, .delta = 6, .bpw_x100 = 300, .cb_pct = 100 },
    .{ .code_id = 8, .name = "u24_tri_k3", .n_words = 24, .ks_c = 12, .f_bits = 0, .fam = 0, .delta = 0, .bpw_x100 = 300, .cb_pct = 100 },
    .{ .code_id = 9, .name = "u24_tri_f2_k4_d2", .n_words = 32, .ks_c = 8, .f_bits = 2, .fam = 0, .delta = 2, .bpw_x100 = 400, .cb_pct = 100 },
    .{ .code_id = 10, .name = "u24_tri_f2_k4p25_d2", .n_words = 34, .ks_c = 9, .f_bits = 2, .fam = 0, .delta = 2, .bpw_x100 = 425, .cb_pct = 100 },
    .{ .code_id = 11, .name = "u24_ih4s_k3p5_d3", .n_words = 28, .ks_c = 6, .f_bits = 2, .fam = 1, .delta = 3, .bpw_x100 = 350, .cb_pct = 100 },
    .{ .code_id = 12, .name = "u24_ih4s_k3p5", .n_words = 28, .ks_c = 6, .f_bits = 2, .fam = 1, .delta = 4, .bpw_x100 = 350, .cb_pct = 100 },
    .{ .code_id = 13, .name = "u24_q2z_k4", .n_words = 32, .ks_c = 8, .f_bits = 2, .fam = 2, .delta = 4, .bpw_x100 = 400, .cb_pct = 100 },
    .{ .code_id = 14, .name = "u24_p3sum_k2", .n_words = 16, .ks_c = 8, .f_bits = 0, .fam = 3, .delta = 0, .bpw_x100 = 200, .cb_pct = 100 },
    .{ .code_id = 15, .name = "u24_p3sum_k2p75", .n_words = 22, .ks_c = 7, .f_bits = 1, .fam = 3, .delta = 16, .bpw_x100 = 275, .cb_pct = 100 },
    .{ .code_id = 16, .name = "u24_p3sum_k3", .n_words = 24, .ks_c = 8, .f_bits = 1, .fam = 3, .delta = 20, .bpw_x100 = 300, .cb_pct = 100 },
    .{ .code_id = 17, .name = "u24_p3sum_k3p25", .n_words = 26, .ks_c = 9, .f_bits = 1, .fam = 3, .delta = 16, .bpw_x100 = 325, .cb_pct = 100 },
    .{ .code_id = 18, .name = "u24_p3sum_k3p75", .n_words = 30, .ks_c = 7, .f_bits = 2, .fam = 3, .delta = 10, .bpw_x100 = 375, .cb_pct = 100 },
    .{ .code_id = 19, .name = "u24_p4sum_k3", .n_words = 24, .ks_c = 8, .f_bits = 1, .fam = 4, .delta = 20, .bpw_x100 = 300, .cb_pct = 100 },
    .{ .code_id = 20, .name = "u24_p4sum_k3p25", .n_words = 26, .ks_c = 9, .f_bits = 1, .fam = 4, .delta = 16, .bpw_x100 = 325, .cb_pct = 100 },
    .{ .code_id = 21, .name = "u24_p4sum_k4p25", .n_words = 34, .ks_c = 9, .f_bits = 2, .fam = 4, .delta = 10, .bpw_x100 = 425, .cb_pct = 100 },
    .{ .code_id = 22, .name = "plain6", .n_words = 48, .ks_c = 0, .f_bits = 0, .fam = 5, .delta = 0, .bpw_x100 = 600, .cb_pct = 100 },
    .{ .code_id = 23, .name = "plain8", .n_words = 64, .ks_c = 0, .f_bits = 0, .fam = 6, .delta = 0, .bpw_x100 = 800, .cb_pct = 100 },
    .{ .code_id = 24, .name = "u24_p3sum_f3", .n_words = 40, .ks_c = 8, .f_bits = 3, .fam = 3, .delta = 6, .bpw_x100 = 500, .cb_pct = 100 },
    .{ .code_id = 25, .name = "u24_p4sum_f3", .n_words = 40, .ks_c = 8, .f_bits = 3, .fam = 4, .delta = 8, .bpw_x100 = 500, .cb_pct = 100 },
    .{ .code_id = 26, .name = "u24_p3sum_f3_k5p25", .n_words = 42, .ks_c = 9, .f_bits = 3, .fam = 3, .delta = 6, .bpw_x100 = 525, .cb_pct = 125 },
    .{ .code_id = 27, .name = "u24_p4sum_f3_k5p25", .n_words = 42, .ks_c = 9, .f_bits = 3, .fam = 4, .delta = 8, .bpw_x100 = 525, .cb_pct = 100 },
    .{ .code_id = 28, .name = "u24_p3sum_f4", .n_words = 48, .ks_c = 8, .f_bits = 4, .fam = 3, .delta = 3, .bpw_x100 = 600, .cb_pct = 100 },
    .{ .code_id = 29, .name = "u24_p4sum_f4", .n_words = 48, .ks_c = 8, .f_bits = 4, .fam = 4, .delta = 4, .bpw_x100 = 600, .cb_pct = 100 },
    .{ .code_id = 30, .name = "u24_p3sum_f5", .n_words = 56, .ks_c = 8, .f_bits = 5, .fam = 3, .delta = 2, .bpw_x100 = 700, .cb_pct = 150 },
    .{ .code_id = 31, .name = "u24_p4sum_f5", .n_words = 56, .ks_c = 8, .f_bits = 5, .fam = 4, .delta = 2, .bpw_x100 = 700, .cb_pct = 100 },
    .{ .code_id = 32, .name = "plain7", .n_words = 56, .ks_c = 0, .f_bits = 0, .fam = 7, .delta = 0, .bpw_x100 = 700, .cb_pct = 100 },
};

fn codeSpec(cid: u8) !CodeSpec {
    if (cid >= CODES_V6.len) return error.UnknownHi2V6CodeId;
    return CODES_V6[cid];
}

fn scaleCb3Table(default_vals: [8]i8, cb_pct: u16) [8]i8 {
    if (cb_pct == 100) return default_vals;
    var out: [8]i8 = undefined;
    for (default_vals, 0..) |v, i| {
        const neg = v < 0;
        const abs_v: u32 = @intCast(if (neg) -@as(i32, v) else @as(i32, v));
        const prod: u32 = abs_v * @as(u32, cb_pct);
        var q: u32 = prod / 100;
        const rem: u32 = prod % 100;
        if (rem > 50 or (rem == 50 and (q & 1) == 1)) q += 1;
        const signed: i32 = if (neg) -@as(i32, @intCast(q)) else @as(i32, @intCast(q));
        out[i] = @intCast(std.math.clamp(signed, -127, 127));
    }
    return out;
}

fn unpackWordToI8(word: u32, dst: *[4]i8) void {
    dst[0] = @bitCast(@as(u8, @truncate(word)));
    dst[1] = @bitCast(@as(u8, @truncate(word >> 8)));
    dst[2] = @bitCast(@as(u8, @truncate(word >> 16)));
    dst[3] = @bitCast(@as(u8, @truncate(word >> 24)));
}

fn streamBit(words: []const u32, total_bits: u32, pos: i64) u32 {
    const idx: usize = @intCast(@mod(pos, @as(i64, total_bits)));
    return (words[idx >> 5] >> @intCast(31 - (idx & 31))) & 1;
}

fn fineWordScalar(wf: []const u32, fb: u8, t: usize) u32 {
    if (fb == 0) return 0;
    const bit_pos: usize = t * @as(usize, fb);
    const wi: usize = bit_pos >> 3;
    const sb: u5 = @intCast(bit_pos & 7);
    const lo_b: u8 = @min(fb, 8 - @as(u8, sb));
    const lo_mask_byte: u32 = if (lo_b >= 8) 0xFF else ((@as(u32, 1) << @intCast(lo_b)) - 1);
    const lo_m: u32 = lo_mask_byte * 0x01010101;
    var val: u32 = (wf[wi] >> sb) & lo_m;
    if (lo_b < fb) {
        const hi_b: u8 = fb - lo_b;
        const hi_mask_byte: u32 = (@as(u32, 1) << @intCast(hi_b)) - 1;
        const hi_m: u32 = (hi_mask_byte << @intCast(lo_b)) * 0x01010101;
        val |= (wf[wi + 1] << @intCast(lo_b)) & hi_m;
    }
    return val;
}

fn decodeTileV6(
    cid: u8,
    words: []const u32,
    cb3_a: ?[8]i8,
    cb3_b: ?[8]i8,
    out_i8: *[TILE_ELEMS]i8,
) !void {
    const spec = try codeSpec(cid);
    if (words.len != spec.n_words) return error.InvalidHi2V6TileWords;

    switch (spec.fam) {
        FAM_PLAIN6 => {
            for (0..16) |g| {
                const w0 = words[3 * g];
                const w1 = words[3 * g + 1];
                const w2 = words[3 * g + 2];
                const us = [4]u32{
                    w0 & 0x3F3F3F3F,
                    ((w0 >> 6) & 0x03030303) | ((w1 & 0x0F0F0F0F) << 2),
                    ((w1 >> 4) & 0x0F0F0F0F) | ((w2 & 0x03030303) << 4),
                    (w2 >> 2) & 0x3F3F3F3F,
                };
                for (us, 0..) |u, p| {
                    const q_w: u32 = ((u | 0x80808080) -% 0x20202020) ^ 0x80808080;
                    var lanes: [4]i8 = undefined;
                    unpackWordToI8(q_w, &lanes);
                    out_i8[(g * 4 + p) * 4 ..][0..4].* = lanes;
                }
            }
            return;
        },
        FAM_PLAIN7 => {
            for (0..8) |g| {
                const ws = words[7 * g ..][0..7];
                const us = [8]u32{
                    ws[0] & 0x7F7F7F7F,
                    ((ws[0] >> 7) & 0x01010101) | ((ws[1] << 1) & 0x7E7E7E7E),
                    ((ws[1] >> 6) & 0x03030303) | ((ws[2] << 2) & 0x7C7C7C7C),
                    ((ws[2] >> 5) & 0x07070707) | ((ws[3] << 3) & 0x78787878),
                    ((ws[3] >> 4) & 0x0F0F0F0F) | ((ws[4] << 4) & 0x70707070),
                    ((ws[4] >> 3) & 0x1F1F1F1F) | ((ws[5] << 5) & 0x60606060),
                    ((ws[5] >> 2) & 0x3F3F3F3F) | ((ws[6] << 6) & 0x40404040),
                    (ws[6] >> 1) & 0x7F7F7F7F,
                };
                for (us, 0..) |u, p| {
                    const q_w: u32 = ((u | 0x80808080) -% 0x40404040) ^ 0x80808080;
                    var lanes: [4]i8 = undefined;
                    unpackWordToI8(q_w, &lanes);
                    out_i8[(g * 8 + p) * 4 ..][0..4].* = lanes;
                }
            }
            return;
        },
        FAM_PLAIN8 => {
            for (0..64) |t| {
                var lanes: [4]i8 = undefined;
                unpackWordToI8(words[t], &lanes);
                for (&lanes) |*v| {
                    if (v.* == -128) v.* = -127;
                }
                out_i8[t * 4 ..][0..4].* = lanes;
            }
            return;
        },
        else => {},
    }

    const ks_c: u32 = spec.ks_c;
    const fb: u8 = spec.f_bits;
    const delta: u32 = spec.delta;
    const wc: usize = (@as(usize, 64) * ks_c + 31) / 32;
    const bc: u32 = 64 * ks_c;
    const w_coarse = words[0..wc];
    const w_fine = words[wc..];

    const c_a = cb3_a orelse scaleCb3Table(DEFAULT_CB3_A, spec.cb_pct);
    const c_b = cb3_b orelse scaleCb3Table(DEFAULT_CB3_B, spec.cb_pct);
    const sym: u32 = if (fb > 0) ((@as(u32, 1) << @intCast(fb)) - 1) else 0;
    const bias_asym: i32 = if (fb >= 3) (@as(i32, 1) << @intCast(fb - 1)) else 0;

    for (0..64) |t| {
        const end_pos: i64 = @intCast((t + 1) * ks_c);
        var x: u32 = 0;
        for (0..24) |off| {
            const bit = streamBit(w_coarse, bc, end_pos - 24 + @as(i64, @intCast(off)));
            x = (x << 1) | bit;
        }
        const p = t & 3;
        const a: u32 = x *% U24_K0[p];
        const fw: u32 = fineWordScalar(w_fine, fb, t);

        var lanes: [4]i8 = undefined;
        switch (spec.fam) {
            FAM_U24_TRI => {
                const hi = (a >> 4) & 0x0F0F0F0F;
                const lo = a & 0x0F0F0F0F;
                const hi_t = hi +% (fw *% (2 * delta)) +% 0x80808080;
                const lo_t = lo +% ((delta * sym) *% 0x01010101);
                unpackWordToI8((hi_t -% lo_t) ^ 0x80808080, &lanes);
            },
            FAM_U24_IH4S => {
                const b: u32 = x *% U24_K1[p];
                const pos = (a & 0x0F0F0F0F) +% ((a >> 4) & 0x0F0F0F0F);
                const neg = (b & 0x0F0F0F0F) +% ((b >> 4) & 0x0F0F0F0F);
                const hi_t = pos +% (fw *% (2 * delta)) +% 0x80808080;
                const lo_t = neg +% ((delta * sym) *% 0x01010101);
                unpackWordToI8((hi_t -% lo_t) ^ 0x80808080, &lanes);
            },
            FAM_U24_Q2Z => {
                const c = (a & 0x0F0F0F0F) +% ((a >> 4) & 0x0F0F0F0F);
                const r_w = c +% (fw << 2);
                unpackWordToI8(((r_w | 0x80808080) -% 0x15151515) ^ 0x80808080, &lanes);
            },
            FAM_U24_P3SUM, FAM_U24_P4SUM => {
                for (0..4) |lane| {
                    const sh: u5 = @intCast(8 * lane);
                    const bk: usize = @intCast((a >> sh) & 0xFF);
                    var val: i32 = if (spec.fam == FAM_U24_P3SUM)
                        @as(i32, c_a[(bk >> 5) & 7]) + @as(i32, c_b[(bk >> 1) & 7])
                    else
                        @as(i32, DEFAULT_CB4_A[(bk >> 4) & 15]) + @as(i32, DEFAULT_CB4_B[bk & 15]);
                    const fw_lane: i32 = @intCast((fw >> sh) & 0xFF);
                    if (fb >= 3) {
                        val += @as(i32, @intCast(delta)) * (fw_lane - bias_asym);
                    } else if (fb > 0) {
                        val += @as(i32, @intCast(delta)) * (2 * fw_lane - @as(i32, @intCast(sym)));
                    }
                    lanes[lane] = @intCast(std.math.clamp(val, -127, 127));
                }
            },
            else => return error.UnknownHi2V6CodeFamily,
        }
        out_i8[t * 4 ..][0..4].* = lanes;
    }
}

const DecodedQ8 = struct {
    codes: []i8,
    row_scale: []f32,
};

fn decodeHi2V6Projection(
    allocator: Allocator,
    sf: *const SafetensorsFile,
    prefix: []const u8,
    rows: usize,
    cols: usize,
    cfg: *const Lfm3ModelConfig,
) !DecodedQ8 {
    var namebuf: [320]u8 = undefined;
    const rs_name = try std.fmt.bufPrint(&namebuf, "{s}.hi2v6_row_scale", .{prefix});
    const rs_meta = sf.get(rs_name) orelse return error.MissingHi2V6Tensor;
    if (rs_meta.dtype != .f32 or rs_meta.numel() != rows) return error.InvalidHi2V6RowScale;
    const row_scale = try loadTensorF32(allocator, sf, rs_meta);
    errdefer allocator.free(row_scale);

    const ids_name = try std.fmt.bufPrint(&namebuf, "{s}.hi2v6_tile_code_id", .{prefix});
    const ids_meta = sf.get(ids_name) orelse return error.MissingHi2V6Tensor;
    if (ids_meta.dtype != .u8) return error.InvalidHi2V6TileIndexShape;
    const ids = sf.data(ids_meta);
    if (ids.len == 0) return error.InvalidHi2V6TileIndexShape;

    const codes_name = try std.fmt.bufPrint(&namebuf, "{s}.hi2v6_codes", .{prefix});
    const codes_meta = sf.get(codes_name) orelse return error.MissingHi2V6Tensor;
    if (codes_meta.dtype != .i32 and codes_meta.dtype != .u32) return error.InvalidHi2V6Codes;
    const n_words_total = codes_meta.numel();
    const codes_bytes = sf.data(codes_meta);
    if (codes_bytes.len != n_words_total * 4) return error.InvalidHi2V6Codes;
    var codes_owned: ?[]u32 = null;
    defer if (codes_owned) |c| allocator.free(c);
    const codes_words: []const u32 = if (@intFromPtr(codes_bytes.ptr) % @alignOf(u32) == 0)
        @as([*]const u32, @ptrCast(@alignCast(codes_bytes.ptr)))[0..n_words_total]
    else blk: {
        const tmp = try allocator.alloc(u32, n_words_total);
        for (0..n_words_total) |i| tmp[i] = std.mem.readInt(u32, codes_bytes[i * 4 ..][0..4], .little);
        codes_owned = tmp;
        break :blk tmp;
    };

    var blk_name: [320]u8 = undefined;
    const blk_name2 = try std.fmt.bufPrint(&blk_name, "{s}.hi2v6_blk_scale", .{prefix});
    if (sf.get(blk_name2) != null) return error.UnsupportedHi2V6BlkScale;

    var cb3_a_opt: ?[8]i8 = null;
    var cb3_b_opt: ?[8]i8 = null;
    var cb3_name: [320]u8 = undefined;
    if (sf.get(try std.fmt.bufPrint(&cb3_name, "{s}.hi2v6_cb3_a", .{prefix}))) |ma| {
        const raw = sf.data(ma);
        if (ma.dtype != .i8 or raw.len != 8) return error.InvalidHi2V6Cb3;
        var arr: [8]i8 = undefined;
        for (raw, 0..) |b, i| arr[i] = @bitCast(b);
        cb3_a_opt = arr;
    }
    if (sf.get(try std.fmt.bufPrint(&cb3_name, "{s}.hi2v6_cb3_b", .{prefix}))) |mb| {
        const raw = sf.data(mb);
        if (mb.dtype != .i8 or raw.len != 8) return error.InvalidHi2V6Cb3;
        var arr: [8]i8 = undefined;
        for (raw, 0..) |b, i| arr[i] = @bitCast(b);
        cb3_b_opt = arr;
    }

    if (rows % TILE_H != 0 or cols % TILE_W != 0) return error.InvalidHi2V6Shape;
    if (cfg.outer_svh and (cols % cfg.rot_in) != 0) return error.InvalidHi2V6Rotation;
    const n_rt = rows / TILE_H;
    const n_kt = cols / TILE_W;
    const per_strip = ids.len == n_rt;
    const per_tile = ids.len == n_rt * n_kt;
    if (!per_strip and !per_tile) return error.InvalidHi2V6TileIndexShape;

    const out = try allocator.alloc(i8, rows * cols);
    errdefer allocator.free(out);
    var tile: [TILE_ELEMS]i8 = undefined;
    var word_pos: usize = 0;
    for (0..n_rt) |rt| {
        for (0..n_kt) |kt| {
            const cid = if (per_strip) ids[rt] else ids[rt * n_kt + kt];
            const spec = try codeSpec(cid);
            if (word_pos + spec.n_words > codes_words.len) return error.InvalidHi2V6CodesLength;
            try decodeTileV6(cid, codes_words[word_pos..][0..spec.n_words], cb3_a_opt, cb3_b_opt, &tile);
            word_pos += spec.n_words;
            for (0..TILE_H) |tr| {
                const dst_row = (rt * TILE_H + tr) * cols + kt * TILE_W;
                @memcpy(out[dst_row..][0..TILE_W], tile[tr * TILE_W ..][0..TILE_W]);
            }
        }
    }
    if (word_pos != codes_words.len) return error.InvalidHi2V6CodesLength;
    return .{ .codes = out, .row_scale = row_scale };
}

/// HI2 v6 column sign: `((seed ^ idx) * 2654435761) >> 31` (matches
/// `kir_compute.colSign` and `hi2_v6.pwSgnF64`).
fn hi2ColSign(idx: u32, seed: u32) f64 {
    const h: u32 = (seed ^ idx) *% 2654435761;
    return if ((h >> 31) != 0) -1.0 else 1.0;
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
                const b = buf[i + h + j];
                buf[i + j] = a + b;
                buf[i + h + j] = a - b;
            }
        }
    }
    const scale: f64 = 1.0 / @sqrt(@as(f64, @floatFromInt(n)));
    for (buf) |*v| v.* *= scale;
}

/// Forward HI2 v6 weight/activation rotation: column signs, then normalized
/// per-tile FWHT with f64 intermediates. `row.len` must be a multiple of `tile`.
fn rotateHi2RowInPlace(row: []f32, col_off: u32, col_seed: u32, tile: usize) !void {
    if (tile < 2 or tile > qad.MAX_ROTATION_TILE or !std.math.isPowerOfTwo(tile)) return error.InvalidRotationTile;
    if (row.len == 0 or (row.len % tile) != 0) return error.InvalidRotationLength;
    var tmp: [qad.MAX_ROTATION_TILE]f64 = undefined;
    var base: usize = 0;
    while (base < row.len) : (base += tile) {
        for (0..tile) |j| {
            const idx: u32 = col_off +% @as(u32, @intCast(base + j));
            tmp[j] = @as(f64, row[base + j]) * hi2ColSign(idx, col_seed);
        }
        fwhtNormalizedF64(tmp[0..tile]);
        for (0..tile) |j| row[base + j] = @floatCast(tmp[j]);
    }
}

fn rotateHi2ActivationInPlace(
    x: []f32,
    rows: usize,
    cols: usize,
    col_off: u32,
    col_seed: u32,
    tile: usize,
) !void {
    if (x.len != rows * cols) return error.InvalidInputShape;
    for (0..rows) |r| {
        try rotateHi2RowInPlace(x[r * cols ..][0..cols], col_off, col_seed, tile);
    }
}

/// qad_run applies its own activation rotation `R_qad = H S_qad` inside each
/// quantized projection before the matmul. HI2 v6 bitstreams store weights in
/// `R_hi2 = H S_hi2` basis. Encoding a projection input as
/// `x_wrapped = R_qad^{-1} R_hi2 x = S_qad S_hi2 x` makes qad_run see exactly
/// `R_hi2 x`, consuming the checkpoint's q_i8 values unchanged. We recover
/// `S_qad` by probing `qad.rotateActivationInPlace` so this stays correct if
/// qad_run's internal sign hash changes.
fn computeWrapperSigns(
    allocator: Allocator,
    cols: usize,
    tile: usize,
    col_seed: u32,
    col_off: u32,
) ![]f32 {
    if (cols == 0 or (cols % tile) != 0) return error.InvalidRotationLength;
    const probe = try allocator.alloc(f32, cols);
    defer allocator.free(probe);
    @memset(probe, 1.0);
    try qad.rotateActivationInPlace(probe, 1, cols, col_seed, col_off, tile);
    const signs = try allocator.alloc(f32, cols);
    errdefer allocator.free(signs);
    var tmp: [qad.MAX_ROTATION_TILE]f64 = undefined;
    var base: usize = 0;
    while (base < cols) : (base += tile) {
        for (0..tile) |j| tmp[j] = @as(f64, probe[base + j]);
        fwhtNormalizedF64(tmp[0..tile]);
        for (0..tile) |j| {
            const qad_sign: f64 = if (tmp[j] < 0.0) -1.0 else 1.0;
            const idx: u32 = col_off +% @as(u32, @intCast(base + j));
            signs[base + j] = @floatCast(qad_sign * hi2ColSign(idx, col_seed));
        }
    }
    return signs;
}

fn quantizeDenseProjection(
    allocator: Allocator,
    sf: *const SafetensorsFile,
    meta: *const TensorMeta,
    rows: usize,
    cols: usize,
    cfg: *const Lfm3ModelConfig,
) !DecodedQ8 {
    if (meta.numel() != rows * cols) return error.TensorShapeMismatch;
    if (!tensorIsFloat(meta)) return error.UnsupportedTensorDType;
    if (cfg.outer_svh and cfg.rot_in > 1 and (cols % cfg.rot_in) != 0) return error.InvalidRotationLength;

    const codes = try allocator.alloc(i8, rows * cols);
    errdefer allocator.free(codes);
    const row_scale = try allocator.alloc(f32, rows);
    errdefer allocator.free(row_scale);
    const row = try allocator.alloc(f32, cols);
    defer allocator.free(row);

    for (0..rows) |r| {
        const base = r * cols;
        for (0..cols) |c| row[c] = tensorReadElemF32(sf, meta, base + c);
        if (cfg.outer_svh and cfg.rot_in > 1) {
            try rotateHi2RowInPlace(row, cfg.col_off, cfg.col_seed, cfg.rot_in);
        }
        var amax: f32 = 0.0;
        for (row) |v| amax = @max(amax, @abs(v));
        const scale: f32 = if (amax > 0.0 and std.math.isFinite(amax)) amax / 127.0 else 1.0;
        row_scale[r] = scale;
        for (row, 0..) |v, c| {
            const z = std.math.clamp(v / scale, -127.0, 127.0);
            const qf = qad.roundHalfEvenF32(z);
            codes[base + c] = @intFromFloat(qf);
        }
    }
    return .{ .codes = codes, .row_scale = row_scale };
}

// ---------------------------------------------------------------------------
// Model metadata and storage
// ---------------------------------------------------------------------------
const ProjRole = enum {
    q,
    k,
    v,
    gate,
    o,
    in_proj,
    out_proj,
    w1,
    w3,
    w2,
};

const ProjMeta = struct {
    rows: usize,
    cols: usize,
    qad_index: usize,
    layer_idx: u16,
    role: ProjRole,
    dense_tensor: ?usize = null,
};

fn projPrefix(buf: []u8, pm: ProjMeta) ![]const u8 {
    const suffix = switch (pm.role) {
        .q => "self_attn.q_proj",
        .k => "self_attn.k_proj",
        .v => "self_attn.v_proj",
        .gate => "self_attn.gate_proj",
        .o => "self_attn.o_proj",
        .in_proj => "conv.in_proj",
        .out_proj => "conv.out_proj",
        .w1 => "feed_forward.w1",
        .w3 => "feed_forward.w3",
        .w2 => "feed_forward.w2",
    };
    return std.fmt.bufPrint(buf, "model.layers.{d}.{s}", .{ pm.layer_idx, suffix });
}

const LayerMeta = struct {
    kind: LayerKind,
    attn: [5]usize,
    conv: [2]usize,
    w1: usize,
    w3: usize,
    w2: usize,
};

const LayerWeights = struct {
    op_norm: []f32,
    post_op_norm: ?[]f32,
    ffn_norm: []f32,
    post_ffn_norm: ?[]f32,
    conv_w: ?[]f32,
    q_norm: ?[]f32,
    k_norm: ?[]f32,
};

fn freeLayerWeights(allocator: Allocator, lw: *LayerWeights) void {
    if (lw.op_norm.len > 0) allocator.free(lw.op_norm);
    if (lw.post_op_norm) |s| allocator.free(s);
    if (lw.ffn_norm.len > 0) allocator.free(lw.ffn_norm);
    if (lw.post_ffn_norm) |s| allocator.free(s);
    if (lw.conv_w) |s| allocator.free(s);
    if (lw.q_norm) |s| allocator.free(s);
    if (lw.k_norm) |s| allocator.free(s);
    lw.* = undefined;
}

const AttnCache = struct {
    op_norm: ops.RmsNormForward,
    core: ops.Lfm3AttnCoreForward,
    post_op_norm: ?ops.RmsNormForward,
    ffn_norm: ops.RmsNormForward,
    swiglu: ops.SwiGluForward,
    post_ffn_norm: ?ops.RmsNormForward,
};

const ConvCache = struct {
    op_norm: ops.RmsNormForward,
    short_conv: ops.ShortConvForward,
    post_op_norm: ?ops.RmsNormForward,
    ffn_norm: ops.RmsNormForward,
    swiglu: ops.SwiGluForward,
    post_ffn_norm: ?ops.RmsNormForward,
};

const LayerCache = union(enum) {
    attn: AttnCache,
    conv: ConvCache,
};

const ForwardCache = struct {
    backing: Allocator,
    arena: std.heap.ArenaAllocator,
    tokens: usize,
    token_ids: []u32,
    layers: []LayerCache,
    final_norm: ops.RmsNormForward,

    fn deinit(self: *ForwardCache) void {
        const alloc = self.backing;
        self.arena.deinit();
        alloc.destroy(self);
    }
};

pub const DenseStage = enum { embedding, layer, final_norm };

pub const DenseObserver = struct {
    ctx: *anyopaque,
    onHidden: *const fn (ctx: *anyopaque, stage: DenseStage, layer_index: usize, hidden: []const f32) anyerror!void,
};

const BuildCtx = struct {
    allocator: Allocator,
    cfg: *const Lfm3ModelConfig,
    sf: *const SafetensorsFile,
    kind: CheckpointKind,
    projs: []const ProjMeta,
    tmp_codes: ?[]i8 = null,
    tmp_row_scale: ?[]f32 = null,

    fn freeTmp(self: *BuildCtx) void {
        if (self.tmp_codes) |c| self.allocator.free(c);
        if (self.tmp_row_scale) |s| self.allocator.free(s);
        self.tmp_codes = null;
        self.tmp_row_scale = null;
    }
};

fn loadLayerCb(ctx_opaque: *anyopaque, layer_index: usize) anyerror!qad.LayerLoadSpec {
    const ctx: *BuildCtx = @ptrCast(@alignCast(ctx_opaque));
    ctx.freeTmp();
    if (layer_index >= ctx.projs.len) return error.InvalidLayerIndex;
    const pm = ctx.projs[layer_index];
    var decoded: DecodedQ8 = undefined;
    switch (ctx.kind) {
        .hi2_v6 => {
            var namebuf: [320]u8 = undefined;
            const prefix = try projPrefix(&namebuf, pm);
            decoded = try decodeHi2V6Projection(ctx.allocator, ctx.sf, prefix, pm.rows, pm.cols, ctx.cfg);
        },
        .dense => {
            const dense_idx = pm.dense_tensor orelse return error.MissingDenseTensor;
            const meta = &ctx.sf.tensors[dense_idx];
            decoded = try quantizeDenseProjection(ctx.allocator, ctx.sf, meta, pm.rows, pm.cols, ctx.cfg);
        },
    }
    ctx.tmp_codes = decoded.codes;
    ctx.tmp_row_scale = decoded.row_scale;
    return .{
        .rows = pm.rows,
        .cols = pm.cols,
        .codes = decoded.codes,
        .row_scale = decoded.row_scale,
        .scale_mult = null,
        .lut = IDENTITY_LUT[0..],
        .lut_lo = -128.0,
        .lut_hi = 128.0,
        .lut_trainable = true,
        .scale_trainable = true,
        .rot_in = if (ctx.cfg.outer_svh and ctx.cfg.rot_in > 1) ctx.cfg.rot_in else 0,
        .col_seed = ctx.cfg.col_seed,
        .col_off = ctx.cfg.col_off,
        .rfs_a = qad.QAD_RFS_A,
    };
}

fn findAnyHi2V6(sf: *const SafetensorsFile) bool {
    for (sf.tensors) |*tm| {
        if (std.mem.endsWith(u8, tm.name, ".hi2v6_codes")) return true;
    }
    return false;
}

fn vecDotF32(a: []const f32, b: []const f32) f32 {
    const V = @Vector(8, f32);
    var accv: V = @splat(0.0);
    var i: usize = 0;
    while (i + 8 <= a.len) : (i += 8) {
        const av: V = a[i..][0..8].*;
        const bv: V = b[i..][0..8].*;
        accv = @mulAdd(V, av, bv, accv);
    }
    var acc: f32 = @reduce(.Add, accv);
    while (i < a.len) : (i += 1) acc += a[i] * b[i];
    return acc;
}

pub const Lfm3QadModel = struct {
    allocator: Allocator,
    cfg: Lfm3ModelConfig,
    config_json: []u8,
    sf: SafetensorsFile,
    kind: CheckpointKind,
    embed: []f32,
    embed_norm: []f32,
    lm_head: ?[]f32,
    layer_weights: []LayerWeights,
    projs: []ProjMeta,
    layer_meta: []LayerMeta,
    wrapper_signs: []f32,
    qad_model: qad.Model,
    cache: ?*ForwardCache = null,

    pub fn model(self: *Lfm3QadModel) *qad.Model {
        return &self.qad_model;
    }

    pub fn engine(self: *Lfm3QadModel) qad.Engine {
        return .{
            .ctx = self,
            .forwardFn = engineForwardCb,
            .backwardFn = engineBackwardCb,
        };
    }

    /// Export this loaded HI2 v6 checkpoint as a complete QAD checkpoint
    /// directory (safetensors + config + QAD report).
    pub fn exportQad(
        self: *const Lfm3QadModel,
        io: std.Io,
        allocator: Allocator,
        out_dir: []const u8,
    ) !QadExportResult {
        return exportQadModelWithOptions(self, io, allocator, out_dir, .{});
    }

    pub fn exportQadWithOptions(
        self: *const Lfm3QadModel,
        io: std.Io,
        allocator: Allocator,
        out_dir: []const u8,
        options: QadExportOptions,
    ) !QadExportResult {
        return exportQadModelWithOptions(self, io, allocator, out_dir, options);
    }

    pub fn deinit(self: *Lfm3QadModel) void {
        if (self.cache) |c| {
            c.deinit();
            self.cache = null;
        }
        self.qad_model.deinit();
        self.allocator.free(self.embed);
        self.allocator.free(self.embed_norm);
        if (self.lm_head) |lm| self.allocator.free(lm);
        for (self.layer_weights) |*lw| freeLayerWeights(self.allocator, lw);
        self.allocator.free(self.layer_weights);
        self.allocator.free(self.projs);
        self.allocator.free(self.layer_meta);
        if (self.wrapper_signs.len > 0) self.allocator.free(self.wrapper_signs);
        self.allocator.free(self.config_json);
        self.cfg.deinit(self.allocator);
        self.sf.deinit();
        self.* = undefined;
    }

    fn lmHeadWeight(self: *const Lfm3QadModel) []const f32 {
        return self.lm_head orelse self.embed;
    }

    fn lmHeadMatmul(self: *const Lfm3QadModel, x: []const f32, tokens: usize, out: []f32) void {
        const vocab = self.cfg.vocab_size;
        const hidden = self.cfg.hidden_size;
        const w = self.lmHeadWeight();
        for (0..tokens) |t| {
            const xrow = x[t * hidden ..][0..hidden];
            const orow = out[t * vocab ..][0..vocab];
            for (0..vocab) |v| {
                orow[v] = vecDotF32(xrow, w[v * hidden ..][0..hidden]);
            }
        }
    }

    fn lmHeadBackwardToHidden(
        self: *const Lfm3QadModel,
        grad_logits: []const f32,
        tokens: usize,
        grad_x: []f32,
    ) void {
        const vocab = self.cfg.vocab_size;
        const hidden = self.cfg.hidden_size;
        const w = self.lmHeadWeight();
        @memset(grad_x, 0.0);
        const V = @Vector(8, f32);
        for (0..tokens) |t| {
            const gx = grad_x[t * hidden ..][0..hidden];
            const gl = grad_logits[t * vocab ..][0..vocab];
            for (0..vocab) |v| {
                const g = gl[v];
                if (g == 0.0) continue;
                const wrow = w[v * hidden ..][0..hidden];
                const gv: V = @splat(g);
                var h: usize = 0;
                while (h + 8 <= hidden) : (h += 8) {
                    const cur: V = gx[h..][0..8].*;
                    const wv: V = wrow[h..][0..8].*;
                    const res: [8]f32 = cur + gv * wv;
                    gx[h..][0..8].* = res;
                }
                while (h < hidden) : (h += 1) gx[h] += g * wrow[h];
            }
        }
    }

    fn denseMatmulQadLayer(layer: *const qad.Layer, x_rot: []const f32, tokens: usize, out: []f32) !void {
        const rows = layer.rows;
        const cols = layer.cols;
        if (x_rot.len != tokens * cols or out.len != tokens * rows) return error.InvalidShape;
        if (tokens == 2) {
            for (0..rows) |r| {
                const rs = layer.row_scale[r] * layer.scale_mult[r];
                const crow = layer.codes[r * cols ..][0..cols];
                var acc0: f32 = 0.0;
                var acc1: f32 = 0.0;
                if (layer.lut) |lut| {
                    for (0..cols) |c| {
                        const idx: usize = @as(u8, @bitCast(crow[c]));
                        const w = rs * lut[idx];
                        acc0 += x_rot[c] * w;
                        acc1 += x_rot[cols + c] * w;
                    }
                } else {
                    for (0..cols) |c| {
                        const w = rs * @as(f32, @floatFromInt(crow[c]));
                        acc0 += x_rot[c] * w;
                        acc1 += x_rot[cols + c] * w;
                    }
                }
                out[r] = acc0;
                out[rows + r] = acc1;
            }
        } else if (tokens == 1) {
            for (0..rows) |r| {
                const rs = layer.row_scale[r] * layer.scale_mult[r];
                const crow = layer.codes[r * cols ..][0..cols];
                var acc: f32 = 0.0;
                if (layer.lut) |lut| {
                    for (0..cols) |c| {
                        const idx: usize = @as(u8, @bitCast(crow[c]));
                        acc += x_rot[c] * (rs * lut[idx]);
                    }
                } else {
                    for (0..cols) |c| {
                        acc += x_rot[c] * (rs * @as(f32, @floatFromInt(crow[c])));
                    }
                }
                out[r] = acc;
            }
        } else {
            @memset(out, 0.0);
            for (0..rows) |r| {
                const rs = layer.row_scale[r] * layer.scale_mult[r];
                const crow = layer.codes[r * cols ..][0..cols];
                for (0..cols) |c| {
                    const w: f32 = if (layer.lut) |lut|
                        rs * lut[@as(usize, @as(u8, @bitCast(crow[c])))]
                    else
                        rs * @as(f32, @floatFromInt(crow[c]));
                    for (0..tokens) |t| out[t * rows + r] += x_rot[t * cols + c] * w;
                }
            }
        }
    }

    fn readRawElem(comptime dt: DType, raw: []const u8, idx: usize) f32 {
        return switch (dt) {
            .f32 => @bitCast(std.mem.readInt(u32, raw[idx * 4 ..][0..4], .little)),
            .f16 => blk: {
                const h: f16 = @bitCast(std.mem.readInt(u16, raw[idx * 2 ..][0..2], .little));
                break :blk @floatCast(h);
            },
            .bf16 => blk: {
                const bits: u32 = @as(u32, std.mem.readInt(u16, raw[idx * 2 ..][0..2], .little)) << 16;
                break :blk @bitCast(bits);
            },
            .f64 => blk: {
                const d: f64 = @bitCast(std.mem.readInt(u64, raw[idx * 8 ..][0..8], .little));
                break :blk @floatCast(d);
            },
            else => unreachable,
        };
    }

    fn denseMatmulRawTyped(
        comptime dt: DType,
        raw: []const u8,
        x: []const f32,
        tokens: usize,
        rows: usize,
        cols: usize,
        out: []f32,
    ) void {
        if (tokens == 2) {
            for (0..rows) |r| {
                const wbase = r * cols;
                var acc0: f32 = 0.0;
                var acc1: f32 = 0.0;
                for (0..cols) |c| {
                    const w = readRawElem(dt, raw, wbase + c);
                    acc0 += x[c] * w;
                    acc1 += x[cols + c] * w;
                }
                out[r] = acc0;
                out[rows + r] = acc1;
            }
        } else if (tokens == 1) {
            for (0..rows) |r| {
                const wbase = r * cols;
                var acc: f32 = 0.0;
                for (0..cols) |c| acc += x[c] * readRawElem(dt, raw, wbase + c);
                out[r] = acc;
            }
        } else {
            @memset(out, 0.0);
            for (0..rows) |r| {
                const wbase = r * cols;
                for (0..cols) |c| {
                    const w = readRawElem(dt, raw, wbase + c);
                    for (0..tokens) |t| out[t * rows + r] += x[t * cols + c] * w;
                }
            }
        }
    }

    /// Wrap an actual projection input through `R_qad^{-1} R_hi2` before
    /// handing it to qad_run, so qad_run's internal rotation lands in the HI2
    /// v6 basis where the checkpoint's q_i8 codes/row scales are defined.
    fn projectionForward(
        self: *const Lfm3QadModel,
        a: Allocator,
        ops_callbacks: qad.LayerOps,
        proj_idx: usize,
        x: []const f32,
        tokens: usize,
        out: []f32,
    ) !void {
        if (proj_idx >= self.projs.len) return error.InvalidLayerIndex;
        const pm = &self.projs[proj_idx];
        if (x.len != tokens * pm.cols or out.len != tokens * pm.rows) return error.InvalidShape;
        const layer = &self.qad_model.layers[pm.qad_index];
        if (layer.rows != pm.rows or layer.cols != pm.cols) return error.LayerShapeMismatch;
        if (layer.rot_in > 1) {
            if (self.wrapper_signs.len < pm.cols) return error.InvalidWrapperSigns;
            const wrapped = try a.alloc(f32, tokens * pm.cols);
            for (0..tokens) |t| {
                const src = x[t * pm.cols ..][0..pm.cols];
                const dst = wrapped[t * pm.cols ..][0..pm.cols];
                for (0..pm.cols) |c| dst[c] = src[c] * self.wrapper_signs[c];
            }
            try ops_callbacks.forwardFn(ops_callbacks.ctx, pm.qad_index, wrapped, tokens, pm.cols, out, pm.rows);
        } else {
            try ops_callbacks.forwardFn(ops_callbacks.ctx, pm.qad_index, x, tokens, pm.cols, out, pm.rows);
        }
    }

    /// qad_run's backward returns gradient w.r.t. the wrapped input; apply the
    /// transpose of the diagonal wrapper (same signs) to recover grad wrt the
    /// actual projection input.
    fn projectionBackward(
        self: *const Lfm3QadModel,
        ops_callbacks: qad.LayerOps,
        proj_idx: usize,
        grad_out: []const f32,
        tokens: usize,
        grad_x: []f32,
    ) !void {
        if (proj_idx >= self.projs.len) return error.InvalidLayerIndex;
        const pm = &self.projs[proj_idx];
        if (grad_out.len != tokens * pm.rows or grad_x.len != tokens * pm.cols) return error.InvalidShape;
        const layer = &self.qad_model.layers[pm.qad_index];
        if (layer.rows != pm.rows or layer.cols != pm.cols) return error.LayerShapeMismatch;
        try ops_callbacks.backwardFn(ops_callbacks.ctx, pm.qad_index, grad_out, tokens, pm.rows, grad_x);
        if (layer.rot_in > 1) {
            if (self.wrapper_signs.len < pm.cols) return error.InvalidWrapperSigns;
            for (0..tokens) |t| {
                const row = grad_x[t * pm.cols ..][0..pm.cols];
                for (0..pm.cols) |c| row[c] *= self.wrapper_signs[c];
            }
        }
    }

    fn denseProjection(
        self: *const Lfm3QadModel,
        a: Allocator,
        proj_idx: usize,
        x: []const f32,
        tokens: usize,
        out: []f32,
    ) !void {
        if (proj_idx >= self.projs.len) return error.InvalidLayerIndex;
        const pm = &self.projs[proj_idx];
        if (x.len != tokens * pm.cols or out.len != tokens * pm.rows) return error.InvalidShape;
        switch (self.kind) {
            .hi2_v6 => {
                const layer = &self.qad_model.layers[pm.qad_index];
                if (layer.rows != pm.rows or layer.cols != pm.cols) return error.LayerShapeMismatch;
                const x_rot = try a.alloc(f32, tokens * pm.cols);
                @memcpy(x_rot, x);
                if (layer.rot_in > 1) {
                    try rotateHi2ActivationInPlace(x_rot, tokens, pm.cols, layer.col_off, layer.col_seed, layer.rot_in);
                }
                try denseMatmulQadLayer(layer, x_rot, tokens, out);
            },
            .dense => {
                const meta = &self.sf.tensors[pm.dense_tensor orelse return error.MissingDenseTensor];
                if (!tensorIsFloat(meta)) return error.UnsupportedTensorDType;
                const raw = self.sf.data(meta);
                switch (meta.dtype) {
                    .f32 => denseMatmulRawTyped(.f32, raw, x, tokens, pm.rows, pm.cols, out),
                    .f16 => denseMatmulRawTyped(.f16, raw, x, tokens, pm.rows, pm.cols, out),
                    .bf16 => denseMatmulRawTyped(.bf16, raw, x, tokens, pm.rows, pm.cols, out),
                    .f64 => denseMatmulRawTyped(.f64, raw, x, tokens, pm.rows, pm.cols, out),
                    else => unreachable,
                }
            },
        }
    }

    pub fn forwardDenseLogits(self: *Lfm3QadModel, token_ids: []const u32, logits_out: []f32) !void {
        return self.forwardDenseLogitsObserved(token_ids, logits_out, null);
    }

    pub fn forwardDenseLogitsObserved(
        self: *Lfm3QadModel,
        token_ids: []const u32,
        logits_out: []f32,
        observer: ?DenseObserver,
    ) !void {
        const tokens = token_ids.len;
        const vocab = self.cfg.vocab_size;
        const hidden = self.cfg.hidden_size;
        const inter = self.cfg.intermediate_size;
        const n_q = self.cfg.num_attention_heads;
        const n_kv = self.cfg.num_key_value_heads;
        const hd = self.cfg.head_dim;
        const q_dim = n_q * hd;
        const kv_dim = n_kv * hd;
        if (tokens == 0) return error.InvalidTokenCount;
        if (logits_out.len != tokens * vocab) return error.InvalidLogitsShape;
        for (token_ids) |id| if (id >= vocab) return error.InvalidTokenId;

        var arena = std.heap.ArenaAllocator.init(self.allocator);
        defer arena.deinit();
        const a = arena.allocator();

        var h = try a.alloc(f32, tokens * hidden);
        for (token_ids, 0..) |id, t| {
            @memcpy(h[t * hidden ..][0..hidden], self.embed[@as(usize, id) * hidden ..][0..hidden]);
        }
        if (observer) |obs| try obs.onHidden(obs.ctx, .embedding, 0, h);
        var h_next = try a.alloc(f32, tokens * hidden);
        const positions = try a.alloc(u32, tokens);
        for (0..tokens) |t| positions[t] = @intCast(t);

        for (0..self.cfg.num_layers) |li| {
            const lm = &self.layer_meta[li];
            const lw = &self.layer_weights[li];
            const kind = self.cfg.layer_kinds[li];
            const op_norm = try ops.rmsNormForward(a, h, lw.op_norm, tokens, hidden, self.cfg.eps);
            const op_out = try a.alloc(f32, tokens * hidden);
            switch (kind) {
                .conv => {
                    const in_out = try a.alloc(f32, tokens * 3 * hidden);
                    try self.denseProjection(a, lm.conv[0], op_norm.out, tokens, in_out);
                    const conv = try ops.shortConvForward(a, in_out, lw.conv_w.?, .{
                        .tokens = tokens,
                        .hidden = hidden,
                        .ksize = self.cfg.conv_ksize,
                    });
                    try self.denseProjection(a, lm.conv[1], conv.out, tokens, op_out);
                },
                .full_attention, .sliding_attention => {
                    const q_out = try a.alloc(f32, tokens * q_dim);
                    const k_out = try a.alloc(f32, tokens * kv_dim);
                    const v_out = try a.alloc(f32, tokens * kv_dim);
                    const g_out = try a.alloc(f32, tokens * n_q);
                    try self.denseProjection(a, lm.attn[0], op_norm.out, tokens, q_out);
                    try self.denseProjection(a, lm.attn[1], op_norm.out, tokens, k_out);
                    try self.denseProjection(a, lm.attn[2], op_norm.out, tokens, v_out);
                    try self.denseProjection(a, lm.attn[3], op_norm.out, tokens, g_out);
                    const core = try ops.lfm3AttnCoreForward(a, q_out, k_out, v_out, g_out, lw.q_norm.?, lw.k_norm.?, .{
                        .tokens = tokens,
                        .n_q = n_q,
                        .n_kv = n_kv,
                        .head_dim = hd,
                        .causal = true,
                        .window = if (kind == .sliding_attention) self.cfg.sliding_window else 0,
                        .rope_angles = if (kind == .sliding_attention) self.cfg.sliding_rope_angles else self.cfg.full_rope_angles,
                        .rope_theta = if (kind == .sliding_attention) self.cfg.sliding_rope_theta else self.cfg.full_rope_theta,
                        .eps = self.cfg.eps,
                        .positions = positions,
                    });
                    try self.denseProjection(a, lm.attn[4], core.out, tokens, op_out);
                },
            }
            const op_eff: []const f32 = if (self.cfg.use_sandwich_norm) blk: {
                const post = try ops.rmsNormForward(a, op_out, lw.post_op_norm.?, tokens, hidden, self.cfg.eps);
                break :blk post.out;
            } else op_out;
            for (0..tokens * hidden) |i| h_next[i] = h[i] + op_eff[i];

            const ffn_norm = try ops.rmsNormForward(a, h_next, lw.ffn_norm, tokens, hidden, self.cfg.eps);
            const w1_out = try a.alloc(f32, tokens * inter);
            const w3_out = try a.alloc(f32, tokens * inter);
            try self.denseProjection(a, lm.w1, ffn_norm.out, tokens, w1_out);
            try self.denseProjection(a, lm.w3, ffn_norm.out, tokens, w3_out);
            const sw = try ops.swigluForward(a, w1_out, w3_out);
            const down_out = try a.alloc(f32, tokens * hidden);
            try self.denseProjection(a, lm.w2, sw.out, tokens, down_out);
            const ffn_eff: []const f32 = if (self.cfg.use_sandwich_norm) blk: {
                const post = try ops.rmsNormForward(a, down_out, lw.post_ffn_norm.?, tokens, hidden, self.cfg.eps);
                break :blk post.out;
            } else down_out;
            for (0..tokens * hidden) |i| h_next[i] += ffn_eff[i];
            const tmp = h;
            h = h_next;
            h_next = tmp;
            if (observer) |obs| try obs.onHidden(obs.ctx, .layer, li, h);
        }

        const final_norm = try ops.rmsNormForward(a, h, self.embed_norm, tokens, hidden, self.cfg.eps);
        if (observer) |obs| try obs.onHidden(obs.ctx, .final_norm, 0, final_norm.out);
        self.lmHeadMatmul(final_norm.out, tokens, logits_out);
    }

    // -----------------------------------------------------------------------
    // QAD graph forward/backward driven through qad_run.LayerOps
    // -----------------------------------------------------------------------
    pub fn forwardWithOps(
        self: *Lfm3QadModel,
        token_ids: []const u32,
        logits_out: []f32,
        ops_callbacks: qad.LayerOps,
    ) !void {
        if (ops_callbacks.layer_count != self.qad_model.layers.len) return error.LayerCountMismatch;
        const tokens = token_ids.len;
        const vocab = self.cfg.vocab_size;
        const hidden = self.cfg.hidden_size;
        const inter = self.cfg.intermediate_size;
        const n_q = self.cfg.num_attention_heads;
        const n_kv = self.cfg.num_key_value_heads;
        const hd = self.cfg.head_dim;
        const q_dim = n_q * hd;
        const kv_dim = n_kv * hd;
        if (tokens == 0) return error.InvalidTokenCount;
        if (logits_out.len != tokens * vocab) return error.InvalidLogitsShape;
        for (token_ids) |id| if (id >= vocab) return error.InvalidTokenId;

        if (self.cache) |old| {
            old.deinit();
            self.cache = null;
        }
        const cache = try self.allocator.create(ForwardCache);
        cache.* = .{
            .backing = self.allocator,
            .arena = std.heap.ArenaAllocator.init(self.allocator),
            .tokens = tokens,
            .token_ids = &.{},
            .layers = &.{},
            .final_norm = undefined,
        };
        errdefer {
            cache.arena.deinit();
            self.allocator.destroy(cache);
        }
        const a = cache.arena.allocator();
        cache.token_ids = try a.dupe(u32, token_ids);
        cache.layers = try a.alloc(LayerCache, self.cfg.num_layers);

        var h = try a.alloc(f32, tokens * hidden);
        for (token_ids, 0..) |id, t| {
            @memcpy(h[t * hidden ..][0..hidden], self.embed[@as(usize, id) * hidden ..][0..hidden]);
        }
        var h_next = try a.alloc(f32, tokens * hidden);
        const positions = try a.alloc(u32, tokens);
        for (0..tokens) |t| positions[t] = @intCast(t);
        const total_h = tokens * hidden;

        for (0..self.cfg.num_layers) |li| {
            const lm = &self.layer_meta[li];
            const lw = &self.layer_weights[li];
            const kind = self.cfg.layer_kinds[li];
            const op_norm = try ops.rmsNormForward(a, h, lw.op_norm, tokens, hidden, self.cfg.eps);
            const op_out = try a.alloc(f32, tokens * hidden);
            var core_opt: ?ops.Lfm3AttnCoreForward = null;
            var short_conv_opt: ?ops.ShortConvForward = null;

            switch (kind) {
                .conv => {
                    const in_out = try a.alloc(f32, tokens * 3 * hidden);
                    try self.projectionForward(a, ops_callbacks, lm.conv[0], op_norm.out, tokens, in_out);
                    const sc = try ops.shortConvForward(a, in_out, lw.conv_w.?, .{
                        .tokens = tokens,
                        .hidden = hidden,
                        .ksize = self.cfg.conv_ksize,
                    });
                    short_conv_opt = sc;
                    try self.projectionForward(a, ops_callbacks, lm.conv[1], sc.out, tokens, op_out);
                },
                .full_attention, .sliding_attention => {
                    const q_out = try a.alloc(f32, tokens * q_dim);
                    const k_out = try a.alloc(f32, tokens * kv_dim);
                    const v_out = try a.alloc(f32, tokens * kv_dim);
                    const g_out = try a.alloc(f32, tokens * n_q);
                    try self.projectionForward(a, ops_callbacks, lm.attn[0], op_norm.out, tokens, q_out);
                    try self.projectionForward(a, ops_callbacks, lm.attn[1], op_norm.out, tokens, k_out);
                    try self.projectionForward(a, ops_callbacks, lm.attn[2], op_norm.out, tokens, v_out);
                    try self.projectionForward(a, ops_callbacks, lm.attn[3], op_norm.out, tokens, g_out);
                    const core = try ops.lfm3AttnCoreForward(a, q_out, k_out, v_out, g_out, lw.q_norm.?, lw.k_norm.?, .{
                        .tokens = tokens,
                        .n_q = n_q,
                        .n_kv = n_kv,
                        .head_dim = hd,
                        .causal = true,
                        .window = if (kind == .sliding_attention) self.cfg.sliding_window else 0,
                        .rope_angles = if (kind == .sliding_attention) self.cfg.sliding_rope_angles else self.cfg.full_rope_angles,
                        .rope_theta = if (kind == .sliding_attention) self.cfg.sliding_rope_theta else self.cfg.full_rope_theta,
                        .eps = self.cfg.eps,
                        .positions = positions,
                    });
                    core_opt = core;
                    try self.projectionForward(a, ops_callbacks, lm.attn[4], core.out, tokens, op_out);
                },
            }

            var post_op_norm_opt: ?ops.RmsNormForward = null;
            const op_eff: []const f32 = if (self.cfg.use_sandwich_norm) blk: {
                const po = try ops.rmsNormForward(a, op_out, lw.post_op_norm.?, tokens, hidden, self.cfg.eps);
                post_op_norm_opt = po;
                break :blk post_op_norm_opt.?.out;
            } else op_out;
            for (0..total_h) |i| h_next[i] = h[i] + op_eff[i];

            const ffn_norm = try ops.rmsNormForward(a, h_next, lw.ffn_norm, tokens, hidden, self.cfg.eps);
            const w1_out = try a.alloc(f32, tokens * inter);
            const w3_out = try a.alloc(f32, tokens * inter);
            try self.projectionForward(a, ops_callbacks, lm.w1, ffn_norm.out, tokens, w1_out);
            try self.projectionForward(a, ops_callbacks, lm.w3, ffn_norm.out, tokens, w3_out);
            const sw = try ops.swigluForward(a, w1_out, w3_out);
            const down_out = try a.alloc(f32, tokens * hidden);
            try self.projectionForward(a, ops_callbacks, lm.w2, sw.out, tokens, down_out);
            var post_ffn_norm_opt: ?ops.RmsNormForward = null;
            const ffn_eff: []const f32 = if (self.cfg.use_sandwich_norm) blk: {
                const pf = try ops.rmsNormForward(a, down_out, lw.post_ffn_norm.?, tokens, hidden, self.cfg.eps);
                post_ffn_norm_opt = pf;
                break :blk post_ffn_norm_opt.?.out;
            } else down_out;
            for (0..total_h) |i| h_next[i] += ffn_eff[i];
            const tmp_h = h;
            h = h_next;
            h_next = tmp_h;

            switch (kind) {
                .conv => cache.layers[li] = .{ .conv = .{
                    .op_norm = op_norm,
                    .short_conv = short_conv_opt.?,
                    .post_op_norm = post_op_norm_opt,
                    .ffn_norm = ffn_norm,
                    .swiglu = sw,
                    .post_ffn_norm = post_ffn_norm_opt,
                } },
                .full_attention, .sliding_attention => cache.layers[li] = .{ .attn = .{
                    .op_norm = op_norm,
                    .core = core_opt.?,
                    .post_op_norm = post_op_norm_opt,
                    .ffn_norm = ffn_norm,
                    .swiglu = sw,
                    .post_ffn_norm = post_ffn_norm_opt,
                } },
            }
        }

        cache.final_norm = try ops.rmsNormForward(a, h, self.embed_norm, tokens, hidden, self.cfg.eps);
        self.lmHeadMatmul(cache.final_norm.out, tokens, logits_out);
        self.cache = cache;
    }

    fn backwardMlpBranch(
        self: *Lfm3QadModel,
        a: Allocator,
        lm: *const LayerMeta,
        ffn_norm: *const ops.RmsNormCache,
        swiglu: *const ops.SwiGluCache,
        post_ffn_norm: ?*const ops.RmsNormCache,
        grad_out: []const f32,
        tokens: usize,
        ops_callbacks: qad.LayerOps,
    ) ![]f32 {
        const hidden = self.cfg.hidden_size;
        const inter = self.cfg.intermediate_size;
        const grad_down: []const f32 = if (post_ffn_norm) |pc| blk: {
            const gpost = try ops.rmsNormBackward(a, pc, grad_out);
            break :blk gpost.grad_x;
        } else grad_out;
        const grad_act = try a.alloc(f32, tokens * inter);
        try self.projectionBackward(ops_callbacks, lm.w2, grad_down, tokens, grad_act);
        const sw = try ops.swigluBackward(a, swiglu, grad_act);
        const grad_ffn_in = try a.alloc(f32, tokens * hidden);
        @memset(grad_ffn_in, 0.0);
        const tmp = try a.alloc(f32, tokens * hidden);
        try self.projectionBackward(ops_callbacks, lm.w1, sw.grad_gate, tokens, tmp);
        for (0..tokens * hidden) |i| grad_ffn_in[i] += tmp[i];
        try self.projectionBackward(ops_callbacks, lm.w3, sw.grad_up, tokens, tmp);
        for (0..tokens * hidden) |i| grad_ffn_in[i] += tmp[i];
        const gfn = try ops.rmsNormBackward(a, ffn_norm, grad_ffn_in);
        const grad_h0 = try a.alloc(f32, tokens * hidden);
        for (0..tokens * hidden) |i| grad_h0[i] = grad_out[i] + gfn.grad_x[i];
        return grad_h0;
    }

    fn backwardAttnBranch(
        self: *Lfm3QadModel,
        a: Allocator,
        lm: *const LayerMeta,
        ac: *const AttnCache,
        grad_h0: []const f32,
        tokens: usize,
        ops_callbacks: qad.LayerOps,
    ) ![]f32 {
        const hidden = self.cfg.hidden_size;
        const n_q = self.cfg.num_attention_heads;
        const q_dim = n_q * self.cfg.head_dim;
        const grad_op_out: []const f32 = if (ac.post_op_norm) |*po| blk: {
            const gpost = try ops.rmsNormBackward(a, &po.cache, grad_h0);
            break :blk gpost.grad_x;
        } else grad_h0;
        const grad_core_out = try a.alloc(f32, tokens * q_dim);
        try self.projectionBackward(ops_callbacks, lm.attn[4], grad_op_out, tokens, grad_core_out);
        const core_bw = try ops.lfm3AttnCoreBackward(a, &ac.core.cache, grad_core_out);
        const grad_op_in = try a.alloc(f32, tokens * hidden);
        @memset(grad_op_in, 0.0);
        const tmp = try a.alloc(f32, tokens * hidden);
        try self.projectionBackward(ops_callbacks, lm.attn[0], core_bw.grad_q_raw, tokens, tmp);
        for (0..tokens * hidden) |i| grad_op_in[i] += tmp[i];
        try self.projectionBackward(ops_callbacks, lm.attn[1], core_bw.grad_k_raw, tokens, tmp);
        for (0..tokens * hidden) |i| grad_op_in[i] += tmp[i];
        try self.projectionBackward(ops_callbacks, lm.attn[2], core_bw.grad_v, tokens, tmp);
        for (0..tokens * hidden) |i| grad_op_in[i] += tmp[i];
        const ggate = core_bw.grad_gate orelse return error.GradUnavailable;
        try self.projectionBackward(ops_callbacks, lm.attn[3], ggate, tokens, tmp);
        for (0..tokens * hidden) |i| grad_op_in[i] += tmp[i];
        const gon = try ops.rmsNormBackward(a, &ac.op_norm.cache, grad_op_in);
        return gon.grad_x;
    }

    fn backwardConvBranch(
        self: *Lfm3QadModel,
        a: Allocator,
        lm: *const LayerMeta,
        cc: *const ConvCache,
        grad_h0: []const f32,
        tokens: usize,
        ops_callbacks: qad.LayerOps,
    ) ![]f32 {
        const hidden = self.cfg.hidden_size;
        const grad_op_out: []const f32 = if (cc.post_op_norm) |*po| blk: {
            const gpost = try ops.rmsNormBackward(a, &po.cache, grad_h0);
            break :blk gpost.grad_x;
        } else grad_h0;
        const grad_conv_out = try a.alloc(f32, tokens * hidden);
        try self.projectionBackward(ops_callbacks, lm.conv[1], grad_op_out, tokens, grad_conv_out);
        const conv_bw = try ops.shortConvBackward(a, &cc.short_conv.cache, grad_conv_out, null);
        const grad_op_in = try a.alloc(f32, tokens * hidden);
        try self.projectionBackward(ops_callbacks, lm.conv[0], conv_bw.grad_bcx, tokens, grad_op_in);
        const gon = try ops.rmsNormBackward(a, &cc.op_norm.cache, grad_op_in);
        return gon.grad_x;
    }

    pub fn backwardWithOps(
        self: *Lfm3QadModel,
        token_ids: []const u32,
        grad_logits: []const f32,
        ops_callbacks: qad.LayerOps,
    ) !void {
        if (ops_callbacks.layer_count != self.qad_model.layers.len) return error.LayerCountMismatch;
        const cache = self.cache orelse return error.ForwardCacheMissing;
        const tokens = token_ids.len;
        const vocab = self.cfg.vocab_size;
        const hidden = self.cfg.hidden_size;
        if (tokens != cache.tokens) return error.TokenCountMismatch;
        if (token_ids.len != cache.token_ids.len or !std.mem.eql(u32, token_ids, cache.token_ids)) {
            return error.TokenMismatch;
        }
        if (grad_logits.len != tokens * vocab) return error.InvalidLogitsShape;

        var arena = std.heap.ArenaAllocator.init(self.allocator);
        defer arena.deinit();
        const a = arena.allocator();

        const grad_final = try a.alloc(f32, tokens * hidden);
        self.lmHeadBackwardToHidden(grad_logits, tokens, grad_final);
        const fin_bw = try ops.rmsNormBackward(a, &cache.final_norm.cache, grad_final);
        var grad_out: []const f32 = fin_bw.grad_x;

        var li: usize = self.cfg.num_layers;
        while (li > 0) {
            li -= 1;
            const lm = &self.layer_meta[li];
            switch (cache.layers[li]) {
                .attn => |*ac| {
                    const grad_h0 = try self.backwardMlpBranch(
                        a,
                        lm,
                        &ac.ffn_norm.cache,
                        &ac.swiglu.cache,
                        if (ac.post_ffn_norm) |*pf| &pf.cache else null,
                        grad_out,
                        tokens,
                        ops_callbacks,
                    );
                    const grad_from_op = try self.backwardAttnBranch(a, lm, ac, grad_h0, tokens, ops_callbacks);
                    const grad_prev = try a.alloc(f32, tokens * hidden);
                    for (0..tokens * hidden) |i| grad_prev[i] = grad_h0[i] + grad_from_op[i];
                    grad_out = grad_prev;
                },
                .conv => |*cc| {
                    const grad_h0 = try self.backwardMlpBranch(
                        a,
                        lm,
                        &cc.ffn_norm.cache,
                        &cc.swiglu.cache,
                        if (cc.post_ffn_norm) |*pf| &pf.cache else null,
                        grad_out,
                        tokens,
                        ops_callbacks,
                    );
                    const grad_from_op = try self.backwardConvBranch(a, lm, cc, grad_h0, tokens, ops_callbacks);
                    const grad_prev = try a.alloc(f32, tokens * hidden);
                    for (0..tokens * hidden) |i| grad_prev[i] = grad_h0[i] + grad_from_op[i];
                    grad_out = grad_prev;
                },
            }
        }

        // Release the saved forward graph only after backward fully succeeded.
        cache.deinit();
        self.cache = null;
    }

    pub fn forwardQadLogits(self: *Lfm3QadModel, token_ids: []const u32, logits_out: []f32) !void {
        var arena = std.heap.ArenaAllocator.init(self.allocator);
        defer arena.deinit();
        var dctx = DirectForwardCtx{ .model = self, .alloc = arena.allocator() };
        const lops = qad.LayerOps{
            .ctx = &dctx,
            .layer_count = self.qad_model.layers.len,
            .forwardFn = directForwardCb,
            .backwardFn = directBackwardCb,
        };
        try self.forwardWithOps(token_ids, logits_out, lops);
        if (self.cache) |c| {
            c.deinit();
            self.cache = null;
        }
    }
};

pub const LoadOptions = struct {
    /// Require `qad_manifest.safetensors` (used when verifying full-QAD exports).
    /// Default loading treats a missing manifest as a valid v6 base checkpoint
    /// with identity LUTs and folded/baked row scales.
    require_manifest: bool = false,
};

fn loadQadManifestFloatTensor(
    allocator: Allocator,
    msf: *const SafetensorsFile,
    name: []const u8,
    expected_len: usize,
) ![]f32 {
    const meta = msf.get(name) orelse return error.QadManifestIncomplete;
    if (meta.ndim != 1 or meta.shape[0] != expected_len) return error.QadManifestShapeMismatch;
    if (!tensorIsFloat(meta)) return error.UnsupportedQadManifestDType;
    const vals = try loadTensorF32(allocator, msf, meta);
    errdefer allocator.free(vals);
    if (!qad.isFiniteSlice(vals)) return error.NonFiniteQadManifest;
    return vals;
}

fn applyQadManifest(
    allocator: Allocator,
    msf: *const SafetensorsFile,
    projs: []const ProjMeta,
    qad_model: *qad.Model,
) !void {
    if (qad_model.layers.len != projs.len) return error.LayerCountMismatch;
    var matched: usize = 0;
    for (projs) |pm| {
        if (pm.qad_index >= qad_model.layers.len) return error.LayerCountMismatch;
        const layer = &qad_model.layers[pm.qad_index];
        if (layer.rows != pm.rows or layer.cols != pm.cols) return error.LayerShapeMismatch;
        var pbuf: [384]u8 = undefined;
        const prefix = try projPrefix(&pbuf, pm);
        var namebuf: [512]u8 = undefined;

        // The manifest multiplier is validated for provenance/shape coverage.
        // Full-QAD export already folds it into `hi2v6_row_scale`, so the
        // effective row scale stays as loaded and scale_mult stays neutral.
        const sm_name = try std.fmt.bufPrint(&namebuf, "{s}.hi2v6_qad_scale_mult", .{prefix});
        const manifest_sm = try loadQadManifestFloatTensor(allocator, msf, sm_name, layer.rows);
        defer allocator.free(manifest_sm);
        matched += 1;

        const lut_name = try std.fmt.bufPrint(&namebuf, "{s}.hi2v6_qad_lut", .{prefix});
        const manifest_lut = try loadQadManifestFloatTensor(allocator, msf, lut_name, LUT_SIZE);
        defer allocator.free(manifest_lut);
        matched += 1;

        const lut = layer.lut orelse return error.QadManifestLayerWithoutLut;
        if (lut.len != LUT_SIZE) return error.InvalidLayerShape;
        @memcpy(lut, manifest_lut);
        @memset(layer.scale_mult, 1.0);
        try layer.validate();
    }
    if (matched != msf.tensors.len) return error.UnexpectedQadManifestTensor;
}

pub fn load(allocator: Allocator, io: std.Io, checkpoint_dir: []const u8) !Lfm3QadModel {
    return loadWithOptions(allocator, io, checkpoint_dir, .{});
}

pub fn loadStrict(allocator: Allocator, io: std.Io, checkpoint_dir: []const u8) !Lfm3QadModel {
    return loadWithOptions(allocator, io, checkpoint_dir, .{ .require_manifest = true });
}

pub fn loadWithOptions(
    allocator: Allocator,
    io: std.Io,
    checkpoint_dir: []const u8,
    options: LoadOptions,
) !Lfm3QadModel {
    const cfg_path = try std.fs.path.join(allocator, &.{ checkpoint_dir, "config.json" });
    defer allocator.free(cfg_path);
    const cfg_bytes = try readFileAlloc(io, allocator, cfg_path, 1 << 20);
    defer allocator.free(cfg_bytes);
    var cfg = try parseConfig(allocator, cfg_bytes);
    errdefer cfg.deinit(allocator);
    const config_json = try allocator.dupe(u8, cfg_bytes);
    errdefer allocator.free(config_json);

    const st_path = try std.fs.path.join(allocator, &.{ checkpoint_dir, "model.safetensors" });
    defer allocator.free(st_path);
    var sf = try SafetensorsFile.open(allocator, io, st_path);
    errdefer sf.deinit();

    const kind: CheckpointKind = if (findAnyHi2V6(&sf)) .hi2_v6 else .dense;

    const manifest_path = try std.fs.path.join(allocator, &.{ checkpoint_dir, "qad_manifest.safetensors" });
    defer allocator.free(manifest_path);
    var manifest_sf: ?SafetensorsFile = SafetensorsFile.open(allocator, io, manifest_path) catch |err| switch (err) {
        error.FileNotFound => null,
        else => return err,
    };
    defer if (manifest_sf) |*m| m.deinit();
    if (manifest_sf == null) {
        if (options.require_manifest) return error.QadManifestMissing;
    } else if (kind != .hi2_v6) {
        return error.QadManifestRequiresHi2V6;
    }

    const embed_meta = sf.get("model.embed_tokens.weight") orelse return error.MissingTensor;
    if (embed_meta.numel() != cfg.vocab_size * cfg.hidden_size) return error.TensorShapeMismatch;
    const embed = try loadTensorF32(allocator, &sf, embed_meta);
    errdefer allocator.free(embed);

    const embed_norm_meta = sf.get("model.embedding_norm.weight") orelse return error.MissingTensor;
    if (embed_norm_meta.numel() != cfg.hidden_size) return error.TensorShapeMismatch;
    const embed_norm = try loadTensorF32(allocator, &sf, embed_norm_meta);
    errdefer allocator.free(embed_norm);

    var lm_head: ?[]f32 = null;
    errdefer if (lm_head) |lm| allocator.free(lm);
    if (sf.get("lm_head.weight")) |meta| {
        if (meta.numel() != cfg.vocab_size * cfg.hidden_size) return error.TensorShapeMismatch;
        lm_head = try loadTensorF32(allocator, &sf, meta);
    } else if (!cfg.tie_word_embeddings) {
        return error.MissingTensor;
    }

    var total_projs: usize = 0;
    for (cfg.layer_kinds) |k| total_projs += if (k == .conv) 5 else 8;
    const projs = try allocator.alloc(ProjMeta, total_projs);
    errdefer allocator.free(projs);
    const layer_meta = try allocator.alloc(LayerMeta, cfg.num_layers);
    errdefer allocator.free(layer_meta);

    const hidden = cfg.hidden_size;
    const inter = cfg.intermediate_size;
    const n_q = cfg.num_attention_heads;
    const n_kv = cfg.num_key_value_heads;
    const hd = cfg.head_dim;
    const q_dim = n_q * hd;
    const kv_dim = n_kv * hd;
    var pidx: usize = 0;
    for (0..cfg.num_layers) |li| {
        const kind_l = cfg.layer_kinds[li];
        var lm = LayerMeta{
            .kind = kind_l,
            .attn = .{ 0, 0, 0, 0, 0 },
            .conv = .{ 0, 0 },
            .w1 = 0,
            .w3 = 0,
            .w2 = 0,
        };
        switch (kind_l) {
            .conv => {
                lm.conv[0] = pidx;
                projs[pidx] = .{ .rows = 3 * hidden, .cols = hidden, .qad_index = pidx, .layer_idx = @intCast(li), .role = .in_proj };
                pidx += 1;
                lm.conv[1] = pidx;
                projs[pidx] = .{ .rows = hidden, .cols = hidden, .qad_index = pidx, .layer_idx = @intCast(li), .role = .out_proj };
                pidx += 1;
            },
            .full_attention, .sliding_attention => {
                const rows_arr = [_]usize{ q_dim, kv_dim, kv_dim, n_q, hidden };
                const cols_arr = [_]usize{ hidden, hidden, hidden, hidden, q_dim };
                const roles = [_]ProjRole{ .q, .k, .v, .gate, .o };
                for (0..5) |j| {
                    lm.attn[j] = pidx;
                    projs[pidx] = .{
                        .rows = rows_arr[j],
                        .cols = cols_arr[j],
                        .qad_index = pidx,
                        .layer_idx = @intCast(li),
                        .role = roles[j],
                    };
                    pidx += 1;
                }
            },
        }
        lm.w1 = pidx;
        projs[pidx] = .{ .rows = inter, .cols = hidden, .qad_index = pidx, .layer_idx = @intCast(li), .role = .w1 };
        pidx += 1;
        lm.w3 = pidx;
        projs[pidx] = .{ .rows = inter, .cols = hidden, .qad_index = pidx, .layer_idx = @intCast(li), .role = .w3 };
        pidx += 1;
        lm.w2 = pidx;
        projs[pidx] = .{ .rows = hidden, .cols = inter, .qad_index = pidx, .layer_idx = @intCast(li), .role = .w2 };
        pidx += 1;
        layer_meta[li] = lm;
    }
    if (pidx != total_projs) return error.InvalidProjectionPlan;

    var wrapper_signs: []f32 = &.{};
    errdefer if (wrapper_signs.len > 0) allocator.free(wrapper_signs);
    if (cfg.outer_svh and cfg.rot_in > 1) {
        var max_cols: usize = 0;
        for (projs) |pm| {
            if ((pm.cols % cfg.rot_in) != 0) return error.InvalidRotationLength;
            if (pm.cols > max_cols) max_cols = pm.cols;
        }
        wrapper_signs = try computeWrapperSigns(allocator, max_cols, cfg.rot_in, cfg.col_seed, cfg.col_off);
    }

    for (projs, 0..) |*pm, i| {
        var pbuf: [320]u8 = undefined;
        const prefix = try projPrefix(&pbuf, pm.*);
        var nbuf: [380]u8 = undefined;
        switch (kind) {
            .hi2_v6 => {
                const rs_name = try std.fmt.bufPrint(&nbuf, "{s}.hi2v6_row_scale", .{prefix});
                if (sf.get(rs_name) == null) return error.MissingHi2V6Tensor;
                const codes_name = try std.fmt.bufPrint(&nbuf, "{s}.hi2v6_codes", .{prefix});
                if (sf.get(codes_name) == null) return error.MissingHi2V6Tensor;
                const ids_name = try std.fmt.bufPrint(&nbuf, "{s}.hi2v6_tile_code_id", .{prefix});
                if (sf.get(ids_name) == null) return error.MissingHi2V6Tensor;
            },
            .dense => {
                const wname = try std.fmt.bufPrint(&nbuf, "{s}.weight", .{prefix});
                const idx = sf.name_map.get(wname) orelse return error.MissingTensor;
                const meta = &sf.tensors[idx];
                if (meta.numel() != pm.rows * pm.cols) return error.TensorShapeMismatch;
                if (!tensorIsFloat(meta)) return error.UnsupportedTensorDType;
                pm.dense_tensor = idx;
            },
        }
        _ = i;
    }

    const layer_weights = try allocator.alloc(LayerWeights, cfg.num_layers);
    var built_w: usize = 0;
    errdefer {
        for (layer_weights[0..built_w]) |*lw| freeLayerWeights(allocator, lw);
        allocator.free(layer_weights);
    }
    for (0..cfg.num_layers) |li| {
        var nb: [192]u8 = undefined;
        const op_name = try std.fmt.bufPrint(&nb, "model.layers.{d}.operator_norm.weight", .{li});
        var lw = LayerWeights{
            .op_norm = try loadNamedF32(allocator, &sf, op_name, hidden),
            .post_op_norm = null,
            .ffn_norm = &.{},
            .post_ffn_norm = null,
            .conv_w = null,
            .q_norm = null,
            .k_norm = null,
        };
        errdefer freeLayerWeights(allocator, &lw);
        const ffn_name = try std.fmt.bufPrint(&nb, "model.layers.{d}.ffn_norm.weight", .{li});
        lw.ffn_norm = try loadNamedF32(allocator, &sf, ffn_name, hidden);
        if (cfg.use_sandwich_norm) {
            const po_name = try std.fmt.bufPrint(&nb, "model.layers.{d}.post_operator_norm.weight", .{li});
            lw.post_op_norm = try loadNamedF32(allocator, &sf, po_name, hidden);
            const pf_name = try std.fmt.bufPrint(&nb, "model.layers.{d}.post_ffn_norm.weight", .{li});
            lw.post_ffn_norm = try loadNamedF32(allocator, &sf, pf_name, hidden);
        }
        switch (cfg.layer_kinds[li]) {
            .conv => {
                const cw_name = try std.fmt.bufPrint(&nb, "model.layers.{d}.conv.conv.weight", .{li});
                lw.conv_w = try loadNamedF32(allocator, &sf, cw_name, hidden * cfg.conv_ksize);
            },
            .full_attention, .sliding_attention => {
                const qn_name = try std.fmt.bufPrint(&nb, "model.layers.{d}.self_attn.q_norm.weight", .{li});
                lw.q_norm = try loadNamedF32(allocator, &sf, qn_name, hd);
                const kn_name = try std.fmt.bufPrint(&nb, "model.layers.{d}.self_attn.k_norm.weight", .{li});
                lw.k_norm = try loadNamedF32(allocator, &sf, kn_name, hd);
            },
        }
        layer_weights[li] = lw;
        built_w += 1;
    }

    var build_ctx = BuildCtx{
        .allocator = allocator,
        .cfg = &cfg,
        .sf = &sf,
        .kind = kind,
        .projs = projs,
    };
    defer build_ctx.freeTmp();
    var qad_model = try qad.Model.fromHooks(allocator, .{
        .ctx = &build_ctx,
        .layer_count = projs.len,
        .loadLayer = loadLayerCb,
    });
    errdefer qad_model.deinit();
    if (qad_model.layers.len != projs.len) return error.LayerCountMismatch;
    if (manifest_sf) |*msf| {
        try applyQadManifest(allocator, msf, projs, &qad_model);
        try qad_model.verifyBitstream();
    }

    return .{
        .allocator = allocator,
        .cfg = cfg,
        .config_json = config_json,
        .sf = sf,
        .kind = kind,
        .embed = embed,
        .embed_norm = embed_norm,
        .lm_head = lm_head,
        .layer_weights = layer_weights,
        .projs = projs,
        .layer_meta = layer_meta,
        .wrapper_signs = wrapper_signs,
        .qad_model = qad_model,
    };
}

// ---------------------------------------------------------------------------
// HI2 v6 QAD checkpoint export
// ---------------------------------------------------------------------------

pub const QAD_REPORT_FILENAME: []const u8 = "qad_report.json";

pub const QadExportOptions = struct {
    report_filename: []const u8 = QAD_REPORT_FILENAME,
    /// Optional training report produced by `qad_run.runQad`, embedded in the
    /// exported QAD report so training provenance travels with the checkpoint.
    run_report: ?qad.RunReport = null,
};

pub const QadExportResult = struct {
    layer_count: usize,
    codebook_layers: usize,
    scale_layers_folded: usize,
    qad_bitstream_checksum: i64,
    qad_bitstream_hash: u64,
    raw_bitstream_hash: u64,
    bitstream_preserved: bool,
    dequant_max_abs_err: f32,
    dequant_rel_l2: f64,
    exact_dequant: bool,
};

const LutExportMode = enum { identity, cb3_codebook };

const Cb3Pair = struct {
    a: [8]i8,
    b: [8]i8,
};

const LayerExportPlan = struct {
    name: []const u8,
    rs_name: []const u8,
    codes_name: []const u8,
    ids_name: []const u8,
    tile_off_name: []const u8,
    cb3_a_name: []const u8,
    cb3_b_name: []const u8,
    rows: usize,
    cols: usize,
    new_row_scale: []f32,
    cb3: ?Cb3Pair,
    mode: LutExportMode,
    codec_hist: [33]usize,
    bitstream_checksum: i64,
    max_abs_err: f32,
    diff_sq: f64,
    ref_sq: f64,
};

const RawV6Proj = struct {
    words: []const u32,
    owned_words: ?[]u32,
    ids: []const u8,
    per_strip: bool,
    n_rt: usize,
    n_kt: usize,

    fn deinit(self: *RawV6Proj, allocator: Allocator) void {
        if (self.owned_words) |w| allocator.free(w);
        self.* = undefined;
    }

    fn tileCid(self: *const RawV6Proj, rt: usize, kt: usize) u8 {
        if (self.per_strip) return self.ids[rt];
        return self.ids[rt * self.n_kt + kt];
    }
};

const OutTensorField = struct {
    name: []const u8,
    dtype: []const u8,
    shape: []const usize,
    data: []const u8,
};

const OutReplacement = struct {
    dtype: []const u8,
    shape: []const usize,
    data: []const u8,
};

const ReportStats = struct {
    layer_count: usize,
    codebook_layers: usize,
    scale_mult_folded_layers: usize,
    qad_bitstream_checksum: i64,
    qad_bitstream_hash: u64,
    raw_bitstream_hash: u64,
    codes_bytes_preserved: bool,
    tile_code_ids_bytes_preserved: bool,
    tile_off_bytes_preserved: bool,
    bitstream_preserved: bool,
    max_abs_err: f32,
    rel_l2: f64,
    diff_sq: f64,
    ref_sq: f64,
    exact_dequant: bool,
};

fn dtypeString(dt: DType) []const u8 {
    return switch (dt) {
        .f16 => "F16",
        .bf16 => "BF16",
        .f32 => "F32",
        .f64 => "F64",
        .i8 => "I8",
        .u8 => "U8",
        .i16 => "I16",
        .u16 => "U16",
        .i32 => "I32",
        .u32 => "U32",
        .i64 => "I64",
        .u64 => "U64",
    };
}

fn dtypeStringElemSize(name: []const u8) !usize {
    if (std.mem.eql(u8, name, "I8") or std.mem.eql(u8, name, "U8")) return 1;
    if (std.mem.eql(u8, name, "F16") or std.mem.eql(u8, name, "BF16") or std.mem.eql(u8, name, "I16") or std.mem.eql(u8, name, "U16")) return 2;
    if (std.mem.eql(u8, name, "F32") or std.mem.eql(u8, name, "I32") or std.mem.eql(u8, name, "U32")) return 4;
    if (std.mem.eql(u8, name, "F64") or std.mem.eql(u8, name, "I64") or std.mem.eql(u8, name, "U64")) return 8;
    return error.InvalidFieldDType;
}

fn exportWriteBytes(io: std.Io, path: []const u8, bytes: []const u8) !void {
    const file = if (std.fs.path.isAbsolute(path))
        try std.Io.Dir.createFileAbsolute(io, path, .{})
    else
        try std.Io.Dir.cwd().createFile(io, path, .{});
    defer file.close(io);
    try file.writeStreamingAll(io, bytes);
}

fn writeSafetensorsFields(allocator: Allocator, io: std.Io, path: []const u8, fields: []const OutTensorField) !void {
    var header = std.Io.Writer.Allocating.init(allocator);
    defer header.deinit();
    var jw: std.json.Stringify = .{ .writer = &header.writer, .options = .{} };
    try jw.beginObject();
    var offset: usize = 0;
    for (fields) |field| {
        const elem_size = try dtypeStringElemSize(field.dtype);
        var n_elem: usize = 1;
        for (field.shape) |dim| n_elem = try std.math.mul(usize, n_elem, dim);
        const expected = try std.math.mul(usize, n_elem, elem_size);
        if (expected != field.data.len) return error.InvalidFieldSize;
        const end = try std.math.add(usize, offset, field.data.len);
        try jw.objectField(field.name);
        try jw.beginObject();
        try jw.objectField("dtype");
        try jw.write(field.dtype);
        try jw.objectField("shape");
        try jw.beginArray();
        for (field.shape) |dim| try jw.write(dim);
        try jw.endArray();
        try jw.objectField("data_offsets");
        try jw.beginArray();
        try jw.write(offset);
        try jw.write(end);
        try jw.endArray();
        try jw.endObject();
        offset = end;
    }
    try jw.endObject();

    const header_bytes = header.written();
    var len_buf: [8]u8 = undefined;
    std.mem.writeInt(u64, &len_buf, @intCast(header_bytes.len), .little);
    const file = if (std.fs.path.isAbsolute(path))
        try std.Io.Dir.createFileAbsolute(io, path, .{})
    else
        try std.Io.Dir.cwd().createFile(io, path, .{});
    defer file.close(io);
    try file.writeStreamingAll(io, len_buf[0..8]);
    try file.writeStreamingAll(io, header_bytes);
    for (fields) |field| try file.writeStreamingAll(io, field.data);
}

fn buildExportedConfig(arena: Allocator, source_json: []const u8, report_filename: []const u8) ![]u8 {
    var parsed = try std.json.parseFromSlice(std.json.Value, arena, source_json, .{});
    switch (parsed.value) {
        .object => {},
        else => return error.InvalidConfig,
    }
    const root = &parsed.value.object;
    var qc_ptr = root.getPtr("quantization_config");
    if (qc_ptr == null or qc_ptr.?.* != .object) {
        try root.put(arena, "quantization_config", .{ .object = .empty });
        qc_ptr = root.getPtr("quantization_config");
    }
    const qc = &qc_ptr.?.object;
    try qc.put(arena, "qad", .{ .bool = true });
    try qc.put(arena, "qad_report", .{ .string = report_filename });

    var out = std.Io.Writer.Allocating.init(arena);
    defer out.deinit();
    var jw: std.json.Stringify = .{ .writer = &out.writer, .options = .{} };
    try jw.write(parsed.value);
    return arena.dupe(u8, out.written());
}

fn layerLutValue(layer: *const qad.Layer, code: i8) f32 {
    if (layer.lut) |lut| {
        const idx: usize = @as(u8, @bitCast(code));
        return lut[idx];
    }
    return @floatFromInt(code);
}

fn lutAllIdentity(lut: ?[]const f32) bool {
    const table = lut orelse return true;
    for (table, IDENTITY_LUT) |v, id| {
        if (v != id) return false;
    }
    return true;
}

fn lutIdentityOnUsed(layer: *const qad.Layer) bool {
    const lut = layer.lut orelse return true;
    for (layer.codes) |code| {
        const idx: usize = @as(u8, @bitCast(code));
        if (lut[idx] != @as(f32, @floatFromInt(code))) return false;
    }
    return true;
}

fn f32ToExactI8(v: f32) ?i8 {
    if (!std.math.isFinite(v)) return null;
    if (v < -127.0 or v > 127.0) return null;
    const rounded = @round(v);
    if (rounded != v) return null;
    const iv: i32 = @intFromFloat(v);
    if (iv < -127 or iv > 127) return null;
    return @intCast(iv);
}

fn readRawV6Proj(
    scratch: Allocator,
    sf: *const SafetensorsFile,
    prefix: []const u8,
    rows: usize,
    cols: usize,
) !RawV6Proj {
    if (rows == 0 or cols == 0 or rows % TILE_H != 0 or cols % TILE_W != 0) {
        return error.InvalidHi2V6ProjectionShape;
    }
    var nbuf: [512]u8 = undefined;
    const codes_name = try std.fmt.bufPrint(&nbuf, "{s}.hi2v6_codes", .{prefix});
    const codes_meta = sf.get(codes_name) orelse return error.MissingHi2V6Tensor;
    if (codes_meta.dtype != .i32 and codes_meta.dtype != .u32) return error.InvalidHi2V6CodesDType;
    const codes_bytes = sf.data(codes_meta);
    if (codes_bytes.len == 0 or codes_bytes.len % 4 != 0) return error.InvalidHi2V6CodesLength;
    const n_words = codes_bytes.len / 4;
    var words: []const u32 = undefined;
    var owned_words: ?[]u32 = null;
    if (@intFromPtr(codes_bytes.ptr) % @alignOf(u32) == 0) {
        words = @as([*]const u32, @ptrCast(@alignCast(codes_bytes.ptr)))[0..n_words];
    } else {
        const copy = try scratch.alloc(u32, n_words);
        errdefer scratch.free(copy);
        for (0..n_words) |i| {
            copy[i] = std.mem.readInt(u32, codes_bytes[i * 4 ..][0..4], .little);
        }
        words = copy;
        owned_words = copy;
    }

    const ids_name = try std.fmt.bufPrint(&nbuf, "{s}.hi2v6_tile_code_id", .{prefix});
    const ids_meta = sf.get(ids_name) orelse {
        if (owned_words) |w| scratch.free(w);
        return error.MissingHi2V6Tensor;
    };
    if (ids_meta.dtype != .u8) {
        if (owned_words) |w| scratch.free(w);
        return error.InvalidHi2V6TileIndexShape;
    }
    const ids = sf.data(ids_meta);
    if (ids.len == 0) {
        if (owned_words) |w| scratch.free(w);
        return error.InvalidHi2V6TileIndexShape;
    }
    const n_rt = rows / TILE_H;
    const n_kt = cols / TILE_W;
    const per_strip = ids.len == n_rt;
    if (!per_strip and ids.len != n_rt * n_kt) {
        if (owned_words) |w| scratch.free(w);
        return error.InvalidHi2V6TileIndexShape;
    }

    var total_words: usize = 0;
    if (per_strip) {
        for (ids) |cid| {
            const spec = codeSpec(cid) catch |err| {
                if (owned_words) |w| scratch.free(w);
                return err;
            };
            total_words = std.math.add(usize, total_words, @as(usize, spec.n_words) * n_kt) catch |err| {
                if (owned_words) |w| scratch.free(w);
                return err;
            };
        }
    } else {
        for (ids) |cid| {
            const spec = codeSpec(cid) catch |err| {
                if (owned_words) |w| scratch.free(w);
                return err;
            };
            total_words = std.math.add(usize, total_words, spec.n_words) catch |err| {
                if (owned_words) |w| scratch.free(w);
                return err;
            };
        }
    }
    if (total_words != n_words) {
        if (owned_words) |w| scratch.free(w);
        return error.InvalidHi2V6CodesLength;
    }
    return .{
        .words = words,
        .owned_words = owned_words,
        .ids = ids,
        .per_strip = per_strip,
        .n_rt = n_rt,
        .n_kt = n_kt,
    };
}

fn decodeP3NeutralTile(
    cid: u8,
    words: []const u32,
    out_ia: *[TILE_ELEMS]i8,
    out_ib: *[TILE_ELEMS]i8,
    out_fine: *[TILE_ELEMS]i8,
) !void {
    const idx_tbl: [8]i8 = .{ 0, 1, 2, 3, 4, 5, 6, 7 };
    const zero_tbl: [8]i8 = @splat(0);
    var ta: [TILE_ELEMS]i8 = undefined;
    var tb: [TILE_ELEMS]i8 = undefined;
    var tf: [TILE_ELEMS]i8 = undefined;
    try decodeTileV6(cid, words, idx_tbl, zero_tbl, &ta);
    try decodeTileV6(cid, words, zero_tbl, idx_tbl, &tb);
    try decodeTileV6(cid, words, zero_tbl, zero_tbl, &tf);
    for (0..TILE_ELEMS) |p| {
        const f: i32 = tf[p];
        const ia: i32 = @as(i32, ta[p]) - f;
        const ib: i32 = @as(i32, tb[p]) - f;
        if (ia < 0 or ia > 7 or ib < 0 or ib > 7) return error.InvalidP3TableDecomposition;
        out_ia[p] = @intCast(ia);
        out_ib[p] = @intCast(ib);
        out_fine[p] = tf[p];
    }
}

fn solveDifferenceConstraints(lo: [64]i32, hi: [64]i32, constrained: [64]bool) ?Cb3Pair {
    const DC_NODES: usize = 17;
    const DC_REF: usize = 16;
    const Edge = struct { from: u8, to: u8, weight: i64 };
    var edges: [16 * 2 + 64 * 2]Edge = undefined;
    var n_edges: usize = 0;

    for (0..16) |v| {
        edges[n_edges] = .{ .from = @intCast(DC_REF), .to = @intCast(v), .weight = 127 };
        edges[n_edges + 1] = .{ .from = @intCast(v), .to = @intCast(DC_REF), .weight = 127 };
        n_edges += 2;
    }
    for (0..64) |pair| {
        if (!constrained[pair]) continue;
        if (lo[pair] > hi[pair]) return null;
        const ia: u8 = @intCast(pair / 8);
        const ib: u8 = @intCast(pair % 8);
        const xi: u8 = ia;
        const yi: u8 = @intCast(8 + ib);
        edges[n_edges] = .{ .from = yi, .to = xi, .weight = @as(i64, hi[pair]) };
        edges[n_edges + 1] = .{ .from = xi, .to = yi, .weight = -@as(i64, lo[pair]) };
        n_edges += 2;
    }

    var dist: [DC_NODES]i64 = @splat(0);
    var pass: usize = 0;
    while (pass < DC_NODES) : (pass += 1) {
        var changed = false;
        for (edges[0..n_edges]) |e| {
            const cand = dist[e.from] + e.weight;
            if (dist[e.to] > cand) {
                dist[e.to] = cand;
                changed = true;
            }
        }
        if (!changed) break;
    } else {
        return null;
    }

    const ref = dist[DC_REF];
    var result: Cb3Pair = undefined;
    for (0..8) |i| {
        const a_val = dist[i] - ref;
        if (a_val < -127 or a_val > 127) return null;
        result.a[i] = @intCast(a_val);
        const y_val = dist[8 + i] - ref;
        const b_val = -y_val;
        if (b_val < -127 or b_val > 127) return null;
        result.b[i] = @intCast(b_val);
    }
    for (0..64) |pair| {
        if (!constrained[pair]) continue;
        const ia = pair / 8;
        const ib = pair % 8;
        const s: i32 = @as(i32, result.a[ia]) + @as(i32, result.b[ib]);
        if (s < lo[pair] or s > hi[pair]) return null;
    }
    return result;
}

fn solveProjectionP3Lut(layer: *const qad.Layer, raw: *const RawV6Proj) !Cb3Pair {
    var lo: [64]i32 = @splat(-1000);
    var hi: [64]i32 = @splat(1000);
    var constrained: [64]bool = @splat(false);

    var word_pos: usize = 0;
    for (0..raw.n_rt) |rt| {
        for (0..raw.n_kt) |kt| {
            const cid = raw.tileCid(rt, kt);
            const spec = try codeSpec(cid);
            const tile_words = raw.words[word_pos..][0..spec.n_words];
            word_pos += spec.n_words;
            const base_row = rt * TILE_H;
            const base_col = kt * TILE_W;
            if (spec.fam == FAM_U24_P3SUM) {
                var ia_arr: [TILE_ELEMS]i8 = undefined;
                var ib_arr: [TILE_ELEMS]i8 = undefined;
                var fine_arr: [TILE_ELEMS]i8 = undefined;
                try decodeP3NeutralTile(cid, tile_words, &ia_arr, &ib_arr, &fine_arr);
                for (0..TILE_ELEMS) |p| {
                    const r = base_row + p / TILE_W;
                    const c = base_col + p % TILE_W;
                    const idx = r * layer.cols + c;
                    const old_code = layer.codes[idx];
                    const target_f = layerLutValue(layer, old_code);
                    const t = f32ToExactI8(target_f) orelse return error.UnrepresentableHi2V6Lut;
                    const ia: i32 = ia_arr[p];
                    const ib: i32 = ib_arr[p];
                    if (ia < 0 or ia > 7 or ib < 0 or ib > 7) return error.InvalidP3TableDecomposition;
                    const pair: usize = @intCast(ia * 8 + ib);
                    const fine: i32 = fine_arr[p];
                    if (t == 127) {
                        const new_lo = 127 - fine;
                        if (new_lo > lo[pair]) lo[pair] = new_lo;
                        constrained[pair] = true;
                    } else if (t == -127) {
                        const new_hi = -127 - fine;
                        if (new_hi < hi[pair]) hi[pair] = new_hi;
                        constrained[pair] = true;
                    } else {
                        const s = @as(i32, t) - fine;
                        if (s > lo[pair]) lo[pair] = s;
                        if (s < hi[pair]) hi[pair] = s;
                        constrained[pair] = true;
                    }
                    if (constrained[pair] and lo[pair] > hi[pair]) return error.UnrepresentableHi2V6Lut;
                }
            } else {
                for (0..TILE_ELEMS) |p| {
                    const r = base_row + p / TILE_W;
                    const c = base_col + p % TILE_W;
                    const old_code = layer.codes[r * layer.cols + c];
                    const target_f = layerLutValue(layer, old_code);
                    if (target_f != @as(f32, @floatFromInt(old_code))) return error.UnrepresentableHi2V6Lut;
                }
            }
        }
    }
    return solveDifferenceConstraints(lo, hi, constrained) orelse error.UnrepresentableHi2V6Lut;
}

fn verifyProjectionExport(
    layer: *const qad.Layer,
    raw: *const RawV6Proj,
    pair: Cb3Pair,
    new_row_scale: []const f32,
) !struct { max_abs_err: f32, diff_sq: f64, ref_sq: f64 } {
    var max_abs_err: f32 = 0.0;
    var diff_sq: f64 = 0.0;
    var ref_sq: f64 = 0.0;
    var word_pos: usize = 0;
    for (0..raw.n_rt) |rt| {
        for (0..raw.n_kt) |kt| {
            const cid = raw.tileCid(rt, kt);
            const spec = try codeSpec(cid);
            const tile_words = raw.words[word_pos..][0..spec.n_words];
            word_pos += spec.n_words;
            var decoded: [TILE_ELEMS]i8 = undefined;
            try decodeTileV6(cid, tile_words, pair.a, pair.b, &decoded);
            const base_row = rt * TILE_H;
            const base_col = kt * TILE_W;
            for (0..TILE_ELEMS) |p| {
                const r = base_row + p / TILE_W;
                const c = base_col + p % TILE_W;
                const idx = r * layer.cols + c;
                const old_code = layer.codes[idx];
                const target_f = layerLutValue(layer, old_code);
                const decoded_f: f32 = @floatFromInt(decoded[p]);
                if (decoded_f != target_f) return error.ExportParityMismatch;
                const rs = new_row_scale[r];
                const expected = rs * target_f;
                const got = rs * decoded_f;
                const diff = @abs(expected - got);
                if (diff > max_abs_err) max_abs_err = diff;
                const d64: f64 = diff;
                const e64: f64 = expected;
                diff_sq += d64 * d64;
                ref_sq += e64 * e64;
            }
        }
    }
    return .{ .max_abs_err = max_abs_err, .diff_sq = diff_sq, .ref_sq = ref_sq };
}

fn planProjectionExport(
    arena: Allocator,
    scratch: Allocator,
    model: *const Lfm3QadModel,
    pm: ProjMeta,
) !LayerExportPlan {
    var pbuf: [384]u8 = undefined;
    const prefix = try projPrefix(&pbuf, pm);
    const name = try arena.dupe(u8, prefix);
    const rs_name = try std.fmt.allocPrint(arena, "{s}.hi2v6_row_scale", .{name});
    const codes_name = try std.fmt.allocPrint(arena, "{s}.hi2v6_codes", .{name});
    const ids_name = try std.fmt.allocPrint(arena, "{s}.hi2v6_tile_code_id", .{name});
    const tile_off_name = try std.fmt.allocPrint(arena, "{s}.hi2v6_tile_off", .{name});
    const cb3_a_name = try std.fmt.allocPrint(arena, "{s}.hi2v6_cb3_a", .{name});
    const cb3_b_name = try std.fmt.allocPrint(arena, "{s}.hi2v6_cb3_b", .{name});

    if (pm.qad_index >= model.qad_model.layers.len) return error.LayerCountMismatch;
    const layer = &model.qad_model.layers[pm.qad_index];
    try layer.validate();
    if (layer.rows != pm.rows or layer.cols != pm.cols) return error.InvalidLayerShape;

    const new_row_scale = try arena.alloc(f32, layer.rows);
    for (0..layer.rows) |r| {
        const rs = layer.row_scale[r] * layer.scale_mult[r];
        if (!std.math.isFinite(rs)) return error.NonFiniteLayerData;
        new_row_scale[r] = rs;
    }

    var raw = try readRawV6Proj(scratch, &model.sf, prefix, pm.rows, pm.cols);
    defer raw.deinit(scratch);

    var hist: [33]usize = @splat(0);
    var has_p3sum = false;
    for (0..raw.n_rt) |rt| {
        for (0..raw.n_kt) |kt| {
            const cid = raw.tileCid(rt, kt);
            const spec = try codeSpec(cid);
            hist[cid] += 1;
            if (spec.fam == FAM_U24_P3SUM) has_p3sum = true;
        }
    }

    const lut_slice: ?[]const f32 = if (layer.lut) |l| l else null;
    var mode: LutExportMode = .identity;
    var cb3: ?Cb3Pair = null;
    var max_abs_err: f32 = 0.0;
    var diff_sq: f64 = 0.0;
    var ref_sq: f64 = 0.0;

    if (!lutAllIdentity(lut_slice)) {
        const used_identity = lutIdentityOnUsed(layer);
        if (!used_identity) {
            if (!has_p3sum) return error.UnsupportedHi2V6LutCodec;
            const pair = try solveProjectionP3Lut(layer, &raw);
            cb3 = pair;
            mode = .cb3_codebook;
            const stats = try verifyProjectionExport(layer, &raw, pair, new_row_scale);
            max_abs_err = stats.max_abs_err;
            diff_sq = stats.diff_sq;
            ref_sq = stats.ref_sq;
        } else if (!has_p3sum) {
            // No v6 codebook slot exists for non-p3sum families; a non-identity
            // trained LUT table cannot be stored even if its entries are unused.
            return error.UnsupportedHi2V6LutCodec;
        }
    }

    return .{
        .name = name,
        .rs_name = rs_name,
        .codes_name = codes_name,
        .ids_name = ids_name,
        .tile_off_name = tile_off_name,
        .cb3_a_name = cb3_a_name,
        .cb3_b_name = cb3_b_name,
        .rows = pm.rows,
        .cols = pm.cols,
        .new_row_scale = new_row_scale,
        .cb3 = cb3,
        .mode = mode,
        .codec_hist = hist,
        .bitstream_checksum = layer.bitstreamChecksum(),
        .max_abs_err = max_abs_err,
        .diff_sq = diff_sq,
        .ref_sq = ref_sq,
    };
}

fn buildExportReportJson(
    arena: Allocator,
    plans: []const LayerExportPlan,
    stats: ReportStats,
    options: QadExportOptions,
) ![]u8 {
    var out = std.Io.Writer.Allocating.init(arena);
    defer out.deinit();
    var jw: std.json.Stringify = .{ .writer = &out.writer, .options = .{} };
    try jw.beginObject();
    try jw.objectField("schema");
    try jw.write("lfm3_qad_export_v1");
    try jw.objectField("model_type");
    try jw.write("lfm3");
    try jw.objectField("checkpoint_kind");
    try jw.write("hi2_v6");
    try jw.objectField("format_version");
    try jw.write("6.2");
    try jw.objectField("quant_method");
    try jw.write("hi2");
    try jw.objectField("qad");
    try jw.write(true);
    try jw.objectField("layer_count");
    try jw.write(stats.layer_count);
    try jw.objectField("codebook_layer_count");
    try jw.write(stats.codebook_layers);
    try jw.objectField("scale_mult_folded_layers");
    try jw.write(stats.scale_mult_folded_layers);
    try jw.objectField("qad_bitstream_checksum");
    try jw.write(stats.qad_bitstream_checksum);
    try jw.objectField("qad_bitstream_hash");
    try jw.write(stats.qad_bitstream_hash);
    try jw.objectField("raw_bitstream_hash");
    try jw.write(stats.raw_bitstream_hash);
    try jw.objectField("codes_bytes_preserved");
    try jw.write(stats.codes_bytes_preserved);
    try jw.objectField("tile_code_ids_bytes_preserved");
    try jw.write(stats.tile_code_ids_bytes_preserved);
    try jw.objectField("tile_off_bytes_preserved");
    try jw.write(stats.tile_off_bytes_preserved);
    try jw.objectField("bitstream_preserved");
    try jw.write(stats.bitstream_preserved);
    try jw.objectField("dequant_parity");
    try jw.beginObject();
    try jw.objectField("max_abs_err");
    try jw.write(stats.max_abs_err);
    try jw.objectField("rel_l2");
    try jw.write(stats.rel_l2);
    try jw.objectField("exact");
    try jw.write(stats.exact_dequant);
    try jw.objectField("sum_diff_sq");
    try jw.write(stats.diff_sq);
    try jw.objectField("sum_ref_sq");
    try jw.write(stats.ref_sq);
    try jw.endObject();

    try jw.objectField("layers");
    try jw.beginArray();
    for (plans) |plan| {
        try jw.beginObject();
        try jw.objectField("name");
        try jw.write(plan.name);
        try jw.objectField("rows");
        try jw.write(plan.rows);
        try jw.objectField("cols");
        try jw.write(plan.cols);
        var tile_count: usize = 0;
        for (plan.codec_hist) |n| tile_count += n;
        try jw.objectField("tile_count");
        try jw.write(tile_count);
        try jw.objectField("codecs");
        try jw.beginArray();
        for (plan.codec_hist, 0..) |count, cid| {
            if (count == 0) continue;
            try jw.beginObject();
            try jw.objectField("code_id");
            try jw.write(cid);
            try jw.objectField("name");
            try jw.write(CODES_V6[cid].name);
            try jw.objectField("tiles");
            try jw.write(count);
            try jw.endObject();
        }
        try jw.endArray();
        try jw.objectField("bitstream_checksum");
        try jw.write(plan.bitstream_checksum);
        try jw.objectField("scale_mult_folded");
        try jw.write(true);
        try jw.objectField("lut_mode");
        try jw.write(switch (plan.mode) {
            .identity => "identity",
            .cb3_codebook => "cb3_codebook",
        });
        try jw.objectField("lut_exported");
        try jw.write(plan.cb3 != null);
        try jw.objectField("cb3_a");
        if (plan.cb3) |cb| {
            try jw.beginArray();
            for (cb.a) |v| try jw.write(v);
            try jw.endArray();
        } else {
            try jw.write(null);
        }
        try jw.objectField("cb3_b");
        if (plan.cb3) |cb| {
            try jw.beginArray();
            for (cb.b) |v| try jw.write(v);
            try jw.endArray();
        } else {
            try jw.write(null);
        }
        try jw.objectField("dequant_max_abs_err");
        try jw.write(plan.max_abs_err);
        try jw.objectField("dequant_rel_l2");
        const denom = if (plan.ref_sq > 1e-30) plan.ref_sq else 1e-30;
        try jw.write(@sqrt(plan.diff_sq / denom));
        try jw.endObject();
    }
    try jw.endArray();

    try jw.objectField("qad_run");
    if (options.run_report) |rr| {
        try jw.beginObject();
        try jw.objectField("schema");
        try jw.write("qad_run_v1");
        try jw.objectField("ran");
        try jw.write(rr.ran);
        try jw.objectField("steps");
        try jw.write(rr.steps);
        try jw.objectField("completed_steps");
        try jw.write(rr.completed_steps);
        try jw.objectField("adam_steps");
        try jw.write(rr.adam_steps);
        try jw.objectField("lr_scale");
        try jw.write(rr.lr_scale);
        try jw.objectField("first_kl");
        try jw.write(rr.first_kl);
        try jw.objectField("last_kl");
        try jw.write(rr.last_kl);
        try jw.objectField("skipped_loss");
        try jw.write(rr.skipped_loss);
        try jw.objectField("skipped_grad");
        try jw.write(rr.skipped_grad);
        try jw.objectField("rolled_back");
        try jw.write(rr.rolled_back);
        try jw.objectField("bitstream_checksum_before");
        try jw.write(rr.bitstream_checksum_before);
        try jw.objectField("bitstream_checksum_after");
        try jw.write(rr.bitstream_checksum_after);
        try jw.objectField("bitstream_hash_before");
        try jw.write(rr.bitstream_hash_before);
        try jw.objectField("bitstream_hash_after");
        try jw.write(rr.bitstream_hash_after);
        try jw.objectField("frozen_digest");
        try jw.write(rr.frozen_digest);
        try jw.objectField("layer_count");
        try jw.write(rr.layer_count);
        try jw.objectField("calibration_windows");
        try jw.write(rr.calibration_windows);
        try jw.objectField("calibration_tokens");
        try jw.write(rr.calibration_tokens);
        try jw.objectField("bitstream_preserved");
        try jw.write(rr.bitstream_preserved);
        try jw.endObject();
    } else {
        try jw.write(null);
    }
    try jw.endObject();
    return arena.dupe(u8, out.written());
}

fn exportQadModelWithOptions(
    self: *const Lfm3QadModel,
    io: std.Io,
    allocator: Allocator,
    out_dir: []const u8,
    options: QadExportOptions,
) !QadExportResult {
    if (self.kind != .hi2_v6) return error.UnsupportedCheckpointKind;
    if (out_dir.len == 0) return error.InvalidOutputDirectory;
    if (options.report_filename.len == 0) return error.InvalidReportFilename;
    if (self.projs.len != self.qad_model.layers.len) return error.LayerCountMismatch;

    var arena_state = std.heap.ArenaAllocator.init(allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    const plans = try arena.alloc(LayerExportPlan, self.projs.len);
    for (self.projs, 0..) |pm, i| {
        plans[i] = try planProjectionExport(arena, allocator, self, pm);
    }

    // Folded row scales and any exported CB3 codebook tables replace their
    // source tensors; every other tensor (including packed codes, tile ids and
    // optional tile offsets) is copied byte-for-byte from the source mmap.
    var repl_map = std.StringHashMap(OutReplacement).init(arena);
    defer repl_map.deinit();
    for (plans) |*plan| {
        const rs_shape = try arena.alloc(usize, 1);
        rs_shape[0] = plan.rows;
        try repl_map.put(plan.rs_name, .{
            .dtype = "F32",
            .shape = rs_shape,
            .data = std.mem.sliceAsBytes(plan.new_row_scale),
        });
        if (plan.cb3) |*cb| {
            const shape8 = try arena.alloc(usize, 1);
            shape8[0] = 8;
            try repl_map.put(plan.cb3_a_name, .{
                .dtype = "I8",
                .shape = shape8,
                .data = std.mem.sliceAsBytes(cb.a[0..]),
            });
            try repl_map.put(plan.cb3_b_name, .{
                .dtype = "I8",
                .shape = shape8,
                .data = std.mem.sliceAsBytes(cb.b[0..]),
            });
        }
    }

    var out_fields = std.ArrayList(OutTensorField).empty;
    defer out_fields.deinit(arena);
    for (self.sf.tensors) |*tm| {
        if (repl_map.get(tm.name)) |rep| {
            try out_fields.append(arena, .{
                .name = tm.name,
                .dtype = rep.dtype,
                .shape = rep.shape,
                .data = rep.data,
            });
        } else {
            try out_fields.append(arena, .{
                .name = tm.name,
                .dtype = dtypeString(tm.dtype),
                .shape = tm.shapeSlice(),
                .data = self.sf.data(tm),
            });
        }
    }
    for (plans) |plan| {
        if (plan.cb3 == null) continue;
        if (self.sf.get(plan.cb3_a_name) == null) {
            const rep = repl_map.get(plan.cb3_a_name).?;
            try out_fields.append(arena, .{
                .name = plan.cb3_a_name,
                .dtype = rep.dtype,
                .shape = rep.shape,
                .data = rep.data,
            });
        }
        if (self.sf.get(plan.cb3_b_name) == null) {
            const rep = repl_map.get(plan.cb3_b_name).?;
            try out_fields.append(arena, .{
                .name = plan.cb3_b_name,
                .dtype = rep.dtype,
                .shape = rep.shape,
                .data = rep.data,
            });
        }
    }

    var field_data = std.StringHashMap([]const u8).init(arena);
    defer field_data.deinit();
    for (out_fields.items) |field| {
        try field_data.put(field.name, field.data);
    }

    var source_hash = std.hash.Wyhash.init(0x51A7B17E);
    var output_hash = std.hash.Wyhash.init(0x51A7B17E);
    var codes_preserved = true;
    var ids_preserved = true;
    var tile_off_preserved = true;
    for (plans) |plan| {
        const codes_meta = self.sf.get(plan.codes_name) orelse return error.MissingHi2V6Tensor;
        const codes_src = self.sf.data(codes_meta);
        const codes_out = field_data.get(plan.codes_name) orelse return error.MissingHi2V6Tensor;
        if (!std.mem.eql(u8, codes_src, codes_out)) {
            codes_preserved = false;
            return error.ExportBitstreamMismatch;
        }
        source_hash.update(plan.name);
        source_hash.update(codes_src);
        output_hash.update(plan.name);
        output_hash.update(codes_out);

        const ids_meta = self.sf.get(plan.ids_name) orelse return error.MissingHi2V6Tensor;
        const ids_src = self.sf.data(ids_meta);
        const ids_out = field_data.get(plan.ids_name) orelse return error.MissingHi2V6Tensor;
        if (!std.mem.eql(u8, ids_src, ids_out)) {
            ids_preserved = false;
            return error.ExportBitstreamMismatch;
        }
        source_hash.update(ids_src);
        output_hash.update(ids_out);

        if (self.sf.get(plan.tile_off_name)) |off_meta| {
            const off_src = self.sf.data(off_meta);
            const off_out = field_data.get(plan.tile_off_name) orelse return error.MissingHi2V6Tensor;
            if (!std.mem.eql(u8, off_src, off_out)) {
                tile_off_preserved = false;
                return error.ExportBitstreamMismatch;
            }
            source_hash.update(off_src);
            output_hash.update(off_out);
        }
    }
    if (source_hash.final() != output_hash.final()) return error.ExportBitstreamMismatch;

    var max_abs_err: f32 = 0.0;
    var total_diff_sq: f64 = 0.0;
    var total_ref_sq: f64 = 0.0;
    var codebook_layers: usize = 0;
    for (plans) |plan| {
        if (plan.max_abs_err > max_abs_err) max_abs_err = plan.max_abs_err;
        total_diff_sq += plan.diff_sq;
        total_ref_sq += plan.ref_sq;
        if (plan.cb3 != null) codebook_layers += 1;
    }
    const rel_denom = if (total_ref_sq > 1e-30) total_ref_sq else 1e-30;
    const rel_l2 = @sqrt(total_diff_sq / rel_denom);
    const exact_dequant = max_abs_err == 0.0 and total_diff_sq == 0.0;
    const raw_hash = source_hash.final();
    const qad_checksum = self.qad_model.bitstreamChecksum();
    const qad_hash = self.qad_model.bitstreamHash();

    const stats = ReportStats{
        .layer_count = plans.len,
        .codebook_layers = codebook_layers,
        .scale_mult_folded_layers = plans.len,
        .qad_bitstream_checksum = qad_checksum,
        .qad_bitstream_hash = qad_hash,
        .raw_bitstream_hash = raw_hash,
        .codes_bytes_preserved = codes_preserved,
        .tile_code_ids_bytes_preserved = ids_preserved,
        .tile_off_bytes_preserved = tile_off_preserved,
        .bitstream_preserved = true,
        .max_abs_err = max_abs_err,
        .rel_l2 = rel_l2,
        .diff_sq = total_diff_sq,
        .ref_sq = total_ref_sq,
        .exact_dequant = exact_dequant,
    };

    const config_bytes = try buildExportedConfig(arena, self.config_json, options.report_filename);
    const report_bytes = try buildExportReportJson(arena, plans, stats, options);

    try std.Io.Dir.cwd().createDirPath(io, out_dir);
    const st_path = try std.fs.path.join(arena, &.{ out_dir, "model.safetensors" });
    try writeSafetensorsFields(arena, io, st_path, out_fields.items);
    const cfg_path = try std.fs.path.join(arena, &.{ out_dir, "config.json" });
    try exportWriteBytes(io, cfg_path, config_bytes);
    const report_path = try std.fs.path.join(arena, &.{ out_dir, options.report_filename });
    try exportWriteBytes(io, report_path, report_bytes);

    return .{
        .layer_count = plans.len,
        .codebook_layers = codebook_layers,
        .scale_layers_folded = plans.len,
        .qad_bitstream_checksum = qad_checksum,
        .qad_bitstream_hash = qad_hash,
        .raw_bitstream_hash = raw_hash,
        .bitstream_preserved = true,
        .dequant_max_abs_err = max_abs_err,
        .dequant_rel_l2 = rel_l2,
        .exact_dequant = exact_dequant,
    };
}

fn loadNamedF32(allocator: Allocator, sf: *const SafetensorsFile, name: []const u8, expected_numel: usize) ![]f32 {
    const meta = sf.get(name) orelse return error.MissingTensor;
    if (meta.numel() != expected_numel) return error.TensorShapeMismatch;
    return loadTensorF32(allocator, sf, meta);
}

const DirectForwardCtx = struct {
    model: *Lfm3QadModel,
    alloc: Allocator,
};

fn directForwardCb(
    ctx_opaque: *anyopaque,
    layer_index: usize,
    x: []const f32,
    tokens: usize,
    in_dim: usize,
    out: []f32,
    out_dim: usize,
) anyerror!void {
    const df: *DirectForwardCtx = @ptrCast(@alignCast(ctx_opaque));
    const layer = &df.model.qad_model.layers[layer_index];
    if (tokens == 0 or in_dim != layer.cols or out_dim != layer.rows) return error.LayerShapeMismatch;
    const n_in = tokens * in_dim;
    const n_out = tokens * out_dim;
    if (x.len != n_in or out.len != n_out) return error.InvalidInputShape;
    const x_rot = try df.alloc.alloc(f32, n_in);
    @memcpy(x_rot, x);
    if (layer.rot_in > 1) {
        // `forwardWithOps` already wrapped `x` through R_qad^{-1} R_hi2, so
        // applying qad_run's rotation here yields R_hi2(x_actual), matching
        // qad_run's onLayerForward exactly.
        try qad.rotateActivationInPlace(x_rot, tokens, in_dim, layer.col_seed, layer.col_off, layer.rot_in);
    }
    const x_act = try df.alloc.alloc(f32, n_in);
    const g_saved = try df.alloc.alloc(f32, n_in);
    try qad.rfsActPertokForward(x_rot, tokens, in_dim, layer.rfs_a, x_act, g_saved);
    @memset(out, 0.0);
    for (0..layer.rows) |r| {
        const rs = layer.row_scale[r] * layer.scale_mult[r];
        const crow = layer.codes[r * layer.cols ..][0..layer.cols];
        for (0..layer.cols) |c| {
            const val: f32 = if (layer.lut) |lut|
                rs * lut[@as(usize, @as(u8, @bitCast(crow[c])))]
            else
                rs * @as(f32, @floatFromInt(crow[c]));
            for (0..tokens) |t| out[t * out_dim + r] += x_act[t * in_dim + c] * val;
        }
    }
}

fn directBackwardCb(
    ctx_opaque: *anyopaque,
    layer_index: usize,
    grad_out: []const f32,
    tokens: usize,
    out_dim: usize,
    grad_x: []f32,
) anyerror!void {
    _ = ctx_opaque;
    _ = layer_index;
    _ = grad_out;
    _ = tokens;
    _ = out_dim;
    _ = grad_x;
    return error.DirectBackwardUnavailable;
}

fn engineForwardCb(
    ctx: *anyopaque,
    token_ids: []const u32,
    tokens: usize,
    logits_out: []f32,
    vocab: usize,
    layer_ops: qad.LayerOps,
) anyerror!void {
    const self: *Lfm3QadModel = @ptrCast(@alignCast(ctx));
    if (tokens != token_ids.len) return error.InvalidTokenCount;
    if (vocab != self.cfg.vocab_size) return error.InvalidVocabSize;
    return self.forwardWithOps(token_ids, logits_out, layer_ops);
}

fn engineBackwardCb(
    ctx: *anyopaque,
    token_ids: []const u32,
    tokens: usize,
    grad_logits: []const f32,
    vocab: usize,
    layer_ops: qad.LayerOps,
) anyerror!void {
    const self: *Lfm3QadModel = @ptrCast(@alignCast(ctx));
    if (tokens != token_ids.len) return error.InvalidTokenCount;
    if (vocab != self.cfg.vocab_size) return error.InvalidVocabSize;
    return self.backwardWithOps(token_ids, grad_logits, layer_ops);
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------
const testing = std.testing;

test "lfm3 hi2v6 codec conformance vectors match reference" {
    const Case = struct {
        name: []const u8,
        nbytes: usize,
        first8: [8]i8,
        want_dig: []const u8,
    };
    const cases = [_]Case{
        .{ .name = "u24_tri_k1p5", .nbytes = 48, .first8 = .{ 9, -7, 0, 0, 5, -4, -12, -1 }, .want_dig = "ac1e0572f3861b42" },
        .{ .name = "u24_tri_k2", .nbytes = 64, .first8 = .{ -3, 7, 3, 4, 0, -6, 2, 1 }, .want_dig = "52aa85572bd6d815" },
        .{ .name = "u24_tri_k2p5", .nbytes = 80, .first8 = .{ -7, 1, 13, -5, 2, -1, -7, 4 }, .want_dig = "af8f8421fa1d2983" },
        .{ .name = "u24_tri_f1_k2p5", .nbytes = 80, .first8 = .{ 13, -11, 4, -4, 9, -8, -16, 3 }, .want_dig = "145bc56c71b4d51a" },
        .{ .name = "u24_tri_f1_k2p5_d6", .nbytes = 80, .first8 = .{ 15, -13, 6, -6, 11, -10, -18, 5 }, .want_dig = "24828e5aec149932" },
        .{ .name = "u24_tri_f1_k2p75_d4", .nbytes = 88, .first8 = .{ -6, -1, 8, -7, 8, -12, 6, 1 }, .want_dig = "934fdeda7cc747ed" },
        .{ .name = "u24_tri_f1_k3_d3", .nbytes = 96, .first8 = .{ 0, 4, 6, 1, 3, -9, -1, 4 }, .want_dig = "23ef2317e0901688" },
        .{ .name = "u24_tri_f1_k3", .nbytes = 96, .first8 = .{ 3, 1, 9, -2, 6, -12, -4, 7 }, .want_dig = "770bf811d8291f78" },
        .{ .name = "u24_tri_k3", .nbytes = 96, .first8 = .{ 12, -4, 6, 9, 3, 9, -5, -8 }, .want_dig = "25556a9638f9285f" },
        .{ .name = "u24_tri_f2_k4_d2", .nbytes = 128, .first8 = .{ 3, 1, 1, 6, 2, -12, 0, 3 }, .want_dig = "1a950769c30e8434" },
        .{ .name = "u24_tri_f2_k4p25_d2", .nbytes = 136, .first8 = .{ 0, -4, -8, 12, -5, 11, -6, -4 }, .want_dig = "6043bbb6b0ba4de4" },
        .{ .name = "u24_ih4s_k3p5_d3", .nbytes = 112, .first8 = .{ 15, -3, 15, -8, 4, -12, 6, 8 }, .want_dig = "033fed9425098676" },
        .{ .name = "u24_ih4s_k3p5", .nbytes = 112, .first8 = .{ 18, -6, 14, -7, 5, -15, 5, 9 }, .want_dig = "ad7b35b9143e64bd" },
        .{ .name = "u24_q2z_k4", .nbytes = 128, .first8 = .{ 0, 2, 6, -7, -3, -9, 7, 2 }, .want_dig = "d31a9430142d0a40" },
        .{ .name = "u24_p3sum_k2", .nbytes = 64, .first8 = .{ -21, 39, 25, -31, -15, -19, 25, 2 }, .want_dig = "c1b9507830961001" },
        .{ .name = "u24_p3sum_k2p75", .nbytes = 88, .first8 = .{ -17, -57, 2, -41, 14, -15, 17, -33 }, .want_dig = "6d03e0a039f15d42" },
        .{ .name = "u24_p3sum_k3", .nbytes = 96, .first8 = .{ -1, 19, 45, -51, 5, -39, 5, 22 }, .want_dig = "2c2f992c43aaa37b" },
        .{ .name = "u24_p3sum_k3p25", .nbytes = 104, .first8 = .{ 24, -57, 40, -27, 1, 17, -43, 65 }, .want_dig = "5a6a7b3427b47734" },
        .{ .name = "u24_p3sum_k3p75", .nbytes = 120, .first8 = .{ -3, -71, -24, -15, -32, 11, 63, -79 }, .want_dig = "9a6bfaf8a0543caf" },
        .{ .name = "u24_p4sum_k3", .nbytes = 96, .first8 = .{ -6, 35, 55, -50, 3, -40, 17, 21 }, .want_dig = "78f1cc447ab39488" },
        .{ .name = "u24_p4sum_k3p25", .nbytes = 104, .first8 = .{ 19, -72, 49, -17, -3, 19, -60, 84 }, .want_dig = "ef8702dc31b044b8" },
        .{ .name = "u24_p4sum_k4p25", .nbytes = 136, .first8 = .{ 33, -86, 23, 9, -49, 45, -14, 38 }, .want_dig = "cce9b77be6282926" },
        .{ .name = "plain6", .nbytes = 192, .first8 = .{ -21, 16, -11, 26, 28, -16, 5, 25 }, .want_dig = "5f6e3a4eeb462ae4" },
        .{ .name = "plain8", .nbytes = 256, .first8 = .{ 11, 48, 85, 122, -97, -60, -23, 14 }, .want_dig = "d343deca35b6990f" },
        .{ .name = "u24_p3sum_f3", .nbytes = 160, .first8 = .{ -27, 15, 31, -43, -33, -7, 13, 20 }, .want_dig = "2140be4f2253a30f" },
        .{ .name = "u24_p4sum_f3", .nbytes = 160, .first8 = .{ -34, 23, 43, -46, -41, -4, 21, 25 }, .want_dig = "8cf88a1ef9a8bf08" },
        .{ .name = "u24_p3sum_f3_k5p25", .nbytes = 168, .first8 = .{ 4, -75, 36, -26, -6, 36, -16, 62 }, .want_dig = "288356f92c63f0a2" },
        .{ .name = "u24_p4sum_f3_k5p25", .nbytes = 168, .first8 = .{ -5, -88, 41, -17, -3, 27, -20, 68 }, .want_dig = "f6ed01b499d707ff" },
        .{ .name = "u24_p3sum_f4", .nbytes = 192, .first8 = .{ -12, 15, 16, -25, -27, -22, 28, 11 }, .want_dig = "1714b5d2d1867f58" },
        .{ .name = "u24_p4sum_f4", .nbytes = 192, .first8 = .{ -14, 23, 23, -22, -33, -24, 41, 13 }, .want_dig = "29b26d1b8709d769" },
        .{ .name = "u24_p3sum_f5", .nbytes = 224, .first8 = .{ -42, 59, 48, -27, -3, -54, 30, 12 }, .want_dig = "17f73364830504d6" },
        .{ .name = "u24_p4sum_f5", .nbytes = 224, .first8 = .{ -36, 55, 45, -10, 3, -46, 29, 11 }, .want_dig = "b74cb219368884c5" },
        .{ .name = "plain7", .nbytes = 224, .first8 = .{ -53, -16, 21, 58, -2, -56, 18, -36 }, .want_dig = "9c143510dc16532c" },
    };
    try testing.expectEqual(@as(usize, 33), cases.len);
    for (cases) |c| {
        var cid: ?u8 = null;
        var spec: CodeSpec = undefined;
        for (CODES_V6) |s| {
            if (std.mem.eql(u8, s.name, c.name)) {
                cid = s.code_id;
                spec = s;
                break;
            }
        }
        const id = cid orelse return error.UnknownCodec;
        try testing.expectEqual(c.nbytes, @as(usize, spec.n_words) * 4);
        var raw: [256]u8 = undefined;
        for (0..c.nbytes) |j| raw[j] = @intCast((37 * j + 11) & 0xFF);
        var words: [64]u32 = undefined;
        for (0..spec.n_words) |wi| words[wi] = std.mem.readInt(u32, raw[wi * 4 ..][0..4], .little);
        var out: [TILE_ELEMS]i8 = undefined;
        try decodeTileV6(id, words[0..spec.n_words], null, null, &out);
        try testing.expectEqualSlices(i8, &c.first8, out[0..8]);
        var digest: [32]u8 = undefined;
        std.crypto.hash.sha2.Sha256.hash(std.mem.sliceAsBytes(&out), &digest, .{});
        const hex = std.fmt.bytesToHex(digest[0..8], .lower);
        try testing.expectEqualSlices(u8, c.want_dig, &hex);
    }
}

test "lfm3 hi2/qad rotation wrapper preserves forward and backward basis" {
    const allocator = std.testing.allocator;
    const cols: usize = 2048;
    const tile: usize = 128;
    const col_seed = SEED_COL;
    const signs = try computeWrapperSigns(allocator, cols, tile, col_seed, 0);
    defer allocator.free(signs);

    const x = try allocator.alloc(f32, cols);
    defer allocator.free(x);
    for (x, 0..) |*v, i| {
        const t = @as(f64, @floatFromInt(i));
        v.* = @floatCast(@sin(t * 0.017) + 0.35 * @cos(t * 0.031));
    }

    // Forward: R_qad(diag(signs) * x) == R_hi2(x).
    const hi_rot = try allocator.dupe(f32, x);
    defer allocator.free(hi_rot);
    try rotateHi2ActivationInPlace(hi_rot, 1, cols, 0, col_seed, tile);
    const qad_in = try allocator.alloc(f32, cols);
    defer allocator.free(qad_in);
    for (x, 0..) |v, i| qad_in[i] = v * signs[i];
    try qad.rotateActivationInPlace(qad_in, 1, cols, col_seed, 0, tile);
    var max_fwd: f32 = 0.0;
    for (hi_rot, qad_in) |a, b| max_fwd = @max(max_fwd, @abs(a - b));
    try std.testing.expect(max_fwd < 1e-5);

    // Backward: diag(signs) * R_qad^T(g) == R_hi2^T(g).
    const g = try allocator.alloc(f32, cols);
    defer allocator.free(g);
    for (g, 0..) |*v, i| {
        const t = @as(f64, @floatFromInt(i));
        v.* = @floatCast(@cos(t * 0.023) - 0.25 * @sin(t * 0.041));
    }
    const hi_back = try allocator.dupe(f32, g);
    defer allocator.free(hi_back);
    var tmp: [qad.MAX_ROTATION_TILE]f64 = undefined;
    var base: usize = 0;
    while (base < cols) : (base += tile) {
        for (0..tile) |j| tmp[j] = @as(f64, hi_back[base + j]);
        fwhtNormalizedF64(tmp[0..tile]);
        for (0..tile) |j| {
            hi_back[base + j] = @floatCast(tmp[j] * hi2ColSign(@intCast(base + j), col_seed));
        }
    }
    const qad_back = try allocator.dupe(f32, g);
    defer allocator.free(qad_back);
    try qad.rotateActivationBackwardInPlace(qad_back, 1, cols, col_seed, 0, tile);
    for (qad_back, 0..) |*v, i| v.* *= signs[i];
    var max_bwd: f32 = 0.0;
    for (hi_back, qad_back) |a, b| max_bwd = @max(max_bwd, @abs(a - b));
    try std.testing.expect(max_bwd < 1e-5);
}

fn envPath(name: [:0]const u8) ?[]const u8 {
    const ptr = std.c.getenv(name) orelse return null;
    return std.mem.span(ptr);
}

const GoldenDump = struct {
    allocator: Allocator,
    io: std.Io,
    dir: []const u8,
    tokens: usize,
    hidden: usize,
    vocab: usize,
    states: [25][]f32,
    count: usize = 0,

    fn onHidden(ctx: *anyopaque, stage: DenseStage, layer_index: usize, hidden: []const f32) anyerror!void {
        const self: *GoldenDump = @ptrCast(@alignCast(ctx));
        const slot: usize = switch (stage) {
            .embedding => 0,
            .layer => layer_index + 1,
            .final_norm => 24,
        };
        if (slot >= self.states.len) return error.InvalidGoldenSlot;
        if (hidden.len != self.tokens * self.hidden) return error.InvalidGoldenShape;
        @memcpy(self.states[slot], hidden);
        if (slot + 1 > self.count) self.count = slot + 1;
    }
};

fn writeNpyBytes(io: std.Io, allocator: Allocator, dir: []const u8, filename: []const u8, descr: []const u8, shape: []const usize, payload: []const u8) !void {
    var shape_buf: [64]u8 = undefined;
    var shape_str: []const u8 = undefined;
    if (shape.len == 1) {
        shape_str = try std.fmt.bufPrint(&shape_buf, "{d},", .{shape[0]});
    } else if (shape.len == 2) {
        shape_str = try std.fmt.bufPrint(&shape_buf, "{d}, {d}", .{ shape[0], shape[1] });
    } else return error.UnsupportedNpyRank;
    var header_buf: [256]u8 = undefined;
    const header_text = try std.fmt.bufPrint(&header_buf, "{{'descr': '{s}', 'fortran_order': False, 'shape': ({s}), }}", .{ descr, shape_str });
    var hlen = header_text.len;
    while ((10 + hlen + 1) % 64 != 0) : (hlen += 1) {}
    var full = try allocator.alloc(u8, 10 + hlen + 1 + payload.len);
    defer allocator.free(full);
    @memcpy(full[0..6], "\x93NUMPY");
    full[6] = 1;
    full[7] = 0;
    std.mem.writeInt(u16, full[8..10][0..2], @intCast(hlen + 1), .little);
    @memset(full[10 .. 10 + hlen + 1], ' ');
    @memcpy(full[10 .. 10 + header_text.len], header_text);
    full[10 + hlen] = '\n';
    @memcpy(full[10 + hlen + 1 ..], payload);
    const path = try std.fs.path.join(allocator, &.{ dir, filename });
    defer allocator.free(path);
    const file = if (std.fs.path.isAbsolute(path))
        try std.Io.Dir.createFileAbsolute(io, path, .{})
    else
        try std.Io.Dir.cwd().createFile(io, path, .{});
    defer file.close(io);
    try file.writeStreamingAll(io, full);
}

fn dumpGolden(
    allocator: Allocator,
    io: std.Io,
    dir: []const u8,
    tokens: []const u32,
    vocab: usize,
    hidden: usize,
    states: [25][]const u8,
    logits_last: []const f32,
) !void {
    // ids.npy
    {
        const ids = try allocator.alloc(i64, tokens.len);
        defer allocator.free(ids);
        for (tokens, 0..) |t, i| ids[i] = @intCast(t);
        const bytes = std.mem.sliceAsBytes(ids);
        try writeNpyBytes(io, allocator, dir, "ids.npy", "<i8", &.{tokens.len}, bytes);
    }
    // hNN.npy
    for (0..25) |i| {
        var namebuf: [32]u8 = undefined;
        const name = try std.fmt.bufPrint(&namebuf, "h{d:0>2}.npy", .{i});
        try writeNpyBytes(io, allocator, dir, name, "<f4", &.{ tokens.len, hidden }, states[i]);
    }
    const logits_bytes = std.mem.sliceAsBytes(logits_last);
    try writeNpyBytes(io, allocator, dir, "logits_last.npy", "<f4", &.{vocab}, logits_bytes);
}

test "lfm3 real checkpoint dense/QAD logits, parity dump, and QAD gradients" {
    const ckpt = envPath("QAD_LFM3_CHECKPOINT") orelse return error.SkipZigTest;
    const allocator = testing.allocator;
    var lfm = try load(allocator, testing.io, ckpt);
    defer lfm.deinit();
    const vocab = lfm.cfg.vocab_size;
    const hidden = lfm.cfg.hidden_size;
    const tokens = [_]u32{ 124894, 124895 };
    const n_logits = tokens.len * vocab;

    const dense_logits = try allocator.alloc(f32, n_logits);
    defer allocator.free(dense_logits);
    const golden_dir = envPath("QAD_LFM3_GOLDEN_OUT");
    if (golden_dir) |dir| {
        var states: [25][]f32 = undefined;
        for (&states) |*s| s.* = try allocator.alloc(f32, tokens.len * hidden);
        var loaded_states: usize = 0;
        defer for (states[0..loaded_states]) |s| allocator.free(s);
        for (states, 0..) |s, i| {
            @memset(s, 0.0);
            loaded_states = i + 1;
        }
        var obs = GoldenDump{
            .allocator = allocator,
            .io = testing.io,
            .dir = dir,
            .tokens = tokens.len,
            .hidden = hidden,
            .vocab = vocab,
            .states = states,
        };
        try lfm.forwardDenseLogitsObserved(&tokens, dense_logits, .{
            .ctx = &obs,
            .onHidden = GoldenDump.onHidden,
        });
        const state_views: [25][]const u8 = blk: {
            var views: [25][]const u8 = undefined;
            for (0..25) |i| views[i] = std.mem.sliceAsBytes(states[i]);
            break :blk views;
        };
        try dumpGolden(allocator, testing.io, dir, &tokens, vocab, hidden, state_views, dense_logits[(tokens.len - 1) * vocab ..][0..vocab]);
    } else {
        try lfm.forwardDenseLogits(&tokens, dense_logits);
    }
    try testing.expect(qad.isFiniteSlice(dense_logits));
    for (0..tokens.len) |t| {
        const row = dense_logits[t * vocab ..][0..vocab];
        var am: usize = 0;
        var maxv: f32 = row[0];
        for (row, 0..) |v, i| {
            if (v > maxv) {
                maxv = v;
                am = i;
            }
        }
        var row_sum: f64 = 0.0;
        for (row) |v| row_sum += @floatCast(v);
        std.debug.print("[lfm3-dense] token[{d}] argmax={d} max={e:.5} sum={e:.5}\n", .{ t, am, maxv, row_sum });
    }

    const qad_logits = try allocator.alloc(f32, n_logits);
    defer allocator.free(qad_logits);
    try lfm.forwardQadLogits(&tokens, qad_logits);
    try testing.expect(qad.isFiniteSlice(qad_logits));
    {
        var diff_sq: f64 = 0.0;
        var ref_sq: f64 = 0.0;
        var max_abs: f32 = 0.0;
        for (dense_logits, qad_logits) |d, q| {
            const df = @as(f64, @floatCast(d)) - @as(f64, @floatCast(q));
            diff_sq += df * df;
            ref_sq += @as(f64, @floatCast(d)) * @as(f64, @floatCast(d));
            max_abs = @max(max_abs, @abs(d - q));
        }
        const rel_l2 = @sqrt(diff_sq / @max(ref_sq, 1e-30));
        std.debug.print("[lfm3-qad] initial logits finite: first={e:.5} last={e:.5} vs_dense rel_l2={e:.3} max_abs={e:.3}\n", .{ qad_logits[0], qad_logits[n_logits - 1], rel_l2, max_abs });
    }

    // Teacher log-probabilities from the dense pre-QAD logits.
    const teacher = try allocator.alloc(f32, n_logits);
    defer allocator.free(teacher);
    for (0..tokens.len) |t| {
        const row = dense_logits[t * vocab ..][0..vocab];
        var maxv: f64 = -std.math.inf(f64);
        for (row) |v| maxv = @max(maxv, @as(f64, @floatCast(v)));
        var sum: f64 = 0.0;
        for (row) |v| sum += @exp(@as(f64, @floatCast(v)) - maxv);
        const lse: f32 = @floatCast(maxv + @log(sum));
        for (0..vocab) |v| teacher[t * vocab + v] = row[v] - lse;
    }

    const cal = qad.Calibration{
        .tokens = &tokens,
        .teacher_logp = teacher,
        .vocab = vocab,
        .seq_len = tokens.len,
        .min_tokens = 0,
        .seed = 0,
    };
    const cfg = qad.RunConfig{
        .steps = 1,
        .target_bpw = 2.75,
    };
    var expected_layers: usize = 0;
    for (lfm.cfg.layer_kinds) |kind| expected_layers += if (kind == .conv) 5 else 8;
    try testing.expectEqual(expected_layers, lfm.model().layers.len);
    try testing.expectEqual(lfm.cfg.num_layers, 24);

    const checksum_before = lfm.model().bitstreamChecksum();
    var trainer = try qad.Trainer.init(allocator, lfm.model(), lfm.engine(), cal, cfg, .{});
    defer trainer.deinit();
    const step_res = try trainer.step();
    try testing.expect(step_res.updated);
    try testing.expect(!step_res.skipped_loss);
    try testing.expect(!step_res.skipped_grad);
    try testing.expect(!step_res.rolled_back);
    try testing.expect(std.math.isFinite(step_res.loss));
    try testing.expect(std.math.isFinite(step_res.grad_norm));
    std.debug.print("[lfm3-qad] step0 loss={e:.5} grad_norm={e:.5} adam_steps={d}\n", .{ step_res.loss, step_res.grad_norm, step_res.adam_step });

    var lut_sets: usize = 0;
    var nonzero_lut_grad = false;
    var nonzero_scale_grad = false;
    for (lfm.model().layers) |*layer| {
        try testing.expect(qad.isFiniteSlice(layer.grad_scale_mult));
        for (layer.grad_scale_mult) |g| {
            if (g != 0.0) {
                nonzero_scale_grad = true;
                break;
            }
        }
        if (layer.lut != null) {
            lut_sets += 1;
            try testing.expect(qad.isFiniteSlice(layer.grad_lut));
            for (layer.grad_lut) |g| {
                if (g != 0.0) {
                    nonzero_lut_grad = true;
                    break;
                }
            }
        }
        try testing.expect(qad.isFiniteSlice(layer.scale_mult));
        if (layer.lut) |lut| try testing.expect(qad.isFiniteSlice(lut));
    }
    try testing.expect(lut_sets > 0);
    try testing.expect(nonzero_scale_grad);
    try testing.expect(nonzero_lut_grad);
    try testing.expectEqual(checksum_before, lfm.model().bitstreamChecksum());
    std.debug.print("[lfm3-qad] layers={d} lut_sets={d} nonzero_scale_grad={} nonzero_lut_grad={}\n", .{ lfm.model().layers.len, lut_sets, nonzero_scale_grad, nonzero_lut_grad });
}

// ---------------------------------------------------------------------------
// HI2 v6 QAD export tests (toy 2-layer LFM3 checkpoint)
// ---------------------------------------------------------------------------

const TOY_V6_HIDDEN: usize = 32;
const TOY_V6_INTER: usize = 16;
const TOY_V6_VOCAB: usize = 32;
const TOY_V6_NQ: usize = 16;
const TOY_V6_NKV: usize = 8;
const TOY_V6_HD: usize = 2;
const TOY_V6_CONV_K: usize = 2;

const ToyV6Opts = struct {
    codec: u8 = 14,
    per_tile_ids: bool = false,
    include_tile_off: bool = false,
    custom_cb3: ?Cb3Pair = null,
};

fn toyShape1(arena: Allocator, n: usize) ![]const usize {
    const shape = try arena.alloc(usize, 1);
    shape[0] = n;
    return shape;
}

fn toyShape2(arena: Allocator, a: usize, b: usize) ![]const usize {
    const shape = try arena.alloc(usize, 2);
    shape[0] = a;
    shape[1] = b;
    return shape;
}

fn toyShape3(arena: Allocator, a: usize, b: usize, c: usize) ![]const usize {
    const shape = try arena.alloc(usize, 3);
    shape[0] = a;
    shape[1] = b;
    shape[2] = c;
    return shape;
}

fn toyAddF32(
    arena: Allocator,
    fields: *std.ArrayList(OutTensorField),
    name: []const u8,
    shape: []const usize,
    seed: u64,
    scale: f32,
    bias: f32,
) !void {
    var n: usize = 1;
    for (shape) |d| n *= d;
    const data = try arena.alloc(f32, n);
    var st: u32 = @as(u32, @truncate(seed)) | 1;
    for (data) |*v| {
        st ^= st << 13;
        st ^= st >> 17;
        st ^= st << 5;
        const u: f32 = @as(f32, @floatFromInt(st & 0xFFFF)) / 65535.0;
        v.* = bias + scale * (u - 0.5);
    }
    try fields.append(arena, .{
        .name = try arena.dupe(u8, name),
        .dtype = "F32",
        .shape = shape,
        .data = std.mem.sliceAsBytes(data),
    });
}

fn toyWordsBytes(arena: Allocator, count: usize, seed: u64) ![]const u8 {
    const words = try arena.alloc(u32, count);
    var st: u32 = @as(u32, @truncate(seed)) | 1;
    for (words) |*w| {
        st ^= st << 13;
        st ^= st >> 17;
        st ^= st << 5;
        w.* = st;
    }
    return std.mem.sliceAsBytes(words);
}

fn toyAddV6Projection(
    arena: Allocator,
    fields: *std.ArrayList(OutTensorField),
    prefix: []const u8,
    rows: usize,
    cols: usize,
    seed: u64,
    opts: ToyV6Opts,
) !void {
    const spec = try codeSpec(opts.codec);
    const n_rt = rows / TILE_H;
    const n_kt = cols / TILE_W;
    const n_tiles = n_rt * n_kt;
    const n_words = n_tiles * @as(usize, spec.n_words);

    try fields.append(arena, .{
        .name = try std.fmt.allocPrint(arena, "{s}.hi2v6_codes", .{prefix}),
        .dtype = "I32",
        .shape = try toyShape1(arena, n_words),
        .data = try toyWordsBytes(arena, n_words, seed *% 0x9E3779B1 +% 1),
    });

    const ids_len = if (opts.per_tile_ids) n_tiles else n_rt;
    const ids = try arena.alloc(u8, ids_len);
    @memset(ids, opts.codec);
    try fields.append(arena, .{
        .name = try std.fmt.allocPrint(arena, "{s}.hi2v6_tile_code_id", .{prefix}),
        .dtype = "U8",
        .shape = try toyShape1(arena, ids_len),
        .data = ids,
    });

    if (opts.include_tile_off) {
        const offs = try arena.alloc(u32, n_tiles + 1);
        for (0..n_tiles + 1) |i| offs[i] = @intCast(i * @as(usize, spec.n_words));
        try fields.append(arena, .{
            .name = try std.fmt.allocPrint(arena, "{s}.hi2v6_tile_off", .{prefix}),
            .dtype = "I32",
            .shape = try toyShape1(arena, n_tiles + 1),
            .data = std.mem.sliceAsBytes(offs),
        });
    }

    const rs = try arena.alloc(f32, rows);
    for (rs, 0..) |*v, r| {
        v.* = 0.02 + 0.0005 * @as(f32, @floatFromInt(r)) +
            0.0001 * @as(f32, @floatFromInt(seed % 11));
    }
    try fields.append(arena, .{
        .name = try std.fmt.allocPrint(arena, "{s}.hi2v6_row_scale", .{prefix}),
        .dtype = "F32",
        .shape = try toyShape1(arena, rows),
        .data = std.mem.sliceAsBytes(rs),
    });

    if (opts.custom_cb3) |cb| {
        const a_bytes = try arena.dupe(i8, cb.a[0..]);
        const b_bytes = try arena.dupe(i8, cb.b[0..]);
        try fields.append(arena, .{
            .name = try std.fmt.allocPrint(arena, "{s}.hi2v6_cb3_a", .{prefix}),
            .dtype = "I8",
            .shape = try toyShape1(arena, 8),
            .data = std.mem.sliceAsBytes(a_bytes),
        });
        try fields.append(arena, .{
            .name = try std.fmt.allocPrint(arena, "{s}.hi2v6_cb3_b", .{prefix}),
            .dtype = "I8",
            .shape = try toyShape1(arena, 8),
            .data = std.mem.sliceAsBytes(b_bytes),
        });
    }
}

fn toyWriteV6Checkpoint(allocator: Allocator, io: std.Io, dir: []const u8) !void {
    var arena_state = std.heap.ArenaAllocator.init(allocator);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    try std.Io.Dir.cwd().createDirPath(io, dir);

    const cfg_json =
        \\{"architectures":["Lfm3ForCausalLM"],"model_type":"lfm3","vocab_size":32,"hidden_size":32,"num_hidden_layers":2,"intermediate_size":16,"num_attention_heads":16,"num_key_value_heads":8,"head_dim":2,"conv_L_cache":2,"sliding_window":2,"norm_eps":1e-5,"layer_types":["conv","sliding_attention"],"use_sandwich_norm":true,"tie_word_embeddings":true,"rope_parameters":{"full_attention":{"rope_theta":1000000,"partial_rotary_factor":0.5},"sliding_attention":{"rope_theta":10000,"partial_rotary_factor":1.0}},"quantization_config":{"quant_method":"hi2","format_version":"6.2","codebook":"u24_trellis","transform":"fwht_1d","activation_quant":"pertok_sym_int8","outer_svh":true,"rot_in":16,"rot_out":1,"tile":[16,16]}}
    ;
    const cfg_path = try std.fs.path.join(a, &.{ dir, "config.json" });
    try exportWriteBytes(io, cfg_path, cfg_json);

    var fields = std.ArrayList(OutTensorField).empty;
    defer fields.deinit(a);
    try toyAddF32(a, &fields, "model.embed_tokens.weight", try toyShape2(a, TOY_V6_VOCAB, TOY_V6_HIDDEN), 101, 0.3, 0.0);
    try toyAddF32(a, &fields, "model.embedding_norm.weight", try toyShape1(a, TOY_V6_HIDDEN), 102, 0.0, 1.0);

    // Extra dense marker tensor to verify unrelated tensors are copied verbatim.
    const marker = try a.dupe(u8, &[_]u8{ 1, 2, 3, 4 });
    try fields.append(a, .{
        .name = "custom.marker",
        .dtype = "U8",
        .shape = try toyShape1(a, 4),
        .data = marker,
    });

    // Layer 0: conv block.
    try toyAddF32(a, &fields, "model.layers.0.operator_norm.weight", try toyShape1(a, TOY_V6_HIDDEN), 110, 0.0, 1.0);
    try toyAddF32(a, &fields, "model.layers.0.post_operator_norm.weight", try toyShape1(a, TOY_V6_HIDDEN), 111, 0.0, 1.0);
    try toyAddF32(a, &fields, "model.layers.0.ffn_norm.weight", try toyShape1(a, TOY_V6_HIDDEN), 112, 0.0, 1.0);
    try toyAddF32(a, &fields, "model.layers.0.post_ffn_norm.weight", try toyShape1(a, TOY_V6_HIDDEN), 113, 0.0, 1.0);
    try toyAddF32(a, &fields, "model.layers.0.conv.conv.weight", try toyShape3(a, TOY_V6_HIDDEN, 1, TOY_V6_CONV_K), 114, 0.3, 0.0);
    try toyAddV6Projection(a, &fields, "model.layers.0.conv.in_proj", 3 * TOY_V6_HIDDEN, TOY_V6_HIDDEN, 201, .{
        .codec = 14, // u24_p3sum_k2: trained LUT exported as CB3
        .per_tile_ids = true,
    });
    try toyAddV6Projection(a, &fields, "model.layers.0.conv.out_proj", TOY_V6_HIDDEN, TOY_V6_HIDDEN, 202, .{
        .codec = 23, // plain8: identity LUT + folded scale
        .per_tile_ids = false,
        .include_tile_off = true,
    });
    try toyAddV6Projection(a, &fields, "model.layers.0.feed_forward.w1", TOY_V6_INTER, TOY_V6_HIDDEN, 203, .{
        .codec = 16, // u24_p3sum_k3 with fine bits: trained LUT exported as CB3
        .per_tile_ids = true,
    });
    try toyAddV6Projection(a, &fields, "model.layers.0.feed_forward.w3", TOY_V6_INTER, TOY_V6_HIDDEN, 204, .{
        .codec = 1, // u24_tri_k2: identity LUT
        .per_tile_ids = false,
    });
    try toyAddV6Projection(a, &fields, "model.layers.0.feed_forward.w2", TOY_V6_HIDDEN, TOY_V6_INTER, 205, .{
        .codec = 23,
        .per_tile_ids = true,
    });

    // Layer 1: sliding-attention block.
    try toyAddF32(a, &fields, "model.layers.1.operator_norm.weight", try toyShape1(a, TOY_V6_HIDDEN), 120, 0.0, 1.0);
    try toyAddF32(a, &fields, "model.layers.1.post_operator_norm.weight", try toyShape1(a, TOY_V6_HIDDEN), 121, 0.0, 1.0);
    try toyAddF32(a, &fields, "model.layers.1.ffn_norm.weight", try toyShape1(a, TOY_V6_HIDDEN), 122, 0.0, 1.0);
    try toyAddF32(a, &fields, "model.layers.1.post_ffn_norm.weight", try toyShape1(a, TOY_V6_HIDDEN), 123, 0.0, 1.0);
    try toyAddF32(a, &fields, "model.layers.1.self_attn.q_norm.weight", try toyShape1(a, TOY_V6_HD), 124, 0.0, 1.0);
    try toyAddF32(a, &fields, "model.layers.1.self_attn.k_norm.weight", try toyShape1(a, TOY_V6_HD), 125, 0.0, 1.0);
    const custom_cb3 = Cb3Pair{
        .a = .{ -36, -19, -9, -2, 2, 9, 19, 36 },
        .b = .{ -20, -10, -4, -1, 1, 4, 10, 20 },
    };
    try toyAddV6Projection(a, &fields, "model.layers.1.self_attn.q_proj", TOY_V6_HIDDEN, TOY_V6_HIDDEN, 301, .{
        .codec = 14,
        .per_tile_ids = true,
        .custom_cb3 = custom_cb3,
    });
    try toyAddV6Projection(a, &fields, "model.layers.1.self_attn.k_proj", TOY_V6_NKV * TOY_V6_HD, TOY_V6_HIDDEN, 302, .{
        .codec = 1,
        .per_tile_ids = false,
    });
    try toyAddV6Projection(a, &fields, "model.layers.1.self_attn.v_proj", TOY_V6_NKV * TOY_V6_HD, TOY_V6_HIDDEN, 303, .{
        .codec = 23,
        .per_tile_ids = true,
    });
    try toyAddV6Projection(a, &fields, "model.layers.1.self_attn.gate_proj", TOY_V6_NQ, TOY_V6_HIDDEN, 304, .{
        .codec = 14,
        .per_tile_ids = false,
    });
    try toyAddV6Projection(a, &fields, "model.layers.1.self_attn.o_proj", TOY_V6_HIDDEN, TOY_V6_NQ * TOY_V6_HD, 305, .{
        .codec = 14,
        .per_tile_ids = false,
    });
    try toyAddV6Projection(a, &fields, "model.layers.1.feed_forward.w1", TOY_V6_INTER, TOY_V6_HIDDEN, 306, .{
        .codec = 23,
        .per_tile_ids = false,
    });
    try toyAddV6Projection(a, &fields, "model.layers.1.feed_forward.w3", TOY_V6_INTER, TOY_V6_HIDDEN, 307, .{
        .codec = 1,
        .per_tile_ids = true,
    });
    try toyAddV6Projection(a, &fields, "model.layers.1.feed_forward.w2", TOY_V6_HIDDEN, TOY_V6_INTER, 308, .{
        .codec = 14,
        .per_tile_ids = true,
    });

    const st_path = try std.fs.path.join(a, &.{ dir, "model.safetensors" });
    try writeSafetensorsFields(a, io, st_path, fields.items);
}

fn toyApplyLutShift(layer: *qad.Layer, shift: i32) !void {
    const lut = layer.lut orelse return error.MissingLut;
    for (0..LUT_SIZE) |i| {
        const v: i32 = @intFromFloat(IDENTITY_LUT[i]);
        const nv = v + shift;
        if (nv >= -127 and nv <= 127) {
            lut[i] = @floatFromInt(nv);
        } else {
            lut[i] = IDENTITY_LUT[i];
        }
    }
}

fn toySetTrainedScales(layer: *qad.Layer, layer_idx: usize) void {
    for (layer.scale_mult, 0..) |*sm, r| {
        const k: f32 = @floatFromInt((r + layer_idx) % 7);
        sm.* = 0.82 + 0.035 * k;
    }
}

fn toyProjTensorName(arena: Allocator, prefix: []const u8, suffix: []const u8) ![]u8 {
    return std.fmt.allocPrint(arena, "{s}.{s}", .{ prefix, suffix });
}

fn toyJsonFloat(v: std.json.Value) !f64 {
    return switch (v) {
        .integer => |i| @floatFromInt(i),
        .float => |f| f,
        else => error.TestUnexpectedResult,
    };
}

test "lfm3 hi2v6 qad export folds scales, exports CB3 LUTs, preserves bitstreams, and reloads with exact parity" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const tmp_len = try tmp.dir.realPath(io, &path_buf);
    const tmp_root = path_buf[0..tmp_len];

    const src_dir = try std.fs.path.join(allocator, &.{ tmp_root, "src_v6_toy" });
    defer allocator.free(src_dir);
    const out_dir = try std.fs.path.join(allocator, &.{ tmp_root, "out_qad_v6_toy" });
    defer allocator.free(out_dir);

    try toyWriteV6Checkpoint(allocator, io, src_dir);

    var lfm = try load(allocator, io, src_dir);
    defer lfm.deinit();
    try std.testing.expect(lfm.kind == .hi2_v6);
    try std.testing.expectEqual(@as(usize, 13), lfm.projs.len);

    // Simulate a trained QAD model: non-unit scale_mult plus trained,
    // codebook-representable LUT shifts on three p3sum projections.
    var trained: [13]bool = @splat(false);
    for (lfm.qad_model.layers, 0..) |*layer, i| {
        const pm = lfm.projs[i];
        toySetTrainedScales(layer, i);
        if (pm.layer_idx == 0 and pm.role == .in_proj) {
            try toyApplyLutShift(layer, 1);
            trained[i] = true;
        } else if (pm.layer_idx == 0 and pm.role == .w1) {
            try toyApplyLutShift(layer, -1);
            trained[i] = true;
        } else if (pm.layer_idx == 1 and pm.role == .q) {
            try toyApplyLutShift(layer, 2);
            trained[i] = true;
        }
    }

    const dummy_run = qad.RunReport{
        .ran = true,
        .steps = 5,
        .completed_steps = 5,
        .adam_steps = 5,
        .lr_scale = 0.5,
        .first_kl = 0.2,
        .last_kl = 0.1,
        .skipped_loss = 0,
        .skipped_grad = 0,
        .rolled_back = 0,
        .bitstream_checksum_before = lfm.model().bitstreamChecksum(),
        .bitstream_checksum_after = lfm.model().bitstreamChecksum(),
        .bitstream_hash_before = lfm.model().bitstreamHash(),
        .bitstream_hash_after = lfm.model().bitstreamHash(),
        .frozen_digest = 123,
        .layer_count = 13,
        .calibration_windows = 2,
        .calibration_tokens = 8,
        .bitstream_preserved = true,
    };
    const result = try lfm.exportQadWithOptions(io, allocator, out_dir, .{ .run_report = dummy_run });
    try std.testing.expectEqual(@as(usize, 13), result.layer_count);
    try std.testing.expectEqual(@as(usize, 13), result.scale_layers_folded);
    try std.testing.expectEqual(@as(usize, 3), result.codebook_layers);
    try std.testing.expect(result.bitstream_preserved);
    try std.testing.expect(result.exact_dequant);
    try std.testing.expectEqual(@as(f32, 0.0), result.dequant_max_abs_err);
    try std.testing.expectEqual(@as(f64, 0.0), result.dequant_rel_l2);

    // Raw bitstream tensors and unrelated tensors must be byte-identical.
    const out_st_path = try std.fs.path.join(allocator, &.{ out_dir, "model.safetensors" });
    defer allocator.free(out_st_path);
    var out_sf = try SafetensorsFile.open(allocator, io, out_st_path);
    defer out_sf.deinit();
    var name_arena = std.heap.ArenaAllocator.init(allocator);
    defer name_arena.deinit();
    const na = name_arena.allocator();

    try std.testing.expect(out_sf.get("custom.marker") != null);
    try std.testing.expectEqualSlices(u8, lfm.sf.data(lfm.sf.get("custom.marker").?), out_sf.data(out_sf.get("custom.marker").?));

    for (lfm.projs, 0..) |pm, pi| {
        var pbuf: [384]u8 = undefined;
        const prefix = try projPrefix(&pbuf, pm);
        const codes_name = try toyProjTensorName(na, prefix, "hi2v6_codes");
        const ids_name = try toyProjTensorName(na, prefix, "hi2v6_tile_code_id");
        const off_name = try toyProjTensorName(na, prefix, "hi2v6_tile_off");
        const cb3_a_name = try toyProjTensorName(na, prefix, "hi2v6_cb3_a");
        const cb3_b_name = try toyProjTensorName(na, prefix, "hi2v6_cb3_b");

        const src_codes = lfm.sf.get(codes_name) orelse return error.TestUnexpectedResult;
        const out_codes = out_sf.get(codes_name) orelse return error.TestUnexpectedResult;
        try std.testing.expectEqual(src_codes.dtype, out_codes.dtype);
        try std.testing.expectEqualSlices(usize, src_codes.shapeSlice(), out_codes.shapeSlice());
        try std.testing.expectEqualSlices(u8, lfm.sf.data(src_codes), out_sf.data(out_codes));

        const src_ids = lfm.sf.get(ids_name) orelse return error.TestUnexpectedResult;
        const out_ids = out_sf.get(ids_name) orelse return error.TestUnexpectedResult;
        try std.testing.expectEqualSlices(u8, lfm.sf.data(src_ids), out_sf.data(out_ids));

        if (lfm.sf.get(off_name)) |src_off| {
            const out_off = out_sf.get(off_name) orelse return error.TestUnexpectedResult;
            try std.testing.expectEqualSlices(u8, lfm.sf.data(src_off), out_sf.data(out_off));
        } else {
            try std.testing.expect(out_sf.get(off_name) == null);
        }

        if (trained[pi]) {
            const ca = out_sf.get(cb3_a_name) orelse return error.TestUnexpectedResult;
            const cb = out_sf.get(cb3_b_name) orelse return error.TestUnexpectedResult;
            try std.testing.expect(ca.dtype == .i8 and ca.numel() == 8);
            try std.testing.expect(cb.dtype == .i8 and cb.numel() == 8);
            if (lfm.sf.get(cb3_a_name)) |src_ca| {
                try std.testing.expect(!std.mem.eql(u8, lfm.sf.data(src_ca), out_sf.data(ca)));
            }
        } else {
            // Non-p3sum / identity-LUT projections keep their original CB3 presence.
            const src_a_present = lfm.sf.get(cb3_a_name) != null;
            const out_a_present = out_sf.get(cb3_a_name) != null;
            try std.testing.expectEqual(src_a_present, out_a_present);
        }
    }

    // Reload the exported directory and verify folded scales + exact parity.
    var reloaded = try load(allocator, io, out_dir);
    defer reloaded.deinit();
    try std.testing.expectEqual(lfm.projs.len, reloaded.projs.len);

    for (lfm.projs, 0..) |pm, pi| {
        const src_layer = &lfm.qad_model.layers[pm.qad_index];
        const out_layer = &reloaded.qad_model.layers[pm.qad_index];
        try std.testing.expectEqual(src_layer.rows, out_layer.rows);
        try std.testing.expectEqual(src_layer.cols, out_layer.cols);

        for (out_layer.scale_mult) |sm| try std.testing.expectEqual(@as(f32, 1.0), sm);
        for (0..src_layer.rows) |r| {
            const expected_rs = src_layer.row_scale[r] * src_layer.scale_mult[r];
            try std.testing.expectEqual(expected_rs, out_layer.row_scale[r]);
        }

        const src_codes = src_layer.codes;
        const out_codes = out_layer.codes;
        if (!trained[pi]) {
            try std.testing.expectEqualSlices(i8, src_codes, out_codes);
        } else {
            try std.testing.expect(!std.mem.eql(i8, src_codes, out_codes));
        }

        const cols = src_layer.cols;
        for (0..src_layer.rows) |r| {
            const src_rs = src_layer.row_scale[r] * src_layer.scale_mult[r];
            const out_rs = out_layer.row_scale[r] * out_layer.scale_mult[r];
            for (0..cols) |c| {
                const idx = r * cols + c;
                const src_code = src_codes[idx];
                const out_code = out_codes[idx];
                const src_lut_val = if (src_layer.lut) |lut| lut[@as(u8, @bitCast(src_code))] else @as(f32, @floatFromInt(src_code));
                const out_lut_val = if (out_layer.lut) |lut| lut[@as(u8, @bitCast(out_code))] else @as(f32, @floatFromInt(out_code));
                const expected = src_rs * src_lut_val;
                const got = out_rs * out_lut_val;
                try std.testing.expectEqual(expected, got);
            }
        }
    }

    // Forward logits on the reloaded checkpoint match the source model.
    const tokens = [_]u32{ 1, 2, 3 };
    const n_logits = tokens.len * lfm.cfg.vocab_size;
    const src_logits = try allocator.alloc(f32, n_logits);
    defer allocator.free(src_logits);
    const out_logits = try allocator.alloc(f32, n_logits);
    defer allocator.free(out_logits);
    try lfm.forwardDenseLogits(&tokens, src_logits);
    try reloaded.forwardDenseLogits(&tokens, out_logits);
    for (src_logits, out_logits) |a, b| {
        try std.testing.expect(@abs(a - b) <= 1e-6);
    }

    // Config and QAD report are complete and machine-readable.
    const cfg_path = try std.fs.path.join(allocator, &.{ out_dir, "config.json" });
    defer allocator.free(cfg_path);
    const cfg_bytes = try readFileAlloc(io, allocator, cfg_path, 1 << 20);
    defer allocator.free(cfg_bytes);
    var cfg_parsed = try std.json.parseFromSlice(std.json.Value, allocator, cfg_bytes, .{});
    defer cfg_parsed.deinit();
    try std.testing.expectEqualStrings("lfm3", cfg_parsed.value.object.get("model_type").?.string);
    const qc_obj = cfg_parsed.value.object.get("quantization_config").?.object;
    try std.testing.expectEqual(true, qc_obj.get("qad").?.bool);
    try std.testing.expectEqualStrings(QAD_REPORT_FILENAME, qc_obj.get("qad_report").?.string);

    const report_path = try std.fs.path.join(allocator, &.{ out_dir, QAD_REPORT_FILENAME });
    defer allocator.free(report_path);
    const report_bytes = try readFileAlloc(io, allocator, report_path, 4 << 20);
    defer allocator.free(report_bytes);
    var report_parsed = try std.json.parseFromSlice(std.json.Value, allocator, report_bytes, .{});
    defer report_parsed.deinit();
    const report_obj = report_parsed.value.object;
    try std.testing.expectEqualStrings("lfm3_qad_export_v1", report_obj.get("schema").?.string);
    try std.testing.expectEqual(true, report_obj.get("qad").?.bool);
    try std.testing.expectEqual(@as(i64, 13), report_obj.get("layer_count").?.integer);
    try std.testing.expectEqual(@as(i64, 3), report_obj.get("codebook_layer_count").?.integer);
    try std.testing.expectEqual(true, report_obj.get("codes_bytes_preserved").?.bool);
    try std.testing.expectEqual(true, report_obj.get("bitstream_preserved").?.bool);
    const parity = report_obj.get("dequant_parity").?.object;
    try std.testing.expectEqual(true, parity.get("exact").?.bool);
    try std.testing.expectEqual(@as(f64, 0.0), try toyJsonFloat(parity.get("max_abs_err").?));
    try std.testing.expectEqual(@as(usize, 13), report_obj.get("layers").?.array.items.len);
    const run_obj = report_obj.get("qad_run").?.object;
    try std.testing.expectEqualStrings("qad_run_v1", run_obj.get("schema").?.string);
    try std.testing.expectEqual(true, run_obj.get("ran").?.bool);
    try std.testing.expectEqual(@as(i64, 5), run_obj.get("completed_steps").?.integer);
    try std.testing.expectEqual(true, run_obj.get("bitstream_preserved").?.bool);
}

const ToyManifestOpts = struct {
    omit_projection: ?usize = null,
    omit_lut_projection: ?usize = null,
    omit_scale_projection: ?usize = null,
    truncate_lut_projection: ?usize = null,
};

fn toyWriteQadManifest(
    allocator: Allocator,
    io: std.Io,
    path: []const u8,
    lfm: *const Lfm3QadModel,
    opts: ToyManifestOpts,
) !void {
    var arena_state = std.heap.ArenaAllocator.init(allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    var fields = std.ArrayList(OutTensorField).empty;
    for (lfm.projs, 0..) |pm, pi| {
        if (opts.omit_projection) |skip| {
            if (skip == pi) continue;
        }
        var pbuf: [384]u8 = undefined;
        const prefix = try projPrefix(&pbuf, pm);
        const layer = &lfm.qad_model.layers[pm.qad_index];
        if (opts.omit_lut_projection == null or opts.omit_lut_projection.? != pi) {
            const lut = layer.lut orelse return error.MissingLut;
            if (opts.truncate_lut_projection != null and opts.truncate_lut_projection.? == pi) {
                const short = try arena.alloc(f32, LUT_SIZE - 1);
                @memcpy(short, lut[0 .. LUT_SIZE - 1]);
                try fields.append(arena, .{
                    .name = try std.fmt.allocPrint(arena, "{s}.hi2v6_qad_lut", .{prefix}),
                    .dtype = "F32",
                    .shape = try toyShape1(arena, LUT_SIZE - 1),
                    .data = std.mem.sliceAsBytes(short),
                });
            } else {
                try fields.append(arena, .{
                    .name = try std.fmt.allocPrint(arena, "{s}.hi2v6_qad_lut", .{prefix}),
                    .dtype = "F32",
                    .shape = try toyShape1(arena, LUT_SIZE),
                    .data = std.mem.sliceAsBytes(lut),
                });
            }
        }
        if (opts.omit_scale_projection == null or opts.omit_scale_projection.? != pi) {
            try fields.append(arena, .{
                .name = try std.fmt.allocPrint(arena, "{s}.hi2v6_qad_scale_mult", .{prefix}),
                .dtype = "F32",
                .shape = try toyShape1(arena, layer.scale_mult.len),
                .data = std.mem.sliceAsBytes(layer.scale_mult),
            });
        }
    }
    try writeSafetensorsFields(arena, io, path, fields.items);
}

fn toyWriteFullQadExport(
    allocator: Allocator,
    io: std.Io,
    lfm: *const Lfm3QadModel,
    out_dir: []const u8,
    manifest_opts: ToyManifestOpts,
) !void {
    var arena_state = std.heap.ArenaAllocator.init(allocator);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    try std.Io.Dir.cwd().createDirPath(io, out_dir);

    // Config: mark as full-QAD export (qad + qad_model), mirroring pipeline
    // qadWriteUpdatedConfig.
    var parsed = try std.json.parseFromSlice(std.json.Value, a, lfm.config_json, .{});
    switch (parsed.value) {
        .object => {},
        else => return error.InvalidConfig,
    }
    const root = &parsed.value.object;
    var qc_ptr = root.getPtr("quantization_config");
    if (qc_ptr == null or qc_ptr.?.* != .object) {
        try root.put(a, "quantization_config", .{ .object = .empty });
        qc_ptr = root.getPtr("quantization_config");
    }
    const qc = &qc_ptr.?.object;
    try qc.put(a, "qad", .{ .bool = true });
    try qc.put(a, "qad_model", .{ .bool = true });
    var cfg_out = std.Io.Writer.Allocating.init(a);
    defer cfg_out.deinit();
    var stringify: std.json.Stringify = .{ .writer = &cfg_out.writer, .options = .{} };
    try stringify.write(parsed.value);
    const cfg_path = try std.fs.path.join(a, &.{ out_dir, "config.json" });
    try exportWriteBytes(io, cfg_path, cfg_out.written());

    // Model safetensors: fold scale_mult into hi2v6_row_scale like
    // pipeline qadWriteExportedModel, preserving all other tensors verbatim.
    var rs_map = std.StringHashMap(usize).init(a);
    for (lfm.projs, 0..) |pm, pi| {
        var pbuf: [384]u8 = undefined;
        const prefix = try projPrefix(&pbuf, pm);
        const rs_name = try std.fmt.allocPrint(a, "{s}.hi2v6_row_scale", .{prefix});
        try rs_map.put(rs_name, pi);
    }
    var model_fields = std.ArrayList(OutTensorField).empty;
    for (lfm.sf.tensors) |*tm| {
        if (rs_map.get(tm.name)) |pi| {
            const layer = &lfm.qad_model.layers[lfm.projs[pi].qad_index];
            const effective = try a.alloc(f32, layer.rows);
            for (0..layer.rows) |r| effective[r] = layer.row_scale[r] * layer.scale_mult[r];
            try model_fields.append(a, .{
                .name = tm.name,
                .dtype = "F32",
                .shape = tm.shapeSlice(),
                .data = std.mem.sliceAsBytes(effective),
            });
        } else {
            try model_fields.append(a, .{
                .name = tm.name,
                .dtype = dtypeString(tm.dtype),
                .shape = tm.shapeSlice(),
                .data = lfm.sf.data(tm),
            });
        }
    }
    const model_path = try std.fs.path.join(a, &.{ out_dir, "model.safetensors" });
    try writeSafetensorsFields(a, io, model_path, model_fields.items);

    const manifest_path = try std.fs.path.join(a, &.{ out_dir, "qad_manifest.safetensors" });
    try toyWriteQadManifest(allocator, io, manifest_path, lfm, manifest_opts);
}

test "lfm3 full-qad manifest reload reproduces trained LUTs and logits" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const tmp_len = try tmp.dir.realPath(io, &path_buf);
    const tmp_root = path_buf[0..tmp_len];

    const src_dir = try std.fs.path.join(allocator, &.{ tmp_root, "src_v6_full_qad" });
    defer allocator.free(src_dir);
    const out_dir = try std.fs.path.join(allocator, &.{ tmp_root, "out_v6_full_qad" });
    defer allocator.free(out_dir);
    try toyWriteV6Checkpoint(allocator, io, src_dir);

    var lfm = try load(allocator, io, src_dir);
    defer lfm.deinit();
    try std.testing.expect(lfm.kind == .hi2_v6);
    try std.testing.expect(!lfm.cfg.qad);
    try std.testing.expect(!lfm.cfg.qad_model);

    // Simulate full-QAD-trained parameters: non-unit row multipliers and
    // fractional LUT corrections (only the sidecar manifest can carry these).
    for (lfm.qad_model.layers, 0..) |*layer, i| {
        toySetTrainedScales(layer, i);
        const lut = layer.lut orelse return error.TestUnexpectedResult;
        for (0..LUT_SIZE) |k| {
            const id: i32 = @intFromFloat(IDENTITY_LUT[k]);
            if (id >= -100 and id <= 100) {
                const delta: f32 = @as(f32, @floatFromInt((k + i) % 7)) * 0.125 - 0.375;
                lut[k] = @as(f32, @floatFromInt(id)) * 0.9375 + delta;
            }
        }
    }

    const tokens = [_]u32{ 1, 2, 3 };
    const n_logits = tokens.len * lfm.cfg.vocab_size;
    const before_logits = try allocator.alloc(f32, n_logits);
    defer allocator.free(before_logits);
    try lfm.forwardQadLogits(&tokens, before_logits);
    const codes_checksum_before = lfm.qad_model.bitstreamChecksum();

    try toyWriteFullQadExport(allocator, io, &lfm, out_dir, .{});

    var reloaded = try load(allocator, io, out_dir);
    defer reloaded.deinit();
    try std.testing.expectEqual(lfm.projs.len, reloaded.projs.len);
    try std.testing.expectEqual(codes_checksum_before, reloaded.qad_model.bitstreamChecksum());
    for (lfm.projs) |pm| {
        const src_layer = &lfm.qad_model.layers[pm.qad_index];
        const out_layer = &reloaded.qad_model.layers[pm.qad_index];
        try std.testing.expectEqualSlices(i8, src_layer.codes, out_layer.codes);
        for (out_layer.scale_mult) |sm| try std.testing.expectEqual(@as(f32, 1.0), sm);
        for (0..src_layer.rows) |r| {
            const effective = src_layer.row_scale[r] * src_layer.scale_mult[r];
            try std.testing.expectEqual(effective, out_layer.row_scale[r]);
        }
        try std.testing.expectEqualSlices(f32, src_layer.lut.?, out_layer.lut.?);
    }

    const after_logits = try allocator.alloc(f32, n_logits);
    defer allocator.free(after_logits);
    try reloaded.forwardQadLogits(&tokens, after_logits);
    var max_abs: f32 = 0.0;
    for (before_logits, after_logits) |a, b| max_abs = @max(max_abs, @abs(a - b));
    try std.testing.expect(max_abs <= 1e-5);

    const manifest_path = try std.fs.path.join(allocator, &.{ out_dir, "qad_manifest.safetensors" });
    defer allocator.free(manifest_path);

    // Partial manifest: missing one projection's LUT/scale pair must fail.
    try toyWriteQadManifest(allocator, io, manifest_path, &lfm, .{ .omit_projection = 3 });
    try std.testing.expectError(error.QadManifestIncomplete, load(allocator, io, out_dir));

    // Partial manifest: missing LUT for one layer must fail.
    try toyWriteQadManifest(allocator, io, manifest_path, &lfm, .{ .omit_lut_projection = 2 });
    try std.testing.expectError(error.QadManifestIncomplete, load(allocator, io, out_dir));

    // Partial manifest: missing scale_mult for one layer must fail.
    try toyWriteQadManifest(allocator, io, manifest_path, &lfm, .{ .omit_scale_projection = 4 });
    try std.testing.expectError(error.QadManifestIncomplete, load(allocator, io, out_dir));

    // Shape mismatch in a manifest LUT must fail explicitly.
    try toyWriteQadManifest(allocator, io, manifest_path, &lfm, .{ .truncate_lut_projection = 1 });
    try std.testing.expectError(error.QadManifestShapeMismatch, load(allocator, io, out_dir));

    // Default load treats a manifest-less v6 checkpoint (older QAD/baked row
    // scales) as a valid base with identity LUTs; strict loading rejects it.
    try std.Io.Dir.deleteFileAbsolute(io, manifest_path);
    var no_manifest = try load(allocator, io, out_dir);
    defer no_manifest.deinit();
    try std.testing.expect(no_manifest.kind == .hi2_v6);
    for (no_manifest.qad_model.layers) |layer| {
        for (layer.scale_mult) |sm| try std.testing.expectEqual(@as(f32, 1.0), sm);
        const lut = layer.lut orelse return error.TestUnexpectedResult;
        try std.testing.expectEqualSlices(f32, &IDENTITY_LUT, lut);
    }
    try std.testing.expectError(error.QadManifestMissing, loadStrict(allocator, io, out_dir));
    try std.testing.expectError(error.QadManifestMissing, loadWithOptions(allocator, io, out_dir, .{ .require_manifest = true }));
}

test "lfm3 non-qad v6 checkpoint loads without manifest as before" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const tmp_len = try tmp.dir.realPath(io, &path_buf);
    const tmp_root = path_buf[0..tmp_len];
    const src_dir = try std.fs.path.join(allocator, &.{ tmp_root, "src_v6_plain" });
    defer allocator.free(src_dir);
    try toyWriteV6Checkpoint(allocator, io, src_dir);

    var lfm = try load(allocator, io, src_dir);
    defer lfm.deinit();
    try std.testing.expect(lfm.kind == .hi2_v6);
    try std.testing.expect(!lfm.cfg.qad);
    try std.testing.expect(!lfm.cfg.qad_model);
    try std.testing.expectEqual(@as(usize, 13), lfm.qad_model.layers.len);
    for (lfm.qad_model.layers) |layer| {
        for (layer.scale_mult) |sm| try std.testing.expectEqual(@as(f32, 1.0), sm);
        const lut = layer.lut orelse return error.TestUnexpectedResult;
        try std.testing.expectEqualSlices(f32, &IDENTITY_LUT, lut);
    }
    const tokens = [_]u32{ 1, 2 };
    const logits = try allocator.alloc(f32, tokens.len * lfm.cfg.vocab_size);
    defer allocator.free(logits);
    try lfm.forwardQadLogits(&tokens, logits);
    try std.testing.expect(qad.isFiniteSlice(logits));
}

test "lfm3 hi2v6 qad export rejects unsupported codec LUT and unrepresentable p3sum LUT" {
    const allocator = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const tmp_len = try tmp.dir.realPath(io, &path_buf);
    const tmp_root = path_buf[0..tmp_len];

    const src_dir = try std.fs.path.join(allocator, &.{ tmp_root, "src_v6_reject" });
    defer allocator.free(src_dir);
    try toyWriteV6Checkpoint(allocator, io, src_dir);

    // 1) Projection with a codec that has no v6 LUT/codebook slot (plain8).
    {
        var lfm = try load(allocator, io, src_dir);
        defer lfm.deinit();
        var plain_idx: ?usize = null;
        for (lfm.projs, 0..) |pm, i| {
            if (pm.layer_idx == 1 and pm.role == .w1) {
                plain_idx = i;
                break;
            }
        }
        const pi = plain_idx orelse return error.TestUnexpectedResult;
        const layer = &lfm.qad_model.layers[lfm.projs[pi].qad_index];
        layer.lut.?[0] = 7.0; // non-identity trained LUT on plain8

        const out_dir = try std.fs.path.join(allocator, &.{ tmp_root, "out_reject_plain8" });
        defer allocator.free(out_dir);
        try std.testing.expectError(error.UnsupportedHi2V6LutCodec, lfm.exportQad(io, allocator, out_dir));
        const st_path = try std.fs.path.join(allocator, &.{ out_dir, "model.safetensors" });
        defer allocator.free(st_path);
        if (std.Io.Dir.openFileAbsolute(io, st_path, .{})) |f| {
            f.close(io);
            return error.TestUnexpectedResult;
        } else |_| {}
    }

    // 2) p3sum projection whose trained LUT values are fractional and therefore
    // cannot be represented by the integer CB3 codebook tables.
    {
        var lfm = try load(allocator, io, src_dir);
        defer lfm.deinit();
        var p3_idx: ?usize = null;
        for (lfm.projs, 0..) |pm, i| {
            if (pm.layer_idx == 0 and pm.role == .in_proj) {
                p3_idx = i;
                break;
            }
        }
        const pi = p3_idx orelse return error.TestUnexpectedResult;
        const layer = &lfm.qad_model.layers[lfm.projs[pi].qad_index];
        const lut = layer.lut.?;
        for (0..LUT_SIZE) |i| {
            const v: i32 = @intFromFloat(IDENTITY_LUT[i]);
            if (v >= -100 and v <= 100) {
                lut[i] = @as(f32, @floatFromInt(v)) + 0.25;
            }
        }

        const out_dir = try std.fs.path.join(allocator, &.{ tmp_root, "out_reject_p3sum_frac" });
        defer allocator.free(out_dir);
        try std.testing.expectError(error.UnrepresentableHi2V6Lut, lfm.exportQad(io, allocator, out_dir));
        const st_path = try std.fs.path.join(allocator, &.{ out_dir, "model.safetensors" });
        defer allocator.free(st_path);
        if (std.Io.Dir.openFileAbsolute(io, st_path, .{})) |f| {
            f.close(io);
            return error.TestUnexpectedResult;
        } else |_| {}
    }

    // 3) p3sum projection with an integer LUT value outside the v6 int8 code
    // range, which no CB3 table can produce.
    {
        var lfm = try load(allocator, io, src_dir);
        defer lfm.deinit();
        var p3_idx: ?usize = null;
        for (lfm.projs, 0..) |pm, i| {
            if (pm.layer_idx == 0 and pm.role == .in_proj) {
                p3_idx = i;
                break;
            }
        }
        const pi = p3_idx orelse return error.TestUnexpectedResult;
        const layer = &lfm.qad_model.layers[lfm.projs[pi].qad_index];
        const lut = layer.lut.?;
        const code = layer.codes[0];
        lut[@as(u8, @bitCast(code))] = 200.0;

        const out_dir = try std.fs.path.join(allocator, &.{ tmp_root, "out_reject_p3sum_range" });
        defer allocator.free(out_dir);
        try std.testing.expectError(error.UnrepresentableHi2V6Lut, lfm.exportQad(io, allocator, out_dir));
        const st_path = try std.fs.path.join(allocator, &.{ out_dir, "model.safetensors" });
        defer allocator.free(st_path);
        if (std.Io.Dir.openFileAbsolute(io, st_path, .{})) |f| {
            f.close(io);
            return error.TestUnexpectedResult;
        } else |_| {}
    }
}
