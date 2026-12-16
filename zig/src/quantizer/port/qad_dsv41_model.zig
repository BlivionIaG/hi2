// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the hix2 project
//! DeepSeek-V4.1 QAD model runner over a PTQ HI2 v6 checkpoint.
//!
//! Scope:
//! - parse `config.json` with `qad_dsv41_config` plus the checkpoint's
//!   `quantization_config` (rotation tile, seeds, optional block scales);
//! - read PTQ HI2 v6 tensors (`*.hi2v6_codes`, `.hi2v6_row_scale`,
//!   `.hi2v6_tile_code_id`, optional `.hi2v6_tile_off`, `.hi2v6_cb3_a/b`,
//!   `.hi2v6_blk_scale`) and dense norms/router weights from a single
//!   `model.safetensors` file using the same portable mmap layout as
//!   `qad_lfm3_model.zig`;
//! - map tensor names with `qad_dsv41_tensor_map.classify`; unknown,
//!   unsupported, duplicate or missing QAD tensors are hard errors;
//! - construct one `qad_dsv41_layer.Layer` per decoder layer with
//!   `qad_v6.QadLinear` / `BatchedExpertsV6` weights, preserving the caller's
//!   `QadInitOptions`;
//! - run the decoder layer stack (`forward`), train one layer through
//!   `qad_layerwise.runLayer` (`qadLayer`), and export updated QAD row scales
//!   / codebooks while copying every other tensor byte-for-byte (`exportQad`).
//!
//! Not covered by `qad_dsv41_layer`: embeddings/lm head, mHC residuals,
//! compressor/indexer sparse MLA, YaRN RoPE scaling, engram/PLE and vision.
//! Those tensors are never interpreted here; dense non-QAD tensors are
//! preserved verbatim on export, while QAD tensors for unsupported roles are
//! rejected.
//!
//! Module gate (qad_v6 imports hi2_v6 / kir_compute / safetensors_write):
//! zig test --dep hi2_v6 --dep kir_compute --dep safetensors_write \
//!   -Mroot=src/quantizer/port/qad_dsv41_model.zig \
//!   -Mhi2_v6=src/loader/hi2_v6.zig \
//!   -Mkir_compute=src/quantizer/kir_compute.zig \
//!   -Msafetensors_write=src/loader/safetensors_write.zig
const std = @import("std");
const Allocator = std.mem.Allocator;
const hi2_v6 = @import("hi2_v6");
const safetensors_write = @import("safetensors_write");
const qad = @import("qad_v6.zig");
const ds_cfg = @import("qad_dsv41_config.zig");
const tensor_map = @import("qad_dsv41_tensor_map.zig");
const ds_layer = @import("qad_dsv41_layer.zig");
const layerwise = @import("qad_layerwise.zig");

const TILE_H: usize = hi2_v6.TILE_H_V6;
const TILE_W: usize = hi2_v6.TILE_W_V6;

const SUF_CODES = ".hi2v6_codes";
const SUF_ROW_SCALE = ".hi2v6_row_scale";
const SUF_TILE_ID = ".hi2v6_tile_code_id";
const SUF_TILE_OFF = ".hi2v6_tile_off";
const SUF_CB3_A = ".hi2v6_cb3_a";
const SUF_CB3_B = ".hi2v6_cb3_b";
const SUF_BLK_SCALE = ".hi2v6_blk_scale";

pub const Options = struct {
    /// Forwarded verbatim to `qad_v6.QadLinear.init` for every projection and
    /// expert weight.
    qad: qad.QadInitOptions = .{},
};

/// HI2 v6 tensor metadata read from `config.json` `quantization_config`.
pub const QuantMeta = struct {
    outer_svh: bool,
    rot_in: u32,
    rot_out: u32,
    col_seed: u32,
    row_seed: u32,
    col_off: u32,
    row_off: u32,
    blk_k: u32,
};

pub const ExportResult = struct {
    tensor_count: usize,
    updated_row_scales: usize,
    updated_cb3_fields: usize,
};

// ---------------------------------------------------------------------------
// quantization_config parsing
// ---------------------------------------------------------------------------

fn qObjInt(obj: std.json.ObjectMap, key: []const u8) !?i64 {
    const v = obj.get(key) orelse return null;
    return switch (v) {
        .integer => |i| i,
        .float => |f| if (f >= @as(f64, @floatFromInt(std.math.minInt(i64))) and
            f <= @as(f64, @floatFromInt(std.math.maxInt(i64))))
            @intFromFloat(f)
        else
            error.InvalidQuantConfig,
        else => error.InvalidQuantConfig,
    };
}

fn qObjBool(obj: std.json.ObjectMap, key: []const u8) !?bool {
    const v = obj.get(key) orelse return null;
    return switch (v) {
        .bool => |b| b,
        else => error.InvalidQuantConfig,
    };
}

fn qObjString(obj: std.json.ObjectMap, key: []const u8) !?[]const u8 {
    const v = obj.get(key) orelse return null;
    return switch (v) {
        .string => |s| s,
        else => error.InvalidQuantConfig,
    };
}

fn parseQuantMeta(allocator: Allocator, config_bytes: []const u8) !QuantMeta {
    const parsed = try std.json.parseFromSlice(std.json.Value, allocator, config_bytes, .{});
    defer parsed.deinit();
    const root = switch (parsed.value) {
        .object => |o| o,
        else => return error.InvalidConfig,
    };
    var qv: ?std.json.Value = root.get("quantization_config");
    if (qv == null) {
        if (root.get("text_config")) |tc| {
            if (tc == .object) qv = tc.object.get("quantization_config");
        }
    }
    const qobj = switch (qv orelse return error.MissingQuantConfig) {
        .object => |o| o,
        else => return error.InvalidQuantConfig,
    };

    if (try qObjString(qobj, "quant_method")) |method| {
        if (!std.mem.eql(u8, method, "hi2") and !std.mem.eql(u8, method, "hi2v6")) {
            return error.UnsupportedQuantMethod;
        }
    }
    if (try qObjString(qobj, "format_version")) |ver| {
        if (ver.len == 0 or ver[0] != '6') return error.UnsupportedQuantFormat;
    }
    if (try qObjString(qobj, "activation_quant")) |aq| {
        if (!std.mem.eql(u8, aq, "pertok_sym_int8")) return error.UnsupportedActivationQuant;
    }
    if (qobj.get("tile")) |tile_v| {
        const arr = switch (tile_v) {
            .array => |a| a,
            else => return error.InvalidQuantConfig,
        };
        if (arr.items.len != 2) return error.InvalidQuantConfig;
        const h: i64 = switch (arr.items[0]) {
            .integer => |i| i,
            else => return error.InvalidQuantConfig,
        };
        const w: i64 = switch (arr.items[1]) {
            .integer => |i| i,
            else => return error.InvalidQuantConfig,
        };
        if (h != @as(i64, @intCast(TILE_H)) or w != @as(i64, @intCast(TILE_W))) {
            return error.InvalidQuantConfig;
        }
    }

    const outer_svh = (try qObjBool(qobj, "outer_svh")) orelse true;
    const rot_in_i = (try qObjInt(qobj, "rot_in")) orelse 128;
    if (rot_in_i <= 0 or rot_in_i > std.math.maxInt(u32)) return error.InvalidQuantConfig;
    const rot_in: u32 = @intCast(rot_in_i);
    var rot_supported = false;
    for (qad.ROT_TILES_SUPPORTED) |r| {
        if (r == rot_in) rot_supported = true;
    }
    if (!rot_supported) return error.UnsupportedQuantRotation;
    const rot_out_i = (try qObjInt(qobj, "rot_out")) orelse 1;
    if (rot_out_i != 1) return error.UnsupportedQuantRotation;

    const col_seed = if (try qObjInt(qobj, "col_seed")) |v| @as(u32, @truncate(@as(u64, @bitCast(v)))) else hi2_v6.SEED_COL;
    const row_seed = if (try qObjInt(qobj, "row_seed")) |v| @as(u32, @truncate(@as(u64, @bitCast(v)))) else hi2_v6.SEED_ROW_V6;
    const col_off_i = (try qObjInt(qobj, "col_off")) orelse 0;
    const row_off_i = (try qObjInt(qobj, "row_off")) orelse 0;
    if (col_off_i < 0 or col_off_i > std.math.maxInt(u32)) return error.InvalidQuantConfig;
    if (row_off_i < 0 or row_off_i > std.math.maxInt(u32)) return error.InvalidQuantConfig;
    const blk_k_i = (try qObjInt(qobj, "blk_k")) orelse 0;
    if (blk_k_i < 0 or blk_k_i > std.math.maxInt(u32)) return error.InvalidQuantConfig;
    return .{
        .outer_svh = outer_svh,
        .rot_in = rot_in,
        .rot_out = 1,
        .col_seed = col_seed,
        .row_seed = row_seed,
        .col_off = @intCast(col_off_i),
        .row_off = @intCast(row_off_i),
        .blk_k = @intCast(blk_k_i),
    };
}

// ---------------------------------------------------------------------------
// Portable read-only safetensors reader (mmap, Mac + Linux)
// ---------------------------------------------------------------------------

const DType = enum {
    f64,
    f32,
    f16,
    bf16,
    i64,
    i32,
    i16,
    i8,
    u64,
    u32,
    u16,
    u8,
    bool_t,

    fn fromStr(s: []const u8) ?DType {
        if (std.mem.eql(u8, s, "F64")) return .f64;
        if (std.mem.eql(u8, s, "F32")) return .f32;
        if (std.mem.eql(u8, s, "F16")) return .f16;
        if (std.mem.eql(u8, s, "BF16")) return .bf16;
        if (std.mem.eql(u8, s, "I64")) return .i64;
        if (std.mem.eql(u8, s, "I32")) return .i32;
        if (std.mem.eql(u8, s, "I16")) return .i16;
        if (std.mem.eql(u8, s, "I8")) return .i8;
        if (std.mem.eql(u8, s, "U64")) return .u64;
        if (std.mem.eql(u8, s, "U32")) return .u32;
        if (std.mem.eql(u8, s, "U16")) return .u16;
        if (std.mem.eql(u8, s, "U8")) return .u8;
        if (std.mem.eql(u8, s, "BOOL")) return .bool_t;
        return null;
    }

    fn byteSize(self: DType) usize {
        return switch (self) {
            .i8, .u8, .bool_t => 1,
            .f16, .bf16, .i16, .u16 => 2,
            .f32, .i32, .u32 => 4,
            .f64, .i64, .u64 => 8,
        };
    }
};

const TensorMeta = struct {
    name: []u8,
    dtype_name: []u8,
    dtype: ?DType,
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

const MetadataEntry = struct {
    key: []u8,
    value: []u8,
};

const SafetensorsFile = struct {
    allocator: Allocator,
    mapped: []align(std.heap.page_size_min) const u8,
    payload_start: usize,
    tensors: []TensorMeta,
    name_map: std.StringHashMap(usize),
    metadata: []MetadataEntry,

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
            for (list.items) |tm| {
                allocator.free(tm.name);
                allocator.free(tm.dtype_name);
            }
            list.deinit(allocator);
        }
        var name_map = std.StringHashMap(usize).init(allocator);
        errdefer name_map.deinit();
        var meta_list = std.ArrayList(MetadataEntry).empty;
        errdefer {
            for (meta_list.items) |m| {
                allocator.free(m.key);
                allocator.free(m.value);
            }
            meta_list.deinit(allocator);
        }

        var it = root.iterator();
        while (it.next()) |entry| {
            const name = entry.key_ptr.*;
            if (std.mem.eql(u8, name, "__metadata__")) {
                const mobj = switch (entry.value_ptr.*) {
                    .object => |o| o,
                    else => return error.InvalidSafetensors,
                };
                var mit = mobj.iterator();
                while (mit.next()) |me| {
                    const val = switch (me.value_ptr.*) {
                        .string => |s| s,
                        else => return error.InvalidSafetensors,
                    };
                    const k_dup = try allocator.dupe(u8, me.key_ptr.*);
                    errdefer allocator.free(k_dup);
                    const v_dup = try allocator.dupe(u8, val);
                    errdefer allocator.free(v_dup);
                    try meta_list.append(allocator, .{ .key = k_dup, .value = v_dup });
                }
                continue;
            }
            const obj = switch (entry.value_ptr.*) {
                .object => |o| o,
                else => return error.InvalidSafetensors,
            };
            const dtype_name = switch (obj.get("dtype") orelse return error.InvalidSafetensors) {
                .string => |s| s,
                else => return error.InvalidSafetensors,
            };
            const shape_arr = switch (obj.get("shape") orelse return error.InvalidSafetensors) {
                .array => |a| a,
                else => return error.InvalidSafetensors,
            };
            if (shape_arr.items.len > 8) return error.UnsupportedShapeRank;
            var shape: [8]usize = @splat(0);
            var numel: usize = 1;
            for (shape_arr.items, 0..) |dim_v, idx| {
                const dim_i = switch (dim_v) {
                    .integer => |v| v,
                    else => return error.InvalidSafetensors,
                };
                if (dim_i < 0) return error.InvalidSafetensors;
                const dim: usize = @intCast(dim_i);
                shape[idx] = dim;
                numel = std.math.mul(usize, numel, dim) catch return error.InvalidSafetensors;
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
            const parsed_dtype = DType.fromStr(dtype_name);
            if (parsed_dtype) |dt| {
                const expected = std.math.mul(usize, numel, dt.byteSize()) catch return error.InvalidSafetensors;
                if (expected != off1 - off0) return error.InvalidSafetensors;
            }
            if (name_map.contains(name)) return error.DuplicateTensorName;
            const name_dup = try allocator.dupe(u8, name);
            errdefer allocator.free(name_dup);
            const dtype_dup = try allocator.dupe(u8, dtype_name);
            errdefer allocator.free(dtype_dup);
            try list.append(allocator, .{
                .name = name_dup,
                .dtype_name = dtype_dup,
                .dtype = parsed_dtype,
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
            .metadata = try meta_list.toOwnedSlice(allocator),
        };
    }

    fn deinit(self: *SafetensorsFile) void {
        self.name_map.deinit();
        for (self.tensors) |tm| {
            self.allocator.free(tm.name);
            self.allocator.free(tm.dtype_name);
        }
        self.allocator.free(self.tensors);
        for (self.metadata) |m| {
            self.allocator.free(m.key);
            self.allocator.free(m.value);
        }
        self.allocator.free(self.metadata);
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

fn writeBytes(io: std.Io, path: []const u8, bytes: []const u8) !void {
    const file = if (std.fs.path.isAbsolute(path))
        try std.Io.Dir.createFileAbsolute(io, path, .{})
    else
        try std.Io.Dir.cwd().createFile(io, path, .{});
    defer file.close(io);
    try file.writeStreamingAll(io, bytes);
}

fn tensorIsFloat(meta: *const TensorMeta) bool {
    const dt = meta.dtype orelse return false;
    return dt == .f32 or dt == .f16 or dt == .bf16 or dt == .f64;
}

fn readElemF32(raw: []const u8, dt: DType, idx: usize) f32 {
    switch (dt) {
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

fn shapeEq(meta: *const TensorMeta, expected: []const usize) bool {
    if (meta.ndim != expected.len) return false;
    for (expected, 0..) |dim, i| {
        if (meta.shape[i] != dim) return false;
    }
    return true;
}

fn loadDenseF32Exact(
    allocator: Allocator,
    sf: *const SafetensorsFile,
    name: []const u8,
    expected_shape: []const usize,
) ![]f32 {
    const meta = sf.get(name) orelse return error.MissingTensor;
    if (!shapeEq(meta, expected_shape)) return error.UnexpectedTensorShape;
    if (!tensorIsFloat(meta)) return error.UnsupportedTensorDType;
    const n = meta.numel();
    const raw = sf.data(meta);
    const out = try allocator.alloc(f32, n);
    errdefer allocator.free(out);
    for (0..n) |i| out[i] = readElemF32(raw, meta.dtype.?, i);
    return out;
}

// ---------------------------------------------------------------------------
// HI2 v6 tensor loading
// ---------------------------------------------------------------------------

const TileIds = struct {
    ids: []u8,
    per_strip: bool,
};

const QadViewData = struct {
    codes: []u32,
    tile_off: []u32,
    tile_ids: []u8,
    row_scale: []f32,
    cb3_a: ?[8]i8,
    cb3_b: ?[8]i8,
    blk_scale: ?[]f16,
    has_cb3: bool,
};

fn loadQadCodes(arena: Allocator, sf: *const SafetensorsFile, meta: *const TensorMeta) ![]u32 {
    if (meta.dtype == null or (meta.dtype.? != .u32 and meta.dtype.? != .i32)) return error.InvalidHi2V6CodesDType;
    if (meta.ndim != 1) return error.InvalidHi2V6CodesShape;
    const raw = sf.data(meta);
    if (raw.len == 0 or raw.len % 4 != 0) return error.InvalidHi2V6CodesLength;
    const n = raw.len / 4;
    const out = try arena.alloc(u32, n);
    for (0..n) |i| out[i] = std.mem.readInt(u32, raw[i * 4 ..][0..4], .little);
    return out;
}

fn loadQadRowScale(arena: Allocator, sf: *const SafetensorsFile, meta: *const TensorMeta, rows: usize) ![]f32 {
    if (meta.dtype == null or meta.dtype.? != .f32) return error.InvalidHi2V6RowScale;
    if (meta.ndim != 1 or meta.shape[0] != rows) return error.InvalidHi2V6RowScale;
    const raw = sf.data(meta);
    if (raw.len != rows * 4) return error.InvalidHi2V6RowScale;
    const out = try arena.alloc(f32, rows);
    for (0..rows) |i| {
        out[i] = @bitCast(std.mem.readInt(u32, raw[i * 4 ..][0..4], .little));
        if (!std.math.isFinite(out[i])) return error.InvalidHi2V6RowScale;
    }
    return out;
}

fn loadQadTileIds(
    arena: Allocator,
    sf: *const SafetensorsFile,
    meta: *const TensorMeta,
    n_rt: usize,
    n_kt: usize,
) !TileIds {
    if (meta.dtype == null or meta.dtype.? != .u8) return error.InvalidHi2V6TileIdDType;
    if (meta.ndim != 1) return error.InvalidHi2V6TileIdShape;
    const raw = sf.data(meta);
    const n_tiles = n_rt * n_kt;
    if (raw.len == n_tiles) {
        const out = try arena.dupe(u8, raw);
        return .{ .ids = out, .per_strip = false };
    }
    if (raw.len == n_rt) {
        const out = try arena.alloc(u8, n_tiles);
        for (0..n_rt) |rt| {
            for (0..n_kt) |kt| out[rt * n_kt + kt] = raw[rt];
        }
        return .{ .ids = out, .per_strip = true };
    }
    return error.InvalidHi2V6TileIdShape;
}

fn loadQadTileOff(arena: Allocator, sf: *const SafetensorsFile, meta: *const TensorMeta, n_tiles: usize) ![]u32 {
    if (meta.dtype == null or (meta.dtype.? != .u32 and meta.dtype.? != .i32)) return error.InvalidHi2V6TileOffDType;
    if (meta.ndim != 1 or meta.shape[0] != n_tiles + 1) return error.InvalidHi2V6TileOffShape;
    const raw = sf.data(meta);
    if (raw.len != (n_tiles + 1) * 4) return error.InvalidHi2V6TileOffShape;
    const out = try arena.alloc(u32, n_tiles + 1);
    for (0..n_tiles + 1) |i| out[i] = std.mem.readInt(u32, raw[i * 4 ..][0..4], .little);
    return out;
}

fn loadQadCb3(sf: *const SafetensorsFile, meta: *const TensorMeta) ![8]i8 {
    if (meta.dtype == null or meta.dtype.? != .i8) return error.InvalidHi2V6Cb3DType;
    if (meta.ndim != 1 or meta.shape[0] != 8) return error.InvalidHi2V6Cb3Shape;
    const raw = sf.data(meta);
    if (raw.len != 8) return error.InvalidHi2V6Cb3Shape;
    var out: [8]i8 = undefined;
    for (0..8) |i| out[i] = @bitCast(raw[i]);
    return out;
}

fn loadQadBlkScale(
    arena: Allocator,
    sf: *const SafetensorsFile,
    meta: *const TensorMeta,
    rows: usize,
    n_blk: usize,
) ![]f16 {
    if (meta.dtype == null or meta.dtype.? != .f16) return error.InvalidHi2V6BlkScaleDType;
    if (meta.ndim != 2 or meta.shape[0] != rows or meta.shape[1] != n_blk) return error.InvalidHi2V6BlkScaleShape;
    const raw = sf.data(meta);
    if (raw.len != rows * n_blk * 2) return error.InvalidHi2V6BlkScaleShape;
    const out = try arena.alloc(f16, rows * n_blk);
    for (0..rows * n_blk) |i| {
        out[i] = @bitCast(std.mem.readInt(u16, raw[i * 2 ..][0..2], .little));
    }
    return out;
}

fn loadQadViewData(
    arena: Allocator,
    sf: *const SafetensorsFile,
    base: []const u8,
    rows: usize,
    cols: usize,
    qmeta: QuantMeta,
) !QadViewData {
    if (rows == 0 or cols == 0 or rows % TILE_H != 0 or cols % TILE_W != 0) {
        return error.InvalidMatrixShape;
    }
    const n_rt = rows / TILE_H;
    const n_kt = cols / TILE_W;
    const n_tiles = n_rt * n_kt;

    const ids_name = try std.fmt.allocPrint(arena, "{s}{s}", .{ base, SUF_TILE_ID });
    const ids_meta = sf.get(ids_name) orelse return error.MissingHi2V6Tensor;
    const tile_ids = try loadQadTileIds(arena, sf, ids_meta, n_rt, n_kt);

    const expected_off = try arena.alloc(u32, n_tiles + 1);
    expected_off[0] = 0;
    var total_words: usize = 0;
    for (tile_ids.ids, 0..) |cid, i| {
        const spec = try hi2_v6.codeSpec(cid);
        total_words = std.math.add(usize, total_words, spec.n_words) catch return error.InvalidHi2V6CodesLength;
        if (total_words > std.math.maxInt(u32)) return error.InvalidHi2V6CodesLength;
        expected_off[i + 1] = @intCast(total_words);
    }

    const codes_name = try std.fmt.allocPrint(arena, "{s}{s}", .{ base, SUF_CODES });
    const codes_meta = sf.get(codes_name) orelse return error.MissingHi2V6Tensor;
    const codes = try loadQadCodes(arena, sf, codes_meta);
    if (codes.len != total_words) return error.InvalidHi2V6CodesLength;

    var tile_off: []u32 = expected_off;
    const off_name = try std.fmt.allocPrint(arena, "{s}{s}", .{ base, SUF_TILE_OFF });
    if (sf.get(off_name)) |off_meta| {
        const loaded = try loadQadTileOff(arena, sf, off_meta, n_tiles);
        if (!std.mem.eql(u32, loaded, expected_off)) return error.InvalidHi2V6TileOff;
        tile_off = loaded;
    }

    const rs_name = try std.fmt.allocPrint(arena, "{s}{s}", .{ base, SUF_ROW_SCALE });
    const rs_meta = sf.get(rs_name) orelse return error.MissingHi2V6Tensor;
    const row_scale = try loadQadRowScale(arena, sf, rs_meta, rows);

    const a_name = try std.fmt.allocPrint(arena, "{s}{s}", .{ base, SUF_CB3_A });
    const b_name = try std.fmt.allocPrint(arena, "{s}{s}", .{ base, SUF_CB3_B });
    var cb3_a: ?[8]i8 = null;
    var cb3_b: ?[8]i8 = null;
    const a_meta = sf.get(a_name);
    const b_meta = sf.get(b_name);
    if ((a_meta == null) != (b_meta == null)) return error.UnsupportedPartialCb3;
    if (a_meta != null) {
        cb3_a = try loadQadCb3(sf, a_meta.?);
        cb3_b = try loadQadCb3(sf, b_meta.?);
    }

    const blk_name = try std.fmt.allocPrint(arena, "{s}{s}", .{ base, SUF_BLK_SCALE });
    var blk_scale: ?[]f16 = null;
    if (qmeta.blk_k > 0) {
        const blk_k: usize = qmeta.blk_k;
        if (cols % blk_k != 0) return error.InvalidHi2V6BlkScaleShape;
        const blk_meta = sf.get(blk_name) orelse return error.MissingHi2V6Tensor;
        blk_scale = try loadQadBlkScale(arena, sf, blk_meta, rows, cols / blk_k);
    } else if (sf.get(blk_name) != null) {
        return error.UnexpectedHi2V6BlkScale;
    }

    return .{
        .codes = codes,
        .tile_off = tile_off,
        .tile_ids = tile_ids.ids,
        .row_scale = row_scale,
        .cb3_a = cb3_a,
        .cb3_b = cb3_b,
        .blk_scale = blk_scale,
        .has_cb3 = cb3_a != null,
    };
}

fn initQadFromViewData(
    allocator: Allocator,
    data: *const QadViewData,
    rows: usize,
    cols: usize,
    qmeta: QuantMeta,
    qopts: qad.QadInitOptions,
) !qad.QadLinear {
    const view = qad.V6TensorView{
        .rows = rows,
        .cols = cols,
        .codes = data.codes,
        .tile_off = data.tile_off,
        .tile_code_id = data.tile_ids,
        .row_scale = data.row_scale,
        .rot_in = qmeta.rot_in,
        .rot_out = qmeta.rot_out,
        .outer_svh = qmeta.outer_svh,
        .col_seed = qmeta.col_seed,
        .row_seed = qmeta.row_seed,
        .col_off = qmeta.col_off,
        .row_off = qmeta.row_off,
        .cb3_a = data.cb3_a,
        .cb3_b = data.cb3_b,
        .blk_scale = data.blk_scale,
        .blk_k = qmeta.blk_k,
    };
    return qad.QadLinear.init(allocator, view, qopts);
}

fn rowGroupViewData(
    arena: Allocator,
    full: *const QadViewData,
    group_index: usize,
    group_rows: usize,
    cols: usize,
    qmeta: QuantMeta,
) !QadViewData {
    if (group_rows == 0 or group_rows % TILE_H != 0) return error.InvalidMatrixShape;
    const n_kt = cols / TILE_W;
    const n_rt_group = group_rows / TILE_H;
    const tiles_per_group = n_rt_group * n_kt;
    const start_tile = group_index * tiles_per_group;
    const end_tile = start_tile + tiles_per_group;
    if (end_tile > full.tile_ids.len or end_tile + 1 > full.tile_off.len) return error.InvalidMatrixShape;
    const word_start = full.tile_off[start_tile];
    const word_end = full.tile_off[end_tile];
    if (word_start > word_end or word_end > full.codes.len) return error.InvalidHi2V6TileOff;
    const offs = try arena.alloc(u32, tiles_per_group + 1);
    for (0..tiles_per_group + 1) |i| {
        offs[i] = full.tile_off[start_tile + i] - word_start;
    }
    const row_start = group_index * group_rows;
    if (row_start + group_rows > full.row_scale.len) return error.InvalidMatrixShape;
    var blk_slice: ?[]f16 = null;
    if (full.blk_scale) |bs| {
        if (qmeta.blk_k == 0 or cols % qmeta.blk_k != 0) return error.InvalidHi2V6BlkScaleShape;
        const n_blk: usize = cols / qmeta.blk_k;
        const start = row_start * n_blk;
        const end = start + group_rows * n_blk;
        if (end > bs.len) return error.InvalidHi2V6BlkScaleShape;
        blk_slice = bs[start..end];
    }
    return .{
        .codes = full.codes[word_start..word_end],
        .tile_off = offs,
        .tile_ids = full.tile_ids[start_tile..end_tile],
        .row_scale = full.row_scale[row_start .. row_start + group_rows],
        .cb3_a = full.cb3_a,
        .cb3_b = full.cb3_b,
        .blk_scale = blk_slice,
        .has_cb3 = full.has_cb3,
    };
}

// ---------------------------------------------------------------------------
// QAD role/slot discovery
// ---------------------------------------------------------------------------

const QadFieldKind = enum { codes, row_scale, tile_code_id, tile_off, cb3_a, cb3_b, blk_scale };

const QadFieldName = struct {
    base: []const u8,
    kind: QadFieldKind,
};

fn qadFieldName(name: []const u8) !?QadFieldName {
    const specs = [_]struct { suf: []const u8, kind: QadFieldKind }{
        .{ .suf = SUF_CODES, .kind = .codes },
        .{ .suf = SUF_ROW_SCALE, .kind = .row_scale },
        .{ .suf = SUF_TILE_ID, .kind = .tile_code_id },
        .{ .suf = SUF_TILE_OFF, .kind = .tile_off },
        .{ .suf = SUF_CB3_A, .kind = .cb3_a },
        .{ .suf = SUF_CB3_B, .kind = .cb3_b },
        .{ .suf = SUF_BLK_SCALE, .kind = .blk_scale },
    };
    for (specs) |s| {
        if (std.mem.endsWith(u8, name, s.suf)) {
            return .{ .base = name[0 .. name.len - s.suf.len], .kind = s.kind };
        }
    }
    if (std.mem.indexOf(u8, name, ".hi2v6_") != null) return error.UnsupportedHi2V6TensorSuffix;
    return null;
}

const QadPresence = struct {
    codes: bool = false,
    row_scale: bool = false,
    tile_code_id: bool = false,
    tile_off: bool = false,
    cb3_a: bool = false,
    cb3_b: bool = false,
    blk_scale: bool = false,
};

const QadSlot = struct {
    base: []const u8,
    has_cb3: bool,
};

const ExpertSlots = struct {
    gate: ?QadSlot = null,
    up: ?QadSlot = null,
    down: ?QadSlot = null,
};

const LayerSlots = struct {
    q_a: ?QadSlot = null,
    q_b: ?QadSlot = null,
    kv_a: ?QadSlot = null,
    kv_b: ?QadSlot = null,
    o_a: ?QadSlot = null,
    o_b: ?QadSlot = null,
    shared_gate: ?QadSlot = null,
    shared_up: ?QadSlot = null,
    shared_down: ?QadSlot = null,
    experts: []ExpertSlots = &.{},

    input_norm: ?[]const u8 = null,
    post_norm: ?[]const u8 = null,
    q_norm: ?[]const u8 = null,
    kv_norm: ?[]const u8 = null,
    router_gate: ?[]const u8 = null,
    router_bias: ?[]const u8 = null,
};

fn setQadSlot(dst: *?QadSlot, slot: QadSlot) !void {
    if (dst.* != null) return error.DuplicateTensorForRole;
    dst.* = slot;
}

fn setDenseSlot(dst: *?[]const u8, name: []const u8) !void {
    if (dst.* != null) return error.DuplicateTensorForRole;
    dst.* = name;
}

fn isDenseAllowedRole(role: tensor_map.Role) bool {
    return switch (role) {
        .input_norm, .post_attention_norm, .q_a_norm, .kv_a_norm, .router_gate, .router_bias => true,
        else => false,
    };
}

fn isQadLinearRole(role: tensor_map.Role) bool {
    return switch (role) {
        .q_a, .q_b, .kv_a, .kv_b, .o_a, .o_b, .shared_expert_gate, .shared_expert_up, .shared_expert_down, .routed_expert_gate, .routed_expert_up, .routed_expert_down => true,
        else => false,
    };
}

fn assignQadSlot(
    arena: Allocator,
    slots: []LayerSlots,
    cfg: *const ds_cfg.Config,
    info: tensor_map.TensorInfo,
    base: []const u8,
    has_cb3: bool,
) !void {
    if (info.role == .unknown) return error.UnsupportedQadTensorRole;
    if (info.role == .o_proj) return error.UnsupportedOProjTensor;
    if (info.role == .shared_expert_gate_up or info.role == .routed_expert_gate_up) {
        return error.UnsupportedFusedGateUpTensor;
    }
    if (info.role == .embedding or info.role == .lm_head or info.role == .engram or info.role == .vision) {
        return error.UnsupportedQadRole;
    }
    if (isDenseAllowedRole(info.role)) return error.UnsupportedQadRole;
    if (!isQadLinearRole(info.role)) return error.UnsupportedQadRole;

    const li = info.layer orelse return error.InvalidTensorLayerIndex;
    if (li >= slots.len) return error.LayerIndexOutOfRange;
    if (li >= cfg.num_hidden_layers) return error.LayerIndexOutOfRange;
    const slot = QadSlot{ .base = base, .has_cb3 = has_cb3 };
    switch (info.role) {
        .q_a => try setQadSlot(&slots[li].q_a, slot),
        .q_b => try setQadSlot(&slots[li].q_b, slot),
        .kv_a => try setQadSlot(&slots[li].kv_a, slot),
        .kv_b => try setQadSlot(&slots[li].kv_b, slot),
        .o_a => try setQadSlot(&slots[li].o_a, slot),
        .o_b => try setQadSlot(&slots[li].o_b, slot),
        .shared_expert_gate => {
            if (info.expert) |e| {
                if (e != 0) return error.UnsupportedSharedExpertIndex;
            }
            try setQadSlot(&slots[li].shared_gate, slot);
        },
        .shared_expert_up => {
            if (info.expert) |e| {
                if (e != 0) return error.UnsupportedSharedExpertIndex;
            }
            try setQadSlot(&slots[li].shared_up, slot);
        },
        .shared_expert_down => {
            if (info.expert) |e| {
                if (e != 0) return error.UnsupportedSharedExpertIndex;
            }
            try setQadSlot(&slots[li].shared_down, slot);
        },
        .routed_expert_gate, .routed_expert_up, .routed_expert_down => {
            if (info.fused_experts) return error.UnsupportedFusedExperts;
            const e = info.expert orelse return error.InvalidExpertTensor;
            if (e >= cfg.n_routed_experts) return error.ExpertIndexOutOfRange;
            if (slots[li].experts.len == 0) {
                slots[li].experts = try arena.alloc(ExpertSlots, cfg.n_routed_experts);
                for (slots[li].experts) |*es| es.* = .{};
            }
            switch (info.role) {
                .routed_expert_gate => try setQadSlot(&slots[li].experts[e].gate, slot),
                .routed_expert_up => try setQadSlot(&slots[li].experts[e].up, slot),
                .routed_expert_down => try setQadSlot(&slots[li].experts[e].down, slot),
                else => unreachable,
            }
        },
        else => unreachable,
    }
}

fn assignDenseSlot(
    slots: []LayerSlots,
    info: tensor_map.TensorInfo,
    name: []const u8,
) !void {
    if (!isDenseAllowedRole(info.role)) {
        if (isQadLinearRole(info.role)) return error.UnsupportedDenseQadTensor;
        return switch (info.role) {
            .o_proj => error.UnsupportedOProjTensor,
            .shared_expert_gate_up, .routed_expert_gate_up => error.UnsupportedFusedGateUpTensor,
            else => {},
        };
    }
    // Norm/router tensors outside the configured decoder stack (for example
    // MTP/auxiliary blocks) stay opaque pass-through tensors. Required
    // per-layer norms/router weights are still enforced by Model.init.
    const li = info.layer orelse return;
    if (li >= slots.len) return;
    switch (info.role) {
        .input_norm => try setDenseSlot(&slots[li].input_norm, name),
        .post_attention_norm => try setDenseSlot(&slots[li].post_norm, name),
        .q_a_norm => try setDenseSlot(&slots[li].q_norm, name),
        .kv_a_norm => try setDenseSlot(&slots[li].kv_norm, name),
        .router_gate => try setDenseSlot(&slots[li].router_gate, name),
        .router_bias => try setDenseSlot(&slots[li].router_bias, name),
        else => unreachable,
    }
}

// ---------------------------------------------------------------------------
// Layer construction
// ---------------------------------------------------------------------------

fn buildLayerConfig(cfg: *const ds_cfg.Config, qmeta: QuantMeta) !ds_layer.Config {
    const lc = ds_layer.Config{
        .hidden_size = cfg.hidden_size,
        .num_heads = cfg.num_attention_heads,
        .num_kv_heads = cfg.num_key_value_heads,
        .qk_nope_head_dim = cfg.qk_nope_head_dim,
        .qk_rope_head_dim = cfg.qk_rope_head_dim,
        .v_head_dim = cfg.v_head_dim,
        .q_lora_rank = cfg.q_lora_rank,
        .kv_lora_rank = cfg.kv_lora_rank,
        .o_lora_rank = cfg.o_lora_rank,
        .o_groups = cfg.o_groups,
        .moe_intermediate_size = cfg.moe_intermediate_size,
        .num_shared_experts = cfg.n_shared_experts,
        .shared_intermediate_size = if (cfg.shared_intermediate_size == 0) null else cfg.shared_intermediate_size,
        .num_experts = cfg.n_routed_experts,
        .top_k = cfg.num_experts_per_tok,
        .sliding_window = cfg.sliding_window,
        .rope_theta = cfg.rope_theta,
        .position_offset = 0,
        .rms_norm_eps = cfg.rms_norm_eps,
        .swiglu_limit = cfg.swiglu_limit,
        .routed_scaling_factor = cfg.routed_scaling_factor,
        .scoring = switch (cfg.scoring) {
            .sqrtsoftplus => .sqrtsoftplus,
            .sigmoid => .sigmoid,
        },
        .norm_topk_prob = cfg.norm_topk_prob,
        .rot_in = qmeta.rot_in,
        .col_seed = qmeta.col_seed,
        .row_seed = qmeta.row_seed,
    };
    try lc.validate();
    return lc;
}

fn buildLayerShape(cfg: ds_layer.Config) @TypeOf(@as(ds_layer.Layer, undefined).shape) {
    const Shape = @TypeOf(@as(ds_layer.Layer, undefined).shape);
    const qk_nope = cfg.qk_nope_head_dim;
    const qk_rope = cfg.qk_rope_head_dim;
    const qk_dim = qk_nope + qk_rope;
    const group_heads = cfg.num_heads / cfg.o_groups;
    const group_rank = cfg.o_lora_rank / cfg.o_groups;
    const group_in = group_heads * cfg.v_head_dim;
    const shared_inter = cfg.sharedInter();
    return Shape{
        .hidden = cfg.hidden_size,
        .pad_hidden = cfg.padCols(cfg.hidden_size),
        .q_lora = cfg.q_lora_rank,
        .pad_q_lora = cfg.padCols(cfg.q_lora_rank),
        .kv_lora = cfg.kv_lora_rank,
        .pad_kv_lora = cfg.padCols(cfg.kv_lora_rank),
        .o_lora = cfg.o_lora_rank,
        .pad_o_lora = cfg.padCols(cfg.o_lora_rank),
        .o_groups = cfg.o_groups,
        .group_heads = group_heads,
        .group_rank = group_rank,
        .group_in = group_in,
        .pad_group_in = cfg.padCols(group_in),
        .shared_inter = shared_inter,
        .pad_shared_inter = cfg.padCols(shared_inter),
        .expert_h = cfg.padCols(cfg.hidden_size),
        .expert_inter = cfg.padCols(cfg.moe_intermediate_size),
        .qk_nope = qk_nope,
        .qk_rope = qk_rope,
        .qk_dim = qk_dim,
        .v_dim = cfg.v_head_dim,
        .q_proj_rows = cfg.num_heads * qk_dim,
        .kv_a_rows = cfg.kv_lora_rank + qk_rope,
        .kv_b_rows = cfg.num_heads * (qk_nope + cfg.v_head_dim),
        .num_heads = cfg.num_heads,
        .num_kv_heads = cfg.num_kv_heads,
        .num_experts = cfg.num_experts,
        .top_k = cfg.top_k,
    };
}

const LayerInProgress = struct {
    allocator: Allocator,
    input_norm: ?[]f32 = null,
    post_norm: ?[]f32 = null,
    q_norm: ?[]f32 = null,
    kv_norm: ?[]f32 = null,
    router_weight: ?[]f32 = null,
    router_bias: ?[]f32 = null,
    q_a: ?qad.QadLinear = null,
    q_b: ?qad.QadLinear = null,
    kv_a: ?qad.QadLinear = null,
    kv_b: ?qad.QadLinear = null,
    o_a: ?[]qad.QadLinear = null,
    o_a_built: usize = 0,
    o_b: ?qad.QadLinear = null,
    shared_gate: ?qad.QadLinear = null,
    shared_up: ?qad.QadLinear = null,
    shared_down: ?qad.QadLinear = null,
    expert_qads: ?[]qad.QadLinear = null,
    expert_built: usize = 0,
    batched: ?qad.BatchedExpertsV6 = null,

    fn deinit(self: *LayerInProgress) void {
        if (self.batched) |*b| b.deinit();
        if (self.expert_qads) |arr| {
            for (0..self.expert_built) |k| arr[k].deinit();
            self.allocator.free(arr);
        }
        if (self.o_a) |arr| {
            for (0..self.o_a_built) |k| arr[k].deinit();
            self.allocator.free(arr);
        }
        if (self.q_a) |*q| q.deinit();
        if (self.q_b) |*q| q.deinit();
        if (self.kv_a) |*q| q.deinit();
        if (self.kv_b) |*q| q.deinit();
        if (self.o_b) |*q| q.deinit();
        if (self.shared_gate) |*q| q.deinit();
        if (self.shared_up) |*q| q.deinit();
        if (self.shared_down) |*q| q.deinit();
        if (self.input_norm) |s| self.allocator.free(s);
        if (self.post_norm) |s| self.allocator.free(s);
        if (self.q_norm) |s| self.allocator.free(s);
        if (self.kv_norm) |s| self.allocator.free(s);
        if (self.router_weight) |s| self.allocator.free(s);
        if (self.router_bias) |s| self.allocator.free(s);
        self.* = .{ .allocator = self.allocator };
    }

    fn moveInto(
        self: *LayerInProgress,
        layer_cfg: ds_layer.Config,
        shape: @TypeOf(@as(ds_layer.Layer, undefined).shape),
    ) ds_layer.Layer {
        const out = ds_layer.Layer{
            .allocator = self.allocator,
            .cfg = layer_cfg,
            .shape = shape,
            .input_norm = self.input_norm.?,
            .post_norm = self.post_norm.?,
            .q_norm = self.q_norm.?,
            .kv_norm = self.kv_norm.?,
            .router_weight = self.router_weight.?,
            .router_bias = self.router_bias.?,
            .q_a = self.q_a.?,
            .q_b = self.q_b.?,
            .kv_a = self.kv_a.?,
            .kv_b = self.kv_b.?,
            .o_a = self.o_a.?,
            .o_b = self.o_b.?,
            .shared_gate = self.shared_gate.?,
            .shared_up = self.shared_up.?,
            .shared_down = self.shared_down.?,
            .expert_qads = self.expert_qads.?,
            .batched = self.batched.?,
        };
        self.input_norm = null;
        self.post_norm = null;
        self.q_norm = null;
        self.kv_norm = null;
        self.router_weight = null;
        self.router_bias = null;
        self.q_a = null;
        self.q_b = null;
        self.kv_a = null;
        self.kv_b = null;
        self.o_a = null;
        self.o_a_built = 0;
        self.o_b = null;
        self.shared_gate = null;
        self.shared_up = null;
        self.shared_down = null;
        self.expert_qads = null;
        self.expert_built = 0;
        self.batched = null;
        return out;
    }
};

// ---------------------------------------------------------------------------
// Export bookkeeping
// ---------------------------------------------------------------------------

const ExportKind = enum {
    q_a,
    q_b,
    kv_a,
    kv_b,
    o_a_groups,
    o_b,
    shared_gate,
    shared_up,
    shared_down,
    expert_gate,
    expert_up,
    expert_down,
};

const ExportEntry = struct {
    base: []const u8,
    layer_index: usize,
    kind: ExportKind,
    expert: usize = 0,
    has_cb3: bool,
    initial_cb3: ?qad.Cb3Full,
};

fn entryQms(
    model: *const Model,
    entry: *const ExportEntry,
    group_buf: []*qad.QadLinear,
) []*qad.QadLinear {
    const layer = &model.layers[entry.layer_index];
    switch (entry.kind) {
        .q_a => {
            group_buf[0] = @constCast(&layer.q_a);
            return group_buf[0..1];
        },
        .q_b => {
            group_buf[0] = @constCast(&layer.q_b);
            return group_buf[0..1];
        },
        .kv_a => {
            group_buf[0] = @constCast(&layer.kv_a);
            return group_buf[0..1];
        },
        .kv_b => {
            group_buf[0] = @constCast(&layer.kv_b);
            return group_buf[0..1];
        },
        .o_a_groups => {
            for (layer.o_a, 0..) |*qm, i| group_buf[i] = qm;
            return group_buf[0..layer.o_a.len];
        },
        .o_b => {
            group_buf[0] = @constCast(&layer.o_b);
            return group_buf[0..1];
        },
        .shared_gate => {
            group_buf[0] = @constCast(&layer.shared_gate);
            return group_buf[0..1];
        },
        .shared_up => {
            group_buf[0] = @constCast(&layer.shared_up);
            return group_buf[0..1];
        },
        .shared_down => {
            group_buf[0] = @constCast(&layer.shared_down);
            return group_buf[0..1];
        },
        .expert_gate => {
            group_buf[0] = &layer.expert_qads[entry.expert * 3];
            return group_buf[0..1];
        },
        .expert_up => {
            group_buf[0] = &layer.expert_qads[entry.expert * 3 + 1];
            return group_buf[0..1];
        },
        .expert_down => {
            group_buf[0] = &layer.expert_qads[entry.expert * 3 + 2];
            return group_buf[0..1];
        },
    }
}

fn cb3Equal(a: qad.Cb3Full, b: qad.Cb3Full) bool {
    return std.mem.eql(i8, &a.a, &b.a) and std.mem.eql(i8, &a.b, &b.b);
}

fn entryCb3(model: *const Model, entry: *const ExportEntry, group_buf: []*qad.QadLinear) !?qad.Cb3Full {
    const qms = entryQms(model, entry, group_buf);
    var result: ?qad.Cb3Full = null;
    for (qms) |qm| {
        const cur = qm.currentCb3Full() orelse {
            if (result != null) return error.InvalidCodebookState;
            continue;
        };
        if (result) |r| {
            if (!cb3Equal(r, cur)) return error.SplitGroupCodebookDivergence;
        } else {
            result = cur;
        }
    }
    return result;
}

fn entryUpdatedRowScale(
    arena: Allocator,
    model: *const Model,
    entry: *const ExportEntry,
    group_buf: []*qad.QadLinear,
) ![]f32 {
    const qms = entryQms(model, entry, group_buf);
    var total_rows: usize = 0;
    for (qms) |qm| total_rows += qm.rows;
    const out = try arena.alloc(f32, total_rows);
    var off: usize = 0;
    for (qms) |qm| {
        for (0..qm.rows) |r| {
            const v = qm.row_scale[r] * qm.scale_mult[r];
            if (!std.math.isFinite(v)) return error.NonFiniteQadParameter;
            out[off + r] = v;
        }
        off += qm.rows;
    }
    return out;
}

// ---------------------------------------------------------------------------
// Model
// ---------------------------------------------------------------------------

pub const Model = struct {
    allocator: Allocator,
    cfg: ds_cfg.Config,
    config_bytes: []u8,
    quant: QuantMeta,
    layer_cfg: ds_layer.Config,
    sf: SafetensorsFile,
    layers: []ds_layer.Layer,
    exports: []ExportEntry,
    export_map: std.StringHashMap(usize),
    cb3_source: std.AutoHashMap(*const qad.QadLinear, void),

    pub fn init(
        allocator: Allocator,
        io: std.Io,
        checkpoint_dir: []const u8,
        options: Options,
    ) !Model {
        if (checkpoint_dir.len == 0) return error.InvalidCheckpointDirectory;

        const cfg_path = try std.fs.path.join(allocator, &.{ checkpoint_dir, "config.json" });
        defer allocator.free(cfg_path);
        const config_bytes = try std.Io.Dir.cwd().readFileAlloc(io, cfg_path, allocator, .limited(4 << 20));
        errdefer allocator.free(config_bytes);
        var cfg = try ds_cfg.parse(allocator, config_bytes);
        errdefer cfg.deinit();
        const qmeta = try parseQuantMeta(allocator, config_bytes);

        var li_iter: usize = 0;
        while (li_iter < cfg.num_hidden_layers) : (li_iter += 1) {
            if (!cfg.isMoeLayer(li_iter)) return error.UnsupportedDenseLayer;
        }
        const layer_cfg = try buildLayerConfig(&cfg, qmeta);

        const st_path = try std.fs.path.join(allocator, &.{ checkpoint_dir, "model.safetensors" });
        defer allocator.free(st_path);
        var sf = SafetensorsFile.open(allocator, io, st_path) catch |err| {
            if (err == error.FileNotFound) {
                const idx_path = try std.fs.path.join(allocator, &.{ checkpoint_dir, "model.safetensors.index.json" });
                defer allocator.free(idx_path);
                if (std.Io.Dir.cwd().openFile(io, idx_path, .{})) |f| {
                    f.close(io);
                    return error.ShardedCheckpointUnsupported;
                } else |_| {}
            }
            return err;
        };
        errdefer sf.deinit();

        var init_arena_state = std.heap.ArenaAllocator.init(allocator);
        defer init_arena_state.deinit();
        const ia = init_arena_state.allocator();

        const slots = try ia.alloc(LayerSlots, cfg.num_hidden_layers);
        for (slots) |*s| s.* = .{};

        var presence_map = std.StringHashMap(QadPresence).init(ia);
        defer presence_map.deinit();
        for (sf.tensors) |*tm| {
            if (try qadFieldName(tm.name)) |qfn| {
                const gop = try presence_map.getOrPut(qfn.base);
                if (!gop.found_existing) gop.value_ptr.* = .{};
                const p = gop.value_ptr;
                const flag = switch (qfn.kind) {
                    .codes => &p.codes,
                    .row_scale => &p.row_scale,
                    .tile_code_id => &p.tile_code_id,
                    .tile_off => &p.tile_off,
                    .cb3_a => &p.cb3_a,
                    .cb3_b => &p.cb3_b,
                    .blk_scale => &p.blk_scale,
                };
                if (flag.*) return error.DuplicateHi2V6Field;
                flag.* = true;
            }
        }

        var pit = presence_map.iterator();
        while (pit.next()) |entry| {
            const base = entry.key_ptr.*;
            const pres = entry.value_ptr.*;
            if (!pres.codes or !pres.row_scale or !pres.tile_code_id) return error.MissingHi2V6Tensor;
            if (pres.cb3_a != pres.cb3_b) return error.UnsupportedPartialCb3;
            if (pres.blk_scale and qmeta.blk_k == 0) return error.UnexpectedHi2V6BlkScale;
            if (!pres.blk_scale and qmeta.blk_k > 0) return error.MissingHi2V6Tensor;
            const info = tensor_map.classify(base);
            try assignQadSlot(ia, slots, &cfg, info, base, pres.cb3_a);
        }

        for (sf.tensors) |*tm| {
            if (try qadFieldName(tm.name) != null) continue;
            const info = tensor_map.classify(tm.name);
            if (isDenseAllowedRole(info.role)) {
                try assignDenseSlot(slots, info, tm.name);
            } else if (isQadLinearRole(info.role)) {
                return error.UnsupportedDenseQadTensor;
            } else switch (info.role) {
                .o_proj => return error.UnsupportedOProjTensor,
                .shared_expert_gate_up, .routed_expert_gate_up => return error.UnsupportedFusedGateUpTensor,
                else => {},
            }
        }

        const layers = try allocator.alloc(ds_layer.Layer, cfg.num_hidden_layers);
        var built: usize = 0;
        errdefer {
            for (0..built) |i| layers[i].deinit();
            allocator.free(layers);
        }
        const shape = buildLayerShape(layer_cfg);

        var exports_list = std.ArrayList(ExportEntry).empty;
        errdefer exports_list.deinit(allocator);

        for (0..cfg.num_hidden_layers) |li| {
            const sl = &slots[li];
            if (sl.experts.len == 0) return error.MissingTensor;
            var layer_arena_state = std.heap.ArenaAllocator.init(allocator);
            defer layer_arena_state.deinit();
            const la = layer_arena_state.allocator();

            var p = LayerInProgress{ .allocator = allocator };
            errdefer p.deinit();

            p.input_norm = try loadDenseF32Exact(allocator, &sf, sl.input_norm orelse return error.MissingTensor, &.{shape.hidden});
            p.post_norm = try loadDenseF32Exact(allocator, &sf, sl.post_norm orelse return error.MissingTensor, &.{shape.hidden});
            p.q_norm = try loadDenseF32Exact(allocator, &sf, sl.q_norm orelse return error.MissingTensor, &.{shape.q_lora});
            p.kv_norm = try loadDenseF32Exact(allocator, &sf, sl.kv_norm orelse return error.MissingTensor, &.{shape.kv_lora});
            p.router_weight = try loadDenseF32Exact(allocator, &sf, sl.router_gate orelse return error.MissingTensor, &.{ shape.num_experts, shape.hidden });
            p.router_bias = try loadDenseF32Exact(allocator, &sf, sl.router_bias orelse return error.MissingTensor, &.{shape.num_experts});

            {
                const slot = sl.q_a orelse return error.MissingTensor;
                const data = try loadQadViewData(la, &sf, slot.base, shape.q_lora, shape.pad_hidden, qmeta);
                p.q_a = try initQadFromViewData(allocator, &data, shape.q_lora, shape.pad_hidden, qmeta, options.qad);
            }
            {
                const slot = sl.q_b orelse return error.MissingTensor;
                const data = try loadQadViewData(la, &sf, slot.base, shape.q_proj_rows, shape.pad_q_lora, qmeta);
                p.q_b = try initQadFromViewData(allocator, &data, shape.q_proj_rows, shape.pad_q_lora, qmeta, options.qad);
            }
            {
                const slot = sl.kv_a orelse return error.MissingTensor;
                const data = try loadQadViewData(la, &sf, slot.base, shape.kv_a_rows, shape.pad_hidden, qmeta);
                p.kv_a = try initQadFromViewData(allocator, &data, shape.kv_a_rows, shape.pad_hidden, qmeta, options.qad);
            }
            {
                const slot = sl.kv_b orelse return error.MissingTensor;
                const data = try loadQadViewData(la, &sf, slot.base, shape.kv_b_rows, shape.pad_kv_lora, qmeta);
                p.kv_b = try initQadFromViewData(allocator, &data, shape.kv_b_rows, shape.pad_kv_lora, qmeta, options.qad);
            }
            {
                const slot = sl.o_a orelse return error.MissingTensor;
                const full = try loadQadViewData(la, &sf, slot.base, shape.o_lora, shape.pad_group_in, qmeta);
                const arr = try allocator.alloc(qad.QadLinear, shape.o_groups);
                p.o_a = arr;
                p.o_a_built = 0;
                for (0..shape.o_groups) |g| {
                    const gd = try rowGroupViewData(la, &full, g, shape.group_rank, shape.pad_group_in, qmeta);
                    arr[g] = try initQadFromViewData(allocator, &gd, shape.group_rank, shape.pad_group_in, qmeta, options.qad);
                    p.o_a_built = g + 1;
                }
            }
            {
                const slot = sl.o_b orelse return error.MissingTensor;
                const data = try loadQadViewData(la, &sf, slot.base, shape.hidden, shape.pad_o_lora, qmeta);
                p.o_b = try initQadFromViewData(allocator, &data, shape.hidden, shape.pad_o_lora, qmeta, options.qad);
            }
            {
                const slot = sl.shared_gate orelse return error.MissingTensor;
                const data = try loadQadViewData(la, &sf, slot.base, shape.shared_inter, shape.pad_hidden, qmeta);
                p.shared_gate = try initQadFromViewData(allocator, &data, shape.shared_inter, shape.pad_hidden, qmeta, options.qad);
            }
            {
                const slot = sl.shared_up orelse return error.MissingTensor;
                const data = try loadQadViewData(la, &sf, slot.base, shape.shared_inter, shape.pad_hidden, qmeta);
                p.shared_up = try initQadFromViewData(allocator, &data, shape.shared_inter, shape.pad_hidden, qmeta, options.qad);
            }
            {
                const slot = sl.shared_down orelse return error.MissingTensor;
                const data = try loadQadViewData(la, &sf, slot.base, shape.hidden, shape.pad_shared_inter, qmeta);
                p.shared_down = try initQadFromViewData(allocator, &data, shape.hidden, shape.pad_shared_inter, qmeta, options.qad);
            }

            {
                const eq = try allocator.alloc(qad.QadLinear, shape.num_experts * 3);
                p.expert_qads = eq;
                p.expert_built = 0;
                for (0..shape.num_experts) |e| {
                    const es = &sl.experts[e];
                    const gate_slot = es.gate orelse return error.MissingTensor;
                    const gate_data = try loadQadViewData(la, &sf, gate_slot.base, shape.expert_inter, shape.expert_h, qmeta);
                    eq[e * 3] = try initQadFromViewData(allocator, &gate_data, shape.expert_inter, shape.expert_h, qmeta, options.qad);
                    p.expert_built = e * 3 + 1;

                    const up_slot = es.up orelse return error.MissingTensor;
                    const up_data = try loadQadViewData(la, &sf, up_slot.base, shape.expert_inter, shape.expert_h, qmeta);
                    eq[e * 3 + 1] = try initQadFromViewData(allocator, &up_data, shape.expert_inter, shape.expert_h, qmeta, options.qad);
                    p.expert_built = e * 3 + 2;

                    const dn_slot = es.down orelse return error.MissingTensor;
                    const dn_data = try loadQadViewData(la, &sf, dn_slot.base, shape.hidden, shape.expert_inter, qmeta);
                    eq[e * 3 + 2] = try initQadFromViewData(allocator, &dn_data, shape.hidden, shape.expert_inter, qmeta, options.qad);
                    p.expert_built = e * 3 + 3;
                }
                const projs = try la.alloc(qad.ExpertProjSet, shape.num_experts);
                for (0..shape.num_experts) |e| {
                    projs[e] = .{
                        .gate = &eq[e * 3],
                        .up = &eq[e * 3 + 1],
                        .down = &eq[e * 3 + 2],
                    };
                }
                p.batched = try qad.BatchedExpertsV6.init(
                    allocator,
                    projs,
                    .{ .clamped_swiglu = layer_cfg.swiglu_limit },
                    true,
                    true,
                );
            }

            layers[li] = p.moveInto(layer_cfg, shape);
            built = li + 1;

            // Register export entries for this layer.
            try appendLayerExports(allocator, &exports_list, layers, li, sl);
        }

        const exports = try exports_list.toOwnedSlice(allocator);
        errdefer allocator.free(exports);

        var export_map = std.StringHashMap(usize).init(allocator);
        errdefer export_map.deinit();
        try export_map.ensureTotalCapacity(@intCast(exports.len));
        for (exports, 0..) |*e, idx| {
            const gop = try export_map.getOrPut(e.base);
            if (gop.found_existing) return error.DuplicateQadBase;
            gop.value_ptr.* = idx;
        }

        var cb3_source = std.AutoHashMap(*const qad.QadLinear, void).init(allocator);
        errdefer cb3_source.deinit();
        for (exports) |*e| {
            if (!e.has_cb3) continue;
            switch (e.kind) {
                .o_a_groups => {
                    const layer = &layers[e.layer_index];
                    for (layer.o_a) |*qm| try cb3_source.put(qm, {});
                },
                else => {
                    var gbuf: [1]*qad.QadLinear = @splat(undefined);
                    const qms = entryQmsFromLayers(layers, e, &gbuf);
                    try cb3_source.put(qms[0], {});
                },
            }
        }

        return Model{
            .allocator = allocator,
            .cfg = cfg,
            .config_bytes = config_bytes,
            .quant = qmeta,
            .layer_cfg = layer_cfg,
            .sf = sf,
            .layers = layers,
            .exports = exports,
            .export_map = export_map,
            .cb3_source = cb3_source,
        };
    }

    pub fn load(allocator: Allocator, io: std.Io, checkpoint_dir: []const u8) !Model {
        return init(allocator, io, checkpoint_dir, .{});
    }

    pub fn deinit(self: *Model) void {
        for (self.layers) |*l| l.deinit();
        self.allocator.free(self.layers);
        self.allocator.free(self.exports);
        self.export_map.deinit();
        self.cb3_source.deinit();
        self.sf.deinit();
        self.cfg.deinit();
        self.allocator.free(self.config_bytes);
        self.* = undefined;
    }

    /// Run every decoder layer on hidden states `[tokens, hidden_size]`.
    pub fn forward(self: *const Model, allocator: Allocator, x: []const f32, tokens: usize) ![]f32 {
        if (tokens == 0 or x.len != tokens * self.cfg.hidden_size) return error.InvalidShape;
        var cur = try allocator.dupe(f32, x);
        errdefer allocator.free(cur);
        for (self.layers) |*layer| {
            const next = try layer.forwardNoGrad(allocator, cur, tokens);
            allocator.free(cur);
            cur = next;
        }
        return cur;
    }

    pub fn forwardLayer(
        self: *const Model,
        allocator: Allocator,
        layer_index: usize,
        x: []const f32,
        tokens: usize,
    ) ![]f32 {
        if (layer_index >= self.layers.len) return error.LayerIndexOutOfRange;
        return self.layers[layer_index].forwardNoGrad(allocator, x, tokens);
    }

    /// Prepare one layer for `qad_layerwise.runLayer`.
    ///
    /// `hidden_states` is the calibration hidden-state batch for this layer:
    /// `[num_sequences, tokens_per_sequence, hidden_size]`. When
    /// `options.targets` is null, clean targets are computed from a dense
    /// teacher snapshot of the layer's current PTQ weights.
    pub fn qadLayer(
        self: *Model,
        allocator: Allocator,
        layer_index: usize,
        hidden_states: []const f32,
        tokens_per_sequence: usize,
        options: QadLayerOptions,
    ) !QadLayer {
        if (layer_index >= self.layers.len) return error.LayerIndexOutOfRange;
        if (tokens_per_sequence == 0) return error.InvalidShape;
        const hidden = self.cfg.hidden_size;
        const seq_elems = std.math.mul(usize, tokens_per_sequence, hidden) catch return error.InvalidShape;
        if (hidden_states.len == 0 or hidden_states.len % seq_elems != 0) return error.InvalidShape;
        const num_sequences = hidden_states.len / seq_elems;

        const inputs = try allocator.dupe(f32, hidden_states);
        errdefer allocator.free(inputs);
        const targets = try allocator.alloc(f32, hidden_states.len);
        errdefer allocator.free(targets);
        if (options.targets) |t| {
            if (t.len != hidden_states.len) return error.InvalidShape;
            @memcpy(targets, t);
        } else {
            const layer = &self.layers[layer_index];
            var teacher = try layer.makeTeacher(allocator);
            defer teacher.deinit();
            for (0..num_sequences) |seq| {
                const x = hidden_states[seq * seq_elems ..][0..seq_elems];
                const out = try teacher.forward(allocator, x, tokens_per_sequence);
                defer allocator.free(out);
                @memcpy(targets[seq * seq_elems ..][0..seq_elems], out);
            }
        }

        const layer = &self.layers[layer_index];
        const grads = try allocator.create(ds_layer.LayerGrads);
        errdefer allocator.destroy(grads);
        grads.* = try ds_layer.LayerGrads.init(allocator, layer, tokens_per_sequence);
        errdefer grads.deinit();

        var params_list = std.ArrayList(layerwise.Param).empty;
        errdefer {
            for (params_list.items) |p| allocator.free(p.name);
            params_list.deinit(allocator);
        }
        var nbuf: [160]u8 = undefined;

        const maybeAppendLinear = struct {
            fn call(
                alloc: Allocator,
                list: *std.ArrayList(layerwise.Param),
                prefix: []const u8,
                qm: *qad.QadLinear,
                pg: anytype,
                expose_cb3: bool,
            ) !void {
                var b: [256]u8 = undefined;
                const scale_name = try std.fmt.bufPrint(&b, "{s}.scale_mult", .{prefix});
                try appendNamedParam(alloc, list, scale_name, .scale, qm.scale_mult, pg.scale_mult, qad.QAD_SCALE_MIN, qad.QAD_SCALE_MAX, null, null);
                if (!expose_cb3) return;
                if (qm.idx6_u8 == null or qm.cb3_a_pos == null or qm.cb3_b_pos == null or
                    qm.a_lo == null or qm.a_hi == null or qm.b_lo == null or qm.b_hi == null)
                {
                    return;
                }
                const a_name = try std.fmt.bufPrint(&b, "{s}.cb3_a_pos", .{prefix});
                const a_ptr: *[4]f32 = &qm.cb3_a_pos.?;
                const a_lo_ptr: *[4]f32 = &qm.a_lo.?;
                const a_hi_ptr: *[4]f32 = &qm.a_hi.?;
                const grad_a: *[4]f32 = &pg.cb3_a;
                try appendNamedParam(alloc, list, a_name, .lut, a_ptr[0..], grad_a[0..], null, null, a_lo_ptr[0..], a_hi_ptr[0..]);

                const b_name = try std.fmt.bufPrint(&b, "{s}.cb3_b_pos", .{prefix});
                const b_ptr: *[4]f32 = &qm.cb3_b_pos.?;
                const b_lo_ptr: *[4]f32 = &qm.b_lo.?;
                const b_hi_ptr: *[4]f32 = &qm.b_hi.?;
                const grad_b: *[4]f32 = &pg.cb3_b;
                try appendNamedParam(alloc, list, b_name, .lut, b_ptr[0..], grad_b[0..], null, null, b_lo_ptr[0..], b_hi_ptr[0..]);
            }
        }.call;

        {
            const prefix = try std.fmt.bufPrint(&nbuf, "layer.{d}.q_a", .{layer_index});
            try maybeAppendLinear(allocator, &params_list, prefix, &layer.q_a, &grads.q_a, self.cb3_source.contains(&layer.q_a));
        }
        {
            const prefix = try std.fmt.bufPrint(&nbuf, "layer.{d}.q_b", .{layer_index});
            try maybeAppendLinear(allocator, &params_list, prefix, &layer.q_b, &grads.q_b, self.cb3_source.contains(&layer.q_b));
        }
        {
            const prefix = try std.fmt.bufPrint(&nbuf, "layer.{d}.kv_a", .{layer_index});
            try maybeAppendLinear(allocator, &params_list, prefix, &layer.kv_a, &grads.kv_a, self.cb3_source.contains(&layer.kv_a));
        }
        {
            const prefix = try std.fmt.bufPrint(&nbuf, "layer.{d}.kv_b", .{layer_index});
            try maybeAppendLinear(allocator, &params_list, prefix, &layer.kv_b, &grads.kv_b, self.cb3_source.contains(&layer.kv_b));
        }
        {
            const prefix = try std.fmt.bufPrint(&nbuf, "layer.{d}.o_b", .{layer_index});
            try maybeAppendLinear(allocator, &params_list, prefix, &layer.o_b, &grads.o_b, self.cb3_source.contains(&layer.o_b));
        }
        for (layer.o_a, 0..) |*qm, g| {
            const prefix = try std.fmt.bufPrint(&nbuf, "layer.{d}.o_a.{d}", .{ layer_index, g });
            try maybeAppendLinear(allocator, &params_list, prefix, qm, &grads.o_a[g], self.cb3_source.contains(qm));
        }
        {
            const prefix = try std.fmt.bufPrint(&nbuf, "layer.{d}.shared_gate", .{layer_index});
            try maybeAppendLinear(allocator, &params_list, prefix, &layer.shared_gate, &grads.shared_gate, self.cb3_source.contains(&layer.shared_gate));
        }
        {
            const prefix = try std.fmt.bufPrint(&nbuf, "layer.{d}.shared_up", .{layer_index});
            try maybeAppendLinear(allocator, &params_list, prefix, &layer.shared_up, &grads.shared_up, self.cb3_source.contains(&layer.shared_up));
        }
        {
            const prefix = try std.fmt.bufPrint(&nbuf, "layer.{d}.shared_down", .{layer_index});
            try maybeAppendLinear(allocator, &params_list, prefix, &layer.shared_down, &grads.shared_down, self.cb3_source.contains(&layer.shared_down));
        }
        {
            const prefix = try std.fmt.bufPrint(&nbuf, "layer.{d}.experts.scale_mult_gu", .{layer_index});
            try appendNamedParam(allocator, &params_list, prefix, .scale, layer.batched.scale_mult_gu, grads.expert_scale_mult_gu, qad.QAD_SCALE_MIN, qad.QAD_SCALE_MAX, null, null);
        }
        {
            const prefix = try std.fmt.bufPrint(&nbuf, "layer.{d}.experts.scale_mult_dn", .{layer_index});
            try appendNamedParam(allocator, &params_list, prefix, .scale, layer.batched.scale_mult_dn, grads.expert_scale_mult_dn, qad.QAD_SCALE_MIN, qad.QAD_SCALE_MAX, null, null);
        }

        const params = try params_list.toOwnedSlice(allocator);
        errdefer {
            for (params) |p| allocator.free(p.name);
            allocator.free(params);
        }

        var lw_cfg = options.layerwise;
        lw_cfg.layer_index = layer_index;
        return QadLayer{
            .allocator = allocator,
            .model = self,
            .layer_index = layer_index,
            .tokens = tokens_per_sequence,
            .num_sequences = num_sequences,
            .inputs = inputs,
            .targets = targets,
            .grads = grads,
            .params = params,
            .layerwise_cfg = lw_cfg,
            .exported = false,
        };
    }

    /// Export the current QAD state to a new checkpoint directory:
    /// `model.safetensors` with every source tensor in its original order,
    /// shape and dtype. QAD row scales are folded (`row_scale * scale_mult`);
    /// codebooks are written when the source carried `hi2v6_cb3_a/b`; every
    /// other tensor (non-QAD weights, frozen bitstreams, tile metadata) is
    /// copied byte-for-byte. `config.json` is copied unchanged.
    pub fn exportQad(
        self: *const Model,
        io: std.Io,
        allocator: Allocator,
        out_dir: []const u8,
    ) !ExportResult {
        if (out_dir.len == 0) return error.InvalidOutputDirectory;
        for (self.layers) |*layer| layer.batched.syncToWrapped();

        var arena_state = std.heap.ArenaAllocator.init(allocator);
        defer arena_state.deinit();
        const arena = arena_state.allocator();

        var fields = std.ArrayList(safetensors_write.Field).empty;
        var row_scale_seen: usize = 0;
        var cb3_updated: usize = 0;
        var gbuf: [8]*qad.QadLinear = undefined;

        for (self.sf.tensors) |*tm| {
            const name = tm.name;
            if (std.mem.endsWith(u8, name, SUF_ROW_SCALE)) {
                const base = name[0 .. name.len - SUF_ROW_SCALE.len];
                const idx = self.export_map.get(base) orelse return error.MissingQadExportEntry;
                const entry = &self.exports[idx];
                const rs = try entryUpdatedRowScale(arena, self, entry, gbuf[0..]);
                if (tm.ndim != 1 or tm.shape[0] != rs.len) return error.UnexpectedTensorShape;
                const bytes = try arena.alloc(u8, rs.len * 4);
                for (rs, 0..) |v, i| {
                    std.mem.writeInt(u32, bytes[i * 4 ..][0..4], @bitCast(v), .little);
                }
                try fields.append(arena, .{
                    .name = name,
                    .dtype = tm.dtype_name,
                    .shape = tm.shapeSlice(),
                    .data = bytes,
                });
                row_scale_seen += 1;
                continue;
            }
            if (std.mem.endsWith(u8, name, SUF_CB3_A) or std.mem.endsWith(u8, name, SUF_CB3_B)) {
                const suf_len = if (std.mem.endsWith(u8, name, SUF_CB3_A)) SUF_CB3_A.len else SUF_CB3_B.len;
                const base = name[0 .. name.len - suf_len];
                const idx = self.export_map.get(base) orelse return error.MissingQadExportEntry;
                const entry = &self.exports[idx];
                if (!entry.has_cb3) return error.UnexpectedHi2V6Cb3Field;
                const cb_opt = try entryCb3(self, entry, gbuf[0..]);
                if (cb_opt) |cb| {
                    const full = if (std.mem.endsWith(u8, name, SUF_CB3_A)) cb.a else cb.b;
                    if (tm.ndim != 1 or tm.shape[0] != 8) return error.InvalidHi2V6Cb3Shape;
                    const bytes = try arena.alloc(u8, 8);
                    for (0..8) |i| bytes[i] = @bitCast(full[i]);
                    try fields.append(arena, .{
                        .name = name,
                        .dtype = tm.dtype_name,
                        .shape = tm.shapeSlice(),
                        .data = bytes,
                    });
                    cb3_updated += 1;
                } else {
                    try fields.append(arena, .{
                        .name = name,
                        .dtype = tm.dtype_name,
                        .shape = tm.shapeSlice(),
                        .data = self.sf.data(tm),
                    });
                }
                continue;
            }
            try fields.append(arena, .{
                .name = name,
                .dtype = tm.dtype_name,
                .shape = tm.shapeSlice(),
                .data = self.sf.data(tm),
            });
        }
        if (row_scale_seen != self.exports.len) return error.MissingHi2V6Tensor;

        for (self.exports) |*entry| {
            if (entry.has_cb3) continue;
            if (entry.initial_cb3) |init_cb| {
                const cur = try entryCb3(self, entry, gbuf[0..]);
                if (cur == null) return error.UnpersistedCodebookUpdate;
                if (!cb3Equal(init_cb, cur.?)) return error.UnpersistedCodebookUpdate;
            }
        }

        try std.Io.Dir.cwd().createDirPath(io, out_dir);
        const st_path = try std.fs.path.join(arena, &.{ out_dir, "model.safetensors" });
        const metadata = try arena.alloc(safetensors_write.MetadataEntry, self.sf.metadata.len);
        for (self.sf.metadata, 0..) |m, i| {
            metadata[i] = .{ .key = m.key, .value = m.value };
        }
        try safetensors_write.writeWithMetadata(allocator, io, st_path, fields.items, metadata);
        const cfg_path = try std.fs.path.join(arena, &.{ out_dir, "config.json" });
        try writeBytes(io, cfg_path, self.config_bytes);

        return .{
            .tensor_count = fields.items.len,
            .updated_row_scales = row_scale_seen,
            .updated_cb3_fields = cb3_updated,
        };
    }
};

// Helpers that work on the layers slice before/after Model construction.
fn entryQmsFromLayers(
    layers: []ds_layer.Layer,
    entry: *const ExportEntry,
    group_buf: []*qad.QadLinear,
) []*qad.QadLinear {
    const layer = &layers[entry.layer_index];
    switch (entry.kind) {
        .q_a => {
            group_buf[0] = &layer.q_a;
            return group_buf[0..1];
        },
        .q_b => {
            group_buf[0] = &layer.q_b;
            return group_buf[0..1];
        },
        .kv_a => {
            group_buf[0] = &layer.kv_a;
            return group_buf[0..1];
        },
        .kv_b => {
            group_buf[0] = &layer.kv_b;
            return group_buf[0..1];
        },
        .o_a_groups => {
            for (layer.o_a, 0..) |*qm, i| group_buf[i] = qm;
            return group_buf[0..layer.o_a.len];
        },
        .o_b => {
            group_buf[0] = &layer.o_b;
            return group_buf[0..1];
        },
        .shared_gate => {
            group_buf[0] = &layer.shared_gate;
            return group_buf[0..1];
        },
        .shared_up => {
            group_buf[0] = &layer.shared_up;
            return group_buf[0..1];
        },
        .shared_down => {
            group_buf[0] = &layer.shared_down;
            return group_buf[0..1];
        },
        .expert_gate => {
            group_buf[0] = &layer.expert_qads[entry.expert * 3];
            return group_buf[0..1];
        },
        .expert_up => {
            group_buf[0] = &layer.expert_qads[entry.expert * 3 + 1];
            return group_buf[0..1];
        },
        .expert_down => {
            group_buf[0] = &layer.expert_qads[entry.expert * 3 + 2];
            return group_buf[0..1];
        },
    }
}

fn appendExportEntry(
    allocator: Allocator,
    list: *std.ArrayList(ExportEntry),
    layers: []ds_layer.Layer,
    li: usize,
    kind: ExportKind,
    expert: usize,
    slot: QadSlot,
) !void {
    const tmp = ExportEntry{
        .base = slot.base,
        .layer_index = li,
        .kind = kind,
        .expert = expert,
        .has_cb3 = slot.has_cb3,
        .initial_cb3 = null,
    };
    var gbuf: [8]*qad.QadLinear = undefined;
    const qms = entryQmsFromLayers(layers, &tmp, gbuf[0..]);
    var out = tmp;
    out.initial_cb3 = try entryCb3FromLayers(qms);
    try list.append(allocator, out);
}

fn entryCb3FromLayers(qms: []*qad.QadLinear) !?qad.Cb3Full {
    var result: ?qad.Cb3Full = null;
    for (qms) |qm| {
        const cur = qm.currentCb3Full() orelse {
            if (result != null) return error.InvalidCodebookState;
            continue;
        };
        if (result) |r| {
            if (!cb3Equal(r, cur)) return error.SplitGroupCodebookDivergence;
        } else {
            result = cur;
        }
    }
    return result;
}

fn appendLayerExports(
    allocator: Allocator,
    list: *std.ArrayList(ExportEntry),
    layers: []ds_layer.Layer,
    li: usize,
    sl: *const LayerSlots,
) !void {
    try appendExportEntry(allocator, list, layers, li, .q_a, 0, sl.q_a.?);
    try appendExportEntry(allocator, list, layers, li, .q_b, 0, sl.q_b.?);
    try appendExportEntry(allocator, list, layers, li, .kv_a, 0, sl.kv_a.?);
    try appendExportEntry(allocator, list, layers, li, .kv_b, 0, sl.kv_b.?);
    try appendExportEntry(allocator, list, layers, li, .o_a_groups, 0, sl.o_a.?);
    try appendExportEntry(allocator, list, layers, li, .o_b, 0, sl.o_b.?);
    try appendExportEntry(allocator, list, layers, li, .shared_gate, 0, sl.shared_gate.?);
    try appendExportEntry(allocator, list, layers, li, .shared_up, 0, sl.shared_up.?);
    try appendExportEntry(allocator, list, layers, li, .shared_down, 0, sl.shared_down.?);
    for (sl.experts, 0..) |es, e| {
        try appendExportEntry(allocator, list, layers, li, .expert_gate, e, es.gate.?);
        try appendExportEntry(allocator, list, layers, li, .expert_up, e, es.up.?);
        try appendExportEntry(allocator, list, layers, li, .expert_down, e, es.down.?);
    }
}

fn appendNamedParam(
    allocator: Allocator,
    list: *std.ArrayList(layerwise.Param),
    name: []const u8,
    group: layerwise.ParamGroup,
    data: []f32,
    grad: []f32,
    min_value: ?f32,
    max_value: ?f32,
    min_values: ?[]const f32,
    max_values: ?[]const f32,
) !void {
    const name_copy = try allocator.dupe(u8, name);
    errdefer allocator.free(name_copy);
    try list.append(allocator, .{
        .group = group,
        .data = data,
        .grad = grad,
        .name = name_copy,
        .min_value = min_value,
        .max_value = max_value,
        .min_values = min_values,
        .max_values = max_values,
    });
}

// ---------------------------------------------------------------------------
// Layer-wise QAD driver binding
// ---------------------------------------------------------------------------

pub const QadLayerOptions = struct {
    layerwise: layerwise.Config = .{},
    /// Optional precomputed clean targets matched elementwise to
    /// `hidden_states`. When null a dense teacher snapshot of the layer's
    /// PTQ weights is used.
    targets: ?[]const f32 = null,
};

pub const QadLayer = struct {
    allocator: Allocator,
    model: *Model,
    layer_index: usize,
    tokens: usize,
    num_sequences: usize,
    inputs: []f32,
    targets: []f32,
    grads: *ds_layer.LayerGrads,
    params: []layerwise.Param,
    layerwise_cfg: layerwise.Config,
    exported: bool,

    pub fn deinit(self: *QadLayer) void {
        for (self.params) |p| self.allocator.free(p.name);
        self.allocator.free(self.params);
        self.grads.deinit();
        self.allocator.destroy(self.grads);
        self.allocator.free(self.inputs);
        self.allocator.free(self.targets);
        self.* = undefined;
    }

    pub fn hooks(self: *QadLayer) layerwise.Hooks {
        return .{
            .ctx = @ptrCast(self),
            .microbatch = microbatchCb,
            .eval_mse = evalMseCb,
            .begin_step = beginStepCb,
            .clamp = clampCb,
            .export_layer = exportLayerCb,
            .checksum = null,
        };
    }

    pub fn run(self: *QadLayer) !layerwise.LayerReport {
        return layerwise.runLayer(self.allocator, self.layerwise_cfg, self.params, self.num_sequences, self.hooks());
    }

    fn asSelf(ctx: ?*anyopaque) *QadLayer {
        return @ptrCast(@alignCast(ctx.?));
    }

    fn seqElems(self: *const QadLayer) usize {
        return std.math.mul(usize, self.tokens, self.model.cfg.hidden_size) catch unreachable;
    }

    fn microbatchCb(
        ctx: ?*anyopaque,
        step: usize,
        micro_step: usize,
        seq_indices: []const usize,
        loss_scale: f32,
    ) anyerror!f32 {
        _ = step;
        _ = micro_step;
        const self = asSelf(ctx);
        const layer = &self.model.layers[self.layer_index];
        const seq_elems = self.seqElems();
        const grad_out = try self.allocator.alloc(f32, seq_elems);
        defer self.allocator.free(grad_out);
        var loss_f64: f64 = 0.0;
        for (seq_indices) |seq| {
            if (seq >= self.num_sequences) return error.InvalidSequenceIndex;
            const x = self.inputs[seq * seq_elems ..][0..seq_elems];
            const tgt = self.targets[seq * seq_elems ..][0..seq_elems];
            var fwd = try layer.forwardGrad(self.allocator, x, self.tokens);
            defer fwd.deinit();
            const mse = try qad.mseLoss(fwd.out, tgt);
            loss_f64 += @as(f64, mse) * @as(f64, loss_scale);
            try qad.mseLossGrad(fwd.out, tgt, loss_scale, grad_out);
            try layer.backward(&fwd, grad_out, self.grads);
        }
        return @floatCast(loss_f64);
    }

    fn evalMseCb(ctx: ?*anyopaque, seq_index: usize) anyerror!f32 {
        const self = asSelf(ctx);
        if (seq_index >= self.num_sequences) return error.InvalidSequenceIndex;
        const layer = &self.model.layers[self.layer_index];
        const seq_elems = self.seqElems();
        const x = self.inputs[seq_index * seq_elems ..][0..seq_elems];
        const tgt = self.targets[seq_index * seq_elems ..][0..seq_elems];
        const out = try layer.forwardNoGrad(self.allocator, x, self.tokens);
        defer self.allocator.free(out);
        return qad.mseLoss(out, tgt);
    }

    fn beginStepCb(ctx: ?*anyopaque, step: usize, total_sequences: usize) anyerror!void {
        _ = step;
        _ = total_sequences;
        const self = asSelf(ctx);
        self.grads.zero();
    }

    fn clampCb(ctx: ?*anyopaque) void {
        const self = asSelf(ctx);
        self.model.layers[self.layer_index].clampParams();
    }

    fn exportLayerCb(ctx: ?*anyopaque, report: *const layerwise.LayerReport) anyerror!void {
        _ = report;
        const self = asSelf(ctx);
        self.model.layers[self.layer_index].batched.syncToWrapped();
        self.exported = true;
    }
};

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

const testing = std.testing;

fn testMix32(x: u32) u32 {
    var h = x;
    h ^= h >> 16;
    h *%= 0x7FEB352D;
    h ^= h >> 15;
    h *%= 0x846CA68B;
    h ^= h >> 16;
    return h;
}

const TestTensor = struct {
    name: []const u8,
    dtype: []const u8,
    shape: []const usize,
    data: []const u8,
};

const TestFixtureDims = struct {
    hidden: usize = 128,
    num_heads: usize = 4,
    q_lora: usize = 128,
    kv_lora: usize = 128,
    o_lora: usize = 128,
    o_groups: usize = 2,
    moe_inter: usize = 128,
    shared_inter: usize = 128,
    num_experts: usize = 2,
    top_k: usize = 1,
    qk_nope: usize = 32,
    qk_rope: usize = 16,
    v_dim: usize = 64,
};

fn testConfigJson(arena: Allocator, dims: TestFixtureDims, num_layers: usize) ![]const u8 {
    return std.fmt.allocPrint(arena,
        \\{{
        \\  "architectures": ["DeepseekV41ForCausalLM"],
        \\  "model_type": "deepseek_v41",
        \\  "text_config": {{
        \\    "model_type": "deepseek_v41_text",
        \\    "vocab_size": 64,
        \\    "hidden_size": {d},
        \\    "moe_intermediate_size": {d},
        \\    "num_hidden_layers": {d},
        \\    "num_attention_heads": {d},
        \\    "num_key_value_heads": 1,
        \\    "q_lora_rank": {d},
        \\    "kv_lora_rank": {d},
        \\    "o_lora_rank": {d},
        \\    "o_groups": {d},
        \\    "n_routed_experts": {d},
        \\    "n_shared_experts": 1,
        \\    "num_experts_per_tok": {d},
        \\    "first_k_dense_replace": 0,
        \\    "qk_nope_head_dim": {d},
        \\    "qk_rope_head_dim": {d},
        \\    "v_head_dim": {d},
        \\    "sliding_window": 128,
        \\    "rope_theta": 10000.0,
        \\    "rms_norm_eps": 0.00001,
        \\    "swiglu_limit": 10.0,
        \\    "routed_scaling_factor": 1.5,
        \\    "scoring_func": "sqrtsoftplus",
        \\    "norm_topk_prob": true,
        \\    "compress_ratios": [{d}, {d}]
        \\  }},
        \\  "quantization_config": {{
        \\    "quant_method": "hi2",
        \\    "format_version": "6.2",
        \\    "outer_svh": true,
        \\    "rot_in": 128,
        \\    "rot_out": 1,
        \\    "col_seed": 305419896,
        \\    "row_seed": 2654435769,
        \\    "activation_quant": "pertok_sym_int8",
        \\    "tile": [16, 16],
        \\    "qad": true
        \\  }}
        \\}}
    , .{
        dims.hidden,
        dims.moe_inter,
        num_layers,
        dims.num_heads,
        dims.q_lora,
        dims.kv_lora,
        dims.o_lora,
        dims.o_groups,
        dims.num_experts,
        dims.top_k,
        dims.qk_nope,
        dims.qk_rope,
        dims.v_dim,
        num_layers,
        num_layers,
    });
}

fn testPackPlain8(a: Allocator, rows: usize, cols: usize, seed: u32) !struct { codes: []u32, tile_off: []u32, tile_ids: []u8, row_scale: []f32 } {
    const spec = try hi2_v6.codeSpec(hi2_v6.PLAIN8_CODE_ID);
    const n_rt = rows / TILE_H;
    const n_kt = cols / TILE_W;
    const n_tiles = n_rt * n_kt;
    const codes = try a.alloc(u32, n_tiles * spec.n_words);
    @memset(codes, 0);
    for (0..n_rt) |rt| {
        for (0..n_kt) |kt| {
            const tile_idx = rt * n_kt + kt;
            const base = tile_idx * spec.n_words;
            for (0..TILE_H) |rr| {
                for (0..TILE_W) |cc| {
                    const p = rr * TILE_W + cc;
                    const r = rt * TILE_H + rr;
                    const c = kt * TILE_W + cc;
                    const raw = @as(i32, @intCast(testMix32(seed +% @as(u32, @intCast(r * cols + c))) % 251)) - 125;
                    const b: u32 = @as(u8, @bitCast(@as(i8, @intCast(raw))));
                    codes[base + p / 4] |= b << @as(u5, @intCast(8 * (p % 4)));
                }
            }
        }
    }
    const tile_off = try a.alloc(u32, n_tiles + 1);
    for (0..n_tiles + 1) |i| tile_off[i] = @intCast(i * spec.n_words);
    const tile_ids = try a.alloc(u8, n_tiles);
    @memset(tile_ids, hi2_v6.PLAIN8_CODE_ID);
    const row_scale = try a.alloc(f32, rows);
    @memset(row_scale, 0.0012);
    return .{ .codes = codes, .tile_off = tile_off, .tile_ids = tile_ids, .row_scale = row_scale };
}

fn testPackP3Sum(a: Allocator, rows: usize, cols: usize, seed: u32) !struct { codes: []u32, tile_off: []u32, tile_ids: []u8, row_scale: []f32 } {
    const cid: u8 = 16; // u24_tri_f1_k2p5 (p3sum family)
    const spec = try hi2_v6.codeSpec(cid);
    const n_rt = rows / TILE_H;
    const n_kt = cols / TILE_W;
    const n_tiles = n_rt * n_kt;
    const codes = try a.alloc(u32, n_tiles * spec.n_words);
    for (codes, 0..) |*w, i| w.* = testMix32(seed +% @as(u32, @intCast(i)) *% 2654435761 +% 1);
    const tile_off = try a.alloc(u32, n_tiles + 1);
    for (0..n_tiles + 1) |i| tile_off[i] = @intCast(i * spec.n_words);
    const tile_ids = try a.alloc(u8, n_tiles);
    @memset(tile_ids, cid);
    const row_scale = try a.alloc(f32, rows);
    @memset(row_scale, 0.0012);
    return .{ .codes = codes, .tile_off = tile_off, .tile_ids = tile_ids, .row_scale = row_scale };
}

fn testAddQadTensor(
    a: Allocator,
    list: *std.ArrayList(TestTensor),
    base: []const u8,
    rows: usize,
    cols: usize,
    use_p3sum: bool,
    include_cb3: bool,
    seed: u32,
    tile_off_present: bool,
    tile_ids_per_strip: bool,
) !void {
    const packed_plain = if (!use_p3sum) try testPackPlain8(a, rows, cols, seed) else null;
    const packed_p3 = if (use_p3sum) try testPackP3Sum(a, rows, cols, seed) else null;
    const codes = if (packed_plain) |p| p.codes else packed_p3.?.codes;
    const tile_off = if (packed_plain) |p| p.tile_off else packed_p3.?.tile_off;
    const tile_ids = if (packed_plain) |p| p.tile_ids else packed_p3.?.tile_ids;
    const row_scale = if (packed_plain) |p| p.row_scale else packed_p3.?.row_scale;

    const n_rt = rows / TILE_H;
    const n_kt = cols / TILE_W;
    const n_tiles = n_rt * n_kt;

    try list.append(a, .{
        .name = try std.fmt.allocPrint(a, "{s}.hi2v6_codes", .{base}),
        .dtype = "U32",
        .shape = try a.dupe(usize, &.{codes.len}),
        .data = std.mem.sliceAsBytes(codes),
    });
    try list.append(a, .{
        .name = try std.fmt.allocPrint(a, "{s}.hi2v6_row_scale", .{base}),
        .dtype = "F32",
        .shape = try a.dupe(usize, &.{rows}),
        .data = std.mem.sliceAsBytes(row_scale),
    });
    if (tile_ids_per_strip) {
        var strip = try a.alloc(u8, n_rt);
        for (0..n_rt) |i| strip[i] = tile_ids[i * n_kt];
        try list.append(a, .{
            .name = try std.fmt.allocPrint(a, "{s}.hi2v6_tile_code_id", .{base}),
            .dtype = "U8",
            .shape = try a.dupe(usize, &.{n_rt}),
            .data = strip,
        });
    } else {
        try list.append(a, .{
            .name = try std.fmt.allocPrint(a, "{s}.hi2v6_tile_code_id", .{base}),
            .dtype = "U8",
            .shape = try a.dupe(usize, &.{n_tiles}),
            .data = tile_ids,
        });
    }
    if (tile_off_present) {
        try list.append(a, .{
            .name = try std.fmt.allocPrint(a, "{s}.hi2v6_tile_off", .{base}),
            .dtype = "U32",
            .shape = try a.dupe(usize, &.{n_tiles + 1}),
            .data = std.mem.sliceAsBytes(tile_off),
        });
    }
    if (include_cb3) {
        try list.append(a, .{
            .name = try std.fmt.allocPrint(a, "{s}.hi2v6_cb3_a", .{base}),
            .dtype = "I8",
            .shape = try a.dupe(usize, &.{8}),
            .data = std.mem.sliceAsBytes(&hi2_v6.DEFAULT_CB3_A),
        });
        try list.append(a, .{
            .name = try std.fmt.allocPrint(a, "{s}.hi2v6_cb3_b", .{base}),
            .dtype = "I8",
            .shape = try a.dupe(usize, &.{8}),
            .data = std.mem.sliceAsBytes(&hi2_v6.DEFAULT_CB3_B),
        });
    }
}

fn testAddF32Tensor(a: Allocator, list: *std.ArrayList(TestTensor), name: []const u8, shape: []const usize, fill: f32) !void {
    var n: usize = 1;
    for (shape) |d| n *= d;
    const data = try a.alloc(f32, n);
    for (data, 0..) |*v, i| {
        const jitter = (@as(f32, @floatFromInt(testMix32(@intCast(i + 7)) % 1000)) / 1000.0 - 0.5) * 0.04;
        v.* = fill + jitter;
    }
    try list.append(a, .{
        .name = name,
        .dtype = "F32",
        .shape = shape,
        .data = std.mem.sliceAsBytes(data),
    });
}

const FixtureVariant = struct {
    omit_base: ?[]const u8 = null,
    omit_row_scale_for: ?[]const u8 = null,
    extra_o_proj_qad: bool = false,
};

fn testBuildCheckpoint(
    allocator: Allocator,
    io: std.Io,
    dir: []const u8,
    num_layers: usize,
    variant: FixtureVariant,
) !void {
    const dims = TestFixtureDims{};
    var arena_state = std.heap.ArenaAllocator.init(allocator);
    defer arena_state.deinit();
    const a = arena_state.allocator();

    try std.Io.Dir.cwd().createDirPath(io, dir);
    const cfg_json = try testConfigJson(a, dims, num_layers);
    const cfg_path = try std.fs.path.join(a, &.{ dir, "config.json" });
    try writeBytes(io, cfg_path, cfg_json);

    var list = std.ArrayList(TestTensor).empty;
    // Non-QAD dense tensors.
    const embed_shape = [_]usize{ 64, dims.hidden };
    const embed_bytes = try a.alloc(u8, embed_shape[0] * embed_shape[1] * 2);
    for (embed_bytes, 0..) |*b, i| b.* = @intCast(testMix32(@intCast(i + 3)) & 0xFF);
    try list.append(a, .{
        .name = "model.embed_tokens.weight",
        .dtype = "BF16",
        .shape = try a.dupe(usize, &embed_shape),
        .data = embed_bytes,
    });
    try testAddF32Tensor(a, &list, "lm_head.weight", &.{ 64, dims.hidden }, 0.01);
    try testAddF32Tensor(a, &list, "opaque.extra.weight", &.{ 4, 4 }, 0.25);

    for (0..num_layers) |li| {
        const prefix = try std.fmt.allocPrint(a, "layers.{d}", .{li});
        try testAddF32Tensor(a, &list, try std.fmt.allocPrint(a, "{s}.attn_norm.weight", .{prefix}), &.{dims.hidden}, 1.0);
        try testAddF32Tensor(a, &list, try std.fmt.allocPrint(a, "{s}.ffn_norm.weight", .{prefix}), &.{dims.hidden}, 1.0);
        try testAddF32Tensor(a, &list, try std.fmt.allocPrint(a, "{s}.attn.q_norm.weight", .{prefix}), &.{dims.q_lora}, 1.0);
        try testAddF32Tensor(a, &list, try std.fmt.allocPrint(a, "{s}.attn.kv_norm.weight", .{prefix}), &.{dims.kv_lora}, 1.0);
        try testAddF32Tensor(a, &list, try std.fmt.allocPrint(a, "{s}.ffn.gate.weight", .{prefix}), &.{ dims.num_experts, dims.hidden }, 0.01);
        try testAddF32Tensor(a, &list, try std.fmt.allocPrint(a, "{s}.ffn.gate.bias", .{prefix}), &.{dims.num_experts}, 0.0);

        const group_heads = dims.num_heads / dims.o_groups;
        const group_in = group_heads * dims.v_dim;
        const qk_dim = dims.qk_nope + dims.qk_rope;
        const projections = [_]struct { suffix: []const u8, rows: usize, cols: usize, p3: bool, cb3: bool }{
            .{ .suffix = "attn.wq_a", .rows = dims.q_lora, .cols = dims.hidden, .p3 = false, .cb3 = false },
            .{ .suffix = "attn.wq_b", .rows = dims.num_heads * qk_dim, .cols = dims.q_lora, .p3 = true, .cb3 = true },
            .{ .suffix = "attn.wkv", .rows = dims.kv_lora + dims.qk_rope, .cols = dims.hidden, .p3 = false, .cb3 = false },
            .{ .suffix = "attn.wkv_b", .rows = dims.num_heads * (dims.qk_nope + dims.v_dim), .cols = dims.kv_lora, .p3 = false, .cb3 = false },
            .{ .suffix = "attn.wo_a", .rows = dims.o_lora, .cols = group_in, .p3 = false, .cb3 = false },
            .{ .suffix = "attn.wo_b", .rows = dims.hidden, .cols = dims.o_lora, .p3 = true, .cb3 = true },
            .{ .suffix = "ffn.shared_experts.w1", .rows = dims.shared_inter, .cols = dims.hidden, .p3 = false, .cb3 = false },
            .{ .suffix = "ffn.shared_experts.w3", .rows = dims.shared_inter, .cols = dims.hidden, .p3 = false, .cb3 = false },
            .{ .suffix = "ffn.shared_experts.w2", .rows = dims.hidden, .cols = dims.shared_inter, .p3 = true, .cb3 = false },
        };
        for (projections, 0..) |pj, pi| {
            const base = try std.fmt.allocPrint(a, "{s}.{s}", .{ prefix, pj.suffix });
            if (variant.omit_base) |omit| {
                if (std.mem.eql(u8, omit, base)) continue;
            }
            if (variant.omit_row_scale_for) |omit| {
                if (std.mem.eql(u8, omit, base)) {
                    // Write the codes/tile metadata by hand without row_scale.
                    try testAddQadTensor(a, &list, base, pj.rows, pj.cols, pj.p3, pj.cb3, @intCast(li * 1000 + pi * 37 + 11), true, false);
                    // Remove the just-added row_scale tensor.
                    var remove_idx: ?usize = null;
                    for (list.items, 0..) |t, ti| {
                        if (std.mem.endsWith(u8, t.name, ".hi2v6_row_scale") and std.mem.startsWith(u8, t.name, base)) remove_idx = ti;
                    }
                    if (remove_idx) |ri| _ = list.orderedRemove(ri);
                    continue;
                }
            }
            try testAddQadTensor(a, &list, base, pj.rows, pj.cols, pj.p3, pj.cb3, @intCast(li * 1000 + pi * 37 + 11), pi % 2 == 0, pi % 3 == 0);
        }
        for (0..dims.num_experts) |e| {
            try testAddQadTensor(a, &list, try std.fmt.allocPrint(a, "{s}.ffn.experts.{d}.w1", .{ prefix, e }), dims.moe_inter, dims.hidden, false, false, @intCast(li * 1000 + e * 17 + 101), true, false);
            try testAddQadTensor(a, &list, try std.fmt.allocPrint(a, "{s}.ffn.experts.{d}.w3", .{ prefix, e }), dims.moe_inter, dims.hidden, false, false, @intCast(li * 1000 + e * 17 + 103), false, false);
            try testAddQadTensor(a, &list, try std.fmt.allocPrint(a, "{s}.ffn.experts.{d}.w2", .{ prefix, e }), dims.hidden, dims.moe_inter, false, false, @intCast(li * 1000 + e * 17 + 107), true, false);
        }
        // Extra dense QAD-role tensor must be rejected (used by error test).
        if (variant.omit_base) |omit| {
            if (li == 0 and std.mem.eql(u8, omit, "layers.0.attn.o_proj")) {
                // handled by omit_base only if caller adds it manually
            }
        }
    }

    if (variant.extra_o_proj_qad) {
        const base = "layers.0.attn.o_proj";
        try testAddQadTensor(a, &list, base, 16, 128, false, false, 999, false, false);
    }

    // Opaque pass-through tensor with an unsupported dtype: must survive untouched.
    // (Uses the raw header dtype; reader treats unknown dtypes as opaque.)

    const out_fields = try a.alloc(safetensors_write.Field, list.items.len);
    for (list.items, 0..) |t, i| {
        out_fields[i] = .{
            .name = t.name,
            .dtype = t.dtype,
            .shape = t.shape,
            .data = t.data,
        };
    }
    const st_path = try std.fs.path.join(a, &.{ dir, "model.safetensors" });
    try safetensors_write.writeWithMetadata(allocator, io, st_path, out_fields, &.{.{ .key = "source", .value = "qad_dsv41_model_test" }});
}

test "dsv41 qad model init forward one layerwise step and export roundtrip" {
    const allocator = testing.allocator;
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const tmp_len = try tmp.dir.realPath(io, &path_buf);
    const tmp_root = path_buf[0..tmp_len];
    const src_dir = try std.fs.path.join(allocator, &.{ tmp_root, "src" });
    defer allocator.free(src_dir);
    const out_dir = try std.fs.path.join(allocator, &.{ tmp_root, "out" });
    defer allocator.free(out_dir);
    try testBuildCheckpoint(allocator, io, src_dir, 2, .{});

    var model = try Model.init(allocator, io, src_dir, .{});
    defer model.deinit();
    try testing.expectEqual(@as(usize, 2), model.layers.len);
    try testing.expectEqual(@as(u32, 128), model.quant.rot_in);
    try testing.expect(model.layers[0].q_b.idx6_u8 != null);
    try testing.expect(model.layers[0].o_a.len == 2);

    // Forward is finite and non-trivial.
    const tokens = 3;
    const x = try allocator.alloc(f32, tokens * model.cfg.hidden_size);
    defer allocator.free(x);
    for (x, 0..) |*v, i| {
        v.* = (@as(f32, @floatFromInt(testMix32(@intCast(i + 5)) % 2000)) / 1000.0 - 1.0) * 0.5;
    }
    const y = try model.forward(allocator, x, tokens);
    defer allocator.free(y);
    for (y) |v| try testing.expect(std.math.isFinite(v));

    // QAD layer: 2 sequences (no held-out split) x 2 tokens, teacher targets.
    const seq_tokens = 2;
    const nseq = 2;
    const seq_elems = seq_tokens * model.cfg.hidden_size;
    const hidden_batch = try allocator.alloc(f32, nseq * seq_elems);
    defer allocator.free(hidden_batch);
    for (hidden_batch, 0..) |*v, i| {
        v.* = (@as(f32, @floatFromInt(testMix32(@intCast(i + 17)) % 2000)) / 1000.0 - 1.0) * 0.5;
    }

    var ql = try model.qadLayer(allocator, 0, hidden_batch, seq_tokens, .{
        .layerwise = .{
            .steps = 1,
            .batch = 1,
            .accum = 1,
            .val = 0,
            .lr_scale = 0.05,
            .lr_lut = 0.02,
            .target_bpw = 3.0,
        },
    });
    defer ql.deinit();
    const report = try ql.run();
    try testing.expect(report.accepted);
    try testing.expect(report.exported);
    try testing.expect(ql.exported);
    try testing.expectEqual(@as(usize, 1), report.optimizer_steps);
    try testing.expectEqual(@as(usize, 0), report.skipped_steps);
    try testing.expect(report.checksum != report.initial_checksum);

    // Capture in-memory trained state before export.
    const trained_q_a = try allocator.dupe(f32, model.layers[0].q_a.scale_mult);
    defer allocator.free(trained_q_a);
    var any_changed = false;
    for (trained_q_a) |v| {
        if (v != 1.0) any_changed = true;
    }
    try testing.expect(any_changed);

    const src_st_path = try std.fs.path.join(allocator, &.{ src_dir, "model.safetensors" });
    defer allocator.free(src_st_path);
    var source_sf = try SafetensorsFile.open(allocator, io, src_st_path);
    defer source_sf.deinit();
    var source_fields = std.ArrayList(struct { name: []const u8, shape: [8]usize, ndim: u8, dtype: []const u8, data: []const u8 }).empty;
    defer source_fields.deinit(allocator);
    for (source_sf.tensors) |*tm| {
        try source_fields.append(allocator, .{
            .name = tm.name,
            .shape = tm.shape,
            .ndim = tm.ndim,
            .dtype = tm.dtype_name,
            .data = source_sf.data(tm),
        });
    }

    const exp = try model.exportQad(io, allocator, out_dir);
    try testing.expect(exp.updated_row_scales == model.exports.len);
    try testing.expect(exp.tensor_count == source_sf.tensors.len);
    try testing.expectEqual(@as(usize, 8), exp.updated_cb3_fields);

    const out_st_path = try std.fs.path.join(allocator, &.{ out_dir, "model.safetensors" });
    defer allocator.free(out_st_path);
    var out_sf = try SafetensorsFile.open(allocator, io, out_st_path);
    defer out_sf.deinit();
    try testing.expectEqual(source_sf.tensors.len, out_sf.tensors.len);
    for (source_fields.items) |sf_tm| {
        const out_meta = out_sf.get(sf_tm.name) orelse return error.TestExpectedEqual;
        try testing.expectEqual(sf_tm.ndim, out_meta.ndim);
        try testing.expectEqualSlices(usize, sf_tm.shape[0..sf_tm.ndim], out_meta.shapeSlice());
        try testing.expectEqualStrings(sf_tm.dtype, out_meta.dtype_name);
        if (!std.mem.endsWith(u8, sf_tm.name, ".hi2v6_row_scale") and
            !std.mem.endsWith(u8, sf_tm.name, ".hi2v6_cb3_a") and
            !std.mem.endsWith(u8, sf_tm.name, ".hi2v6_cb3_b"))
        {
            try testing.expectEqualSlices(u8, sf_tm.data, out_sf.data(out_meta));
        }
    }
    // No extra/missing tensors.
    for (out_sf.tensors) |tm| {
        try testing.expect(source_sf.get(tm.name) != null);
    }

    // Layer 0 q_a row scale was folded; layer 1 stayed byte-identical.
    const qa_base = "layers.0.attn.wq_a";
    const rs_name = try std.fmt.allocPrint(allocator, "{s}.hi2v6_row_scale", .{qa_base});
    defer allocator.free(rs_name);
    const src_rs_meta = source_sf.get(rs_name).?;
    const out_rs_meta = out_sf.get(rs_name).?;
    try testing.expect(!std.mem.eql(u8, source_sf.data(src_rs_meta), out_sf.data(out_rs_meta)));
    const out_raw = out_sf.data(out_rs_meta);
    for (0..model.cfg.hidden_size) |r| {
        const got: f32 = @bitCast(std.mem.readInt(u32, out_raw[r * 4 ..][0..4], .little));
        const expect: f32 = model.layers[0].q_a.row_scale[r] * model.layers[0].q_a.scale_mult[r];
        try testing.expectEqual(@as(u32, @bitCast(expect)), @as(u32, @bitCast(got)));
    }
    const layer1_rs_name = "layers.1.attn.wq_a.hi2v6_row_scale";
    try testing.expectEqualSlices(u8, source_sf.data(source_sf.get(layer1_rs_name).?), out_sf.data(out_sf.get(layer1_rs_name).?));

    // CB3 fields match the live trained tables and are unchanged in shape/name.
    const qb_a_name = "layers.0.attn.wq_b.hi2v6_cb3_a";
    const qb_b_name = "layers.0.attn.wq_b.hi2v6_cb3_b";
    const cb = model.layers[0].q_b.currentCb3Full().?;
    const out_cb_a = out_sf.data(out_sf.get(qb_a_name).?);
    const out_cb_b = out_sf.data(out_sf.get(qb_b_name).?);
    for (0..8) |i| {
        try testing.expectEqual(@as(u8, @bitCast(cb.a[i])), out_cb_a[i]);
        try testing.expectEqual(@as(u8, @bitCast(cb.b[i])), out_cb_b[i]);
    }

    // Reload the exported checkpoint and verify folded row scales.
    var reloaded = try Model.init(allocator, io, out_dir, .{});
    defer reloaded.deinit();
    for (0..model.cfg.hidden_size) |r| {
        const want = model.layers[0].q_a.row_scale[r] * model.layers[0].q_a.scale_mult[r];
        try testing.expectEqual(@as(u32, @bitCast(want)), @as(u32, @bitCast(reloaded.layers[0].q_a.row_scale[r])));
        try testing.expectEqual(@as(f32, 1.0), reloaded.layers[0].q_a.scale_mult[r]);
    }
    const ry = try reloaded.forward(allocator, x, tokens);
    defer allocator.free(ry);
    for (ry) |v| try testing.expect(std.math.isFinite(v));
}

test "dsv41 qad model preserves init options and rejects unsupported tensors" {
    const allocator = testing.allocator;
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const tmp_len = try tmp.dir.realPath(io, &path_buf);
    const tmp_root = path_buf[0..tmp_len];

    const src_ok = try std.fs.path.join(allocator, &.{ tmp_root, "src_ok" });
    defer allocator.free(src_ok);
    try testBuildCheckpoint(allocator, io, src_ok, 1, .{});

    // tune_cb3=false is forwarded; rfs_a is preserved.
    {
        var m = try Model.init(allocator, io, src_ok, .{ .qad = .{ .rfs_a = 0.123, .tune_cb3 = false } });
        defer m.deinit();
        try testing.expectEqual(@as(f64, 0.123), m.layers[0].q_b.rfs_a);
        try testing.expect(m.layers[0].q_b.idx6_u8 == null);
        try testing.expect(m.layers[0].q_b.cb3_a_pos == null);
    }

    // Missing .hi2v6_row_scale is a hard error.
    {
        const dir = try std.fs.path.join(allocator, &.{ tmp_root, "src_missing_rs" });
        defer allocator.free(dir);
        try testBuildCheckpoint(allocator, io, dir, 1, .{ .omit_row_scale_for = "layers.0.attn.wq_a" });
        try testing.expectError(error.MissingHi2V6Tensor, Model.init(allocator, io, dir, .{}));
    }

    // Missing expected projection is a hard error.
    {
        const dir = try std.fs.path.join(allocator, &.{ tmp_root, "src_missing_q" });
        defer allocator.free(dir);
        try testBuildCheckpoint(allocator, io, dir, 1, .{ .omit_base = "layers.0.attn.wq_b" });
        try testing.expectError(error.MissingTensor, Model.init(allocator, io, dir, .{}));
    }

    // Unsupported QAD tensor role (o_proj) is a hard error.
    {
        const dir = try std.fs.path.join(allocator, &.{ tmp_root, "src_oproj" });
        defer allocator.free(dir);
        try testBuildCheckpoint(allocator, io, dir, 1, .{ .extra_o_proj_qad = true });
        try testing.expectError(error.UnsupportedOProjTensor, Model.init(allocator, io, dir, .{}));
    }
}
