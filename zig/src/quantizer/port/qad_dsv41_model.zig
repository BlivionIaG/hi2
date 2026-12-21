// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the hix2 project
//! DeepSeek-V4.1 QAD model runner over a PTQ HI2 v6 checkpoint.
//!
//! Scope:
//! - parse `config.json` with `qad_dsv41_config` plus the checkpoint's
//!   `quantization_config` (rotation tile, seeds, optional block scales);
//! - read PTQ HI2 v6 tensors (`*.hi2v6_codes`, `.hi2v6_row_scale`,
//!   `.hi2v6_tile_code_id`, optional `.hi2v6_tile_off`, `.hi2v6_cb3_a/b`,
//!   `.hi2v6_blk_scale`), embedding/lm-head/final-norm and dense
//!   norm/router/mHC seam weights from a single `model.safetensors` file or
//!   from an indexed set of safetensors shards using the same portable mmap
//!   layout as `qad_lfm3_model.zig`;
//! - map tensor names with `qad_dsv41_tensor_map.classify`; unknown,
//!   unsupported, duplicate or missing QAD/model tensors are hard errors;
//! - construct one `qad_dsv41_layer.Layer` per decoder layer with
//!   `qad_v6.QadLinear` / `BatchedExpertsV6` weights, preserving the caller's
//!   `QadInitOptions`;
//! - run the model forward (`forward`, `forwardTokens`, `forwardLogits`) with
//!   delayed mHC residual seams (`hc_attn_*` before attention and `hc_ffn_*`
//!   before FFN), per-layer YaRN rotary scaling, final RMSNorm and the LM head;
//! - load sparse-MLA compressor/indexer production tensors (raw dense or
//!   QAD-encoded weights plus dense sink/norm tensors) into each layer's
//!   `ProductionParams`, enabling sparse attention on layers whose checkpoint
//!   carries those tensors;
//! - train one layer through `qad_layerwise.runLayer` (`qadLayer`) and export
//!   updated QAD row scales / codebooks while copying every other tensor
//!   byte-for-byte (`exportQad`, including frozen sparse QAD fields).
//!
//! Not covered: learned `hc_head` tensors, engram/PLE computation and vision.
//! Recognized unsupported roles return explicit errors; engram/PLE and vision
//! tensors are non-QAD opaque pass-through material preserved verbatim on
//! export.
//!
//! Module gate (qad_v6 imports hi2_v6 / kir_compute / safetensors_write):
//! zig test --dep hi2_v6 --dep kir_compute --dep safetensors_write \
//!   -Mroot=src/quantizer/port/qad_dsv41_model.zig \
//!   -Mhi2_v6=src/loader/hi2_v6.zig \
//!   -Mkir_compute=src/quantizer/kir_compute.zig \
//!   -Msafetensors_write=src/loader/safetensors_write.zig
const std = @import("std");
const builtin = @import("builtin");
const Allocator = std.mem.Allocator;
const hi2_v6 = @import("hi2_v6");
const safetensors_write = @import("safetensors_write");
const dsv_source = @import("dsv_source");
const qad = @import("qad_v6.zig");
const ds_cfg = @import("qad_dsv41_config.zig");
const tensor_map = @import("qad_dsv41_tensor_map.zig");
const ds_layer = @import("qad_dsv41_layer.zig");
const ds_ops = @import("qad_dsv41_ops.zig");
const layerwise = @import("qad_layerwise.zig");
const hi4_calib_accel = @import("hi4_calib_accel.zig");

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
    shard: usize,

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

const Shard = struct {
    mapped: []align(std.heap.page_size_min) const u8,
    payload_start: usize,
    path: []u8,
};

const SafetensorsBuilder = struct {
    allocator: Allocator,
    shards: std.ArrayList(Shard) = .empty,
    tensors: std.ArrayList(TensorMeta) = .empty,
    name_map: std.StringHashMap(usize),
    metadata: std.ArrayList(MetadataEntry) = .empty,

    fn init(allocator: Allocator) SafetensorsBuilder {
        return .{
            .allocator = allocator,
            .name_map = std.StringHashMap(usize).init(allocator),
        };
    }

    fn deinit(self: *SafetensorsBuilder) void {
        self.name_map.deinit();
        for (self.tensors.items) |tm| {
            self.allocator.free(tm.name);
            self.allocator.free(tm.dtype_name);
        }
        self.tensors.deinit(self.allocator);
        for (self.metadata.items) |m| {
            self.allocator.free(m.key);
            self.allocator.free(m.value);
        }
        self.metadata.deinit(self.allocator);
        for (self.shards.items) |shard| {
            std.posix.munmap(shard.mapped);
            self.allocator.free(shard.path);
        }
        self.shards.deinit(self.allocator);
        self.* = undefined;
    }

    fn appendMetadata(self: *SafetensorsBuilder, key: []const u8, val: []const u8) !void {
        for (self.metadata.items) |existing| {
            if (!std.mem.eql(u8, existing.key, key)) continue;
            if (!std.mem.eql(u8, existing.value, val)) return error.InvalidSafetensors;
            return;
        }
        const k_dup = try self.allocator.dupe(u8, key);
        errdefer self.allocator.free(k_dup);
        const v_dup = try self.allocator.dupe(u8, val);
        errdefer self.allocator.free(v_dup);
        try self.metadata.append(self.allocator, .{ .key = k_dup, .value = v_dup });
    }

    fn addShard(self: *SafetensorsBuilder, io: std.Io, path: []const u8) !void {
        const allocator = self.allocator;
        const file = if (std.fs.path.isAbsolute(path))
            try std.Io.Dir.openFileAbsolute(io, path, .{})
        else
            try std.Io.Dir.cwd().openFile(io, path, .{});
        defer file.close(io);

        const path_dup = try allocator.dupe(u8, path);
        errdefer allocator.free(path_dup);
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
        var mapped_owned = true;
        errdefer if (mapped_owned) std.posix.munmap(mapped);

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

        const shard_index = self.shards.items.len;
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
                    try self.appendMetadata(me.key_ptr.*, val);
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
            if (self.name_map.contains(name)) return error.DuplicateTensorName;
            try self.name_map.ensureUnusedCapacity(1);
            const name_dup = try allocator.dupe(u8, name);
            errdefer allocator.free(name_dup);
            const dtype_dup = try allocator.dupe(u8, dtype_name);
            errdefer allocator.free(dtype_dup);
            const tensor_index = self.tensors.items.len;
            try self.tensors.append(allocator, .{
                .name = name_dup,
                .dtype_name = dtype_dup,
                .dtype = parsed_dtype,
                .shape = shape,
                .ndim = @intCast(shape_arr.items.len),
                .data_off_start = off0,
                .data_off_end = off1,
                .shard = shard_index,
            });
            self.name_map.putAssumeCapacityNoClobber(name_dup, tensor_index);
        }

        try self.shards.append(allocator, .{
            .mapped = mapped,
            .payload_start = payload_start,
            .path = path_dup,
        });
        mapped_owned = false;
    }

    fn finish(self: *SafetensorsBuilder) !SafetensorsFile {
        const shards = try self.shards.toOwnedSlice(self.allocator);
        const tensors = self.tensors.toOwnedSlice(self.allocator) catch |err| {
            for (shards) |shard| {
                std.posix.munmap(shard.mapped);
                self.allocator.free(shard.path);
            }
            self.allocator.free(shards);
            return err;
        };
        const metadata = self.metadata.toOwnedSlice(self.allocator) catch |err| {
            for (tensors) |tm| {
                self.allocator.free(tm.name);
                self.allocator.free(tm.dtype_name);
            }
            self.allocator.free(tensors);
            for (shards) |shard| {
                std.posix.munmap(shard.mapped);
                self.allocator.free(shard.path);
            }
            self.allocator.free(shards);
            return err;
        };
        return .{
            .allocator = self.allocator,
            .shards = shards,
            .tensors = tensors,
            .name_map = self.name_map,
            .metadata = metadata,
        };
    }
};

const SafetensorsFile = struct {
    allocator: Allocator,
    shards: []Shard,
    tensors: []TensorMeta,
    name_map: std.StringHashMap(usize),
    metadata: []MetadataEntry,

    fn open(allocator: Allocator, io: std.Io, path: []const u8) !SafetensorsFile {
        var builder = SafetensorsBuilder.init(allocator);
        errdefer builder.deinit();
        try builder.addShard(io, path);
        return builder.finish();
    }

    fn openIndexed(allocator: Allocator, io: std.Io, checkpoint_dir: []const u8) !SafetensorsFile {
        const idx_path = try std.fs.path.join(allocator, &.{ checkpoint_dir, "model.safetensors.index.json" });
        defer allocator.free(idx_path);
        const idx_bytes = try readFileAlloc(io, allocator, idx_path, 64 << 20);
        defer allocator.free(idx_bytes);
        const parsed = std.json.parseFromSlice(std.json.Value, allocator, idx_bytes, .{}) catch |err| switch (err) {
            error.OutOfMemory => return err,
            error.DuplicateField => return error.DuplicateTensorName,
            else => return error.InvalidSafetensors,
        };
        defer parsed.deinit();
        const root = switch (parsed.value) {
            .object => |obj| obj,
            else => return error.InvalidSafetensors,
        };
        const weight_map = switch (root.get("weight_map") orelse return error.InvalidSafetensors) {
            .object => |obj| obj,
            else => return error.InvalidSafetensors,
        };

        var shard_names = std.ArrayList([]const u8).empty;
        defer shard_names.deinit(allocator);
        var seen_shards = std.StringHashMap(void).init(allocator);
        defer seen_shards.deinit();
        var it = weight_map.iterator();
        while (it.next()) |entry| {
            const shard_rel = switch (entry.value_ptr.*) {
                .string => |s| s,
                else => return error.InvalidSafetensors,
            };
            if (shard_rel.len == 0) return error.InvalidSafetensors;
            if (seen_shards.contains(shard_rel)) continue;
            try seen_shards.put(shard_rel, {});
            try shard_names.append(allocator, shard_rel);
        }

        var builder = SafetensorsBuilder.init(allocator);
        errdefer builder.deinit();
        for (shard_names.items) |shard_rel| {
            const shard_path = try std.fs.path.join(allocator, &.{ checkpoint_dir, shard_rel });
            defer allocator.free(shard_path);
            try builder.addShard(io, shard_path);
        }
        return builder.finish();
    }

    fn openCheckpoint(allocator: Allocator, io: std.Io, checkpoint_dir: []const u8) !SafetensorsFile {
        const st_path = try std.fs.path.join(allocator, &.{ checkpoint_dir, "model.safetensors" });
        defer allocator.free(st_path);
        if (open(allocator, io, st_path)) |sf| {
            return sf;
        } else |err| switch (err) {
            error.FileNotFound => return openIndexed(allocator, io, checkpoint_dir),
            else => return err,
        }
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
        for (self.shards) |shard| {
            std.posix.munmap(shard.mapped);
            self.allocator.free(shard.path);
        }
        self.allocator.free(self.shards);
        self.* = undefined;
    }

    fn get(self: *const SafetensorsFile, name: []const u8) ?*const TensorMeta {
        const idx = self.name_map.get(name) orelse return null;
        return &self.tensors[idx];
    }

    fn data(self: *const SafetensorsFile, meta: *const TensorMeta) []const u8 {
        const shard = &self.shards[meta.shard];
        const start = shard.payload_start + meta.data_off_start;
        const end = shard.payload_start + meta.data_off_end;
        return shard.mapped[start..end];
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

fn patchQadConfig(allocator: Allocator, io: std.Io, out_dir: []const u8) !void {
    const cfg_path = try std.fs.path.join(allocator, &.{ out_dir, "config.json" });
    defer allocator.free(cfg_path);
    const cfg = try readFileAlloc(io, allocator, cfg_path, 4 << 20);
    defer allocator.free(cfg);
    var patched = try std.mem.replaceOwned(u8, allocator, cfg, "\"qad\": false", "\"qad\": true");
    if (std.mem.eql(u8, patched, cfg)) {
        allocator.free(patched);
        patched = try std.mem.replaceOwned(u8, allocator, cfg, "\"qad\":false", "\"qad\":true");
    }
    defer allocator.free(patched);
    if (std.mem.eql(u8, patched, cfg)) return error.QadConfigFlagMissing;
    try writeBytes(io, cfg_path, patched);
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

/// Zero-row in-memory placeholder for an optional projection omitted by the
/// checkpoint (sparse V4.1 has no dense-MLA `kv_b`). It is never registered
/// for export or QAD parameter updates, so the wire layout is unchanged.
fn emptyQadLinear(allocator: Allocator) !qad.QadLinear {
    const q_i8 = try allocator.alloc(i8, 0);
    return .{
        .allocator = allocator,
        .rows = 0,
        .cols = 0,
        .rot_in = 1,
        .rot_out = 1,
        .outer_svh = false,
        .col_seed = 0,
        .row_seed = 0,
        .col_off = 0,
        .row_off = 0,
        .rfs_a = 0.0,
        .blk_k = 0,
        .codes = &.{},
        .tile_off = &.{},
        .tile_code_id = &.{},
        .base_blk_scale = null,
        .row_scale = &.{},
        .scale_mult = &.{},
        .idx6_u8 = null,
        .f_s_i8 = null,
        .p3_delta = 0.0,
        .cb3_a_pos = null,
        .cb3_b_pos = null,
        .a_lo = null,
        .a_hi = null,
        .b_lo = null,
        .b_hi = null,
        .q_i8 = q_i8,
        .w_eff = null,
    };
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

const SparseWeightSlot = struct {
    qad: ?QadSlot = null,
    dense: ?[]const u8 = null,

    fn has(self: SparseWeightSlot) bool {
        return self.qad != null or self.dense != null;
    }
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

    /// Sparse-MLA production tensors. Compressor/indexer projections may be
    /// either QAD-encoded or raw dense; sink/norms are raw dense.
    compressor_wkv: SparseWeightSlot = .{},
    compressor_wgate: SparseWeightSlot = .{},
    indexer_wq_b: SparseWeightSlot = .{},
    indexer_wk: SparseWeightSlot = .{},
    indexer_weights_proj: SparseWeightSlot = .{},
    attn_sink: ?[]const u8 = null,
    compressor_norm: ?[]const u8 = null,
    indexer_k_norm: ?[]const u8 = null,

    input_norm: ?[]const u8 = null,
    post_norm: ?[]const u8 = null,
    q_norm: ?[]const u8 = null,
    kv_norm: ?[]const u8 = null,
    router_gate: ?[]const u8 = null,
    router_bias: ?[]const u8 = null,
    hc_attn_fn: ?[]const u8 = null,
    hc_attn_base: ?[]const u8 = null,
    hc_attn_scale: ?[]const u8 = null,
    hc_ffn_fn: ?[]const u8 = null,
    hc_ffn_base: ?[]const u8 = null,
    hc_ffn_scale: ?[]const u8 = null,
};

const ModelDenseSlots = struct {
    embedding: ?[]const u8 = null,
    lm_head: ?[]const u8 = null,
    final_norm: ?[]const u8 = null,
};

fn setQadSlot(dst: *?QadSlot, slot: QadSlot) !void {
    if (dst.* != null) return error.DuplicateTensorForRole;
    dst.* = slot;
}

fn setDenseSlot(dst: *?[]const u8, name: []const u8) !void {
    if (dst.* != null) return error.DuplicateTensorForRole;
    dst.* = name;
}

fn setSparseQadSlot(dst: *SparseWeightSlot, slot: QadSlot) !void {
    if (dst.qad != null) return error.DuplicateTensorForRole;
    dst.qad = slot;
}

fn setSparseDenseSlot(dst: *SparseWeightSlot, name: []const u8) !void {
    if (dst.dense != null) return error.DuplicateTensorForRole;
    dst.dense = name;
}

fn isDenseAllowedRole(role: tensor_map.Role) bool {
    return switch (role) {
        .input_norm,
        .post_attention_norm,
        .q_a_norm,
        .kv_a_norm,
        .router_gate,
        .router_bias,
        .hc_attn_fn,
        .hc_attn_base,
        .hc_attn_scale,
        .hc_ffn_fn,
        .hc_ffn_base,
        .hc_ffn_scale,
        => true,
        else => false,
    };
}

/// Error returned when a checkpoint carries a tensor for a recognized role
/// the model runner still cannot execute.
fn unsupportedRoleError(role: tensor_map.Role) anyerror {
    return switch (role) {
        .compressor => error.UnsupportedCompressorTensor,
        .indexer => error.UnsupportedIndexerTensor,
        .hc_head => error.UnsupportedHcHeadTensor,
        .o_proj => error.UnsupportedOProjTensor,
        .shared_expert_gate_up, .routed_expert_gate_up => error.UnsupportedFusedGateUpTensor,
        else => error.UnsupportedQadRole,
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
    if (info.role == .compressor or info.role == .indexer or info.role == .attn_sink) {
        const li = info.layer orelse return error.InvalidTensorLayerIndex;
        if (li >= slots.len) return error.LayerIndexOutOfRange;
        if (li >= cfg.num_hidden_layers) return error.LayerIndexOutOfRange;
        const sparse_slot = QadSlot{ .base = base, .has_cb3 = has_cb3 };
        switch (info.role) {
            .compressor => switch (info.sparse) {
                .compressor_wkv => try setSparseQadSlot(&slots[li].compressor_wkv, sparse_slot),
                .compressor_wgate => try setSparseQadSlot(&slots[li].compressor_wgate, sparse_slot),
                .compressor_norm => return error.UnsupportedQadCompressorNormTensor,
                else => return error.UnsupportedCompressorTensor,
            },
            .indexer => switch (info.sparse) {
                .indexer_wq_b => try setSparseQadSlot(&slots[li].indexer_wq_b, sparse_slot),
                .indexer_wk => try setSparseQadSlot(&slots[li].indexer_wk, sparse_slot),
                .indexer_weights_proj => try setSparseQadSlot(&slots[li].indexer_weights_proj, sparse_slot),
                .indexer_k_norm => return error.UnsupportedQadIndexerNormTensor,
                else => return error.UnsupportedIndexerTensor,
            },
            .attn_sink => return error.UnsupportedQadSinkTensor,
            else => unreachable,
        }
        return;
    }
    if (info.role == .hc_head or
        info.role == .o_proj or
        info.role == .shared_expert_gate_up or
        info.role == .routed_expert_gate_up or
        info.role == .final_norm or
        info.role == .embedding or
        info.role == .lm_head or
        info.role == .engram or
        info.role == .vision or
        isDenseAllowedRole(info.role))
    {
        return unsupportedRoleError(info.role);
    }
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
    model_slots: *ModelDenseSlots,
    info: tensor_map.TensorInfo,
    name: []const u8,
) !void {
    if (info.role == .attn_sink or info.role == .compressor or info.role == .indexer) {
        const li = info.layer orelse return;
        if (li >= slots.len) return;
        const sl = &slots[li];
        switch (info.role) {
            .attn_sink => try setDenseSlot(&sl.attn_sink, name),
            .compressor => switch (info.sparse) {
                .compressor_wkv => try setSparseDenseSlot(&sl.compressor_wkv, name),
                .compressor_wgate => try setSparseDenseSlot(&sl.compressor_wgate, name),
                .compressor_norm => try setDenseSlot(&sl.compressor_norm, name),
                .compressor_unknown => return error.UnsupportedCompressorTensor,
                else => return error.UnsupportedCompressorTensor,
            },
            .indexer => switch (info.sparse) {
                .indexer_wq_b => try setSparseDenseSlot(&sl.indexer_wq_b, name),
                .indexer_wk => try setSparseDenseSlot(&sl.indexer_wk, name),
                .indexer_weights_proj => try setSparseDenseSlot(&sl.indexer_weights_proj, name),
                .indexer_k_norm => try setDenseSlot(&sl.indexer_k_norm, name),
                .indexer_unknown => return error.UnsupportedIndexerTensor,
                else => return error.UnsupportedIndexerTensor,
            },
            else => unreachable,
        }
        return;
    }
    if (!isDenseAllowedRole(info.role)) {
        if (isQadLinearRole(info.role)) return error.UnsupportedDenseQadTensor;
        return switch (info.role) {
            .embedding => setDenseSlot(&model_slots.embedding, name),
            .lm_head => setDenseSlot(&model_slots.lm_head, name),
            .final_norm => setDenseSlot(&model_slots.final_norm, name),
            .hc_head, .o_proj, .shared_expert_gate_up, .routed_expert_gate_up => {
                return unsupportedRoleError(info.role);
            },
            // Non-QAD engram/PLE and vision tensors are preserved verbatim on
            // export but not interpreted by the text model runner.
            .engram, .vision, .unknown => {},
            else => {},
        };
    }
    // Norm/router/mHC tensors outside the configured decoder stack (for
    // example MTP/auxiliary blocks) stay opaque pass-through tensors.
    // Required per-layer tensors are still enforced by Model.init.
    const li = info.layer orelse return;
    if (li >= slots.len) return;
    switch (info.role) {
        .input_norm => try setDenseSlot(&slots[li].input_norm, name),
        .post_attention_norm => try setDenseSlot(&slots[li].post_norm, name),
        .q_a_norm => try setDenseSlot(&slots[li].q_norm, name),
        .kv_a_norm => try setDenseSlot(&slots[li].kv_norm, name),
        .router_gate => try setDenseSlot(&slots[li].router_gate, name),
        .router_bias => try setDenseSlot(&slots[li].router_bias, name),
        .hc_attn_fn => try setDenseSlot(&slots[li].hc_attn_fn, name),
        .hc_attn_base => try setDenseSlot(&slots[li].hc_attn_base, name),
        .hc_attn_scale => try setDenseSlot(&slots[li].hc_attn_scale, name),
        .hc_ffn_fn => try setDenseSlot(&slots[li].hc_ffn_fn, name),
        .hc_ffn_base => try setDenseSlot(&slots[li].hc_ffn_base, name),
        .hc_ffn_scale => try setDenseSlot(&slots[li].hc_ffn_scale, name),
        else => unreachable,
    }
}

// ---------------------------------------------------------------------------
// Layer construction
// ---------------------------------------------------------------------------

fn layerHasCompressorSlot(sl: *const LayerSlots) bool {
    return sl.compressor_wkv.has() or sl.compressor_wgate.has() or sl.compressor_norm != null;
}

fn layerHasIndexerSlot(sl: *const LayerSlots) bool {
    return sl.indexer_wq_b.has() or sl.indexer_wk.has() or
        sl.indexer_weights_proj.has() or sl.indexer_k_norm != null;
}

const ResolvedSparseSlots = struct {
    slots: LayerSlots,
    has_sparse: bool,
    is_kv_source: bool,
    is_index_source: bool,
    has_compressor: bool,
    has_indexer: bool,
    has_local_compressor: bool,
    has_local_indexer: bool,
    kv_source_layer: ?usize,
    index_source_layer: ?usize,
};

fn layerHasIdxQuerySlot(sl: *const LayerSlots) bool {
    return sl.indexer_wq_b.has() or sl.indexer_weights_proj.has();
}

fn layerHasIdxKeySlot(sl: *const LayerSlots) bool {
    return sl.indexer_wk.has() or sl.indexer_k_norm != null;
}

/// Resolve V4.1 cross-layer compressor/indexer ownership (`is_kv_source`,
/// `is_index_source`, and nearest upstream sources) using `kv_source_layer_ids`
/// / `index_source_layer_ids` when present, falling back to checkpoint slot
/// presence for synthetic configs that omit those arrays.
fn resolveSparseLayerSlots(
    all_slots: []const LayerSlots,
    layer_index: usize,
    cfg: *const ds_cfg.Config,
    compress_ratio: u32,
) ResolvedSparseSlots {
    const sl = &all_slots[layer_index];
    const has_local_compressor = layerHasCompressorSlot(sl);
    const has_local_idx_query = layerHasIdxQuerySlot(sl);
    const has_local_idx_key = layerHasIdxKeySlot(sl);
    const has_local_indexer = has_local_idx_query or has_local_idx_key;

    var kv_source_layer: ?usize = null;
    var index_source_layer: ?usize = null;
    var is_kv_source = false;
    var is_index_source = false;

    if (compress_ratio > 0) {
        if (cfg.hasKvSourceList()) {
            kv_source_layer = cfg.kvSourceForLayer(layer_index);
            is_kv_source = cfg.isKvSourceLayer(layer_index);
        } else {
            is_kv_source = has_local_compressor;
            var s = layer_index + 1;
            while (s > 0) {
                s -= 1;
                if (layerHasCompressorSlot(&all_slots[s])) {
                    kv_source_layer = s;
                    break;
                }
            }
        }
        if (cfg.index_topk > 0) {
            if (cfg.hasIndexSourceList()) {
                index_source_layer = cfg.indexSourceForLayer(layer_index);
                is_index_source = cfg.isIndexSourceLayer(layer_index);
            } else {
                is_index_source = has_local_idx_query;
                var s = layer_index + 1;
                while (s > 0) {
                    s -= 1;
                    if (layerHasIdxQuerySlot(&all_slots[s])) {
                        index_source_layer = s;
                        break;
                    }
                }
            }
        }
    }

    const has_compressor = kv_source_layer != null;
    const has_indexer = index_source_layer != null;
    return .{
        .slots = sl.*,
        .has_sparse = sl.attn_sink != null or has_local_compressor or has_local_indexer or
            (compress_ratio > 0 and (has_compressor or has_indexer)),
        .is_kv_source = is_kv_source,
        .is_index_source = is_index_source,
        .has_compressor = has_compressor,
        .has_indexer = has_indexer,
        .has_local_compressor = has_local_compressor,
        .has_local_indexer = has_local_indexer,
        .kv_source_layer = kv_source_layer,
        .index_source_layer = index_source_layer,
    };
}

fn validateSparseLayerSlots(
    all_slots: []const LayerSlots,
    li: usize,
    cfg: *const ds_cfg.Config,
    lc: ds_layer.Config,
) !ResolvedSparseSlots {
    const sl = &all_slots[li];
    const resolved = resolveSparseLayerSlots(all_slots, li, cfg, lc.compress_ratio);
    if (resolved.has_local_indexer and cfg.index_topk == 0) return error.MissingIndexerTopkConfig;
    if (resolved.has_local_compressor and lc.compress_ratio == 0) return error.UnexpectedCompressorWithoutCompressRatio;
    if (resolved.has_sparse) {
        if (sl.attn_sink == null) return error.MissingSparseProductionTensor;
        if (lc.compress_ratio > 0) {
            const kv_src = resolved.kv_source_layer orelse return error.MissingSparseProductionTensor;
            const kv_sl = &all_slots[kv_src];
            if (!kv_sl.compressor_wkv.has() or kv_sl.compressor_norm == null) {
                return error.MissingSparseProductionTensor;
            }
            if (lc.compress_ratio > 1 and !kv_sl.compressor_wgate.has()) {
                return error.MissingSparseProductionTensor;
            }
            if (resolved.is_kv_source) {
                if (!sl.compressor_wkv.has() or sl.compressor_norm == null) return error.MissingSparseProductionTensor;
                if (lc.compress_ratio > 1 and !sl.compressor_wgate.has()) return error.MissingSparseProductionTensor;
                if (cfg.index_topk > 0 and (!sl.indexer_wk.has() or sl.indexer_k_norm == null)) {
                    return error.MissingSparseProductionTensor;
                }
            } else if (resolved.has_local_compressor or layerHasIdxKeySlot(sl)) {
                return error.MissingSparseProductionTensor;
            }
            if (cfg.index_topk > 0) {
                const idx_src = resolved.index_source_layer orelse return error.MissingSparseProductionTensor;
                const idx_sl = &all_slots[idx_src];
                if (!kv_sl.indexer_wk.has() or kv_sl.indexer_k_norm == null) return error.MissingSparseProductionTensor;
                if (!idx_sl.indexer_wq_b.has() or !idx_sl.indexer_weights_proj.has()) {
                    return error.MissingSparseProductionTensor;
                }
                if (resolved.is_index_source) {
                    if (!sl.indexer_wq_b.has() or !sl.indexer_weights_proj.has()) {
                        return error.MissingSparseProductionTensor;
                    }
                } else if (layerHasIdxQuerySlot(sl)) {
                    return error.MissingSparseProductionTensor;
                }
            }
        }
    } else if (sl.kv_b == null) {
        return error.MissingTensor;
    }
    return resolved;
}

fn buildLayerConfigAt(cfg: *const ds_cfg.Config, qmeta: QuantMeta, layer_index: usize) !ds_layer.Config {
    const layer_info = cfg.layer(layer_index);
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
        .kind = if (layer_info.kind == .moe) .moe else .dense,
        .sparse_mla = false,
        .compress_ratio = layer_info.compress_ratio,
        .indexer_num_heads = if (cfg.index_n_heads > 0) cfg.index_n_heads else 4,
        .indexer_head_dim = if (cfg.index_head_dim > 0) cfg.index_head_dim else 128,
        .indexer_rope_dim = if (cfg.qk_rope_head_dim > 0) cfg.qk_rope_head_dim else 64,
        .indexer_topk = cfg.index_topk,
        // mHC is applied at the model level around the attention and FFN
        // substeps; the layer itself stays single-stream.
        .hc_mult = 1,
        .hc_sinkhorn_iters = cfg.hc_sinkhorn_iters,
        .hc_eps = cfg.hc_eps,
        .hc_post_alpha = cfg.hc_post_alpha,
        .hc_rms_eps = cfg.rms_norm_eps,
        .compress_rope_theta = cfg.compress_rope_theta,
        .rope_main_factor = cfg.rope_main_factor,
        .rope_main_beta_fast = cfg.rope_main_beta_fast,
        .rope_main_beta_slow = cfg.rope_main_beta_slow,
        .rope_main_original_max_position_embeddings = cfg.rope_main_original_max_position_embeddings,
        .rope_compress_factor = cfg.rope_compress_factor,
        .rope_compress_beta_fast = cfg.rope_compress_beta_fast,
        .rope_compress_beta_slow = cfg.rope_compress_beta_slow,
        .rope_compress_original_max_position_embeddings = cfg.rope_compress_original_max_position_embeddings,
        .rope_magnitude = cfg.rope_magnitude,
    };
    try lc.validate();
    return lc;
}

fn buildLayerConfig(cfg: *const ds_cfg.Config, qmeta: QuantMeta) !ds_layer.Config {
    return buildLayerConfigAt(cfg, qmeta, 0);
}

fn collectFrozenQadSlots(
    allocator: Allocator,
    map: *std.StringHashMap(void),
    slots: []const LayerSlots,
) !void {
    for (slots) |*sl| {
        const qslots = [_]?QadSlot{
            sl.compressor_wkv.qad,
            sl.compressor_wgate.qad,
            sl.indexer_wq_b.qad,
            sl.indexer_wk.qad,
            sl.indexer_weights_proj.qad,
        };
        for (qslots) |qopt| {
            const q = qopt orelse continue;
            if (map.contains(q.base)) continue;
            const key = try allocator.dupe(u8, q.base);
            errdefer allocator.free(key);
            try map.put(key, {});
        }
    }
}

fn deinitFrozenQadMap(allocator: Allocator, map: *std.StringHashMap(void)) void {
    var it = map.keyIterator();
    while (it.next()) |k| allocator.free(k.*);
    map.deinit();
}

fn sparseWeightView(data: *const QadViewData, rows: usize, cols: usize, qmeta: QuantMeta) qad.V6TensorView {
    return .{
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
}

/// Materialize a sparse-MLA compressor/indexer weight as a dense f32 matrix.
/// Supports both raw dense checkpoint tensors and QAD-encoded PTQ weights.
/// The QAD path decodes the rotated integer matrix, applies its block scales
/// in rotated coordinates, inverts the input rotation, and folds the row
/// scale into the dense rows.
fn loadSparseWeightF32(
    allocator: Allocator,
    arena: Allocator,
    sf: *const SafetensorsFile,
    slot: *const SparseWeightSlot,
    rows: usize,
    cols: usize,
    qmeta: QuantMeta,
) ![]f32 {
    if (slot.qad != null and slot.dense != null) return error.DuplicateTensorForRole;
    if (slot.qad) |qslot| {
        if (qmeta.rot_out != 1) return error.UnsupportedSparseQadOutputRotation;
        const data = try loadQadViewData(arena, sf, qslot.base, rows, cols, qmeta);
        const view = sparseWeightView(&data, rows, cols, qmeta);
        const q_i8 = try qad.unpackI8StoredV6(arena, view);
        const out = try allocator.alloc(f32, rows * cols);
        errdefer allocator.free(out);
        const n_blk = if (qmeta.blk_k > 0) cols / qmeta.blk_k else 0;
        for (0..rows) |r| {
            for (0..cols) |c| {
                var v: f32 = @floatFromInt(q_i8[r * cols + c]);
                if (data.blk_scale) |bs| {
                    if (n_blk == 0 or c / qmeta.blk_k >= n_blk) return error.InvalidHi2V6BlkScaleShape;
                    v *= @floatCast(bs[r * n_blk + c / qmeta.blk_k]);
                }
                out[r * cols + c] = v;
            }
        }
        try qad.rotActivationBackwardInPlace(out, rows, cols, qmeta.col_seed, qmeta.col_off, @intCast(qmeta.rot_in));
        for (0..rows) |r| {
            const rs = data.row_scale[r];
            if (!std.math.isFinite(rs)) return error.InvalidHi2V6RowScale;
            for (0..cols) |c| out[r * cols + c] *= rs;
        }
        return out;
    }
    if (slot.dense) |name| {
        return loadDenseF32Exact(allocator, sf, name, &.{ rows, cols });
    }
    return error.MissingSparseProductionTensor;
}

fn loadLayerSparseProduction(
    allocator: Allocator,
    arena: Allocator,
    sf: *const SafetensorsFile,
    sl: *const LayerSlots,
    layer_cfg: ds_layer.Config,
    qmeta: QuantMeta,
) !ds_layer.ProductionParams {
    const D = layer_cfg.qkDim();
    const H = layer_cfg.hidden_size;
    var sp = ds_layer.SparseParams{};
    errdefer sp.deinit(allocator);

    const sink_name = sl.attn_sink orelse return error.MissingSparseProductionTensor;
    sp.sink = try loadDenseF32Exact(allocator, sf, sink_name, &.{layer_cfg.num_heads});

    if (layer_cfg.compress_ratio > 0 and layer_cfg.is_kv_source) {
        var cp = ds_layer.CompressorParams{};
        errdefer cp.deinit(allocator);
        cp.wkv = try loadSparseWeightF32(allocator, arena, sf, &sl.compressor_wkv, D, H, qmeta);
        // Ratio-1 compressors pool single tokens and omit the gate
        // projection in the V4.1 checkpoint (`has_gate = compress_ratio > 1`).
        if (layer_cfg.compress_ratio > 1 or sl.compressor_wgate.has()) {
            cp.wgate = try loadSparseWeightF32(allocator, arena, sf, &sl.compressor_wgate, D, H, qmeta);
        }
        const norm_name = sl.compressor_norm orelse return error.MissingSparseProductionTensor;
        cp.norm = try loadDenseF32Exact(allocator, sf, norm_name, &.{D});
        sp.compressor = cp;
        cp = .{};
    }

    if (layer_cfg.compress_ratio > 0 and layer_cfg.indexer_topk > 0 and
        (layer_cfg.is_kv_source or layer_cfg.is_index_source))
    {
        const ih = layer_cfg.indexer_num_heads;
        const id = layer_cfg.indexer_head_dim;
        var ix = ds_layer.IndexerParams{};
        errdefer ix.deinit(allocator);
        if (layer_cfg.is_index_source) {
            ix.wq = try loadSparseWeightF32(allocator, arena, sf, &sl.indexer_wq_b, ih * id, layer_cfg.q_lora_rank, qmeta);
            ix.weights_proj = try loadSparseWeightF32(allocator, arena, sf, &sl.indexer_weights_proj, ih, H, qmeta);
        }
        if (layer_cfg.is_kv_source) {
            ix.wk = try loadSparseWeightF32(allocator, arena, sf, &sl.indexer_wk, id, D, qmeta);
            const kn_name = sl.indexer_k_norm orelse return error.MissingSparseProductionTensor;
            ix.k_norm = try loadDenseF32Exact(allocator, sf, kn_name, &.{id});
        }
        sp.indexer = ix;
        ix = .{};
    }
    return .{ .sparse = sp };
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
        .kv_a_rows = if (cfg.usesSparseMla()) qk_dim else cfg.kv_lora_rank + qk_rope,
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
    production: ?ds_layer.ProductionParams = null,

    fn deinit(self: *LayerInProgress) void {
        if (self.production) |*prod| prod.deinit(self.allocator);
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
            .production = self.production,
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
        self.production = null;
        return out;
    }
};

// ---------------------------------------------------------------------------
// Export bookkeeping
// ---------------------------------------------------------------------------

pub const ExportKind = enum {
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

pub const ExportEntry = struct {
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

/// Per-layer mHC seam weights (`hc_attn_*` and `hc_ffn_*`) loaded as dense
/// f32 tensors; these are frozen and never rewritten on export.
pub const LayerMhc = struct {
    allocator: Allocator,
    attn_fn: []f32, // [mix_hc, hc_mult * hidden]
    attn_scale: []f32, // [3]
    attn_base: []f32, // [mix_hc]
    ffn_fn: []f32, // [mix_hc, hc_mult * hidden]
    ffn_scale: []f32, // [3]
    ffn_base: []f32, // [mix_hc]

    pub fn deinit(self: *LayerMhc) void {
        self.allocator.free(self.attn_fn);
        self.allocator.free(self.attn_scale);
        self.allocator.free(self.attn_base);
        self.allocator.free(self.ffn_fn);
        self.allocator.free(self.ffn_scale);
        self.allocator.free(self.ffn_base);
        self.* = undefined;
    }
};

fn loadLayerMhc(
    allocator: Allocator,
    sf: *const SafetensorsFile,
    sl: *const LayerSlots,
    mix_hc: usize,
    hc_dim: usize,
) !LayerMhc {
    const attn_fn = try loadDenseF32Exact(
        allocator,
        sf,
        sl.hc_attn_fn orelse return error.MissingTensor,
        &.{ mix_hc, hc_dim },
    );
    errdefer allocator.free(attn_fn);
    const attn_scale = try loadDenseF32Exact(
        allocator,
        sf,
        sl.hc_attn_scale orelse return error.MissingTensor,
        &.{3},
    );
    errdefer allocator.free(attn_scale);
    const attn_base = try loadDenseF32Exact(
        allocator,
        sf,
        sl.hc_attn_base orelse return error.MissingTensor,
        &.{mix_hc},
    );
    errdefer allocator.free(attn_base);
    const ffn_fn = try loadDenseF32Exact(
        allocator,
        sf,
        sl.hc_ffn_fn orelse return error.MissingTensor,
        &.{ mix_hc, hc_dim },
    );
    errdefer allocator.free(ffn_fn);
    const ffn_scale = try loadDenseF32Exact(
        allocator,
        sf,
        sl.hc_ffn_scale orelse return error.MissingTensor,
        &.{3},
    );
    errdefer allocator.free(ffn_scale);
    const ffn_base = try loadDenseF32Exact(
        allocator,
        sf,
        sl.hc_ffn_base orelse return error.MissingTensor,
        &.{mix_hc},
    );
    return .{
        .allocator = allocator,
        .attn_fn = attn_fn,
        .attn_scale = attn_scale,
        .attn_base = attn_base,
        .ffn_fn = ffn_fn,
        .ffn_scale = ffn_scale,
        .ffn_base = ffn_base,
    };
}

/// Result of a full token forward that also captures each decoder layer's
/// attention-seam input hidden states.
pub const ForwardCapture = struct {
    allocator: Allocator,
    /// One `[tokens, hidden_size]` buffer per decoder layer capturing the
    /// collapsed residual entering that layer's attention seam.
    layer_inputs: [][]f32,
    /// Final normalized hidden states `[tokens, hidden_size]`.
    final_hidden: []f32,

    pub fn deinit(self: *ForwardCapture) void {
        for (self.layer_inputs) |buf| self.allocator.free(buf);
        self.allocator.free(self.layer_inputs);
        self.allocator.free(self.final_hidden);
        self.* = undefined;
    }
};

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
    frozen_qad: std.StringHashMap(void),
    cb3_source: std.AutoHashMap(*const qad.QadLinear, void),
    embed_weight: []f32,
    lm_head_weight: ?[]f32,
    final_norm: []f32,
    mhc: []LayerMhc,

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

        var sf = try SafetensorsFile.openCheckpoint(allocator, io, checkpoint_dir);
        errdefer sf.deinit();

        var init_arena_state = std.heap.ArenaAllocator.init(allocator);
        defer init_arena_state.deinit();
        const ia = init_arena_state.allocator();

        const slots = try ia.alloc(LayerSlots, cfg.num_hidden_layers);
        for (slots) |*s| s.* = .{};
        var model_slots = ModelDenseSlots{};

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
            try assignDenseSlot(slots, &model_slots, info, tm.name);
        }

        var frozen_qad = std.StringHashMap(void).init(allocator);
        errdefer deinitFrozenQadMap(allocator, &frozen_qad);
        try collectFrozenQadSlots(allocator, &frozen_qad, slots);

        const layers = try allocator.alloc(ds_layer.Layer, cfg.num_hidden_layers);
        var built: usize = 0;
        errdefer {
            for (0..built) |i| layers[i].deinit();
            allocator.free(layers);
        }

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

            var layer_cfg_li = try buildLayerConfigAt(&cfg, qmeta, li);
            const resolved_sparse = try validateSparseLayerSlots(slots, li, &cfg, layer_cfg_li);
            const rslots = resolved_sparse.slots;
            if (resolved_sparse.has_sparse) {
                layer_cfg_li.sparse_mla = true;
                layer_cfg_li.is_kv_source = resolved_sparse.is_kv_source;
                layer_cfg_li.is_index_source = resolved_sparse.is_index_source;
                layer_cfg_li.indexer_topk = if (resolved_sparse.has_indexer) cfg.index_topk else 0;
                try layer_cfg_li.validate();
                p.production = try loadLayerSparseProduction(allocator, la, &sf, &rslots, layer_cfg_li, qmeta);
            }
            // DeepSeek-V4.1 sparse MLA projects the normalized head_dim
            // latent (`kv_a_rows == qkDim`); the legacy dense path keeps
            // `kv_lora_rank + qk_rope`.
            const shape = buildLayerShape(layer_cfg_li);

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
                if (sl.kv_b) |slot| {
                    const data = try loadQadViewData(la, &sf, slot.base, shape.kv_b_rows, shape.pad_kv_lora, qmeta);
                    p.kv_b = try initQadFromViewData(allocator, &data, shape.kv_b_rows, shape.pad_kv_lora, qmeta, options.qad);
                } else if (layer_cfg_li.sparse_mla) {
                    p.kv_b = try emptyQadLinear(allocator);
                } else {
                    return error.MissingTensor;
                }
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
                const act = qad.Activation{ .clamped_swiglu = layer_cfg.swiglu_limit };
                if (qad.canBatchV6Experts(projs)) {
                    p.batched = try qad.BatchedExpertsV6.init(allocator, projs, act, true, true);
                } else {
                    p.batched = try qad.BatchedExpertsV6.initUnbatched(allocator, projs, act, true, true);
                }
            }

            layers[li] = p.moveInto(layer_cfg_li, shape);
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
        // Fallback p3sum experts train CB3 only when the source checkpoint
        // carries persisted cb3 fields; otherwise export would reject an
        // unpersisted codebook change.
        for (layers) |*layer| {
            if (!layer.batched.isUnbatched()) continue;
            for (layer.batched.child_projs, 0..) |ex, e| {
                layer.batched.setCb3GradEnabled(e, 0, cb3_source.contains(ex.gate));
                layer.batched.setCb3GradEnabled(e, 1, cb3_source.contains(ex.up));
                layer.batched.setCb3GradEnabled(e, 2, cb3_source.contains(ex.down));
            }
        }

        const hidden = cfg.hidden_size;
        const vocab = cfg.vocab_size;
        const embed_weight = try loadDenseF32Exact(
            allocator,
            &sf,
            model_slots.embedding orelse return error.MissingTensor,
            &.{ vocab, hidden },
        );
        errdefer allocator.free(embed_weight);
        var lm_head_weight: ?[]f32 = null;
        if (model_slots.lm_head) |lm_name| {
            lm_head_weight = try loadDenseF32Exact(allocator, &sf, lm_name, &.{ vocab, hidden });
        } else if (!cfg.tie_word_embeddings) {
            return error.MissingTensor;
        }
        errdefer if (lm_head_weight) |lm| allocator.free(lm);
        const final_norm = try loadDenseF32Exact(
            allocator,
            &sf,
            model_slots.final_norm orelse return error.MissingTensor,
            &.{hidden},
        );
        errdefer allocator.free(final_norm);

        const mhc = try allocator.alloc(LayerMhc, cfg.num_hidden_layers);
        var mhc_built: usize = 0;
        errdefer {
            for (0..mhc_built) |i| mhc[i].deinit();
            allocator.free(mhc);
        }
        const mix_hc = cfg.mixHc();
        const hc_dim = cfg.hcDim();
        for (0..cfg.num_hidden_layers) |li| {
            mhc[li] = try loadLayerMhc(allocator, &sf, &slots[li], mix_hc, hc_dim);
            mhc_built = li + 1;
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
            .frozen_qad = frozen_qad,
            .cb3_source = cb3_source,
            .embed_weight = embed_weight,
            .lm_head_weight = lm_head_weight,
            .final_norm = final_norm,
            .mhc = mhc,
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
        deinitFrozenQadMap(self.allocator, &self.frozen_qad);
        self.cb3_source.deinit();
        for (self.mhc) |*m| m.deinit();
        self.allocator.free(self.mhc);
        self.allocator.free(self.final_norm);
        if (self.lm_head_weight) |lm| self.allocator.free(lm);
        self.allocator.free(self.embed_weight);
        self.sf.deinit();
        self.cfg.deinit();
        self.allocator.free(self.config_bytes);
        self.* = undefined;
    }

    const SeamGates = struct {
        post_mix: []f32,
        comb_mix: []f32,
        pre_mix: []f32,

        fn deinit(self: *SeamGates, allocator: Allocator) void {
            allocator.free(self.post_mix);
            allocator.free(self.comb_mix);
            allocator.free(self.pre_mix);
            self.* = undefined;
        }
    };

    pub fn sigmoidF64(x: f64) f64 {
        if (x >= 0.0) return 1.0 / (1.0 + @exp(-x));
        const e = @exp(x);
        return e / (1.0 + e);
    }

    pub fn sinkhornForward(
        comb_logits: []const f64,
        out: []f64,
        hc: usize,
        iters: usize,
        eps: f64,
        sums: []f64,
    ) void {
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
        for (0..hc) |c| {
            var s: f64 = 0.0;
            for (0..hc) |r| s += out[r * hc + c];
            sums[c] = s + eps;
        }
        for (0..hc) |r| {
            for (0..hc) |c| out[r * hc + c] /= sums[c];
        }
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

    /// Compute the per-token pre/post/comb mHC gates for one seam without
    /// keeping a backward cache or materializing the collapsed input.
    fn computeSeamGates(
        self: *const Model,
        allocator: Allocator,
        residual: []const f32,
        fn_mat: []const f32,
        hc_scale: []const f32,
        hc_base: []const f32,
        tokens: usize,
    ) !SeamGates {
        const cfg = &self.cfg;
        const T = tokens;
        const hc = cfg.hc_mult;
        const H = cfg.hidden_size;
        if (T == 0 or hc == 0 or H == 0) return error.InvalidShape;
        const n = hc * H;
        const mix = 2 * hc + hc * hc;
        const mat = hc * hc;
        if (residual.len != T * n) return error.InvalidShape;
        if (fn_mat.len != mix * n) return error.InvalidShape;
        if (hc_scale.len != 3 or hc_base.len != mix) return error.InvalidShape;

        const post_mix = try allocator.alloc(f32, T * hc);
        errdefer allocator.free(post_mix);
        const comb_mix = try allocator.alloc(f32, T * mat);
        errdefer allocator.free(comb_mix);
        const pre_mix = try allocator.alloc(f32, T * hc);
        errdefer allocator.free(pre_mix);
        const mixes = try allocator.alloc(f64, mix);
        defer allocator.free(mixes);
        const comb_logits = try allocator.alloc(f64, mat);
        defer allocator.free(comb_logits);
        const comb_scratch = try allocator.alloc(f64, mat);
        defer allocator.free(comb_scratch);
        const sums = try allocator.alloc(f64, hc);
        defer allocator.free(sums);

        const eps_f: f64 = @floatCast(cfg.hc_eps);
        const n_f: f64 = @floatFromInt(n);
        const rms_eps: f64 = @floatCast(cfg.rms_norm_eps);
        const pre_eps: f64 = @floatCast(cfg.hc_eps);
        const post_mult: f64 = @floatCast(cfg.hc_post_alpha);
        const s0: f64 = @floatCast(hc_scale[0]);
        const s1: f64 = @floatCast(hc_scale[1]);
        const s2: f64 = @floatCast(hc_scale[2]);

        for (0..T) |t| {
            const x = residual[t * n ..][0..n];
            var sq: f64 = 0.0;
            for (x) |v| {
                const vf: f64 = @floatCast(v);
                sq += vf * vf;
            }
            const inv_rms = 1.0 / @sqrt(sq / n_f + rms_eps);
            for (0..mix) |m| {
                const frow = fn_mat[m * n ..][0..n];
                var dot: f64 = 0.0;
                for (x, frow) |xv, fv| dot += @as(f64, @floatCast(xv)) * @as(f64, @floatCast(fv));
                const scale_g = if (m < hc) s0 else if (m < 2 * hc) s1 else s2;
                mixes[m] = dot * inv_rms * scale_g + @as(f64, @floatCast(hc_base[m]));
            }
            for (0..hc) |h| {
                pre_mix[t * hc + h] = @floatCast(Model.sigmoidF64(mixes[h]) + pre_eps);
                post_mix[t * hc + h] = @floatCast(Model.sigmoidF64(mixes[hc + h]) * post_mult);
            }
            for (0..mat) |idx| comb_logits[idx] = mixes[2 * hc + idx];
            Model.sinkhornForward(
                comb_logits,
                comb_scratch,
                hc,
                cfg.hc_sinkhorn_iters,
                eps_f,
                sums,
            );
            for (0..mat) |idx| comb_mix[t * mat + idx] = @floatCast(comb_scratch[idx]);
        }
        return .{ .post_mix = post_mix, .comb_mix = comb_mix, .pre_mix = pre_mix };
    }

    pub fn collapseStreams(
        allocator: Allocator,
        residual: []const f32,
        pre_mix: ?[]const f32,
        tokens: usize,
        hc: usize,
        hidden: usize,
    ) ![]f32 {
        if (tokens == 0 or hc == 0 or hidden == 0) return error.InvalidShape;
        if (residual.len != tokens * hc * hidden) return error.InvalidShape;
        const out = try allocator.alloc(f32, tokens * hidden);
        errdefer allocator.free(out);
        if (pre_mix) |pm| {
            if (pm.len != tokens * hc) return error.InvalidShape;
            const Ctx = struct {
                residual: []const f32,
                pm: []const f32,
                out: []f32,
                hc: usize,
                hidden: usize,
                fn run(c: @This(), t0: usize, t1: usize) void {
                    const dim_h = c.hidden;
                    const n_hc = c.hc;
                    for (t0..t1) |t| {
                        const pm_t = c.pm[t * n_hc ..][0..n_hc];
                        const res_t = c.residual[t * n_hc * dim_h ..][0 .. n_hc * dim_h];
                        const out_t = c.out[t * dim_h ..][0..dim_h];
                        var d: usize = 0;
                        while (d + 4 <= dim_h) : (d += 4) {
                            var acc: @Vector(4, f64) = @splat(0.0);
                            for (0..n_hc) |h| {
                                const w: @Vector(4, f64) = @splat(@floatCast(pm_t[h]));
                                const rv: @Vector(4, f64) = @floatCast(@as(@Vector(4, f32), res_t[h * dim_h + d ..][0..4].*));
                                acc = @mulAdd(@Vector(4, f64), w, rv, acc);
                            }
                            out_t[d..][0..4].* = @as(@Vector(4, f32), @floatCast(acc));
                        }
                        while (d < dim_h) : (d += 1) {
                            var acc: f64 = 0.0;
                            for (0..n_hc) |h| {
                                acc += @as(f64, pm_t[h]) * @as(f64, res_t[h * dim_h + d]);
                            }
                            out_t[d] = @floatCast(acc);
                        }
                    }
                }
            };
            qad.runParallelRows(
                tokens,
                tokens * hc * hidden,
                Ctx{ .residual = residual, .pm = pm, .out = out, .hc = hc, .hidden = hidden },
                Ctx.run,
            );
        } else {
            // Delayed mHC: the first sublayer input is residual stream 0.
            for (0..tokens) |t| {
                @memcpy(
                    out[t * hidden ..][0..hidden],
                    residual[(t * hc) * hidden ..][0..hidden],
                );
            }
        }
        return out;
    }

    fn postStreams(
        allocator: Allocator,
        x: []const f32,
        residual: []const f32,
        post_mix: []const f32,
        comb_mix: []const f32,
        tokens: usize,
        hc: usize,
        hidden: usize,
    ) ![]f32 {
        if (tokens == 0 or hc == 0 or hidden == 0) return error.InvalidShape;
        if (x.len != tokens * hidden) return error.InvalidShape;
        if (residual.len != tokens * hc * hidden) return error.InvalidShape;
        if (post_mix.len != tokens * hc) return error.InvalidShape;
        if (comb_mix.len != tokens * hc * hc) return error.InvalidShape;
        const out = try allocator.alloc(f32, tokens * hc * hidden);
        errdefer allocator.free(out);
        for (0..tokens) |t| {
            for (0..hc) |j| {
                const post_v: f64 = @floatCast(post_mix[t * hc + j]);
                for (0..hidden) |d| {
                    var acc: f64 = post_v * @as(f64, x[t * hidden + d]);
                    for (0..hc) |i| {
                        acc += @as(f64, comb_mix[(t * hc + i) * hc + j]) *
                            @as(f64, residual[(t * hc + i) * hidden + d]);
                    }
                    out[(t * hc + j) * hidden + d] = @floatCast(acc);
                }
            }
        }
        return out;
    }

    fn rmsNormRows(
        allocator: Allocator,
        x: []const f32,
        weight: []const f32,
        tokens: usize,
        hidden: usize,
        eps: f32,
    ) ![]f32 {
        if (tokens == 0 or hidden == 0 or x.len != tokens * hidden or weight.len != hidden) {
            return error.InvalidShape;
        }
        const out = try allocator.alloc(f32, tokens * hidden);
        errdefer allocator.free(out);
        const hidden_f: f64 = @floatFromInt(hidden);
        const eps_f: f64 = @floatCast(eps);
        for (0..tokens) |t| {
            const row = x[t * hidden ..][0..hidden];
            var sq: f64 = 0.0;
            for (row) |v| {
                const vf: f64 = @floatCast(v);
                sq += vf * vf;
            }
            const inv = 1.0 / @sqrt(sq / hidden_f + eps_f);
            for (0..hidden) |d| {
                out[t * hidden + d] = @floatCast(@as(f64, row[d]) * inv * @as(f64, weight[d]));
            }
        }
        return out;
    }

    fn forwardAttentionSublayerShared(
        layer: *const ds_layer.Layer,
        allocator: Allocator,
        x: []const f32,
        tokens: usize,
        shared_in: ?ds_layer.SharedAttnWindowIn,
        shared_out: ?*ds_layer.SharedAttnWindowOut,
    ) ![]f32 {
        return layer.forwardAttentionNoGradShared(allocator, x, tokens, shared_in, shared_out);
    }

    fn layerNeedsSharedIn(cfg: ds_layer.Config) bool {
        return cfg.usesSparseMla() and cfg.compress_ratio > 0 and
            (!cfg.is_kv_source or (cfg.indexer_topk > 0 and !cfg.is_index_source));
    }

    fn layerProducesSharedOut(cfg: ds_layer.Config) bool {
        return cfg.usesSparseMla() and cfg.compress_ratio > 0 and
            (cfg.is_kv_source or (cfg.indexer_topk > 0 and cfg.is_index_source));
    }

    fn applySharedWindowOutUpdate(
        state: *ds_layer.SharedAttnWindowOut,
        out_from_layer: *ds_layer.SharedAttnWindowOut,
        cfg: ds_layer.Config,
    ) void {
        const a = state.allocator;
        if (cfg.is_kv_source) {
            if (state.compress_kv) |old| a.free(old);
            state.compress_kv = out_from_layer.compress_kv;
            out_from_layer.compress_kv = null;
            state.compress_groups = out_from_layer.compress_groups;
            if (state.index_k) |old| a.free(old);
            state.index_k = out_from_layer.index_k;
            out_from_layer.index_k = null;
        }
        if (cfg.is_index_source) {
            if (state.topk_idxs) |old| a.free(old);
            state.topk_idxs = out_from_layer.topk_idxs;
            out_from_layer.topk_idxs = null;
        }
        out_from_layer.deinit();
    }

    fn forwardFfnSublayer(
        layer: *const ds_layer.Layer,
        allocator: Allocator,
        x: []const f32,
        tokens: usize,
    ) ![]f32 {
        return layer.forwardFfnNoGrad(allocator, x, tokens);
    }

    /// Run the decoder stack over owned HC residual streams `[T, hc, H]`.
    /// Applies delayed mHC at the attention and FFN seams separately, then
    /// collapses the final stream with the last FFN pre-mix and applies the
    /// final RMSNorm.
    fn forwardOwnedStreams(
        self: *const Model,
        allocator: Allocator,
        residual_owned: []f32,
        tokens: usize,
    ) ![]f32 {
        const H = self.cfg.hidden_size;
        const hc = self.cfg.hc_mult;
        if (tokens == 0 or residual_owned.len != tokens * hc * H) return error.InvalidShape;
        var residual = residual_owned;
        var prev_pre: ?[]f32 = null;
        var shared_state = ds_layer.SharedAttnWindowOut{ .allocator = allocator };
        errdefer {
            allocator.free(residual);
            if (prev_pre) |p| allocator.free(p);
        }
        defer shared_state.deinit();

        for (0..self.layers.len) |li| {
            const layer = &self.layers[li];
            const mhc = &self.mhc[li];

            // Attention seam: gates come from the current residual; the
            // sublayer input uses the previous seam's pre-mix (or stream 0).
            {
                var gates = try self.computeSeamGates(
                    allocator,
                    residual,
                    mhc.attn_fn,
                    mhc.attn_scale,
                    mhc.attn_base,
                    tokens,
                );
                defer gates.deinit(allocator);
                const layer_in = try collapseStreams(allocator, residual, prev_pre, tokens, hc, H);
                defer allocator.free(layer_in);
                const sin: ?ds_layer.SharedAttnWindowIn = if (layerNeedsSharedIn(layer.cfg)) .{
                    .compress_kv = shared_state.compress_kv,
                    .compress_groups = shared_state.compress_groups,
                    .index_k = shared_state.index_k,
                    .topk_idxs = shared_state.topk_idxs,
                } else null;
                var sout = ds_layer.SharedAttnWindowOut{ .allocator = allocator };
                errdefer sout.deinit();
                const produce = layerProducesSharedOut(layer.cfg);
                const attn_delta = try forwardAttentionSublayerShared(
                    layer,
                    allocator,
                    layer_in,
                    tokens,
                    sin,
                    if (produce) &sout else null,
                );
                defer allocator.free(attn_delta);
                if (produce) applySharedWindowOutUpdate(&shared_state, &sout, layer.cfg);
                const next_res = try postStreams(
                    allocator,
                    attn_delta,
                    residual,
                    gates.post_mix,
                    gates.comb_mix,
                    tokens,
                    hc,
                    H,
                );
                allocator.free(residual);
                residual = next_res;
                const next_pre = try allocator.dupe(f32, gates.pre_mix);
                if (prev_pre) |p| allocator.free(p);
                prev_pre = next_pre;
            }

            // FFN seam.
            {
                var gates = try self.computeSeamGates(
                    allocator,
                    residual,
                    mhc.ffn_fn,
                    mhc.ffn_scale,
                    mhc.ffn_base,
                    tokens,
                );
                defer gates.deinit(allocator);
                const layer_in = try collapseStreams(allocator, residual, prev_pre, tokens, hc, H);
                defer allocator.free(layer_in);
                const ffn_delta = try forwardFfnSublayer(layer, allocator, layer_in, tokens);
                defer allocator.free(ffn_delta);
                const next_res = try postStreams(
                    allocator,
                    ffn_delta,
                    residual,
                    gates.post_mix,
                    gates.comb_mix,
                    tokens,
                    hc,
                    H,
                );
                allocator.free(residual);
                residual = next_res;
                const next_pre = try allocator.dupe(f32, gates.pre_mix);
                if (prev_pre) |p| allocator.free(p);
                prev_pre = next_pre;
            }
        }

        const hidden = try collapseStreams(allocator, residual, prev_pre, tokens, hc, H);
        errdefer allocator.free(hidden);
        allocator.free(residual);
        residual = &.{};
        if (prev_pre) |p| allocator.free(p);
        prev_pre = null;
        const normed = try Model.rmsNormRows(
            allocator,
            hidden,
            self.final_norm,
            tokens,
            H,
            self.cfg.rms_norm_eps,
        );
        allocator.free(hidden);
        return normed;
    }

    /// Capture variant of `forwardOwnedStreams`: identical math and final
    /// normalized output, plus each layer's attention-seam input hidden state.
    fn forwardOwnedStreamsCapture(
        self: *const Model,
        allocator: Allocator,
        residual_owned: []f32,
        tokens: usize,
    ) !ForwardCapture {
        const H = self.cfg.hidden_size;
        const hc = self.cfg.hc_mult;
        if (tokens == 0 or residual_owned.len != tokens * hc * H) return error.InvalidShape;
        var residual = residual_owned;
        var prev_pre: ?[]f32 = null;
        var shared_state = ds_layer.SharedAttnWindowOut{ .allocator = allocator };
        errdefer {
            allocator.free(residual);
            if (prev_pre) |p| allocator.free(p);
        }
        defer shared_state.deinit();

        const layer_inputs = try allocator.alloc([]f32, self.layers.len);
        var captured: usize = 0;
        errdefer {
            for (layer_inputs[0..captured]) |buf| allocator.free(buf);
            allocator.free(layer_inputs);
        }

        for (0..self.layers.len) |li| {
            const layer = &self.layers[li];
            const mhc = &self.mhc[li];

            // Attention seam: gates come from the current residual; the
            // sublayer input uses the previous seam's pre-mix (or stream 0).
            {
                var gates = try self.computeSeamGates(
                    allocator,
                    residual,
                    mhc.attn_fn,
                    mhc.attn_scale,
                    mhc.attn_base,
                    tokens,
                );
                defer gates.deinit(allocator);
                const layer_in = try collapseStreams(allocator, residual, prev_pre, tokens, hc, H);
                layer_inputs[li] = layer_in;
                captured = li + 1;
                const sin: ?ds_layer.SharedAttnWindowIn = if (layerNeedsSharedIn(layer.cfg)) .{
                    .compress_kv = shared_state.compress_kv,
                    .compress_groups = shared_state.compress_groups,
                    .index_k = shared_state.index_k,
                    .topk_idxs = shared_state.topk_idxs,
                } else null;
                var sout = ds_layer.SharedAttnWindowOut{ .allocator = allocator };
                errdefer sout.deinit();
                const produce = layerProducesSharedOut(layer.cfg);
                const attn_delta = try forwardAttentionSublayerShared(
                    layer,
                    allocator,
                    layer_in,
                    tokens,
                    sin,
                    if (produce) &sout else null,
                );
                defer allocator.free(attn_delta);
                if (produce) applySharedWindowOutUpdate(&shared_state, &sout, layer.cfg);
                const next_res = try postStreams(
                    allocator,
                    attn_delta,
                    residual,
                    gates.post_mix,
                    gates.comb_mix,
                    tokens,
                    hc,
                    H,
                );
                allocator.free(residual);
                residual = next_res;
                const next_pre = try allocator.dupe(f32, gates.pre_mix);
                if (prev_pre) |p| allocator.free(p);
                prev_pre = next_pre;
            }

            // FFN seam.
            {
                var gates = try self.computeSeamGates(
                    allocator,
                    residual,
                    mhc.ffn_fn,
                    mhc.ffn_scale,
                    mhc.ffn_base,
                    tokens,
                );
                defer gates.deinit(allocator);
                const layer_in = try collapseStreams(allocator, residual, prev_pre, tokens, hc, H);
                defer allocator.free(layer_in);
                const ffn_delta = try forwardFfnSublayer(layer, allocator, layer_in, tokens);
                defer allocator.free(ffn_delta);
                const next_res = try postStreams(
                    allocator,
                    ffn_delta,
                    residual,
                    gates.post_mix,
                    gates.comb_mix,
                    tokens,
                    hc,
                    H,
                );
                allocator.free(residual);
                residual = next_res;
                const next_pre = try allocator.dupe(f32, gates.pre_mix);
                if (prev_pre) |p| allocator.free(p);
                prev_pre = next_pre;
            }
        }

        const hidden = try collapseStreams(allocator, residual, prev_pre, tokens, hc, H);
        errdefer allocator.free(hidden);
        allocator.free(residual);
        residual = &.{};
        if (prev_pre) |p| allocator.free(p);
        prev_pre = null;
        const normed = try Model.rmsNormRows(
            allocator,
            hidden,
            self.final_norm,
            tokens,
            H,
            self.cfg.rms_norm_eps,
        );
        allocator.free(hidden);
        return .{
            .allocator = allocator,
            .layer_inputs = layer_inputs,
            .final_hidden = normed,
        };
    }

    /// Embed token ids into `[tokens, hidden_size]`.
    pub fn embedTokens(self: *const Model, allocator: Allocator, token_ids: []const u32) ![]f32 {
        if (token_ids.len == 0) return error.InvalidShape;
        const H = self.cfg.hidden_size;
        const out = try allocator.alloc(f32, token_ids.len * H);
        errdefer allocator.free(out);
        for (token_ids, 0..) |id, t| {
            if (id >= self.cfg.vocab_size) return error.TokenIdOutOfRange;
            @memcpy(
                out[t * H ..][0..H],
                self.embed_weight[@as(usize, id) * H ..][0..H],
            );
        }
        return out;
    }

    /// Apply the final RMSNorm to hidden states `[tokens, hidden_size]`.
    pub fn applyFinalNorm(
        self: *const Model,
        allocator: Allocator,
        hidden: []const f32,
        tokens: usize,
    ) ![]f32 {
        return Model.rmsNormRows(
            allocator,
            hidden,
            self.final_norm,
            tokens,
            self.cfg.hidden_size,
            self.cfg.rms_norm_eps,
        );
    }

    /// Project normalized hidden states through the LM head -> logits
    /// `[tokens, vocab_size]`. Tied checkpoints reuse the embedding matrix.
    pub fn lmHeadLogits(
        self: *const Model,
        allocator: Allocator,
        hidden: []const f32,
        tokens: usize,
    ) ![]f32 {
        const H = self.cfg.hidden_size;
        const V = self.cfg.vocab_size;
        if (tokens == 0 or hidden.len != tokens * H) return error.InvalidShape;
        const weight = self.lm_head_weight orelse self.embed_weight;
        const out = try allocator.alloc(f32, tokens * V);
        errdefer allocator.free(out);
        for (0..tokens) |t| {
            const row = hidden[t * H ..][0..H];
            for (0..V) |v| {
                const wrow = weight[v * H ..][0..H];
                var acc: f64 = 0.0;
                for (row, wrow) |a, b| acc += @as(f64, a) * @as(f64, b);
                out[t * V + v] = @floatCast(acc);
            }
        }
        return out;
    }

    /// RoPE/YaRN scaling for one decoder layer (plain SWA vs compressed KV).
    pub fn ropeScalingForLayer(
        self: *const Model,
        layer_index: usize,
    ) !ds_ops.RopeScaling {
        if (layer_index >= self.cfg.num_hidden_layers) return error.LayerIndexOutOfRange;
        const p = self.cfg.ropeParams(layer_index);
        return .{
            .theta = p.theta,
            .factor = p.factor,
            .beta_fast = p.beta_fast,
            .beta_slow = p.beta_slow,
            .original_max_position_embeddings = p.original_max_position_embeddings,
            .magnitude = p.magnitude,
        };
    }

    /// Build `RopeOptions` for a layer's YaRN/rotary configuration.
    pub fn ropeOptionsForLayer(
        self: *const Model,
        layer_index: usize,
        n_heads: usize,
        head_dim: usize,
        rope_dim: usize,
        positions: []const u32,
        inverse: bool,
    ) !ds_ops.RopeOptions {
        return .{
            .n_heads = n_heads,
            .head_dim = head_dim,
            .rope_dim = rope_dim,
            .positions = positions,
            .inverse = inverse,
            .scaling = try self.ropeScalingForLayer(layer_index),
        };
    }

    /// Apply a layer's YaRN rotary embedding to `x` `[T, n_heads, head_dim]`
    /// (interleaved partial RoPE over the trailing `rope_dim`).
    pub fn applyLayerRotary(
        self: *const Model,
        allocator: Allocator,
        layer_index: usize,
        x: []const f32,
        n_heads: usize,
        head_dim: usize,
        rope_dim: usize,
        positions: []const u32,
        inverse: bool,
    ) !ds_ops.RopeForward {
        const opts = try self.ropeOptionsForLayer(
            layer_index,
            n_heads,
            head_dim,
            rope_dim,
            positions,
            inverse,
        );
        return ds_ops.ropeForward(allocator, x, opts);
    }

    /// Full model forward over hidden states `[tokens, hidden_size]`:
    /// expands into HC streams, runs every decoder layer with mHC seams,
    /// collapses and applies the final RMSNorm.
    pub fn forward(self: *const Model, allocator: Allocator, x: []const f32, tokens: usize) ![]f32 {
        const H = self.cfg.hidden_size;
        const hc = self.cfg.hc_mult;
        if (tokens == 0 or x.len != tokens * H) return error.InvalidShape;
        const streams = try allocator.alloc(f32, tokens * hc * H);
        errdefer allocator.free(streams);
        for (0..tokens) |t| {
            for (0..hc) |h| {
                @memcpy(
                    streams[(t * hc + h) * H ..][0..H],
                    x[t * H ..][0..H],
                );
            }
        }
        return Model.forwardOwnedStreams(self, allocator, streams, tokens);
    }

    /// Full model forward from token ids (positions `0..tokens-1`), returning
    /// the normalized final hidden states `[tokens, hidden_size]`.
    pub fn forwardTokens(
        self: *const Model,
        allocator: Allocator,
        token_ids: []const u32,
    ) ![]f32 {
        if (token_ids.len == 0) return error.InvalidShape;
        const H = self.cfg.hidden_size;
        const hc = self.cfg.hc_mult;
        const streams = try allocator.alloc(f32, token_ids.len * hc * H);
        errdefer allocator.free(streams);
        for (token_ids, 0..) |id, t| {
            if (id >= self.cfg.vocab_size) return error.TokenIdOutOfRange;
            const row = self.embed_weight[@as(usize, id) * H ..][0..H];
            for (0..hc) |h| @memcpy(streams[(t * hc + h) * H ..][0..H], row);
        }
        return Model.forwardOwnedStreams(self, allocator, streams, token_ids.len);
    }

    /// Full model forward with explicit token positions. The layer
    /// implementation uses a contiguous RoPE position range, so positions
    /// must be `start..start+tokens`; non-contiguous schedules error
    /// explicitly instead of silently using wrong rotary phases.
    pub fn forwardTokensAt(
        self: *const Model,
        allocator: Allocator,
        token_ids: []const u32,
        positions: []const u32,
    ) ![]f32 {
        if (token_ids.len != positions.len or token_ids.len == 0) return error.InvalidShape;
        for (positions, 0..) |p, i| {
            const expect = positions[0] + @as(u32, @intCast(i));
            if (p != expect) return error.UnsupportedRotaryPositions;
        }
        if (positions[0] == 0) return self.forwardTokens(allocator, token_ids);
        const saved = try allocator.alloc(u32, self.layers.len);
        defer allocator.free(saved);
        for (self.layers, 0..) |*layer, i| {
            saved[i] = layer.cfg.position_offset;
            layer.cfg.position_offset = positions[0];
        }
        defer {
            for (self.layers, 0..) |*layer, i| layer.cfg.position_offset = saved[i];
        }
        return self.forwardTokens(allocator, token_ids);
    }

    /// Full token forward that captures each decoder layer's attention-seam
    /// input hidden states alongside the final normalized hidden states.
    /// Mirrors `forwardTokens` exactly (positions start at 0).
    pub fn forwardTokensCapture(
        self: *const Model,
        allocator: Allocator,
        token_ids: []const u32,
    ) !ForwardCapture {
        if (token_ids.len == 0) return error.InvalidShape;
        const H = self.cfg.hidden_size;
        const hc = self.cfg.hc_mult;
        const streams = try allocator.alloc(f32, token_ids.len * hc * H);
        errdefer allocator.free(streams);
        for (token_ids, 0..) |id, t| {
            if (id >= self.cfg.vocab_size) return error.TokenIdOutOfRange;
            const row = self.embed_weight[@as(usize, id) * H ..][0..H];
            for (0..hc) |h| @memcpy(streams[(t * hc + h) * H ..][0..H], row);
        }
        return self.forwardOwnedStreamsCapture(allocator, streams, token_ids.len);
    }

    /// Full model forward from token ids through the LM head -> logits
    /// `[tokens, vocab_size]`.
    pub fn forwardLogits(
        self: *const Model,
        allocator: Allocator,
        token_ids: []const u32,
    ) ![]f32 {
        const hidden = try self.forwardTokens(allocator, token_ids);
        defer allocator.free(hidden);
        return self.lmHeadLogits(allocator, hidden, token_ids.len);
    }

    pub fn forwardLogitsAt(
        self: *const Model,
        allocator: Allocator,
        token_ids: []const u32,
        positions: []const u32,
    ) ![]f32 {
        const hidden = try self.forwardTokensAt(allocator, token_ids, positions);
        defer allocator.free(hidden);
        return self.lmHeadLogits(allocator, hidden, token_ids.len);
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
            if (layer.batched.isUnbatched()) {
                try layer.batched.materializeEffectiveWeights();
                defer layer.batched.releaseEffectiveWeights();
            }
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
        const selection = layerParamSelection(layer);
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
                param_prefix: []const u8,
                select_prefix: []const u8,
                qm: *qad.QadLinear,
                pg: anytype,
                expose_cb3: bool,
                freeze_attn_norms: bool,
            ) !void {
                var b: [256]u8 = undefined;
                var sb: [160]u8 = undefined;
                const module_plain8 = qadLinearAllPlain8(qm);
                const scale_name = try std.fmt.bufPrint(&b, "{s}.scale_mult", .{param_prefix});
                const scale_sel = try std.fmt.bufPrint(&sb, "{s}.scale_mult", .{select_prefix});
                if (layerwise.selectParamGroup(scale_sel, 1, module_plain8, freeze_attn_norms)) |group| {
                    try appendNamedParam(alloc, list, scale_name, group, qm.scale_mult, pg.scale_mult, qad.QAD_SCALE_MIN, qad.QAD_SCALE_MAX, null, null);
                }
                if (!expose_cb3) return;
                if (qm.idx6_u8 == null or qm.cb3_a_pos == null or qm.cb3_b_pos == null or
                    qm.a_lo == null or qm.a_hi == null or qm.b_lo == null or qm.b_hi == null)
                {
                    return;
                }
                const a_name = try std.fmt.bufPrint(&b, "{s}.cb3_a_pos", .{param_prefix});
                const a_sel = try std.fmt.bufPrint(&sb, "{s}.cb3_a_pos", .{select_prefix});
                if (layerwise.selectParamGroup(a_sel, 1, false, freeze_attn_norms) != .lut) return;
                const a_ptr: *[4]f32 = &qm.cb3_a_pos.?;
                const a_lo_ptr: *[4]f32 = &qm.a_lo.?;
                const a_hi_ptr: *[4]f32 = &qm.a_hi.?;
                const grad_a: *[4]f32 = &pg.cb3_a;
                try appendNamedParam(alloc, list, a_name, .lut, a_ptr[0..], grad_a[0..], null, null, a_lo_ptr[0..], a_hi_ptr[0..]);

                const b_name = try std.fmt.bufPrint(&b, "{s}.cb3_b_pos", .{param_prefix});
                const b_sel = try std.fmt.bufPrint(&sb, "{s}.cb3_b_pos", .{select_prefix});
                if (layerwise.selectParamGroup(b_sel, 1, false, freeze_attn_norms) != .lut) return;
                const b_ptr: *[4]f32 = &qm.cb3_b_pos.?;
                const b_lo_ptr: *[4]f32 = &qm.b_lo.?;
                const b_hi_ptr: *[4]f32 = &qm.b_hi.?;
                const grad_b: *[4]f32 = &pg.cb3_b;
                try appendNamedParam(alloc, list, b_name, .lut, b_ptr[0..], grad_b[0..], null, null, b_lo_ptr[0..], b_hi_ptr[0..]);
            }
        }.call;

        {
            const prefix = try std.fmt.bufPrint(&nbuf, "layer.{d}.q_a", .{layer_index});
            try maybeAppendLinear(allocator, &params_list, prefix, "self_attn.q_a", &layer.q_a, &grads.q_a, self.cb3_source.contains(&layer.q_a), selection.freeze_attn_norms);
        }
        {
            const prefix = try std.fmt.bufPrint(&nbuf, "layer.{d}.q_b", .{layer_index});
            try maybeAppendLinear(allocator, &params_list, prefix, "self_attn.q_b", &layer.q_b, &grads.q_b, self.cb3_source.contains(&layer.q_b), selection.freeze_attn_norms);
        }
        {
            const prefix = try std.fmt.bufPrint(&nbuf, "layer.{d}.kv_a", .{layer_index});
            try maybeAppendLinear(allocator, &params_list, prefix, "self_attn.kv_a", &layer.kv_a, &grads.kv_a, self.cb3_source.contains(&layer.kv_a), selection.freeze_attn_norms);
        }
        if (layer.kv_b.rows > 0) {
            const prefix = try std.fmt.bufPrint(&nbuf, "layer.{d}.kv_b", .{layer_index});
            try maybeAppendLinear(allocator, &params_list, prefix, "self_attn.kv_b", &layer.kv_b, &grads.kv_b, self.cb3_source.contains(&layer.kv_b), selection.freeze_attn_norms);
        }
        {
            const prefix = try std.fmt.bufPrint(&nbuf, "layer.{d}.o_b", .{layer_index});
            try maybeAppendLinear(allocator, &params_list, prefix, "self_attn.o_b", &layer.o_b, &grads.o_b, self.cb3_source.contains(&layer.o_b), selection.freeze_attn_norms);
        }
        for (layer.o_a, 0..) |*qm, g| {
            const prefix = try std.fmt.bufPrint(&nbuf, "layer.{d}.o_a.{d}", .{ layer_index, g });
            try maybeAppendLinear(allocator, &params_list, prefix, "self_attn.o_a", qm, &grads.o_a[g], self.cb3_source.contains(qm), selection.freeze_attn_norms);
        }
        {
            const prefix = try std.fmt.bufPrint(&nbuf, "layer.{d}.shared_gate", .{layer_index});
            try maybeAppendLinear(allocator, &params_list, prefix, "mlp.shared_gate", &layer.shared_gate, &grads.shared_gate, self.cb3_source.contains(&layer.shared_gate), selection.freeze_attn_norms);
        }
        {
            const prefix = try std.fmt.bufPrint(&nbuf, "layer.{d}.shared_up", .{layer_index});
            try maybeAppendLinear(allocator, &params_list, prefix, "mlp.shared_up", &layer.shared_up, &grads.shared_up, self.cb3_source.contains(&layer.shared_up), selection.freeze_attn_norms);
        }
        {
            const prefix = try std.fmt.bufPrint(&nbuf, "layer.{d}.shared_down", .{layer_index});
            try maybeAppendLinear(allocator, &params_list, prefix, "mlp.shared_down", &layer.shared_down, &grads.shared_down, self.cb3_source.contains(&layer.shared_down), selection.freeze_attn_norms);
        }
        if (layerwise.selectParamGroup("mlp.experts.scale_mult_gu", 1, layer.batched.all_plain8_gu, selection.freeze_attn_norms)) |group| {
            const prefix = try std.fmt.bufPrint(&nbuf, "layer.{d}.experts.scale_mult_gu", .{layer_index});
            try appendNamedParam(allocator, &params_list, prefix, group, layer.batched.scale_mult_gu, grads.expert_scale_mult_gu, qad.QAD_SCALE_MIN, qad.QAD_SCALE_MAX, null, null);
        }
        if (layerwise.selectParamGroup("mlp.experts.scale_mult_dn", 1, layer.batched.all_plain8_dn, selection.freeze_attn_norms)) |group| {
            const prefix = try std.fmt.bufPrint(&nbuf, "layer.{d}.experts.scale_mult_dn", .{layer_index});
            try appendNamedParam(allocator, &params_list, prefix, group, layer.batched.scale_mult_dn, grads.expert_scale_mult_dn, qad.QAD_SCALE_MIN, qad.QAD_SCALE_MAX, null, null);
        }
        if (layer.batched.isUnbatched()) {
            const cb3_a_buf = layer.batched.cb3_grad_a orelse return error.MissingCb3GradBuffer;
            const cb3_b_buf = layer.batched.cb3_grad_b orelse return error.MissingCb3GradBuffer;
            for (layer.batched.child_projs, 0..) |ex, e| {
                const projs = [_]struct { suffix: []const u8, qm: *qad.QadLinear, which: usize }{
                    .{ .suffix = "gate", .qm = ex.gate, .which = 0 },
                    .{ .suffix = "up", .qm = ex.up, .which = 1 },
                    .{ .suffix = "down", .qm = ex.down, .which = 2 },
                };
                for (projs) |pj| {
                    const qm = pj.qm;
                    if (!self.cb3_source.contains(qm)) continue;
                    if (qm.idx6_u8 == null or qm.cb3_a_pos == null or qm.cb3_b_pos == null or
                        qm.a_lo == null or qm.a_hi == null or qm.b_lo == null or qm.b_hi == null)
                    {
                        continue;
                    }
                    const base = (e * 3 + pj.which) * 4;
                    var a_name_buf: [256]u8 = undefined;
                    var a_sel_buf: [256]u8 = undefined;
                    const a_name = try std.fmt.bufPrint(&a_name_buf, "layer.{d}.experts.{d}.{s}.cb3_a_pos", .{ layer_index, e, pj.suffix });
                    const a_sel = try std.fmt.bufPrint(&a_sel_buf, "mlp.experts.{d}.{s}.cb3_a_pos", .{ e, pj.suffix });
                    if (layerwise.selectParamGroup(a_sel, 1, false, selection.freeze_attn_norms) != .lut) continue;
                    const a_ptr: *[4]f32 = &qm.cb3_a_pos.?;
                    const a_lo_ptr: *[4]f32 = &qm.a_lo.?;
                    const a_hi_ptr: *[4]f32 = &qm.a_hi.?;
                    const grad_a: *[4]f32 = @ptrCast(&cb3_a_buf[base]);
                    try appendNamedParam(allocator, &params_list, a_name, .lut, a_ptr[0..], grad_a[0..], null, null, a_lo_ptr[0..], a_hi_ptr[0..]);

                    var b_name_buf: [256]u8 = undefined;
                    var b_sel_buf: [256]u8 = undefined;
                    const b_name = try std.fmt.bufPrint(&b_name_buf, "layer.{d}.experts.{d}.{s}.cb3_b_pos", .{ layer_index, e, pj.suffix });
                    const b_sel = try std.fmt.bufPrint(&b_sel_buf, "mlp.experts.{d}.{s}.cb3_b_pos", .{ e, pj.suffix });
                    if (layerwise.selectParamGroup(b_sel, 1, false, selection.freeze_attn_norms) != .lut) continue;
                    const b_ptr: *[4]f32 = &qm.cb3_b_pos.?;
                    const b_lo_ptr: *[4]f32 = &qm.b_lo.?;
                    const b_hi_ptr: *[4]f32 = &qm.b_hi.?;
                    const grad_b: *[4]f32 = @ptrCast(&cb3_b_buf[base]);
                    try appendNamedParam(allocator, &params_list, b_name, .lut, b_ptr[0..], grad_b[0..], null, null, b_lo_ptr[0..], b_hi_ptr[0..]);
                }
            }
        }

        const params = try params_list.toOwnedSlice(allocator);
        errdefer {
            for (params) |p| allocator.free(p.name);
            allocator.free(params);
        }

        var lw_cfg = options.layerwise;
        lw_cfg.layer_index = layer_index;
        var ql = QadLayer{
            .allocator = allocator,
            .model = self,
            .layer = &self.layers[layer_index],
            .layer_index = layer_index,
            .hidden = hidden,
            .tokens = tokens_per_sequence,
            .num_sequences = num_sequences,
            .inputs = inputs,
            .targets = targets,
            .grads = grads,
            .params = params,
            .layerwise_cfg = lw_cfg,
            .exported = false,
        };
        if (FrozenPrefixCache.canUseForBudget(ql.layer, selection, tokens_per_sequence, hidden, options.frozen_cache_max_bytes)) {
            ql.frozen_cache = try FrozenPrefixCache.initWithMaxBytes(allocator, &ql, options.frozen_cache_max_bytes);
        }
        return ql;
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
                const idx = self.export_map.get(base) orelse {
                    if (self.frozen_qad.contains(base)) {
                        try fields.append(arena, .{
                            .name = name,
                            .dtype = tm.dtype_name,
                            .shape = tm.shapeSlice(),
                            .data = self.sf.data(tm),
                        });
                        continue;
                    }
                    return error.MissingQadExportEntry;
                };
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
                const idx = self.export_map.get(base) orelse {
                    if (self.frozen_qad.contains(base)) {
                        try fields.append(arena, .{
                            .name = name,
                            .dtype = tm.dtype_name,
                            .shape = tm.shapeSlice(),
                            .data = self.sf.data(tm),
                        });
                        continue;
                    }
                    return error.MissingQadExportEntry;
                };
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
    if (sl.kv_b) |slot| {
        try appendExportEntry(allocator, list, layers, li, .kv_b, 0, slot);
    }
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

fn qadLinearAllPlain8(qm: *const qad.QadLinear) bool {
    if (qm.tile_code_id.len == 0) return false;
    for (qm.tile_code_id) |cid| {
        if (cid != hi2_v6.PLAIN8_CODE_ID) return false;
    }
    return true;
}

const LayerParamSelection = struct {
    attn_has_trainable: bool,
    freeze_attn_norms: bool,
};

/// Production-style wrapped-module scope and attention norm-freeze decision:
/// `streaming_v6.py` freezes attention-side norms when no attention projection
/// has a trainable (non-plain8) parameter.
fn layerParamSelection(layer: *const ds_layer.Layer) LayerParamSelection {
    var attn_has_trainable = false;
    const attn_modules = [_]struct { name: []const u8, qm: *const qad.QadLinear }{
        .{ .name = "self_attn.q_a", .qm = &layer.q_a },
        .{ .name = "self_attn.q_b", .qm = &layer.q_b },
        .{ .name = "self_attn.kv_a", .qm = &layer.kv_a },
        .{ .name = "self_attn.kv_b", .qm = &layer.kv_b },
        .{ .name = "self_attn.o_b", .qm = &layer.o_b },
    };
    for (attn_modules) |m| {
        // Sparse V4.1 omits dense-MLA kv_b; the zero-row placeholder is not
        // a trainable attention projection.
        if (m.qm.rows == 0) continue;
        if (layerwise.moduleHasTrainableAttention(m.name, qadLinearAllPlain8(m.qm))) {
            attn_has_trainable = true;
        }
    }
    for (layer.o_a) |*qm| {
        if (layerwise.moduleHasTrainableAttention("self_attn.o_a", qadLinearAllPlain8(qm))) {
            attn_has_trainable = true;
        }
    }
    return .{
        .attn_has_trainable = attn_has_trainable,
        .freeze_attn_norms = layerwise.attentionNormsFrozen(true, attn_has_trainable),
    };
}

// ---------------------------------------------------------------------------
// Layer-wise QAD driver binding
// ---------------------------------------------------------------------------

fn buildQadLayerParams(
    allocator: Allocator,
    layer: *ds_layer.Layer,
    layer_index: usize,
    grads: *ds_layer.LayerGrads,
    cb3_source: *const std.AutoHashMap(*const qad.QadLinear, void),
    selection: LayerParamSelection,
) ![]layerwise.Param {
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
            param_prefix: []const u8,
            select_prefix: []const u8,
            qm: *qad.QadLinear,
            pg: anytype,
            expose_cb3: bool,
            freeze_attn_norms: bool,
        ) !void {
            var b: [256]u8 = undefined;
            var sb: [160]u8 = undefined;
            const module_plain8 = qadLinearAllPlain8(qm);
            const scale_name = try std.fmt.bufPrint(&b, "{s}.scale_mult", .{param_prefix});
            const scale_sel = try std.fmt.bufPrint(&sb, "{s}.scale_mult", .{select_prefix});
            if (layerwise.selectParamGroup(scale_sel, 1, module_plain8, freeze_attn_norms)) |group| {
                try appendNamedParam(alloc, list, scale_name, group, qm.scale_mult, pg.scale_mult, qad.QAD_SCALE_MIN, qad.QAD_SCALE_MAX, null, null);
            }
            if (!expose_cb3) return;
            if (qm.idx6_u8 == null or qm.cb3_a_pos == null or qm.cb3_b_pos == null or
                qm.a_lo == null or qm.a_hi == null or qm.b_lo == null or qm.b_hi == null)
            {
                return;
            }
            const a_name = try std.fmt.bufPrint(&b, "{s}.cb3_a_pos", .{param_prefix});
            const a_sel = try std.fmt.bufPrint(&sb, "{s}.cb3_a_pos", .{select_prefix});
            if (layerwise.selectParamGroup(a_sel, 1, false, freeze_attn_norms) != .lut) return;
            const a_ptr: *[4]f32 = &qm.cb3_a_pos.?;
            const a_lo_ptr: *[4]f32 = &qm.a_lo.?;
            const a_hi_ptr: *[4]f32 = &qm.a_hi.?;
            const grad_a: *[4]f32 = &pg.cb3_a;
            try appendNamedParam(alloc, list, a_name, .lut, a_ptr[0..], grad_a[0..], null, null, a_lo_ptr[0..], a_hi_ptr[0..]);

            const b_name = try std.fmt.bufPrint(&b, "{s}.cb3_b_pos", .{param_prefix});
            const b_sel = try std.fmt.bufPrint(&sb, "{s}.cb3_b_pos", .{select_prefix});
            if (layerwise.selectParamGroup(b_sel, 1, false, freeze_attn_norms) != .lut) return;
            const b_ptr: *[4]f32 = &qm.cb3_b_pos.?;
            const b_lo_ptr: *[4]f32 = &qm.b_lo.?;
            const b_hi_ptr: *[4]f32 = &qm.b_hi.?;
            const grad_b: *[4]f32 = &pg.cb3_b;
            try appendNamedParam(alloc, list, b_name, .lut, b_ptr[0..], grad_b[0..], null, null, b_lo_ptr[0..], b_hi_ptr[0..]);
        }
    }.call;

    {
        const prefix = try std.fmt.bufPrint(&nbuf, "layer.{d}.q_a", .{layer_index});
        try maybeAppendLinear(allocator, &params_list, prefix, "self_attn.q_a", &layer.q_a, &grads.q_a, cb3_source.contains(&layer.q_a), selection.freeze_attn_norms);
    }
    {
        const prefix = try std.fmt.bufPrint(&nbuf, "layer.{d}.q_b", .{layer_index});
        try maybeAppendLinear(allocator, &params_list, prefix, "self_attn.q_b", &layer.q_b, &grads.q_b, cb3_source.contains(&layer.q_b), selection.freeze_attn_norms);
    }
    {
        const prefix = try std.fmt.bufPrint(&nbuf, "layer.{d}.kv_a", .{layer_index});
        try maybeAppendLinear(allocator, &params_list, prefix, "self_attn.kv_a", &layer.kv_a, &grads.kv_a, cb3_source.contains(&layer.kv_a), selection.freeze_attn_norms);
    }
    if (layer.kv_b.rows > 0) {
        const prefix = try std.fmt.bufPrint(&nbuf, "layer.{d}.kv_b", .{layer_index});
        try maybeAppendLinear(allocator, &params_list, prefix, "self_attn.kv_b", &layer.kv_b, &grads.kv_b, cb3_source.contains(&layer.kv_b), selection.freeze_attn_norms);
    }
    {
        const prefix = try std.fmt.bufPrint(&nbuf, "layer.{d}.o_b", .{layer_index});
        try maybeAppendLinear(allocator, &params_list, prefix, "self_attn.o_b", &layer.o_b, &grads.o_b, cb3_source.contains(&layer.o_b), selection.freeze_attn_norms);
    }
    for (layer.o_a, 0..) |*qm, g| {
        const prefix = try std.fmt.bufPrint(&nbuf, "layer.{d}.o_a.{d}", .{ layer_index, g });
        try maybeAppendLinear(allocator, &params_list, prefix, "self_attn.o_a", qm, &grads.o_a[g], cb3_source.contains(qm), selection.freeze_attn_norms);
    }
    {
        const prefix = try std.fmt.bufPrint(&nbuf, "layer.{d}.shared_gate", .{layer_index});
        try maybeAppendLinear(allocator, &params_list, prefix, "mlp.shared_gate", &layer.shared_gate, &grads.shared_gate, cb3_source.contains(&layer.shared_gate), selection.freeze_attn_norms);
    }
    {
        const prefix = try std.fmt.bufPrint(&nbuf, "layer.{d}.shared_up", .{layer_index});
        try maybeAppendLinear(allocator, &params_list, prefix, "mlp.shared_up", &layer.shared_up, &grads.shared_up, cb3_source.contains(&layer.shared_up), selection.freeze_attn_norms);
    }
    {
        const prefix = try std.fmt.bufPrint(&nbuf, "layer.{d}.shared_down", .{layer_index});
        try maybeAppendLinear(allocator, &params_list, prefix, "mlp.shared_down", &layer.shared_down, &grads.shared_down, cb3_source.contains(&layer.shared_down), selection.freeze_attn_norms);
    }
    if (layerwise.selectParamGroup("mlp.experts.scale_mult_gu", 1, layer.batched.all_plain8_gu, selection.freeze_attn_norms)) |group| {
        const prefix = try std.fmt.bufPrint(&nbuf, "layer.{d}.experts.scale_mult_gu", .{layer_index});
        try appendNamedParam(allocator, &params_list, prefix, group, layer.batched.scale_mult_gu, grads.expert_scale_mult_gu, qad.QAD_SCALE_MIN, qad.QAD_SCALE_MAX, null, null);
    }
    if (layerwise.selectParamGroup("mlp.experts.scale_mult_dn", 1, layer.batched.all_plain8_dn, selection.freeze_attn_norms)) |group| {
        const prefix = try std.fmt.bufPrint(&nbuf, "layer.{d}.experts.scale_mult_dn", .{layer_index});
        try appendNamedParam(allocator, &params_list, prefix, group, layer.batched.scale_mult_dn, grads.expert_scale_mult_dn, qad.QAD_SCALE_MIN, qad.QAD_SCALE_MAX, null, null);
    }
    if (layer.batched.isUnbatched()) {
        const cb3_a_buf = layer.batched.cb3_grad_a orelse return error.MissingCb3GradBuffer;
        const cb3_b_buf = layer.batched.cb3_grad_b orelse return error.MissingCb3GradBuffer;
        for (layer.batched.child_projs, 0..) |ex, e| {
            const projs = [_]struct { suffix: []const u8, qm: *qad.QadLinear, which: usize }{
                .{ .suffix = "gate", .qm = ex.gate, .which = 0 },
                .{ .suffix = "up", .qm = ex.up, .which = 1 },
                .{ .suffix = "down", .qm = ex.down, .which = 2 },
            };
            for (projs) |pj| {
                const qm = pj.qm;
                if (!cb3_source.contains(qm)) continue;
                if (qm.idx6_u8 == null or qm.cb3_a_pos == null or qm.cb3_b_pos == null or
                    qm.a_lo == null or qm.a_hi == null or qm.b_lo == null or qm.b_hi == null)
                {
                    continue;
                }
                const base = (e * 3 + pj.which) * 4;
                var a_name_buf: [256]u8 = undefined;
                var a_sel_buf: [256]u8 = undefined;
                const a_name = try std.fmt.bufPrint(&a_name_buf, "layer.{d}.experts.{d}.{s}.cb3_a_pos", .{ layer_index, e, pj.suffix });
                const a_sel = try std.fmt.bufPrint(&a_sel_buf, "mlp.experts.{d}.{s}.cb3_a_pos", .{ e, pj.suffix });
                if (layerwise.selectParamGroup(a_sel, 1, false, selection.freeze_attn_norms) != .lut) continue;
                const a_ptr: *[4]f32 = &qm.cb3_a_pos.?;
                const a_lo_ptr: *[4]f32 = &qm.a_lo.?;
                const a_hi_ptr: *[4]f32 = &qm.a_hi.?;
                const grad_a: *[4]f32 = @ptrCast(&cb3_a_buf[base]);
                try appendNamedParam(allocator, &params_list, a_name, .lut, a_ptr[0..], grad_a[0..], null, null, a_lo_ptr[0..], a_hi_ptr[0..]);

                var b_name_buf: [256]u8 = undefined;
                var b_sel_buf: [256]u8 = undefined;
                const b_name = try std.fmt.bufPrint(&b_name_buf, "layer.{d}.experts.{d}.{s}.cb3_b_pos", .{ layer_index, e, pj.suffix });
                const b_sel = try std.fmt.bufPrint(&b_sel_buf, "mlp.experts.{d}.{s}.cb3_b_pos", .{ e, pj.suffix });
                if (layerwise.selectParamGroup(b_sel, 1, false, selection.freeze_attn_norms) != .lut) continue;
                const b_ptr: *[4]f32 = &qm.cb3_b_pos.?;
                const b_lo_ptr: *[4]f32 = &qm.b_lo.?;
                const b_hi_ptr: *[4]f32 = &qm.b_hi.?;
                const grad_b: *[4]f32 = @ptrCast(&cb3_b_buf[base]);
                try appendNamedParam(allocator, &params_list, b_name, .lut, b_ptr[0..], grad_b[0..], null, null, b_lo_ptr[0..], b_hi_ptr[0..]);
            }
        }
    }

    return params_list.toOwnedSlice(allocator);
}

pub const QadLayerOptions = struct {
    layerwise: layerwise.Config = .{},
    /// Optional precomputed clean targets matched elementwise to
    /// `hidden_states`. When null a dense teacher snapshot of the layer's
    /// PTQ weights is used unless `target_store` is supplied.
    targets: ?[]const f32 = null,
    /// Optional disk-backed precomputed clean targets (for example from an
    /// unquantized `--teacher` checkpoint). When set, `qadLayerStreaming`
    /// reads targets per sequence and skips snapshotting PTQ weights.
    target_store: ?*CalibStore = null,
    /// Optional disk-backed student cross-layer `SharedAttnStores` reused by
    /// non-`kv_source` and consumer layers during QAD steps and evaluation.
    shared_stores: ?*SharedAttnStores = null,
    overlay: ?*QadOverlay = null,
    exporter: ?*CheckpointExporter = null,
    /// Maximum resident RAM retained by `FrozenPrefixCache` per layer.
    frozen_cache_max_bytes: usize = FrozenPrefixCache.DEFAULT_MAX_BYTES,
};

pub const FrozenPrefixCache = struct {
    /// Bound resident frozen-prefix cache memory so full-corpus calibration
    /// never exhausts RAM upfront; larger corpora use an LRU window pool
    /// backed by a temporary scratch file when streaming.
    pub const DEFAULT_MAX_BYTES: usize = 2 * 1024 * 1024 * 1024;

    const Slot = struct {
        occupied: bool = false,
        seq_idx: usize = 0,
        last_used: u64 = 0,
        seq: ds_layer.Layer.FrozenPrefixSeq = undefined,
    };

    allocator: Allocator,
    num_sequences: usize,
    tokens: usize,
    hidden: usize,
    top_k: usize,
    shared_frozen: bool,
    slot_of_seq: []?usize,
    slots: []Slot,
    used_slots: usize = 0,
    tick: u64 = 0,
    eval_arena: std.heap.ArenaAllocator,
    spill_io: ?std.Io = null,
    spill_file: ?std.Io.File = null,
    spill_path: ?[]u8 = null,
    spilled: []bool = &.{},

    pub fn canUse(layer: *const ds_layer.Layer, selection: LayerParamSelection) bool {
        _ = layer;
        return !selection.attn_has_trainable;
    }

    pub fn canUseForBudget(
        layer: *const ds_layer.Layer,
        selection: LayerParamSelection,
        tokens: usize,
        hidden: usize,
        max_bytes: usize,
    ) bool {
        return canUse(layer, selection) and max_bytes >= bytesPerSeq(tokens, hidden, layer.shape.top_k);
    }

    pub fn sharedIsFrozen(layer: *const ds_layer.Layer) bool {
        return qadLinearAllPlain8(&layer.shared_gate) and
            qadLinearAllPlain8(&layer.shared_up) and
            qadLinearAllPlain8(&layer.shared_down);
    }

    pub fn bytesPerSeq(tokens: usize, hidden: usize, top_k: usize) usize {
        const seq_elems = std.math.mul(usize, tokens, hidden) catch return std.math.maxInt(usize);
        const rk_elems = std.math.mul(usize, tokens, top_k) catch return std.math.maxInt(usize);
        const f32_elems = std.math.add(
            usize,
            std.math.mul(usize, 2, seq_elems) catch return std.math.maxInt(usize),
            std.math.add(
                usize,
                tokens,
                std.math.mul(usize, 2, rk_elems) catch return std.math.maxInt(usize),
            ) catch return std.math.maxInt(usize),
        ) catch return std.math.maxInt(usize);
        return std.math.mul(usize, f32_elems, @sizeOf(f32)) catch std.math.maxInt(usize);
    }

    pub fn residentCount(self: *const FrozenPrefixCache) usize {
        var count: usize = 0;
        for (self.slots[0..self.used_slots]) |slot| {
            if (slot.occupied) count += 1;
        }
        return count;
    }

    pub fn init(allocator: Allocator, ql: *QadLayer) !FrozenPrefixCache {
        return initWithMaxBytes(allocator, ql, DEFAULT_MAX_BYTES);
    }

    pub fn initWithMaxBytes(allocator: Allocator, ql: *QadLayer, max_bytes: usize) !FrozenPrefixCache {
        const layer = ql.layer;
        const shared_frozen = sharedIsFrozen(layer);
        const n_seqs = ql.num_sequences;
        const T = ql.tokens;
        const H = ql.hidden;
        const top_k = layer.shape.top_k;
        const per_seq = @max(@as(usize, 1), bytesPerSeq(T, H, top_k));
        const max_slots: usize = if (n_seqs == 0)
            0
        else blk: {
            const fit = @min(n_seqs, max_bytes / per_seq);
            if (fit == 0) return error.CacheBudgetTooSmall;
            break :blk fit;
        };

        const slot_of_seq = try allocator.alloc(?usize, n_seqs);
        errdefer allocator.free(slot_of_seq);
        @memset(slot_of_seq, null);

        const slots = try allocator.alloc(Slot, max_slots);
        errdefer allocator.free(slots);
        @memset(slots, .{});

        var spill_io: ?std.Io = null;
        var spill_file: ?std.Io.File = null;
        var spill_path: ?[]u8 = null;
        var spilled: []bool = &.{};
        errdefer {
            if (spill_file) |f| f.close(spill_io.?);
            if (spill_path) |p| {
                deleteFileIfExists(spill_io.?, p);
                allocator.free(p);
            }
            if (spilled.len > 0) allocator.free(spilled);
        }

        if (n_seqs > max_slots) {
            if (ql.store) |st| {
                const sp_path = std.fmt.allocPrint(allocator, "{s}.fpc", .{st.path}) catch null;
                if (sp_path) |p| {
                    deleteFileIfExists(st.io, p);
                    const file_res = if (std.fs.path.isAbsolute(p))
                        std.Io.Dir.createFileAbsolute(st.io, p, .{ .read = true, .truncate = true })
                    else
                        std.Io.Dir.cwd().createFile(st.io, p, .{ .read = true, .truncate = true });
                    if (file_res) |f| {
                        const sp_flags = allocator.alloc(bool, n_seqs) catch null;
                        if (sp_flags) |flags| {
                            @memset(flags, false);
                            spill_io = st.io;
                            spill_file = f;
                            spill_path = p;
                            spilled = flags;
                        } else {
                            f.close(st.io);
                            deleteFileIfExists(st.io, p);
                            allocator.free(p);
                        }
                    } else |_| {
                        allocator.free(p);
                    }
                }
            }
        }

        return .{
            .allocator = allocator,
            .num_sequences = n_seqs,
            .tokens = T,
            .hidden = H,
            .top_k = top_k,
            .shared_frozen = shared_frozen,
            .slot_of_seq = slot_of_seq,
            .slots = slots,
            .eval_arena = std.heap.ArenaAllocator.init(allocator),
            .spill_io = spill_io,
            .spill_file = spill_file,
            .spill_path = spill_path,
            .spilled = spilled,
        };
    }

    pub fn deinit(self: *FrozenPrefixCache) void {
        for (self.slots[0..self.used_slots]) |*slot| {
            if (slot.occupied) slot.seq.deinit(self.allocator);
        }
        self.allocator.free(self.slots);
        self.allocator.free(self.slot_of_seq);
        self.eval_arena.deinit();
        if (self.spill_file) |f| f.close(self.spill_io.?);
        if (self.spill_path) |p| {
            deleteFileIfExists(self.spill_io.?, p);
            self.allocator.free(p);
        }
        if (self.spilled.len > 0) self.allocator.free(self.spilled);
        self.* = undefined;
    }

    fn writeSpillSeq(self: *const FrozenPrefixCache, seq_idx: usize, fs: *const ds_layer.Layer.FrozenPrefixSeq) !void {
        const f = self.spill_file orelse return;
        const io_v = self.spill_io orelse return;
        const rec_bytes: u64 = @intCast(bytesPerSeq(self.tokens, self.hidden, self.top_k));
        var off: u64 = @as(u64, @intCast(seq_idx)) * rec_bytes;
        const parts = [_][]const u8{
            std.mem.sliceAsBytes(fs.moe_norm_out),
            std.mem.sliceAsBytes(fs.base_minus_tgt),
            std.mem.sliceAsBytes(fs.w_ffn),
            std.mem.sliceAsBytes(fs.route_ids),
            std.mem.sliceAsBytes(fs.route_weights),
        };
        for (parts) |bytes| {
            try f.writePositionalAll(io_v, bytes, off);
            off += @intCast(bytes.len);
        }
    }

    fn readSpillSeqInto(self: *const FrozenPrefixCache, seq_idx: usize, fs: *ds_layer.Layer.FrozenPrefixSeq) !void {
        const f = self.spill_file orelse return error.MissingSpillFile;
        const io_v = self.spill_io orelse return error.MissingSpillFile;
        const rec_bytes: u64 = @intCast(bytesPerSeq(self.tokens, self.hidden, self.top_k));
        var off: u64 = @as(u64, @intCast(seq_idx)) * rec_bytes;
        const parts = [_][]u8{
            std.mem.sliceAsBytes(fs.moe_norm_out),
            std.mem.sliceAsBytes(fs.base_minus_tgt),
            std.mem.sliceAsBytes(fs.w_ffn),
            std.mem.sliceAsBytes(fs.route_ids),
            std.mem.sliceAsBytes(fs.route_weights),
        };
        for (parts) |bytes| {
            const got = try f.readPositionalAll(io_v, bytes, off);
            if (got != bytes.len) return error.UnexpectedEndOfFile;
            off += @intCast(bytes.len);
        }
        fs.shared_frozen = self.shared_frozen;
    }

    pub fn getOrCompute(
        self: *FrozenPrefixCache,
        ql: *QadLayer,
        seq_idx: usize,
    ) !*const ds_layer.Layer.FrozenPrefixSeq {
        if (seq_idx >= self.num_sequences or self.slots.len == 0) return error.InvalidSequenceIndex;
        self.tick +%= 1;
        if (self.slot_of_seq[seq_idx]) |slot_i| {
            self.slots[slot_i].last_used = self.tick;
            return &self.slots[slot_i].seq;
        }

        var slot_i: usize = undefined;
        if (self.used_slots < self.slots.len) {
            slot_i = self.used_slots;
            self.used_slots += 1;
        } else {
            var free_i: ?usize = null;
            var best_i: usize = 0;
            var best_tick = self.slots[0].last_used;
            for (self.slots, 0..) |slot, k| {
                if (!slot.occupied) {
                    free_i = k;
                    break;
                }
                if (slot.last_used < best_tick) {
                    best_tick = slot.last_used;
                    best_i = k;
                }
            }
            slot_i = free_i orelse best_i;
        }

        if (self.slots[slot_i].occupied) {
            self.slot_of_seq[self.slots[slot_i].seq_idx] = null;
            if (self.spill_file != null and self.spilled[seq_idx]) {
                if (self.readSpillSeqInto(seq_idx, &self.slots[slot_i].seq)) {
                    self.slots[slot_i].seq_idx = seq_idx;
                    self.slots[slot_i].last_used = self.tick;
                    self.slot_of_seq[seq_idx] = slot_i;
                    return &self.slots[slot_i].seq;
                } else |_| {
                    // Fall back to recomputing if spill read fails.
                    self.spilled[seq_idx] = false;
                }
            }
            // Release victim buffers before allocating the replacement so peak
            // cache residency never exceeds `max_slots`.
            self.slots[slot_i].seq.deinit(self.allocator);
            self.slots[slot_i].occupied = false;
        }

        _ = self.eval_arena.reset(.retain_capacity);
        const seq_elems = std.math.mul(usize, self.tokens, self.hidden) catch return error.InvalidShape;
        const x = try ql.loadInputSeq(seq_idx, seq_elems);
        var tgt_owned: ?[]f32 = null;
        const tgt = try ql.loadTargetSeq(x, seq_elems, seq_idx, &tgt_owned);
        defer if (tgt_owned) |tbuf| std.heap.page_allocator.free(tbuf);
        const sin = try ql.loadSharedIn(seq_idx);
        const new_seq = try ql.layer.evalFrozenPrefixSeq(
            self.allocator,
            self.eval_arena.allocator(),
            x,
            self.tokens,
            sin,
            tgt,
            self.shared_frozen,
        );
        self.slots[slot_i] = .{
            .occupied = true,
            .seq_idx = seq_idx,
            .last_used = self.tick,
            .seq = new_seq,
        };
        self.slot_of_seq[seq_idx] = slot_i;
        if (self.spill_file != null and !self.spilled[seq_idx]) {
            if (self.writeSpillSeq(seq_idx, &self.slots[slot_i].seq)) {
                self.spilled[seq_idx] = true;
            } else |_| {}
        }
        return &self.slots[slot_i].seq;
    }
};

pub const QadLayer = struct {
    allocator: Allocator,
    model: ?*Model = null,
    shell: ?*ModelShell = null,
    loader: ?*LayerLoader = null,
    layer: *ds_layer.Layer,
    overlay: ?*QadOverlay = null,
    exporter: ?*CheckpointExporter = null,
    layer_index: usize,
    hidden: usize,
    tokens: usize,
    num_sequences: usize,
    /// Legacy in-memory calibration batches (kept for Model tests).
    inputs: []f32 = &.{},
    targets: []f32 = &.{},
    /// Streaming QAD uses a disk-backed store and either reads targets from
    /// `target_store` or computes the teacher target one sequence at a time.
    store: ?*CalibStore = null,
    target_store: ?*CalibStore = null,
    shared_stores: ?*SharedAttnStores = null,
    shared_ckv_buf: []f32 = &.{},
    shared_ik_buf: []f32 = &.{},
    shared_topk_buf: []i32 = &.{},
    teacher: ?ds_layer.TeacherLayer = null,
    x_buf: []f32 = &.{},
    tgt_buf: []f32 = &.{},
    grad_out: []f32 = &.{},
    grads: *ds_layer.LayerGrads,
    params: []layerwise.Param,
    layerwise_cfg: layerwise.Config,
    exported: bool,
    frozen_cache: ?FrozenPrefixCache = null,
    step_arena: ?std.heap.ArenaAllocator = null,

    fn stepAlloc(self: *QadLayer) Allocator {
        if (self.step_arena == null) {
            self.step_arena = std.heap.ArenaAllocator.init(self.allocator);
        }
        return self.step_arena.?.allocator();
    }

    pub fn deinit(self: *QadLayer) void {
        if (self.step_arena) |*sa| sa.deinit();
        for (self.params) |p| self.allocator.free(p.name);
        self.allocator.free(self.params);
        self.grads.deinit();
        self.allocator.destroy(self.grads);
        if (self.inputs.len > 0) self.allocator.free(self.inputs);
        if (self.targets.len > 0) self.allocator.free(self.targets);
        if (self.x_buf.len > 0) self.allocator.free(self.x_buf);
        if (self.tgt_buf.len > 0) self.allocator.free(self.tgt_buf);
        if (self.grad_out.len > 0) self.allocator.free(self.grad_out);
        if (self.shared_ckv_buf.len > 0) self.allocator.free(self.shared_ckv_buf);
        if (self.shared_ik_buf.len > 0) self.allocator.free(self.shared_ik_buf);
        if (self.shared_topk_buf.len > 0) self.allocator.free(self.shared_topk_buf);
        if (self.frozen_cache) |*fc| fc.deinit();
        if (self.teacher) |*t| t.deinit();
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
        return std.math.mul(usize, self.tokens, self.hidden) catch unreachable;
    }

    fn loadInputSeq(self: *QadLayer, seq: usize, seq_elems: usize) ![]const f32 {
        if (self.store) |store| {
            if (self.x_buf.len != seq_elems) return error.InvalidShape;
            try store.readSeqInto(seq, self.x_buf);
            return self.x_buf;
        }
        return self.inputs[seq * seq_elems ..][0..seq_elems];
    }

    fn loadSharedIn(self: *QadLayer, seq: usize) !?ds_layer.SharedAttnWindowIn {
        if (!Model.layerNeedsSharedIn(self.layer.cfg)) return null;
        const ss = self.shared_stores orelse return error.MissingSharedAttnCache;
        return try ss.readWindowIn(
            seq,
            self.layer.cfg,
            self.shared_ckv_buf,
            self.shared_ik_buf,
            self.shared_topk_buf,
        );
    }

    fn computeTargetSeq(self: *QadLayer, x: []const f32, seq_elems: usize, seq: usize) !?[]f32 {
        if (self.target_store != null) return null;
        if (self.store == null) return null;
        const teacher_ptr = if (self.teacher) |*t| t else return error.InvalidStreamingState;
        _ = seq_elems;
        const sin = try self.loadSharedIn(seq);
        return try teacher_ptr.forwardShared(std.heap.page_allocator, x, self.tokens, sin, null);
    }

    fn loadTargetSeq(self: *QadLayer, x: []const f32, seq_elems: usize, seq: usize, owned_out: *?[]f32) ![]const f32 {
        owned_out.* = null;
        if (self.target_store) |ts| {
            if (self.tgt_buf.len != seq_elems) return error.InvalidShape;
            try ts.readSeqInto(seq, self.tgt_buf);
            return self.tgt_buf;
        }
        const tgt_owned = try self.computeTargetSeq(x, seq_elems, seq);
        if (tgt_owned) |tbuf| {
            owned_out.* = tbuf;
            return tbuf;
        }
        return self.targets[seq * seq_elems ..][0..seq_elems];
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
        const layer = self.layer;
        const seq_elems = self.seqElems();
        var local_grad: []f32 = &.{};
        var grad_out = self.grad_out;
        if (grad_out.len != seq_elems) {
            local_grad = try self.allocator.alloc(f32, seq_elems);
            grad_out = local_grad;
        }
        defer if (local_grad.len > 0) self.allocator.free(local_grad);
        const sa = self.stepAlloc();
        defer if (self.step_arena) |*ar| {
            _ = ar.reset(.retain_capacity);
        };
        var loss_f64: f64 = 0.0;
        if (self.frozen_cache) |*fc| {
            for (seq_indices) |seq| {
                const fs = try fc.getOrCompute(self, seq);
                const mse = try layer.lossAndBackwardFfnFrozen(
                    sa,
                    fs.moe_norm_out,
                    fs.route_ids,
                    fs.route_weights,
                    fs.w_ffn,
                    fs.base_minus_tgt,
                    fs.shared_frozen,
                    self.tokens,
                    loss_scale,
                    self.grads,
                );
                loss_f64 += @as(f64, mse) * @as(f64, loss_scale);
            }
            return @floatCast(loss_f64);
        }
        for (seq_indices) |seq| {
            if (seq >= self.num_sequences) return error.InvalidSequenceIndex;
            const x = try self.loadInputSeq(seq, seq_elems);
            var tgt_owned: ?[]f32 = null;
            const tgt = try self.loadTargetSeq(x, seq_elems, seq, &tgt_owned);
            defer if (tgt_owned) |tbuf| std.heap.page_allocator.free(tbuf);
            const sin = try self.loadSharedIn(seq);
            var fwd = try layer.forwardGradShared(sa, x, self.tokens, sin, null);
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
        const layer = self.layer;
        const sa = self.stepAlloc();
        defer if (self.step_arena) |*ar| {
            _ = ar.reset(.retain_capacity);
        };
        if (self.frozen_cache) |*fc| {
            const fs = try fc.getOrCompute(self, seq_index);
            return layer.evalMseFfnFrozen(
                sa,
                fs.moe_norm_out,
                fs.route_ids,
                fs.route_weights,
                fs.w_ffn,
                fs.base_minus_tgt,
                fs.shared_frozen,
                self.tokens,
            );
        }
        const seq_elems = self.seqElems();
        const x = try self.loadInputSeq(seq_index, seq_elems);
        var tgt_owned: ?[]f32 = null;
        const tgt = try self.loadTargetSeq(x, seq_elems, seq_index, &tgt_owned);
        defer if (tgt_owned) |tbuf| std.heap.page_allocator.free(tbuf);
        const sin = try self.loadSharedIn(seq_index);
        const out = try layer.forwardNoGradShared(sa, x, self.tokens, sin, null);
        defer sa.free(out);
        return qad.mseLoss(out, tgt);
    }

    fn beginStepCb(ctx: ?*anyopaque, step: usize, total_sequences: usize) anyerror!void {
        _ = step;
        _ = total_sequences;
        const self = asSelf(ctx);
        self.grads.zero();
        const layer = self.layer;
        if (layer.batched.isUnbatched()) {
            if (layer.batched.cb3_grad_a) |buf| @memset(buf, 0.0);
            if (layer.batched.cb3_grad_b) |buf| @memset(buf, 0.0);
        }
    }

    fn clampCb(ctx: ?*anyopaque) void {
        const self = asSelf(ctx);
        self.layer.clampParams();
    }

    fn exportLayerCb(ctx: ?*anyopaque, report: *const layerwise.LayerReport) anyerror!void {
        _ = report;
        const self = asSelf(ctx);
        const layer = self.layer;
        layer.batched.syncToWrapped();
        if (self.overlay) |ov| {
            const loader = self.loader orelse return error.InvalidStreamingState;
            try ov.putLayer(loader.exports, layer);
            if (self.exporter) |ex| {
                const shell = self.shell orelse return error.InvalidStreamingState;
                try ex.patchLayer(shell, loader.exports, ov);
            }
        }
        self.exported = true;
    }
};

// ---------------------------------------------------------------------------
// Streaming QAD shell: disk preflight, CalibStore, overlay, exporter
// ---------------------------------------------------------------------------

fn bf16BitsToF32(bits: u16) f32 {
    const raw: u32 = @as(u32, bits) << 16;
    return @bitCast(raw);
}

fn f32ToBf16Bits(v: f32) u16 {
    const raw: u32 = @bitCast(v);
    if ((raw & 0x7F800000) == 0x7F800000 and (raw & 0x007FFFFF) != 0) {
        return @intCast((raw >> 16) | 0x0040);
    }
    const rounding: u32 = 0x7FFF + ((raw >> 16) & 1);
    return @intCast((raw + rounding) >> 16);
}

const StatVfs = if (builtin.os.tag == .macos) extern struct {
    f_bsize: c_ulong,
    f_frsize: c_ulong,
    f_blocks: c_uint,
    f_bfree: c_uint,
    f_bavail: c_uint,
    f_files: c_uint,
    f_ffree: c_uint,
    f_favail: c_uint,
    f_fsid: c_ulong,
    f_flag: c_ulong,
    f_namemax: c_ulong,
} else extern struct {
    f_bsize: c_ulong,
    f_frsize: c_ulong,
    f_blocks: c_ulong,
    f_bfree: c_ulong,
    f_bavail: c_ulong,
    f_files: c_ulong,
    f_ffree: c_ulong,
    f_favail: c_ulong,
    f_fsid: c_ulong,
    f_flag: c_ulong,
    f_namemax: c_ulong,
};
extern "c" fn statvfs(path: [*:0]const u8, buf: *StatVfs) c_int;

fn dupeZ(allocator: Allocator, s: []const u8) ![:0]u8 {
    const out = try allocator.allocSentinel(u8, s.len, 0);
    @memcpy(out[0..s.len], s);
    return out;
}

pub const MIN_DISK_SAFETY_BYTES: u64 = 1 << 30;

fn freeBytesAtPath(allocator: Allocator, path: []const u8) !u64 {
    switch (builtin.os.tag) {
        .macos, .linux => {
            const z = try dupeZ(allocator, path);
            defer allocator.free(z);
            var st: StatVfs = undefined;
            if (statvfs(z.ptr, &st) != 0) return error.DiskSpaceProbeFailed;
            const bsize: u64 = @intCast(st.f_bsize);
            if (bsize == 0) return error.DiskSpaceProbeFailed;
            const avail: u64 = @intCast(st.f_bavail);
            return std.math.mul(u64, avail, bsize) catch return error.DiskSpaceOverflow;
        },
        else => return error.UnsupportedDiskSpaceProbe,
    }
}

/// Probe free bytes at `path`, walking up to the nearest existing ancestor
/// when the target directory has not been created yet.
pub fn freeSpaceAtNearestExisting(allocator: Allocator, path: []const u8) !u64 {
    var cur = try allocator.dupe(u8, if (path.len == 0) "." else path);
    defer allocator.free(cur);
    var depth: usize = 0;
    while (depth < 256) : (depth += 1) {
        if (freeBytesAtPath(allocator, cur)) |v| return v else |_| {}
        const parent = std.fs.path.dirname(cur) orelse break;
        if (parent.len == 0 or std.mem.eql(u8, parent, cur)) break;
        const next = try allocator.dupe(u8, parent);
        allocator.free(cur);
        cur = next;
    }
    return freeBytesAtPath(allocator, ".");
}

pub const CalibDtype = enum { bf16, f32, i32 };

fn renameAny(io: std.Io, old_path: []const u8, new_path: []const u8) !void {
    if (std.fs.path.isAbsolute(old_path) and std.fs.path.isAbsolute(new_path)) {
        try std.Io.Dir.renameAbsolute(old_path, new_path, io);
        return;
    }
    try std.Io.Dir.cwd().rename(old_path, std.Io.Dir.cwd(), new_path, io);
}

fn deleteFileIfExists(io: std.Io, path: []const u8) void {
    if (std.fs.path.isAbsolute(path)) {
        std.Io.Dir.deleteFileAbsolute(io, path) catch {};
    } else {
        std.Io.Dir.cwd().deleteFile(io, path) catch {};
    }
}

pub const CalibStore = struct {
    allocator: Allocator,
    io: std.Io,
    file: std.Io.File,
    path: []u8,
    num_sequences: usize,
    seq_len: usize,
    hidden: usize,
    dtype: CalibDtype,
    seq_elems: usize,
    bytes_per_elem: usize,
    total_bytes: u64,
    work_buf: []u8,

    pub fn totalBytesFor(
        num_sequences: usize,
        seq_len: usize,
        hidden: usize,
        dtype: CalibDtype,
    ) !u64 {
        if (num_sequences == 0 or seq_len == 0 or hidden == 0) return error.InvalidShape;
        const seq_elems = std.math.mul(usize, seq_len, hidden) catch return error.InvalidShape;
        const elem_bytes: usize = switch (dtype) {
            .bf16 => 2,
            .f32, .i32 => 4,
        };
        const seq_bytes = std.math.mul(usize, seq_elems, elem_bytes) catch return error.InvalidShape;
        return std.math.mul(u64, @intCast(num_sequences), @as(u64, @intCast(seq_bytes))) catch
            return error.InvalidShape;
    }

    pub fn initFile(
        allocator: Allocator,
        io: std.Io,
        path: []const u8,
        num_sequences: usize,
        seq_len: usize,
        hidden: usize,
        dtype: CalibDtype,
    ) !CalibStore {
        if (path.len == 0) return error.InvalidScratchPath;
        const total = try totalBytesFor(num_sequences, seq_len, hidden, dtype);
        const seq_elems = std.math.mul(usize, seq_len, hidden) catch return error.InvalidShape;
        const elem_bytes: usize = switch (dtype) {
            .bf16 => 2,
            .f32, .i32 => 4,
        };
        const seq_bytes = std.math.mul(usize, seq_elems, elem_bytes) catch return error.InvalidShape;
        const work_buf = try allocator.alloc(u8, @min(seq_bytes, 8 << 20));
        errdefer allocator.free(work_buf);
        if (std.fs.path.dirname(path)) |parent| {
            if (parent.len > 0) try std.Io.Dir.cwd().createDirPath(io, parent);
        }
        const file = if (std.fs.path.isAbsolute(path))
            try std.Io.Dir.createFileAbsolute(io, path, .{ .read = true, .truncate = true })
        else
            try std.Io.Dir.cwd().createFile(io, path, .{ .read = true, .truncate = true });
        errdefer file.close(io);
        try file.setLength(io, total);
        const path_dup = try allocator.dupe(u8, path);
        errdefer allocator.free(path_dup);
        return .{
            .allocator = allocator,
            .io = io,
            .file = file,
            .path = path_dup,
            .num_sequences = num_sequences,
            .seq_len = seq_len,
            .hidden = hidden,
            .dtype = dtype,
            .seq_elems = seq_elems,
            .bytes_per_elem = elem_bytes,
            .total_bytes = total,
            .work_buf = work_buf,
        };
    }

    pub fn openExisting(
        allocator: Allocator,
        io: std.Io,
        path: []const u8,
        num_sequences: usize,
        seq_len: usize,
        hidden: usize,
        dtype: CalibDtype,
    ) !CalibStore {
        if (path.len == 0) return error.InvalidScratchPath;
        const total = try totalBytesFor(num_sequences, seq_len, hidden, dtype);
        const seq_elems = std.math.mul(usize, seq_len, hidden) catch return error.InvalidShape;
        const elem_bytes: usize = switch (dtype) {
            .bf16 => 2,
            .f32, .i32 => 4,
        };
        const seq_bytes = std.math.mul(usize, seq_elems, elem_bytes) catch return error.InvalidShape;
        const work_buf = try allocator.alloc(u8, @min(seq_bytes, 8 << 20));
        errdefer allocator.free(work_buf);
        const file = try openFileReadWrite(io, path);
        errdefer file.close(io);
        const actual_len = try file.length(io);
        if (actual_len != total) return error.UnexpectedResumeStoreSize;
        const path_dup = try allocator.dupe(u8, path);
        errdefer allocator.free(path_dup);
        return .{
            .allocator = allocator,
            .io = io,
            .file = file,
            .path = path_dup,
            .num_sequences = num_sequences,
            .seq_len = seq_len,
            .hidden = hidden,
            .dtype = dtype,
            .seq_elems = seq_elems,
            .bytes_per_elem = elem_bytes,
            .total_bytes = total,
            .work_buf = work_buf,
        };
    }

    pub fn sync(self: *const CalibStore) !void {
        try self.file.sync(self.io);
    }

    pub fn cloneTo(self: *const CalibStore, dst_path: []const u8) !CalibStore {
        try self.sync();
        deleteFileIfExists(self.io, dst_path);
        var full_copy_checked = false;
        try cloneOrCopyFile(
            self.allocator,
            self.io,
            self.path,
            dst_path,
            &full_copy_checked,
            self.total_bytes,
            dst_path,
        );
        return openExisting(
            self.allocator,
            self.io,
            dst_path,
            self.num_sequences,
            self.seq_len,
            self.hidden,
            self.dtype,
        );
    }

    /// Atomically swap `src_tmp` onto `self`'s path, syncing `src_tmp` first.
    /// On success `src_tmp` is consumed (set to undefined; do NOT call `deinit`).
    pub fn replaceFrom(self: *CalibStore, src_tmp: *CalibStore) !void {
        if (self.num_sequences != src_tmp.num_sequences or
            self.seq_len != src_tmp.seq_len or
            self.hidden != src_tmp.hidden or
            self.dtype != src_tmp.dtype)
        {
            return error.InvalidShape;
        }
        try src_tmp.file.sync(src_tmp.io);
        src_tmp.file.close(src_tmp.io);
        self.file.close(self.io);
        try renameAny(self.io, src_tmp.path, self.path);
        self.file = try openFileReadWrite(self.io, self.path);
        self.allocator.free(src_tmp.work_buf);
        self.allocator.free(src_tmp.path);
        src_tmp.* = undefined;
    }

    pub fn deinit(self: *CalibStore) void {
        self.file.close(self.io);
        self.allocator.free(self.work_buf);
        self.allocator.free(self.path);
        self.* = undefined;
    }

    pub fn writeSeq(self: *CalibStore, seq: usize, x: []const f32) !void {
        if (seq >= self.num_sequences) return error.InvalidSequenceIndex;
        if (x.len != self.seq_elems) return error.InvalidShape;
        const seq_bytes = std.math.mul(usize, self.seq_elems, self.bytes_per_elem) catch
            return error.InvalidShape;
        var offset: u64 = @as(u64, @intCast(seq)) * @as(u64, @intCast(seq_bytes));
        const buf = self.work_buf;
        switch (self.dtype) {
            .bf16 => {
                var idx: usize = 0;
                while (idx < x.len) {
                    const n = @min(x.len - idx, buf.len / 2);
                    for (0..n) |i| {
                        std.mem.writeInt(u16, buf[i * 2 ..][0..2], f32ToBf16Bits(x[idx + i]), .little);
                    }
                    const bytes = buf[0 .. n * 2];
                    try self.file.writePositionalAll(self.io, bytes, offset);
                    idx += n;
                    offset += @intCast(bytes.len);
                }
            },
            .f32 => {
                var idx: usize = 0;
                while (idx < x.len) {
                    const n = @min(x.len - idx, buf.len / 4);
                    for (0..n) |i| {
                        std.mem.writeInt(u32, buf[i * 4 ..][0..4], @bitCast(x[idx + i]), .little);
                    }
                    const bytes = buf[0 .. n * 4];
                    try self.file.writePositionalAll(self.io, bytes, offset);
                    idx += n;
                    offset += @intCast(bytes.len);
                }
            },
            .i32 => return error.InvalidDtype,
        }
    }

    pub fn readSeqInto(self: *CalibStore, seq: usize, out: []f32) !void {
        if (seq >= self.num_sequences) return error.InvalidSequenceIndex;
        if (out.len != self.seq_elems) return error.InvalidShape;
        const seq_bytes = std.math.mul(usize, self.seq_elems, self.bytes_per_elem) catch
            return error.InvalidShape;
        var offset: u64 = @as(u64, @intCast(seq)) * @as(u64, @intCast(seq_bytes));
        const buf = self.work_buf;
        switch (self.dtype) {
            .bf16 => {
                var idx: usize = 0;
                while (idx < out.len) {
                    const n = @min(out.len - idx, buf.len / 2);
                    const want = n * 2;
                    const got = try self.file.readPositionalAll(self.io, buf[0..want], offset);
                    if (got != want) return error.UnexpectedEndOfFile;
                    for (0..n) |i| {
                        const bits = std.mem.readInt(u16, buf[i * 2 ..][0..2], .little);
                        out[idx + i] = bf16BitsToF32(bits);
                    }
                    idx += n;
                    offset += @intCast(want);
                }
            },
            .f32 => {
                var idx: usize = 0;
                while (idx < out.len) {
                    const n = @min(out.len - idx, buf.len / 4);
                    const want = n * 4;
                    const got = try self.file.readPositionalAll(self.io, buf[0..want], offset);
                    if (got != want) return error.UnexpectedEndOfFile;
                    for (0..n) |i| {
                        const bits = std.mem.readInt(u32, buf[i * 4 ..][0..4], .little);
                        out[idx + i] = @bitCast(bits);
                    }
                    idx += n;
                    offset += @intCast(want);
                }
            },
            .i32 => return error.InvalidDtype,
        }
    }

    pub fn writeSeqI32(self: *CalibStore, seq: usize, x: []const i32) !void {
        if (self.dtype != .i32) return error.InvalidDtype;
        if (seq >= self.num_sequences) return error.InvalidSequenceIndex;
        if (x.len != self.seq_elems) return error.InvalidShape;
        const seq_bytes = std.math.mul(usize, self.seq_elems, 4) catch return error.InvalidShape;
        var offset: u64 = @as(u64, @intCast(seq)) * @as(u64, @intCast(seq_bytes));
        const buf = self.work_buf;
        var idx: usize = 0;
        while (idx < x.len) {
            const n = @min(x.len - idx, buf.len / 4);
            for (0..n) |i| {
                std.mem.writeInt(i32, buf[i * 4 ..][0..4], x[idx + i], .little);
            }
            const bytes = buf[0 .. n * 4];
            try self.file.writePositionalAll(self.io, bytes, offset);
            idx += n;
            offset += @intCast(bytes.len);
        }
    }

    pub fn readSeqI32Into(self: *CalibStore, seq: usize, out: []i32) !void {
        if (self.dtype != .i32) return error.InvalidDtype;
        if (seq >= self.num_sequences) return error.InvalidSequenceIndex;
        if (out.len != self.seq_elems) return error.InvalidShape;
        const seq_bytes = std.math.mul(usize, self.seq_elems, 4) catch return error.InvalidShape;
        var offset: u64 = @as(u64, @intCast(seq)) * @as(u64, @intCast(seq_bytes));
        const buf = self.work_buf;
        var idx: usize = 0;
        while (idx < out.len) {
            const n = @min(out.len - idx, buf.len / 4);
            const want = n * 4;
            const got = try self.file.readPositionalAll(self.io, buf[0..want], offset);
            if (got != want) return error.UnexpectedEndOfFile;
            for (0..n) |i| {
                out[idx + i] = std.mem.readInt(i32, buf[i * 4 ..][0..4], .little);
            }
            idx += n;
            offset += @intCast(want);
        }
    }
};

/// Disk-backed cross-layer sparse-MLA activation stores (`compress_kv`,
/// `index_k`, `topk_idxs`) across all calibration sequences, with optional
/// `.tmp` staging + atomic commit so per-layer resume never sees half-written
/// prefix updates.
pub const SharedAttnStores = struct {
    allocator: Allocator,
    io: std.Io,
    dir: []u8,
    prefix: []u8,
    num_sequences: usize,
    seq_len: usize,
    qk_dim: usize,
    index_head_dim: usize,
    topk: usize,
    compress_groups: usize = 0,
    ckv_gen: u8 = 0,
    ik_gen: u8 = 0,
    topk_gen: u8 = 0,
    compress_kv: ?CalibStore = null,
    index_k: ?CalibStore = null,
    topk_idxs: ?CalibStore = null,
    staged_compress_groups: usize = 0,
    staged_ckv_gen: u8 = 0,
    staged_ik_gen: u8 = 0,
    staged_topk_gen: u8 = 0,
    staged_compress_kv: ?CalibStore = null,
    staged_index_k: ?CalibStore = null,
    staged_topk_idxs: ?CalibStore = null,
    staged_clear_kv: bool = false,

    pub fn init(
        allocator: Allocator,
        io: std.Io,
        dir: []const u8,
        prefix: []const u8,
        num_sequences: usize,
        seq_len: usize,
        qk_dim: usize,
        index_head_dim: usize,
        topk: usize,
    ) !SharedAttnStores {
        const dir_dup = try allocator.dupe(u8, dir);
        errdefer allocator.free(dir_dup);
        const prefix_dup = try allocator.dupe(u8, prefix);
        return .{
            .allocator = allocator,
            .io = io,
            .dir = dir_dup,
            .prefix = prefix_dup,
            .num_sequences = num_sequences,
            .seq_len = seq_len,
            .qk_dim = qk_dim,
            .index_head_dim = index_head_dim,
            .topk = topk,
        };
    }

    pub fn deinit(self: *SharedAttnStores) void {
        self.discardStaged();
        if (self.compress_kv) |*s| s.deinit();
        if (self.index_k) |*s| s.deinit();
        if (self.topk_idxs) |*s| s.deinit();
        self.allocator.free(self.dir);
        self.allocator.free(self.prefix);
        self.* = undefined;
    }

    fn storePathGen(self: *const SharedAttnStores, stem: []const u8, ext: []const u8, gen: u8) ![]u8 {
        const name = try std.fmt.allocPrint(self.allocator, "{s}_{s}.gen{d}.{s}", .{ self.prefix, stem, gen, ext });
        defer self.allocator.free(name);
        return std.fs.path.join(self.allocator, &.{ self.dir, name });
    }

    pub fn deleteAllFiles(self: *const SharedAttnStores) void {
        const specs = [_]struct { stem: []const u8, ext: []const u8 }{
            .{ .stem = "compress_kv", .ext = "f32" },
            .{ .stem = "index_k", .ext = "f32" },
            .{ .stem = "topk_idxs", .ext = "i32" },
        };
        for (specs) |sp| {
            for ([_]u8{ 0, 1 }) |g| {
                const p = self.storePathGen(sp.stem, sp.ext, g) catch continue;
                defer self.allocator.free(p);
                deleteFileIfExists(self.io, p);
            }
        }
    }

    pub fn hasCompress(self: *const SharedAttnStores) bool {
        return self.compress_kv != null;
    }

    pub fn hasIndexK(self: *const SharedAttnStores) bool {
        return self.index_k != null;
    }

    pub fn hasTopk(self: *const SharedAttnStores) bool {
        return self.topk_idxs != null;
    }

    pub fn effectiveCompressGroups(self: *const SharedAttnStores) usize {
        if (self.staged_clear_kv) return 0;
        if (self.staged_compress_kv != null) return self.staged_compress_groups;
        return self.compress_groups;
    }

    pub fn effectiveHasCompress(self: *const SharedAttnStores) bool {
        if (self.staged_clear_kv) return false;
        return self.staged_compress_kv != null or self.compress_kv != null;
    }

    pub fn effectiveHasIndexK(self: *const SharedAttnStores) bool {
        if (self.staged_clear_kv) return false;
        return self.staged_index_k != null or self.index_k != null;
    }

    pub fn effectiveHasTopk(self: *const SharedAttnStores) bool {
        return self.staged_topk_idxs != null or self.topk_idxs != null;
    }

    pub fn effectiveCkvGen(self: *const SharedAttnStores) u8 {
        if (self.staged_clear_kv) return 0;
        return if (self.staged_compress_kv != null) self.staged_ckv_gen else self.ckv_gen;
    }

    pub fn effectiveIkGen(self: *const SharedAttnStores) u8 {
        if (self.staged_clear_kv) return 0;
        return if (self.staged_index_k != null) self.staged_ik_gen else self.ik_gen;
    }

    pub fn effectiveTopkGen(self: *const SharedAttnStores) u8 {
        return if (self.staged_topk_idxs != null) self.staged_topk_gen else self.topk_gen;
    }

    pub fn discardStaged(self: *SharedAttnStores) void {
        if (self.staged_compress_kv) |*s| {
            const p_dup = self.allocator.dupe(u8, s.path) catch null;
            s.deinit();
            self.staged_compress_kv = null;
            if (p_dup) |pd| {
                deleteFileIfExists(self.io, pd);
                self.allocator.free(pd);
            }
        }
        if (self.staged_index_k) |*s| {
            const p_dup = self.allocator.dupe(u8, s.path) catch null;
            s.deinit();
            self.staged_index_k = null;
            if (p_dup) |pd| {
                deleteFileIfExists(self.io, pd);
                self.allocator.free(pd);
            }
        }
        if (self.staged_topk_idxs) |*s| {
            const p_dup = self.allocator.dupe(u8, s.path) catch null;
            s.deinit();
            self.staged_topk_idxs = null;
            if (p_dup) |pd| {
                deleteFileIfExists(self.io, pd);
                self.allocator.free(pd);
            }
        }
        self.staged_compress_groups = 0;
        self.staged_clear_kv = false;
    }

    pub fn reopenExisting(
        self: *SharedAttnStores,
        groups: usize,
        has_compress: bool,
        has_index_k: bool,
        has_topk: bool,
        ckv_gen: u8,
        ik_gen: u8,
        topk_gen: u8,
    ) !void {
        self.discardStaged();
        if (self.compress_kv) |*s| {
            s.deinit();
            self.compress_kv = null;
        }
        if (self.index_k) |*s| {
            s.deinit();
            self.index_k = null;
        }
        if (self.topk_idxs) |*s| {
            s.deinit();
            self.topk_idxs = null;
        }
        self.compress_groups = 0;
        self.ckv_gen = ckv_gen & 1;
        self.ik_gen = ik_gen & 1;
        self.topk_gen = topk_gen & 1;

        if (has_compress and groups > 0) {
            const p = try self.storePathGen("compress_kv", "f32", self.ckv_gen);
            defer self.allocator.free(p);
            self.compress_kv = try CalibStore.openExisting(
                self.allocator,
                self.io,
                p,
                self.num_sequences,
                groups,
                self.qk_dim,
                .f32,
            );
            self.compress_groups = groups;
        }
        if (has_index_k and groups > 0) {
            const p = try self.storePathGen("index_k", "f32", self.ik_gen);
            defer self.allocator.free(p);
            self.index_k = try CalibStore.openExisting(
                self.allocator,
                self.io,
                p,
                self.num_sequences,
                groups,
                self.index_head_dim,
                .f32,
            );
        }
        if (has_topk and self.topk > 0) {
            const p = try self.storePathGen("topk_idxs", "i32", self.topk_gen);
            defer self.allocator.free(p);
            self.topk_idxs = try CalibStore.openExisting(
                self.allocator,
                self.io,
                p,
                self.num_sequences,
                self.seq_len,
                self.topk,
                .i32,
            );
        }
    }

    pub fn prepareWrite(
        self: *SharedAttnStores,
        cfg: ds_layer.Config,
        groups: usize,
        stage: bool,
    ) !void {
        if (!cfg.usesSparseMla() or cfg.compress_ratio == 0) return;
        if (stage) {
            self.discardStaged();
            errdefer self.discardStaged();
            if (cfg.is_kv_source) {
                if (groups > 0) {
                    self.staged_ckv_gen = if (self.compress_kv != null) 1 - self.ckv_gen else 0;
                    const ckv_p = try self.storePathGen("compress_kv", "f32", self.staged_ckv_gen);
                    defer self.allocator.free(ckv_p);
                    self.staged_compress_kv = try CalibStore.initFile(
                        self.allocator,
                        self.io,
                        ckv_p,
                        self.num_sequences,
                        groups,
                        self.qk_dim,
                        .f32,
                    );
                    if (cfg.indexer_topk > 0) {
                        self.staged_ik_gen = if (self.index_k != null) 1 - self.ik_gen else 0;
                        const ik_p = try self.storePathGen("index_k", "f32", self.staged_ik_gen);
                        defer self.allocator.free(ik_p);
                        self.staged_index_k = try CalibStore.initFile(
                            self.allocator,
                            self.io,
                            ik_p,
                            self.num_sequences,
                            groups,
                            self.index_head_dim,
                            .f32,
                        );
                    }
                    self.staged_compress_groups = groups;
                } else {
                    self.staged_clear_kv = true;
                }
            }
            if (cfg.indexer_topk > 0 and cfg.is_index_source) {
                self.staged_topk_gen = if (self.topk_idxs != null) 1 - self.topk_gen else 0;
                const tp_p = try self.storePathGen("topk_idxs", "i32", self.staged_topk_gen);
                defer self.allocator.free(tp_p);
                self.staged_topk_idxs = try CalibStore.initFile(
                    self.allocator,
                    self.io,
                    tp_p,
                    self.num_sequences,
                    self.seq_len,
                    self.topk,
                    .i32,
                );
            }
            return;
        }

        if (cfg.is_kv_source) {
            if (groups == 0) {
                if (self.compress_kv) |*s| {
                    s.deinit();
                    self.compress_kv = null;
                }
                if (self.index_k) |*s| {
                    s.deinit();
                    self.index_k = null;
                }
                self.compress_groups = 0;
            } else {
                if (self.compress_kv == null or self.compress_groups != groups) {
                    if (self.compress_kv) |*s| {
                        s.deinit();
                        self.compress_kv = null;
                    }
                    self.ckv_gen = 0;
                    const p = try self.storePathGen("compress_kv", "f32", 0);
                    defer self.allocator.free(p);
                    self.compress_kv = try CalibStore.initFile(
                        self.allocator,
                        self.io,
                        p,
                        self.num_sequences,
                        groups,
                        self.qk_dim,
                        .f32,
                    );
                }
                if (cfg.indexer_topk > 0 and (self.index_k == null or self.compress_groups != groups)) {
                    if (self.index_k) |*s| {
                        s.deinit();
                        self.index_k = null;
                    }
                    self.ik_gen = 0;
                    const p = try self.storePathGen("index_k", "f32", 0);
                    defer self.allocator.free(p);
                    self.index_k = try CalibStore.initFile(
                        self.allocator,
                        self.io,
                        p,
                        self.num_sequences,
                        groups,
                        self.index_head_dim,
                        .f32,
                    );
                }
                self.compress_groups = groups;
            }
        }
        if (cfg.indexer_topk > 0 and cfg.is_index_source and self.topk_idxs == null) {
            self.topk_gen = 0;
            const p = try self.storePathGen("topk_idxs", "i32", 0);
            defer self.allocator.free(p);
            self.topk_idxs = try CalibStore.initFile(
                self.allocator,
                self.io,
                p,
                self.num_sequences,
                self.seq_len,
                self.topk,
                .i32,
            );
        }
    }

    pub fn writeWindowOut(
        self: *SharedAttnStores,
        wi: usize,
        out: *const ds_layer.SharedAttnWindowOut,
        cfg: ds_layer.Config,
        stage: bool,
    ) !void {
        if (cfg.is_kv_source) {
            if (out.compress_kv) |ckv| {
                const st = if (stage) &self.staged_compress_kv else &self.compress_kv;
                try st.*.?.writeSeq(wi, ckv);
            }
            if (out.index_k) |ik| {
                const st = if (stage) &self.staged_index_k else &self.index_k;
                try st.*.?.writeSeq(wi, ik);
            }
        }
        if (cfg.indexer_topk > 0 and cfg.is_index_source) {
            if (out.topk_idxs) |tk| {
                const st = if (stage) &self.staged_topk_idxs else &self.topk_idxs;
                try st.*.?.writeSeqI32(wi, tk);
            }
        }
    }

    pub fn syncStaged(self: *const SharedAttnStores) !void {
        if (self.staged_compress_kv) |*s| try s.sync();
        if (self.staged_index_k) |*s| try s.sync();
        if (self.staged_topk_idxs) |*s| try s.sync();
    }

    /// Activate the staged `.gen<next>` stores ONLY AFTER the resume file has
    /// atomically switched to `next`, then unlink the replaced old-generation files.
    pub fn activateStaged(self: *SharedAttnStores) void {
        const swapStore = struct {
            fn swap(alloc: Allocator, io: std.Io, active: *?CalibStore, staged: *?CalibStore) void {
                if (staged.* == null) return;
                if (active.*) |*old| {
                    const old_path = alloc.dupe(u8, old.path) catch null;
                    old.deinit();
                    if (old_path) |p| {
                        deleteFileIfExists(io, p);
                        alloc.free(p);
                    }
                }
                active.* = staged.*;
                staged.* = null;
            }
        }.swap;

        if (self.staged_clear_kv) {
            if (self.compress_kv) |*old| {
                const old_path = self.allocator.dupe(u8, old.path) catch null;
                old.deinit();
                self.compress_kv = null;
                if (old_path) |p| {
                    deleteFileIfExists(self.io, p);
                    self.allocator.free(p);
                }
            }
            if (self.index_k) |*old| {
                const old_path = self.allocator.dupe(u8, old.path) catch null;
                old.deinit();
                self.index_k = null;
                if (old_path) |p| {
                    deleteFileIfExists(self.io, p);
                    self.allocator.free(p);
                }
            }
            self.compress_groups = 0;
            self.staged_clear_kv = false;
        }
        if (self.staged_compress_kv != null) {
            swapStore(self.allocator, self.io, &self.compress_kv, &self.staged_compress_kv);
            self.compress_groups = self.staged_compress_groups;
            self.ckv_gen = self.staged_ckv_gen;
            self.staged_compress_groups = 0;
        }
        if (self.staged_index_k != null) {
            swapStore(self.allocator, self.io, &self.index_k, &self.staged_index_k);
            self.ik_gen = self.staged_ik_gen;
        }
        if (self.staged_topk_idxs != null) {
            swapStore(self.allocator, self.io, &self.topk_idxs, &self.staged_topk_idxs);
            self.topk_gen = self.staged_topk_gen;
        }
    }

    pub fn syncActive(self: *const SharedAttnStores) !void {
        if (self.compress_kv) |*s| try s.sync();
        if (self.index_k) |*s| try s.sync();
        if (self.topk_idxs) |*s| try s.sync();
    }

    pub fn readWindowIn(
        self: *SharedAttnStores,
        wi: usize,
        cfg: ds_layer.Config,
        ckv_buf: []f32,
        ik_buf: []f32,
        topk_buf: []i32,
    ) !ds_layer.SharedAttnWindowIn {
        var sin = ds_layer.SharedAttnWindowIn{};
        const G: usize = if (cfg.compress_ratio > 0)
            self.seq_len / @as(usize, @intCast(cfg.compress_ratio))
        else
            0;
        if (!cfg.is_kv_source and G > 0) {
            const cstore = if (self.compress_kv) |*s| s else return error.MissingSharedAttnCache;
            if (self.compress_groups != G or ckv_buf.len != G * self.qk_dim) return error.InvalidShape;
            try cstore.readSeqInto(wi, ckv_buf);
            sin.compress_kv = ckv_buf;
            sin.compress_groups = G;
            if (cfg.indexer_topk > 0 and cfg.is_index_source) {
                const istore = if (self.index_k) |*s| s else return error.MissingSharedAttnCache;
                if (ik_buf.len != G * self.index_head_dim) return error.InvalidShape;
                try istore.readSeqInto(wi, ik_buf);
                sin.index_k = ik_buf;
            }
        }
        if (cfg.indexer_topk > 0 and !cfg.is_index_source) {
            const tstore = if (self.topk_idxs) |*s| s else return error.MissingSharedAttnCache;
            if (topk_buf.len != self.seq_len * self.topk) return error.InvalidShape;
            try tstore.readSeqI32Into(wi, topk_buf);
            sin.topk_idxs = topk_buf;
        }
        return sin;
    }
};

fn entryQmsFromLayer(
    layer: *const ds_layer.Layer,
    entry: *const ExportEntry,
    group_buf: []*qad.QadLinear,
) []*qad.QadLinear {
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
            for (layer.o_a, 0..) |*qm, i| group_buf[i] = @constCast(qm);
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
            group_buf[0] = @constCast(&layer.expert_qads[entry.expert * 3]);
            return group_buf[0..1];
        },
        .expert_up => {
            group_buf[0] = @constCast(&layer.expert_qads[entry.expert * 3 + 1]);
            return group_buf[0..1];
        },
        .expert_down => {
            group_buf[0] = @constCast(&layer.expert_qads[entry.expert * 3 + 2]);
            return group_buf[0..1];
        },
    }
}

fn entryCb3ForLayer(
    layer: *const ds_layer.Layer,
    entry: *const ExportEntry,
    group_buf: []*qad.QadLinear,
) !?qad.Cb3Full {
    const qms = entryQmsFromLayer(layer, entry, group_buf);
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

fn entryUpdatedRowScaleForLayer(
    allocator: Allocator,
    layer: *const ds_layer.Layer,
    entry: *const ExportEntry,
) ![]f32 {
    var gbuf: [8]*qad.QadLinear = undefined;
    const qms = entryQmsFromLayer(layer, entry, gbuf[0..]);
    var total_rows: usize = 0;
    for (qms) |qm| total_rows += qm.rows;
    const out = try allocator.alloc(f32, total_rows);
    errdefer allocator.free(out);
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

pub const LayerPatch = struct {
    base: []const u8,
    row_scale: []f32,
    cb3_a: ?[8]i8,
    cb3_b: ?[8]i8,
};

/// Accepted-layer QAD parameter overlay keyed by source tensor base name.
/// Prefix capture and downstream layer loads apply the folded row scales and
/// quantized cb3 positions exactly as a checkpoint reload would.
pub const QadOverlay = struct {
    allocator: Allocator,
    map: std.StringHashMap(usize),
    patches: std.ArrayList(LayerPatch),
    owned_bases: std.ArrayList([]u8),

    pub fn init(allocator: Allocator) QadOverlay {
        return .{
            .allocator = allocator,
            .map = std.StringHashMap(usize).init(allocator),
            .patches = .empty,
            .owned_bases = .empty,
        };
    }

    pub fn deinit(self: *QadOverlay) void {
        for (self.patches.items) |p| self.allocator.free(p.row_scale);
        self.patches.deinit(self.allocator);
        for (self.owned_bases.items) |b| self.allocator.free(b);
        self.owned_bases.deinit(self.allocator);
        self.map.deinit();
        self.* = undefined;
    }

    pub fn serialize(self: *const QadOverlay, out: *std.ArrayList(u8), alloc: Allocator) !void {
        try out.appendSlice(alloc, "HI2OVLY1");
        var u64_buf: [8]u8 = undefined;
        var u32_buf: [4]u8 = undefined;
        std.mem.writeInt(u64, &u64_buf, @intCast(self.patches.items.len), .little);
        try out.appendSlice(alloc, &u64_buf);
        for (self.patches.items) |p| {
            std.mem.writeInt(u32, &u32_buf, @intCast(p.base.len), .little);
            try out.appendSlice(alloc, &u32_buf);
            try out.appendSlice(alloc, p.base);
            std.mem.writeInt(u32, &u32_buf, @intCast(p.row_scale.len), .little);
            try out.appendSlice(alloc, &u32_buf);
            for (p.row_scale) |v| {
                std.mem.writeInt(u32, &u32_buf, @bitCast(v), .little);
                try out.appendSlice(alloc, &u32_buf);
            }
            const flags: u8 = (@as(u8, @intFromBool(p.cb3_a != null))) |
                (@as(u8, @intFromBool(p.cb3_b != null)) << 1);
            try out.append(alloc, flags);
            if (p.cb3_a) |ca| {
                var cb: [8]u8 = undefined;
                for (0..8) |i| cb[i] = @bitCast(ca[i]);
                try out.appendSlice(alloc, &cb);
            }
            if (p.cb3_b) |cb_arr| {
                var cb: [8]u8 = undefined;
                for (0..8) |i| cb[i] = @bitCast(cb_arr[i]);
                try out.appendSlice(alloc, &cb);
            }
        }
    }

    pub fn deserializeInto(self: *QadOverlay, data: []const u8, pos: *usize) !void {
        if (pos.* + 16 > data.len) return error.CorruptResumeState;
        if (!std.mem.eql(u8, data[pos.*..][0..8], "HI2OVLY1")) return error.CorruptResumeState;
        pos.* += 8;
        const count = std.mem.readInt(u64, data[pos.*..][0..8], .little);
        pos.* += 8;
        for (0..@intCast(count)) |_| {
            if (pos.* + 4 > data.len) return error.CorruptResumeState;
            const base_len: usize = @intCast(std.mem.readInt(u32, data[pos.*..][0..4], .little));
            pos.* += 4;
            if (pos.* + base_len + 4 > data.len) return error.CorruptResumeState;
            const base_copy = try self.allocator.dupe(u8, data[pos.*..][0..base_len]);
            errdefer self.allocator.free(base_copy);
            pos.* += base_len;
            const rs_len: usize = @intCast(std.mem.readInt(u32, data[pos.*..][0..4], .little));
            pos.* += 4;
            if (pos.* + rs_len * 4 + 1 > data.len) return error.CorruptResumeState;
            const rs = try self.allocator.alloc(f32, rs_len);
            errdefer self.allocator.free(rs);
            for (0..rs_len) |i| {
                rs[i] = @bitCast(std.mem.readInt(u32, data[pos.* + i * 4 ..][0..4], .little));
            }
            pos.* += rs_len * 4;
            const flags = data[pos.*];
            pos.* += 1;
            var ca_opt: ?[8]i8 = null;
            var cb_opt: ?[8]i8 = null;
            if ((flags & 1) != 0) {
                if (pos.* + 8 > data.len) return error.CorruptResumeState;
                var ca: [8]i8 = undefined;
                for (0..8) |i| ca[i] = @bitCast(data[pos.* + i]);
                ca_opt = ca;
                pos.* += 8;
            }
            if ((flags & 2) != 0) {
                if (pos.* + 8 > data.len) return error.CorruptResumeState;
                var cb: [8]i8 = undefined;
                for (0..8) |i| cb[i] = @bitCast(data[pos.* + i]);
                cb_opt = cb;
                pos.* += 8;
            }
            if (self.map.contains(base_copy)) return error.DuplicateQadPatch;
            try self.owned_bases.append(self.allocator, base_copy);
            const idx = self.patches.items.len;
            try self.patches.append(self.allocator, .{
                .base = base_copy,
                .row_scale = rs,
                .cb3_a = ca_opt,
                .cb3_b = cb_opt,
            });
            try self.map.put(base_copy, idx);
        }
    }

    pub fn getPatch(self: *const QadOverlay, base: []const u8) ?*const LayerPatch {
        const idx = self.map.get(base) orelse return null;
        return &self.patches.items[idx];
    }

    pub fn applyToQad(self: *const QadOverlay, base: []const u8, qm: *qad.QadLinear) !void {
        return self.applyToQadRows(base, 0, qm);
    }

    pub fn applyToQadRows(
        self: *const QadOverlay,
        base: []const u8,
        row_offset: usize,
        qm: *qad.QadLinear,
    ) !void {
        const patch = self.getPatch(base) orelse return;
        if (qm.rows == 0) return;
        if (row_offset > patch.row_scale.len or
            qm.rows > patch.row_scale.len - row_offset)
        {
            return error.InvalidOverlayShape;
        }
        for (0..qm.rows) |r| {
            const v = patch.row_scale[row_offset + r];
            if (!std.math.isFinite(v)) return error.NonFiniteQadParameter;
            qm.row_scale[r] = v;
            qm.scale_mult[r] = 1.0;
        }
        if (qm.idx6_u8 != null) {
            if (patch.cb3_a) |ca| {
                if (qm.cb3_a_pos) |*pos| {
                    for (0..4) |i| pos[i] = @floatFromInt(ca[4 + i]);
                }
            }
            if (patch.cb3_b) |cb| {
                if (qm.cb3_b_pos) |*pos| {
                    for (0..4) |i| pos[i] = @floatFromInt(cb[4 + i]);
                }
            }
        }
    }

    pub fn putLayer(
        self: *QadOverlay,
        entries: []const ExportEntry,
        layer: *const ds_layer.Layer,
    ) !void {
        var gbuf: [8]*qad.QadLinear = undefined;
        for (entries) |*entry| {
            if (self.map.contains(entry.base)) return error.DuplicateQadPatch;
            try self.map.ensureUnusedCapacity(1);
            const cur_cb = try entryCb3ForLayer(layer, entry, gbuf[0..]);
            if (!entry.has_cb3) {
                if (entry.initial_cb3) |init_cb| {
                    const cur = cur_cb orelse return error.UnpersistedCodebookUpdate;
                    if (!cb3Equal(init_cb, cur)) return error.UnpersistedCodebookUpdate;
                }
            }
            const rs = try entryUpdatedRowScaleForLayer(self.allocator, layer, entry);
            errdefer self.allocator.free(rs);
            var ca_opt: ?[8]i8 = null;
            var cb_opt: ?[8]i8 = null;
            if (entry.has_cb3) {
                if (cur_cb) |cb| {
                    ca_opt = cb.a;
                    cb_opt = cb.b;
                }
            }
            const idx = self.patches.items.len;
            try self.patches.append(self.allocator, .{
                .base = entry.base,
                .row_scale = rs,
                .cb3_a = ca_opt,
                .cb3_b = cb_opt,
            });
            const gop = self.map.getOrPutAssumeCapacity(entry.base);
            gop.value_ptr.* = idx;
        }
    }
};

extern "c" fn clonefile(src: [*:0]const u8, dst: [*:0]const u8, flags: c_int) c_int;

fn openDirFlex(io: std.Io, path: []const u8, iterate: bool) !std.Io.Dir {
    if (std.fs.path.isAbsolute(path)) {
        return std.Io.Dir.openDirAbsolute(io, path, .{ .iterate = iterate });
    }
    return std.Io.Dir.cwd().openDir(io, path, .{ .iterate = iterate });
}

fn copyFileAny(io: std.Io, src_path: []const u8, dst_path: []const u8) !void {
    if (std.fs.path.isAbsolute(src_path) and std.fs.path.isAbsolute(dst_path)) {
        try std.Io.Dir.copyFileAbsolute(src_path, dst_path, io, .{ .replace = false });
        return;
    }
    try std.Io.Dir.cwd().copyFile(src_path, std.Io.Dir.cwd(), dst_path, io, .{ .replace = false });
}

fn cloneOrCopyFile(
    allocator: Allocator,
    io: std.Io,
    src_path: []const u8,
    dst_path: []const u8,
    full_copy_checked: *bool,
    total_source_bytes: u64,
    out_probe_path: []const u8,
) !void {
    if (builtin.os.tag == .macos) {
        const src_z = try dupeZ(allocator, src_path);
        defer allocator.free(src_z);
        const dst_z = try dupeZ(allocator, dst_path);
        defer allocator.free(dst_z);
        if (clonefile(src_z.ptr, dst_z.ptr, 0) == 0) return;
    }
    if (!full_copy_checked.*) {
        const free = try freeSpaceAtNearestExisting(allocator, out_probe_path);
        const need = std.math.add(u64, total_source_bytes, MIN_DISK_SAFETY_BYTES) catch
            return error.DiskSpaceOverflow;
        if (free < need) return error.InsufficientOutputSpace;
        full_copy_checked.* = true;
    }
    try copyFileAny(io, src_path, dst_path);
}

fn cloneTree(
    arena: Allocator,
    allocator: Allocator,
    io: std.Io,
    src_dir_path: []const u8,
    dst_dir_path: []const u8,
    full_copy_checked: *bool,
    total_source_bytes: u64,
    out_probe_path: []const u8,
) !void {
    const src_dir = try openDirFlex(io, src_dir_path, true);
    defer src_dir.close(io);
    var it = src_dir.iterate();
    while (try it.next(io)) |entry| {
        const src_child = try std.fs.path.join(arena, &.{ src_dir_path, entry.name });
        const dst_child = try std.fs.path.join(arena, &.{ dst_dir_path, entry.name });
        if (entry.kind == .directory) {
            try std.Io.Dir.cwd().createDirPath(io, dst_child);
            try cloneTree(
                arena,
                allocator,
                io,
                src_child,
                dst_child,
                full_copy_checked,
                total_source_bytes,
                out_probe_path,
            );
        } else {
            try cloneOrCopyFile(
                allocator,
                io,
                src_child,
                dst_child,
                full_copy_checked,
                total_source_bytes,
                out_probe_path,
            );
        }
    }
}

fn openFileReadWrite(io: std.Io, path: []const u8) !std.Io.File {
    if (std.fs.path.isAbsolute(path)) {
        return std.Io.Dir.openFileAbsolute(io, path, .{ .mode = .read_write });
    }
    return std.Io.Dir.cwd().openFile(io, path, .{ .mode = .read_write });
}

fn relativeShardPath(src_dir: []const u8, shard_path: []const u8) []const u8 {
    if (std.mem.startsWith(u8, shard_path, src_dir)) {
        var rest = shard_path[src_dir.len..];
        if (rest.len > 0 and rest[0] == std.fs.path.sep) rest = rest[1..];
        if (rest.len > 0) return rest;
    }
    return std.fs.path.basename(shard_path);
}

pub const CheckpointExporter = struct {
    allocator: Allocator,
    io: std.Io,
    src_dir: []u8,
    out_dir: []u8,
    shard_files: []?std.Io.File,
    tensor_count: usize,
    updated_row_scales: usize,
    updated_cb3_fields: usize,
    committed: bool,
    keep_on_error: bool = false,

    pub fn begin(
        allocator: Allocator,
        io: std.Io,
        shell: *const ModelShell,
        out_dir: []const u8,
    ) !CheckpointExporter {
        if (out_dir.len == 0) return error.InvalidOutputDirectory;
        const src_norm = std.mem.trimEnd(u8, shell.checkpoint_dir, "/");
        const out_norm = std.mem.trimEnd(u8, out_dir, "/");
        if (std.mem.eql(u8, out_norm, src_norm)) return error.InvalidOutputDirectory;
        if (src_norm.len > 0 and std.mem.startsWith(u8, out_norm, src_norm)) {
            const rest = out_norm[src_norm.len..];
            if (rest.len == 0 or rest[0] == std.fs.path.sep) return error.InvalidOutputDirectory;
        }
        var out_existed_empty = false;
        if (openDirFlex(io, out_dir, true)) |existing_const| {
            var existing = existing_const;
            defer existing.close(io);
            var eit = existing.iterate();
            if ((try eit.next(io)) != null) return error.OutputDirectoryExists;
            out_existed_empty = true;
        } else |err| switch (err) {
            error.FileNotFound => {},
            else => return err,
        }
        if (!out_existed_empty) try std.Io.Dir.cwd().createDirPath(io, out_dir);
        errdefer std.Io.Dir.cwd().deleteTree(io, out_dir) catch {};

        var arena_state = std.heap.ArenaAllocator.init(allocator);
        defer arena_state.deinit();
        const arena = arena_state.allocator();
        const total_source_bytes = shell.totalSourceBytes();
        var full_copy_checked = false;
        const out_probe = if (std.fs.path.dirname(out_dir)) |p| p else ".";
        try cloneTree(
            arena,
            allocator,
            io,
            shell.checkpoint_dir,
            out_dir,
            &full_copy_checked,
            total_source_bytes,
            out_probe,
        );
        try patchQadConfig(allocator, io, out_dir);

        const shard_files = try allocator.alloc(?std.Io.File, shell.sf.shards.len);
        errdefer allocator.free(shard_files);
        for (shard_files) |*slot| slot.* = null;
        const src_dup = try allocator.dupe(u8, shell.checkpoint_dir);
        errdefer allocator.free(src_dup);
        const out_dup = try allocator.dupe(u8, out_dir);
        errdefer allocator.free(out_dup);
        return .{
            .allocator = allocator,
            .io = io,
            .src_dir = src_dup,
            .out_dir = out_dup,
            .shard_files = shard_files,
            .tensor_count = shell.sf.tensors.len,
            .updated_row_scales = 0,
            .updated_cb3_fields = 0,
            .committed = false,
        };
    }

    pub fn resumeExisting(
        allocator: Allocator,
        io: std.Io,
        shell: *const ModelShell,
        out_dir: []const u8,
        updated_row_scales: usize,
        updated_cb3_fields: usize,
    ) !CheckpointExporter {
        if (out_dir.len == 0) return error.InvalidOutputDirectory;
        var existing = try openDirFlex(io, out_dir, false);
        existing.close(io);
        for (shell.sf.shards) |shard| {
            const rel = relativeShardPath(shell.checkpoint_dir, shard.path);
            const out_path = try std.fs.path.join(allocator, &.{ out_dir, rel });
            defer allocator.free(out_path);
            const f = try openFileReadWrite(io, out_path);
            defer f.close(io);
            const len = try f.length(io);
            if (len != shard.mapped.len) return error.CorruptResumeOutputDirectory;
        }
        const shard_files = try allocator.alloc(?std.Io.File, shell.sf.shards.len);
        errdefer allocator.free(shard_files);
        for (shard_files) |*slot| slot.* = null;
        const src_dup = try allocator.dupe(u8, shell.checkpoint_dir);
        errdefer allocator.free(src_dup);
        const out_dup = try allocator.dupe(u8, out_dir);
        errdefer allocator.free(out_dup);
        return .{
            .allocator = allocator,
            .io = io,
            .src_dir = src_dup,
            .out_dir = out_dup,
            .shard_files = shard_files,
            .tensor_count = shell.sf.tensors.len,
            .updated_row_scales = updated_row_scales,
            .updated_cb3_fields = updated_cb3_fields,
            .committed = false,
            .keep_on_error = true,
        };
    }

    pub fn syncShards(self: *CheckpointExporter) !void {
        for (self.shard_files) |slot| {
            if (slot) |f| try f.sync(self.io);
        }
    }

    fn closeShardFiles(self: *CheckpointExporter) void {
        for (self.shard_files) |*slot| {
            if (slot.*) |f| {
                f.close(self.io);
                slot.* = null;
            }
        }
    }

    pub fn deinit(self: *CheckpointExporter) void {
        self.closeShardFiles();
        self.allocator.free(self.shard_files);
        if (!self.committed and !self.keep_on_error) {
            std.Io.Dir.cwd().deleteTree(self.io, self.out_dir) catch {};
        }
        self.allocator.free(self.src_dir);
        self.allocator.free(self.out_dir);
        self.* = undefined;
    }

    fn writePatch(self: *CheckpointExporter, shell: *const ModelShell, meta: *const TensorMeta, bytes: []const u8) !void {
        if (bytes.len != meta.data_off_end - meta.data_off_start) return error.InvalidPatchLength;
        const shard_idx = meta.shard;
        if (shard_idx >= shell.sf.shards.len or shard_idx >= self.shard_files.len) {
            return error.InvalidShardIndex;
        }
        if (self.shard_files[shard_idx] == null) {
            const rel = relativeShardPath(self.src_dir, shell.sf.shards[shard_idx].path);
            const out_path = try std.fs.path.join(self.allocator, &.{ self.out_dir, rel });
            defer self.allocator.free(out_path);
            self.shard_files[shard_idx] = try openFileReadWrite(self.io, out_path);
        }
        const out_file = self.shard_files[shard_idx].?;
        const offset: u64 = @intCast(shell.sf.shards[shard_idx].payload_start + meta.data_off_start);
        try out_file.writePositionalAll(self.io, bytes, offset);
    }

    pub fn patchLayer(
        self: *CheckpointExporter,
        shell: *const ModelShell,
        entries: []const ExportEntry,
        overlay: *const QadOverlay,
    ) !void {
        var arena_state = std.heap.ArenaAllocator.init(self.allocator);
        defer arena_state.deinit();
        const arena = arena_state.allocator();
        for (entries) |*entry| {
            const patch = overlay.getPatch(entry.base) orelse return error.MissingQadPatch;
            const rs_name = try std.fmt.allocPrint(arena, "{s}{s}", .{ entry.base, SUF_ROW_SCALE });
            const rs_meta = shell.sf.get(rs_name) orelse return error.MissingHi2V6Tensor;
            if (rs_meta.ndim != 1 or rs_meta.shape[0] != patch.row_scale.len) {
                return error.UnexpectedTensorShape;
            }
            if (rs_meta.dtype == null or rs_meta.dtype.? != .f32) return error.InvalidHi2V6RowScale;
            const rs_bytes = try arena.alloc(u8, patch.row_scale.len * 4);
            for (patch.row_scale, 0..) |v, i| {
                std.mem.writeInt(u32, rs_bytes[i * 4 ..][0..4], @bitCast(v), .little);
            }
            try self.writePatch(shell, rs_meta, rs_bytes);
            self.updated_row_scales += 1;

            if (!entry.has_cb3) continue;
            if (patch.cb3_a) |ca| {
                const a_name = try std.fmt.allocPrint(arena, "{s}{s}", .{ entry.base, SUF_CB3_A });
                const a_meta = shell.sf.get(a_name) orelse return error.MissingHi2V6Tensor;
                if (a_meta.ndim != 1 or a_meta.shape[0] != 8) return error.InvalidHi2V6Cb3Shape;
                var abytes: [8]u8 = undefined;
                for (0..8) |i| abytes[i] = @bitCast(ca[i]);
                try self.writePatch(shell, a_meta, &abytes);
                self.updated_cb3_fields += 1;
            }
            if (patch.cb3_b) |cb| {
                const b_name = try std.fmt.allocPrint(arena, "{s}{s}", .{ entry.base, SUF_CB3_B });
                const b_meta = shell.sf.get(b_name) orelse return error.MissingHi2V6Tensor;
                if (b_meta.ndim != 1 or b_meta.shape[0] != 8) return error.InvalidHi2V6Cb3Shape;
                var bbytes: [8]u8 = undefined;
                for (0..8) |i| bbytes[i] = @bitCast(cb[i]);
                try self.writePatch(shell, b_meta, &bbytes);
                self.updated_cb3_fields += 1;
            }
        }
    }

    pub fn verifyRowScaleCount(self: *const CheckpointExporter, expected: usize) !void {
        if (self.updated_row_scales != expected) return error.MissingHi2V6Tensor;
    }

    pub fn finish(self: *CheckpointExporter) !ExportResult {
        self.closeShardFiles();
        self.committed = true;
        return .{
            .tensor_count = self.tensor_count,
            .updated_row_scales = self.updated_row_scales,
            .updated_cb3_fields = self.updated_cb3_fields,
        };
    }
};

fn loadQadSlotWithOverlay(
    allocator: Allocator,
    sf: *const SafetensorsFile,
    slot: QadSlot,
    rows: usize,
    cols: usize,
    qmeta: QuantMeta,
    qopts: qad.QadInitOptions,
    overlay: *const QadOverlay,
) !qad.QadLinear {
    var arena_state = std.heap.ArenaAllocator.init(allocator);
    defer arena_state.deinit();
    const data = try loadQadViewData(arena_state.allocator(), sf, slot.base, rows, cols, qmeta);
    var slot_qopts = qopts;
    slot_qopts.tune_cb3 = qopts.tune_cb3 and slot.has_cb3;
    var qm = try initQadFromViewData(allocator, &data, rows, cols, qmeta, slot_qopts);
    errdefer qm.deinit();
    try overlay.applyToQadRows(slot.base, 0, &qm);
    return qm;
}

fn loadQadGroupsWithOverlay(
    allocator: Allocator,
    sf: *const SafetensorsFile,
    slot: QadSlot,
    total_rows: usize,
    o_groups: usize,
    group_rank: usize,
    cols: usize,
    qmeta: QuantMeta,
    qopts: qad.QadInitOptions,
    overlay: *const QadOverlay,
) ![]qad.QadLinear {
    var arena_state = std.heap.ArenaAllocator.init(allocator);
    defer arena_state.deinit();
    const full = try loadQadViewData(arena_state.allocator(), sf, slot.base, total_rows, cols, qmeta);
    var slot_qopts = qopts;
    slot_qopts.tune_cb3 = qopts.tune_cb3 and slot.has_cb3;
    const arr = try allocator.alloc(qad.QadLinear, o_groups);
    var built: usize = 0;
    errdefer {
        for (0..built) |i| arr[i].deinit();
        allocator.free(arr);
    }
    for (0..o_groups) |g| {
        const gd = try rowGroupViewData(arena_state.allocator(), &full, g, group_rank, cols, qmeta);
        arr[g] = try initQadFromViewData(allocator, &gd, group_rank, cols, qmeta, slot_qopts);
        built = g + 1;
        try overlay.applyToQadRows(slot.base, g * group_rank, &arr[g]);
    }
    return arr;
}

fn appendExportEntryFromLayer(
    allocator: Allocator,
    list: *std.ArrayList(ExportEntry),
    layer: *const ds_layer.Layer,
    li: usize,
    kind: ExportKind,
    expert: usize,
    slot: QadSlot,
) !void {
    var tmp = ExportEntry{
        .base = slot.base,
        .layer_index = li,
        .kind = kind,
        .expert = expert,
        .has_cb3 = slot.has_cb3,
        .initial_cb3 = null,
    };
    var gbuf: [8]*qad.QadLinear = undefined;
    tmp.initial_cb3 = try entryCb3ForLayer(layer, &tmp, gbuf[0..]);
    try list.append(allocator, tmp);
}

fn appendLayerExportsFromLayer(
    allocator: Allocator,
    list: *std.ArrayList(ExportEntry),
    layer: *const ds_layer.Layer,
    li: usize,
    sl: *const LayerSlots,
) !void {
    try appendExportEntryFromLayer(allocator, list, layer, li, .q_a, 0, sl.q_a.?);
    try appendExportEntryFromLayer(allocator, list, layer, li, .q_b, 0, sl.q_b.?);
    try appendExportEntryFromLayer(allocator, list, layer, li, .kv_a, 0, sl.kv_a.?);
    if (sl.kv_b) |slot| {
        try appendExportEntryFromLayer(allocator, list, layer, li, .kv_b, 0, slot);
    }
    try appendExportEntryFromLayer(allocator, list, layer, li, .o_a_groups, 0, sl.o_a.?);
    try appendExportEntryFromLayer(allocator, list, layer, li, .o_b, 0, sl.o_b.?);
    try appendExportEntryFromLayer(allocator, list, layer, li, .shared_gate, 0, sl.shared_gate.?);
    try appendExportEntryFromLayer(allocator, list, layer, li, .shared_up, 0, sl.shared_up.?);
    try appendExportEntryFromLayer(allocator, list, layer, li, .shared_down, 0, sl.shared_down.?);
    for (sl.experts, 0..) |es, e| {
        try appendExportEntryFromLayer(allocator, list, layer, li, .expert_gate, e, es.gate.?);
        try appendExportEntryFromLayer(allocator, list, layer, li, .expert_up, e, es.up.?);
        try appendExportEntryFromLayer(allocator, list, layer, li, .expert_down, e, es.down.?);
    }
}

/// Loads exactly one decoder layer into RAM (using the page allocator so the
/// ~50 GiB expert buffers return to the OS on `deinit`). No all-layer
/// `[]ds_layer.Layer` is ever built on the streaming path.
pub const LayerLoader = struct {
    export_allocator: Allocator,
    layer_index: usize,
    layer: ds_layer.Layer,
    exports: []ExportEntry,
    cb3_source: std.AutoHashMap(*const qad.QadLinear, void),
    mhc: LayerMhc,

    pub fn load(
        shell: *const ModelShell,
        layer_index: usize,
        overlay: *const QadOverlay,
    ) !LayerLoader {
        if (layer_index >= shell.slots.len) return error.LayerIndexOutOfRange;
        const sl = &shell.slots[layer_index];
        if (sl.experts.len == 0) return error.MissingTensor;

        const export_alloc = shell.allocator;
        const layer_alloc = std.heap.page_allocator;
        var layer_arena_state = std.heap.ArenaAllocator.init(shell.allocator);
        defer layer_arena_state.deinit();
        const la = layer_arena_state.allocator();

        var p = LayerInProgress{ .allocator = layer_alloc };
        errdefer p.deinit();

        var layer_cfg_li = try buildLayerConfigAt(&shell.cfg, shell.quant, layer_index);
        const resolved_sparse = try validateSparseLayerSlots(shell.slots, layer_index, &shell.cfg, layer_cfg_li);
        const rslots = resolved_sparse.slots;
        if (resolved_sparse.has_sparse) {
            layer_cfg_li.sparse_mla = true;
            layer_cfg_li.is_kv_source = resolved_sparse.is_kv_source;
            layer_cfg_li.is_index_source = resolved_sparse.is_index_source;
            layer_cfg_li.indexer_topk = if (resolved_sparse.has_indexer) shell.cfg.index_topk else 0;
            try layer_cfg_li.validate();
            p.production = try loadLayerSparseProduction(layer_alloc, la, &shell.sf, &rslots, layer_cfg_li, shell.quant);
        }
        const shape = buildLayerShape(layer_cfg_li);

        p.input_norm = try loadDenseF32Exact(layer_alloc, &shell.sf, sl.input_norm orelse return error.MissingTensor, &.{shape.hidden});
        p.post_norm = try loadDenseF32Exact(layer_alloc, &shell.sf, sl.post_norm orelse return error.MissingTensor, &.{shape.hidden});
        p.q_norm = try loadDenseF32Exact(layer_alloc, &shell.sf, sl.q_norm orelse return error.MissingTensor, &.{shape.q_lora});
        p.kv_norm = try loadDenseF32Exact(layer_alloc, &shell.sf, sl.kv_norm orelse return error.MissingTensor, &.{shape.kv_lora});
        p.router_weight = try loadDenseF32Exact(layer_alloc, &shell.sf, sl.router_gate orelse return error.MissingTensor, &.{ shape.num_experts, shape.hidden });
        p.router_bias = try loadDenseF32Exact(layer_alloc, &shell.sf, sl.router_bias orelse return error.MissingTensor, &.{shape.num_experts});

        p.q_a = try loadQadSlotWithOverlay(layer_alloc, &shell.sf, sl.q_a orelse return error.MissingTensor, shape.q_lora, shape.pad_hidden, shell.quant, shell.qad_options, overlay);
        p.q_b = try loadQadSlotWithOverlay(layer_alloc, &shell.sf, sl.q_b orelse return error.MissingTensor, shape.q_proj_rows, shape.pad_q_lora, shell.quant, shell.qad_options, overlay);
        p.kv_a = try loadQadSlotWithOverlay(layer_alloc, &shell.sf, sl.kv_a orelse return error.MissingTensor, shape.kv_a_rows, shape.pad_hidden, shell.quant, shell.qad_options, overlay);
        if (sl.kv_b) |slot| {
            p.kv_b = try loadQadSlotWithOverlay(layer_alloc, &shell.sf, slot, shape.kv_b_rows, shape.pad_kv_lora, shell.quant, shell.qad_options, overlay);
        } else if (layer_cfg_li.sparse_mla) {
            p.kv_b = try emptyQadLinear(layer_alloc);
        } else {
            return error.MissingTensor;
        }
        p.o_a = try loadQadGroupsWithOverlay(layer_alloc, &shell.sf, sl.o_a orelse return error.MissingTensor, shape.o_lora, shape.o_groups, shape.group_rank, shape.pad_group_in, shell.quant, shell.qad_options, overlay);
        p.o_a_built = shape.o_groups;
        p.o_b = try loadQadSlotWithOverlay(layer_alloc, &shell.sf, sl.o_b orelse return error.MissingTensor, shape.hidden, shape.pad_o_lora, shell.quant, shell.qad_options, overlay);
        p.shared_gate = try loadQadSlotWithOverlay(layer_alloc, &shell.sf, sl.shared_gate orelse return error.MissingTensor, shape.shared_inter, shape.pad_hidden, shell.quant, shell.qad_options, overlay);
        p.shared_up = try loadQadSlotWithOverlay(layer_alloc, &shell.sf, sl.shared_up orelse return error.MissingTensor, shape.shared_inter, shape.pad_hidden, shell.quant, shell.qad_options, overlay);
        p.shared_down = try loadQadSlotWithOverlay(layer_alloc, &shell.sf, sl.shared_down orelse return error.MissingTensor, shape.hidden, shape.pad_shared_inter, shell.quant, shell.qad_options, overlay);

        {
            // Keep compressed q_i8 while loading experts; BatchedExpertsV6
            // copies effective weights and immediately frees child buffers.
            // This avoids holding both ~50 GiB f32 w_eff caches and ~50 GiB
            // batched w_gu/w_dn at the same time.
            var expert_qopts = shell.qad_options;
            expert_qopts.precache_weight_f32 = false;
            const eq = try layer_alloc.alloc(qad.QadLinear, shape.num_experts * 3);
            p.expert_qads = eq;
            p.expert_built = 0;
            for (0..shape.num_experts) |e| {
                const es = &sl.experts[e];
                const gate_slot = es.gate orelse return error.MissingTensor;
                eq[e * 3] = try loadQadSlotWithOverlay(layer_alloc, &shell.sf, gate_slot, shape.expert_inter, shape.expert_h, shell.quant, expert_qopts, overlay);
                p.expert_built = e * 3 + 1;
                const up_slot = es.up orelse return error.MissingTensor;
                eq[e * 3 + 1] = try loadQadSlotWithOverlay(layer_alloc, &shell.sf, up_slot, shape.expert_inter, shape.expert_h, shell.quant, expert_qopts, overlay);
                p.expert_built = e * 3 + 2;
                const dn_slot = es.down orelse return error.MissingTensor;
                eq[e * 3 + 2] = try loadQadSlotWithOverlay(layer_alloc, &shell.sf, dn_slot, shape.hidden, shape.expert_inter, shell.quant, expert_qopts, overlay);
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
            const act = qad.Activation{ .clamped_swiglu = layer_cfg_li.swiglu_limit };
            if (qad.canBatchV6Experts(projs)) {
                p.batched = try qad.BatchedExpertsV6.init(layer_alloc, projs, act, true, true);
            } else {
                p.batched = try qad.BatchedExpertsV6.initUnbatched(layer_alloc, projs, act, true, true);
            }
        }

        var loaded_layer = p.moveInto(layer_cfg_li, shape);
        errdefer loaded_layer.deinit();

        var exports_list = std.ArrayList(ExportEntry).empty;
        errdefer exports_list.deinit(export_alloc);
        try appendLayerExportsFromLayer(export_alloc, &exports_list, &loaded_layer, layer_index, sl);
        const exports = try exports_list.toOwnedSlice(export_alloc);
        errdefer export_alloc.free(exports);

        var cb3_source = std.AutoHashMap(*const qad.QadLinear, void).init(export_alloc);
        errdefer cb3_source.deinit();
        for (exports) |*e| {
            if (!e.has_cb3) continue;
            switch (e.kind) {
                .o_a_groups => {
                    for (loaded_layer.o_a) |*qm| try cb3_source.put(qm, {});
                },
                else => {
                    var gbuf: [1]*qad.QadLinear = @splat(undefined);
                    const qms = entryQmsFromLayer(&loaded_layer, e, gbuf[0..]);
                    try cb3_source.put(qms[0], {});
                },
            }
        }
        if (loaded_layer.batched.isUnbatched()) {
            for (loaded_layer.batched.child_projs, 0..) |ex, e| {
                loaded_layer.batched.setCb3GradEnabled(e, 0, cb3_source.contains(ex.gate));
                loaded_layer.batched.setCb3GradEnabled(e, 1, cb3_source.contains(ex.up));
                loaded_layer.batched.setCb3GradEnabled(e, 2, cb3_source.contains(ex.down));
            }
        }

        var mhc = try loadLayerMhc(layer_alloc, &shell.sf, sl, shell.cfg.mixHc(), shell.cfg.hcDim());
        errdefer mhc.deinit();

        return .{
            .export_allocator = export_alloc,
            .layer_index = layer_index,
            .layer = loaded_layer,
            .exports = exports,
            .cb3_source = cb3_source,
            .mhc = mhc,
        };
    }

    pub fn deinit(self: *LayerLoader) void {
        self.cb3_source.deinit();
        self.export_allocator.free(self.exports);
        self.layer.deinit();
        self.mhc.deinit();
        self.* = undefined;
    }

    /// Weighted tile bpw from the PTQ `tile_code_id` planes actually loaded
    /// for this layer. Used by QAD to pick the matching low/high-bitrate LR
    /// instead of applying one global target to every layer.
    pub fn effectiveCodeBpw(self: *const LayerLoader) !f64 {
        var weighted: f64 = 0.0;
        var tile_count: usize = 0;
        const qls = [_]*const qad.QadLinear{
            &self.layer.q_a,
            &self.layer.q_b,
            &self.layer.kv_a,
            &self.layer.kv_b,
            &self.layer.o_b,
            &self.layer.shared_gate,
            &self.layer.shared_up,
            &self.layer.shared_down,
        };
        for (qls) |ql| {
            for (ql.tile_code_id) |cid| {
                const spec = try hi2_v6.codeSpec(cid);
                weighted += @as(f64, @floatFromInt(spec.bpw_x100));
                tile_count += 1;
            }
        }
        for (self.layer.o_a) |*ql| {
            for (ql.tile_code_id) |cid| {
                const spec = try hi2_v6.codeSpec(cid);
                weighted += @as(f64, @floatFromInt(spec.bpw_x100));
                tile_count += 1;
            }
        }
        for (self.layer.expert_qads) |*ql| {
            for (ql.tile_code_id) |cid| {
                const spec = try hi2_v6.codeSpec(cid);
                weighted += @as(f64, @floatFromInt(spec.bpw_x100));
                tile_count += 1;
            }
        }
        if (tile_count == 0) return error.MissingHi2V6Tensor;
        return weighted / (@as(f64, @floatFromInt(tile_count)) * 100.0);
    }
    pub fn exportEntryCount(self: *const LayerLoader) usize {
        return self.exports.len;
    }

    pub fn commitPatch(
        self: *LayerLoader,
        shell: *const ModelShell,
        overlay: *QadOverlay,
        exporter: *CheckpointExporter,
    ) !void {
        self.layer.batched.syncToWrapped();
        try overlay.putLayer(self.exports, &self.layer);
        try exporter.patchLayer(shell, self.exports, overlay);
    }
};

const ShellSeamGates = struct {
    post_mix: []f32,
    comb_mix: []f32,
    pre_mix: []f32,

    fn deinit(self: *ShellSeamGates, allocator: Allocator) void {
        allocator.free(self.post_mix);
        allocator.free(self.comb_mix);
        allocator.free(self.pre_mix);
        self.* = undefined;
    }
};

fn computeShellSeamGates(
    cfg: *const ds_cfg.Config,
    allocator: Allocator,
    residual: []const f32,
    fn_mat: []const f32,
    hc_scale: []const f32,
    hc_base: []const f32,
    tokens: usize,
) !ShellSeamGates {
    const T = tokens;
    const hc = cfg.hc_mult;
    const H = cfg.hidden_size;
    if (T == 0 or hc == 0 or H == 0) return error.InvalidShape;
    const n = hc * H;
    const mix = 2 * hc + hc * hc;
    const mat = hc * hc;
    if (residual.len != T * n) return error.InvalidShape;
    if (fn_mat.len != mix * n) return error.InvalidShape;
    if (hc_scale.len != 3 or hc_base.len != mix) return error.InvalidShape;

    const post_mix = try allocator.alloc(f32, T * hc);
    errdefer allocator.free(post_mix);
    const comb_mix = try allocator.alloc(f32, T * mat);
    errdefer allocator.free(comb_mix);
    const pre_mix = try allocator.alloc(f32, T * hc);
    errdefer allocator.free(pre_mix);

    const eps_f: f64 = @floatCast(cfg.hc_eps);
    const n_f: f64 = @floatFromInt(n);
    const rms_eps: f64 = @floatCast(cfg.rms_norm_eps);
    const pre_eps: f64 = @floatCast(cfg.hc_eps);
    const post_mult: f64 = @floatCast(cfg.hc_post_alpha);
    const s0: f64 = @floatCast(hc_scale[0]);
    const s1: f64 = @floatCast(hc_scale[1]);
    const s2: f64 = @floatCast(hc_scale[2]);
    const sinkhorn_iters = cfg.hc_sinkhorn_iters;

    if (hc <= 16 and mix <= 512 and mat <= 256) {
        const Ctx = struct {
            residual: []const f32,
            fn_mat: []const f32,
            hc_base: []const f32,
            post_mix: []f32,
            comb_mix: []f32,
            pre_mix: []f32,
            n: usize,
            hc: usize,
            mix: usize,
            mat: usize,
            n_f: f64,
            rms_eps: f64,
            eps_f: f64,
            pre_eps: f64,
            post_mult: f64,
            s0: f64,
            s1: f64,
            s2: f64,
            sinkhorn_iters: usize,

            fn run(c: @This(), t0: usize, t1: usize) void {
                var mixes_buf: [512]f64 = undefined;
                var logits_buf: [256]f64 = undefined;
                var scratch_buf: [256]f64 = undefined;
                var sums_buf: [16]f64 = undefined;
                const mixes = mixes_buf[0..c.mix];
                const comb_logits = logits_buf[0..c.mat];
                const comb_scratch = scratch_buf[0..c.mat];
                const sums = sums_buf[0..c.hc];
                for (t0..t1) |t| {
                    const x = c.residual[t * c.n ..][0..c.n];
                    var sq0: @Vector(4, f64) = @splat(0.0);
                    var sq1: @Vector(4, f64) = @splat(0.0);
                    var i: usize = 0;
                    while (i + 8 <= c.n) : (i += 8) {
                        const v0: @Vector(4, f64) = @floatCast(@as(@Vector(4, f32), x[i..][0..4].*));
                        const v1: @Vector(4, f64) = @floatCast(@as(@Vector(4, f32), x[i + 4 ..][0..4].*));
                        sq0 = @mulAdd(@Vector(4, f64), v0, v0, sq0);
                        sq1 = @mulAdd(@Vector(4, f64), v1, v1, sq1);
                    }
                    var sq: f64 = @reduce(.Add, sq0 + sq1);
                    while (i < c.n) : (i += 1) {
                        const vf: f64 = @floatCast(x[i]);
                        sq += vf * vf;
                    }
                    const inv_rms = 1.0 / @sqrt(sq / c.n_f + c.rms_eps);
                    for (0..c.mix) |m| {
                        const frow = c.fn_mat[m * c.n ..][0..c.n];
                        var d0: @Vector(4, f64) = @splat(0.0);
                        var d1: @Vector(4, f64) = @splat(0.0);
                        var k: usize = 0;
                        while (k + 8 <= c.n) : (k += 8) {
                            const x0: @Vector(4, f64) = @floatCast(@as(@Vector(4, f32), x[k..][0..4].*));
                            const f0: @Vector(4, f64) = @floatCast(@as(@Vector(4, f32), frow[k..][0..4].*));
                            const x1: @Vector(4, f64) = @floatCast(@as(@Vector(4, f32), x[k + 4 ..][0..4].*));
                            const f1: @Vector(4, f64) = @floatCast(@as(@Vector(4, f32), frow[k + 4 ..][0..4].*));
                            d0 = @mulAdd(@Vector(4, f64), x0, f0, d0);
                            d1 = @mulAdd(@Vector(4, f64), x1, f1, d1);
                        }
                        var dot: f64 = @reduce(.Add, d0 + d1);
                        while (k < c.n) : (k += 1) {
                            dot += @as(f64, @floatCast(x[k])) * @as(f64, @floatCast(frow[k]));
                        }
                        const scale_g = if (m < c.hc) c.s0 else if (m < 2 * c.hc) c.s1 else c.s2;
                        mixes[m] = dot * inv_rms * scale_g + @as(f64, @floatCast(c.hc_base[m]));
                    }
                    for (0..c.hc) |h| {
                        c.pre_mix[t * c.hc + h] = @floatCast(Model.sigmoidF64(mixes[h]) + c.pre_eps);
                        c.post_mix[t * c.hc + h] = @floatCast(Model.sigmoidF64(mixes[c.hc + h]) * c.post_mult);
                    }
                    for (0..c.mat) |idx| comb_logits[idx] = mixes[2 * c.hc + idx];
                    Model.sinkhornForward(
                        comb_logits,
                        comb_scratch,
                        c.hc,
                        c.sinkhorn_iters,
                        c.eps_f,
                        sums,
                    );
                    for (0..c.mat) |idx| c.comb_mix[t * c.mat + idx] = @floatCast(comb_scratch[idx]);
                }
            }
        };
        qad.runParallelRows(
            T,
            T * mix * n,
            Ctx{
                .residual = residual,
                .fn_mat = fn_mat,
                .hc_base = hc_base,
                .post_mix = post_mix,
                .comb_mix = comb_mix,
                .pre_mix = pre_mix,
                .n = n,
                .hc = hc,
                .mix = mix,
                .mat = mat,
                .n_f = n_f,
                .rms_eps = rms_eps,
                .eps_f = eps_f,
                .pre_eps = pre_eps,
                .post_mult = post_mult,
                .s0 = s0,
                .s1 = s1,
                .s2 = s2,
                .sinkhorn_iters = sinkhorn_iters,
            },
            Ctx.run,
        );
        return .{ .post_mix = post_mix, .comb_mix = comb_mix, .pre_mix = pre_mix };
    }

    const mixes = try allocator.alloc(f64, mix);
    defer allocator.free(mixes);
    const comb_logits = try allocator.alloc(f64, mat);
    defer allocator.free(comb_logits);
    const comb_scratch = try allocator.alloc(f64, mat);
    defer allocator.free(comb_scratch);
    const sums = try allocator.alloc(f64, hc);
    defer allocator.free(sums);

    for (0..T) |t| {
        const x = residual[t * n ..][0..n];
        var sq: f64 = 0.0;
        for (x) |v| {
            const vf: f64 = @floatCast(v);
            sq += vf * vf;
        }
        const inv_rms = 1.0 / @sqrt(sq / n_f + rms_eps);
        for (0..mix) |m| {
            const frow = fn_mat[m * n ..][0..n];
            var dot: f64 = 0.0;
            for (x, frow) |xv, fv| dot += @as(f64, @floatCast(xv)) * @as(f64, @floatCast(fv));
            const scale_g = if (m < hc) s0 else if (m < 2 * hc) s1 else s2;
            mixes[m] = dot * inv_rms * scale_g + @as(f64, @floatCast(hc_base[m]));
        }
        for (0..hc) |h| {
            pre_mix[t * hc + h] = @floatCast(Model.sigmoidF64(mixes[h]) + pre_eps);
            post_mix[t * hc + h] = @floatCast(Model.sigmoidF64(mixes[hc + h]) * post_mult);
        }
        for (0..mat) |idx| comb_logits[idx] = mixes[2 * hc + idx];
        Model.sinkhornForward(
            comb_logits,
            comb_scratch,
            hc,
            sinkhorn_iters,
            eps_f,
            sums,
        );
        for (0..mat) |idx| comb_mix[t * mat + idx] = @floatCast(comb_scratch[idx]);
    }
    return .{ .post_mix = post_mix, .comb_mix = comb_mix, .pre_mix = pre_mix };
}

fn postStreamsInPlace(
    allocator: Allocator,
    x: []const f32,
    residual: []f32,
    post_mix: []const f32,
    comb_mix: []const f32,
    tokens: usize,
    hc: usize,
    hidden: usize,
) !void {
    if (tokens == 0 or hc == 0 or hidden == 0) return error.InvalidShape;
    if (x.len != tokens * hidden) return error.InvalidShape;
    if (residual.len != tokens * hc * hidden) return error.InvalidShape;
    if (post_mix.len != tokens * hc) return error.InvalidShape;
    if (comb_mix.len != tokens * hc * hc) return error.InvalidShape;
    if (hc <= 16) {
        const Ctx = struct {
            x: []const f32,
            residual: []f32,
            post_mix: []const f32,
            comb_mix: []const f32,
            hc: usize,
            hidden: usize,
            fn run(c: @This(), t0: usize, t1: usize) void {
                const dim_h = c.hidden;
                const n_hc = c.hc;
                var res_cols: [16]@Vector(4, f64) = undefined;
                var out_cols: [16]@Vector(4, f64) = undefined;
                var res_scalar: [16]f64 = undefined;
                for (t0..t1) |t| {
                    const xt = c.x[t * dim_h ..][0..dim_h];
                    const rt = c.residual[t * n_hc * dim_h ..][0 .. n_hc * dim_h];
                    const pt = c.post_mix[t * n_hc ..][0..n_hc];
                    const ct = c.comb_mix[t * n_hc * n_hc ..][0 .. n_hc * n_hc];
                    var d: usize = 0;
                    while (d + 4 <= dim_h) : (d += 4) {
                        const xv: @Vector(4, f64) = @floatCast(@as(@Vector(4, f32), xt[d..][0..4].*));
                        for (0..n_hc) |i| {
                            res_cols[i] = @floatCast(@as(@Vector(4, f32), rt[i * dim_h + d ..][0..4].*));
                        }
                        for (0..n_hc) |j| {
                            const pv: @Vector(4, f64) = @splat(@floatCast(pt[j]));
                            var acc = pv * xv;
                            for (0..n_hc) |i| {
                                const cv: @Vector(4, f64) = @splat(@floatCast(ct[i * n_hc + j]));
                                acc = @mulAdd(@Vector(4, f64), cv, res_cols[i], acc);
                            }
                            out_cols[j] = acc;
                        }
                        for (0..n_hc) |j| {
                            rt[j * dim_h + d ..][0..4].* = @as(@Vector(4, f32), @floatCast(out_cols[j]));
                        }
                    }
                    while (d < dim_h) : (d += 1) {
                        const xd: f64 = @floatCast(xt[d]);
                        for (0..n_hc) |i| res_scalar[i] = @floatCast(rt[i * dim_h + d]);
                        for (0..n_hc) |j| {
                            var acc: f64 = @as(f64, @floatCast(pt[j])) * xd;
                            for (0..n_hc) |i| {
                                acc += @as(f64, @floatCast(ct[i * n_hc + j])) * res_scalar[i];
                            }
                            rt[j * dim_h + d] = @floatCast(acc);
                        }
                    }
                }
            }
        };
        qad.runParallelRows(
            tokens,
            tokens * hc * hidden * hc,
            Ctx{
                .x = x,
                .residual = residual,
                .post_mix = post_mix,
                .comb_mix = comb_mix,
                .hc = hc,
                .hidden = hidden,
            },
            Ctx.run,
        );
        return;
    }
    const scratch = try allocator.alloc(f32, hc * hidden);
    defer allocator.free(scratch);
    for (0..tokens) |t| {
        for (0..hc) |j| {
            const post_v: f64 = @floatCast(post_mix[t * hc + j]);
            for (0..hidden) |d| {
                var acc: f64 = post_v * @as(f64, x[t * hidden + d]);
                for (0..hc) |i| {
                    acc += @as(f64, comb_mix[(t * hc + i) * hc + j]) *
                        @as(f64, residual[(t * hc + i) * hidden + d]);
                }
                scratch[j * hidden + d] = @floatCast(acc);
            }
        }
        @memcpy(residual[t * hc * hidden ..][0 .. hc * hidden], scratch);
    }
}

/// Streaming production shell: parses the checkpoint once, owns metadata and
/// slots, and loads one decoder layer at a time through `LayerLoader`. It
/// never materializes an all-layer `[]ds_layer.Layer` or an all-window input
/// batch.
pub const ModelShell = struct {
    allocator: Allocator,
    checkpoint_dir: []u8,
    cfg: ds_cfg.Config,
    config_bytes: []u8,
    quant: QuantMeta,
    sf: SafetensorsFile,
    slots_arena: std.heap.ArenaAllocator,
    slots: []LayerSlots,
    qad_options: qad.QadInitOptions,
    embed_weight: []f32,

    pub fn init(
        allocator: Allocator,
        io: std.Io,
        checkpoint_dir: []const u8,
        options: Options,
    ) !ModelShell {
        if (checkpoint_dir.len == 0) return error.InvalidCheckpointDirectory;
        const dir_dup = try allocator.dupe(u8, checkpoint_dir);
        errdefer allocator.free(dir_dup);
        const cfg_path = try std.fs.path.join(allocator, &.{ checkpoint_dir, "config.json" });
        defer allocator.free(cfg_path);
        const config_bytes = try std.Io.Dir.cwd().readFileAlloc(io, cfg_path, allocator, .limited(4 << 20));
        errdefer allocator.free(config_bytes);
        var cfg = try ds_cfg.parse(allocator, config_bytes);
        errdefer cfg.deinit();
        const qmeta = try parseQuantMeta(allocator, config_bytes);

        for (0..cfg.num_hidden_layers) |li| {
            if (!cfg.isMoeLayer(li)) return error.UnsupportedDenseLayer;
        }

        var sf = try SafetensorsFile.openCheckpoint(allocator, io, checkpoint_dir);
        errdefer sf.deinit();

        var slots_arena = std.heap.ArenaAllocator.init(allocator);
        errdefer slots_arena.deinit();
        const ia = slots_arena.allocator();
        const slots = try ia.alloc(LayerSlots, cfg.num_hidden_layers);
        for (slots) |*s| s.* = .{};
        var model_slots = ModelDenseSlots{};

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
            try assignDenseSlot(slots, &model_slots, info, tm.name);
        }

        for (0..cfg.num_hidden_layers) |li| {
            const lc = try buildLayerConfigAt(&cfg, qmeta, li);
            const sl = &slots[li];
            if (sl.experts.len != cfg.n_routed_experts) return error.MissingTensor;
            if (sl.q_a == null or sl.q_b == null or sl.kv_a == null or
                sl.o_a == null or sl.o_b == null or
                sl.shared_gate == null or sl.shared_up == null or sl.shared_down == null or
                sl.input_norm == null or sl.post_norm == null or sl.q_norm == null or sl.kv_norm == null or
                sl.router_gate == null or sl.router_bias == null or
                sl.hc_attn_fn == null or sl.hc_attn_base == null or sl.hc_attn_scale == null or
                sl.hc_ffn_fn == null or sl.hc_ffn_base == null or sl.hc_ffn_scale == null)
            {
                return error.MissingTensor;
            }
            for (sl.experts) |es| {
                if (es.gate == null or es.up == null or es.down == null) return error.MissingTensor;
            }
            _ = try validateSparseLayerSlots(slots, li, &cfg, lc);
        }

        const embed_weight = try loadDenseF32Exact(
            allocator,
            &sf,
            model_slots.embedding orelse return error.MissingTensor,
            &.{ cfg.vocab_size, cfg.hidden_size },
        );
        errdefer allocator.free(embed_weight);

        return .{
            .allocator = allocator,
            .checkpoint_dir = dir_dup,
            .cfg = cfg,
            .config_bytes = config_bytes,
            .quant = qmeta,
            .sf = sf,
            .slots_arena = slots_arena,
            .slots = slots,
            .qad_options = options.qad,
            .embed_weight = embed_weight,
        };
    }

    pub fn deinit(self: *ModelShell) void {
        self.allocator.free(self.embed_weight);
        self.sf.deinit();
        self.slots_arena.deinit();
        self.cfg.deinit();
        self.allocator.free(self.config_bytes);
        self.allocator.free(self.checkpoint_dir);
        self.* = undefined;
    }

    pub fn layerCount(self: *const ModelShell) usize {
        return self.cfg.num_hidden_layers;
    }

    pub fn hiddenSize(self: *const ModelShell) usize {
        return self.cfg.hidden_size;
    }

    pub fn totalSourceBytes(self: *const ModelShell) u64 {
        var total: u64 = 0;
        for (self.sf.shards) |shard| {
            total +|= @intCast(shard.mapped.len);
        }
        return total;
    }

    pub fn contentFingerprint(self: *const ModelShell) u64 {
        var hasher = std.hash.Wyhash.init(0);
        const mixU64 = struct {
            fn f(h: *std.hash.Wyhash, v: u64) void {
                var buf: [8]u8 = undefined;
                std.mem.writeInt(u64, &buf, v, .little);
                h.update(&buf);
            }
        }.f;
        mixU64(&hasher, self.sf.shards.len);
        mixU64(&hasher, self.sf.tensors.len);
        for (self.sf.shards) |shard| {
            const base = std.fs.path.basename(shard.path);
            mixU64(&hasher, base.len);
            hasher.update(base);
            mixU64(&hasher, shard.mapped.len);
            mixU64(&hasher, shard.payload_start);
            hasher.update(shard.mapped);
        }
        return hasher.final();
    }

    pub fn estimateOutputPatchBytes(self: *const ModelShell) u64 {
        var total: u64 = 0;
        for (self.sf.tensors) |tm| {
            if (std.mem.endsWith(u8, tm.name, SUF_ROW_SCALE) or
                std.mem.endsWith(u8, tm.name, SUF_CB3_A) or
                std.mem.endsWith(u8, tm.name, SUF_CB3_B))
            {
                total +|= @intCast(tm.data_off_end - tm.data_off_start);
            }
        }
        return total;
    }

    fn applyLayerToWindow(
        self: *const ModelShell,
        layer: *const ds_layer.Layer,
        mhc: *const LayerMhc,
        allocator: Allocator,
        residual: []f32,
        prev_pre: []f32,
        tokens: usize,
        use_prev_pre: bool,
    ) !void {
        return self.applyLayerToWindowShared(layer, mhc, allocator, residual, prev_pre, tokens, use_prev_pre, null, null);
    }

    fn applyLayerToWindowShared(
        self: *const ModelShell,
        layer: *const ds_layer.Layer,
        mhc: *const LayerMhc,
        allocator: Allocator,
        residual: []f32,
        prev_pre: []f32,
        tokens: usize,
        use_prev_pre: bool,
        shared_in: ?ds_layer.SharedAttnWindowIn,
        shared_out: ?*ds_layer.SharedAttnWindowOut,
    ) !void {
        const hc = self.cfg.hc_mult;
        const H = self.cfg.hidden_size;
        if (residual.len != tokens * hc * H or prev_pre.len != tokens * hc) return error.InvalidShape;

        {
            var gates = try computeShellSeamGates(
                &self.cfg,
                allocator,
                residual,
                mhc.attn_fn,
                mhc.attn_scale,
                mhc.attn_base,
                tokens,
            );
            defer gates.deinit(allocator);
            const pre_for_attn: ?[]const f32 = if (use_prev_pre) prev_pre else null;
            const layer_in = try Model.collapseStreams(
                allocator,
                residual,
                pre_for_attn,
                tokens,
                hc,
                H,
            );
            defer allocator.free(layer_in);
            const attn_delta = try layer.forwardAttentionNoGradShared(allocator, layer_in, tokens, shared_in, shared_out);
            defer allocator.free(attn_delta);
            try postStreamsInPlace(allocator, attn_delta, residual, gates.post_mix, gates.comb_mix, tokens, hc, H);
            @memcpy(prev_pre, gates.pre_mix);
        }
        {
            var gates = try computeShellSeamGates(
                &self.cfg,
                allocator,
                residual,
                mhc.ffn_fn,
                mhc.ffn_scale,
                mhc.ffn_base,
                tokens,
            );
            defer gates.deinit(allocator);
            const ffn_pre: ?[]const f32 = prev_pre;
            const layer_in = try Model.collapseStreams(allocator, residual, ffn_pre, tokens, hc, H);
            defer allocator.free(layer_in);
            const ffn_delta = try layer.forwardFfnNoGrad(allocator, layer_in, tokens);
            defer allocator.free(ffn_delta);
            try postStreamsInPlace(allocator, ffn_delta, residual, gates.post_mix, gates.comb_mix, tokens, hc, H);
            @memcpy(prev_pre, gates.pre_mix);
        }
    }

    /// Capture the calibration inputs for `target_layer` into `store`,
    /// chunking windows and recomputing the current updated-weight prefix one
    /// layer at a time. Only one layer is resident at any point.
    pub fn captureLayerInputs(
        self: *const ModelShell,
        allocator: Allocator,
        token_ids: []const u32,
        seq_len: usize,
        target_layer: usize,
        store: *CalibStore,
        overlay: *const QadOverlay,
    ) !void {
        if (target_layer >= self.cfg.num_hidden_layers) return error.LayerIndexOutOfRange;
        const hidden = self.cfg.hidden_size;
        const hc = self.cfg.hc_mult;
        if (store.hidden != hidden or store.seq_len != seq_len) return error.InvalidShape;
        const expected_tokens = std.math.mul(usize, store.num_sequences, seq_len) catch return error.InvalidShape;
        if (token_ids.len != expected_tokens) return error.InvalidShape;
        const seq_elems = std.math.mul(usize, seq_len, hidden) catch return error.InvalidShape;

        if (target_layer == 0) {
            const seq_buf = try allocator.alloc(f32, seq_elems);
            defer allocator.free(seq_buf);
            for (0..store.num_sequences) |wi| {
                for (0..seq_len) |t| {
                    const id = token_ids[wi * seq_len + t];
                    if (id >= self.cfg.vocab_size) return error.TokenIdOutOfRange;
                    const src = self.embed_weight[@as(usize, id) * hidden ..][0..hidden];
                    @memcpy(seq_buf[t * hidden ..][0..hidden], src);
                }
                try store.writeSeq(wi, seq_buf);
            }
            return;
        }

        const max_windows: usize = 512;
        const token_budget: usize = 1 << 20;
        const by_budget = @max(@as(usize, 1), token_budget / seq_len);
        const chunk_windows = @min(store.num_sequences, @min(max_windows, by_budget));
        if (chunk_windows == 0) return error.InvalidShape;
        const chunk_tokens_max = std.math.mul(usize, chunk_windows, seq_len) catch return error.InvalidShape;
        const hc_hidden = std.math.mul(usize, hc, hidden) catch return error.InvalidShape;
        const residual_elems = std.math.mul(usize, chunk_tokens_max, hc_hidden) catch return error.InvalidShape;
        const prev_elems = std.math.mul(usize, chunk_tokens_max, hc) catch return error.InvalidShape;

        const big_alloc = std.heap.page_allocator;
        const residual = try big_alloc.alloc(f32, residual_elems);
        defer big_alloc.free(residual);
        const prev_pre = try big_alloc.alloc(f32, prev_elems);
        defer big_alloc.free(prev_pre);

        var chunk_start: usize = 0;
        while (chunk_start < store.num_sequences) : (chunk_start += chunk_windows) {
            const count = @min(chunk_windows, store.num_sequences - chunk_start);
            const chunk_tokens = count * seq_len;
            const res_chunk = residual[0 .. chunk_tokens * hc_hidden];
            const pp_chunk = prev_pre[0 .. chunk_tokens * hc];

            for (0..count) |j| {
                const base_tok = (chunk_start + j) * seq_len;
                for (0..seq_len) |t| {
                    const id = token_ids[base_tok + t];
                    if (id >= self.cfg.vocab_size) return error.TokenIdOutOfRange;
                    const src = self.embed_weight[@as(usize, id) * hidden ..][0..hidden];
                    const tok_base = (j * seq_len + t) * hc_hidden;
                    for (0..hc) |h| {
                        @memcpy(res_chunk[tok_base + h * hidden ..][0..hidden], src);
                    }
                }
            }

            const win_shared = try big_alloc.alloc(ds_layer.SharedAttnWindowOut, count);
            for (win_shared) |*ws| ws.* = .{ .allocator = big_alloc };
            defer {
                for (win_shared) |*ws| ws.deinit();
                big_alloc.free(win_shared);
            }

            for (0..target_layer) |k| {
                var loader = try LayerLoader.load(self, k, overlay);
                defer loader.deinit();
                const need_in = Model.layerNeedsSharedIn(loader.layer.cfg);
                const produce = Model.layerProducesSharedOut(loader.layer.cfg);
                for (0..count) |j| {
                    const win_off = j * seq_len * hc_hidden;
                    const pp_off = j * seq_len * hc;
                    const sin: ?ds_layer.SharedAttnWindowIn = if (need_in) .{
                        .compress_kv = win_shared[j].compress_kv,
                        .compress_groups = win_shared[j].compress_groups,
                        .index_k = win_shared[j].index_k,
                        .topk_idxs = win_shared[j].topk_idxs,
                    } else null;
                    var sout = ds_layer.SharedAttnWindowOut{ .allocator = big_alloc };
                    errdefer sout.deinit();
                    try self.applyLayerToWindowShared(
                        &loader.layer,
                        &loader.mhc,
                        allocator,
                        res_chunk[win_off..][0 .. seq_len * hc_hidden],
                        pp_chunk[pp_off..][0 .. seq_len * hc],
                        seq_len,
                        k > 0,
                        sin,
                        if (produce) &sout else null,
                    );
                    if (produce) Model.applySharedWindowOutUpdate(&win_shared[j], &sout, loader.layer.cfg);
                }
            }

            for (0..count) |j| {
                const win_off = j * seq_len * hc_hidden;
                const pp_off = j * seq_len * hc;
                const final_pre: ?[]const f32 = pp_chunk[pp_off..][0 .. seq_len * hc];
                const out = try Model.collapseStreams(
                    allocator,
                    res_chunk[win_off..][0 .. seq_len * hc_hidden],
                    final_pre,
                    seq_len,
                    hc,
                    hidden,
                );
                defer allocator.free(out);
                try store.writeSeq(chunk_start + j, out);
            }
        }
    }

    /// Initialize persistent `.f32` mHC residual + pre-mix scratch stores from
    /// token embeddings once before the streaming layer loop (O(L) prefix capture).
    pub fn initPrefixStreams(
        self: *const ModelShell,
        allocator: Allocator,
        token_ids: []const u32,
        seq_len: usize,
        res_store: *CalibStore,
        pp_store: *CalibStore,
    ) !void {
        const hidden = self.cfg.hidden_size;
        const hc = self.cfg.hc_mult;
        const hc_hidden = std.math.mul(usize, hc, hidden) catch return error.InvalidShape;
        const res_elems = std.math.mul(usize, seq_len, hc_hidden) catch return error.InvalidShape;
        const pp_elems = std.math.mul(usize, seq_len, hc) catch return error.InvalidShape;
        if (res_store.num_sequences != pp_store.num_sequences or
            res_store.seq_len != seq_len or pp_store.seq_len != seq_len or
            res_store.hidden != hc_hidden or pp_store.hidden != hc)
        {
            return error.InvalidShape;
        }
        const expected_tokens = std.math.mul(usize, res_store.num_sequences, seq_len) catch return error.InvalidShape;
        if (token_ids.len != expected_tokens) return error.InvalidShape;

        const res_win = try allocator.alloc(f32, res_elems);
        defer allocator.free(res_win);
        const pp_win = try allocator.alloc(f32, pp_elems);
        defer allocator.free(pp_win);
        @memset(pp_win, 0.0);

        for (0..res_store.num_sequences) |wi| {
            const base_tok = wi * seq_len;
            for (0..seq_len) |t| {
                const id = token_ids[base_tok + t];
                if (id >= self.cfg.vocab_size) return error.TokenIdOutOfRange;
                const src = self.embed_weight[@as(usize, id) * hidden ..][0..hidden];
                const tok_base = t * hc_hidden;
                for (0..hc) |h| {
                    @memcpy(res_win[tok_base + h * hidden ..][0..hidden], src);
                }
            }
            try res_store.writeSeq(wi, res_win);
            try pp_store.writeSeq(wi, pp_win);
        }
    }

    /// Collapse persisted mHC streams from `res_store`/`pp_store` into the
    /// per-layer `CalibStore` without recomputing earlier layers.
    pub fn collapsePrefixToStore(
        self: *const ModelShell,
        allocator: Allocator,
        res_store: *CalibStore,
        pp_store: *CalibStore,
        seq_len: usize,
        out_store: *CalibStore,
    ) !void {
        const hidden = self.cfg.hidden_size;
        const hc = self.cfg.hc_mult;
        const hc_hidden = std.math.mul(usize, hc, hidden) catch return error.InvalidShape;
        if (out_store.hidden != hidden or out_store.seq_len != seq_len or
            res_store.num_sequences != out_store.num_sequences or
            pp_store.num_sequences != out_store.num_sequences or
            res_store.seq_len != seq_len or pp_store.seq_len != seq_len or
            res_store.hidden != hc_hidden or pp_store.hidden != hc)
        {
            return error.InvalidShape;
        }
        const res_win = try allocator.alloc(f32, seq_len * hc_hidden);
        defer allocator.free(res_win);
        const pp_win = try allocator.alloc(f32, seq_len * hc);
        defer allocator.free(pp_win);
        for (0..out_store.num_sequences) |wi| {
            try res_store.readSeqInto(wi, res_win);
            try pp_store.readSeqInto(wi, pp_win);
            const out = try Model.collapseStreams(allocator, res_win, pp_win, seq_len, hc, hidden);
            defer allocator.free(out);
            try out_store.writeSeq(wi, out);
        }
    }

    /// Advance persistent mHC streams across one already-loaded (and QAD-updated)
    /// decoder layer so layer `li + 1` avoids reloading layers `0..li`.
    pub fn advancePrefixStreams(
        self: *const ModelShell,
        allocator: Allocator,
        layer: *const ds_layer.Layer,
        mhc: *const LayerMhc,
        res_store: *CalibStore,
        pp_store: *CalibStore,
        seq_len: usize,
        use_prev_pre: bool,
    ) !void {
        return self.advancePrefixStreamsShared(allocator, layer, mhc, res_store, pp_store, seq_len, use_prev_pre, null, false);
    }

    pub fn advancePrefixStreamsShared(
        self: *const ModelShell,
        allocator: Allocator,
        layer: *const ds_layer.Layer,
        mhc: *const LayerMhc,
        res_store: *CalibStore,
        pp_store: *CalibStore,
        seq_len: usize,
        use_prev_pre: bool,
        shared_stores: ?*SharedAttnStores,
        stage_writes: bool,
    ) !void {
        const hidden = self.cfg.hidden_size;
        const hc = self.cfg.hc_mult;
        const hc_hidden = std.math.mul(usize, hc, hidden) catch return error.InvalidShape;
        if (res_store.num_sequences != pp_store.num_sequences or
            res_store.seq_len != seq_len or pp_store.seq_len != seq_len or
            res_store.hidden != hc_hidden or pp_store.hidden != hc)
        {
            return error.InvalidShape;
        }
        const need_in = Model.layerNeedsSharedIn(layer.cfg);
        const produce_out = Model.layerProducesSharedOut(layer.cfg);
        if ((need_in or produce_out) and shared_stores == null) return error.MissingSharedAttnCache;
        const ratio: usize = if (layer.cfg.compress_ratio > 0) @intCast(layer.cfg.compress_ratio) else 1;
        const groups: usize = if (layer.cfg.compress_ratio > 0) seq_len / ratio else 0;
        if (produce_out) {
            try shared_stores.?.prepareWrite(layer.cfg, groups, stage_writes);
        }
        var ckv_buf: []f32 = &.{};
        var ik_buf: []f32 = &.{};
        var topk_buf: []i32 = &.{};
        if (need_in) {
            const ss = shared_stores.?;
            if (!layer.cfg.is_kv_source and groups > 0) {
                ckv_buf = try allocator.alloc(f32, groups * ss.qk_dim);
                if (layer.cfg.indexer_topk > 0 and layer.cfg.is_index_source) {
                    ik_buf = try allocator.alloc(f32, groups * ss.index_head_dim);
                }
            }
            if (layer.cfg.indexer_topk > 0 and !layer.cfg.is_index_source) {
                topk_buf = try allocator.alloc(i32, seq_len * ss.topk);
            }
        }
        defer {
            if (ckv_buf.len > 0) allocator.free(ckv_buf);
            if (ik_buf.len > 0) allocator.free(ik_buf);
            if (topk_buf.len > 0) allocator.free(topk_buf);
        }

        var prefix_arena_state = std.heap.ArenaAllocator.init(std.heap.page_allocator);
        defer prefix_arena_state.deinit();
        const res_win = try allocator.alloc(f32, seq_len * hc_hidden);
        defer allocator.free(res_win);
        const pp_win = try allocator.alloc(f32, seq_len * hc);
        defer allocator.free(pp_win);
        for (0..res_store.num_sequences) |wi| {
            _ = prefix_arena_state.reset(.retain_capacity);
            try res_store.readSeqInto(wi, res_win);
            try pp_store.readSeqInto(wi, pp_win);
            const sin: ?ds_layer.SharedAttnWindowIn = if (need_in)
                try shared_stores.?.readWindowIn(wi, layer.cfg, ckv_buf, ik_buf, topk_buf)
            else
                null;
            var sout = ds_layer.SharedAttnWindowOut{ .allocator = prefix_arena_state.allocator() };
            try self.applyLayerToWindowShared(
                layer,
                mhc,
                prefix_arena_state.allocator(),
                res_win,
                pp_win,
                seq_len,
                use_prev_pre,
                sin,
                if (produce_out) &sout else null,
            );
            if (produce_out) {
                try shared_stores.?.writeWindowOut(wi, &sout, layer.cfg, stage_writes);
            }
            try res_store.writeSeq(wi, res_win);
            try pp_store.writeSeq(wi, pp_win);
        }
    }

    pub fn qadLayerStreaming(
        self: *ModelShell,
        allocator: Allocator,
        loader: *LayerLoader,
        store: *CalibStore,
        tokens_per_sequence: usize,
        options: QadLayerOptions,
    ) !QadLayer {
        if (tokens_per_sequence == 0) return error.InvalidShape;
        const hidden = self.cfg.hidden_size;
        if (store.hidden != hidden or store.seq_len != tokens_per_sequence) return error.InvalidShape;
        if (options.target_store) |ts| {
            if (ts.hidden != hidden or ts.seq_len != tokens_per_sequence or ts.num_sequences != store.num_sequences) {
                return error.InvalidShape;
            }
        }
        const seq_elems = std.math.mul(usize, tokens_per_sequence, hidden) catch return error.InvalidShape;
        const x_buf = try allocator.alloc(f32, seq_elems);
        errdefer allocator.free(x_buf);
        const tgt_buf: []f32 = if (options.target_store != null)
            try allocator.alloc(f32, seq_elems)
        else
            &.{};
        errdefer if (tgt_buf.len > 0) allocator.free(tgt_buf);
        const grad_out = try allocator.alloc(f32, seq_elems);
        errdefer allocator.free(grad_out);

        const teacher_alloc = std.heap.page_allocator;
        var teacher_opt: ?ds_layer.TeacherLayer = null;
        errdefer {
            if (teacher_opt) |*t| t.deinit();
        }
        if (options.target_store == null) {
            if (loader.layer.batched.isUnbatched()) {
                try loader.layer.batched.materializeEffectiveWeights();
                errdefer loader.layer.batched.releaseEffectiveWeights();
                teacher_opt = try loader.layer.makeTeacher(teacher_alloc);
                loader.layer.batched.releaseEffectiveWeights();
            } else {
                teacher_opt = try loader.layer.makeTeacher(teacher_alloc);
            }
        }

        const grads = try allocator.create(ds_layer.LayerGrads);
        errdefer allocator.destroy(grads);
        grads.* = try ds_layer.LayerGrads.init(allocator, &loader.layer, tokens_per_sequence);
        errdefer grads.deinit();

        const selection = layerParamSelection(&loader.layer);
        const params = try buildQadLayerParams(allocator, &loader.layer, loader.layer_index, grads, &loader.cb3_source, selection);
        errdefer {
            for (params) |p| allocator.free(p.name);
            allocator.free(params);
        }

        var shared_ckv_buf: []f32 = &.{};
        var shared_ik_buf: []f32 = &.{};
        var shared_topk_buf: []i32 = &.{};
        errdefer {
            if (shared_ckv_buf.len > 0) allocator.free(shared_ckv_buf);
            if (shared_ik_buf.len > 0) allocator.free(shared_ik_buf);
            if (shared_topk_buf.len > 0) allocator.free(shared_topk_buf);
        }
        if (Model.layerNeedsSharedIn(loader.layer.cfg)) {
            const ss = options.shared_stores orelse return error.MissingSharedAttnCache;
            const lc = loader.layer.cfg;
            const ratio: usize = if (lc.compress_ratio > 0) @intCast(lc.compress_ratio) else 1;
            const groups = tokens_per_sequence / ratio;
            if (!lc.is_kv_source and groups > 0) {
                shared_ckv_buf = try allocator.alloc(f32, groups * ss.qk_dim);
                if (lc.indexer_topk > 0 and lc.is_index_source) {
                    shared_ik_buf = try allocator.alloc(f32, groups * ss.index_head_dim);
                }
            }
            if (lc.indexer_topk > 0 and !lc.is_index_source) {
                shared_topk_buf = try allocator.alloc(i32, tokens_per_sequence * ss.topk);
            }
        }

        var lw_cfg = options.layerwise;
        lw_cfg.layer_index = loader.layer_index;
        var ql = QadLayer{
            .allocator = allocator,
            .model = null,
            .shell = self,
            .loader = loader,
            .layer = &loader.layer,
            .overlay = options.overlay,
            .exporter = options.exporter,
            .layer_index = loader.layer_index,
            .hidden = hidden,
            .tokens = tokens_per_sequence,
            .num_sequences = store.num_sequences,
            .store = store,
            .target_store = options.target_store,
            .shared_stores = options.shared_stores,
            .shared_ckv_buf = shared_ckv_buf,
            .shared_ik_buf = shared_ik_buf,
            .shared_topk_buf = shared_topk_buf,
            .teacher = teacher_opt,
            .x_buf = x_buf,
            .tgt_buf = tgt_buf,
            .grad_out = grad_out,
            .grads = grads,
            .params = params,
            .layerwise_cfg = lw_cfg,
            .exported = false,
        };
        if (FrozenPrefixCache.canUseForBudget(ql.layer, selection, tokens_per_sequence, hidden, options.frozen_cache_max_bytes)) {
            ql.frozen_cache = try FrozenPrefixCache.initWithMaxBytes(allocator, &ql, options.frozen_cache_max_bytes);
        }
        return ql;
    }
};

// ---------------------------------------------------------------------------
// Unquantized teacher source (`--teacher`) for clean QAD targets
// ---------------------------------------------------------------------------

const TeacherExpertSlots = struct {
    gate: ?[]const u8 = null,
    up: ?[]const u8 = null,
    down: ?[]const u8 = null,
    gate_up: ?[]const u8 = null,
};

const TeacherLayerSlots = struct {
    q_a: ?[]const u8 = null,
    q_b: ?[]const u8 = null,
    kv_a: ?[]const u8 = null,
    kv_b: ?[]const u8 = null,
    o_a: ?[]const u8 = null,
    o_b: ?[]const u8 = null,
    shared_gate: ?[]const u8 = null,
    shared_up: ?[]const u8 = null,
    shared_down: ?[]const u8 = null,
    experts: []TeacherExpertSlots = &.{},
    fused_gate_up: ?[]const u8 = null,

    compressor_wkv: ?[]const u8 = null,
    compressor_wgate: ?[]const u8 = null,
    compressor_norm: ?[]const u8 = null,
    indexer_wq_b: ?[]const u8 = null,
    indexer_wk: ?[]const u8 = null,
    indexer_weights_proj: ?[]const u8 = null,
    indexer_k_norm: ?[]const u8 = null,
    attn_sink: ?[]const u8 = null,

    input_norm: ?[]const u8 = null,
    post_norm: ?[]const u8 = null,
    q_norm: ?[]const u8 = null,
    kv_norm: ?[]const u8 = null,
    router_gate: ?[]const u8 = null,
    router_bias: ?[]const u8 = null,
};

fn setTeacherSlot(dst: *?[]const u8, name: []const u8) !void {
    if (dst.* != null) return error.DuplicateTensorForRole;
    dst.* = name;
}

fn dsvDTypeToLocal(dt: dsv_source.DType) !DType {
    return switch (dt) {
        .f32 => .f32,
        .f16 => .f16,
        .bf16 => .bf16,
        .f64 => .f64,
        else => error.UnsupportedTensorDType,
    };
}

fn readTeacherDenseF32Exact(
    allocator: Allocator,
    src: *const dsv_source.Source,
    name: []const u8,
    expected_shape: []const usize,
) ![]f32 {
    const meta = src.tensorMeta(name) orelse return error.MissingTensor;
    if (meta.ndim != expected_shape.len) return error.UnexpectedTensorShape;
    for (expected_shape, 0..) |dim, i| {
        if (meta.shape[i] != dim) return error.UnexpectedTensorShape;
    }
    const dt = try dsvDTypeToLocal(meta.dtype);
    const n = meta.numel();
    const raw = try src.readTensorBytes(allocator, name);
    defer allocator.free(raw);
    const out = try allocator.alloc(f32, n);
    errdefer allocator.free(out);
    for (0..n) |i| out[i] = readElemF32(raw, dt, i);
    return out;
}

fn decodeTeacherMatrixOwned(
    allocator: Allocator,
    src: *const dsv_source.Source,
    name: []const u8,
    expected_rows: usize,
    logical_cols: usize,
    pad_cols: usize,
) ![]f32 {
    const binding = src.bindingForWeight(name) orelse return error.MissingTensor;
    var mat = try src.decodeBinding(binding, allocator);
    if (mat.rows != expected_rows or mat.cols != logical_cols or logical_cols > pad_cols) {
        mat.deinit();
        return error.UnexpectedTensorShape;
    }
    if (mat.cols == pad_cols) {
        return mat.data;
    }
    defer mat.deinit();
    const out = try allocator.alloc(f32, expected_rows * pad_cols);
    @memset(out, 0.0);
    for (0..expected_rows) |r| {
        @memcpy(out[r * pad_cols ..][0..logical_cols], mat.data[r * logical_cols ..][0..logical_cols]);
    }
    return out;
}

fn decodeTeacherMatrixLinear(
    allocator: Allocator,
    src: *const dsv_source.Source,
    name: []const u8,
    expected_rows: usize,
    logical_cols: usize,
    pad_cols: usize,
) !ds_layer.DenseLinear {
    const w = try decodeTeacherMatrixOwned(allocator, src, name, expected_rows, logical_cols, pad_cols);
    return ds_layer.DenseLinear.initRawOwned(allocator, expected_rows, pad_cols, w);
}

fn decodeTeacherExpertInto(
    scratch: Allocator,
    src: *const dsv_source.Source,
    binding_name: []const u8,
    expert_id: usize,
    dst: []f32,
    expected_rows: usize,
    logical_cols: usize,
    pad_cols: usize,
) !void {
    const binding = src.bindingForWeight(binding_name) orelse return error.MissingTensor;
    var mat = if (binding.stacked)
        try src.decodeExpertMatrix(binding, expert_id, scratch)
    else
        try src.decodeBinding(binding, scratch);
    defer mat.deinit();
    if (mat.rows != expected_rows or mat.cols != logical_cols or logical_cols > pad_cols) {
        return error.UnexpectedTensorShape;
    }
    if (dst.len != expected_rows * pad_cols) return error.InvalidShape;
    if (pad_cols == logical_cols) {
        @memcpy(dst, mat.data);
    } else {
        @memset(dst, 0.0);
        for (0..expected_rows) |r| {
            @memcpy(dst[r * pad_cols ..][0..logical_cols], mat.data[r * logical_cols ..][0..logical_cols]);
        }
    }
}

fn teacherHasCompressorSlot(sl: *const TeacherLayerSlots) bool {
    return sl.compressor_wkv != null or sl.compressor_wgate != null or sl.compressor_norm != null;
}

fn teacherHasIndexerSlot(sl: *const TeacherLayerSlots) bool {
    return sl.indexer_wq_b != null or sl.indexer_wk != null or
        sl.indexer_weights_proj != null or sl.indexer_k_norm != null;
}

fn teacherHasIdxQuerySlot(sl: *const TeacherLayerSlots) bool {
    return sl.indexer_wq_b != null or sl.indexer_weights_proj != null;
}

fn teacherHasIdxKeySlot(sl: *const TeacherLayerSlots) bool {
    return sl.indexer_wk != null or sl.indexer_k_norm != null;
}

const ResolvedTeacherSparse = struct {
    slots: TeacherLayerSlots,
    has_sparse: bool,
    is_kv_source: bool,
    is_index_source: bool,
    has_compressor: bool,
    has_indexer: bool,
    has_local_compressor: bool,
    has_local_indexer: bool,
    kv_source_layer: ?usize,
    index_source_layer: ?usize,
};

fn resolveTeacherSparseSlots(
    all_slots: []const TeacherLayerSlots,
    layer_index: usize,
    cfg: *const ds_cfg.Config,
    compress_ratio: u32,
) ResolvedTeacherSparse {
    const sl = &all_slots[layer_index];
    const has_local_compressor = teacherHasCompressorSlot(sl);
    const has_local_idx_query = teacherHasIdxQuerySlot(sl);
    const has_local_idx_key = teacherHasIdxKeySlot(sl);
    const has_local_indexer = has_local_idx_query or has_local_idx_key;

    var kv_source_layer: ?usize = null;
    var index_source_layer: ?usize = null;
    var is_kv_source = false;
    var is_index_source = false;

    if (compress_ratio > 0) {
        if (cfg.hasKvSourceList()) {
            kv_source_layer = cfg.kvSourceForLayer(layer_index);
            is_kv_source = cfg.isKvSourceLayer(layer_index);
        } else {
            is_kv_source = has_local_compressor;
            var s = layer_index + 1;
            while (s > 0) {
                s -= 1;
                if (teacherHasCompressorSlot(&all_slots[s])) {
                    kv_source_layer = s;
                    break;
                }
            }
        }
        if (cfg.index_topk > 0) {
            if (cfg.hasIndexSourceList()) {
                index_source_layer = cfg.indexSourceForLayer(layer_index);
                is_index_source = cfg.isIndexSourceLayer(layer_index);
            } else {
                is_index_source = has_local_idx_query;
                var s = layer_index + 1;
                while (s > 0) {
                    s -= 1;
                    if (teacherHasIdxQuerySlot(&all_slots[s])) {
                        index_source_layer = s;
                        break;
                    }
                }
            }
        }
    }

    const has_compressor = kv_source_layer != null;
    const has_indexer = index_source_layer != null;
    return .{
        .slots = sl.*,
        .has_sparse = sl.attn_sink != null or has_local_compressor or has_local_indexer or
            (compress_ratio > 0 and (has_compressor or has_indexer)),
        .is_kv_source = is_kv_source,
        .is_index_source = is_index_source,
        .has_compressor = has_compressor,
        .has_indexer = has_indexer,
        .has_local_compressor = has_local_compressor,
        .has_local_indexer = has_local_indexer,
        .kv_source_layer = kv_source_layer,
        .index_source_layer = index_source_layer,
    };
}

fn validateTeacherSparseLayerSlots(
    all_slots: []const TeacherLayerSlots,
    li: usize,
    cfg: *const ds_cfg.Config,
    compress_ratio: u32,
) !ResolvedTeacherSparse {
    const sl = &all_slots[li];
    const resolved = resolveTeacherSparseSlots(all_slots, li, cfg, compress_ratio);
    const is_teacher_sparse = sl.attn_sink != null or sl.kv_b == null or
        resolved.has_local_compressor or resolved.has_local_indexer or
        cfg.hasKvSourceList() or cfg.hasIndexSourceList();
    if (!is_teacher_sparse) return resolved;

    if (resolved.has_local_indexer and cfg.index_topk == 0) return error.MissingIndexerTopkConfig;
    if (resolved.has_local_compressor and compress_ratio == 0) return error.UnexpectedCompressorWithoutCompressRatio;
    if (sl.attn_sink == null) return error.MissingSparseProductionTensor;
    if (compress_ratio > 0) {
        const kv_src = resolved.kv_source_layer orelse return error.MissingSparseProductionTensor;
        const kv_sl = &all_slots[kv_src];
        if (kv_sl.compressor_wkv == null or kv_sl.compressor_norm == null) return error.MissingSparseProductionTensor;
        if (compress_ratio > 1 and kv_sl.compressor_wgate == null) return error.MissingSparseProductionTensor;
        if (resolved.is_kv_source) {
            if (sl.compressor_wkv == null or sl.compressor_norm == null) return error.MissingSparseProductionTensor;
            if (compress_ratio > 1 and sl.compressor_wgate == null) return error.MissingSparseProductionTensor;
            if (cfg.index_topk > 0 and (sl.indexer_wk == null or sl.indexer_k_norm == null)) {
                return error.MissingSparseProductionTensor;
            }
        } else if (resolved.has_local_compressor or teacherHasIdxKeySlot(sl)) {
            return error.MissingSparseProductionTensor;
        }
        if (cfg.index_topk > 0) {
            const idx_src = resolved.index_source_layer orelse return error.MissingSparseProductionTensor;
            const idx_sl = &all_slots[idx_src];
            if (kv_sl.indexer_wk == null or kv_sl.indexer_k_norm == null) return error.MissingSparseProductionTensor;
            if (idx_sl.indexer_wq_b == null or idx_sl.indexer_weights_proj == null) return error.MissingSparseProductionTensor;
            if (resolved.is_index_source) {
                if (sl.indexer_wq_b == null or sl.indexer_weights_proj == null) return error.MissingSparseProductionTensor;
            } else if (teacherHasIdxQuerySlot(sl)) {
                return error.MissingSparseProductionTensor;
            }
        }
    }
    return resolved;
}

/// Unquantized raw source checkpoint (`--teacher`) used to compute clean FP32
/// layer targets instead of snapshotting quantized PTQ student weights.
pub const TeacherSource = struct {
    allocator: Allocator,
    cfg: ds_cfg.Config,
    owns_cfg: bool,
    src: dsv_source.Source,
    slots_arena: std.heap.ArenaAllocator,
    slots: []TeacherLayerSlots,

    pub fn init(
        allocator: Allocator,
        io: std.Io,
        teacher_dir: []const u8,
        student_cfg: *const ds_cfg.Config,
    ) !TeacherSource {
        if (teacher_dir.len == 0) return error.InvalidTeacherDirectory;

        var parsed_cfg_opt: ?ds_cfg.Config = null;
        errdefer if (parsed_cfg_opt) |*c| c.deinit();
        const cfg_path = try std.fs.path.join(allocator, &.{ teacher_dir, "config.json" });
        defer allocator.free(cfg_path);
        if (std.Io.Dir.cwd().readFileAlloc(io, cfg_path, allocator, .limited(4 << 20))) |cfg_bytes| {
            defer allocator.free(cfg_bytes);
            parsed_cfg_opt = try ds_cfg.parse(allocator, cfg_bytes);
            const tc = &parsed_cfg_opt.?;
            if (tc.hidden_size != student_cfg.hidden_size or
                tc.num_hidden_layers != student_cfg.num_hidden_layers or
                tc.n_routed_experts != student_cfg.n_routed_experts or
                tc.moe_intermediate_size != student_cfg.moe_intermediate_size or
                tc.num_attention_heads != student_cfg.num_attention_heads or
                tc.q_lora_rank != student_cfg.q_lora_rank or
                tc.kv_lora_rank != student_cfg.kv_lora_rank or
                tc.o_lora_rank != student_cfg.o_lora_rank or
                tc.o_groups != student_cfg.o_groups or
                tc.qk_nope_head_dim != student_cfg.qk_nope_head_dim or
                tc.qk_rope_head_dim != student_cfg.qk_rope_head_dim or
                tc.v_head_dim != student_cfg.v_head_dim)
            {
                return error.TeacherConfigMismatch;
            }
        } else |err| switch (err) {
            error.FileNotFound => {},
            else => return err,
        }

        const active_cfg: *const ds_cfg.Config = if (parsed_cfg_opt) |*tc| tc else student_cfg;

        var src = try dsv_source.Source.open(allocator, io, teacher_dir);
        errdefer src.deinit();

        var slots_arena = std.heap.ArenaAllocator.init(allocator);
        errdefer slots_arena.deinit();
        const ia = slots_arena.allocator();
        const slots = try ia.alloc(TeacherLayerSlots, active_cfg.num_hidden_layers);
        for (slots) |*s| s.* = .{};

        for (src.entries) |*entry| {
            if (entry.cls.part != .weight and entry.cls.part != .bias and entry.cls.part != .other) {
                continue;
            }
            if (std.mem.endsWith(u8, entry.name, ".bias_vl")) continue;
            if (try qadFieldName(entry.name) != null) return error.TeacherMustBeUnquantized;

            const info = tensor_map.classify(entry.name);
            const li = info.layer orelse continue;
            if (li >= active_cfg.num_hidden_layers) continue;
            const sl = &slots[li];

            switch (info.role) {
                .q_a => try setTeacherSlot(&sl.q_a, entry.name),
                .q_b => try setTeacherSlot(&sl.q_b, entry.name),
                .kv_a => try setTeacherSlot(&sl.kv_a, entry.name),
                .kv_b => try setTeacherSlot(&sl.kv_b, entry.name),
                .o_a => try setTeacherSlot(&sl.o_a, entry.name),
                .o_b => try setTeacherSlot(&sl.o_b, entry.name),
                .shared_expert_gate => try setTeacherSlot(&sl.shared_gate, entry.name),
                .shared_expert_up => try setTeacherSlot(&sl.shared_up, entry.name),
                .shared_expert_down => try setTeacherSlot(&sl.shared_down, entry.name),
                .routed_expert_gate, .routed_expert_up, .routed_expert_down, .routed_expert_gate_up => {
                    if (info.fused_experts) {
                        switch (info.role) {
                            .routed_expert_gate_up => try setTeacherSlot(&sl.fused_gate_up, entry.name),
                            .routed_expert_down => {
                                if (sl.experts.len == 0) {
                                    sl.experts = try ia.alloc(TeacherExpertSlots, active_cfg.n_routed_experts);
                                    for (sl.experts) |*es| es.* = .{};
                                }
                                try setTeacherSlot(&sl.experts[0].down, entry.name);
                            },
                            else => return error.UnsupportedFusedExperts,
                        }
                    } else {
                        const e = info.expert orelse return error.InvalidExpertTensor;
                        if (e >= active_cfg.n_routed_experts) return error.ExpertIndexOutOfRange;
                        if (sl.experts.len == 0) {
                            sl.experts = try ia.alloc(TeacherExpertSlots, active_cfg.n_routed_experts);
                            for (sl.experts) |*es| es.* = .{};
                        }
                        switch (info.role) {
                            .routed_expert_gate => try setTeacherSlot(&sl.experts[e].gate, entry.name),
                            .routed_expert_up => try setTeacherSlot(&sl.experts[e].up, entry.name),
                            .routed_expert_down => try setTeacherSlot(&sl.experts[e].down, entry.name),
                            .routed_expert_gate_up => try setTeacherSlot(&sl.experts[e].gate_up, entry.name),
                            else => unreachable,
                        }
                    }
                },
                .compressor => switch (info.sparse) {
                    .compressor_wkv => try setTeacherSlot(&sl.compressor_wkv, entry.name),
                    .compressor_wgate => try setTeacherSlot(&sl.compressor_wgate, entry.name),
                    .compressor_norm => try setTeacherSlot(&sl.compressor_norm, entry.name),
                    else => return error.UnsupportedCompressorTensor,
                },
                .indexer => switch (info.sparse) {
                    .indexer_wq_b => try setTeacherSlot(&sl.indexer_wq_b, entry.name),
                    .indexer_wk => try setTeacherSlot(&sl.indexer_wk, entry.name),
                    .indexer_weights_proj => try setTeacherSlot(&sl.indexer_weights_proj, entry.name),
                    .indexer_k_norm => try setTeacherSlot(&sl.indexer_k_norm, entry.name),
                    else => return error.UnsupportedIndexerTensor,
                },
                .attn_sink => try setTeacherSlot(&sl.attn_sink, entry.name),
                .input_norm => try setTeacherSlot(&sl.input_norm, entry.name),
                .post_attention_norm => try setTeacherSlot(&sl.post_norm, entry.name),
                .q_a_norm => try setTeacherSlot(&sl.q_norm, entry.name),
                .kv_a_norm => try setTeacherSlot(&sl.kv_norm, entry.name),
                .router_gate => try setTeacherSlot(&sl.router_gate, entry.name),
                .router_bias => try setTeacherSlot(&sl.router_bias, entry.name),
                .hc_attn_fn, .hc_attn_base, .hc_attn_scale, .hc_ffn_fn, .hc_ffn_base, .hc_ffn_scale, .unknown, .engram, .vision => {},
                else => {},
            }
        }

        for (0..active_cfg.num_hidden_layers) |li| {
            const sl = &slots[li];
            if (sl.q_a == null or sl.q_b == null or sl.kv_a == null or
                sl.o_a == null or sl.o_b == null or
                sl.shared_gate == null or sl.shared_up == null or sl.shared_down == null or
                sl.input_norm == null or sl.post_norm == null or sl.q_norm == null or sl.kv_norm == null or
                sl.router_gate == null or sl.router_bias == null)
            {
                return error.MissingTensor;
            }
            if (sl.fused_gate_up == null) {
                if (sl.experts.len != active_cfg.n_routed_experts) return error.MissingTensor;
                for (sl.experts) |es| {
                    if (es.down == null) return error.MissingTensor;
                    if (es.gate_up == null and (es.gate == null or es.up == null)) return error.MissingTensor;
                }
            } else {
                if (sl.experts.len == 0 or sl.experts[0].down == null) return error.MissingTensor;
            }
            const layer_info = active_cfg.layer(li);
            _ = try validateTeacherSparseLayerSlots(slots, li, active_cfg, layer_info.compress_ratio);
        }

        return .{
            .allocator = allocator,
            .cfg = if (parsed_cfg_opt) |tc| tc else student_cfg.*,
            .owns_cfg = parsed_cfg_opt != null,
            .src = src,
            .slots_arena = slots_arena,
            .slots = slots,
        };
    }

    pub fn deinit(self: *TeacherSource) void {
        self.slots_arena.deinit();
        self.src.deinit();
        if (self.owns_cfg) self.cfg.deinit();
        self.* = undefined;
    }

    pub fn contentFingerprint(self: *const TeacherSource) !u64 {
        var hasher = std.hash.Wyhash.init(0);
        const mixU64 = struct {
            fn f(h: *std.hash.Wyhash, v: u64) void {
                var buf: [8]u8 = undefined;
                std.mem.writeInt(u64, &buf, v, .little);
                h.update(&buf);
            }
        }.f;
        const cfg_path = try std.fs.path.join(self.allocator, &.{ self.src.dir_path, "config.json" });
        defer self.allocator.free(cfg_path);
        const cfg_f_opt: ?std.Io.File = if (std.fs.path.isAbsolute(cfg_path))
            std.Io.Dir.openFileAbsolute(self.src.io, cfg_path, .{}) catch null
        else
            std.Io.Dir.cwd().openFile(self.src.io, cfg_path, .{}) catch null;
        if (cfg_f_opt) |cf| {
            defer cf.close(self.src.io);
            const clen = try cf.length(self.src.io);
            if (clen > 0 and clen <= 16 * 1024 * 1024) {
                const cbuf = try self.allocator.alloc(u8, @intCast(clen));
                defer self.allocator.free(cbuf);
                const got = try cf.readPositionalAll(self.src.io, cbuf, 0);
                mixU64(&hasher, got);
                hasher.update(cbuf[0..got]);
            }
        }
        mixU64(&hasher, self.src.shards.len);
        mixU64(&hasher, self.src.entries.len);
        const chunk_buf = try self.allocator.alloc(u8, 4 * 1024 * 1024);
        defer self.allocator.free(chunk_buf);
        for (self.src.shards) |shard| {
            mixU64(&hasher, shard.name.len);
            hasher.update(shard.name);
            mixU64(&hasher, shard.size);
            mixU64(&hasher, shard.payload_start);
            const sf = if (std.fs.path.isAbsolute(shard.path))
                try std.Io.Dir.openFileAbsolute(self.src.io, shard.path, .{})
            else
                try std.Io.Dir.cwd().openFile(self.src.io, shard.path, .{});
            defer sf.close(self.src.io);
            var pos: usize = 0;
            while (pos < shard.size) {
                const n = @min(chunk_buf.len, shard.size - pos);
                const got = try sf.readPositionalAll(self.src.io, chunk_buf[0..n], pos);
                if (got != n) return error.UnexpectedEndOfFile;
                hasher.update(chunk_buf[0..n]);
                pos += n;
            }
        }
        return hasher.final();
    }

    pub fn loadLayer(
        self: *const TeacherSource,
        layer_alloc: Allocator,
        quant_meta: QuantMeta,
        layer_index: usize,
    ) !ds_layer.TeacherLayer {
        if (layer_index >= self.slots.len) return error.LayerIndexOutOfRange;
        const sl = &self.slots[layer_index];

        var layer_cfg = try buildLayerConfigAt(&self.cfg, quant_meta, layer_index);
        const resolved_sparse = try validateTeacherSparseLayerSlots(self.slots, layer_index, &self.cfg, layer_cfg.compress_ratio);
        const rslots = resolved_sparse.slots;
        if (resolved_sparse.has_sparse) {
            layer_cfg.sparse_mla = true;
            layer_cfg.is_kv_source = resolved_sparse.is_kv_source;
            layer_cfg.is_index_source = resolved_sparse.is_index_source;
            layer_cfg.indexer_topk = if (resolved_sparse.has_indexer) self.cfg.index_topk else 0;
            try layer_cfg.validate();
        } else if (sl.kv_b == null) {
            return error.MissingTensor;
        }
        const shape = buildLayerShape(layer_cfg);

        const input_norm = try readTeacherDenseF32Exact(layer_alloc, &self.src, sl.input_norm.?, &.{shape.hidden});
        errdefer layer_alloc.free(input_norm);
        const post_norm = try readTeacherDenseF32Exact(layer_alloc, &self.src, sl.post_norm.?, &.{shape.hidden});
        errdefer layer_alloc.free(post_norm);
        const q_norm = try readTeacherDenseF32Exact(layer_alloc, &self.src, sl.q_norm.?, &.{shape.q_lora});
        errdefer layer_alloc.free(q_norm);
        const kv_norm = try readTeacherDenseF32Exact(layer_alloc, &self.src, sl.kv_norm.?, &.{shape.kv_lora});
        errdefer layer_alloc.free(kv_norm);
        const router_weight = try decodeTeacherMatrixOwned(layer_alloc, &self.src, sl.router_gate.?, shape.num_experts, shape.hidden, shape.hidden);
        errdefer layer_alloc.free(router_weight);
        const router_bias = try readTeacherDenseF32Exact(layer_alloc, &self.src, sl.router_bias.?, &.{shape.num_experts});
        errdefer layer_alloc.free(router_bias);

        var q_a = try decodeTeacherMatrixLinear(layer_alloc, &self.src, sl.q_a.?, shape.q_lora, shape.hidden, shape.pad_hidden);
        errdefer q_a.deinit();
        var q_b = try decodeTeacherMatrixLinear(layer_alloc, &self.src, sl.q_b.?, shape.q_proj_rows, shape.q_lora, shape.pad_q_lora);
        errdefer q_b.deinit();
        var kv_a = try decodeTeacherMatrixLinear(layer_alloc, &self.src, sl.kv_a.?, shape.kv_a_rows, shape.hidden, shape.pad_hidden);
        errdefer kv_a.deinit();
        var kv_b = if (sl.kv_b) |kv_b_name|
            try decodeTeacherMatrixLinear(layer_alloc, &self.src, kv_b_name, shape.kv_b_rows, shape.kv_lora, shape.pad_kv_lora)
        else
            ds_layer.DenseLinear.initRawOwned(layer_alloc, 0, 0, try layer_alloc.alloc(f32, 0));
        errdefer kv_b.deinit();

        const o_a = try layer_alloc.alloc(ds_layer.DenseLinear, shape.o_groups);
        var oa_built: usize = 0;
        errdefer {
            for (0..oa_built) |g| o_a[g].deinit();
            layer_alloc.free(o_a);
        }
        {
            const oa_full = try decodeTeacherMatrixOwned(
                layer_alloc,
                &self.src,
                sl.o_a.?,
                shape.o_lora,
                shape.group_in,
                shape.pad_group_in,
            );
            defer layer_alloc.free(oa_full);
            const chunk_elems = shape.group_rank * shape.pad_group_in;
            for (0..shape.o_groups) |g| {
                const chunk = try layer_alloc.dupe(f32, oa_full[g * chunk_elems ..][0..chunk_elems]);
                o_a[g] = ds_layer.DenseLinear.initRawOwned(layer_alloc, shape.group_rank, shape.pad_group_in, chunk);
                oa_built = g + 1;
            }
        }

        var o_b = try decodeTeacherMatrixLinear(layer_alloc, &self.src, sl.o_b.?, shape.hidden, shape.o_lora, shape.pad_o_lora);
        errdefer o_b.deinit();
        var shared_gate = try decodeTeacherMatrixLinear(layer_alloc, &self.src, sl.shared_gate.?, shape.shared_inter, shape.hidden, shape.pad_hidden);
        errdefer shared_gate.deinit();
        var shared_up = try decodeTeacherMatrixLinear(layer_alloc, &self.src, sl.shared_up.?, shape.shared_inter, shape.hidden, shape.pad_hidden);
        errdefer shared_up.deinit();
        var shared_down = try decodeTeacherMatrixLinear(layer_alloc, &self.src, sl.shared_down.?, shape.hidden, shape.shared_inter, shape.pad_shared_inter);
        errdefer shared_down.deinit();

        const E = shape.num_experts;
        const I = shape.expert_inter;
        const EH = shape.expert_h;
        const logical_inter = layer_cfg.moe_intermediate_size;
        const gu_elems = E * 2 * I * EH;
        const dn_elems = E * EH * I;
        const gu_aligned = std.mem.alignForward(usize, gu_elems, 4096);
        const dn_aligned = std.mem.alignForward(usize, dn_elems, 4096);
        const expert_w_gu_alloc = try layer_alloc.alignedAlloc(f32, .fromByteUnits(16384), gu_aligned);
        errdefer layer_alloc.free(expert_w_gu_alloc);
        const expert_w_gu = expert_w_gu_alloc[0..gu_elems];
        @memset(expert_w_gu, 0.0);
        const expert_w_dn_alloc = try layer_alloc.alignedAlloc(f32, .fromByteUnits(16384), dn_aligned);
        errdefer layer_alloc.free(expert_w_dn_alloc);
        const expert_w_dn = expert_w_dn_alloc[0..dn_elems];
        @memset(expert_w_dn, 0.0);

        for (0..E) |e| {
            const gu_base = e * 2 * I * EH;
            const dn_base = e * EH * I;
            if (sl.fused_gate_up) |fgu_name| {
                const binding = self.src.bindingForWeight(fgu_name) orelse return error.MissingTensor;
                var mat = try self.src.decodeExpertMatrix(binding, e, self.allocator);
                defer mat.deinit();
                if (mat.rows != 2 * logical_inter or mat.cols != shape.hidden) return error.UnexpectedTensorShape;
                for (0..logical_inter) |r| {
                    @memcpy(expert_w_gu[gu_base + r * EH ..][0..shape.hidden], mat.data[r * shape.hidden ..][0..shape.hidden]);
                    @memcpy(expert_w_gu[gu_base + (I + r) * EH ..][0..shape.hidden], mat.data[(logical_inter + r) * shape.hidden ..][0..shape.hidden]);
                }
                try decodeTeacherExpertInto(
                    self.allocator,
                    &self.src,
                    sl.experts[0].down.?,
                    e,
                    expert_w_dn[dn_base..][0 .. shape.hidden * I],
                    shape.hidden,
                    logical_inter,
                    I,
                );
            } else {
                const es = &sl.experts[e];
                if (es.gate_up) |gu_name| {
                    const binding = self.src.bindingForWeight(gu_name) orelse return error.MissingTensor;
                    var mat = try self.src.decodeBinding(binding, self.allocator);
                    defer mat.deinit();
                    if (mat.rows != 2 * logical_inter or mat.cols != shape.hidden) return error.UnexpectedTensorShape;
                    for (0..logical_inter) |r| {
                        @memcpy(expert_w_gu[gu_base + r * EH ..][0..shape.hidden], mat.data[r * shape.hidden ..][0..shape.hidden]);
                        @memcpy(expert_w_gu[gu_base + (I + r) * EH ..][0..shape.hidden], mat.data[(logical_inter + r) * shape.hidden ..][0..shape.hidden]);
                    }
                } else {
                    try decodeTeacherExpertInto(
                        self.allocator,
                        &self.src,
                        es.gate.?,
                        e,
                        expert_w_gu[gu_base..][0 .. logical_inter * EH],
                        logical_inter,
                        shape.hidden,
                        EH,
                    );
                    try decodeTeacherExpertInto(
                        self.allocator,
                        &self.src,
                        es.up.?,
                        e,
                        expert_w_gu[gu_base + I * EH ..][0 .. logical_inter * EH],
                        logical_inter,
                        shape.hidden,
                        EH,
                    );
                }
                try decodeTeacherExpertInto(
                    self.allocator,
                    &self.src,
                    es.down.?,
                    e,
                    expert_w_dn[dn_base..][0 .. shape.hidden * I],
                    shape.hidden,
                    logical_inter,
                    I,
                );
            }
        }

        var production: ?ds_layer.ProductionParams = null;
        errdefer if (production) |*p| p.deinit(layer_alloc);
        if (layer_cfg.sparse_mla) {
            const D = layer_cfg.qkDim();
            var sp = ds_layer.SparseParams{};
            errdefer sp.deinit(layer_alloc);
            const sink_name = rslots.attn_sink orelse return error.MissingSparseProductionTensor;
            sp.sink = try readTeacherDenseF32Exact(layer_alloc, &self.src, sink_name, &.{layer_cfg.num_heads});
            if (layer_cfg.compress_ratio > 0 and layer_cfg.is_kv_source) {
                var cp = ds_layer.CompressorParams{};
                errdefer cp.deinit(layer_alloc);
                cp.wkv = try decodeTeacherMatrixOwned(layer_alloc, &self.src, rslots.compressor_wkv orelse return error.MissingSparseProductionTensor, D, shape.hidden, shape.hidden);
                if (layer_cfg.compress_ratio > 1 or rslots.compressor_wgate != null) {
                    cp.wgate = try decodeTeacherMatrixOwned(layer_alloc, &self.src, rslots.compressor_wgate orelse return error.MissingSparseProductionTensor, D, shape.hidden, shape.hidden);
                }
                cp.norm = try readTeacherDenseF32Exact(layer_alloc, &self.src, rslots.compressor_norm orelse return error.MissingSparseProductionTensor, &.{D});
                sp.compressor = cp;
            }
            if (layer_cfg.compress_ratio > 0 and layer_cfg.indexer_topk > 0 and
                (layer_cfg.is_kv_source or layer_cfg.is_index_source))
            {
                const ih = layer_cfg.indexer_num_heads;
                const id = layer_cfg.indexer_head_dim;
                var ix = ds_layer.IndexerParams{};
                errdefer ix.deinit(layer_alloc);
                if (layer_cfg.is_index_source) {
                    ix.wq = try decodeTeacherMatrixOwned(layer_alloc, &self.src, rslots.indexer_wq_b orelse return error.MissingSparseProductionTensor, ih * id, layer_cfg.q_lora_rank, layer_cfg.q_lora_rank);
                    ix.weights_proj = try decodeTeacherMatrixOwned(layer_alloc, &self.src, rslots.indexer_weights_proj orelse return error.MissingSparseProductionTensor, ih, shape.hidden, shape.hidden);
                }
                if (layer_cfg.is_kv_source) {
                    ix.wk = try decodeTeacherMatrixOwned(layer_alloc, &self.src, rslots.indexer_wk orelse return error.MissingSparseProductionTensor, id, D, D);
                    ix.k_norm = try readTeacherDenseF32Exact(layer_alloc, &self.src, rslots.indexer_k_norm orelse return error.MissingSparseProductionTensor, &.{id});
                }
                sp.indexer = ix;
            }
            production = .{ .sparse = sp };
        }

        var metal_w_gu = hi4_calib_accel.MetalWeightBuf.wrapAligned(expert_w_gu_alloc);
        errdefer metal_w_gu.deinit();
        var metal_w_dn = hi4_calib_accel.MetalWeightBuf.wrapAligned(expert_w_dn_alloc);
        errdefer metal_w_dn.deinit();

        return ds_layer.TeacherLayer{
            .allocator = layer_alloc,
            .cfg = layer_cfg,
            .shape = shape,
            .input_norm = input_norm,
            .post_norm = post_norm,
            .q_norm = q_norm,
            .kv_norm = kv_norm,
            .router_weight = router_weight,
            .router_bias = router_bias,
            .q_a = q_a,
            .q_b = q_b,
            .kv_a = kv_a,
            .kv_b = kv_b,
            .o_a = o_a,
            .o_b = o_b,
            .shared_gate = shared_gate,
            .shared_up = shared_up,
            .shared_down = shared_down,
            .expert_w_gu = expert_w_gu,
            .expert_w_dn = expert_w_dn,
            .expert_w_gu_alloc = expert_w_gu_alloc,
            .expert_w_dn_alloc = expert_w_dn_alloc,
            .metal_w_gu = metal_w_gu,
            .metal_w_dn = metal_w_dn,
            .expert_eff_gu = &.{},
            .expert_eff_dn = &.{},
            .expert_num_experts = E,
            .expert_inter = I,
            .expert_h = EH,
            .gu_rot_in = 1,
            .gu_col_seed = 0,
            .gu_col_off = 0,
            .dn_rot_in = 1,
            .dn_col_seed = 0,
            .dn_col_off = 0,
            .dn_outer_svh = false,
            .dn_rot_out = 1,
            .dn_row_seed = 0,
            .dn_row_off = 0,
            .is_raw = true,
            .production = production,
        };
    }

    /// Load unquantized `TeacherLayer` for `layer_index`, run batched parallel
    /// forward passes over all windows in `in_store`, write clean outputs to
    /// `target_store`, and release the teacher weights before QAD training begins.
    pub fn computeLayerTargets(
        self: *const TeacherSource,
        allocator: Allocator,
        student_shell: *const ModelShell,
        layer_index: usize,
        in_store: *CalibStore,
        target_store: *CalibStore,
        seq_len: usize,
    ) !void {
        return self.computeLayerTargetsShared(allocator, student_shell, layer_index, in_store, target_store, seq_len, null);
    }

    pub fn computeLayerTargetsShared(
        self: *const TeacherSource,
        allocator: Allocator,
        student_shell: *const ModelShell,
        layer_index: usize,
        in_store: *CalibStore,
        target_store: *CalibStore,
        seq_len: usize,
        shared_stores: ?*SharedAttnStores,
    ) !void {
        const H = self.cfg.hidden_size;
        if (in_store.seq_len != seq_len or target_store.seq_len != seq_len or
            in_store.hidden != H or target_store.hidden != H or
            in_store.num_sequences != target_store.num_sequences)
        {
            return error.InvalidShape;
        }
        var teacher = try self.loadLayer(std.heap.page_allocator, student_shell.quant, layer_index);
        defer teacher.deinit();

        const need_in = Model.layerNeedsSharedIn(teacher.cfg);
        const produce_out = Model.layerProducesSharedOut(teacher.cfg);
        if ((need_in or produce_out) and shared_stores == null) return error.MissingSharedAttnCache;
        const ratio: usize = if (teacher.cfg.compress_ratio > 0) @intCast(teacher.cfg.compress_ratio) else 1;
        const groups: usize = if (teacher.cfg.compress_ratio > 0) seq_len / ratio else 0;
        if (produce_out) {
            try shared_stores.?.prepareWrite(teacher.cfg, groups, false);
        }

        const batch_cap: usize = 4;
        const max_b = @min(batch_cap, in_store.num_sequences);
        const win_elems = std.math.mul(usize, seq_len, H) catch return error.InvalidShape;
        const xs = try allocator.alloc(f32, max_b * win_elems);
        defer allocator.free(xs);
        const outs = try allocator.alloc(f32, max_b * win_elems);
        defer allocator.free(outs);

        const ckv_pool: []f32 = if (need_in and !teacher.cfg.is_kv_source and groups > 0)
            try allocator.alloc(f32, max_b * groups * shared_stores.?.qk_dim)
        else
            &.{};
        defer if (ckv_pool.len > 0) allocator.free(ckv_pool);
        const ik_pool: []f32 = if (need_in and !teacher.cfg.is_kv_source and groups > 0 and teacher.cfg.indexer_topk > 0 and teacher.cfg.is_index_source)
            try allocator.alloc(f32, max_b * groups * shared_stores.?.index_head_dim)
        else
            &.{};
        defer if (ik_pool.len > 0) allocator.free(ik_pool);
        const topk_pool: []i32 = if (need_in and teacher.cfg.indexer_topk > 0 and !teacher.cfg.is_index_source)
            try allocator.alloc(i32, max_b * seq_len * shared_stores.?.topk)
        else
            &.{};
        defer if (topk_pool.len > 0) allocator.free(topk_pool);

        var batch_ins = try allocator.alloc(ds_layer.SharedAttnWindowIn, max_b);
        defer allocator.free(batch_ins);
        var batch_outs = try allocator.alloc(ds_layer.SharedAttnWindowOut, max_b);
        defer allocator.free(batch_outs);

        var tgt_arena = std.heap.ArenaAllocator.init(allocator);
        defer tgt_arena.deinit();

        var wi: usize = 0;
        while (wi < in_store.num_sequences) {
            const b = @min(batch_cap, in_store.num_sequences - wi);
            for (0..b) |j| {
                try in_store.readSeqInto(wi + j, xs[j * win_elems ..][0..win_elems]);
                if (need_in) {
                    const ss = shared_stores.?;
                    const ckv_slice = if (ckv_pool.len > 0) ckv_pool[j * groups * ss.qk_dim ..][0 .. groups * ss.qk_dim] else ckv_pool;
                    const ik_slice = if (ik_pool.len > 0) ik_pool[j * groups * ss.index_head_dim ..][0 .. groups * ss.index_head_dim] else ik_pool;
                    const tk_slice = if (topk_pool.len > 0) topk_pool[j * seq_len * ss.topk ..][0 .. seq_len * ss.topk] else topk_pool;
                    batch_ins[j] = try ss.readWindowIn(wi + j, teacher.cfg, ckv_slice, ik_slice, tk_slice);
                }
                if (produce_out) {
                    batch_outs[j] = .{ .allocator = tgt_arena.allocator() };
                }
            }
            try teacher.forwardWindowBatchShared(
                tgt_arena.allocator(),
                xs[0 .. b * win_elems],
                b,
                seq_len,
                outs[0 .. b * win_elems],
                if (need_in) batch_ins[0..b] else null,
                if (produce_out) batch_outs[0..b] else null,
            );
            for (0..b) |j| {
                if (produce_out) {
                    try shared_stores.?.writeWindowOut(wi + j, &batch_outs[j], teacher.cfg, false);
                }
                try target_store.writeSeq(wi + j, outs[j * win_elems ..][0..win_elems]);
            }
            _ = tgt_arena.reset(.retain_capacity);
            wi += b;
        }
        if (produce_out) {
            try shared_stores.?.syncActive();
        }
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
    /// Total grouped output-projection rank across `o_groups` for tensor
    /// geometry; `testConfigJson` writes the HF per-group rank.
    o_lora: usize = 128,
    o_groups: usize = 2,
    moe_inter: usize = 128,
    shared_inter: usize = 128,
    num_experts: usize = 2,
    top_k: usize = 1,
    qk_nope: usize = 32,
    qk_rope: usize = 16,
    v_dim: usize = 64,
    index_n_heads: usize = 4,
    index_head_dim: usize = 128,
    index_topk: usize = 0,
};

fn testConfigJson(arena: Allocator, dims: TestFixtureDims, num_layers: usize) ![]const u8 {
    if (dims.o_groups == 0 or dims.o_lora % dims.o_groups != 0) {
        return error.InvalidTestFixture;
    }
    const o_lora_per_group = dims.o_lora / dims.o_groups;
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
        \\    "compress_rope_theta": 160000.0,
        \\    "hc_mult": 4,
        \\    "hc_sinkhorn_iters": 20,
        \\    "hc_eps": 0.000001,
        \\    "rope_scaling": {{
        \\      "main": {{"factor": 1.0, "beta_fast": 32.0, "beta_slow": 1.0,
        \\               "original_max_position_embeddings": 1048576}},
        \\      "compress": {{"factor": 16.0, "beta_fast": 32.0, "beta_slow": 1.0,
        \\                   "original_max_position_embeddings": 65536}}
        \\    }},
        \\    "rms_norm_eps": 0.00001,
        \\    "swiglu_limit": 10.0,
        \\    "routed_scaling_factor": 1.5,
        \\    "scoring_func": "sqrtsoftplus",
        \\    "norm_topk_prob": true,
        \\    "index_topk": {d},
        \\    "index_n_heads": {d},
        \\    "index_head_dim": {d},
        \\    "compress_ratios": [0, {d}]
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
        o_lora_per_group,
        dims.o_groups,
        dims.num_experts,
        dims.top_k,
        dims.qk_nope,
        dims.qk_rope,
        dims.v_dim,
        dims.index_topk,
        dims.index_n_heads,
        dims.index_head_dim,
        @min(num_layers, 2),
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
    omit_final_norm: bool = false,
    omit_mhc: ?[]const u8 = null,
    extra_o_proj_qad: bool = false,
    extra_compressor_qad: bool = false,
    extra_indexer_qad: bool = false,
    extra_hc_head: bool = false,
    dims: TestFixtureDims = .{},
    production_sparse: bool = false,
    production_sparse_raw: bool = false,
    sparse_missing_sink: bool = false,
    plain8_attention: bool = false,
};

fn testBuildCheckpoint(
    allocator: Allocator,
    io: std.Io,
    dir: []const u8,
    num_layers: usize,
    variant: FixtureVariant,
) !void {
    const dims = variant.dims;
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
    for (0..embed_shape[0] * embed_shape[1]) |i| {
        const v = (@as(f32, @floatFromInt(testMix32(@intCast(i + 3)) % 2000)) / 1000.0 - 1.0) * 0.05;
        const bits: u32 = @bitCast(v);
        const bf: u16 = @intCast(bits >> 16);
        std.mem.writeInt(u16, embed_bytes[i * 2 ..][0..2], bf, .little);
    }
    try list.append(a, .{
        .name = "model.embed_tokens.weight",
        .dtype = "BF16",
        .shape = try a.dupe(usize, &embed_shape),
        .data = embed_bytes,
    });
    try testAddF32Tensor(a, &list, "lm_head.weight", &.{ 64, dims.hidden }, 0.01);
    try testAddF32Tensor(a, &list, "opaque.extra.weight", &.{ 4, 4 }, 0.25);
    if (!variant.omit_final_norm) {
        try testAddF32Tensor(a, &list, "model.norm.weight", &.{dims.hidden}, 1.0);
    }

    const hc_mult: usize = 4;
    const mix_hc = (2 + hc_mult) * hc_mult;
    const hc_dim = hc_mult * dims.hidden;
    for (0..num_layers) |li| {
        const prefix = try std.fmt.allocPrint(a, "layers.{d}", .{li});
        const mhc_names = [_]struct { suffix: []const u8, shape: []const usize, fill: f32 }{
            .{ .suffix = "hc_attn_fn", .shape = &.{ mix_hc, hc_dim }, .fill = 0.0 },
            .{ .suffix = "hc_attn_scale", .shape = &.{3}, .fill = 1.0 },
            .{ .suffix = "hc_attn_base", .shape = &.{mix_hc}, .fill = 0.0 },
            .{ .suffix = "hc_ffn_fn", .shape = &.{ mix_hc, hc_dim }, .fill = 0.0 },
            .{ .suffix = "hc_ffn_scale", .shape = &.{3}, .fill = 1.0 },
            .{ .suffix = "hc_ffn_base", .shape = &.{mix_hc}, .fill = 0.0 },
        };
        for (mhc_names) |m| {
            const name = try std.fmt.allocPrint(a, "{s}.{s}", .{ prefix, m.suffix });
            if (variant.omit_mhc) |omit| {
                if (std.mem.eql(u8, omit, name)) continue;
            }
            try testAddF32Tensor(a, &list, name, m.shape, m.fill);
        }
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
            .{ .suffix = "attn.wkv", .rows = if (variant.production_sparse) qk_dim else dims.kv_lora + dims.qk_rope, .cols = dims.hidden, .p3 = false, .cb3 = false },
            .{ .suffix = "attn.wkv_b", .rows = dims.num_heads * (dims.qk_nope + dims.v_dim), .cols = dims.kv_lora, .p3 = false, .cb3 = false },
            .{ .suffix = "attn.wo_a", .rows = dims.o_lora, .cols = group_in, .p3 = false, .cb3 = false },
            .{ .suffix = "attn.wo_b", .rows = dims.hidden, .cols = dims.o_lora, .p3 = true, .cb3 = true },
            .{ .suffix = "ffn.shared_experts.w1", .rows = dims.shared_inter, .cols = dims.hidden, .p3 = false, .cb3 = false },
            .{ .suffix = "ffn.shared_experts.w3", .rows = dims.shared_inter, .cols = dims.hidden, .p3 = false, .cb3 = false },
            .{ .suffix = "ffn.shared_experts.w2", .rows = dims.hidden, .cols = dims.shared_inter, .p3 = true, .cb3 = false },
        };
        for (projections, 0..) |pj, pi| {
            const base = try std.fmt.allocPrint(a, "{s}.{s}", .{ prefix, pj.suffix });
            const is_attention_proj = std.mem.startsWith(u8, pj.suffix, "attn.");
            const use_p3 = pj.p3 and !(variant.plain8_attention and is_attention_proj);
            const use_cb3 = pj.cb3 and !(variant.plain8_attention and is_attention_proj);
            if (variant.omit_base) |omit| {
                if (std.mem.eql(u8, omit, base)) continue;
            }
            if (variant.omit_row_scale_for) |omit| {
                if (std.mem.eql(u8, omit, base)) {
                    // Write the codes/tile metadata by hand without row_scale.
                    try testAddQadTensor(a, &list, base, pj.rows, pj.cols, use_p3, use_cb3, @intCast(li * 1000 + pi * 37 + 11), true, false);
                    // Remove the just-added row_scale tensor.
                    var remove_idx: ?usize = null;
                    for (list.items, 0..) |t, ti| {
                        if (std.mem.endsWith(u8, t.name, ".hi2v6_row_scale") and std.mem.startsWith(u8, t.name, base)) remove_idx = ti;
                    }
                    if (remove_idx) |ri| _ = list.orderedRemove(ri);
                    continue;
                }
            }
            try testAddQadTensor(a, &list, base, pj.rows, pj.cols, use_p3, use_cb3, @intCast(li * 1000 + pi * 37 + 11), pi % 2 == 0, pi % 3 == 0);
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
    if (variant.extra_compressor_qad) {
        try testAddQadTensor(a, &list, "layers.0.attn.compressor.fused_wkv_wgate", 16, 128, false, false, 998, false, false);
    }
    if (variant.extra_indexer_qad) {
        try testAddQadTensor(a, &list, "layers.0.attn.indexer.unknown_proj", 16, 128, false, false, 997, false, false);
    }
    if (variant.extra_hc_head) {
        try testAddF32Tensor(a, &list, "layers.0.hc_head_fn", &.{ hc_mult, hc_dim }, 0.0);
    }
    if (variant.production_sparse) {
        if (num_layers < 2) return error.InvalidTestFixture;
        const qk_dim = dims.qk_nope + dims.qk_rope;
        const ih = dims.index_n_heads;
        const id = dims.index_head_dim;
        try testAddF32Tensor(a, &list, "layers.0.attn.attn_sink", &.{dims.num_heads}, 0.25);
        if (!variant.sparse_missing_sink) {
            try testAddF32Tensor(a, &list, "layers.1.attn.attn_sink", &.{dims.num_heads}, 0.25);
        }
        try testAddF32Tensor(a, &list, "layers.1.attn.compressor.norm.weight", &.{qk_dim}, 1.0);
        try testAddF32Tensor(a, &list, "layers.1.attn.indexer.k_norm.weight", &.{id}, 1.0);
        if (variant.production_sparse_raw) {
            try testAddF32Tensor(a, &list, "layers.1.attn.compressor.wkv.weight", &.{ qk_dim, dims.hidden }, 0.02);
            try testAddF32Tensor(a, &list, "layers.1.attn.compressor.wgate.weight", &.{ qk_dim, dims.hidden }, 0.02);
            try testAddF32Tensor(a, &list, "layers.1.attn.indexer.wq_b.weight", &.{ ih * id, dims.q_lora }, 0.02);
            try testAddF32Tensor(a, &list, "layers.1.attn.indexer.wk.weight", &.{ id, qk_dim }, 0.02);
            try testAddF32Tensor(a, &list, "layers.1.attn.indexer.weights_proj.weight", &.{ ih, dims.hidden }, 0.02);
        } else {
            try testAddQadTensor(a, &list, "layers.1.attn.compressor.wkv", qk_dim, dims.hidden, false, false, 211, false, false);
            try testAddQadTensor(a, &list, "layers.1.attn.compressor.wgate", qk_dim, dims.hidden, false, false, 212, false, false);
            try testAddQadTensor(a, &list, "layers.1.attn.indexer.wq_b", ih * id, dims.q_lora, false, false, 213, false, false);
            try testAddQadTensor(a, &list, "layers.1.attn.indexer.wk", id, qk_dim, false, false, 214, false, false);
            try testAddQadTensor(a, &list, "layers.1.attn.indexer.weights_proj", ih, dims.hidden, false, false, 215, false, false);
        }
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

fn testHasLayerParam(params: []const layerwise.Param, name: []const u8) bool {
    for (params) |p| {
        if (std.mem.eql(u8, p.name, name)) return true;
    }
    return false;
}

test "dsv41 qad model qadLayer applies plain8/attention selection and loop config" {
    const allocator = testing.allocator;
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const tmp_len = try tmp.dir.realPath(io, &path_buf);
    const tmp_root = path_buf[0..tmp_len];

    const tokens = 2;
    const hidden = 128;
    const hidden_batch = try allocator.alloc(f32, tokens * hidden);
    defer allocator.free(hidden_batch);
    for (hidden_batch, 0..) |*v, i| {
        const f: f32 = @floatFromInt(i % 17);
        v.* = (f - 8.0) * 0.01;
    }

    // Baseline fixture: q_b/o_b are p3sum (trainable), q_a/kv_a/wo_a plain8.
    {
        const src_dir = try std.fs.path.join(allocator, &.{ tmp_root, "sel_base" });
        defer allocator.free(src_dir);
        try testBuildCheckpoint(allocator, io, src_dir, 2, .{});
        var model = try Model.init(allocator, io, src_dir, .{});
        defer model.deinit();
        const sel = layerParamSelection(&model.layers[0]);
        try testing.expect(sel.attn_has_trainable);
        try testing.expect(!sel.freeze_attn_norms);

        var ql = try model.qadLayer(allocator, 0, hidden_batch, tokens, .{
            .layerwise = .{
                .steps = 200,
                .val = 8,
                .lr_scale = 0.01,
                .lr_lut = 0.01,
                .target_bpw = 3.0,
            },
        });
        defer ql.deinit();
        try testing.expectEqual(@as(usize, 200), ql.layerwise_cfg.steps);
        try testing.expectEqual(@as(usize, 4), ql.layerwise_cfg.batch);
        try testing.expectEqual(@as(usize, 1), ql.layerwise_cfg.accum);
        try testing.expectEqual(@as(usize, 8), ql.layerwise_cfg.val);

        try testing.expect(testHasLayerParam(ql.params, "layer.0.q_b.scale_mult"));
        try testing.expect(testHasLayerParam(ql.params, "layer.0.q_b.cb3_a_pos"));
        try testing.expect(testHasLayerParam(ql.params, "layer.0.o_b.scale_mult"));
        try testing.expect(testHasLayerParam(ql.params, "layer.0.shared_down.scale_mult"));
        try testing.expect(!testHasLayerParam(ql.params, "layer.0.q_a.scale_mult"));
        try testing.expect(!testHasLayerParam(ql.params, "layer.0.kv_a.scale_mult"));
        try testing.expect(!testHasLayerParam(ql.params, "layer.0.kv_b.scale_mult"));
        try testing.expect(!testHasLayerParam(ql.params, "layer.0.o_a.0.scale_mult"));
        try testing.expect(!testHasLayerParam(ql.params, "layer.0.experts.scale_mult_gu"));
        try testing.expect(!testHasLayerParam(ql.params, "layer.0.experts.scale_mult_dn"));
        for (ql.params) |p| try testing.expect(std.mem.indexOf(u8, p.name, "norm") == null);
    }

    // All-attention-plain8 fixture: attention norm freeze is active and no
    // attention QAD parameter is appended; only non-attention shared_down
    // remains trainable.
    {
        const src_dir = try std.fs.path.join(allocator, &.{ tmp_root, "sel_plain8_attn" });
        defer allocator.free(src_dir);
        try testBuildCheckpoint(allocator, io, src_dir, 2, .{ .plain8_attention = true });
        var model = try Model.init(allocator, io, src_dir, .{});
        defer model.deinit();
        const sel = layerParamSelection(&model.layers[0]);
        try testing.expect(!sel.attn_has_trainable);
        try testing.expect(sel.freeze_attn_norms);

        var ql = try model.qadLayer(allocator, 0, hidden_batch, tokens, .{
            .layerwise = .{
                .steps = 200,
                .val = 8,
                .lr_scale = 0.01,
                .lr_lut = 0.01,
                .target_bpw = 3.0,
            },
        });
        defer ql.deinit();
        try testing.expectEqual(@as(usize, 1), ql.params.len);
        try testing.expectEqualStrings(
            "layer.0.shared_down.scale_mult",
            ql.params[0].name,
        );
        try testing.expect(!testHasLayerParam(ql.params, "layer.0.q_b.scale_mult"));
        try testing.expect(!testHasLayerParam(ql.params, "layer.0.q_b.cb3_a_pos"));
        try testing.expect(!testHasLayerParam(ql.params, "layer.0.o_b.scale_mult"));
    }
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

    // Embedding/LM-head and full token-level forward with mHC seams.
    {
        const ids = [_]u32{ 0, 1, 7 };
        const emb = try model.embedTokens(allocator, &ids);
        defer allocator.free(emb);
        try testing.expectEqual(@as(usize, ids.len * model.cfg.hidden_size), emb.len);
        for (emb) |v| try testing.expect(std.math.isFinite(v));
        const hidden = try model.forwardTokens(allocator, &ids);
        defer allocator.free(hidden);
        try testing.expectEqual(@as(usize, ids.len * model.cfg.hidden_size), hidden.len);
        for (hidden) |v| try testing.expect(std.math.isFinite(v));
        const logits = try model.forwardLogits(allocator, &ids);
        defer allocator.free(logits);
        try testing.expectEqual(@as(usize, ids.len * model.cfg.vocab_size), logits.len);
        for (logits) |v| try testing.expect(std.math.isFinite(v));
        const logits2 = try model.lmHeadLogits(allocator, hidden, ids.len);
        defer allocator.free(logits2);
        try testing.expectEqualSlices(f32, logits, logits2);
        try testing.expectError(error.TokenIdOutOfRange, model.embedTokens(allocator, &.{@intCast(model.cfg.vocab_size)}));

        // Both mHC seam weight sets must influence the forward.
        const mix_hc = model.cfg.mixHc();
        const hc_dim = model.cfg.hcDim();
        try testing.expectEqual(mix_hc, model.mhc[0].attn_base.len);
        try testing.expectEqual(mix_hc * hc_dim, model.mhc[0].attn_fn.len);
        const orig_attn_scale = model.mhc[0].attn_scale[0];
        model.mhc[0].attn_scale[0] = orig_attn_scale + 4.0;
        const attn_changed = try model.forwardTokens(allocator, &ids);
        defer allocator.free(attn_changed);
        model.mhc[0].attn_scale[0] = orig_attn_scale;
        var attn_differs = false;
        for (hidden, attn_changed) |a, b| {
            if (@abs(a - b) > 1e-6) attn_differs = true;
        }
        try testing.expect(attn_differs);

        const orig_ffn_scale = model.mhc[0].ffn_scale[0];
        model.mhc[0].ffn_scale[0] = orig_ffn_scale + 4.0;
        const ffn_changed = try model.forwardTokens(allocator, &ids);
        defer allocator.free(ffn_changed);
        model.mhc[0].ffn_scale[0] = orig_ffn_scale;
        var ffn_differs = false;
        for (hidden, ffn_changed) |a, b| {
            if (@abs(a - b) > 1e-6) ffn_differs = true;
        }
        try testing.expect(ffn_differs);

        // Explicit contiguous positions are accepted (RoPE is translation
        // invariant for a full uncached forward), while arbitrary schedules
        // are rejected rather than silently mis-rotated.
        const pos0 = [_]u32{ 0, 1, 2 };
        const pos2 = [_]u32{ 2, 3, 4 };
        const shifted = try model.forwardTokensAt(allocator, &ids, &pos2);
        defer allocator.free(shifted);
        try testing.expectEqual(hidden.len, shifted.len);
        for (shifted) |v| try testing.expect(std.math.isFinite(v));
        try testing.expectEqual(@as(u32, 0), model.layers[0].cfg.position_offset);
        try testing.expectError(
            error.UnsupportedRotaryPositions,
            model.forwardTokensAt(allocator, &ids, &[_]u32{ 0, 2, 1 }),
        );
        const same0 = try model.forwardTokensAt(allocator, &ids, &pos0);
        defer allocator.free(same0);
        try testing.expectEqualSlices(f32, hidden, same0);
    }

    // Per-layer Config carries compress_ratio and YaRN parameters.
    {
        try testing.expectEqual(@as(u32, 0), model.layers[0].cfg.compress_ratio);
        try testing.expectEqual(@as(u32, 2), model.layers[1].cfg.compress_ratio);
        const layer0_scaling = try model.layers[0].cfg.ropeScaling();
        try testing.expectEqual(@as(f32, 1.0), layer0_scaling.factor);
        const layer1_scaling = try model.layers[1].cfg.ropeScaling();
        try testing.expectEqual(@as(f32, 16.0), layer1_scaling.factor);
        try testing.expectEqual(@as(f32, 160000.0), layer1_scaling.theta);
    }

    // YaRN selection: layer 0 is SWA/plain, layer 1 is compressed (ratio 2).
    {
        const plain = try model.ropeScalingForLayer(0);
        try testing.expectEqual(@as(f32, 10000.0), plain.theta);
        try testing.expectEqual(@as(f32, 1.0), plain.factor);
        try testing.expectEqual(@as(usize, 1048576), plain.original_max_position_embeddings);
        const compressed = try model.ropeScalingForLayer(1);
        try testing.expectEqual(@as(f32, 160000.0), compressed.theta);
        try testing.expectEqual(@as(f32, 16.0), compressed.factor);
        try testing.expectEqual(@as(usize, 65536), compressed.original_max_position_embeddings);
        var rx: [8]f32 = .{ 0.1, -0.2, 0.3, -0.4, 0.5, -0.6, 0.7, -0.8 };
        const positions = [_]u32{3};
        var rot = try model.applyLayerRotary(allocator, 1, &rx, 1, 8, 4, &positions, false);
        defer rot.deinit();
        try testing.expectEqual(@as(usize, 8), rot.out.len);
        for (rot.out) |v| try testing.expect(std.math.isFinite(v));
        try testing.expectEqual(@as(f32, rx[0]), rot.out[0]);
        try testing.expect(@abs(rot.out[5] - rx[5]) > 1e-6);
    }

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

    // Plain8 q_a scale is frozen; non-plain8 q_b scale trains.
    for (model.layers[0].q_a.scale_mult) |v| try testing.expectEqual(@as(f32, 1.0), v);
    const trained_q_b = try allocator.dupe(f32, model.layers[0].q_b.scale_mult);
    defer allocator.free(trained_q_b);
    var any_changed = false;
    for (trained_q_b) |v| {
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

    // Fixed plain8 q_a row scale is byte-identical; trainable q_b row scale
    // was folded in layer 0, while layer 1 stayed byte-identical.
    const qa_rs_name = "layers.0.attn.wq_a.hi2v6_row_scale";
    try testing.expectEqualSlices(u8, source_sf.data(source_sf.get(qa_rs_name).?), out_sf.data(out_sf.get(qa_rs_name).?));
    const qb_base = "layers.0.attn.wq_b";
    const rs_name = try std.fmt.allocPrint(allocator, "{s}.hi2v6_row_scale", .{qb_base});
    defer allocator.free(rs_name);
    const src_rs_meta = source_sf.get(rs_name).?;
    const out_rs_meta = out_sf.get(rs_name).?;
    try testing.expect(!std.mem.eql(u8, source_sf.data(src_rs_meta), out_sf.data(out_rs_meta)));
    const out_raw = out_sf.data(out_rs_meta);
    for (0..model.layers[0].q_b.rows) |r| {
        const got: f32 = @bitCast(std.mem.readInt(u32, out_raw[r * 4 ..][0..4], .little));
        const expect: f32 = model.layers[0].q_b.row_scale[r] * model.layers[0].q_b.scale_mult[r];
        try testing.expectEqual(@as(u32, @bitCast(expect)), @as(u32, @bitCast(got)));
    }
    const layer1_rs_name = "layers.1.attn.wq_b.hi2v6_row_scale";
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
    for (0..model.layers[0].q_b.rows) |r| {
        const want = model.layers[0].q_b.row_scale[r] * model.layers[0].q_b.scale_mult[r];
        try testing.expectEqual(@as(u32, @bitCast(want)), @as(u32, @bitCast(reloaded.layers[0].q_b.row_scale[r])));
        try testing.expectEqual(@as(f32, 1.0), reloaded.layers[0].q_b.scale_mult[r]);
    }
    const ry = try reloaded.forward(allocator, x, tokens);
    defer allocator.free(ry);
    for (ry) |v| try testing.expect(std.math.isFinite(v));
}

test "dsv41 qad model loads sparse production raw and qad and exports frozen fields" {
    const allocator = testing.allocator;
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const tmp_len = try tmp.dir.realPath(io, &path_buf);
    const tmp_root = path_buf[0..tmp_len];

    const prod_dims = TestFixtureDims{
        .qk_nope = 64,
        .qk_rope = 64,
        .v_dim = 128,
        .index_n_heads = 16,
        .index_head_dim = 128,
        .index_topk = 2,
    };
    for ([_]bool{ false, true }) |raw| {
        const tag: u8 = if (raw) 'r' else 'q';
        const src_dir = try std.fmt.allocPrint(allocator, "{s}/prod_src_{c}", .{ tmp_root, tag });
        defer allocator.free(src_dir);
        const out_dir = try std.fmt.allocPrint(allocator, "{s}/prod_out_{c}", .{ tmp_root, tag });
        defer allocator.free(out_dir);
        try testBuildCheckpoint(allocator, io, src_dir, 2, .{
            .dims = prod_dims,
            .production_sparse = true,
            .production_sparse_raw = raw,
        });

        var model = try Model.init(allocator, io, src_dir, .{});
        defer model.deinit();
        try testing.expectEqual(@as(usize, 2), model.layers.len);
        try testing.expect(model.layers[0].cfg.sparse_mla);
        try testing.expectEqual(model.layers[0].cfg.qkDim(), model.layers[0].shape.kv_a_rows);
        try testing.expectEqual(@as(usize, 128), model.layers[0].kv_a.rows);
        try testing.expectEqual(model.layers[1].cfg.qkDim(), model.layers[1].shape.kv_a_rows);
        try testing.expectEqual(@as(usize, 128), model.layers[1].kv_a.rows);
        try testing.expectEqual(@as(u32, 0), model.layers[0].cfg.compress_ratio);
        try testing.expectEqual(@as(usize, 0), model.layers[0].cfg.indexer_topk);
        const sp0 = model.layers[0].production.?.sparse orelse return error.TestUnexpectedResult;
        try testing.expectEqual(@as(usize, 4), sp0.sink.len);
        try testing.expect(sp0.compressor == null);
        try testing.expect(sp0.indexer == null);
        try testing.expect(model.layers[1].cfg.sparse_mla);
        try testing.expectEqual(@as(usize, 16), model.layers[1].cfg.indexer_num_heads);
        try testing.expectEqual(@as(usize, 128), model.layers[1].cfg.indexer_head_dim);
        try testing.expectEqual(@as(usize, 64), model.layers[1].cfg.indexer_rope_dim);
        try testing.expectEqual(@as(usize, 2), model.layers[1].cfg.indexer_topk);

        const prod = model.layers[1].production orelse return error.TestUnexpectedResult;
        const sp = prod.sparse orelse return error.TestUnexpectedResult;
        try testing.expectEqual(@as(usize, 4), sp.sink.len);
        const comp = sp.compressor orelse return error.TestUnexpectedResult;
        try testing.expectEqual(@as(usize, 128 * 128), comp.wkv.len);
        try testing.expectEqual(@as(usize, 128 * 128), comp.wgate.len);
        try testing.expectEqual(@as(usize, 128), comp.norm.len);
        const ix = sp.indexer orelse return error.TestUnexpectedResult;
        try testing.expectEqual(@as(usize, 16 * 128 * 128), ix.wq.len);
        try testing.expectEqual(@as(usize, 128 * 128), ix.wk.len);
        try testing.expectEqual(@as(usize, 16 * 128), ix.weights_proj.len);
        try testing.expectEqual(@as(usize, 128), ix.k_norm.len);
        try testing.expect(qad.isFiniteSlice(comp.wkv));
        try testing.expect(qad.isFiniteSlice(comp.wgate));
        try testing.expect(qad.isFiniteSlice(ix.wq));
        try testing.expect(qad.isFiniteSlice(ix.wk));
        try testing.expect(qad.isFiniteSlice(ix.weights_proj));
        var nonzero = false;
        for (comp.wkv) |v| {
            if (v != 0.0) nonzero = true;
        }
        try testing.expect(nonzero);

        const ids = [_]u32{ 0, 1, 2, 3, 4, 5 };
        const hidden = try model.forwardTokens(allocator, &ids);
        defer allocator.free(hidden);
        try testing.expectEqual(@as(usize, ids.len * model.cfg.hidden_size), hidden.len);
        for (hidden) |v| try testing.expect(std.math.isFinite(v));
        const logits = try model.forwardLogits(allocator, &ids);
        defer allocator.free(logits);
        for (logits) |v| try testing.expect(std.math.isFinite(v));

        const hidden_batch = try allocator.alloc(f32, ids.len * model.cfg.hidden_size);
        defer allocator.free(hidden_batch);
        for (hidden_batch, 0..) |*v, i| {
            v.* = (@as(f32, @floatFromInt(testMix32(@intCast(i + 23)) % 2000)) / 1000.0 - 1.0) * 0.5;
        }
        var ql = try model.qadLayer(allocator, 1, hidden_batch, ids.len, .{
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
        const rep = try ql.run();
        try testing.expect(rep.exported);
        try testing.expectEqual(@as(usize, 1), rep.optimizer_steps);
        try testing.expectEqual(@as(usize, 0), rep.skipped_steps);

        const exp = try model.exportQad(io, allocator, out_dir);
        try testing.expectEqual(model.exports.len, exp.updated_row_scales);
        try testing.expectEqual(@as(usize, 8), exp.updated_cb3_fields);

        const src_st = try std.fs.path.join(allocator, &.{ src_dir, "model.safetensors" });
        defer allocator.free(src_st);
        const out_st = try std.fs.path.join(allocator, &.{ out_dir, "model.safetensors" });
        defer allocator.free(out_st);
        var src_sf = try SafetensorsFile.open(allocator, io, src_st);
        defer src_sf.deinit();
        var out_sf = try SafetensorsFile.open(allocator, io, out_st);
        defer out_sf.deinit();
        try testing.expectEqual(src_sf.tensors.len, out_sf.tensors.len);
        try testing.expectEqualSlices(
            u8,
            src_sf.data(src_sf.get("layers.1.attn.attn_sink").?),
            out_sf.data(out_sf.get("layers.1.attn.attn_sink").?),
        );
        if (!raw) {
            const frozen_rs = [_][]const u8{
                "layers.1.attn.compressor.wkv.hi2v6_row_scale",
                "layers.1.attn.compressor.wgate.hi2v6_row_scale",
                "layers.1.attn.indexer.wq_b.hi2v6_row_scale",
                "layers.1.attn.indexer.wk.hi2v6_row_scale",
                "layers.1.attn.indexer.weights_proj.hi2v6_row_scale",
            };
            for (frozen_rs) |name| {
                try testing.expectEqualSlices(
                    u8,
                    src_sf.data(src_sf.get(name).?),
                    out_sf.data(out_sf.get(name).?),
                );
            }
        }
    }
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

    // Missing final norm / missing mHC seam weights are hard errors.
    {
        const dir = try std.fs.path.join(allocator, &.{ tmp_root, "src_missing_norm" });
        defer allocator.free(dir);
        try testBuildCheckpoint(allocator, io, dir, 1, .{ .omit_final_norm = true });
        try testing.expectError(error.MissingTensor, Model.init(allocator, io, dir, .{}));
    }
    {
        const dir = try std.fs.path.join(allocator, &.{ tmp_root, "src_missing_mhc" });
        defer allocator.free(dir);
        try testBuildCheckpoint(allocator, io, dir, 1, .{ .omit_mhc = "layers.0.hc_ffn_base" });
        try testing.expectError(error.MissingTensor, Model.init(allocator, io, dir, .{}));
    }

    // Recognized-but-unsupported roles remain explicit errors.
    {
        const dir = try std.fs.path.join(allocator, &.{ tmp_root, "src_compressor" });
        defer allocator.free(dir);
        try testBuildCheckpoint(allocator, io, dir, 1, .{ .extra_compressor_qad = true });
        try testing.expectError(error.UnsupportedCompressorTensor, Model.init(allocator, io, dir, .{}));
    }
    {
        const dir = try std.fs.path.join(allocator, &.{ tmp_root, "src_indexer" });
        defer allocator.free(dir);
        try testBuildCheckpoint(allocator, io, dir, 1, .{ .extra_indexer_qad = true });
        try testing.expectError(error.UnsupportedIndexerTensor, Model.init(allocator, io, dir, .{}));
    }
    {
        const dir = try std.fs.path.join(allocator, &.{ tmp_root, "src_hc_head" });
        defer allocator.free(dir);
        try testBuildCheckpoint(allocator, io, dir, 1, .{ .extra_hc_head = true });
        try testing.expectError(error.UnsupportedHcHeadTensor, Model.init(allocator, io, dir, .{}));
    }
    {
        const dir = try std.fs.path.join(allocator, &.{ tmp_root, "src_sparse_missing_sink" });
        defer allocator.free(dir);
        try testBuildCheckpoint(allocator, io, dir, 2, .{
            .dims = .{
                .qk_nope = 64,
                .qk_rope = 64,
                .v_dim = 128,
                .index_n_heads = 16,
                .index_head_dim = 128,
                .index_topk = 2,
            },
            .production_sparse = true,
            .sparse_missing_sink = true,
        });
        try testing.expectError(error.MissingSparseProductionTensor, Model.init(allocator, io, dir, .{}));
    }
}

test "dsv41 qad model forward capture matches forwardTokens and records layer inputs" {
    const allocator = testing.allocator;
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const tmp_len = try tmp.dir.realPath(io, &path_buf);
    const src_dir = try std.fs.path.join(allocator, &.{ path_buf[0..tmp_len], "src_capture" });
    defer allocator.free(src_dir);
    try testBuildCheckpoint(allocator, io, src_dir, 2, .{});

    var model = try Model.init(allocator, io, src_dir, .{});
    defer model.deinit();

    const ids = [_]u32{ 0, 1, 7 };
    const hidden = try model.forwardTokens(allocator, &ids);
    defer allocator.free(hidden);
    var cap = try model.forwardTokensCapture(allocator, &ids);
    defer cap.deinit();

    try testing.expectEqual(model.layers.len, cap.layer_inputs.len);
    try testing.expectEqualSlices(f32, hidden, cap.final_hidden);
    const emb = try model.embedTokens(allocator, &ids);
    defer allocator.free(emb);
    try testing.expectEqualSlices(f32, emb, cap.layer_inputs[0]);
    for (cap.layer_inputs, 0..) |inp, li| {
        try testing.expectEqual(ids.len * model.cfg.hidden_size, inp.len);
        for (inp) |v| try testing.expect(std.math.isFinite(v));
        if (li > 0) try testing.expect(!std.mem.eql(f32, cap.layer_inputs[li - 1], inp));
    }
    try testing.expectError(error.InvalidShape, model.forwardTokensCapture(allocator, &.{}));
}

test "dsv41 qad model sharded checkpoint reads tensors across shards" {
    const allocator = testing.allocator;
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const tmp_len = try tmp.dir.realPath(io, &path_buf);
    const dir = path_buf[0..tmp_len];

    const shape_a = [_]usize{ 2, 2 };
    const shape_b = [_]usize{2};
    const a_data = [_]f32{ 1.5, -2.25, 3.0, 4.5 };
    const b_data = [_]u32{ 0x11223344, 0x55667788 };
    const metadata = [_]safetensors_write.MetadataEntry{
        .{ .key = "format", .value = "hi2" },
    };
    const shard_0 = "model-00001-of-00002.safetensors";
    const shard_1 = "model-00002-of-00002.safetensors";

    const shard_0_path = try std.fs.path.join(allocator, &.{ dir, shard_0 });
    defer allocator.free(shard_0_path);
    try safetensors_write.writeWithMetadata(allocator, io, shard_0_path, &.{
        .{
            .name = "layer.alpha.weight",
            .dtype = "F32",
            .shape = &shape_a,
            .data = std.mem.sliceAsBytes(&a_data),
        },
    }, &metadata);
    const shard_1_path = try std.fs.path.join(allocator, &.{ dir, shard_1 });
    defer allocator.free(shard_1_path);
    try safetensors_write.writeWithMetadata(allocator, io, shard_1_path, &.{
        .{
            .name = "layer.beta.codes",
            .dtype = "U32",
            .shape = &shape_b,
            .data = std.mem.sliceAsBytes(&b_data),
        },
    }, &metadata);

    const index_path = try std.fs.path.join(allocator, &.{ dir, "model.safetensors.index.json" });
    defer allocator.free(index_path);
    try writeBytes(io, index_path,
        \\{"metadata":{"total_size":24},"weight_map":{
        \\"layer.alpha.weight":"model-00001-of-00002.safetensors",
        \\"layer.beta.codes":"model-00002-of-00002.safetensors"}}
    );

    var sf = try SafetensorsFile.openCheckpoint(allocator, io, dir);
    defer sf.deinit();
    try testing.expectEqual(@as(usize, 2), sf.shards.len);

    const alpha = sf.get("layer.alpha.weight") orelse return error.MissingTensor;
    try testing.expectEqual(DType.f32, alpha.dtype.?);
    try testing.expectEqualSlices(usize, &shape_a, alpha.shapeSlice());
    try testing.expectEqual(@as(usize, 0), alpha.data_off_start);
    try testing.expectEqual(@as(usize, 16), alpha.data_off_end);
    try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(&a_data), sf.data(alpha));

    const beta = sf.get("layer.beta.codes") orelse return error.MissingTensor;
    try testing.expectEqual(DType.u32, beta.dtype.?);
    try testing.expectEqualSlices(usize, &shape_b, beta.shapeSlice());
    try testing.expectEqual(@as(usize, 0), beta.data_off_start);
    try testing.expectEqual(@as(usize, 8), beta.data_off_end);
    try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(&b_data), sf.data(beta));

    try testing.expectEqual(@as(usize, 1), sf.metadata.len);
    try testing.expectEqualStrings("format", sf.metadata[0].key);
    try testing.expectEqualStrings("hi2", sf.metadata[0].value);
}

test "dsv41 qad model O(L) prefix streams match O(L^2) captureLayerInputs bit-identically" {
    const allocator = testing.allocator;
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const tmp_len = try tmp.dir.realPath(io, &path_buf);
    const root = path_buf[0..tmp_len];
    const src_dir = try std.fs.path.join(allocator, &.{ root, "src_prefix" });
    defer allocator.free(src_dir);
    try testBuildCheckpoint(allocator, io, src_dir, 3, .{});

    var shell = try ModelShell.init(allocator, io, src_dir, .{});
    defer shell.deinit();
    var overlay = QadOverlay.init(allocator);
    defer overlay.deinit();

    const seq_len: usize = 4;
    const n_windows: usize = 2;
    const tokens = [_]u32{ 0, 1, 7, 13, 2, 5, 11, 19 };
    const hidden = shell.hiddenSize();
    const hc = shell.cfg.hc_mult;
    const hc_hidden = hc * hidden;

    const res_path = try std.fs.path.join(allocator, &.{ root, "res.f32" });
    defer allocator.free(res_path);
    const pp_path = try std.fs.path.join(allocator, &.{ root, "pp.f32" });
    defer allocator.free(pp_path);
    const ref_path = try std.fs.path.join(allocator, &.{ root, "ref.bf16" });
    defer allocator.free(ref_path);
    const stream_path = try std.fs.path.join(allocator, &.{ root, "stream.bf16" });
    defer allocator.free(stream_path);

    var res_store = try CalibStore.initFile(allocator, io, res_path, n_windows, seq_len, hc_hidden, .f32);
    defer res_store.deinit();
    var pp_store = try CalibStore.initFile(allocator, io, pp_path, n_windows, seq_len, hc, .f32);
    defer pp_store.deinit();
    try shell.initPrefixStreams(allocator, &tokens, seq_len, &res_store, &pp_store);

    const ref_buf = try allocator.alloc(f32, seq_len * hidden);
    defer allocator.free(ref_buf);
    const stream_buf = try allocator.alloc(f32, seq_len * hidden);
    defer allocator.free(stream_buf);

    for (0..3) |li| {
        var ref_store = try CalibStore.initFile(allocator, io, ref_path, n_windows, seq_len, hidden, .bf16);
        defer ref_store.deinit();
        try shell.captureLayerInputs(allocator, &tokens, seq_len, li, &ref_store, &overlay);

        if (li > 0) {
            var stream_store = try CalibStore.initFile(allocator, io, stream_path, n_windows, seq_len, hidden, .bf16);
            defer stream_store.deinit();
            try shell.collapsePrefixToStore(allocator, &res_store, &pp_store, seq_len, &stream_store);

            for (0..n_windows) |wi| {
                try ref_store.readSeqInto(wi, ref_buf);
                try stream_store.readSeqInto(wi, stream_buf);
                try testing.expectEqualSlices(f32, ref_buf, stream_buf);
            }
        }

        if (li + 1 < 3) {
            var loader = try LayerLoader.load(&shell, li, &overlay);
            defer loader.deinit();
            try shell.advancePrefixStreams(allocator, &loader.layer, &loader.mhc, &res_store, &pp_store, seq_len, li > 0);
        }
    }
}

fn testBuildUnquantizedCheckpoint(
    allocator: Allocator,
    io: std.Io,
    dir: []const u8,
    num_layers: usize,
    dims: TestFixtureDims,
    amp: f32,
) !void {
    var arena_state = std.heap.ArenaAllocator.init(allocator);
    defer arena_state.deinit();
    const a = arena_state.allocator();

    try std.Io.Dir.cwd().createDirPath(io, dir);
    const cfg_json = try testConfigJson(a, dims, num_layers);
    const cfg_path = try std.fs.path.join(a, &.{ dir, "config.json" });
    try writeBytes(io, cfg_path, cfg_json);

    var list = std.ArrayList(TestTensor).empty;
    const embed_shape = [_]usize{ 64, dims.hidden };
    const embed_bytes = try a.alloc(u8, embed_shape[0] * embed_shape[1] * 2);
    for (0..embed_shape[0] * embed_shape[1]) |i| {
        const v = (@as(f32, @floatFromInt(testMix32(@intCast(i + 3)) % 2000)) / 1000.0 - 1.0) * 0.05;
        const bits: u32 = @bitCast(v);
        const bf: u16 = @intCast(bits >> 16);
        std.mem.writeInt(u16, embed_bytes[i * 2 ..][0..2], bf, .little);
    }
    try list.append(a, .{
        .name = "embed.weight",
        .dtype = "BF16",
        .shape = try a.dupe(usize, &embed_shape),
        .data = embed_bytes,
    });

    const hc_mult: usize = 4;
    const mix_hc = (2 + hc_mult) * hc_mult;
    const hc_dim = hc_mult * dims.hidden;
    const group_heads = dims.num_heads / dims.o_groups;
    const group_in = group_heads * dims.v_dim;
    const qk_dim = dims.qk_nope + dims.qk_rope;

    for (0..num_layers) |li| {
        const prefix = try std.fmt.allocPrint(a, "layers.{d}", .{li});
        try testAddF32Tensor(a, &list, try std.fmt.allocPrint(a, "{s}.hc_attn_fn", .{prefix}), &.{ mix_hc, hc_dim }, 0.0);
        try testAddF32Tensor(a, &list, try std.fmt.allocPrint(a, "{s}.hc_attn_scale", .{prefix}), &.{3}, 1.0);
        try testAddF32Tensor(a, &list, try std.fmt.allocPrint(a, "{s}.hc_attn_base", .{prefix}), &.{mix_hc}, 0.0);
        try testAddF32Tensor(a, &list, try std.fmt.allocPrint(a, "{s}.hc_ffn_fn", .{prefix}), &.{ mix_hc, hc_dim }, 0.0);
        try testAddF32Tensor(a, &list, try std.fmt.allocPrint(a, "{s}.hc_ffn_scale", .{prefix}), &.{3}, 1.0);
        try testAddF32Tensor(a, &list, try std.fmt.allocPrint(a, "{s}.hc_ffn_base", .{prefix}), &.{mix_hc}, 0.0);

        try testAddF32Tensor(a, &list, try std.fmt.allocPrint(a, "{s}.attn_norm.weight", .{prefix}), &.{dims.hidden}, 1.0);
        try testAddF32Tensor(a, &list, try std.fmt.allocPrint(a, "{s}.ffn_norm.weight", .{prefix}), &.{dims.hidden}, 1.0);
        try testAddF32Tensor(a, &list, try std.fmt.allocPrint(a, "{s}.attn.q_norm.weight", .{prefix}), &.{dims.q_lora}, 1.0);
        try testAddF32Tensor(a, &list, try std.fmt.allocPrint(a, "{s}.attn.kv_norm.weight", .{prefix}), &.{dims.kv_lora}, 1.0);
        try testAddF32Tensor(a, &list, try std.fmt.allocPrint(a, "{s}.ffn.gate.weight", .{prefix}), &.{ dims.num_experts, dims.hidden }, 0.01);
        try testAddF32Tensor(a, &list, try std.fmt.allocPrint(a, "{s}.ffn.gate.bias", .{prefix}), &.{dims.num_experts}, 0.0);

        try testAddF32Tensor(a, &list, try std.fmt.allocPrint(a, "{s}.attn.wq_a.weight", .{prefix}), &.{ dims.q_lora, dims.hidden }, amp);
        try testAddF32Tensor(a, &list, try std.fmt.allocPrint(a, "{s}.attn.wq_b.weight", .{prefix}), &.{ dims.num_heads * qk_dim, dims.q_lora }, amp);
        try testAddF32Tensor(a, &list, try std.fmt.allocPrint(a, "{s}.attn.wkv.weight", .{prefix}), &.{ dims.kv_lora + dims.qk_rope, dims.hidden }, amp);
        try testAddF32Tensor(a, &list, try std.fmt.allocPrint(a, "{s}.attn.wkv_b.weight", .{prefix}), &.{ dims.num_heads * (dims.qk_nope + dims.v_dim), dims.kv_lora }, amp);
        try testAddF32Tensor(a, &list, try std.fmt.allocPrint(a, "{s}.attn.wo_a.weight", .{prefix}), &.{ dims.o_lora, group_in }, amp);
        try testAddF32Tensor(a, &list, try std.fmt.allocPrint(a, "{s}.attn.wo_b.weight", .{prefix}), &.{ dims.hidden, dims.o_lora }, amp);
        try testAddF32Tensor(a, &list, try std.fmt.allocPrint(a, "{s}.ffn.shared_experts.w1.weight", .{prefix}), &.{ dims.shared_inter, dims.hidden }, amp);
        try testAddF32Tensor(a, &list, try std.fmt.allocPrint(a, "{s}.ffn.shared_experts.w3.weight", .{prefix}), &.{ dims.shared_inter, dims.hidden }, amp);
        try testAddF32Tensor(a, &list, try std.fmt.allocPrint(a, "{s}.ffn.shared_experts.w2.weight", .{prefix}), &.{ dims.hidden, dims.shared_inter }, amp);
        for (0..dims.num_experts) |e| {
            try testAddF32Tensor(a, &list, try std.fmt.allocPrint(a, "{s}.ffn.experts.{d}.w1.weight", .{ prefix, e }), &.{ dims.moe_inter, dims.hidden }, amp);
            try testAddF32Tensor(a, &list, try std.fmt.allocPrint(a, "{s}.ffn.experts.{d}.w3.weight", .{ prefix, e }), &.{ dims.moe_inter, dims.hidden }, amp);
            try testAddF32Tensor(a, &list, try std.fmt.allocPrint(a, "{s}.ffn.experts.{d}.w2.weight", .{ prefix, e }), &.{ dims.hidden, dims.moe_inter }, amp);
        }
    }

    const out_fields = try a.alloc(safetensors_write.Field, list.items.len);
    for (list.items, 0..) |t, i| {
        out_fields[i] = .{ .name = t.name, .dtype = t.dtype, .shape = t.shape, .data = t.data };
    }
    const st_path = try std.fs.path.join(a, &.{ dir, "model.safetensors" });
    try safetensors_write.writeWithMetadata(allocator, io, st_path, out_fields, &.{.{ .key = "source", .value = "teacher_raw_test" }});
}

test "dsv41 qad model TeacherSource computes clean target_store and improves QAD" {
    const allocator = testing.allocator;
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const tmp_len = try tmp.dir.realPath(io, &path_buf);
    const root = path_buf[0..tmp_len];

    const ptq_dir = try std.fs.path.join(allocator, &.{ root, "ptq" });
    defer allocator.free(ptq_dir);
    const teacher_dir = try std.fs.path.join(allocator, &.{ root, "teacher" });
    defer allocator.free(teacher_dir);

    const dims = TestFixtureDims{};
    try testBuildCheckpoint(allocator, io, ptq_dir, 2, .{ .dims = dims });
    try testBuildUnquantizedCheckpoint(allocator, io, teacher_dir, 2, dims, 0.08);

    var shell = try ModelShell.init(allocator, io, ptq_dir, .{});
    defer shell.deinit();
    var tsrc = try TeacherSource.init(allocator, io, teacher_dir, &shell.cfg);
    defer tsrc.deinit();

    const seq_len: usize = 4;
    const n_windows: usize = 5;
    const tokens = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20 };

    const in_path = try std.fs.path.join(allocator, &.{ root, "in.bf16" });
    defer allocator.free(in_path);
    const tgt_path = try std.fs.path.join(allocator, &.{ root, "tgt.f32" });
    defer allocator.free(tgt_path);

    var in_store = try CalibStore.initFile(allocator, io, in_path, n_windows, seq_len, shell.hiddenSize(), .bf16);
    defer in_store.deinit();
    var tgt_store = try CalibStore.initFile(allocator, io, tgt_path, n_windows, seq_len, shell.hiddenSize(), .f32);
    defer tgt_store.deinit();

    var overlay = QadOverlay.init(allocator);
    defer overlay.deinit();
    try shell.captureLayerInputs(allocator, &tokens, seq_len, 0, &in_store, &overlay);
    try tsrc.computeLayerTargets(allocator, &shell, 0, &in_store, &tgt_store, seq_len);

    // Check target_store matches direct raw TeacherLayer.forward.
    var raw_layer = try tsrc.loadLayer(allocator, shell.quant, 0);
    defer raw_layer.deinit();
    const x0 = try allocator.alloc(f32, seq_len * shell.hiddenSize());
    defer allocator.free(x0);
    const t0 = try allocator.alloc(f32, seq_len * shell.hiddenSize());
    defer allocator.free(t0);
    try in_store.readSeqInto(0, x0);
    try tgt_store.readSeqInto(0, t0);
    const direct0 = try raw_layer.forward(allocator, x0, seq_len);
    defer allocator.free(direct0);
    for (direct0, t0) |a_val, b_val| {
        try testing.expectApproxEqRel(a_val, b_val, 1e-5);
    }

    var loader = try LayerLoader.load(&shell, 0, &overlay);
    defer loader.deinit();
    var ql = try shell.qadLayerStreaming(allocator, &loader, &in_store, seq_len, .{
        .layerwise = .{
            .steps = 8,
            .val = 1,
            .lr_scale = 0.05,
            .lr_lut = 0.05,
            .target_bpw = 2.75,
        },
        .target_store = &tgt_store,
        .overlay = &overlay,
    });
    defer ql.deinit();
    try testing.expect(ql.teacher == null);
    const report = try ql.run();
    try testing.expect(report.post_val_mse < report.base_val_mse);
    try testing.expect(report.accepted);
}

test "dsv41 parallel SIMD seam gates, collapseStreams, and postStreamsInPlace match scalar f64 reference" {
    const allocator = testing.allocator;
    const T: usize = 64;
    const hc: usize = 4;
    const H: usize = 256;
    const n = hc * H;
    const mix = 2 * hc + hc * hc;
    const mat = hc * hc;

    const cfg = ds_cfg.Config{
        .eps_owner = allocator,
        .hc_mult = hc,
        .hidden_size = H,
    };

    var prng = std.Random.DefaultPrng.init(0x5E43_A110);
    const rng = prng.random();

    const residual = try allocator.alloc(f32, T * n);
    defer allocator.free(residual);
    const fn_mat = try allocator.alloc(f32, mix * n);
    defer allocator.free(fn_mat);
    const hc_scale = [_]f32{ 0.15, 0.2, 0.1 };
    const hc_base = try allocator.alloc(f32, mix);
    defer allocator.free(hc_base);
    const x_delta = try allocator.alloc(f32, T * H);
    defer allocator.free(x_delta);

    for (residual) |*v| v.* = (rng.float(f32) - 0.5) * 0.5;
    for (fn_mat) |*v| v.* = (rng.float(f32) - 0.5) * 0.2;
    for (hc_base) |*v| v.* = (rng.float(f32) - 0.5) * 0.4;
    for (x_delta) |*v| v.* = (rng.float(f32) - 0.5) * 0.3;

    var gates = try computeShellSeamGates(&cfg, allocator, residual, fn_mat, &hc_scale, hc_base, T);
    defer gates.deinit(allocator);

    // Scalar f64 reference for computeShellSeamGates.
    const n_f: f64 = @floatFromInt(n);
    const rms_eps: f64 = @floatCast(cfg.rms_norm_eps);
    const eps_f: f64 = @floatCast(cfg.hc_eps);
    const post_mult: f64 = @floatCast(cfg.hc_post_alpha);
    var ref_mixes: [24]f64 = undefined;
    var ref_logits: [16]f64 = undefined;
    var ref_scratch: [16]f64 = undefined;
    var ref_sums: [4]f64 = undefined;
    for (0..T) |t| {
        const x = residual[t * n ..][0..n];
        var sq: f64 = 0.0;
        for (x) |v| {
            const vf: f64 = @floatCast(v);
            sq += vf * vf;
        }
        const inv_rms = 1.0 / @sqrt(sq / n_f + rms_eps);
        for (0..mix) |m| {
            var dot: f64 = 0.0;
            const frow = fn_mat[m * n ..][0..n];
            for (x, frow) |xv, fv| dot += @as(f64, @floatCast(xv)) * @as(f64, @floatCast(fv));
            const sc: f64 = @floatCast(if (m < hc) hc_scale[0] else if (m < 2 * hc) hc_scale[1] else hc_scale[2]);
            ref_mixes[m] = dot * inv_rms * sc + @as(f64, @floatCast(hc_base[m]));
        }
        for (0..hc) |h| {
            const exp_pre: f32 = @floatCast(Model.sigmoidF64(ref_mixes[h]) + eps_f);
            const exp_post: f32 = @floatCast(Model.sigmoidF64(ref_mixes[hc + h]) * post_mult);
            try testing.expect(@abs(gates.pre_mix[t * hc + h] - exp_pre) < 1e-6);
            try testing.expect(@abs(gates.post_mix[t * hc + h] - exp_post) < 1e-6);
        }
        for (0..mat) |idx| ref_logits[idx] = ref_mixes[2 * hc + idx];
        Model.sinkhornForward(&ref_logits, &ref_scratch, hc, cfg.hc_sinkhorn_iters, eps_f, &ref_sums);
        for (0..mat) |idx| {
            const exp_comb: f32 = @floatCast(ref_scratch[idx]);
            try testing.expect(@abs(gates.comb_mix[t * mat + idx] - exp_comb) < 1e-6);
        }
    }

    // Scalar parity for collapseStreams.
    const collapsed = try Model.collapseStreams(allocator, residual, gates.pre_mix, T, hc, H);
    defer allocator.free(collapsed);
    for (0..T) |t| {
        for (0..H) |d| {
            var acc: f64 = 0.0;
            for (0..hc) |h| {
                acc += @as(f64, gates.pre_mix[t * hc + h]) * @as(f64, residual[(t * hc + h) * H + d]);
            }
            const exp_c: f32 = @floatCast(acc);
            try testing.expect(@abs(collapsed[t * H + d] - exp_c) < 1e-6);
        }
    }

    // Scalar parity for postStreamsInPlace.
    const res_ref = try allocator.dupe(f32, residual);
    defer allocator.free(res_ref);
    try postStreamsInPlace(allocator, x_delta, residual, gates.post_mix, gates.comb_mix, T, hc, H);
    const scratch = try allocator.alloc(f32, hc * H);
    defer allocator.free(scratch);
    for (0..T) |t| {
        for (0..hc) |j| {
            const post_v: f64 = @floatCast(gates.post_mix[t * hc + j]);
            for (0..H) |d| {
                var acc: f64 = post_v * @as(f64, x_delta[t * H + d]);
                for (0..hc) |i| {
                    acc += @as(f64, gates.comb_mix[(t * hc + i) * hc + j]) *
                        @as(f64, res_ref[(t * hc + i) * H + d]);
                }
                scratch[j * H + d] = @floatCast(acc);
            }
        }
        @memcpy(res_ref[t * hc * H ..][0 .. hc * H], scratch);
    }
    for (residual, res_ref) |got, want| {
        try testing.expect(@abs(got - want) < 1e-6);
    }
}

pub fn buildPartialSparseV41FixtureForTest(
    allocator: Allocator,
    io: std.Io,
    dir: []const u8,
    quantized: bool,
    amp: f32,
    omit_tensor: ?[]const u8,
    candidate_limit: ?usize,
) !void {
    if (!@import("builtin").is_test) @compileError("test-only helper");
    const dims = TestFixtureDims{
        .hidden = 128,
        .num_heads = 4,
        .q_lora = 128,
        .kv_lora = 64,
        .o_lora = 128,
        .o_groups = 2,
        .moe_inter = 128,
        .shared_inter = 128,
        .num_experts = 2,
        .top_k = 1,
        .qk_nope = 48,
        .qk_rope = 16,
        .v_dim = 64,
        .index_n_heads = 2,
        .index_head_dim = 32,
        .index_topk = 2,
    };
    const num_layers: usize = 5;
    const hc_mult: usize = 4;
    const mix_hc = (2 + hc_mult) * hc_mult;
    const hc_dim = hc_mult * dims.hidden;
    const group_heads = dims.num_heads / dims.o_groups;
    const group_in = group_heads * dims.v_dim;
    const o_lora_per_group = dims.o_lora / dims.o_groups;
    const qk_dim = dims.qk_nope + dims.qk_rope;
    const ih = dims.index_n_heads;
    const id = dims.index_head_dim;

    var arena_state = std.heap.ArenaAllocator.init(allocator);
    defer arena_state.deinit();
    const a = arena_state.allocator();

    try std.Io.Dir.cwd().createDirPath(io, dir);
    const cand_str = if (candidate_limit) |lim|
        try std.fmt.allocPrint(a,
            \\    "candidate_source_layer_id": 2,
            \\    "candidate_topk_blocks": 1,
            \\    "candidate_block_size": {d},
        , .{lim})
    else
        "";
    const quant_str = if (quantized)
        \\  "quantization_config": {
        \\    "quant_method": "hi2",
        \\    "format_version": "6.2",
        \\    "outer_svh": true,
        \\    "rot_in": 128,
        \\    "rot_out": 1,
        \\    "col_seed": 305419896,
        \\    "row_seed": 2654435769,
        \\    "activation_quant": "pertok_sym_int8",
        \\    "tile": [16, 16],
        \\    "qad": false
        \\  }
    else
        \\  "source": "teacher_partial_sparse_test"
    ;
    const cfg_json = try std.fmt.allocPrint(a,
        \\{{
        \\  "architectures": ["DeepseekV41ForCausalLM"],
        \\  "model_type": "deepseek_v41",
        \\  "text_config": {{
        \\    "model_type": "deepseek_v41_text",
        \\    "vocab_size": 256,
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
        \\    "compress_rope_theta": 160000.0,
        \\    "hc_mult": 4,
        \\    "hc_sinkhorn_iters": 20,
        \\    "hc_eps": 0.000001,
        \\    "rope_scaling": {{
        \\      "main": {{"factor": 1.0, "beta_fast": 32.0, "beta_slow": 1.0, "original_max_position_embeddings": 1048576}},
        \\      "compress": {{"factor": 16.0, "beta_fast": 32.0, "beta_slow": 1.0, "original_max_position_embeddings": 65536}}
        \\    }},
        \\    "rms_norm_eps": 0.00001,
        \\    "swiglu_limit": 10.0,
        \\    "routed_scaling_factor": 1.5,
        \\    "scoring_func": "sqrtsoftplus",
        \\    "norm_topk_prob": true,
        \\    "index_topk": {d},
        \\    "index_n_heads": {d},
        \\    "index_head_dim": {d},
        \\    {s}
        \\    "kv_source_layer_ids": [1, 2],
        \\    "index_source_layer_ids": [1, 2, 3],
        \\    "compress_ratios": [0, 2, 1, 1, 1]
        \\  }},
        \\{s}
        \\}}
    , .{
        dims.hidden,
        dims.moe_inter,
        num_layers,
        dims.num_heads,
        dims.q_lora,
        dims.kv_lora,
        o_lora_per_group,
        dims.o_groups,
        dims.num_experts,
        dims.top_k,
        dims.qk_nope,
        dims.qk_rope,
        dims.v_dim,
        dims.index_topk,
        dims.index_n_heads,
        dims.index_head_dim,
        cand_str,
        quant_str,
    });
    const cfg_path = try std.fs.path.join(a, &.{ dir, "config.json" });
    try writeBytes(io, cfg_path, cfg_json);

    var list = std.ArrayList(TestTensor).empty;
    const embed_shape = [_]usize{ 256, dims.hidden };
    const embed_bytes = try a.alloc(u8, embed_shape[0] * embed_shape[1] * 2);
    for (0..embed_shape[0] * embed_shape[1]) |i| {
        const v = (@as(f32, @floatFromInt(testMix32(@intCast(i + 3)) % 2000)) / 1000.0 - 1.0) * 0.05;
        const bits: u32 = @bitCast(v);
        const bf: u16 = @intCast(bits >> 16);
        std.mem.writeInt(u16, embed_bytes[i * 2 ..][0..2], bf, .little);
    }
    try list.append(a, .{
        .name = "embed.weight",
        .dtype = "BF16",
        .shape = try a.dupe(usize, &embed_shape),
        .data = embed_bytes,
    });
    try testAddF32Tensor(a, &list, "norm.weight", &.{dims.hidden}, 1.0);
    try testAddF32Tensor(a, &list, "head.weight", &.{ 256, dims.hidden }, if (quantized) amp * 0.2 else amp);

    const maybeOmit = struct {
        fn skip(omit: ?[]const u8, name: []const u8) bool {
            const o = omit orelse return false;
            return std.mem.eql(u8, o, name);
        }
    }.skip;

    for (0..num_layers) |li| {
        const prefix = try std.fmt.allocPrint(a, "layers.{d}", .{li});
        try testAddF32Tensor(a, &list, try std.fmt.allocPrint(a, "{s}.hc_attn_fn", .{prefix}), &.{ mix_hc, hc_dim }, 0.0);
        try testAddF32Tensor(a, &list, try std.fmt.allocPrint(a, "{s}.hc_attn_scale", .{prefix}), &.{3}, 1.0);
        try testAddF32Tensor(a, &list, try std.fmt.allocPrint(a, "{s}.hc_attn_base", .{prefix}), &.{mix_hc}, 0.0);
        try testAddF32Tensor(a, &list, try std.fmt.allocPrint(a, "{s}.hc_ffn_fn", .{prefix}), &.{ mix_hc, hc_dim }, 0.0);
        try testAddF32Tensor(a, &list, try std.fmt.allocPrint(a, "{s}.hc_ffn_scale", .{prefix}), &.{3}, 1.0);
        try testAddF32Tensor(a, &list, try std.fmt.allocPrint(a, "{s}.hc_ffn_base", .{prefix}), &.{mix_hc}, 0.0);

        try testAddF32Tensor(a, &list, try std.fmt.allocPrint(a, "{s}.attn_norm.weight", .{prefix}), &.{dims.hidden}, 1.0);
        try testAddF32Tensor(a, &list, try std.fmt.allocPrint(a, "{s}.ffn_norm.weight", .{prefix}), &.{dims.hidden}, 1.0);
        try testAddF32Tensor(a, &list, try std.fmt.allocPrint(a, "{s}.attn.q_norm.weight", .{prefix}), &.{dims.q_lora}, 1.0);
        try testAddF32Tensor(a, &list, try std.fmt.allocPrint(a, "{s}.attn.kv_norm.weight", .{prefix}), &.{dims.kv_lora}, 1.0);
        try testAddF32Tensor(a, &list, try std.fmt.allocPrint(a, "{s}.ffn.gate.weight", .{prefix}), &.{ dims.num_experts, dims.hidden }, 0.01);
        try testAddF32Tensor(a, &list, try std.fmt.allocPrint(a, "{s}.ffn.gate.bias", .{prefix}), &.{dims.num_experts}, 0.0);

        const projs = [_]struct { suf: []const u8, rows: usize, cols: usize, p3: bool, cb3: bool }{
            .{ .suf = "attn.wq_a", .rows = dims.q_lora, .cols = dims.hidden, .p3 = false, .cb3 = false },
            .{ .suf = "attn.wq_b", .rows = dims.num_heads * qk_dim, .cols = dims.q_lora, .p3 = true, .cb3 = true },
            .{ .suf = "attn.wkv", .rows = qk_dim, .cols = dims.hidden, .p3 = false, .cb3 = false },
            .{ .suf = "attn.wo_a", .rows = dims.o_lora, .cols = group_in, .p3 = false, .cb3 = false },
            .{ .suf = "attn.wo_b", .rows = dims.hidden, .cols = dims.o_lora, .p3 = true, .cb3 = true },
            .{ .suf = "ffn.shared_experts.w1", .rows = dims.shared_inter, .cols = dims.hidden, .p3 = false, .cb3 = false },
            .{ .suf = "ffn.shared_experts.w3", .rows = dims.shared_inter, .cols = dims.hidden, .p3 = false, .cb3 = false },
            .{ .suf = "ffn.shared_experts.w2", .rows = dims.hidden, .cols = dims.shared_inter, .p3 = true, .cb3 = false },
        };
        inline for (projs, 0..) |pj, pi| {
            const base = try std.fmt.allocPrint(a, "{s}.{s}", .{ prefix, pj.suf });
            if (quantized) {
                try testAddQadTensor(a, &list, base, pj.rows, pj.cols, pj.p3, pj.cb3, @intCast(li * 1000 + pi * 37 + 11), true, false);
            } else {
                const wname = try std.fmt.allocPrint(a, "{s}.weight", .{base});
                try testAddF32Tensor(a, &list, wname, try a.dupe(usize, &.{ pj.rows, pj.cols }), amp);
            }
        }
        for (0..dims.num_experts) |e| {
            const e_projs = [_]struct { suf: []const u8, rows: usize, cols: usize, s: u32 }{
                .{ .suf = "w1", .rows = dims.moe_inter, .cols = dims.hidden, .s = 101 },
                .{ .suf = "w3", .rows = dims.moe_inter, .cols = dims.hidden, .s = 103 },
                .{ .suf = "w2", .rows = dims.hidden, .cols = dims.moe_inter, .s = 107 },
            };
            inline for (e_projs) |ep| {
                const base = try std.fmt.allocPrint(a, "{s}.ffn.experts.{d}.{s}", .{ prefix, e, ep.suf });
                if (quantized) {
                    try testAddQadTensor(a, &list, base, ep.rows, ep.cols, false, false, @intCast(li * 1000 + e * 17 + ep.s), true, false);
                } else {
                    const wname = try std.fmt.allocPrint(a, "{s}.weight", .{base});
                    try testAddF32Tensor(a, &list, wname, try a.dupe(usize, &.{ ep.rows, ep.cols }), amp);
                }
            }
        }

        // Sparse MLA weights: L0=SWA(sink only), L1=kv+idx(ratio2+wgate),
        // L2=kv+idx(ratio1, no wgate), L3=index_source only(wq_b+weights_proj),
        // L4=consumer(sink only).
        const sink_name = try std.fmt.allocPrint(a, "{s}.attn.attn_sink", .{prefix});
        if (!maybeOmit(omit_tensor, sink_name)) {
            try testAddF32Tensor(a, &list, sink_name, &.{dims.num_heads}, 0.25);
        }
        if (li == 1 or li == 2) {
            const comp_wkv = try std.fmt.allocPrint(a, "{s}.attn.compressor.wkv.weight", .{prefix});
            if (!maybeOmit(omit_tensor, comp_wkv)) try testAddF32Tensor(a, &list, comp_wkv, &.{ qk_dim, dims.hidden }, 0.02);
            if (li == 1) {
                const comp_wgate = try std.fmt.allocPrint(a, "{s}.attn.compressor.wgate.weight", .{prefix});
                if (!maybeOmit(omit_tensor, comp_wgate)) try testAddF32Tensor(a, &list, comp_wgate, &.{ qk_dim, dims.hidden }, 0.02);
            }
            const comp_norm = try std.fmt.allocPrint(a, "{s}.attn.compressor.norm.weight", .{prefix});
            if (!maybeOmit(omit_tensor, comp_norm)) try testAddF32Tensor(a, &list, comp_norm, &.{qk_dim}, 1.0);

            const wk = try std.fmt.allocPrint(a, "{s}.attn.indexer.wk.weight", .{prefix});
            if (!maybeOmit(omit_tensor, wk)) try testAddF32Tensor(a, &list, wk, &.{ id, qk_dim }, 0.02);
            const kn = try std.fmt.allocPrint(a, "{s}.attn.indexer.k_norm.weight", .{prefix});
            if (!maybeOmit(omit_tensor, kn)) try testAddF32Tensor(a, &list, kn, &.{id}, 1.0);
        }
        if (li == 1 or li == 2 or li == 3) {
            const wqb = try std.fmt.allocPrint(a, "{s}.attn.indexer.wq_b.weight", .{prefix});
            if (!maybeOmit(omit_tensor, wqb)) try testAddF32Tensor(a, &list, wqb, &.{ ih * id, dims.q_lora }, 0.02);
            const wp = try std.fmt.allocPrint(a, "{s}.attn.indexer.weights_proj.weight", .{prefix});
            if (!maybeOmit(omit_tensor, wp)) try testAddF32Tensor(a, &list, wp, &.{ ih, dims.hidden }, 0.02);
        }
    }

    const out_fields = try a.alloc(safetensors_write.Field, list.items.len);
    for (list.items, 0..) |t, i| {
        out_fields[i] = .{ .name = t.name, .dtype = t.dtype, .shape = t.shape, .data = t.data };
    }
    const st_path = try std.fs.path.join(a, &.{ dir, "model.safetensors" });
    try safetensors_write.writeWithMetadata(allocator, io, st_path, out_fields, &.{});
}

test "dsv41 startup validation enforces partial kv_source/index_source ownership across all layers" {
    const allocator = testing.allocator;
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const tmp_len = try tmp.dir.realPath(io, &path_buf);
    const root = path_buf[0..tmp_len];

    // Valid 5-layer V4.1 partial-indexer checkpoint succeeds for both ModelShell and TeacherSource.
    const ptq_ok = try std.fs.path.join(allocator, &.{ root, "ptq_ok" });
    defer allocator.free(ptq_ok);
    const tch_ok = try std.fs.path.join(allocator, &.{ root, "tch_ok" });
    defer allocator.free(tch_ok);
    try buildPartialSparseV41FixtureForTest(allocator, io, ptq_ok, true, 0.05, null, null);
    try buildPartialSparseV41FixtureForTest(allocator, io, tch_ok, false, 0.05, null, null);

    var shell = try ModelShell.init(allocator, io, ptq_ok, .{});
    defer shell.deinit();
    var tsrc = try TeacherSource.init(allocator, io, tch_ok, &shell.cfg);
    defer tsrc.deinit();

    // Missing wk on kv_source layer 2 (shared by layer 3) fails at startup in BOTH ModelShell & TeacherSource.
    const ptq_no_wk = try std.fs.path.join(allocator, &.{ root, "ptq_no_wk" });
    defer allocator.free(ptq_no_wk);
    const tch_no_wk = try std.fs.path.join(allocator, &.{ root, "tch_no_wk" });
    defer allocator.free(tch_no_wk);
    try buildPartialSparseV41FixtureForTest(allocator, io, ptq_no_wk, true, 0.05, "layers.2.attn.indexer.wk.weight", null);
    try buildPartialSparseV41FixtureForTest(allocator, io, tch_no_wk, false, 0.05, "layers.2.attn.indexer.wk.weight", null);
    try testing.expectError(error.MissingSparseProductionTensor, ModelShell.init(allocator, io, ptq_no_wk, .{}));
    try testing.expectError(error.MissingSparseProductionTensor, TeacherSource.init(allocator, io, tch_no_wk, &shell.cfg));

    // Missing wq_b on index_source-only layer 3 fails at startup in BOTH ModelShell & TeacherSource.
    const ptq_no_wqb = try std.fs.path.join(allocator, &.{ root, "ptq_no_wqb" });
    defer allocator.free(ptq_no_wqb);
    const tch_no_wqb = try std.fs.path.join(allocator, &.{ root, "tch_no_wqb" });
    defer allocator.free(tch_no_wqb);
    try buildPartialSparseV41FixtureForTest(allocator, io, ptq_no_wqb, true, 0.05, "layers.3.attn.indexer.wq_b.weight", null);
    try buildPartialSparseV41FixtureForTest(allocator, io, tch_no_wqb, false, 0.05, "layers.3.attn.indexer.wq_b.weight", null);
    try testing.expectError(error.MissingSparseProductionTensor, ModelShell.init(allocator, io, ptq_no_wqb, .{}));
    try testing.expectError(error.MissingSparseProductionTensor, TeacherSource.init(allocator, io, tch_no_wqb, &shell.cfg));

    // Missing attn_sink on consumer layer 4 fails at startup.
    const ptq_no_sink = try std.fs.path.join(allocator, &.{ root, "ptq_no_sink" });
    defer allocator.free(ptq_no_sink);
    const tch_no_sink = try std.fs.path.join(allocator, &.{ root, "tch_no_sink" });
    defer allocator.free(tch_no_sink);
    try buildPartialSparseV41FixtureForTest(allocator, io, ptq_no_sink, true, 0.05, "layers.4.attn.attn_sink", null);
    try buildPartialSparseV41FixtureForTest(allocator, io, tch_no_sink, false, 0.05, "layers.4.attn.attn_sink", null);
    try testing.expectError(error.MissingSparseProductionTensor, ModelShell.init(allocator, io, ptq_no_sink, .{}));
    try testing.expectError(error.MissingSparseProductionTensor, TeacherSource.init(allocator, io, tch_no_sink, &shell.cfg));
}

test "dsv41 multi-layer shared attn TeacherSource and streaming parity vs Model.forwardTokensCapture" {
    const allocator = testing.allocator;
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const tmp_len = try tmp.dir.realPath(io, &path_buf);
    const root = path_buf[0..tmp_len];

    const ptq_dir = try std.fs.path.join(allocator, &.{ root, "ptq" });
    defer allocator.free(ptq_dir);
    const teacher_dir = try std.fs.path.join(allocator, &.{ root, "teacher" });
    defer allocator.free(teacher_dir);
    const scratch_dir = try std.fs.path.join(allocator, &.{ root, "scratch" });
    defer allocator.free(scratch_dir);
    try buildPartialSparseV41FixtureForTest(allocator, io, ptq_dir, true, 0.05, null, null);
    try buildPartialSparseV41FixtureForTest(allocator, io, teacher_dir, false, 0.05, null, null);

    var shell = try ModelShell.init(allocator, io, ptq_dir, .{});
    defer shell.deinit();
    var tsrc = try TeacherSource.init(allocator, io, teacher_dir, &shell.cfg);
    defer tsrc.deinit();
    var full_model = try Model.init(allocator, io, ptq_dir, .{});
    defer full_model.deinit();

    const seq_len: usize = 6;
    const n_windows: usize = 3;
    const tokens = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18 };
    const H = shell.hiddenSize();
    const qk_dim = shell.cfg.qk_nope_head_dim + shell.cfg.qk_rope_head_dim;

    const res_path = try std.fs.path.join(allocator, &.{ scratch_dir, "res.f32" });
    defer allocator.free(res_path);
    var res_store = try CalibStore.initFile(allocator, io, res_path, n_windows, seq_len, shell.cfg.hc_mult * H, .f32);
    defer res_store.deinit();
    // Free joined paths cleanly without leaking.
    const pp_path = try std.fs.path.join(allocator, &.{ scratch_dir, "pp.f32" });
    defer allocator.free(pp_path);
    const in_path = try std.fs.path.join(allocator, &.{ scratch_dir, "in.f32" });
    defer allocator.free(in_path);
    const tgt_path = try std.fs.path.join(allocator, &.{ scratch_dir, "tgt.f32" });
    defer allocator.free(tgt_path);

    var pp_store = try CalibStore.initFile(allocator, io, pp_path, n_windows, seq_len, shell.cfg.hc_mult, .f32);
    defer pp_store.deinit();
    var in_store = try CalibStore.initFile(allocator, io, in_path, n_windows, seq_len, H, .f32);
    defer in_store.deinit();
    var tgt_store = try CalibStore.initFile(allocator, io, tgt_path, n_windows, seq_len, H, .f32);
    defer tgt_store.deinit();
    var student_shared = try SharedAttnStores.init(allocator, io, scratch_dir, "student", n_windows, seq_len, qk_dim, shell.cfg.index_head_dim, shell.cfg.index_topk);
    defer student_shared.deinit();
    var teacher_shared = try SharedAttnStores.init(allocator, io, scratch_dir, "teacher", n_windows, seq_len, qk_dim, shell.cfg.index_head_dim, shell.cfg.index_topk);
    defer teacher_shared.deinit();

    var overlay = QadOverlay.init(allocator);
    defer overlay.deinit();
    try shell.initPrefixStreams(allocator, &tokens, seq_len, &res_store, &pp_store);

    var cap0 = try full_model.forwardTokensCapture(allocator, tokens[0..seq_len]);
    defer cap0.deinit();
    const got_in = try allocator.alloc(f32, seq_len * H);
    defer allocator.free(got_in);

    // Walk all 5 layers: L0(SWA) -> L1(kv+idx r2) -> L2(kv+idx r1) -> L3(idx only) -> L4(consumer).
    for (0..shell.layerCount()) |li| {
        if (li == 0) {
            try shell.captureLayerInputs(allocator, &tokens, seq_len, 0, &in_store, &overlay);
        } else {
            try shell.collapsePrefixToStore(allocator, &res_store, &pp_store, seq_len, &in_store);
        }
        try in_store.readSeqInto(0, got_in);
        for (cap0.layer_inputs[li], got_in) |want, got| {
            try testing.expectApproxEqAbs(want, got, 1e-4);
        }
        try tsrc.computeLayerTargetsShared(allocator, &shell, li, &in_store, &tgt_store, seq_len, &teacher_shared);
        const tgt0 = try allocator.alloc(f32, seq_len * H);
        defer allocator.free(tgt0);
        try tgt_store.readSeqInto(0, tgt0);
        for (tgt0) |v| try testing.expect(std.math.isFinite(v));

        var loader = try LayerLoader.load(&shell, li, &overlay);
        defer loader.deinit();
        if (li + 1 < shell.layerCount()) {
            try shell.advancePrefixStreamsShared(allocator, &loader.layer, &loader.mhc, &res_store, &pp_store, seq_len, li > 0, &student_shared, false);
        }
    }
    try testing.expect(student_shared.hasCompress());
    try testing.expect(student_shared.hasIndexK());
    try testing.expect(student_shared.hasTopk());
    try testing.expect(teacher_shared.hasCompress());
    try testing.expect(teacher_shared.hasIndexK());
    try testing.expect(teacher_shared.hasTopk());
}

test "dsv41 contentFingerprint hashes full payload of >1 MiB shards" {
    const allocator = testing.allocator;
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const tmp_len = try tmp.dir.realPath(io, &path_buf);
    const root = path_buf[0..tmp_len];

    const ptq_a = try std.fs.path.join(allocator, &.{ root, "ptq_a" });
    defer allocator.free(ptq_a);
    const ptq_b = try std.fs.path.join(allocator, &.{ root, "ptq_b" });
    defer allocator.free(ptq_b);
    const tch_a = try std.fs.path.join(allocator, &.{ root, "tch_a" });
    defer allocator.free(tch_a);
    const tch_b = try std.fs.path.join(allocator, &.{ root, "tch_b" });
    defer allocator.free(tch_b);

    try buildPartialSparseV41FixtureForTest(allocator, io, ptq_a, true, 0.05, null, null);
    try buildPartialSparseV41FixtureForTest(allocator, io, ptq_b, true, 0.05, null, null);
    try buildPartialSparseV41FixtureForTest(allocator, io, tch_a, false, 0.05, null, null);
    try buildPartialSparseV41FixtureForTest(allocator, io, tch_b, false, 0.05, null, null);

    // Flip 1 byte deep inside a >1 MiB safetensors payload (neither start/mid/end 4 KiB
    // sample boundaries) in both student and teacher copies and verify fingerprints change.
    const flipShardByte = struct {
        fn run(io_v: std.Io, a_v: Allocator, dir_v: []const u8) !void {
            const p = try std.fs.path.join(a_v, &.{ dir_v, "model.safetensors" });
            defer a_v.free(p);
            const f = try std.Io.Dir.openFileAbsolute(io_v, p, .{ .mode = .read_write });
            defer f.close(io_v);
            const flen = try f.length(io_v);
            try testing.expect(flen > 1 * 1024 * 1024);
            const off: u64 = 123456;
            var byte_buf: [1]u8 = undefined;
            _ = try f.readPositionalAll(io_v, &byte_buf, off);
            byte_buf[0] ^= 0x01;
            try f.writePositionalAll(io_v, &byte_buf, off);
        }
    }.run;

    var sa = try ModelShell.init(allocator, io, ptq_a, .{});
    defer sa.deinit();
    var ta = try TeacherSource.init(allocator, io, tch_a, &sa.cfg);
    defer ta.deinit();
    const s_fp_a = sa.contentFingerprint();
    const t_fp_a = try ta.contentFingerprint();

    try flipShardByte(io, allocator, ptq_b);
    try flipShardByte(io, allocator, tch_b);

    var sb = try ModelShell.init(allocator, io, ptq_b, .{});
    defer sb.deinit();
    var tb = try TeacherSource.init(allocator, io, tch_b, &sb.cfg);
    defer tb.deinit();
    try testing.expect(s_fp_a != sb.contentFingerprint());
    try testing.expect(t_fp_a != try tb.contentFingerprint());
}

test "dsv41 FrozenPrefixCache matches un-cached evalMse and microbatch gradients with mHC" {
    const allocator = testing.allocator;
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const tmp_len = try tmp.dir.realPath(io, &path_buf);
    const root = path_buf[0..tmp_len];

    const ptq_dir = try std.fs.path.join(allocator, &.{ root, "ptq" });
    defer allocator.free(ptq_dir);
    try buildPartialSparseV41FixtureForTest(allocator, io, ptq_dir, true, 0.05, null, null);

    var shell = try ModelShell.init(allocator, io, ptq_dir, .{});
    defer shell.deinit();
    var overlay = QadOverlay.init(allocator);
    defer overlay.deinit();
    var loader = try LayerLoader.load(&shell, 0, &overlay);
    defer loader.deinit();
    for (&[_]*qad.QadLinear{ &loader.layer.q_a, &loader.layer.q_b, &loader.layer.kv_a, &loader.layer.o_b }) |qm| {
        if (qm.tile_code_id.len > 0) @memset(qm.tile_code_id, hi2_v6.PLAIN8_CODE_ID);
    }
    for (loader.layer.o_a) |*qm| {
        if (qm.tile_code_id.len > 0) @memset(qm.tile_code_id, hi2_v6.PLAIN8_CODE_ID);
    }

    const seq_len: usize = 6;
    const n_seqs: usize = 3;
    const H = shell.hiddenSize();
    const qk_dim = shell.cfg.qk_nope_head_dim + shell.cfg.qk_rope_head_dim;
    const total_elems = n_seqs * seq_len * H;
    const inputs = try allocator.alloc(f32, total_elems);
    defer allocator.free(inputs);
    const targets = try allocator.alloc(f32, total_elems);
    defer allocator.free(targets);
    for (inputs, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast(i % 19)) - 9)) * 0.03;
    for (targets, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast((i * 5) % 23)) - 11)) * 0.04;

    const in_path = try std.fs.path.join(allocator, &.{ root, "fc_in.f32" });
    defer allocator.free(in_path);
    const tgt_path = try std.fs.path.join(allocator, &.{ root, "fc_tgt.f32" });
    defer allocator.free(tgt_path);
    var cal_in = try CalibStore.initFile(allocator, io, in_path, n_seqs, seq_len, H, .f32);
    defer cal_in.deinit();
    var cal_tgt = try CalibStore.initFile(allocator, io, tgt_path, n_seqs, seq_len, H, .f32);
    defer cal_tgt.deinit();
    for (0..n_seqs) |si| {
        try cal_in.writeSeq(si, inputs[si * seq_len * H ..][0 .. seq_len * H]);
        try cal_tgt.writeSeq(si, targets[si * seq_len * H ..][0 .. seq_len * H]);
    }

    var shared = try SharedAttnStores.init(allocator, io, root, "fc_sh", n_seqs, seq_len, qk_dim, shell.cfg.index_head_dim, shell.cfg.index_topk);
    defer shared.deinit();

    var ql = try shell.qadLayerStreaming(allocator, &loader, &cal_in, seq_len, .{ .target_store = &cal_tgt, .shared_stores = &shared });
    defer ql.deinit();
    const fc = &(ql.frozen_cache orelse return error.MissingFrozenPrefixCache);
    try testing.expectEqual(n_seqs, fc.num_sequences);
    try testing.expectEqual(@as(usize, 0), fc.residentCount());

    const hooks = ql.hooks();
    const eval_cached = try hooks.eval_mse(hooks.ctx, 0);
    try testing.expectEqual(@as(usize, 1), fc.residentCount());

    // Compute exact uncached MSE and gradient via forwardGradShared + backward.
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    var fwd = try loader.layer.forwardGradShared(arena.allocator(), inputs[0 .. seq_len * H], seq_len, null, null);
    defer fwd.deinit();
    const eval_ref = try qad.mseLoss(fwd.out, targets[0 .. seq_len * H]);
    try testing.expectApproxEqAbs(eval_ref, eval_cached, 1e-4);

    // Verify microbatch gradient matches exact layer.backward gradient.
    var grads_ref = try ds_layer.LayerGrads.init(allocator, &loader.layer, seq_len);
    defer grads_ref.deinit();
    grads_ref.zero();
    const grad_out_ref = try allocator.alloc(f32, seq_len * H);
    defer allocator.free(grad_out_ref);
    try qad.mseLossGrad(fwd.out, targets[0 .. seq_len * H], 0.5, grad_out_ref);
    try loader.layer.backward(&fwd, grad_out_ref, &grads_ref);

    try hooks.begin_step.?(hooks.ctx, 0, n_seqs);
    const seq_ids = [_]usize{0};
    const mb_loss = try hooks.microbatch(hooks.ctx, 0, 0, &seq_ids, 0.5);
    try testing.expectApproxEqAbs(eval_ref * 0.5, mb_loss, 1e-4);
    try testing.expectEqual(grads_ref.expert_scale_mult_gu.len, ql.grads.expert_scale_mult_gu.len);
    for (grads_ref.expert_scale_mult_gu, ql.grads.expert_scale_mult_gu) |gr, gc| {
        try testing.expectApproxEqAbs(gr, gc, 1e-4);
    }
    for (grads_ref.expert_scale_mult_dn, ql.grads.expert_scale_mult_dn) |gr, gc| {
        try testing.expectApproxEqAbs(gr, gc, 1e-4);
    }

    // Also verify shared_frozen=true path AND bounded 1-slot LRU + disk spill parity across eviction/reload.
    for (&[_]*qad.QadLinear{ &loader.layer.shared_gate, &loader.layer.shared_up, &loader.layer.shared_down }) |qm| {
        if (qm.tile_code_id.len > 0) @memset(qm.tile_code_id, hi2_v6.PLAIN8_CODE_ID);
    }
    const one_seq_bytes = FrozenPrefixCache.bytesPerSeq(seq_len, H, loader.layer.shape.top_k);
    var ql_sf = try shell.qadLayerStreaming(allocator, &loader, &cal_in, seq_len, .{
        .target_store = &cal_tgt,
        .shared_stores = &shared,
        .frozen_cache_max_bytes = one_seq_bytes,
    });
    const spill_path_check = try std.fmt.allocPrint(allocator, "{s}.fpc", .{in_path});
    defer allocator.free(spill_path_check);
    {
        defer ql_sf.deinit();
        const fc_sf = &(ql_sf.frozen_cache orelse return error.MissingFrozenPrefixCache);
        try testing.expectEqual(@as(usize, 1), fc_sf.slots.len);
        try testing.expect(fc_sf.spill_file != null);
        const hooks_sf = ql_sf.hooks();

        // Access seq 0, then evict with seq 1 and seq 2, then reload seq 0 from spill.
        try testing.expectApproxEqAbs(eval_ref, try hooks_sf.eval_mse(hooks_sf.ctx, 0), 1e-4);
        try testing.expect((try fc_sf.getOrCompute(&ql_sf, 0)).shared_frozen);
        _ = try hooks_sf.eval_mse(hooks_sf.ctx, 1);
        try testing.expectEqual(@as(usize, 1), fc_sf.residentCount());
        try testing.expect(fc_sf.spilled[0]);
        _ = try hooks_sf.eval_mse(hooks_sf.ctx, 2);
        try testing.expectEqual(@as(usize, 1), fc_sf.residentCount());

        // Seq 0 reloads from disk spill and matches both evalMse and microbatch gradients.
        try testing.expectApproxEqAbs(eval_ref, try hooks_sf.eval_mse(hooks_sf.ctx, 0), 1e-4);
        try hooks_sf.begin_step.?(hooks_sf.ctx, 0, n_seqs);
        const mb_loss_sf = try hooks_sf.microbatch(hooks_sf.ctx, 0, 0, &seq_ids, 0.5);
        try testing.expectApproxEqAbs(eval_ref * 0.5, mb_loss_sf, 1e-4);
        for (grads_ref.expert_scale_mult_gu, ql_sf.grads.expert_scale_mult_gu) |gr, gc| {
            try testing.expectApproxEqAbs(gr, gc, 1e-4);
        }
        for (grads_ref.expert_scale_mult_dn, ql_sf.grads.expert_scale_mult_dn) |gr, gc| {
            try testing.expectApproxEqAbs(gr, gc, 1e-4);
        }
    }
    try testing.expectError(error.FileNotFound, std.Io.Dir.accessAbsolute(io, spill_path_check, .{}));

    // Sub-window budgets must skip cache allocation and evaluate uncached cleanly.
    var ql_tiny = try shell.qadLayerStreaming(allocator, &loader, &cal_in, seq_len, .{
        .target_store = &cal_tgt,
        .shared_stores = &shared,
        .frozen_cache_max_bytes = one_seq_bytes - 1,
    });
    defer ql_tiny.deinit();
    try testing.expect(ql_tiny.frozen_cache == null);
    try testing.expectError(
        error.CacheBudgetTooSmall,
        FrozenPrefixCache.initWithMaxBytes(allocator, &ql_tiny, one_seq_bytes - 1),
    );
    const hooks_tiny = ql_tiny.hooks();
    try testing.expectApproxEqAbs(eval_ref, try hooks_tiny.eval_mse(hooks_tiny.ctx, 0), 1e-4);
}
