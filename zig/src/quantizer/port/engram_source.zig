// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the hix2 project
//! Lazy, read-only source view over the DeepSeek-V4.1 Engram tensors.
//!
//! Only shards referenced by Engram tensor names are opened. Payload bytes are
//! served through positional range reads, so callers stream the ~203 GB Engram
//! source without loading a snapshot or copying the body checkpoint. The view
//! requires the complete six-tensor set for every configured Engram layer and
//! rejects unknown Engram names/dtypes instead of silently skipping them.

const std = @import("std");
const sw = @import("safetensors_write");

pub const MAX_HEADER_BYTES: usize = 256 * 1024 * 1024;
pub const MAX_INDEX_BYTES: usize = 256 * 1024 * 1024;
pub const MAX_CONFIG_BYTES: usize = 4 * 1024 * 1024;
pub const F8_BLOCK: usize = 32;
pub const INDEX_FILE_NAME: []const u8 = "model.safetensors.index.json";

pub const TensorKind = enum(u8) {
    embed_weight = 0,
    embed_scale = 1,
    wkv_weight = 2,
    wkv_scale = 3,
    q_weight = 4,
    k_weight = 5,

    pub fn suffix(self: TensorKind) []const u8 {
        return switch (self) {
            .embed_weight => "embed.weight",
            .embed_scale => "embed.scale",
            .wkv_weight => "wkv.weight",
            .wkv_scale => "wkv.scale",
            .q_weight => "q_weight",
            .k_weight => "k_weight",
        };
    }
};

pub const TENSOR_KIND_COUNT: usize = 6;

pub const ScaleLayout = enum {
    row,
    block_32x32,
};

pub const TensorRef = struct {
    name: []const u8,
    dtype: []const u8,
    shape: []const usize,
    file_index: usize,
    data_offset: u64,
    data_len: usize,
};

pub const LayerInfo = struct {
    layer: usize,
    tensor_start: usize,
    embed_rows: usize,
    embed_cols: usize,
    embed_scale_layout: ScaleLayout,
    wkv_rows: usize,
    wkv_cols: usize,
    wkv_scale_layout: ScaleLayout,
};

pub const SourceStats = struct {
    shards_opened: usize = 0,
    index_bytes_read: u64 = 0,
    header_bytes_read: u64 = 0,
    payload_bytes_read: u64 = 0,
    payload_reads: usize = 0,

    pub fn metadataBytesRead(self: SourceStats) u64 {
        return self.index_bytes_read + self.header_bytes_read;
    }
};

const FileHandle = struct {
    path: []const u8,
    file: std.Io.File,
};

const RawTensor = struct {
    name: []const u8,
    dtype: []const u8,
    shape: []const usize,
    file_index: usize,
    data_offset: u64,
    data_len: usize,
};

const ParsedTensor = struct {
    raw: RawTensor,
    layer: usize,
    kind: TensorKind,
};

const ParsedName = struct {
    layer: usize,
    kind: TensorKind,
};

pub const EngramSource = struct {
    allocator: std.mem.Allocator,
    io: std.Io,
    arena: std.heap.ArenaAllocator,
    config_path: []const u8,
    files: []FileHandle,
    layers: []LayerInfo,
    tensors: []TensorRef,
    stats: SourceStats,

    pub fn open(
        allocator: std.mem.Allocator,
        io: std.Io,
        inputs: []const []const u8,
        config_path: []const u8,
    ) !EngramSource {
        if (inputs.len == 0) return error.MissingEngramInputShard;
        if (config_path.len == 0) return error.MissingConfigPath;

        var arena = std.heap.ArenaAllocator.init(allocator);
        errdefer arena.deinit();
        const a = arena.allocator();

        var files: std.ArrayList(FileHandle) = .empty;
        errdefer {
            for (files.items) |f| f.file.close(io);
            files.deinit(a);
        }
        var raw: std.ArrayList(RawTensor) = .empty;
        var stats = SourceStats{};

        if (inputs.len == 1) {
            if (try pathIsDir(io, inputs[0])) {
                try openDirectory(&files, &raw, &stats, a, io, inputs[0]);
            } else {
                try addShardFile(&files, &raw, &stats, a, io, inputs[0], null);
            }
        } else {
            for (inputs) |path| {
                if (try pathIsDir(io, path)) return error.InvalidEngramInput;
                try addShardFile(&files, &raw, &stats, a, io, path, null);
            }
        }

        const config_owned = try a.dupe(u8, config_path);
        const config_bytes = try readFileAllocLimited(a, io, config_owned, MAX_CONFIG_BYTES);
        const config_value = std.json.parseFromSliceLeaky(std.json.Value, a, config_bytes, .{
            .duplicate_field_behavior = .@"error",
        }) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => return error.InvalidEngramConfig,
        };
        if (config_value != .object) return error.InvalidEngramConfig;
        const config_obj = config_value.object;

        var config_layers: ?[]const usize = null;
        if (config_obj.get("engram_layer_ids")) |ids_value| {
            const ids_arr = switch (ids_value) {
                .array => |arr| arr,
                else => return error.InvalidEngramConfig,
            };
            var id_list: std.ArrayList(usize) = .empty;
            for (ids_arr.items) |item| {
                const iv = switch (item) {
                    .integer => |v| v,
                    else => return error.InvalidEngramConfig,
                };
                if (iv < 0) return error.InvalidEngramConfig;
                const layer_id = std.math.cast(usize, iv) orelse return error.InvalidEngramConfig;
                for (id_list.items) |existing| {
                    if (existing == layer_id) return error.InvalidEngramConfig;
                }
                try id_list.append(a, layer_id);
            }
            if (id_list.items.len == 0) return error.InvalidEngramConfig;
            sortUsize(id_list.items);
            config_layers = @as([]const usize, try id_list.toOwnedSlice(a));
        }

        var hidden_layers: ?usize = null;
        if (config_obj.get("num_hidden_layers")) |v| {
            if (v == .integer and v.integer > 0) {
                hidden_layers = std.math.cast(usize, v.integer);
            }
        }

        if (raw.items.len == 0) return error.MissingEngramTensors;
        var parsed_tensors: std.ArrayList(ParsedTensor) = .empty;
        for (raw.items) |rt| {
            const parsed_name = parseLayerEngramName(rt.name) orelse return error.UnsupportedEngramTensorName;
            try parsed_tensors.append(a, .{
                .raw = rt,
                .layer = parsed_name.layer,
                .kind = parsed_name.kind,
            });
        }

        var layer_ids: std.ArrayList(usize) = .empty;
        if (config_layers) |cl| {
            try layer_ids.appendSlice(a, cl);
            for (parsed_tensors.items) |pt| {
                if (!containsUsize(cl, pt.layer)) return error.UnexpectedEngramLayer;
            }
        } else {
            for (parsed_tensors.items) |pt| {
                if (!containsUsize(layer_ids.items, pt.layer)) {
                    try layer_ids.append(a, pt.layer);
                }
            }
            sortUsize(layer_ids.items);
        }
        if (hidden_layers) |hidden| {
            for (layer_ids.items) |layer_id| {
                if (layer_id >= hidden) return error.InvalidEngramLayer;
            }
        }
        const layer_count = layer_ids.items.len;
        if (layer_count == 0) return error.MissingEngramTensors;

        const tensor_slots = std.math.mul(usize, layer_count, TENSOR_KIND_COUNT) catch return error.InvalidEngramShape;
        const tensors = try a.alloc(TensorRef, tensor_slots);
        const seen = try a.alloc(bool, tensor_slots);
        @memset(seen, false);
        for (parsed_tensors.items) |pt| {
            const layer_index = indexOfUsize(layer_ids.items, pt.layer) orelse return error.UnexpectedEngramLayer;
            const slot = layer_index * TENSOR_KIND_COUNT + @as(usize, @intFromEnum(pt.kind));
            if (seen[slot]) return error.DuplicateTensor;
            seen[slot] = true;
            tensors[slot] = .{
                .name = pt.raw.name,
                .dtype = pt.raw.dtype,
                .shape = pt.raw.shape,
                .file_index = pt.raw.file_index,
                .data_offset = pt.raw.data_offset,
                .data_len = pt.raw.data_len,
            };
        }
        for (seen) |is_seen| {
            if (!is_seen) return error.MissingEngramTensor;
        }

        const layers = try a.alloc(LayerInfo, layer_count);
        for (layer_ids.items, 0..) |layer_id, layer_index| {
            const start = layer_index * TENSOR_KIND_COUNT;
            const embed_w = tensors[start + @as(usize, @intFromEnum(TensorKind.embed_weight))];
            const embed_s = tensors[start + @as(usize, @intFromEnum(TensorKind.embed_scale))];
            const wkv_w = tensors[start + @as(usize, @intFromEnum(TensorKind.wkv_weight))];
            const wkv_s = tensors[start + @as(usize, @intFromEnum(TensorKind.wkv_scale))];
            const q_w = tensors[start + @as(usize, @intFromEnum(TensorKind.q_weight))];
            const k_w = tensors[start + @as(usize, @intFromEnum(TensorKind.k_weight))];

            if (!std.mem.eql(u8, embed_w.dtype, "F8_E4M3")) return error.UnsupportedEngramDType;
            if (embed_w.shape.len != 2) return error.InvalidEngramShape;
            const embed_rows = embed_w.shape[0];
            const embed_cols = embed_w.shape[1];
            if (embed_rows == 0 or embed_cols == 0 or embed_cols % F8_BLOCK != 0) {
                return error.InvalidEngramShape;
            }
            if (!scaleDTypeSupported(embed_s.dtype)) return error.UnsupportedEngramDType;
            const embed_scale_layout = try scaleLayoutFor(embed_rows, embed_cols, embed_s);

            if (!std.mem.eql(u8, wkv_w.dtype, "F8_E4M3")) return error.UnsupportedEngramDType;
            if (wkv_w.shape.len != 2) return error.InvalidEngramShape;
            const wkv_rows = wkv_w.shape[0];
            const wkv_cols = wkv_w.shape[1];
            if (wkv_rows == 0 or wkv_cols == 0 or wkv_rows % 16 != 0 or wkv_cols % 128 != 0) {
                return error.InvalidEngramShape;
            }
            if (!scaleDTypeSupported(wkv_s.dtype)) return error.UnsupportedEngramDType;
            const wkv_scale_layout = try scaleLayoutFor(wkv_rows, wkv_cols, wkv_s);

            if (!std.mem.eql(u8, q_w.dtype, "BF16")) return error.UnsupportedEngramDType;
            if (!nonEmptyTensorShape(q_w.shape)) return error.InvalidEngramShape;
            if (!std.mem.eql(u8, k_w.dtype, "BF16")) return error.UnsupportedEngramDType;
            if (!nonEmptyTensorShape(k_w.shape)) return error.InvalidEngramShape;

            layers[layer_index] = .{
                .layer = layer_id,
                .tensor_start = start,
                .embed_rows = embed_rows,
                .embed_cols = embed_cols,
                .embed_scale_layout = embed_scale_layout,
                .wkv_rows = wkv_rows,
                .wkv_cols = wkv_cols,
                .wkv_scale_layout = wkv_scale_layout,
            };
        }

        const files_slice = try files.toOwnedSlice(a);
        return .{
            .allocator = allocator,
            .io = io,
            .arena = arena,
            .config_path = config_owned,
            .files = files_slice,
            .layers = layers,
            .tensors = tensors,
            .stats = stats,
        };
    }

    pub fn deinit(self: *EngramSource) void {
        for (self.files) |f| f.file.close(self.io);
        self.arena.deinit();
        self.* = undefined;
    }

    pub fn layerCount(self: *const EngramSource) usize {
        return self.layers.len;
    }

    pub fn tensorCount(self: *const EngramSource) usize {
        return self.tensors.len;
    }

    pub fn layerAt(self: *const EngramSource, index: usize) LayerInfo {
        return self.layers[index];
    }

    pub fn tensorFor(self: *const EngramSource, layer_index: usize, kind: TensorKind) TensorRef {
        const info = self.layers[layer_index];
        return self.tensors[info.tensor_start + @as(usize, @intFromEnum(kind))];
    }

    pub fn shardCount(self: *const EngramSource) usize {
        return self.files.len;
    }

    pub fn shardPath(self: *const EngramSource, index: usize) []const u8 {
        return self.files[index].path;
    }

    pub fn readRange(self: *EngramSource, tensor: TensorRef, offset: u64, out: []u8) !void {
        const out_len: u64 = std.math.cast(u64, out.len) orelse return error.InvalidTensorRange;
        const end = std.math.add(u64, offset, out_len) catch return error.InvalidTensorRange;
        const tensor_len: u64 = std.math.cast(u64, tensor.data_len) orelse return error.InvalidTensorRange;
        if (end > tensor_len) return error.InvalidTensorRange;
        if (out.len == 0) return;
        if (tensor.file_index >= self.files.len) return error.InvalidTensorRange;
        const abs_offset = std.math.add(u64, tensor.data_offset, offset) catch return error.InvalidTensorRange;
        const file = self.files[tensor.file_index].file;
        const n = try file.readPositionalAll(self.io, out, abs_offset);
        if (n != out.len) return error.TruncatedSafetensors;
        self.stats.payload_bytes_read = std.math.add(u64, self.stats.payload_bytes_read, out_len) catch return error.StatsOverflow;
        self.stats.payload_reads += 1;
    }

    pub fn readTensorAlloc(self: *EngramSource, allocator: std.mem.Allocator, tensor: TensorRef) ![]u8 {
        const buf = try allocator.alloc(u8, tensor.data_len);
        errdefer allocator.free(buf);
        try self.readRange(tensor, 0, buf);
        return buf;
    }
};

fn openDirectory(
    files: *std.ArrayList(FileHandle),
    raw: *std.ArrayList(RawTensor),
    stats: *SourceStats,
    a: std.mem.Allocator,
    io: std.Io,
    dir_path: []const u8,
) !void {
    const index_path = try std.fs.path.join(a, &.{ dir_path, INDEX_FILE_NAME });
    var index_exists = false;
    if (openFileAny(io, index_path, .{})) |f| {
        f.close(io);
        index_exists = true;
    } else |err| switch (err) {
        error.FileNotFound, error.NotDir, error.IsDir => {},
        else => return err,
    }

    if (index_exists) {
        const index_bytes = try readFileAllocLimited(a, io, index_path, MAX_INDEX_BYTES);
        const index_len_u64 = std.math.cast(u64, index_bytes.len) orelse return error.InvalidModelConfig;
        stats.index_bytes_read = std.math.add(u64, stats.index_bytes_read, index_len_u64) catch return error.InvalidModelConfig;
        const index_value = std.json.parseFromSliceLeaky(std.json.Value, a, index_bytes, .{
            .duplicate_field_behavior = .@"error",
        }) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => return error.InvalidModelConfig,
        };
        if (index_value != .object) return error.InvalidModelConfig;
        const weight_map_value = index_value.object.get("weight_map") orelse return error.InvalidModelConfig;
        const weight_map = switch (weight_map_value) {
            .object => |o| o,
            else => return error.InvalidModelConfig,
        };

        const IndexPair = struct {
            name: []const u8,
            shard: []const u8,
        };
        var pairs: std.ArrayList(IndexPair) = .empty;
        var it = weight_map.iterator();
        while (it.next()) |entry| {
            const name = entry.key_ptr.*;
            if (!isEngramName(name)) continue;
            const shard_name = switch (entry.value_ptr.*) {
                .string => |s| s,
                else => return error.InvalidModelConfig,
            };
            if (!isSafeShardName(shard_name)) return error.InvalidModelConfig;
            try pairs.append(a, .{ .name = name, .shard = shard_name });
        }
        if (pairs.items.len == 0) return error.MissingEngramTensors;

        var opened: std.ArrayList([]const u8) = .empty;
        for (pairs.items) |pair| {
            if (containsString(opened.items, pair.shard)) continue;
            try opened.append(a, pair.shard);
            var names: std.ArrayList([]const u8) = .empty;
            for (pairs.items) |other| {
                if (std.mem.eql(u8, other.shard, pair.shard)) {
                    try names.append(a, other.name);
                }
            }
            const shard_path = try std.fs.path.join(a, &.{ dir_path, pair.shard });
            try addShardFile(files, raw, stats, a, io, shard_path, @as([]const []const u8, names.items));
        }
        return;
    }

    const single_path = try std.fs.path.join(a, &.{ dir_path, "model.safetensors" });
    if (openFileAny(io, single_path, .{})) |f| {
        f.close(io);
        try addShardFile(files, raw, stats, a, io, single_path, null);
        return;
    } else |err| switch (err) {
        error.FileNotFound, error.NotDir => {},
        else => return err,
    }

    // Explicit shard-only directories (e.g. shards 47/48 plus config.json)
    // fall back to scanning `.safetensors` headers. Payload bytes stay untouched.
    const entries = try listDirNames(a, io, dir_path);
    var found_shard = false;
    for (entries) |entry_name| {
        if (!std.mem.endsWith(u8, entry_name, ".safetensors")) continue;
        const shard_path = try std.fs.path.join(a, &.{ dir_path, entry_name });
        try addShardFile(files, raw, stats, a, io, shard_path, null);
        found_shard = true;
    }
    if (!found_shard) return error.ModelNotFound;
}

fn listDirNames(a: std.mem.Allocator, io: std.Io, path: []const u8) ![][]const u8 {
    const dir = if (std.fs.path.isAbsolute(path))
        try std.Io.Dir.openDirAbsolute(io, path, .{ .iterate = true })
    else
        try std.Io.Dir.cwd().openDir(io, path, .{ .iterate = true });
    defer dir.close(io);
    var out: std.ArrayList([]const u8) = .empty;
    var it = dir.iterate();
    while (try it.next(io)) |entry| {
        try out.append(a, try a.dupe(u8, entry.name));
    }
    std.mem.sort([]const u8, out.items, {}, struct {
        fn lt(_: void, lhs: []const u8, rhs: []const u8) bool {
            return std.mem.order(u8, lhs, rhs) == .lt;
        }
    }.lt);
    return out.toOwnedSlice(a);
}

fn addShardFile(
    files: *std.ArrayList(FileHandle),
    raw: *std.ArrayList(RawTensor),
    stats: *SourceStats,
    a: std.mem.Allocator,
    io: std.Io,
    path: []const u8,
    indexed_names: ?[]const []const u8,
) !void {
    const file = try openFileAny(io, path, .{});
    errdefer file.close(io);
    const st = try file.stat(io);
    if (st.kind != .file) return error.InvalidSafetensors;
    if (st.size < 8 or st.size > std.math.maxInt(usize)) return error.InvalidSafetensors;
    const file_size: usize = @intCast(st.size);
    var len_buf: [8]u8 = undefined;
    if (try file.readPositionalAll(io, &len_buf, 0) != 8) return error.InvalidSafetensors;
    const header_len_u64 = std.mem.readInt(u64, &len_buf, .little);
    const file_size_u64: u64 = @intCast(file_size);
    if (header_len_u64 > file_size_u64 - 8) return error.InvalidSafetensors;
    if (header_len_u64 > @as(u64, MAX_HEADER_BYTES)) return error.HeaderTooLarge;
    const header_len: usize = @intCast(header_len_u64);
    const header_buf = try a.alloc(u8, header_len);
    if (header_len > 0 and try file.readPositionalAll(io, header_buf, 8) != header_len) {
        return error.InvalidSafetensors;
    }
    stats.header_bytes_read = std.math.add(u64, stats.header_bytes_read, @as(u64, 8) + header_len_u64) catch return error.InvalidSafetensors;

    const parsed_value = std.json.parseFromSliceLeaky(std.json.Value, a, header_buf, .{
        .duplicate_field_behavior = .@"error",
    }) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return error.InvalidSafetensors,
    };
    if (parsed_value != .object) return error.InvalidSafetensors;

    const payload_start = 8 + header_len_u64;
    const payload_len = file_size_u64 - payload_start;
    const file_index = files.items.len;
    const header_obj = parsed_value.object;
    var it = header_obj.iterator();
    while (it.next()) |entry| {
        const name = entry.key_ptr.*;
        if (std.mem.eql(u8, name, "__metadata__")) continue;
        if (!isEngramName(name)) continue;
        if (indexed_names) |names| {
            if (!containsString(names, name)) return error.IndexShardMismatch;
        }
        const obj = switch (entry.value_ptr.*) {
            .object => |o| o,
            else => return error.InvalidSafetensors,
        };
        const dtype_value = obj.get("dtype") orelse return error.InvalidSafetensors;
        const dtype_raw = switch (dtype_value) {
            .string => |s| s,
            else => return error.InvalidSafetensors,
        };
        const dtype = sw.canonicalDType(dtype_raw) orelse return error.UnsupportedSourceDType;
        const elem_size = sw.dtypeSize(dtype) orelse return error.UnsupportedSourceDType;

        const shape_value = obj.get("shape") orelse return error.InvalidSafetensors;
        const shape_arr = switch (shape_value) {
            .array => |arr| arr,
            else => return error.InvalidSafetensors,
        };
        const shape = try a.alloc(usize, shape_arr.items.len);
        var numel: u64 = 1;
        for (shape_arr.items, 0..) |item, i| {
            const dim_i = switch (item) {
                .integer => |v| v,
                else => return error.InvalidSafetensors,
            };
            if (dim_i < 0) return error.InvalidSafetensors;
            const dim = std.math.cast(usize, dim_i) orelse return error.InvalidTensorSize;
            shape[i] = dim;
            numel = std.math.mul(u64, numel, @as(u64, @intCast(dim))) catch return error.InvalidTensorSize;
        }

        const offsets_value = obj.get("data_offsets") orelse return error.InvalidSafetensors;
        const offsets_arr = switch (offsets_value) {
            .array => |arr| arr,
            else => return error.InvalidSafetensors,
        };
        if (offsets_arr.items.len != 2) return error.InvalidSafetensors;
        const start_i = switch (offsets_arr.items[0]) {
            .integer => |v| v,
            else => return error.InvalidSafetensors,
        };
        const end_i = switch (offsets_arr.items[1]) {
            .integer => |v| v,
            else => return error.InvalidSafetensors,
        };
        if (start_i < 0 or end_i < start_i) return error.InvalidSafetensors;
        const start: u64 = @intCast(start_i);
        const end: u64 = @intCast(end_i);
        if (end > payload_len) return error.InvalidSafetensors;
        const data_len_u64 = end - start;
        const expected_size = std.math.mul(u64, numel, @as(u64, @intCast(elem_size))) catch return error.InvalidTensorSize;
        if (expected_size != data_len_u64) return error.InvalidTensorSize;
        const data_len = std.math.cast(usize, data_len_u64) orelse return error.InvalidTensorSize;
        const data_offset = std.math.add(u64, payload_start, start) catch return error.InvalidSafetensors;

        for (raw.items) |existing| {
            if (std.mem.eql(u8, existing.name, name)) return error.DuplicateTensor;
        }
        try raw.append(a, .{
            .name = name,
            .dtype = dtype,
            .shape = shape,
            .file_index = file_index,
            .data_offset = data_offset,
            .data_len = data_len,
        });
    }

    if (indexed_names) |names| {
        for (names) |expected_name| {
            var found = false;
            for (raw.items) |rt| {
                if (rt.file_index == file_index and std.mem.eql(u8, rt.name, expected_name)) {
                    found = true;
                    break;
                }
            }
            if (!found) return error.IndexShardMismatch;
        }
    }

    const path_owned = try a.dupe(u8, path);
    try files.append(a, .{ .path = path_owned, .file = file });
    stats.shards_opened += 1;
}

fn parseLayerEngramName(name: []const u8) ?ParsedName {
    if (!std.mem.startsWith(u8, name, "layers.")) return null;
    const rest = name["layers.".len..];
    const dot = std.mem.indexOfScalar(u8, rest, '.') orelse return null;
    if (dot == 0) return null;
    var layer: usize = 0;
    for (rest[0..dot]) |c| {
        if (c < '0' or c > '9') return null;
        layer = std.math.mul(usize, layer, 10) catch return null;
        layer = std.math.add(usize, layer, c - '0') catch return null;
    }
    const after = rest[dot..];
    if (!std.mem.startsWith(u8, after, ".engram.")) return null;
    const suffix = after[".engram.".len..];
    const kind = parseTensorKindSuffix(suffix) orelse return null;
    return .{ .layer = layer, .kind = kind };
}

fn parseTensorKindSuffix(suffix: []const u8) ?TensorKind {
    if (std.mem.eql(u8, suffix, "embed.weight")) return .embed_weight;
    if (std.mem.eql(u8, suffix, "embed.scale")) return .embed_scale;
    if (std.mem.eql(u8, suffix, "wkv.weight")) return .wkv_weight;
    if (std.mem.eql(u8, suffix, "wkv.scale")) return .wkv_scale;
    if (std.mem.eql(u8, suffix, "q_weight")) return .q_weight;
    if (std.mem.eql(u8, suffix, "k_weight")) return .k_weight;
    return null;
}

fn isEngramName(name: []const u8) bool {
    return std.mem.indexOf(u8, name, "engram") != null;
}

fn isSafeShardName(name: []const u8) bool {
    if (name.len == 0 or name[0] == '/') return false;
    if (!std.mem.endsWith(u8, name, ".safetensors")) return false;
    var it = std.mem.splitScalar(u8, name, '/');
    while (it.next()) |part| {
        if (part.len == 0 or std.mem.eql(u8, part, ".") or std.mem.eql(u8, part, "..")) return false;
    }
    return true;
}

fn scaleDTypeSupported(dtype: []const u8) bool {
    return std.mem.eql(u8, dtype, "F8_E8M0") or
        std.mem.eql(u8, dtype, "U8") or
        std.mem.eql(u8, dtype, "I8");
}

fn scaleLayoutFor(rows: usize, cols: usize, scale: TensorRef) !ScaleLayout {
    if (cols == 0 or cols % F8_BLOCK != 0) return error.InvalidEngramShape;
    const blocks = cols / F8_BLOCK;
    if (scale.shape.len != 2 or scale.shape[1] != blocks) return error.InvalidEngramShape;
    if (scale.shape[0] == rows) return .row;
    if (rows % 32 == 0 and scale.shape[0] == rows / 32) return .block_32x32;
    return error.InvalidEngramShape;
}

fn nonEmptyTensorShape(shape: []const usize) bool {
    if (shape.len == 0) return false;
    for (shape) |dim| {
        if (dim == 0) return false;
    }
    return true;
}

fn containsString(items: []const []const u8, value: []const u8) bool {
    for (items) |item| {
        if (std.mem.eql(u8, item, value)) return true;
    }
    return false;
}

fn containsUsize(items: []const usize, value: usize) bool {
    for (items) |item| {
        if (item == value) return true;
    }
    return false;
}

fn indexOfUsize(items: []const usize, value: usize) ?usize {
    for (items, 0..) |item, i| {
        if (item == value) return i;
    }
    return null;
}

fn sortUsize(items: []usize) void {
    std.mem.sort(usize, items, {}, struct {
        fn lt(_: void, lhs: usize, rhs: usize) bool {
            return lhs < rhs;
        }
    }.lt);
}

fn openFileAny(io: std.Io, path: []const u8, options: std.Io.Dir.OpenFileOptions) !std.Io.File {
    if (std.fs.path.isAbsolute(path)) return std.Io.Dir.openFileAbsolute(io, path, options);
    return std.Io.Dir.cwd().openFile(io, path, options);
}

fn pathIsDir(io: std.Io, path: []const u8) !bool {
    const file = openFileAny(io, path, .{}) catch |err| switch (err) {
        error.IsDir => return true,
        error.FileNotFound, error.NotDir => return error.FileNotFound,
        else => return err,
    };
    defer file.close(io);
    const st = try file.stat(io);
    return st.kind == .directory;
}

fn readFileAllocLimited(
    a: std.mem.Allocator,
    io: std.Io,
    path: []const u8,
    max_bytes: usize,
) ![]u8 {
    const file = try openFileAny(io, path, .{});
    defer file.close(io);
    const st = try file.stat(io);
    if (st.kind != .file) return error.InvalidPath;
    if (st.size < 0 or st.size > max_bytes or st.size > std.math.maxInt(usize)) return error.FileTooBig;
    const len: usize = @intCast(st.size);
    const buf = try a.alloc(u8, len);
    if (len > 0 and try file.readPositionalAll(io, buf, 0) != len) return error.TruncatedFile;
    return buf;
}
