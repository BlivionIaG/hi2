// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the hix2 project
//! Engram add-on output layout and streaming safetensors writer helpers.
//!
//! Engram tensors are written as a standalone v6.2 add-on shard set:
//! - `engram.embed` -> unrotated v5 `int8row` (`hi2v5_row_i8` + `hi2v5_row_scale`)
//! - `engram.wkv` -> v6.2 `plain8` (codec 23: `hi2v6_codes`,
//!   `hi2v6_tile_code_id`, `hi2v6_row_scale`)
//! - `engram.q_weight` / `engram.k_weight` -> raw BF16 copy
//!
//! The writer emits the safetensors header first, pre-sizes the output file,
//! and accepts positional tensor writes so large tensors never need whole-file
//! buffers.

const std = @import("std");
const sw = @import("safetensors_write");

pub const EMBED_FORMAT_NAME: []const u8 = "int8row";
pub const EMBED_CONTAINER_NAME: []const u8 = "hi2v5_row";
pub const WKV_FORMAT_NAME: []const u8 = "plain8";
pub const WKV_CODEC_NAME: []const u8 = "plain8";
pub const WKV_CODEC_ID: u8 = 23;
pub const WKV_N_WORDS: usize = 64;

pub const EMBED_ROW_I8_SUFFIX: []const u8 = ".hi2v5_row_i8";
pub const EMBED_ROW_SCALE_SUFFIX: []const u8 = ".hi2v5_row_scale";
pub const WKV_CODES_SUFFIX: []const u8 = ".hi2v6_codes";
pub const WKV_TILE_CODE_ID_SUFFIX: []const u8 = ".hi2v6_tile_code_id";
pub const WKV_ROW_SCALE_SUFFIX: []const u8 = ".hi2v6_row_scale";

pub const INDEX_FILE_NAME: []const u8 = "model.safetensors.index.json";
pub const MANIFEST_FILE_NAME: []const u8 = "engram_plain8_manifest.json";
pub const SHARD_PREFIX: []const u8 = "engram-plain8";
pub const SHARD_NAME_BUF_LEN: usize = 96;

pub fn embedRowI8TensorName(allocator: std.mem.Allocator, layer: usize) ![]u8 {
    return std.fmt.allocPrint(allocator, "layers.{d}.engram.embed{s}", .{ layer, EMBED_ROW_I8_SUFFIX });
}

pub fn embedRowScaleTensorName(allocator: std.mem.Allocator, layer: usize) ![]u8 {
    return std.fmt.allocPrint(allocator, "layers.{d}.engram.embed{s}", .{ layer, EMBED_ROW_SCALE_SUFFIX });
}

pub fn wkvCodesTensorName(allocator: std.mem.Allocator, layer: usize) ![]u8 {
    return std.fmt.allocPrint(allocator, "layers.{d}.engram.wkv{s}", .{ layer, WKV_CODES_SUFFIX });
}

pub fn wkvTileCodeIdTensorName(allocator: std.mem.Allocator, layer: usize) ![]u8 {
    return std.fmt.allocPrint(allocator, "layers.{d}.engram.wkv{s}", .{ layer, WKV_TILE_CODE_ID_SUFFIX });
}

pub fn wkvRowScaleTensorName(allocator: std.mem.Allocator, layer: usize) ![]u8 {
    return std.fmt.allocPrint(allocator, "layers.{d}.engram.wkv{s}", .{ layer, WKV_ROW_SCALE_SUFFIX });
}

pub fn shardFileName(buffer: []u8, shard_index: usize, shard_count: usize) ![]const u8 {
    if (shard_count == 0 or shard_index >= shard_count) return error.InvalidShardIndex;
    return std.fmt.bufPrint(
        buffer,
        "engram-plain8-{d:0>5}-of-{d:0>5}.safetensors",
        .{ shard_index + 1, shard_count },
    );
}

pub const OutputTensor = struct {
    name: []const u8,
    dtype: []const u8,
    shape: []const usize,
    bytes: u64,
};

pub const Placement = struct {
    offset: u64,
    bytes: u64,
};

pub const StreamWriter = struct {
    allocator: std.mem.Allocator,
    io: std.Io,
    file: std.Io.File,
    path: []const u8,
    placements: []Placement,
    payload_start: u64,
    payload_bytes: u64,
    total_bytes: u64,
    written_bytes: u64 = 0,
    closed: bool = false,

    pub fn create(
        allocator: std.mem.Allocator,
        io: std.Io,
        path: []const u8,
        tensors: []const OutputTensor,
    ) !StreamWriter {
        if (tensors.len == 0) return error.EmptyTensorSet;
        const placements = try allocator.alloc(Placement, tensors.len);
        errdefer allocator.free(placements);

        var payload_total: u64 = 0;
        var seen = std.StringHashMap(void).init(allocator);
        defer seen.deinit();
        for (tensors, 0..) |tensor, i| {
            if (tensor.name.len == 0) return error.InvalidTensorName;
            if (seen.contains(tensor.name)) return error.DuplicateTensorName;
            try seen.put(tensor.name, {});
            const elem_size: u64 = @intCast(sw.dtypeSize(tensor.dtype) orelse return error.UnsupportedDType);
            var n_elem: u64 = 1;
            for (tensor.shape) |dim| {
                const dim_u64 = std.math.cast(u64, dim) orelse return error.InvalidFieldSize;
                n_elem = std.math.mul(u64, n_elem, dim_u64) catch return error.InvalidFieldSize;
            }
            const expected = std.math.mul(u64, n_elem, elem_size) catch return error.InvalidFieldSize;
            if (expected != tensor.bytes) return error.InvalidFieldSize;
            const end = std.math.add(u64, payload_total, tensor.bytes) catch return error.InvalidFieldSize;
            placements[i] = .{ .offset = payload_total, .bytes = tensor.bytes };
            payload_total = end;
        }

        var header = std.Io.Writer.Allocating.init(allocator);
        defer header.deinit();
        var jw: std.json.Stringify = .{
            .writer = &header.writer,
            .options = .{},
        };
        try jw.beginObject();
        for (tensors, 0..) |tensor, i| {
            const placement = placements[i];
            try jw.objectField(tensor.name);
            try jw.beginObject();
            try jw.objectField("dtype");
            try jw.write(tensor.dtype);
            try jw.objectField("shape");
            try jw.beginArray();
            for (tensor.shape) |dim| try jw.write(dim);
            try jw.endArray();
            try jw.objectField("data_offsets");
            try jw.beginArray();
            try jw.write(placement.offset);
            try jw.write(placement.offset + placement.bytes);
            try jw.endArray();
            try jw.endObject();
        }
        try jw.endObject();

        const header_bytes = header.written();
        const header_len: u64 = std.math.cast(u64, header_bytes.len) orelse return error.InvalidHeaderSize;
        const payload_start = std.math.add(u64, 8, header_len) catch return error.InvalidHeaderSize;
        const total_bytes = std.math.add(u64, payload_start, payload_total) catch return error.InvalidHeaderSize;

        const file = if (std.fs.path.isAbsolute(path))
            try std.Io.Dir.createFileAbsolute(io, path, .{})
        else
            try std.Io.Dir.cwd().createFile(io, path, .{});
        errdefer file.close(io);

        var len_buf: [8]u8 = undefined;
        std.mem.writeInt(u64, &len_buf, header_len, .little);
        try file.writePositionalAll(io, &len_buf, 0);
        try file.writePositionalAll(io, header_bytes, 8);
        try file.setLength(io, total_bytes);

        return .{
            .allocator = allocator,
            .io = io,
            .file = file,
            .path = path,
            .placements = placements,
            .payload_start = payload_start,
            .payload_bytes = payload_total,
            .total_bytes = total_bytes,
            .written_bytes = 0,
            .closed = false,
        };
    }

    pub fn writeSlice(
        self: *StreamWriter,
        tensor_index: usize,
        relative_offset: u64,
        bytes: []const u8,
    ) !void {
        if (self.closed) return error.StreamClosed;
        if (tensor_index >= self.placements.len) return error.UnknownTensorIndex;
        const placement = self.placements[tensor_index];
        const byte_len: u64 = std.math.cast(u64, bytes.len) orelse return error.InvalidTensorWrite;
        const end = std.math.add(u64, relative_offset, byte_len) catch return error.InvalidTensorWrite;
        if (end > placement.bytes) return error.InvalidTensorWrite;
        if (bytes.len == 0) return;
        const tensor_start = std.math.add(u64, self.payload_start, placement.offset) catch return error.InvalidTensorWrite;
        const abs_offset = std.math.add(u64, tensor_start, relative_offset) catch return error.InvalidTensorWrite;
        try self.file.writePositionalAll(self.io, bytes, abs_offset);
        self.written_bytes = std.math.add(u64, self.written_bytes, byte_len) catch return error.InvalidTensorWrite;
    }

    pub fn writeAll(self: *StreamWriter, tensor_index: usize, bytes: []const u8) !void {
        if (tensor_index >= self.placements.len) return error.UnknownTensorIndex;
        const byte_len: u64 = std.math.cast(u64, bytes.len) orelse return error.InvalidTensorWrite;
        if (byte_len != self.placements[tensor_index].bytes) return error.InvalidTensorBytes;
        try self.writeSlice(tensor_index, 0, bytes);
    }

    pub fn finish(self: *StreamWriter) !void {
        if (self.closed) return error.StreamClosed;
        const len = try self.file.length(self.io);
        if (len != self.total_bytes or self.written_bytes != self.payload_bytes) return error.InvalidSafetensorsLength;
        try self.file.sync(self.io);
        self.file.close(self.io);
        self.closed = true;
    }

    pub fn abort(self: *StreamWriter) void {
        if (!self.closed) {
            self.file.close(self.io);
            self.closed = true;
        }
        if (std.fs.path.isAbsolute(self.path)) {
            std.Io.Dir.deleteFileAbsolute(self.io, self.path) catch {};
        } else {
            std.Io.Dir.cwd().deleteFile(self.io, self.path) catch {};
        }
    }

    pub fn deinit(self: *StreamWriter) void {
        if (!self.closed) {
            self.file.close(self.io);
            self.closed = true;
        }
        self.allocator.free(self.placements);
    }

    pub fn totalBytes(self: *const StreamWriter) u64 {
        return self.total_bytes;
    }

    pub fn payloadBytes(self: *const StreamWriter) u64 {
        return self.payload_bytes;
    }
};

pub const IndexEntry = struct {
    tensor_name: []const u8,
    shard_name: []const u8,
    payload_bytes: u64,
};

pub fn writeIndexFile(
    allocator: std.mem.Allocator,
    io: std.Io,
    out_dir: []const u8,
    entries: []const IndexEntry,
) !void {
    if (entries.len == 0) return error.EmptyTensorSet;
    var total: u64 = 0;
    for (entries, 0..) |entry, i| {
        if (entry.tensor_name.len == 0 or entry.shard_name.len == 0) return error.InvalidTensorName;
        for (entries[0..i]) |previous| {
            if (std.mem.eql(u8, previous.tensor_name, entry.tensor_name)) return error.DuplicateTensorName;
        }
        total = std.math.add(u64, total, entry.payload_bytes) catch return error.TotalSizeOverflow;
    }

    var out = std.Io.Writer.Allocating.init(allocator);
    defer out.deinit();
    var jw: std.json.Stringify = .{
        .writer = &out.writer,
        .options = .{},
    };
    try jw.beginObject();
    try jw.objectField("metadata");
    try jw.beginObject();
    try jw.objectField("total_size");
    try jw.write(total);
    try jw.endObject();
    try jw.objectField("weight_map");
    try jw.beginObject();
    for (entries) |entry| {
        try jw.objectField(entry.tensor_name);
        try jw.write(entry.shard_name);
    }
    try jw.endObject();
    try jw.endObject();

    const index_path = try std.fs.path.join(allocator, &.{ out_dir, INDEX_FILE_NAME });
    defer allocator.free(index_path);
    try writeFileBytes(io, index_path, out.written());
}

pub fn writeFileBytes(io: std.Io, path: []const u8, bytes: []const u8) !void {
    if (std.fs.path.dirname(path)) |parent| {
        if (parent.len > 0) try std.Io.Dir.cwd().createDirPath(io, parent);
    }
    const file = if (std.fs.path.isAbsolute(path))
        try std.Io.Dir.createFileAbsolute(io, path, .{})
    else
        try std.Io.Dir.cwd().createFile(io, path, .{});
    defer file.close(io);
    try file.writeStreamingAll(io, bytes);
    try file.sync(io);
}
