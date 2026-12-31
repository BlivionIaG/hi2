// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the hix2 project
//! Streaming multi-shard safetensors writer for the native quantizer.
//!
//! Tensors are packed into shards in input order using a payload byte budget.
//! A tensor is never split across shards; if a single tensor exceeds the budget
//! planning fails with `error.TensorExceedsShardBudget`. Each shard is written
//! through `safetensors_write.write`, and `model.safetensors.index.json` is
//! streamed with a deterministic `weight_map` and `total_size`.

const std = @import("std");
const sw = @import("safetensors_write");

pub const Field = sw.Field;

pub const INDEX_FILE_NAME = "model.safetensors.index.json";
pub const CONSOLIDATED_INDEX_FILE_NAME = "consolidated.safetensors.index.json";
pub const SHARD_NAME_BUF_LEN = 96;

pub const ShardRange = struct {
    /// First field index in this shard (inclusive).
    field_start: usize,
    /// Field index one past the last field in this shard (exclusive).
    field_end: usize,
    payload_bytes: u64,
};

pub const Plan = struct {
    allocator: std.mem.Allocator,
    shards: []ShardRange,
    total_bytes: u64,

    pub fn deinit(self: *Plan) void {
        self.allocator.free(self.shards);
        self.* = undefined;
    }

    pub fn shardCount(self: *const Plan) usize {
        return self.shards.len;
    }
};

pub fn shardFileName(
    buffer: []u8,
    shard_index: usize,
    shard_count: usize,
) ![]const u8 {
    if (shard_count == 0 or shard_index >= shard_count) return error.InvalidShardIndex;
    return std.fmt.bufPrint(
        buffer,
        "model-{d:0>5}-of-{d:0>5}.safetensors",
        .{ shard_index + 1, shard_count },
    );
}

/// Plan shard boundaries for `fields` using a payload-byte budget per shard.
/// Field order is preserved; a field is never split across shards.
pub fn planShards(
    allocator: std.mem.Allocator,
    fields: []const sw.Field,
    budget_bytes: usize,
) !Plan {
    if (budget_bytes == 0) return error.InvalidShardBudget;
    if (fields.len == 0) return error.EmptyTensorSet;

    var ranges = std.ArrayList(ShardRange).empty;
    errdefer ranges.deinit(allocator);

    var seen = std.StringHashMap(void).init(allocator);
    defer seen.deinit();

    var total_bytes: u64 = 0;
    var shard_start: usize = 0;
    var shard_bytes: usize = 0;

    for (fields, 0..) |field, i| {
        if (seen.contains(field.name)) return error.DuplicateTensorName;
        try seen.put(field.name, {});

        const elem_size = sw.dtypeSize(field.dtype) orelse return error.UnsupportedDType;
        var n_elem: usize = 1;
        for (field.shape) |dim| {
            n_elem = std.math.mul(usize, n_elem, dim) catch return error.InvalidFieldSize;
        }
        const expected = std.math.mul(usize, n_elem, elem_size) catch return error.InvalidFieldSize;
        if (expected != field.data.len) return error.InvalidFieldSize;

        if (field.data.len > budget_bytes) return error.TensorExceedsShardBudget;

        if (i > shard_start and field.data.len > budget_bytes - shard_bytes) {
            try ranges.append(allocator, .{
                .field_start = shard_start,
                .field_end = i,
                .payload_bytes = @intCast(shard_bytes),
            });
            shard_start = i;
            shard_bytes = 0;
        }

        shard_bytes += field.data.len;
        total_bytes = std.math.add(u64, total_bytes, @intCast(field.data.len)) catch
            return error.TotalSizeOverflow;
    }

    try ranges.append(allocator, .{
        .field_start = shard_start,
        .field_end = fields.len,
        .payload_bytes = @intCast(shard_bytes),
    });

    return .{
        .allocator = allocator,
        .shards = try ranges.toOwnedSlice(allocator),
        .total_bytes = total_bytes,
    };
}

fn createOutputFile(io: std.Io, path: []const u8) !std.Io.File {
    return if (std.fs.path.isAbsolute(path))
        try std.Io.Dir.createFileAbsolute(io, path, .{})
    else
        try std.Io.Dir.cwd().createFile(io, path, .{});
}

fn writeIndexFile(
    allocator: std.mem.Allocator,
    io: std.Io,
    out_dir: []const u8,
    fields: []const sw.Field,
    plan: *const Plan,
) !void {
    const index_path = try std.fs.path.join(allocator, &.{ out_dir, INDEX_FILE_NAME });
    defer allocator.free(index_path);

    const file = try createOutputFile(io, index_path);
    defer file.close(io);

    var io_buffer: [2048]u8 = undefined;
    var file_writer = file.writerStreaming(io, &io_buffer);
    var json: std.json.Stringify = .{ .writer = &file_writer.interface };

    try json.beginObject();
    try json.objectField("metadata");
    try json.beginObject();
    try json.objectField("total_size");
    try json.write(plan.total_bytes);
    try json.endObject();
    try json.objectField("weight_map");
    try json.beginObject();
    for (plan.shards, 0..) |range, shard_index| {
        var name_buf: [SHARD_NAME_BUF_LEN]u8 = undefined;
        const shard_name = try shardFileName(&name_buf, shard_index, plan.shards.len);
        for (fields[range.field_start..range.field_end]) |field| {
            try json.objectField(field.name);
            try json.write(shard_name);
        }
    }
    try json.endObject();
    try json.endObject();
    try file_writer.flush();
}

/// Plan and write all shards plus `model.safetensors.index.json` into `out_dir`.
/// Returns the owned plan; call `deinit` on it. If any tensor exceeds the budget,
/// planning fails before any file is created.
pub fn writeShards(
    allocator: std.mem.Allocator,
    io: std.Io,
    out_dir: []const u8,
    fields: []const sw.Field,
    budget_bytes: usize,
) !Plan {
    return writeShardsWithMetadata(allocator, io, out_dir, fields, budget_bytes, &.{});
}

/// Same as `writeShards`, embedding `metadata` in every shard header.
pub fn writeShardsWithMetadata(
    allocator: std.mem.Allocator,
    io: std.Io,
    out_dir: []const u8,
    fields: []const sw.Field,
    budget_bytes: usize,
    metadata: []const sw.MetadataEntry,
) !Plan {
    var plan = try planShards(allocator, fields, budget_bytes);
    errdefer plan.deinit();

    for (plan.shards, 0..) |range, shard_index| {
        var name_buf: [SHARD_NAME_BUF_LEN]u8 = undefined;
        const shard_name = try shardFileName(&name_buf, shard_index, plan.shards.len);
        const shard_path = try std.fs.path.join(allocator, &.{ out_dir, shard_name });
        defer allocator.free(shard_path);
        try sw.writeWithMetadata(
            allocator,
            io,
            shard_path,
            fields[range.field_start..range.field_end],
            metadata,
        );
    }

    try writeIndexFile(allocator, io, out_dir, fields, &plan);
    return plan;
}

// ---------------------------------------------------------------------------
// Filtered source shard reader
// ---------------------------------------------------------------------------

pub const MAX_HEADER_BYTES: usize = 256 * 1024 * 1024;

/// Optional tensor-name filter applied while opening source checkpoints.
/// Excluded shards are not opened at all; excluded fields in mixed shards are
/// skipped without reading their payload bytes.
pub const NameFilter = struct {
    ctx: ?*const anyopaque = null,
    is_excluded: ?*const fn (?*const anyopaque, []const u8) bool = null,

    pub fn excludes(self: NameFilter, name: []const u8) bool {
        const f = self.is_excluded orelse return false;
        return f(self.ctx, name);
    }
};

pub const SourceStats = struct {
    shards_seen: usize = 0,
    shards_opened: usize = 0,
    shards_skipped: usize = 0,
    index_bytes_read: u64 = 0,
    header_bytes_read: u64 = 0,
    payload_bytes_read: u64 = 0,
    payload_reads: usize = 0,
    source_total_bytes: u64 = 0,
    skipped_bytes: u64 = 0,
    skipped_tensors: usize = 0,

    pub fn metadataBytesRead(self: SourceStats) u64 {
        return self.index_bytes_read + self.header_bytes_read;
    }

    pub fn totalBytesRead(self: SourceStats) u64 {
        return self.index_bytes_read + self.header_bytes_read + self.payload_bytes_read;
    }
};

pub const SourceField = struct {
    name: []const u8,
    dtype: []const u8,
    shape: []const usize,
    shard_index: usize,
    /// Absolute byte offset of the tensor payload within its shard file.
    data_offset: u64,
    data_len: usize,
};

pub const SourceShard = struct {
    name: []const u8,
    path: []const u8,
    file_size: usize = 0,
    payload_start: usize = 0,
    skipped: bool = false,
    header_parsed: bool = false,
    file: ?std.Io.File = null,
};

pub const OpenOptions = struct {
    filter: NameFilter = .{},
    max_header_bytes: usize = MAX_HEADER_BYTES,
    /// Sort `fields` by name while preserving the sorted `names()` view.
    /// Set false when callers need the original header order for raw copies.
    sort_fields: bool = true,
};

const ParsedSourceHeader = struct {
    allocator: std.mem.Allocator,
    header_buf: []u8,
    parsed: std.json.Parsed(std.json.Value),
    file_size: usize,
    payload_start: usize,
    header_bytes: usize,

    fn deinit(self: *ParsedSourceHeader) void {
        self.parsed.deinit();
        self.allocator.free(self.header_buf);
        self.* = undefined;
    }
};

fn openFileAny(io: std.Io, path: []const u8, options: std.Io.Dir.OpenFileOptions) !std.Io.File {
    if (std.fs.path.isAbsolute(path)) return std.Io.Dir.openFileAbsolute(io, path, options);
    return std.Io.Dir.cwd().openFile(io, path, options);
}

fn pathIsDir(io: std.Io, path: []const u8) !bool {
    var file = openFileAny(io, path, .{}) catch |err| switch (err) {
        error.IsDir => return true,
        error.FileNotFound, error.NotDir => return error.FileNotFound,
        else => return err,
    };
    defer file.close(io);
    const st = try file.stat(io);
    return switch (st.kind) {
        .directory => true,
        .file => false,
        else => error.InvalidPath,
    };
}

fn fileSize(io: std.Io, path: []const u8) !usize {
    const st = try std.Io.Dir.cwd().statFile(io, path, .{});
    if (st.kind != .file) return error.InvalidSafetensors;
    if (st.size < 0 or st.size > std.math.maxInt(usize)) return error.InvalidSafetensors;
    return @intCast(st.size);
}

fn readWholeFileAlloc(
    allocator: std.mem.Allocator,
    io: std.Io,
    path: []const u8,
    max_bytes: usize,
) ![]u8 {
    var file = try openFileAny(io, path, .{});
    defer file.close(io);
    const st = try file.stat(io);
    if (st.kind != .file) return error.InvalidModelConfig;
    if (st.size < 0 or st.size > max_bytes or st.size > std.math.maxInt(usize)) {
        return error.FileTooBig;
    }
    const len: usize = @intCast(st.size);
    const buf = try allocator.alloc(u8, len);
    errdefer allocator.free(buf);
    const n = try file.readPositionalAll(io, buf, 0);
    if (n != len) return error.TruncatedFile;
    return buf;
}

fn openShardHeader(
    allocator: std.mem.Allocator,
    io: std.Io,
    path: []const u8,
    max_header_bytes: usize,
) !ParsedSourceHeader {
    var file = try openFileAny(io, path, .{});
    defer file.close(io);
    const st = try file.stat(io);
    if (st.kind != .file) return error.InvalidSafetensors;
    if (st.size < 8 or st.size > std.math.maxInt(usize)) return error.InvalidSafetensors;
    const size: usize = @intCast(st.size);
    var len_buf: [8]u8 = undefined;
    if (try file.readPositionalAll(io, &len_buf, 0) != 8) return error.InvalidSafetensors;
    const header_len_u64 = std.mem.readInt(u64, &len_buf, .little);
    if (header_len_u64 > size - 8) return error.InvalidSafetensors;
    if (header_len_u64 > max_header_bytes) return error.HeaderTooLarge;
    const header_len: usize = @intCast(header_len_u64);
    const header_buf = try allocator.alloc(u8, header_len);
    errdefer allocator.free(header_buf);
    if (try file.readPositionalAll(io, header_buf, 8) != header_len) {
        return error.InvalidSafetensors;
    }
    var parsed = std.json.parseFromSlice(std.json.Value, allocator, header_buf, .{
        .duplicate_field_behavior = .@"error",
    }) catch |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return error.InvalidSafetensors,
    };
    errdefer parsed.deinit();
    if (parsed.value != .object) return error.InvalidSafetensors;
    return .{
        .allocator = allocator,
        .header_buf = header_buf,
        .parsed = parsed,
        .file_size = size,
        .payload_start = 8 + header_len,
        .header_bytes = 8 + header_len,
    };
}

const HeaderFieldOutcome = struct {
    skipped: bool,
    data_len: usize,
};

fn processHeaderEntry(
    a: std.mem.Allocator,
    name: []const u8,
    obj: std.json.ObjectMap,
    payload_len: usize,
    filter: NameFilter,
    shard_index: usize,
    payload_start: usize,
    fields: *std.ArrayList(SourceField),
) !HeaderFieldOutcome {
    const off_val = obj.get("data_offsets") orelse return error.InvalidSafetensors;
    const off_arr = switch (off_val) {
        .array => |arr| arr,
        else => return error.InvalidSafetensors,
    };
    if (off_arr.items.len != 2) return error.InvalidSafetensors;
    const start_i = switch (off_arr.items[0]) {
        .integer => |v| v,
        else => return error.InvalidSafetensors,
    };
    const end_i = switch (off_arr.items[1]) {
        .integer => |v| v,
        else => return error.InvalidSafetensors,
    };
    if (start_i < 0 or end_i < start_i) return error.InvalidSafetensors;
    const start: usize = std.math.cast(usize, start_i) orelse return error.InvalidSafetensors;
    const end: usize = std.math.cast(usize, end_i) orelse return error.InvalidSafetensors;
    if (end > payload_len) return error.InvalidSafetensors;
    const data_len = end - start;

    if (filter.excludes(name)) {
        return .{ .skipped = true, .data_len = data_len };
    }

    const dtype_val = obj.get("dtype") orelse return error.InvalidSafetensors;
    const dtype_raw = switch (dtype_val) {
        .string => |s| s,
        else => return error.InvalidSafetensors,
    };
    const dtype = sw.canonicalDType(dtype_raw) orelse return error.UnsupportedDType;

    const shape_val = obj.get("shape") orelse return error.InvalidSafetensors;
    const shape_arr = switch (shape_val) {
        .array => |arr| arr,
        else => return error.InvalidSafetensors,
    };
    const shape = try a.alloc(usize, shape_arr.items.len);
    var numel: usize = 1;
    for (shape_arr.items, 0..) |dim_v, i| {
        const dim_i = switch (dim_v) {
            .integer => |v| v,
            else => return error.InvalidSafetensors,
        };
        if (dim_i < 0) return error.InvalidSafetensors;
        const dim = std.math.cast(usize, dim_i) orelse return error.InvalidSafetensors;
        shape[i] = dim;
        numel = std.math.mul(usize, numel, dim) catch return error.InvalidTensorSize;
    }
    const expected = std.math.mul(usize, numel, sw.dtypeSize(dtype).?) catch
        return error.InvalidTensorSize;
    if (expected != data_len) return error.InvalidTensorSize;
    const abs_off = std.math.add(usize, payload_start, start) catch return error.InvalidSafetensors;
    try fields.append(a, .{
        .name = try a.dupe(u8, name),
        .dtype = try a.dupe(u8, dtype),
        .shape = shape,
        .shard_index = shard_index,
        .data_offset = @intCast(abs_off),
        .data_len = data_len,
    });
    return .{ .skipped = false, .data_len = data_len };
}

fn isSafeShardName(name: []const u8) bool {
    if (name.len == 0 or name[0] == '/' or std.mem.eql(u8, name, ".")) return false;
    if (!std.mem.endsWith(u8, name, ".safetensors")) return false;
    var it = std.mem.splitScalar(u8, name, '/');
    while (it.next()) |comp| {
        if (std.mem.eql(u8, comp, "..")) return false;
    }
    return true;
}

const ShardBuild = struct {
    name: []const u8,
    path: []const u8,
    names: std.ArrayList([]const u8) = .empty,
};

pub const SourceReader = struct {
    allocator: std.mem.Allocator,
    io: std.Io,
    arena: std.heap.ArenaAllocator,
    root: []const u8,
    shards: []SourceShard,
    fields: []SourceField,
    ordered_names: []const []const u8,
    name_map: std.StringHashMapUnmanaged(usize),
    filter: NameFilter,
    stats: SourceStats,

    pub fn open(
        allocator: std.mem.Allocator,
        io: std.Io,
        path: []const u8,
        options: OpenOptions,
    ) !SourceReader {
        var arena = std.heap.ArenaAllocator.init(allocator);
        errdefer arena.deinit();
        const a = arena.allocator();
        const root = try a.dupe(u8, path);
        const is_dir = try pathIsDir(io, path);
        if (is_dir) {
            return try openDirectory(allocator, io, &arena, root, options);
        }
        return try openSingleFile(allocator, io, &arena, root, options);
    }

    fn finish(
        allocator: std.mem.Allocator,
        io: std.Io,
        arena: *std.heap.ArenaAllocator,
        root: []const u8,
        filter: NameFilter,
        shards: []SourceShard,
        fields: []SourceField,
        stats: SourceStats,
    ) !SourceReader {
        const a = arena.allocator();
        var name_map: std.StringHashMapUnmanaged(usize) = .empty;
        errdefer name_map.deinit(a);
        const ordered_names = try a.alloc([]const u8, fields.len);
        for (fields, 0..) |field, i| {
            if (name_map.contains(field.name)) return error.DuplicateTensor;
            try name_map.put(a, field.name, i);
            ordered_names[i] = field.name;
        }
        std.mem.sort([]const u8, ordered_names, {}, struct {
            fn lt(_: void, lhs: []const u8, rhs: []const u8) bool {
                return std.mem.order(u8, lhs, rhs) == .lt;
            }
        }.lt);
        return .{
            .allocator = allocator,
            .io = io,
            .arena = arena.*,
            .root = root,
            .shards = shards,
            .fields = fields,
            .ordered_names = ordered_names,
            .name_map = name_map,
            .filter = filter,
            .stats = stats,
        };
    }

    fn openSingleFile(
        allocator: std.mem.Allocator,
        io: std.Io,
        arena: *std.heap.ArenaAllocator,
        root: []const u8,
        options: OpenOptions,
    ) !SourceReader {
        const a = arena.allocator();
        var stats = SourceStats{};
        var hdr = try openShardHeader(allocator, io, root, options.max_header_bytes);
        defer hdr.deinit();
        stats.shards_seen = 1;
        stats.shards_opened = 1;
        stats.header_bytes_read = @intCast(hdr.header_bytes);
        stats.source_total_bytes = @intCast(hdr.file_size);
        const payload_len = hdr.file_size - hdr.payload_start;

        const shards = try a.alloc(SourceShard, 1);
        const base_name = std.fs.path.basename(root);
        shards[0] = .{
            .name = try a.dupe(u8, if (base_name.len > 0) base_name else "model.safetensors"),
            .path = root,
            .file_size = hdr.file_size,
            .payload_start = hdr.payload_start,
            .skipped = false,
            .header_parsed = true,
        };

        var field_list: std.ArrayList(SourceField) = .empty;
        const obj = switch (hdr.parsed.value) {
            .object => |o| o,
            else => return error.InvalidSafetensors,
        };
        var it = obj.iterator();
        while (it.next()) |entry| {
            const name = entry.key_ptr.*;
            if (std.mem.eql(u8, name, "__metadata__")) continue;
            const field_obj = switch (entry.value_ptr.*) {
                .object => |o| o,
                else => return error.InvalidSafetensors,
            };
            const outcome = try processHeaderEntry(
                a,
                name,
                field_obj,
                payload_len,
                options.filter,
                0,
                hdr.payload_start,
                &field_list,
            );
            if (outcome.skipped) {
                stats.skipped_tensors += 1;
                stats.skipped_bytes = std.math.add(u64, stats.skipped_bytes, @intCast(outcome.data_len)) catch
                    return error.TotalSizeOverflow;
            }
        }
        const fields = try field_list.toOwnedSlice(a);
        if (options.sort_fields) {
            std.mem.sort(SourceField, fields, {}, struct {
                fn lt(_: void, lhs: SourceField, rhs: SourceField) bool {
                    return std.mem.order(u8, lhs.name, rhs.name) == .lt;
                }
            }.lt);
        }
        return try SourceReader.finish(allocator, io, arena, root, options.filter, shards, fields, stats);
    }

    fn fileExists(io: std.Io, path: []const u8) !bool {
        var file = openFileAny(io, path, .{}) catch |err| switch (err) {
            error.FileNotFound, error.NotDir, error.IsDir => return false,
            else => return err,
        };
        file.close(io);
        return true;
    }

    fn openDirectory(
        allocator: std.mem.Allocator,
        io: std.Io,
        arena: *std.heap.ArenaAllocator,
        root: []const u8,
        options: OpenOptions,
    ) !SourceReader {
        const a = arena.allocator();
        const model_index_path = try std.fs.path.join(a, &.{ root, INDEX_FILE_NAME });
        const consolidated_index_path = try std.fs.path.join(a, &.{ root, CONSOLIDATED_INDEX_FILE_NAME });
        const index_path: ?[]const u8 = if (try fileExists(io, model_index_path))
            model_index_path
        else if (try fileExists(io, consolidated_index_path))
            consolidated_index_path
        else
            null;
        if (index_path == null) {
            const single_names = [_][]const u8{ "model.safetensors", "consolidated.safetensors" };
            for (single_names) |single_name| {
                const single_path = try std.fs.path.join(a, &.{ root, single_name });
                if (try fileExists(io, single_path)) {
                    return try openSingleFile(allocator, io, arena, single_path, options);
                }
            }
            return error.ModelNotFound;
        }
        const resolved_index_path = index_path.?;

        var stats = SourceStats{};
        const idx_bytes = try readWholeFileAlloc(allocator, io, resolved_index_path, 256 * 1024 * 1024);
        defer allocator.free(idx_bytes);
        stats.index_bytes_read = @intCast(idx_bytes.len);
        var parsed_idx = std.json.parseFromSlice(std.json.Value, allocator, idx_bytes, .{
            .duplicate_field_behavior = .@"error",
        }) catch |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            else => return error.InvalidModelConfig,
        };
        defer parsed_idx.deinit();
        const idx_obj = switch (parsed_idx.value) {
            .object => |o| o,
            else => return error.InvalidModelConfig,
        };
        const wm_val = idx_obj.get("weight_map") orelse return error.InvalidModelConfig;
        const wm = switch (wm_val) {
            .object => |o| o,
            else => return error.InvalidModelConfig,
        };
        if (wm.count() == 0) return error.InvalidModelConfig;

        var shard_builds: std.ArrayList(ShardBuild) = .empty;
        var name_to_shard: std.StringHashMapUnmanaged([]const u8) = .empty;
        var shard_index_map: std.StringHashMapUnmanaged(usize) = .empty;
        var wit = wm.iterator();
        while (wit.next()) |entry| {
            const name = entry.key_ptr.*;
            if (name.len == 0) return error.InvalidModelConfig;
            const shard_raw = switch (entry.value_ptr.*) {
                .string => |s| s,
                else => return error.InvalidModelConfig,
            };
            if (!isSafeShardName(shard_raw)) return error.InvalidModelConfig;
            const name_a = try a.dupe(u8, name);
            const shard_name_a = try a.dupe(u8, shard_raw);
            const sidx = if (shard_index_map.get(shard_raw)) |si|
                si
            else blk: {
                const si = shard_builds.items.len;
                const spath = try std.fs.path.join(a, &.{ root, shard_name_a });
                try shard_builds.append(a, .{
                    .name = shard_name_a,
                    .path = spath,
                });
                try shard_index_map.put(a, shard_name_a, si);
                break :blk si;
            };
            try shard_builds.items[sidx].names.append(a, name_a);
            if (name_to_shard.contains(name_a)) return error.DuplicateTensor;
            try name_to_shard.put(a, name_a, shard_name_a);
        }
        std.mem.sort(ShardBuild, shard_builds.items, {}, struct {
            fn lt(_: void, lhs: ShardBuild, rhs: ShardBuild) bool {
                return std.mem.order(u8, lhs.name, rhs.name) == .lt;
            }
        }.lt);

        const shards = try a.alloc(SourceShard, shard_builds.items.len);
        var field_list: std.ArrayList(SourceField) = .empty;
        for (shard_builds.items, 0..) |build, shard_index| {
            stats.shards_seen += 1;
            var all_excluded = true;
            for (build.names.items) |name| {
                if (!options.filter.excludes(name)) {
                    all_excluded = false;
                    break;
                }
            }
            if (all_excluded) {
                const size: usize = fileSize(io, build.path) catch |err| switch (err) {
                    error.FileNotFound => 0,
                    else => return err,
                };
                shards[shard_index] = .{
                    .name = build.name,
                    .path = build.path,
                    .file_size = size,
                    .skipped = true,
                    .header_parsed = false,
                };
                stats.shards_skipped += 1;
                stats.skipped_tensors += build.names.items.len;
                stats.source_total_bytes = std.math.add(u64, stats.source_total_bytes, @intCast(size)) catch
                    return error.TotalSizeOverflow;
                stats.skipped_bytes = std.math.add(u64, stats.skipped_bytes, @intCast(size)) catch
                    return error.TotalSizeOverflow;
                continue;
            }

            var hdr = try openShardHeader(allocator, io, build.path, options.max_header_bytes);
            defer hdr.deinit();
            stats.shards_opened += 1;
            stats.header_bytes_read = std.math.add(u64, stats.header_bytes_read, @intCast(hdr.header_bytes)) catch
                return error.TotalSizeOverflow;
            stats.source_total_bytes = std.math.add(u64, stats.source_total_bytes, @intCast(hdr.file_size)) catch
                return error.TotalSizeOverflow;
            shards[shard_index] = .{
                .name = build.name,
                .path = build.path,
                .file_size = hdr.file_size,
                .payload_start = hdr.payload_start,
                .skipped = false,
                .header_parsed = true,
            };
            const payload_len = hdr.file_size - hdr.payload_start;
            const obj = switch (hdr.parsed.value) {
                .object => |o| o,
                else => return error.InvalidSafetensors,
            };
            var header_count: usize = 0;
            var it = obj.iterator();
            while (it.next()) |entry| {
                const name = entry.key_ptr.*;
                if (std.mem.eql(u8, name, "__metadata__")) continue;
                const indexed_shard = name_to_shard.get(name) orelse return error.IndexShardMismatch;
                if (!std.mem.eql(u8, indexed_shard, build.name)) return error.IndexShardMismatch;
                header_count += 1;
                const field_obj = switch (entry.value_ptr.*) {
                    .object => |o| o,
                    else => return error.InvalidSafetensors,
                };
                const outcome = try processHeaderEntry(
                    a,
                    name,
                    field_obj,
                    payload_len,
                    options.filter,
                    shard_index,
                    hdr.payload_start,
                    &field_list,
                );
                if (outcome.skipped) {
                    stats.skipped_tensors += 1;
                    stats.skipped_bytes = std.math.add(u64, stats.skipped_bytes, @intCast(outcome.data_len)) catch
                        return error.TotalSizeOverflow;
                }
            }
            if (header_count != build.names.items.len) return error.IndexShardMismatch;
        }
        const fields = try field_list.toOwnedSlice(a);
        if (options.sort_fields) {
            std.mem.sort(SourceField, fields, {}, struct {
                fn lt(_: void, lhs: SourceField, rhs: SourceField) bool {
                    return std.mem.order(u8, lhs.name, rhs.name) == .lt;
                }
            }.lt);
        }
        return try SourceReader.finish(allocator, io, arena, root, options.filter, shards, fields, stats);
    }

    pub fn deinit(self: *SourceReader) void {
        for (self.shards) |*shard| {
            if (shard.file) |file| file.close(self.io);
        }
        self.arena.deinit();
        self.* = undefined;
    }

    pub fn count(self: *const SourceReader) usize {
        return self.fields.len;
    }

    pub fn names(self: *const SourceReader) []const []const u8 {
        return self.ordered_names;
    }

    pub fn getField(self: *const SourceReader, name: []const u8) ?*const SourceField {
        const idx = self.name_map.get(name) orelse return null;
        return &self.fields[idx];
    }

    pub fn readField(self: *SourceReader, out_allocator: std.mem.Allocator, field: *const SourceField) ![]u8 {
        if (field.shard_index >= self.shards.len) return error.InvalidTensorSlice;
        const buf = try out_allocator.alloc(u8, field.data_len);
        errdefer out_allocator.free(buf);
        if (field.data_len == 0) return buf;
        const shard = &self.shards[field.shard_index];
        if (shard.skipped) return error.TensorExcluded;
        if (shard.file == null) {
            shard.file = try openFileAny(self.io, shard.path, .{});
        }
        // Chunk reads to <= 64 MiB so >2 GiB tensors (e.g. BF16 embed_tokens / lm_head) never hit Darwin EINVAL.
        const max_chunk: usize = 64 * 1024 * 1024;
        var done: usize = 0;
        while (done < field.data_len) {
            const take: usize = @min(max_chunk, field.data_len - done);
            const n = try shard.file.?.readPositionalAll(self.io, buf[done..][0..take], field.data_offset + done);
            if (n != take) return error.TruncatedSafetensors;
            done += n;
        }
        const n = done;
        self.stats.payload_reads += 1;
        self.stats.payload_bytes_read = std.math.add(u64, self.stats.payload_bytes_read, @intCast(n)) catch
            return error.TotalSizeOverflow;
        return buf;
    }

    pub fn readByName(self: *SourceReader, out_allocator: std.mem.Allocator, name: []const u8) ![]u8 {
        const field = self.getField(name) orelse {
            if (self.filter.excludes(name)) return error.TensorExcluded;
            return error.TensorNotFound;
        };
        return try self.readField(out_allocator, field);
    }
};

fn writeTestFile(io: std.Io, path: []const u8, bytes: []const u8) !void {
    const file = if (std.fs.path.isAbsolute(path))
        try std.Io.Dir.createFileAbsolute(io, path, .{})
    else
        try std.Io.Dir.cwd().createFile(io, path, .{});
    defer file.close(io);
    try file.writeStreamingAll(io, bytes);
}

fn testExcludesEngram(_: ?*const anyopaque, name: []const u8) bool {
    return std.mem.indexOf(u8, name, "engram") != null;
}

test "SourceReader skips excluded shard without reading its payload" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", alloc);
    defer alloc.free(root);
    const model_dir = try std.fs.path.join(alloc, &.{ root, "model" });
    defer alloc.free(model_dir);
    try std.Io.Dir.cwd().createDirPath(io, model_dir);

    var arena = std.heap.ArenaAllocator.init(alloc);
    defer arena.deinit();
    const a = arena.allocator();
    const body_shape = [_]usize{ 16, 128 };
    const body_data = try a.alloc(u8, 16 * 128 * 4);
    @memset(body_data, 0);
    const engram_shape = [_]usize{ 128, 512 };
    const engram_data = try a.alloc(u8, 128 * 512);
    @memset(engram_data, 0);

    const shard1_name = "model-00001-of-00002.safetensors";
    const shard2_name = "model-00002-of-00002.safetensors";
    const shard1_path = try std.fs.path.join(a, &.{ model_dir, shard1_name });
    const shard2_path = try std.fs.path.join(a, &.{ model_dir, shard2_name });
    try sw.write(alloc, io, shard1_path, &.{.{
        .name = "model.layers.0.self_attn.q_proj.weight",
        .dtype = "F32",
        .shape = &body_shape,
        .data = body_data,
    }});
    try sw.write(alloc, io, shard2_path, &.{.{
        .name = "model.layers.0.engram.embed.weight",
        .dtype = "F8_E4M3",
        .shape = &engram_shape,
        .data = engram_data,
    }});
    const index_path = try std.fs.path.join(a, &.{ model_dir, INDEX_FILE_NAME });
    const index_json = try std.fmt.allocPrint(
        alloc,
        "{{\"metadata\":{{\"total_size\":{d}}},\"weight_map\":{{\"model.layers.0.self_attn.q_proj.weight\":\"{s}\",\"model.layers.0.engram.embed.weight\":\"{s}\"}}}}",
        .{ body_data.len + engram_data.len, shard1_name, shard2_name },
    );
    defer alloc.free(index_json);
    try writeTestFile(io, index_path, index_json);

    var reader = try SourceReader.open(alloc, io, model_dir, .{
        .filter = .{ .is_excluded = &testExcludesEngram },
    });
    defer reader.deinit();
    try std.testing.expectEqual(@as(usize, 1), reader.count());
    try std.testing.expect(reader.getField("model.layers.0.self_attn.q_proj.weight") != null);
    try std.testing.expect(reader.getField("model.layers.0.engram.embed.weight") == null);
    try std.testing.expectEqual(@as(usize, 1), reader.stats.shards_opened);
    try std.testing.expectEqual(@as(usize, 1), reader.stats.shards_skipped);
    try std.testing.expectEqual(@as(usize, 1), reader.stats.skipped_tensors);
    try std.testing.expectEqual(@as(u64, 0), reader.stats.payload_bytes_read);
    try std.testing.expect(reader.stats.skipped_bytes >= engram_data.len);

    const body = try reader.readByName(alloc, "model.layers.0.self_attn.q_proj.weight");
    defer alloc.free(body);
    try std.testing.expectEqual(body_data.len, body.len);
    try std.testing.expectEqual(@as(u64, body_data.len), reader.stats.payload_bytes_read);
    try std.testing.expectError(error.TensorExcluded, reader.readByName(alloc, "model.layers.0.engram.embed.weight"));
    try std.testing.expectEqual(@as(u64, body_data.len), reader.stats.payload_bytes_read);
}

test "SourceReader skips excluded fields in a mixed shard" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", alloc);
    defer alloc.free(root);
    const path = try std.fs.path.join(alloc, &.{ root, "mixed.safetensors" });
    defer alloc.free(path);

    var arena = std.heap.ArenaAllocator.init(alloc);
    defer arena.deinit();
    const a = arena.allocator();
    const body_shape = [_]usize{ 16, 128 };
    const body_data = try a.alloc(u8, 16 * 128 * 4);
    @memset(body_data, 0);
    const engram_shape = [_]usize{ 64, 256 };
    const engram_data = try a.alloc(u8, 64 * 256);
    @memset(engram_data, 0);
    try sw.write(alloc, io, path, &.{
        .{ .name = "model.layers.0.self_attn.q_proj.weight", .dtype = "F32", .shape = &body_shape, .data = body_data },
        .{ .name = "model.layers.0.engram.embed.weight", .dtype = "F8_E4M3", .shape = &engram_shape, .data = engram_data },
    });

    var reader = try SourceReader.open(alloc, io, path, .{
        .filter = .{ .is_excluded = &testExcludesEngram },
    });
    defer reader.deinit();
    try std.testing.expectEqual(@as(usize, 1), reader.count());
    try std.testing.expectEqual(@as(usize, 1), reader.stats.skipped_tensors);
    try std.testing.expectEqual(@as(u64, engram_data.len), reader.stats.skipped_bytes);
    try std.testing.expectEqual(@as(u64, 0), reader.stats.payload_bytes_read);
    const body = try reader.readByName(alloc, "model.layers.0.self_attn.q_proj.weight");
    defer alloc.free(body);
    try std.testing.expectEqual(@as(u64, body_data.len), reader.stats.payload_bytes_read);
    try std.testing.expectError(error.TensorExcluded, reader.readByName(alloc, "model.layers.0.engram.embed.weight"));
}

test "SourceReader discovers consolidated.safetensors.index.json and consolidated.safetensors with priority" {
    const alloc = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const root = try tmp.dir.realPathFileAlloc(io, ".", alloc);
    defer alloc.free(root);

    var arena = std.heap.ArenaAllocator.init(alloc);
    defer arena.deinit();
    const a = arena.allocator();

    const shape = [_]usize{ 2, 4 };
    const data_a = try a.alloc(u8, 2 * 4 * 4);
    @memset(data_a, 1);
    const data_b = try a.alloc(u8, 2 * 4 * 4);
    @memset(data_b, 2);

    // 1. Directory with consolidated.safetensors only.
    const single_dir = try std.fs.path.join(a, &.{ root, "single_consolidated" });
    try std.Io.Dir.cwd().createDirPath(io, single_dir);
    const single_path = try std.fs.path.join(a, &.{ single_dir, "consolidated.safetensors" });
    try sw.write(alloc, io, single_path, &.{.{
        .name = "tok_embeddings.weight",
        .dtype = "F32",
        .shape = &shape,
        .data = data_a,
    }});
    {
        var r = try SourceReader.open(alloc, io, single_dir, .{});
        defer r.deinit();
        try std.testing.expectEqual(@as(usize, 1), r.count());
        try std.testing.expect(r.getField("tok_embeddings.weight") != null);
        try std.testing.expectEqualStrings("consolidated.safetensors", r.shards[0].name);
    }

    // 2. Directory with consolidated.safetensors.index.json (takes precedence over single files).
    const idx_dir = try std.fs.path.join(a, &.{ root, "indexed_consolidated" });
    try std.Io.Dir.cwd().createDirPath(io, idx_dir);
    const shard_name = "consolidated-00001-of-00001.safetensors";
    const shard_path = try std.fs.path.join(a, &.{ idx_dir, shard_name });
    try sw.write(alloc, io, shard_path, &.{.{
        .name = "layers.0.attention.wq.weight",
        .dtype = "F32",
        .shape = &shape,
        .data = data_a,
    }});
    // Also place a stale model.safetensors to verify consolidated index wins over single model.safetensors.
    const stale_model = try std.fs.path.join(a, &.{ idx_dir, "model.safetensors" });
    try sw.write(alloc, io, stale_model, &.{.{
        .name = "stale.weight",
        .dtype = "F32",
        .shape = &shape,
        .data = data_b,
    }});
    const idx_path = try std.fs.path.join(a, &.{ idx_dir, CONSOLIDATED_INDEX_FILE_NAME });
    const idx_json = try std.fmt.allocPrint(
        a,
        "{{\"metadata\":{{\"total_size\":{d}}},\"weight_map\":{{\"layers.0.attention.wq.weight\":\"{s}\"}}}}",
        .{ data_a.len, shard_name },
    );
    try writeTestFile(io, idx_path, idx_json);
    {
        var r = try SourceReader.open(alloc, io, idx_dir, .{});
        defer r.deinit();
        try std.testing.expectEqual(@as(usize, 1), r.count());
        try std.testing.expect(r.getField("layers.0.attention.wq.weight") != null);
        try std.testing.expect(r.getField("stale.weight") == null);
    }

    // 3. Adding model.safetensors.index.json takes precedence over consolidated.safetensors.index.json.
    const m_shard_name = "model-00001-of-00001.safetensors";
    const m_shard_path = try std.fs.path.join(a, &.{ idx_dir, m_shard_name });
    try sw.write(alloc, io, m_shard_path, &.{.{
        .name = "model.preferred.weight",
        .dtype = "F32",
        .shape = &shape,
        .data = data_b,
    }});
    const m_idx_path = try std.fs.path.join(a, &.{ idx_dir, INDEX_FILE_NAME });
    const m_idx_json = try std.fmt.allocPrint(
        a,
        "{{\"metadata\":{{\"total_size\":{d}}},\"weight_map\":{{\"model.preferred.weight\":\"{s}\"}}}}",
        .{ data_b.len, m_shard_name },
    );
    try writeTestFile(io, m_idx_path, m_idx_json);
    {
        var r = try SourceReader.open(alloc, io, idx_dir, .{});
        defer r.deinit();
        try std.testing.expectEqual(@as(usize, 1), r.count());
        try std.testing.expect(r.getField("model.preferred.weight") != null);
    }
}
