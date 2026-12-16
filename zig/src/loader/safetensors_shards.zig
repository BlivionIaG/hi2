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
