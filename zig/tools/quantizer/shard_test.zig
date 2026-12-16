// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the hix2 project
const std = @import("std");
const shards = @import("safetensors_shards");
const Field = shards.Field;

const Allocator = std.mem.Allocator;

const ParsedShard = struct {
    allocator: Allocator,
    raw: []u8,
    header_len: usize,
    parsed: std.json.Parsed(std.json.Value),

    fn deinit(self: *ParsedShard) void {
        self.parsed.deinit();
        self.allocator.free(self.raw);
        self.* = undefined;
    }

    fn tensors(self: *const ParsedShard) std.json.ObjectMap {
        return self.parsed.value.object;
    }

    fn payload(self: *const ParsedShard) []const u8 {
        return self.raw[8 + self.header_len ..];
    }
};

fn tmpDirPath(tmp: *std.testing.TmpDir, buf: []u8) ![]const u8 {
    const len = try tmp.dir.realPath(std.testing.io, buf);
    return buf[0..len];
}

fn readFile(allocator: Allocator, tmp: *std.testing.TmpDir, name: []const u8) ![]u8 {
    return tmp.dir.readFileAlloc(std.testing.io, name, allocator, .limited(4 * 1024 * 1024));
}

fn parseShard(allocator: Allocator, tmp: *std.testing.TmpDir, name: []const u8) !ParsedShard {
    const raw = try readFile(allocator, tmp, name);
    errdefer allocator.free(raw);
    if (raw.len < 8) return error.InvalidSafetensors;
    const header_len_u64 = std.mem.readInt(u64, raw[0..8], .little);
    if (header_len_u64 > raw.len - 8) return error.InvalidSafetensors;
    const header_len: usize = @intCast(header_len_u64);
    const parsed = try std.json.parseFromSlice(
        std.json.Value,
        allocator,
        raw[8 .. 8 + header_len],
        .{},
    );
    return .{
        .allocator = allocator,
        .raw = raw,
        .header_len = header_len,
        .parsed = parsed,
    };
}

fn expectTensorHeader(
    shard: *const ParsedShard,
    name: []const u8,
    dtype: []const u8,
    want_shape: []const usize,
    want_start: usize,
    want_end: usize,
) !void {
    const value = shard.tensors().get(name) orelse return error.TestUnexpectedResult;
    const obj = value.object;
    try std.testing.expectEqualStrings(dtype, obj.get("dtype").?.string);
    const shape = obj.get("shape").?.array.items;
    try std.testing.expectEqual(want_shape.len, shape.len);
    for (want_shape, shape) |want, got| {
        try std.testing.expectEqual(@as(i64, @intCast(want)), got.integer);
    }
    const offsets = obj.get("data_offsets").?.array.items;
    try std.testing.expectEqual(@as(usize, 2), offsets.len);
    try std.testing.expectEqual(@as(i64, @intCast(want_start)), offsets[0].integer);
    try std.testing.expectEqual(@as(i64, @intCast(want_end)), offsets[1].integer);
}

fn listFileNames(allocator: Allocator, tmp: *std.testing.TmpDir) ![][]u8 {
    var names = std.ArrayList([]u8).empty;
    errdefer {
        for (names.items) |n| allocator.free(n);
        names.deinit(allocator);
    }
    var it = tmp.dir.iterate();
    while (try it.next(std.testing.io)) |entry| {
        if (entry.kind != .file) continue;
        try names.append(allocator, try allocator.dupe(u8, entry.name));
    }
    std.mem.sort([]u8, names.items, {}, struct {
        fn lessThan(_: void, a: []u8, b: []u8) bool {
            return std.mem.lessThan(u8, a, b);
        }
    }.lessThan);
    return try names.toOwnedSlice(allocator);
}

fn freeNames(allocator: Allocator, names: [][]u8) void {
    for (names) |n| allocator.free(n);
    allocator.free(names);
}

test "tensor larger than shard budget fails without splitting" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();

    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const out_dir = try tmpDirPath(&tmp, &path_buf);

    const small_data = [_]u8{ 1, 2, 3, 4 };
    var big_data: [16]u8 = undefined;
    for (&big_data, 0..) |*b, i| b.* = @intCast(i);

    const fields = [_]Field{
        .{ .name = "small", .dtype = "F32", .shape = &.{1}, .data = &small_data },
        .{ .name = "large", .dtype = "F32", .shape = &.{4}, .data = &big_data },
    };

    try std.testing.expectError(
        error.TensorExceedsShardBudget,
        shards.planShards(allocator, &fields, 12),
    );
    try std.testing.expectError(
        error.TensorExceedsShardBudget,
        shards.writeShards(allocator, std.testing.io, out_dir, &fields, 12),
    );

    var it = tmp.dir.iterate();
    try std.testing.expect((try it.next(std.testing.io)) == null);
}

test "multiple tensors pack into shards within budget" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const out_dir = try tmpDirPath(&tmp, &path_buf);

    const data_a = [_]u8{ 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08 };
    const data_b = [_]u8{ 0x11, 0x12, 0x13, 0x14 };
    const data_c = [_]u8{ 0x21, 0x22, 0x23, 0x24, 0x25, 0x26, 0x27, 0x28 };
    const data_d = [_]u8{ 0x31, 0x32, 0x33, 0x34 };

    const fields = [_]Field{
        .{ .name = "a", .dtype = "F32", .shape = &.{2}, .data = &data_a },
        .{ .name = "b", .dtype = "F32", .shape = &.{1}, .data = &data_b },
        .{ .name = "c", .dtype = "F32", .shape = &.{2}, .data = &data_c },
        .{ .name = "d", .dtype = "F32", .shape = &.{1}, .data = &data_d },
    };

    var plan = try shards.writeShards(allocator, std.testing.io, out_dir, &fields, 12);
    defer plan.deinit();

    try std.testing.expectEqual(@as(usize, 2), plan.shardCount());
    try std.testing.expectEqual(@as(u64, 24), plan.total_bytes);
    try std.testing.expectEqual(@as(usize, 0), plan.shards[0].field_start);
    try std.testing.expectEqual(@as(usize, 2), plan.shards[0].field_end);
    try std.testing.expectEqual(@as(u64, 12), plan.shards[0].payload_bytes);
    try std.testing.expectEqual(@as(usize, 2), plan.shards[1].field_start);
    try std.testing.expectEqual(@as(usize, 4), plan.shards[1].field_end);
    try std.testing.expectEqual(@as(u64, 12), plan.shards[1].payload_bytes);

    const index_raw = try readFile(allocator, &tmp, shards.INDEX_FILE_NAME);
    defer allocator.free(index_raw);
    var index_parsed = try std.json.parseFromSlice(std.json.Value, allocator, index_raw, .{});
    defer index_parsed.deinit();
    const root = index_parsed.value.object;
    const metadata = root.get("metadata").?.object;
    try std.testing.expectEqual(@as(i64, 24), metadata.get("total_size").?.integer);
    const weight_map = root.get("weight_map").?.object;
    try std.testing.expectEqual(@as(usize, 4), weight_map.count());
    try std.testing.expectEqualStrings("model-00001-of-00002.safetensors", weight_map.get("a").?.string);
    try std.testing.expectEqualStrings("model-00001-of-00002.safetensors", weight_map.get("b").?.string);
    try std.testing.expectEqualStrings("model-00002-of-00002.safetensors", weight_map.get("c").?.string);
    try std.testing.expectEqualStrings("model-00002-of-00002.safetensors", weight_map.get("d").?.string);

    var shard1 = try parseShard(allocator, &tmp, "model-00001-of-00002.safetensors");
    defer shard1.deinit();
    try std.testing.expectEqual(@as(usize, 2), shard1.tensors().count());
    try expectTensorHeader(&shard1, "a", "F32", &.{2}, 0, 8);
    try expectTensorHeader(&shard1, "b", "F32", &.{1}, 8, 12);
    try std.testing.expectEqual(@as(usize, 12), shard1.payload().len);
    try std.testing.expectEqualSlices(u8, &data_a, shard1.payload()[0..8]);
    try std.testing.expectEqualSlices(u8, &data_b, shard1.payload()[8..12]);

    var shard2 = try parseShard(allocator, &tmp, "model-00002-of-00002.safetensors");
    defer shard2.deinit();
    try std.testing.expectEqual(@as(usize, 2), shard2.tensors().count());
    try expectTensorHeader(&shard2, "c", "F32", &.{2}, 0, 8);
    try expectTensorHeader(&shard2, "d", "F32", &.{1}, 8, 12);
    try std.testing.expectEqual(@as(usize, 12), shard2.payload().len);
    try std.testing.expectEqualSlices(u8, &data_c, shard2.payload()[0..8]);
    try std.testing.expectEqualSlices(u8, &data_d, shard2.payload()[8..12]);
}

const expected_index =
    "{\"metadata\":{\"total_size\":16},\"weight_map\":{" ++
    "\"layer.0.weight\":\"model-00001-of-00002.safetensors\"," ++
    "\"layer.1.weight\":\"model-00002-of-00002.safetensors\"," ++
    "\"layer.2.weight\":\"model-00002-of-00002.safetensors\"}}";

test "output names and shard order are deterministic" {
    const allocator = std.testing.allocator;
    const data_0 = [_]u8{ 1, 2, 3, 4, 5, 6, 7, 8 };
    const data_1 = [_]u8{ 9, 10, 11, 12 };
    const data_2 = [_]u8{ 13, 14, 15, 16 };
    const fields = [_]Field{
        .{ .name = "layer.0.weight", .dtype = "F32", .shape = &.{2}, .data = &data_0 },
        .{ .name = "layer.1.weight", .dtype = "F32", .shape = &.{1}, .data = &data_1 },
        .{ .name = "layer.2.weight", .dtype = "F32", .shape = &.{1}, .data = &data_2 },
    };

    var tmp_a = std.testing.tmpDir(.{ .iterate = true });
    defer tmp_a.cleanup();
    var tmp_b = std.testing.tmpDir(.{ .iterate = true });
    defer tmp_b.cleanup();

    var path_buf_a: [std.fs.max_path_bytes]u8 = undefined;
    const out_a = try tmpDirPath(&tmp_a, &path_buf_a);
    var path_buf_b: [std.fs.max_path_bytes]u8 = undefined;
    const out_b = try tmpDirPath(&tmp_b, &path_buf_b);

    var plan_a = try shards.writeShards(allocator, std.testing.io, out_a, &fields, 8);
    defer plan_a.deinit();
    var plan_b = try shards.writeShards(allocator, std.testing.io, out_b, &fields, 8);
    defer plan_b.deinit();

    try std.testing.expectEqual(@as(usize, 2), plan_a.shardCount());
    try std.testing.expectEqual(@as(usize, plan_a.shardCount()), plan_b.shardCount());
    for (plan_a.shards, plan_b.shards) |a, b| {
        try std.testing.expectEqual(a.field_start, b.field_start);
        try std.testing.expectEqual(a.field_end, b.field_end);
        try std.testing.expectEqual(a.payload_bytes, b.payload_bytes);
    }

    const expected_names = [_][]const u8{
        "model-00001-of-00002.safetensors",
        "model-00002-of-00002.safetensors",
        "model.safetensors.index.json",
    };

    const names_a = try listFileNames(allocator, &tmp_a);
    defer freeNames(allocator, names_a);
    const names_b = try listFileNames(allocator, &tmp_b);
    defer freeNames(allocator, names_b);
    try std.testing.expectEqual(expected_names.len, names_a.len);
    try std.testing.expectEqual(expected_names.len, names_b.len);
    for (expected_names, names_a, names_b) |want, got_a, got_b| {
        try std.testing.expectEqualStrings(want, got_a);
        try std.testing.expectEqualStrings(want, got_b);
    }

    const index_a = try readFile(allocator, &tmp_a, shards.INDEX_FILE_NAME);
    defer allocator.free(index_a);
    const index_b = try readFile(allocator, &tmp_b, shards.INDEX_FILE_NAME);
    defer allocator.free(index_b);
    try std.testing.expectEqualStrings(expected_index, index_a);
    try std.testing.expectEqualStrings(index_a, index_b);

    for (expected_names[0..2]) |name| {
        const bytes_a = try readFile(allocator, &tmp_a, name);
        defer allocator.free(bytes_a);
        const bytes_b = try readFile(allocator, &tmp_b, name);
        defer allocator.free(bytes_b);
        try std.testing.expectEqualStrings(bytes_a, bytes_b);
    }
}
