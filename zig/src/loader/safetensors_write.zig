// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the hix2 project
//! Minimal safetensors writer for one quantized tensor container.
//! Supports the dtypes emitted by the v6.2 slim writer and HI4 (including
//! 1-byte F8_E4M3 group scales and F8_E8M0 MX block scales); the hix2 loader
//! reads this file through its normal reader.

const std = @import("std");

pub const Field = struct {
    name: []const u8,
    dtype: []const u8,
    shape: []const usize,
    data: []const u8,
};

pub const MetadataEntry = struct {
    key: []const u8,
    value: []const u8,
};

pub fn write(
    allocator: std.mem.Allocator,
    io: std.Io,
    path: []const u8,
    fields: []const Field,
) !void {
    return writeWithMetadata(allocator, io, path, fields, &.{});
}

pub fn writeWithMetadata(
    allocator: std.mem.Allocator,
    io: std.Io,
    path: []const u8,
    fields: []const Field,
    metadata: []const MetadataEntry,
) !void {
    var header = std.Io.Writer.Allocating.init(allocator);
    defer header.deinit();
    var jw: std.json.Stringify = .{
        .writer = &header.writer,
        .options = .{},
    };
    try jw.beginObject();
    if (metadata.len != 0) {
        try jw.objectField("__metadata__");
        try jw.beginObject();
        for (metadata) |entry| {
            try jw.objectField(entry.key);
            try jw.write(entry.value);
        }
        try jw.endObject();
    }
    var off: usize = 0;
    for (fields) |field| {
        const elem_size = dtypeSize(field.dtype) orelse return error.UnsupportedDType;
        var n_elem: usize = 1;
        for (field.shape) |d| {
            n_elem = std.math.mul(usize, n_elem, d) catch return error.InvalidFieldSize;
        }
        const expected = std.math.mul(usize, n_elem, elem_size) catch return error.InvalidFieldSize;
        if (expected != field.data.len) return error.InvalidFieldSize;
        const end = std.math.add(usize, off, field.data.len) catch return error.InvalidFieldSize;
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
        try jw.write(off);
        try jw.write(end);
        try jw.endArray();
        try jw.endObject();
        off = end;
    }
    try jw.endObject();

    const header_bytes = header.written();
    if (header_bytes.len > std.math.maxInt(u64)) return error.InvalidHeaderSize;
    var len_buf: [8]u8 = undefined;
    std.mem.writeInt(u64, &len_buf, @intCast(header_bytes.len), .little);
    const file = if (std.fs.path.isAbsolute(path))
        try std.Io.Dir.createFileAbsolute(io, path, .{})
    else
        try std.Io.Dir.cwd().createFile(io, path, .{});
    defer file.close(io);
    try file.writeStreamingAll(io, &len_buf);
    try file.writeStreamingAll(io, header_bytes);
    const max_chunk: usize = 64 * 1024 * 1024;
    for (fields) |field| {
        var off_w: usize = 0;
        while (off_w < field.data.len) {
            const take: usize = @min(max_chunk, field.data.len - off_w);
            try file.writeStreamingAll(io, field.data[off_w..][0..take]);
            off_w += take;
        }
    }
}

pub fn dtypeSize(dtype: []const u8) ?usize {
    if (std.mem.eql(u8, dtype, "F32") or std.mem.eql(u8, dtype, "I32") or
        std.mem.eql(u8, dtype, "U32")) return 4;
    if (std.mem.eql(u8, dtype, "F16") or std.mem.eql(u8, dtype, "BF16") or
        std.mem.eql(u8, dtype, "I16") or std.mem.eql(u8, dtype, "U16")) return 2;
    if (std.mem.eql(u8, dtype, "F8_E4M3") or std.mem.eql(u8, dtype, "F8_E4M3FN") or
        std.mem.eql(u8, dtype, "F8_E4M3FNUZ") or std.mem.eql(u8, dtype, "F8_E5M2") or
        std.mem.eql(u8, dtype, "F8_E8M0") or std.mem.eql(u8, dtype, "F8_E8M0FNU") or
        std.mem.eql(u8, dtype, "UE8M0") or
        std.mem.eql(u8, dtype, "U8") or std.mem.eql(u8, dtype, "I8") or
        std.mem.eql(u8, dtype, "BOOL")) return 1;
    if (std.mem.eql(u8, dtype, "F64") or std.mem.eql(u8, dtype, "I64") or
        std.mem.eql(u8, dtype, "U64")) return 8;
    return null;
}

/// Map safetensors dtype spellings to the canonical dtype strings emitted by
/// the HI2 writer. Returns `null` for unsupported dtypes.
pub fn canonicalDType(dtype: []const u8) ?[]const u8 {
    if (dtypeSize(dtype) == null) return null;
    if (std.mem.eql(u8, dtype, "F8_E4M3") or
        std.mem.eql(u8, dtype, "F8_E4M3FN") or
        std.mem.eql(u8, dtype, "F8_E4M3FNUZ")) return "F8_E4M3";
    if (std.mem.eql(u8, dtype, "F8_E8M0") or
        std.mem.eql(u8, dtype, "F8_E8M0FNU") or
        std.mem.eql(u8, dtype, "UE8M0")) return "F8_E8M0";
    return dtype;
}

pub fn supportsDType(dtype: []const u8) bool {
    return dtypeSize(dtype) != null;
}

test "writer emits a readable safetensors header" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var data: [8]u8 = undefined;
    std.mem.writeInt(u32, data[0..4], 7, .little);
    std.mem.writeInt(u32, data[4..8], 9, .little);
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir_len = try tmp.dir.realPath(std.testing.io, &path_buf);
    const out_path = try std.fmt.allocPrint(allocator, "{s}/out.safetensors", .{path_buf[0..dir_len]});
    defer allocator.free(out_path);
    try write(allocator, std.testing.io, out_path, &.{
        .{ .name = "x.hi2v6_codes", .dtype = "I32", .shape = &.{2}, .data = &data },
    });
}

test "writer emits F8_E4M3 header and 1-byte payload layout" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const scale_bytes = [_]u8{ 0x08, 0x38, 0x7e, 0xb8, 0x00, 0x80, 0x30, 0x40 };
    const shape = [_]usize{ 2, 4 };
    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir_len = try tmp.dir.realPath(std.testing.io, &path_buf);
    const out_path = try std.fmt.allocPrint(allocator, "{s}/f8.safetensors", .{path_buf[0..dir_len]});
    defer allocator.free(out_path);
    try write(allocator, std.testing.io, out_path, &.{
        .{
            .name = "layer.hi4_group_scale",
            .dtype = "F8_E4M3",
            .shape = &shape,
            .data = &scale_bytes,
        },
    });
    const raw = try tmp.dir.readFileAlloc(std.testing.io, "f8.safetensors", allocator, .limited(1 << 20));
    defer allocator.free(raw);
    const header_len: usize = @intCast(std.mem.readInt(u64, raw[0..8], .little));
    const header = try std.json.parseFromSlice(
        std.json.Value,
        allocator,
        raw[8 .. 8 + header_len],
        .{},
    );
    defer header.deinit();
    const obj = header.value.object.get("layer.hi4_group_scale").?.object;
    try std.testing.expectEqualStrings("F8_E4M3", obj.get("dtype").?.string);
    const shape_items = obj.get("shape").?.array.items;
    try std.testing.expectEqual(@as(usize, 2), shape_items.len);
    try std.testing.expectEqual(@as(i64, 2), shape_items[0].integer);
    try std.testing.expectEqual(@as(i64, 4), shape_items[1].integer);
    const offsets = obj.get("data_offsets").?.array.items;
    try std.testing.expectEqual(@as(i64, 0), offsets[0].integer);
    try std.testing.expectEqual(@as(i64, 8), offsets[1].integer);
    try std.testing.expectEqualSlices(u8, &scale_bytes, raw[8 + header_len ..]);
}
