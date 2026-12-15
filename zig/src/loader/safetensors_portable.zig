// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the hix2 project
//! Portable safetensors reader for the native quantizer.
//!
//! The hix2 loader uses Linux syscalls directly; the quantizer has to run on the
//! Mac as well, so this reader keeps the same header model and uses std.posix
//! mmap.  It is read-only and intentionally does not depend on the runtime.

const std = @import("std");

pub const DType = enum {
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
    bool_t,

    pub fn fromStr(s: []const u8) !DType {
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
        if (std.mem.eql(u8, s, "BOOL")) return .bool_t;
        return error.UnsupportedDType;
    }

    pub fn byteSize(self: DType) usize {
        return switch (self) {
            .i8, .u8, .bool_t => 1,
            .f16, .bf16, .i16, .u16 => 2,
            .f32, .i32, .u32 => 4,
            .f64, .i64, .u64 => 8,
        };
    }

    pub fn name(self: DType) []const u8 {
        return switch (self) {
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
            .bool_t => "BOOL",
        };
    }
};

pub const TensorMeta = struct {
    name: []u8,
    dtype: DType,
    shape: [8]usize,
    ndim: u8,
    data_off_start: usize,
    data_off_end: usize,

    pub fn shapeSlice(self: *const TensorMeta) []const usize {
        return self.shape[0..self.ndim];
    }

    pub fn numel(self: *const TensorMeta) usize {
        var n: usize = 1;
        for (self.shape[0..self.ndim]) |d| n *= d;
        return n;
    }
};

pub const SafetensorsFile = struct {
    allocator: std.mem.Allocator,
    mapped: []align(std.heap.page_size_min) const u8,
    payload_start: usize,
    tensors: []TensorMeta,
    name_map: std.StringHashMap(usize),

    pub fn open(
        allocator: std.mem.Allocator,
        io: std.Io,
        path: []const u8,
    ) !SafetensorsFile {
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

        const parsed = try std.json.parseFromSlice(
            std.json.Value,
            allocator,
            mapped[8..payload_start],
            .{},
        );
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
            const dtype = try DType.fromStr(switch (obj.get("dtype") orelse
                return error.InvalidSafetensors) {
                .string => |s| s,
                else => return error.InvalidSafetensors,
            });
            const shape_arr = switch (obj.get("shape") orelse
                return error.InvalidSafetensors) {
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
            const off_arr = switch (obj.get("data_offsets") orelse
                return error.InvalidSafetensors) {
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

    pub fn deinit(self: *SafetensorsFile) void {
        self.name_map.deinit();
        for (self.tensors) |tm| self.allocator.free(tm.name);
        self.allocator.free(self.tensors);
        std.posix.munmap(self.mapped);
    }

    pub fn get(self: *const SafetensorsFile, name: []const u8) ?*const TensorMeta {
        const idx = self.name_map.get(name) orelse return null;
        return &self.tensors[idx];
    }

    pub fn data(self: *const SafetensorsFile, meta: *const TensorMeta) []const u8 {
        const start = self.payload_start + meta.data_off_start;
        const end = self.payload_start + meta.data_off_end;
        return self.mapped[start..end];
    }
};

test "safetensors reader reads a valid F32 tensor" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const header = "{\"x\":{\"dtype\":\"F32\",\"shape\":[2],\"data_offsets\":[0,8]}}";
    var bytes: [8 + header.len + 8]u8 = undefined;
    std.mem.writeInt(u64, bytes[0..8], @intCast(header.len), .little);
    @memcpy(bytes[8..][0..header.len], header);
    std.mem.writeInt(u32, bytes[8 + header.len ..][0..4], 0x3f800000, .little);
    std.mem.writeInt(u32, bytes[8 + header.len + 4 ..][0..4], 0xc0000000, .little);

    try tmp.dir.writeFile(std.testing.io, .{
        .sub_path = "ok.safetensors",
        .data = &bytes,
    });
    const path = try tmp.dir.realPathFileAlloc(std.testing.io, "ok.safetensors", allocator);
    defer allocator.free(path);
    var sf = try SafetensorsFile.open(allocator, std.testing.io, path);
    defer sf.deinit();
    const meta = sf.get("x") orelse return error.MissingTensor;
    try std.testing.expectEqual(DType.f32, meta.dtype);
    try std.testing.expectEqual(@as(usize, 2), meta.numel());
    try std.testing.expectEqual(@as(usize, 8), sf.data(meta).len);
}

test "safetensors reader rejects truncated header" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    try tmp.dir.writeFile(std.testing.io, .{
        .sub_path = "bad.safetensors",
        .data = &[_]u8{ 1, 2, 3 },
    });
    const path = try tmp.dir.realPathFileAlloc(std.testing.io, "bad.safetensors", allocator);
    defer allocator.free(path);
    try std.testing.expectError(
        error.InvalidSafetensors,
        SafetensorsFile.open(allocator, std.testing.io, path),
    );
}
