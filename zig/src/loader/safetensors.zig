const std = @import("std");
const linux = std.os.linux;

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
    f8_e4m3,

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
        if (std.mem.eql(u8, s, "F8_E4M3")) return .f8_e4m3;
        return error.UnsupportedDType;
    }

    pub fn byteSize(self: DType) usize {
        return switch (self) {
            .i8, .u8, .bool_t, .f8_e4m3 => 1,
            .f16, .bf16, .i16, .u16 => 2,
            .f32, .i32, .u32 => 4,
            .f64, .i64, .u64 => 8,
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
    mapped: ?[]align(4096) const u8,
    raw_slice: []const u8,
    payload_start: usize,
    tensors: []TensorMeta,
    name_map: std.StringHashMap(usize),

    /// Zero-copy mmap loader using direct Linux open/lseek/mmap syscalls.
    pub fn open(allocator: std.mem.Allocator, path: []const u8) !SafetensorsFile {
        const path_z = try allocator.allocSentinel(u8, path.len, 0);
        defer allocator.free(path_z);
        @memcpy(path_z, path);

        const open_rc = linux.open(path_z.ptr, .{ .ACCMODE = .RDONLY, .CLOEXEC = true }, 0);
        if (linux.errno(open_rc) != .SUCCESS) return error.OpenFailed;
        const fd: i32 = @intCast(open_rc);
        defer _ = linux.close(fd);

        const size_rc = linux.lseek(fd, 0, linux.SEEK.END);
        if (linux.errno(size_rc) != .SUCCESS) return error.SeekFailed;
        const file_size: usize = @intCast(size_rc);
        if (file_size < 8) return error.InvalidSafetensors;

        const map_rc = linux.mmap(
            null,
            file_size,
            .{ .READ = true },
            .{ .TYPE = .PRIVATE },
            fd,
            0,
        );
        if (linux.errno(map_rc) != .SUCCESS) return error.MmapFailed;
        const mapped_ptr: [*]align(4096) const u8 = @ptrFromInt(map_rc);
        const mapped_slice = mapped_ptr[0..file_size];
        errdefer _ = linux.munmap(@ptrFromInt(map_rc), file_size);

        var st = try parseSlice(allocator, mapped_slice);
        st.mapped = mapped_slice;
        return st;
    }

    /// Non-owning in-memory parse helper (for tests and pre-loaded buffers).
    pub fn fromSlice(allocator: std.mem.Allocator, data: []const u8) !SafetensorsFile {
        return parseSlice(allocator, data);
    }

    fn parseSlice(allocator: std.mem.Allocator, data: []const u8) !SafetensorsFile {
        if (data.len < 8) return error.InvalidSafetensors;
        const hdr_len_u64 = std.mem.readInt(u64, data[0..8], .little);
        if (hdr_len_u64 > data.len - 8 or hdr_len_u64 > 256 * 1024 * 1024) {
            return error.InvalidSafetensors;
        }
        const hdr_len: usize = @intCast(hdr_len_u64);
        const payload_start = 8 + hdr_len;
        const payload_len = data.len - payload_start;

        const parsed = try std.json.parseFromSlice(
            std.json.Value,
            allocator,
            data[8..payload_start],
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

            const dtype_val = obj.get("dtype") orelse return error.InvalidSafetensors;
            const dtype_str = switch (dtype_val) {
                .string => |s| s,
                else => return error.InvalidSafetensors,
            };
            const dtype = try DType.fromStr(dtype_str);

            const shape_val = obj.get("shape") orelse return error.InvalidSafetensors;
            const shape_arr = switch (shape_val) {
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

            const off_val = obj.get("data_offsets") orelse return error.InvalidSafetensors;
            const off_arr = switch (off_val) {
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
            .mapped = null,
            .raw_slice = data,
            .payload_start = payload_start,
            .tensors = try list.toOwnedSlice(allocator),
            .name_map = name_map,
        };
    }

    pub fn deinit(self: *SafetensorsFile) void {
        self.name_map.deinit();
        for (self.tensors) |tm| self.allocator.free(tm.name);
        self.allocator.free(self.tensors);
        if (self.mapped) |m| {
            _ = linux.munmap(@constCast(m.ptr), m.len);
        }
    }

    pub fn getTensor(self: *const SafetensorsFile, name: []const u8) ?*const TensorMeta {
        const idx = self.name_map.get(name) orelse return null;
        return &self.tensors[idx];
    }

    pub fn tensorBytes(self: *const SafetensorsFile, tm: *const TensorMeta) []const u8 {
        const s = self.payload_start + tm.data_off_start;
        const e = self.payload_start + tm.data_off_end;
        return self.raw_slice[s..e];
    }

    pub fn countPrefix(self: *const SafetensorsFile, needle: []const u8) usize {
        var n: usize = 0;
        for (self.tensors) |tm| {
            if (std.mem.indexOf(u8, tm.name, needle) != null) n += 1;
        }
        return n;
    }
};

test "safetensors in-memory parse and zero-copy slice" {
    const allocator = std.testing.allocator;
    const hdr =
        \\{"__metadata__":{"quant_method":"hi2"},"layer.hi2v4_codes":{"dtype":"I32","shape":[3],"data_offsets":[0,12]},"layer.hi2v4_row_scale":{"dtype":"F16","shape":[2],"data_offsets":[12,16]},"layer.hi2v4_row_nbits":{"dtype":"U8","shape":[2],"data_offsets":[16,18]}}
    ;
    var buf = std.ArrayList(u8).empty;
    defer buf.deinit(allocator);

    var hdr_len_bytes: [8]u8 = undefined;
    std.mem.writeInt(u64, &hdr_len_bytes, hdr.len, .little);
    try buf.appendSlice(allocator, &hdr_len_bytes);
    try buf.appendSlice(allocator, hdr);

    const payload = [_]u8{
        1, 0, 0, 0, 2, 0, 0, 0, 3, 0, 0, 0, // 3x I32 codes
        0x00, 0x3c, 0x00, 0x40, // 2x F16 (1.0, 2.0)
        3, 4, // 2x U8 row_nbits
    };
    try buf.appendSlice(allocator, &payload);

    var st = try SafetensorsFile.fromSlice(allocator, buf.items);
    defer st.deinit();

    try std.testing.expectEqual(@as(usize, 3), st.tensors.len);
    try std.testing.expectEqual(@as(usize, 3), st.countPrefix("hi2v4_"));

    const codes = st.getTensor("layer.hi2v4_codes").?;
    try std.testing.expectEqual(DType.i32, codes.dtype);
    try std.testing.expectEqualSlices(usize, &.{3}, codes.shapeSlice());
    const cbytes = st.tensorBytes(codes);
    try std.testing.expectEqual(@as(usize, 12), cbytes.len);
    try std.testing.expectEqual(@as(u32, 2), std.mem.readInt(u32, cbytes[4..8], .little));

    const nb = st.getTensor("layer.hi2v4_row_nbits").?;
    try std.testing.expectEqual(DType.u8, nb.dtype);
    try std.testing.expectEqualSlices(u8, &.{ 3, 4 }, st.tensorBytes(nb));
}

test "F8_E4M3 dtype parses for HI4 group scales" {
    try std.testing.expectEqual(DType.f8_e4m3, try DType.fromStr("F8_E4M3"));
    try std.testing.expectEqual(@as(usize, 1), DType.f8_e4m3.byteSize());
}
