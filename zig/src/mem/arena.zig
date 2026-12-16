const std = @import("std");
const hal = @import("../hal/hal.zig");

pub const VramSlice = struct {
    va: u64,
    offset: usize,
    size: usize,
};

pub const VramArena = struct {
    buf: hal.GpuBuf,
    offset: usize,

    pub fn init(device: hal.DeviceHAL, dev: u32, size: usize, kind: hal.MemKind) hal.Error!VramArena {
        const buf = try device.allocMem(dev, size, kind);
        return .{ .buf = buf, .offset = 0 };
    }

    pub fn initFromBuf(buf: hal.GpuBuf) VramArena {
        return .{ .buf = buf, .offset = 0 };
    }

    pub fn deinit(self: *VramArena, device: hal.DeviceHAL) void {
        device.freeMem(self.buf);
        self.offset = 0;
    }

    pub fn mark(self: *const VramArena) usize {
        return self.offset;
    }

    pub fn reset(self: *VramArena, saved_mark: usize) void {
        std.debug.assert(saved_mark <= self.offset);
        self.offset = saved_mark;
    }

    pub fn usedBytes(self: *const VramArena) usize {
        return self.offset;
    }

    pub fn freeBytes(self: *const VramArena) usize {
        return @as(usize, @intCast(self.buf.size)) - self.offset;
    }

    pub fn alloc(self: *VramArena, size: usize, alignment: usize) hal.Error!VramSlice {
        const align_val = @max(alignment, 1);
        std.debug.assert(std.math.isPowerOfTwo(align_val));
        const aligned_off = (self.offset + (align_val - 1)) & ~(align_val - 1);
        const alloc_sz = @max(size, 4);
        const total = @as(usize, @intCast(self.buf.size));
        if (aligned_off > total or alloc_sz > total - aligned_off) {
            std.debug.print("[arena] OOM dev={d} offset={d} aligned={d} need={d} total={d}\n", .{ self.buf.dev_idx, self.offset, aligned_off, alloc_sz, total });
            return error.OutOfMemory;
        }
        self.offset = aligned_off + alloc_sz;
        return .{
            .va = self.buf.va + aligned_off,
            .offset = aligned_off,
            .size = alloc_sz,
        };
    }

    pub fn copyIn(self: *const VramArena, device: hal.DeviceHAL, slice: VramSlice, src: []const u8) hal.Error!void {
        if (src.len > slice.size) return error.OutOfMemory;
        if (src.len == 0) return;
        try device.copyH2D(self.buf, slice.offset, src);
    }

    pub fn copyOut(self: *const VramArena, device: hal.DeviceHAL, dst: []u8, slice: VramSlice) hal.Error!void {
        if (dst.len > slice.size) return error.OutOfMemory;
        if (dst.len == 0) return;
        try device.copyD2H(dst, self.buf, slice.offset);
    }

    pub fn allocUpload(self: *VramArena, device: hal.DeviceHAL, bytes: []const u8, alignment: usize) hal.Error!VramSlice {
        const slice = try self.alloc(@max(bytes.len, 64), alignment);
        if (bytes.len > 0) {
            try self.copyIn(device, slice, bytes);
        }
        return slice;
    }

    pub fn zeroSlice(self: *const VramArena, allocator: std.mem.Allocator, device: hal.DeviceHAL, slice: VramSlice) !void {
        if (slice.size == 0) return;
        if (self.buf.host_ptr) |hp| {
            @memset(hp[slice.offset .. slice.offset + slice.size], 0);
            try device.copyH2D(self.buf, slice.offset, &.{0});
            return;
        }
        const zeros = try allocator.alloc(u8, slice.size);
        defer allocator.free(zeros);
        @memset(zeros, 0);
        try self.copyIn(device, slice, zeros);
    }
};

test "VramArena alignment, mark/reset, and OOM bounds" {
    const fake = hal.GpuBuf{
        .va = 0x1_0000_0000,
        .size = 4096,
        .handle = 1,
        .host_ptr = null,
        .kind = .device_cached,
        .dev_idx = 0,
    };
    var arena = VramArena.initFromBuf(fake);
    const a = try arena.alloc(100, 128);
    try std.testing.expectEqual(@as(usize, 0), a.offset);
    try std.testing.expectEqual(@as(u64, 0x1_0000_0000), a.va);

    const m = arena.mark();
    const b = try arena.alloc(200, 256);
    try std.testing.expectEqual(@as(usize, 256), b.offset);
    try std.testing.expectEqual(@as(usize, 456), arena.usedBytes());

    arena.reset(m);
    try std.testing.expectEqual(@as(usize, 100), arena.usedBytes());
    try std.testing.expectEqual(@as(usize, 3996), arena.freeBytes());

    try std.testing.expectError(error.OutOfMemory, arena.alloc(4096, 64));
}
