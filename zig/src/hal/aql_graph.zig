const std = @import("std");
const hal = @import("hal.zig");

pub const RawAqlPacket = [64]u8;

pub const PatchKind = enum(u8) {
    pos_u32,
    seq_len_u32,
    last_pos_u32,
    rand_f32,
    ple_e_va_u64,
    base_bank_u32,
};

pub const PatchSlot = struct {
    kernarg_off: u32,
    seq_idx: u16,
    kind: PatchKind,
};

pub const BankVaPatch = struct {
    kernarg_off: u32,
    count: u8,
    num_banks: u8,
    vas: [8]u64,
};

pub const FallbackOp = union(enum) {
    kernel: struct {
        k: hal.KernelDesc,
        grid: [3]u32,
        block: [3]u32,
        lds_bytes: u32,
        ka_off: u32,
        ka_len: u32,
        opts: hal.DispatchOpts,
    },
    barrier: struct {
        dep_count: u8,
        deps: [5]hal.Signal,
    },
};

/// Reusable native KFD AQL command graph: records raw 64-byte AQL packets
/// and pinned host kernarg slices once, then replays them in a single queue
/// write + single doorbell ring (`O(1)` host dispatch overhead).
pub const AqlGraph = struct {
    pub const PhaseMark = struct {
        pkt_idx: u32,
        phase_id: u8,
    };

    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    dev_idx: u32,
    kernarg_buf: hal.GpuBuf,
    kernarg_pos: usize = 0,
    kernarg_cap: usize,
    packets: std.ArrayList(RawAqlPacket) = .empty,
    patches: std.ArrayList(PatchSlot) = .empty,
    bank_va_patches: std.ArrayList(BankVaPatch) = .empty,
    fallback_ops: std.ArrayList(FallbackOp) = .empty,
    phase_marks: std.ArrayList(PhaseMark) = .empty,
    last_is_barrier_safe: bool = true,
    last_ka_off: u32 = 0,

    pub fn init(
        allocator: std.mem.Allocator,
        device: hal.DeviceHAL,
        dev_idx: u32,
        ka_capacity: usize,
    ) hal.Error!AqlGraph {
        const cap = std.mem.alignForward(usize, @max(ka_capacity, 4096), 4096);
        const ka_buf = try device.allocMem(dev_idx, cap, .host_pinned);
        return .{
            .allocator = allocator,
            .device = device,
            .dev_idx = dev_idx,
            .kernarg_buf = ka_buf,
            .kernarg_cap = @intCast(ka_buf.size),
        };
    }

    pub fn deinit(self: *AqlGraph) void {
        self.packets.deinit(self.allocator);
        self.patches.deinit(self.allocator);
        self.bank_va_patches.deinit(self.allocator);
        self.fallback_ops.deinit(self.allocator);
        self.phase_marks.deinit(self.allocator);
        self.device.freeMem(self.kernarg_buf);
    }

    pub fn reset(self: *AqlGraph) void {
        self.kernarg_pos = 0;
        self.packets.clearRetainingCapacity();
        self.patches.clearRetainingCapacity();
        self.bank_va_patches.clearRetainingCapacity();
        self.fallback_ops.clearRetainingCapacity();
        self.phase_marks.clearRetainingCapacity();
        self.last_is_barrier_safe = true;
        self.last_ka_off = 0;
    }

    pub fn markPhase(self: *AqlGraph, phase_id: u8) hal.Error!void {
        if (self.packets.items.len == 0) return;
        const pkt_idx: u32 = @intCast(self.packets.items.len - 1);
        if (self.phase_marks.items.len > 0) {
            const last = &self.phase_marks.items[self.phase_marks.items.len - 1];
            if (last.pkt_idx == pkt_idx) {
                last.phase_id = phase_id;
                return;
            }
        }
        try self.phase_marks.append(self.allocator, .{
            .pkt_idx = pkt_idx,
            .phase_id = phase_id,
        });
    }

    pub fn vramBytes(self: *const AqlGraph) u64 {
        return self.kernarg_buf.size;
    }

    pub fn allocKernarg(self: *AqlGraph, size: usize) hal.Error!usize {
        const aligned_sz = (size + 63) & ~@as(usize, 63);
        if (self.kernarg_pos + aligned_sz > self.kernarg_cap) {
            return error.OutOfMemory;
        }
        const off = self.kernarg_pos;
        self.kernarg_pos += aligned_sz;
        return off;
    }

    pub fn recordPatch(self: *AqlGraph, seq_idx: u16, field_byte_offset: usize, kind: PatchKind) hal.Error!void {
        const off = @as(usize, self.last_ka_off) + field_byte_offset;
        const sz: usize = if (kind == .ple_e_va_u64) 8 else 4;
        if (off + sz > self.kernarg_cap) return error.OutOfMemory;
        self.patches.append(self.allocator, .{
            .kernarg_off = @intCast(off),
            .seq_idx = seq_idx,
            .kind = kind,
        }) catch return error.OutOfMemory;
    }

    pub fn recordBankVaPatch(
        self: *AqlGraph,
        field_byte_offset: usize,
        count: u8,
        num_banks: u8,
        vas: [8]u64,
    ) hal.Error!void {
        const off = @as(usize, self.last_ka_off) + field_byte_offset;
        if (off + @as(usize, count) * 8 > self.kernarg_cap) return error.OutOfMemory;
        self.bank_va_patches.append(self.allocator, .{
            .kernarg_off = @intCast(off),
            .count = count,
            .num_banks = num_banks,
            .vas = vas,
        }) catch return error.OutOfMemory;
    }

    pub fn applyPatches(self: *const AqlGraph, pos_per_seq: []const u32, rand_per_seq: []const f32) void {
        self.applyPatchesEx(pos_per_seq, rand_per_seq, 0, 0);
    }

    pub fn applyPatchesEx(
        self: *const AqlGraph,
        pos_per_seq: []const u32,
        rand_per_seq: []const f32,
        ple_base_va: u64,
        ple_stride_bytes: u64,
    ) void {
        self.applyPatchesExWithLenAndBank(pos_per_seq, null, rand_per_seq, ple_base_va, ple_stride_bytes, 0);
    }

    pub fn applyPatchesExWithLen(
        self: *const AqlGraph,
        pos_per_seq: []const u32,
        tok_len_per_seq: ?[]const u32,
        rand_per_seq: []const f32,
        ple_base_va: u64,
        ple_stride_bytes: u64,
    ) void {
        self.applyPatchesExWithLenAndBank(pos_per_seq, tok_len_per_seq, rand_per_seq, ple_base_va, ple_stride_bytes, 0);
    }

    pub fn applyPatchesExWithLenAndBank(
        self: *const AqlGraph,
        pos_per_seq: []const u32,
        tok_len_per_seq: ?[]const u32,
        rand_per_seq: []const f32,
        ple_base_va: u64,
        ple_stride_bytes: u64,
        base_bank: u32,
    ) void {
        const hp = self.kernarg_buf.host_ptr orelse return;
        applyPatchesToSliceExWithLenAndBank(hp, self.patches.items, self.bank_va_patches.items, pos_per_seq, tok_len_per_seq, rand_per_seq, ple_base_va, ple_stride_bytes, base_bank);
    }
};

/// Fixed-capacity LRU cache of `AqlGraph` instances keyed by `Key`.
/// Reuses `graph.reset()` on invalidation and LRU eviction to avoid KFD GTT BO
/// destroy/remap ioctls on steady-state shape changes.
pub fn AqlGraphCache(comptime Key: type, comptime cap: usize, comptime ka_cap: usize) type {
    return struct {
        const Self = @This();

        pub const Entry = struct {
            valid: bool = false,
            initialized: bool = false,
            key: Key = undefined,
            last_used: u64 = 0,
            graph: AqlGraph = undefined,
        };

        entries: [cap]Entry = @splat(.{}),
        clock: u64 = 0,

        pub fn deinit(self: *Self) void {
            for (&self.entries) |*e| {
                if (e.initialized) {
                    e.graph.deinit();
                    e.initialized = false;
                }
                e.valid = false;
            }
        }

        pub fn invalidate(self: *Self, target: *const Entry) void {
            for (&self.entries) |*e| {
                if (@intFromPtr(e) == @intFromPtr(target)) {
                    if (e.initialized) e.graph.reset();
                    e.valid = false;
                    return;
                }
            }
        }

        pub fn find(self: *Self, key: Key) ?*Entry {
            for (&self.entries) |*e| {
                if (e.valid and std.meta.eql(e.key, key)) {
                    self.clock += 1;
                    e.last_used = self.clock;
                    return e;
                }
            }
            return null;
        }

        pub fn totalVramBytes(self: *const Self) u64 {
            var total: u64 = 0;
            for (&self.entries) |*e| {
                if (e.initialized) total += e.graph.vramBytes();
            }
            return total;
        }

        pub fn acquire(
            self: *Self,
            allocator: std.mem.Allocator,
            device: hal.DeviceHAL,
            dev_idx: u32,
            key: Key,
            is_hit: *bool,
        ) !*Entry {
            self.clock += 1;
            var empty_reuse: ?*Entry = null;
            var empty_uninit: ?*Entry = null;
            var oldest: ?*Entry = null;

            for (&self.entries) |*e| {
                if (e.valid) {
                    if (std.meta.eql(e.key, key)) {
                        e.last_used = self.clock;
                        is_hit.* = true;
                        return e;
                    }
                    if (oldest == null or e.last_used < oldest.?.last_used) {
                        oldest = e;
                    }
                } else if (e.initialized and e.graph.dev_idx == dev_idx) {
                    if (empty_reuse == null) empty_reuse = e;
                } else if (empty_uninit == null) {
                    empty_uninit = e;
                }
            }

            const dst = empty_reuse orelse empty_uninit orelse oldest.?;
            if (dst.initialized) {
                if (dst.graph.dev_idx == dev_idx) {
                    dst.graph.reset();
                } else {
                    dst.graph.deinit();
                    dst.initialized = false;
                    dst.graph = try AqlGraph.init(allocator, device, dev_idx, ka_cap);
                    dst.initialized = true;
                }
            } else {
                dst.graph = try AqlGraph.init(allocator, device, dev_idx, ka_cap);
                dst.initialized = true;
            }
            dst.key = key;
            dst.last_used = self.clock;
            dst.valid = true;
            is_hit.* = false;
            return dst;
        }
    };
}

pub fn applyPatchesToSlice(
    hp: [*]u8,
    patches: []const PatchSlot,
    pos_per_seq: []const u32,
    rand_per_seq: []const f32,
) void {
    applyPatchesToSliceEx(hp, patches, pos_per_seq, rand_per_seq, 0, 0);
}

pub fn applyPatchesToSliceEx(
    hp: [*]u8,
    patches: []const PatchSlot,
    pos_per_seq: []const u32,
    rand_per_seq: []const f32,
    ple_base_va: u64,
    ple_stride_bytes: u64,
) void {
    applyPatchesToSliceExWithLen(hp, patches, pos_per_seq, null, rand_per_seq, ple_base_va, ple_stride_bytes);
}

pub fn applyPatchesToSliceExWithLen(
    hp: [*]u8,
    patches: []const PatchSlot,
    pos_per_seq: []const u32,
    tok_len_per_seq: ?[]const u32,
    rand_per_seq: []const f32,
    ple_base_va: u64,
    ple_stride_bytes: u64,
) void {
    applyPatchesToSliceExWithLenAndBank(hp, patches, &.{}, pos_per_seq, tok_len_per_seq, rand_per_seq, ple_base_va, ple_stride_bytes, 0);
}

pub fn applyPatchesToSliceExWithLenAndBank(
    hp: [*]u8,
    patches: []const PatchSlot,
    bank_patches: []const BankVaPatch,
    pos_per_seq: []const u32,
    tok_len_per_seq: ?[]const u32,
    rand_per_seq: []const f32,
    ple_base_va: u64,
    ple_stride_bytes: u64,
    base_bank: u32,
) void {
    if (patches.len == 0 and bank_patches.len == 0) return;
    for (patches) |slot| {
        const si: usize = slot.seq_idx;
        switch (slot.kind) {
            .pos_u32 => std.mem.writeInt(u32, hp[slot.kernarg_off..][0..4], pos_per_seq[si], .little),
            .seq_len_u32 => {
                const len_i: u32 = if (tok_len_per_seq) |tl| tl[si] else 1;
                std.mem.writeInt(u32, hp[slot.kernarg_off..][0..4], pos_per_seq[si] + len_i, .little);
            },
            .last_pos_u32 => {
                const len_i: u32 = if (tok_len_per_seq) |tl| tl[si] else 1;
                std.mem.writeInt(u32, hp[slot.kernarg_off..][0..4], pos_per_seq[si] + len_i - 1, .little);
            },
            .rand_f32 => std.mem.writeInt(u32, hp[slot.kernarg_off..][0..4], @bitCast(rand_per_seq[si]), .little),
            .ple_e_va_u64 => std.mem.writeInt(u64, hp[slot.kernarg_off..][0..8], ple_base_va + @as(u64, si) * ple_stride_bytes, .little),
            .base_bank_u32 => std.mem.writeInt(u32, hp[slot.kernarg_off..][0..4], base_bank, .little),
        }
    }
    for (bank_patches) |bp| {
        if (bp.num_banks == 0) continue;
        const nb: usize = bp.num_banks;
        const cnt: usize = bp.count;
        for (0..cnt) |ti| {
            const bi = (@as(usize, base_bank) + ti) % nb;
            std.mem.writeInt(u64, hp[bp.kernarg_off + ti * 8 ..][0..8], bp.vas[bi], .little);
        }
    }
    if (@import("builtin").cpu.arch == .x86_64) {
        asm volatile ("sfence" ::: .{ .memory = true });
    } else {
        asm volatile ("" ::: .{ .memory = true });
    }
}

test "aql_graph kernarg allocation, patching, and reset" {
    var backing: [512]u8 align(64) = @splat(0);
    var ka_pos: usize = 0;
    const allocFn = struct {
        fn next(pos: *usize, cap: usize, sz: usize) hal.Error!usize {
            const aligned = (sz + 63) & ~@as(usize, 63);
            if (pos.* + aligned > cap) return error.OutOfMemory;
            const o = pos.*;
            pos.* += aligned;
            return o;
        }
    }.next;

    const off0 = try allocFn(&ka_pos, backing.len, 100);
    try std.testing.expectEqual(@as(usize, 0), off0);
    try std.testing.expectEqual(@as(usize, 128), ka_pos);

    const off1 = try allocFn(&ka_pos, backing.len, 256);
    try std.testing.expectEqual(@as(usize, 128), off1);
    try std.testing.expectEqual(@as(usize, 384), ka_pos);

    try std.testing.expectError(error.OutOfMemory, allocFn(&ka_pos, backing.len, 129));

    const patches = [_]PatchSlot{
        .{ .kernarg_off = 12, .seq_idx = 0, .kind = .pos_u32 },
        .{ .kernarg_off = 16, .seq_idx = 0, .kind = .seq_len_u32 },
        .{ .kernarg_off = 20, .seq_idx = 0, .kind = .last_pos_u32 },
        .{ .kernarg_off = @intCast(off1 + 8), .seq_idx = 1, .kind = .rand_f32 },
        .{ .kernarg_off = 24, .seq_idx = 3, .kind = .ple_e_va_u64 },
    };
    const positions = [_]u32{ 41, 99 };
    const rands = [_]f32{ 0.125, 0.75 };
    applyPatchesToSliceEx(&backing, &patches, &positions, &rands, 0x1000_0000, 0x200);

    try std.testing.expectEqual(@as(u32, 41), std.mem.readInt(u32, backing[12..16], .little));
    try std.testing.expectEqual(@as(u32, 42), std.mem.readInt(u32, backing[16..20], .little));
    try std.testing.expectEqual(@as(u32, 41), std.mem.readInt(u32, backing[20..24], .little));
    const got_rand: f32 = @bitCast(std.mem.readInt(u32, backing[off1 + 8 ..][0..4], .little));
    try std.testing.expectApproxEqAbs(@as(f32, 0.75), got_rand, 1e-6);
    try std.testing.expectEqual(@as(u64, 0x1000_0600), std.mem.readInt(u64, backing[24..32], .little));

    const tok_lens = [_]u32{ 3, 2 };
    applyPatchesToSliceExWithLen(&backing, &patches, &positions, &tok_lens, &rands, 0x1000_0000, 0x200);
    try std.testing.expectEqual(@as(u32, 41), std.mem.readInt(u32, backing[12..16], .little));
    try std.testing.expectEqual(@as(u32, 44), std.mem.readInt(u32, backing[16..20], .little));
    try std.testing.expectEqual(@as(u32, 43), std.mem.readInt(u32, backing[20..24], .little));

    // Simulate reset + reuse
    ka_pos = 0;
    const off_reset = try allocFn(&ka_pos, backing.len, 64);
    try std.testing.expectEqual(@as(usize, 0), off_reset);
}

test "AqlGraphCache reuses graph.reset on LRU eviction and invalidation" {
    const MockHal = struct {
        alloc_calls: usize = 0,
        free_calls: usize = 0,
        allocator: std.mem.Allocator,

        fn allocMem(ctx: *anyopaque, dev: u32, bytes: usize, kind: hal.MemKind) hal.Error!hal.GpuBuf {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            self.alloc_calls += 1;
            const buf = self.allocator.alloc(u8, bytes) catch return error.OutOfMemory;
            return .{
                .va = @intFromPtr(buf.ptr),
                .size = bytes,
                .handle = self.alloc_calls,
                .host_ptr = buf.ptr,
                .kind = kind,
                .dev_idx = dev,
            };
        }
        fn freeMem(ctx: *anyopaque, buf: hal.GpuBuf) void {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            self.free_calls += 1;
            const sl = buf.host_ptr.?[0..@intCast(buf.size)];
            self.allocator.free(sl);
        }
        fn unimplInit(_: *anyopaque, _: []const u32) hal.Error!hal.TopologyInfo {
            unreachable;
        }
        fn unimplDeinit(_: *anyopaque) void {}
        fn unimplImport(_: *anyopaque, _: u32, _: i32, _: usize) hal.Error!hal.GpuBuf {
            unreachable;
        }
        fn unimplPeer(_: *anyopaque, _: u32, _: u32, _: hal.GpuBuf) hal.Error!u64 {
            unreachable;
        }
        fn unimplLoad(_: *anyopaque, _: u32, _: []const u8) hal.Error!hal.ModuleHandle {
            unreachable;
        }
        fn unimplKernel(_: *anyopaque, _: hal.ModuleHandle, _: [:0]const u8) hal.Error!hal.KernelDesc {
            unreachable;
        }
        fn unimplCreateQ(_: *anyopaque, _: u32, _: hal.QueuePriority) hal.Error!hal.QueueHandle {
            unreachable;
        }
        fn unimplDestroyQ(_: *anyopaque, _: hal.QueueHandle) void {}
        fn unimplSubmit(_: *anyopaque, _: hal.QueueHandle, _: hal.KernelDesc, _: [3]u32, _: [3]u32, _: u32, _: []const u8, _: ?*hal.Signal) hal.Error!void {
            unreachable;
        }
        fn unimplSubmitEx(_: *anyopaque, _: hal.QueueHandle, _: hal.KernelDesc, _: [3]u32, _: [3]u32, _: u32, _: []const u8, _: ?*hal.Signal, _: hal.DispatchOpts) hal.Error!void {
            unreachable;
        }
        fn unimplFlush(_: *anyopaque, _: hal.QueueHandle) void {}
        fn unimplBarrier(_: *anyopaque, _: hal.QueueHandle, _: []const hal.Signal, _: ?*hal.Signal) hal.Error!void {
            unreachable;
        }
        fn unimplWait(_: *anyopaque, _: hal.QueueHandle, _: *hal.Signal, _: u64) hal.Error!void {
            unreachable;
        }
        fn unimplPoll(_: *anyopaque, _: *const hal.Signal) bool {
            unreachable;
        }
        fn unimplCopyA(_: *anyopaque, _: hal.QueueHandle, _: u64, _: u64, _: usize, _: ?*hal.Signal) hal.Error!void {
            unreachable;
        }
        fn unimplCopyBA(_: *anyopaque, _: hal.QueueHandle, _: u64, _: u64, _: u32, _: ?*hal.Signal) hal.Error!void {
            unreachable;
        }
        fn unimplCopyH2D(_: *anyopaque, _: hal.GpuBuf, _: usize, _: []const u8) hal.Error!void {
            unreachable;
        }
        fn unimplCopyD2H(_: *anyopaque, _: []u8, _: hal.GpuBuf, _: usize) hal.Error!void {
            unreachable;
        }
        fn unimplAllocSig(_: *anyopaque, _: u32) hal.Error!hal.Signal {
            unreachable;
        }
        fn unimplFreeSig(_: *anyopaque, _: u32, _: hal.Signal) void {}
        fn unimplSimd(_: *anyopaque, _: u32) u32 {
            return 64;
        }
        fn unimplGfx(_: *anyopaque, _: u32) u32 {
            return 100300;
        }
        fn unimplBegin(_: *anyopaque, _: hal.QueueHandle, _: *AqlGraph) hal.Error!void {
            unreachable;
        }
        fn unimplEnd(_: *anyopaque, _: hal.QueueHandle) hal.Error!void {
            unreachable;
        }
        fn unimplReplay(_: *anyopaque, _: hal.QueueHandle, _: *const AqlGraph, _: ?*hal.Signal) hal.Error!void {
            unreachable;
        }
    };

    var mock = MockHal{ .allocator = std.testing.allocator };
    const vt = hal.DeviceHAL.VTable{
        .initDevices = MockHal.unimplInit,
        .deinit = MockHal.unimplDeinit,
        .allocMem = MockHal.allocMem,
        .importDmabuf = MockHal.unimplImport,
        .freeMem = MockHal.freeMem,
        .enablePeerAccess = MockHal.unimplPeer,
        .loadHsaco = MockHal.unimplLoad,
        .getKernel = MockHal.unimplKernel,
        .createQueue = MockHal.unimplCreateQ,
        .destroyQueue = MockHal.unimplDestroyQ,
        .submitKernel = MockHal.unimplSubmit,
        .submitKernelEx = MockHal.unimplSubmitEx,
        .flushQueue = MockHal.unimplFlush,
        .submitBarrier = MockHal.unimplBarrier,
        .waitSignal = MockHal.unimplWait,
        .pollSignal = MockHal.unimplPoll,
        .submitCopyAsync = MockHal.unimplCopyA,
        .submitCopyBatchAsync = MockHal.unimplCopyBA,
        .copyH2D = MockHal.unimplCopyH2D,
        .copyD2H = MockHal.unimplCopyD2H,
        .allocSignal = MockHal.unimplAllocSig,
        .freeSignal = MockHal.unimplFreeSig,
        .simdCount = MockHal.unimplSimd,
        .gfxTarget = MockHal.unimplGfx,
        .beginGraphCapture = MockHal.unimplBegin,
        .endGraphCapture = MockHal.unimplEnd,
        .replayGraph = MockHal.unimplReplay,
    };
    const dev = hal.DeviceHAL{ .ctx = &mock, .vtable = &vt };

    const Cache = AqlGraphCache(u32, 2, 4096);
    var cache: Cache = .{};
    defer cache.deinit();

    var hit = false;
    const e1 = try cache.acquire(std.testing.allocator, dev, 0, 10, &hit);
    try std.testing.expect(!hit);
    _ = try e1.graph.allocKernarg(128);
    try std.testing.expectEqual(@as(usize, 1), mock.alloc_calls);

    const e2 = try cache.acquire(std.testing.allocator, dev, 0, 20, &hit);
    try std.testing.expect(!hit);
    try std.testing.expectEqual(@as(usize, 2), mock.alloc_calls);

    // Hit key 10 so key 20 becomes LRU
    const e1_hit = try cache.acquire(std.testing.allocator, dev, 0, 10, &hit);
    try std.testing.expect(hit);
    try std.testing.expectEqual(e1, e1_hit);

    // Acquire key 30 -> evicts key 20, reuses e2 via reset() without allocMem/freeMem
    const e3 = try cache.acquire(std.testing.allocator, dev, 0, 30, &hit);
    try std.testing.expect(!hit);
    try std.testing.expectEqual(e2, e3);
    try std.testing.expectEqual(@as(usize, 2), mock.alloc_calls);
    try std.testing.expectEqual(@as(usize, 0), mock.free_calls);

    // Invalidate e1 -> keeps BO, reuses on next acquire
    cache.invalidate(e1);
    const e4 = try cache.acquire(std.testing.allocator, dev, 0, 40, &hit);
    try std.testing.expect(!hit);
    try std.testing.expectEqual(e1, e4);
    try std.testing.expectEqual(@as(usize, 0), e4.graph.kernarg_pos);
    try std.testing.expectEqual(@as(usize, 2), mock.alloc_calls);
    try std.testing.expectEqual(@as(usize, 0), mock.free_calls);

    cache.deinit();
    try std.testing.expectEqual(@as(usize, 2), mock.free_calls);

    // Phase marks & totalVramBytes check reusing mock HAL
    {
        const PhaseCache = AqlGraphCache(u32, 2, 1024);
        var pcache: PhaseCache = .{};
        defer pcache.deinit();
        var phit = false;
        const pent = try pcache.acquire(std.testing.allocator, dev, 0, 7, &phit);
        try std.testing.expectEqual(@as(u64, 4096), pcache.totalVramBytes());
        try pent.graph.markPhase(1); // no packets yet -> ignored
        try std.testing.expectEqual(@as(usize, 0), pent.graph.phase_marks.items.len);

        const zero_pkt: RawAqlPacket = @splat(0);
        try pent.graph.packets.append(std.testing.allocator, zero_pkt);
        try pent.graph.markPhase(2);
        try pent.graph.markPhase(3); // same pkt_idx=0 overwrites
        try pent.graph.packets.append(std.testing.allocator, zero_pkt);
        try pent.graph.markPhase(5);
        try std.testing.expectEqual(@as(usize, 2), pent.graph.phase_marks.items.len);
        try std.testing.expectEqual(@as(u32, 0), pent.graph.phase_marks.items[0].pkt_idx);
        try std.testing.expectEqual(@as(u8, 3), pent.graph.phase_marks.items[0].phase_id);
        try std.testing.expectEqual(@as(u32, 1), pent.graph.phase_marks.items[1].pkt_idx);
        try std.testing.expectEqual(@as(u8, 5), pent.graph.phase_marks.items[1].phase_id);

        pent.graph.reset();
        try std.testing.expectEqual(@as(usize, 0), pent.graph.phase_marks.items.len);
    }
}
