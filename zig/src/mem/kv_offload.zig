const std = @import("std");
const builtin = @import("builtin");
const linux = std.os.linux;
const abi = @import("abi");
const util = @import("util");
const hal = @import("../hal/hal.zig");
const vpage = @import("vpage.zig");
const KvPagerMod = @import("kv_pager.zig");

pub const BLIT_DESC_RING_CAP: usize = 8192;
pub const DISK_WAVE_QD: usize = vpage.DirectIoRing.WAVE_QD;

comptime {
    if (@sizeOf(abi.Hix2BlitDesc) != 32) @compileError("Hix2BlitDesc must be 32 bytes");
    if (@sizeOf(abi.Hix2BlitBatchArgs) != 24) @compileError("Hix2BlitBatchArgs must be 24 bytes");
}

pub const KvOffloadConfig = struct {
    dev_idx: u32 = 0,
    block_bytes: usize,
    num_tracked_layers: usize,
    num_ram_slots: usize,
    disk_path: ?[]const u8 = null,
    disk_fd: ?linux.fd_t = null,
    max_disk_slots: usize = 0,
};

pub const KvOffloadStats = struct {
    demotions_d2h: u64 = 0,
    promotions_h2d: u64 = 0,
    spills_to_disk: u64 = 0,
    loads_from_disk: u64 = 0,
    seq_swaps_out: u64 = 0,
    seq_swaps_in: u64 = 0,
    bytes_d2h: u64 = 0,
    bytes_h2d: u64 = 0,
    bytes_disk_write: u64 = 0,
    bytes_disk_read: u64 = 0,
};

pub const BatchKind = enum(u8) {
    promote_h2d,
    evict_d2h,
};

pub const PendingBatch = struct {
    sig: hal.Signal,
    slot_count: usize,
    kind: BatchKind = .promote_h2d,
};

pub const SwappedSeq = struct {
    num_blocks: usize = 0,
    slots: []u32 = &.{},
    tiers: []vpage.Tier = &.{},
};

/// 3-tier KV-cache offload store (VRAM <-> Pinned Host RAM <-> Disk) backed by `q_copy` async DMA
/// (`hix2_blit_batch`), hardware cross-queue barriers on `q_compute`, and batched `O_DIRECT` + `io_uring`
/// Tier-3 disk I/O. Each slot stores one block-set across all tracked full-attention layers
/// (`num_tracked_layers * block_bytes`, 4 KiB aligned).
pub const KvOffloadStore = struct {
    allocator: std.mem.Allocator,
    device: ?hal.DeviceHAL,
    q_copy: ?hal.QueueHandle,
    dev_idx: u32,
    block_bytes: usize,
    num_tracked_layers: usize,
    slot_bytes: usize,
    num_ram_slots: usize,
    max_disk_slots: usize,

    ram_buf: ?hal.GpuBuf = null,
    host_ram_emu: ?[]align(vpage.DISK_ALIGN) u8 = null,
    emu_layer_vram: ?[][]u8 = null,

    blit_desc_buf: ?hal.GpuBuf = null,
    blit_desc_pos: usize = 0,
    pending_promote_descs: std.ArrayList(abi.Hix2BlitDesc) = .empty,
    pending_demote_descs: std.ArrayList(abi.Hix2BlitDesc) = .empty,

    disk_fd: ?linux.fd_t = null,
    disk_direct: bool = false,
    owns_disk_fd: bool = false,
    owned_disk_path_z: ?[:0]u8 = null,
    io_ring: vpage.DirectIoRing,

    ram_free: []u32,
    ram_free_len: usize,
    ram_d2h_inflight: []u16,
    disk_free: []u32,
    disk_free_len: usize,

    pending_batches: std.ArrayList(PendingBatch) = .empty,
    pending_batches_head: usize = 0,
    pending_slots: std.ArrayList(u32) = .empty,
    pending_slots_head: usize = 0,
    stats: KvOffloadStats = .{},

    pub fn init(
        allocator: std.mem.Allocator,
        device: ?hal.DeviceHAL,
        q_copy: ?hal.QueueHandle,
        cfg: KvOffloadConfig,
    ) !KvOffloadStore {
        if (cfg.block_bytes == 0 or (cfg.block_bytes & 15) != 0) return error.InvalidAlignment;
        if (cfg.num_tracked_layers == 0 or cfg.num_ram_slots == 0) return error.InvalidArgs;
        if (device != null and q_copy == null) return error.InvalidGpu;

        const slot_bytes = vpage.alignDiskSize(cfg.num_tracked_layers * cfg.block_bytes);
        var fd_opt: ?linux.fd_t = cfg.disk_fd;
        var disk_direct = false;
        var owns_fd = false;
        var path_z_opt: ?[:0]u8 = null;
        errdefer {
            if (owns_fd) {
                if (fd_opt) |fd| _ = linux.close(fd);
            }
            if (path_z_opt) |pz| {
                _ = linux.unlink(pz.ptr);
                allocator.free(pz);
            }
        }
        if (fd_opt == null) {
            if (cfg.disk_path) |dp| {
                const pz = try allocator.allocSentinel(u8, dp.len, 0);
                errdefer if (path_z_opt == null) allocator.free(pz);
                @memcpy(pz, dp);
                const opened = try vpage.openDirectOrBuffered(pz.ptr);
                fd_opt = opened.fd;
                disk_direct = opened.direct;
                owns_fd = true;
                path_z_opt = pz;
            }
        }

        const has_disk = (fd_opt != null);
        const max_disk: usize = if (has_disk)
            (if (cfg.max_disk_slots > 0) cfg.max_disk_slots else @max(cfg.num_ram_slots * 4, 256))
        else
            0;

        const ram_free = try allocator.alloc(u32, cfg.num_ram_slots);
        errdefer allocator.free(ram_free);
        for (0..cfg.num_ram_slots) |i| {
            ram_free[i] = @intCast(cfg.num_ram_slots - 1 - i);
        }

        const ram_d2h_inflight = try allocator.alloc(u16, cfg.num_ram_slots);
        errdefer allocator.free(ram_d2h_inflight);
        @memset(ram_d2h_inflight, 0);

        const disk_free = try allocator.alloc(u32, max_disk);
        errdefer allocator.free(disk_free);
        for (0..max_disk) |i| {
            disk_free[i] = @intCast(max_disk - 1 - i);
        }

        var ram_buf_opt: ?hal.GpuBuf = null;
        var blit_desc_buf_opt: ?hal.GpuBuf = null;
        var host_ram_emu_opt: ?[]align(vpage.DISK_ALIGN) u8 = null;
        const ram_total_bytes = cfg.num_ram_slots * slot_bytes;
        if (device) |dev| {
            ram_buf_opt = try dev.allocMem(cfg.dev_idx, ram_total_bytes, .host_pinned);
            errdefer if (ram_buf_opt) |rb| dev.freeMem(rb);
            blit_desc_buf_opt = try dev.allocMem(cfg.dev_idx, BLIT_DESC_RING_CAP * @sizeOf(abi.Hix2BlitDesc), .host_pinned);
        } else {
            const emu = try allocator.alignedAlloc(u8, .fromByteUnits(vpage.DISK_ALIGN), ram_total_bytes);
            @memset(emu, 0);
            host_ram_emu_opt = emu;
        }
        errdefer {
            if (device) |dev| {
                if (blit_desc_buf_opt) |bdb| dev.freeMem(bdb);
                if (ram_buf_opt) |rb| dev.freeMem(rb);
            } else {
                if (host_ram_emu_opt) |hr| allocator.free(hr);
            }
        }

        var io_ring = vpage.DirectIoRing.init(allocator);
        if (has_disk) {
            if (ram_buf_opt) |rb| {
                if (rb.host_ptr) |hp| io_ring.registerBuffer(hp, ram_total_bytes);
            } else if (host_ram_emu_opt) |hr| {
                io_ring.registerBuffer(hr.ptr, ram_total_bytes);
            }
        }

        return .{
            .allocator = allocator,
            .device = device,
            .q_copy = q_copy,
            .dev_idx = cfg.dev_idx,
            .block_bytes = cfg.block_bytes,
            .num_tracked_layers = cfg.num_tracked_layers,
            .slot_bytes = slot_bytes,
            .num_ram_slots = cfg.num_ram_slots,
            .max_disk_slots = max_disk,
            .ram_buf = ram_buf_opt,
            .host_ram_emu = host_ram_emu_opt,
            .blit_desc_buf = blit_desc_buf_opt,
            .disk_fd = fd_opt,
            .disk_direct = disk_direct,
            .owns_disk_fd = owns_fd,
            .owned_disk_path_z = path_z_opt,
            .io_ring = io_ring,
            .ram_free = ram_free,
            .ram_free_len = cfg.num_ram_slots,
            .ram_d2h_inflight = ram_d2h_inflight,
            .disk_free = disk_free,
            .disk_free_len = max_disk,
        };
    }

    pub fn deinit(self: *KvOffloadStore) void {
        self.drainAll() catch {};
        self.pending_promote_descs.deinit(self.allocator);
        self.pending_demote_descs.deinit(self.allocator);
        self.pending_batches.deinit(self.allocator);
        self.pending_slots.deinit(self.allocator);
        self.io_ring.deinit();
        if (self.owns_disk_fd) {
            if (self.disk_fd) |fd| _ = linux.close(fd);
        }
        if (self.owned_disk_path_z) |pz| {
            _ = linux.unlink(pz.ptr);
            self.allocator.free(pz);
        }
        if (self.device) |dev| {
            if (self.blit_desc_buf) |bdb| dev.freeMem(bdb);
            if (self.ram_buf) |rb| dev.freeMem(rb);
        } else {
            if (self.host_ram_emu) |hr| self.allocator.free(hr);
        }
        self.allocator.free(self.disk_free);
        self.allocator.free(self.ram_d2h_inflight);
        self.allocator.free(self.ram_free);
    }

    pub fn attachHostEmuVram(self: *KvOffloadStore, layer_bufs: [][]u8) void {
        self.emu_layer_vram = layer_bufs;
    }

    pub fn hasDisk(self: *const KvOffloadStore) bool {
        return self.disk_fd != null and self.max_disk_slots > 0;
    }

    pub fn freeRamSlots(self: *const KvOffloadStore) usize {
        return self.ram_free_len;
    }

    pub fn freeDiskSlots(self: *const KvOffloadStore) usize {
        return self.disk_free_len;
    }

    pub fn ramSlotVa(self: *const KvOffloadStore, slot: u32) u64 {
        std.debug.assert(slot < self.num_ram_slots);
        const off = @as(u64, slot) * self.slot_bytes;
        if (self.ram_buf) |rb| return rb.va + off;
        return @intFromPtr(self.host_ram_emu.?.ptr) + off;
    }

    pub fn ramSlotSlice(self: *KvOffloadStore, slot: u32) ?[]u8 {
        if (slot >= self.num_ram_slots) return null;
        const off = @as(usize, slot) * self.slot_bytes;
        if (self.ram_buf) |rb| {
            const hp = rb.host_ptr orelse return null;
            return hp[off .. off + self.slot_bytes];
        }
        if (self.host_ram_emu) |hr| return hr[off .. off + self.slot_bytes];
        return null;
    }

    pub fn hasPendingBatches(self: *const KvOffloadStore) bool {
        return self.pending_batches_head < self.pending_batches.items.len;
    }

    fn reclaimFrontBatch(self: *KvOffloadStore, dev: hal.DeviceHAL) void {
        const batch = self.pending_batches.items[self.pending_batches_head];
        self.pending_batches_head += 1;
        if (self.pending_batches_head == self.pending_batches.items.len) {
            self.pending_batches.clearRetainingCapacity();
            self.pending_batches_head = 0;
        } else if (self.pending_batches_head >= 64 and self.pending_batches_head * 2 >= self.pending_batches.items.len) {
            const rem_b = self.pending_batches.items.len - self.pending_batches_head;
            std.mem.copyForwards(PendingBatch, self.pending_batches.items[0..rem_b], self.pending_batches.items[self.pending_batches_head..]);
            self.pending_batches.shrinkRetainingCapacity(rem_b);
            self.pending_batches_head = 0;
        }

        const slots = self.pending_slots.items[self.pending_slots_head .. self.pending_slots_head + batch.slot_count];
        for (slots) |slot| {
            switch (batch.kind) {
                .promote_h2d => self.freeRamSlot(slot),
                .evict_d2h => {
                    if (slot < self.num_ram_slots and self.ram_d2h_inflight[slot] > 0) {
                        self.ram_d2h_inflight[slot] -= 1;
                    }
                },
            }
        }
        self.pending_slots_head += batch.slot_count;
        if (self.pending_slots_head == self.pending_slots.items.len) {
            self.pending_slots.clearRetainingCapacity();
            self.pending_slots_head = 0;
        } else if (self.pending_slots_head >= 256 and self.pending_slots_head * 2 >= self.pending_slots.items.len) {
            const rem_s = self.pending_slots.items.len - self.pending_slots_head;
            std.mem.copyForwards(u32, self.pending_slots.items[0..rem_s], self.pending_slots.items[self.pending_slots_head..]);
            self.pending_slots.shrinkRetainingCapacity(rem_s);
            self.pending_slots_head = 0;
        }
        dev.freeSignal(self.dev_idx, batch.sig);
    }

    pub fn pollCompletions(self: *KvOffloadStore) void {
        const dev = self.device orelse return;
        while (self.hasPendingBatches()) {
            if (!dev.pollSignal(&self.pending_batches.items[self.pending_batches_head].sig)) break;
            self.reclaimFrontBatch(dev);
        }
    }

    pub fn drainAll(self: *KvOffloadStore) !void {
        const dev = self.device orelse return;
        const q = self.q_copy orelse return error.InvalidGpu;
        while (self.hasPendingBatches()) {
            try dev.waitSignal(q, &self.pending_batches.items[self.pending_batches_head].sig, 30_000_000_000);
            self.reclaimFrontBatch(dev);
        }
    }

    fn waitRamSlotD2h(self: *KvOffloadStore, ram_slot: u32) !void {
        if (ram_slot >= self.num_ram_slots or self.ram_d2h_inflight[ram_slot] == 0) return;
        self.pollCompletions();
        const dev = self.device orelse return;
        const q = self.q_copy orelse return error.InvalidGpu;
        while (self.ram_d2h_inflight[ram_slot] > 0 and self.hasPendingBatches()) {
            try dev.waitSignal(q, &self.pending_batches.items[self.pending_batches_head].sig, 30_000_000_000);
            self.reclaimFrontBatch(dev);
        }
    }

    pub fn allocRamSlot(self: *KvOffloadStore) !u32 {
        self.pollCompletions();
        while (self.ram_free_len == 0 and self.hasPendingBatches()) {
            const dev = self.device orelse break;
            const q = self.q_copy orelse return error.InvalidGpu;
            try dev.waitSignal(q, &self.pending_batches.items[self.pending_batches_head].sig, 30_000_000_000);
            self.reclaimFrontBatch(dev);
        }
        if (self.ram_free_len == 0) return error.OutOfMemory;
        self.ram_free_len -= 1;
        return self.ram_free[self.ram_free_len];
    }

    pub fn freeRamSlot(self: *KvOffloadStore, slot: u32) void {
        if (slot == vpage.NONE or slot >= self.num_ram_slots) return;
        std.debug.assert(self.ram_free_len < self.num_ram_slots);
        self.ram_free[self.ram_free_len] = slot;
        self.ram_free_len += 1;
    }

    pub fn allocDiskSlot(self: *KvOffloadStore) !u32 {
        if (!self.hasDisk() or self.disk_free_len == 0) return error.OutOfMemory;
        self.disk_free_len -= 1;
        return self.disk_free[self.disk_free_len];
    }

    pub fn freeDiskSlot(self: *KvOffloadStore, slot: u32) void {
        if (slot == vpage.NONE or slot >= self.max_disk_slots) return;
        std.debug.assert(self.disk_free_len < self.max_disk_slots);
        self.disk_free[self.disk_free_len] = slot;
        self.disk_free_len += 1;
    }

    fn submitDescsBatch(
        self: *KvOffloadStore,
        descs: []const abi.Hix2BlitDesc,
        final_signal: ?*hal.Signal,
    ) !void {
        if (descs.len == 0) {
            if (final_signal) |sig| {
                const dev = self.device orelse return error.InvalidGpu;
                const q = self.q_copy orelse return error.InvalidGpu;
                try dev.submitBarrier(q, &.{}, sig);
            }
            return;
        }
        const dev = self.device orelse return error.InvalidGpu;
        const q = self.q_copy orelse return error.InvalidGpu;
        const desc_buf = self.blit_desc_buf orelse return error.OutOfMemory;
        const hp = desc_buf.host_ptr orelse return error.Unsupported;
        const ring: [*]abi.Hix2BlitDesc = @ptrCast(@alignCast(hp));

        var pos: usize = 0;
        while (pos < descs.len) {
            const take = @min(descs.len - pos, BLIT_DESC_RING_CAP);
            if (self.blit_desc_pos + take > BLIT_DESC_RING_CAP) {
                try self.drainAll();
                self.blit_desc_pos = 0;
            }
            const start = self.blit_desc_pos;
            @memcpy(ring[start .. start + take], descs[pos .. pos + take]);
            if (comptime builtin.cpu.arch == .x86_64) {
                asm volatile ("sfence" ::: .{ .memory = true });
            }
            const descs_va = desc_buf.va + @as(u64, start) * @sizeOf(abi.Hix2BlitDesc);
            self.blit_desc_pos = start + take;
            const is_last = (pos + take == descs.len);
            try dev.submitCopyBatchAsync(
                q,
                descs_va,
                0,
                @intCast(take),
                if (is_last) final_signal else null,
            );
            pos += take;
        }
    }

    pub fn enqueueDemoteBlockSet(
        self: *KvOffloadStore,
        pager: *const KvPagerMod.KvPager,
        layers: []const usize,
        phys_blocks: []const u32,
        ram_slot: u32,
    ) !void {
        std.debug.assert(layers.len == self.num_tracked_layers and phys_blocks.len == layers.len);
        if (self.device != null) {
            const dst_base = self.ramSlotVa(ram_slot);
            for (layers, 0..) |fv, fi| {
                const pb = phys_blocks[fi];
                if (pb == KvPagerMod.TAP_NONE) return error.InvalidArgs;
                try self.pending_demote_descs.append(self.allocator, .{
                    .dst_va = dst_base + @as(u64, fi) * self.block_bytes,
                    .src_va = pager.kv_pool_slices[fv].va + @as(u64, pb) * self.block_bytes,
                    .nbytes = self.block_bytes,
                    .flags = 0,
                });
            }
        } else {
            const emu = self.emu_layer_vram orelse return error.Unsupported;
            const dst_base = self.ramSlotSlice(ram_slot) orelse return error.Unsupported;
            for (layers, 0..) |fv, fi| {
                const pb = phys_blocks[fi];
                if (pb == KvPagerMod.TAP_NONE) return error.InvalidArgs;
                const src = emu[fv][@as(usize, pb) * self.block_bytes ..][0..self.block_bytes];
                const dst = dst_base[fi * self.block_bytes ..][0..self.block_bytes];
                @memcpy(dst, src);
            }
        }
        self.stats.demotions_d2h += 1;
        self.stats.bytes_d2h += layers.len * self.block_bytes;
    }

    pub fn finishDemoteBatch(self: *KvOffloadStore, ram_slots: []const u32) !void {
        if (ram_slots.len == 0 and self.pending_demote_descs.items.len == 0) return;
        if (self.device) |dev| {
            var sig = try dev.allocSignal(self.dev_idx);
            errdefer dev.freeSignal(self.dev_idx, sig);

            try self.submitDescsBatch(self.pending_demote_descs.items, &sig);
            self.pending_demote_descs.clearRetainingCapacity();

            const prev_len = self.pending_slots.items.len;
            errdefer self.pending_slots.shrinkRetainingCapacity(prev_len);
            try self.pending_slots.appendSlice(self.allocator, ram_slots);
            try self.pending_batches.append(self.allocator, .{
                .sig = sig,
                .slot_count = ram_slots.len,
                .kind = .evict_d2h,
            });
            for (ram_slots) |rslot| {
                if (rslot < self.num_ram_slots) self.ram_d2h_inflight[rslot] += 1;
            }
        } else {
            self.pending_demote_descs.clearRetainingCapacity();
        }
    }

    /// Submits a non-blocking batched D2H copy for one block-set (`layers.len * block_bytes`)
    /// from VRAM to a newly allocated pinned Host RAM slot via 1 `submitCopyBatchAsync` launch
    /// + 1 completion signal, deferring signal reclamation to `pollCompletions()` / `drainAll()`.
    pub fn offloadBlockSet(
        self: *KvOffloadStore,
        pager: *const KvPagerMod.KvPager,
        layers: []const usize,
        phys_blocks: []const u32,
    ) !u32 {
        std.debug.assert(layers.len == self.num_tracked_layers and phys_blocks.len == layers.len);
        const rslot = try self.allocRamSlot();
        errdefer self.freeRamSlot(rslot);
        const prev_desc_len = self.pending_demote_descs.items.len;
        errdefer self.pending_demote_descs.shrinkRetainingCapacity(prev_desc_len);
        try self.enqueueDemoteBlockSet(pager, layers, phys_blocks, rslot);
        try self.finishDemoteBatch(&.{rslot});
        return rslot;
    }

    pub fn spillRamToDisk(self: *KvOffloadStore, ram_slot: u32) !u32 {
        const fd = self.disk_fd orelse return error.Unsupported;
        try self.waitRamSlotD2h(ram_slot);
        const rslice = self.ramSlotSlice(ram_slot) orelse return error.InvalidArgs;
        const dslot = try self.allocDiskSlot();
        errdefer self.freeDiskSlot(dslot);

        const off = @as(u64, dslot) * self.slot_bytes;
        const op = [_]vpage.DirectIoRing.IoOp{.{
            .op = .write,
            .buf = rslice.ptr,
            .len = rslice.len,
            .offset = off,
        }};
        try self.io_ring.submitAndWaitBatch(fd, &op);
        self.freeRamSlot(ram_slot);
        self.stats.spills_to_disk += 1;
        self.stats.bytes_disk_write += self.slot_bytes;
        return dslot;
    }

    pub fn stageDiskToRam(self: *KvOffloadStore, disk_slot: u32) !u32 {
        const fd = self.disk_fd orelse return error.Unsupported;
        const rslot = try self.allocRamSlot();
        errdefer self.freeRamSlot(rslot);
        const rslice = self.ramSlotSlice(rslot) orelse return error.Unsupported;

        const off = @as(u64, disk_slot) * self.slot_bytes;
        const op = [_]vpage.DirectIoRing.IoOp{.{
            .op = .read,
            .buf = rslice.ptr,
            .len = rslice.len,
            .offset = off,
        }};
        try self.io_ring.submitAndWaitBatch(fd, &op);
        self.freeDiskSlot(disk_slot);
        self.stats.loads_from_disk += 1;
        self.stats.bytes_disk_read += self.slot_bytes;
        return rslot;
    }

    pub fn stageDiskSlotsToRam(self: *KvOffloadStore, disk_slots: []const u32, out_ram_slots: []u32) !void {
        std.debug.assert(disk_slots.len == out_ram_slots.len);
        if (disk_slots.len == 0) return;
        const fd = self.disk_fd orelse return error.Unsupported;

        const ops = try self.allocator.alloc(vpage.DirectIoRing.IoOp, disk_slots.len);
        defer self.allocator.free(ops);

        var allocated: usize = 0;
        errdefer for (0..allocated) |i| {
            self.freeRamSlot(out_ram_slots[i]);
        };

        for (disk_slots, 0..) |dslot, i| {
            const rslot = try self.allocRamSlot();
            out_ram_slots[i] = rslot;
            allocated = i + 1;
            const rslice = self.ramSlotSlice(rslot) orelse return error.Unsupported;
            ops[i] = .{
                .op = .read,
                .buf = rslice.ptr,
                .len = rslice.len,
                .offset = @as(u64, dslot) * self.slot_bytes,
            };
        }

        try self.io_ring.submitAndWaitBatch(fd, ops);
        for (disk_slots) |dslot| {
            self.freeDiskSlot(dslot);
            self.stats.loads_from_disk += 1;
            self.stats.bytes_disk_read += self.slot_bytes;
        }
    }

    /// Stages H2D copy descriptors for one block-set from `ram_slot` into VRAM.
    /// Must be followed by `finishPromoteBatch` to submit 1 `submitCopyBatchAsync` launch
    /// + 1 completion signal and barrier `q_compute`.
    pub fn enqueuePromoteBlockSet(
        self: *KvOffloadStore,
        pager: *const KvPagerMod.KvPager,
        layers: []const usize,
        phys_blocks: []const u32,
        ram_slot: u32,
    ) !void {
        std.debug.assert(layers.len == self.num_tracked_layers and phys_blocks.len == layers.len);
        if (self.device != null) {
            const src_base = self.ramSlotVa(ram_slot);
            for (layers, 0..) |fv, fi| {
                const pb = phys_blocks[fi];
                if (pb == KvPagerMod.TAP_NONE) return error.InvalidArgs;
                try self.pending_promote_descs.append(self.allocator, .{
                    .dst_va = pager.kv_pool_slices[fv].va + @as(u64, pb) * self.block_bytes,
                    .src_va = src_base + @as(u64, fi) * self.block_bytes,
                    .nbytes = self.block_bytes,
                    .flags = 0,
                });
            }
        } else {
            const emu = self.emu_layer_vram orelse return error.Unsupported;
            const src_base = self.ramSlotSlice(ram_slot) orelse return error.Unsupported;
            for (layers, 0..) |fv, fi| {
                const pb = phys_blocks[fi];
                if (pb == KvPagerMod.TAP_NONE) return error.InvalidArgs;
                const src = src_base[fi * self.block_bytes ..][0..self.block_bytes];
                const dst = emu[fv][@as(usize, pb) * self.block_bytes ..][0..self.block_bytes];
                @memcpy(dst, src);
            }
        }
        self.stats.promotions_h2d += 1;
        self.stats.bytes_h2d += layers.len * self.block_bytes;
    }

    /// Launches all staged `enqueuePromoteBlockSet` descriptors in 1 `submitCopyBatchAsync` call
    /// + 1 completion signal, emits a zero-CPU-wait hardware barrier on `q_compute`, and defers
    /// freeing `ram_slots` until the copy signal completes.
    pub fn finishPromoteBatch(
        self: *KvOffloadStore,
        q_compute: ?hal.QueueHandle,
        ram_slots: []const u32,
    ) !void {
        if (ram_slots.len == 0 and self.pending_promote_descs.items.len == 0) return;
        if (self.device) |dev| {
            const qcomp = q_compute orelse return error.InvalidGpu;
            var sig = try dev.allocSignal(self.dev_idx);
            errdefer dev.freeSignal(self.dev_idx, sig);

            try self.submitDescsBatch(self.pending_promote_descs.items, &sig);
            self.pending_promote_descs.clearRetainingCapacity();

            try dev.submitBarrier(qcomp, &.{sig}, null);

            const prev_len = self.pending_slots.items.len;
            errdefer self.pending_slots.shrinkRetainingCapacity(prev_len);
            try self.pending_slots.appendSlice(self.allocator, ram_slots);
            try self.pending_batches.append(self.allocator, .{
                .sig = sig,
                .slot_count = ram_slots.len,
                .kind = .promote_h2d,
            });
        } else {
            self.pending_promote_descs.clearRetainingCapacity();
            for (ram_slots) |rs| self.freeRamSlot(rs);
        }
    }

    fn flushStagedD2hAndWait(self: *KvOffloadStore, descs: *std.ArrayList(abi.Hix2BlitDesc)) !void {
        if (descs.items.len == 0) return;
        if (self.device) |dev| {
            const q = self.q_copy orelse return error.InvalidGpu;
            var sig = try dev.allocSignal(self.dev_idx);
            defer dev.freeSignal(self.dev_idx, sig);
            try self.submitDescsBatch(descs.items, &sig);
            try dev.waitSignal(q, &sig, 30_000_000_000);
        }
        descs.clearRetainingCapacity();
    }

    /// Swaps `num_blocks` of an active sequence's full-attention KV blocks out of VRAM into
    /// Host RAM (spilling to Disk if RAM fills and disk is enabled) using 1 `submitCopyBatchAsync`
    /// launch + 1 completion signal, then frees `seq_idx` VRAM.
    pub fn offloadSeqToRam(
        self: *KvOffloadStore,
        allocator: std.mem.Allocator,
        pager: *KvPagerMod.KvPager,
        layers: []const usize,
        seq_idx: usize,
        num_blocks: usize,
    ) !SwappedSeq {
        std.debug.assert(layers.len == self.num_tracked_layers);
        if (num_blocks == 0) return .{};

        const slots = try allocator.alloc(u32, num_blocks);
        errdefer allocator.free(slots);
        @memset(slots, vpage.NONE);

        const tiers = try allocator.alloc(vpage.Tier, num_blocks);
        errdefer allocator.free(tiers);
        @memset(tiers, .none);

        var staged_descs = std.ArrayList(abi.Hix2BlitDesc).empty;
        defer staged_descs.deinit(allocator);

        var allocated: usize = 0;
        errdefer {
            for (0..allocated) |i| {
                if (slots[i] == vpage.NONE) continue;
                switch (tiers[i]) {
                    .ram => self.freeRamSlot(slots[i]),
                    .disk => self.freeDiskSlot(slots[i]),
                    else => {},
                }
            }
        }

        for (0..num_blocks) |lb| {
            const rslot = self.allocRamSlot() catch |err| blk: {
                if (err != error.OutOfMemory or !self.hasDisk()) return err;
                try self.flushStagedD2hAndWait(&staged_descs);
                try self.drainAll();
                const fd = self.disk_fd orelse return err;
                var ram_in_seq: usize = 0;
                for (0..lb) |j| {
                    if (tiers[j] == .ram) ram_in_seq += 1;
                }
                if (ram_in_seq == 0) return err;
                const target = @min(@as(usize, 32), @max(@as(usize, 1), ram_in_seq / 2));
                var ops: [32]vpage.DirectIoRing.IoOp = undefined;
                var spill_js: [32]usize = undefined;
                var spill_rslots: [32]u32 = undefined;
                var spill_dslots: [32]u32 = undefined;
                var n_spill: usize = 0;
                errdefer {
                    for (0..n_spill) |k_sp| self.freeDiskSlot(spill_dslots[k_sp]);
                }
                for (0..lb) |j| {
                    if (tiers[j] != .ram) continue;
                    const rslice = self.ramSlotSlice(slots[j]) orelse return error.InvalidArgs;
                    const ds = self.allocDiskSlot() catch |derr| {
                        if (derr == error.OutOfMemory and n_spill > 0) break;
                        return derr;
                    };
                    spill_js[n_spill] = j;
                    spill_rslots[n_spill] = slots[j];
                    spill_dslots[n_spill] = ds;
                    ops[n_spill] = .{
                        .op = .write,
                        .buf = rslice.ptr,
                        .len = rslice.len,
                        .offset = @as(u64, ds) * self.slot_bytes,
                    };
                    n_spill += 1;
                    if (n_spill == target) break;
                }
                if (n_spill == 0) return err;
                try self.io_ring.submitAndWaitBatch(fd, ops[0..n_spill]);
                for (0..n_spill) |k_sp| {
                    slots[spill_js[k_sp]] = spill_dslots[k_sp];
                    tiers[spill_js[k_sp]] = .disk;
                    self.freeRamSlot(spill_rslots[k_sp]);
                }
                self.stats.spills_to_disk += n_spill;
                self.stats.bytes_disk_write += n_spill * self.slot_bytes;
                break :blk try self.allocRamSlot();
            };
            slots[lb] = rslot;
            tiers[lb] = .ram;
            allocated = lb + 1;

            if (self.device != null) {
                const dst_base = self.ramSlotVa(rslot);
                for (layers, 0..) |fv, fi| {
                    const max_l = pager.maxLogicalBlocksForLayer(fv);
                    if (lb >= max_l) return error.OutOfMemory;
                    const pb = pager.host_tables[fv][seq_idx * max_l + lb];
                    if (pb == KvPagerMod.TAP_NONE) return error.InvalidArgs;
                    try staged_descs.append(allocator, .{
                        .dst_va = dst_base + @as(u64, fi) * self.block_bytes,
                        .src_va = pager.kv_pool_slices[fv].va + @as(u64, pb) * self.block_bytes,
                        .nbytes = self.block_bytes,
                        .flags = 0,
                    });
                }
            } else {
                const emu = self.emu_layer_vram orelse return error.Unsupported;
                const dst_base = self.ramSlotSlice(rslot) orelse return error.Unsupported;
                for (layers, 0..) |fv, fi| {
                    const max_l = pager.maxLogicalBlocksForLayer(fv);
                    if (lb >= max_l) return error.OutOfMemory;
                    const pb = pager.host_tables[fv][seq_idx * max_l + lb];
                    if (pb == KvPagerMod.TAP_NONE) return error.InvalidArgs;
                    const src = emu[fv][@as(usize, pb) * self.block_bytes ..][0..self.block_bytes];
                    const dst = dst_base[fi * self.block_bytes ..][0..self.block_bytes];
                    @memcpy(dst, src);
                }
            }
            self.stats.demotions_d2h += 1;
            self.stats.bytes_d2h += layers.len * self.block_bytes;
        }

        try self.flushStagedD2hAndWait(&staged_descs);

        pager.freeSequence(seq_idx);
        self.stats.seq_swaps_out += 1;
        return .{ .num_blocks = num_blocks, .slots = slots, .tiers = tiers };
    }

    const DiskWaveItem = struct {
        lb: usize,
        disk_slot: u32,
        ram_slot: u32,
    };

    fn prepareDiskWaveOps(
        self: *KvOffloadStore,
        allocator: std.mem.Allocator,
        swapped: *const SwappedSeq,
        disk_lbs: []const usize,
        ops: *std.ArrayList(vpage.DirectIoRing.IoOp),
        items: *std.ArrayList(DiskWaveItem),
    ) !void {
        ops.clearRetainingCapacity();
        items.clearRetainingCapacity();
        var alloc_ok: usize = 0;
        errdefer for (0..alloc_ok) |i| {
            self.freeRamSlot(items.items[i].ram_slot);
        };
        for (disk_lbs) |lb| {
            std.debug.assert(swapped.tiers[lb] == .disk);
            const rslot = try self.allocRamSlot();
            const rslice = self.ramSlotSlice(rslot) orelse {
                self.freeRamSlot(rslot);
                return error.Unsupported;
            };
            const dslot = swapped.slots[lb];
            try items.append(allocator, .{ .lb = lb, .disk_slot = dslot, .ram_slot = rslot });
            alloc_ok = items.items.len;
            try ops.append(allocator, .{
                .op = .read,
                .buf = rslice.ptr,
                .len = rslice.len,
                .offset = @as(u64, dslot) * self.slot_bytes,
            });
        }
    }

    fn commitDiskWaveDone(
        self: *KvOffloadStore,
        swapped: *SwappedSeq,
        items: []const DiskWaveItem,
    ) void {
        for (items) |it| {
            self.freeDiskSlot(it.disk_slot);
            swapped.slots[it.lb] = it.ram_slot;
            swapped.tiers[it.lb] = .ram;
            self.stats.loads_from_disk += 1;
            self.stats.bytes_disk_read += self.slot_bytes;
        }
    }

    fn enqueueListH2d(
        self: *KvOffloadStore,
        allocator: std.mem.Allocator,
        pager: *KvPagerMod.KvPager,
        layers: []const usize,
        q_compute: ?hal.QueueHandle,
        seq_idx: usize,
        swapped: *SwappedSeq,
        lbs: []const usize,
        wave_ram_slots: *std.ArrayList(u32),
    ) !void {
        if (lbs.len == 0) return;
        var phys_tmp: [64]u32 = undefined;
        std.debug.assert(layers.len <= phys_tmp.len);
        wave_ram_slots.clearRetainingCapacity();
        for (lbs) |lb| {
            const rslot = swapped.slots[lb];
            for (layers, 0..) |fv, fi| {
                phys_tmp[fi] = try pager.ensureSlot(seq_idx, fv, lb * KvPagerMod.BLOCK_SIZE);
            }
            try self.enqueuePromoteBlockSet(pager, layers, phys_tmp[0..layers.len], rslot);
            try wave_ram_slots.append(allocator, rslot);
            swapped.tiers[lb] = .none;
        }
        try self.finishPromoteBatch(q_compute, wave_ram_slots.items);
    }

    /// Restores a previously swapped-out sequence back into fresh VRAM blocks via wave-pipelined
    /// `DirectIoRing` NVMe reads (wave k+1) overlapped with `q_copy` batched H2D DMA (wave k)
    /// and hardware cross-queue barriers on `q_compute`.
    pub fn restoreSeqFromRam(
        self: *KvOffloadStore,
        allocator: std.mem.Allocator,
        pager: *KvPagerMod.KvPager,
        layers: []const usize,
        q_compute: ?hal.QueueHandle,
        seq_idx: usize,
        swapped: *SwappedSeq,
    ) !void {
        std.debug.assert(layers.len == self.num_tracked_layers);
        if (swapped.num_blocks == 0) {
            if (swapped.slots.len > 0) allocator.free(swapped.slots);
            if (swapped.tiers.len > 0) allocator.free(swapped.tiers);
            swapped.* = .{};
            return;
        }

        var ram_lbs = std.ArrayList(usize).empty;
        defer ram_lbs.deinit(allocator);
        var disk_lbs = std.ArrayList(usize).empty;
        defer disk_lbs.deinit(allocator);
        for (0..swapped.num_blocks) |lb| {
            switch (swapped.tiers[lb]) {
                .ram => try ram_lbs.append(allocator, lb),
                .disk => try disk_lbs.append(allocator, lb),
                else => {},
            }
        }

        var wave_ram_slots = std.ArrayList(u32).empty;
        defer wave_ram_slots.deinit(allocator);

        // Pass 1: Promote all RAM-resident blocks first so their RAM slots become free
        // for wave-pipelined disk reads (critical when swapped blocks fill RAM).
        if (ram_lbs.items.len > 0) {
            try self.enqueueListH2d(allocator, pager, layers, q_compute, seq_idx, swapped, ram_lbs.items, &wave_ram_slots);
        }

        if (disk_lbs.items.len > 0) {
            const fd = self.disk_fd orelse return error.Unsupported;
            try self.drainAll();
            const avail_ram = self.freeRamSlots();
            if (avail_ram == 0) return error.OutOfMemory;
            const wave_size: usize = if (avail_ram >= 2) @min(DISK_WAVE_QD, avail_ram / 2) else 1;

            var cur_ops = std.ArrayList(vpage.DirectIoRing.IoOp).empty;
            defer cur_ops.deinit(allocator);
            var cur_items = std.ArrayList(DiskWaveItem).empty;
            defer cur_items.deinit(allocator);

            const d_items = disk_lbs.items;
            const w0_end = @min(wave_size, d_items.len);
            try self.prepareDiskWaveOps(allocator, swapped, d_items[0..w0_end], &cur_ops, &cur_items);
            if (cur_ops.items.len > 0) {
                errdefer for (cur_items.items) |it| self.freeRamSlot(it.ram_slot);
                try self.io_ring.submitAndWaitBatch(fd, cur_ops.items);
                self.commitDiskWaveDone(swapped, cur_items.items);
            }

            var w_start: usize = 0;
            while (w_start < d_items.len) {
                const w_end = @min(w_start + wave_size, d_items.len);
                const cur_lbs = d_items[w_start..w_end];
                if (w_end < d_items.len) {
                    const n_start = w_end;
                    const n_end = @min(n_start + wave_size, d_items.len);
                    const next_lbs = d_items[n_start..n_end];

                    self.pollCompletions();
                    if (self.freeRamSlots() < next_lbs.len) {
                        try self.enqueueListH2d(allocator, pager, layers, q_compute, seq_idx, swapped, cur_lbs, &wave_ram_slots);
                        try self.drainAll();
                        try self.prepareDiskWaveOps(allocator, swapped, next_lbs, &cur_ops, &cur_items);
                        if (cur_ops.items.len > 0) {
                            errdefer for (cur_items.items) |it| self.freeRamSlot(it.ram_slot);
                            try self.io_ring.submitAndWaitBatch(fd, cur_ops.items);
                            self.commitDiskWaveDone(swapped, cur_items.items);
                        }
                        w_start = w_end;
                        continue;
                    }

                    // Double-buffered overlap: submit wave k+1 NVMe DirectIoRing reads,
                    // then launch wave k q_copy H2D while NVMe reads are in flight.
                    try self.prepareDiskWaveOps(allocator, swapped, next_lbs, &cur_ops, &cur_items);
                    const pending = try self.io_ring.submitBatchAsync(fd, cur_ops.items);
                    errdefer {
                        self.io_ring.waitBatch(fd, cur_ops.items, pending) catch {};
                        for (cur_items.items) |it| self.freeRamSlot(it.ram_slot);
                    }
                    try self.enqueueListH2d(allocator, pager, layers, q_compute, seq_idx, swapped, cur_lbs, &wave_ram_slots);
                    try self.io_ring.waitBatch(fd, cur_ops.items, pending);
                    self.commitDiskWaveDone(swapped, cur_items.items);
                    w_start = w_end;
                    continue;
                }

                try self.enqueueListH2d(allocator, pager, layers, q_compute, seq_idx, swapped, cur_lbs, &wave_ram_slots);
                w_start = w_end;
            }
        }

        self.stats.seq_swaps_in += 1;

        allocator.free(swapped.slots);
        allocator.free(swapped.tiers);
        swapped.* = .{};
    }

    pub fn freeSwappedSeq(self: *KvOffloadStore, allocator: std.mem.Allocator, swapped: *SwappedSeq) void {
        for (0..swapped.num_blocks) |i| {
            if (swapped.slots[i] == vpage.NONE) continue;
            switch (swapped.tiers[i]) {
                .ram => self.freeRamSlot(swapped.slots[i]),
                .disk => self.freeDiskSlot(swapped.slots[i]),
                else => {},
            }
        }
        if (swapped.slots.len > 0) allocator.free(swapped.slots);
        if (swapped.tiers.len > 0) allocator.free(swapped.tiers);
        swapped.* = .{};
    }
};

fn testFillBlock(buf: []u8, layer_idx: usize, block_id: usize, tag: u32) void {
    const words: [*]u32 = @ptrCast(@alignCast(buf.ptr));
    for (0..buf.len / 4) |i| {
        const seed = @as(u32, @intCast(layer_idx * 131 + block_id * 17)) +% tag;
        const x = (@as(u32, @intCast(i)) *% 0x9E37_79B9) ^ (seed *% 0x85EB_CA6B);
        words[i] = x ^ (x >> 13);
    }
}

fn testExpectBlock(buf: []const u8, layer_idx: usize, block_id: usize, tag: u32) !void {
    const words: [*]const u32 = @ptrCast(@alignCast(buf.ptr));
    for (0..buf.len / 4) |i| {
        const seed = @as(u32, @intCast(layer_idx * 131 + block_id * 17)) +% tag;
        const x = (@as(u32, @intCast(i)) *% 0x9E37_79B9) ^ (seed *% 0x85EB_CA6B);
        try std.testing.expectEqual(x ^ (x >> 13), words[i]);
    }
}

test "RadixTree + KvOffloadStore VRAM->RAM->VRAM prefix roundtrip is bit-exact with zero leaks" {
    const RadixMod = @import("radix_tree.zig");
    const allocator = std.testing.allocator;

    const blk_bytes: usize = 256;
    const specs: [4]KvPagerMod.KvLayerSpec = @splat(.{ .window = 0 });
    var pager = try KvPagerMod.KvPager.init(allocator, null, null, .int8_per32, &specs, 2, 6, 128, 1, 16);
    defer pager.deinit();
    pager.block_bytes = blk_bytes;

    var layer_vram: [4][]u8 = undefined;
    for (0..4) |l| {
        layer_vram[l] = try allocator.alloc(u8, 6 * blk_bytes);
        @memset(layer_vram[l], 0);
    }
    defer for (layer_vram) |b| allocator.free(b);

    var store = try KvOffloadStore.init(allocator, null, null, .{
        .block_bytes = blk_bytes,
        .num_tracked_layers = 4,
        .num_ram_slots = 4,
    });
    defer store.deinit();
    store.attachHostEmuVram(&layer_vram);

    const tracked = [_]usize{ 0, 1, 2, 3 };
    var tree = RadixMod.RadixTree.initWithLayers(allocator, &tracked);
    defer tree.deinit();
    defer _ = tree.clearAllWithOffload(&pager, &store);

    var prompt: [64]u32 = undefined;
    for (&prompt, 0..) |*t, i| t.* = @intCast(200 + i);
    try pager.ensureRangeAllLayers(0, 0, 64);

    for (0..4) |lb| {
        for (tracked) |l| {
            const pb = pager.host_tables[l][lb];
            testFillBlock(layer_vram[l][@as(usize, pb) * blk_bytes ..][0..blk_bytes], l, lb, 0x1111);
        }
    }

    _ = try tree.insertFromSeq(&pager, 0, &prompt, 3);
    pager.freeSequence(0);

    // Demote all 4 blocks to RAM -> all 6 VRAM blocks become free!
    const dem = try tree.demoteLruToOffload(&pager, &store, 4);
    try std.testing.expectEqual(@as(usize, 4), dem);
    try std.testing.expectEqual(@as(usize, 4), tree.offloaded_ram_blocks);
    try std.testing.expectEqual(@as(usize, 6), pager.freeBlocksRemaining(0));
    try std.testing.expectEqual(@as(usize, 0), store.freeRamSlots());

    // Overwrite all VRAM blocks with poison
    for (layer_vram) |b| @memset(b, 0xA5);

    // Promote back to seq 1 via bindPrefixWithOffload
    const mr = try tree.bindPrefixWithOffload(&pager, &store, null, 1, &prompt, null);
    try std.testing.expectEqual(@as(usize, 4), mr.matched_blocks);
    try std.testing.expectEqual(@as(?u32, 3), mr.snapshot_slot);
    try std.testing.expectEqual(@as(usize, 0), tree.offloaded_ram_blocks);
    try std.testing.expectEqual(@as(usize, 4), store.freeRamSlots());

    const max_l = pager.maxLogicalBlocksForLayer(0);
    for (0..4) |lb| {
        for (tracked) |l| {
            const pb = pager.host_tables[l][1 * max_l + lb];
            try testExpectBlock(layer_vram[l][@as(usize, pb) * blk_bytes ..][0..blk_bytes], l, lb, 0x1111);
        }
    }

    pager.freeSequence(1);
    const evicted = tree.clearAllWithOffload(&pager, &store);
    try std.testing.expectEqual(@as(usize, 4), evicted);
    try std.testing.expectEqual(@as(usize, 6), pager.freeBlocksRemaining(3));
    try std.testing.expectEqual(@as(usize, 4), store.freeRamSlots());
}

test "RadixTree + KvOffloadStore 3-tier VRAM->RAM->Disk->RAM->VRAM spill & reload" {
    const RadixMod = @import("radix_tree.zig");
    const allocator = std.testing.allocator;

    const tmp_dir = try util.common.createPrivateTmpDir(allocator, "/tmp/hix2_kv_offload_ut");
    defer {
        const dz = allocator.allocSentinel(u8, tmp_dir.len, 0) catch null;
        if (dz) |d| {
            @memcpy(d, tmp_dir);
            _ = linux.rmdir(d.ptr);
            allocator.free(d);
        }
        allocator.free(tmp_dir);
    }
    const disk_path = try std.fmt.allocPrint(allocator, "{s}/kv_spill.bin", .{tmp_dir});
    defer allocator.free(disk_path);

    const blk_bytes: usize = 256;
    const specs: [4]KvPagerMod.KvLayerSpec = @splat(.{ .window = 0 });
    var pager = try KvPagerMod.KvPager.init(allocator, null, null, .int8_per32, &specs, 2, 8, 128, 1, 16);
    defer pager.deinit();
    pager.block_bytes = blk_bytes;

    var layer_vram: [4][]u8 = undefined;
    for (0..4) |l| {
        layer_vram[l] = try allocator.alloc(u8, 8 * blk_bytes);
        @memset(layer_vram[l], 0);
    }
    defer for (layer_vram) |b| allocator.free(b);

    // Only 2 RAM slots, 6 cached blocks -> 4 spills to disk!
    var store = try KvOffloadStore.init(allocator, null, null, .{
        .block_bytes = blk_bytes,
        .num_tracked_layers = 4,
        .num_ram_slots = 2,
        .disk_path = disk_path,
    });
    defer store.deinit();
    store.attachHostEmuVram(&layer_vram);

    const tracked = [_]usize{ 0, 1, 2, 3 };
    var tree = RadixMod.RadixTree.initWithLayers(allocator, &tracked);
    defer tree.deinit();
    defer _ = tree.clearAllWithOffload(&pager, &store);

    var prompt: [96]u32 = undefined;
    for (&prompt, 0..) |*t, i| t.* = @intCast(900 + i);
    try pager.ensureRangeAllLayers(0, 0, 96);

    for (0..6) |lb| {
        for (tracked) |l| {
            const pb = pager.host_tables[l][lb];
            testFillBlock(layer_vram[l][@as(usize, pb) * blk_bytes ..][0..blk_bytes], l, lb, 0x3333);
        }
    }
    _ = try tree.insertFromSeq(&pager, 0, &prompt, null);
    pager.freeSequence(0);

    const dem = try tree.demoteLruToOffload(&pager, &store, 6);
    try std.testing.expectEqual(@as(usize, 6), dem);
    try std.testing.expectEqual(@as(usize, 2), tree.offloaded_ram_blocks);
    try std.testing.expectEqual(@as(usize, 4), tree.offloaded_disk_blocks);
    try std.testing.expectEqual(@as(u64, 4), store.stats.spills_to_disk);
    try std.testing.expectEqual(@as(usize, 8), pager.freeBlocksRemaining(0));

    for (layer_vram) |b| @memset(b, 0x5A);

    const mr = try tree.bindPrefixWithOffload(&pager, &store, null, 1, &prompt, null);
    try std.testing.expectEqual(@as(usize, 6), mr.matched_blocks);
    try std.testing.expect(store.stats.loads_from_disk >= 4);
    try std.testing.expectEqual(@as(usize, 0), tree.offloaded_ram_blocks);
    try std.testing.expectEqual(@as(usize, 0), tree.offloaded_disk_blocks);

    const max_l = pager.maxLogicalBlocksForLayer(0);
    for (0..6) |lb| {
        for (tracked) |l| {
            const pb = pager.host_tables[l][1 * max_l + lb];
            try testExpectBlock(layer_vram[l][@as(usize, pb) * blk_bytes ..][0..blk_bytes], l, lb, 0x3333);
        }
    }

    pager.freeSequence(1);
    _ = tree.clearAllWithOffload(&pager, &store);
    try std.testing.expectEqual(@as(usize, 8), pager.freeBlocksRemaining(0));
    try std.testing.expectEqual(@as(usize, 2), store.freeRamSlots());
    try std.testing.expectEqual(store.max_disk_slots, store.freeDiskSlots());
}

test "KvOffloadStore active sequence swap-out and swap-in preserves KV bit-exactly" {
    const allocator = std.testing.allocator;
    const blk_bytes: usize = 256;
    const specs: [4]KvPagerMod.KvLayerSpec = @splat(.{ .window = 0 });
    var pager = try KvPagerMod.KvPager.init(allocator, null, null, .int8_per32, &specs, 2, 6, 128, 1, 16);
    defer pager.deinit();
    pager.block_bytes = blk_bytes;

    var layer_vram: [4][]u8 = undefined;
    for (0..4) |l| {
        layer_vram[l] = try allocator.alloc(u8, 6 * blk_bytes);
        @memset(layer_vram[l], 0);
    }
    defer for (layer_vram) |b| allocator.free(b);

    var store = try KvOffloadStore.init(allocator, null, null, .{
        .block_bytes = blk_bytes,
        .num_tracked_layers = 4,
        .num_ram_slots = 4,
    });
    defer store.deinit();
    store.attachHostEmuVram(&layer_vram);

    const tracked = [_]usize{ 0, 1, 2, 3 };
    try pager.ensureRangeAllLayers(0, 0, 64);
    for (0..4) |lb| {
        for (tracked) |l| {
            const pb = pager.host_tables[l][lb];
            testFillBlock(layer_vram[l][@as(usize, pb) * blk_bytes ..][0..blk_bytes], l, lb, 0x7777);
        }
    }

    var swapped = try store.offloadSeqToRam(allocator, &pager, &tracked, 0, 4);
    try std.testing.expectEqual(@as(usize, 6), pager.freeBlocksRemaining(0));
    try std.testing.expectEqual(@as(usize, 0), store.freeRamSlots());

    for (layer_vram) |b| @memset(b, 0xFF);

    try store.restoreSeqFromRam(allocator, &pager, &tracked, null, 0, &swapped);
    try std.testing.expectEqual(@as(usize, 2), pager.freeBlocksRemaining(0));
    try std.testing.expectEqual(@as(usize, 4), store.freeRamSlots());

    const max_l = pager.maxLogicalBlocksForLayer(0);
    for (0..4) |lb| {
        for (tracked) |l| {
            const pb = pager.host_tables[l][lb % max_l];
            try testExpectBlock(layer_vram[l][@as(usize, pb) * blk_bytes ..][0..blk_bytes], l, lb, 0x7777);
        }
    }
    pager.freeSequence(0);
    try std.testing.expectEqual(@as(usize, 6), pager.freeBlocksRemaining(0));
}

test "KvOffloadStore ABI struct sizes, 4KiB alignment, and wave-pipelined disk restore" {
    try std.testing.expectEqual(@as(usize, 32), @sizeOf(abi.Hix2BlitDesc));
    try std.testing.expectEqual(@as(usize, 24), @sizeOf(abi.Hix2BlitBatchArgs));

    const allocator = std.testing.allocator;
    const tmp_dir = try util.common.createPrivateTmpDir(allocator, "/tmp/hix2_kvo_wave_ut");
    defer {
        const dz = allocator.allocSentinel(u8, tmp_dir.len, 0) catch null;
        if (dz) |d| {
            @memcpy(d, tmp_dir);
            _ = linux.rmdir(d.ptr);
            allocator.free(d);
        }
        allocator.free(tmp_dir);
    }
    const disk_path = try std.fmt.allocPrint(allocator, "{s}/wave_spill.bin", .{tmp_dir});
    defer allocator.free(disk_path);

    const blk_bytes: usize = 256;
    const n_blocks: usize = 40;
    const specs: [4]KvPagerMod.KvLayerSpec = @splat(.{ .window = 0 });
    var pager = try KvPagerMod.KvPager.init(allocator, null, null, .int8_per32, &specs, 2, n_blocks + 4, (n_blocks + 4) * 16, 1, 16);
    defer pager.deinit();
    pager.block_bytes = blk_bytes;

    var layer_vram: [4][]u8 = undefined;
    for (0..4) |l| {
        layer_vram[l] = try allocator.alloc(u8, (n_blocks + 4) * blk_bytes);
        @memset(layer_vram[l], 0);
    }
    defer for (layer_vram) |b| allocator.free(b);

    // 8 RAM slots (< 40 blocks) forces 32 disk spills and multi-wave pipelined restore!
    var store = try KvOffloadStore.init(allocator, null, null, .{
        .block_bytes = blk_bytes,
        .num_tracked_layers = 4,
        .num_ram_slots = 8,
        .disk_path = disk_path,
    });
    defer store.deinit();
    store.attachHostEmuVram(&layer_vram);

    try std.testing.expectEqual(@as(usize, vpage.DISK_ALIGN), store.slot_bytes);
    try std.testing.expectEqual(@as(usize, 0), @intFromPtr(store.host_ram_emu.?.ptr) & (vpage.DISK_ALIGN - 1));

    const tracked = [_]usize{ 0, 1, 2, 3 };
    try pager.ensureRangeAllLayers(0, 0, n_blocks * 16);
    for (0..n_blocks) |lb| {
        for (tracked) |l| {
            const pb = pager.host_tables[l][lb];
            testFillBlock(layer_vram[l][@as(usize, pb) * blk_bytes ..][0..blk_bytes], l, lb, 0x9999);
        }
    }

    var swapped = try store.offloadSeqToRam(allocator, &pager, &tracked, 0, n_blocks);
    errdefer store.freeSwappedSeq(allocator, &swapped);
    try std.testing.expectEqual(@as(u64, 32), store.stats.spills_to_disk);
    try std.testing.expectEqual(@as(usize, n_blocks + 4), pager.freeBlocksRemaining(0));

    for (layer_vram) |b| @memset(b, 0xCC);

    try store.restoreSeqFromRam(allocator, &pager, &tracked, null, 0, &swapped);
    try std.testing.expectEqual(@as(u64, 32), store.stats.loads_from_disk);
    try std.testing.expectEqual(@as(usize, 8), store.freeRamSlots());

    const max_l = pager.maxLogicalBlocksForLayer(0);
    for (0..n_blocks) |lb| {
        for (tracked) |l| {
            const pb = pager.host_tables[l][lb % max_l];
            try testExpectBlock(layer_vram[l][@as(usize, pb) * blk_bytes ..][0..blk_bytes], l, lb, 0x9999);
        }
    }
    pager.freeSequence(0);
}
