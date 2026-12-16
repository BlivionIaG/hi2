const std = @import("std");
const builtin = @import("builtin");
const linux = std.os.linux;
const abi = @import("abi");
const util = @import("util");
const hal = @import("../hal/hal.zig");

pub const PageId = u32;
pub const NONE: u32 = std.math.maxInt(u32);

pub const Tier = enum(u8) {
    none,
    vram,
    ram,
    disk,
};

pub const TransferKind = enum(u8) {
    idle,
    h2d,
    d2h,
};

pub const SlruSeg = enum(u8) {
    none,
    probationary,
    protected,
};

pub const PageEntry = struct {
    tier: Tier = .none,
    transfer: TransferKind = .idle,
    dirty: bool = false,
    has_disk: bool = false,
    pin_count: u16 = 0,
    vram_slot: u32 = NONE,
    ram_slot: u32 = NONE,
    disk_offset: u64 = 0,
    inflight_sig: ?hal.Signal = null,
    inflight_batch_id: u32 = NONE,
};

pub const VramSlotMeta = struct {
    page_id: u32 = NONE,
    seg: SlruSeg = .none,
    prev: u32 = NONE,
    next: u32 = NONE,
};

pub const Stats = struct {
    hits_vram: u64 = 0,
    misses_h2d: u64 = 0,
    prefetches_issued: u64 = 0,
    evictions_clean: u64 = 0,
    evictions_dirty_d2h: u64 = 0,
    evictions_disk: u64 = 0,
    bytes_h2d: u64 = 0,
    bytes_d2h: u64 = 0,
    bytes_disk_read: u64 = 0,
    bytes_disk_write: u64 = 0,
};

pub const PoolConfig = struct {
    dev_idx: u32 = 0,
    page_bytes: usize,
    num_pages: usize,
    num_vram_slots: usize,
    num_ram_slots: usize,
    protected_ratio_pct: u8 = 75,
    disk_fd: ?linux.fd_t = null,
    vram_kind: hal.MemKind = .device_cached,
};

pub const DISK_ALIGN: usize = 4096;

pub fn alignDiskSize(n: usize) usize {
    return std.mem.alignForward(usize, n, DISK_ALIGN);
}

pub fn isDiskAligned(ptr: [*]const u8, len: usize, offset: u64) bool {
    return ((@intFromPtr(ptr) | len | @as(usize, @truncate(offset))) & (DISK_ALIGN - 1)) == 0;
}

pub const OpenedDiskFile = struct {
    fd: linux.fd_t,
    direct: bool,
};

pub fn openDirectOrBuffered(path_z: [*:0]const u8) !OpenedDiskFile {
    const fd_rc = linux.open(
        path_z,
        .{ .ACCMODE = .RDWR, .CREAT = true, .EXCL = true, .NOFOLLOW = true, .CLOEXEC = true },
        0o600,
    );
    if (linux.errno(fd_rc) != .SUCCESS) return error.OpenFailed;
    const fd: linux.fd_t = @intCast(fd_rc);

    const get_rc = linux.fcntl(fd, linux.F.GETFL, 0);
    if (linux.errno(get_rc) == .SUCCESS) {
        const direct_flag: u32 = @bitCast(linux.O{ .DIRECT = true });
        const set_rc = linux.fcntl(fd, linux.F.SETFL, get_rc | @as(usize, direct_flag));
        if (linux.errno(set_rc) == .SUCCESS) {
            return .{ .fd = fd, .direct = true };
        }
    }
    return .{ .fd = fd, .direct = false };
}

pub fn preadExactFd(fd: linux.fd_t, dst: []u8, offset: u64) !void {
    return util.common.preadExactFd(fd, dst, offset);
}

pub const pwriteExactFd = util.common.pwriteExactFd;

/// Reusable `io_uring` helper (`QD=32..64`) with `IORING_REGISTER_BUFFERS` fixed-buffer support
/// in <= 1 GiB chunks and automatic fallback to `pread`/`pwrite` if `IoUring.init` fails.
pub const DirectIoRing = struct {
    pub const RING_ENTRIES: u16 = 64;
    pub const WAVE_QD: usize = 32;
    pub const MAX_BATCH_QD: usize = 64;
    pub const FIXED_CHUNK_BYTES: usize = 1024 * 1024 * 1024;

    pub const OpKind = enum { read, write };
    pub const IoOp = struct {
        op: OpKind,
        buf: [*]u8,
        len: usize,
        offset: u64,
    };

    allocator: std.mem.Allocator,
    ring: ?linux.IoUring = null,
    reg_iovecs: []std.posix.iovec = &.{},
    buffers_registered: bool = false,

    pub fn init(allocator: std.mem.Allocator) DirectIoRing {
        const ring_opt: ?linux.IoUring = linux.IoUring.init(RING_ENTRIES, 0) catch null;
        return .{
            .allocator = allocator,
            .ring = ring_opt,
        };
    }

    pub fn deinit(self: *DirectIoRing) void {
        if (self.ring) |*r| {
            if (self.buffers_registered) {
                r.unregister_buffers() catch {};
                self.buffers_registered = false;
            }
            r.deinit();
            self.ring = null;
        }
        if (self.reg_iovecs.len > 0) {
            self.allocator.free(self.reg_iovecs);
            self.reg_iovecs = &.{};
        }
    }

    pub fn registerBuffer(self: *DirectIoRing, base: [*]u8, total_len: usize) void {
        const r = &(self.ring orelse return);
        if (total_len == 0 or ((@intFromPtr(base) | total_len) & (DISK_ALIGN - 1)) != 0) return;

        if (self.buffers_registered) {
            r.unregister_buffers() catch {};
            self.buffers_registered = false;
        }
        if (self.reg_iovecs.len > 0) {
            self.allocator.free(self.reg_iovecs);
            self.reg_iovecs = &.{};
        }

        const n_chunks = (total_len + FIXED_CHUNK_BYTES - 1) / FIXED_CHUNK_BYTES;
        const iovs = self.allocator.alloc(std.posix.iovec, n_chunks) catch return;
        var pos: usize = 0;
        for (0..n_chunks) |i| {
            const chunk_len = @min(total_len - pos, FIXED_CHUNK_BYTES);
            iovs[i] = .{
                .base = base + pos,
                .len = chunk_len,
            };
            pos += chunk_len;
        }
        r.register_buffers(iovs) catch {
            self.allocator.free(iovs);
            return;
        };
        self.reg_iovecs = iovs;
        self.buffers_registered = true;
    }

    fn findRegisteredChunk(self: *const DirectIoRing, ptr: [*]const u8, len: usize) ?u16 {
        if (!self.buffers_registered or len == 0) return null;
        const addr = @intFromPtr(ptr);
        const end = addr +% len;
        if (end < addr) return null;
        for (self.reg_iovecs, 0..) |iov, idx| {
            const c_start = @intFromPtr(iov.base);
            const c_end = c_start + iov.len;
            if (addr >= c_start and end <= c_end) {
                return @intCast(idx);
            }
        }
        return null;
    }

    fn execFallbackOp(fd: linux.fd_t, io_op: IoOp) !void {
        switch (io_op.op) {
            .read => try preadExactFd(fd, io_op.buf[0..io_op.len], io_op.offset),
            .write => try pwriteExactFd(fd, io_op.buf[0..io_op.len], io_op.offset),
        }
    }

    /// Submits up to `RING_ENTRIES` ops asynchronously into `io_uring`.
    /// Returns the number of pending CQEs for `waitBatch` (0 when synchronous fallback ran).
    pub fn submitBatchAsync(self: *DirectIoRing, fd: linux.fd_t, ops: []const IoOp) !usize {
        if (ops.len == 0) return 0;
        const r = &(self.ring orelse {
            for (ops) |op| try execFallbackOp(fd, op);
            return 0;
        });
        if (ops.len > RING_ENTRIES) return error.BatchTooLarge;

        for (ops, 0..) |op, idx| {
            if (self.findRegisteredChunk(op.buf, op.len)) |buf_idx| {
                var iov = std.posix.iovec{ .base = op.buf, .len = op.len };
                _ = switch (op.op) {
                    .read => try r.read_fixed(@intCast(idx), fd, &iov, op.offset, buf_idx),
                    .write => try r.write_fixed(@intCast(idx), fd, &iov, op.offset, buf_idx),
                };
            } else {
                _ = switch (op.op) {
                    .read => try r.read(@intCast(idx), fd, .{ .buffer = op.buf[0..op.len] }, op.offset),
                    .write => try r.write(@intCast(idx), fd, op.buf[0..op.len], op.offset),
                };
            }
        }
        _ = try r.submit();
        return ops.len;
    }

    pub fn waitBatch(self: *DirectIoRing, fd: linux.fd_t, ops: []const IoOp, pending_count: usize) !void {
        if (pending_count == 0) return;
        const r = &(self.ring orelse return);

        var cqes: [RING_ENTRIES]linux.io_uring_cqe = undefined;
        var done: usize = 0;
        var first_err: ?anyerror = null;
        while (done < pending_count) {
            const n = r.copy_cqes(&cqes, 1) catch |err| {
                if (first_err == null) first_err = err;
                break;
            };
            for (cqes[0..n]) |cqe| {
                done += 1;
                const idx: usize = @intCast(cqe.user_data);
                const op = ops[idx];
                if (cqe.res < 0) {
                    const neg_err: linux.E = @fromBackingInt(@intCast(@as(u16, @intCast(-cqe.res))));
                    if (neg_err == .INTR or neg_err == .AGAIN) {
                        execFallbackOp(fd, op) catch |err| {
                            if (first_err == null) first_err = err;
                        };
                    } else if (first_err == null) {
                        first_err = if (op.op == .read) error.ReadFailed else error.WriteFailed;
                    }
                } else {
                    const got: usize = @intCast(cqe.res);
                    if (got < op.len) {
                        if (got == 0) {
                            if (first_err == null) {
                                first_err = if (op.op == .read) error.UnexpectedEof else error.WriteFailed;
                            }
                        } else {
                            const rem = IoOp{
                                .op = op.op,
                                .buf = op.buf + got,
                                .len = op.len - got,
                                .offset = op.offset + got,
                            };
                            execFallbackOp(fd, rem) catch |err| {
                                if (first_err == null) first_err = err;
                            };
                        }
                    }
                }
            }
        }
        if (first_err) |err| return err;
    }

    pub fn submitAndWaitBatch(self: *DirectIoRing, fd: linux.fd_t, ops: []const IoOp) !void {
        var pos: usize = 0;
        while (pos < ops.len) {
            const take = @min(ops.len - pos, MAX_BATCH_QD);
            const chunk = ops[pos .. pos + take];
            const pending = try self.submitBatchAsync(fd, chunk);
            try self.waitBatch(fd, chunk, pending);
            pos += take;
        }
    }
};

/// Shared 3-tier virtual page pool (VRAM <-> Pinned Host RAM <-> Disk) with scan-resistant
/// SLRU eviction, AQL/HIP signal pin-guards, and cross-queue async DMA overlap.
/// Supports both KV blocks and MoE expert slabs without touching compute kernels.
pub const VirtualPagePool = struct {
    pub const BLIT_DESC_RING_CAP: usize = 4096;

    const InflightBatch = struct {
        sig: hal.Signal,
        page_start: usize,
        page_count: usize,
        desc_start: usize,
        desc_count: usize,
        seq: u64,
    };

    allocator: std.mem.Allocator,
    device: ?hal.DeviceHAL,
    q_copy: ?hal.QueueHandle,
    cfg: PoolConfig,
    prot_cap: usize,

    vram_buf: ?hal.GpuBuf = null,
    ram_buf: ?hal.GpuBuf = null,
    blit_desc_buf: ?hal.GpuBuf = null,
    blit_desc_pos: usize = 0,
    io_ring: ?DirectIoRing = null,
    host_vram_emu: ?[]u8 = null,
    host_ram_emu: ?[]align(DISK_ALIGN) u8 = null,

    entries: []PageEntry,
    vram_slots: []VramSlotMeta,
    vram_free: []u32,
    vram_free_len: usize,
    ram_free: []u32,
    ram_free_len: usize,
    inflight_pages: std.ArrayList(u32) = .empty,
    inflight_batches: std.ArrayList(InflightBatch) = .empty,
    inflight_batch_pages: std.ArrayList(u32) = .empty,
    next_batch_seq: u64 = 1,
    scratch_ops: std.ArrayList(DirectIoRing.IoOp) = .empty,
    scratch_staged_pids: std.ArrayList(PageId) = .empty,
    scratch_miss_pids: std.ArrayList(PageId) = .empty,
    scratch_miss_descs: std.ArrayList(abi.Hix2BlitDesc) = .empty,
    scratch_wait_sigs: std.ArrayList(hal.Signal) = .empty,

    prob_head: u32 = NONE,
    prob_tail: u32 = NONE,
    prob_len: usize = 0,
    prot_head: u32 = NONE,
    prot_tail: u32 = NONE,
    prot_len: usize = 0,

    stats: Stats = .{},

    pub fn init(
        allocator: std.mem.Allocator,
        device: ?hal.DeviceHAL,
        q_copy: ?hal.QueueHandle,
        cfg: PoolConfig,
    ) !VirtualPagePool {
        if (cfg.page_bytes == 0 or (cfg.page_bytes & 255) != 0) return error.InvalidAlignment;
        if (cfg.num_pages == 0 or cfg.num_vram_slots == 0) return error.InvalidArgs;

        const prot_cap: usize = if (cfg.num_vram_slots >= 2)
            @min(cfg.num_vram_slots - 1, @max(@as(usize, 1), (cfg.num_vram_slots * cfg.protected_ratio_pct) / 100))
        else
            0;

        var self = VirtualPagePool{
            .allocator = allocator,
            .device = device,
            .q_copy = q_copy,
            .cfg = cfg,
            .prot_cap = prot_cap,
            .entries = try allocator.alloc(PageEntry, cfg.num_pages),
            .vram_slots = try allocator.alloc(VramSlotMeta, cfg.num_vram_slots),
            .vram_free = try allocator.alloc(u32, cfg.num_vram_slots),
            .vram_free_len = cfg.num_vram_slots,
            .ram_free = try allocator.alloc(u32, cfg.num_ram_slots),
            .ram_free_len = cfg.num_ram_slots,
        };
        errdefer {
            allocator.free(self.entries);
            allocator.free(self.vram_slots);
            allocator.free(self.vram_free);
            allocator.free(self.ram_free);
        }

        @memset(self.entries, .{});
        @memset(self.vram_slots, .{});
        for (0..cfg.num_vram_slots) |s| {
            self.vram_free[s] = @intCast(cfg.num_vram_slots - 1 - s);
        }
        for (0..cfg.num_ram_slots) |s| {
            self.ram_free[s] = @intCast(cfg.num_ram_slots - 1 - s);
        }

        const vram_bytes = cfg.num_vram_slots * cfg.page_bytes;
        const ram_bytes = cfg.num_ram_slots * cfg.page_bytes;
        if (device) |dev| {
            self.vram_buf = try dev.allocMem(cfg.dev_idx, vram_bytes, cfg.vram_kind);
            errdefer if (self.vram_buf) |vb| dev.freeMem(vb);
            if (ram_bytes > 0) {
                self.ram_buf = try dev.allocMem(cfg.dev_idx, ram_bytes, .host_pinned);
            }
            errdefer if (self.ram_buf) |rb| dev.freeMem(rb);
            self.blit_desc_buf = try dev.allocMem(cfg.dev_idx, BLIT_DESC_RING_CAP * @sizeOf(abi.Hix2BlitDesc), .host_pinned);
        } else {
            self.host_vram_emu = try allocator.alloc(u8, vram_bytes);
            errdefer if (self.host_vram_emu) |hv| allocator.free(hv);
            @memset(self.host_vram_emu.?, 0);
            if (ram_bytes > 0) {
                const hre = try allocator.alignedAlloc(u8, .fromByteUnits(DISK_ALIGN), ram_bytes);
                @memset(hre, 0);
                self.host_ram_emu = hre;
            }
        }
        if (cfg.disk_fd != null) {
            var ring = DirectIoRing.init(allocator);
            const reg_base: ?[*]u8 = if (self.ram_buf) |rb| rb.host_ptr else if (self.host_ram_emu) |hr| hr.ptr else null;
            if (reg_base) |base| {
                ring.registerBuffer(base, ram_bytes);
            }
            self.io_ring = ring;
        }
        return self;
    }

    pub fn deinit(self: *VirtualPagePool) void {
        self.drainAll() catch {};
        if (self.io_ring) |*ir| ir.deinit();
        self.inflight_pages.deinit(self.allocator);
        self.inflight_batches.deinit(self.allocator);
        self.inflight_batch_pages.deinit(self.allocator);
        self.scratch_ops.deinit(self.allocator);
        self.scratch_staged_pids.deinit(self.allocator);
        self.scratch_miss_pids.deinit(self.allocator);
        self.scratch_miss_descs.deinit(self.allocator);
        self.scratch_wait_sigs.deinit(self.allocator);
        if (self.device) |dev| {
            if (self.blit_desc_buf) |db| dev.freeMem(db);
            if (self.ram_buf) |rb| dev.freeMem(rb);
            if (self.vram_buf) |vb| dev.freeMem(vb);
        } else {
            if (self.host_ram_emu) |hr| self.allocator.free(hr);
            if (self.host_vram_emu) |hv| self.allocator.free(hv);
        }
        self.allocator.free(self.entries);
        self.allocator.free(self.vram_slots);
        self.allocator.free(self.vram_free);
        self.allocator.free(self.ram_free);
    }

    pub fn vramSlotVa(self: *const VirtualPagePool, slot: u32) u64 {
        std.debug.assert(slot < self.cfg.num_vram_slots);
        const off = @as(u64, slot) * self.cfg.page_bytes;
        if (self.vram_buf) |vb| return vb.va + off;
        return @intFromPtr(self.host_vram_emu.?.ptr) + off;
    }

    pub fn ramSlotVa(self: *const VirtualPagePool, slot: u32) u64 {
        std.debug.assert(slot < self.cfg.num_ram_slots);
        const off = @as(u64, slot) * self.cfg.page_bytes;
        if (self.ram_buf) |rb| return rb.va + off;
        return @intFromPtr(self.host_ram_emu.?.ptr) + off;
    }

    pub fn ramSlotSlice(self: *VirtualPagePool, slot: u32) ?[]u8 {
        if (slot >= self.cfg.num_ram_slots) return null;
        const off = @as(usize, slot) * self.cfg.page_bytes;
        if (self.ram_buf) |rb| {
            const hp = rb.host_ptr orelse return null;
            return hp[off .. off + self.cfg.page_bytes];
        }
        if (self.host_ram_emu) |hr| return hr[off .. off + self.cfg.page_bytes];
        return null;
    }

    pub fn vramSlotEmuSlice(self: *VirtualPagePool, slot: u32) ?[]u8 {
        if (slot >= self.cfg.num_vram_slots) return null;
        const hr = self.host_vram_emu orelse return null;
        const off = @as(usize, slot) * self.cfg.page_bytes;
        return hr[off .. off + self.cfg.page_bytes];
    }

    pub fn allocRamSlot(self: *VirtualPagePool) !u32 {
        if (self.ram_free_len == 0) return error.OutOfMemory;
        self.ram_free_len -= 1;
        return self.ram_free[self.ram_free_len];
    }

    pub fn freeRamSlot(self: *VirtualPagePool, slot: u32) void {
        if (slot == NONE or slot >= self.cfg.num_ram_slots) return;
        std.debug.assert(self.ram_free_len < self.cfg.num_ram_slots);
        self.ram_free[self.ram_free_len] = slot;
        self.ram_free_len += 1;
    }

    pub fn bindRamPage(self: *VirtualPagePool, page_id: PageId, ram_slot: u32, dirty: bool) void {
        std.debug.assert(page_id < self.cfg.num_pages and ram_slot < self.cfg.num_ram_slots);
        const e = &self.entries[page_id];
        e.tier = .ram;
        e.transfer = .idle;
        e.dirty = dirty;
        e.ram_slot = ram_slot;
    }

    pub fn bindDiskPage(self: *VirtualPagePool, page_id: PageId, disk_offset: u64) void {
        std.debug.assert(page_id < self.cfg.num_pages);
        const e = &self.entries[page_id];
        e.tier = .disk;
        e.transfer = .idle;
        e.dirty = false;
        e.has_disk = true;
        e.disk_offset = disk_offset;
    }

    pub fn markDirty(self: *VirtualPagePool, page_id: PageId) void {
        std.debug.assert(page_id < self.cfg.num_pages);
        self.entries[page_id].dirty = true;
    }

    pub fn pin(self: *VirtualPagePool, page_id: PageId) void {
        std.debug.assert(page_id < self.cfg.num_pages);
        self.entries[page_id].pin_count +|= 1;
    }

    pub fn unpin(self: *VirtualPagePool, page_id: PageId) void {
        std.debug.assert(page_id < self.cfg.num_pages);
        if (self.entries[page_id].pin_count > 0) {
            self.entries[page_id].pin_count -= 1;
        }
    }

    // -----------------------------------------------------------------------
    // O(1) Intrusive SLRU (Probationary + Protected queues over vram_slots)
    // -----------------------------------------------------------------------

    fn slruUnlink(self: *VirtualPagePool, slot: u32) void {
        const m = &self.vram_slots[slot];
        if (m.seg == .none) return;
        const head: *u32 = if (m.seg == .probationary) &self.prob_head else &self.prot_head;
        const tail: *u32 = if (m.seg == .probationary) &self.prob_tail else &self.prot_tail;
        const len_p: *usize = if (m.seg == .probationary) &self.prob_len else &self.prot_len;

        if (m.prev != NONE) {
            self.vram_slots[m.prev].next = m.next;
        } else {
            head.* = m.next;
        }
        if (m.next != NONE) {
            self.vram_slots[m.next].prev = m.prev;
        } else {
            tail.* = m.prev;
        }
        m.prev = NONE;
        m.next = NONE;
        m.seg = .none;
        len_p.* -= 1;
    }

    fn slruInsertHead(self: *VirtualPagePool, slot: u32, seg: SlruSeg) void {
        std.debug.assert(seg != .none);
        const m = &self.vram_slots[slot];
        std.debug.assert(m.seg == .none);
        const head: *u32 = if (seg == .probationary) &self.prob_head else &self.prot_head;
        const tail: *u32 = if (seg == .probationary) &self.prob_tail else &self.prot_tail;
        const len_p: *usize = if (seg == .probationary) &self.prob_len else &self.prot_len;

        m.seg = seg;
        m.prev = NONE;
        m.next = head.*;
        if (head.* != NONE) {
            self.vram_slots[head.*].prev = slot;
        } else {
            tail.* = slot;
        }
        head.* = slot;
        len_p.* += 1;
    }

    fn slruInsertProbHead(self: *VirtualPagePool, slot: u32) void {
        self.slruInsertHead(slot, .probationary);
    }

    /// Promotes hits in probationary -> protected (demoting protected tail if over cap),
    /// and moves protected hits to protected head.
    pub fn touch(self: *VirtualPagePool, page_id: PageId) void {
        std.debug.assert(page_id < self.cfg.num_pages);
        const slot = self.entries[page_id].vram_slot;
        if (slot == NONE) return;
        const seg = self.vram_slots[slot].seg;
        if (seg == .protected) {
            if (self.prot_head != slot) {
                self.slruUnlink(slot);
                self.slruInsertHead(slot, .protected);
            }
            return;
        }
        if (seg == .probationary and self.prot_cap > 0) {
            self.slruUnlink(slot);
            self.slruInsertHead(slot, .protected);
            if (self.prot_len > self.prot_cap) {
                const demote = self.prot_tail;
                if (demote != NONE) {
                    self.slruUnlink(demote);
                    self.slruInsertHead(demote, .probationary);
                }
            }
            return;
        }
        if (seg == .probationary and self.prob_head != slot) {
            self.slruUnlink(slot);
            self.slruInsertHead(slot, .probationary);
        }
    }

    // -----------------------------------------------------------------------
    // Async Transfer Tracking & Completion
    // -----------------------------------------------------------------------

    fn completeTransfer(self: *VirtualPagePool, page_id: PageId) void {
        const e = &self.entries[page_id];
        if (e.inflight_sig) |sig| {
            if (self.device) |dev| dev.freeSignal(self.cfg.dev_idx, sig);
            e.inflight_sig = null;
        }
        switch (e.transfer) {
            .h2d => {
                e.transfer = .idle;
                e.tier = .vram;
                if (e.vram_slot != NONE and self.vram_slots[e.vram_slot].seg == .none) {
                    self.slruInsertProbHead(e.vram_slot);
                }
            },
            .d2h => {
                e.transfer = .idle;
                const slot = e.vram_slot;
                if (slot != NONE) {
                    self.slruUnlink(slot);
                    self.vram_slots[slot] = .{};
                    self.vram_free[self.vram_free_len] = slot;
                    self.vram_free_len += 1;
                    e.vram_slot = NONE;
                }
                e.tier = if (e.ram_slot != NONE) .ram else if (e.has_disk) .disk else .none;
            },
            .idle => {},
        }
    }

    fn completeBatch(self: *VirtualPagePool, batch_idx: usize) void {
        const b = self.inflight_batches.items[batch_idx];
        if (self.device) |dev| dev.freeSignal(self.cfg.dev_idx, b.sig);
        const pages = self.inflight_batch_pages.items[b.page_start .. b.page_start + b.page_count];
        for (pages) |pid| {
            const e = &self.entries[pid];
            e.inflight_sig = null;
            e.inflight_batch_id = NONE;
            if (e.transfer == .h2d) {
                e.transfer = .idle;
                e.tier = .vram;
                if (e.vram_slot != NONE and self.vram_slots[e.vram_slot].seg == .none) {
                    self.slruInsertProbHead(e.vram_slot);
                }
            }
        }
        if (b.page_count > 0) {
            const total_len = self.inflight_batch_pages.items.len;
            const rm_end = b.page_start + b.page_count;
            if (rm_end < total_len) {
                std.mem.copyForwards(
                    u32,
                    self.inflight_batch_pages.items[b.page_start .. total_len - b.page_count],
                    self.inflight_batch_pages.items[rm_end..total_len],
                );
            }
            self.inflight_batch_pages.items.len = total_len - b.page_count;
            for (self.inflight_batches.items, 0..) |*ib, bi| {
                if (bi != batch_idx and ib.page_start > b.page_start) {
                    ib.page_start -= b.page_count;
                }
            }
        }
        _ = self.inflight_batches.swapRemove(batch_idx);
        if (batch_idx < self.inflight_batches.items.len) {
            const moved = self.inflight_batches.items[batch_idx];
            const moved_pages = self.inflight_batch_pages.items[moved.page_start .. moved.page_start + moved.page_count];
            for (moved_pages) |pid| {
                if (self.entries[pid].inflight_batch_id != NONE) {
                    self.entries[pid].inflight_batch_id = @intCast(batch_idx);
                }
            }
        }
        if (self.inflight_batches.items.len == 0) {
            self.inflight_batch_pages.clearRetainingCapacity();
        }
    }

    fn waitBatchTransfer(self: *VirtualPagePool, batch_idx: usize) !void {
        if (self.device) |dev| {
            const q = self.q_copy orelse return error.InvalidGpu;
            var sig = self.inflight_batches.items[batch_idx].sig;
            try dev.waitSignal(q, &sig, 30_000_000_000);
        }
        self.completeBatch(batch_idx);
    }

    fn findOverlappingBatch(self: *const VirtualPagePool, start: usize, count: usize) ?usize {
        const end = start + count;
        var best_bi: ?usize = null;
        var best_seq: u64 = std.math.maxInt(u64);
        for (self.inflight_batches.items, 0..) |b, bi| {
            const b_end = b.desc_start + b.desc_count;
            if (b.desc_start < end and start < b_end and b.seq < best_seq) {
                best_seq = b.seq;
                best_bi = bi;
            }
        }
        return best_bi;
    }

    /// Reaps any finished async H2D/D2H transfers without blocking.
    pub fn pollCompletions(self: *VirtualPagePool) void {
        const dev = self.device orelse return;
        var i: usize = 0;
        while (i < self.inflight_pages.items.len) {
            const pid = self.inflight_pages.items[i];
            const e = &self.entries[pid];
            if (e.transfer == .idle) {
                _ = self.inflight_pages.swapRemove(i);
                continue;
            }
            const done = if (e.inflight_sig) |*sig| dev.pollSignal(sig) else true;
            if (done) {
                self.completeTransfer(pid);
                _ = self.inflight_pages.swapRemove(i);
            } else {
                i += 1;
            }
        }
        var bi: usize = 0;
        while (bi < self.inflight_batches.items.len) {
            var sig = self.inflight_batches.items[bi].sig;
            if (dev.pollSignal(&sig)) {
                self.completeBatch(bi);
            } else {
                bi += 1;
            }
        }
    }

    fn waitPageTransfer(self: *VirtualPagePool, page_id: PageId) !void {
        const e = &self.entries[page_id];
        if (e.transfer == .idle) return;
        if (e.inflight_sig == null and e.inflight_batch_id != NONE) {
            try self.waitBatchTransfer(e.inflight_batch_id);
            return;
        }
        if (self.device) |dev| {
            if (e.inflight_sig) |*sig| {
                const q = self.q_copy orelse return error.InvalidGpu;
                try dev.waitSignal(q, sig, 30_000_000_000);
            }
        }
        self.completeTransfer(page_id);
        for (self.inflight_pages.items, 0..) |pid, idx| {
            if (pid == page_id) {
                _ = self.inflight_pages.swapRemove(idx);
                break;
            }
        }
    }

    pub fn drainAll(self: *VirtualPagePool) !void {
        while (self.inflight_pages.items.len > 0) {
            const pid = self.inflight_pages.items[self.inflight_pages.items.len - 1];
            try self.waitPageTransfer(pid);
        }
        while (self.inflight_batches.items.len > 0) {
            try self.waitBatchTransfer(self.inflight_batches.items.len - 1);
        }
    }

    // -----------------------------------------------------------------------
    // Eviction & Allocation
    // -----------------------------------------------------------------------

    fn findEvictCandidateInSeg(self: *const VirtualPagePool, tail: u32) ?u32 {
        var cur = tail;
        while (cur != NONE) {
            const m = self.vram_slots[cur];
            const pid = m.page_id;
            if (pid != NONE) {
                const e = self.entries[pid];
                if (e.pin_count == 0 and e.transfer == .idle) return cur;
            }
            cur = m.prev;
        }
        return null;
    }

    pub fn evictOneVramSlot(self: *VirtualPagePool) !u32 {
        self.pollCompletions();

        // Wait on an in-flight D2H if one is about to free a slot before evicting another page.
        if (self.vram_free_len == 0) {
            for (self.inflight_pages.items) |pid| {
                if (self.entries[pid].transfer == .d2h) {
                    try self.waitPageTransfer(pid);
                    break;
                }
            }
        }
        if (self.vram_free_len > 0) {
            self.vram_free_len -= 1;
            return self.vram_free[self.vram_free_len];
        }

        const cand = self.findEvictCandidateInSeg(self.prob_tail) orelse
            self.findEvictCandidateInSeg(self.prot_tail) orelse blk: {
            // Drain an idle-able in-flight H2D transfer if all remaining pages are busy/pinned.
            var waited = false;
            for (self.inflight_pages.items) |pid| {
                if (self.entries[pid].transfer == .h2d and self.entries[pid].pin_count == 0) {
                    try self.waitPageTransfer(pid);
                    waited = true;
                    break;
                }
            }
            if (!waited and self.inflight_batches.items.len > 0) {
                try self.waitBatchTransfer(0);
            }
            break :blk self.findEvictCandidateInSeg(self.prob_tail) orelse
                self.findEvictCandidateInSeg(self.prot_tail) orelse
                return error.AllSlotsPinned;
        };

        const victim_pid = self.vram_slots[cand].page_id;
        try self.evictSpecificPageToLowerTier(victim_pid, true);
        if (self.vram_free_len == 0) return error.OutOfMemory;
        self.vram_free_len -= 1;
        return self.vram_free[self.vram_free_len];
    }

    fn allocOrEvictVramSlot(self: *VirtualPagePool) !u32 {
        if (self.vram_free_len > 0) {
            self.vram_free_len -= 1;
            return self.vram_free[self.vram_free_len];
        }
        return self.evictOneVramSlot();
    }

    fn evictSpecificPageToLowerTier(self: *VirtualPagePool, page_id: PageId, sync_wait: bool) !void {
        const e = &self.entries[page_id];
        if (e.pin_count > 0) return error.PagePinned;
        if (e.transfer != .idle) try self.waitPageTransfer(page_id);
        if (e.tier != .vram or e.vram_slot == NONE) return;

        const vslot = e.vram_slot;
        if (!e.dirty and e.ram_slot != NONE) {
            self.slruUnlink(vslot);
            self.vram_slots[vslot] = .{};
            self.vram_free[self.vram_free_len] = vslot;
            self.vram_free_len += 1;
            e.vram_slot = NONE;
            e.tier = .ram;
            self.stats.evictions_clean += 1;
            return;
        }
        if (!e.dirty and e.has_disk and self.cfg.disk_fd != null) {
            self.slruUnlink(vslot);
            self.vram_slots[vslot] = .{};
            self.vram_free[self.vram_free_len] = vslot;
            self.vram_free_len += 1;
            e.vram_slot = NONE;
            e.tier = .disk;
            self.stats.evictions_clean += 1;
            return;
        }

        const rslot = if (e.ram_slot != NONE) e.ram_slot else try self.allocRamSlot();
        e.ram_slot = rslot;
        e.dirty = false;
        self.stats.evictions_dirty_d2h += 1;
        self.stats.bytes_d2h += self.cfg.page_bytes;

        if (self.device) |dev| {
            const q = self.q_copy orelse return error.InvalidGpu;
            var sig = try dev.allocSignal(self.cfg.dev_idx);
            errdefer dev.freeSignal(self.cfg.dev_idx, sig);
            try dev.submitCopyAsync(q, self.ramSlotVa(rslot), self.vramSlotVa(vslot), self.cfg.page_bytes, &sig);
            e.transfer = .d2h;
            e.inflight_sig = sig;
            try self.inflight_pages.append(self.allocator, page_id);
            if (sync_wait) try self.waitPageTransfer(page_id);
        } else {
            const src = self.vramSlotEmuSlice(vslot).?;
            const dst = self.ramSlotSlice(rslot).?;
            @memcpy(dst, src);
            self.slruUnlink(vslot);
            self.vram_slots[vslot] = .{};
            self.vram_free[self.vram_free_len] = vslot;
            self.vram_free_len += 1;
            e.vram_slot = NONE;
            e.tier = .ram;
        }
    }

    pub fn demoteToRam(self: *VirtualPagePool, page_id: PageId) !void {
        std.debug.assert(page_id < self.cfg.num_pages);
        try self.evictSpecificPageToLowerTier(page_id, false);
    }

    pub fn demoteRamToDisk(self: *VirtualPagePool, page_id: PageId, disk_offset: ?u64) !void {
        std.debug.assert(page_id < self.cfg.num_pages);
        const fd = self.cfg.disk_fd orelse return error.Unsupported;
        const e = &self.entries[page_id];
        if (e.transfer != .idle) try self.waitPageTransfer(page_id);
        if (e.ram_slot == NONE) return error.InvalidArgs;

        const off = disk_offset orelse if (e.has_disk) e.disk_offset else @as(u64, page_id) * self.cfg.page_bytes;
        const rslice = self.ramSlotSlice(e.ram_slot) orelse return error.Unsupported;
        try pwriteExactFd(fd, rslice, off);
        self.stats.evictions_disk += 1;
        self.stats.bytes_disk_write += self.cfg.page_bytes;

        self.freeRamSlot(e.ram_slot);
        e.ram_slot = NONE;
        e.has_disk = true;
        e.disk_offset = off;
        e.dirty = false;
        if (e.tier == .ram) e.tier = .disk;
    }

    fn containsPageId(ids: []const PageId, needle: PageId) bool {
        for (ids) |id| {
            if (id == needle) return true;
        }
        return false;
    }

    fn reclaimCleanRamSlotExcluding(self: *VirtualPagePool, exclude_pids: []const PageId) !void {
        self.pollCompletions();
        if (self.ram_free_len > 0) return;

        for (0..2) |attempt| {
            var picked: ?usize = null;
            for (self.entries, 0..) |cand, pid| {
                const pid_u32: PageId = @intCast(pid);
                if (containsPageId(exclude_pids, pid_u32)) continue;
                if (!cand.dirty and cand.has_disk and cand.ram_slot != NONE and cand.transfer == .idle) {
                    if (cand.tier == .ram and cand.pin_count == 0) {
                        picked = pid;
                        break;
                    }
                    if (picked == null and cand.tier == .vram) picked = pid;
                }
            }
            if (picked) |pid| {
                const cand = &self.entries[pid];
                self.freeRamSlot(cand.ram_slot);
                cand.ram_slot = NONE;
                if (cand.tier == .ram) cand.tier = .disk;
                return;
            }
            if (attempt == 0) {
                var waited = false;
                if (self.inflight_batches.items.len > 0) {
                    try self.waitBatchTransfer(0);
                    waited = true;
                } else {
                    for (self.inflight_pages.items) |ipid| {
                        if (self.entries[ipid].transfer == .h2d) {
                            try self.waitPageTransfer(ipid);
                            waited = true;
                            break;
                        }
                    }
                }
                if (!waited) break;
            }
        }
    }

    fn stageDiskToRam(self: *VirtualPagePool, page_id: PageId) !void {
        const e = &self.entries[page_id];
        if (e.ram_slot != NONE) return;
        const fd = self.cfg.disk_fd orelse return error.Unsupported;
        if (!e.has_disk) return error.InvalidArgs;
        if (self.ram_free_len == 0) try self.reclaimCleanRamSlotExcluding(&.{page_id});
        const rslot = try self.allocRamSlot();
        errdefer self.freeRamSlot(rslot);
        const dst = self.ramSlotSlice(rslot) orelse return error.Unsupported;
        try util.common.preadExactFd(fd, dst, e.disk_offset);
        self.stats.bytes_disk_read += self.cfg.page_bytes;
        e.ram_slot = rslot;
        if (e.tier == .disk) e.tier = .ram;
    }

    // -----------------------------------------------------------------------
    // H2D Prefetch & Residency Guarantee (Cross-Queue Barrier Overlap)
    // -----------------------------------------------------------------------

    /// Issues a non-blocking H2D promotion for a RAM/Disk page. Returns true if an H2D transfer started.
    pub fn prefetchH2D(self: *VirtualPagePool, page_id: PageId) !bool {
        std.debug.assert(page_id < self.cfg.num_pages);
        self.pollCompletions();
        const e = &self.entries[page_id];
        if (e.tier == .vram and e.transfer == .idle) return false;
        if (e.transfer == .h2d) return false;
        if (e.transfer == .d2h) try self.waitPageTransfer(page_id);
        if (e.tier == .vram and e.transfer == .idle) return false;

        if (e.ram_slot == NONE) {
            try self.stageDiskToRam(page_id);
        }

        const vslot = try self.allocOrEvictVramSlot();
        errdefer {
            self.vram_slots[vslot] = .{};
            self.vram_free[self.vram_free_len] = vslot;
            self.vram_free_len += 1;
        }

        e.vram_slot = vslot;
        self.vram_slots[vslot].page_id = page_id;
        self.stats.misses_h2d += 1;
        self.stats.prefetches_issued += 1;
        self.stats.bytes_h2d += self.cfg.page_bytes;

        if (self.device) |dev| {
            const q = self.q_copy orelse return error.InvalidGpu;
            var sig = try dev.allocSignal(self.cfg.dev_idx);
            errdefer dev.freeSignal(self.cfg.dev_idx, sig);
            try dev.submitCopyAsync(q, self.vramSlotVa(vslot), self.ramSlotVa(e.ram_slot), self.cfg.page_bytes, &sig);
            e.transfer = .h2d;
            e.inflight_sig = sig;
            try self.inflight_pages.append(self.allocator, page_id);
        } else {
            @memcpy(self.vramSlotEmuSlice(vslot).?, self.ramSlotSlice(e.ram_slot).?);
            e.tier = .vram;
            e.transfer = .idle;
            self.slruInsertProbHead(vslot);
        }
        return true;
    }

    /// Guarantees `page_id` is mapped in VRAM and visible to kernels on `q_compute`, inserting
    /// a hardware AQL/HIP barrier on `q_compute` if its async H2D copy is still in flight.
    pub fn ensureResident(self: *VirtualPagePool, page_id: PageId, q_compute: ?hal.QueueHandle) !u64 {
        std.debug.assert(page_id < self.cfg.num_pages);
        self.pollCompletions();
        const e = &self.entries[page_id];

        if (e.transfer == .d2h) {
            try self.waitPageTransfer(page_id);
        }

        if (e.tier == .vram and e.transfer == .idle) {
            self.stats.hits_vram += 1;
            self.touch(page_id);
            return self.vramSlotVa(e.vram_slot);
        }

        if (e.transfer != .h2d) {
            _ = try self.prefetchH2D(page_id);
        } else {
            // Re-poll once in case prefetch completed cleanly right before demand.
            self.pollCompletions();
        }

        if (e.transfer == .h2d) {
            if (self.device) |dev| {
                const sig = e.inflight_sig orelse return error.InvalidGpu;
                const qc = q_compute orelse return error.InvalidGpu;
                try dev.submitBarrier(qc, &.{sig}, null);
                // First residency enters probationary; subsequent hits promote to protected.
                if (self.vram_slots[e.vram_slot].seg == .none) {
                    self.slruInsertProbHead(e.vram_slot);
                }
            }
        }

        return self.vramSlotVa(e.vram_slot);
    }

    fn stageMissingFromDiskBatch(self: *VirtualPagePool, page_ids: []const PageId, allow_partial: bool) !void {
        const fd = self.cfg.disk_fd orelse return;
        self.scratch_ops.clearRetainingCapacity();
        self.scratch_staged_pids.clearRetainingCapacity();

        errdefer {
            for (self.scratch_staged_pids.items) |spid| {
                const se = &self.entries[spid];
                if (se.ram_slot != NONE) {
                    self.freeRamSlot(se.ram_slot);
                    se.ram_slot = NONE;
                    if (se.tier == .ram) se.tier = .disk;
                }
            }
        }

        for (page_ids) |pid| {
            const e = &self.entries[pid];
            if (e.tier == .vram or e.transfer != .idle or e.ram_slot != NONE) continue;
            if (!e.has_disk) return error.InvalidArgs;
            if (self.ram_free_len == 0) try self.reclaimCleanRamSlotExcluding(page_ids);
            if (self.ram_free_len == 0) {
                if (allow_partial) break;
                return error.OutOfMemory;
            }
            const rslot = try self.allocRamSlot();
            var rslot_owned = true;
            errdefer if (rslot_owned) self.freeRamSlot(rslot);
            const dst = self.ramSlotSlice(rslot) orelse return error.Unsupported;
            try self.scratch_staged_pids.append(self.allocator, pid);
            try self.scratch_ops.append(self.allocator, .{
                .op = .read,
                .buf = dst.ptr,
                .len = dst.len,
                .offset = e.disk_offset,
            });
            rslot_owned = false;
            e.ram_slot = rslot;
            if (e.tier == .disk) e.tier = .ram;
        }
        if (self.scratch_ops.items.len == 0) return;
        if (self.io_ring) |*ir| {
            try ir.submitAndWaitBatch(fd, self.scratch_ops.items);
        } else {
            for (self.scratch_ops.items) |op| {
                try preadExactFd(fd, op.buf[0..op.len], op.offset);
            }
        }
        self.stats.bytes_disk_read += self.scratch_ops.items.len * self.cfg.page_bytes;
    }

    fn submitBatchedH2dDescs(
        self: *VirtualPagePool,
        pids: []const PageId,
        descs: []const abi.Hix2BlitDesc,
        out_sigs: ?*std.ArrayList(hal.Signal),
    ) !void {
        if (descs.len == 0) return;
        const dev = self.device orelse return;
        const q = self.q_copy orelse return error.InvalidGpu;
        const desc_buf = self.blit_desc_buf orelse return error.OutOfMemory;
        const hp = desc_buf.host_ptr orelse return error.Unsupported;
        const ring: [*]abi.Hix2BlitDesc = @ptrCast(@alignCast(hp));

        var pos: usize = 0;
        while (pos < descs.len) {
            const take = @min(descs.len - pos, BLIT_DESC_RING_CAP);
            if (self.blit_desc_pos + take > BLIT_DESC_RING_CAP) {
                self.blit_desc_pos = 0;
            }
            const start = self.blit_desc_pos;
            self.pollCompletions();
            while (self.findOverlappingBatch(start, take)) |bi| {
                try self.waitBatchTransfer(bi);
            }
            @memcpy(ring[start .. start + take], descs[pos .. pos + take]);
            if (comptime builtin.cpu.arch == .x86_64) {
                asm volatile ("sfence" ::: .{ .memory = true });
            }
            const descs_va = desc_buf.va + @as(u64, start) * @sizeOf(abi.Hix2BlitDesc);
            self.blit_desc_pos = start + take;

            var sig = try dev.allocSignal(self.cfg.dev_idx);
            errdefer dev.freeSignal(self.cfg.dev_idx, sig);
            try dev.submitCopyBatchAsync(q, descs_va, 0, @intCast(take), &sig);

            const b_start = self.inflight_batch_pages.items.len;
            try self.inflight_batch_pages.appendSlice(self.allocator, pids[pos .. pos + take]);
            const batch_idx = self.inflight_batches.items.len;
            const seq = self.next_batch_seq;
            self.next_batch_seq += 1;
            try self.inflight_batches.append(self.allocator, .{
                .sig = sig,
                .page_start = b_start,
                .page_count = take,
                .desc_start = start,
                .desc_count = take,
                .seq = seq,
            });
            for (pids[pos .. pos + take]) |pid| {
                const e = &self.entries[pid];
                e.transfer = .h2d;
                e.inflight_sig = null;
                e.inflight_batch_id = @intCast(batch_idx);
            }
            if (out_sigs) |ws| {
                try ws.append(self.allocator, sig);
            }
            pos += take;
        }
    }

    fn appendUniqueSig(self: *VirtualPagePool, wait_sigs: *std.ArrayList(hal.Signal), sig: hal.Signal) !void {
        for (wait_sigs.items) |s| {
            if (s.handle_va == sig.handle_va) return;
        }
        try wait_sigs.append(self.allocator, sig);
    }

    /// Guarantees every page in `page_ids` is mapped in VRAM and visible to `q_compute`,
    /// batching Tier-3 disk reads via `DirectIoRing`, H2D copies into 1 `submitCopyBatchAsync`,
    /// and emitting 1 hardware barrier on `q_compute`. Writes each page's VRAM VA into `out_vas`.
    pub fn ensureManyResident(
        self: *VirtualPagePool,
        page_ids: []const PageId,
        q_compute: ?hal.QueueHandle,
        out_vas: []u64,
    ) !void {
        std.debug.assert(page_ids.len == out_vas.len);
        if (page_ids.len == 0) return;

        self.pollCompletions();
        for (page_ids) |pid| {
            std.debug.assert(pid < self.cfg.num_pages);
            if (self.entries[pid].transfer == .d2h) {
                try self.waitPageTransfer(pid);
            }
        }

        try self.stageMissingFromDiskBatch(page_ids, false);

        self.scratch_miss_pids.clearRetainingCapacity();
        self.scratch_miss_descs.clearRetainingCapacity();
        self.scratch_wait_sigs.clearRetainingCapacity();

        for (page_ids, 0..) |pid, i| {
            const e = &self.entries[pid];
            if (e.tier == .vram and e.transfer == .idle) {
                self.stats.hits_vram += 1;
                self.touch(pid);
                out_vas[i] = self.vramSlotVa(e.vram_slot);
                continue;
            }
            if (e.transfer == .h2d) {
                if (self.vram_slots[e.vram_slot].seg == .none) {
                    self.slruInsertProbHead(e.vram_slot);
                }
                out_vas[i] = self.vramSlotVa(e.vram_slot);
                continue;
            }
            // Already staged into miss_pids by an earlier duplicate entry in `page_ids`.
            if (e.vram_slot != NONE) {
                if (self.vram_slots[e.vram_slot].seg == .none) {
                    self.slruInsertProbHead(e.vram_slot);
                }
                out_vas[i] = self.vramSlotVa(e.vram_slot);
                continue;
            }
            if (e.ram_slot == NONE) return error.InvalidArgs;

            const vslot = try self.allocOrEvictVramSlot();
            e.vram_slot = vslot;
            self.vram_slots[vslot].page_id = pid;
            self.stats.misses_h2d += 1;
            self.stats.bytes_h2d += self.cfg.page_bytes;

            if (self.device != null) {
                try self.scratch_miss_pids.append(self.allocator, pid);
                try self.scratch_miss_descs.append(self.allocator, .{
                    .dst_va = self.vramSlotVa(vslot),
                    .src_va = self.ramSlotVa(e.ram_slot),
                    .nbytes = self.cfg.page_bytes,
                    .flags = 0,
                });
            } else {
                @memcpy(self.vramSlotEmuSlice(vslot).?, self.ramSlotSlice(e.ram_slot).?);
                e.tier = .vram;
                e.transfer = .idle;
                self.slruInsertProbHead(vslot);
            }
            out_vas[i] = self.vramSlotVa(vslot);
        }

        if (self.scratch_miss_descs.items.len > 0) {
            try self.submitBatchedH2dDescs(self.scratch_miss_pids.items, self.scratch_miss_descs.items, null);
            for (self.scratch_miss_pids.items) |pid| {
                const vslot = self.entries[pid].vram_slot;
                if (vslot != NONE and self.vram_slots[vslot].seg == .none) {
                    self.slruInsertProbHead(vslot);
                }
            }
        }

        // Gather wait signals AFTER all allocOrEvictVramSlot/pollCompletions calls so none can be recycled mid-loop.
        for (page_ids) |pid| {
            const e = &self.entries[pid];
            if (e.transfer == .h2d) {
                if (e.inflight_sig) |sig| {
                    try self.appendUniqueSig(&self.scratch_wait_sigs, sig);
                } else if (e.inflight_batch_id != NONE) {
                    try self.appendUniqueSig(&self.scratch_wait_sigs, self.inflight_batches.items[e.inflight_batch_id].sig);
                }
            }
        }

        if (self.scratch_wait_sigs.items.len > 0) {
            if (self.device) |dev| {
                if (q_compute) |qc| {
                    var pos: usize = 0;
                    while (pos < self.scratch_wait_sigs.items.len) {
                        const take = @min(self.scratch_wait_sigs.items.len - pos, 5);
                        try dev.submitBarrier(qc, self.scratch_wait_sigs.items[pos .. pos + take], null);
                        pos += take;
                    }
                }
            }
        }
    }

    /// Batched non-blocking H2D prefetch for `page_ids`. Returns the number of newly launched H2D pages.
    pub fn prefetchManyH2D(self: *VirtualPagePool, page_ids: []const PageId) !usize {
        if (page_ids.len == 0) return 0;
        self.pollCompletions();

        for (page_ids) |pid| {
            std.debug.assert(pid < self.cfg.num_pages);
            if (self.entries[pid].transfer == .d2h) {
                try self.waitPageTransfer(pid);
            }
        }
        try self.stageMissingFromDiskBatch(page_ids, true);

        self.scratch_miss_pids.clearRetainingCapacity();
        self.scratch_miss_descs.clearRetainingCapacity();

        for (page_ids) |pid| {
            const e = &self.entries[pid];
            if (e.tier == .vram and e.transfer == .idle) continue;
            if (e.transfer == .h2d) continue;
            if (e.vram_slot != NONE) continue;
            if (e.ram_slot == NONE) continue;

            const vslot = try self.allocOrEvictVramSlot();
            e.vram_slot = vslot;
            self.vram_slots[vslot].page_id = pid;
            self.stats.misses_h2d += 1;
            self.stats.prefetches_issued += 1;
            self.stats.bytes_h2d += self.cfg.page_bytes;

            if (self.device != null) {
                try self.scratch_miss_pids.append(self.allocator, pid);
                try self.scratch_miss_descs.append(self.allocator, .{
                    .dst_va = self.vramSlotVa(vslot),
                    .src_va = self.ramSlotVa(e.ram_slot),
                    .nbytes = self.cfg.page_bytes,
                    .flags = 0,
                });
            } else {
                @memcpy(self.vramSlotEmuSlice(vslot).?, self.ramSlotSlice(e.ram_slot).?);
                e.tier = .vram;
                e.transfer = .idle;
                self.slruInsertProbHead(vslot);
            }
        }

        if (self.scratch_miss_descs.items.len > 0) {
            try self.submitBatchedH2dDescs(self.scratch_miss_pids.items, self.scratch_miss_descs.items, null);
        }
        return self.scratch_miss_pids.items.len;
    }
};

/// Non-uniform knapsack slot partitioner: distributes `total_slots` across layers
/// proportionally to `weights`, clamped to `max_per_layer`.
pub fn allocateLayerSlots(
    total_slots: usize,
    weights: []const f32,
    max_per_layer: []const usize,
    out_slots: []usize,
) void {
    std.debug.assert(weights.len == max_per_layer.len and weights.len == out_slots.len);
    const n = weights.len;
    @memset(out_slots, 0);
    if (n == 0 or total_slots == 0) return;

    var max_sum: usize = 0;
    for (max_per_layer) |m| max_sum +|= m;
    var remaining: usize = @min(total_slots, max_sum);
    if (remaining == 0) return;

    while (remaining > 0) {
        var w_sum: f64 = 0.0;
        var uncapped_count: usize = 0;
        for (0..n) |i| {
            if (out_slots[i] < max_per_layer[i]) {
                uncapped_count += 1;
                w_sum += @max(@as(f64, weights[i]), 0.0);
            }
        }
        if (uncapped_count == 0) break;

        var added_any: usize = 0;
        if (w_sum <= 0.0) {
            const per = @max(@as(usize, 1), remaining / uncapped_count);
            for (0..n) |i| {
                if (remaining == 0) break;
                if (out_slots[i] < max_per_layer[i]) {
                    const give = @min(remaining, @min(per, max_per_layer[i] - out_slots[i]));
                    out_slots[i] += give;
                    remaining -= give;
                    added_any += give;
                }
            }
        } else {
            const budget = remaining;
            for (0..n) |i| {
                if (out_slots[i] >= max_per_layer[i]) continue;
                const w = @max(@as(f64, weights[i]), 0.0);
                const ideal: usize = @intFromFloat(@floor(@as(f64, @floatFromInt(budget)) * (w / w_sum)));
                const give = @min(remaining, @min(ideal, max_per_layer[i] - out_slots[i]));
                if (give > 0) {
                    out_slots[i] += give;
                    remaining -= give;
                    added_any += give;
                }
            }
            if (remaining > 0 and added_any == 0) {
                // Largest-weight uncapped remainder distribution when floor rounded all to 0.
                while (remaining > 0) {
                    var best_i: ?usize = null;
                    var best_w: f64 = -1.0;
                    for (0..n) |i| {
                        if (out_slots[i] < max_per_layer[i]) {
                            const w = @max(@as(f64, weights[i]), 0.0);
                            if (w > best_w) {
                                best_w = w;
                                best_i = i;
                            }
                        }
                    }
                    const bi = best_i orelse break;
                    out_slots[bi] += 1;
                    remaining -= 1;
                }
            }
        }
    }
}

test "VirtualPagePool SLRU protects hot working set under scan churn" {
    const allocator = std.testing.allocator;
    var pool = try VirtualPagePool.init(allocator, null, null, .{
        .page_bytes = 256,
        .num_pages = 16,
        .num_vram_slots = 4, // prot_cap = 3, prob = 1
        .num_ram_slots = 16,
        .protected_ratio_pct = 75,
    });
    defer pool.deinit();

    // Populate 16 pages in RAM with distinct byte markers
    for (0..16) |pid| {
        const rs = try pool.allocRamSlot();
        pool.bindRamPage(@intCast(pid), rs, false);
        @memset(pool.ramSlotSlice(rs).?, @as(u8, @intCast(pid + 1)));
    }

    // Touch hot pages {0, 1} twice so they promote to SLRU protected segment
    for (0..2) |_| {
        const va0 = try pool.ensureResident(0, null);
        const va1 = try pool.ensureResident(1, null);
        try std.testing.expect(va0 != 0 and va1 != 0);
    }

    // Stream 14 cold scan pages {2..15} once each -> should cycle in probationary without evicting hot {0, 1}
    for (2..16) |pid| {
        const va = try pool.ensureResident(@intCast(pid), null);
        try std.testing.expectEqual(@as(u8, @intCast(pid + 1)), @as([*]const u8, @ptrFromInt(va))[0]);
    }

    // Both hot pages {0, 1} must still hit in VRAM
    const hits_before = pool.stats.hits_vram;
    _ = try pool.ensureResident(0, null);
    _ = try pool.ensureResident(1, null);
    try std.testing.expectEqual(hits_before + 2, pool.stats.hits_vram);
}

test "VirtualPagePool pin guard prevents eviction and tracks clean vs dirty evictions" {
    const allocator = std.testing.allocator;
    var pool = try VirtualPagePool.init(allocator, null, null, .{
        .page_bytes = 256,
        .num_pages = 4,
        .num_vram_slots = 2,
        .num_ram_slots = 4,
    });
    defer pool.deinit();

    for (0..4) |pid| {
        const rs = try pool.allocRamSlot();
        pool.bindRamPage(@intCast(pid), rs, false);
        @memset(pool.ramSlotSlice(rs).?, @as(u8, @intCast(0x40 + pid)));
    }

    // Load page 0 (dirty) and page 1 (clean), pin both -> page 2 must fail AllSlotsPinned
    _ = try pool.ensureResident(0, null);
    pool.markDirty(0);
    pool.pin(0);
    _ = try pool.ensureResident(1, null);
    pool.pin(1);
    try std.testing.expectError(error.AllSlotsPinned, pool.ensureResident(2, null));

    // Unpin page 1 (clean) -> evicting it must increment evictions_clean, keeping page 0 pinned
    pool.unpin(1);
    _ = try pool.ensureResident(2, null);
    try std.testing.expectEqual(@as(u64, 1), pool.stats.evictions_clean);
    try std.testing.expectEqual(@as(u64, 0), pool.stats.evictions_dirty_d2h);

    // Unpin page 0 (dirty), ensure page 3 -> must spill dirty D2H to RAM and increment evictions_dirty_d2h
    pool.unpin(0);
    pool.markDirty(2);
    const slot0 = pool.entries[0].vram_slot;
    @memset(pool.vramSlotEmuSlice(slot0).?, 0xAB);
    _ = try pool.ensureResident(3, null);
    try std.testing.expectEqual(@as(u64, 1), pool.stats.evictions_dirty_d2h);
    try std.testing.expectEqual(Tier.ram, pool.entries[0].tier);
    try std.testing.expectEqual(@as(u8, 0xAB), pool.ramSlotSlice(pool.entries[0].ram_slot).?[17]);
}

test "allocateLayerSlots handles skewed weights, clamping, and exact totals" {
    const weights = [_]f32{ 10.0, 4.0, 2.0, 0.0 };
    const caps = [_]usize{ 6, 20, 20, 4 };
    var out: [4]usize = undefined;

    allocateLayerSlots(20, &weights, &caps, &out);
    try std.testing.expectEqual(@as(usize, 6), out[0]); // clamped
    try std.testing.expect(out[1] > out[2]);
    try std.testing.expectEqual(@as(usize, 20), out[0] + out[1] + out[2] + out[3]);

    // Total exceeding capacity sum clamps cleanly
    allocateLayerSlots(100, &weights, &caps, &out);
    try std.testing.expectEqualSlices(usize, &caps, &out);
}

test "VirtualPagePool 3-tier read-only oversubscribed RAM reclaims clean disk-backed RAM slots" {
    const allocator = std.testing.allocator;
    const tmp_dir = try util.common.createPrivateTmpDir(allocator, "/tmp/hix2_vpage_ro3_ut");
    defer {
        const dz = allocator.allocSentinel(u8, tmp_dir.len, 0) catch null;
        if (dz) |d| {
            @memcpy(d, tmp_dir);
            _ = linux.rmdir(d.ptr);
            allocator.free(d);
        }
        allocator.free(tmp_dir);
    }
    const disk_path = try std.fmt.allocPrintSentinel(allocator, "{s}/ro_spill.bin", .{tmp_dir}, 0);
    defer {
        _ = linux.unlink(disk_path.ptr);
        allocator.free(disk_path);
    }
    const fd_rc = linux.open(disk_path.ptr, .{ .ACCMODE = .RDWR, .CREAT = true, .TRUNC = true, .CLOEXEC = true }, 0o600);
    if (linux.errno(fd_rc) != .SUCCESS) return error.OpenFailed;
    const fd: linux.fd_t = @intCast(fd_rc);
    defer _ = linux.close(fd);

    const page_bytes: usize = 256;
    const num_pages: usize = 16;
    var pool = try VirtualPagePool.init(allocator, null, null, .{
        .page_bytes = page_bytes,
        .num_pages = num_pages,
        .num_vram_slots = 4,
        .num_ram_slots = 6,
        .disk_fd = fd,
    });
    defer pool.deinit();

    var page_buf: [page_bytes]u8 = undefined;
    for (0..num_pages) |pid| {
        @memset(&page_buf, @as(u8, @intCast(0x20 + pid)));
        const off = @as(u64, pid) * page_bytes;
        try pwriteExactFd(fd, &page_buf, off);
        pool.bindDiskPage(@intCast(pid), off);
        if (pid < 6) {
            const rs = try pool.allocRamSlot();
            @memcpy(pool.ramSlotSlice(rs).?, &page_buf);
            pool.bindRamPage(@intCast(pid), rs, false);
        }
    }

    for (0..2) |_| {
        for (0..num_pages) |pid| {
            const va = try pool.ensureResident(@intCast(pid), null);
            try std.testing.expectEqual(@as(u8, @intCast(0x20 + pid)), @as([*]const u8, @ptrFromInt(va))[0]);
        }
    }
    try std.testing.expectEqual(@as(u64, 0), pool.stats.evictions_dirty_d2h);
    try std.testing.expect(pool.stats.bytes_disk_read > 0);
}

test "DirectIoRing 4KiB O_DIRECT fallback and batched QD=32 write/read round-trip" {
    const allocator = std.testing.allocator;
    try std.testing.expectEqual(@as(usize, 4096), alignDiskSize(1));
    try std.testing.expectEqual(@as(usize, 4096), alignDiskSize(4096));
    try std.testing.expectEqual(@as(usize, 8192), alignDiskSize(4097));

    const tmp_dir = try util.common.createPrivateTmpDir(allocator, "/tmp/hix2_direct_io_ut");
    defer {
        const dz = allocator.allocSentinel(u8, tmp_dir.len, 0) catch null;
        if (dz) |d| {
            @memcpy(d, tmp_dir);
            _ = linux.rmdir(d.ptr);
            allocator.free(d);
        }
        allocator.free(tmp_dir);
    }
    const disk_path = try std.fmt.allocPrintSentinel(allocator, "{s}/direct_batch.bin", .{tmp_dir}, 0);
    defer {
        _ = linux.unlink(disk_path.ptr);
        allocator.free(disk_path);
    }
    const opened = try openDirectOrBuffered(disk_path.ptr);
    defer _ = linux.close(opened.fd);

    const n_slots: usize = 36;
    const slot_bytes: usize = DISK_ALIGN;
    const wbuf = try allocator.alignedAlloc(u8, .fromByteUnits(DISK_ALIGN), n_slots * slot_bytes);
    defer allocator.free(wbuf);
    const rbuf = try allocator.alignedAlloc(u8, .fromByteUnits(DISK_ALIGN), n_slots * slot_bytes);
    defer allocator.free(rbuf);
    @memset(rbuf, 0);

    try std.testing.expect(isDiskAligned(wbuf.ptr, slot_bytes, 0));
    try std.testing.expect(isDiskAligned(rbuf.ptr, slot_bytes, slot_bytes));

    for (0..n_slots) |i| {
        const sl = wbuf[i * slot_bytes ..][0..slot_bytes];
        for (sl, 0..) |*b, j| {
            b.* = @truncate((i * 37) +% (j * 13) +% 0x5A);
        }
    }

    var io_ring = DirectIoRing.init(allocator);
    defer io_ring.deinit();
    io_ring.registerBuffer(wbuf.ptr, wbuf.len);

    var w_ops: [n_slots]DirectIoRing.IoOp = undefined;
    var r_ops: [n_slots]DirectIoRing.IoOp = undefined;
    for (0..n_slots) |i| {
        const off = @as(u64, i) * slot_bytes;
        w_ops[i] = .{ .op = .write, .buf = wbuf[i * slot_bytes ..].ptr, .len = slot_bytes, .offset = off };
        r_ops[i] = .{ .op = .read, .buf = rbuf[i * slot_bytes ..].ptr, .len = slot_bytes, .offset = off };
    }
    try io_ring.submitAndWaitBatch(opened.fd, &w_ops);

    io_ring.registerBuffer(rbuf.ptr, rbuf.len);
    const pending = try io_ring.submitBatchAsync(opened.fd, &r_ops);
    try io_ring.waitBatch(opened.fd, &r_ops, pending);

    try std.testing.expectEqualSlices(u8, wbuf, rbuf);
}

test "vpage 3-tier batched disk staging does not steal active batch RAM slots" {
    const allocator = std.testing.allocator;
    const tmp_dir = try util.common.createPrivateTmpDir(allocator, "/tmp/hix2_vpage_3tier_batch_ut");
    defer {
        const dz = allocator.allocSentinel(u8, tmp_dir.len, 0) catch null;
        if (dz) |d| {
            @memcpy(d, tmp_dir);
            _ = linux.rmdir(d.ptr);
            allocator.free(d);
        }
        allocator.free(tmp_dir);
    }
    const disk_path = try std.fmt.allocPrintSentinel(allocator, "{s}/spill.bin", .{tmp_dir}, 0);
    defer {
        _ = linux.unlink(disk_path.ptr);
        allocator.free(disk_path);
    }
    const fd_rc = linux.open(disk_path.ptr, .{ .ACCMODE = .RDWR, .CREAT = true, .TRUNC = true, .CLOEXEC = true }, 0o600);
    if (linux.errno(fd_rc) != .SUCCESS) return error.OpenFailed;
    const fd: linux.fd_t = @intCast(fd_rc);
    defer _ = linux.close(fd);

    const page_bytes: usize = 4096;
    const num_pages: usize = 24;
    var pool = try VirtualPagePool.init(allocator, null, null, .{
        .page_bytes = page_bytes,
        .num_pages = num_pages,
        .num_vram_slots = 10,
        .num_ram_slots = 12,
        .disk_fd = fd,
    });
    defer pool.deinit();

    var page_buf: [page_bytes]u8 = undefined;
    for (0..num_pages) |pid| {
        for (&page_buf, 0..) |*b, off| {
            b.* = @truncate(pid *% 17 +% off);
        }
        const disk_off = @as(u64, pid) * page_bytes;
        try pwriteExactFd(fd, &page_buf, disk_off);
        pool.bindDiskPage(@intCast(pid), disk_off);
        if (pid < 12) {
            const rs = try pool.allocRamSlot();
            @memcpy(pool.ramSlotSlice(rs).?, &page_buf);
            pool.bindRamPage(@intCast(pid), rs, false);
        }
    }
    try std.testing.expectEqual(@as(usize, 0), pool.ram_free_len);

    const req = [_]PageId{ 12, 13, 14, 15, 16, 17, 18, 19 };
    _ = try pool.prefetchManyH2D(&req);
    var vas: [req.len]u64 = undefined;
    try pool.ensureManyResident(&req, null, &vas);

    for (req) |pid| {
        const vslot = pool.entries[pid].vram_slot;
        try std.testing.expect(vslot != NONE);
        const got = pool.vramSlotEmuSlice(vslot).?;
        for (got, 0..) |b, off| {
            const exp: u8 = @truncate(@as(usize, pid) *% 17 +% off);
            try std.testing.expectEqual(exp, b);
        }
    }
}

test "openDirectOrBuffered rejects existing files and symlinks without truncation" {
    const allocator = std.testing.allocator;
    const tmp_dir = try util.common.createPrivateTmpDir(allocator, "/tmp/hix2_open_excl_ut");
    defer {
        const dz = allocator.allocSentinel(u8, tmp_dir.len, 0) catch null;
        if (dz) |d| {
            @memcpy(d, tmp_dir);
            _ = linux.rmdir(d.ptr);
            allocator.free(d);
        }
        allocator.free(tmp_dir);
    }

    const target_path = try std.fmt.allocPrintSentinel(allocator, "{s}/target.txt", .{tmp_dir}, 0);
    defer {
        _ = linux.unlink(target_path.ptr);
        allocator.free(target_path);
    }
    const wr_rc = linux.open(target_path.ptr, .{ .ACCMODE = .RDWR, .CREAT = true, .EXCL = true, .CLOEXEC = true }, 0o600);
    try std.testing.expectEqual(linux.E.SUCCESS, linux.errno(wr_rc));
    const wr_fd: linux.fd_t = @intCast(wr_rc);
    _ = linux.write(wr_fd, "keep", 4);
    _ = linux.close(wr_fd);

    // Existing regular file must be rejected
    try std.testing.expectError(error.OpenFailed, openDirectOrBuffered(target_path.ptr));

    // Symlink pointing to target file must be rejected and target preserved
    const link_path = try std.fmt.allocPrintSentinel(allocator, "{s}/spill_link.bin", .{tmp_dir}, 0);
    defer {
        _ = linux.unlink(link_path.ptr);
        allocator.free(link_path);
    }
    try std.testing.expectEqual(linux.E.SUCCESS, linux.errno(linux.symlink(target_path.ptr, link_path.ptr)));
    try std.testing.expectError(error.OpenFailed, openDirectOrBuffered(link_path.ptr));

    var check_buf: [16]u8 = undefined;
    const rd_rc = linux.open(target_path.ptr, .{ .ACCMODE = .RDONLY, .CLOEXEC = true }, 0);
    try std.testing.expectEqual(linux.E.SUCCESS, linux.errno(rd_rc));
    const rd_fd: linux.fd_t = @intCast(rd_rc);
    defer _ = linux.close(rd_fd);
    const n_rd = linux.read(rd_fd, &check_buf, check_buf.len);
    try std.testing.expectEqual(@as(usize, 4), n_rd);
    try std.testing.expectEqualStrings("keep", check_buf[0..4]);
}
