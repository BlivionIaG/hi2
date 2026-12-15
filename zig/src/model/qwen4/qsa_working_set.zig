const std = @import("std");
const abi = @import("abi");
const hal = @import("../../hal/hal.zig");

comptime {
    if (@sizeOf(abi.Hix2BlitDesc) != 32) @compileError("Hix2BlitDesc must be 32 bytes");
    if (@sizeOf(abi.Hix2Qwen4QsaTailWarmupArgs) != 56) @compileError("Hix2Qwen4QsaTailWarmupArgs must be 56 bytes");
    if (@sizeOf(abi.Hix2Qwen4QsaMissPlanArgs) != 104) @compileError("Hix2Qwen4QsaMissPlanArgs must be 104 bytes");
}

pub const NONE_U32: u32 = std.math.maxInt(u32);
pub const RESIDENT_NONE: i32 = -1;

pub const BlockKey = struct {
    seq_idx: u16 = 0,
    layer_idx: u16 = 0,
    logical_blk: u32 = 0,

    pub fn eql(a: BlockKey, b: BlockKey) bool {
        return a.seq_idx == b.seq_idx and a.layer_idx == b.layer_idx and a.logical_blk == b.logical_blk;
    }
};

pub const Config = struct {
    dev_idx: u32 = 0,
    num_qsa_layers: u16,
    max_seqs: u16,
    max_blocks_per_seq: u32,
    num_vram_slots: u32,
    block_bytes: usize,
    vram_kind: hal.MemKind = .device_cached,
};

pub const VramSlotMeta = struct {
    key: BlockKey = .{},
    occupied: bool = false,
    pin_count: u16 = 0,
    gen: u32 = 0,
    lru_prev: u32 = NONE_U32,
    lru_next: u32 = NONE_U32,
    in_lru: bool = false,
};

pub const PinResult = struct {
    vram_slot: u32,
    ram_slot: u32,
    hit: bool,
};

pub const MissPlanResult = struct {
    miss_count: usize,
    hit_count: usize,
};

pub const Stats = struct {
    hits: u64 = 0,
    misses: u64 = 0,
    evictions: u64 = 0,
    warmups_applied: u64 = 0,
    warmup_blocks_loaded: u64 = 0,
    blits_built: u64 = 0,
    bytes_h2d_planned: u64 = 0,
};

/// Global cross-layer and cross-request exact-LRU VRAM block working-set pool
/// backed by `host_pinned` RAM slabs (`num_qsa_layers * max_seqs * max_blocks_per_seq`
/// of `block_bytes`). Supports both device/host_pinned HAL allocation and pure
/// host emulation (`device == null`) for CPU unit testing.
pub const QsaWorkingSetPool = struct {
    allocator: std.mem.Allocator,
    device: ?hal.DeviceHAL,
    cfg: Config,
    total_ram_slots: usize,

    vram_buf: ?hal.GpuBuf = null,
    ram_buf: ?hal.GpuBuf = null,
    residency_buf: ?hal.GpuBuf = null,
    host_vram_emu: ?[]u8 = null,
    host_ram_emu: ?[]u8 = null,

    /// GPU-readable residency table (`-1` = RAM only, `>= 0` = resident VRAM slot).
    /// Aliases `residency_buf.host_ptr` when `device != null` and `host_ptr != null`,
    /// otherwise aliases `ram_to_vram_mirror`.
    ram_to_vram_slot: []i32,
    /// Host-side mirror kept in sync with `ram_to_vram_slot`.
    ram_to_vram_mirror: []i32,

    vram_slots: []VramSlotMeta,
    vram_free: []u32,
    vram_free_len: usize,

    /// Intrusive doubly-linked exact-LRU list over all unpinned occupied VRAM slots
    /// across all QSA layers and active requests (`lru_head` = MRU, `lru_tail` = LRU).
    lru_head: u32 = NONE_U32,
    lru_tail: u32 = NONE_U32,
    lru_len: usize = 0,
    pinned_len: usize = 0,
    stats: Stats = .{},

    pub fn init(allocator: std.mem.Allocator, device: ?hal.DeviceHAL, cfg: Config) !QsaWorkingSetPool {
        if (cfg.num_qsa_layers == 0 or cfg.max_seqs == 0 or cfg.max_blocks_per_seq == 0 or cfg.num_vram_slots == 0) {
            return error.InvalidArgs;
        }
        if (cfg.block_bytes == 0 or (cfg.block_bytes & 15) != 0) {
            return error.InvalidAlignment;
        }

        const seq_layers = try std.math.mul(usize, cfg.max_seqs, cfg.num_qsa_layers);
        const total_ram_slots = try std.math.mul(usize, seq_layers, cfg.max_blocks_per_seq);
        const ram_bytes = try std.math.mul(usize, total_ram_slots, cfg.block_bytes);
        const vram_bytes = try std.math.mul(usize, cfg.num_vram_slots, cfg.block_bytes);
        const residency_raw_bytes = try std.math.mul(usize, total_ram_slots, @sizeOf(i32));
        const residency_bytes = std.mem.alignForward(usize, residency_raw_bytes, 64);

        const mirror = try allocator.alloc(i32, total_ram_slots);
        errdefer allocator.free(mirror);
        @memset(mirror, RESIDENT_NONE);

        const vram_slots = try allocator.alloc(VramSlotMeta, cfg.num_vram_slots);
        errdefer allocator.free(vram_slots);
        @memset(vram_slots, .{});

        const vram_free = try allocator.alloc(u32, cfg.num_vram_slots);
        errdefer allocator.free(vram_free);
        for (0..cfg.num_vram_slots) |s| {
            // Pop from tail so slot 0 is handed out first.
            vram_free[s] = @intCast(cfg.num_vram_slots - 1 - s);
        }

        var vram_buf_opt: ?hal.GpuBuf = null;
        var ram_buf_opt: ?hal.GpuBuf = null;
        var residency_buf_opt: ?hal.GpuBuf = null;
        var host_vram_emu_opt: ?[]u8 = null;
        var host_ram_emu_opt: ?[]u8 = null;
        var ram_to_vram_slot: []i32 = mirror;

        if (device) |dev| {
            vram_buf_opt = try dev.allocMem(cfg.dev_idx, vram_bytes, cfg.vram_kind);
            errdefer if (vram_buf_opt) |vb| dev.freeMem(vb);

            ram_buf_opt = try dev.allocMem(cfg.dev_idx, ram_bytes, .host_pinned);
            errdefer if (ram_buf_opt) |rb| dev.freeMem(rb);

            residency_buf_opt = try dev.allocMem(cfg.dev_idx, residency_bytes, .host_pinned);
            errdefer if (residency_buf_opt) |rsb| dev.freeMem(rsb);

            if (residency_buf_opt.?.host_ptr) |hp| {
                const aligned_ptr: [*]i32 = @ptrCast(@alignCast(hp));
                ram_to_vram_slot = aligned_ptr[0..total_ram_slots];
                @memset(ram_to_vram_slot, RESIDENT_NONE);
            } else {
                try dev.copyH2D(residency_buf_opt.?, 0, std.mem.sliceAsBytes(mirror));
            }
        } else {
            const hv = try allocator.alloc(u8, vram_bytes);
            errdefer allocator.free(hv);
            @memset(hv, 0);
            host_vram_emu_opt = hv;

            const hr = try allocator.alloc(u8, ram_bytes);
            @memset(hr, 0);
            host_ram_emu_opt = hr;
        }

        return .{
            .allocator = allocator,
            .device = device,
            .cfg = cfg,
            .total_ram_slots = total_ram_slots,
            .vram_buf = vram_buf_opt,
            .ram_buf = ram_buf_opt,
            .residency_buf = residency_buf_opt,
            .host_vram_emu = host_vram_emu_opt,
            .host_ram_emu = host_ram_emu_opt,
            .ram_to_vram_slot = ram_to_vram_slot,
            .ram_to_vram_mirror = mirror,
            .vram_slots = vram_slots,
            .vram_free = vram_free,
            .vram_free_len = cfg.num_vram_slots,
        };
    }

    pub fn deinit(self: *QsaWorkingSetPool) void {
        if (self.device) |dev| {
            if (self.residency_buf) |rsb| dev.freeMem(rsb);
            if (self.ram_buf) |rb| dev.freeMem(rb);
            if (self.vram_buf) |vb| dev.freeMem(vb);
        } else {
            if (self.host_ram_emu) |hr| self.allocator.free(hr);
            if (self.host_vram_emu) |hv| self.allocator.free(hv);
        }
        self.allocator.free(self.vram_free);
        self.allocator.free(self.vram_slots);
        self.allocator.free(self.ram_to_vram_mirror);
    }

    pub fn ramSlotIndex(self: *const QsaWorkingSetPool, key: BlockKey) !usize {
        if (key.seq_idx >= self.cfg.max_seqs or
            key.layer_idx >= self.cfg.num_qsa_layers or
            key.logical_blk >= self.cfg.max_blocks_per_seq)
        {
            return error.InvalidKey;
        }
        const seq_layer = @as(usize, key.seq_idx) * @as(usize, self.cfg.num_qsa_layers) + @as(usize, key.layer_idx);
        return seq_layer * @as(usize, self.cfg.max_blocks_per_seq) + @as(usize, key.logical_blk);
    }

    pub fn ramBaseSlot(self: *const QsaWorkingSetPool, seq_idx: u16, layer_idx: u16) !u32 {
        if (seq_idx >= self.cfg.max_seqs or layer_idx >= self.cfg.num_qsa_layers) {
            return error.InvalidKey;
        }
        const seq_layer = @as(usize, seq_idx) * @as(usize, self.cfg.num_qsa_layers) + @as(usize, layer_idx);
        return @intCast(seq_layer * @as(usize, self.cfg.max_blocks_per_seq));
    }

    pub fn vramPoolVa(self: *const QsaWorkingSetPool) u64 {
        if (self.vram_buf) |vb| return vb.va;
        return @intFromPtr(self.host_vram_emu.?.ptr);
    }

    pub fn ramPoolVa(self: *const QsaWorkingSetPool) u64 {
        if (self.ram_buf) |rb| return rb.va;
        return @intFromPtr(self.host_ram_emu.?.ptr);
    }

    pub fn residencyVa(self: *const QsaWorkingSetPool) u64 {
        if (self.residency_buf) |rsb| return rsb.va;
        return @intFromPtr(self.ram_to_vram_slot.ptr);
    }

    pub fn vramSlotVa(self: *const QsaWorkingSetPool, slot: u32) u64 {
        std.debug.assert(slot < self.cfg.num_vram_slots);
        return self.vramPoolVa() + @as(u64, slot) * @as(u64, self.cfg.block_bytes);
    }

    pub fn ramSlotVa(self: *const QsaWorkingSetPool, ram_slot: u32) u64 {
        std.debug.assert(ram_slot < self.total_ram_slots);
        return self.ramPoolVa() + @as(u64, ram_slot) * @as(u64, self.cfg.block_bytes);
    }

    pub fn vramSlotSlice(self: *QsaWorkingSetPool, slot: u32) ?[]u8 {
        if (slot >= self.cfg.num_vram_slots) return null;
        const off = @as(usize, slot) * self.cfg.block_bytes;
        if (self.host_vram_emu) |hv| return hv[off .. off + self.cfg.block_bytes];
        if (self.vram_buf) |vb| {
            const hp = vb.host_ptr orelse return null;
            return hp[off .. off + self.cfg.block_bytes];
        }
        return null;
    }

    pub fn ramSlotSlice(self: *QsaWorkingSetPool, ram_slot: u32) ?[]u8 {
        if (ram_slot >= self.total_ram_slots) return null;
        const off = @as(usize, ram_slot) * self.cfg.block_bytes;
        if (self.host_ram_emu) |hr| return hr[off .. off + self.cfg.block_bytes];
        if (self.ram_buf) |rb| {
            const hp = rb.host_ptr orelse return null;
            return hp[off .. off + self.cfg.block_bytes];
        }
        return null;
    }

    pub fn freeSlotCount(self: *const QsaWorkingSetPool) usize {
        return self.vram_free_len;
    }

    pub fn lruLen(self: *const QsaWorkingSetPool) usize {
        return self.lru_len;
    }

    pub fn pinnedSlotCount(self: *const QsaWorkingSetPool) usize {
        return self.pinned_len;
    }

    pub fn lookupVramSlot(self: *const QsaWorkingSetPool, key: BlockKey) ?u32 {
        const ram_idx = self.ramSlotIndex(key) catch return null;
        const v = self.ram_to_vram_mirror[ram_idx];
        if (v < 0) return null;
        return @intCast(v);
    }

    pub fn slotMeta(self: *const QsaWorkingSetPool, slot: u32) VramSlotMeta {
        std.debug.assert(slot < self.cfg.num_vram_slots);
        return self.vram_slots[slot];
    }

    pub fn syncResidencyToMirror(self: *QsaWorkingSetPool) !void {
        if (self.ram_to_vram_slot.ptr != self.ram_to_vram_mirror.ptr) {
            @memcpy(self.ram_to_vram_mirror, self.ram_to_vram_slot);
        } else if (self.device) |dev| {
            if (self.residency_buf) |rsb| {
                try dev.copyD2H(std.mem.sliceAsBytes(self.ram_to_vram_mirror), rsb, 0);
            }
        }
    }

    fn setResidency(self: *QsaWorkingSetPool, ram_idx: usize, val: i32) void {
        self.ram_to_vram_mirror[ram_idx] = val;
        if (self.ram_to_vram_slot.ptr != self.ram_to_vram_mirror.ptr) {
            self.ram_to_vram_slot[ram_idx] = val;
        }
    }

    // -----------------------------------------------------------------------
    // O(1) Intrusive Doubly-Linked Exact-LRU over unpinned VRAM slots
    // -----------------------------------------------------------------------

    fn lruUnlink(self: *QsaWorkingSetPool, slot: u32) void {
        const m = &self.vram_slots[slot];
        if (!m.in_lru) return;

        if (m.lru_prev != NONE_U32) {
            self.vram_slots[m.lru_prev].lru_next = m.lru_next;
        } else {
            self.lru_head = m.lru_next;
        }
        if (m.lru_next != NONE_U32) {
            self.vram_slots[m.lru_next].lru_prev = m.lru_prev;
        } else {
            self.lru_tail = m.lru_prev;
        }
        m.lru_prev = NONE_U32;
        m.lru_next = NONE_U32;
        m.in_lru = false;
        self.lru_len -= 1;
    }

    fn lruInsertHead(self: *QsaWorkingSetPool, slot: u32) void {
        const m = &self.vram_slots[slot];
        std.debug.assert(m.occupied and m.pin_count == 0 and !m.in_lru);
        m.lru_prev = NONE_U32;
        m.lru_next = self.lru_head;
        if (self.lru_head != NONE_U32) {
            self.vram_slots[self.lru_head].lru_prev = slot;
        } else {
            self.lru_tail = slot;
        }
        self.lru_head = slot;
        m.in_lru = true;
        self.lru_len += 1;
    }

    fn popFreeOrEvictRaw(self: *QsaWorkingSetPool) !u32 {
        if (self.vram_free_len > 0) {
            self.vram_free_len -= 1;
            return self.vram_free[self.vram_free_len];
        }
        if (self.lru_tail != NONE_U32) {
            const victim = self.lru_tail;
            self.lruUnlink(victim);
            const old = self.vram_slots[victim];
            std.debug.assert(old.occupied and old.pin_count == 0);
            const old_ram_idx = self.ramSlotIndex(old.key) catch unreachable;
            self.setResidency(old_ram_idx, RESIDENT_NONE);
            self.vram_slots[victim].occupied = false;
            self.stats.evictions += 1;
            return victim;
        }
        return error.OutOfMemory;
    }

    fn allocOrEvictInternal(self: *QsaWorkingSetPool, key: BlockKey, pin_on_access: bool) !u32 {
        const ram_idx = try self.ramSlotIndex(key);
        const cur = self.ram_to_vram_mirror[ram_idx];
        if (cur >= 0) {
            const slot: u32 = @intCast(cur);
            const m = &self.vram_slots[slot];
            std.debug.assert(m.occupied and m.key.eql(key));
            m.gen +%= 1;
            if (pin_on_access) {
                if (m.in_lru) self.lruUnlink(slot);
                if (m.pin_count == 0) self.pinned_len += 1;
                m.pin_count +|= 1;
            } else if (m.in_lru and self.lru_head != slot) {
                self.lruUnlink(slot);
                self.lruInsertHead(slot);
            }
            return slot;
        }

        const slot = try self.popFreeOrEvictRaw();
        const next_gen = self.vram_slots[slot].gen +% 1;
        self.vram_slots[slot] = .{
            .key = key,
            .occupied = true,
            .pin_count = if (pin_on_access) 1 else 0,
            .gen = next_gen,
            .lru_prev = NONE_U32,
            .lru_next = NONE_U32,
            .in_lru = false,
        };
        self.setResidency(ram_idx, @intCast(slot));
        if (pin_on_access) {
            self.pinned_len += 1;
        } else {
            self.lruInsertHead(slot);
        }
        return slot;
    }

    /// Pin and touch a block key. If already resident in VRAM, increments `pin_count`,
    /// unlinks from the unpinned LRU list (protecting it from eviction), and returns
    /// `hit = true`. On miss, allocates or evicts the global LRU unpinned slot across
    /// all layers/requests, binds the key, pins it, and returns `hit = false`.
    pub fn pinAndTouch(self: *QsaWorkingSetPool, key: BlockKey) !PinResult {
        const ram_idx = try self.ramSlotIndex(key);
        const was_resident = (self.ram_to_vram_mirror[ram_idx] >= 0);
        const slot = try self.allocOrEvictInternal(key, true);
        if (was_resident) {
            self.stats.hits += 1;
        } else {
            self.stats.misses += 1;
        }
        return .{
            .vram_slot = slot,
            .ram_slot = @intCast(ram_idx),
            .hit = was_resident,
        };
    }

    /// Decrement `pin_count` for `vram_slot`; when `pin_count` reaches 0, inserts
    /// the slot at the MRU head (`lru_head`) of the global unpinned LRU list.
    pub fn unpinSlot(self: *QsaWorkingSetPool, vram_slot: u32) void {
        if (vram_slot >= self.cfg.num_vram_slots) return;
        const m = &self.vram_slots[vram_slot];
        if (!m.occupied or m.pin_count == 0) return;
        m.pin_count -= 1;
        if (m.pin_count == 0) {
            self.pinned_len -= 1;
            if (!m.in_lru) {
                self.lruInsertHead(vram_slot);
            }
        }
    }

    /// Unpin a resident block by its global key.
    pub fn unpin(self: *QsaWorkingSetPool, key: BlockKey) !void {
        const ram_idx = try self.ramSlotIndex(key);
        const cur = self.ram_to_vram_mirror[ram_idx];
        if (cur < 0) return error.NotResident;
        self.unpinSlot(@intCast(cur));
    }

    /// Ensure `key` has an unpinned VRAM slot (reusing/touching if resident, or
    /// allocating a free slot / evicting global `lru_tail` if full) at MRU `lru_head`.
    pub fn allocOrEvictSlot(self: *QsaWorkingSetPool, key: BlockKey) !u32 {
        return self.allocOrEvictInternal(key, false);
    }

    /// Release all VRAM slots belonging to `seq_idx` across all QSA layers (zero leaks
    /// when a request completes or is aborted). Returns the number of slots freed.
    pub fn releaseSeq(self: *QsaWorkingSetPool, seq_idx: u16) usize {
        var freed: usize = 0;
        for (0..self.cfg.num_vram_slots) |s_idx| {
            const slot: u32 = @intCast(s_idx);
            const m = &self.vram_slots[slot];
            if (!m.occupied or m.key.seq_idx != seq_idx) continue;
            if (m.in_lru) {
                self.lruUnlink(slot);
            } else if (m.pin_count > 0) {
                self.pinned_len -= 1;
            }
            const ram_idx = self.ramSlotIndex(m.key) catch unreachable;
            self.setResidency(ram_idx, RESIDENT_NONE);
            m.occupied = false;
            m.pin_count = 0;
            m.key = .{};
            self.vram_free[self.vram_free_len] = slot;
            self.vram_free_len += 1;
            freed += 1;
        }
        return freed;
    }

    /// Scan `logical_blocks` for `(seq_idx, layer_idx)`:
    /// - Hits reuse their existing VRAM slot (optionally pinning/touching).
    /// - Misses allocate/evict a VRAM slot and emit compact 32-byte `abi.Hix2BlitDesc`
    ///   RAM->VRAM descriptors into `out_descs`.
    pub fn buildMissBlitDescs(
        self: *QsaWorkingSetPool,
        seq_idx: u16,
        layer_idx: u16,
        logical_blocks: []const u32,
        out_vram_slots: ?[]u32,
        out_descs: []abi.Hix2BlitDesc,
        pin_slots: bool,
    ) !MissPlanResult {
        if (out_vram_slots) |ovs| {
            if (ovs.len < logical_blocks.len) return error.BufferTooSmall;
        }
        var miss_count: usize = 0;
        var hit_count: usize = 0;
        for (logical_blocks, 0..) |lb, i| {
            const key = BlockKey{
                .seq_idx = seq_idx,
                .layer_idx = layer_idx,
                .logical_blk = lb,
            };
            const ram_idx = try self.ramSlotIndex(key);
            const was_resident = (self.ram_to_vram_mirror[ram_idx] >= 0);
            if (!was_resident and miss_count >= out_descs.len) {
                return error.BufferTooSmall;
            }
            const slot = try self.allocOrEvictInternal(key, pin_slots);
            if (out_vram_slots) |ovs| {
                ovs[i] = slot;
            }
            if (was_resident) {
                hit_count += 1;
                self.stats.hits += 1;
            } else {
                out_descs[miss_count] = .{
                    .dst_va = self.vramSlotVa(slot),
                    .src_va = self.ramSlotVa(@intCast(ram_idx)),
                    .nbytes = self.cfg.block_bytes,
                    .flags = 0,
                };
                miss_count += 1;
                self.stats.misses += 1;
                self.stats.blits_built += 1;
                self.stats.bytes_h2d_planned += self.cfg.block_bytes;
            }
        }
        return .{
            .miss_count = miss_count,
            .hit_count = hit_count,
        };
    }

    /// Stage up to `min(budget_blocks, num_vram_slots)` prefill-tail warm-up blocks for
    /// `(seq_idx, layer_idx)` into the VRAM working set (touching hits to MRU and
    /// emitting `abi.Hix2BlitDesc` RAM->VRAM descriptors for misses). Returns the
    /// number of blit descriptors written to `out_descs`.
    pub fn applyPrefillTailWarmup(
        self: *QsaWorkingSetPool,
        seq_idx: u16,
        layer_idx: u16,
        warm_blocks: []const u32,
        budget_blocks: usize,
        out_descs: []abi.Hix2BlitDesc,
    ) !usize {
        const cap = @min(warm_blocks.len, @min(budget_blocks, @as(usize, self.cfg.num_vram_slots)));
        var blit_count: usize = 0;
        for (warm_blocks[0..cap]) |lb| {
            const key = BlockKey{
                .seq_idx = seq_idx,
                .layer_idx = layer_idx,
                .logical_blk = lb,
            };
            const ram_idx = try self.ramSlotIndex(key);
            const was_resident = (self.ram_to_vram_mirror[ram_idx] >= 0);
            if (!was_resident and blit_count >= out_descs.len) {
                return error.BufferTooSmall;
            }
            const slot = try self.allocOrEvictInternal(key, false);
            if (!was_resident) {
                out_descs[blit_count] = .{
                    .dst_va = self.vramSlotVa(slot),
                    .src_va = self.ramSlotVa(@intCast(ram_idx)),
                    .nbytes = self.cfg.block_bytes,
                    .flags = 0,
                };
                blit_count += 1;
            }
        }
        self.stats.warmups_applied += 1;
        self.stats.warmup_blocks_loaded += blit_count;
        self.stats.blits_built += blit_count;
        self.stats.bytes_h2d_planned += blit_count * self.cfg.block_bytes;
        return blit_count;
    }

    /// Reserve up to `out_slots.len` free (or LRU-evicted) VRAM slots for lockless
    /// consumption by `hix2_qwen4_qsa_miss_plan`. Reserved slots are removed from
    /// both `vram_free` and LRU until `commitGpuMissPlan` reconciles them.
    pub fn preallocFreeSlots(self: *QsaWorkingSetPool, out_slots: []u32) usize {
        var count: usize = 0;
        while (count < out_slots.len) {
            const slot = self.popFreeOrEvictRaw() catch break;
            self.vram_slots[slot].occupied = false;
            self.vram_slots[slot].pin_count = 0;
            self.vram_slots[slot].in_lru = false;
            out_slots[count] = slot;
            count += 1;
        }
        return count;
    }

    /// Reconcile pool metadata after GPU `hix2_qwen4_qsa_miss_plan` finishes:
    /// returns unused `reserved_slots[used_miss_count..]` to `vram_free` and binds
    /// newly populated `planned_vram_slots` to their `logical_blocks` keys.
    pub fn commitGpuMissPlan(
        self: *QsaWorkingSetPool,
        seq_idx: u16,
        layer_idx: u16,
        logical_blocks: []const u32,
        planned_vram_slots: []const u32,
        reserved_slots: []const u32,
        used_miss_count: usize,
        pin_slots: bool,
    ) !void {
        if (planned_vram_slots.len < logical_blocks.len) return error.BufferTooSmall;
        const clamped_used = @min(used_miss_count, reserved_slots.len);
        for (reserved_slots[clamped_used..]) |unused_slot| {
            std.debug.assert(unused_slot < self.cfg.num_vram_slots);
            self.vram_slots[unused_slot].occupied = false;
            self.vram_slots[unused_slot].pin_count = 0;
            self.vram_slots[unused_slot].in_lru = false;
            self.vram_free[self.vram_free_len] = unused_slot;
            self.vram_free_len += 1;
        }

        for (logical_blocks, 0..) |lb, i| {
            const slot = planned_vram_slots[i];
            if (slot == NONE_U32) continue;
            if (slot >= self.cfg.num_vram_slots) return error.InvalidArgs;
            const key = BlockKey{
                .seq_idx = seq_idx,
                .layer_idx = layer_idx,
                .logical_blk = lb,
            };
            const ram_idx = try self.ramSlotIndex(key);
            const m = &self.vram_slots[slot];
            if (!m.occupied or !m.key.eql(key)) {
                m.key = key;
                m.occupied = true;
                m.pin_count = 0;
                m.gen +%= 1;
                m.lru_prev = NONE_U32;
                m.lru_next = NONE_U32;
                m.in_lru = false;
                self.setResidency(ram_idx, @intCast(slot));
                self.stats.misses += 1;
            } else {
                m.gen +%= 1;
                self.stats.hits += 1;
            }
            if (pin_slots) {
                if (m.in_lru) self.lruUnlink(slot);
                if (m.pin_count == 0) self.pinned_len += 1;
                m.pin_count +|= 1;
            } else if (m.pin_count == 0) {
                if (m.in_lru and self.lru_head != slot) {
                    self.lruUnlink(slot);
                    self.lruInsertHead(slot);
                } else if (!m.in_lru) {
                    self.lruInsertHead(slot);
                }
            }
        }
        self.stats.blits_built += clamped_used;
        self.stats.bytes_h2d_planned += clamped_used * self.cfg.block_bytes;
    }

    /// Host reference implementation matching `hix2_qwen4_qsa_tail_union_warmup`:
    /// Computes per-logical-block max over the last `<= 512` prefill tokens'
    /// compressed indexer scores and writes up to `budget_blocks` unique logical
    /// block IDs into `out_warm_blocks`.
    pub fn computePrefillTailUnionTopK(
        allocator: std.mem.Allocator,
        scores: []const f32,
        num_tail_tokens: usize,
        num_comp_blocks: usize,
        score_stride: usize,
        comp_per_logical: usize,
        budget_blocks: usize,
        out_warm_blocks: []u32,
    ) !usize {
        if (num_tail_tokens == 0 or num_comp_blocks == 0 or budget_blocks == 0) return 0;
        const cpl = if (comp_per_logical == 0) 1 else comp_per_logical;
        const n_logical = (num_comp_blocks + cpl - 1) / cpl;
        const k = @min(budget_blocks, n_logical);
        if (out_warm_blocks.len < k) return error.BufferTooSmall;

        if (n_logical <= budget_blocks) {
            for (0..n_logical) |b| out_warm_blocks[b] = @intCast(b);
            return n_logical;
        }

        const stride = @max(score_stride, num_comp_blocks);
        const t_end = num_tail_tokens;
        const t_start = if (t_end > 512) (t_end - 512) else 0;
        if (scores.len < (t_end - 1) * stride + num_comp_blocks) return error.InvalidArgs;

        const Entry = struct {
            score_u32: u32,
            blk: u32,
        };
        const entries = try allocator.alloc(Entry, n_logical);
        defer allocator.free(entries);

        for (0..n_logical) |lb| {
            const cb_begin = lb * cpl;
            const cb_end = @min(cb_begin + cpl, num_comp_blocks);
            var mx: u32 = 0;
            for (t_start..t_end) |t| {
                const row = scores[t * stride .. t * stride + num_comp_blocks];
                for (cb_begin..cb_end) |cb| {
                    const bits: u32 = @bitCast(row[cb]);
                    const nonneg: u32 = if ((bits & 0x8000_0000) != 0 or (bits & 0x7FFF_FFFF) > 0x7F80_0000)
                        0
                    else
                        bits;
                    if (nonneg > mx) mx = nonneg;
                }
            }
            entries[lb] = .{ .score_u32 = mx, .blk = @intCast(lb) };
        }

        std.mem.sort(Entry, entries, {}, struct {
            fn lessThan(_: void, a: Entry, b: Entry) bool {
                if (a.score_u32 != b.score_u32) return a.score_u32 > b.score_u32;
                return a.blk < b.blk;
            }
        }.lessThan);

        for (0..k) |i| {
            out_warm_blocks[i] = entries[i].blk;
        }
        return k;
    }

    /// Structural invariant verifier (used by unit tests to guarantee zero leaks
    /// and intact doubly-linked LRU + residency mirror consistency).
    pub fn checkInvariants(self: *const QsaWorkingSetPool) !void {
        if (self.vram_free_len + self.pinned_len + self.lru_len != self.cfg.num_vram_slots) {
            return error.SlotAccountingMismatch;
        }
        for (0..self.total_ram_slots) |r| {
            if (self.ram_to_vram_slot[r] != self.ram_to_vram_mirror[r]) {
                return error.ResidencyMirrorMismatch;
            }
            const v = self.ram_to_vram_mirror[r];
            if (v >= 0) {
                const slot: u32 = @intCast(v);
                if (slot >= self.cfg.num_vram_slots) return error.InvalidSlot;
                const m = self.vram_slots[slot];
                if (!m.occupied) return error.ResidencyPointsToUnoccupied;
                const back_r = try self.ramSlotIndex(m.key);
                if (back_r != r) return error.ResidencyKeyMismatch;
            }
        }

        var walk_cnt: usize = 0;
        var prev: u32 = NONE_U32;
        var cur: u32 = self.lru_head;
        while (cur != NONE_U32) {
            if (cur >= self.cfg.num_vram_slots) return error.InvalidSlot;
            const m = self.vram_slots[cur];
            if (!m.occupied or !m.in_lru or m.pin_count != 0) return error.CorruptLruNode;
            if (m.lru_prev != prev) return error.CorruptLruPrev;
            prev = cur;
            cur = m.lru_next;
            walk_cnt += 1;
            if (walk_cnt > self.cfg.num_vram_slots) return error.LruCycle;
        }
        if (prev != self.lru_tail) return error.CorruptLruTail;
        if (walk_cnt != self.lru_len) return error.LruLenMismatch;
    }
};

// ===========================================================================
// Host Unit Tests (CPU-only, zero GPU hardware required)
// ===========================================================================

test "ABI struct sizes for Hix2BlitDesc and Qwen4 QSA WS args" {
    try std.testing.expectEqual(@as(usize, 32), @sizeOf(abi.Hix2BlitDesc));
    try std.testing.expectEqual(@as(usize, 56), @sizeOf(abi.Hix2Qwen4QsaTailWarmupArgs));
    try std.testing.expectEqual(@as(usize, 104), @sizeOf(abi.Hix2Qwen4QsaMissPlanArgs));
}

test "QsaWorkingSetPool global cross-layer and cross-request exact-LRU eviction" {
    const allocator = std.testing.allocator;
    var pool = try QsaWorkingSetPool.init(allocator, null, .{
        .num_qsa_layers = 2,
        .max_seqs = 2,
        .max_blocks_per_seq = 16,
        .num_vram_slots = 4,
        .block_bytes = 256,
    });
    defer pool.deinit();
    try pool.checkInvariants();

    const k0 = BlockKey{ .seq_idx = 0, .layer_idx = 0, .logical_blk = 1 };
    const k1 = BlockKey{ .seq_idx = 0, .layer_idx = 1, .logical_blk = 2 };
    const k2 = BlockKey{ .seq_idx = 1, .layer_idx = 0, .logical_blk = 3 };
    const k3 = BlockKey{ .seq_idx = 1, .layer_idx = 1, .logical_blk = 4 };
    const k4 = BlockKey{ .seq_idx = 0, .layer_idx = 1, .logical_blk = 9 };

    const s0 = try pool.allocOrEvictSlot(k0);
    const s1 = try pool.allocOrEvictSlot(k1);
    const s2 = try pool.allocOrEvictSlot(k2);
    const s3 = try pool.allocOrEvictSlot(k3);
    try std.testing.expect(s2 != s0 and s2 != s1 and s2 != s3);
    try std.testing.expectEqual(@as(usize, 0), pool.freeSlotCount());
    try std.testing.expectEqual(@as(usize, 4), pool.lruLen());
    try std.testing.expectEqual(s3, pool.lru_head);
    try std.testing.expectEqual(s0, pool.lru_tail);
    try pool.checkInvariants();

    // Touch k0 (cross-request & cross-layer) via allocOrEvictSlot -> moves s0 to MRU head;
    // s1 becomes the new global LRU tail.
    const s0_again = try pool.allocOrEvictSlot(k0);
    try std.testing.expectEqual(s0, s0_again);
    try std.testing.expectEqual(s0, pool.lru_head);
    try std.testing.expectEqual(s1, pool.lru_tail);
    try pool.checkInvariants();

    // Allocate k4 -> must evict global LRU tail s1 (k1).
    const s4 = try pool.allocOrEvictSlot(k4);
    try std.testing.expectEqual(s1, s4);
    try std.testing.expectEqual(@as(?u32, null), pool.lookupVramSlot(k1));
    try std.testing.expectEqual(@as(?u32, s1), pool.lookupVramSlot(k4));
    try std.testing.expectEqual(@as(u64, 1), pool.stats.evictions);
    try pool.checkInvariants();
}

test "QsaWorkingSetPool pinning protection and refcount balance" {
    const allocator = std.testing.allocator;
    var pool = try QsaWorkingSetPool.init(allocator, null, .{
        .num_qsa_layers = 2,
        .max_seqs = 2,
        .max_blocks_per_seq = 8,
        .num_vram_slots = 3,
        .block_bytes = 128,
    });
    defer pool.deinit();

    const k0 = BlockKey{ .seq_idx = 0, .layer_idx = 0, .logical_blk = 0 };
    const k1 = BlockKey{ .seq_idx = 0, .layer_idx = 1, .logical_blk = 1 };
    const k2 = BlockKey{ .seq_idx = 1, .layer_idx = 0, .logical_blk = 2 };
    const k3 = BlockKey{ .seq_idx = 1, .layer_idx = 1, .logical_blk = 3 };

    const p0 = try pool.pinAndTouch(k0);
    try std.testing.expect(!p0.hit);
    // Pin k0 a second time (hit, pin_count = 2).
    const p0_dup = try pool.pinAndTouch(k0);
    try std.testing.expect(p0_dup.hit);
    try std.testing.expectEqual(p0.vram_slot, p0_dup.vram_slot);
    try std.testing.expectEqual(@as(u16, 2), pool.slotMeta(p0.vram_slot).pin_count);

    // Pin k1 and k2 (all 3 VRAM slots now pinned).
    _ = try pool.pinAndTouch(k1);
    _ = try pool.pinAndTouch(k2);
    try std.testing.expectEqual(@as(usize, 3), pool.pinnedSlotCount());
    try std.testing.expectEqual(@as(usize, 0), pool.lruLen());
    try pool.checkInvariants();

    // Eviction must fail with OutOfMemory while all slots are pinned.
    try std.testing.expectError(error.OutOfMemory, pool.pinAndTouch(k3));
    try std.testing.expectError(error.OutOfMemory, pool.allocOrEvictSlot(k3));

    // Unpin k0 once -> still pinned (pin_count == 1), still protected!
    try pool.unpin(k0);
    try std.testing.expectEqual(@as(u16, 1), pool.slotMeta(p0.vram_slot).pin_count);
    try std.testing.expectError(error.OutOfMemory, pool.allocOrEvictSlot(k3));

    // Unpin k1 -> enters LRU, so k3 can now evict k1 while k0 & k2 stay pinned!
    try pool.unpin(k1);
    try std.testing.expectEqual(@as(usize, 1), pool.lruLen());
    const p3 = try pool.pinAndTouch(k3);
    try std.testing.expect(!p3.hit);
    try std.testing.expect(pool.lookupVramSlot(k0) != null);
    try std.testing.expect(pool.lookupVramSlot(k2) != null);
    try std.testing.expectEqual(@as(?u32, null), pool.lookupVramSlot(k1));
    try pool.checkInvariants();

    // Unpin remaining slots -> all 3 enter unpinned LRU cleanly.
    try pool.unpin(k0);
    try pool.unpin(k2);
    try pool.unpin(k3);
    try std.testing.expectEqual(@as(usize, 0), pool.pinnedSlotCount());
    try std.testing.expectEqual(@as(usize, 3), pool.lruLen());
    try pool.checkInvariants();
}

test "QsaWorkingSetPool miss Hix2BlitDesc generation and host blit verification" {
    const allocator = std.testing.allocator;
    const block_bytes: usize = 64;
    var pool = try QsaWorkingSetPool.init(allocator, null, .{
        .num_qsa_layers = 2,
        .max_seqs = 2,
        .max_blocks_per_seq = 8,
        .num_vram_slots = 4,
        .block_bytes = block_bytes,
    });
    defer pool.deinit();

    // Populate distinct byte patterns in RAM slabs for blocks 1, 3, 5.
    const blks = [_]u32{ 1, 3, 5, 3 }; // includes duplicate 3
    for ([_]u32{ 1, 3, 5 }) |lb| {
        const rslot: u32 = @intCast(try pool.ramSlotIndex(.{ .seq_idx = 1, .layer_idx = 1, .logical_blk = lb }));
        const rslice = pool.ramSlotSlice(rslot).?;
        @memset(rslice, @as(u8, @intCast(0xA0 + lb)));
    }

    var planned: [4]u32 = undefined;
    var descs: [4]abi.Hix2BlitDesc = undefined;
    const res1 = try pool.buildMissBlitDescs(1, 1, &blks, &planned, &descs, true);
    try std.testing.expectEqual(@as(usize, 3), res1.miss_count);
    try std.testing.expectEqual(@as(usize, 1), res1.hit_count);
    try std.testing.expectEqual(planned[1], planned[3]); // duplicate block shares planned VRAM slot
    try pool.checkInvariants();

    // Execute generated Hix2BlitDesc copies on host emulation slices and verify bytes.
    for (descs[0..res1.miss_count]) |d| {
        try std.testing.expectEqual(@as(u64, block_bytes), d.nbytes);
        try std.testing.expectEqual(@as(u64, 0), d.flags);
        const dst: [*]u8 = @ptrFromInt(@as(usize, @intCast(d.dst_va)));
        const src: [*]const u8 = @ptrFromInt(@as(usize, @intCast(d.src_va)));
        @memcpy(dst[0..d.nbytes], src[0..d.nbytes]);
    }
    for ([_]struct { lb: u32, idx: usize }{
        .{ .lb = 1, .idx = 0 },
        .{ .lb = 3, .idx = 1 },
        .{ .lb = 5, .idx = 2 },
    }) |chk| {
        const vs = pool.vramSlotSlice(planned[chk.idx]).?;
        for (vs) |b| try std.testing.expectEqual(@as(u8, @intCast(0xA0 + chk.lb)), b);
    }

    // Second pass on same blocks -> 100% hits, 0 blit descs.
    const res2 = try pool.buildMissBlitDescs(1, 1, &blks, &planned, &descs, false);
    try std.testing.expectEqual(@as(usize, 0), res2.miss_count);
    try std.testing.expectEqual(@as(usize, 4), res2.hit_count);

    // Unpin all pins from first pass (4 pins: 1x1, 2x3, 1x5).
    for (blks) |lb| {
        try pool.unpin(.{ .seq_idx = 1, .layer_idx = 1, .logical_blk = lb });
    }
    try std.testing.expectEqual(@as(usize, 0), pool.pinnedSlotCount());
    try pool.checkInvariants();
}

test "QsaWorkingSetPool Prefill Tail Top-k Union warmup (<=512 and >512 tokens, comp_per_logical=4)" {
    const allocator = std.testing.allocator;
    const num_tail_tokens: usize = 600; // > 512 so only last 512 tokens [88..600) are considered
    const num_comp_blocks: usize = 32; // -> 8 logical blocks with comp_per_logical = 4
    const scores = try allocator.alloc(f32, num_tail_tokens * num_comp_blocks);
    defer allocator.free(scores);
    @memset(scores, 0.0);

    // Put a huge decoy score in token 10 (outside last 512 window!) on compressed block 0 (logical 0).
    scores[10 * num_comp_blocks + 0] = 999.0;
    // Put real high scores inside the last 512 tokens [88..600):
    // logical 5 (comp 20..23): 50.0
    scores[100 * num_comp_blocks + 22] = 50.0;
    // logical 2 (comp 8..11): 35.0
    scores[599 * num_comp_blocks + 9] = 35.0;
    // logical 7 (comp 28..31): 20.0
    scores[400 * num_comp_blocks + 31] = 20.0;
    // logical 1 (comp 4..7): -5.0 (clamped to 0) and 5.0
    scores[300 * num_comp_blocks + 4] = -5.0;
    scores[300 * num_comp_blocks + 5] = 5.0;

    var warm_blocks: [3]u32 = undefined;
    const warm_cnt = try QsaWorkingSetPool.computePrefillTailUnionTopK(
        allocator,
        scores,
        num_tail_tokens,
        num_comp_blocks,
        num_comp_blocks,
        4,
        3,
        &warm_blocks,
    );
    try std.testing.expectEqual(@as(usize, 3), warm_cnt);
    try std.testing.expectEqualSlices(u32, &.{ 5, 2, 7 }, &warm_blocks);

    // Apply warm-up into working set pool (pre-populate logical 2 so only 5 & 7 emit blits).
    var pool = try QsaWorkingSetPool.init(allocator, null, .{
        .num_qsa_layers = 2,
        .max_seqs = 1,
        .max_blocks_per_seq = 16,
        .num_vram_slots = 4,
        .block_bytes = 128,
    });
    defer pool.deinit();

    _ = try pool.allocOrEvictSlot(.{ .seq_idx = 0, .layer_idx = 1, .logical_blk = 2 });
    var descs: [3]abi.Hix2BlitDesc = undefined;
    const n_blits = try pool.applyPrefillTailWarmup(0, 1, &warm_blocks, 3, &descs);
    try std.testing.expectEqual(@as(usize, 2), n_blits);
    try std.testing.expect(pool.lookupVramSlot(.{ .seq_idx = 0, .layer_idx = 1, .logical_blk = 5 }) != null);
    try std.testing.expect(pool.lookupVramSlot(.{ .seq_idx = 0, .layer_idx = 1, .logical_blk = 2 }) != null);
    try std.testing.expect(pool.lookupVramSlot(.{ .seq_idx = 0, .layer_idx = 1, .logical_blk = 7 }) != null);
    try std.testing.expectEqual(@as(usize, 1), pool.freeSlotCount());
    try pool.checkInvariants();
}

test "QsaWorkingSetPool GPU miss-plan handoff, sequence release, and zero slot leaks" {
    const allocator = std.testing.allocator;
    var pool = try QsaWorkingSetPool.init(allocator, null, .{
        .num_qsa_layers = 2,
        .max_seqs = 2,
        .max_blocks_per_seq = 8,
        .num_vram_slots = 6,
        .block_bytes = 64,
    });
    defer pool.deinit();

    // Seed 1 resident block for seq 0, layer 0, blk 2; and 2 blocks for seq 1.
    const existing = try pool.allocOrEvictSlot(.{ .seq_idx = 0, .layer_idx = 0, .logical_blk = 2 });
    _ = try pool.allocOrEvictSlot(.{ .seq_idx = 1, .layer_idx = 0, .logical_blk = 0 });
    _ = try pool.allocOrEvictSlot(.{ .seq_idx = 1, .layer_idx = 1, .logical_blk = 1 });

    // Reserve up to 3 free slots for simulated GPU miss planner.
    var reserved: [3]u32 = undefined;
    const n_res = pool.preallocFreeSlots(&reserved);
    try std.testing.expectEqual(@as(usize, 3), n_res);
    try std.testing.expectEqual(@as(usize, 0), pool.freeSlotCount());

    // Simulate GPU miss_plan for sel_blocks = [2, 4, 6]:
    // blk 2 is hit (existing), blk 4 & blk 6 miss and take reserved[0], reserved[1].
    const sel = [_]u32{ 2, 4, 6 };
    const base_ram = try pool.ramBaseSlot(0, 0);
    pool.ram_to_vram_slot[base_ram + 4] = @intCast(reserved[0]);
    pool.ram_to_vram_slot[base_ram + 6] = @intCast(reserved[1]);
    try pool.syncResidencyToMirror();
    const planned = [_]u32{ existing, reserved[0], reserved[1] };

    try pool.commitGpuMissPlan(0, 0, &sel, &planned, &reserved, 2, true);
    // Unused reserved[2] must be returned to free list!
    try std.testing.expectEqual(@as(usize, 1), pool.freeSlotCount());
    try std.testing.expectEqual(@as(usize, 3), pool.pinnedSlotCount());
    try pool.checkInvariants();

    // Release seq 0 completely -> all 3 seq-0 slots (even pinned) return to free list,
    // while seq 1's 2 slots remain untouched!
    const freed_s0 = pool.releaseSeq(0);
    try std.testing.expectEqual(@as(usize, 3), freed_s0);
    try std.testing.expectEqual(@as(usize, 4), pool.freeSlotCount());
    try std.testing.expectEqual(@as(usize, 0), pool.pinnedSlotCount());
    try std.testing.expectEqual(@as(usize, 2), pool.lruLen());
    try pool.checkInvariants();

    const freed_s1 = pool.releaseSeq(1);
    try std.testing.expectEqual(@as(usize, 2), freed_s1);
    try std.testing.expectEqual(@as(usize, 6), pool.freeSlotCount());
    try std.testing.expectEqual(@as(usize, 0), pool.lruLen());
    try pool.checkInvariants();
}

test "QsaWorkingSetPool device != null HAL allocation path (mock HAL, zero leaks)" {
    const MockHal = struct {
        allocator: std.mem.Allocator,
        alloc_count: usize = 0,
        free_count: usize = 0,
        next_va: u64 = 0x1_0000_0000,

        fn initDevices(_: *anyopaque, _: []const u32) hal.Error!hal.TopologyInfo {
            return error.Unsupported;
        }
        fn deinitFn(_: *anyopaque) void {}
        fn allocMem(ctx: *anyopaque, dev: u32, bytes: usize, kind: hal.MemKind) hal.Error!hal.GpuBuf {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            const mem = self.allocator.alignedAlloc(u8, .fromByteUnits(64), bytes) catch return error.OutOfMemory;
            @memset(mem, 0);
            self.alloc_count += 1;
            const va = self.next_va;
            self.next_va += std.mem.alignForward(u64, bytes, 4096);
            return .{
                .va = va,
                .size = bytes,
                .handle = @intFromPtr(mem.ptr),
                .host_ptr = if (kind == .host_pinned) mem.ptr else null,
                .kind = kind,
                .dev_idx = dev,
            };
        }
        fn freeMem(ctx: *anyopaque, buf: hal.GpuBuf) void {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            const ptr: [*]align(64) u8 = @ptrFromInt(@as(usize, @intCast(buf.handle)));
            self.allocator.free(ptr[0..@intCast(buf.size)]);
            self.free_count += 1;
        }
        fn importDmabuf(_: *anyopaque, _: u32, _: i32, _: usize) hal.Error!hal.GpuBuf {
            return error.Unsupported;
        }
        fn enablePeerAccess(_: *anyopaque, _: u32, _: u32, _: hal.GpuBuf) hal.Error!u64 {
            return error.Unsupported;
        }
        fn loadHsaco(_: *anyopaque, _: u32, _: []const u8) hal.Error!hal.ModuleHandle {
            return error.Unsupported;
        }
        fn getKernel(_: *anyopaque, _: hal.ModuleHandle, _: [:0]const u8) hal.Error!hal.KernelDesc {
            return error.Unsupported;
        }
        fn createQueue(_: *anyopaque, _: u32, _: hal.QueuePriority) hal.Error!hal.QueueHandle {
            return error.Unsupported;
        }
        fn destroyQueue(_: *anyopaque, _: hal.QueueHandle) void {}
        fn submitKernel(_: *anyopaque, _: hal.QueueHandle, _: hal.KernelDesc, _: [3]u32, _: [3]u32, _: u32, _: []const u8, _: ?*hal.Signal) hal.Error!void {
            return error.Unsupported;
        }
        fn submitKernelEx(_: *anyopaque, _: hal.QueueHandle, _: hal.KernelDesc, _: [3]u32, _: [3]u32, _: u32, _: []const u8, _: ?*hal.Signal, _: hal.DispatchOpts) hal.Error!void {
            return error.Unsupported;
        }
        fn flushQueue(_: *anyopaque, _: hal.QueueHandle) void {}
        fn submitBarrier(_: *anyopaque, _: hal.QueueHandle, _: []const hal.Signal, _: ?*hal.Signal) hal.Error!void {
            return error.Unsupported;
        }
        fn waitSignal(_: *anyopaque, _: hal.QueueHandle, _: *hal.Signal, _: u64) hal.Error!void {
            return error.Unsupported;
        }
        fn pollSignal(_: *anyopaque, _: *const hal.Signal) bool {
            return true;
        }
        fn submitCopyAsync(_: *anyopaque, _: hal.QueueHandle, _: u64, _: u64, _: usize, _: ?*hal.Signal) hal.Error!void {
            return error.Unsupported;
        }
        fn submitCopyBatchAsync(_: *anyopaque, _: hal.QueueHandle, _: u64, _: u64, _: u32, _: ?*hal.Signal) hal.Error!void {
            return error.Unsupported;
        }
        fn copyH2D(_: *anyopaque, _: hal.GpuBuf, _: usize, _: []const u8) hal.Error!void {
            return error.Unsupported;
        }
        fn copyD2H(_: *anyopaque, _: []u8, _: hal.GpuBuf, _: usize) hal.Error!void {
            return error.Unsupported;
        }
        fn allocSignal(_: *anyopaque, _: u32) hal.Error!hal.Signal {
            return error.Unsupported;
        }
        fn freeSignal(_: *anyopaque, _: u32, _: hal.Signal) void {}
        fn simdCount(_: *anyopaque, _: u32) u32 {
            return 64;
        }
        fn gfxTarget(_: *anyopaque, _: u32) u32 {
            return 100300;
        }
        fn beginGraphCapture(_: *anyopaque, _: hal.QueueHandle, _: *hal.AqlGraph) hal.Error!void {
            return error.Unsupported;
        }
        fn endGraphCapture(_: *anyopaque, _: hal.QueueHandle) hal.Error!void {
            return error.Unsupported;
        }
        fn replayGraph(_: *anyopaque, _: hal.QueueHandle, _: *const hal.AqlGraph, _: ?*hal.Signal) hal.Error!void {
            return error.Unsupported;
        }

        const vtable = hal.DeviceHAL.VTable{
            .initDevices = initDevices,
            .deinit = deinitFn,
            .allocMem = allocMem,
            .importDmabuf = importDmabuf,
            .freeMem = freeMem,
            .enablePeerAccess = enablePeerAccess,
            .loadHsaco = loadHsaco,
            .getKernel = getKernel,
            .createQueue = createQueue,
            .destroyQueue = destroyQueue,
            .submitKernel = submitKernel,
            .submitKernelEx = submitKernelEx,
            .flushQueue = flushQueue,
            .submitBarrier = submitBarrier,
            .waitSignal = waitSignal,
            .pollSignal = pollSignal,
            .submitCopyAsync = submitCopyAsync,
            .submitCopyBatchAsync = submitCopyBatchAsync,
            .copyH2D = copyH2D,
            .copyD2H = copyD2H,
            .allocSignal = allocSignal,
            .freeSignal = freeSignal,
            .simdCount = simdCount,
            .gfxTarget = gfxTarget,
            .beginGraphCapture = beginGraphCapture,
            .endGraphCapture = endGraphCapture,
            .replayGraph = replayGraph,
        };
    };

    var mock = MockHal{ .allocator = std.testing.allocator };
    const dev = hal.DeviceHAL{ .ctx = &mock, .vtable = &MockHal.vtable };
    {
        var pool = try QsaWorkingSetPool.init(std.testing.allocator, dev, .{
            .dev_idx = 0,
            .num_qsa_layers = 2,
            .max_seqs = 2,
            .max_blocks_per_seq = 4,
            .num_vram_slots = 3,
            .block_bytes = 256,
        });
        defer pool.deinit();

        try std.testing.expectEqual(@as(usize, 3), mock.alloc_count);
        try std.testing.expectEqual(pool.vram_buf.?.va, pool.vramPoolVa());
        try std.testing.expectEqual(pool.ram_buf.?.va, pool.ramPoolVa());
        try std.testing.expectEqual(pool.residency_buf.?.va, pool.residencyVa());

        var descs: [2]abi.Hix2BlitDesc = undefined;
        const plan = try pool.buildMissBlitDescs(1, 0, &.{ 1, 3 }, null, &descs, true);
        try std.testing.expectEqual(@as(usize, 2), plan.miss_count);
        try std.testing.expectEqual(pool.vramSlotVa(0), descs[0].dst_va);
        try std.testing.expectEqual(pool.ramSlotVa(try pool.ramBaseSlot(1, 0) + 1), descs[0].src_va);
        try pool.checkInvariants();
    }
    try std.testing.expectEqual(@as(usize, 3), mock.free_count);
}
