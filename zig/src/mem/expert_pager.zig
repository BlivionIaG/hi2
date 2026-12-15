const std = @import("std");
const linux = std.os.linux;
const abi = @import("abi");
const hal = @import("../hal/hal.zig");
const hi2_v5 = @import("../loader/hi2_v5.zig");
const hi2_v6 = @import("../loader/hi2_v6.zig");
const vpage = @import("vpage.zig");

pub const MoeOffloadConfig = struct {
    dev_idx: u32 = 0,
    vram_kind: hal.MemKind = .device_cached,
    vram_budget_mb: usize = 0,
    ram_budget_mb: usize = 0,
    vram_slots_per_layer: usize = 0,
    ram_slots_per_layer: usize = 0,
    disk_path: ?[]const u8 = null,
    layer_weights: ?[]const f32 = null,
    min_slots_per_layer: usize = 8,
};

pub const MoeOffloadStats = struct {
    hits_vram: u64 = 0,
    misses_h2d: u64 = 0,
    prefetches_issued: u64 = 0,
    lookahead_prefetches: u64 = 0,
    lookahead_hits: u64 = 0,
    evictions_clean: u64 = 0,
    evictions_dirty_d2h: u64 = 0,
    bytes_h2d: u64 = 0,
    bytes_disk_read: u64 = 0,
};

pub const LastDescWrite = struct {
    buf: hal.GpuBuf,
    off: usize,
    word: [4]u8,
};

pub fn writeDescTable(
    dev: hal.DeviceHAL,
    buf: hal.GpuBuf,
    off: usize,
    bytes: []const u8,
    last_write: *?LastDescWrite,
) !void {
    if (buf.host_ptr) |hp| {
        @memcpy(hp[off .. off + bytes.len], bytes);
        if (bytes.len >= 4) {
            last_write.* = .{ .buf = buf, .off = off, .word = bytes[0..4].* };
        } else {
            try dev.copyH2D(buf, off, bytes);
        }
    } else {
        try dev.copyH2D(buf, off, bytes);
    }
}

pub fn flushDescBar(dev_opt: ?hal.DeviceHAL, last_write: ?LastDescWrite) !void {
    if (last_write) |lw| {
        if (dev_opt) |dev| {
            // Single trailing 4-byte copyH2D emits sfence + BAR readback AND bumps
            // KfdAql.host_write_gen so the next compute dispatch acquires .system (L2 inv).
            try dev.copyH2D(lw.buf, lw.off, &lw.word);
        }
    }
}

fn containsU32(haystack: []const u32, needle: u32) bool {
    for (haystack) |v| {
        if (v == needle) return true;
    }
    return false;
}

var spill_tmp_seq: std.atomic.Value(u32) = std.atomic.Value(u32).init(0);

/// Generic 3-tier MoE Expert Weight Pager (VRAM slot pool <-> Pinned Host RAM <-> Disk)
/// built on `VirtualPagePool` + `vpage.allocateLayerSlots` knapsack allocation.
pub fn ExpertPager(comptime Format: type) type {
    return struct {
        const Self = @This();

        pub const LayerPool = struct {
            pool: vpage.VirtualPagePool,
            metas: []Format.ExpertMeta,
            cached_slot_va: []u64,
            tables: Format.DescTables = .{},
            pinned_eids: std.ArrayList(u32) = .empty,
            prefetched_eids: std.ArrayList(u32) = .empty,
        };

        allocator: std.mem.Allocator,
        device: ?hal.DeviceHAL,
        q_copy: ?hal.QueueHandle,
        dev_idx: u32,
        num_layers: usize,
        num_experts: usize,
        layers: []LayerPool,
        disk_fd: ?linux.fd_t = null,
        owns_disk_fd: bool = false,
        owned_disk_path_z: ?[:0]u8 = null,
        disk_next_off: u64 = 0,
        lookahead_hits: u64 = 0,
        lookahead_prefetches: u64 = 0,

        pub fn init(
            allocator: std.mem.Allocator,
            device: ?hal.DeviceHAL,
            q_copy: ?hal.QueueHandle,
            blobs: Format.BlobSet,
            cfg: MoeOffloadConfig,
        ) !Self {
            if (device != null and q_copy == null) return error.InvalidGpu;
            const dims = try Format.validateAndCount(blobs);
            const n_layers = dims.n_layers;
            const n_exp = dims.n_exp;

            const all_metas = try allocator.alloc([]Format.ExpertMeta, n_layers);
            defer {
                for (all_metas) |m| allocator.free(m);
                allocator.free(all_metas);
            }
            @memset(all_metas, &.{});

            const page_bytes_per_layer = try allocator.alloc(usize, n_layers);
            defer allocator.free(page_bytes_per_layer);

            for (0..n_layers) |l| {
                const parsed = try Format.parseLayerMetas(allocator, blobs, l, n_exp);
                all_metas[l] = parsed.metas;
                page_bytes_per_layer[l] = parsed.page_bytes;
            }

            // Compute non-uniform VRAM slot allocation via `vpage.allocateLayerSlots`.
            const min_floor = @min(n_exp, @max(@as(usize, 1), cfg.min_slots_per_layer));
            const vram_slots_per_layer = try allocator.alloc(usize, n_layers);
            defer allocator.free(vram_slots_per_layer);
            if (cfg.vram_slots_per_layer > 0) {
                @memset(vram_slots_per_layer, @min(n_exp, @max(min_floor, cfg.vram_slots_per_layer)));
            } else {
                var pb_sum: usize = 0;
                for (page_bytes_per_layer) |pb| pb_sum += pb;
                const avg_pb = @max(@as(usize, 256), pb_sum / n_layers);
                const budget_bytes = cfg.vram_budget_mb * 1024 * 1024;
                const raw_total_slots = @max(n_layers * min_floor, budget_bytes / avg_pb);
                const bonus_budget = raw_total_slots -| (n_layers * min_floor);

                const bonus_caps = try allocator.alloc(usize, n_layers);
                defer allocator.free(bonus_caps);
                const bonus_out = try allocator.alloc(usize, n_layers);
                defer allocator.free(bonus_out);
                const default_weights = try allocator.alloc(f32, n_layers);
                defer allocator.free(default_weights);
                for (0..n_layers) |l| {
                    bonus_caps[l] = n_exp - min_floor;
                    default_weights[l] = 1.0;
                }
                const weights = if (cfg.layer_weights) |lw| blk: {
                    if (lw.len != n_layers) return error.LengthMismatch;
                    break :blk lw;
                } else default_weights;

                vpage.allocateLayerSlots(bonus_budget, weights, bonus_caps, bonus_out);
                for (0..n_layers) |l| {
                    vram_slots_per_layer[l] = min_floor + bonus_out[l];
                }
            }

            // Determine per-layer RAM slots & whether 3-tier Disk backing is needed.
            const ram_slots_per_layer = try allocator.alloc(usize, n_layers);
            defer allocator.free(ram_slots_per_layer);
            var need_disk = false;
            if (cfg.ram_slots_per_layer > 0) {
                for (0..n_layers) |l| {
                    ram_slots_per_layer[l] = @min(n_exp, cfg.ram_slots_per_layer);
                    if (ram_slots_per_layer[l] < n_exp) need_disk = true;
                }
            } else if (cfg.ram_budget_mb > 0) {
                var total_exp_bytes: usize = 0;
                for (page_bytes_per_layer) |pb| total_exp_bytes += pb * n_exp;
                const ram_budget_bytes = cfg.ram_budget_mb * 1024 * 1024;
                if (ram_budget_bytes < total_exp_bytes) {
                    need_disk = true;
                    var pb_sum: usize = 0;
                    for (page_bytes_per_layer) |pb| pb_sum += pb;
                    const avg_pb = @max(@as(usize, 256), pb_sum / n_layers);
                    const per_l = @max(@as(usize, 1), (ram_budget_bytes / avg_pb) / n_layers);
                    for (0..n_layers) |l| {
                        ram_slots_per_layer[l] = @min(n_exp, @max(per_l, @min(n_exp, vram_slots_per_layer[l])));
                    }
                } else {
                    @memset(ram_slots_per_layer, n_exp);
                }
            } else {
                @memset(ram_slots_per_layer, n_exp);
            }

            var disk_fd_opt: ?linux.fd_t = null;
            var owns_disk_fd = false;
            var path_z_opt: ?[:0]u8 = null;
            errdefer {
                if (owns_disk_fd) {
                    if (disk_fd_opt) |fd| _ = linux.close(fd);
                }
                if (path_z_opt) |pz| {
                    _ = linux.unlink(pz.ptr);
                    allocator.free(pz);
                }
            }
            if (need_disk or cfg.disk_path != null) {
                const pz = if (cfg.disk_path) |dp|
                    try allocator.allocSentinel(u8, dp.len, 0)
                else blk: {
                    const pid: u32 = @intCast(linux.getpid());
                    const seq = spill_tmp_seq.fetchAdd(1, .monotonic);
                    break :blk try std.fmt.allocPrintSentinel(allocator, Format.tmp_fmt, .{ pid, seq }, 0);
                };
                errdefer if (path_z_opt == null) allocator.free(pz);
                if (cfg.disk_path) |dp| @memcpy(pz, dp);
                const rc = linux.open(pz.ptr, .{ .ACCMODE = .RDWR, .CREAT = true, .EXCL = true, .NOFOLLOW = true, .CLOEXEC = true }, 0o600);
                if (linux.errno(rc) != .SUCCESS) return error.OpenFailed;
                disk_fd_opt = @intCast(rc);
                owns_disk_fd = true;
                path_z_opt = pz;
            }

            const layers = try allocator.alloc(LayerPool, n_layers);
            errdefer allocator.free(layers);

            var inited_layers: usize = 0;
            errdefer {
                for (0..inited_layers) |li| {
                    layers[li].pinned_eids.deinit(allocator);
                    layers[li].prefetched_eids.deinit(allocator);
                    allocator.free(layers[li].cached_slot_va);
                    allocator.free(layers[li].metas);
                    layers[li].pool.deinit();
                }
            }

            var disk_next_off: u64 = 0;
            for (0..n_layers) |l| {
                var pool = try vpage.VirtualPagePool.init(allocator, device, q_copy, .{
                    .dev_idx = cfg.dev_idx,
                    .page_bytes = page_bytes_per_layer[l],
                    .num_pages = n_exp,
                    .num_vram_slots = vram_slots_per_layer[l],
                    .num_ram_slots = ram_slots_per_layer[l],
                    .disk_fd = disk_fd_opt,
                    .vram_kind = cfg.vram_kind,
                });
                errdefer pool.deinit();

                const owned_metas = try allocator.dupe(Format.ExpertMeta, all_metas[l]);
                errdefer allocator.free(owned_metas);
                const cached_va = try allocator.alloc(u64, n_exp);
                errdefer allocator.free(cached_va);
                @memset(cached_va, 0);

                const stage_slab = if (disk_fd_opt != null)
                    try allocator.alloc(u8, page_bytes_per_layer[l])
                else
                    null;
                defer if (stage_slab) |sb| allocator.free(sb);

                for (0..n_exp) |e| {
                    const em = &owned_metas[e];
                    if (disk_fd_opt) |dfd| {
                        const sb = stage_slab.?;
                        @memset(sb, 0);
                        Format.stageExpertSlab(em, sb, blobs, l);
                        try vpage.pwriteExactFd(dfd, sb, disk_next_off);
                        pool.bindDiskPage(@intCast(e), disk_next_off);
                        disk_next_off += page_bytes_per_layer[l];
                        if (pool.ram_free_len > 0) {
                            const rs = try pool.allocRamSlot();
                            @memcpy(pool.ramSlotSlice(rs).?, sb);
                            pool.bindRamPage(@intCast(e), rs, false);
                        }
                    } else {
                        const rs = try pool.allocRamSlot();
                        const dst = pool.ramSlotSlice(rs).?;
                        @memset(dst, 0);
                        Format.stageExpertSlab(em, dst, blobs, l);
                        pool.bindRamPage(@intCast(e), rs, false);
                    }
                }

                layers[l] = .{
                    .pool = pool,
                    .metas = owned_metas,
                    .cached_slot_va = cached_va,
                };
                inited_layers = l + 1;
            }

            return .{
                .allocator = allocator,
                .device = device,
                .q_copy = q_copy,
                .dev_idx = cfg.dev_idx,
                .num_layers = n_layers,
                .num_experts = n_exp,
                .layers = layers,
                .disk_fd = disk_fd_opt,
                .owns_disk_fd = owns_disk_fd,
                .owned_disk_path_z = path_z_opt,
                .disk_next_off = disk_next_off,
            };
        }

        pub fn deinit(self: *Self) void {
            for (self.layers) |*lp| {
                lp.pinned_eids.deinit(self.allocator);
                lp.prefetched_eids.deinit(self.allocator);
                self.allocator.free(lp.cached_slot_va);
                self.allocator.free(lp.metas);
                lp.pool.deinit();
            }
            self.allocator.free(self.layers);
            if (self.owns_disk_fd) {
                if (self.disk_fd) |fd| _ = linux.close(fd);
            }
            if (self.owned_disk_path_z) |pz| {
                _ = linux.unlink(pz.ptr);
                self.allocator.free(pz);
            }
        }

        pub fn layerVramSlots(self: *const Self, layer_idx: usize) usize {
            return self.layers[layer_idx].pool.cfg.num_vram_slots;
        }

        pub fn unpinLayer(self: *Self, layer_idx: usize) void {
            const lp = &self.layers[layer_idx];
            for (lp.pinned_eids.items) |eid| {
                lp.pool.unpin(eid);
            }
            lp.pinned_eids.clearRetainingCapacity();
        }

        pub fn unpinAllLayers(self: *Self) void {
            for (0..self.num_layers) |l| self.unpinLayer(l);
        }

        pub fn prepareLayerExperts(
            self: *Self,
            layer_idx: usize,
            expert_ids: []const u32,
            q_compute: ?hal.QueueHandle,
        ) !void {
            const lp = &self.layers[layer_idx];
            self.unpinLayer(layer_idx);
            errdefer self.unpinLayer(layer_idx);

            for (expert_ids) |eid| {
                if (eid >= self.num_experts) return error.InvalidExpertId;
                if (containsU32(lp.pinned_eids.items, eid)) continue;
                if (lp.pinned_eids.items.len >= lp.pool.cfg.num_vram_slots) return error.TooManyActiveExperts;
                lp.pool.pin(eid);
                try lp.pinned_eids.append(self.allocator, eid);
                if (containsU32(lp.prefetched_eids.items, eid)) {
                    self.lookahead_hits += 1;
                }
            }
            lp.prefetched_eids.clearRetainingCapacity();

            const n_pin = lp.pinned_eids.items.len;
            if (n_pin == 0) return;

            var stack_vas: [128]u64 = undefined;
            const heap_vas: ?[]u64 = if (n_pin > stack_vas.len) try self.allocator.alloc(u64, n_pin) else null;
            defer if (heap_vas) |hv| self.allocator.free(hv);
            const slot_vas = if (heap_vas) |hv| hv else stack_vas[0..n_pin];

            try lp.pool.ensureManyResident(lp.pinned_eids.items, q_compute, slot_vas);

            var last_write: ?LastDescWrite = null;
            for (lp.pinned_eids.items, 0..) |eid, i| {
                const slot_va = slot_vas[i];
                if (lp.cached_slot_va[eid] == slot_va) continue;
                try Format.writeExpertDescs(self.device, &lp.tables, &lp.metas[eid], eid, slot_va, &last_write);
                lp.cached_slot_va[eid] = slot_va;
            }
            try flushDescBar(self.device, last_write);
        }

        pub fn prefetchLayerExperts(
            self: *Self,
            layer_idx: usize,
            pred_ids: []const u32,
        ) !void {
            const lp = &self.layers[layer_idx];
            self.unpinLayer(layer_idx);
            lp.prefetched_eids.clearRetainingCapacity();

            for (pred_ids) |eid| {
                if (eid >= self.num_experts) continue;
                if (containsU32(lp.prefetched_eids.items, eid)) continue;
                if (lp.prefetched_eids.items.len >= lp.pool.cfg.num_vram_slots) break;
                try lp.prefetched_eids.append(self.allocator, eid);
            }
            const started_n = try lp.pool.prefetchManyH2D(lp.prefetched_eids.items);
            self.lookahead_prefetches += started_n;
        }

        pub fn snapshotStats(self: *const Self) MoeOffloadStats {
            var s = MoeOffloadStats{
                .lookahead_prefetches = self.lookahead_prefetches,
                .lookahead_hits = self.lookahead_hits,
            };
            for (self.layers) |lp| {
                s.hits_vram += lp.pool.stats.hits_vram;
                s.misses_h2d += lp.pool.stats.misses_h2d;
                s.prefetches_issued += lp.pool.stats.prefetches_issued;
                s.evictions_clean += lp.pool.stats.evictions_clean;
                s.evictions_dirty_d2h += lp.pool.stats.evictions_dirty_d2h;
                s.bytes_h2d += lp.pool.stats.bytes_h2d;
                s.bytes_disk_read += lp.pool.stats.bytes_disk_read;
            }
            return s;
        }
    };
}

const SliceRelMeta = struct {
    codes_copy_len: usize,
    block_off_copy_len: usize,
    block_nbits_copy_len: usize,
    row_scale_copy_len: usize,
    inv_col_scale_copy_len: usize,

    codes_rel: u64,
    block_off_rel: u64,
    block_nbits_rel: u64,
    row_scale_rel: u64,
    inv_col_scale_rel: u64,
    has_inv_col_scale: bool,
    total_bytes: usize,

    codes_src_off: usize,
    block_off_src_off: usize,
    block_nbits_src_off: usize,
    row_scale_src_off: usize,
    inv_col_scale_src_off: usize,

    cb2_i8: u32,
    cb3_i8_pos: u32,
    cb3_i8_neg: u32,
    cb4_i8: [4]u32,
    r_total: u32,
    k_cols: u32,
    rot_in: u16,
    rot_out: u16,
    flags: u32,
    col_off: u32,
    row_off: u32,
    is_v6: bool = false,
    uniform_cid: i32 = -1,
    n_words: u32 = 0,
    col_seed: u32 = hi2_v6.SEED_COL,
    row_seed: u32 = hi2_v6.SEED_ROW_V6,
    blk_scale_copy_len: usize = 0,
    blk_scale_rel: u64 = 0,
    blk_scale_src_off: usize = 0,
    blk_k: u32 = 0,

    fn parse(blob_bytes: []const u8, rec: hi2_v5.Hi2V5BlobRecord, base_rel: u64) !SliceRelMeta {
        const g_r: usize = (rec.r_total + hi2_v5.ROW_GROUP - 1) / hi2_v5.ROW_GROUP;
        const bo_off: usize = @intCast(rec.block_off_off);
        const bo_len: usize = (g_r + 1) * 4;
        if (bo_off + bo_len > blob_bytes.len) return error.InvalidBlob;
        const bo: [*]const u32 = @ptrCast(@alignCast(blob_bytes.ptr + bo_off));

        const codes_len: usize = @as(usize, bo[g_r]) * 4;
        const bnb_len: usize = g_r;
        const rs_len: usize = @as(usize, rec.r_total) * 4;
        const has_ics = (rec.inv_col_scale_off != 0);
        const ics_len: usize = if (has_ics) @as(usize, rec.k_cols) * 2 else 0;

        if (@as(usize, @intCast(rec.codes_off)) + codes_len > blob_bytes.len) return error.InvalidBlob;
        if (@as(usize, @intCast(rec.block_nbits_off)) + bnb_len > blob_bytes.len) return error.InvalidBlob;
        if (@as(usize, @intCast(rec.row_scale_off)) + rs_len > blob_bytes.len) return error.InvalidBlob;
        if (has_ics and @as(usize, @intCast(rec.inv_col_scale_off)) + ics_len > blob_bytes.len) return error.InvalidBlob;

        var cur: u64 = 0;
        const codes_rel = base_rel + cur;
        cur += std.mem.alignForward(u64, codes_len, 64);
        const bo_rel = base_rel + cur;
        cur += std.mem.alignForward(u64, bo_len, 64);
        const bnb_rel = base_rel + cur;
        cur += std.mem.alignForward(u64, bnb_len, 64);
        const rs_rel = base_rel + cur;
        cur += std.mem.alignForward(u64, rs_len, 64);
        var ics_rel: u64 = 0;
        if (has_ics) {
            ics_rel = base_rel + cur;
            cur += std.mem.alignForward(u64, ics_len, 64);
        }

        return .{
            .codes_copy_len = codes_len,
            .block_off_copy_len = bo_len,
            .block_nbits_copy_len = bnb_len,
            .row_scale_copy_len = rs_len,
            .inv_col_scale_copy_len = ics_len,
            .codes_rel = codes_rel,
            .block_off_rel = bo_rel,
            .block_nbits_rel = bnb_rel,
            .row_scale_rel = rs_rel,
            .inv_col_scale_rel = ics_rel,
            .has_inv_col_scale = has_ics,
            .total_bytes = @intCast(cur),
            .codes_src_off = @intCast(rec.codes_off),
            .block_off_src_off = bo_off,
            .block_nbits_src_off = @intCast(rec.block_nbits_off),
            .row_scale_src_off = @intCast(rec.row_scale_off),
            .inv_col_scale_src_off = if (has_ics) @intCast(rec.inv_col_scale_off) else 0,
            .cb2_i8 = rec.cb2_i8,
            .cb3_i8_pos = rec.cb3_i8_pos,
            .cb3_i8_neg = rec.cb3_i8_neg,
            .cb4_i8 = rec.cb4_i8,
            .r_total = rec.r_total,
            .k_cols = rec.k_cols,
            .rot_in = rec.rot_in,
            .rot_out = rec.rot_out,
            .flags = rec.flags,
            .col_off = rec.col_off,
            .row_off = rec.row_off,
        };
    }

    fn parseV6(blob_bytes: []const u8, hdr: *const hi2_v6.Hi2V6BlobHeader, s_idx: usize, base_rel: u64) !SliceRelMeta {
        const is_soa = (hdr.flags & hi2_v6.BLOB_FLAG_SOA) != 0;
        const has_cb3 = (hdr.flags & hi2_v6.BLOB_FLAG_HAS_CB3) != 0;
        const outer_svh = (hdr.flags & hi2_v6.BLOB_FLAG_OUTER_SVH) != 0;
        const has_blk_scale = (hdr.flags & hi2_v6.BLOB_FLAG_HAS_BLK_SCALE) != 0;
        const apply_rs = (!outer_svh) or (hdr.rot_out <= 1);
        const n_rt: usize = hdr.r_slice / hi2_v6.TILE_H_V6;
        const n_kt: usize = hdr.k_pad / hi2_v6.TILE_W_V6;
        const tiles_per_slice: usize = n_rt * n_kt;

        const to_len: usize = if (is_soa) 0 else (tiles_per_slice + 1) * 4;
        const to_off: usize = if (is_soa) 0 else @as(usize, @intCast(hdr.tile_off_off)) + s_idx * to_len;
        const tc_len: usize = if (is_soa) 0 else tiles_per_slice;
        const tc_off: usize = if (is_soa) 0 else @as(usize, @intCast(hdr.tile_cid_off)) + s_idx * tc_len;
        if (!is_soa and (to_off + to_len > blob_bytes.len or tc_off + tc_len > blob_bytes.len)) return error.InvalidBlob;

        const codes_len: usize = if (is_soa)
            tiles_per_slice * hdr.n_words * 4
        else blk: {
            const s_to: [*]const u32 = @ptrCast(@alignCast(blob_bytes.ptr + to_off));
            break :blk @as(usize, s_to[tiles_per_slice]) * 4;
        };
        const codes_off: usize = if (is_soa)
            @as(usize, @intCast(hdr.codes_off)) + s_idx * codes_len
        else blk: {
            const sco: [*]const u64 = @ptrCast(@alignCast(blob_bytes.ptr + @as(usize, @intCast(hdr.slice_codes_off_off))));
            break :blk @as(usize, @intCast(hdr.codes_off + sco[s_idx] * 4));
        };
        const rs_len: usize = @as(usize, hdr.r_slice) * 4;
        const rs_off: usize = @as(usize, @intCast(hdr.row_scale_off)) + s_idx * rs_len;
        if (codes_off + codes_len > blob_bytes.len or rs_off + rs_len > blob_bytes.len) return error.InvalidBlob;

        const bs_len: usize = if (has_blk_scale) @as(usize, hdr.r_slice) * (hdr.k_pad / hdr.blk_k) * 2 else 0;
        const bs_off: usize = if (has_blk_scale) @as(usize, @intCast(hdr.blk_scale_off)) + s_idx * bs_len else 0;
        if (has_blk_scale and bs_off + bs_len > blob_bytes.len) return error.InvalidBlob;

        const cb_pct: u16 = if (hdr.uniform_cid >= 0) hi2_v6.CODES_V6[@intCast(hdr.uniform_cid)].cb_pct else 100;
        const cb4: [4]u32 = if (has_cb3) blk: {
            const cb_ptr: [*]const u32 = @ptrCast(@alignCast(blob_bytes.ptr + @as(usize, @intCast(hdr.cb3_words_off)) + s_idx * 16));
            break :blk cb_ptr[0..4].*;
        } else hi2_v6.packCb3PairWords(null, null, cb_pct);

        var cur: u64 = 0;
        const codes_rel = base_rel + cur;
        cur += std.mem.alignForward(u64, codes_len, 64);
        const to_rel = if (to_len > 0) base_rel + cur else 0;
        cur += std.mem.alignForward(u64, to_len, 64);
        const tc_rel = if (tc_len > 0) base_rel + cur else 0;
        cur += std.mem.alignForward(u64, tc_len, 64);
        const rs_rel = base_rel + cur;
        cur += std.mem.alignForward(u64, rs_len, 64);
        const bs_rel = if (bs_len > 0) base_rel + cur else 0;
        cur += std.mem.alignForward(u64, bs_len, 64);

        return .{
            .codes_copy_len = codes_len,
            .block_off_copy_len = to_len,
            .block_nbits_copy_len = tc_len,
            .row_scale_copy_len = rs_len,
            .inv_col_scale_copy_len = 0,
            .codes_rel = codes_rel,
            .block_off_rel = to_rel,
            .block_nbits_rel = tc_rel,
            .row_scale_rel = rs_rel,
            .inv_col_scale_rel = 0,
            .has_inv_col_scale = false,
            .total_bytes = @intCast(cur),
            .codes_src_off = codes_off,
            .block_off_src_off = to_off,
            .block_nbits_src_off = tc_off,
            .row_scale_src_off = rs_off,
            .inv_col_scale_src_off = 0,
            .cb2_i8 = 0,
            .cb3_i8_pos = 0,
            .cb3_i8_neg = 0,
            .cb4_i8 = cb4,
            .r_total = hdr.r_slice,
            .k_cols = hdr.k_pad,
            .rot_in = hdr.rot_in,
            .rot_out = hdr.rot_out,
            .flags = hdr.flags | (if (apply_rs) abi.HIX2_HI2V6_FLAG_APPLY_RS else 0),
            .col_off = hdr.col_off,
            .row_off = hdr.row_off,
            .is_v6 = true,
            .uniform_cid = hdr.uniform_cid,
            .n_words = hdr.n_words,
            .col_seed = hdr.col_seed,
            .row_seed = hdr.row_seed,
            .blk_scale_copy_len = bs_len,
            .blk_scale_rel = bs_rel,
            .blk_scale_src_off = bs_off,
            .blk_k = if (has_blk_scale) hdr.blk_k else 0,
        };
    }

    fn copyIntoSlab(self: *const SliceRelMeta, dst_slab: []u8, blob_bytes: []const u8) void {
        @memcpy(dst_slab[@intCast(self.codes_rel)..][0..self.codes_copy_len], blob_bytes[self.codes_src_off..][0..self.codes_copy_len]);
        if (self.block_off_copy_len > 0) {
            @memcpy(dst_slab[@intCast(self.block_off_rel)..][0..self.block_off_copy_len], blob_bytes[self.block_off_src_off..][0..self.block_off_copy_len]);
        }
        if (self.block_nbits_copy_len > 0) {
            @memcpy(dst_slab[@intCast(self.block_nbits_rel)..][0..self.block_nbits_copy_len], blob_bytes[self.block_nbits_src_off..][0..self.block_nbits_copy_len]);
        }
        @memcpy(dst_slab[@intCast(self.row_scale_rel)..][0..self.row_scale_copy_len], blob_bytes[self.row_scale_src_off..][0..self.row_scale_copy_len]);
        if (self.has_inv_col_scale) {
            @memcpy(dst_slab[@intCast(self.inv_col_scale_rel)..][0..self.inv_col_scale_copy_len], blob_bytes[self.inv_col_scale_src_off..][0..self.inv_col_scale_copy_len]);
        }
        if (self.blk_scale_copy_len > 0) {
            @memcpy(dst_slab[@intCast(self.blk_scale_rel)..][0..self.blk_scale_copy_len], blob_bytes[self.blk_scale_src_off..][0..self.blk_scale_copy_len]);
        }
    }

    fn toDescV6(self: *const SliceRelMeta, slot_va: u64) abi.Hix2Hi2V6Desc {
        return .{
            .codes_va = slot_va + self.codes_rel,
            .tile_off_va = if (self.block_off_copy_len > 0) slot_va + self.block_off_rel else 0,
            .tile_cid_va = if (self.block_nbits_copy_len > 0) slot_va + self.block_nbits_rel else 0,
            .row_scale_va = slot_va + self.row_scale_rel,
            .cb3_a_words = .{ self.cb4_i8[0], self.cb4_i8[1] },
            .cb3_b_words = .{ self.cb4_i8[2], self.cb4_i8[3] },
            .r_total = self.r_total,
            .k_cols = self.k_cols,
            .uniform_cid = self.uniform_cid,
            .n_words = self.n_words,
            .rot_in = self.rot_in,
            .rot_out = self.rot_out,
            .flags = self.flags,
            .col_off = self.col_off,
            .row_off = self.row_off,
            .col_seed = self.col_seed,
            .row_seed = self.row_seed,
            .blk_scale_va = if (self.blk_scale_copy_len > 0) slot_va + self.blk_scale_rel else 0,
            .blk_k = self.blk_k,
            ._pad = 0,
        };
    }

    fn toDesc(self: *const SliceRelMeta, slot_va: u64) abi.Hix2Hi2V5Desc {
        return .{
            .codes_va = slot_va + self.codes_rel,
            .block_off_va = slot_va + self.block_off_rel,
            .block_nbits_va = slot_va + self.block_nbits_rel,
            .row_scale_va = slot_va + self.row_scale_rel,
            .inv_col_scale_va = if (self.has_inv_col_scale) slot_va + self.inv_col_scale_rel else 0,
            .cb2_i8 = self.cb2_i8,
            .cb3_i8_pos = self.cb3_i8_pos,
            .cb3_i8_neg = self.cb3_i8_neg,
            .cb4_i8 = self.cb4_i8,
            .r_total = self.r_total,
            .k_cols = self.k_cols,
            .rot_in = self.rot_in,
            .rot_out = self.rot_out,
            .flags = self.flags,
            .col_off = self.col_off,
            .row_off = self.row_off,
            .pad = 0,
        };
    }
};

pub const ExpertRelMeta = struct {
    w13: SliceRelMeta,
    w2: SliceRelMeta,

    pub fn makeDescW13(self: *const ExpertRelMeta, slot_va: u64) abi.Hix2Hi2V5Desc {
        return self.w13.toDesc(slot_va);
    }

    pub fn makeDescW2(self: *const ExpertRelMeta, slot_va: u64) abi.Hix2Hi2V5Desc {
        return self.w2.toDesc(slot_va);
    }
};

const Qwen4Format = struct {
    const tmp_fmt = "/tmp/hix2_moe_spill_{d}_{d}.bin";
    const ExpertMeta = ExpertRelMeta;
    const DescTables = struct {
        descs_w13_buf: ?hal.GpuBuf = null,
        descs_w13_offset: usize = 0,
        descs_w2_buf: ?hal.GpuBuf = null,
        descs_w2_offset: usize = 0,
        emu_descs_w13: ?[]abi.Hix2Hi2V5Desc = null,
        emu_descs_w2: ?[]abi.Hix2Hi2V5Desc = null,
    };
    const BlobSet = struct {
        w13_blobs: []const []const u8,
        w2_blobs: []const []const u8,
    };

    fn validateAndCount(blobs: BlobSet) !struct { n_layers: usize, n_exp: usize } {
        if (blobs.w13_blobs.len == 0 or blobs.w13_blobs.len != blobs.w2_blobs.len) return error.InvalidArgs;
        const b0 = blobs.w13_blobs[0];
        if (b0.len >= @sizeOf(hi2_v6.Hi2V6BlobHeader) and std.mem.eql(u8, b0[0..8], &hi2_v6.HI2_V6_BLOB_MAGIC)) {
            const h6: *const hi2_v6.Hi2V6BlobHeader = @ptrCast(@alignCast(b0.ptr));
            return .{ .n_layers = blobs.w13_blobs.len, .n_exp = h6.num_slices };
        }
        const first: *const hi2_v5.Hi2V5BlobHeader = if (b0.len >= @sizeOf(hi2_v5.Hi2V5BlobHeader))
            @ptrCast(@alignCast(b0.ptr))
        else
            return error.InvalidBlob;
        return .{ .n_layers = blobs.w13_blobs.len, .n_exp = first.num_experts };
    }

    fn parseLayerMetas(allocator: std.mem.Allocator, blobs: BlobSet, l: usize, n_exp: usize) !struct { metas: []ExpertRelMeta, page_bytes: usize } {
        const b13 = blobs.w13_blobs[l];
        const b2 = blobs.w2_blobs[l];
        if (b13.len >= @sizeOf(hi2_v6.Hi2V6BlobHeader) and std.mem.eql(u8, b13[0..8], &hi2_v6.HI2_V6_BLOB_MAGIC)) {
            const h13 = try hi2_v6.parseBlobHeader(b13);
            const h2 = try hi2_v6.parseBlobHeader(b2);
            if (h13.num_slices == 0 or h13.num_slices != h2.num_slices) return error.InvalidBlobMagic;
            if (h13.num_slices != n_exp) return error.LengthMismatch;
            const metas_l = try allocator.alloc(ExpertRelMeta, n_exp);
            errdefer allocator.free(metas_l);
            var max_slab_l: usize = 256;
            for (0..n_exp) |e| {
                const m13 = try SliceRelMeta.parseV6(b13, h13, e, 0);
                const w2_base = std.mem.alignForward(u64, m13.total_bytes, 64);
                const m2 = try SliceRelMeta.parseV6(b2, h2, e, w2_base);
                metas_l[e] = .{ .w13 = m13, .w2 = m2 };
                max_slab_l = @max(max_slab_l, @as(usize, @intCast(w2_base)) + m2.total_bytes);
            }
            return .{ .metas = metas_l, .page_bytes = std.mem.alignForward(usize, max_slab_l, 256) };
        }
        if (b13.len < @sizeOf(hi2_v5.Hi2V5BlobHeader) or b2.len < @sizeOf(hi2_v5.Hi2V5BlobHeader)) return error.InvalidBlob;
        const h13: *const hi2_v5.Hi2V5BlobHeader = @ptrCast(@alignCast(b13.ptr));
        const h2: *const hi2_v5.Hi2V5BlobHeader = @ptrCast(@alignCast(b2.ptr));
        if (!std.mem.eql(u8, &h13.magic, &hi2_v5.HI2_V5_BLOB_MAGIC) or
            !std.mem.eql(u8, &h2.magic, &hi2_v5.HI2_V5_BLOB_MAGIC) or
            h13.num_experts == 0 or h13.num_experts != h2.num_experts)
        {
            return error.InvalidBlobMagic;
        }
        if (h13.num_experts != n_exp) return error.LengthMismatch;
        if (b13.len < @sizeOf(hi2_v5.Hi2V5BlobHeader) + n_exp * @sizeOf(hi2_v5.Hi2V5BlobRecord) or
            b2.len < @sizeOf(hi2_v5.Hi2V5BlobHeader) + n_exp * @sizeOf(hi2_v5.Hi2V5BlobRecord))
        {
            return error.InvalidBlob;
        }

        const recs13: [*]const hi2_v5.Hi2V5BlobRecord = @ptrCast(@alignCast(b13.ptr + @sizeOf(hi2_v5.Hi2V5BlobHeader)));
        const recs2: [*]const hi2_v5.Hi2V5BlobRecord = @ptrCast(@alignCast(b2.ptr + @sizeOf(hi2_v5.Hi2V5BlobHeader)));
        const metas_l = try allocator.alloc(ExpertRelMeta, n_exp);
        errdefer allocator.free(metas_l);

        var max_slab_l: usize = 256;
        for (0..n_exp) |e| {
            const m13 = try SliceRelMeta.parse(b13, recs13[e], 0);
            const w2_base = std.mem.alignForward(u64, m13.total_bytes, 64);
            const m2 = try SliceRelMeta.parse(b2, recs2[e], w2_base);
            metas_l[e] = .{ .w13 = m13, .w2 = m2 };
            max_slab_l = @max(max_slab_l, @as(usize, @intCast(w2_base)) + m2.total_bytes);
        }
        return .{ .metas = metas_l, .page_bytes = std.mem.alignForward(usize, max_slab_l, 256) };
    }

    fn stageExpertSlab(em: *const ExpertRelMeta, dst: []u8, blobs: BlobSet, l: usize) void {
        em.w13.copyIntoSlab(dst, blobs.w13_blobs[l]);
        em.w2.copyIntoSlab(dst, blobs.w2_blobs[l]);
    }

    fn writeExpertDescs(
        dev_opt: ?hal.DeviceHAL,
        t: *const DescTables,
        em: *const ExpertRelMeta,
        eid: u32,
        slot_va: u64,
        last_write: *?LastDescWrite,
    ) !void {
        if (em.w13.is_v6) {
            const d13 = em.w13.toDescV6(slot_va);
            const d2 = em.w2.toDescV6(slot_va);
            if (dev_opt) |dev| {
                if (t.descs_w13_buf) |b13| {
                    const off = t.descs_w13_offset + @as(usize, eid) * @sizeOf(abi.Hix2Hi2V6Desc);
                    try writeDescTable(dev, b13, off, std.mem.asBytes(&d13), last_write);
                }
                if (t.descs_w2_buf) |b2| {
                    const off = t.descs_w2_offset + @as(usize, eid) * @sizeOf(abi.Hix2Hi2V6Desc);
                    try writeDescTable(dev, b2, off, std.mem.asBytes(&d2), last_write);
                }
            }
            return;
        }
        const d13 = em.makeDescW13(slot_va);
        const d2 = em.makeDescW2(slot_va);
        if (dev_opt) |dev| {
            if (t.descs_w13_buf) |b13| {
                const off = t.descs_w13_offset + @as(usize, eid) * @sizeOf(abi.Hix2Hi2V5Desc);
                try writeDescTable(dev, b13, off, std.mem.asBytes(&d13), last_write);
            }
            if (t.descs_w2_buf) |b2| {
                const off = t.descs_w2_offset + @as(usize, eid) * @sizeOf(abi.Hix2Hi2V5Desc);
                try writeDescTable(dev, b2, off, std.mem.asBytes(&d2), last_write);
            }
        } else {
            if (t.emu_descs_w13) |e13| e13[eid] = d13;
            if (t.emu_descs_w2) |e2| e2[eid] = d2;
        }
    }
};

/// 3-tier MoE Expert Weight Pager for Qwen4 (`HI2BLOB2`), patching device
/// `Hix2Hi2V5Desc` descriptor pointers on slot moves.
pub const MoeExpertPager = struct {
    core: ExpertPager(Qwen4Format),

    pub fn initFromBlobs(
        allocator: std.mem.Allocator,
        device: ?hal.DeviceHAL,
        q_copy: ?hal.QueueHandle,
        w13_blobs: []const []const u8,
        w2_blobs: []const []const u8,
        cfg: MoeOffloadConfig,
    ) !MoeExpertPager {
        return .{ .core = try ExpertPager(Qwen4Format).init(allocator, device, q_copy, .{
            .w13_blobs = w13_blobs,
            .w2_blobs = w2_blobs,
        }, cfg) };
    }

    pub fn deinit(self: *MoeExpertPager) void {
        self.core.deinit();
    }

    pub fn attachLayerDescTables(
        self: *MoeExpertPager,
        layer_idx: usize,
        w13_buf: hal.GpuBuf,
        w13_off: usize,
        w2_buf: hal.GpuBuf,
        w2_off: usize,
    ) void {
        self.core.layers[layer_idx].tables.descs_w13_buf = w13_buf;
        self.core.layers[layer_idx].tables.descs_w13_offset = w13_off;
        self.core.layers[layer_idx].tables.descs_w2_buf = w2_buf;
        self.core.layers[layer_idx].tables.descs_w2_offset = w2_off;
    }

    pub fn attachHostEmuDescs(
        self: *MoeExpertPager,
        layer_idx: usize,
        w13_descs: []abi.Hix2Hi2V5Desc,
        w2_descs: []abi.Hix2Hi2V5Desc,
    ) void {
        self.core.layers[layer_idx].tables.emu_descs_w13 = w13_descs;
        self.core.layers[layer_idx].tables.emu_descs_w2 = w2_descs;
    }

    pub fn layerVramSlots(self: *const MoeExpertPager, layer_idx: usize) usize {
        return self.core.layerVramSlots(layer_idx);
    }

    pub fn unpinLayer(self: *MoeExpertPager, layer_idx: usize) void {
        self.core.unpinLayer(layer_idx);
    }

    pub fn unpinAllLayers(self: *MoeExpertPager) void {
        self.core.unpinAllLayers();
    }

    pub fn prepareLayerExperts(self: *MoeExpertPager, layer_idx: usize, expert_ids: []const u32, q_compute: ?hal.QueueHandle) !void {
        return self.core.prepareLayerExperts(layer_idx, expert_ids, q_compute);
    }

    pub fn prefetchLayerExperts(self: *MoeExpertPager, layer_idx: usize, pred_ids: []const u32) !void {
        return self.core.prefetchLayerExperts(layer_idx, pred_ids);
    }

    pub fn snapshotStats(self: *const MoeExpertPager) MoeOffloadStats {
        return self.core.snapshotStats();
    }
};

fn buildTestBlob(
    allocator: std.mem.Allocator,
    n_exp: usize,
    r_total: u32,
    k_cols: u32,
    tag: u32,
) ![]u8 {
    const slices = try allocator.alloc(hi2_v5.RepackedV5Slice, n_exp);
    defer {
        for (slices) |*sl| sl.deinit();
        allocator.free(slices);
    }
    const g_r: usize = (r_total + hi2_v5.ROW_GROUP - 1) / hi2_v5.ROW_GROUP;
    const raw_off = try allocator.alloc(u32, g_r + 1);
    defer allocator.free(raw_off);
    const nbits = try allocator.alloc(u8, g_r);
    defer allocator.free(nbits);
    @memset(nbits, 4);

    const wr = try hi2_v5.rowWordsV5(k_cols, 4);
    var cur_w: u32 = 0;
    raw_off[0] = 0;
    for (0..g_r) |g| {
        const br: u32 = @min(hi2_v5.ROW_GROUP, r_total - @as(u32, @intCast(g)) * hi2_v5.ROW_GROUP);
        cur_w += br * wr;
        raw_off[g + 1] = cur_w;
    }
    const codes = try allocator.alloc(u32, cur_w);
    defer allocator.free(codes);
    const rs = try allocator.alloc(f32, r_total);
    defer allocator.free(rs);

    for (0..n_exp) |e| {
        for (codes, 0..) |*cw, i| {
            const x = (@as(u32, @intCast(i)) +% @as(u32, @intCast(e * 37)) +% tag) *% 0x9E37_79B9;
            cw.* = x & 0x7777_7777;
        }
        for (rs, 0..) |*rv, r| {
            rv.* = @as(f32, @floatFromInt(r + e * 3 + 1)) * 0.01;
        }
        slices[e] = try hi2_v5.repackHi2V5Slice(allocator, .{
            .r_total = r_total,
            .k_cols = k_cols,
            .rot_in = 128,
            .rot_out = 1,
            .codes = codes,
            .block_off = raw_off,
            .block_nbits = nbits,
            .row_scale = rs,
        });
    }
    return hi2_v5.packHi2V5BlobFromSlices(allocator, slices);
}

test "MoeExpertPager 4-layer HI2BLOB2 knapsack slots + descriptor patching" {
    const allocator = std.testing.allocator;
    const n_layers: usize = 4;
    const n_exp: usize = 16;

    var w13_blobs: [n_layers][]u8 = undefined;
    var w2_blobs: [n_layers][]u8 = undefined;
    for (0..n_layers) |l| {
        w13_blobs[l] = try buildTestBlob(allocator, n_exp, 128, 128, @intCast(0x100 + l * 31));
        w2_blobs[l] = try buildTestBlob(allocator, n_exp, 128, 128, @intCast(0x500 + l * 31));
    }
    defer for (0..n_layers) |l| {
        allocator.free(w13_blobs[l]);
        allocator.free(w2_blobs[l]);
    };

    const layer_wts = [_]f32{ 4.0, 2.0, 1.0, 1.0 };
    var pager = try MoeExpertPager.initFromBlobs(allocator, null, null, &w13_blobs, &w2_blobs, .{
        .vram_slots_per_layer = 0,
        .vram_budget_mb = 0,
        .min_slots_per_layer = 4,
        .layer_weights = &layer_wts,
    });
    defer pager.deinit();

    // Verify floor >= 4 slots per layer
    for (0..n_layers) |l| {
        try std.testing.expectEqual(@as(usize, 4), pager.layerVramSlots(l));
    }

    var d13_emu: [n_layers][n_exp]abi.Hix2Hi2V5Desc = undefined;
    var d2_emu: [n_layers][n_exp]abi.Hix2Hi2V5Desc = undefined;
    for (0..n_layers) |l| {
        pager.attachHostEmuDescs(l, &d13_emu[l], &d2_emu[l]);
    }

    // Demand active sets and verify descriptor VAs match resident slab contents
    const active0 = [_]u32{ 0, 3, 7, 15 };
    try pager.prepareLayerExperts(0, &active0, null);
    for (active0) |eid| {
        const exp_va = pager.core.layers[0].pool.vramSlotVa(pager.core.layers[0].pool.entries[eid].vram_slot);
        try std.testing.expectEqual(exp_va, d13_emu[0][eid].codes_va);
        try std.testing.expect(d2_emu[0][eid].codes_va > d13_emu[0][eid].codes_va);
    }

    // Rotate through all remaining experts -> triggers clean evictions only
    const active1 = [_]u32{ 1, 2, 4, 5 };
    try pager.prepareLayerExperts(0, &active1, null);
    const st = pager.snapshotStats();
    try std.testing.expect(st.misses_h2d >= 8);
    try std.testing.expect(st.evictions_clean >= 4);
    try std.testing.expectEqual(@as(u64, 0), st.evictions_dirty_d2h);
}

test "MoeExpertPager 3-tier oversubscribed RAM + disk reload + lookahead hit tracking" {
    const allocator = std.testing.allocator;
    const n_layers: usize = 2;
    const n_exp: usize = 16;

    var w13_blobs: [n_layers][]u8 = undefined;
    var w2_blobs: [n_layers][]u8 = undefined;
    for (0..n_layers) |l| {
        w13_blobs[l] = try buildTestBlob(allocator, n_exp, 128, 128, @intCast(0x900 + l * 19));
        w2_blobs[l] = try buildTestBlob(allocator, n_exp, 128, 128, @intCast(0xC00 + l * 19));
    }
    defer for (0..n_layers) |l| {
        allocator.free(w13_blobs[l]);
        allocator.free(w2_blobs[l]);
    };

    var pager = try MoeExpertPager.initFromBlobs(allocator, null, null, &w13_blobs, &w2_blobs, .{
        .vram_slots_per_layer = 4,
        .ram_slots_per_layer = 6,
        .min_slots_per_layer = 4,
    });
    defer pager.deinit();

    var d13_emu: [n_layers][n_exp]abi.Hix2Hi2V5Desc = undefined;
    var d2_emu: [n_layers][n_exp]abi.Hix2Hi2V5Desc = undefined;
    for (0..n_layers) |l| pager.attachHostEmuDescs(l, &d13_emu[l], &d2_emu[l]);

    // Walk all 16 experts across layer 0 (ram=6 < 16 forces disk reload) + test lookahead hit on layer 1
    try pager.prefetchLayerExperts(1, &.{ 12, 13, 14, 15 });
    try pager.prepareLayerExperts(1, &.{ 12, 13, 14, 15 }, null);
    try pager.prepareLayerExperts(0, &.{ 0, 1, 2, 3 }, null);
    try pager.prepareLayerExperts(0, &.{ 4, 5, 6, 7 }, null);
    try pager.prepareLayerExperts(0, &.{ 8, 9, 10, 11 }, null);
    try pager.prepareLayerExperts(0, &.{ 12, 13, 14, 15 }, null);

    // Check layer 0 expert 15 row_scale matches expected packed value via patched desc pointer!
    const rs_ptr: [*]const f32 = @ptrFromInt(d13_emu[0][15].row_scale_va);
    try std.testing.expectApproxEqAbs(@as(f32, @floatFromInt(15 * 3 + 1)) * 0.01, rs_ptr[0], 1e-6);

    const st = pager.snapshotStats();
    try std.testing.expectEqual(@as(u64, 4), st.lookahead_hits);
    try std.testing.expectEqual(@as(u64, 0), st.evictions_dirty_d2h);
    try std.testing.expect(st.bytes_disk_read > 0);
}
