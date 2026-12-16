const std = @import("std");
const abi = @import("abi");
const hal = @import("../../hal/hal.zig");
const KvPagerMod = @import("../../mem/kv_pager.zig");

comptime {
    if (@sizeOf(abi.Hix2Qwen4QsaKvResolveItem) != 40) @compileError("Hix2Qwen4QsaKvResolveItem must be 40 bytes");
    if (@sizeOf(abi.Hix2Qwen4QsaKvResolveArgs) != 80) @compileError("Hix2Qwen4QsaKvResolveArgs must be 80 bytes");
    if (@sizeOf(abi.Hix2Qwen4QsaKvCopyMissesArgs) != 56) @compileError("Hix2Qwen4QsaKvCopyMissesArgs must be 56 bytes");
    if (@sizeOf(abi.Hix2Qwen4QsaKvStageCopyArgs) != 32) @compileError("Hix2Qwen4QsaKvStageCopyArgs must be 32 bytes");
    if (@sizeOf(abi.Hix2Qwen4QsaKvResetRingArgs) != 40) @compileError("Hix2Qwen4QsaKvResetRingArgs must be 40 bytes");
}

pub const CTL_LEN: usize = 16;

pub const Config = struct {
    dev_idx: u32 = 0,
    num_qsa_layers: usize,
    n_host_blocks: usize,
    n_ring_slots: usize,
    stage_cap_blocks: usize,
    block_bytes: usize,
    max_items: usize,
    compress_ratio: u32 = 4,
    block_size: u32 = 16,
    max_sel_blocks: u32 = 512,
    vram_kind: hal.MemKind = .device_cached,
    /// Minimum Linux MemAvailable headroom to leave unpinned after all host mirrors.
    host_headroom_bytes: u64 = 8 * 1024 * 1024 * 1024,
    skip_mem_available_check: bool = false,
};

pub const LayerOffsets = struct {
    res_off: usize,
    slot_block_off: usize,
    slot_state_off: usize,
    ctl_off: usize,
    miss_block_off: usize,
    miss_slot_off: usize,
};

pub const Stats = struct {
    total_lookups: u64 = 0,
    total_hits: u64 = 0,
    total_misses: u64 = 0,
    total_placed: u64 = 0,
    max_union_blocks: u32 = 0,
    overflow_events: u64 = 0,
    stage_steps: u64 = 0,
    stage_blocks_copied: u64 = 0,
    ring_resets: u64 = 0,
};

pub fn pow2Ceil(n: usize) usize {
    var p: usize = 1;
    while (p < n and p < (@as(usize, 1) << 30)) : (p <<= 1) {}
    return p;
}

/// Minimum safe VRAM ring slots so one decoding/verifying batch of `max_seqs`
/// does not overflow a single layer's ring.
/// QSA selects up to `ceil(indexer_budget / min(compress_ratio, block_size))`
/// distinct physical blocks per query row (e.g. 512 for budget=2048, comp=4, bs=16).
pub fn computeMinSafeRingSlots(
    max_seqs: usize,
    indexer_budget: usize,
    compress_ratio: u32,
    block_size: usize,
) usize {
    const bs = @max(block_size, 1);
    const cr: usize = @max(@as(usize, compress_ratio), 1);
    const unit = @min(cr, bs);
    const sel_blks_per_row = (indexer_budget + unit - 1) / unit + 4;
    const eff_rows = @max(max_seqs, 6);
    return @max(@as(usize, 64), eff_rows * sel_blks_per_row + 64);
}

pub fn computeEffectiveRingSlots(
    resident_tokens: u32,
    n_host_blocks: usize,
    max_seqs: usize,
    indexer_budget: usize,
    compress_ratio: u32,
    block_size: usize,
) usize {
    if (resident_tokens == 0 or n_host_blocks == 0) return n_host_blocks;
    const bs = @max(block_size, 1);
    const req_slots = (@as(usize, resident_tokens) + bs - 1) / bs;
    const safe_min = computeMinSafeRingSlots(max_seqs, indexer_budget, compress_ratio, bs);
    const clamped = @max(req_slots, safe_min);
    return @min(clamped, n_host_blocks);
}

pub fn readLinuxMemAvailableBytes() ?u64 {
    var fd_buf: [64]u8 = undefined;
    _ = &fd_buf;
    const path: [*:0]const u8 = "/proc/meminfo";
    const rc = std.os.linux.open(path, .{ .ACCMODE = .RDONLY }, 0);
    const s_rc: isize = @bitCast(rc);
    if (s_rc < 0) return null;
    const fd: std.os.linux.fd_t = @intCast(s_rc);
    defer _ = std.os.linux.close(fd);

    var buf: [4096]u8 = undefined;
    const r_rc = std.os.linux.read(fd, &buf, buf.len);
    const r_s: isize = @bitCast(r_rc);
    if (r_s <= 0) return null;
    const content = buf[0..@intCast(r_s)];

    var lines = std.mem.splitScalar(u8, content, '\n');
    while (lines.next()) |line| {
        if (std.mem.startsWith(u8, line, "MemAvailable:")) {
            const rest = std.mem.trimStart(u8, line["MemAvailable:".len..], " \t");
            var it = std.mem.tokenizeScalar(u8, rest, ' ');
            const num_s = it.next() orelse return null;
            const kb = std.fmt.parseInt(u64, num_s, 10) catch return null;
            return kb * 1024;
        }
    }
    return null;
}

pub fn estimateVramPoolBytes(cfg: Config) usize {
    const ring_layer_stride = std.mem.alignForward(usize, cfg.n_ring_slots * cfg.block_bytes, 4096);
    const ring_bytes = cfg.num_qsa_layers * ring_layer_stride;
    const stage_bytes = std.mem.alignForward(usize, cfg.stage_cap_blocks * cfg.block_bytes, 4096);
    return @max(ring_bytes, stage_bytes);
}

pub fn estimateVramMapsBytes(cfg: Config) usize {
    const res_stride = std.mem.alignForward(usize, cfg.n_host_blocks * @sizeOf(i32), 256);
    const sb_stride = std.mem.alignForward(usize, cfg.n_ring_slots * @sizeOf(i32), 256);
    const ss_stride = std.mem.alignForward(usize, cfg.n_ring_slots * 2 * @sizeOf(i32), 256);
    const ctl_stride = std.mem.alignForward(usize, CTL_LEN * @sizeOf(i32), 256);
    const mb_stride = std.mem.alignForward(usize, pow2Ceil(cfg.n_ring_slots) * @sizeOf(i32), 256);
    const ms_stride = sb_stride;
    const per_layer = res_stride + sb_stride + ss_stride + ctl_stride + mb_stride + ms_stride;
    const stage_bt_stride = std.mem.alignForward(usize, cfg.num_qsa_layers * @max(cfg.stage_cap_blocks, 1) * @sizeOf(u32), 256);
    return std.mem.alignForward(usize, cfg.num_qsa_layers * per_layer + res_stride + stage_bt_stride, 4096);
}

pub fn estimateHostMirrorBytes(cfg: Config) usize {
    const host_layer_stride = std.mem.alignForward(usize, cfg.n_host_blocks * cfg.block_bytes, 4096);
    return cfg.num_qsa_layers * host_layer_stride;
}

pub const StreamPlan = struct {
    n_host_blocks: usize,
    n_ring_slots: usize,
    stage_cap_blocks: usize,
    max_items: usize,
    vram_bytes: u64,
    host_mirror_bytes: u64,

    pub fn toConfig(
        self: StreamPlan,
        dev_idx: u32,
        num_qsa_layers: usize,
        block_size: u32,
        compress_ratio: u32,
        max_sel_blocks: u32,
        block_bytes: usize,
        vram_kind: hal.MemKind,
    ) Config {
        return .{
            .dev_idx = dev_idx,
            .num_qsa_layers = num_qsa_layers,
            .n_host_blocks = self.n_host_blocks,
            .n_ring_slots = self.n_ring_slots,
            .stage_cap_blocks = self.stage_cap_blocks,
            .block_bytes = block_bytes,
            .max_items = self.max_items,
            .compress_ratio = compress_ratio,
            .block_size = block_size,
            .max_sel_blocks = max_sel_blocks,
            .vram_kind = vram_kind,
        };
    }
};

/// Shared host/VRAM sizing helper for serve.zig, weights.zig, and mtp.zig.
pub fn planFromParams(
    num_qsa_layers: usize,
    total_host_qsa_layers: usize,
    max_seq: u32,
    resident_tokens: u32,
    host_tokens: usize,
    max_active_seqs: usize,
    indexer_budget: usize,
    compress_ratio: u32,
    block_size: u32,
    block_bytes: usize,
    tp_world: u32,
) StreamPlan {
    const bs: usize = @max(@as(usize, block_size), 1);
    const min_seq_blocks: usize = (@as(usize, max_seq) + bs - 1) / bs + 2;
    const raw_host_blocks: usize = if (host_tokens > 0)
        @max(min_seq_blocks, (host_tokens + bs - 1) / bs)
    else blk: {
        var b = @max(min_seq_blocks, @max(max_active_seqs, 1) * min_seq_blocks);
        const tot_layers = @max(total_host_qsa_layers, num_qsa_layers);
        const per_block_all_ranks: u64 = @as(u64, @max(tp_world, 1)) * @as(u64, tot_layers) * @as(u64, @max(block_bytes, 1));
        const headroom: u64 = 8 * 1024 * 1024 * 1024;
        if (readLinuxMemAvailableBytes()) |avail| {
            if (avail > headroom) {
                const max_fit: usize = @intCast((avail - headroom) / per_block_all_ranks);
                b = @min(b, @max(min_seq_blocks, max_fit));
            } else {
                b = min_seq_blocks;
            }
        }
        break :blk b;
    };
    const n_ring_slots = computeEffectiveRingSlots(
        resident_tokens,
        raw_host_blocks,
        @max(max_active_seqs, 1),
        indexer_budget,
        compress_ratio,
        bs,
    );
    const stage_cap_blocks = @min(raw_host_blocks, @max(n_ring_slots, min_seq_blocks));
    const max_items = @max(max_active_seqs * 2, 64);
    const cfg = Config{
        .num_qsa_layers = num_qsa_layers,
        .n_host_blocks = raw_host_blocks,
        .n_ring_slots = n_ring_slots,
        .stage_cap_blocks = stage_cap_blocks,
        .block_bytes = block_bytes,
        .max_items = max_items,
        .compress_ratio = compress_ratio,
        .block_size = block_size,
    };
    const vram_bytes: u64 = @intCast(estimateVramPoolBytes(cfg) + estimateVramMapsBytes(cfg));
    const host_mirror_bytes: u64 = @intCast(estimateHostMirrorBytes(cfg));
    return .{
        .n_host_blocks = raw_host_blocks,
        .n_ring_slots = n_ring_slots,
        .stage_cap_blocks = stage_cap_blocks,
        .max_items = max_items,
        .vram_bytes = vram_bytes,
        .host_mirror_bytes = host_mirror_bytes,
    };
}

/// Host-authoritative QSA KV streaming pool (1 shared aliased VRAM buffer = max(ring, stage),
/// pinned host mirror per QSA layer, per-layer GPU residency maps, and compacted prefill stage).
pub const QsaKvStream = struct {
    allocator: std.mem.Allocator,
    device: ?hal.DeviceHAL,
    cfg: Config,

    host_layer_stride: usize,
    ring_layer_stride: usize,
    vram_pool_bytes: usize,
    res_stride_bytes: usize,
    resolve_items_stride_bytes: usize,

    vram_buf: ?hal.GpuBuf = null,
    host_mirror_buf: ?hal.GpuBuf = null,
    maps_vram_buf: ?hal.GpuBuf = null,
    resolve_items_buf: ?hal.GpuBuf = null,
    stage_active_buf: ?hal.GpuBuf = null,
    ctl_read_buf: ?hal.GpuBuf = null,

    host_stage_map: []i32,
    host_stage_seen: []u8,
    host_stage_active: []u32,
    host_stage_bt: []u32,
    host_resolve_items: []abi.Hix2Qwen4QsaKvResolveItem,
    layer_offs: []LayerOffsets,
    stage_map_off: usize,
    stage_bt_off: usize,
    last_stage_item_off: usize = 0,
    stage_bt_item_offs: [256]usize = @splat(0),

    q_copy: ?hal.QueueHandle = null,
    owns_q_copy: bool = false,
    stage_done_sigs: []hal.Signal = &.{},
    attn_done_sigs: []hal.Signal = &.{},

    // Host emulation buffers when `device == null`.
    emu_host_mirror: ?[]u8 = null,
    emu_vram_pool: ?[]u8 = null,
    emu_maps: ?[]u8 = null,

    ring_dirty: bool = false,
    last_stage_num_active: u32 = 0,
    in_ring_prefill_slot: ?usize = null,
    in_ring_prefill_end_pos: u32 = 0,
    stats: Stats = .{},

    pub fn init(
        allocator: std.mem.Allocator,
        device: ?hal.DeviceHAL,
        q_copy_ext: ?hal.QueueHandle,
        cfg: Config,
    ) !QsaKvStream {
        if (cfg.num_qsa_layers == 0 or cfg.n_host_blocks == 0 or cfg.n_ring_slots == 0 or cfg.max_items == 0) {
            return error.InvalidArgs;
        }
        if (cfg.block_bytes == 0 or (cfg.block_bytes & 15) != 0) {
            return error.InvalidAlignment;
        }

        const host_layer_stride = std.mem.alignForward(usize, cfg.n_host_blocks * cfg.block_bytes, 4096);
        const ring_layer_stride = std.mem.alignForward(usize, cfg.n_ring_slots * cfg.block_bytes, 4096);
        const host_mirror_bytes = try std.math.mul(usize, cfg.num_qsa_layers, host_layer_stride);
        const vram_pool_bytes = estimateVramPoolBytes(cfg);

        if (device != null and !cfg.skip_mem_available_check) {
            if (readLinuxMemAvailableBytes()) |avail| {
                const need = @as(u64, host_mirror_bytes) +| cfg.host_headroom_bytes;
                if (avail < need) {
                    std.debug.print(
                        "[qsa_kvstream] MemAvailable gate blocked dev={d}: need {d} MiB (mirror={d} MiB + headroom={d} MiB), avail={d} MiB\n",
                        .{
                            cfg.dev_idx,
                            need / (1024 * 1024),
                            host_mirror_bytes / (1024 * 1024),
                            cfg.host_headroom_bytes / (1024 * 1024),
                            avail / (1024 * 1024),
                        },
                    );
                    return error.OutOfMemory;
                }
            }
        }

        const res_stride = std.mem.alignForward(usize, cfg.n_host_blocks * @sizeOf(i32), 256);
        const sb_stride = std.mem.alignForward(usize, cfg.n_ring_slots * @sizeOf(i32), 256);
        const ss_stride = std.mem.alignForward(usize, cfg.n_ring_slots * 2 * @sizeOf(i32), 256);
        const ctl_stride = std.mem.alignForward(usize, CTL_LEN * @sizeOf(i32), 256);
        const mb_stride = std.mem.alignForward(usize, pow2Ceil(cfg.n_ring_slots) * @sizeOf(i32), 256);
        const ms_stride = sb_stride;

        const layer_offs = try allocator.alloc(LayerOffsets, cfg.num_qsa_layers);
        errdefer allocator.free(layer_offs);
        var cur: usize = 0;
        for (0..cfg.num_qsa_layers) |l| {
            layer_offs[l] = .{
                .res_off = cur,
                .slot_block_off = cur + res_stride,
                .slot_state_off = cur + res_stride + sb_stride,
                .ctl_off = cur + res_stride + sb_stride + ss_stride,
                .miss_block_off = cur + res_stride + sb_stride + ss_stride + ctl_stride,
                .miss_slot_off = cur + res_stride + sb_stride + ss_stride + ctl_stride + mb_stride,
            };
            cur += res_stride + sb_stride + ss_stride + ctl_stride + mb_stride + ms_stride;
        }
        const stage_map_off = cur;
        cur += res_stride;
        const stage_bt_stride = std.mem.alignForward(usize, cfg.num_qsa_layers * @max(cfg.stage_cap_blocks, 1) * @sizeOf(u32), 256);
        const stage_bt_off = cur;
        cur += stage_bt_stride;
        const maps_total_bytes = std.mem.alignForward(usize, cur, 4096);

        const resolve_items_stride_bytes = std.mem.alignForward(usize, cfg.max_items * @sizeOf(abi.Hix2Qwen4QsaKvResolveItem), 256);
        const resolve_total_bytes = std.mem.alignForward(usize, cfg.num_qsa_layers * resolve_items_stride_bytes, 4096);
        const stage_active_bytes = std.mem.alignForward(usize, @max(cfg.stage_cap_blocks, 1) * @sizeOf(u32), 4096);

        const host_stage_map = try allocator.alloc(i32, cfg.n_host_blocks);
        errdefer allocator.free(host_stage_map);
        @memset(host_stage_map, -1);

        const host_stage_seen = try allocator.alloc(u8, cfg.n_host_blocks);
        errdefer allocator.free(host_stage_seen);
        @memset(host_stage_seen, 0);

        const host_stage_active = try allocator.alloc(u32, @max(cfg.stage_cap_blocks, 1));
        errdefer allocator.free(host_stage_active);

        const host_stage_bt = try allocator.alloc(u32, cfg.num_qsa_layers * @max(cfg.stage_cap_blocks, 1));
        errdefer allocator.free(host_stage_bt);
        @memset(host_stage_bt, 0);

        const host_resolve_items = try allocator.alloc(abi.Hix2Qwen4QsaKvResolveItem, cfg.max_items);
        errdefer allocator.free(host_resolve_items);

        var vram_buf_opt: ?hal.GpuBuf = null;
        var host_mirror_opt: ?hal.GpuBuf = null;
        var maps_buf_opt: ?hal.GpuBuf = null;
        var resolve_items_opt: ?hal.GpuBuf = null;
        var stage_active_opt: ?hal.GpuBuf = null;
        var ctl_read_opt: ?hal.GpuBuf = null;
        var emu_host_opt: ?[]u8 = null;
        var emu_vram_opt: ?[]u8 = null;
        var emu_maps_opt: ?[]u8 = null;
        var q_copy: ?hal.QueueHandle = q_copy_ext;
        var owns_q_copy = false;
        var stage_sigs: []hal.Signal = &.{};
        var attn_sigs: []hal.Signal = &.{};

        errdefer {
            if (device) |dev| {
                for (attn_sigs) |*s| dev.freeSignal(cfg.dev_idx, s.*);
                if (attn_sigs.len > 0) allocator.free(attn_sigs);
                for (stage_sigs) |*s| dev.freeSignal(cfg.dev_idx, s.*);
                if (stage_sigs.len > 0) allocator.free(stage_sigs);
                if (owns_q_copy) {
                    if (q_copy) |kc| dev.destroyQueue(kc);
                }
                if (ctl_read_opt) |b| dev.freeMem(b);
                if (stage_active_opt) |b| dev.freeMem(b);
                if (resolve_items_opt) |b| dev.freeMem(b);
                if (maps_buf_opt) |b| dev.freeMem(b);
                if (host_mirror_opt) |b| dev.freeMem(b);
                if (vram_buf_opt) |b| dev.freeMem(b);
            } else {
                if (emu_maps_opt) |m| allocator.free(m);
                if (emu_vram_opt) |v| allocator.free(v);
                if (emu_host_opt) |h| allocator.free(h);
            }
        }

        if (device) |dev| {
            vram_buf_opt = try dev.allocMem(cfg.dev_idx, vram_pool_bytes, cfg.vram_kind);
            host_mirror_opt = try dev.allocMem(cfg.dev_idx, host_mirror_bytes, .host_gpu_cached);
            maps_buf_opt = try dev.allocMem(cfg.dev_idx, maps_total_bytes, cfg.vram_kind);
            resolve_items_opt = try dev.allocMem(cfg.dev_idx, resolve_total_bytes, .host_pinned);
            stage_active_opt = try dev.allocMem(cfg.dev_idx, stage_active_bytes, .host_pinned);
            ctl_read_opt = try dev.allocMem(cfg.dev_idx, std.mem.alignForward(usize, CTL_LEN * @sizeOf(i32), 256), .host_pinned);

            // Initialize GPU maps deterministically via one staging host copy.
            const init_maps = try allocator.alloc(u8, maps_total_bytes);
            defer allocator.free(init_maps);
            @memset(init_maps, 0);
            for (0..cfg.num_qsa_layers) |l| {
                const lo = layer_offs[l];
                const res_i32: []i32 = @ptrCast(@alignCast(init_maps[lo.res_off..][0..res_stride]));
                @memset(res_i32[0..cfg.n_host_blocks], -1);
                const sb_i32: []i32 = @ptrCast(@alignCast(init_maps[lo.slot_block_off..][0..sb_stride]));
                @memset(sb_i32[0..cfg.n_ring_slots], -1);
            }
            const sm_i32: []i32 = @ptrCast(@alignCast(init_maps[stage_map_off..][0..res_stride]));
            @memset(sm_i32[0..cfg.n_host_blocks], -1);
            try dev.copyH2D(maps_buf_opt.?, 0, init_maps);

            if (q_copy == null) {
                q_copy = try dev.createQueue(cfg.dev_idx, .normal);
                owns_q_copy = true;
            }
            stage_sigs = try allocator.alloc(hal.Signal, cfg.num_qsa_layers);
            var n_ss: usize = 0;
            errdefer for (stage_sigs[0..n_ss]) |*s| dev.freeSignal(cfg.dev_idx, s.*);
            for (0..cfg.num_qsa_layers) |l| {
                stage_sigs[l] = try dev.allocSignal(cfg.dev_idx);
                n_ss += 1;
            }
            attn_sigs = try allocator.alloc(hal.Signal, cfg.num_qsa_layers);
            var n_as: usize = 0;
            errdefer for (attn_sigs[0..n_as]) |*s| dev.freeSignal(cfg.dev_idx, s.*);
            for (0..cfg.num_qsa_layers) |l| {
                attn_sigs[l] = try dev.allocSignal(cfg.dev_idx);
                n_as += 1;
            }
        } else {
            const hm = try allocator.alloc(u8, host_mirror_bytes);
            @memset(hm, 0);
            emu_host_opt = hm;
            const vp = try allocator.alloc(u8, vram_pool_bytes);
            @memset(vp, 0);
            emu_vram_opt = vp;
            const mp = try allocator.alloc(u8, maps_total_bytes);
            @memset(mp, 0);
            emu_maps_opt = mp;
            for (0..cfg.num_qsa_layers) |l| {
                const lo = layer_offs[l];
                const res_i32: []i32 = @ptrCast(@alignCast(mp[lo.res_off..][0..res_stride]));
                @memset(res_i32[0..cfg.n_host_blocks], -1);
                const sb_i32: []i32 = @ptrCast(@alignCast(mp[lo.slot_block_off..][0..sb_stride]));
                @memset(sb_i32[0..cfg.n_ring_slots], -1);
            }
            const sm_i32: []i32 = @ptrCast(@alignCast(mp[stage_map_off..][0..res_stride]));
            @memset(sm_i32[0..cfg.n_host_blocks], -1);
        }

        return .{
            .allocator = allocator,
            .device = device,
            .cfg = cfg,
            .host_layer_stride = host_layer_stride,
            .ring_layer_stride = ring_layer_stride,
            .vram_pool_bytes = vram_pool_bytes,
            .res_stride_bytes = res_stride,
            .resolve_items_stride_bytes = resolve_items_stride_bytes,
            .vram_buf = vram_buf_opt,
            .host_mirror_buf = host_mirror_opt,
            .maps_vram_buf = maps_buf_opt,
            .resolve_items_buf = resolve_items_opt,
            .stage_active_buf = stage_active_opt,
            .ctl_read_buf = ctl_read_opt,
            .host_stage_map = host_stage_map,
            .host_stage_seen = host_stage_seen,
            .host_stage_active = host_stage_active,
            .host_stage_bt = host_stage_bt,
            .host_resolve_items = host_resolve_items,
            .layer_offs = layer_offs,
            .stage_map_off = stage_map_off,
            .stage_bt_off = stage_bt_off,
            .q_copy = q_copy,
            .owns_q_copy = owns_q_copy,
            .stage_done_sigs = stage_sigs,
            .attn_done_sigs = attn_sigs,
            .emu_host_mirror = emu_host_opt,
            .emu_vram_pool = emu_vram_opt,
            .emu_maps = emu_maps_opt,
        };
    }

    pub fn deinit(self: *QsaKvStream) void {
        if (self.device) |dev| {
            for (self.attn_done_sigs) |*s| dev.freeSignal(self.cfg.dev_idx, s.*);
            if (self.attn_done_sigs.len > 0) self.allocator.free(self.attn_done_sigs);
            for (self.stage_done_sigs) |*s| dev.freeSignal(self.cfg.dev_idx, s.*);
            if (self.stage_done_sigs.len > 0) self.allocator.free(self.stage_done_sigs);
            if (self.owns_q_copy) {
                if (self.q_copy) |kc| dev.destroyQueue(kc);
            }
            if (self.ctl_read_buf) |b| dev.freeMem(b);
            if (self.stage_active_buf) |b| dev.freeMem(b);
            if (self.resolve_items_buf) |b| dev.freeMem(b);
            if (self.maps_vram_buf) |b| dev.freeMem(b);
            if (self.host_mirror_buf) |b| dev.freeMem(b);
            if (self.vram_buf) |b| dev.freeMem(b);
        } else {
            if (self.emu_maps) |m| self.allocator.free(m);
            if (self.emu_vram_pool) |v| self.allocator.free(v);
            if (self.emu_host_mirror) |h| self.allocator.free(h);
        }
        self.allocator.free(self.host_resolve_items);
        self.allocator.free(self.host_stage_bt);
        self.allocator.free(self.host_stage_active);
        self.allocator.free(self.host_stage_seen);
        self.allocator.free(self.host_stage_map);
        self.allocator.free(self.layer_offs);
    }

    pub fn hostMirrorBytes(self: *const QsaKvStream) u64 {
        return @intCast(self.cfg.num_qsa_layers * self.host_layer_stride);
    }

    pub fn vramTotalBytes(self: *const QsaKvStream) u64 {
        var tot: u64 = self.vram_pool_bytes;
        if (self.maps_vram_buf) |b| tot += b.size;
        return tot;
    }

    fn mapsBaseVa(self: *const QsaKvStream) u64 {
        if (self.maps_vram_buf) |b| return b.va;
        return @intFromPtr(self.emu_maps.?.ptr);
    }

    pub fn hostLayerVa(self: *const QsaKvStream, layer_idx: usize) u64 {
        const base = if (self.host_mirror_buf) |b| b.va else @intFromPtr(self.emu_host_mirror.?.ptr);
        return base + @as(u64, layer_idx) * @as(u64, self.host_layer_stride);
    }

    pub fn ringLayerVa(self: *const QsaKvStream, layer_idx: usize) u64 {
        const base = if (self.vram_buf) |b| b.va else @intFromPtr(self.emu_vram_pool.?.ptr);
        return base + @as(u64, layer_idx) * @as(u64, self.ring_layer_stride);
    }

    pub fn stageVa(self: *const QsaKvStream) u64 {
        return if (self.vram_buf) |b| b.va else @intFromPtr(self.emu_vram_pool.?.ptr);
    }

    pub fn resVa(self: *const QsaKvStream, layer_idx: usize) u64 {
        return self.mapsBaseVa() + @as(u64, self.layer_offs[layer_idx].res_off);
    }

    pub fn stageBtVa(self: *const QsaKvStream, layer_idx: usize, batch_idx: usize) u64 {
        return self.mapsBaseVa() + @as(u64, self.stage_bt_off) + @as(u64, layer_idx * self.last_stage_item_off + self.stage_bt_item_offs[batch_idx]) * 4;
    }

    pub fn slotBlockVa(self: *const QsaKvStream, layer_idx: usize) u64 {
        return self.mapsBaseVa() + @as(u64, self.layer_offs[layer_idx].slot_block_off);
    }

    pub fn slotStateVa(self: *const QsaKvStream, layer_idx: usize) u64 {
        return self.mapsBaseVa() + @as(u64, self.layer_offs[layer_idx].slot_state_off);
    }

    pub fn ctlVa(self: *const QsaKvStream, layer_idx: usize) u64 {
        return self.mapsBaseVa() + @as(u64, self.layer_offs[layer_idx].ctl_off);
    }

    pub fn missBlockVa(self: *const QsaKvStream, layer_idx: usize) u64 {
        return self.mapsBaseVa() + @as(u64, self.layer_offs[layer_idx].miss_block_off);
    }

    pub fn missSlotVa(self: *const QsaKvStream, layer_idx: usize) u64 {
        return self.mapsBaseVa() + @as(u64, self.layer_offs[layer_idx].miss_slot_off);
    }

    pub fn stageMapVa(self: *const QsaKvStream) u64 {
        return self.mapsBaseVa() + @as(u64, self.stage_map_off);
    }

    pub fn stageActiveVa(self: *const QsaKvStream) u64 {
        return if (self.stage_active_buf) |b| b.va else @intFromPtr(self.host_stage_active.ptr);
    }

    pub fn resolveItemsLayerVa(self: *const QsaKvStream, layer_idx: usize) u64 {
        const base = if (self.resolve_items_buf) |b| b.va else @intFromPtr(self.host_resolve_items.ptr);
        return base + @as(u64, layer_idx) * @as(u64, self.resolve_items_stride_bytes);
    }

    /// Populate per-layer resolve items into pinned host memory before queue submission / graph replay.
    /// Does not write when device == null unless needed in tests.
    pub fn writeLayerResolveItems(
        self: *QsaKvStream,
        layer_idx: usize,
        items: []const abi.Hix2Qwen4QsaKvResolveItem,
    ) void {
        std.debug.assert(items.len <= self.cfg.max_items);
        if (items.len == 0) return;
        if (self.resolve_items_buf) |rb| {
            if (rb.host_ptr) |hp| {
                const off = layer_idx * self.resolve_items_stride_bytes;
                const dst: [*]abi.Hix2Qwen4QsaKvResolveItem = @ptrCast(@alignCast(hp + off));
                @memcpy(dst[0..items.len], items);
                return;
            }
        }
        @memcpy(self.host_resolve_items[0..items.len], items);
    }

    pub const StageCounts = struct {
        n_active: u32,
        n_copy: u32,
        in_ring: bool = false,
    };

    pub fn clearInRingPrefill(self: *QsaKvStream) void {
        self.in_ring_prefill_slot = null;
        self.in_ring_prefill_end_pos = 0;
    }

    pub fn onFreeSlot(self: *QsaKvStream, slot_idx: usize) void {
        if (self.in_ring_prefill_slot) |s| {
            if (s == slot_idx) self.clearInRingPrefill();
        }
    }

    /// Direct in-ring Stage Mode for single-sequence prefill fitting within `n_ring_slots`:
    /// maps logical block `lb` directly to physical ring slot `lb` across all QSA layers so
    /// chunked prefill writes directly into `ringLayerVa(l)` with zero host<->VRAM `stage_copy`
    /// PCIe traffic, and decode can immediately warm-seed ring maps via `seedRingMapsFromInRingPrefill`.
    pub fn tryBuildAndUploadInRingPrefill(
        self: *QsaKvStream,
        kp: *const KvPagerMod.KvPager,
        slot_idx: usize,
        pos_start: u32,
        end_pos: usize,
    ) !?StageCounts {
        if (end_pos == 0) return null;
        const bs: usize = @intCast(self.cfg.block_size);
        const n_host = self.cfg.n_host_blocks;
        const cap = self.cfg.stage_cap_blocks;
        const end_blks: usize = (end_pos + bs - 1) / bs;
        if (end_blks == 0 or end_blks > self.cfg.n_ring_slots) return null;
        if (cap > 0 and end_blks > cap) return null;

        const cont_ok = (pos_start == 0) or
            (self.in_ring_prefill_slot != null and self.in_ring_prefill_slot.? == slot_idx and self.in_ring_prefill_end_pos == pos_start);
        if (!cont_ok) return null;

        const max_l0 = kp.maxLogicalBlocksForLayer(0);
        if (end_blks > max_l0) return null;
        const row0 = kp.host_tables[0][slot_idx * max_l0 ..];
        for (0..end_blks) |lb| {
            const b = row0[lb];
            if (b == KvPagerMod.TAP_NONE or b >= n_host) return null;
        }
        for (1..self.cfg.num_qsa_layers) |l| {
            const max_l = kp.maxLogicalBlocksForLayer(l);
            if (end_blks > max_l) return null;
            const row = kp.host_tables[l][slot_idx * max_l ..];
            for (0..end_blks) |lb| {
                if (row[lb] != row0[lb]) return null;
            }
        }

        @memset(self.host_stage_map, -1);
        for (0..end_blks) |lb| {
            self.host_stage_map[row0[lb]] = @intCast(lb);
        }
        if (cap > 0) {
            self.stage_bt_item_offs[0] = 0;
            for (0..self.cfg.num_qsa_layers) |l| {
                const dst_layer = self.host_stage_bt[l * end_blks ..][0..end_blks];
                for (0..end_blks) |lb| {
                    dst_layer[lb] = @intCast(lb);
                }
            }
        }
        self.last_stage_item_off = end_blks;

        if (self.device) |dev| {
            if (self.maps_vram_buf) |mb| {
                try dev.copyH2D(mb, self.stage_map_off, std.mem.sliceAsBytes(self.host_stage_map));
                if (cap > 0) {
                    const bt_elems = self.cfg.num_qsa_layers * end_blks;
                    try dev.copyH2D(
                        mb,
                        self.stage_bt_off,
                        std.mem.sliceAsBytes(self.host_stage_bt[0..bt_elems]),
                    );
                }
            }
        } else if (self.emu_maps) |em| {
            const dst: [*]i32 = @ptrCast(@alignCast(em.ptr + self.stage_map_off));
            @memcpy(dst[0..n_host], self.host_stage_map);
            if (cap > 0) {
                const dst_u32: [*]u32 = @ptrCast(@alignCast(em.ptr + self.stage_bt_off));
                const bt_elems = self.cfg.num_qsa_layers * end_blks;
                @memcpy(dst_u32[0..bt_elems], self.host_stage_bt[0..bt_elems]);
            }
        }

        self.in_ring_prefill_slot = slot_idx;
        self.in_ring_prefill_end_pos = @intCast(end_pos);
        self.ring_dirty = true;
        self.last_stage_num_active = @intCast(end_blks);
        self.stats.stage_steps += 1;
        return .{ .n_active = @intCast(end_blks), .n_copy = 0, .in_ring = true };
    }

    /// Warm-seed ring residency tables (`res`, `slot_block`, `slot_state`, `ctl`) from an
    /// active in-ring direct prefill so the following decode/verify steps hit 100% resident
    /// VRAM ring slots without a full reset or cold PCIe miss copies.
    pub fn seedRingMapsFromInRingPrefill(
        self: *QsaKvStream,
        device: ?hal.DeviceHAL,
        kp: *const KvPagerMod.KvPager,
    ) !bool {
        const si = self.in_ring_prefill_slot orelse return false;
        if (self.in_ring_prefill_end_pos == 0) return false;
        const bs: usize = @intCast(self.cfg.block_size);
        const end_blks: usize = (@as(usize, self.in_ring_prefill_end_pos) + bs - 1) / bs;
        if (end_blks == 0 or end_blks > self.cfg.n_ring_slots) {
            self.clearInRingPrefill();
            return false;
        }
        const n_host = self.cfg.n_host_blocks;
        const n_slots = self.cfg.n_ring_slots;

        const seed_buf = try self.allocator.alloc(u8, self.stage_map_off);
        defer self.allocator.free(seed_buf);
        @memset(seed_buf, 0);

        const next_hand: i32 = if (end_blks < n_slots) @intCast(end_blks) else 0;
        for (0..self.cfg.num_qsa_layers) |l| {
            const lo = self.layer_offs[l];
            const res_i32: [*]i32 = @ptrCast(@alignCast(seed_buf.ptr + lo.res_off));
            @memset(res_i32[0..n_host], -1);
            const sb_i32: [*]i32 = @ptrCast(@alignCast(seed_buf.ptr + lo.slot_block_off));
            @memset(sb_i32[0..n_slots], -1);
            const ctl_i32: [*]i32 = @ptrCast(@alignCast(seed_buf.ptr + lo.ctl_off));
            ctl_i32[1] = next_hand;

            const max_l = kp.maxLogicalBlocksForLayer(l);
            const row = kp.host_tables[l][si * max_l ..];
            for (0..@min(end_blks, max_l)) |lb| {
                const b = row[lb];
                if (b != KvPagerMod.TAP_NONE and b < n_host) {
                    res_i32[b] = @intCast(lb);
                    sb_i32[lb] = @intCast(b);
                }
            }
        }

        if (device) |dev| {
            if (self.maps_vram_buf) |mb| {
                try dev.copyH2D(mb, 0, seed_buf);
            }
        } else if (self.emu_maps) |em| {
            @memcpy(em[0..self.stage_map_off], seed_buf);
        }

        self.ring_dirty = false;
        self.clearInRingPrefill();
        self.stats.ring_resets += 1;
        return true;
    }

    /// Build compacted active-block schedule across all QSA layers and all sequences
    /// in the step. Existing blocks (`lb < ceil(pos_start / block_size)`) are placed
    /// in `stage_active[0..n_copy)` to be staged from `host_mirror`; brand-new blocks
    /// written by `qsa_prep` are placed in `[n_copy..n_active)` and mapped in `stage_map`
    /// + `stage_bt` without wasting host->VRAM copy bandwidth.
    pub fn buildAndUploadCompactedStage(
        self: *QsaKvStream,
        kp: *const KvPagerMod.KvPager,
        seq_slots: []const usize,
        seq_pos_starts: []const u32,
        seq_end_positions: []const usize,
    ) !StageCounts {
        self.clearInRingPrefill();
        std.debug.assert(seq_slots.len == seq_end_positions.len);
        std.debug.assert(seq_pos_starts.len == seq_end_positions.len);
        const bs: usize = @intCast(self.cfg.block_size);
        const n_host = self.cfg.n_host_blocks;
        const cap = self.cfg.stage_cap_blocks;

        var n_active: usize = 0;
        for (seq_slots, seq_pos_starts, seq_end_positions) |si, pos_start, end_pos| {
            if (end_pos == 0) continue;
            const n_lb = (end_pos + bs - 1) / bs;
            const copy_end_lb = (@as(usize, pos_start) + bs - 1) / bs;
            for (0..self.cfg.num_qsa_layers) |l| {
                const max_l = kp.maxLogicalBlocksForLayer(l);
                const row = kp.host_tables[l][si * max_l ..];
                for (0..@min(n_lb, max_l)) |lb| {
                    const b = row[lb];
                    if (b == KvPagerMod.TAP_NONE or b >= n_host) continue;
                    const mark: u8 = if (lb < copy_end_lb) 2 else 1;
                    const prev_seen = self.host_stage_seen[b];
                    if (prev_seen == 0) {
                        if (n_active >= cap) {
                            for (self.host_stage_active[0..n_active]) |ab| self.host_stage_seen[ab] = 0;
                            return error.OutOfMemory;
                        }
                        self.host_stage_seen[b] = mark;
                        self.host_stage_active[n_active] = b;
                        n_active += 1;
                    } else if (mark > prev_seen) {
                        self.host_stage_seen[b] = mark;
                    }
                }
            }
        }

        // Partition active blocks: seen==2 (need host->VRAM copy) in [0..n_copy),
        // seen==1 (freshly written in this step) in [n_copy..n_active).
        var n_copy: usize = 0;
        for (0..n_active) |i| {
            const b = self.host_stage_active[i];
            if (self.host_stage_seen[b] == 2) {
                const tmp = self.host_stage_active[n_copy];
                self.host_stage_active[n_copy] = b;
                self.host_stage_active[i] = tmp;
                n_copy += 1;
            }
        }
        std.sort.heap(u32, self.host_stage_active[0..n_copy], {}, std.sort.asc(u32));
        std.sort.heap(u32, self.host_stage_active[n_copy..n_active], {}, std.sort.asc(u32));

        @memset(self.host_stage_map, -1);
        for (self.host_stage_active[0..n_active], 0..) |b, idx| {
            self.host_stage_map[b] = @intCast(idx);
            self.host_stage_seen[b] = 0;
        }

        var item_off: usize = 0;
        if (cap > 0) {
            for (seq_end_positions, 0..) |end_pos, bi| {
                if (bi < self.stage_bt_item_offs.len) {
                    self.stage_bt_item_offs[bi] = item_off;
                }
                if (end_pos == 0) continue;
                item_off += (end_pos + bs - 1) / bs;
            }
            if (item_off > cap) return error.OutOfMemory;
            if (item_off > 0) {
                for (0..self.cfg.num_qsa_layers) |l| {
                    const max_l = kp.maxLogicalBlocksForLayer(l);
                    const dst_layer = self.host_stage_bt[l * item_off ..][0..item_off];
                    for (seq_slots, seq_end_positions, 0..) |si, end_pos, bi| {
                        if (end_pos == 0) continue;
                        const n_lb = (end_pos + bs - 1) / bs;
                        const row = kp.host_tables[l][si * max_l ..];
                        const bi_off = self.stage_bt_item_offs[bi];
                        for (0..n_lb) |lb| {
                            const b = if (lb < max_l) row[lb] else KvPagerMod.TAP_NONE;
                            const mapped: i32 = if (b < n_host) self.host_stage_map[b] else -1;
                            dst_layer[bi_off + lb] = if (mapped >= 0) @intCast(mapped) else 0;
                        }
                    }
                }
            }
        }
        self.last_stage_item_off = item_off;

        if (self.device) |dev| {
            if (n_copy > 0) {
                if (self.stage_active_buf) |sab| {
                    if (sab.host_ptr) |hp| {
                        const dst: [*]u32 = @ptrCast(@alignCast(hp));
                        @memcpy(dst[0..n_copy], self.host_stage_active[0..n_copy]);
                    } else {
                        try dev.copyH2D(sab, 0, std.mem.sliceAsBytes(self.host_stage_active[0..n_copy]));
                    }
                }
            }
            if (self.maps_vram_buf) |mb| {
                try dev.copyH2D(mb, self.stage_map_off, std.mem.sliceAsBytes(self.host_stage_map));
                if (item_off > 0 and cap > 0) {
                    const bt_elems = self.cfg.num_qsa_layers * item_off;
                    try dev.copyH2D(
                        mb,
                        self.stage_bt_off,
                        std.mem.sliceAsBytes(self.host_stage_bt[0..bt_elems]),
                    );
                }
            }
        } else if (self.emu_maps) |em| {
            const dst: [*]i32 = @ptrCast(@alignCast(em.ptr + self.stage_map_off));
            @memcpy(dst[0..n_host], self.host_stage_map);
            if (item_off > 0 and cap > 0) {
                const dst_u32: [*]u32 = @ptrCast(@alignCast(em.ptr + self.stage_bt_off));
                const bt_elems = self.cfg.num_qsa_layers * item_off;
                @memcpy(dst_u32[0..bt_elems], self.host_stage_bt[0..bt_elems]);
            }
        }

        self.last_stage_num_active = @intCast(n_active);
        self.stats.stage_steps += 1;
        self.stats.stage_blocks_copied += n_copy * self.cfg.num_qsa_layers;
        return .{ .n_active = @intCast(n_active), .n_copy = @intCast(n_copy) };
    }

    pub fn submitResetRingAllLayers(
        self: *QsaKvStream,
        device: hal.DeviceHAL,
        q: hal.QueueHandle,
        reset_kern: hal.KernelDesc,
        opts: hal.DispatchOpts,
    ) !void {
        self.clearInRingPrefill();
        const n_blk: u32 = @intCast(self.cfg.n_host_blocks);
        const n_slt: u32 = @intCast(self.cfg.n_ring_slots);
        const gx: u32 = @max(@as(u32, 1), (@max(n_blk, n_slt * 2) + 255) / 256);
        for (0..self.cfg.num_qsa_layers) |l| {
            const ra = abi.Hix2Qwen4QsaKvResetRingArgs{
                .res_va = self.resVa(l),
                .slot_block_va = self.slotBlockVa(l),
                .slot_state_va = self.slotStateVa(l),
                .ctl_va = self.ctlVa(l),
                .n_blocks = n_blk,
                .n_slots = n_slt,
            };
            try device.submitKernelEx(
                q,
                reset_kern,
                .{ gx, 1, 1 },
                .{ 256, 1, 1 },
                0,
                std.mem.asBytes(&ra),
                null,
                if (l == 0) opts else .{ .barrier = false, .acquire = .none, .release = .agent },
            );
        }
        try device.submitBarrier(q, &.{}, null);
        self.ring_dirty = false;
        self.stats.ring_resets += 1;
    }

    pub fn submitLayerStageCopy(
        self: *QsaKvStream,
        device: hal.DeviceHAL,
        stage_copy_kern: hal.KernelDesc,
        layer_idx: usize,
        num_active: u32,
        wait_sigs: []const hal.Signal,
        done_sig: *hal.Signal,
    ) !void {
        const cq = self.q_copy orelse return error.InvalidGpu;
        if (wait_sigs.len > 0) {
            try device.submitBarrier(cq, wait_sigs, null);
        }
        if (num_active > 0) {
            const grid_x: u32 = @min(num_active, 16);
            const sca = abi.Hix2Qwen4QsaKvStageCopyArgs{
                .host_mirror_va = self.hostLayerVa(layer_idx),
                .vram_stage_va = self.stageVa(),
                .active_blocks_va = self.stageActiveVa(),
                .num_active = num_active,
                .block_bytes = @intCast(self.cfg.block_bytes),
            };
            try device.submitKernelEx(
                cq,
                stage_copy_kern,
                .{ grid_x, 1, 1 },
                .{ 256, 1, 1 },
                0,
                std.mem.asBytes(&sca),
                done_sig,
                .{ .barrier = wait_sigs.len > 0, .acquire = .system, .release = .system },
            );
        } else {
            try device.submitBarrier(cq, &.{}, done_sig);
        }
    }

    pub fn checkOverflowAndSyncStats(self: *QsaKvStream, device: hal.DeviceHAL) !bool {
        const mb = self.maps_vram_buf orelse return false;
        const cbuf = self.ctl_read_buf orelse return false;
        var ov = false;
        var sum_lookups: u64 = 0;
        var sum_hits: u64 = 0;
        var sum_claims: u64 = 0;
        var sum_placed: u64 = 0;
        var mx_union: u32 = 0;
        for (0..self.cfg.num_qsa_layers) |l| {
            var tmp: [CTL_LEN]i32 = undefined;
            try device.copyD2H(std.mem.sliceAsBytes(&tmp), mb, self.layer_offs[l].ctl_off);
            if (tmp[3] != 0) ov = true;
            sum_lookups +|= @intCast(@max(tmp[4], 0));
            sum_hits +|= @intCast(@max(tmp[5], 0));
            sum_claims +|= @intCast(@max(tmp[6], 0));
            sum_placed +|= @intCast(@max(tmp[8], 0));
            const u32v: u32 = @intCast(@max(tmp[7], 0));
            if (u32v > mx_union) mx_union = u32v;
            _ = cbuf;
        }
        self.stats.total_lookups = sum_lookups;
        self.stats.total_hits = sum_hits;
        self.stats.total_misses = sum_claims;
        self.stats.total_placed = sum_placed;
        self.stats.max_union_blocks = mx_union;
        if (ov) self.stats.overflow_events += 1;
        return ov;
    }
};

// ===========================================================================
// Pure-Zig Deterministic Serial CLOCK Reference (Oracle for GPU parity tests)
// Matches hix2_qwen4_qsa_kv_resolve_meta bit-for-bit.
// ===========================================================================

fn heatUp(h: i32) i32 {
    return if (h < 0) 1 else if (h < 3) h + 1 else 3;
}

fn heatDown(h: i32) i32 {
    return if (h > 0) (h >> 1) else 0;
}

pub fn resolveSerialRef(
    allocator: std.mem.Allocator,
    block_ids_in: []const i32,
    res: []i32,
    slot_block: []i32,
    slot_state: []i32,
    ctl: []i32,
    miss_block: []i32,
    miss_slot: []i32,
) !void {
    const blocks: usize = res.len;
    const slots: usize = slot_block.len;
    std.debug.assert(slot_state.len >= slots * 2);
    std.debug.assert(ctl.len >= CTL_LEN);

    const epoch: i32 = ctl[0] + 1;
    var hand: usize = if (ctl[1] >= 0 and @as(usize, @intCast(ctl[1])) < slots)
        @intCast(ctl[1])
    else
        0;
    ctl[2] = 0;

    var claims_list = std.ArrayList(i32).empty;
    defer claims_list.deinit(allocator);

    var lookups: i32 = 0;
    var hits: i32 = 0;

    for (block_ids_in) |b_raw| {
        if (b_raw < 0 or @as(usize, @intCast(b_raw)) >= blocks) continue;
        const b: usize = @intCast(b_raw);
        lookups += 1;
        const s = res[b];
        if (s >= 0 and @as(usize, @intCast(s)) < slots) {
            const su: usize = @intCast(s);
            if (slot_state[su * 2] != epoch) {
                slot_state[su * 2] = epoch;
                slot_state[su * 2 + 1] = heatUp(slot_state[su * 2 + 1]);
                hits += 1;
            }
        } else if (s == -1) {
            res[b] = -2;
            try claims_list.append(allocator, b_raw);
        }
    }

    const claims: usize = claims_list.items.len;
    const want: usize = @min(claims, slots);
    ctl[0] = epoch;
    ctl[4] += lookups;
    ctl[5] += hits;
    ctl[6] += @intCast(claims);
    const u_sz: i32 = hits + @as(i32, @intCast(claims));
    if (u_sz > ctl[7]) ctl[7] = u_sz;

    if (claims == 0) return;

    std.sort.heap(i32, claims_list.items, {}, std.sort.asc(i32));
    for (0..want) |i| {
        miss_block[i] = claims_list.items[i];
        miss_slot[i] = -1;
    }
    var overflow = false;
    if (claims > want) {
        for (want..claims) |i| {
            const b: usize = @intCast(claims_list.items[i]);
            if (res[b] == -2) res[b] = -1;
        }
        overflow = true;
    }

    var free_left: usize = 0;
    for (0..slots) |s| {
        if (slot_block[s] < 0 and slot_state[s * 2] != epoch) free_left += 1;
    }

    var placed: usize = 0;
    var k: usize = 0;

    // Pass A: identity when free
    if (free_left > 0 and miss_block[0] < @as(i32, @intCast(slots))) {
        while (k < want and miss_block[k] < @as(i32, @intCast(slots))) : (k += 1) {
            const b_i = miss_block[k];
            const b: usize = @intCast(b_i);
            var victim: ?usize = null;
            if (slot_state[b * 2] != epoch and (slot_block[b] < 0 or slot_block[b] == b_i)) {
                victim = b;
            }
            if (victim == null and free_left > 0) {
                var h = hand;
                for (0..slots) |_| {
                    const s = h;
                    h = if (h + 1 == slots) 0 else h + 1;
                    if (slot_state[s * 2] == epoch) continue;
                    if (slot_block[s] >= 0) continue;
                    victim = s;
                    hand = h;
                    break;
                }
                if (victim == null) free_left = 0;
            }
            if (victim == null) {
                for (0..3 * slots) |_| {
                    const s = hand;
                    hand = if (hand + 1 == slots) 0 else hand + 1;
                    if (slot_state[s * 2] == epoch) continue;
                    const old = slot_block[s];
                    if (old >= 0 and @as(usize, @intCast(old)) < blocks and slot_state[s * 2 + 1] > 0) {
                        slot_state[s * 2 + 1] = heatDown(slot_state[s * 2 + 1]);
                        continue;
                    }
                    victim = s;
                    break;
                }
            }
            const s = victim orelse {
                overflow = true;
                break;
            };
            const old = slot_block[s];
            if (old < 0 and free_left > 0) free_left -= 1;
            if (old >= 0 and @as(usize, @intCast(old)) < blocks) res[@intCast(old)] = -1;
            slot_block[s] = b_i;
            slot_state[s * 2] = epoch;
            slot_state[s * 2 + 1] = heatUp(slot_state[s * 2 + 1]);
            res[b] = @intCast(s);
            miss_slot[k] = @intCast(s);
            placed += 1;
        }
    }

    // Pass B + C: free slots first, then CLOCK sweep
    if (!overflow or placed == k) {
        while (k < want) : (k += 1) {
            const b_i = miss_block[k];
            const b: usize = @intCast(b_i);
            var victim: ?usize = null;
            if (free_left > 0) {
                var scanned: usize = 0;
                while (scanned < slots) : (scanned += 1) {
                    const s = hand;
                    hand = if (hand + 1 == slots) 0 else hand + 1;
                    if (slot_state[s * 2] != epoch and slot_block[s] < 0) {
                        victim = s;
                        free_left -= 1;
                        break;
                    }
                }
                if (victim == null) free_left = 0;
            }
            if (victim == null) {
                for (0..3 * slots) |_| {
                    const s = hand;
                    hand = if (hand + 1 == slots) 0 else hand + 1;
                    if (slot_state[s * 2] == epoch) continue;
                    const old = slot_block[s];
                    if (old >= 0 and @as(usize, @intCast(old)) < blocks and slot_state[s * 2 + 1] > 0) {
                        slot_state[s * 2 + 1] = heatDown(slot_state[s * 2 + 1]);
                        continue;
                    }
                    victim = s;
                    break;
                }
            }
            const s = victim orelse {
                overflow = true;
                break;
            };
            const old = slot_block[s];
            if (old >= 0 and @as(usize, @intCast(old)) < blocks) res[@intCast(old)] = -1;
            slot_block[s] = b_i;
            slot_state[s * 2] = epoch;
            slot_state[s * 2 + 1] = heatUp(slot_state[s * 2 + 1]);
            res[b] = @intCast(s);
            miss_slot[k] = @intCast(s);
            placed += 1;
        }
    }

    if (overflow or placed < claims) {
        for (placed..want) |ki| {
            const b_i = miss_block[ki];
            if (b_i >= 0 and @as(usize, @intCast(b_i)) < blocks) {
                const bu: usize = @intCast(b_i);
                if (res[bu] == -2) res[bu] = -1;
            }
        }
        ctl[3] = 1;
    }
    ctl[1] = @intCast(hand);
    ctl[2] = @intCast(placed);
    ctl[8] += @intCast(placed);
}

// ===========================================================================
// CPU Unit Tests
// ===========================================================================

test "QsaKvStream sizing max(ring, stage) and safe ring floor" {
    const cfg = Config{
        .num_qsa_layers = 12,
        .n_host_blocks = 65536, // 1M tokens
        .n_ring_slots = 1024,   // 16k tokens resident
        .stage_cap_blocks = 16384, // 262k single-layer stage
        .block_bytes = 18 * 1024, // int8_per32 TP4
        .max_items = 8,
    };
    const ring_bytes = 12 * std.mem.alignForward(usize, 1024 * 18 * 1024, 4096); // 216 MiB
    const stage_bytes = std.mem.alignForward(usize, 16384 * 18 * 1024, 4096);    // 288 MiB
    try std.testing.expectEqual(@max(ring_bytes, stage_bytes), estimateVramPoolBytes(cfg));

    const safe = computeEffectiveRingSlots(1024, 65536, 4, 2048, 4, 16);
    try std.testing.expect(safe >= 6 * (512 + 4) + 64);
}

test "QsaKvStream host-emulated init, compacted stage builder, and CLOCK oracle" {
    const alloc = std.testing.allocator;
    const n_blocks: usize = 64;
    const n_slots: usize = 8;

    var stream = try QsaKvStream.init(alloc, null, null, .{
        .num_qsa_layers = 2,
        .n_host_blocks = n_blocks,
        .n_ring_slots = n_slots,
        .stage_cap_blocks = 32,
        .block_bytes = 256,
        .max_items = 4,
    });
    defer stream.deinit();

    // Test compacted stage deduplication across layers/seqs
    const specs = [_]KvPagerMod.KvLayerSpec{ .{}, .{} };
    var kp = try KvPagerMod.KvPager.init(alloc, null, null, .int8_per32, &specs, 2, n_blocks, 512, 1, 256);
    defer kp.deinit();
    try kp.ensureRangeAllLayers(0, 0, 48); // 3 blocks (0..2)
    try kp.ensureRangeAllLayers(1, 0, 32); // 2 blocks (3..4)

    const stg_fresh = try stream.buildAndUploadCompactedStage(&kp, &.{ 0, 1 }, &.{ 0, 0 }, &.{ 48, 32 });
    try std.testing.expectEqual(@as(u32, 5), stg_fresh.n_active); // lockstep physical IDs 0..4 across 2 layers
    try std.testing.expectEqual(@as(u32, 0), stg_fresh.n_copy);

    try kp.ensureRangeAllLayers(0, 48, 16); // block 5
    const stg_cont = try stream.buildAndUploadCompactedStage(&kp, &.{ 0, 1 }, &.{ 48, 0 }, &.{ 64, 32 });
    try std.testing.expectEqual(@as(u32, 6), stg_cont.n_active);
    try std.testing.expectEqual(@as(u32, 3), stg_cont.n_copy); // seq 0 blocks 0..2 need host->VRAM copy

    // Test 2-chunk in-ring direct prefill + warm ring map seeding (0 misses after prefill)
    var ring_stream = try QsaKvStream.init(alloc, null, null, .{
        .num_qsa_layers = 2,
        .n_host_blocks = n_blocks,
        .n_ring_slots = n_slots,
        .stage_cap_blocks = 32,
        .block_bytes = 256,
        .max_items = 4,
    });
    defer ring_stream.deinit();

    const ir0 = (try ring_stream.tryBuildAndUploadInRingPrefill(&kp, 0, 0, 48)).?;
    try std.testing.expect(ir0.in_ring);
    try std.testing.expectEqual(@as(u32, 3), ir0.n_active);
    try std.testing.expectEqual(@as(u32, 0), ir0.n_copy);

    const ir1 = (try ring_stream.tryBuildAndUploadInRingPrefill(&kp, 0, 48, 64)).?;
    try std.testing.expect(ir1.in_ring);
    try std.testing.expectEqual(@as(u32, 4), ir1.n_active);
    try std.testing.expectEqual(@as(u32, 0), ir1.n_copy);

    const seeded = try ring_stream.seedRingMapsFromInRingPrefill(null, &kp);
    try std.testing.expect(seeded);
    try std.testing.expect(!ring_stream.ring_dirty);

    const em = ring_stream.emu_maps.?;
    const l0 = ring_stream.layer_offs[0];
    const r0_res: []i32 = @ptrCast(@alignCast(em[l0.res_off .. l0.res_off + ring_stream.res_stride_bytes]));
    const r0_sb: [*]i32 = @ptrCast(@alignCast(em.ptr + l0.slot_block_off));
    const r0_ss: [*]i32 = @ptrCast(@alignCast(em.ptr + l0.slot_state_off));
    const r0_ctl: [*]i32 = @ptrCast(@alignCast(em.ptr + l0.ctl_off));
    const r0_mb: [*]i32 = @ptrCast(@alignCast(em.ptr + l0.miss_block_off));
    const r0_ms: [*]i32 = @ptrCast(@alignCast(em.ptr + l0.miss_slot_off));
    const seq0_blks = [_]i32{
        @intCast(kp.host_tables[0][0]),
        @intCast(kp.host_tables[0][1]),
        @intCast(kp.host_tables[0][2]),
        @intCast(kp.host_tables[0][3]),
    };
    try resolveSerialRef(alloc, &seq0_blks, r0_res, r0_sb[0..n_slots], r0_ss[0 .. n_slots * 2], r0_ctl[0..CTL_LEN], r0_mb[0..pow2Ceil(n_slots)], r0_ms[0..n_slots]);
    try std.testing.expectEqual(@as(i32, 4), r0_ctl[5]); // all 4 blocks hit
    try std.testing.expectEqual(@as(i32, 0), r0_ctl[6]); // 0 misses
    try std.testing.expectEqual(@as(i32, 0), r0_ctl[3]); // 0 overflow

    // Test serial CLOCK oracle: identity fill -> heat up -> CLOCK eviction -> overflow latch
    const res = try alloc.alloc(i32, n_blocks);
    defer alloc.free(res);
    @memset(res, -1);
    const sb = try alloc.alloc(i32, n_slots);
    defer alloc.free(sb);
    @memset(sb, -1);
    const ss = try alloc.alloc(i32, n_slots * 2);
    defer alloc.free(ss);
    @memset(ss, 0);
    var ctl: [CTL_LEN]i32 = @splat(0);
    const mb = try alloc.alloc(i32, pow2Ceil(n_slots));
    defer alloc.free(mb);
    const ms = try alloc.alloc(i32, n_slots);
    defer alloc.free(ms);

    // Epoch 1: identity fill 0, 2, 5
    try resolveSerialRef(alloc, &.{ 5, 0, 2, 5 }, res, sb, ss, &ctl, mb, ms);
    try std.testing.expectEqual(@as(i32, 3), ctl[2]);
    try std.testing.expectEqual(@as(i32, 0), res[0]);
    try std.testing.expectEqual(@as(i32, 2), res[2]);
    try std.testing.expectEqual(@as(i32, 5), res[5]);
    try std.testing.expectEqual(@as(i32, 0), ctl[3]);

    // Epoch 2: fill remaining 5 slots (10..14) + keep 0 hot
    try resolveSerialRef(alloc, &.{ 0, 10, 11, 12, 13, 14 }, res, sb, ss, &ctl, mb, ms);
    try std.testing.expectEqual(@as(i32, 5), ctl[2]);
    try std.testing.expectEqual(@as(i32, 0), res[0]);
    try std.testing.expectEqual(@as(i32, 2), ss[0 * 2 + 1]); // stamped twice -> heat=2
    try std.testing.expectEqual(@as(i32, 0), ctl[3]);

    // Epoch 3: miss 20..21 triggers CLOCK eviction without evicting stamped-in-epoch-3 slot 0
    try resolveSerialRef(alloc, &.{ 0, 20, 21 }, res, sb, ss, &ctl, mb, ms);
    try std.testing.expectEqual(@as(i32, 2), ctl[2]);
    try std.testing.expect(res[0] == 0);
    try std.testing.expect(res[20] >= 0 and res[21] >= 0);
    try std.testing.expectEqual(@as(i32, 0), ctl[3]);

    // Epoch 4: request > n_slots distinct blocks -> must latch ctl[3] = 1 & clean unplaced -2 -> -1
    try resolveSerialRef(alloc, &.{ 30, 31, 32, 33, 34, 35, 36, 37, 38 }, res, sb, ss, &ctl, mb, ms);
    try std.testing.expectEqual(@as(i32, 1), ctl[3]);
    for (res) |rv| try std.testing.expect(rv != -2);
}
