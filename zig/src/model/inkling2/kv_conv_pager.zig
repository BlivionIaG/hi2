const std = @import("std");
const abi = @import("abi");
const hal = @import("../../hal/hal.zig");
const cfg = @import("config.zig").Inkling2Config;
const ArenaMod = @import("../../mem/arena.zig");
pub const kv_pager = @import("../../mem/kv_pager.zig");

pub const NUM_VISITS: usize = abi.HIX2_NUM_VISITS;
pub const BLOCK_SIZE: usize = kv_pager.BLOCK_SIZE;
pub const SPLIT_KV: usize = kv_pager.SPLIT_KV;
pub const TAP_NONE: u32 = kv_pager.TAP_NONE;

pub const KvCacheMode = kv_pager.KvCacheMode;
pub const KvLayerSpec = kv_pager.KvLayerSpec;
pub const KvPager = kv_pager.KvPager;
pub const headRecordBytes = kv_pager.headRecordBytes;
pub const bytesPerBlock = kv_pager.bytesPerBlock;

pub const VisitScheduleEntry = struct {
    visit_idx: u8,
    layer_idx: u8,
    pass_idx: u8,
    is_sliding: bool,
    is_boundary: bool,
    is_loop: bool,
    has_msgs: bool,
    tap_slot: u32,
    window: u32,
};

pub const VISIT_TABLE: [NUM_VISITS]VisitScheduleEntry = blk: {
    @setEvalBranchQuota(20_000);
    var table: [NUM_VISITS]VisitScheduleEntry = undefined;
    var v: usize = 0;

    // 1. Pre-loop layers 0..5 (pass 0)
    for (0..cfg.loop_start) |l| {
        table[v] = makeVisitEntry(v, l, 0, false);
        v += 1;
    }
    // 2. Looped core layers 6..17 x 3 passes
    for (0..cfg.loop_num_passes) |p| {
        for (cfg.loop_start..cfg.loop_end) |l| {
            table[v] = makeVisitEntry(v, l, p, p > 0);
            v += 1;
        }
    }
    // 3. Post-loop layers 18..23 (pass 0)
    for (cfg.loop_end..cfg.num_hidden_layers) |l| {
        table[v] = makeVisitEntry(v, l, 0, false);
        v += 1;
    }
    std.debug.assert(v == NUM_VISITS);
    break :blk table;
};

fn makeVisitEntry(visit_idx: usize, layer_idx: usize, pass_idx: usize, has_msgs: bool) VisitScheduleEntry {
    const l32: u32 = @intCast(layer_idx);
    const is_sliding = cfg.isSlidingLayer(l32);
    const is_boundary = cfg.isBlockBoundary(l32);
    const is_loop = cfg.isLoopLayer(l32);
    var tap_slot: u32 = TAP_NONE;
    for (cfg.aux_hidden_state_layers, 0..) |tv, slot| {
        if (tv == visit_idx) {
            tap_slot = @intCast(slot);
            break;
        }
    }
    return .{
        .visit_idx = @intCast(visit_idx),
        .layer_idx = @intCast(layer_idx),
        .pass_idx = @intCast(pass_idx),
        .is_sliding = is_sliding,
        .is_boundary = is_boundary,
        .is_loop = is_loop,
        .has_msgs = has_msgs,
        .tap_slot = tap_slot,
        .window = if (is_sliding) cfg.sliding_window_size else 0,
    };
}

pub const INKLING2_LAYER_SPECS: [NUM_VISITS]KvLayerSpec = blk: {
    var specs: [NUM_VISITS]KvLayerSpec = undefined;
    for (VISIT_TABLE, 0..) |e, i| {
        specs[i] = .{ .window = e.window };
    }
    break :blk specs;
};

pub const FULL_VISIT_INDICES = [_]usize{ 5, 11, 17, 23, 29, 35, 41, 47 };

comptime {
    for (FULL_VISIT_INDICES) |fv| {
        if (VISIT_TABLE[fv].is_sliding) {
            @compileError("FULL_VISIT_INDICES must reference non-sliding visits");
        }
    }
}

pub const KvConvPager = struct {
    allocator: std.mem.Allocator,
    mode: KvCacheMode,
    num_kv_heads: usize,
    head_dim: usize,
    block_size: usize,
    block_bytes: usize,
    max_seq_len: usize,
    max_full_blocks_per_seq: usize,
    max_swa_blocks_per_seq: usize,
    blocks_per_visit: usize,
    num_seqs: usize,

    // Generic paged KV pool + page tables
    kv: KvPager,

    // Inkling-2-Mini ShortConv / AttnRes residual states
    k_state_slices: [NUM_VISITS]ArenaMod.VramSlice,
    v_state_slices: [NUM_VISITS]ArenaMod.VramSlice,
    attn_state_slices: [NUM_VISITS]ArenaMod.VramSlice,
    mlp_state_slices: [NUM_VISITS]ArenaMod.VramSlice,

    pub fn kvPager(self: *KvConvPager) *KvPager {
        return &self.kv;
    }

    pub fn kvPagerConst(self: *const KvConvPager) *const KvPager {
        return &self.kv;
    }

    pub fn maxLogicalBlocksForVisit(self: *const KvConvPager, visit_idx: usize) usize {
        return self.kv.maxLogicalBlocksForLayer(visit_idx);
    }

    /// Exact device arena bytes needed by `KvConvPager.initWithHeads` for the given configuration (with 64-byte alignment slack).
    pub fn requiredArenaBytes(mode: KvCacheMode, num_seqs: usize, blocks_per_visit: usize, max_seq_len: usize) usize {
        return requiredArenaBytesWithHeads(mode, num_seqs, blocks_per_visit, max_seq_len, cfg.num_key_value_heads);
    }

    pub fn requiredArenaBytesWithHeads(
        mode: KvCacheMode,
        num_seqs: usize,
        blocks_per_visit: usize,
        max_seq_len: usize,
        num_kv_heads: usize,
    ) usize {
        const kv_bytes = KvPager.requiredArenaBytes(mode, &INKLING2_LAYER_SPECS, num_seqs, blocks_per_visit, max_seq_len, num_kv_heads, cfg.head_dim);
        const kv_ch = num_kv_heads * cfg.head_dim;
        const conv_bytes_per_visit =
            num_seqs * 2 * (3 * kv_ch * @sizeOf(f32)) +
            num_seqs * 2 * (3 * cfg.hidden_size * @sizeOf(f32)) + 512;
        return kv_bytes + NUM_VISITS * conv_bytes_per_visit;
    }

    pub fn blockTableVaForSeq(self: *const KvConvPager, visit_idx: usize, seq_idx: usize) u64 {
        return self.kv.blockTableVaForSeq(visit_idx, seq_idx);
    }

    pub fn kStateVaForSeq(self: *const KvConvPager, visit_idx: usize, seq_idx: usize) u64 {
        const kv_ch = self.num_kv_heads * self.head_dim;
        return self.k_state_slices[visit_idx].va + @as(u64, seq_idx * 3 * kv_ch * @sizeOf(f32));
    }

    pub fn vStateVaForSeq(self: *const KvConvPager, visit_idx: usize, seq_idx: usize) u64 {
        const kv_ch = self.num_kv_heads * self.head_dim;
        return self.v_state_slices[visit_idx].va + @as(u64, seq_idx * 3 * kv_ch * @sizeOf(f32));
    }

    pub fn attnStateVaForSeq(self: *const KvConvPager, visit_idx: usize, seq_idx: usize) u64 {
        return self.attn_state_slices[visit_idx].va + @as(u64, seq_idx * 3 * cfg.hidden_size * @sizeOf(f32));
    }

    pub fn mlpStateVaForSeq(self: *const KvConvPager, visit_idx: usize, seq_idx: usize) u64 {
        return self.mlp_state_slices[visit_idx].va + @as(u64, seq_idx * 3 * cfg.hidden_size * @sizeOf(f32));
    }

    pub fn init(
        allocator: std.mem.Allocator,
        device: ?hal.DeviceHAL,
        arena: ?*ArenaMod.VramArena,
        mode: KvCacheMode,
        num_seqs: usize,
        blocks_per_visit: usize,
        max_seq_len: usize,
    ) !KvConvPager {
        return initWithHeads(allocator, device, arena, mode, num_seqs, blocks_per_visit, max_seq_len, cfg.num_key_value_heads);
    }

    pub fn initWithHeads(
        allocator: std.mem.Allocator,
        device: ?hal.DeviceHAL,
        arena: ?*ArenaMod.VramArena,
        mode: KvCacheMode,
        num_seqs: usize,
        blocks_per_visit: usize,
        max_seq_len: usize,
        num_kv_heads: usize,
    ) !KvConvPager {
        var kv = try KvPager.init(allocator, device, arena, mode, &INKLING2_LAYER_SPECS, num_seqs, blocks_per_visit, max_seq_len, num_kv_heads, cfg.head_dim);
        errdefer kv.deinit();

        const kv_ch = num_kv_heads * cfg.head_dim;
        const max_swa = (cfg.sliding_window_size + BLOCK_SIZE - 1) / BLOCK_SIZE;

        var self = KvConvPager{
            .allocator = allocator,
            .mode = mode,
            .num_kv_heads = num_kv_heads,
            .head_dim = cfg.head_dim,
            .block_size = BLOCK_SIZE,
            .block_bytes = kv.block_bytes,
            .max_seq_len = max_seq_len,
            .max_full_blocks_per_seq = kv.max_full_blocks_per_seq,
            .max_swa_blocks_per_seq = max_swa,
            .blocks_per_visit = blocks_per_visit,
            .num_seqs = num_seqs,
            .kv = kv,
            .k_state_slices = undefined,
            .v_state_slices = undefined,
            .attn_state_slices = undefined,
            .mlp_state_slices = undefined,
        };

        for (0..NUM_VISITS) |v| {
            if (arena) |ar| {
                self.k_state_slices[v] = try ar.alloc(num_seqs * 3 * kv_ch * @sizeOf(f32), 64);
                self.v_state_slices[v] = try ar.alloc(num_seqs * 3 * kv_ch * @sizeOf(f32), 64);
                self.attn_state_slices[v] = try ar.alloc(num_seqs * 3 * cfg.hidden_size * @sizeOf(f32), 64);
                self.mlp_state_slices[v] = try ar.alloc(num_seqs * 3 * cfg.hidden_size * @sizeOf(f32), 64);

                if (device) |dev| {
                    try ar.zeroSlice(allocator, dev, self.k_state_slices[v]);
                    try ar.zeroSlice(allocator, dev, self.v_state_slices[v]);
                    try ar.zeroSlice(allocator, dev, self.attn_state_slices[v]);
                    try ar.zeroSlice(allocator, dev, self.mlp_state_slices[v]);
                }
            } else {
                const dummy = ArenaMod.VramSlice{ .va = 0, .offset = 0, .size = 0 };
                self.k_state_slices[v] = dummy;
                self.v_state_slices[v] = dummy;
                self.attn_state_slices[v] = dummy;
                self.mlp_state_slices[v] = dummy;
            }
        }
        return self;
    }

    pub fn deinit(self: *KvConvPager) void {
        self.kv.deinit();
    }

    pub fn markDirty(self: *KvConvPager, visit_idx: usize, seq_idx: usize, lb: usize) void {
        self.kv.markDirty(visit_idx, seq_idx, lb);
    }

    pub fn freeBlocksRemaining(self: *const KvConvPager, visit_idx: usize) usize {
        return self.kv.freeBlocksRemaining(visit_idx);
    }

    pub fn logicalBlockIndex(visit_idx: usize, seq_pos: usize) usize {
        const win = VISIT_TABLE[visit_idx].window;
        const eff_pos = if (win > 0) (seq_pos & (@as(usize, win) - 1)) else seq_pos;
        return eff_pos / BLOCK_SIZE;
    }

    pub fn ensureSlot(self: *KvConvPager, seq_idx: usize, visit_idx: usize, seq_pos: usize) !u32 {
        return self.kv.ensureSlot(seq_idx, visit_idx, seq_pos);
    }

    pub fn sharePrefixBlocks(self: *KvConvPager, src_seq: usize, dst_seq: usize, prefix_tokens: usize) !void {
        return self.kv.sharePrefixBlocks(src_seq, dst_seq, prefix_tokens);
    }

    pub fn ensureRangeAllVisits(self: *KvConvPager, seq_idx: usize, start_pos: usize, count: usize) !void {
        return self.kv.ensureRangeAllLayers(seq_idx, start_pos, count);
    }

    pub fn syncTablesToDevice(self: *KvConvPager, device: hal.DeviceHAL, arena: *const ArenaMod.VramArena) hal.Error!void {
        return self.kv.syncTablesToDevice(device, arena);
    }

    pub fn freeSequence(self: *KvConvPager, seq_idx: usize) void {
        self.kv.freeSequence(seq_idx);
    }

    pub fn truncateSequence(self: *KvConvPager, seq_idx: usize, new_len: usize) void {
        self.kv.truncateSequence(seq_idx, new_len);
    }

    pub fn resetConvStates(self: *const KvConvPager, allocator: std.mem.Allocator, device: hal.DeviceHAL, arena: *const ArenaMod.VramArena) !void {
        for (0..NUM_VISITS) |v| {
            try arena.zeroSlice(allocator, device, self.k_state_slices[v]);
            try arena.zeroSlice(allocator, device, self.v_state_slices[v]);
            try arena.zeroSlice(allocator, device, self.attn_state_slices[v]);
            try arena.zeroSlice(allocator, device, self.mlp_state_slices[v]);
        }
    }
};

test {
    _ = kv_pager;
}

test "48-visit schedule has 40 SWA + 8 Full visits and exact tap slots" {
    var swa_count: usize = 0;
    var full_count: usize = 0;
    var tap_visits: [4]usize = .{ 999, 999, 999, 999 };
    var n_taps: usize = 0;
    for (VISIT_TABLE, 0..) |e, i| {
        try std.testing.expectEqual(@as(u8, @intCast(i)), e.visit_idx);
        if (e.is_sliding) swa_count += 1 else full_count += 1;
        if (e.tap_slot != TAP_NONE) {
            try std.testing.expect(n_taps < 3);
            tap_visits[e.tap_slot] = i;
            n_taps += 1;
        }
        if (i >= 18 and i < 42) {
            try std.testing.expect(e.has_msgs);
            try std.testing.expect(e.is_loop);
        } else {
            try std.testing.expect(!e.has_msgs);
        }
    }
    try std.testing.expectEqual(@as(usize, 40), swa_count);
    try std.testing.expectEqual(@as(usize, 8), full_count);
    try std.testing.expectEqual(@as(usize, 3), n_taps);
    try std.testing.expectEqual(@as(usize, 5), tap_visits[0]);
    try std.testing.expectEqual(@as(usize, 23), tap_visits[1]);
    try std.testing.expectEqual(@as(usize, 41), tap_visits[2]);
}

test "KvConvPager INT8 144 B/head sizing, SWA ring wrap, and Full block reuse" {
    try std.testing.expectEqual(@as(usize, 144), headRecordBytes(.int8_per32, 128));
    try std.testing.expectEqual(@as(usize, 256), headRecordBytes(.fp16, 128));
    try std.testing.expectEqual(@as(usize, 36864), bytesPerBlock(.int8_per32, 8, 128, 16));
    try std.testing.expectEqual(@as(usize, 65536), bytesPerBlock(.fp16, 8, 128, 16));

    var pager = try KvConvPager.init(std.testing.allocator, null, null, .int8_per32, 2, 160, 2560);
    defer pager.deinit();

    // SWA visit 0 wraps modulo W=1024 -> stays capped at 64 blocks over pos=0..2500
    for (0..2500) |p| {
        const blk0 = try pager.ensureSlot(0, 0, p);
        try std.testing.expect(blk0 < 64);
    }
    try std.testing.expectEqual(@as(usize, 128 - 64), pager.freeBlocksRemaining(0));
    // Verify wrap-around addresses match pos % 1024
    try std.testing.expectEqual(try pager.ensureSlot(0, 0, 12), try pager.ensureSlot(0, 0, 1024 + 12));

    // Full visit 5 allocates linearly without wrapping (157 blocks for 2500 tokens)
    for (0..2500) |p| {
        _ = try pager.ensureSlot(0, 5, p);
    }
    try std.testing.expectEqual(@as(usize, 160 - 157), pager.freeBlocksRemaining(5));

    pager.freeSequence(0);
    try std.testing.expectEqual(@as(usize, 128), pager.freeBlocksRemaining(0));
    try std.testing.expectEqual(@as(usize, 160), pager.freeBlocksRemaining(5));

    // Verify truncateSequence reclaims full-attention blocks beyond new_len.
    try pager.ensureRangeAllVisits(0, 0, 48); // 3 full blocks
    try std.testing.expectEqual(@as(usize, 160 - 3), pager.freeBlocksRemaining(5));
    pager.truncateSequence(0, 20); // keeps 2 blocks (0..31), frees block 2
    try std.testing.expectEqual(@as(usize, 160 - 2), pager.freeBlocksRemaining(5));
}

test "KvConvPager 128K (131072) and 1M (1048576) long-context scaling invariants" {
    // 128K = 131,072 tokens -> 8,192 blocks of 16 tokens on the 8 full-attention visits;
    // the 40 SWA visits stay capped at 64 blocks (W=1024).
    const ctx_128k: usize = 131_072;
    const blks_128k: usize = ctx_128k / BLOCK_SIZE; // 8,192
    var p128 = try KvConvPager.init(std.testing.allocator, null, null, .fp16, 1, blks_128k, ctx_128k);
    defer p128.deinit();

    try std.testing.expectEqual(@as(usize, 8192), p128.maxLogicalBlocksForVisit(5));
    try std.testing.expectEqual(@as(usize, 64), p128.maxLogicalBlocksForVisit(0));
    try std.testing.expectEqual(@as(usize, 64), p128.freeBlocksRemaining(0));
    try std.testing.expectEqual(@as(usize, 8192), p128.freeBlocksRemaining(5));

    // Map edge + midpoint tokens at 128K (start, depth 0.5, tail)
    try std.testing.expectEqual(@as(u32, 0), try p128.ensureSlot(0, 5, 17));
    try std.testing.expectEqual(@as(u32, 1), try p128.ensureSlot(0, 5, 65_536));
    try std.testing.expectEqual(@as(u32, 2), try p128.ensureSlot(0, 5, 131_071));
    try std.testing.expectEqual(@as(usize, 4096), KvConvPager.logicalBlockIndex(5, 65_536));
    try std.testing.expectEqual(@as(usize, 8191), KvConvPager.logicalBlockIndex(5, 131_071));
    try std.testing.expectEqual(@as(usize, 0), KvConvPager.logicalBlockIndex(0, 131_071 - 1024 + 16));
    try std.testing.expectEqual(@as(usize, 1), KvConvPager.logicalBlockIndex(0, 131_072 - 1024 + 16));

    // Verify 1M = 1,048,576 tokens metadata & block capacity budget (TP=2/4 target)
    const ctx_1m: usize = 1_048_576;
    const blks_1m: usize = ctx_1m / BLOCK_SIZE; // 65,536
    var p1m = try KvConvPager.init(std.testing.allocator, null, null, .int8_per32, 1, blks_1m, ctx_1m);
    defer p1m.deinit();

    try std.testing.expectEqual(@as(usize, 65_536), p1m.maxLogicalBlocksForVisit(5));
    try std.testing.expectEqual(@as(usize, 64), p1m.freeBlocksRemaining(0));
    try std.testing.expectEqual(@as(usize, 65_536), p1m.freeBlocksRemaining(5));
    try std.testing.expectEqual(@as(u32, 0), try p1m.ensureSlot(0, 5, 1_048_575));
}

test "kv_conv_pager shared prefix refcounts" {
    const prefix_len: usize = 131_072; // 128K -> 8192 blocks
    const tail_tokens: usize = 32; // +2 private blocks per seq
    const blocks_per_visit: usize = 8192 + 4 * 4;
    var pager = try KvConvPager.init(std.testing.allocator, null, null, .int8_per32, 4, blocks_per_visit, prefix_len + tail_tokens);
    defer pager.deinit();

    // Seq 0 allocates the 128K prefix across all full-attention visits, then shares it with seqs 1..3.
    var pos: usize = 0;
    while (pos < prefix_len) : (pos += BLOCK_SIZE) {
        for (0..NUM_VISITS) |v| {
            if (!VISIT_TABLE[v].is_sliding) {
                _ = try pager.ensureSlot(0, v, pos);
            }
        }
    }
    try pager.sharePrefixBlocks(0, 1, prefix_len);
    try pager.sharePrefixBlocks(0, 2, prefix_len);
    try pager.sharePrefixBlocks(0, 3, prefix_len);

    // Each sequence allocates a private tail past the shared prefix.
    for (0..4) |s| {
        for (0..tail_tokens) |t| {
            _ = try pager.ensureSlot(s, 5, prefix_len + t);
        }
    }
    // 8192 shared + 4 * 2 private = 8200 blocks used.
    try std.testing.expectEqual(@as(usize, blocks_per_visit - 8200), pager.freeBlocksRemaining(5));

    // Freeing seqs 1..3 returns their 2*3=6 private blocks while keeping all 8192 shared blocks intact.
    pager.freeSequence(1);
    pager.freeSequence(2);
    pager.freeSequence(3);
    try std.testing.expectEqual(@as(usize, blocks_per_visit - 8194), pager.freeBlocksRemaining(5));

    // Freeing seq 0 drops shared refcounts to 0 and restores the full pool.
    pager.freeSequence(0);
    try std.testing.expectEqual(@as(usize, blocks_per_visit), pager.freeBlocksRemaining(5));
}

test "KvConvPager dirty-slot tracking records exact mutated logical block spans" {
    var pager = try KvConvPager.init(std.testing.allocator, null, null, .int8_per32, 3, 64, 512);
    defer pager.deinit();

    // Clean at init
    try std.testing.expectEqual(@as(u32, 32), pager.kv.dirty_min[5][0]);
    try std.testing.expectEqual(@as(u32, 0), pager.kv.dirty_max[5][0]);

    // Allocate blocks 1 and 2 on seq 0 (pos 16 and 32)
    _ = try pager.ensureSlot(0, 5, 16);
    _ = try pager.ensureSlot(0, 5, 32);
    try std.testing.expectEqual(@as(u32, 1), pager.kv.dirty_min[5][0]);
    try std.testing.expectEqual(@as(u32, 3), pager.kv.dirty_max[5][0]);
    try std.testing.expectEqual(@as(u32, 32), pager.kv.dirty_min[5][1]);
    try std.testing.expectEqual(@as(u32, 0), pager.kv.dirty_max[5][1]);

    // Share 1 block (needs block 0 on all full-attention visits first) -> marks seq 1 lb=0
    try pager.ensureRangeAllVisits(0, 0, BLOCK_SIZE);
    try pager.sharePrefixBlocks(0, 1, BLOCK_SIZE);
    try std.testing.expectEqual(@as(u32, 0), pager.kv.dirty_min[5][1]);
    try std.testing.expectEqual(@as(u32, 1), pager.kv.dirty_max[5][1]);

    // Reset dirty markers manually, then verify truncateSequence marks only truncated span [1..3)
    pager.kv.dirty_min[5][0] = 32;
    pager.kv.dirty_max[5][0] = 0;
    pager.truncateSequence(0, BLOCK_SIZE);
    try std.testing.expectEqual(@as(u32, 1), pager.kv.dirty_min[5][0]);
    try std.testing.expectEqual(@as(u32, 3), pager.kv.dirty_max[5][0]);

    // freeSequence on seq 0 clears lb=0 and marks [0..1) when reset
    pager.kv.dirty_min[5][0] = 32;
    pager.kv.dirty_max[5][0] = 0;
    pager.freeSequence(0);
    try std.testing.expectEqual(@as(u32, 0), pager.kv.dirty_min[5][0]);
    try std.testing.expectEqual(@as(u32, 1), pager.kv.dirty_max[5][0]);
}
