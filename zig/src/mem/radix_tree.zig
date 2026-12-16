const std = @import("std");
const hal = @import("../hal/hal.zig");
const vpage = @import("vpage.zig");
const KvPagerMod = @import("kv_pager.zig");
const KvOffloadMod = @import("kv_offload.zig");

pub const BLOCK_SIZE: usize = KvPagerMod.BLOCK_SIZE; // 16 tokens
pub const MAX_TRACKED_LAYERS: usize = 64;

pub const RadixNode = struct {
    id: u32,
    parent: ?u32,
    tokens: [BLOCK_SIZE]u32,
    block_hash: u64,
    child_count: u32,
    vram_child_count: u32 = 0,
    last_used_tick: u64,
    pinned_snapshot_slot: ?u32,
    tier: vpage.Tier = .vram,
    offload_slot: u32 = vpage.NONE,
    protected: bool = false,
    hit_count: u32 = 1,
    depth: u16 = 0,
    alive: bool,
    slru_seg: vpage.SlruSeg = .none,
    slru_prev: u32 = vpage.NONE,
    slru_next: u32 = vpage.NONE,
    frontier_seg: vpage.SlruSeg = .none,
    frontier_prev: u32 = vpage.NONE,
    frontier_next: u32 = vpage.NONE,
    gen: u32 = 0,
};

pub const MatchResult = struct {
    matched_tokens: usize,
    matched_blocks: usize,
    last_node_id: ?u32,
    snapshot_slot: ?u32,
    snapshot_tokens: usize,
    vram_snapshot_blocks: usize = 0,
};

/// Block-granular Radix Prefix Hash Tree over runtime-configured full-attention layers of `KvPager`.
/// Guarantees zero hash-collision false hits via exact `[16]u32` block comparison.
pub const RadixTree = struct {
    allocator: std.mem.Allocator,
    tracked_buf: [MAX_TRACKED_LAYERS]usize,
    tracked_len: usize,
    nodes: std.ArrayList(RadixNode),
    free_node_ids: std.ArrayList(u32),
    phys_blocks_pool: std.ArrayList(u32),
    // Map (parent_or_max, block_hash) -> candidate node IDs (chain on rare hash collision)
    edge_head: std.AutoHashMap(u64, u32),
    edge_next: std.ArrayList(?u32),
    tick: u64,
    cached_blocks: usize,
    offloaded_ram_blocks: usize = 0,
    offloaded_disk_blocks: usize = 0,
    protected_vram_count: usize = 0,
    protected_vram_pct: u8 = 75,
    prob_head: u32 = vpage.NONE,
    prob_tail: u32 = vpage.NONE,
    prob_len: usize = 0,
    prot_head: u32 = vpage.NONE,
    prot_tail: u32 = vpage.NONE,
    prot_len: usize = 0,
    f_prob_head: u32 = vpage.NONE,
    f_prob_tail: u32 = vpage.NONE,
    f_prob_len: usize = 0,
    f_prot_head: u32 = vpage.NONE,
    f_prot_tail: u32 = vpage.NONE,
    f_prot_len: usize = 0,

    pub fn initWithLayers(allocator: std.mem.Allocator, layers: []const usize) RadixTree {
        std.debug.assert(layers.len > 0 and layers.len <= MAX_TRACKED_LAYERS);
        var buf: [MAX_TRACKED_LAYERS]usize = @splat(0);
        @memcpy(buf[0..layers.len], layers);
        return .{
            .allocator = allocator,
            .tracked_buf = buf,
            .tracked_len = layers.len,
            .nodes = std.ArrayList(RadixNode).empty,
            .free_node_ids = std.ArrayList(u32).empty,
            .phys_blocks_pool = std.ArrayList(u32).empty,
            .edge_head = std.AutoHashMap(u64, u32).init(allocator),
            .edge_next = std.ArrayList(?u32).empty,
            .tick = 1,
            .cached_blocks = 0,
        };
    }

    pub fn trackedLayers(self: *const RadixTree) []const usize {
        return self.tracked_buf[0..self.tracked_len];
    }

    fn nodePhysBlocks(self: *const RadixTree, nid: u32) []const u32 {
        const start = @as(usize, nid) * self.tracked_len;
        return self.phys_blocks_pool.items[start .. start + self.tracked_len];
    }

    fn nodePhysBlocksMut(self: *RadixTree, nid: u32) []u32 {
        const start = @as(usize, nid) * self.tracked_len;
        return self.phys_blocks_pool.items[start .. start + self.tracked_len];
    }

    pub fn deinit(self: *RadixTree) void {
        self.edge_head.deinit();
        self.edge_next.deinit(self.allocator);
        self.phys_blocks_pool.deinit(self.allocator);
        self.free_node_ids.deinit(self.allocator);
        self.nodes.deinit(self.allocator);
    }

    fn hashBlock(block_tokens: *const [BLOCK_SIZE]u32) u64 {
        var h: u64 = 0x9e37_79b9_7f4a_7c15;
        for (block_tokens) |tok| {
            h ^= @as(u64, tok) +% 0x517c_c1b7_2722_0a95;
            h *%= 0xbf58_476d_1ce4_e5b9;
            h ^= h >> 31;
        }
        return h;
    }

    fn edgeKey(parent: ?u32, blk_hash: u64) u64 {
        const p: u64 = if (parent) |pid| @as(u64, pid) + 1 else 0;
        return (p *% 0x9e37_79b9_7f4a_7c15) ^ blk_hash;
    }

    fn unlinkEdge(self: *RadixTree, parent: ?u32, blk_hash: u64, nid: u32) void {
        const ek = edgeKey(parent, blk_hash);
        var prev: ?u32 = null;
        var cur: ?u32 = self.edge_head.get(ek);
        while (cur) |cid| {
            const next = self.edge_next.items[cid];
            if (cid == nid) {
                if (prev) |p| {
                    self.edge_next.items[p] = next;
                } else if (next) |nx| {
                    if (self.edge_head.getPtr(ek)) |hp| hp.* = nx;
                } else {
                    _ = self.edge_head.remove(ek);
                }
                self.edge_next.items[cid] = null;
                return;
            }
            prev = cid;
            cur = next;
        }
    }

    fn findChild(self: *const RadixTree, parent: ?u32, blk: *const [BLOCK_SIZE]u32, blk_hash: u64) ?u32 {
        const ek = edgeKey(parent, blk_hash);
        var cur: ?u32 = self.edge_head.get(ek);
        while (cur) |nid| {
            const node = &self.nodes.items[nid];
            if (node.alive and node.parent == parent and node.block_hash == blk_hash and std.mem.eql(u32, &node.tokens, blk)) {
                return nid;
            }
            cur = self.edge_next.items[nid];
        }
        return null;
    }

    fn releasePagerSlot(pager: *KvPagerMod.KvPager, fv: usize, pb: u32) void {
        if (pb == KvPagerMod.TAP_NONE) return;
        if (pager.ref_counts[fv][pb] > 0) pager.ref_counts[fv][pb] -= 1;
        if (pager.ref_counts[fv][pb] == 0) {
            const fc = pager.free_counts[fv];
            pager.free_stacks[fv][fc] = pb;
            pager.free_counts[fv] = fc + 1;
        }
    }

    fn bindVramNodeToSeq(
        pager: *KvPagerMod.KvPager,
        layers: []const usize,
        seq_idx: usize,
        lb: usize,
        pblocks: []const u32,
    ) !void {
        for (layers, 0..) |fv, fi| {
            const max_l = pager.maxLogicalBlocksForLayer(fv);
            if (lb >= max_l) return error.OutOfMemory;
            const tbl_idx = seq_idx * max_l + lb;
            const cur = pager.host_tables[fv][tbl_idx];
            const phys = pblocks[fi];
            std.debug.assert(phys != KvPagerMod.TAP_NONE);
            if (cur != phys) {
                releasePagerSlot(pager, fv, cur);
                pager.host_tables[fv][tbl_idx] = phys;
                pager.ref_counts[fv][phys] += 1;
                pager.markDirty(fv, seq_idx, lb);
            }
        }
    }

    fn unbindSeqBlock(pager: *KvPagerMod.KvPager, layers: []const usize, seq_idx: usize, lb: usize) void {
        for (layers) |fv| {
            const max_l = pager.maxLogicalBlocksForLayer(fv);
            if (lb >= max_l) continue;
            const tbl_idx = seq_idx * max_l + lb;
            const cur = pager.host_tables[fv][tbl_idx];
            if (cur != KvPagerMod.TAP_NONE) {
                releasePagerSlot(pager, fv, cur);
                pager.host_tables[fv][tbl_idx] = KvPagerMod.TAP_NONE;
                pager.markDirty(fv, seq_idx, lb);
            }
        }
    }

    fn isColderCandidate(cand: RadixNode, best: RadixNode) bool {
        if (cand.protected != best.protected) return !cand.protected;
        if (cand.last_used_tick != best.last_used_tick) return cand.last_used_tick < best.last_used_tick;
        const cand_leaf = (cand.child_count == 0);
        const best_leaf = (best.child_count == 0);
        if (cand_leaf != best_leaf) return cand_leaf;
        if (cand.depth != best.depth) return cand.depth > best.depth;
        return cand.hit_count < best.hit_count;
    }

    const ListKind = enum { slru, frontier };

    fn listSlot(self: *RadixTree, comptime kind: ListKind, seg: vpage.SlruSeg) struct {
        head: *u32,
        tail: *u32,
        len: *usize,
    } {
        return switch (kind) {
            .slru => switch (seg) {
                .probationary => .{ .head = &self.prob_head, .tail = &self.prob_tail, .len = &self.prob_len },
                .protected => .{ .head = &self.prot_head, .tail = &self.prot_tail, .len = &self.prot_len },
                .none => unreachable,
            },
            .frontier => switch (seg) {
                .probationary => .{ .head = &self.f_prob_head, .tail = &self.f_prob_tail, .len = &self.f_prob_len },
                .protected => .{ .head = &self.f_prot_head, .tail = &self.f_prot_tail, .len = &self.f_prot_len },
                .none => unreachable,
            },
        };
    }

    fn listUnlink(self: *RadixTree, comptime kind: ListKind, nid: u32) void {
        const node = &self.nodes.items[nid];
        const seg = if (kind == .slru) node.slru_seg else node.frontier_seg;
        if (seg == .none) return;
        const slot = self.listSlot(kind, seg);
        const prev = if (kind == .slru) node.slru_prev else node.frontier_prev;
        const next = if (kind == .slru) node.slru_next else node.frontier_next;

        if (prev != vpage.NONE) {
            if (kind == .slru) {
                self.nodes.items[prev].slru_next = next;
            } else {
                self.nodes.items[prev].frontier_next = next;
            }
        } else {
            slot.head.* = next;
        }
        if (next != vpage.NONE) {
            if (kind == .slru) {
                self.nodes.items[next].slru_prev = prev;
            } else {
                self.nodes.items[next].frontier_prev = prev;
            }
        } else {
            slot.tail.* = prev;
        }
        if (kind == .slru) {
            node.slru_prev = vpage.NONE;
            node.slru_next = vpage.NONE;
            node.slru_seg = .none;
        } else {
            node.frontier_prev = vpage.NONE;
            node.frontier_next = vpage.NONE;
            node.frontier_seg = .none;
        }
        slot.len.* -= 1;
    }

    fn listInsertHead(self: *RadixTree, comptime kind: ListKind, nid: u32, seg: vpage.SlruSeg) void {
        std.debug.assert(seg != .none);
        const node = &self.nodes.items[nid];
        const slot = self.listSlot(kind, seg);
        const old_head = slot.head.*;
        if (kind == .slru) {
            std.debug.assert(node.slru_seg == .none);
            node.slru_seg = seg;
            node.slru_prev = vpage.NONE;
            node.slru_next = old_head;
        } else {
            std.debug.assert(node.frontier_seg == .none);
            node.frontier_seg = seg;
            node.frontier_prev = vpage.NONE;
            node.frontier_next = old_head;
        }
        if (old_head != vpage.NONE) {
            if (kind == .slru) {
                self.nodes.items[old_head].slru_prev = nid;
            } else {
                self.nodes.items[old_head].frontier_prev = nid;
            }
        } else {
            slot.tail.* = nid;
        }
        slot.head.* = nid;
        slot.len.* += 1;
    }

    fn syncNodeLists(self: *RadixTree, nid: u32) void {
        const node = &self.nodes.items[nid];
        const want_slru = node.alive and node.tier == .vram and node.child_count == 0;
        const want_frontier = node.alive and node.tier == .vram and node.child_count > 0 and node.vram_child_count == 0;
        const seg: vpage.SlruSeg = if (node.protected) .protected else .probationary;

        if (!want_slru and node.slru_seg != .none) self.listUnlink(.slru, nid);
        if (!want_frontier and node.frontier_seg != .none) self.listUnlink(.frontier, nid);

        if (want_slru) {
            if (node.slru_seg != seg) {
                if (node.slru_seg != .none) self.listUnlink(.slru, nid);
                self.listInsertHead(.slru, nid, seg);
            }
        } else if (want_frontier) {
            if (node.frontier_seg != seg) {
                if (node.frontier_seg != .none) self.listUnlink(.frontier, nid);
                self.listInsertHead(.frontier, nid, seg);
            }
        }
    }

    fn enforceProtectedVramCap(self: *RadixTree, exclude_nid: ?u32) void {
        const vram_nodes = self.cached_blocks -| (self.offloaded_ram_blocks + self.offloaded_disk_blocks);
        const cap = @max(@as(usize, 1), (vram_nodes * self.protected_vram_pct) / 100);
        while (self.protected_vram_count > cap) {
            var victim: ?u32 = null;
            var cur = self.prot_tail;
            while (cur != vpage.NONE) {
                if (exclude_nid == null or exclude_nid.? != cur) {
                    victim = cur;
                    break;
                }
                cur = self.nodes.items[cur].slru_prev;
            }
            if (victim == null) {
                cur = self.f_prot_tail;
                while (cur != vpage.NONE) {
                    if (exclude_nid == null or exclude_nid.? != cur) {
                        victim = cur;
                        break;
                    }
                    cur = self.nodes.items[cur].frontier_prev;
                }
            }
            const v_id = victim orelse break;
            self.nodes.items[v_id].protected = false;
            self.protected_vram_count -= 1;
            self.syncNodeLists(v_id);
        }
    }

    fn touchNode(self: *RadixTree, nid: u32) void {
        const node = &self.nodes.items[nid];
        node.last_used_tick = self.tick;
        node.hit_count = node.hit_count +| 1;
        node.gen +%= 1;
        if (!node.protected and node.hit_count >= 2) {
            node.protected = true;
            if (node.tier == .vram) {
                self.protected_vram_count += 1;
                self.enforceProtectedVramCap(nid);
            }
        }
        const refreshed = &self.nodes.items[nid];
        if (refreshed.alive and refreshed.tier == .vram) {
            const seg: vpage.SlruSeg = if (refreshed.protected) .protected else .probationary;
            if (refreshed.child_count == 0) {
                const head = if (seg == .protected) self.prot_head else self.prob_head;
                if (refreshed.slru_seg != seg or head != nid) {
                    if (refreshed.slru_seg != .none) self.listUnlink(.slru, nid);
                    self.listInsertHead(.slru, nid, seg);
                }
            } else if (refreshed.vram_child_count == 0) {
                const head = if (seg == .protected) self.f_prot_head else self.f_prob_head;
                if (refreshed.frontier_seg != seg or head != nid) {
                    if (refreshed.frontier_seg != .none) self.listUnlink(.frontier, nid);
                    self.listInsertHead(.frontier, nid, seg);
                }
            }
        }
    }

    /// Finds the longest block-aligned cached prefix of `tokens`, updating LRU/SLRU metadata.
    pub fn matchPrefix(self: *RadixTree, tokens: []const u32) MatchResult {
        const n_full_blks = tokens.len / BLOCK_SIZE;
        var parent: ?u32 = null;
        var matched: usize = 0;
        var last_nid: ?u32 = null;
        var snap_slot: ?u32 = null;
        var snap_tokens: usize = 0;
        var vram_contiguous: bool = true;
        var vram_blks: usize = 0;
        var vram_snap_blocks: usize = 0;

        self.tick += 1;
        for (0..n_full_blks) |lb| {
            const blk_ptr: *const [BLOCK_SIZE]u32 = @ptrCast(tokens[lb * BLOCK_SIZE ..][0..BLOCK_SIZE].ptr);
            const h = hashBlock(blk_ptr);
            const nid = self.findChild(parent, blk_ptr, h) orelse break;
            self.touchNode(nid);
            parent = nid;
            last_nid = nid;
            matched += 1;
            if (vram_contiguous and self.nodes.items[nid].tier == .vram) {
                vram_blks += 1;
            } else {
                vram_contiguous = false;
            }
            if (self.nodes.items[nid].pinned_snapshot_slot) |ss| {
                snap_slot = ss;
                snap_tokens = matched * BLOCK_SIZE;
                vram_snap_blocks = vram_blks;
            }
        }
        return .{
            .matched_tokens = matched * BLOCK_SIZE,
            .matched_blocks = matched,
            .last_node_id = last_nid,
            .snapshot_slot = snap_slot,
            .snapshot_tokens = snap_tokens,
            .vram_snapshot_blocks = vram_snap_blocks,
        };
    }

    /// Binds matched VRAM RadixTree physical blocks into `pager` for `seq_idx`,
    /// stopping before any offloaded (.ram/.disk) node when called without an offload store.
    pub fn bindPrefixToSeq(
        self: *RadixTree,
        pager: *KvPagerMod.KvPager,
        seq_idx: usize,
        tokens: []const u32,
    ) !MatchResult {
        const layers = self.trackedLayers();
        const n_full_blks = tokens.len / BLOCK_SIZE;
        self.tick += 1;
        var parent: ?u32 = null;
        var bound: usize = 0;
        var last_nid: ?u32 = null;
        var snap_slot: ?u32 = null;
        var snap_tokens: usize = 0;

        for (0..n_full_blks) |lb| {
            const blk_ptr: *const [BLOCK_SIZE]u32 = @ptrCast(tokens[lb * BLOCK_SIZE ..][0..BLOCK_SIZE].ptr);
            const h = hashBlock(blk_ptr);
            const nid = self.findChild(parent, blk_ptr, h) orelse break;
            if (self.nodes.items[nid].tier != .vram) break;
            self.touchNode(nid);
            try bindVramNodeToSeq(pager, layers, seq_idx, lb, self.nodePhysBlocks(nid));
            parent = nid;
            last_nid = nid;
            bound += 1;
            if (self.nodes.items[nid].pinned_snapshot_slot) |ss| {
                snap_slot = ss;
                snap_tokens = bound * BLOCK_SIZE;
            }
        }
        return .{
            .matched_tokens = bound * BLOCK_SIZE,
            .matched_blocks = bound,
            .last_node_id = last_nid,
            .snapshot_slot = snap_slot,
            .snapshot_tokens = snap_tokens,
        };
    }

    /// Binds matched RadixTree blocks into `pager` for `seq_idx`, promoting any `.ram`/`.disk`
    /// blocks back into VRAM via `store_opt` (with zero-CPU-wait hardware barrier on `q_compute`).
    pub fn bindPrefixWithOffload(
        self: *RadixTree,
        pager: *KvPagerMod.KvPager,
        store_opt: ?*KvOffloadMod.KvOffloadStore,
        q_compute: ?hal.QueueHandle,
        seq_idx: usize,
        tokens: []const u32,
        max_blocks_opt: ?usize,
    ) !MatchResult {
        const store = store_opt orelse return self.bindPrefixToSeq(pager, seq_idx, tokens);
        const raw_limit = tokens.len / BLOCK_SIZE;
        const limit = if (max_blocks_opt) |mb| @min(raw_limit, mb) else raw_limit;
        if (limit == 0) return .{
            .matched_tokens = 0,
            .matched_blocks = 0,
            .last_node_id = null,
            .snapshot_slot = null,
            .snapshot_tokens = 0,
        };

        var matched_nids = std.ArrayList(u32).empty;
        defer matched_nids.deinit(self.allocator);
        self.tick += 1;
        var parent: ?u32 = null;
        for (0..limit) |lb| {
            const blk_ptr: *const [BLOCK_SIZE]u32 = @ptrCast(tokens[lb * BLOCK_SIZE ..][0..BLOCK_SIZE].ptr);
            const h = hashBlock(blk_ptr);
            const nid = self.findChild(parent, blk_ptr, h) orelse break;
            self.touchNode(nid);
            try matched_nids.append(self.allocator, nid);
            parent = nid;
        }
        if (matched_nids.items.len == 0) return .{
            .matched_tokens = 0,
            .matched_blocks = 0,
            .last_node_id = null,
            .snapshot_slot = null,
            .snapshot_tokens = 0,
        };

        const layers = self.trackedLayers();
        // Pass 1: Bind all already-resident VRAM nodes first so ref_counts protect them from eviction/demotion.
        var non_vram_count: usize = 0;
        for (matched_nids.items, 0..) |nid, lb| {
            for (layers) |fv| {
                if (lb >= pager.maxLogicalBlocksForLayer(fv)) return error.OutOfMemory;
            }
            if (self.nodes.items[nid].tier == .vram) {
                try bindVramNodeToSeq(pager, layers, seq_idx, lb, self.nodePhysBlocks(nid));
            } else {
                non_vram_count += 1;
            }
        }

        // Upfront free-block check: compute max shortfall across layers and demote once in a batch.
        if (non_vram_count > 0) {
            var max_shortfall: usize = 0;
            for (layers) |fv| {
                max_shortfall = @max(max_shortfall, non_vram_count -| pager.freeBlocksRemaining(fv));
            }
            if (max_shortfall > 0) {
                _ = try self.demoteLruToOffload(pager, store, max_shortfall);
                var still_shortfall: usize = 0;
                for (layers) |fv| {
                    still_shortfall = @max(still_shortfall, non_vram_count -| pager.freeBlocksRemaining(fv));
                }
                if (still_shortfall > 0) {
                    _ = self.evictLruWithSnapsEx(pager, store, still_shortfall, null, null, false);
                }
            }
        }

        // Pass 2: Stage .disk -> .ram and async H2D .ram -> .vram for non-resident nodes.
        var promoted_ram_slots = std.ArrayList(u32).empty;
        defer promoted_ram_slots.deinit(self.allocator);
        var bound_count: usize = matched_nids.items.len;

        for (matched_nids.items, 0..) |nid, lb| {
            if (self.nodes.items[nid].tier == .vram) continue;

            // Verify at least 1 free physical VRAM block on every tracked layer.
            var out_of_vram = false;
            for (layers) |fv| {
                const max_l = pager.maxLogicalBlocksForLayer(fv);
                if (pager.host_tables[fv][seq_idx * max_l + lb] == KvPagerMod.TAP_NONE and pager.freeBlocksRemaining(fv) == 0) {
                    out_of_vram = true;
                    break;
                }
            }
            if (out_of_vram) {
                bound_count = lb;
                for (lb..matched_nids.items.len) |rb| {
                    unbindSeqBlock(pager, layers, seq_idx, rb);
                }
                break;
            }

            if (self.nodes.items[nid].tier == .disk) {
                if (store.freeRamSlots() == 0 and promoted_ram_slots.items.len > 0) {
                    try store.finishPromoteBatch(q_compute, promoted_ram_slots.items);
                    promoted_ram_slots.clearRetainingCapacity();
                    try store.drainAll();
                }
                if (store.freeRamSlots() == 0) {
                    store.pollCompletions();
                    if (store.freeRamSlots() == 0 and store.hasPendingBatches()) {
                        try store.drainAll();
                    }
                    if (store.freeRamSlots() == 0) {
                        if (!try self.spillColdestRamNodeToDisk(store, matched_nids.items[lb..])) {
                            bound_count = lb;
                            for (lb..matched_nids.items.len) |rb| {
                                unbindSeqBlock(pager, layers, seq_idx, rb);
                            }
                            break;
                        }
                    }
                }
                var min_free_vram: usize = std.math.maxInt(usize);
                for (layers) |fv| {
                    min_free_vram = @min(min_free_vram, pager.freeBlocksRemaining(fv));
                }
                const batch_cap = @min(KvOffloadMod.DISK_WAVE_QD, @min(min_free_vram, store.freeRamSlots()));
                if (batch_cap >= 2) {
                    var d_buf: [KvOffloadMod.DISK_WAVE_QD]u32 = undefined;
                    var r_buf: [KvOffloadMod.DISK_WAVE_QD]u32 = undefined;
                    var n_buf: [KvOffloadMod.DISK_WAVE_QD]u32 = undefined;
                    var b_cnt: usize = 0;
                    for (matched_nids.items[lb..]) |cand_nid| {
                        if (self.nodes.items[cand_nid].tier != .disk) break;
                        d_buf[b_cnt] = self.nodes.items[cand_nid].offload_slot;
                        n_buf[b_cnt] = cand_nid;
                        b_cnt += 1;
                        if (b_cnt == batch_cap) break;
                    }
                    if (b_cnt >= 2) {
                        try store.stageDiskSlotsToRam(d_buf[0..b_cnt], r_buf[0..b_cnt]);
                        for (n_buf[0..b_cnt], 0..) |bnid, bi| {
                            self.nodes.items[bnid].tier = .ram;
                            self.nodes.items[bnid].offload_slot = r_buf[bi];
                            if (self.offloaded_disk_blocks > 0) self.offloaded_disk_blocks -= 1;
                            self.offloaded_ram_blocks += 1;
                        }
                    } else {
                        const dslot = self.nodes.items[nid].offload_slot;
                        const rslot = try store.stageDiskToRam(dslot);
                        self.nodes.items[nid].tier = .ram;
                        self.nodes.items[nid].offload_slot = rslot;
                        if (self.offloaded_disk_blocks > 0) self.offloaded_disk_blocks -= 1;
                        self.offloaded_ram_blocks += 1;
                    }
                } else {
                    const dslot = self.nodes.items[nid].offload_slot;
                    const rslot = try store.stageDiskToRam(dslot);
                    self.nodes.items[nid].tier = .ram;
                    self.nodes.items[nid].offload_slot = rslot;
                    if (self.offloaded_disk_blocks > 0) self.offloaded_disk_blocks -= 1;
                    self.offloaded_ram_blocks += 1;
                }
            }

            const pblocks = self.nodePhysBlocksMut(nid);
            for (layers, 0..) |fv, fi| {
                const max_l = pager.maxLogicalBlocksForLayer(fv);
                const tbl_idx = seq_idx * max_l + lb;
                const cur = pager.host_tables[fv][tbl_idx];
                if (cur != KvPagerMod.TAP_NONE) {
                    releasePagerSlot(pager, fv, cur);
                    pager.host_tables[fv][tbl_idx] = KvPagerMod.TAP_NONE;
                }
                const fc = pager.free_counts[fv];
                std.debug.assert(fc > 0);
                const pb = pager.free_stacks[fv][fc - 1];
                pager.free_counts[fv] = fc - 1;
                pblocks[fi] = pb;
                pager.host_tables[fv][tbl_idx] = pb;
                pager.ref_counts[fv][pb] = 2;
                pager.markDirty(fv, seq_idx, lb);
            }

            const rslot = self.nodes.items[nid].offload_slot;
            try store.enqueuePromoteBlockSet(pager, layers, pblocks, rslot);
            try promoted_ram_slots.append(self.allocator, rslot);
            self.nodes.items[nid].tier = .vram;
            self.nodes.items[nid].offload_slot = vpage.NONE;
            self.nodes.items[nid].gen +%= 1;
            if (self.offloaded_ram_blocks > 0) self.offloaded_ram_blocks -= 1;
            if (self.nodes.items[nid].parent) |pid| {
                self.nodes.items[pid].vram_child_count += 1;
                self.syncNodeLists(pid);
            }
            if (self.nodes.items[nid].protected) {
                self.protected_vram_count += 1;
                self.enforceProtectedVramCap(nid);
            }
            self.syncNodeLists(nid);
        }

        try store.finishPromoteBatch(q_compute, promoted_ram_slots.items);

        var last_nid: ?u32 = null;
        var snap_slot: ?u32 = null;
        var snap_tokens: usize = 0;
        for (matched_nids.items[0..bound_count], 0..) |nid, lb| {
            last_nid = nid;
            if (self.nodes.items[nid].pinned_snapshot_slot) |ss| {
                snap_slot = ss;
                snap_tokens = (lb + 1) * BLOCK_SIZE;
            }
        }
        return .{
            .matched_tokens = bound_count * BLOCK_SIZE,
            .matched_blocks = bound_count,
            .last_node_id = last_nid,
            .snapshot_slot = snap_slot,
            .snapshot_tokens = snap_tokens,
        };
    }

    fn containsNid(nids: []const u32, target: u32) bool {
        for (nids) |nid| {
            if (nid == target) return true;
        }
        return false;
    }

    fn spillColdestRamNodeToDisk(self: *RadixTree, store: *KvOffloadMod.KvOffloadStore, exclude_nids: []const u32) !bool {
        if (!store.hasDisk()) return false;
        var best_id: ?u32 = null;
        for (self.nodes.items, 0..) |n, idx| {
            const nid: u32 = @intCast(idx);
            if (!n.alive or n.tier != .ram or n.offload_slot == vpage.NONE) continue;
            if (containsNid(exclude_nids, nid)) continue;
            if (best_id == null or isColderCandidate(n, self.nodes.items[best_id.?])) {
                best_id = nid;
            }
        }
        if (best_id == null and exclude_nids.len > 0) {
            for (self.nodes.items, 0..) |n, idx| {
                const nid: u32 = @intCast(idx);
                if (!n.alive or n.tier != .ram or n.offload_slot == vpage.NONE) continue;
                if (best_id == null or isColderCandidate(n, self.nodes.items[best_id.?])) {
                    best_id = nid;
                }
            }
        }
        const nid = best_id orelse return false;
        const dslot = try store.spillRamToDisk(self.nodes.items[nid].offload_slot);
        self.nodes.items[nid].tier = .disk;
        self.nodes.items[nid].offload_slot = dslot;
        if (self.offloaded_ram_blocks > 0) self.offloaded_ram_blocks -= 1;
        self.offloaded_disk_blocks += 1;
        return true;
    }

    fn nodeCanDemote(self: *const RadixTree, pager: *const KvPagerMod.KvPager, nid: u32) bool {
        const node = &self.nodes.items[nid];
        if (!node.alive or node.tier != .vram) return false;
        const pblocks = self.nodePhysBlocks(nid);
        for (self.trackedLayers(), 0..) |fv, fi| {
            const pb = pblocks[fi];
            if (pb == KvPagerMod.TAP_NONE or pager.ref_counts[fv][pb] > 1) return false;
        }
        return true;
    }

    fn findTailDemoteCandidate(self: *const RadixTree, pager: *const KvPagerMod.KvPager) ?u32 {
        const starts = [_]struct { tail: u32, kind: ListKind }{
            .{ .tail = self.prob_tail, .kind = .slru },
            .{ .tail = self.f_prob_tail, .kind = .frontier },
            .{ .tail = self.prot_tail, .kind = .slru },
            .{ .tail = self.f_prot_tail, .kind = .frontier },
        };
        for (starts) |st| {
            var cur = st.tail;
            while (cur != vpage.NONE) {
                if (self.nodeCanDemote(pager, cur)) return cur;
                cur = if (st.kind == .slru) self.nodes.items[cur].slru_prev else self.nodes.items[cur].frontier_prev;
            }
        }
        return null;
    }

    /// Demotes coldest unpinned VRAM RadixTree nodes to `store` via O(1) SLRU tail pops
    /// (probationary leaves -> probationary frontier -> protected leaves -> protected frontier),
    /// freeing VRAM blocks.
    pub fn demoteLruToOffload(
        self: *RadixTree,
        pager: *KvPagerMod.KvPager,
        store: *KvOffloadMod.KvOffloadStore,
        target_blocks: usize,
    ) !usize {
        if (target_blocks == 0) return 0;
        const layers = self.trackedLayers();
        var batch_rslots = std.ArrayList(u32).empty;
        defer batch_rslots.deinit(self.allocator);
        errdefer store.pending_demote_descs.clearRetainingCapacity();

        var demoted: usize = 0;
        while (demoted < target_blocks) {
            const dem_id = self.findTailDemoteCandidate(pager) orelse break;

            if (store.freeRamSlots() == 0) {
                if (batch_rslots.items.len > 0) {
                    try store.finishDemoteBatch(batch_rslots.items);
                    batch_rslots.clearRetainingCapacity();
                    try store.drainAll();
                }
                store.pollCompletions();
                if (store.freeRamSlots() == 0 and store.hasPendingBatches()) {
                    try store.drainAll();
                }
                if (store.freeRamSlots() == 0) {
                    if (!try self.spillColdestRamNodeToDisk(store, &.{})) break;
                }
            }

            const pblocks = self.nodePhysBlocksMut(dem_id);
            const rslot = try store.allocRamSlot();
            errdefer store.freeRamSlot(rslot);
            try store.enqueueDemoteBlockSet(pager, layers, pblocks, rslot);
            try batch_rslots.append(self.allocator, rslot);

            if (self.nodes.items[dem_id].protected and self.protected_vram_count > 0) {
                self.protected_vram_count -= 1;
            }
            self.nodes.items[dem_id].tier = .ram;
            self.nodes.items[dem_id].offload_slot = rslot;
            self.nodes.items[dem_id].gen +%= 1;
            self.syncNodeLists(dem_id);
            if (self.nodes.items[dem_id].parent) |pid| {
                if (self.nodes.items[pid].vram_child_count > 0) {
                    self.nodes.items[pid].vram_child_count -= 1;
                }
                self.syncNodeLists(pid);
            }
            self.offloaded_ram_blocks += 1;

            for (layers, 0..) |fv, fi| {
                releasePagerSlot(pager, fv, pblocks[fi]);
                pblocks[fi] = KvPagerMod.TAP_NONE;
            }
            demoted += 1;
        }
        if (batch_rslots.items.len > 0) {
            try store.finishDemoteBatch(batch_rslots.items);
        }
        if (demoted > 0) try store.drainAll();
        return demoted;
    }

    /// Inserts all complete 16-token blocks of `tokens` held by `seq_idx` in `pager` into the
    /// RadixTree, incrementing `pager.ref_counts` once per tree-held block.
    pub fn insertFromSeq(
        self: *RadixTree,
        pager: *KvPagerMod.KvPager,
        seq_idx: usize,
        tokens: []const u32,
        snapshot_slot: ?u32,
    ) !?u32 {
        const n_full_blks = tokens.len / BLOCK_SIZE;
        if (n_full_blks == 0) return null;

        const layers = self.trackedLayers();
        var phys_tmp: [MAX_TRACKED_LAYERS]u32 = undefined;
        self.tick += 1;
        var parent: ?u32 = null;
        for (0..n_full_blks) |lb| {
            const blk_ptr: *const [BLOCK_SIZE]u32 = @ptrCast(tokens[lb * BLOCK_SIZE ..][0..BLOCK_SIZE].ptr);
            const h = hashBlock(blk_ptr);
            if (self.findChild(parent, blk_ptr, h)) |existing| {
                self.touchNode(existing);
                // Reconcile duplicate physical blocks if an earlier orphaned copy differs from seq_idx.
                if (self.nodes.items[existing].tier == .vram) {
                    const dst_pblocks = self.nodePhysBlocksMut(existing);
                    var can_adopt = true;
                    var differs = false;
                    for (layers, 0..) |fv, fi| {
                        const max_l = pager.maxLogicalBlocksForLayer(fv);
                        if (lb >= max_l) {
                            can_adopt = false;
                            break;
                        }
                        const phys = pager.host_tables[fv][seq_idx * max_l + lb];
                        if (phys == KvPagerMod.TAP_NONE) {
                            can_adopt = false;
                            break;
                        }
                        phys_tmp[fi] = phys;
                        const old_pb = dst_pblocks[fi];
                        if (phys != old_pb) {
                            differs = true;
                            if (old_pb == KvPagerMod.TAP_NONE or pager.ref_counts[fv][old_pb] != 1) {
                                can_adopt = false;
                                break;
                            }
                        }
                    }
                    if (can_adopt and differs) {
                        for (layers, 0..) |fv, fi| {
                            const new_pb = phys_tmp[fi];
                            const old_pb = dst_pblocks[fi];
                            if (new_pb != old_pb) {
                                pager.ref_counts[fv][new_pb] += 1;
                                releasePagerSlot(pager, fv, old_pb);
                                dst_pblocks[fi] = new_pb;
                            }
                        }
                    }
                }
                if (lb + 1 == n_full_blks and snapshot_slot != null) {
                    self.nodes.items[existing].pinned_snapshot_slot = snapshot_slot;
                }
                parent = existing;
                continue;
            }

            for (layers, 0..) |fv, fi| {
                const max_l = pager.maxLogicalBlocksForLayer(fv);
                if (lb >= max_l) return error.OutOfMemory;
                const phys = pager.host_tables[fv][seq_idx * max_l + lb];
                if (phys == KvPagerMod.TAP_NONE) return error.UnallocatedBlock;
                phys_tmp[fi] = phys;
            }

            const depth: u16 = if (parent) |pid| self.nodes.items[pid].depth +| 1 else 0;
            const ek = edgeKey(parent, h);
            const prev_head = self.edge_head.get(ek);
            const new_id: u32 = if (self.free_node_ids.pop()) |recycled_id| blk_reuse: {
                const dst_pblocks = self.nodePhysBlocksMut(recycled_id);
                @memcpy(dst_pblocks, phys_tmp[0..self.tracked_len]);
                const next_gen = self.nodes.items[recycled_id].gen +% 1;
                self.nodes.items[recycled_id] = .{
                    .id = recycled_id,
                    .parent = parent,
                    .tokens = blk_ptr.*,
                    .block_hash = h,
                    .child_count = 0,
                    .last_used_tick = self.tick,
                    .pinned_snapshot_slot = if (lb + 1 == n_full_blks) snapshot_slot else null,
                    .depth = depth,
                    .alive = true,
                    .gen = next_gen,
                };
                self.edge_next.items[recycled_id] = prev_head;
                self.edge_head.put(ek, recycled_id) catch |err| {
                    self.nodes.items[recycled_id].alive = false;
                    self.nodes.items[recycled_id].parent = null;
                    self.edge_next.items[recycled_id] = null;
                    self.free_node_ids.append(self.allocator, recycled_id) catch {};
                    return err;
                };
                break :blk_reuse recycled_id;
            } else blk_new: {
                const nid: u32 = @intCast(self.nodes.items.len);
                try self.phys_blocks_pool.appendSlice(self.allocator, phys_tmp[0..self.tracked_len]);
                errdefer self.phys_blocks_pool.shrinkRetainingCapacity(@as(usize, nid) * self.tracked_len);
                try self.nodes.append(self.allocator, .{
                    .id = nid,
                    .parent = parent,
                    .tokens = blk_ptr.*,
                    .block_hash = h,
                    .child_count = 0,
                    .last_used_tick = self.tick,
                    .pinned_snapshot_slot = if (lb + 1 == n_full_blks) snapshot_slot else null,
                    .depth = depth,
                    .alive = true,
                });
                errdefer _ = self.nodes.pop();
                try self.edge_next.append(self.allocator, prev_head);
                errdefer _ = self.edge_next.pop();
                try self.edge_head.put(ek, nid);
                break :blk_new nid;
            };

            if (parent) |pid| {
                self.nodes.items[pid].child_count += 1;
                self.nodes.items[pid].vram_child_count += 1;
                self.syncNodeLists(pid);
            }
            self.syncNodeLists(new_id);
            for (layers, 0..) |fv, fi| {
                pager.ref_counts[fv][phys_tmp[fi]] += 1;
            }
            self.cached_blocks += 1;
            parent = new_id;
        }
        return parent;
    }

    fn nodeCanEvict(self: *const RadixTree, pager: *const KvPagerMod.KvPager, nid: u32, include_offloaded: bool) bool {
        const node = &self.nodes.items[nid];
        if (!node.alive or node.child_count != 0) return false;
        if (!include_offloaded and node.tier != .vram) return false;
        if (node.tier == .vram) {
            const pblocks = self.nodePhysBlocks(nid);
            // Evictable only when the RadixTree itself is the sole remaining holder (ref_count <= 1)
            for (self.trackedLayers(), 0..) |fv, fi| {
                const pb = pblocks[fi];
                if (pb != KvPagerMod.TAP_NONE and pager.ref_counts[fv][pb] > 1) return false;
            }
        }
        return true;
    }

    pub fn detachSnapshotSlot(self: *RadixTree, ss: u32) void {
        for (self.nodes.items) |*node| {
            if (node.alive) {
                if (node.pinned_snapshot_slot) |ps| {
                    if (ps == ss) node.pinned_snapshot_slot = null;
                }
            }
        }
    }

    fn findTailEvictCandidate(self: *const RadixTree, pager: *const KvPagerMod.KvPager, include_offloaded: bool) ?u32 {
        const tails = [_]u32{ self.prob_tail, self.prot_tail };
        for (tails) |start| {
            var cur = start;
            while (cur != vpage.NONE) {
                if (self.nodeCanEvict(pager, cur, include_offloaded)) return cur;
                cur = self.nodes.items[cur].slru_prev;
            }
        }
        if (include_offloaded) {
            var best_id: ?u32 = null;
            for (self.nodes.items, 0..) |n, idx| {
                const nid: u32 = @intCast(idx);
                if (!self.nodeCanEvict(pager, nid, true)) continue;
                if (best_id == null or isColderCandidate(n, self.nodes.items[best_id.?])) {
                    best_id = nid;
                }
            }
            return best_id;
        }
        return null;
    }

    pub fn evictLruWithSnapsEx(
        self: *RadixTree,
        pager: *KvPagerMod.KvPager,
        store_opt: ?*KvOffloadMod.KvOffloadStore,
        target_blocks: usize,
        freed_snaps: ?*std.ArrayList(u32),
        snap_alloc: ?std.mem.Allocator,
        include_offloaded: bool,
    ) usize {
        const layers = self.trackedLayers();
        var freed: usize = 0;
        while (freed < target_blocks) {
            const ev_id = self.findTailEvictCandidate(pager, include_offloaded) orelse break;
            const node = &self.nodes.items[ev_id];
            const was_vram = (node.tier == .vram);
            const parent = node.parent;
            const blk_hash = node.block_hash;
            if (node.pinned_snapshot_slot) |ss| {
                var append_failed = false;
                if (freed_snaps) |fs| {
                    if (snap_alloc) |sa| {
                        fs.append(sa, ss) catch {
                            append_failed = true;
                        };
                    }
                }
                if (append_failed) break;
                node.pinned_snapshot_slot = null;
            }
            self.unlinkEdge(parent, blk_hash, ev_id);
            node.parent = null;
            node.alive = false;
            node.gen +%= 1;
            switch (node.tier) {
                .vram => {
                    if (node.protected and self.protected_vram_count > 0) {
                        self.protected_vram_count -= 1;
                    }
                    const pblocks = self.nodePhysBlocksMut(ev_id);
                    for (layers, 0..) |fv, fi| {
                        releasePagerSlot(pager, fv, pblocks[fi]);
                        pblocks[fi] = KvPagerMod.TAP_NONE;
                    }
                },
                .ram => {
                    if (store_opt) |st| st.freeRamSlot(node.offload_slot);
                    node.offload_slot = vpage.NONE;
                    if (self.offloaded_ram_blocks > 0) self.offloaded_ram_blocks -= 1;
                },
                .disk => {
                    if (store_opt) |st| st.freeDiskSlot(node.offload_slot);
                    node.offload_slot = vpage.NONE;
                    if (self.offloaded_disk_blocks > 0) self.offloaded_disk_blocks -= 1;
                },
                .none => {},
            }
            node.protected = false;
            node.tier = .none;
            self.syncNodeLists(ev_id);
            self.free_node_ids.append(self.allocator, ev_id) catch {};
            if (parent) |pid| {
                if (self.nodes.items[pid].child_count > 0) {
                    self.nodes.items[pid].child_count -= 1;
                }
                if (was_vram and self.nodes.items[pid].vram_child_count > 0) {
                    self.nodes.items[pid].vram_child_count -= 1;
                }
                self.syncNodeLists(pid);
            }
            if (self.cached_blocks > 0) self.cached_blocks -= 1;
            freed += 1;
        }
        return freed;
    }

    /// Evicts oldest unpinned leaf blocks via LRU until `freed_blocks >= target_blocks`
    /// (or no evictable leaves remain), collecting any released snapshot slot IDs.
    pub fn evictLruWithSnaps(
        self: *RadixTree,
        pager: *KvPagerMod.KvPager,
        target_blocks: usize,
        freed_snaps: ?*std.ArrayList(u32),
        snap_alloc: ?std.mem.Allocator,
    ) usize {
        return self.evictLruWithSnapsEx(pager, null, target_blocks, freed_snaps, snap_alloc, false);
    }

    /// Evicts oldest unpinned leaf blocks via LRU until `freed_blocks >= target_blocks`
    /// (or no evictable leaves remain). Returns number of cached blocks freed.
    pub fn evictLru(self: *RadixTree, pager: *KvPagerMod.KvPager, target_blocks: usize) usize {
        return self.evictLruWithSnaps(pager, target_blocks, null, null);
    }

    pub fn clearAll(self: *RadixTree, pager: *KvPagerMod.KvPager) usize {
        return self.evictLru(pager, std.math.maxInt(usize));
    }

    pub fn clearAllWithOffload(self: *RadixTree, pager: *KvPagerMod.KvPager, store_opt: ?*KvOffloadMod.KvOffloadStore) usize {
        return self.evictLruWithSnapsEx(pager, store_opt, std.math.maxInt(usize), null, null, true);
    }
};

test "RadixTree prefix match, branching, collision-free verification, and zero-leak eviction" {
    const allocator = std.testing.allocator;
    const specs = [_]KvPagerMod.KvLayerSpec{ .{ .window = 128 }, .{ .window = 0 } };
    var pager = try KvPagerMod.KvPager.init(allocator, null, null, .int8_per32, &specs, 2, 64, 512, 2, 256);
    defer pager.deinit();

    var tree = RadixTree.initWithLayers(allocator, &.{1});
    defer tree.deinit();

    var prompt_a: [48]u32 = undefined;
    var prompt_b: [48]u32 = undefined;
    for (0..48) |i| {
        prompt_a[i] = @intCast(100 + i);
        prompt_b[i] = if (i < 32) prompt_a[i] else @intCast(500 + i);
    }

    const start_free = pager.freeBlocksRemaining(1);
    try pager.ensureRangeAllLayers(0, 0, 48);
    _ = try tree.insertFromSeq(&pager, 0, &prompt_a, 0);
    pager.freeSequence(0);

    // Three cached blocks pinned by RadixTree
    try std.testing.expectEqual(@as(usize, 3), tree.cached_blocks);
    try std.testing.expectEqual(start_free - 3, pager.freeBlocksRemaining(1));

    // Match partial prefix of prompt_b (32 tokens = 2 blocks) -> bind to seq 1
    const mr = try tree.bindPrefixToSeq(&pager, 1, &prompt_b);
    try std.testing.expectEqual(@as(usize, 32), mr.matched_tokens);
    try std.testing.expectEqual(@as(usize, 2), mr.matched_blocks);

    // Pinned blocks (0, 1) cannot be evicted while seq 1 holds ref_count=2; leaf block 2 CAN evict!
    const freed1 = tree.evictLru(&pager, 3);
    try std.testing.expectEqual(@as(usize, 1), freed1);
    try std.testing.expectEqual(@as(usize, 2), tree.cached_blocks);

    // Release seq 1, then clearAll() returns all physical blocks cleanly with zero leaks!
    pager.freeSequence(1);
    const freed2 = tree.clearAll(&pager);
    try std.testing.expectEqual(@as(usize, 2), freed2);
    try std.testing.expectEqual(start_free, pager.freeBlocksRemaining(1));
}

test "RadixTree evictLruWithSnaps collects released snapshot slots and detachSnapshotSlot clears without evicting KV" {
    const allocator = std.testing.allocator;
    const specs = [_]KvPagerMod.KvLayerSpec{ .{ .window = 128 }, .{ .window = 0 } };
    var pager = try KvPagerMod.KvPager.init(allocator, null, null, .int8_per32, &specs, 2, 64, 512, 2, 256);
    defer pager.deinit();

    var tree = RadixTree.initWithLayers(allocator, &.{1});
    defer tree.deinit();

    var prompt: [32]u32 = undefined;
    for (0..32) |i| prompt[i] = @intCast(1000 + i);
    try pager.ensureRangeAllLayers(0, 0, 32);
    _ = try tree.insertFromSeq(&pager, 0, &prompt, 3);
    pager.freeSequence(0);

    // Detach slot 3 keeps KV blocks pinned (2 blocks remain)
    tree.detachSnapshotSlot(3);
    try std.testing.expectEqual(@as(usize, 2), tree.cached_blocks);
    try std.testing.expectEqual(@as(?u32, null), tree.matchPrefix(&prompt).snapshot_slot);

    // Re-pin slot 5 on leaf node and test evictLruWithSnaps collection
    _ = try tree.insertFromSeq(&pager, 0, &.{}, null); // no-op safety check
    const leaf_id = tree.matchPrefix(&prompt).last_node_id.?;
    tree.nodes.items[leaf_id].pinned_snapshot_slot = 5;

    var released = std.ArrayList(u32).empty;
    defer released.deinit(allocator);
    const ev = tree.evictLruWithSnaps(&pager, 1, &released, allocator);
    try std.testing.expectEqual(@as(usize, 1), ev);
    try std.testing.expectEqualSlices(u32, &.{5}, released.items);
    _ = tree.clearAll(&pager);
}

test "RadixTree initWithLayers tracks Qwen4 10-layer KvPager" {
    const allocator = std.testing.allocator;
    const specs: [10]KvPagerMod.KvLayerSpec = @splat(.{ .window = 0 });
    var pager = try KvPagerMod.KvPager.init(allocator, null, null, .int8_per32, &specs, 2, 64, 512, 2, 256);
    defer pager.deinit();

    const layers = [_]usize{ 0, 1, 2, 3, 4, 5, 6, 7, 8, 9 };
    var tree = RadixTree.initWithLayers(allocator, &layers);
    defer tree.deinit();

    var prompt: [32]u32 = undefined;
    for (0..32) |i| prompt[i] = @intCast(700 + i);
    try pager.ensureRangeAllLayers(0, 0, 32);
    _ = try tree.insertFromSeq(&pager, 0, &prompt, null);
    pager.freeSequence(0);

    const mr = try tree.bindPrefixToSeq(&pager, 1, &prompt);
    try std.testing.expectEqual(@as(usize, 32), mr.matched_tokens);
    pager.freeSequence(1);
    try std.testing.expectEqual(@as(usize, 2), tree.clearAll(&pager));
    try std.testing.expectEqual(@as(usize, 64), pager.freeBlocksRemaining(9));
}

test "RadixTree SLRU scan resistance keeps 2-hit protected prefix in VRAM ahead of one-shot prompt" {
    const allocator = std.testing.allocator;
    const blk_bytes: usize = 256;
    const specs = [_]KvPagerMod.KvLayerSpec{.{ .window = 0 }};
    var pager = try KvPagerMod.KvPager.init(allocator, null, null, .int8_per32, &specs, 2, 16, 256, 1, 16);
    defer pager.deinit();
    pager.block_bytes = blk_bytes;

    var layer_vram: [1][]u8 = .{try allocator.alloc(u8, 16 * blk_bytes)};
    defer allocator.free(layer_vram[0]);
    @memset(layer_vram[0], 0);

    var store = try KvOffloadMod.KvOffloadStore.init(allocator, null, null, .{
        .block_bytes = blk_bytes,
        .num_tracked_layers = 1,
        .num_ram_slots = 8,
    });
    defer store.deinit();
    store.attachHostEmuVram(&layer_vram);

    var tree = RadixTree.initWithLayers(allocator, &.{0});
    defer tree.deinit();
    defer _ = tree.clearAllWithOffload(&pager, &store);

    // Hot prefix A (2 blocks) hit twice -> promoted to protected SLRU segment.
    var prompt_a: [32]u32 = undefined;
    for (&prompt_a, 0..) |*t, i| t.* = @intCast(10 + i);
    try pager.ensureRangeAllLayers(0, 0, 32);
    _ = try tree.insertFromSeq(&pager, 0, &prompt_a, null);
    pager.freeSequence(0);
    _ = tree.matchPrefix(&prompt_a);

    // One-shot long prompt B (6 blocks) inserted later (probationary, hit_count=1).
    var prompt_b: [96]u32 = undefined;
    for (&prompt_b, 0..) |*t, i| t.* = @intCast(2000 + i);
    try pager.ensureRangeAllLayers(1, 0, 96);
    _ = try tree.insertFromSeq(&pager, 1, &prompt_b, null);
    pager.freeSequence(1);

    const a_leaf = tree.matchPrefix(&prompt_a).last_node_id.?;
    try std.testing.expect(tree.nodes.items[a_leaf].protected);

    // Demote 4 blocks: must evict B's probationary blocks (deepest leaves first), keeping A in VRAM.
    const dem = try tree.demoteLruToOffload(&pager, &store, 4);
    try std.testing.expectEqual(@as(usize, 4), dem);

    for (0..2) |bi| {
        const mr = tree.matchPrefix(prompt_a[0 .. (bi + 1) * BLOCK_SIZE]);
        try std.testing.expectEqual(vpage.Tier.vram, tree.nodes.items[mr.last_node_id.?].tier);
    }
    // Deepest blocks of B (blocks 2..5) should be in .ram, shallowest (blocks 0..1) still .vram
    for (2..6) |bi| {
        const mr = tree.matchPrefix(prompt_b[0 .. (bi + 1) * BLOCK_SIZE]);
        try std.testing.expectEqual(vpage.Tier.ram, tree.nodes.items[mr.last_node_id.?].tier);
    }
    const b0 = tree.matchPrefix(prompt_b[0..BLOCK_SIZE]).last_node_id.?;
    try std.testing.expectEqual(vpage.Tier.vram, tree.nodes.items[b0].tier);
}

test "RadixTree SLRU RAM->Disk spill evicts probationary 1-hit blocks before protected 2-hit blocks" {
    const util = @import("util");
    const linux = std.os.linux;
    const allocator = std.testing.allocator;

    const tmp_dir = try util.common.createPrivateTmpDir(allocator, "/tmp/hix2_radix_slru_ut");
    defer {
        const dz = allocator.allocSentinel(u8, tmp_dir.len, 0) catch null;
        if (dz) |d| {
            @memcpy(d, tmp_dir);
            _ = linux.rmdir(d.ptr);
            allocator.free(d);
        }
        allocator.free(tmp_dir);
    }
    const disk_path = try std.fmt.allocPrint(allocator, "{s}/slru_spill.bin", .{tmp_dir});
    defer allocator.free(disk_path);

    const blk_bytes: usize = 256;
    const specs = [_]KvPagerMod.KvLayerSpec{.{ .window = 0 }};
    var pager = try KvPagerMod.KvPager.init(allocator, null, null, .int8_per32, &specs, 2, 16, 256, 1, 16);
    defer pager.deinit();
    pager.block_bytes = blk_bytes;

    var layer_vram: [1][]u8 = .{try allocator.alloc(u8, 16 * blk_bytes)};
    defer allocator.free(layer_vram[0]);
    @memset(layer_vram[0], 0);

    // 2 RAM slots + disk: hold 1 protected block + 1 probationary block in RAM, then push a 3rd block.
    var store = try KvOffloadMod.KvOffloadStore.init(allocator, null, null, .{
        .block_bytes = blk_bytes,
        .num_tracked_layers = 1,
        .num_ram_slots = 2,
        .disk_path = disk_path,
    });
    defer store.deinit();
    store.attachHostEmuVram(&layer_vram);

    var tree = RadixTree.initWithLayers(allocator, &.{0});
    defer tree.deinit();
    defer _ = tree.clearAllWithOffload(&pager, &store);
    tree.protected_vram_pct = 50;

    var p_hot: [16]u32 = undefined;
    var p_cold1: [16]u32 = undefined;
    var p_cold2: [16]u32 = undefined;
    for (0..16) |i| {
        p_hot[i] = @intCast(100 + i);
        p_cold1[i] = @intCast(500 + i);
        p_cold2[i] = @intCast(900 + i);
    }

    try pager.ensureRangeAllLayers(0, 0, 16);
    _ = try tree.insertFromSeq(&pager, 0, &p_hot, null);
    pager.freeSequence(0);
    _ = tree.matchPrefix(&p_hot); // protected = true

    try pager.ensureRangeAllLayers(0, 0, 16);
    _ = try tree.insertFromSeq(&pager, 0, &p_cold1, null);

    try pager.ensureRangeAllLayers(1, 0, 16);
    _ = try tree.insertFromSeq(&pager, 1, &p_cold2, null);

    const hot_id = tree.findChild(null, @ptrCast(p_hot[0..16].ptr), RadixTree.hashBlock(@ptrCast(p_hot[0..16].ptr))).?;
    const c1_id = tree.findChild(null, @ptrCast(p_cold1[0..16].ptr), RadixTree.hashBlock(@ptrCast(p_cold1[0..16].ptr))).?;
    const c2_id = tree.findChild(null, @ptrCast(p_cold2[0..16].ptr), RadixTree.hashBlock(@ptrCast(p_cold2[0..16].ptr))).?;

    // c1 & c2 are held by active seqs 0 & 1 (protected=false, newer ticks), so only `hot` demotes to RAM first.
    try std.testing.expectEqual(@as(usize, 1), try tree.demoteLruToOffload(&pager, &store, 2));
    pager.freeSequence(0);
    pager.freeSequence(1);

    // Demote c1 -> fills 2nd RAM slot, then c2 -> must spill newer probationary c1 instead of older protected `hot`.
    try std.testing.expectEqual(@as(usize, 2), try tree.demoteLruToOffload(&pager, &store, 2));
    try std.testing.expectEqual(@as(u64, 1), store.stats.spills_to_disk);
    try std.testing.expectEqual(vpage.Tier.disk, tree.nodes.items[c1_id].tier);
    try std.testing.expectEqual(vpage.Tier.ram, tree.nodes.items[c2_id].tier);
    try std.testing.expectEqual(vpage.Tier.ram, tree.nodes.items[hot_id].tier);
}

test "RadixTree O(1) SLRU tracks evictable VRAM leaves, tail pops, and generation counters" {
    const allocator = std.testing.allocator;
    const specs = [_]KvPagerMod.KvLayerSpec{.{ .window = 0 }};
    var pager = try KvPagerMod.KvPager.init(allocator, null, null, .int8_per32, &specs, 2, 16, 256, 1, 16);
    defer pager.deinit();

    var tree = RadixTree.initWithLayers(allocator, &.{0});
    defer tree.deinit();
    defer _ = tree.clearAll(&pager);

    var p1: [32]u32 = undefined; // 2 blocks: n0 -> n1
    var p2: [16]u32 = undefined; // 1 block:  n2
    var p3: [16]u32 = undefined; // 1 block:  n3
    for (0..32) |i| p1[i] = @intCast(100 + i);
    for (0..16) |i| {
        p2[i] = @intCast(200 + i);
        p3[i] = @intCast(300 + i);
    }

    try pager.ensureRangeAllLayers(0, 0, 32);
    const n1_id = (try tree.insertFromSeq(&pager, 0, &p1, null)).?;
    pager.freeSequence(0);
    const n0_id = tree.nodes.items[n1_id].parent.?;

    // Only leaf n1 is in probationary SLRU list; internal node n0 is not.
    try std.testing.expectEqual(@as(usize, 1), tree.prob_len);
    try std.testing.expectEqual(@as(usize, 0), tree.prot_len);
    try std.testing.expectEqual(n1_id, tree.prob_tail);
    try std.testing.expectEqual(vpage.SlruSeg.none, tree.nodes.items[n0_id].slru_seg);
    try std.testing.expectEqual(vpage.SlruSeg.probationary, tree.nodes.items[n1_id].slru_seg);

    const g0_init = tree.nodes.items[n0_id].gen;
    const g1_init = tree.nodes.items[n1_id].gen;

    try pager.ensureRangeAllLayers(0, 0, 16);
    const n2_id = (try tree.insertFromSeq(&pager, 0, &p2, null)).?;
    pager.freeSequence(0);
    try pager.ensureRangeAllLayers(0, 0, 16);
    const n3_id = (try tree.insertFromSeq(&pager, 0, &p3, null)).?;
    pager.freeSequence(0);

    // Order in prob: head=n3 -> n2 -> tail=n1
    try std.testing.expectEqual(@as(usize, 3), tree.prob_len);
    try std.testing.expectEqual(n3_id, tree.prob_head);
    try std.testing.expectEqual(n1_id, tree.prob_tail);

    // Touch p1 -> promotes n1 (leaf) to protected and increments gen on n0 & n1
    _ = tree.matchPrefix(&p1);
    try std.testing.expectEqual(g0_init + 1, tree.nodes.items[n0_id].gen);
    try std.testing.expectEqual(g1_init + 1, tree.nodes.items[n1_id].gen);
    try std.testing.expectEqual(@as(usize, 2), tree.prob_len);
    try std.testing.expectEqual(@as(usize, 1), tree.prot_len);
    try std.testing.expectEqual(n1_id, tree.prot_head);
    try std.testing.expectEqual(n2_id, tree.prob_tail);

    // Touch p2 once -> promotes n2 to protected; n3 remains sole probationary leaf.
    _ = tree.matchPrefix(&p2);
    try std.testing.expectEqual(@as(usize, 1), tree.prob_len);
    try std.testing.expectEqual(@as(usize, 2), tree.prot_len);
    try std.testing.expectEqual(n3_id, tree.prob_tail);
    try std.testing.expectEqual(n1_id, tree.prot_tail);

    // Evicting 1 block pops prob_tail (n3) in O(1), leaving n1 & n2 in protected.
    try std.testing.expectEqual(@as(usize, 1), tree.evictLru(&pager, 1));
    try std.testing.expect(!tree.nodes.items[n3_id].alive);
    try std.testing.expectEqual(@as(usize, 0), tree.prob_len);

    // Evicting 1 more pops prot_tail (n1), which promotes n0 (child_count -> 0) into SLRU!
    try std.testing.expectEqual(@as(usize, 1), tree.evictLru(&pager, 1));
    try std.testing.expect(!tree.nodes.items[n1_id].alive);
    try std.testing.expectEqual(@as(u32, 0), tree.nodes.items[n0_id].child_count);
    try std.testing.expectEqual(vpage.SlruSeg.protected, tree.nodes.items[n0_id].slru_seg);
}

test "RadixTree recycles evicted node IDs and cleans edge_head/edge_next chains" {
    const allocator = std.testing.allocator;
    const specs = [_]KvPagerMod.KvLayerSpec{.{ .window = 0 }};
    var pager = try KvPagerMod.KvPager.init(allocator, null, null, .int8_per32, &specs, 2, 16, 256, 1, 16);
    defer pager.deinit();

    var tree = RadixTree.initWithLayers(allocator, &.{0});
    defer tree.deinit();
    defer _ = tree.clearAll(&pager);

    var p1: [32]u32 = undefined;
    var p2: [32]u32 = undefined;
    for (0..32) |i| {
        p1[i] = @intCast(1000 + i);
        p2[i] = @intCast(2000 + i);
    }

    try pager.ensureRangeAllLayers(0, 0, 32);
    _ = try tree.insertFromSeq(&pager, 0, &p1, null);
    pager.freeSequence(0);
    try std.testing.expectEqual(@as(usize, 2), tree.nodes.items.len);
    try std.testing.expectEqual(@as(usize, 2), tree.edge_head.count());

    // Evict all 2 nodes -> IDs recycled, edge_head empty, edge_next unlinked.
    try std.testing.expectEqual(@as(usize, 2), tree.clearAll(&pager));
    try std.testing.expectEqual(@as(usize, 2), tree.free_node_ids.items.len);
    try std.testing.expectEqual(@as(usize, 0), tree.edge_head.count());
    for (tree.edge_next.items) |en| {
        try std.testing.expectEqual(@as(?u32, null), en);
    }

    // Re-inserting new blocks reuses the 2 recycled IDs without growing `nodes`.
    try pager.ensureRangeAllLayers(1, 0, 32);
    _ = try tree.insertFromSeq(&pager, 1, &p2, null);
    pager.freeSequence(1);
    try std.testing.expectEqual(@as(usize, 2), tree.nodes.items.len);
    try std.testing.expectEqual(@as(usize, 0), tree.free_node_ids.items.len);
    try std.testing.expectEqual(@as(usize, 0), tree.matchPrefix(&p1).matched_blocks);
    try std.testing.expectEqual(@as(usize, 2), tree.matchPrefix(&p2).matched_blocks);
}

test "RadixTree matchPrefix tracks vram_snapshot_blocks up to non-VRAM nodes" {
    const allocator = std.testing.allocator;
    const specs = [_]KvPagerMod.KvLayerSpec{.{ .window = 0 }};
    var pager = try KvPagerMod.KvPager.init(allocator, null, null, .int8_per32, &specs, 2, 16, 256, 1, 16);
    defer pager.deinit();

    var tree = RadixTree.initWithLayers(allocator, &.{0});
    defer tree.deinit();
    defer _ = tree.clearAll(&pager);

    var p: [48]u32 = undefined;
    for (0..48) |i| p[i] = @intCast(3000 + i);

    try pager.ensureRangeAllLayers(0, 0, 48);
    _ = try tree.insertFromSeq(&pager, 0, &p, 0);
    pager.freeSequence(0);

    const m_vram = tree.matchPrefix(&p);
    try std.testing.expectEqual(@as(?u32, 0), m_vram.snapshot_slot);
    try std.testing.expectEqual(@as(usize, 3), m_vram.vram_snapshot_blocks);
    try std.testing.expectEqual(@as(usize, 48), m_vram.snapshot_tokens);

    // Marking the middle block non-VRAM stops contiguous VRAM counting at block 1.
    const mid = m_vram.last_node_id.?;
    const parent_id = tree.nodes.items[mid].parent.?;
    tree.nodes.items[parent_id].tier = .ram;
    const m_split = tree.matchPrefix(&p);
    try std.testing.expectEqual(@as(?u32, 0), m_split.snapshot_slot);
    try std.testing.expectEqual(@as(usize, 1), m_split.vram_snapshot_blocks);
    tree.nodes.items[parent_id].tier = .vram;
}

test "RadixTree insertFromSeq deduplicates orphaned duplicate physical blocks and protects shared blocks" {
    const allocator = std.testing.allocator;
    const specs = [_]KvPagerMod.KvLayerSpec{.{ .window = 0 }};
    var pager = try KvPagerMod.KvPager.init(allocator, null, null, .int8_per32, &specs, 3, 16, 256, 1, 16);
    defer pager.deinit();

    var tree = RadixTree.initWithLayers(allocator, &.{0});
    defer tree.deinit();
    defer _ = tree.clearAll(&pager);

    var p: [32]u32 = undefined;
    for (0..32) |i| p[i] = @intCast(4000 + i);

    const free_init = pager.freeBlocksRemaining(0);
    try pager.ensureRangeAllLayers(0, 0, 32);
    _ = try tree.insertFromSeq(&pager, 0, &p, null);
    pager.freeSequence(0);
    try std.testing.expectEqual(free_init - 2, pager.freeBlocksRemaining(0));

    // Re-insert identical tokens from seq 1 with freshly allocated blocks -> adopts seq 1's blocks & frees orphaned blocks.
    try pager.ensureRangeAllLayers(1, 0, 32);
    try std.testing.expectEqual(free_init - 4, pager.freeBlocksRemaining(0));
    _ = try tree.insertFromSeq(&pager, 1, &p, null);
    try std.testing.expectEqual(free_init - 2, pager.freeBlocksRemaining(0));

    // While seq 1 still holds ref_count >= 2 on those blocks, seq 2 cannot free seq 1's active blocks.
    try pager.ensureRangeAllLayers(2, 0, 32);
    try std.testing.expectEqual(free_init - 4, pager.freeBlocksRemaining(0));
    _ = try tree.insertFromSeq(&pager, 2, &p, null);
    try std.testing.expectEqual(free_init - 4, pager.freeBlocksRemaining(0));

    pager.freeSequence(1);
    pager.freeSequence(2);
    try std.testing.expectEqual(free_init - 2, pager.freeBlocksRemaining(0));
}
