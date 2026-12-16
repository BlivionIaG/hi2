const std = @import("std");
const abi = @import("abi");
const hal = @import("../../hal/hal.zig");
const QsaWsMod = @import("qsa_working_set.zig");
const types = @import("types.zig");
const forward = @import("forward.zig");

pub const QsaWsRuntime = struct {
    pool: QsaWsMod.QsaWorkingSetPool,
    free_slots: hal.GpuBuf,
    planned_slots: hal.GpuBuf,
    h2d_descs: hal.GpuBuf,
    d2h_descs: hal.GpuBuf,
    miss_count: hal.GpuBuf,
    sel_blocks_pin: hal.GpuBuf,
    sel_counts_pin: hal.GpuBuf,
    warm_max_scores: hal.GpuBuf,
    warm_blocks: hal.GpuBuf,
    warm_count: hal.GpuBuf,
    host_reserved_slots: []u32,
    host_sel_blocks: []u32,
    host_sel_counts: []u32,
    host_planned_slots: []u32,
    host_logical_blocks: []u32,
    host_pinned_slots: []u32,
    host_all_lbs: []u32,
    host_wave_lbs: []u32,
    host_wave_seen_epoch: []u32,
    wave_epoch: u32 = 1,
    host_h2d_descs: []abi.Hix2BlitDesc,
    host_d2h_descs: []abi.Hix2BlitDesc,

    pub fn init(
        allocator: std.mem.Allocator,
        device: hal.DeviceHAL,
        mem_kind: hal.MemKind,
        num_qsa_layers: usize,
        cfg: types.Qwen4EngineConfig,
        max_blocks_per_seq: usize,
        max_m: usize,
        max_sel: usize,
        block_bytes: usize,
    ) !QsaWsRuntime {
        var pool = try QsaWsMod.QsaWorkingSetPool.init(allocator, device, .{
            .dev_idx = 0,
            .num_qsa_layers = @intCast(num_qsa_layers),
            .max_seqs = @intCast(@max(cfg.max_active_seqs, 1)),
            .max_blocks_per_seq = @intCast(@max(max_blocks_per_seq, 1)),
            .num_vram_slots = cfg.qsa_ws_vram_slots,
            .block_bytes = block_bytes,
            .vram_kind = mem_kind,
        });
        errdefer pool.deinit();

        const vslots: usize = @intCast(cfg.qsa_ws_vram_slots);
        const sel_cap = @max(max_sel, 1);
        const blks_cap = @max(max_blocks_per_seq, 1);
        const max_descs = @max(vslots, blks_cap);
        const m_cap = @max(max_m, 1);

        const free_slots = try device.allocMem(0, vslots * 4, .host_pinned);
        errdefer device.freeMem(free_slots);
        const planned_slots = try device.allocMem(0, sel_cap * 4, .host_pinned);
        errdefer device.freeMem(planned_slots);
        const h2d_descs = try device.allocMem(0, max_descs * @sizeOf(abi.Hix2BlitDesc), .host_pinned);
        errdefer device.freeMem(h2d_descs);
        const d2h_descs = try device.allocMem(0, blks_cap * @sizeOf(abi.Hix2BlitDesc), .host_pinned);
        errdefer device.freeMem(d2h_descs);
        const miss_count = try device.allocMem(0, 64, .host_pinned);
        errdefer device.freeMem(miss_count);
        const sel_blocks_pin = try device.allocMem(0, m_cap * sel_cap * 4, .host_pinned);
        errdefer device.freeMem(sel_blocks_pin);
        const sel_counts_pin = try device.allocMem(0, m_cap * 4, .host_pinned);
        errdefer device.freeMem(sel_counts_pin);
        const warm_max_scores = try device.allocMem(0, blks_cap * 4, mem_kind);
        errdefer device.freeMem(warm_max_scores);
        const warm_blocks = try device.allocMem(0, blks_cap * 4, .host_pinned);
        errdefer device.freeMem(warm_blocks);
        const warm_count = try device.allocMem(0, 64, .host_pinned);
        errdefer device.freeMem(warm_count);

        const host_reserved_slots = try allocator.alloc(u32, vslots);
        errdefer allocator.free(host_reserved_slots);
        const host_sel_blocks = try allocator.alloc(u32, sel_cap);
        errdefer allocator.free(host_sel_blocks);
        const host_sel_counts = try allocator.alloc(u32, m_cap);
        errdefer allocator.free(host_sel_counts);
        const host_planned_slots = try allocator.alloc(u32, sel_cap);
        errdefer allocator.free(host_planned_slots);
        const host_logical_blocks = try allocator.alloc(u32, sel_cap);
        errdefer allocator.free(host_logical_blocks);
        const host_pinned_slots = try allocator.alloc(u32, max_descs);
        errdefer allocator.free(host_pinned_slots);
        const host_all_lbs = try allocator.alloc(u32, blks_cap);
        errdefer allocator.free(host_all_lbs);
        const host_wave_lbs = try allocator.alloc(u32, blks_cap);
        errdefer allocator.free(host_wave_lbs);
        const host_wave_seen_epoch = try allocator.alloc(u32, blks_cap);
        errdefer allocator.free(host_wave_seen_epoch);
        @memset(host_wave_seen_epoch, 0);
        const host_h2d_descs = try allocator.alloc(abi.Hix2BlitDesc, max_descs);
        errdefer allocator.free(host_h2d_descs);
        const host_d2h_descs = try allocator.alloc(abi.Hix2BlitDesc, blks_cap);
        errdefer allocator.free(host_d2h_descs);

        return .{
            .pool = pool,
            .free_slots = free_slots,
            .planned_slots = planned_slots,
            .h2d_descs = h2d_descs,
            .d2h_descs = d2h_descs,
            .miss_count = miss_count,
            .sel_blocks_pin = sel_blocks_pin,
            .sel_counts_pin = sel_counts_pin,
            .warm_max_scores = warm_max_scores,
            .warm_blocks = warm_blocks,
            .warm_count = warm_count,
            .host_reserved_slots = host_reserved_slots,
            .host_sel_blocks = host_sel_blocks,
            .host_sel_counts = host_sel_counts,
            .host_planned_slots = host_planned_slots,
            .host_logical_blocks = host_logical_blocks,
            .host_pinned_slots = host_pinned_slots,
            .host_all_lbs = host_all_lbs,
            .host_wave_lbs = host_wave_lbs,
            .host_wave_seen_epoch = host_wave_seen_epoch,
            .host_h2d_descs = host_h2d_descs,
            .host_d2h_descs = host_d2h_descs,
        };
    }

    pub fn deinit(self: *QsaWsRuntime, allocator: std.mem.Allocator, device: hal.DeviceHAL) void {
        allocator.free(self.host_d2h_descs);
        allocator.free(self.host_h2d_descs);
        allocator.free(self.host_wave_seen_epoch);
        allocator.free(self.host_wave_lbs);
        allocator.free(self.host_all_lbs);
        allocator.free(self.host_pinned_slots);
        allocator.free(self.host_logical_blocks);
        allocator.free(self.host_planned_slots);
        allocator.free(self.host_sel_counts);
        allocator.free(self.host_sel_blocks);
        allocator.free(self.host_reserved_slots);
        device.freeMem(self.warm_count);
        device.freeMem(self.warm_blocks);
        device.freeMem(self.warm_max_scores);
        device.freeMem(self.sel_counts_pin);
        device.freeMem(self.sel_blocks_pin);
        device.freeMem(self.miss_count);
        device.freeMem(self.d2h_descs);
        device.freeMem(self.h2d_descs);
        device.freeMem(self.planned_slots);
        device.freeMem(self.free_slots);
        self.pool.deinit();
    }

    fn nextWaveEpoch(self: *QsaWsRuntime) u32 {
        if (self.wave_epoch == std.math.maxInt(u32)) {
            @memset(self.host_wave_seen_epoch, 0);
            self.wave_epoch = 1;
        } else {
            self.wave_epoch += 1;
        }
        return self.wave_epoch;
    }

    fn tryAddTokenBlocksToWave(
        self: *QsaWsRuntime,
        epoch: u32,
        base_idx: usize,
        cap_blks: usize,
        sel_comp_blks: []const u32,
        cpl: u32,
        p_t: u32,
        seq_len_total: u32,
        i_comp: u32,
    ) ?usize {
        var added: usize = 0;

        for (sel_comp_blks) |cb| {
            const lb: usize = cb / cpl;
            if (lb >= self.host_wave_seen_epoch.len) continue;
            if (self.host_wave_seen_epoch[lb] == epoch) continue;
            if (base_idx + added >= cap_blks) {
                for (self.host_wave_lbs[base_idx .. base_idx + added]) |ulb| {
                    self.host_wave_seen_epoch[ulb] = 0;
                }
                return null;
            }
            self.host_wave_seen_epoch[lb] = epoch;
            self.host_wave_lbs[base_idx + added] = @intCast(lb);
            added += 1;
        }

        const tail_start: u32 = ((p_t + 1) / i_comp) * i_comp;
        const causal_end: u32 = @min(p_t + 1, seq_len_total);
        if (tail_start < causal_end) {
            const tail_lb0: u32 = tail_start / 16;
            const tail_lb1: u32 = (causal_end - 1) / 16;
            var tlb: u32 = tail_lb0;
            while (tlb <= tail_lb1) : (tlb += 1) {
                const lb: usize = tlb;
                if (lb >= self.host_wave_seen_epoch.len) continue;
                if (self.host_wave_seen_epoch[lb] == epoch) continue;
                if (base_idx + added >= cap_blks) {
                    for (self.host_wave_lbs[base_idx .. base_idx + added]) |ulb| {
                        self.host_wave_seen_epoch[ulb] = 0;
                    }
                    return null;
                }
                self.host_wave_seen_epoch[lb] = epoch;
                self.host_wave_lbs[base_idx + added] = tlb;
                added += 1;
            }
        }
        return added;
    }
};

fn runSingleTokenGpuMissPlan(
    self: anytype,
    ws: *QsaWsRuntime,
    seq_idx: u16,
    layer_idx: u16,
    ram_base: u32,
    ws_bt_va: u64,
    kv_pool_va: u64,
    tok_idx: u64,
    p_t: u32,
    seq_len_total_i: u32,
    i_comp: u32,
    max_sel: u32,
    cpl: u32,
    eff_budget: u32,
) !void {
    const tail_start: u32 = ((p_t + 1) / i_comp) * i_comp;
    const causal_end: u32 = @min(p_t + 1, seq_len_total_i);
    var n_tail_pinned: u32 = 0;

    if (tail_start < causal_end) {
        const tail_lb0: u32 = tail_start / 16;
        const tail_lb1: u32 = (causal_end - 1) / 16;
        var tlb: u32 = tail_lb0;
        while (tlb <= tail_lb1) : (tlb += 1) {
            ws.host_all_lbs[n_tail_pinned] = tlb;
            n_tail_pinned += 1;
        }
        const tail_res = try ws.pool.buildMissBlitDescs(
            seq_idx,
            layer_idx,
            ws.host_all_lbs[0..n_tail_pinned],
            ws.host_pinned_slots[0..n_tail_pinned],
            ws.host_h2d_descs,
            true,
        );
        if (tail_res.miss_count > 0) {
            try types.writeHostBuf(self.device, ws.h2d_descs, std.mem.sliceAsBytes(ws.host_h2d_descs[0..tail_res.miss_count]));
            try self.device.submitCopyBatchAsync(self.q, ws.h2d_descs.va, 0, @intCast(tail_res.miss_count), null);
        }
    }

    const avail_unpinned = ws.pool.cfg.num_vram_slots -| @as(u32, @intCast(ws.pool.pinnedSlotCount()));
    const cap_res = @min(avail_unpinned, max_sel);
    const n_res = ws.pool.preallocFreeSlots(ws.host_reserved_slots[0..cap_res]);
    if (n_res > 0) {
        try types.writeHostBuf(self.device, ws.free_slots, std.mem.sliceAsBytes(ws.host_reserved_slots[0..n_res]));
    }

    const sel_blk_va = ws.sel_blocks_pin.va + tok_idx * @as(u64, max_sel) * 4;
    const sel_cnt_va = ws.sel_counts_pin.va + tok_idx * 4;
    const mpa = abi.Hix2Qwen4QsaMissPlanArgs{
        .sel_blocks_va = sel_blk_va,
        .sel_count_va = sel_cnt_va,
        .ram_to_vram_slot_va = ws.pool.residencyVa(),
        .free_vram_slots_va = ws.free_slots.va,
        .out_planned_vram_slots_va = ws.planned_slots.va,
        .out_blit_descs_va = ws.h2d_descs.va,
        .miss_count_va = ws.miss_count.va,
        .ram_pool_va = ws.pool.ramPoolVa(),
        .vram_pool_va = kv_pool_va,
        .block_bytes = ws.pool.cfg.block_bytes,
        .ram_base_slot = ram_base,
        .max_blocks_per_seq = ws.pool.cfg.max_blocks_per_seq,
        .max_sel_blocks = max_sel,
        .max_free_slots = @intCast(n_res),
        .comp_per_logical = cpl,
        .reset_miss_count = 1,
    };
    try self.device.submitKernelEx(self.q, self.k.qsa_miss_plan, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&mpa), null, types.q_sys);
    try self.device.submitCopyBatchAsync(self.q, ws.h2d_descs.va, ws.miss_count.va, @intCast(n_res), null);

    const span_t: u32 = @min(seq_len_total_i, eff_budget);
    const rk0 = self.rankAt(0);
    _ = try forward.submitQsaAttn(
        self,
        rk0,
        kv_pool_va,
        ws_bt_va,
        sel_blk_va,
        sel_cnt_va,
        tok_idx,
        1,
        p_t,
        seq_len_total_i,
        1,
        max_sel,
        span_t,
        span_t >= 128 and self.max_split_toks >= 1,
        0,
        types.q_sys,
        null,
        0,
    );
    try self.syncComputeQueue();

    var miss_buf: [1]u32 = .{0};
    try types.readHostBuf(self.device, std.mem.sliceAsBytes(&miss_buf), ws.miss_count);
    var cnt_buf: [1]u32 = .{0};
    try types.readHostBufAt(self.device, std.mem.sliceAsBytes(&cnt_buf), ws.sel_counts_pin, @intCast(tok_idx * 4));
    const sel_cnt: usize = @min(@as(usize, cnt_buf[0]), @as(usize, max_sel));
    if (sel_cnt > 0) {
        try types.readHostBufAt(
            self.device,
            std.mem.sliceAsBytes(ws.host_sel_blocks[0..sel_cnt]),
            ws.sel_blocks_pin,
            @intCast(tok_idx * @as(u64, max_sel) * 4),
        );
        try types.readHostBuf(self.device, std.mem.sliceAsBytes(ws.host_planned_slots[0..sel_cnt]), ws.planned_slots);
        for (0..sel_cnt) |si| {
            ws.host_logical_blocks[si] = ws.host_sel_blocks[si] / cpl;
        }
    }
    const used_miss: usize = miss_buf[0];
    if (used_miss > n_res) return error.OutOfMemory;
    try ws.pool.commitGpuMissPlan(
        seq_idx,
        layer_idx,
        ws.host_logical_blocks[0..sel_cnt],
        ws.host_planned_slots[0..sel_cnt],
        ws.host_reserved_slots[0..n_res],
        used_miss,
        false,
    );
    for (ws.host_pinned_slots[0..n_tail_pinned]) |s| ws.pool.unpinSlot(s);
}

pub fn runQsaLayerWorkingSet(
    self: anytype,
    ws: *QsaWsRuntime,
    lw: types.LayerWeights,
    qw: types.LayerQsaWeights,
    items: []const types.BatchSeqItem,
) !void {
    const mc = &self.w.mc;
    const max_seq: u32 = self.cfg.max_seq_len;
    const h_q: u32 = mc.num_attention_heads;
    const h_kv: u32 = mc.num_key_value_heads;
    const D: u32 = mc.head_dim;
    const rot_dim: u32 = @intFromFloat(@round(@as(f64, @floatFromInt(D)) * @as(f64, mc.partial_rotary_factor)));
    const i_h: u32 = mc.indexer_n_heads;
    const i_d: u32 = mc.indexer_head_dim;
    const i_comp: u32 = mc.indexer_compress_ratio;
    const eff_budget: u32 = self.effectiveIndexerBudget();
    const max_sel: u32 = @max(@as(u32, 1), eff_budget / i_comp);
    const cpl: u32 = @max(@as(u32, 1), 16 / i_comp);
    const qsa_score_stride: u64 = @as(u64, max_seq) / @as(u64, @max(@as(u32, 1), i_comp)) + 1;
    const idx_scale_qsa: f32 = @floatCast(1.0 / @sqrt(@as(f64, @floatFromInt(i_d))));
    const layer_idx: u16 = @intCast(lw.sub_idx);
    const kv_pool_va = ws.pool.vramPoolVa();
    const max_blks_per_wave: u32 = ws.pool.cfg.num_vram_slots;
    const rk0 = self.rankAt(0);

    try self.syncComputeQueue();

    for (items, 0..) |it, bi| {
        const toff: u64 = self.batch_tok_offs[bi];
        const len_i: u32 = @intCast(it.tokens.len);
        const seq_len_total_i: u32 = it.pos_start + len_i;
        const seq_idx: u16 = @intCast(it.sl.slot_idx);
        const ram_base = try ws.pool.ramBaseSlot(seq_idx, layer_idx);
        const ws_bt_va = ws.pool.residencyVa() + @as(u64, ram_base) * 4;

        // Phase A: Write K/V into global VRAM working-set pool (chunked by num_vram_slots)
        // and immediately mirror modified blocks to host_pinned RAM.
        var sub_off: u32 = 0;
        while (sub_off < len_i) {
            const sub_pos: u32 = it.pos_start + sub_off;
            const lb0: u32 = sub_pos / 16;
            const lb_cap: u32 = lb0 + max_blks_per_wave - 1;
            const max_pos_end: u32 = (lb_cap + 1) * 16;
            const sub_end: u32 = @min(seq_len_total_i, max_pos_end);
            const sub_len: u32 = sub_end - sub_pos;
            const lb1: u32 = (sub_end - 1) / 16;

            var n_pre_h2d: u32 = 0;
            var n_touched: u32 = 0;
            var lb: u32 = lb0;
            while (lb <= lb1) : (lb += 1) {
                const pin = try ws.pool.pinAndTouch(.{
                    .seq_idx = seq_idx,
                    .layer_idx = layer_idx,
                    .logical_blk = lb,
                });
                ws.host_pinned_slots[n_touched] = pin.vram_slot;
                if (!pin.hit and lb * 16 < sub_pos) {
                    ws.host_h2d_descs[n_pre_h2d] = .{
                        .dst_va = ws.pool.vramSlotVa(pin.vram_slot),
                        .src_va = ws.pool.ramSlotVa(pin.ram_slot),
                        .nbytes = ws.pool.cfg.block_bytes,
                        .flags = 0,
                    };
                    n_pre_h2d += 1;
                }
                ws.host_d2h_descs[n_touched] = .{
                    .dst_va = ws.pool.ramSlotVa(pin.ram_slot),
                    .src_va = ws.pool.vramSlotVa(pin.vram_slot),
                    .nbytes = ws.pool.cfg.block_bytes,
                    .flags = 0,
                };
                n_touched += 1;
            }

            if (n_pre_h2d > 0) {
                try types.writeHostBuf(self.device, ws.h2d_descs, std.mem.sliceAsBytes(ws.host_h2d_descs[0..n_pre_h2d]));
                try self.device.submitCopyBatchAsync(self.q, ws.h2d_descs.va, 0, n_pre_h2d, null);
            }

            const qpa = abi.Hix2Qwen4QsaPrepArgs{
                .q_gate_va = self.scratch.qsa_q_gate.va + (toff + sub_off) * @as(u64, h_q * 2 * D) * 2,
                .k_va = self.scratch.qsa_k.va + (toff + sub_off) * @as(u64, h_kv * D) * 2,
                .v_va = self.scratch.qsa_v.va + (toff + sub_off) * @as(u64, h_kv * D) * 2,
                .q_norm_w_va = qw.q_norm.va,
                .k_norm_w_va = qw.k_norm.va,
                .q_out_va = self.scratch.qsa_q.va + (toff + sub_off) * @as(u64, h_q * D) * 2,
                .gate_out_va = self.scratch.qsa_gate.va + (toff + sub_off) * @as(u64, h_q * D) * 2,
                .kv_pool_va = kv_pool_va,
                .block_table_va = ws_bt_va,
                .m_tokens = sub_len,
                .pos_start = sub_pos,
                .num_q_heads = h_q,
                .num_kv_heads = h_kv,
                .head_dim = D,
                .rotary_dim = rot_dim,
                .block_size = 16,
                .rope_theta = mc.rope_theta,
                .eps = mc.rms_norm_eps,
                .kv_mode = @backingInt(self.cfg.kv_mode),
                .mrope_pos_va = if (it.sl.mrope_pos.len > 0) self.scratch.mrope_pos.va else 0,
                .mrope_len = @intCast(it.sl.mrope_pos.len / 3),
                .rope_delta = it.sl.rope_delta,
                .kv_host_pool_va = 0,
                .kv_res_va = 0,
                .kv_stream_blocks = 0,
                .kv_stream_slots = 0,
            };
            try self.device.submitKernelEx(self.q, self.k.qsa_prep, .{ sub_len, h_q + h_kv, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&qpa), null, types.q_sys);
            try types.writeHostBuf(self.device, ws.d2h_descs, std.mem.sliceAsBytes(ws.host_d2h_descs[0..n_touched]));
            try self.device.submitCopyBatchAsync(self.q, ws.d2h_descs.va, 0, n_touched, null);
            try self.syncComputeQueue();

            for (ws.host_pinned_slots[0..n_touched]) |s| ws.pool.unpinSlot(s);
            sub_off += sub_len;
        }

        const use_sparse = (seq_len_total_i > eff_budget);
        if (!use_sparse) {
            // Phase B1 (dense): stage all logical blocks into VRAM working set, run attention, unpin.
            const num_blks: u32 = (seq_len_total_i + 15) / 16;
            for (0..num_blks) |bi_lb| ws.host_all_lbs[bi_lb] = @intCast(bi_lb);
            const miss_res = try ws.pool.buildMissBlitDescs(
                seq_idx,
                layer_idx,
                ws.host_all_lbs[0..num_blks],
                ws.host_pinned_slots[0..num_blks],
                ws.host_h2d_descs,
                true,
            );
            if (miss_res.miss_count > 0) {
                try types.writeHostBuf(self.device, ws.h2d_descs, std.mem.sliceAsBytes(ws.host_h2d_descs[0..miss_res.miss_count]));
                try self.device.submitCopyBatchAsync(self.q, ws.h2d_descs.va, 0, @intCast(miss_res.miss_count), null);
            }

            const can_split = (len_i <= 4 and seq_len_total_i >= 128 and len_i <= self.max_split_toks);
            _ = try forward.submitQsaAttn(
                self,
                rk0,
                kv_pool_va,
                ws_bt_va,
                0,
                0,
                toff,
                len_i,
                it.pos_start,
                seq_len_total_i,
                0,
                max_sel,
                seq_len_total_i,
                can_split,
                0,
                types.q_sys,
                null,
                bi,
            );
            try self.syncComputeQueue();
            for (ws.host_pinned_slots[0..num_blks]) |s| ws.pool.unpinSlot(s);
            continue;
        }

        // Phase B2 (sparse): run top-k indexer once for the item.
        const tka = abi.Hix2Qwen4QsaIdxTopkArgs{
            .q_idx_va = self.scratch.qsa_idx_q.va + toff * @as(u64, i_h * i_d) * 2,
            .k_comp_va = it.sl.qsa_idx_k_comp[lw.sub_idx].va,
            .scores_scratch_va = self.scratch.qsa_scores.va + toff * qsa_score_stride * 4,
            .sel_blocks_va = ws.sel_blocks_pin.va + toff * @as(u64, max_sel) * 4,
            .sel_counts_va = ws.sel_counts_pin.va + toff * 4,
            .m_tokens = len_i,
            .pos_start = it.pos_start,
            .seq_len_total = seq_len_total_i,
            .idx_n_heads = i_h,
            .idx_head_dim = i_d,
            .compress_ratio = i_comp,
            .max_sel_blocks = max_sel,
            .idx_scale = idx_scale_qsa,
        };
        if (len_i > 4 and i_d == 128 and i_h <= 8) {
            const n_vis_max: u32 = @min(seq_len_total_i / i_comp, (it.pos_start + len_i) / i_comp);
            if (n_vis_max > max_sel) {
                const idx_rdna2 = self.device.gfxTarget(@intCast(rk0.dev_idx)) < 110000;
                const idx_bm: u32 = if (idx_rdna2) 64 else 32;
                const idx_bn: u32 = if (idx_rdna2) 128 else 64;
                const idx_nt: u32 = if (idx_rdna2) 256 else 128;
                try self.device.submitKernelEx(
                    self.q,
                    self.k.qsa_idx_score_gemm,
                    .{ (n_vis_max + idx_bn - 1) / idx_bn, (len_i + idx_bm - 1) / idx_bm, 1 },
                    .{ idx_nt, 1, 1 },
                    0,
                    std.mem.asBytes(&tka),
                    null,
                    types.q_sys,
                );
            }
            try self.device.submitKernelEx(self.q, self.k.qsa_idx_topk_select, .{ len_i, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&tka), null, types.q_sys);
        } else {
            try self.device.submitKernelEx(self.q, self.k.qsa_idx_topk, .{ len_i, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&tka), null, types.q_sys);
        }

        if (len_i == 1) {
            try runSingleTokenGpuMissPlan(
                self,
                ws,
                seq_idx,
                layer_idx,
                ram_base,
                ws_bt_va,
                kv_pool_va,
                toff,
                it.pos_start,
                seq_len_total_i,
                i_comp,
                max_sel,
                cpl,
                eff_budget,
            );
            continue;
        }

        // Prefill / multi-token sparse wave-batching: sync once for top-k outputs, then batch
        // consecutive tokens whose union of unique logical KV blocks fits within `num_vram_slots`.
        try self.syncComputeQueue();
        try types.readHostBufAt(
            self.device,
            std.mem.sliceAsBytes(ws.host_sel_counts[0..len_i]),
            ws.sel_counts_pin,
            @intCast(toff * 4),
        );

        const cap_blks = @min(@as(usize, max_blks_per_wave), ws.host_wave_lbs.len);
        var t_start: u32 = 0;
        while (t_start < len_i) {
            const epoch = ws.nextWaveEpoch();
            var wave_n_blks: usize = 0;
            var t_end: u32 = t_start;
            while (t_end < len_i) {
                const tok_idx = toff + t_end;
                const sel_cnt: usize = @min(@as(usize, ws.host_sel_counts[t_end]), @as(usize, max_sel));
                if (sel_cnt > 0) {
                    try types.readHostBufAt(
                        self.device,
                        std.mem.sliceAsBytes(ws.host_sel_blocks[0..sel_cnt]),
                        ws.sel_blocks_pin,
                        @intCast(tok_idx * @as(u64, max_sel) * 4),
                    );
                }
                const added = ws.tryAddTokenBlocksToWave(
                    epoch,
                    wave_n_blks,
                    cap_blks,
                    ws.host_sel_blocks[0..sel_cnt],
                    cpl,
                    it.pos_start + t_end,
                    seq_len_total_i,
                    i_comp,
                ) orelse break;
                wave_n_blks += added;
                t_end += 1;
            }

            if (t_end == t_start) {
                // Single token's block set exceeded `max_blks_per_wave`; handle via GPU miss plan.
                try runSingleTokenGpuMissPlan(
                    self,
                    ws,
                    seq_idx,
                    layer_idx,
                    ram_base,
                    ws_bt_va,
                    kv_pool_va,
                    toff + t_start,
                    it.pos_start + t_start,
                    seq_len_total_i,
                    i_comp,
                    max_sel,
                    cpl,
                    eff_budget,
                );
                t_start += 1;
                continue;
            }

            const wave_m: u32 = t_end - t_start;
            if (wave_n_blks > 0) {
                const miss_res = try ws.pool.buildMissBlitDescs(
                    seq_idx,
                    layer_idx,
                    ws.host_wave_lbs[0..wave_n_blks],
                    ws.host_pinned_slots[0..wave_n_blks],
                    ws.host_h2d_descs,
                    true,
                );
                if (miss_res.miss_count > 0) {
                    try types.writeHostBuf(self.device, ws.h2d_descs, std.mem.sliceAsBytes(ws.host_h2d_descs[0..miss_res.miss_count]));
                    try self.device.submitCopyBatchAsync(self.q, ws.h2d_descs.va, 0, @intCast(miss_res.miss_count), null);
                }
            }

            const wave_tok_off = toff + t_start;
            const span_w: u32 = @min(it.pos_start + t_end, eff_budget);
            if (wave_m > 8 and h_kv > 0 and (h_q % h_kv) == 0 and (h_q / h_kv) <= 8 and D == 256) {
                const prefill_threads: u32 = if (self.device.gfxTarget(@intCast(rk0.dev_idx)) >= 110000) 128 else 256;
                try forward.submitQsaAttnPrefillRes(
                    self,
                    rk0,
                    kv_pool_va,
                    0,
                    ws_bt_va,
                    ws.sel_blocks_pin.va + wave_tok_off * @as(u64, max_sel) * 4,
                    ws.sel_counts_pin.va + wave_tok_off * 4,
                    wave_tok_off,
                    wave_m,
                    it.pos_start + t_start,
                    seq_len_total_i,
                    1,
                    max_sel,
                    1,
                    0,
                    prefill_threads,
                    types.q_sys,
                );
            } else {
                const allow_split = (wave_m <= 4 and span_w >= 128 and wave_m <= self.max_split_toks);
                _ = try forward.submitQsaAttn(
                    self,
                    rk0,
                    kv_pool_va,
                    ws_bt_va,
                    ws.sel_blocks_pin.va + wave_tok_off * @as(u64, max_sel) * 4,
                    ws.sel_counts_pin.va + wave_tok_off * 4,
                    wave_tok_off,
                    wave_m,
                    it.pos_start + t_start,
                    seq_len_total_i,
                    1,
                    max_sel,
                    span_w,
                    allow_split,
                    0,
                    types.q_sys,
                    null,
                    bi,
                );
            }
            try self.syncComputeQueue();
            for (ws.host_pinned_slots[0..wave_n_blks]) |s| ws.pool.unpinSlot(s);
            t_start = t_end;
        }

        // Tail warm-up after multi-token prefill.
        var t_first_sparse: u32 = len_i;
        for (0..len_i) |t_us| {
            const t: u32 = @intCast(t_us);
            const n_vis_q = (it.pos_start + t + 1) / i_comp;
            const n_vis_tot = seq_len_total_i / i_comp;
            const n_vis = @min(n_vis_q, n_vis_tot);
            if (n_vis > max_sel) {
                t_first_sparse = t;
                break;
            }
        }
        const tail_begin: u32 = len_i - @min(len_i, 512);
        const t_warm_start: u32 = @max(t_first_sparse, tail_begin);
        if (t_warm_start < len_i) {
            const scratch_stride: u32 = seq_len_total_i / i_comp + 1;
            const warm_comp_blks: u32 = @min((it.pos_start + t_warm_start + 1) / i_comp, seq_len_total_i / i_comp);
            if (warm_comp_blks > 0) {
                const warm_budget: u32 = @min(
                    @max(@as(u32, 1), ws.pool.cfg.num_vram_slots / 2),
                    @max(@as(u32, 1), max_sel / cpl),
                );
                const twa = abi.Hix2Qwen4QsaTailWarmupArgs{
                    .scores_va = self.scratch.qsa_scores.va + toff * qsa_score_stride * 4 + @as(u64, t_warm_start) * scratch_stride * 4,
                    .max_scores_scratch_va = ws.warm_max_scores.va,
                    .out_warm_blocks_va = ws.warm_blocks.va,
                    .out_warm_count_va = ws.warm_count.va,
                    .num_tail_tokens = len_i - t_warm_start,
                    .num_comp_blocks = warm_comp_blks,
                    .score_stride = scratch_stride,
                    .comp_per_logical = cpl,
                    .budget_blocks = warm_budget,
                    .pad = 0,
                };
                try self.device.submitKernelEx(self.q, self.k.qsa_tail_warmup, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&twa), null, types.q_sys);
                try self.syncComputeQueue();

                var wcnt_buf: [1]u32 = .{0};
                try types.readHostBuf(self.device, std.mem.sliceAsBytes(&wcnt_buf), ws.warm_count);
                const wcnt: usize = @min(@as(usize, wcnt_buf[0]), ws.host_all_lbs.len);
                if (wcnt > 0) {
                    try types.readHostBuf(self.device, std.mem.sliceAsBytes(ws.host_all_lbs[0..wcnt]), ws.warm_blocks);
                    const n_wb = try ws.pool.applyPrefillTailWarmup(
                        seq_idx,
                        layer_idx,
                        ws.host_all_lbs[0..wcnt],
                        warm_budget,
                        ws.host_h2d_descs,
                    );
                    if (n_wb > 0) {
                        try types.writeHostBuf(self.device, ws.h2d_descs, std.mem.sliceAsBytes(ws.host_h2d_descs[0..n_wb]));
                        try self.device.submitCopyBatchAsync(self.q, ws.h2d_descs.va, 0, @intCast(n_wb), null);
                        if (bi + 1 < items.len) try self.syncComputeQueue();
                    }
                }
            }
        }
    }
}
