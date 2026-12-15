const std = @import("std");
const abi = @import("abi");
const util = @import("util");
const hal = @import("../../hal/hal.zig");
const arena_mod = @import("../../mem/arena.zig");
const KvPagerMod = @import("../../mem/kv_pager.zig");
const RadixMod = @import("../../mem/radix_tree.zig");
const df_weights = @import("../../loader/dflash2_weights.zig");
const api = @import("../../server/openai_anthropic.zig");
const spec = @import("../../spec/spec.zig");
const types = @import("types.zig");
const forward = @import("forward.zig");

const q_pipe = types.q_pipe;
const q_par = types.q_par;

pub const MAX_DFLASH2_DRAFT: usize = 7;
pub const MAX_DFLASH2_VERIFY: usize = MAX_DFLASH2_DRAFT + 1;
pub const MAX_TOPK: usize = 16;
const NUM_VERIFY_BANKS: usize = MAX_DFLASH2_VERIFY;
const NUM_BANK_POOLS: usize = NUM_VERIFY_BANKS - 1;
const SNAP_COPY_CHUNK_BYTES: usize = 256 * 1024;

pub const DFlash2SlotState = struct {
    synced_pos: usize = 0,
    last_req_id: u64 = 0,
    draft_graph: ?hal.AqlGraph = null,
    draft_graph_m: u32 = 0,
    draft_graph_is_stoch: bool = false,
    pos_patch_offs: [16]u32 = @splat(0),
    n_pos_patches: u8 = 0,
    anchor_patch_off: u32 = 0,
    sched: spec.AdaptiveSpecSchedule = .{
        .max_draft = MAX_DFLASH2_DRAFT,
        .ema_accept = 0.78,
        .initial_ema = 0.78,
        .decay = 0.85,
        .min_ema = 0.30,
        .cooldown_interval = 32,
        .probe_k = MAX_DFLASH2_DRAFT,
        .k7_ema = 0.30,
        .k5_ema = 2.0,
        .k4_ema = 2.0,
        .k3_ema = 2.0,
        .k2_ema = 2.0,
    },

    pub fn reset(self: *DFlash2SlotState) void {
        self.synced_pos = 0;
    }

    pub fn deinitGraph(self: *DFlash2SlotState) void {
        if (self.draft_graph) |*g| {
            g.deinit();
            self.draft_graph = null;
        }
        self.draft_graph_m = 0;
        self.n_pos_patches = 0;
        self.anchor_patch_off = 0;
    }
};

pub const DFlash2RankRuntime = struct {
    arena: arena_mod.VramArena,
    aux_hidden_buf: arena_mod.VramSlice,
    verify_final_h: arena_mod.VramSlice,
    verify_logits: arena_mod.VramSlice,
    verify_preds: arena_mod.VramSlice,
    verify_tp_val: arena_mod.VramSlice,
    verify_tp_idx: arena_mod.VramSlice,
    verify_argmax_val: arena_mod.VramSlice,
    verify_argmax_idx: arena_mod.VramSlice,
    snap_pools: [NUM_BANK_POOLS]arena_mod.VramSlice,
    snap_descs_buf: hal.GpuBuf,
    snap_descs_host: []abi.Hix2BatchCopyDesc,
    verify_preds_host: hal.GpuBuf,

    // Draft logits & top-k per rank (for TP=1 and TP>1 lm_head sharding)
    draft_logits_f32: arena_mod.VramSlice,
    topk_part_val: arena_mod.VramSlice,
    topk_part_idx: arena_mod.VramSlice,
    cand_ids: arena_mod.VramSlice,
    unary_logits: arena_mod.VramSlice,
    draft_h_masks: arena_mod.VramSlice,

    // Rank 0 draft backbone & selector buffers (zero size on peer ranks)
    kv_pager: ?KvPagerMod.KvPager = null,
    ctx_states: arena_mod.VramSlice = .{ .va = 0, .offset = 0, .size = 0 },
    ctx_normed: arena_mod.VramSlice = .{ .va = 0, .offset = 0, .size = 0 },
    ctx_k: arena_mod.VramSlice = .{ .va = 0, .offset = 0, .size = 0 },
    ctx_v: arena_mod.VramSlice = .{ .va = 0, .offset = 0, .size = 0 },
    q_tok_ids: arena_mod.VramSlice = .{ .va = 0, .offset = 0, .size = 0 },
    q_embed: arena_mod.VramSlice = .{ .va = 0, .offset = 0, .size = 0 },
    q_resid_f32: arena_mod.VramSlice = .{ .va = 0, .offset = 0, .size = 0 },
    q_h: arena_mod.VramSlice = .{ .va = 0, .offset = 0, .size = 0 },
    q_conv_delta: arena_mod.VramSlice = .{ .va = 0, .offset = 0, .size = 0 },
    q_conv_in: arena_mod.VramSlice = .{ .va = 0, .offset = 0, .size = 0 },
    q_conv_out_f32: arena_mod.VramSlice = .{ .va = 0, .offset = 0, .size = 0 },
    q_q: arena_mod.VramSlice = .{ .va = 0, .offset = 0, .size = 0 },
    q_k: arena_mod.VramSlice = .{ .va = 0, .offset = 0, .size = 0 },
    q_v: arena_mod.VramSlice = .{ .va = 0, .offset = 0, .size = 0 },
    q_q_prep: arena_mod.VramSlice = .{ .va = 0, .offset = 0, .size = 0 },
    q_attn_out: arena_mod.VramSlice = .{ .va = 0, .offset = 0, .size = 0 },
    q_proj_out: arena_mod.VramSlice = .{ .va = 0, .offset = 0, .size = 0 },
    q_gate: arena_mod.VramSlice = .{ .va = 0, .offset = 0, .size = 0 },
    q_up: arena_mod.VramSlice = .{ .va = 0, .offset = 0, .size = 0 },
    q_swiglu: arena_mod.VramSlice = .{ .va = 0, .offset = 0, .size = 0 },
    sel_hidden: arena_mod.VramSlice = .{ .va = 0, .offset = 0, .size = 0 },
    edge_scores: arena_mod.VramSlice = .{ .va = 0, .offset = 0, .size = 0 },
    draft_tokens_dev: arena_mod.VramSlice = .{ .va = 0, .offset = 0, .size = 0 },
    realized_scores_dev: arena_mod.VramSlice = .{ .va = 0, .offset = 0, .size = 0 },
    draft_toks_host: ?hal.GpuBuf = null,

    pub fn init(
        allocator: std.mem.Allocator,
        device: hal.DeviceHAL,
        dev_idx: u32,
        mem_kind: hal.MemKind,
        eng_cfg: types.Qwen4EngineConfig,
        df_cfg: df_weights.DFlash2Config,
        sh: types.Qwen4ShardingPlan,
        ref_slot: *const types.Qwen4SeqSlot,
        is_rank0: bool,
    ) !DFlash2RankRuntime {
        const H: usize = df_cfg.hidden_size;
        const I: usize = df_cfg.intermediate_size;
        const L: usize = df_cfg.num_hidden_layers;
        const M: usize = df_cfg.block_size;
        const K: usize = df_cfg.numDraftTokens();
        const q_rows: usize = @as(usize, df_cfg.num_attention_heads) * df_cfg.head_dim;
        const kv_rows: usize = @as(usize, df_cfg.num_key_value_heads) * df_cfg.head_dim;
        const conv_proj_dim: usize = df_cfg.convProjOutDim();
        const top_k: usize = df_cfg.selector_top_k;
        const rank: usize = df_cfg.selector_rank;
        const max_chunk: usize = @max(@as(usize, MAX_DFLASH2_VERIFY), @as(usize, eng_cfg.max_chunk));
        const max_slots: usize = @max(@as(usize, 1), eng_cfg.max_active_seqs);
        const v_loc: usize = @intCast(sh.vocab_local);
        const num_aux: usize = df_cfg.num_target_layers;

        var fixed_snap_stride: usize = 0;
        var max_snap_descs: usize = 0;
        const fixed_groups = [_][]const arena_mod.VramSlice{
            ref_slot.ple_conv_state,
            ref_slot.gdn_conv_state,
            ref_slot.gdn_rec_state,
            ref_slot.qsa_idx_k_ring,
        };
        for (fixed_groups) |arr| {
            for (arr) |s| {
                if (s.size > 0) {
                    max_snap_descs += (s.size + SNAP_COPY_CHUNK_BYTES - 1) / SNAP_COPY_CHUNK_BYTES;
                }
                fixed_snap_stride += std.mem.alignForward(usize, s.size, 256);
            }
        }

        const sz_aux = max_chunk * num_aux * H * 2;
        const sz_vfh = MAX_DFLASH2_VERIFY * H * 2;
        const sz_vlogits = MAX_DFLASH2_VERIFY * v_loc * 4;
        const sz_vpreds = MAX_DFLASH2_VERIFY * 4;
        const sz_vargmax = MAX_DFLASH2_VERIFY * 64 * 4;
        const sz_dlogits = K * v_loc * 4;
        const sz_tpart = K * 256 * MAX_TOPK * 4;
        const sz_cand = K * MAX_TOPK * 4;
        const sz_dmasks = K * H * 2;

        var kv_specs_buf: [16]KvPagerMod.KvLayerSpec = undefined;
        std.debug.assert(L <= kv_specs_buf.len);
        for (0..L) |li| kv_specs_buf[li] = .{ .window = df_cfg.sliding_window };
        const win_blocks_per_seq: usize = (df_cfg.sliding_window + RadixMod.BLOCK_SIZE - 1) / RadixMod.BLOCK_SIZE;
        const kv_blocks: usize = max_slots * win_blocks_per_seq;
        const kv_arena_bytes: usize = if (is_rank0)
            KvPagerMod.KvPager.requiredArenaBytes(
                .fp16,
                kv_specs_buf[0..L],
                max_slots,
                kv_blocks,
                eng_cfg.max_seq_len,
                df_cfg.num_key_value_heads,
                df_cfg.head_dim,
            )
        else
            0;

        var arena_bytes: usize = 64 * 1024 + kv_arena_bytes +
            NUM_BANK_POOLS * (std.mem.alignForward(usize, @max(fixed_snap_stride, 64), 256) + 256);
        const common_sz = [_]usize{
            sz_aux,
            sz_vfh,
            sz_vlogits,
            sz_vpreds,
            sz_vpreds,
            sz_vpreds,
            sz_vargmax,
            sz_vargmax,
            sz_dlogits,
            sz_tpart,
            sz_tpart,
            sz_cand,
            sz_cand,
            sz_dmasks,
        };
        for (common_sz) |sz| arena_bytes += std.mem.alignForward(usize, @max(sz, 64), 256) + 256;

        const sz_ctx_h = max_chunk * H * 2;
        const sz_ctx_kv = max_chunk * kv_rows * 2;
        const sz_q_tok = M * 4;
        const sz_q_h = M * H * 2;
        const sz_q_f32 = M * H * 4;
        const sz_q_delta = M * conv_proj_dim * 2;
        const sz_q_q = M * q_rows * 2;
        const sz_q_kv = M * kv_rows * 2;
        const sz_q_mlp = M * I * 2;
        const sz_sel_h = K * rank * 2;
        const sz_edge = K * top_k * top_k * 4;
        const sz_dtok = K * 4;
        const sz_rscores = K * top_k * 4;

        if (is_rank0) {
            const r0_sz = [_]usize{
                sz_ctx_h, sz_ctx_h, sz_ctx_kv, sz_ctx_kv,
                sz_q_tok, sz_q_h,   sz_q_f32,  sz_q_h,
                sz_q_delta, sz_q_h, sz_q_f32,
                sz_q_q,   sz_q_kv,  sz_q_kv,   sz_q_q, sz_q_q, sz_q_h,
                sz_q_mlp, sz_q_mlp, sz_q_mlp,
                sz_sel_h, sz_edge,  sz_dtok,   sz_rscores,
            };
            for (r0_sz) |sz| arena_bytes += std.mem.alignForward(usize, @max(sz, 64), 256) + 256;
        }

        const arena = try arena_mod.VramArena.init(device, dev_idx, arena_bytes, mem_kind);
        var self = DFlash2RankRuntime{
            .arena = arena,
            .aux_hidden_buf = undefined,
            .verify_final_h = undefined,
            .verify_logits = undefined,
            .verify_preds = undefined,
            .verify_tp_val = undefined,
            .verify_tp_idx = undefined,
            .verify_argmax_val = undefined,
            .verify_argmax_idx = undefined,
            .snap_pools = undefined,
            .snap_descs_buf = undefined,
            .snap_descs_host = undefined,
            .verify_preds_host = undefined,
            .draft_logits_f32 = undefined,
            .topk_part_val = undefined,
            .topk_part_idx = undefined,
            .cand_ids = undefined,
            .unary_logits = undefined,
            .draft_h_masks = undefined,
        };
        errdefer self.arena.deinit(device);

        self.aux_hidden_buf = try self.arena.alloc(@max(sz_aux, 64), 256);
        self.verify_final_h = try self.arena.alloc(@max(sz_vfh, 64), 256);
        self.verify_logits = try self.arena.alloc(@max(sz_vlogits, 64), 256);
        self.verify_preds = try self.arena.alloc(@max(sz_vpreds, 64), 256);
        self.verify_tp_val = try self.arena.alloc(@max(sz_vpreds, 64), 256);
        self.verify_tp_idx = try self.arena.alloc(@max(sz_vpreds, 64), 256);
        self.verify_argmax_val = try self.arena.alloc(@max(sz_vargmax, 64), 256);
        self.verify_argmax_idx = try self.arena.alloc(@max(sz_vargmax, 64), 256);
        for (0..NUM_BANK_POOLS) |bi| {
            self.snap_pools[bi] = try self.arena.alloc(@max(fixed_snap_stride, 64), 256);
        }
        self.draft_logits_f32 = try self.arena.alloc(@max(sz_dlogits, 64), 256);
        self.topk_part_val = try self.arena.alloc(@max(sz_tpart, 64), 256);
        self.topk_part_idx = try self.arena.alloc(@max(sz_tpart, 64), 256);
        self.cand_ids = try self.arena.alloc(@max(sz_cand, 64), 256);
        self.unary_logits = try self.arena.alloc(@max(sz_cand, 64), 256);
        self.draft_h_masks = try self.arena.alloc(@max(sz_dmasks, 64), 256);

        if (is_rank0) {
            self.kv_pager = try KvPagerMod.KvPager.init(
                allocator,
                device,
                &self.arena,
                .fp16,
                kv_specs_buf[0..L],
                max_slots,
                kv_blocks,
                eng_cfg.max_seq_len,
                df_cfg.num_key_value_heads,
                df_cfg.head_dim,
            );
            errdefer if (self.kv_pager) |*kp| kp.deinit();

            self.ctx_states = try self.arena.alloc(@max(sz_ctx_h, 64), 256);
            self.ctx_normed = try self.arena.alloc(@max(sz_ctx_h, 64), 256);
            self.ctx_k = try self.arena.alloc(@max(sz_ctx_kv, 64), 256);
            self.ctx_v = try self.arena.alloc(@max(sz_ctx_kv, 64), 256);
            self.q_tok_ids = try self.arena.alloc(@max(sz_q_tok, 64), 256);
            self.q_embed = try self.arena.alloc(@max(sz_q_h, 64), 256);
            self.q_resid_f32 = try self.arena.alloc(@max(sz_q_f32, 64), 256);
            self.q_h = try self.arena.alloc(@max(sz_q_h, 64), 256);
            self.q_conv_delta = try self.arena.alloc(@max(sz_q_delta, 64), 256);
            self.q_conv_in = try self.arena.alloc(@max(sz_q_h, 64), 256);
            self.q_conv_out_f32 = try self.arena.alloc(@max(sz_q_f32, 64), 256);
            self.q_q = try self.arena.alloc(@max(sz_q_q, 64), 256);
            self.q_k = try self.arena.alloc(@max(sz_q_kv, 64), 256);
            self.q_v = try self.arena.alloc(@max(sz_q_kv, 64), 256);
            self.q_q_prep = try self.arena.alloc(@max(sz_q_q, 64), 256);
            self.q_attn_out = try self.arena.alloc(@max(sz_q_q, 64), 256);
            self.q_proj_out = try self.arena.alloc(@max(sz_q_h, 64), 256);
            self.q_gate = try self.arena.alloc(@max(sz_q_mlp, 64), 256);
            self.q_up = try self.arena.alloc(@max(sz_q_mlp, 64), 256);
            self.q_swiglu = try self.arena.alloc(@max(sz_q_mlp, 64), 256);
            self.sel_hidden = try self.arena.alloc(@max(sz_sel_h, 64), 256);
            self.edge_scores = try self.arena.alloc(@max(sz_edge, 64), 256);
            self.draft_tokens_dev = try self.arena.alloc(@max(sz_dtok, 64), 256);
            self.realized_scores_dev = try self.arena.alloc(@max(sz_rscores, 64), 256);
            self.draft_toks_host = device.allocMem(dev_idx, 256, .host_pinned) catch null;
        }
        errdefer if (self.draft_toks_host) |b| device.freeMem(b);

        const desc_alloc_bytes = @max(@as(usize, 256), max_snap_descs * @sizeOf(abi.Hix2BatchCopyDesc));
        self.snap_descs_buf = try device.allocMem(dev_idx, desc_alloc_bytes, mem_kind);
        errdefer device.freeMem(self.snap_descs_buf);
        self.snap_descs_host = try allocator.alloc(abi.Hix2BatchCopyDesc, @max(max_snap_descs, 1));
        errdefer allocator.free(self.snap_descs_host);
        self.verify_preds_host = try device.allocMem(dev_idx, 256, .host_pinned);

        return self;
    }

    pub fn deinit(self: *DFlash2RankRuntime, allocator: std.mem.Allocator, device: hal.DeviceHAL) void {
        device.freeMem(self.verify_preds_host);
        allocator.free(self.snap_descs_host);
        device.freeMem(self.snap_descs_buf);
        if (self.draft_toks_host) |b| device.freeMem(b);
        if (self.kv_pager) |*kp| kp.deinit();
        self.arena.deinit(device);
    }

    pub fn submitBankStateCopy(
        self: *DFlash2RankRuntime,
        device: hal.DeviceHAL,
        q: hal.QueueHandle,
        batch_copy_u32: hal.KernelDesc,
        sl: *const types.Qwen4SeqSlot,
        bank: u8,
        is_save: bool,
        opts: hal.DispatchOpts,
    ) !void {
        if (bank == 0 or bank > NUM_BANK_POOLS) return;
        const pool_va = self.snap_pools[bank - 1].va;
        var n_descs: usize = 0;
        var off: usize = 0;
        const fixed_groups = [_][]const arena_mod.VramSlice{
            sl.ple_conv_state,
            sl.gdn_conv_state,
            sl.gdn_rec_state,
            sl.qsa_idx_k_ring,
        };
        for (fixed_groups) |arr| {
            for (arr) |s| {
                if (s.size > 0) {
                    const snap_va = pool_va + off;
                    var chunk_off: usize = 0;
                    while (chunk_off < s.size) {
                        const chunk_bytes = @min(SNAP_COPY_CHUNK_BYTES, s.size - chunk_off);
                        self.snap_descs_host[n_descs] = .{
                            .src_va = (if (is_save) s.va else snap_va) + chunk_off,
                            .dst_va = (if (is_save) snap_va else s.va) + chunk_off,
                            .count_u32 = @intCast(chunk_bytes / 4),
                            .pad = 0,
                        };
                        n_descs += 1;
                        chunk_off += chunk_bytes;
                    }
                }
                off += std.mem.alignForward(usize, s.size, 256);
            }
        }
        if (n_descs == 0) return;
        const bytes = n_descs * @sizeOf(abi.Hix2BatchCopyDesc);
        if (self.snap_descs_buf.host_ptr) |hp| {
            @memcpy(hp[0..bytes], std.mem.sliceAsBytes(self.snap_descs_host[0..n_descs]));
            asm volatile ("sfence" ::: .{ .memory = true });
        } else {
            try device.copyH2D(self.snap_descs_buf, 0, std.mem.sliceAsBytes(self.snap_descs_host[0..n_descs]));
        }
        const args = abi.Hix2BatchCopyArgs{
            .descs_va = self.snap_descs_buf.va,
            .num_descs = @intCast(n_descs),
            .pad = 0,
        };
        try device.submitKernelEx(q, batch_copy_u32, .{ @intCast(n_descs), 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&args), null, opts);
    }
};

pub const DFlash2Runtime = struct {
    allocator: std.mem.Allocator,
    weights: df_weights.DFlash2Weights,
    ranks: []DFlash2RankRuntime,
    slots: []DFlash2SlotState,
    verify_scratch: spec.VerifyScratch = .{},
    target_logits_host: []f32 = &.{},
    prng_state: u64 = 0xD71A_5420_91C3_4E55,
    prof_dflash2: bool = false,
    force_k0_ref: bool = false,
    active_bank_slot: ?usize = null,
    active_bank: u8 = 0,

    pub fn init(allocator: std.mem.Allocator, engine: anytype, model_spec: []const u8) !DFlash2Runtime {
        const mc = &engine.w.mc;
        var weights = try df_weights.DFlash2Weights.load(
            allocator,
            engine.device,
            0,
            engine.weightsMemKind(),
            model_spec,
            mc.hidden_size,
            mc.vocab_size,
        );
        errdefer weights.deinit();

        const num_layers: u32 = @intCast(engine.w.layers.len);
        for (weights.cfg.target_layer_ids[0..weights.cfg.num_target_layers]) |tid| {
            if (tid >= num_layers) return error.InvalidConfig;
        }

        const w: usize = @intCast(engine.tp_world);
        const ranks = try allocator.alloc(DFlash2RankRuntime, w);
        errdefer allocator.free(ranks);
        var inited: usize = 0;
        errdefer for (ranks[0..inited]) |*rr| rr.deinit(allocator, engine.device);

        for (0..w) |r| {
            const rk = engine.rankAt(r);
            ranks[r] = try DFlash2RankRuntime.init(
                allocator,
                engine.device,
                rk.dev_idx,
                engine.weightsMemKind(),
                engine.cfg,
                weights.cfg,
                rk.w.sh,
                &rk.slots[0],
                r == 0,
            );
            inited = r + 1;
        }

        const n_slots = @max(@as(usize, 1), engine.slots.len);
        const slots = try allocator.alloc(DFlash2SlotState, n_slots);
        for (slots) |*sl| sl.* = .{};

        engine.dflash2_num_aux = weights.cfg.num_target_layers;
        engine.dflash2_target_layers = @splat(0);
        @memcpy(engine.dflash2_target_layers[0..weights.cfg.target_layer_ids.len], &weights.cfg.target_layer_ids);
        for (0..w) |r| {
            engine.dflash2_aux_vas[r] = ranks[r].aux_hidden_buf.va;
        }

        return .{
            .allocator = allocator,
            .weights = weights,
            .ranks = ranks,
            .slots = slots,
            .prof_dflash2 = (std.c.getenv("HIX2_DFLASH2_PROF") != null),
        };
    }

    pub fn deinit(self: *DFlash2Runtime, device: hal.DeviceHAL) void {
        if (self.target_logits_host.len > 0) self.allocator.free(self.target_logits_host);
        self.verify_scratch.deinit(self.allocator);
        for (self.slots) |*sl| sl.deinitGraph();
        self.allocator.free(self.slots);
        for (self.ranks) |*rr| rr.deinit(self.allocator, device);
        self.allocator.free(self.ranks);
        self.weights.deinit();
    }

    pub fn resetSlot(self: *DFlash2Runtime, sl_idx: usize) void {
        if (self.active_bank_slot) |abs| {
            if (abs == sl_idx) {
                self.active_bank_slot = null;
                self.active_bank = 0;
            }
        }
        if (sl_idx < self.slots.len) {
            self.slots[sl_idx].reset();
            if (self.ranks[0].kv_pager) |*kp| kp.freeSequence(sl_idx);
        }
    }

    pub fn syncSlotBankToLive(self: *DFlash2Runtime, engine: anytype, sl_idx: usize) !void {
        if (self.active_bank_slot) |abs| {
            if (abs == sl_idx and self.active_bank != 0) {
                engine.stopMegaWorker();
                engine.stopVerifyMegaWorker();
                const bank = self.active_bank;
                const w: usize = @intCast(engine.tp_world);
                for (0..w) |r| {
                    const rk = engine.rankAt(r);
                    const rr = &self.ranks[r];
                    try rr.submitBankStateCopy(engine.device, rk.q, rk.k.batch_copy_u32, &rk.slots[sl_idx], bank, false, q_pipe);
                    try engine.device.submitBarrier(rk.q, &.{}, rk.sig);
                }
                for (0..w) |r| {
                    const rk = engine.rankAt(r);
                    try engine.device.waitSignal(rk.q, rk.sig, 10_000_000_000);
                }
                self.active_bank = 0;
            }
        }
    }

    pub fn syncAllDirtyBankToLive(self: *DFlash2Runtime, engine: anytype) !void {
        if (self.active_bank_slot) |abs| {
            if (self.active_bank != 0) {
                try self.syncSlotBankToLive(engine, abs);
            }
        }
    }

    fn ensureStochasticHostBuffer(self: *DFlash2Runtime, vocab_size: usize) !void {
        const need = MAX_DFLASH2_VERIFY * vocab_size;
        if (self.target_logits_host.len < need) {
            if (self.target_logits_host.len > 0) self.allocator.free(self.target_logits_host);
            self.target_logits_host = try self.allocator.alloc(f32, need);
        }
    }

    fn copyVerifyLogits(self: *DFlash2Runtime, engine: anytype, dst_full: []f32, m_rows: usize) !void {
        const vocab_size: usize = @intCast(engine.w.mc.vocab_size);
        std.debug.assert(dst_full.len >= m_rows * vocab_size);
        if (engine.tp_world == 1) {
            const v_loc: usize = engine.w.sh.vocab_local;
            const rr = &self.ranks[0];
            try rr.arena.copyOut(engine.device, std.mem.sliceAsBytes(dst_full[0 .. m_rows * v_loc]), .{
                .va = rr.verify_logits.va,
                .offset = rr.verify_logits.offset,
                .size = m_rows * v_loc * 4,
            });
            return;
        }
        const row_buf = try self.allocator.alloc(f32, vocab_size);
        defer self.allocator.free(row_buf);
        for (0..engine.tp_world) |r| {
            const rk = engine.rankAt(r);
            const rr = &self.ranks[r];
            const v_start: usize = rk.w.sh.vocab_start;
            const v_loc: usize = rk.w.sh.vocab_local;
            const tmp = row_buf[0..v_loc];
            for (0..m_rows) |row| {
                try rr.arena.copyOut(engine.device, std.mem.sliceAsBytes(tmp), .{
                    .va = rr.verify_logits.va + row * v_loc * 4,
                    .offset = rr.verify_logits.offset + row * v_loc * 4,
                    .size = v_loc * 4,
                });
                @memcpy(dst_full[row * vocab_size + v_start ..][0..v_loc], tmp);
            }
        }
    }

    fn submitMatrix(
        engine: anytype,
        rk: anytype,
        mat: df_weights.DFlash2Matrix,
        x_va: u64,
        out_va: u64,
        m_tokens: u32,
        out_is_f32: bool,
        opts: hal.DispatchOpts,
    ) !void {
        const gx = (mat.rows + 3) / 4;
        const gy = (m_tokens + 7) / 8;
        switch (mat.data) {
            .w8 => |w8| {
                const args = abi.Hix2Dflash2W8GemmArgs{
                    .x_va = x_va,
                    .w_u8_va = w8.q_u8.va,
                    .w_scale_va = w8.row_scale.va,
                    .out_va = out_va,
                    .m_tokens = m_tokens,
                    .n_rows = mat.rows,
                    .k_cols = mat.cols,
                    .ldx = mat.cols,
                    .ldo = mat.rows,
                    .out_is_f32 = if (out_is_f32) 1 else 0,
                };
                try engine.device.submitKernelEx(rk.q, rk.k.dflash2.w8_gemm, .{ gx, gy, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&args), null, opts);
            },
            .f16 => |w16| {
                const args = abi.Hix2Dflash2F16GemmArgs{
                    .x_va = x_va,
                    .w_va = w16.va,
                    .out_va = out_va,
                    .m_tokens = m_tokens,
                    .n_rows = mat.rows,
                    .k_cols = mat.cols,
                    .ldx = mat.cols,
                    .ldo = mat.rows,
                    .out_is_f32 = if (out_is_f32) 1 else 0,
                    .pad = 0,
                };
                try engine.device.submitKernelEx(rk.q, rk.k.dflash2.f16_gemm, .{ gx, gy, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&args), null, opts);
            },
        }
    }

    pub fn precomputeContextKv(
        self: *DFlash2Runtime,
        engine: anytype,
        sl_idx: usize,
        src_tok_off: usize,
        pos_start: u32,
        count: usize,
    ) !void {
        if (count == 0) return;
        const rk0 = engine.rankAt(0);
        const rr0 = &self.ranks[0];
        const cfg = &self.weights.cfg;
        const H: u32 = cfg.hidden_size;
        const num_aux: u32 = cfg.num_target_layers;
        const m: u32 = @intCast(count);

        const kp = &(rr0.kv_pager.?);
        try kp.ensureRangeAllLayers(sl_idx, pos_start, count);
        try kp.syncTablesToDevice(engine.device, &rr0.arena);

        const aux_va = rr0.aux_hidden_buf.va + @as(u64, src_tok_off) * @as(u64, num_aux) * @as(u64, H) * 2;
        try submitMatrix(engine, rk0, self.weights.fc, aux_va, rr0.ctx_states.va, m, false, q_pipe);

        const rn_args = abi.Hix2Dflash2RmsNormArgs{
            .x_va = rr0.ctx_states.va,
            .norm_w_va = self.weights.hidden_norm.va,
            .out_f16_va = rr0.ctx_normed.va,
            .m_tokens = m,
            .hidden_size = H,
            .x_is_f32 = 0,
            .eps = cfg.rms_norm_eps,
        };
        try engine.device.submitKernelEx(rk0.q, rk0.k.dflash2.rmsnorm, .{ m, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&rn_args), null, q_pipe);

        for (self.weights.layers, 0..) |lw, l| {
            try submitMatrix(engine, rk0, lw.k_proj, rr0.ctx_normed.va, rr0.ctx_k.va, m, false, q_pipe);
            try submitMatrix(engine, rk0, lw.v_proj, rr0.ctx_normed.va, rr0.ctx_v.va, m, false, q_par);
            const kv_prep = abi.Hix2Dflash2CtxKvPrepArgs{
                .k_in_va = rr0.ctx_k.va,
                .v_in_va = rr0.ctx_v.va,
                .k_norm_w_va = lw.k_norm.va,
                .kv_pool_va = kp.kv_pool_slices[l].va,
                .block_table_va = kp.blockTableVaForSeq(l, sl_idx),
                .m_tokens = m,
                .pos_start = pos_start,
                .num_kv_heads = cfg.num_key_value_heads,
                .head_dim = cfg.head_dim,
                .block_size = RadixMod.BLOCK_SIZE,
                .window_size = cfg.sliding_window,
                .rope_theta = cfg.rope_theta,
                .eps = cfg.rms_norm_eps,
            };
            try engine.device.submitKernelEx(rk0.q, rk0.k.dflash2.ctx_kv_prep, .{ m, cfg.num_key_value_heads, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&kv_prep), null, q_pipe);
        }
        try engine.device.submitBarrier(rk0.q, &.{}, rk0.sig);
        try engine.device.waitSignal(rk0.q, rk0.sig, 10_000_000_000);
    }

    pub fn syncPrefillChunk(
        self: *DFlash2Runtime,
        engine: anytype,
        sl: *const types.Qwen4SeqSlot,
        src_tok_off: usize,
        pos_start: u32,
        chunk_len: usize,
    ) !void {
        const ds = &self.slots[sl.slot_idx];
        if (ds.last_req_id != sl.req_id) {
            if (self.active_bank_slot) |abs| {
                if (abs == sl.slot_idx) {
                    self.active_bank_slot = null;
                    self.active_bank = 0;
                }
            }
            ds.last_req_id = sl.req_id;
            ds.sched.resetForRequest();
            ds.reset();
            if (self.ranks[0].kv_pager) |*kp| kp.freeSequence(sl.slot_idx);
        }
        if (pos_start != ds.synced_pos or chunk_len == 0) return;
        try self.precomputeContextKv(engine, sl.slot_idx, src_tok_off, pos_start, chunk_len);
        ds.synced_pos += chunk_len;
    }

    pub fn draftBlock(
        self: *DFlash2Runtime,
        engine: anytype,
        sl_idx: usize,
        anchor_tok: u32,
        pos_start: u32,
        is_stoch: bool,
        sampling: api.SamplingParams,
        out_draft_toks: *[MAX_DFLASH2_DRAFT]u32,
        out_cand_ids: *[MAX_DFLASH2_DRAFT * MAX_TOPK]u32,
        out_realized_scores: *[MAX_DFLASH2_DRAFT * MAX_TOPK]f32,
    ) !void {
        const rk0 = engine.rankAt(0);
        const rr0 = &self.ranks[0];
        const cfg = &self.weights.cfg;
        const H: u32 = cfg.hidden_size;
        const I: u32 = cfg.intermediate_size;
        const M: u32 = cfg.block_size;
        const K: u32 = cfg.numDraftTokens();
        const L: usize = cfg.num_hidden_layers;
        const conv_proj_dim: u32 = cfg.convProjOutDim();
        const top_k: u32 = cfg.selector_top_k;
        const rank: u32 = cfg.selector_rank;
        const kp = &(rr0.kv_pager.?);

        var q_toks: [MAX_DFLASH2_VERIFY]u32 = undefined;
        q_toks[0] = anchor_tok;
        for (1..M) |qi| q_toks[qi] = cfg.mask_token_id;
        try rr0.arena.copyIn(engine.device, rr0.q_tok_ids, std.mem.sliceAsBytes(q_toks[0..M]));

        try kp.ensureRangeAllLayers(sl_idx, pos_start, M);
        try kp.syncTablesToDevice(engine.device, &rr0.arena);

        const w: usize = @intCast(engine.tp_world);
        const ds = &self.slots[sl_idx];
        const use_graph = (w == 1 and engine.cfg.enable_graphs);
        var capturing_graph = false;
        var replayed_graph = false;
        errdefer if (capturing_graph) {
            engine.device.endGraphCapture(rk0.q) catch {};
            ds.deinitGraph();
        };

        if (use_graph) {
            if (ds.draft_graph) |*g| {
                if (ds.draft_graph_m == M and ds.draft_graph_is_stoch == is_stoch) {
                    if (g.kernarg_buf.host_ptr) |hp| {
                        for (ds.pos_patch_offs[0..ds.n_pos_patches]) |off| {
                            std.mem.writeInt(u32, hp[off..][0..4], pos_start, .little);
                        }
                        std.mem.writeInt(u32, hp[ds.anchor_patch_off..][0..4], anchor_tok, .little);
                        asm volatile ("sfence" ::: .{ .memory = true });
                    }
                    try engine.device.replayGraph(rk0.q, g, rk0.sig);
                    try engine.device.waitSignal(rk0.q, rk0.sig, 10_000_000_000);
                    replayed_graph = true;
                } else {
                    ds.deinitGraph();
                }
            }
            if (!replayed_graph) {
                ds.draft_graph = try hal.AqlGraph.init(self.allocator, engine.device, rk0.dev_idx, 32 * 1024);
                ds.draft_graph_m = M;
                ds.draft_graph_is_stoch = is_stoch;
                ds.n_pos_patches = 0;
                ds.anchor_patch_off = 0;
                try engine.device.beginGraphCapture(rk0.q, &(ds.draft_graph.?));
                capturing_graph = true;
            }
        }

        if (!replayed_graph) {
        const em_args = abi.Hix2Qwen4EmbedInt8Args{
            .tok_ids_va = rr0.q_tok_ids.va,
            .row_i8_va = rk0.w.embed_row_i8.va,
            .row_scale_va = rk0.w.embed_row_scale.va,
            .out_f16_va = rr0.q_embed.va,
            .m_tokens = M,
            .hidden_size = H,
            .vocab_size = engine.w.mc.vocab_size,
            .pad = 0,
        };
        try engine.device.submitKernelEx(rk0.q, rk0.k.embed_int8, .{ M, H / 256, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&em_args), null, q_pipe);

        const er_args = abi.Hix2Dflash2EmbedRmsNormArgs{
            .embed_va = rr0.q_embed.va,
            .norm_w_va = self.weights.layers[0].input_layernorm.va,
            .resid_f32_va = rr0.q_resid_f32.va,
            .out_f16_va = rr0.q_h.va,
            .m_tokens = M,
            .hidden_size = H,
            .eps = cfg.rms_norm_eps,
            .scale = cfg.input_embedding_scale,
        };
        try engine.device.submitKernelEx(rk0.q, rk0.k.dflash2.embed_rmsnorm, .{ M, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&er_args), null, q_pipe);

        const attn_scale: f32 = @floatCast(1.0 / @sqrt(@as(f64, @floatFromInt(cfg.head_dim))));
        for (self.weights.layers, 0..) |lw, l| {
            // Attention conv prepare
            try submitMatrix(engine, rk0, lw.attn_conv_proj, rr0.q_h.va, rr0.q_conv_delta.va, M, false, q_pipe);
            const ac_prep = abi.Hix2Dflash2GroupedConvArgs{
                .x_va = rr0.q_h.va,
                .delta_va = rr0.q_conv_delta.va,
                .base_va = lw.attn_conv_base.va,
                .out_va = rr0.q_conv_in.va,
                .m_tokens = M,
                .hidden_size = H,
                .block_size = M,
                .group_size = cfg.conv_group_size,
                .delta_stride = conv_proj_dim,
                .delta_side_off = 0,
                .out_is_f32 = 0,
                .pad = 0,
            };
            try engine.device.submitKernelEx(rk0.q, rk0.k.dflash2.grouped_conv, .{ M, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&ac_prep), null, q_pipe);

            // QKV projections + norm + RoPE + KV write
            try submitMatrix(engine, rk0, lw.q_proj, rr0.q_conv_in.va, rr0.q_q.va, M, false, q_pipe);
            try submitMatrix(engine, rk0, lw.k_proj, rr0.q_conv_in.va, rr0.q_k.va, M, false, q_par);
            try submitMatrix(engine, rk0, lw.v_proj, rr0.q_conv_in.va, rr0.q_v.va, M, false, q_par);

            const qkp = abi.Hix2Dflash2QkPrepArgs{
                .q_in_va = rr0.q_q.va,
                .k_in_va = rr0.q_k.va,
                .v_in_va = rr0.q_v.va,
                .q_norm_w_va = lw.q_norm.va,
                .k_norm_w_va = lw.k_norm.va,
                .q_out_va = rr0.q_q_prep.va,
                .kv_pool_va = kp.kv_pool_slices[l].va,
                .block_table_va = kp.blockTableVaForSeq(l, sl_idx),
                .m_tokens = M,
                .pos_start = pos_start,
                .num_q_heads = cfg.num_attention_heads,
                .num_kv_heads = cfg.num_key_value_heads,
                .head_dim = cfg.head_dim,
                .block_size = RadixMod.BLOCK_SIZE,
                .window_size = cfg.sliding_window,
                .rope_theta = cfg.rope_theta,
                .eps = cfg.rms_norm_eps,
                .pad = 0,
            };
            try engine.device.submitKernelEx(
                rk0.q,
                rk0.k.dflash2.qk_prep,
                .{ M, cfg.num_attention_heads + cfg.num_key_value_heads, 1 },
                .{ 64, 1, 1 },
                0,
                std.mem.asBytes(&qkp),
                null,
                q_pipe,
            );
            if (capturing_graph) {
                if (ds.draft_graph) |*g| {
                    if (ds.n_pos_patches < ds.pos_patch_offs.len) {
                        ds.pos_patch_offs[ds.n_pos_patches] = @intCast(@as(usize, g.last_ka_off) + @offsetOf(abi.Hix2Dflash2QkPrepArgs, "pos_start"));
                        ds.n_pos_patches += 1;
                    }
                }
            }

            // GQA Attention
            const attn_args = abi.Hix2Dflash2AttnArgs{
                .q_va = rr0.q_q_prep.va,
                .kv_pool_va = kp.kv_pool_slices[l].va,
                .block_table_va = kp.blockTableVaForSeq(l, sl_idx),
                .out_va = rr0.q_attn_out.va,
                .m_tokens = M,
                .pos_start = pos_start,
                .num_q_heads = cfg.num_attention_heads,
                .num_kv_heads = cfg.num_key_value_heads,
                .head_dim = cfg.head_dim,
                .block_size = RadixMod.BLOCK_SIZE,
                .window_size = cfg.sliding_window,
                .is_causal = if (cfg.is_causal) 1 else 0,
                .attn_scale = attn_scale,
                .pad = 0,
            };
            try engine.device.submitKernelEx(rk0.q, rk0.k.dflash2.attn, .{ M, cfg.num_attention_heads, 1 }, .{ 32, 1, 1 }, 0, std.mem.asBytes(&attn_args), null, q_pipe);
            if (capturing_graph) {
                if (ds.draft_graph) |*g| {
                    if (ds.n_pos_patches < ds.pos_patch_offs.len) {
                        ds.pos_patch_offs[ds.n_pos_patches] = @intCast(@as(usize, g.last_ka_off) + @offsetOf(abi.Hix2Dflash2AttnArgs, "pos_start"));
                        ds.n_pos_patches += 1;
                    }
                }
            }

            // O proj + attention conv finish + fused FP32 add & post_attention_layernorm
            try submitMatrix(engine, rk0, lw.o_proj, rr0.q_attn_out.va, rr0.q_proj_out.va, M, false, q_pipe);
            const ac_fin = abi.Hix2Dflash2GroupedConvArgs{
                .x_va = rr0.q_proj_out.va,
                .delta_va = rr0.q_conv_delta.va,
                .base_va = lw.attn_conv_base.va + @as(u64, cfg.conv_kernel_size) * @as(u64, H) * 2,
                .out_va = rr0.q_conv_out_f32.va,
                .m_tokens = M,
                .hidden_size = H,
                .block_size = M,
                .group_size = cfg.conv_group_size,
                .delta_stride = conv_proj_dim,
                .delta_side_off = conv_proj_dim / 2,
                .out_is_f32 = 1,
                .pad = 0,
            };
            try engine.device.submitKernelEx(rk0.q, rk0.k.dflash2.grouped_conv, .{ M, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&ac_fin), null, q_pipe);

            const pan_args = abi.Hix2Dflash2AddRmsNormArgs{
                .delta_f32_va = rr0.q_conv_out_f32.va,
                .resid_f32_va = rr0.q_resid_f32.va,
                .norm_w_va = lw.post_attention_layernorm.va,
                .out_f16_va = rr0.q_h.va,
                .m_tokens = M,
                .hidden_size = H,
                .eps = cfg.rms_norm_eps,
                .pad = 0,
            };
            try engine.device.submitKernelEx(rk0.q, rk0.k.dflash2.add_rmsnorm, .{ M, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&pan_args), null, q_pipe);

            // MLP conv prepare
            try submitMatrix(engine, rk0, lw.mlp_conv_proj, rr0.q_h.va, rr0.q_conv_delta.va, M, false, q_pipe);
            const mc_prep = abi.Hix2Dflash2GroupedConvArgs{
                .x_va = rr0.q_h.va,
                .delta_va = rr0.q_conv_delta.va,
                .base_va = lw.mlp_conv_base.va,
                .out_va = rr0.q_conv_in.va,
                .m_tokens = M,
                .hidden_size = H,
                .block_size = M,
                .group_size = cfg.conv_group_size,
                .delta_stride = conv_proj_dim,
                .delta_side_off = 0,
                .out_is_f32 = 0,
                .pad = 0,
            };
            try engine.device.submitKernelEx(rk0.q, rk0.k.dflash2.grouped_conv, .{ M, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&mc_prep), null, q_pipe);

            // SwiGLU MLP
            try submitMatrix(engine, rk0, lw.gate_proj, rr0.q_conv_in.va, rr0.q_gate.va, M, false, q_pipe);
            try submitMatrix(engine, rk0, lw.up_proj, rr0.q_conv_in.va, rr0.q_up.va, M, false, q_par);
            const sw_args = abi.Hix2Dflash2SwigluArgs{
                .gate_va = rr0.q_gate.va,
                .up_va = rr0.q_up.va,
                .out_va = rr0.q_swiglu.va,
                .n_elems = M * I,
                .pad = 0,
            };
            try engine.device.submitKernelEx(rk0.q, rk0.k.dflash2.swiglu, .{ (M * I + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&sw_args), null, q_pipe);
            try submitMatrix(engine, rk0, lw.down_proj, rr0.q_swiglu.va, rr0.q_proj_out.va, M, false, q_pipe);

            // MLP conv finish + fused FP32 add & next layer input_layernorm (or final norm)
            const mc_fin = abi.Hix2Dflash2GroupedConvArgs{
                .x_va = rr0.q_proj_out.va,
                .delta_va = rr0.q_conv_delta.va,
                .base_va = lw.mlp_conv_base.va + @as(u64, cfg.conv_kernel_size) * @as(u64, H) * 2,
                .out_va = rr0.q_conv_out_f32.va,
                .m_tokens = M,
                .hidden_size = H,
                .block_size = M,
                .group_size = cfg.conv_group_size,
                .delta_stride = conv_proj_dim,
                .delta_side_off = conv_proj_dim / 2,
                .out_is_f32 = 1,
                .pad = 0,
            };
            try engine.device.submitKernelEx(rk0.q, rk0.k.dflash2.grouped_conv, .{ M, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&mc_fin), null, q_pipe);

            const next_nw_va: u64 = if (l + 1 < L) self.weights.layers[l + 1].input_layernorm.va else self.weights.norm.va;
            const nxt_args = abi.Hix2Dflash2AddRmsNormArgs{
                .delta_f32_va = rr0.q_conv_out_f32.va,
                .resid_f32_va = rr0.q_resid_f32.va,
                .norm_w_va = next_nw_va,
                .out_f16_va = rr0.q_h.va,
                .m_tokens = M,
                .hidden_size = H,
                .eps = cfg.rms_norm_eps,
                .pad = 0,
            };
            try engine.device.submitKernelEx(rk0.q, rk0.k.dflash2.add_rmsnorm, .{ M, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&nxt_args), null, q_pipe);
        }

        // Mask slot hidden states: rows 1..M-1 (`K` tokens)
        const q_h_masks_va: u64 = rr0.q_h.va + @as(u64, H) * 2;
        if (w == 1) {
            const v_loc: u32 = rk0.w.sh.vocab_local;
            const eff_vocab: u32 = @min(cfg.vocab_size, v_loc);
            try forward.submitV5Dense(engine, rk0, q_h_masks_va, rk0.w.lm_head, rr0.draft_logits_f32.va, K, v_loc, true);
            const num_parts: u32 = @min(@as(u32, 256), @max(@as(u32, 1), (eff_vocab + 1023) / 1024));
            const tk_args = abi.Hix2Dflash2TopkArgs{
                .logits_va = rr0.draft_logits_f32.va,
                .part_val_va = rr0.topk_part_val.va,
                .part_idx_va = rr0.topk_part_idx.va,
                .out_ids_va = rr0.cand_ids.va,
                .out_vals_va = rr0.unary_logits.va,
                .vocab_size = eff_vocab,
                .num_steps = K,
                .num_parts = num_parts,
                .top_k = top_k,
                .output_multiplier = cfg.output_multiplier,
                .softcap = cfg.final_logit_softcapping,
            };
            try engine.device.submitKernelEx(rk0.q, rk0.k.dflash2.topk16_part, .{ num_parts, K, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&tk_args), null, q_pipe);
            try engine.device.submitKernelEx(rk0.q, rk0.k.dflash2.topk16_final, .{ 1, K, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&tk_args), null, q_pipe);
        } else {
            // TP > 1: replicate K * H * 2 mask hidden states, compute local top-16 per rank, merge on host.
            var mask_h_host: [MAX_DFLASH2_DRAFT * 4096]u16 = undefined;
            const mask_bytes = @as(usize, K) * @as(usize, H) * 2;
            std.debug.assert(K * H <= mask_h_host.len);
            try engine.device.submitBarrier(rk0.q, &.{}, rk0.sig);
            try engine.device.waitSignal(rk0.q, rk0.sig, 10_000_000_000);
            try rr0.arena.copyOut(engine.device, std.mem.sliceAsBytes(mask_h_host[0 .. K * H]), .{
                .va = q_h_masks_va,
                .offset = rr0.q_h.offset + @as(usize, H) * 2,
                .size = mask_bytes,
            });
            for (0..w) |r| {
                const rk = engine.rankAt(r);
                const rr = &self.ranks[r];
                if (r > 0) {
                    try rr.arena.copyIn(engine.device, rr.draft_h_masks, std.mem.sliceAsBytes(mask_h_host[0 .. K * H]));
                }
                const h_va = if (r == 0) q_h_masks_va else rr.draft_h_masks.va;
                const v_loc: u32 = rk.w.sh.vocab_local;
                try forward.submitV5Dense(engine, rk, h_va, rk.w.lm_head, rr.draft_logits_f32.va, K, v_loc, true);
                const num_parts: u32 = @min(@as(u32, 256), @max(@as(u32, 1), (v_loc + 1023) / 1024));
                const tk_args = abi.Hix2Dflash2TopkArgs{
                    .logits_va = rr.draft_logits_f32.va,
                    .part_val_va = rr.topk_part_val.va,
                    .part_idx_va = rr.topk_part_idx.va,
                    .out_ids_va = rr.cand_ids.va,
                    .out_vals_va = rr.unary_logits.va,
                    .vocab_size = v_loc,
                    .num_steps = K,
                    .num_parts = num_parts,
                    .top_k = top_k,
                    .output_multiplier = cfg.output_multiplier,
                    .softcap = cfg.final_logit_softcapping,
                };
                try engine.device.submitKernelEx(rk.q, rk.k.dflash2.topk16_part, .{ num_parts, K, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&tk_args), null, q_pipe);
                try engine.device.submitKernelEx(rk.q, rk.k.dflash2.topk16_final, .{ 1, K, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&tk_args), null, q_pipe);
                try engine.device.submitBarrier(rk.q, &.{}, rk.sig);
            }
            var rank_ids: [abi.HIX2_TP_MAX_WORLD][MAX_DFLASH2_DRAFT * MAX_TOPK]u32 = undefined;
            var rank_vals: [abi.HIX2_TP_MAX_WORLD][MAX_DFLASH2_DRAFT * MAX_TOPK]f32 = undefined;
            const n_cands = @as(usize, K) * @as(usize, top_k);
            for (0..w) |r| {
                const rk = engine.rankAt(r);
                const rr = &self.ranks[r];
                try engine.device.waitSignal(rk.q, rk.sig, 10_000_000_000);
                try rr.arena.copyOut(engine.device, std.mem.sliceAsBytes(rank_ids[r][0..n_cands]), .{
                    .va = rr.cand_ids.va,
                    .offset = rr.cand_ids.offset,
                    .size = n_cands * 4,
                });
                try rr.arena.copyOut(engine.device, std.mem.sliceAsBytes(rank_vals[r][0..n_cands]), .{
                    .va = rr.unary_logits.va,
                    .offset = rr.unary_logits.offset,
                    .size = n_cands * 4,
                });
            }
            var merged_ids: [MAX_DFLASH2_DRAFT * MAX_TOPK]u32 = undefined;
            var merged_vals: [MAX_DFLASH2_DRAFT * MAX_TOPK]f32 = undefined;
            for (0..K) |s| {
                var pos_r: [abi.HIX2_TP_MAX_WORLD]usize = @splat(0);
                for (0..top_k) |ki| {
                    var best_r: usize = 0;
                    var best_v: f32 = -1.0e38;
                    var best_id: u32 = std.math.maxInt(u32);
                    for (0..w) |r| {
                        if (pos_r[r] >= top_k) continue;
                        const idx = s * top_k + pos_r[r];
                        const gid = engine.rankAt(r).w.sh.vocab_start + rank_ids[r][idx];
                        if (gid >= cfg.vocab_size) continue;
                        const gv = rank_vals[r][idx];
                        if (gv > best_v or (gv == best_v and gid < best_id)) {
                            best_v = gv;
                            best_id = gid;
                            best_r = r;
                        }
                    }
                    merged_ids[s * top_k + ki] = best_id;
                    merged_vals[s * top_k + ki] = best_v;
                    pos_r[best_r] += 1;
                }
            }
            try rr0.arena.copyIn(engine.device, .{ .va = rr0.cand_ids.va, .offset = rr0.cand_ids.offset, .size = n_cands * 4 }, std.mem.sliceAsBytes(merged_ids[0..n_cands]));
            try rr0.arena.copyIn(engine.device, .{ .va = rr0.unary_logits.va, .offset = rr0.unary_logits.offset, .size = n_cands * 4 }, std.mem.sliceAsBytes(merged_vals[0..n_cands]));
        }

        // Candidate selector projection & edge scoring
        try submitMatrix(engine, rk0, self.weights.selector_hidden_proj, q_h_masks_va, rr0.sel_hidden.va, K, false, q_pipe);
        const pred_va: u64 = switch (self.weights.selector_pred_cb.data) {
            .w8 => |w8| w8.q_u8.va,
            .f16 => |f| f.va,
        };
        const pred_sc_va: u64 = switch (self.weights.selector_pred_cb.data) {
            .w8 => |w8| w8.row_scale.va,
            .f16 => 0,
        };
        const succ_va: u64 = switch (self.weights.selector_succ_cb.data) {
            .w8 => |w8| w8.q_u8.va,
            .f16 => |f| f.va,
        };
        const succ_sc_va: u64 = switch (self.weights.selector_succ_cb.data) {
            .w8 => |w8| w8.row_scale.va,
            .f16 => 0,
        };
        const se_args = abi.Hix2Dflash2ScoreEdgesArgs{
            .pred_cb_va = pred_va,
            .pred_scale_va = pred_sc_va,
            .succ_cb_va = succ_va,
            .succ_scale_va = succ_sc_va,
            .cand_ids_va = rr0.cand_ids.va,
            .unary_va = rr0.unary_logits.va,
            .hidden_va = rr0.sel_hidden.va,
            .out_scores_va = rr0.edge_scores.va,
            .vocab_size = cfg.vocab_size,
            .num_steps = K,
            .top_k = top_k,
            .rank = rank,
            .anchor_tok = anchor_tok,
            .pad = 0,
        };
        try engine.device.submitKernelEx(rk0.q, rk0.k.dflash2.score_edges, .{ K, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&se_args), null, q_pipe);
        if (capturing_graph) {
            if (ds.draft_graph) |*g| {
                ds.anchor_patch_off = @intCast(@as(usize, g.last_ka_off) + @offsetOf(abi.Hix2Dflash2ScoreEdgesArgs, "anchor_tok"));
            }
        }

        if (!is_stoch) {
            const walk_out_va = if (rr0.draft_toks_host) |b| b.va else rr0.draft_tokens_dev.va;
            const sw_args = abi.Hix2Dflash2SelectorWalkArgs{
                .scores_va = rr0.edge_scores.va,
                .cand_ids_va = rr0.cand_ids.va,
                .out_tokens_va = walk_out_va,
                .out_realized_va = 0,
                .num_steps = K,
                .top_k = top_k,
                .pad0 = 0,
                .pad1 = 0,
            };
            try engine.device.submitKernelEx(rk0.q, rk0.k.dflash2.selector_walk, .{ 1, 1, 1 }, .{ 32, 1, 1 }, 0, std.mem.asBytes(&sw_args), null, q_pipe);
        }
        if (capturing_graph) {
            try engine.device.endGraphCapture(rk0.q);
            capturing_graph = false;
            try engine.device.replayGraph(rk0.q, &(ds.draft_graph.?), rk0.sig);
            try engine.device.waitSignal(rk0.q, rk0.sig, 10_000_000_000);
        } else {
            try engine.device.submitBarrier(rk0.q, &.{}, rk0.sig);
            try engine.device.waitSignal(rk0.q, rk0.sig, 10_000_000_000);
        }
        } // end if (!replayed_graph)

        if (!is_stoch) {
            if (rr0.draft_toks_host) |b| {
                asm volatile ("lfence" ::: .{ .memory = true });
                const ptr: [*]const u32 = @ptrCast(@alignCast(b.host_ptr.?));
                @memcpy(out_draft_toks[0..K], ptr[0..K]);
            } else {
                try rr0.arena.copyOut(engine.device, std.mem.sliceAsBytes(out_draft_toks[0..K]), .{
                    .va = rr0.draft_tokens_dev.va,
                    .offset = rr0.draft_tokens_dev.offset,
                    .size = @as(usize, K) * 4,
                });
            }
        } else {
            var host_scores: [MAX_DFLASH2_DRAFT * MAX_TOPK * MAX_TOPK]f32 = undefined;
            const n_cands = @as(usize, K) * @as(usize, top_k);
            const n_scores = n_cands * @as(usize, top_k);
            try rr0.arena.copyOut(engine.device, std.mem.sliceAsBytes(host_scores[0..n_scores]), .{
                .va = rr0.edge_scores.va,
                .offset = rr0.edge_scores.offset,
                .size = n_scores * 4,
            });
            try rr0.arena.copyOut(engine.device, std.mem.sliceAsBytes(out_cand_ids[0..n_cands]), .{
                .va = rr0.cand_ids.va,
                .offset = rr0.cand_ids.offset,
                .size = n_cands * 4,
            });

            var q_probs: [MAX_TOPK]f64 = undefined;
            var q_tmp_idx: [MAX_TOPK]usize = undefined;
            var prev_idx: usize = 0;
            for (0..K) |s| {
                const s_row = host_scores[(s * top_k + prev_idx) * top_k ..][0..top_k];
                @memcpy(out_realized_scores[s * top_k ..][0..top_k], s_row);
                spec.softmaxTempF64(s_row, @floatCast(sampling.temperature), q_probs[0..top_k]);
                spec.applyTopKTopP(q_probs[0..top_k], sampling.top_k, @floatCast(sampling.top_p), q_tmp_idx[0..top_k]);
                const picked = spec.sampleCategorical(q_probs[0..top_k], &self.prng_state);
                out_draft_toks[s] = out_cand_ids[s * top_k + picked];
                prev_idx = picked;
            }
        }
    }

    pub fn runDecodeSpecStep(
        self: *DFlash2Runtime,
        engine: anytype,
        sl: *types.Qwen4SeqSlot,
    ) !bool {
        const ds = &self.slots[sl.slot_idx];
        if (ds.synced_pos != sl.processed_pos) return false;

        const rem_toks: usize = sl.sampling.max_tokens -| sl.generated_count;
        const rem_seq: usize = engine.cfg.max_seq_len -| (sl.history.items.len + 1);
        const max_room: usize = @min(rem_toks, rem_seq);
        const max_draft_cfg: usize = self.weights.cfg.numDraftTokens();
        if (max_room <= 1 or sl.processed_pos + MAX_DFLASH2_VERIFY + 2 >= engine.cfg.max_seq_len) return false;
        if (engine.cfg.max_chunk < 2) return false;

        const k_sched: u32 = if (self.force_k0_ref) 0 else ds.sched.stepSelectK(1);
        const w: usize = @intCast(engine.tp_world);
        const vocab_size: usize = @intCast(engine.w.mc.vocab_size);
        const is_stoch = (sl.sampling.temperature > 0.0);
        if (is_stoch) try self.ensureStochasticHostBuffer(vocab_size);

        if (k_sched == 0) {
            const pos_before = sl.processed_pos;
            if (engine.kv_pager) |_| {
                const cur_blks = (pos_before + RadixMod.BLOCK_SIZE - 1) / RadixMod.BLOCK_SIZE;
                const end_blks = (pos_before + 1 + RadixMod.BLOCK_SIZE - 1) / RadixMod.BLOCK_SIZE;
                const need = end_blks -| cur_blks;
                if (need > 0) {
                    const ok = try engine.ensureKvBudgetForSlot(need, sl.slot_idx);
                    if (!ok) return false;
                }
                try engine.ensureRangeAllRanks(sl.slot_idx, pos_before, 1);
            }
            const prev_tok = sl.history.items[sl.history.items.len - 1 .. sl.history.items.len];
            var out_tok: [1]u32 = .{0};
            engine.dflash2_capture_active = true;
            defer engine.dflash2_capture_active = false;
            engine.batch_items[0] = .{
                .sl = sl,
                .tokens = prev_tok,
                .pos_start = @intCast(pos_before),
                .do_sample = true,
                .sampling = sl.sampling,
            };
            try engine.forwardBatch(engine.batch_items[0..1], &out_tok);
            sl.processed_pos += 1;
            engine.total_decode_steps += 1;
            const next_tok = out_tok[0];
            try engine.recordGeneratedToken(sl, next_tok);
            if (sl.in_use and sl.req_id == ds.last_req_id) {
                try self.precomputeContextKv(engine, sl.slot_idx, 0, @intCast(pos_before), 1);
                ds.synced_pos = pos_before + 1;
                if (engine.cfg.decode_snapshot_interval > 0 and sl.processed_pos % engine.cfg.decode_snapshot_interval == 0) {
                    try engine.captureRadixPrefix(sl);
                }
            } else {
                ds.reset();
            }
            return true;
        }

        const k_draft: usize = @min(max_draft_cfg, @min(max_room - 1, @as(usize, engine.cfg.max_chunk) - 1));
        const ver_n: usize = k_draft + 1;
        const pos_before = sl.processed_pos;
        const anchor_tok = sl.history.items[sl.history.items.len - 1];

        const t0 = if (self.prof_dflash2) util.common.nowNs() else 0;
        var draft_toks: [MAX_DFLASH2_DRAFT]u32 = @splat(0);
        var cand_ids_host: [MAX_DFLASH2_DRAFT * MAX_TOPK]u32 = @splat(0);
        var realized_scores_host: [MAX_DFLASH2_DRAFT * MAX_TOPK]f32 = @splat(0);
        try self.draftBlock(
            engine,
            sl.slot_idx,
            anchor_tok,
            @intCast(pos_before),
            is_stoch,
            sl.sampling,
            &draft_toks,
            &cand_ids_host,
            &realized_scores_host,
        );
        const t_after_draft = if (self.prof_dflash2) util.common.nowNs() else 0;

        if (engine.kv_pager) |_| {
            const cur_blks = (pos_before + RadixMod.BLOCK_SIZE - 1) / RadixMod.BLOCK_SIZE;
            const end_blks = (pos_before + ver_n + RadixMod.BLOCK_SIZE - 1) / RadixMod.BLOCK_SIZE;
            const need = end_blks -| cur_blks;
            if (need > 0) {
                const ok = try engine.ensureKvBudgetForSlot(need, sl.slot_idx);
                if (!ok) return false;
            }
            try engine.ensureRangeAllRanks(sl.slot_idx, pos_before, ver_n);
        }

        const mc = &engine.w.mc;
        const use_banked_verify: bool = (ver_n <= NUM_VERIFY_BANKS and
            engine.w.expert_pager == null and
            engine.qsa_ws == null and
            sl.mrope_pos.len == 0 and
            sl.vis_emb.len == 0 and
            sl.rope_delta == 0 and
            (engine.w.num_ple_layers == 0 or (mc.ple_conv_kernel_size -| 1) * @max(@as(u32, 1), mc.ngram_size) <= 16) and
            mc.indexer_compress_ratio <= 16);

        var base_bank: u8 = 0;
        var snap_pool_vas: [abi.HIX2_TP_MAX_WORLD][7]u64 = @splat(@splat(0));
        if (use_banked_verify) {
            if (self.active_bank_slot) |abs| {
                if (abs != sl.slot_idx) {
                    try self.syncSlotBankToLive(engine, abs);
                }
            }
            self.active_bank_slot = sl.slot_idx;
            base_bank = self.active_bank;
            for (0..w) |r| {
                const rr = &self.ranks[r];
                for (0..NUM_BANK_POOLS) |bi| {
                    snap_pool_vas[r][bi] = rr.snap_pools[bi].va;
                }
            }
        } else {
            try self.syncSlotBankToLive(engine, sl.slot_idx);
            // Snapshot target non-KV slot state before batched verify.
            for (0..w) |r| {
                const rk = engine.rankAt(r);
                const rr = &self.ranks[r];
                try rr.submitBankStateCopy(engine.device, rk.q, rk.k.batch_copy_u32, &rk.slots[sl.slot_idx], 1, true, q_pipe);
            }
        }

        var ver_in: [MAX_DFLASH2_VERIFY]u32 = undefined;
        ver_in[0] = anchor_tok;
        @memcpy(ver_in[1..ver_n], draft_toks[0..k_draft]);

        const orig_hist_len = sl.history.items.len;
        try sl.history.appendSlice(engine.allocator, draft_toks[0..k_draft]);
        errdefer sl.history.items.len = orig_hist_len;

        engine.dflash2_capture_active = true;
        defer engine.dflash2_capture_active = false;
        engine.batch_items[0] = .{
            .sl = sl,
            .tokens = ver_in[0..ver_n],
            .pos_start = @intCast(pos_before),
            .do_sample = false,
            .sampling = sl.sampling,
        };
        var v_preds_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
        var v_final_h_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
        var v_logits_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
        var v_ap_val_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
        var v_ap_idx_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
        var v_tp_val_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
        var v_tp_idx_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
        for (0..w) |r| {
            const rr = &self.ranks[r];
            v_preds_vas[r] = if (r == 0 and rr.verify_preds_host.host_ptr != null) rr.verify_preds_host.va else rr.verify_preds.va;
            v_final_h_vas[r] = rr.verify_final_h.va;
            v_logits_vas[r] = rr.verify_logits.va;
            v_ap_val_vas[r] = rr.verify_argmax_val.va;
            v_ap_idx_vas[r] = rr.verify_argmax_idx.va;
            v_tp_val_vas[r] = rr.verify_tp_val.va;
            v_tp_idx_vas[r] = rr.verify_tp_idx.va;
        }
        try forward.forwardBatchVerify(engine, engine.batch_items[0..1], .{
            .need_full_logits = is_stoch,
            .preds_vas = v_preds_vas,
            .final_h_vas = v_final_h_vas,
            .logits_vas = v_logits_vas,
            .argmax_part_val_vas = v_ap_val_vas,
            .argmax_part_idx_vas = v_ap_idx_vas,
            .tp_val_vas = v_tp_val_vas,
            .tp_idx_vas = v_tp_idx_vas,
            .base_bank = base_bank,
            .num_banks = if (use_banked_verify) NUM_VERIFY_BANKS else 0,
            .snap_pool_vas = snap_pool_vas,
        });
        const t_after_verify = if (self.prof_dflash2) util.common.nowNs() else 0;

        var ver_preds: [MAX_DFLASH2_VERIFY]u32 = @splat(0);
        var n_accepted: usize = 0;
        var bonus_or_fix_tok: u32 = 0;
        if (!is_stoch) {
            const rr0 = &self.ranks[0];
            if (rr0.verify_preds_host.host_ptr) |hp| {
                asm volatile ("lfence" ::: .{ .memory = true });
                const p_ptr: [*]const u32 = @ptrCast(@alignCast(hp));
                @memcpy(ver_preds[0..ver_n], p_ptr[0..ver_n]);
            } else {
                try rr0.arena.copyOut(engine.device, std.mem.sliceAsBytes(ver_preds[0..ver_n]), .{
                    .va = rr0.verify_preds.va,
                    .offset = rr0.verify_preds.offset,
                    .size = ver_n * 4,
                });
            }
            var acc: usize = 0;
            while (acc < k_draft) : (acc += 1) {
                if (ver_preds[acc] != draft_toks[acc]) break;
            }
            n_accepted = acc;
            bonus_or_fix_tok = ver_preds[n_accepted];
        } else {
            const top_k: usize = self.weights.cfg.selector_top_k;
            const t_logits = self.target_logits_host[0 .. ver_n * vocab_size];
            try self.copyVerifyLogits(engine, t_logits, ver_n);
            const vres = try spec.verifyStochasticSparseTopKWithScratch(
                self.allocator,
                &self.verify_scratch,
                draft_toks[0..k_draft],
                cand_ids_host[0 .. k_draft * top_k],
                realized_scores_host[0 .. k_draft * top_k],
                top_k,
                t_logits,
                vocab_size,
                engine.w.mc.final_logit_softcapping,
                @floatCast(sl.sampling.temperature),
                sl.sampling.top_k,
                @floatCast(sl.sampling.top_p),
                &self.prng_state,
            );
            n_accepted = vres.n_accepted;
            bonus_or_fix_tok = vres.bonus_or_fix_tok;
        }

        const commit_n: usize = n_accepted + 1;
        engine.total_spec_steps += 1;
        engine.total_spec_proposed += k_draft;
        engine.total_spec_accepted += n_accepted;
        if (engine.prof) |p| p.onSpecStep(sl.req_id, k_draft, n_accepted);
        ds.sched.observe(@intCast(n_accepted), @intCast(k_draft));

        if (use_banked_verify) {
            if (commit_n < ver_n) {
                engine.truncateSequenceAllRanks(sl.slot_idx, pos_before + commit_n);
            }
            self.active_bank = @intCast((@as(u16, base_bank) + @as(u16, @intCast(n_accepted))) % NUM_VERIFY_BANKS);
        } else if (commit_n < ver_n) {
            sl.history.items.len = orig_hist_len + n_accepted;
            for (0..w) |r| {
                const rk = engine.rankAt(r);
                const rr = &self.ranks[r];
                try rr.submitBankStateCopy(engine.device, rk.q, rk.k.batch_copy_u32, &rk.slots[sl.slot_idx], 1, false, q_pipe);
                try engine.device.submitBarrier(rk.q, &.{}, rk.sig);
            }
            for (0..w) |r| {
                const rk = engine.rankAt(r);
                try engine.device.waitSignal(rk.q, rk.sig, 10_000_000_000);
            }
            engine.truncateSequenceAllRanks(sl.slot_idx, pos_before);

            engine.batch_items[0] = .{
                .sl = sl,
                .tokens = ver_in[0..commit_n],
                .pos_start = @intCast(pos_before),
                .do_sample = false,
                .sampling = sl.sampling,
            };
            var dummy_out: [1]u32 = .{0};
            try engine.forwardBatch(engine.batch_items[0..1], &dummy_out);
        }
        sl.processed_pos = pos_before + commit_n;
        sl.history.items.len = orig_hist_len;
        engine.dflash2_capture_active = false;
        const t_after_replay = if (self.prof_dflash2) util.common.nowNs() else 0;

        engine.total_decode_steps += commit_n;
        var emit_toks: [MAX_DFLASH2_VERIFY]u32 = undefined;
        @memcpy(emit_toks[0..n_accepted], draft_toks[0..n_accepted]);
        emit_toks[n_accepted] = bonus_or_fix_tok;

        const saved_req_id = ds.last_req_id;
        for (emit_toks[0..commit_n]) |tok| {
            try engine.recordGeneratedToken(sl, tok);
            if (!sl.in_use or sl.req_id != saved_req_id) break;
        }

        if (sl.in_use and sl.req_id == saved_req_id) {
            try self.precomputeContextKv(engine, sl.slot_idx, 0, @intCast(pos_before), commit_n);
            ds.synced_pos = pos_before + commit_n;
            if (engine.cfg.decode_snapshot_interval > 0 and
                (sl.processed_pos / engine.cfg.decode_snapshot_interval) > (pos_before / engine.cfg.decode_snapshot_interval))
            {
                try engine.captureRadixPrefix(sl);
            }
            if (self.prof_dflash2) {
                const t_end = util.common.nowNs();
                std.debug.print(
                    "[DFLASH2_PROF] k={d} acc={d} draft={d:.2}ms ver={d:.2}ms replay={d:.2}ms ctx_kv={d:.2}ms tot={d:.2}ms\n",
                    .{
                        k_draft,
                        n_accepted,
                        @as(f64, @floatFromInt(t_after_draft -| t0)) / 1.0e6,
                        @as(f64, @floatFromInt(t_after_verify -| t_after_draft)) / 1.0e6,
                        @as(f64, @floatFromInt(t_after_replay -| t_after_verify)) / 1.0e6,
                        @as(f64, @floatFromInt(t_end -| t_after_replay)) / 1.0e6,
                        @as(f64, @floatFromInt(t_end -| t0)) / 1.0e6,
                    },
                );
            }
        } else {
            ds.reset();
        }
        return true;
    }
};
