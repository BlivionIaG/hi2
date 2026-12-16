const std = @import("std");
const abi = @import("abi");
const util = @import("util");
const hal = @import("../../hal/hal.zig");
const aql_graph = @import("../../hal/aql_graph.zig");
const arena_mod = @import("../../mem/arena.zig");
const KvPagerMod = @import("../../mem/kv_pager.zig");
const RadixMod = @import("../../mem/radix_tree.zig");
const model_config = @import("../../loader/model_config.zig");
const api = @import("../../server/openai_anthropic.zig");
const spec = @import("../../spec/spec.zig");
const dense_gemm = @import("../dense_gemm.zig");
const prefill_heuristics = @import("../prefill_heuristics.zig");
const types = @import("types.zig");
const weights = @import("weights.zig");
const qsa_kvstream_mod = @import("qsa_kvstream.zig");
const forward = @import("forward.zig");
const megakernel = @import("megakernel.zig");
const ngram = @import("ngram.zig");
const prof_mod = @import("../../sched/prof.zig");

const q_pipe = types.q_pipe;
const q_par = types.q_par;
const q_sys = types.q_sys;

pub const MAX_MTP_DRAFT: usize = 5;
pub const MAX_VERIFY_ROWS: usize = MAX_MTP_DRAFT + 1;
pub const NUM_VERIFY_BANKS: usize = MAX_VERIFY_ROWS;
pub const NUM_BANK_POOLS: usize = NUM_VERIFY_BANKS - 1;
pub const COOLDOWN_S_CAP: usize = 32;
const AUX_DESC_SLOTS: usize = 8;
const SNAP_COPY_CHUNK_BYTES: usize = 256 * 1024;
const MTP_GRAPH_CAP: usize = 32;
const MTP_GRAPH_KA_CAP: usize = 256 * 1024;

pub const MtpGraphKey = struct {
    slot_idx: u8,
    m_tokens: u8,
    src_mode: u8,
    do_sample_last: u8,
    use_sparse: u8,
    split_cnt: u8,
    tail_only: u8 = 0,
};

pub const MtpGraphCache = aql_graph.AqlGraphCache(MtpGraphKey, MTP_GRAPH_CAP, MTP_GRAPH_KA_CAP);

pub const MtpChainGraphKey = struct {
    slot_idx: u8,
    n_steps: u8,
    use_sparse_mask: u8,
    all_q4_lm: u8,
    split_cnts: [MAX_MTP_DRAFT]u8 = @splat(0),
};

pub const MtpChainGraphCache = aql_graph.AqlGraphCache(MtpChainGraphKey, 16, MTP_GRAPH_KA_CAP * 2);

pub const MtpBatchItem = struct {
    sl_idx: usize,
    tokens: []const u32,
    target_s_vas: ?[abi.HIX2_TP_MAX_WORLD]u64 = null,
    pos_start: u32,
    do_sample: bool = true,
    sampling: api.SamplingParams = .{},
};

pub const BatchSlotWork = struct {
    sl: *types.Qwen4SeqSlot = undefined,
    pos_before: usize = 0,
    k_draft: usize = 0,
    ver_n: usize = 1,
    n_accepted: usize = 0,
    commit_n: usize = 1,
    bonus_or_fix_tok: u32 = 0,
    orig_hist_len: usize = 0,
    saved_req_id: u64 = 0,
    verify_tok_off: usize = 0,
    target_s_off: usize = 0,
    draft_toks: [MAX_MTP_DRAFT]u32 = @splat(0),
    ver_in: [MAX_VERIFY_ROWS]u32 = @splat(0),
    ver_preds: [MAX_VERIFY_ROWS]u32 = @splat(0),
    emit_toks: [MAX_VERIFY_ROWS]u32 = @splat(0),
    eligible: bool = false,
};

pub const MtpSlotState = struct {
    synced_pos: usize = 0,
    pos_offset: usize = 0,
    next_draft_valid: bool = false,
    first_draft_tok: u32 = 0,
    cooldown_pending: u32 = 0,
    last_req_id: u64 = 0,
    token_alpha_ema: f64 = 0.72,
    initial_alpha: f64 = 0.72,
    alpha_decay: f64 = 0.85,
    min_alpha: f64 = 0.30,
    alpha_cooldown_interval: u32 = 24,
    alpha_cooldown_steps: u32 = 0,
    probe_k: u32 = 2,
    sched: spec.AdaptiveSpecSchedule = .{
        .max_draft = MAX_MTP_DRAFT,
        .ema_accept = 0.72,
        .initial_ema = 0.72,
        .decay = 0.85,
        .min_ema = 0.30,
        .cooldown_interval = 24,
        .probe_k = 2,
        .k7_ema = 2.0,
        .k5_ema = 0.76,
        .k4_ema = 0.62,
        .k3_ema = 0.44,
        .k2_ema = 0.30,
    },

    pub fn reset(self: *MtpSlotState) void {
        self.synced_pos = 0;
        self.pos_offset = 0;
        self.next_draft_valid = false;
        self.first_draft_tok = 0;
        self.cooldown_pending = 0;
        self.token_alpha_ema = self.initial_alpha;
        self.alpha_cooldown_steps = 0;
        self.sched.resetForRequest();
    }

    /// Updates per-token conditional acceptance EMA using the exact renewal identity
    /// `trials = min(accepted + 1, drafted)` so the estimate is invariant to `drafted`.
    pub fn observeTokenAlpha(self: *MtpSlotState, accepted: u32, drafted: u32) void {
        if (drafted == 0) return;
        const trials: u32 = if (accepted < drafted) accepted + 1 else drafted;
        const step_alpha = @as(f64, @floatFromInt(accepted)) / @as(f64, @floatFromInt(trials));
        const was_disabled = self.token_alpha_ema < self.min_alpha;
        self.token_alpha_ema = self.alpha_decay * self.token_alpha_ema + (1.0 - self.alpha_decay) * step_alpha;
        if (was_disabled and step_alpha >= self.min_alpha) {
            self.token_alpha_ema = @max(self.token_alpha_ema, self.min_alpha);
        }
        self.alpha_cooldown_steps = 0;
        self.sched.observe(accepted, drafted);
    }

    /// Selects adaptive MTP draft length (targeting 3-5 at solo / zero-replay and
    /// concurrency-scaled depth at c=2..8) based on acceptance history and batch regime.
    pub fn selectAdaptiveK(
        self: *MtpSlotState,
        batch_size: u32,
        max_draft_cap: u32,
        zero_replay_verify: bool,
        max_room: usize,
    ) u32 {
        if (batch_size == 0 or max_room <= 1) return 0;
        const cap: u32 = @min(
            max_draft_cap,
            @min(@as(u32, MAX_MTP_DRAFT), @as(u32, @intCast(@min(max_room - 1, MAX_MTP_DRAFT)))),
        );
        if (cap == 0) return 0;

        const a = self.token_alpha_ema;
        var k: u32 = 0;
        if (batch_size == 1) {
            if (a >= 0.76) {
                k = 5;
            } else if (a >= 0.62) {
                k = 4;
            } else if (a >= 0.44) {
                k = 3;
            } else if (a >= self.min_alpha) {
                k = 2;
            }
        } else if (zero_replay_verify) {
            if (batch_size == 2) {
                if (a >= 0.76) k = 5 else if (a >= 0.62) k = 4 else if (a >= 0.46) k = 3 else if (a >= 0.32) k = 2;
            } else if (batch_size <= 4) {
                if (a >= 0.74) k = 4 else if (a >= 0.55) k = 3 else if (a >= 0.38) k = 2;
            } else {
                if (a >= 0.68) k = 3 else if (a >= 0.45) k = 2;
            }
        } else {
            // Non-banked batched verify incurs a replay pass when any item mismatches,
            // so require higher acceptance thresholds as concurrency increases.
            if (batch_size == 2) {
                if (a >= 0.76) k = 4 else if (a >= 0.62) k = 3 else if (a >= 0.50) k = 2;
            } else if (batch_size <= 4) {
                if (a >= 0.66) k = 3 else if (a >= 0.56) k = 2;
            } else {
                if (a >= 0.74) k = 3 else if (a >= 0.62) k = 2;
            }
        }

        if (k > 0) {
            self.alpha_cooldown_steps = 0;
            return @min(cap, k);
        }

        if (self.alpha_cooldown_interval > 0) {
            self.alpha_cooldown_steps +%= 1;
            if (self.alpha_cooldown_steps >= self.alpha_cooldown_interval) {
                self.alpha_cooldown_steps = 0;
                return @min(cap, @max(@as(u32, 1), self.probe_k));
            }
        }
        return 0;
    }
};

pub const MtpRankRuntime = struct {
    arena: arena_mod.VramArena,
    norm_emb: arena_mod.VramSlice,
    norm_hid: arena_mod.VramSlice,
    fc_emb_out: arena_mod.VramSlice,
    fc_hid_out: arena_mod.VramSlice,
    last_s_mtp: arena_mod.VramSlice,
    target_s_stage: arena_mod.VramSlice,
    sh_up_tmp: arena_mod.VramSlice,
    verify_final_h: arena_mod.VramSlice,
    verify_logits: arena_mod.VramSlice,
    verify_preds: arena_mod.VramSlice,
    verify_tp_val: arena_mod.VramSlice,
    verify_tp_idx: arena_mod.VramSlice,
    verify_argmax_val: arena_mod.VramSlice,
    verify_argmax_idx: arena_mod.VramSlice,
    q4_part_val: arena_mod.VramSlice,
    q4_part_idx: arena_mod.VramSlice,
    cooldown_s: []arena_mod.VramSlice,
    dev_idx: u32 = 0,
    cd_q: ?hal.QueueHandle = null,
    cd_sig: ?hal.Signal = null,
    kv_pager: KvPagerMod.KvPager,
    qsa_kvstream: ?qsa_kvstream_mod.QsaKvStream = null,
    idx_k_ring: []arena_mod.VramSlice,
    idx_ring_save: []arena_mod.VramSlice,
    idx_k_comp: []arena_mod.VramSlice,
    snap_pools: []arena_mod.VramSlice,
    snap_desc_region_cap: usize,
    snap_descs_buf: hal.GpuBuf,
    snap_descs_host: []abi.Hix2BatchCopyDesc,
    aux_descs_buf: hal.GpuBuf,
    aux_descs_cap: usize,
    verify_preds_host: hal.GpuBuf,
    tok_ids_host: hal.GpuBuf,
    out_tok_host: hal.GpuBuf,
    max_verify_rows_cap: usize,
    mtp_mega_state_buf: ?hal.GpuBuf = null,
    mtp_mega_sync_buf: ?hal.GpuBuf = null,
    mtp_mega_ctas: u32 = 0,
    graph_cache: MtpGraphCache = .{},
    chain_graph_cache: MtpChainGraphCache = .{},

    const SNAP_DESC_REGIONS: usize = 4;

    pub fn init(
        allocator: std.mem.Allocator,
        device: hal.DeviceHAL,
        dev_idx: u32,
        mem_kind: hal.MemKind,
        cfg: types.Qwen4EngineConfig,
        mc: *const model_config.ModelConfig,
        sh: types.Qwen4ShardingPlan,
        ref_slot: *const types.Qwen4SeqSlot,
    ) !MtpRankRuntime {
        const H: usize = @intCast(mc.hidden_size);
        const HC: usize = @intCast(mc.hc_count);
        const HCH: usize = HC * H;
        const D: usize = @intCast(mc.head_dim);
        const i_comp: usize = @max(@as(usize, 1), @as(usize, @intCast(mc.indexer_compress_ratio)));
        const i_d: usize = @intCast(mc.indexer_head_dim);
        const max_slots: usize = @max(@as(usize, 1), cfg.max_active_seqs);
        const max_verify_rows_cap: usize = @max(MAX_VERIFY_ROWS, @min(@as(usize, 32), max_slots * MAX_VERIFY_ROWS));
        const max_chunk: usize = @max(max_verify_rows_cap, @as(usize, cfg.max_chunk));
        const max_seq: usize = @intCast(cfg.max_seq_len);
        const num_blks_per_seq: usize = (max_seq + RadixMod.BLOCK_SIZE - 1) / RadixMod.BLOCK_SIZE + 2;
        const use_qsa_stream = (cfg.kv_resident_tokens > 0);
        const blk_bytes = KvPagerMod.bytesPerBlock(cfg.kv_mode, sh.h_kv_local, D, RadixMod.BLOCK_SIZE);
        const stream_plan_opt: ?qsa_kvstream_mod.StreamPlan = if (use_qsa_stream) blk_sp: {
            const total_host_qsa = weights.countLayerKinds(mc).qsa + 1;
            const est_tp: u32 = if (sh.shard_qsa_kv)
                @max(@as(u32, 1), @as(u32, @intCast(@as(usize, mc.num_key_value_heads) / @max(@as(usize, 1), sh.h_kv_local))))
            else
                1;
            break :blk_sp qsa_kvstream_mod.planFromParams(
                1,
                total_host_qsa,
                cfg.max_seq_len,
                cfg.kv_resident_tokens,
                cfg.kv_host_tokens,
                max_slots,
                mc.indexer_budget,
                @intCast(i_comp),
                RadixMod.BLOCK_SIZE,
                blk_bytes,
                est_tp,
            );
        } else null;
        const kv_blocks: usize = if (use_qsa_stream)
            (if (cfg.kv_blocks_per_layer > 0) cfg.kv_blocks_per_layer else stream_plan_opt.?.n_host_blocks)
        else if (cfg.kv_blocks_per_layer > 0)
            @min(max_slots * num_blks_per_seq, cfg.kv_blocks_per_layer + 2 * max_slots)
        else
            max_slots * num_blks_per_seq;
        const qsa_specs = [_]KvPagerMod.KvLayerSpec{.{ .window = 0 }};

        const kv_arena_bytes = if (use_qsa_stream)
            KvPagerMod.KvPager.requiredMetadataArenaBytes(&qsa_specs, max_slots, max_seq)
        else
            KvPagerMod.KvPager.requiredArenaBytes(
                cfg.kv_mode,
                &qsa_specs,
                max_slots,
                kv_blocks,
                max_seq,
                sh.h_kv_local,
                D,
            );
        const ring_sz = i_comp * i_d * 2;
        const comp_sz = (max_seq / i_comp + 2) * i_d * 2;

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

        const total_snap_pools: usize = @max(
            @max(NUM_BANK_POOLS, max_slots),
            if (cfg.enable_megakernel and abi.HIX2_QWEN4_VERIFY_BANKS > 1) abi.HIX2_QWEN4_VERIFY_BANKS - 1 else 0,
        );
        const sz_norm_emb = max_chunk * H * 2;
        const sz_norm_hid = max_chunk * HCH * 2;
        const sz_fc_emb = max_chunk * H * 2;
        const sz_fc_hid = max_chunk * HCH * 2;
        const sz_last_s = max_slots * HCH * 2;
        const sz_stage = max_chunk * HCH * 2;
        const sz_sh_up = max_chunk * @as(usize, sh.sh_inter_local) * 2;
        const sz_vfh = max_verify_rows_cap * H * 2;
        const sz_vlogits = max_verify_rows_cap * @as(usize, sh.vocab_local) * 4;
        const sz_vpreds = max_verify_rows_cap * 4;
        const sz_vargmax = max_verify_rows_cap * 64 * 4;
        const sz_q4_part = 256 * 4;
        const cooldown_s_sz = COOLDOWN_S_CAP * HCH * 2;

        var arena_bytes: usize = 64 * 1024 + kv_arena_bytes +
            total_snap_pools * (std.mem.alignForward(usize, @max(fixed_snap_stride, 64), 256) + 256);
        const slices_sz = [_]usize{
            sz_norm_emb,
            sz_norm_hid,
            sz_fc_emb,
            sz_fc_hid,
            sz_last_s,
            sz_stage,
            sz_sh_up,
            sz_vfh,
            sz_vlogits,
            sz_vpreds,
            sz_vpreds,
            sz_vpreds,
            sz_vargmax,
            sz_vargmax,
            sz_q4_part,
            sz_q4_part,
        };
        for (slices_sz) |sz| arena_bytes += std.mem.alignForward(usize, @max(sz, 64), 256) + 256;
        arena_bytes += max_slots * (std.mem.alignForward(usize, ring_sz, 256) * 2 +
            std.mem.alignForward(usize, comp_sz, 256) +
            std.mem.alignForward(usize, cooldown_s_sz, 256) + 1280);

        var arena = try arena_mod.VramArena.init(device, dev_idx, arena_bytes, mem_kind);
        errdefer arena.deinit(device);

        const norm_emb = try arena.alloc(@max(sz_norm_emb, 64), 256);
        const norm_hid = try arena.alloc(@max(sz_norm_hid, 64), 256);
        const fc_emb_out = try arena.alloc(@max(sz_fc_emb, 64), 256);
        const fc_hid_out = try arena.alloc(@max(sz_fc_hid, 64), 256);
        const last_s_mtp = try arena.alloc(@max(sz_last_s, 64), 256);
        const target_s_stage = try arena.alloc(@max(sz_stage, 64), 256);
        const sh_up_tmp = try arena.alloc(@max(sz_sh_up, 64), 256);
        const verify_final_h = try arena.alloc(@max(sz_vfh, 64), 256);
        const verify_logits = try arena.alloc(@max(sz_vlogits, 64), 256);
        const verify_preds = try arena.alloc(@max(sz_vpreds, 64), 256);
        const verify_tp_val = try arena.alloc(@max(sz_vpreds, 64), 256);
        const verify_tp_idx = try arena.alloc(@max(sz_vpreds, 64), 256);
        const verify_argmax_val = try arena.alloc(@max(sz_vargmax, 64), 256);
        const verify_argmax_idx = try arena.alloc(@max(sz_vargmax, 64), 256);
        const q4_part_val = try arena.alloc(sz_q4_part, 256);
        const q4_part_idx = try arena.alloc(sz_q4_part, 256);

        const snap_pools = try allocator.alloc(arena_mod.VramSlice, total_snap_pools);
        errdefer allocator.free(snap_pools);
        for (0..total_snap_pools) |pi| {
            snap_pools[pi] = try arena.alloc(@max(fixed_snap_stride, 64), 256);
        }

        var kv_pager = try KvPagerMod.KvPager.initEx(
            allocator,
            device,
            &arena,
            cfg.kv_mode,
            &qsa_specs,
            max_slots,
            kv_blocks,
            max_seq,
            sh.h_kv_local,
            D,
            !use_qsa_stream,
        );
        errdefer kv_pager.deinit();

        var qsa_kvstream_opt: ?qsa_kvstream_mod.QsaKvStream = if (stream_plan_opt) |sp| blk_mqs: {
            const max_sel_u: u32 = @max(@as(u32, 1), @as(u32, @intCast(mc.indexer_budget)) / @as(u32, @intCast(i_comp)));
            var scfg = sp.toConfig(
                dev_idx,
                1,
                RadixMod.BLOCK_SIZE,
                @intCast(i_comp),
                max_sel_u,
                blk_bytes,
                mem_kind,
            );
            scfg.n_host_blocks = kv_blocks;
            scfg.stage_cap_blocks = @min(kv_blocks, sp.stage_cap_blocks);
            scfg.n_ring_slots = qsa_kvstream_mod.computeEffectiveRingSlots(
                cfg.kv_resident_tokens,
                kv_blocks,
                max_slots,
                mc.indexer_budget,
                @intCast(i_comp),
                RadixMod.BLOCK_SIZE,
            );
            break :blk_mqs try qsa_kvstream_mod.QsaKvStream.init(allocator, device, null, scfg);
        } else null;
        errdefer if (qsa_kvstream_opt) |*mqs| mqs.deinit();

        const idx_k_ring = try allocator.alloc(arena_mod.VramSlice, max_slots);
        errdefer allocator.free(idx_k_ring);
        const idx_ring_save = try allocator.alloc(arena_mod.VramSlice, max_slots);
        errdefer allocator.free(idx_ring_save);
        const idx_k_comp = try allocator.alloc(arena_mod.VramSlice, max_slots);
        errdefer allocator.free(idx_k_comp);
        const cooldown_s = try allocator.alloc(arena_mod.VramSlice, max_slots);
        errdefer allocator.free(cooldown_s);
        for (0..max_slots) |si| {
            idx_k_ring[si] = try arena.alloc(ring_sz, 256);
            idx_ring_save[si] = try arena.alloc(ring_sz, 256);
            idx_k_comp[si] = try arena.alloc(comp_sz, 256);
            cooldown_s[si] = try arena.alloc(cooldown_s_sz, 256);
        }

        const snap_desc_region_cap = @max(@as(usize, 1), max_slots * @max(@as(usize, 1), max_snap_descs));
        const desc_cnt = SNAP_DESC_REGIONS * snap_desc_region_cap;
        const snap_descs_buf = try device.allocMem(dev_idx, desc_cnt * @sizeOf(abi.Hix2BatchCopyDesc), .host_pinned);
        errdefer device.freeMem(snap_descs_buf);
        const snap_descs_host = try allocator.alloc(abi.Hix2BatchCopyDesc, snap_desc_region_cap);
        errdefer allocator.free(snap_descs_host);

        const aux_descs_cap = AUX_DESC_SLOTS + 2 * max_slots;
        const aux_descs_buf = try device.allocMem(dev_idx, aux_descs_cap * @sizeOf(abi.Hix2BatchCopyDesc), .host_pinned);
        errdefer device.freeMem(aux_descs_buf);

        const host_row_bytes = std.mem.alignForward(usize, @max(@as(usize, 16), max_verify_rows_cap) * 4, 64);
        const verify_preds_host = try device.allocMem(dev_idx, host_row_bytes, .host_pinned);
        errdefer device.freeMem(verify_preds_host);

        const tok_ids_host = try device.allocMem(dev_idx, std.mem.alignForward(usize, max_chunk * 4, 64), .host_pinned);
        errdefer device.freeMem(tok_ids_host);

        const out_tok_host = try device.allocMem(dev_idx, host_row_bytes, .host_pinned);
        errdefer device.freeMem(out_tok_host);

        var cd_q: ?hal.QueueHandle = null;
        var cd_sig: ?hal.Signal = null;
        if (cfg.enable_megakernel) {
            cd_q = try device.createQueue(dev_idx, .normal);
            errdefer if (cd_q) |cq| device.destroyQueue(cq);
            cd_sig = try device.allocSignal(dev_idx);
        }

        return .{
            .arena = arena,
            .norm_emb = norm_emb,
            .norm_hid = norm_hid,
            .fc_emb_out = fc_emb_out,
            .fc_hid_out = fc_hid_out,
            .last_s_mtp = last_s_mtp,
            .target_s_stage = target_s_stage,
            .sh_up_tmp = sh_up_tmp,
            .verify_final_h = verify_final_h,
            .verify_logits = verify_logits,
            .verify_preds = verify_preds,
            .verify_tp_val = verify_tp_val,
            .verify_tp_idx = verify_tp_idx,
            .verify_argmax_val = verify_argmax_val,
            .verify_argmax_idx = verify_argmax_idx,
            .q4_part_val = q4_part_val,
            .q4_part_idx = q4_part_idx,
            .cooldown_s = cooldown_s,
            .dev_idx = dev_idx,
            .cd_q = cd_q,
            .cd_sig = cd_sig,
            .kv_pager = kv_pager,
            .qsa_kvstream = qsa_kvstream_opt,
            .idx_k_ring = idx_k_ring,
            .idx_ring_save = idx_ring_save,
            .idx_k_comp = idx_k_comp,
            .snap_pools = snap_pools,
            .snap_desc_region_cap = snap_desc_region_cap,
            .snap_descs_buf = snap_descs_buf,
            .snap_descs_host = snap_descs_host,
            .aux_descs_buf = aux_descs_buf,
            .aux_descs_cap = aux_descs_cap,
            .verify_preds_host = verify_preds_host,
            .tok_ids_host = tok_ids_host,
            .out_tok_host = out_tok_host,
            .max_verify_rows_cap = max_verify_rows_cap,
        };
    }

    pub fn deinit(self: *MtpRankRuntime, allocator: std.mem.Allocator, device: hal.DeviceHAL) void {
        self.chain_graph_cache.deinit();
        self.graph_cache.deinit();
        if (self.mtp_mega_state_buf) |b| device.freeMem(b);
        if (self.mtp_mega_sync_buf) |b| device.freeMem(b);
        if (self.cd_sig) |cs| device.freeSignal(self.dev_idx, cs);
        if (self.cd_q) |cq| device.destroyQueue(cq);
        device.freeMem(self.out_tok_host);
        device.freeMem(self.tok_ids_host);
        device.freeMem(self.verify_preds_host);
        device.freeMem(self.aux_descs_buf);
        allocator.free(self.snap_descs_host);
        device.freeMem(self.snap_descs_buf);
        allocator.free(self.snap_pools);
        allocator.free(self.cooldown_s);
        allocator.free(self.idx_k_comp);
        allocator.free(self.idx_ring_save);
        allocator.free(self.idx_k_ring);
        if (self.qsa_kvstream) |*mqs| mqs.deinit();
        self.kv_pager.deinit();
        self.arena.deinit(device);
    }

    pub fn prepareD2DCopyDescEx(
        self: *MtpRankRuntime,
        device: hal.DeviceHAL,
        slot_idx: usize,
        src_va: u64,
        dst_va: u64,
        bytes: usize,
        do_sfence: bool,
    ) !void {
        if (bytes == 0) return;
        std.debug.assert(slot_idx < self.aux_descs_cap);
        const desc = abi.Hix2BatchCopyDesc{
            .src_va = src_va,
            .dst_va = dst_va,
            .count_u32 = @intCast(bytes / 4),
            .pad = 0,
        };
        const off = slot_idx * @sizeOf(abi.Hix2BatchCopyDesc);
        if (self.aux_descs_buf.host_ptr) |hp| {
            @memcpy(hp[off .. off + @sizeOf(abi.Hix2BatchCopyDesc)], std.mem.asBytes(&desc));
            if (do_sfence) asm volatile ("sfence" ::: .{ .memory = true });
        } else {
            try device.copyH2D(self.aux_descs_buf, off, std.mem.asBytes(&desc));
        }
    }

    pub fn prepareD2DCopyDesc(
        self: *MtpRankRuntime,
        device: hal.DeviceHAL,
        slot_idx: usize,
        src_va: u64,
        dst_va: u64,
        bytes: usize,
    ) !void {
        return self.prepareD2DCopyDescEx(device, slot_idx, src_va, dst_va, bytes, true);
    }

    pub fn launchAuxBatchCopy(
        self: *MtpRankRuntime,
        device: hal.DeviceHAL,
        q: hal.QueueHandle,
        batch_copy_u32: hal.KernelDesc,
        start_slot: usize,
        num_descs: usize,
        opts: hal.DispatchOpts,
    ) !void {
        if (num_descs == 0) return;
        std.debug.assert(start_slot + num_descs <= self.aux_descs_cap);
        const off = start_slot * @sizeOf(abi.Hix2BatchCopyDesc);
        const args = abi.Hix2BatchCopyArgs{
            .descs_va = self.aux_descs_buf.va + off,
            .num_descs = @intCast(num_descs),
            .pad = 0,
        };
        try device.submitKernelEx(q, batch_copy_u32, .{ @intCast(num_descs), 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&args), null, opts);
    }

    pub fn launchD2DCopySlot(
        self: *MtpRankRuntime,
        device: hal.DeviceHAL,
        q: hal.QueueHandle,
        batch_copy_u32: hal.KernelDesc,
        slot_idx: usize,
        bytes: usize,
        opts: hal.DispatchOpts,
    ) !void {
        if (bytes == 0) return;
        std.debug.assert(slot_idx < AUX_DESC_SLOTS);
        try self.launchAuxBatchCopy(device, q, batch_copy_u32, slot_idx, 1, opts);
    }

    pub fn submitD2DCopy(
        self: *MtpRankRuntime,
        device: hal.DeviceHAL,
        q: hal.QueueHandle,
        batch_copy_u32: hal.KernelDesc,
        slot_idx: usize,
        src_va: u64,
        dst_va: u64,
        bytes: usize,
        opts: hal.DispatchOpts,
    ) !void {
        if (bytes == 0) return;
        try self.prepareD2DCopyDesc(device, slot_idx, src_va, dst_va, bytes);
        try self.launchD2DCopySlot(device, q, batch_copy_u32, slot_idx, bytes, opts);
    }

    pub fn appendSlotPoolCopyDescs(
        self: *MtpRankRuntime,
        sl: *const types.Qwen4SeqSlot,
        pool_va: u64,
        to_pool: bool,
        n_descs: *usize,
    ) void {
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
                        self.snap_descs_host[n_descs.*] = .{
                            .src_va = (if (to_pool) s.va else snap_va) + chunk_off,
                            .dst_va = (if (to_pool) snap_va else s.va) + chunk_off,
                            .count_u32 = @intCast(chunk_bytes / 4),
                            .pad = 0,
                        };
                        n_descs.* += 1;
                        chunk_off += chunk_bytes;
                    }
                }
                off += std.mem.alignForward(usize, s.size, 256);
            }
        }
    }

    pub fn flushSnapDescsRegion(
        self: *MtpRankRuntime,
        device: hal.DeviceHAL,
        q: hal.QueueHandle,
        batch_copy_u32: hal.KernelDesc,
        region: usize,
        n_descs: usize,
        opts: hal.DispatchOpts,
    ) !void {
        if (n_descs == 0) return;
        std.debug.assert(region < SNAP_DESC_REGIONS);
        std.debug.assert(n_descs <= self.snap_desc_region_cap);
        const desc_off = region * self.snap_desc_region_cap * @sizeOf(abi.Hix2BatchCopyDesc);
        const bytes = n_descs * @sizeOf(abi.Hix2BatchCopyDesc);
        if (self.snap_descs_buf.host_ptr) |hp| {
            @memcpy(hp[desc_off .. desc_off + bytes], std.mem.sliceAsBytes(self.snap_descs_host[0..n_descs]));
            asm volatile ("sfence" ::: .{ .memory = true });
        } else {
            try device.copyH2D(self.snap_descs_buf, desc_off, std.mem.sliceAsBytes(self.snap_descs_host[0..n_descs]));
        }
        const args = abi.Hix2BatchCopyArgs{
            .descs_va = self.snap_descs_buf.va + desc_off,
            .num_descs = @intCast(n_descs),
            .pad = 0,
        };
        try device.submitKernelEx(q, batch_copy_u32, .{ @intCast(n_descs), 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&args), null, opts);
    }

    pub fn submitPoolStateCopy(
        self: *MtpRankRuntime,
        device: hal.DeviceHAL,
        q: hal.QueueHandle,
        batch_copy_u32: hal.KernelDesc,
        sl: *const types.Qwen4SeqSlot,
        pool_va: u64,
        to_pool: bool,
        region: usize,
        opts: hal.DispatchOpts,
    ) !void {
        var n_descs: usize = 0;
        self.appendSlotPoolCopyDescs(sl, pool_va, to_pool, &n_descs);
        try self.flushSnapDescsRegion(device, q, batch_copy_u32, region, n_descs, opts);
    }

    pub fn submitBankStateCopy(
        self: *MtpRankRuntime,
        device: hal.DeviceHAL,
        q: hal.QueueHandle,
        batch_copy_u32: hal.KernelDesc,
        sl: *const types.Qwen4SeqSlot,
        bank: u8,
        to_bank: bool,
        opts: hal.DispatchOpts,
    ) !void {
        std.debug.assert(bank >= 1 and bank <= self.snap_pools.len);
        return self.submitPoolStateCopy(device, q, batch_copy_u32, sl, self.snap_pools[bank - 1].va, to_bank, 0, opts);
    }

    pub fn submitTargetStateCopy(
        self: *MtpRankRuntime,
        device: hal.DeviceHAL,
        q: hal.QueueHandle,
        batch_copy_u32: hal.KernelDesc,
        sl: *const types.Qwen4SeqSlot,
        is_save: bool,
        opts: hal.DispatchOpts,
    ) !void {
        return self.submitBankStateCopy(device, q, batch_copy_u32, sl, 1, is_save, opts);
    }

    pub fn populateVerifyBankLayerStates(
        self: *const MtpRankRuntime,
        slots: []const types.Qwen4SeqSlot,
        layers: []const types.LayerWeights,
        bank: u8,
        kv_pager_opt: *const ?KvPagerMod.KvPager,
        out: []megakernel.SlotLayerStateInput,
    ) void {
        const num_layers = layers.len;
        std.debug.assert(out.len == slots.len * num_layers);
        std.debug.assert(bank == 0 or bank - 1 < self.snap_pools.len);
        if (bank == 0) {
            for (slots, 0..) |*sl, si| {
                for (layers, 0..) |*lw, l| {
                    const is_qsa = (lw.attn == .qsa);
                    const bt_va: u64 = if (is_qsa) blk: {
                        if (kv_pager_opt.*) |*kp| {
                            const max_blks: u64 = kp.maxLogicalBlocksForLayer(lw.sub_idx);
                            break :blk kp.block_table_slices[lw.sub_idx].va + @as(u64, sl.slot_idx) * max_blks * 4;
                        }
                        break :blk 0;
                    } else 0;
                    out[si * num_layers + l] = .{
                        .ple_conv_state_va = if (lw.ple != null) sl.ple_conv_state[lw.ple_idx].va else 0,
                        .gdn_conv_state_va = if (!is_qsa) sl.gdn_conv_state[lw.sub_idx].va else 0,
                        .gdn_rec_state_va = if (!is_qsa) sl.gdn_rec_state[lw.sub_idx].va else 0,
                        .qsa_block_table_va = bt_va,
                        .qsa_idx_k_ring_va = if (is_qsa) sl.qsa_idx_k_ring[lw.sub_idx].va else 0,
                        .qsa_idx_k_comp_va = if (is_qsa) sl.qsa_idx_k_comp[lw.sub_idx].va else 0,
                    };
                }
            }
            return;
        }

        const pool_va = self.snap_pools[bank - 1].va;
        const ref_sl = &slots[0];
        var cur_off: usize = 0;
        const ple_off: usize = cur_off;
        for (ref_sl.ple_conv_state) |s| cur_off += std.mem.alignForward(usize, s.size, 256);
        const gdn_conv_off: usize = cur_off;
        for (ref_sl.gdn_conv_state) |s| cur_off += std.mem.alignForward(usize, s.size, 256);
        const gdn_rec_off: usize = cur_off;
        for (ref_sl.gdn_rec_state) |s| cur_off += std.mem.alignForward(usize, s.size, 256);
        const qsa_ring_off: usize = cur_off;

        for (slots, 0..) |*sl, si| {
            for (layers, 0..) |*lw, l| {
                const is_qsa = (lw.attn == .qsa);
                const bt_va: u64 = if (is_qsa) blk: {
                    if (kv_pager_opt.*) |*kp| {
                        const max_blks: u64 = kp.maxLogicalBlocksForLayer(lw.sub_idx);
                        break :blk kp.block_table_slices[lw.sub_idx].va + @as(u64, sl.slot_idx) * max_blks * 4;
                    }
                    break :blk 0;
                } else 0;
                out[si * num_layers + l] = .{
                    .ple_conv_state_va = if (lw.ple != null) blk: {
                        var o = ple_off;
                        for (ref_sl.ple_conv_state[0..lw.ple_idx]) |s| o += std.mem.alignForward(usize, s.size, 256);
                        break :blk pool_va + o;
                    } else 0,
                    .gdn_conv_state_va = if (!is_qsa) blk: {
                        var o = gdn_conv_off;
                        for (ref_sl.gdn_conv_state[0..lw.sub_idx]) |s| o += std.mem.alignForward(usize, s.size, 256);
                        break :blk pool_va + o;
                    } else 0,
                    .gdn_rec_state_va = if (!is_qsa) blk: {
                        var o = gdn_rec_off;
                        for (ref_sl.gdn_rec_state[0..lw.sub_idx]) |s| o += std.mem.alignForward(usize, s.size, 256);
                        break :blk pool_va + o;
                    } else 0,
                    .qsa_block_table_va = bt_va,
                    .qsa_idx_k_ring_va = if (is_qsa) blk: {
                        var o = qsa_ring_off;
                        for (ref_sl.qsa_idx_k_ring[0..lw.sub_idx]) |s| o += std.mem.alignForward(usize, s.size, 256);
                        break :blk pool_va + o;
                    } else 0,
                    .qsa_idx_k_comp_va = if (is_qsa) sl.qsa_idx_k_comp[lw.sub_idx].va else 0,
                };
            }
        }
    }
};

pub const MtpRuntime = struct {
    allocator: std.mem.Allocator,
    ranks: []MtpRankRuntime,
    slots: []MtpSlotState,
    batch_work: []BatchSlotWork = &.{},
    verify_scratch: spec.VerifyScratch = .{},
    draft_logits_host: []f32 = &.{},
    target_logits_host: []f32 = &.{},
    slot_d0_logits_host: []f32 = &.{},
    prng_state: u64 = 0x51A7_E9F1_23C4_8B07,
    prof_mtp: bool = false,
    no_mega: bool = false,
    mega_inited: bool = false,
    mega_eligible: bool = false,
    force_k0_verify: bool = false,
    batch_spec_enabled: bool = true,
    max_draft_cap: u32 = MAX_MTP_DRAFT,
    max_verify_rows_cap: usize = MAX_VERIFY_ROWS,
    active_bank_slot: ?usize = null,
    active_bank: u8 = 0,
    prefill_async_sigs: [abi.HIX2_TP_MAX_WORLD]hal.Signal = undefined,
    prefill_async_sigs_inited: bool = false,
    prefill_async_inflight: bool = false,

    pub fn init(allocator: std.mem.Allocator, engine: anytype) !MtpRuntime {
        const w: usize = @intCast(engine.tp_world);
        const ranks = try allocator.alloc(MtpRankRuntime, w);
        errdefer allocator.free(ranks);
        var inited: usize = 0;
        errdefer for (ranks[0..inited]) |*rr| rr.deinit(allocator, engine.device);

        for (0..w) |r| {
            const rk = engine.rankAt(r);
            ranks[r] = try MtpRankRuntime.init(
                allocator,
                engine.device,
                rk.dev_idx,
                engine.weightsMemKind(),
                engine.cfg,
                &rk.w.mc,
                rk.w.sh,
                &rk.slots[0],
            );
            inited = r + 1;
        }

        const n_slots = @max(@as(usize, 1), engine.slots.len);
        const slots = try allocator.alloc(MtpSlotState, n_slots);
        errdefer allocator.free(slots);
        const batch_work = try allocator.alloc(BatchSlotWork, n_slots);
        errdefer allocator.free(batch_work);

        var max_draft_eff: u32 = MAX_MTP_DRAFT;
        if (std.c.getenv("HIX2_MTP_MAX_DRAFT")) |raw_md| {
            const parsed = std.fmt.parseInt(u32, std.mem.sliceTo(raw_md, 0), 10) catch MAX_MTP_DRAFT;
            max_draft_eff = @min(@as(u32, MAX_MTP_DRAFT), @max(@as(u32, 1), parsed));
        }
        var batch_spec_enabled = true;
        if (std.c.getenv("HIX2_MTP_BATCH_SPEC")) |raw_bs| {
            const val = std.mem.sliceTo(raw_bs, 0);
            if (std.mem.eql(u8, val, "0") or std.ascii.eqlIgnoreCase(val, "false")) {
                batch_spec_enabled = false;
            }
        }
        for (slots) |*sl| {
            sl.* = .{};
            sl.sched.max_draft = max_draft_eff;
        }
        for (batch_work) |*bw| bw.* = .{};
        const prof_mtp = util.env.isMtpProfEnabled();
        const no_mega = util.env.isMtpNoMega();

        var prefill_async_sigs: [abi.HIX2_TP_MAX_WORLD]hal.Signal = undefined;
        var prefill_async_sigs_inited = true;
        var prefill_sigs_alloced: usize = 0;
        errdefer if (prefill_sigs_alloced > 0) {
            for (0..prefill_sigs_alloced) |sr| {
                engine.device.freeSignal(@intCast(ranks[sr].dev_idx), prefill_async_sigs[sr]);
            }
        };
        for (0..w) |r| {
            prefill_async_sigs[r] = engine.device.allocSignal(@intCast(ranks[r].dev_idx)) catch {
                prefill_async_sigs_inited = false;
                break;
            };
            prefill_sigs_alloced += 1;
        }
        if (!prefill_async_sigs_inited) {
            for (0..prefill_sigs_alloced) |sr| {
                engine.device.freeSignal(@intCast(ranks[sr].dev_idx), prefill_async_sigs[sr]);
            }
        }

        return .{
            .allocator = allocator,
            .ranks = ranks,
            .slots = slots,
            .batch_work = batch_work,
            .prof_mtp = prof_mtp,
            .no_mega = no_mega,
            .batch_spec_enabled = batch_spec_enabled,
            .max_draft_cap = max_draft_eff,
            .max_verify_rows_cap = ranks[0].max_verify_rows_cap,
            .prefill_async_sigs = prefill_async_sigs,
            .prefill_async_sigs_inited = prefill_async_sigs_inited,
        };
    }

    pub fn deinit(self: *MtpRuntime, device: hal.DeviceHAL) void {
        if (self.prefill_async_sigs_inited) {
            for (self.ranks, 0..) |rr, r| {
                device.freeSignal(@intCast(rr.dev_idx), self.prefill_async_sigs[r]);
            }
            self.prefill_async_sigs_inited = false;
        }
        self.prefill_async_inflight = false;
        if (self.draft_logits_host.len > 0) self.allocator.free(self.draft_logits_host);
        if (self.target_logits_host.len > 0) self.allocator.free(self.target_logits_host);
        if (self.slot_d0_logits_host.len > 0) self.allocator.free(self.slot_d0_logits_host);
        self.verify_scratch.deinit(self.allocator);
        if (self.batch_work.len > 0) self.allocator.free(self.batch_work);
        self.allocator.free(self.slots);
        for (self.ranks) |*rr| rr.deinit(self.allocator, device);
        self.allocator.free(self.ranks);
    }

    pub fn resetSlot(self: *MtpRuntime, sl_idx: usize) void {
        if (self.active_bank_slot) |abs| {
            if (abs == sl_idx) {
                self.active_bank_slot = null;
                self.active_bank = 0;
            }
        }
        if (sl_idx < self.slots.len) {
            self.slots[sl_idx].reset();
        }
        for (self.ranks) |*rr| {
            if (sl_idx < self.slots.len) {
                rr.kv_pager.freeSequence(sl_idx);
                if (rr.qsa_kvstream) |*mqs| mqs.onFreeSlot(sl_idx);
            }
        }
    }

    pub fn drainAsyncPrefill(self: *MtpRuntime, engine: anytype) !void {
        if (!self.prefill_async_inflight) return;
        const w: usize = @intCast(engine.tp_world);
        for (0..w) |r| {
            const rk = engine.rankAt(r);
            try engine.device.waitSignal(rk.q, &self.prefill_async_sigs[r], 10_000_000_000);
        }
        self.prefill_async_inflight = false;
    }

    pub fn syncSlotBankToLive(self: *MtpRuntime, engine: anytype, sl_idx: usize) !void {
        try self.drainAsyncPrefill(engine);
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

    pub fn syncAllDirtyBankToLive(self: *MtpRuntime, engine: anytype) !void {
        if (self.active_bank_slot) |abs| {
            if (self.active_bank != 0) {
                try self.syncSlotBankToLive(engine, abs);
            }
        }
    }

    fn ensureStochasticHostBuffers(
        self: *MtpRuntime,
        vocab_size: usize,
        need_draft_rows: usize,
        need_target_rows: usize,
    ) !void {
        const need_draft = @max(@as(usize, MAX_MTP_DRAFT), need_draft_rows) * vocab_size;
        const need_target = @max(@as(usize, MAX_VERIFY_ROWS), need_target_rows) * vocab_size;
        const need_slot_d0 = @max(@as(usize, 1), self.slots.len) * vocab_size;
        if (self.draft_logits_host.len < need_draft) {
            if (self.draft_logits_host.len > 0) self.allocator.free(self.draft_logits_host);
            self.draft_logits_host = try self.allocator.alloc(f32, need_draft);
        }
        if (self.target_logits_host.len < need_target) {
            if (self.target_logits_host.len > 0) self.allocator.free(self.target_logits_host);
            self.target_logits_host = try self.allocator.alloc(f32, need_target);
        }
        if (self.slot_d0_logits_host.len < need_slot_d0) {
            if (self.slot_d0_logits_host.len > 0) self.allocator.free(self.slot_d0_logits_host);
            self.slot_d0_logits_host = try self.allocator.alloc(f32, need_slot_d0);
        }
    }

    fn saveSlotD0Logits(self: *MtpRuntime, sl_idx: usize, vocab_size: usize, src: []const f32) void {
        if (self.slot_d0_logits_host.len >= (sl_idx + 1) * vocab_size) {
            @memcpy(self.slot_d0_logits_host[sl_idx * vocab_size ..][0..vocab_size], src[0..vocab_size]);
        }
    }

    fn copyVerifyLogits(
        self: *MtpRuntime,
        engine: anytype,
        dst_full: []f32,
        m_rows: usize,
    ) !void {
        const vocab_size: usize = @intCast(engine.w.mc.vocab_size);
        std.debug.assert(dst_full.len >= m_rows * vocab_size);
        if (engine.tp_world == 1) {
            const v_loc: usize = engine.w.sh.vocab_local;
            const rr = &self.ranks[0];
            const sl = arena_mod.VramSlice{
                .va = rr.verify_logits.va,
                .offset = rr.verify_logits.offset,
                .size = m_rows * v_loc * 4,
            };
            try rr.arena.copyOut(engine.device, std.mem.sliceAsBytes(dst_full[0 .. m_rows * v_loc]), sl);
            return;
        }
        const row_buf = try self.allocator.alloc(f32, vocab_size);
        defer self.allocator.free(row_buf);
        for (0..engine.tp_world) |r| {
            const rk = engine.rankAt(r);
            const rr = &self.ranks[r];
            const v_start: usize = rk.w.sh.vocab_start;
            const v_loc: usize = rk.w.sh.vocab_local;
            const tmp = row_buf[0 .. v_loc];
            for (0..m_rows) |row| {
                const sl = arena_mod.VramSlice{
                    .va = rr.verify_logits.va + row * v_loc * 4,
                    .offset = rr.verify_logits.offset + row * v_loc * 4,
                    .size = v_loc * 4,
                };
                try rr.arena.copyOut(engine.device, std.mem.sliceAsBytes(tmp), sl);
                @memcpy(dst_full[row * vocab_size + v_start ..][0..v_loc], tmp);
            }
        }
    }

    fn submitMtpDenseW8(
        engine: anytype,
        rk: anytype,
        x_va: u64,
        w_w8: types.MtpW8Weight,
        out_va: u64,
        m_tokens: u32,
        opts: hal.DispatchOpts,
    ) !void {
        const args = abi.Hix2Qwen4MtpDenseW8Args{
            .x_va = x_va,
            .w_u8_va = w_w8.q_u8.va,
            .w_scale_va = w_w8.row_scale.va,
            .out_va = out_va,
            .m_tokens = m_tokens,
            .n_rows = w_w8.rows,
            .k_cols = w_w8.cols,
            .pad = 0,
        };
        if (m_tokens >= 32) {
            try engine.device.submitKernelEx(
                rk.q,
                rk.k.mtp_dense_w8a16_prefill,
                .{ (w_w8.rows + 63) / 64, (m_tokens + 63) / 64, 1 },
                .{ 256, 1, 1 },
                0,
                std.mem.asBytes(&args),
                null,
                opts,
            );
            return;
        }
        try engine.device.submitKernelEx(
            rk.q,
            rk.k.mtp_dense_w8a16,
            .{ (w_w8.rows + 3) / 4, (m_tokens + 3) / 4, 1 },
            .{ 128, 1, 1 },
            0,
            std.mem.asBytes(&args),
            null,
            opts,
        );
    }

    fn submitMtpQ4LmArgmax(
        engine: anytype,
        rk: anytype,
        rr: *MtpRankRuntime,
        out_tok_va: u64,
        out_val_va: u64,
    ) !void {
        const q4 = rk.w.mtp.?.lm_head_q4.?;
        const n_parts: u32 = @min(@as(u32, 256), @max(@as(u32, 1), (q4.vocab_local + 255) / 256));
        const q_args = abi.Hix2Qwen4MtpQ4LmArgmaxArgs{
            .x_va = rk.scratch.final_h.va,
            .w_q4_va = q4.w_q4.va,
            .w_scale_va = q4.w_scale.va,
            .part_val_va = rr.q4_part_val.va,
            .part_idx_va = rr.q4_part_idx.va,
            .vocab_local = q4.vocab_local,
            .hidden_size = q4.hidden_size,
            .col_off = q4.col_off,
            .seed = abi.HIX2_SEED_COL,
            .rot_in = q4.rot_in,
            .pad = 0,
        };
        try engine.device.submitKernelEx(rk.q, rk.k.mtp_q4_lm_argmax_part, .{ n_parts, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&q_args), null, q_pipe);
        const f_args = abi.Hix2SoftcapArgmaxFinalArgs{
            .part_val_va = rr.q4_part_val.va,
            .part_idx_va = rr.q4_part_idx.va,
            .out_tok_va = out_tok_va,
            .out_val_va = out_val_va,
            .num_parts = n_parts,
            .pad = 0,
        };
        try engine.device.submitKernelEx(rk.q, rk.k.softcap_argmax_final, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&f_args), null, q_pipe);
    }

    fn submitMtpSoftcapArgmax(
        engine: anytype,
        rk: anytype,
        logits_va: u64,
        part_val_va: u64,
        part_idx_va: u64,
        out_idx_base_va: u64,
        out_val_base_va: ?u64,
        vocab_rows: u32,
        softcap: f32,
        n_sample: usize,
        first_opts: hal.DispatchOpts,
        rest_opts: hal.DispatchOpts,
    ) !void {
        if (vocab_rows >= 4096) {
            const n_parts: u32 = @min(@as(u32, 64), (vocab_rows + 1023) / 1024);
            for (0..n_sample) |s_idx| {
                const p_args = abi.Hix2SoftcapArgmaxPartArgs{
                    .logits_va = logits_va + @as(u64, s_idx) * @as(u64, vocab_rows) * 4,
                    .part_val_va = part_val_va + @as(u64, s_idx) * 64 * 4,
                    .part_idx_va = part_idx_va + @as(u64, s_idx) * 64 * 4,
                    .vocab_size = vocab_rows,
                    .softcap = softcap,
                };
                try engine.device.submitKernelEx(rk.q, rk.k.softcap_argmax_part, .{ n_parts, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&p_args), null, if (s_idx == 0) first_opts else rest_opts);
            }
            for (0..n_sample) |s_idx| {
                const f_args = abi.Hix2SoftcapArgmaxFinalArgs{
                    .part_val_va = part_val_va + @as(u64, s_idx) * 64 * 4,
                    .part_idx_va = part_idx_va + @as(u64, s_idx) * 64 * 4,
                    .out_tok_va = out_idx_base_va + @as(u64, s_idx) * 4,
                    .out_val_va = if (out_val_base_va) |base| base + @as(u64, s_idx) * 4 else 0,
                    .num_parts = n_parts,
                    .pad = 0,
                };
                try engine.device.submitKernelEx(rk.q, rk.k.softcap_argmax_final, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&f_args), null, if (s_idx == 0) first_opts else rest_opts);
            }
            return;
        }
        if (out_val_base_va) |val_base| {
            for (0..n_sample) |s_idx| {
                const sav = abi.Hix2SoftcapArgmaxValArgs{
                    .logits_va = logits_va + @as(u64, s_idx) * @as(u64, vocab_rows) * 4,
                    .out_val_va = val_base + @as(u64, s_idx) * 4,
                    .out_idx_va = out_idx_base_va + @as(u64, s_idx) * 4,
                    .vocab_size = vocab_rows,
                    .softcap = softcap,
                };
                try engine.device.submitKernelEx(rk.q, rk.k.softcap_argmax_val, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&sav), null, if (s_idx == 0) first_opts else rest_opts);
            }
            return;
        }
        for (0..n_sample) |s_idx| {
            const am_args = abi.Hix2SoftcapArgmaxArgs{
                .logits_va = logits_va + @as(u64, s_idx) * @as(u64, vocab_rows) * 4,
                .out_tok_va = out_idx_base_va + @as(u64, s_idx) * 4,
                .vocab_size = vocab_rows,
                .softcap = softcap,
            };
            try engine.device.submitKernelEx(rk.q, rk.k.softcap_argmax, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&am_args), null, if (s_idx == 0) first_opts else rest_opts);
        }
    }

    fn submitMtpEmbedAndFc(
        engine: anytype,
        rk: anytype,
        rr: *MtpRankRuntime,
        tok_ids_va: u64,
        hid_src_va: u64,
        m_tokens: u32,
    ) !void {
        const mc = &engine.w.mc;
        const H: u32 = mc.hidden_size;
        const HC: u32 = mc.hc_count;
        const HCH: u32 = HC * H;
        const vocab_size: u32 = mc.vocab_size;
        const mw = &(rk.w.mtp.?);
        const eg = abi.Hix2Qwen4MtpEmbedGemmaNormArgs{
            .tok_ids_va = tok_ids_va,
            .row_i8_va = rk.w.embed_row_i8.va,
            .row_scale_va = rk.w.embed_row_scale.va,
            .norm_w_va = mw.pre_fc_norm_embedding.va,
            .out_va = rr.norm_emb.va,
            .m_tokens = m_tokens,
            .hidden_size = H,
            .vocab_size = vocab_size,
            .eps = mc.rms_norm_eps,
        };
        try engine.device.submitKernelEx(rk.q, rk.k.mtp_embed_gemma_norm, .{ m_tokens, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&eg), null, q_pipe);
        const n_hid = abi.Hix2Qwen4MtpGemmaNormArgs{
            .x_va = hid_src_va,
            .weight_va = mw.pre_fc_norm_hidden.va,
            .out_va = rr.norm_hid.va,
            .m_tokens = m_tokens,
            .dim = HCH,
            .eps = mc.rms_norm_eps,
            .pad = 0,
        };
        try engine.device.submitKernelEx(rk.q, rk.k.mtp_gemma_rmsnorm, .{ m_tokens, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&n_hid), null, q_par);
        try submitMtpDenseW8(engine, rk, rr.norm_emb.va, mw.fc_embedding, rr.fc_emb_out.va, m_tokens, q_pipe);
        try submitMtpDenseW8(engine, rk, rr.norm_hid.va, mw.fc_hidden, rr.fc_hid_out.va, m_tokens * HC, q_par);
        const tot_elems: u32 = m_tokens * HCH;
        const ba = abi.Hix2Qwen4MtpBroadcastAddArgs{
            .hidden_proj_va = rr.fc_hid_out.va,
            .embed_proj_va = rr.fc_emb_out.va,
            .out_va = rk.scratch.s.va,
            .m_tokens = m_tokens,
            .hidden_size = H,
            .hc_count = HC,
            .pad = 0,
        };
        const ba_vec_ok = ((H & 7) == 0) and (((rr.fc_hid_out.va | rr.fc_emb_out.va | rk.scratch.s.va) & 15) == 0);
        const ba_elems: u32 = if (ba_vec_ok) (tot_elems >> 3) else tot_elems;
        try engine.device.submitKernelEx(rk.q, rk.k.mtp_broadcast_add, .{ (ba_elems + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&ba), null, q_pipe);
    }

    fn submitMtpQsaPrepTopk(
        engine: anytype,
        rk: anytype,
        rr: *MtpRankRuntime,
        sl_idx: usize,
        toff: u64,
        len_i: u32,
        pos_start: u32,
        m_tot: u32,
        qsa_kv_va: u64,
        qsa_kv_res_va: u64,
        qsa_host_kv_va: u64,
        qsa_stream_blocks: u32,
        qsa_stream_slots: u32,
        qsa_bt_va: u64,
        kv_only_prefill: bool,
        tail_sample_only: bool,
        graph: ?*aql_graph.AqlGraph,
        patch_idx: u16,
        opts_idx: u32,
    ) !void {
        const mc = &engine.w.mc;
        const mw = &(rk.w.mtp.?);
        const sh = rk.w.sh;
        const h_q: u32 = sh.h_q_local;
        const h_kv: u32 = sh.h_kv_local;
        const D: u32 = mc.head_dim;
        const rot_dim: u32 = @intFromFloat(@round(@as(f64, @floatFromInt(D)) * @as(f64, mc.partial_rotary_factor)));
        const i_h: u32 = mc.indexer_n_heads;
        const i_d: u32 = mc.indexer_head_dim;
        const i_comp: u32 = mc.indexer_compress_ratio;
        const eff_budget: u32 = engine.effectiveIndexerBudget();
        const max_sel: u32 = @max(@as(u32, 1), eff_budget / i_comp);
        const qsa_score_stride: u64 = @as(u64, engine.cfg.max_seq_len) / @as(u64, @max(@as(u32, 1), i_comp)) + 1;
        const idx_scale_qsa: f32 = @floatCast(1.0 / @sqrt(@as(f64, @floatFromInt(i_d))));
        const prep_opts = if (opts_idx == 0) q_pipe else q_par;
        const capturing = graph != null;

        const ipa = abi.Hix2Qwen4QsaIdxPrepArgs{
            .qk_idx_va = rk.scratch.qsa_idx_qk.va + toff * @as(u64, (i_h + 1) * i_d) * 2,
            .q_ln_w_va = mw.idx_q_ln.va,
            .k_ln_w_va = mw.idx_k_ln.va,
            .q_out_va = rk.scratch.qsa_idx_q.va + toff * @as(u64, i_h * i_d) * 2,
            .k_raw_ring_va = rr.idx_k_ring[sl_idx].va,
            .k_comp_va = rr.idx_k_comp[sl_idx].va,
            .m_tokens = len_i,
            .pos_start = pos_start,
            .idx_n_heads = i_h,
            .idx_head_dim = i_d,
            .compress_ratio = i_comp,
            .rotary_dim = rot_dim,
            .rope_theta = mc.rope_theta,
            .eps = mc.rms_norm_eps,
            .mrope_pos_va = 0,
            .mrope_len = 0,
            .rope_delta = 0,
        };
        if (len_i > 4 and !capturing and i_h == 4 and i_d == 128) {
            try engine.device.submitKernelEx(rk.q, rk.k.qsa_idx_prep_prefill, .{ len_i, 1, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&ipa), null, prep_opts);
        } else {
            try engine.device.submitKernelEx(rk.q, rk.k.qsa_idx_prep, .{ len_i, i_h + 1, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&ipa), null, prep_opts);
            if (graph) |gc| try gc.recordPatch(patch_idx, @offsetOf(abi.Hix2Qwen4QsaIdxPrepArgs, "pos_start"), .pos_u32);
        }
        if (!(len_i > 4 and !capturing and ((pos_start + len_i) % i_comp) == 0)) {
            try engine.device.submitKernelEx(rk.q, rk.k.qsa_idx_ring_commit, .{ 1, 1, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&ipa), null, q_par);
            if (graph) |gc| try gc.recordPatch(patch_idx, @offsetOf(abi.Hix2Qwen4QsaIdxPrepArgs, "pos_start"), .pos_u32);
        }

        const qpa = abi.Hix2Qwen4QsaPrepArgs{
            .q_gate_va = rk.scratch.qsa_q_gate.va + toff * @as(u64, h_q * 2 * D) * 2,
            .k_va = rk.scratch.qsa_k.va + toff * @as(u64, h_kv * D) * 2,
            .v_va = rk.scratch.qsa_v.va + toff * @as(u64, h_kv * D) * 2,
            .q_norm_w_va = mw.q_norm.va,
            .k_norm_w_va = mw.k_norm.va,
            .q_out_va = rk.scratch.qsa_q.va + toff * @as(u64, h_q * D) * 2,
            .gate_out_va = rk.scratch.qsa_gate.va + toff * @as(u64, h_q * D) * 2,
            .kv_pool_va = qsa_kv_va,
            .block_table_va = qsa_bt_va,
            .m_tokens = len_i,
            .pos_start = pos_start,
            .num_q_heads = h_q,
            .num_kv_heads = h_kv,
            .head_dim = D,
            .rotary_dim = rot_dim,
            .block_size = 16,
            .rope_theta = mc.rope_theta,
            .eps = mc.rms_norm_eps,
            .kv_mode = @backingInt(engine.cfg.kv_mode),
            .mrope_pos_va = 0,
            .mrope_len = 0,
            .rope_delta = 0,
            .kv_host_pool_va = qsa_host_kv_va,
            .kv_res_va = qsa_kv_res_va,
            .kv_stream_blocks = qsa_stream_blocks,
            .kv_stream_slots = qsa_stream_slots,
        };
        try engine.device.submitKernelEx(rk.q, rk.k.qsa_prep, .{ len_i, h_q + h_kv, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&qpa), null, q_par);
        if (graph) |gc| try gc.recordPatch(patch_idx, @offsetOf(abi.Hix2Qwen4QsaPrepArgs, "pos_start"), .pos_u32);

        const seq_len_total: u32 = pos_start + len_i;
        if (!kv_only_prefill and seq_len_total > eff_budget) {
            const topk_toff: u64 = if (tail_sample_only) @as(u64, m_tot - 1) else toff;
            const topk_pos: u32 = if (tail_sample_only) (pos_start + m_tot - 1) else pos_start;
            const topk_len: u32 = if (tail_sample_only) 1 else len_i;
            const tka = abi.Hix2Qwen4QsaIdxTopkArgs{
                .q_idx_va = rk.scratch.qsa_idx_q.va + topk_toff * @as(u64, i_h * i_d) * 2,
                .k_comp_va = rr.idx_k_comp[sl_idx].va,
                .scores_scratch_va = rk.scratch.qsa_scores.va + topk_toff * qsa_score_stride * 4,
                .sel_blocks_va = rk.scratch.qsa_sel_blocks.va + topk_toff * @as(u64, max_sel) * 4,
                .sel_counts_va = rk.scratch.qsa_sel_counts.va + topk_toff * 4,
                .m_tokens = topk_len,
                .pos_start = topk_pos,
                .seq_len_total = seq_len_total,
                .idx_n_heads = i_h,
                .idx_head_dim = i_d,
                .compress_ratio = i_comp,
                .max_sel_blocks = max_sel,
                .idx_scale = idx_scale_qsa,
            };
            if (topk_len > 4 and !capturing and i_d == 128 and i_h <= 8) {
                const n_vis_max: u32 = @min(seq_len_total / i_comp, (topk_pos + topk_len) / i_comp);
                if (n_vis_max > max_sel) {
                    const idx_rdna2 = engine.device.gfxTarget(@intCast(rk.dev_idx)) < 110000;
                    const idx_bm: u32 = if (idx_rdna2) 64 else 32;
                    const idx_bn: u32 = if (idx_rdna2) 128 else 64;
                    const prefill_threads: u32 = if (engine.device.gfxTarget(@intCast(rk.dev_idx)) >= 110000) 128 else 256;
                    try engine.device.submitKernelEx(rk.q, rk.k.qsa_idx_score_gemm, .{ (n_vis_max + idx_bn - 1) / idx_bn, (topk_len + idx_bm - 1) / idx_bm, 1 }, .{ prefill_threads, 1, 1 }, 0, std.mem.asBytes(&tka), null, prep_opts);
                }
                try engine.device.submitKernelEx(rk.q, rk.k.qsa_idx_topk_select, .{ topk_len, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&tka), null, if (n_vis_max > max_sel) q_pipe else q_par);
            } else {
                try engine.device.submitKernelEx(rk.q, rk.k.qsa_idx_topk, .{ topk_len, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&tka), null, prep_opts);
                if (graph) |gc| {
                    try gc.recordPatch(patch_idx, @offsetOf(abi.Hix2Qwen4QsaIdxTopkArgs, "pos_start"), if (tail_sample_only) .last_pos_u32 else .pos_u32);
                    try gc.recordPatch(patch_idx, @offsetOf(abi.Hix2Qwen4QsaIdxTopkArgs, "seq_len_total"), .seq_len_u32);
                }
            }
        }
    }

    fn submitMtpMoePhases(
        self: *MtpRuntime,
        engine: anytype,
        m_eff: u32,
        sub_out_vas: []u64,
        tail_copy: bool,
    ) !void {
        const w = sub_out_vas.len;
        const mc = &engine.w.mc;
        const H: u32 = mc.hidden_size;
        const HC: u32 = mc.hc_count;
        const n_exp: u32 = mc.n_routed_experts;
        const top_k: u32 = mc.num_experts_per_tok;
        const inv_hc: f32 = 1.0 / @as(f32, @floatFromInt(HC));
        if (w > 1) {
            try engine.tp_group.?.allReduceF16Async(sub_out_vas[0..w], sub_out_vas[0..w], @as(usize, m_eff) * @as(usize, H), engine.tp_queues[0..w]);
        }
        for (0..w) |r| {
            const rk = engine.rankAt(r);
            const rr = &self.ranks[r];
            const mw = &(rk.w.mtp.?);
            const sh = rk.w.sh;
            const inter_loc: u32 = sh.tp_inter_local;
            const sh_inter_loc: u32 = sh.sh_inter_local;
            if (tail_copy) {
                try rr.launchAuxBatchCopy(engine.device, rk.q, rk.k.batch_copy_u32, 1, 2, q_pipe);
            }
            const qsa_ca = abi.Hix2Qwen4HcCombineArgs{
                .s_io_va = rk.scratch.s.va,
                .sublayer_out_va = rk.scratch.sub_out.va,
                .inj_logits_va = rk.scratch.hc_inj.va,
                .m_tokens = m_eff,
                .hidden_size = H,
                .hc_count = HC,
                .inv_hc = inv_hc,
            };
            try engine.device.submitKernelEx(rk.q, rk.k.hc_combine, .{ m_eff, HC, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&qsa_ca), null, q_pipe);
            try forward.submitHcSublayerIn(engine, rk, mw.mlp_hc, m_eff, false);
            if (m_eff <= 8) {
                const ra = abi.Hix2Qwen4RouterTopk8Args{
                    .x_va = rk.scratch.blk_in.va,
                    .gate_w_va = mw.moe_gate.va,
                    .out_ids_va = rk.scratch.rids.va,
                    .out_weights_va = rk.scratch.rwts.va,
                    .m_tokens = m_eff,
                    .hidden_size = H,
                    .num_experts = n_exp,
                    .top_k = top_k,
                    .norm_topk_prob = if (mc.norm_topk_prob) 1 else 0,
                    .pad = 0,
                };
                try engine.device.submitKernelEx(rk.q, rk.k.router_topk8, .{ m_eff, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&ra), null, q_pipe);
            } else {
                const rtr_seg = [_]abi.Hix2DenseGemmSeg{.{
                    .x_va = rk.scratch.blk_in.va,
                    .w_va = mw.moe_gate.va,
                    .out_va = rk.scratch.r_out.va,
                    .g_begin = 0,
                    .g_end = 0,
                    .n_rows = n_exp,
                    .ldx = H,
                    .ldo = n_exp,
                    .out_f32 = 1,
                }};
                _ = try dense_gemm.submitExWithSplitK(
                    engine.device,
                    rk.q,
                    rk.dev_idx,
                    rk.k.dense_gemm,
                    m_eff,
                    H,
                    &rtr_seg,
                    false,
                    .{ .va = rk.scratch.dense_sk_partial.va, .bytes = rk.scratch.dense_sk_partial.size },
                    null,
                    q_pipe,
                );
                const rs = abi.Hix2Qwen4RouterSelectArgs{
                    .logits_va = rk.scratch.r_out.va,
                    .out_ids_va = rk.scratch.rids.va,
                    .out_weights_va = rk.scratch.rwts.va,
                    .m_tokens = m_eff,
                    .num_experts = n_exp,
                    .top_k = top_k,
                    .norm_topk_prob = if (mc.norm_topk_prob) 1 else 0,
                    .pad = 0,
                    .pad2 = 0,
                };
                try engine.device.submitKernelEx(rk.q, rk.k.router_select_batch, .{ (m_eff + 3) / 4, 1, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&rs), null, q_pipe);
            }
            if (m_eff < 32) {
                const gusw = abi.Hix2Qwen4MtpDenseGateUpSwigluW8Args{
                    .x_va = rk.scratch.blk_in.va,
                    .w_gate_u8_va = mw.sh_gate.q_u8.va,
                    .w_gate_scale_va = mw.sh_gate.row_scale.va,
                    .w_up_u8_va = mw.sh_up.q_u8.va,
                    .w_up_scale_va = mw.sh_up.row_scale.va,
                    .out_va = rk.scratch.sh_gu.va,
                    .m_tokens = m_eff,
                    .n_rows = mw.sh_gate.rows,
                    .k_cols = mw.sh_gate.cols,
                    .pad = 0,
                };
                try engine.device.submitKernelEx(
                    rk.q,
                    rk.k.mtp_dense_gate_up_swiglu_w8a16,
                    .{ (mw.sh_gate.rows + 3) / 4, (m_eff + 3) / 4, 1 },
                    .{ 128, 1, 1 },
                    0,
                    std.mem.asBytes(&gusw),
                    null,
                    q_par,
                );
            } else {
                try submitMtpDenseW8(engine, rk, rk.scratch.blk_in.va, mw.sh_gate, rk.scratch.sh_gu.va, m_eff, q_par);
                try submitMtpDenseW8(engine, rk, rk.scratch.blk_in.va, mw.sh_up, rr.sh_up_tmp.va, m_eff, q_par);
                const sw_n: u32 = m_eff * sh_inter_loc;
                const sw_args = abi.Hix2Qwen4MtpSwigluArgs{
                    .gate_va = rk.scratch.sh_gu.va,
                    .up_va = rr.sh_up_tmp.va,
                    .out_va = rk.scratch.sh_gu.va,
                    .n_elems = sw_n,
                    .pad = 0,
                };
                const sw_vec_ok = ((sw_n & 3) == 0) and (((rk.scratch.sh_gu.va | rr.sh_up_tmp.va) & 7) == 0);
                const sw_threads: u32 = if (sw_vec_ok) (sw_n >> 2) else sw_n;
                try engine.device.submitKernelEx(rk.q, rk.k.mtp_swiglu, .{ (sw_threads + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&sw_args), null, q_pipe);
            }
            const gu_args = abi.Hix2Qwen4MtpMoeGateUpW8Args{
                .x_va = rk.scratch.blk_in.va,
                .w13_u8_va = mw.experts_w13.q_u8.va,
                .w13_scale_va = mw.experts_w13.row_scale.va,
                .router_ids_va = rk.scratch.rids.va,
                .out_va = rk.scratch.gu.va,
                .m_tokens = m_eff,
                .top_k = top_k,
                .hidden_size = H,
                .inter_size = inter_loc,
            };
            try engine.device.submitKernelEx(rk.q, rk.k.mtp_moe_gate_up_w8a16, .{ (inter_loc + 1) / 2, m_eff * top_k, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&gu_args), null, q_pipe);
            try submitMtpDenseW8(engine, rk, rk.scratch.sh_gu.va, mw.sh_down, rk.scratch.sh_out.va, m_eff, q_par);
            const dn_args = abi.Hix2Qwen4MtpMoeDownW8Args{
                .x_va = rk.scratch.gu.va,
                .w2_u8_va = mw.experts_w2.q_u8.va,
                .w2_scale_va = mw.experts_w2.row_scale.va,
                .router_ids_va = rk.scratch.rids.va,
                .out_va = rk.scratch.r_out.va,
                .m_tokens = m_eff,
                .top_k = top_k,
                .hidden_size = H,
                .inter_size = inter_loc,
            };
            try engine.device.submitKernelEx(rk.q, rk.k.mtp_moe_down_w8a16, .{ (H + 1) / 2, m_eff * top_k, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&dn_args), null, q_pipe);
            if (w == 1) {
                const mhcna = abi.Hix2Qwen4MoeHcCombineNormArgs{
                    .x_va = rk.scratch.blk_in.va,
                    .routed_outs_va = rk.scratch.r_out.va,
                    .shared_out_va = rk.scratch.sh_out.va,
                    .shared_gate_w_va = mw.sh_gate_w.va,
                    .router_wts_va = rk.scratch.rwts.va,
                    .inj_logits_va = rk.scratch.hc_inj.va,
                    .s_io_va = rk.scratch.s.va,
                    .next_norm_w_va = mw.final_hc.norm.va,
                    .s_hat_out_va = rk.scratch.s_hat.va,
                    .m_tokens = m_eff,
                    .hidden_size = H,
                    .top_k = top_k,
                    .hc_count = HC,
                    .inv_hc = inv_hc,
                    .eps = mc.rms_norm_eps,
                };
                try engine.device.submitKernelEx(rk.q, rk.k.moe_hc_combine_norm, .{ m_eff, HC, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&mhcna), null, q_pipe);
            } else {
                const mca = abi.Hix2Qwen4MoeCombineArgs{
                    .x_va = rk.scratch.blk_in.va,
                    .routed_outs_va = rk.scratch.r_out.va,
                    .shared_out_va = rk.scratch.sh_out.va,
                    .shared_gate_w_va = mw.sh_gate_w.va,
                    .router_wts_va = rk.scratch.rwts.va,
                    .out_va = rk.scratch.sub_out.va,
                    .m_tokens = m_eff,
                    .hidden_size = H,
                    .top_k = top_k,
                    .pad = 0,
                };
                try engine.device.submitKernelEx(rk.q, rk.k.moe_combine, .{ m_eff, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&mca), null, q_pipe);
            }
        }
        if (w > 1) {
            try engine.tp_group.?.allReduceF16Async(sub_out_vas[0..w], sub_out_vas[0..w], @as(usize, m_eff) * @as(usize, H), engine.tp_queues[0..w]);
            for (0..w) |r| {
                const rk = engine.rankAt(r);
                const mw = &(rk.w.mtp.?);
                const mlp_cna = abi.Hix2Qwen4HcCombineNormArgs{
                    .s_io_va = rk.scratch.s.va,
                    .sublayer_out_va = rk.scratch.sub_out.va,
                    .inj_logits_va = rk.scratch.hc_inj.va,
                    .norm_w_va = mw.final_hc.norm.va,
                    .s_hat_out_va = rk.scratch.s_hat.va,
                    .m_tokens = m_eff,
                    .hidden_size = H,
                    .hc_count = HC,
                    .inv_hc = inv_hc,
                    .eps = mc.rms_norm_eps,
                    .pad = 0,
                };
                try engine.device.submitKernelEx(rk.q, rk.k.hc_combine_norm, .{ m_eff, if (m_eff > 32) @as(u32, 1) else HC, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&mlp_cna), null, q_pipe);
            }
        }
    }

    fn argmaxF32Row(row: []const f32) u32 {
        var best_idx: usize = 0;
        var best_val: f32 = -std.math.inf(f32);
        for (row, 0..) |v, i| {
            if (v > best_val) {
                best_val = v;
                best_idx = i;
            }
        }
        return @intCast(best_idx);
    }

    /// Runs a batched MTP forward pass across `items`, supporting `items.len == 1`
    /// (with AQL graph capture/replay up to `MAX_VERIFY_ROWS`) and `items.len > 1`
    /// (concurrent speculative batching without graph capture).
    pub fn mtpForwardBatch(
        self: *MtpRuntime,
        engine: anytype,
        items: []const MtpBatchItem,
        out_tokens: []u32,
        out_logits_rows: ?[]f32,
        skip_kv_sync: bool,
    ) !void {
        if (items.len == 0) return;
        std.debug.assert(items.len <= self.slots.len and items.len <= engine.batch_tok_offs.len);
        try self.drainAsyncPrefill(engine);
        engine.stopMegaWorker();
        engine.stopVerifyMegaWorker();
        const w: usize = @intCast(engine.tp_world);
        const mc = &engine.w.mc;

        var m_tot: u32 = 0;
        var n_sample: usize = 0;
        var any_stoch = false;
        var pos_step_arr: [256]u32 = undefined;
        var len_step_arr: [256]u32 = undefined;
        var slot_step_arr: [256]usize = undefined;
        var end_step_arr: [256]usize = undefined;
        std.debug.assert(items.len <= pos_step_arr.len);
        for (items, 0..) |it, bi| {
            engine.batch_tok_offs[bi] = m_tot;
            m_tot += @intCast(it.tokens.len);
            pos_step_arr[bi] = it.pos_start;
            len_step_arr[bi] = @intCast(it.tokens.len);
            slot_step_arr[bi] = it.sl_idx;
            end_step_arr[bi] = it.pos_start + @as(u32, @intCast(it.tokens.len));
            if (it.do_sample) {
                n_sample += 1;
                if (it.sampling.temperature > 0.0) any_stoch = true;
            }
        }
        const mtp_stage_active: bool = if (self.ranks[0].qsa_kvstream) |*mqs|
            forward.computeQsaStageMode(mqs, pos_step_arr[0..items.len], len_step_arr[0..items.len])
        else
            false;
        var mtp_stage_counts: [abi.HIX2_TP_MAX_WORLD]?qsa_kvstream_mod.QsaKvStream.StageCounts = @splat(null);
        std.debug.assert(m_tot > 0 and m_tot <= engine.cfg.max_chunk);
        std.debug.assert(out_tokens.len >= n_sample);

        const H: u32 = mc.hidden_size;
        const HC: u32 = mc.hc_count;
        const HCH: u32 = HC * H;
        const D: u32 = mc.head_dim;
        const i_comp: u32 = mc.indexer_compress_ratio;
        const eff_budget: u32 = engine.effectiveIndexerBudget();
        const max_sel: u32 = @max(@as(u32, 1), eff_budget / i_comp);
        const vocab_size: u32 = mc.vocab_size;

        var all_have_target_s = true;
        for (items) |it| {
            if (it.target_s_vas == null) {
                all_have_target_s = false;
                break;
            }
        }
        var need_sfence = false;
        var src_mode: u8 = if (items[0].target_s_vas == null) 0 else 1;
        var src_is_graphable = (items.len == 1);
        const tail_sample_only = (items.len == 1) and (m_tot > 1) and items[0].do_sample and all_have_target_s and ((HC & 1) == 0);
        var rank_hid_src_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
        var rank_needs_gather: [abi.HIX2_TP_MAX_WORLD]bool = @splat(false);

        for (0..w) |r| {
            const rk = engine.rankAt(r);
            const rr = &self.ranks[r];
            if (!skip_kv_sync) {
                for (items) |it| {
                    try rr.kv_pager.ensureRangeAllLayers(it.sl_idx, it.pos_start, it.tokens.len);
                }
                try rr.kv_pager.syncTablesToDevice(engine.device, &rr.arena);
            }
            if (rr.qsa_kvstream) |*mqs| {
                if (mtp_stage_active) {
                    const sc = (if (items.len == 1)
                        try mqs.tryBuildAndUploadInRingPrefill(&rr.kv_pager, slot_step_arr[0], pos_step_arr[0], end_step_arr[0])
                    else
                        null) orelse try mqs.buildAndUploadCompactedStage(&rr.kv_pager, slot_step_arr[0..items.len], pos_step_arr[0..items.len], end_step_arr[0..items.len]);
                    mqs.ring_dirty = true;
                    mtp_stage_counts[r] = sc;
                } else if (mqs.ring_dirty) {
                    if (!try mqs.seedRingMapsFromInRingPrefill(engine.device, &rr.kv_pager)) {
                        try mqs.submitResetRingAllLayers(engine.device, rk.q, rk.k.qsa_kv_reset_ring, q_pipe);
                    }
                }
            }
            if (rr.tok_ids_host.host_ptr) |hp| {
                const dst: [*]u32 = @ptrCast(@alignCast(hp));
                for (items, 0..) |it, bi| {
                    const off_i = engine.batch_tok_offs[bi];
                    @memcpy(dst[off_i .. off_i + it.tokens.len], it.tokens);
                }
                need_sfence = true;
            } else {
                var tok_host_off: u64 = 0;
                for (items) |it| {
                    const bytes = it.tokens.len * 4;
                    try rk.scratch_arena.copyIn(engine.device, .{
                        .va = rk.scratch.tok_ids.va + tok_host_off,
                        .offset = rk.scratch.tok_ids.offset + tok_host_off,
                        .size = bytes,
                    }, std.mem.sliceAsBytes(it.tokens));
                    tok_host_off += bytes;
                }
            }

            if (items.len == 1) {
                if (tail_sample_only) {
                    const tail_s_src = rk.scratch.s.va + @as(u64, m_tot - 1) * @as(u64, HCH) * 2;
                    const tail_inj_src = rk.scratch.hc_inj.va + @as(u64, m_tot - 1) * @as(u64, HC) * 2;
                    try rr.prepareD2DCopyDescEx(engine.device, 0, rk.scratch.s.va, rr.last_s_mtp.va + @as(u64, items[0].sl_idx) * @as(u64, HCH) * 2, HCH * 2, false);
                    try rr.prepareD2DCopyDescEx(engine.device, 1, tail_s_src, rk.scratch.s.va, HCH * 2, false);
                    try rr.prepareD2DCopyDescEx(engine.device, 2, tail_inj_src, rk.scratch.hc_inj.va, HC * 2, true);
                } else {
                    const last_off: u64 = @as(u64, m_tot - 1) * @as(u64, HCH) * 2;
                    try rr.prepareD2DCopyDescEx(
                        engine.device,
                        0,
                        rk.scratch.s.va + last_off,
                        rr.last_s_mtp.va + @as(u64, items[0].sl_idx) * @as(u64, HCH) * 2,
                        HCH * 2,
                        false,
                    );
                }
                if (rr.aux_descs_buf.host_ptr != null) need_sfence = true;
                if (items[0].target_s_vas) |vas| {
                    const mode_r: u8 = if (vas[r] == rr.target_s_stage.va)
                        1
                    else if (vas[r] == rk.scratch.s.va)
                        2
                    else
                        255;
                    if (r == 0) {
                        src_mode = mode_r;
                    } else if (mode_r != src_mode) {
                        src_mode = 255;
                    }
                    if (mode_r == 255) src_is_graphable = false;
                    rank_hid_src_vas[r] = vas[r];
                } else {
                    rank_hid_src_vas[r] = rr.last_s_mtp.va + @as(u64, items[0].sl_idx) * @as(u64, HCH) * 2;
                }
            } else {
                var contig_vas = (items[0].target_s_vas != null);
                if (contig_vas) {
                    const base_va = items[0].target_s_vas.?[r];
                    for (items, 0..) |it, bi| {
                        if (it.target_s_vas) |vas| {
                            const expect_va = base_va + @as(u64, engine.batch_tok_offs[bi]) * @as(u64, HCH) * 2;
                            if (vas[r] != expect_va) {
                                contig_vas = false;
                                break;
                            }
                        } else {
                            contig_vas = false;
                            break;
                        }
                    }
                }
                if (contig_vas) {
                    rank_hid_src_vas[r] = items[0].target_s_vas.?[r];
                } else {
                    rank_needs_gather[r] = true;
                    rank_hid_src_vas[r] = rr.target_s_stage.va;
                    for (items, 0..) |it, bi| {
                        const src_va_i = if (it.target_s_vas) |vas| vas[r] else rr.last_s_mtp.va + @as(u64, it.sl_idx) * @as(u64, HCH) * 2;
                        const dst_va_i = rr.target_s_stage.va + @as(u64, engine.batch_tok_offs[bi]) * @as(u64, HCH) * 2;
                        try rr.prepareD2DCopyDescEx(
                            engine.device,
                            AUX_DESC_SLOTS + items.len + bi,
                            src_va_i,
                            dst_va_i,
                            it.tokens.len * HCH * 2,
                            false,
                        );
                    }
                }
                for (items, 0..) |it, bi| {
                    const last_off_i: u64 = (@as(u64, engine.batch_tok_offs[bi]) + @as(u64, it.tokens.len) - 1) * @as(u64, HCH) * 2;
                    try rr.prepareD2DCopyDescEx(
                        engine.device,
                        AUX_DESC_SLOTS + bi,
                        rk.scratch.s.va + last_off_i,
                        rr.last_s_mtp.va + @as(u64, it.sl_idx) * @as(u64, HCH) * 2,
                        HCH * 2,
                        false,
                    );
                }
                if (rr.aux_descs_buf.host_ptr != null) need_sfence = true;
            }
        }
        if (src_mode == 255) src_is_graphable = false;
        if (need_sfence) {
            asm volatile ("sfence" ::: .{ .memory = true });
        }
        if (mtp_stage_active) {
            for (0..w) |r| {
                const rk = engine.rankAt(r);
                const rr = &self.ranks[r];
                if (rr.qsa_kvstream) |*mqs| {
                    if (mtp_stage_counts[r]) |sc| {
                        if (sc.n_copy > 0) {
                            try mqs.submitLayerStageCopy(engine.device, rk.k.qsa_kv_stage_copy, 0, sc.n_copy, &.{}, &mqs.stage_done_sigs[0]);
                        }
                    }
                }
            }
        }

        const can_use_graph = engine.cfg.enable_graphs and !mtp_stage_active and
            (items.len == 1) and
            (m_tot <= MAX_VERIFY_ROWS) and
            (!any_stoch) and
            (out_logits_rows == null) and
            src_is_graphable and
            (n_sample <= 1);
        const defer_mtp_sig = (n_sample == 0) and self.prefill_async_sigs_inited and
            (engine.prof == null or !engine.prof.?.wantPhases());
        const kv_only_prefill = (n_sample == 0) and all_have_target_s and !can_use_graph;
        var graph_replayed = false;
        var active_capture = false;
        var captured_this_call = false;
        var tp_entries: [abi.HIX2_TP_MAX_WORLD]*MtpGraphCache.Entry = undefined;
        var tp_capturing: [abi.HIX2_TP_MAX_WORLD]bool = @splat(false);
        errdefer if (active_capture) {
            for (0..w) |r| {
                if (tp_capturing[r]) {
                    engine.device.endGraphCapture(engine.rankAt(r).q) catch {};
                    self.ranks[r].graph_cache.invalidate(tp_entries[r]);
                }
            }
        };

        if (can_use_graph) {
            const rk0_g = engine.rankAt(0);
            const it0 = items[0];
            const seq_len_total_g: u32 = it0.pos_start + m_tot;
            const use_sparse_g: u32 = if (seq_len_total_g > eff_budget) 1 else 0;
            const span_g: u32 = if (use_sparse_g != 0) @min(seq_len_total_g, eff_budget) else seq_len_total_g;
            const attn_len_g: u32 = if (tail_sample_only) 1 else m_tot;
            const can_split_g = (attn_len_g <= engine.max_split_toks) and (span_g >= 128);
            const split_cnt_g: u8 = if (can_split_g)
                @intCast(forward.computeQsaNumSplits(engine.device, @intCast(rk0_g.dev_idx), rk0_g.w.sh.h_kv_local, attn_len_g, span_g, 1))
            else
                0;
            const g_key: MtpGraphKey = .{
                .slot_idx = @intCast(it0.sl_idx),
                .m_tokens = @intCast(m_tot),
                .src_mode = src_mode,
                .do_sample_last = if (n_sample > 0) 1 else 0,
                .use_sparse = @intCast(use_sparse_g),
                .split_cnt = split_cnt_g,
                .tail_only = if (tail_sample_only) 1 else 0,
            };
            var all_hit = true;
            for (0..w) |r| {
                if (self.ranks[r].graph_cache.find(g_key)) |entry| {
                    tp_entries[r] = entry;
                } else {
                    all_hit = false;
                }
            }
            if (all_hit) {
                for (0..w) |r| {
                    const rk = engine.rankAt(r);
                    const rr = &self.ranks[r];
                    if (rr.qsa_kvstream) |*mqs| {
                        if (tail_sample_only) {
                            const tail_offs = [_]u32{ m_tot - 1 };
                            const tail_slots = [_]usize{ it0.sl_idx };
                            const tail_pos = [_]u32{ it0.pos_start + m_tot - 1 };
                            const tail_lens = [_]u32{ 1 };
                            forward.writeQsaLayerResolveItems(
                                mqs,
                                &rr.kv_pager,
                                0,
                                rk.scratch,
                                &tail_offs,
                                eff_budget,
                                max_sel,
                                &tail_slots,
                                &tail_pos,
                                &tail_lens,
                            );
                        } else {
                            forward.writeQsaLayerResolveItems(
                                mqs,
                                &rr.kv_pager,
                                0,
                                rk.scratch,
                                engine.batch_tok_offs[0..items.len],
                                eff_budget,
                                max_sel,
                                slot_step_arr[0..items.len],
                                pos_step_arr[0..items.len],
                                len_step_arr[0..items.len],
                            );
                        }
                    }
                    tp_entries[r].graph.applyPatchesExWithLen(&.{it0.pos_start}, &.{m_tot}, &.{0.0}, 0, 0);
                    const done_sig: *hal.Signal = if (defer_mtp_sig) &self.prefill_async_sigs[r] else rk.sig;
                    try engine.device.replayGraph(rk.q, &tp_entries[r].graph, done_sig);
                }
                graph_replayed = true;
            } else {
                for (0..w) |r| {
                    const rk = engine.rankAt(r);
                    const gc = &self.ranks[r].graph_cache;
                    if (gc.find(g_key)) |stale| gc.invalidate(stale);
                    var hit_r = false;
                    tp_entries[r] = try gc.acquire(self.allocator, engine.device, rk.dev_idx, g_key, &hit_r);
                    try engine.device.beginGraphCapture(rk.q, &tp_entries[r].graph);
                    tp_capturing[r] = true;
                }
                active_capture = true;
                captured_this_call = true;
            }
        }

        if (!graph_replayed) {
            const m_eff: u32 = if (tail_sample_only) 1 else m_tot;
            var sub_out_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
            for (0..w) |r| {
                const rk = engine.rankAt(r);
                const rr = &self.ranks[r];
                const mw = &(rk.w.mtp.?);
                const sh = rk.w.sh;
                const h_q: u32 = sh.h_q_local;
                const h_kv: u32 = sh.h_kv_local;
                sub_out_vas[r] = rk.scratch.sub_out.va;

                if (rank_needs_gather[r]) {
                    try rr.launchAuxBatchCopy(engine.device, rk.q, rk.k.batch_copy_u32, AUX_DESC_SLOTS + items.len, items.len, q_pipe);
                }

                const tok_ids_va: u64 = if (rr.tok_ids_host.host_ptr != null) rr.tok_ids_host.va else rk.scratch.tok_ids.va;
                try submitMtpEmbedAndFc(engine, rk, rr, tok_ids_va, rank_hid_src_vas[r], m_tot);

                // MTP Layer 0 QSA
                try forward.submitHcSublayerIn(engine, rk, mw.attn_hc, m_tot, false);
                try submitMtpDenseW8(engine, rk, rk.scratch.blk_in.va, mw.q_proj, rk.scratch.qsa_q_gate.va, m_tot, q_pipe);
                try submitMtpDenseW8(engine, rk, rk.scratch.blk_in.va, mw.k_proj, rk.scratch.qsa_k.va, m_tot, q_par);
                try submitMtpDenseW8(engine, rk, rk.scratch.blk_in.va, mw.v_proj, rk.scratch.qsa_v.va, m_tot, q_par);
                try submitMtpDenseW8(engine, rk, rk.scratch.blk_in.va, mw.idx_qk, rk.scratch.qsa_idx_qk.va, m_tot, q_par);

                const prefill_threads: u32 = if (engine.device.gfxTarget(@intCast(rk.dev_idx)) >= 110000) 128 else 256;
                const cu_count: u32 = prefill_heuristics.cuCount(engine.device, @intCast(rk.dev_idx));
                const max_blks_per_seq: u64 = rr.kv_pager.maxLogicalBlocksForLayer(0);
                const m_is_stream = (rr.qsa_kvstream != null);
                const m_is_stage = m_is_stream and (mtp_stage_counts[r] != null);
                const m_stage_n = if (mtp_stage_counts[r]) |sc| sc.n_active else 0;
                const m_stage_copy = if (mtp_stage_counts[r]) |sc| sc.n_copy else 0;
                const m_stage_in_ring = if (mtp_stage_counts[r]) |sc| sc.in_ring else false;
                const qsa_kv_va: u64 = if (rr.qsa_kvstream) |*mqs|
                    (if (m_is_stage and !m_stage_in_ring) mqs.stageVa() else mqs.ringLayerVa(0))
                else
                    rr.kv_pager.kv_pool_slices[0].va;
                const qsa_kv_res_va: u64 = if (rr.qsa_kvstream) |*mqs|
                    (if (m_is_stage) mqs.stageMapVa() else mqs.resVa(0))
                else
                    0;
                const qsa_host_kv_va: u64 = if (rr.qsa_kvstream) |*mqs| mqs.hostLayerVa(0) else 0;
                const qsa_stream_blocks: u32 = if (rr.qsa_kvstream) |*mqs| @intCast(mqs.cfg.n_host_blocks) else 0;
                const qsa_stream_slots: u32 = if (rr.qsa_kvstream) |*mqs|
                    (if (m_is_stage) m_stage_n else @intCast(mqs.cfg.n_ring_slots))
                else
                    0;
                if (m_is_stage and m_stage_copy > 0) {
                    const mqs = &(rr.qsa_kvstream.?);
                    try engine.device.submitBarrierEx(
                        rk.q,
                        &.{ mqs.stage_done_sigs[0] },
                        null,
                        .{ .barrier = true, .acquire = .system, .release = .agent },
                    );
                }

                for (items, 0..) |it, bi| {
                    const toff: u64 = engine.batch_tok_offs[bi];
                    const len_i: u32 = @intCast(it.tokens.len);
                    const qsa_bt_va = rr.kv_pager.block_table_slices[0].va + @as(u64, it.sl_idx) * max_blks_per_seq * 4;
                    try submitMtpQsaPrepTopk(
                        engine,
                        rk,
                        rr,
                        it.sl_idx,
                        toff,
                        len_i,
                        it.pos_start,
                        m_tot,
                        qsa_kv_va,
                        qsa_kv_res_va,
                        qsa_host_kv_va,
                        qsa_stream_blocks,
                        qsa_stream_slots,
                        qsa_bt_va,
                        kv_only_prefill,
                        tail_sample_only,
                        if (active_capture) &tp_entries[r].graph else null,
                        @intCast(bi),
                        @intCast(bi),
                    );
                }

                if (kv_only_prefill) {
                    const done_sig: *hal.Signal = if (defer_mtp_sig) &self.prefill_async_sigs[r] else rk.sig;
                    try engine.device.submitBarrier(rk.q, &.{}, done_sig);
                    continue;
                }

                if (m_is_stream and !m_is_stage) {
                    const mqs = &(rr.qsa_kvstream.?);
                    if (tail_sample_only) {
                        const tail_offs = [_]u32{ m_tot - 1 };
                        const tail_slots = [_]usize{ items[0].sl_idx };
                        const tail_pos = [_]u32{ items[0].pos_start + m_tot - 1 };
                        const tail_lens = [_]u32{ 1 };
                        forward.writeQsaLayerResolveItems(
                            mqs,
                            &rr.kv_pager,
                            0,
                            rk.scratch,
                            &tail_offs,
                            eff_budget,
                            max_sel,
                            &tail_slots,
                            &tail_pos,
                            &tail_lens,
                        );
                    } else {
                        forward.writeQsaLayerResolveItems(
                            mqs,
                            &rr.kv_pager,
                            0,
                            rk.scratch,
                            engine.batch_tok_offs[0..items.len],
                            eff_budget,
                            max_sel,
                            slot_step_arr[0..items.len],
                            pos_step_arr[0..items.len],
                            len_step_arr[0..items.len],
                        );
                    }
                    try forward.submitQsaRingResolveAndCopy(engine.device, rk, mqs, 0, @intCast(items.len));
                }

                for (items, 0..) |it, bi| {
                    const toff: u64 = engine.batch_tok_offs[bi];
                    const len_i: u32 = @intCast(it.tokens.len);
                    const attn_toff: u64 = if (tail_sample_only) @as(u64, m_tot - 1) else toff;
                    const attn_pos: u32 = if (tail_sample_only) (it.pos_start + m_tot - 1) else it.pos_start;
                    const attn_len: u32 = if (tail_sample_only) 1 else len_i;
                    const qsa_bt_va = rr.kv_pager.block_table_slices[0].va + @as(u64, it.sl_idx) * max_blks_per_seq * 4;
                    const attn_bt_va: u64 = if (m_is_stage) rr.qsa_kvstream.?.stageBtVa(0, bi) else qsa_bt_va;
                    const attn_res_va: u64 = if (m_is_stage) 0 else qsa_kv_res_va;
                    const seq_len_total: u32 = it.pos_start + len_i;
                    const use_sparse: u32 = if (seq_len_total > eff_budget) 1 else 0;
                    const span: u32 = if (use_sparse != 0) @min(seq_len_total, eff_budget) else seq_len_total;
                    const sel_blks_va = if (use_sparse != 0) rk.scratch.qsa_sel_blocks.va + attn_toff * @as(u64, max_sel) * 4 else 0;
                    const sel_cnts_va = if (use_sparse != 0) rk.scratch.qsa_sel_counts.va + attn_toff * 4 else 0;
                    const attn_opts = if (bi == 0) q_pipe else q_par;
                    if (attn_len > 8 and !active_capture and h_kv > 0 and (h_q % h_kv) == 0 and (h_q / h_kv) <= 8 and D == 256) {
                        const n_splits_i: u32 = if (attn_len > engine.max_split_toks) 1 else blk: {
                            const tile_q: u32 = if (attn_len >= 12) 8 else 4;
                            break :blk prefill_heuristics.computeAttnSplits(cu_count, attn_len, tile_q, h_kv, span, 16, 4, @intCast(types.qsa_max_splits));
                        };
                        try forward.submitQsaAttnPrefillRes(
                            engine,
                            rk,
                            qsa_kv_va,
                            attn_res_va,
                            attn_bt_va,
                            sel_blks_va,
                            sel_cnts_va,
                            attn_toff,
                            attn_len,
                            attn_pos,
                            seq_len_total,
                            use_sparse,
                            max_sel,
                            n_splits_i,
                            0,
                            prefill_threads,
                            attn_opts,
                        );
                        if (n_splits_i > 1) {
                            try forward.submitQsaAttnReduce(engine, rk, attn_toff, attn_len, 0, n_splits_i, q_pipe);
                        }
                    } else {
                        const can_split = (attn_len <= engine.max_split_toks) and
                            ((attn_len <= MAX_VERIFY_ROWS and span >= 128) or
                            (attn_len > MAX_VERIFY_ROWS and prefill_heuristics.computeAttnSplits(cu_count, attn_len, 1, h_kv, span, 16, 4, @intCast(types.qsa_max_splits)) > 1));
                        _ = try forward.submitQsaAttnExResPatched(
                            engine,
                            rk,
                            qsa_kv_va,
                            attn_res_va,
                            attn_bt_va,
                            sel_blks_va,
                            sel_cnts_va,
                            attn_toff,
                            attn_len,
                            attn_pos,
                            seq_len_total,
                            use_sparse,
                            max_sel,
                            span,
                            can_split,
                            can_split,
                            0,
                            attn_opts,
                            if (active_capture) &tp_entries[r].graph else null,
                            @intCast(bi),
                            @intCast(items.len),
                            if (tail_sample_only) .last_pos_u32 else .pos_u32,
                        );
                    }
                }

                const o_proj_x_va: u64 = if (tail_sample_only)
                    rk.scratch.qsa_attn_out.va + @as(u64, m_tot - 1) * @as(u64, mw.o_proj.cols) * 2
                else
                    rk.scratch.qsa_attn_out.va;
                try submitMtpDenseW8(engine, rk, o_proj_x_va, mw.o_proj, rk.scratch.sub_out.va, m_eff, q_pipe);
            }

            if (!kv_only_prefill) {
                try self.submitMtpMoePhases(engine, m_eff, sub_out_vas[0..w], tail_sample_only);

                var all_q4_lm = (!any_stoch) and (n_sample == 1);
                if (all_q4_lm) {
                    for (0..w) |r| {
                        if (engine.rankAt(r).w.mtp.?.lm_head_q4 == null) {
                            all_q4_lm = false;
                            break;
                        }
                    }
                }

                // Save last token's multi_hidden for chained speculative steps & optionally compute logits.
                for (0..w) |r| {
                    const rk = engine.rankAt(r);
                    const rr = &self.ranks[r];
                    const mw = &(rk.w.mtp.?);
                    if (items.len == 1) {
                        try rr.launchD2DCopySlot(engine.device, rk.q, rk.k.batch_copy_u32, 0, HCH * 2, q_pipe);
                    } else {
                        try rr.launchAuxBatchCopy(engine.device, rk.q, rk.k.batch_copy_u32, AUX_DESC_SLOTS, items.len, q_pipe);
                    }
                    if (n_sample > 0) {
                        var s_idx: usize = 0;
                        for (items, 0..) |it, bi| {
                            if (!it.do_sample) continue;
                            const last_off_i: u64 = if (tail_sample_only)
                                0
                            else
                                (@as(u64, engine.batch_tok_offs[bi]) + @as(u64, it.tokens.len) - 1) * @as(u64, HCH) * 2;
                            try forward.submitHcDownUpFrom(
                                engine,
                                rk,
                                rk.scratch.s_hat.va + last_off_i,
                                mw.final_hc.down.va,
                                0,
                                mw.final_hc.up.va,
                                rk.scratch.final_h.va + @as(u64, s_idx) * @as(u64, H) * 2,
                                1,
                            );
                            s_idx += 1;
                        }
                        if (!all_q4_lm) {
                            try forward.submitV5Dense(engine, rk, rk.scratch.final_h.va, rk.w.lm_head, rk.scratch.logits.va, @intCast(n_sample), rk.w.sh.vocab_local, true);
                        }
                    } else if (!active_capture) {
                        const done_sig: *hal.Signal = if (defer_mtp_sig) &self.prefill_async_sigs[r] else rk.sig;
                        try engine.device.submitBarrier(rk.q, &.{}, done_sig);
                    }
                }

            if (n_sample == 0) {
                if (active_capture) {
                    const it0 = items[0];
                    for (0..w) |r| {
                        const rk = engine.rankAt(r);
                        try engine.device.endGraphCapture(rk.q);
                        tp_capturing[r] = false;
                        tp_entries[r].graph.applyPatchesExWithLen(&.{it0.pos_start}, &.{m_tot}, &.{0.0}, 0, 0);
                        try engine.device.replayGraph(rk.q, &tp_entries[r].graph, rk.sig);
                    }
                    active_capture = false;
                }
            } else if (all_q4_lm) {
                if (w == 1) {
                    const rk = engine.rankAt(0);
                    const rr = &self.ranks[0];
                    const out_tok_va = if (rr.out_tok_host.host_ptr != null) rr.out_tok_host.va else engine.stepOutTokVa(0, rk);
                    try submitMtpQ4LmArgmax(engine, rk, rr, out_tok_va, 0);
                    if (active_capture) {
                        try engine.device.endGraphCapture(rk.q);
                        tp_capturing[0] = false;
                        active_capture = false;
                        tp_entries[0].graph.applyPatchesExWithLen(&.{items[0].pos_start}, &.{m_tot}, &.{0.0}, 0, 0);
                        try engine.device.replayGraph(rk.q, &tp_entries[0].graph, rk.sig);
                    } else {
                        try engine.device.submitBarrier(rk.q, &.{}, rk.sig);
                    }
                } else {
                    var val_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
                    var idx_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
                    var out_tok_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
                    var vocab_offs: [abi.HIX2_TP_MAX_WORLD]u32 = @splat(0);
                    var tp_sigs_val: [abi.HIX2_TP_MAX_WORLD]hal.Signal = undefined;
                    for (0..w) |r| {
                        const rk = engine.rankAt(r);
                        const rr = &self.ranks[r];
                        val_vas[r] = rk.scratch.argmax_tp_val.va;
                        idx_vas[r] = rk.scratch.argmax_tp_idx.va;
                        out_tok_vas[r] = if (r == 0 and rr.out_tok_host.host_ptr != null) rr.out_tok_host.va else engine.stepOutTokVa(r, rk);
                        vocab_offs[r] = rk.w.sh.vocab_start;
                        tp_sigs_val[r] = rk.sig.*;
                        try submitMtpQ4LmArgmax(engine, rk, rr, rk.scratch.argmax_tp_idx.va, rk.scratch.argmax_tp_val.va);
                    }
                    if (active_capture) {
                        try engine.tp_group.?.argmaxF32Async(val_vas[0..w], idx_vas[0..w], out_tok_vas[0..w], vocab_offs[0..w], 1, engine.tp_queues[0..w], null);
                        for (0..w) |r| {
                            const rk = engine.rankAt(r);
                            try engine.device.endGraphCapture(rk.q);
                            tp_capturing[r] = false;
                            tp_entries[r].graph.applyPatchesExWithLen(&.{items[0].pos_start}, &.{m_tot}, &.{0.0}, 0, 0);
                            try engine.device.replayGraph(rk.q, &tp_entries[r].graph, rk.sig);
                        }
                        active_capture = false;
                    } else {
                        try engine.tp_group.?.argmaxF32Async(val_vas[0..w], idx_vas[0..w], out_tok_vas[0..w], vocab_offs[0..w], 1, engine.tp_queues[0..w], tp_sigs_val[0..w]);
                    }
                }
            } else if (!any_stoch) {
                const use_pinned_out = (self.ranks[0].out_tok_host.host_ptr != null and n_sample <= self.max_verify_rows_cap);
                if (w == 1) {
                    const rk = engine.rankAt(0);
                    const rr = &self.ranks[0];
                    const out_tok_base_va = if (use_pinned_out) rr.out_tok_host.va else engine.stepOutTokVa(0, rk);
                    try submitMtpSoftcapArgmax(engine, rk, rk.scratch.logits.va, rk.scratch.argmax_part_val.va, rk.scratch.argmax_part_idx.va, out_tok_base_va, null, vocab_size, mc.final_logit_softcapping, n_sample, q_pipe, q_par);
                    if (active_capture) {
                        try engine.device.endGraphCapture(rk.q);
                        tp_capturing[0] = false;
                        active_capture = false;
                        tp_entries[0].graph.applyPatchesExWithLen(&.{items[0].pos_start}, &.{m_tot}, &.{0.0}, 0, 0);
                        try engine.device.replayGraph(rk.q, &tp_entries[0].graph, rk.sig);
                    } else {
                        try engine.device.submitBarrier(rk.q, &.{}, rk.sig);
                    }
                } else {
                    var val_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
                    var idx_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
                    var out_tok_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
                    var vocab_offs: [abi.HIX2_TP_MAX_WORLD]u32 = @splat(0);
                    var tp_sigs_val: [abi.HIX2_TP_MAX_WORLD]hal.Signal = undefined;
                    for (0..w) |r| {
                        const rk = engine.rankAt(r);
                        const rr = &self.ranks[r];
                        const v_loc: u32 = rk.w.sh.vocab_local;
                        val_vas[r] = rk.scratch.argmax_tp_val.va;
                        idx_vas[r] = rk.scratch.argmax_tp_idx.va;
                        out_tok_vas[r] = if (r == 0 and use_pinned_out) rr.out_tok_host.va else engine.stepOutTokVa(r, rk);
                        vocab_offs[r] = rk.w.sh.vocab_start;
                        tp_sigs_val[r] = rk.sig.*;
                        try submitMtpSoftcapArgmax(engine, rk, rk.scratch.logits.va, rk.scratch.argmax_part_val.va, rk.scratch.argmax_part_idx.va, rk.scratch.argmax_tp_idx.va, rk.scratch.argmax_tp_val.va, v_loc, mc.final_logit_softcapping, n_sample, q_pipe, q_par);
                    }
                    if (active_capture) {
                        try engine.tp_group.?.argmaxF32Async(val_vas[0..w], idx_vas[0..w], out_tok_vas[0..w], vocab_offs[0..w], @intCast(n_sample), engine.tp_queues[0..w], null);
                        for (0..w) |r| {
                            const rk = engine.rankAt(r);
                            try engine.device.endGraphCapture(rk.q);
                            tp_capturing[r] = false;
                            tp_entries[r].graph.applyPatchesExWithLen(&.{items[0].pos_start}, &.{m_tot}, &.{0.0}, 0, 0);
                            try engine.device.replayGraph(rk.q, &tp_entries[r].graph, rk.sig);
                        }
                        active_capture = false;
                    } else {
                        try engine.tp_group.?.argmaxF32Async(val_vas[0..w], idx_vas[0..w], out_tok_vas[0..w], vocab_offs[0..w], @intCast(n_sample), engine.tp_queues[0..w], tp_sigs_val[0..w]);
                    }
                }
            }
        }
        }

        if (n_sample == 0) {
            if (defer_mtp_sig and !captured_this_call) {
                self.prefill_async_inflight = true;
                return;
            }
            for (0..w) |r| {
                const rk = engine.rankAt(r);
                try engine.device.waitSignal(rk.q, rk.sig, 10_000_000_000);
            }
            return;
        }

        if (!any_stoch) {
            for (0..w) |r| {
                const rk = engine.rankAt(r);
                try engine.device.waitSignal(rk.q, rk.sig, 10_000_000_000);
            }
            const rk0 = engine.rankAt(0);
            const rr0 = &self.ranks[0];
            if (rr0.out_tok_host.host_ptr != null and n_sample <= self.max_verify_rows_cap) {
                asm volatile ("lfence" ::: .{ .memory = true });
                const ptr: [*]const u32 = @ptrCast(@alignCast(rr0.out_tok_host.host_ptr.?));
                @memcpy(out_tokens[0..n_sample], ptr[0..n_sample]);
                return;
            }
            if (engine.step_io_bufs[0]) |io_buf| {
                if (io_buf.host_ptr) |hp| {
                    asm volatile ("lfence" ::: .{ .memory = true });
                    const ptr: [*]const u32 = @ptrCast(@alignCast(hp + engine.step_io_out_off));
                    @memcpy(out_tokens[0..n_sample], ptr[0..n_sample]);
                    return;
                }
            }
            try rk0.scratch_arena.copyOut(engine.device, std.mem.sliceAsBytes(out_tokens[0..n_sample]), .{
                .va = rk0.scratch.out_tok.va,
                .offset = rk0.scratch.out_tok.offset,
                .size = n_sample * 4,
            });
            return;
        }

        // Stochastic draft sampling: read full draft logits so verifyStochasticF32WithScratch is 100% exact.
        for (0..w) |r| {
            const rk = engine.rankAt(r);
            try engine.device.submitBarrier(rk.q, &.{}, rk.sig);
        }
        for (0..w) |r| {
            const rk = engine.rankAt(r);
            try engine.device.waitSignal(rk.q, rk.sig, 10_000_000_000);
        }
        const lg_rows = out_logits_rows orelse blk_fallback: {
            try self.ensureStochasticHostBuffers(vocab_size, n_sample, n_sample);
            break :blk_fallback self.draft_logits_host[0 .. n_sample * vocab_size];
        };
        std.debug.assert(lg_rows.len >= n_sample * vocab_size);
        var s_out_idx: usize = 0;
        for (items) |it| {
            if (!it.do_sample) continue;
            const row = lg_rows[s_out_idx * vocab_size ..][0..vocab_size];
            try engine.copyOutFullLogits(row, s_out_idx);
            if (it.sampling.temperature > 0.0) {
                const rand_u = util.sampling.nextPrngU01(&self.prng_state, 0);
                const sp_u = util.sampling.SamplingParams{
                    .temperature = it.sampling.temperature,
                    .top_p = it.sampling.top_p,
                    .top_k = it.sampling.top_k,
                    .seed = it.sampling.seed,
                };
                out_tokens[s_out_idx] = util.sampling.sampleFromLogits(row, sp_u, mc.final_logit_softcapping, rand_u);
            } else {
                out_tokens[s_out_idx] = argmaxF32Row(row);
            }
            s_out_idx += 1;
        }
    }

    /// Runs MTP forward pass over `tokens` (`m_tokens <= max_chunk`) at MTP KV positions
    /// `[pos_start .. pos_start + m_tokens)`. When `target_s_vas` is non-null, reads
    /// `[m_tokens, HCH]` target hidden states per rank; otherwise reads `last_s_mtp[sl_idx]`
    /// (for 1-token chained speculative drafting).
    pub fn mtpForwardTokens(
        self: *MtpRuntime,
        engine: anytype,
        sl_idx: usize,
        tokens: []const u32,
        target_s_vas: ?[]const u64,
        pos_start: u32,
        do_sample_last: bool,
        sampling: api.SamplingParams,
        out_logits_row: ?[]f32,
        skip_kv_sync: bool,
    ) !u32 {
        var vas_arr: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
        if (target_s_vas) |vas| {
            @memcpy(vas_arr[0..vas.len], vas);
        }
        const item = [_]MtpBatchItem{.{
            .sl_idx = sl_idx,
            .tokens = tokens,
            .target_s_vas = if (target_s_vas != null) vas_arr else null,
            .pos_start = pos_start,
            .do_sample = do_sample_last,
            .sampling = sampling,
        }};
        var out_tok: [1]u32 = .{0};
        try self.mtpForwardBatch(engine, &item, out_tok[0 .. if (do_sample_last) 1 else 0], out_logits_row, skip_kv_sync);
        return out_tok[0];
    }

    fn stageTargetSFromScratch(
        self: *MtpRuntime,
        engine: anytype,
        src_tok_off: usize,
        n_toks: usize,
    ) ![abi.HIX2_TP_MAX_WORLD]u64 {
        const w: usize = @intCast(engine.tp_world);
        const HCH: usize = @as(usize, engine.w.mc.hc_count) * @as(usize, engine.w.mc.hidden_size);
        var vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
        for (0..w) |r| {
            const rk = engine.rankAt(r);
            const rr = &self.ranks[r];
            if (src_tok_off == 0) {
                vas[r] = rk.scratch.s.va;
            } else {
                try rr.submitD2DCopy(
                    engine.device,
                    rk.q,
                    rk.k.batch_copy_u32,
                    2,
                    rk.scratch.s.va + src_tok_off * HCH * 2,
                    rr.target_s_stage.va,
                    n_toks * HCH * 2,
                    q_pipe,
                );
                vas[r] = rr.target_s_stage.va;
            }
        }
        return vas;
    }

    /// Stages committed target hidden state slices for active `work` items into
    /// `rr.target_s_stage` sequentially using snap descriptor region 2 (race-free
    /// with `mtpForwardBatch` aux descriptors and snap save/restore regions 0/1).
    fn stageBatchTargetS(
        self: *MtpRuntime,
        engine: anytype,
        work: []BatchSlotWork,
    ) !void {
        const w: usize = @intCast(engine.tp_world);
        const HCH: usize = @as(usize, engine.w.mc.hc_count) * @as(usize, engine.w.mc.hidden_size);
        var stage_off: usize = 0;
        for (work) |*bw| {
            bw.target_s_off = stage_off;
            if (bw.eligible) stage_off += bw.commit_n;
        }
        if (stage_off == 0) return;

        for (0..w) |r| {
            const rk = engine.rankAt(r);
            const rr = &self.ranks[r];
            var n_descs: usize = 0;
            for (work) |*bw| {
                if (!bw.eligible or bw.commit_n == 0) continue;
                const total_bytes = bw.commit_n * HCH * 2;
                const src_base = rk.scratch.s.va + @as(u64, bw.verify_tok_off) * @as(u64, HCH) * 2;
                const dst_base = rr.target_s_stage.va + @as(u64, bw.target_s_off) * @as(u64, HCH) * 2;
                var off_b: usize = 0;
                while (off_b < total_bytes) {
                    const chunk_b = @min(SNAP_COPY_CHUNK_BYTES, total_bytes - off_b);
                    rr.snap_descs_host[n_descs] = .{
                        .src_va = src_base + off_b,
                        .dst_va = dst_base + off_b,
                        .count_u32 = @intCast(chunk_b / 4),
                        .pad = 0,
                    };
                    n_descs += 1;
                    off_b += chunk_b;
                }
            }
            try rr.flushSnapDescsRegion(engine.device, rk.q, rk.k.batch_copy_u32, 2, n_descs, q_pipe);
        }
    }

    /// Syncs a completed target prefill chunk (`next_tokens.len == len`) into MTP KV cache.
    /// Expects `rk.scratch.s + src_tok_off * HCH * 2` to hold the target pre-mixer hidden states.
    pub fn syncPrefillChunk(
        self: *MtpRuntime,
        engine: anytype,
        sl: *const types.Qwen4SeqSlot,
        src_tok_off: usize,
        pos_start: u32,
        next_tokens: []const u32,
        is_last: bool,
    ) !void {
        return self.syncPrefillChunkWithVas(engine, sl, null, src_tok_off, pos_start, next_tokens, is_last);
    }

    fn syncPrefillChunkWithVas(
        self: *MtpRuntime,
        engine: anytype,
        sl: *const types.Qwen4SeqSlot,
        vas_override: ?[abi.HIX2_TP_MAX_WORLD]u64,
        src_tok_off: usize,
        pos_start: u32,
        next_tokens: []const u32,
        is_last: bool,
    ) !void {
        try self.drainAsyncPrefill(engine);
        const ms = &self.slots[sl.slot_idx];
        if (ms.last_req_id != sl.req_id) {
            ms.last_req_id = sl.req_id;
            ms.sched.resetForRequest();
            ms.reset();
            // Anchor MTP locally at the first uncached token position so radix prefix hits
            // (`pos_start > 0`) start cleanly at local MTP position 0 with shift-invariant RoPE.
            ms.pos_offset = pos_start;
            ms.synced_pos = pos_start;
            if (self.active_bank_slot) |abs| {
                if (abs == sl.slot_idx) self.active_bank = 0;
            }
            for (self.ranks) |*rr| rr.kv_pager.freeSequence(sl.slot_idx);
        }
        if (self.force_k0_verify and engine.supportsVerifyMegakernelForSlot(sl, 1)) {
            return;
        }
        if (pos_start != ms.synced_pos or pos_start < ms.pos_offset) {
            return;
        }
        if (next_tokens.len == 0) return;

        const w: usize = @intCast(engine.tp_world);
        const vocab_size: usize = @intCast(engine.w.mc.vocab_size);
        const is_stoch = (sl.sampling.temperature > 0.0);
        if (is_last and is_stoch) {
            try self.ensureStochasticHostBuffers(vocab_size, MAX_MTP_DRAFT, MAX_VERIFY_ROWS);
        }

        const vas = vas_override orelse try self.stageTargetSFromScratch(engine, src_tok_off, next_tokens.len);
        const out_lg: ?[]f32 = if (is_last and is_stoch) self.draft_logits_host[0..vocab_size] else null;
        const local_pos: u32 = @intCast(@as(usize, pos_start) - ms.pos_offset);
        const d0 = try self.mtpForwardTokens(
            engine,
            sl.slot_idx,
            next_tokens,
            vas[0..w],
            local_pos,
            is_last,
            sl.sampling,
            out_lg,
            false,
        );
        ms.synced_pos += next_tokens.len;
        ms.cooldown_pending = 0;
        if (is_last) {
            ms.first_draft_tok = d0;
            ms.next_draft_valid = true;
            if (is_stoch) self.saveSlotD0Logits(sl.slot_idx, vocab_size, self.draft_logits_host[0..vocab_size]);
        }
    }

    /// Syncs MTP state after a `forwardBatch` step (prefill chunks, ragged-mixed decode slots,
    /// or fallback batched decode). Decode slots buffer target hidden states into `cooldown_s`
    /// before any prefill `mtpForwardTokens` overwrites `rk.scratch.s`.
    pub fn syncBatchStep(
        self: *MtpRuntime,
        engine: anytype,
        cands: []const types.StepCandidate,
    ) !void {
        if (cands.len == 0) return;
        try self.drainAsyncPrefill(engine);
        const w: usize = @intCast(engine.tp_world);
        const mc = &engine.w.mc;
        const vocab_size: usize = @intCast(mc.vocab_size);
        const HCH: usize = @as(usize, mc.hc_count) * @as(usize, mc.hidden_size);
        const flush_cap: usize = @min(COOLDOWN_S_CAP, @max(@as(usize, 1), engine.cfg.max_chunk));

        const MAX_SYNC_BATCH: usize = 128;
        var cd_indices: [MAX_SYNC_BATCH]usize = undefined;
        var n_cd: usize = 0;
        var pf_indices: [MAX_SYNC_BATCH]usize = undefined;
        var pf_tok_offs: [MAX_SYNC_BATCH]usize = undefined;
        var n_pf: usize = 0;

        for (cands, 0..) |c, bi| {
            const sl = &engine.slots[c.slot_idx];
            if (!sl.in_use or sl.req_id != c.req_id) continue;
            if (c.is_decode) {
                if (self.force_k0_verify) continue;
                const ms = &self.slots[c.slot_idx];
                if (ms.last_req_id == sl.req_id and
                    ms.synced_pos >= ms.pos_offset and
                    ms.synced_pos + ms.cooldown_pending == c.pos_start and
                    sl.history.items.len >= c.pos_start + 2 and
                    ms.cooldown_pending < COOLDOWN_S_CAP and
                    n_cd < MAX_SYNC_BATCH and
                    n_cd < self.ranks[0].aux_descs_cap - AUX_DESC_SLOTS)
                {
                    cd_indices[n_cd] = bi;
                    n_cd += 1;
                }
            } else if (c.len > 0 and sl.history.items.len >= c.pos_start + 1 + c.len and n_pf < MAX_SYNC_BATCH) {
                if (!(self.force_k0_verify and engine.supportsVerifyMegakernelForSlot(sl, 1))) {
                    pf_indices[n_pf] = bi;
                    pf_tok_offs[n_pf] = engine.batch_tok_offs[bi];
                    n_pf += 1;
                }
            }
        }

        var ran_mtp_forward = false;
        if (n_cd > 0) {
            var need_sfence = false;
            for (0..w) |r| {
                const rk = engine.rankAt(r);
                const rr = &self.ranks[r];
                for (cd_indices[0..n_cd], 0..) |bi, ci| {
                    const c = cands[bi];
                    const ms = &self.slots[c.slot_idx];
                    const src_va = rk.scratch.s.va + @as(u64, engine.batch_tok_offs[bi]) * @as(u64, HCH) * 2;
                    const dst_va = rr.cooldown_s[c.slot_idx].va + @as(u64, ms.cooldown_pending) * @as(u64, HCH) * 2;
                    try rr.prepareD2DCopyDescEx(engine.device, AUX_DESC_SLOTS + ci, src_va, dst_va, HCH * 2, false);
                }
                if (rr.aux_descs_buf.host_ptr != null) need_sfence = true;
            }
            if (need_sfence) asm volatile ("sfence" ::: .{ .memory = true });
            for (0..w) |r| {
                const rk = engine.rankAt(r);
                const rr = &self.ranks[r];
                try rr.launchAuxBatchCopy(engine.device, rk.q, rk.k.batch_copy_u32, AUX_DESC_SLOTS, n_cd, q_pipe);
            }
            for (cd_indices[0..n_cd]) |bi| {
                const c = cands[bi];
                const ms = &self.slots[c.slot_idx];
                ms.cooldown_pending += 1;
                ms.next_draft_valid = false;
            }
        }

        if (n_pf == 1) {
            const bi = pf_indices[0];
            const c = cands[bi];
            const sl = &engine.slots[c.slot_idx];
            const next_toks = sl.history.items[c.pos_start + 1 .. c.pos_start + 1 + c.len];
            try self.syncPrefillChunkWithVas(engine, sl, null, pf_tok_offs[0], c.pos_start, next_toks, c.is_last);
            ran_mtp_forward = true;
        } else if (n_pf >= 2) {
            var pf_stage_offs: [MAX_SYNC_BATCH]usize = undefined;
            var stage_off: usize = 0;
            for (pf_indices[0..n_pf], 0..) |bi, pi| {
                pf_stage_offs[pi] = stage_off;
                stage_off += cands[bi].len;
            }
            for (0..w) |r| {
                const rk = engine.rankAt(r);
                const rr = &self.ranks[r];
                const max_chunks_per_item = @max(@as(usize, 1), rr.snap_desc_region_cap / n_pf);
                var n_descs: usize = 0;
                for (pf_indices[0..n_pf], 0..) |bi, pi| {
                    const c = cands[bi];
                    const total_bytes = c.len * HCH * 2;
                    const min_chunk_b = std.mem.alignForward(usize, (total_bytes + max_chunks_per_item - 1) / max_chunks_per_item, 4);
                    const step_b = @max(SNAP_COPY_CHUNK_BYTES, min_chunk_b);
                    const src_base = rk.scratch.s.va + @as(u64, pf_tok_offs[pi]) * @as(u64, HCH) * 2;
                    const dst_base = rr.target_s_stage.va + @as(u64, pf_stage_offs[pi]) * @as(u64, HCH) * 2;
                    var off_b: usize = 0;
                    while (off_b < total_bytes) {
                        const chunk_b = @min(step_b, total_bytes - off_b);
                        rr.snap_descs_host[n_descs] = .{
                            .src_va = src_base + off_b,
                            .dst_va = dst_base + off_b,
                            .count_u32 = @intCast(chunk_b / 4),
                            .pad = 0,
                        };
                        n_descs += 1;
                        off_b += chunk_b;
                    }
                }
                try rr.flushSnapDescsRegion(engine.device, rk.q, rk.k.batch_copy_u32, 2, n_descs, q_pipe);
            }
            for (pf_indices[0..n_pf], 0..) |bi, pi| {
                const c = cands[bi];
                const sl = &engine.slots[c.slot_idx];
                const next_toks = sl.history.items[c.pos_start + 1 .. c.pos_start + 1 + c.len];
                var vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
                for (0..w) |r| {
                    vas[r] = self.ranks[r].target_s_stage.va + @as(u64, pf_stage_offs[pi]) * @as(u64, HCH) * 2;
                }
                try self.syncPrefillChunkWithVas(engine, sl, vas, 0, c.pos_start, next_toks, c.is_last);
                ran_mtp_forward = true;
            }
        }

        if (n_cd > 0) {
            for (cd_indices[0..n_cd]) |bi| {
                const c = cands[bi];
                const sl = &engine.slots[c.slot_idx];
                const ms = &self.slots[c.slot_idx];
                if (ms.cooldown_pending < flush_cap) continue;
                const is_stoch = (sl.sampling.temperature > 0.0);
                if (is_stoch) try self.ensureStochasticHostBuffers(vocab_size, MAX_MTP_DRAFT, MAX_VERIFY_ROWS);
                const n_pend: usize = ms.cooldown_pending;
                const tok_slice = sl.history.items[ms.synced_pos + 1 .. ms.synced_pos + 1 + n_pend];
                var cd_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
                for (0..w) |r| cd_vas[r] = self.ranks[r].cooldown_s[c.slot_idx].va;
                const out_lg: ?[]f32 = if (is_stoch) self.draft_logits_host[0..vocab_size] else null;
                const d0 = try self.mtpForwardTokens(
                    engine,
                    c.slot_idx,
                    tok_slice,
                    cd_vas[0..w],
                    @intCast(ms.synced_pos - ms.pos_offset),
                    true,
                    sl.sampling,
                    out_lg,
                    false,
                );
                ms.synced_pos += n_pend;
                ms.cooldown_pending = 0;
                ms.first_draft_tok = d0;
                ms.next_draft_valid = true;
                if (is_stoch) self.saveSlotD0Logits(c.slot_idx, vocab_size, self.draft_logits_host[0..vocab_size]);
                ran_mtp_forward = true;
            }
            if (!ran_mtp_forward) {
                for (0..w) |r| {
                    const rk = engine.rankAt(r);
                    try engine.device.submitBarrier(rk.q, &.{}, rk.sig);
                }
                for (0..w) |r| {
                    const rk = engine.rankAt(r);
                    try engine.device.waitSignal(rk.q, rk.sig, 10_000_000_000);
                }
            }
        }
    }

    fn slotSupportsBankedVerify(engine: anytype, sl: *const types.Qwen4SeqSlot) bool {
        const mc = &engine.w.mc;
        return engine.w.expert_pager == null and
            engine.qsa_ws == null and
            sl.mrope_pos.len == 0 and
            sl.vis_emb.len == 0 and
            sl.rope_delta == 0 and
            (engine.w.num_ple_layers == 0 or (mc.ple_conv_kernel_size -| 1) * @max(@as(u32, 1), mc.ngram_size) <= 16) and
            mc.indexer_compress_ratio <= 16;
    }

    /// Ensures MTP KV capacity and syncs tables once across all ranks before chained drafting.
    pub fn prepareDraftKvRange(
        self: *MtpRuntime,
        engine: anytype,
        items: []const MtpBatchItem,
    ) !void {
        if (items.len == 0) return;
        const w: usize = @intCast(engine.tp_world);
        for (0..w) |r| {
            const rr = &self.ranks[r];
            for (items) |it| {
                if (it.tokens.len > 0) {
                    try rr.kv_pager.ensureRangeAllLayers(it.sl_idx, it.pos_start, it.tokens.len);
                }
            }
            try rr.kv_pager.syncTablesToDevice(engine.device, &rr.arena);
        }
    }

    /// Executes `n_steps` greedy chained m=1 MTP draft steps (`d_1 .. d_{n_steps}`)
    /// inside a single captured/replayed multi-step AQL graph across all TP ranks.
    /// Folds `idx_ring_save` (slot 3) at preamble, chains `rk.scratch.tok_ids[s]`
    /// and `rk.scratch.s` in VRAM across steps, saves final `last_s_mtp` (slot 0),
    /// and copies `n_steps` drafted tokens to `rr0.out_tok_host` (slot 5).
    fn ensureMtpMegaState(self: *MtpRuntime, engine: anytype) !bool {
        if (self.no_mega) return false;
        if (self.mega_inited) return self.mega_eligible;
        self.mega_inited = true;
        self.mega_eligible = false;

        const w: usize = @intCast(engine.tp_world);
        if (w > 1 and engine.tp_group == null) return false;
        const mc = &engine.w.mc;
        if (mc.head_dim != 256 or mc.indexer_head_dim != 128 or
            mc.hidden_size == 0 or mc.hidden_size > 4096 or (mc.hidden_size & 127) != 0 or
            mc.n_routed_experts == 0 or mc.n_routed_experts > 512 or
            mc.num_experts_per_tok == 0 or mc.num_experts_per_tok > 16 or
            mc.indexer_n_heads == 0 or mc.indexer_n_heads > 4 or
            mc.hc_count == 0 or mc.hc_count > 8 or
            mc.hc_lowrank == 0 or mc.hc_lowrank > 2048)
        {
            return false;
        }

        var env_ctas: ?u32 = null;
        if (std.c.getenv("HIX2_MTP_MEGA_CTAS")) |raw| {
            const s = std.mem.sliceTo(raw, 0);
            if (std.fmt.parseInt(u32, s, 10)) |v| {
                if (v >= 1) env_ctas = v;
            } else |_| {}
        }
        const cta_cap: u32 = @min(@as(u32, 144), abi.HIX2_QWEN4_MEGA_MAX_CTAS);
        var min_ctas: u32 = abi.HIX2_QWEN4_MEGA_MAX_CTAS;
        for (0..w) |r| {
            const rk = engine.rankAt(r);
            const rr = &self.ranks[r];
            if (rk.w.mtp == null or rk.w.mtp.?.lm_head_q4 == null or rr.qsa_kvstream != null) return false;
            const gpu = engine.device.gpuInfo(rk.dev_idx);
            const kern = if (w > 1) rk.k.mtp_draft_mega_tp else rk.k.mtp_draft_mega;
            const cu_cnt: u32 = prefill_heuristics.cuCount(engine.device, @intCast(rk.dev_idx));
            const raw_res: u32 = megakernel.maxResidentCtasWithSgpr(gpu, 256, 0, kern);
            if (raw_res == 0) return false;
            const max_res: u32 = @min(raw_res, abi.HIX2_QWEN4_MEGA_MAX_CTAS);
            var cap: u32 = @min(cu_cnt * 2, @min(max_res, cta_cap));
            if (env_ctas) |v| cap = @min(v, max_res);
            if (cap == 0) return false;
            _ = megakernel.checkMegaResidency(gpu, cap, 256, 0, kern) catch return false;
            min_ctas = @min(min_ctas, cap);
        }
        if (min_ctas == 0) return false;

        const zero_sync: [2048]u8 = @splat(0);
        const idx_scale_qsa: f32 = @floatCast(1.0 / @sqrt(@as(f64, @floatFromInt(mc.indexer_head_dim))));
        const qsa_attn_scale: f32 = @floatCast(1.0 / @sqrt(@as(f64, @floatFromInt(mc.head_dim))));
        const inv_hc: f32 = 1.0 / @as(f32, @floatFromInt(mc.hc_count));
        const rot_dim: u32 = @intFromFloat(@round(@as(f64, @floatFromInt(mc.head_dim)) * @as(f64, mc.partial_rotary_factor)));

        for (0..w) |r| {
            const rk = engine.rankAt(r);
            const rr = &self.ranks[r];
            const mw = &(rk.w.mtp.?);
            const sh = rk.w.sh;
            const q4 = mw.lm_head_q4.?;
            const mem_kind = engine.weightsMemKind();
            if (rr.mtp_mega_sync_buf == null) {
                rr.mtp_mega_sync_buf = try engine.device.allocMem(rk.dev_idx, 2048, mem_kind);
                try engine.device.copyH2D(rr.mtp_mega_sync_buf.?, 0, &zero_sync);
            }
            if (rr.mtp_mega_state_buf == null) {
                rr.mtp_mega_state_buf = try engine.device.allocMem(rk.dev_idx, @sizeOf(abi.Hix2Qwen4MtpMegaState), mem_kind);
            }
            rr.mtp_mega_ctas = min_ctas;
            const p2p_va: u64 = if (w > 1) engine.tp_group.?.state_vas[r] else 0;
            const out_host_va: u64 = if (r == 0 and rr.out_tok_host.host_ptr != null) rr.out_tok_host.va else 0;
            const st = abi.Hix2Qwen4MtpMegaState{
                .barrier_ctr_va = rr.mtp_mega_sync_buf.?.va,
                .barrier_gen_va = rr.mtp_mega_sync_buf.?.va + 1024,
                .p2p_state_va = p2p_va,
                .embed_row_i8_va = rk.w.embed_row_i8.va,
                .embed_row_scale_va = rk.w.embed_row_scale.va,
                .pre_fc_norm_emb_va = mw.pre_fc_norm_embedding.va,
                .pre_fc_norm_hid_va = mw.pre_fc_norm_hidden.va,
                .fc_emb_u8_va = mw.fc_embedding.q_u8.va,
                .fc_emb_sc_va = mw.fc_embedding.row_scale.va,
                .fc_hid_u8_va = mw.fc_hidden.q_u8.va,
                .fc_hid_sc_va = mw.fc_hidden.row_scale.va,
                .attn_hc_norm_va = mw.attn_hc.norm.va,
                .attn_hc_down_va = mw.attn_hc.down.va,
                .attn_hc_up_va = mw.attn_hc.up.va,
                .attn_hc_inj_va = mw.attn_hc.inj.va,
                .q_u8_va = mw.q_proj.q_u8.va,
                .q_sc_va = mw.q_proj.row_scale.va,
                .k_u8_va = mw.k_proj.q_u8.va,
                .k_sc_va = mw.k_proj.row_scale.va,
                .v_u8_va = mw.v_proj.q_u8.va,
                .v_sc_va = mw.v_proj.row_scale.va,
                .o_u8_va = mw.o_proj.q_u8.va,
                .o_sc_va = mw.o_proj.row_scale.va,
                .q_norm_va = mw.q_norm.va,
                .k_norm_va = mw.k_norm.va,
                .idx_qk_u8_va = mw.idx_qk.q_u8.va,
                .idx_qk_sc_va = mw.idx_qk.row_scale.va,
                .idx_q_ln_va = mw.idx_q_ln.va,
                .idx_k_ln_va = mw.idx_k_ln.va,
                .mlp_hc_norm_va = mw.mlp_hc.norm.va,
                .mlp_hc_down_va = mw.mlp_hc.down.va,
                .mlp_hc_up_va = mw.mlp_hc.up.va,
                .mlp_hc_inj_va = mw.mlp_hc.inj.va,
                .moe_gate_va = mw.moe_gate.va,
                .sh_gate_w_va = mw.sh_gate_w.va,
                .sh_gate_u8_va = mw.sh_gate.q_u8.va,
                .sh_gate_sc_va = mw.sh_gate.row_scale.va,
                .sh_up_u8_va = mw.sh_up.q_u8.va,
                .sh_up_sc_va = mw.sh_up.row_scale.va,
                .sh_down_u8_va = mw.sh_down.q_u8.va,
                .sh_down_sc_va = mw.sh_down.row_scale.va,
                .exp_w13_u8_va = mw.experts_w13.q_u8.va,
                .exp_w13_sc_va = mw.experts_w13.row_scale.va,
                .exp_w2_u8_va = mw.experts_w2.q_u8.va,
                .exp_w2_sc_va = mw.experts_w2.row_scale.va,
                .final_hc_norm_va = mw.final_hc.norm.va,
                .final_hc_down_va = mw.final_hc.down.va,
                .final_hc_up_va = mw.final_hc.up.va,
                .lm_q4_w_va = q4.w_q4.va,
                .lm_q4_sc_va = q4.w_scale.va,
                .s_va = rk.scratch.s.va,
                .s_hat_va = rk.scratch.s_hat.va,
                .hc_u_va = rk.scratch.hc_u.va,
                .hc_inj_va = rk.scratch.hc_inj.va,
                .blk_in_va = rk.scratch.blk_in.va,
                .sub_out_va = rk.scratch.sub_out.va,
                .final_h_va = rk.scratch.final_h.va,
                .norm_emb_va = rr.norm_emb.va,
                .norm_hid_va = rr.norm_hid.va,
                .qsa_q_gate_va = rk.scratch.qsa_q_gate.va,
                .qsa_k_va = rk.scratch.qsa_k.va,
                .qsa_v_va = rk.scratch.qsa_v.va,
                .qsa_idx_qk_va = rk.scratch.qsa_idx_qk.va,
                .qsa_idx_q_va = rk.scratch.qsa_idx_q.va,
                .qsa_q_va = rk.scratch.qsa_q.va,
                .qsa_gate_va = rk.scratch.qsa_gate.va,
                .qsa_attn_out_va = rk.scratch.qsa_attn_out.va,
                .qsa_scores_va = rk.scratch.qsa_scores.va,
                .qsa_sel_blocks_va = rk.scratch.qsa_sel_blocks.va,
                .qsa_sel_counts_va = rk.scratch.qsa_sel_counts.va,
                .qsa_split_ml_va = rk.scratch.qsa_split_ml.va,
                .qsa_split_acc_va = rk.scratch.qsa_split_acc.va,
                .kv_pool_va = rr.kv_pager.kv_pool_slices[0].va,
                .rids_va = rk.scratch.rids.va,
                .rwts_va = rk.scratch.rwts.va,
                .sh_gu_va = rk.scratch.sh_gu.va,
                .sh_out_va = rk.scratch.sh_out.va,
                .gu_va = rk.scratch.gu.va,
                .tok_ids_va = rk.scratch.tok_ids.va,
                .q4_part_val_va = rr.q4_part_val.va,
                .q4_part_idx_va = rr.q4_part_idx.va,
                .out_tok_host_va = out_host_va,
                .hidden_size = mc.hidden_size,
                .hc_count = mc.hc_count,
                .hc_lowrank = mc.hc_lowrank,
                .head_dim = mc.head_dim,
                .rotary_dim = rot_dim,
                .num_q_heads = sh.h_q_local,
                .num_kv_heads = sh.h_kv_local,
                .idx_n_heads = mc.indexer_n_heads,
                .idx_head_dim = mc.indexer_head_dim,
                .idx_compress_ratio = @max(@as(u32, 1), mc.indexer_compress_ratio),
                .n_routed_experts = mc.n_routed_experts,
                .top_k = mc.num_experts_per_tok,
                .inter_local = sh.tp_inter_local,
                .sh_inter_local = sh.sh_inter_local,
                .vocab_size = mc.vocab_size,
                .vocab_local = q4.vocab_local,
                .vocab_start = sh.vocab_start,
                .q4_col_off = q4.col_off,
                .q4_rot_in = q4.rot_in,
                .block_size = 16,
                .kv_mode = @backingInt(engine.cfg.kv_mode),
                .norm_topk_prob = if (mc.norm_topk_prob) 1 else 0,
                .mega_ctas = min_ctas,
                .rank = @intCast(r),
                .rms_eps = mc.rms_norm_eps,
                .rope_theta = mc.rope_theta,
                .inv_hc = inv_hc,
                .qsa_attn_scale = qsa_attn_scale,
                .qsa_idx_scale = idx_scale_qsa,
                .pad = 0,
            };
            try engine.device.copyH2D(rr.mtp_mega_state_buf.?, 0, std.mem.asBytes(&st));
        }

        self.mega_eligible = true;
        return true;
    }

    /// True when the persistent MTP draft monokernel is available and enabled.
    fn supportsMtpDraftMega(self: *MtpRuntime, engine: anytype) !bool {
        if (self.no_mega or util.env.getQwen4NoMega()) return false;
        return self.ensureMtpMegaState(engine);
    }

    /// Advances the 1-layer MTP KV/indexer state through committed `tokens` in a
    /// single persistent mega launch, reading target hidden rows from `rk.scratch.s`
    /// (the verify output layout) and returning the next draft token in `out_tok`.
    /// Falls back (`false`) when the mega path is unavailable or inputs are not
    /// contiguous in `rk.scratch.s`.
    fn mtpAdvanceTokensMega(
        self: *MtpRuntime,
        engine: anytype,
        sl_idx: usize,
        tokens: []const u32,
        target_s_vas: []const u64,
        pos_start: u32,
        out_tok: *u32,
    ) !bool {
        if (tokens.len == 0 or tokens.len > MAX_VERIFY_ROWS) return false;
        const w: usize = @intCast(engine.tp_world);
        if (target_s_vas.len < w) return false;
        const mc = &engine.w.mc;
        const H: u32 = mc.hidden_size;
        const HC: u32 = mc.hc_count;
        const HCH: u64 = @as(u64, HC) * @as(u64, H);
        for (0..w) |r| {
            const rk = engine.rankAt(r);
            const rr = &self.ranks[r];
            if (target_s_vas[r] != rk.scratch.s.va) return false;
            if (rr.tok_ids_host.host_ptr == null) return false;
            if (r == 0 and rr.out_tok_host.host_ptr == null) return false;
        }
        if (!(try self.supportsMtpDraftMega(engine))) return false;

        try self.drainAsyncPrefill(engine);
        engine.stopMegaWorker();
        engine.stopVerifyMegaWorker();

        for (0..w) |r| {
            const rr = &self.ranks[r];
            const dst: [*]u32 = @ptrCast(@alignCast(rr.tok_ids_host.host_ptr.?));
            @memcpy(dst[0..tokens.len], tokens);
            try rr.kv_pager.ensureRangeAllLayers(sl_idx, pos_start, tokens.len);
            try rr.kv_pager.syncTablesToDevice(engine.device, &rr.arena);
        }
        asm volatile ("sfence" ::: .{ .memory = true });

        const i_comp: u32 = mc.indexer_compress_ratio;
        const eff_budget: u32 = engine.effectiveIndexerBudget();
        const max_sel: u32 = @max(@as(u32, 1), eff_budget / i_comp);
        for (0..w) |r| {
            const rk = engine.rankAt(r);
            const rr = &self.ranks[r];
            const max_blks_per_seq: u64 = rr.kv_pager.maxLogicalBlocksForLayer(0);
            const qsa_bt_va: u64 = rr.kv_pager.block_table_slices[0].va + @as(u64, sl_idx) * max_blks_per_seq * 4;
            const step_args = abi.Hix2Qwen4MtpMegaStepArgs{
                .state_va = rr.mtp_mega_state_buf.?.va,
                .last_s_slot_va = rr.last_s_mtp.va + @as(u64, sl_idx) * HCH * 2,
                .kv_bt_va = qsa_bt_va,
                .idx_k_ring_va = rr.idx_k_ring[sl_idx].va,
                // Advance mode (`pad = 1`) passes the pinned token array here and skips
                // the draft-mode ring-save preamble (host restored `idx_k_ring` already).
                .idx_ring_save_va = rr.tok_ids_host.va,
                .idx_k_comp_va = rr.idx_k_comp[sl_idx].va,
                .d0 = tokens[0],
                .pos_start = pos_start,
                .n_steps = @intCast(tokens.len),
                .eff_budget = eff_budget,
                .max_sel_blocks = max_sel,
                .pad = 1,
            };
            const kern = if (w > 1) rk.k.mtp_draft_mega_tp else rk.k.mtp_draft_mega;
            try engine.device.submitKernelEx(
                rk.q,
                kern,
                .{ rr.mtp_mega_ctas, 1, 1 },
                .{ 256, 1, 1 },
                0,
                std.mem.asBytes(&step_args),
                rk.sig,
                q_sys,
            );
        }
        for (0..w) |r| {
            const rk = engine.rankAt(r);
            try engine.device.waitSignal(rk.q, rk.sig, 10_000_000_000);
        }
        asm volatile ("lfence" ::: .{ .memory = true });
        const out_ptr: [*]const u32 = @ptrCast(@alignCast(self.ranks[0].out_tok_host.host_ptr.?));
        out_tok.* = out_ptr[tokens.len - 1];
        return true;
    }

    pub fn mtpDraftChainGreedy(
        self: *MtpRuntime,
        engine: anytype,
        sl_idx: usize,
        d0: u32,
        local_pos_before: u32,
        n_steps: usize,
        out_toks: []u32,
    ) !void {
        if (n_steps == 0) return;
        std.debug.assert(n_steps <= MAX_MTP_DRAFT and out_toks.len >= n_steps);
        try self.drainAsyncPrefill(engine);
        engine.stopMegaWorker();
        engine.stopVerifyMegaWorker();

        const w: usize = @intCast(engine.tp_world);
        const mc = &engine.w.mc;
        const H: u32 = mc.hidden_size;
        const HC: u32 = mc.hc_count;
        const HCH: u32 = HC * H;
        const i_comp: u32 = mc.indexer_compress_ratio;
        const eff_budget: u32 = engine.effectiveIndexerBudget();
        const max_sel: u32 = @max(@as(u32, 1), eff_budget / i_comp);
        const vocab_size: u32 = mc.vocab_size;

        var all_q4_lm = true;
        for (0..w) |r| {
            if (engine.rankAt(r).w.mtp.?.lm_head_q4 == null) {
                all_q4_lm = false;
                break;
            }
        }

        const rk0_g = engine.rankAt(0);
        if (all_q4_lm and (try self.supportsMtpDraftMega(engine))) {
            for (0..w) |r| {
                const rk = engine.rankAt(r);
                const rr = &self.ranks[r];
                const max_blks_per_seq: u64 = rr.kv_pager.maxLogicalBlocksForLayer(0);
                const qsa_bt_va: u64 = rr.kv_pager.block_table_slices[0].va + @as(u64, sl_idx) * max_blks_per_seq * 4;
                const step_args = abi.Hix2Qwen4MtpMegaStepArgs{
                    .state_va = rr.mtp_mega_state_buf.?.va,
                    .last_s_slot_va = rr.last_s_mtp.va + @as(u64, sl_idx) * @as(u64, HCH) * 2,
                    .kv_bt_va = qsa_bt_va,
                    .idx_k_ring_va = rr.idx_k_ring[sl_idx].va,
                    .idx_ring_save_va = rr.idx_ring_save[sl_idx].va,
                    .idx_k_comp_va = rr.idx_k_comp[sl_idx].va,
                    .d0 = d0,
                    .pos_start = local_pos_before,
                    .n_steps = @intCast(n_steps),
                    .eff_budget = eff_budget,
                    .max_sel_blocks = max_sel,
                    .pad = 0,
                };
                const kern = if (w > 1) rk.k.mtp_draft_mega_tp else rk.k.mtp_draft_mega;
                try engine.device.submitKernelEx(
                    rk.q,
                    kern,
                    .{ rr.mtp_mega_ctas, 1, 1 },
                    .{ 256, 1, 1 },
                    0,
                    std.mem.asBytes(&step_args),
                    rk.sig,
                    q_sys,
                );
            }
            for (0..w) |r| {
                const rk = engine.rankAt(r);
                try engine.device.waitSignal(rk.q, rk.sig, 10_000_000_000);
            }
            const rk0_m = engine.rankAt(0);
            const rr0_m = &self.ranks[0];
            if (rr0_m.out_tok_host.host_ptr) |hp| {
                asm volatile ("lfence" ::: .{ .memory = true });
                const ptr: [*]const u32 = @ptrCast(@alignCast(hp));
                @memcpy(out_toks[0..n_steps], ptr[0..n_steps]);
            } else {
                try rk0_m.scratch_arena.copyOut(engine.device, std.mem.sliceAsBytes(out_toks[0..n_steps]), .{
                    .va = rk0_m.scratch.tok_ids.va + 4,
                    .offset = rk0_m.scratch.tok_ids.offset + 4,
                    .size = n_steps * 4,
                });
            }
            return;
        }
        var chain_key: MtpChainGraphKey = .{
            .slot_idx = @intCast(sl_idx),
            .n_steps = @intCast(n_steps),
            .use_sparse_mask = 0,
            .all_q4_lm = if (all_q4_lm) 1 else 0,
        };
        var pos_arr: [MAX_MTP_DRAFT]u32 = @splat(0);
        var len_arr: [MAX_MTP_DRAFT]u32 = @splat(1);
        var rand_arr: [MAX_MTP_DRAFT]f32 = @splat(0.0);
        for (0..n_steps) |s| {
            const pos_s: u32 = local_pos_before + @as(u32, @intCast(s));
            const seq_len_s: u32 = pos_s + 1;
            const use_sparse_s = (seq_len_s > eff_budget);
            pos_arr[s] = pos_s;
            if (use_sparse_s) chain_key.use_sparse_mask |= (@as(u8, 1) << @as(u3, @intCast(s)));
            const span_s: u32 = if (use_sparse_s) @min(seq_len_s, eff_budget) else seq_len_s;
            if (1 <= engine.max_split_toks and span_s >= 128) {
                chain_key.split_cnts[s] = @intCast(forward.computeQsaNumSplits(
                    engine.device,
                    @intCast(rk0_g.dev_idx),
                    rk0_g.w.sh.h_kv_local,
                    1,
                    span_s,
                    1,
                ));
            }
        }

        // Write `d0` and prepare aux D2D descriptors dynamically on every call (capture or replay).
        var need_sfence = false;
        const d0_arr = [_]u32{d0};
        for (0..w) |r| {
            const rk = engine.rankAt(r);
            const rr = &self.ranks[r];
            if (rr.tok_ids_host.host_ptr) |hp| {
                const dst: [*]u32 = @ptrCast(@alignCast(hp));
                dst[0] = d0;
                need_sfence = true;
            } else {
                try rk.scratch_arena.copyIn(engine.device, .{
                    .va = rk.scratch.tok_ids.va,
                    .offset = rk.scratch.tok_ids.offset,
                    .size = 4,
                }, std.mem.sliceAsBytes(&d0_arr));
            }
            try rr.prepareD2DCopyDescEx(
                engine.device,
                3,
                rr.idx_k_ring[sl_idx].va,
                rr.idx_ring_save[sl_idx].va,
                rr.idx_k_ring[sl_idx].size,
                false,
            );
            try rr.prepareD2DCopyDescEx(
                engine.device,
                0,
                rk.scratch.s.va,
                rr.last_s_mtp.va + @as(u64, sl_idx) * @as(u64, HCH) * 2,
                @as(usize, HCH) * 2,
                false,
            );
            if (r == 0 and rr.out_tok_host.host_ptr != null) {
                try rr.prepareD2DCopyDescEx(
                    engine.device,
                    5,
                    rk.scratch.tok_ids.va + 4,
                    rr.out_tok_host.va,
                    n_steps * 4,
                    false,
                );
            }
            if (rr.aux_descs_buf.host_ptr != null) need_sfence = true;
        }
        if (need_sfence) {
            asm volatile ("sfence" ::: .{ .memory = true });
        }

        var tp_entries: [abi.HIX2_TP_MAX_WORLD]*MtpChainGraphCache.Entry = undefined;
        var all_hit = true;
        for (0..w) |r| {
            if (self.ranks[r].chain_graph_cache.find(chain_key)) |entry| {
                tp_entries[r] = entry;
            } else {
                all_hit = false;
            }
        }

        if (all_hit) {
            for (0..w) |r| {
                const rk = engine.rankAt(r);
                tp_entries[r].graph.applyPatchesExWithLen(pos_arr[0..n_steps], len_arr[0..n_steps], rand_arr[0..n_steps], 0, 0);
                try engine.device.replayGraph(rk.q, &tp_entries[r].graph, rk.sig);
            }
        } else {
            var active_capture = false;
            var tp_capturing: [abi.HIX2_TP_MAX_WORLD]bool = @splat(false);
            errdefer if (active_capture) {
                for (0..w) |r| {
                    if (tp_capturing[r]) {
                        const rk = engine.rankAt(r);
                        engine.device.endGraphCapture(rk.q) catch {};
                        self.ranks[r].chain_graph_cache.invalidate(tp_entries[r]);
                    }
                }
            };
            for (0..w) |r| {
                const rk = engine.rankAt(r);
                const gc = &self.ranks[r].chain_graph_cache;
                if (gc.find(chain_key)) |stale| gc.invalidate(stale);
                var hit_r = false;
                tp_entries[r] = try gc.acquire(self.allocator, engine.device, rk.dev_idx, chain_key, &hit_r);
                try engine.device.beginGraphCapture(rk.q, &tp_entries[r].graph);
                tp_capturing[r] = true;
            }
            active_capture = true;

            // Graph preamble: save MTP indexer ring state (slot 3).
            for (0..w) |r| {
                const rk = engine.rankAt(r);
                const rr = &self.ranks[r];
                try rr.launchD2DCopySlot(engine.device, rk.q, rk.k.batch_copy_u32, 3, rr.idx_k_ring[sl_idx].size, q_pipe);
            }

            for (0..n_steps) |s| {
                const pos_s: u32 = pos_arr[s];
                const seq_len_s: u32 = pos_s + 1;
                const use_sparse: u32 = if (seq_len_s > eff_budget) 1 else 0;
                const span_s: u32 = if (use_sparse != 0) @min(seq_len_s, eff_budget) else seq_len_s;
                const can_split: bool = (1 <= engine.max_split_toks) and (span_s >= 128);
                var sub_out_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);

                for (0..w) |r| {
                    const rk = engine.rankAt(r);
                    const rr = &self.ranks[r];
                    const mw = &(rk.w.mtp.?);
                    sub_out_vas[r] = rk.scratch.sub_out.va;

                    const tok_in_va: u64 = if (s == 0)
                        (if (rr.tok_ids_host.host_ptr != null) rr.tok_ids_host.va else rk.scratch.tok_ids.va)
                    else
                        (rk.scratch.tok_ids.va + @as(u64, s) * 4);
                    const hid_in_va: u64 = if (s == 0)
                        (rr.last_s_mtp.va + @as(u64, sl_idx) * @as(u64, HCH) * 2)
                    else
                        rk.scratch.s.va;

                    try submitMtpEmbedAndFc(engine, rk, rr, tok_in_va, hid_in_va, 1);

                    // MTP Layer 0 QSA
                    try forward.submitHcSublayerIn(engine, rk, mw.attn_hc, 1, false);
                    try submitMtpDenseW8(engine, rk, rk.scratch.blk_in.va, mw.q_proj, rk.scratch.qsa_q_gate.va, 1, q_pipe);
                    try submitMtpDenseW8(engine, rk, rk.scratch.blk_in.va, mw.k_proj, rk.scratch.qsa_k.va, 1, q_par);
                    try submitMtpDenseW8(engine, rk, rk.scratch.blk_in.va, mw.v_proj, rk.scratch.qsa_v.va, 1, q_par);
                    try submitMtpDenseW8(engine, rk, rk.scratch.blk_in.va, mw.idx_qk, rk.scratch.qsa_idx_qk.va, 1, q_par);

                    const max_blks_per_seq: u64 = rr.kv_pager.maxLogicalBlocksForLayer(0);
                    const qsa_kv_va: u64 = rr.kv_pager.kv_pool_slices[0].va;
                    const qsa_bt_va: u64 = rr.kv_pager.block_table_slices[0].va + @as(u64, sl_idx) * max_blks_per_seq * 4;
                    try submitMtpQsaPrepTopk(
                        engine,
                        rk,
                        rr,
                        sl_idx,
                        0,
                        1,
                        pos_s,
                        1,
                        qsa_kv_va,
                        0,
                        0,
                        0,
                        0,
                        qsa_bt_va,
                        false,
                        false,
                        &tp_entries[r].graph,
                        @intCast(s),
                        0,
                    );

                    const sel_blks_va = if (use_sparse != 0) rk.scratch.qsa_sel_blocks.va else 0;
                    const sel_cnts_va = if (use_sparse != 0) rk.scratch.qsa_sel_counts.va else 0;
                    _ = try forward.submitQsaAttnExRes(
                        engine,
                        rk,
                        qsa_kv_va,
                        0,
                        qsa_bt_va,
                        sel_blks_va,
                        sel_cnts_va,
                        0,
                        1,
                        pos_s,
                        seq_len_s,
                        use_sparse,
                        max_sel,
                        span_s,
                        can_split,
                        can_split,
                        0,
                        q_pipe,
                        &tp_entries[r].graph,
                        @intCast(s),
                        1,
                    );
                    try submitMtpDenseW8(engine, rk, rk.scratch.qsa_attn_out.va, mw.o_proj, rk.scratch.sub_out.va, 1, q_pipe);
                }

                try self.submitMtpMoePhases(engine, 1, sub_out_vas[0..w], false);

                // Final HC projection & LM head + greedy argmax -> `rk.scratch.tok_ids.va + (s + 1) * 4`
                for (0..w) |r| {
                    const rk = engine.rankAt(r);
                    const mw = &(rk.w.mtp.?);
                    try forward.submitHcDownUpFrom(engine, rk, rk.scratch.s_hat.va, mw.final_hc.down.va, 0, mw.final_hc.up.va, rk.scratch.final_h.va, 1);
                    if (!all_q4_lm) {
                        try forward.submitV5Dense(engine, rk, rk.scratch.final_h.va, rk.w.lm_head, rk.scratch.logits.va, 1, rk.w.sh.vocab_local, true);
                    }
                }

                if (all_q4_lm) {
                    if (w == 1) {
                        const rk = engine.rankAt(0);
                        const rr = &self.ranks[0];
                        try submitMtpQ4LmArgmax(engine, rk, rr, rk.scratch.tok_ids.va + @as(u64, s + 1) * 4, 0);
                    } else {
                        var val_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
                        var idx_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
                        var out_tok_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
                        var vocab_offs: [abi.HIX2_TP_MAX_WORLD]u32 = @splat(0);
                        for (0..w) |r| {
                            const rk = engine.rankAt(r);
                            const rr = &self.ranks[r];
                            val_vas[r] = rk.scratch.argmax_tp_val.va;
                            idx_vas[r] = rk.scratch.argmax_tp_idx.va;
                            out_tok_vas[r] = rk.scratch.tok_ids.va + @as(u64, s + 1) * 4;
                            vocab_offs[r] = rk.w.sh.vocab_start;
                            try submitMtpQ4LmArgmax(engine, rk, rr, rk.scratch.argmax_tp_idx.va, rk.scratch.argmax_tp_val.va);
                        }
                        try engine.tp_group.?.argmaxF32Async(val_vas[0..w], idx_vas[0..w], out_tok_vas[0..w], vocab_offs[0..w], 1, engine.tp_queues[0..w], null);
                    }
                } else if (w == 1) {
                    const rk = engine.rankAt(0);
                    const tok_out_va = rk.scratch.tok_ids.va + @as(u64, s + 1) * 4;
                    try submitMtpSoftcapArgmax(engine, rk, rk.scratch.logits.va, rk.scratch.argmax_part_val.va, rk.scratch.argmax_part_idx.va, tok_out_va, null, vocab_size, mc.final_logit_softcapping, 1, q_pipe, q_pipe);
                } else {
                    var val_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
                    var idx_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
                    var out_tok_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
                    var vocab_offs: [abi.HIX2_TP_MAX_WORLD]u32 = @splat(0);
                    for (0..w) |r| {
                        const rk = engine.rankAt(r);
                        const v_loc: u32 = rk.w.sh.vocab_local;
                        val_vas[r] = rk.scratch.argmax_tp_val.va;
                        idx_vas[r] = rk.scratch.argmax_tp_idx.va;
                        out_tok_vas[r] = rk.scratch.tok_ids.va + @as(u64, s + 1) * 4;
                        vocab_offs[r] = rk.w.sh.vocab_start;
                        try submitMtpSoftcapArgmax(engine, rk, rk.scratch.logits.va, rk.scratch.argmax_part_val.va, rk.scratch.argmax_part_idx.va, rk.scratch.argmax_tp_idx.va, rk.scratch.argmax_tp_val.va, v_loc, mc.final_logit_softcapping, 1, q_pipe, q_pipe);
                    }
                    try engine.tp_group.?.argmaxF32Async(val_vas[0..w], idx_vas[0..w], out_tok_vas[0..w], vocab_offs[0..w], 1, engine.tp_queues[0..w], null);
                }
            }

            // Graph epilogue: persist final `last_s_mtp` (slot 0) on every rank and copy all
            // `n_steps` drafted tokens from rank 0 `tok_ids[1..1+n_steps]` to `out_tok_host` (slot 5).
            for (0..w) |r| {
                const rk = engine.rankAt(r);
                const rr = &self.ranks[r];
                try rr.launchD2DCopySlot(engine.device, rk.q, rk.k.batch_copy_u32, 0, @as(usize, HCH) * 2, q_pipe);
                if (r == 0 and rr.out_tok_host.host_ptr != null) {
                    try rr.launchD2DCopySlot(engine.device, rk.q, rk.k.batch_copy_u32, 5, n_steps * 4, .{
                        .barrier = true,
                        .acquire = .agent,
                        .release = .system,
                        .flush_doorbell = false,
                    });
                }
            }

            for (0..w) |r| {
                const rk = engine.rankAt(r);
                try engine.device.endGraphCapture(rk.q);
                tp_capturing[r] = false;
                tp_entries[r].graph.applyPatchesExWithLen(pos_arr[0..n_steps], len_arr[0..n_steps], rand_arr[0..n_steps], 0, 0);
                try engine.device.replayGraph(rk.q, &tp_entries[r].graph, rk.sig);
            }
            active_capture = false;
        }

        for (0..w) |r| {
            const rk = engine.rankAt(r);
            try engine.device.waitSignal(rk.q, rk.sig, 10_000_000_000);
        }

        const rk0 = engine.rankAt(0);
        const rr0 = &self.ranks[0];
        if (rr0.out_tok_host.host_ptr) |hp| {
            asm volatile ("lfence" ::: .{ .memory = true });
            const ptr: [*]const u32 = @ptrCast(@alignCast(hp));
            @memcpy(out_toks[0..n_steps], ptr[0..n_steps]);
        } else {
            try rk0.scratch_arena.copyOut(engine.device, std.mem.sliceAsBytes(out_toks[0..n_steps]), .{
                .va = rk0.scratch.tok_ids.va + 4,
                .offset = rk0.scratch.tok_ids.offset + 4,
                .size = n_steps * 4,
            });
        }
    }

    /// Runs one Qwen4 MTP speculative decode step for solo decoding slot `sl`.
    /// Returns `true` if handled (either via MTP verify+rollback or sync-preserving fallback).
    pub fn runDecodeSpecStep(
        self: *MtpRuntime,
        engine: anytype,
        sl: *types.Qwen4SeqSlot,
    ) !bool {
        try self.drainAsyncPrefill(engine);
        const ms = &self.slots[sl.slot_idx];
        const k0_verify = self.force_k0_verify and engine.supportsVerifyMegakernelForSlot(sl, 1);
        if (!k0_verify and (ms.last_req_id != sl.req_id or ms.synced_pos < ms.pos_offset)) return false;
        const can_continue_cooldown = (ms.cooldown_pending > 0 and ms.synced_pos + ms.cooldown_pending == sl.processed_pos);
        if (!k0_verify and !can_continue_cooldown and (ms.synced_pos != sl.processed_pos or !ms.next_draft_valid)) return false;

        const rem_toks: usize = sl.sampling.max_tokens -| sl.generated_count;
        const rem_seq: usize = engine.cfg.max_seq_len -| (sl.history.items.len + 1);
        const max_room: usize = @min(rem_toks, rem_seq);
        const can_k0_verify_tail = (!k0_verify and
            max_room == 1 and
            engine.supportsVerifyMegakernelForSlot(sl, 1));
        if (max_room == 0 or (!k0_verify and max_room <= 1 and !can_k0_verify_tail) or sl.processed_pos + MAX_VERIFY_ROWS + 2 >= engine.cfg.max_seq_len) return false;

        const zero_replay = engine.supportsVerifyMegakernelForSlot(sl, MAX_VERIFY_ROWS) or slotSupportsBankedVerify(engine, sl);
        const k_draft: usize = if (k0_verify or max_room <= 1)
            0
        else
            @intCast(ms.selectAdaptiveK(1, self.max_draft_cap, zero_replay, max_room));
        const w: usize = @intCast(engine.tp_world);
        const vocab_size: usize = @intCast(engine.w.mc.vocab_size);
        const is_stoch = (sl.sampling.temperature > 0.0);
        if (is_stoch) try self.ensureStochasticHostBuffers(vocab_size, MAX_MTP_DRAFT, MAX_VERIFY_ROWS);

        if (k_draft == 0 and !k0_verify and !can_k0_verify_tail) {
            const pos_before = sl.processed_pos;
            if (engine.kv_pager) |_| {
                const cur_blks = (pos_before + RadixMod.BLOCK_SIZE - 1) / RadixMod.BLOCK_SIZE;
                const end_blks = (pos_before + 1 + RadixMod.BLOCK_SIZE - 1) / RadixMod.BLOCK_SIZE;
                const need = end_blks -| cur_blks;
                if (need > 0) {
                    const ok = try engine.ensureKvBudgetForSlot(need, sl.slot_idx);
                    if (!ok) return false;
                    try engine.ensureRangeAllRanks(sl.slot_idx, pos_before, 1);
                }
            }
            const prev_tok = sl.history.items[sl.history.items.len - 1 .. sl.history.items.len];
            var out_tok: [1]u32 = .{0};
            const use_solo_mega_cd = engine.supportsDecodeMegakernel();

            if (use_solo_mega_cd) {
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
                if (engine.cfg.decode_snapshot_interval > 0 and sl.processed_pos % engine.cfg.decode_snapshot_interval == 0) {
                    try engine.captureRadixPrefix(sl);
                }
                const next_tok = out_tok[0];
                try engine.recordGeneratedToken(sl, next_tok);
                if (sl.in_use and sl.req_id == ms.last_req_id) {
                    const HCH: usize = @as(usize, engine.w.mc.hc_count) * @as(usize, engine.w.mc.hidden_size);
                    const rk0 = engine.rankAt(0);
                    const rr0 = &self.ranks[0];
                    const pend_idx: usize = ms.cooldown_pending;
                    const copy_q = rr0.cd_q orelse blk_cq: {
                        engine.stopMegaWorker();
                        break :blk_cq rk0.q;
                    };
                    try rr0.submitD2DCopy(
                        engine.device,
                        copy_q,
                        rk0.k.batch_copy_u32,
                        2,
                        rk0.scratch.s.va,
                        rr0.cooldown_s[sl.slot_idx].va + pend_idx * HCH * 2,
                        HCH * 2,
                        q_pipe,
                    );
                    if (rr0.cd_q != null) {
                        if (rr0.cd_sig) |*cs| {
                            try engine.device.submitBarrier(copy_q, &.{}, cs);
                            try engine.device.waitSignal(copy_q, cs, 10_000_000_000);
                        }
                    }
                    ms.cooldown_pending += 1;
                    ms.next_draft_valid = false;
                    const flush_cap: usize = @min(COOLDOWN_S_CAP, @max(@as(usize, 1), engine.cfg.max_chunk));
                    if (ms.cooldown_pending >= flush_cap) {
                        const n_pend: usize = ms.cooldown_pending;
                        const tok_slice = sl.history.items[ms.synced_pos + 1 .. ms.synced_pos + 1 + n_pend];
                        const out_lg: ?[]f32 = if (is_stoch) self.draft_logits_host[0..vocab_size] else null;
                        const d0 = try self.mtpForwardTokens(
                            engine,
                            sl.slot_idx,
                            tok_slice,
                            &[_]u64{rr0.cooldown_s[sl.slot_idx].va},
                            @intCast(ms.synced_pos - ms.pos_offset),
                            true,
                            sl.sampling,
                            out_lg,
                            false,
                        );
                        ms.synced_pos += n_pend;
                        ms.cooldown_pending = 0;
                        ms.first_draft_tok = d0;
                        ms.next_draft_valid = true;
                        if (is_stoch) self.saveSlotD0Logits(sl.slot_idx, vocab_size, self.draft_logits_host[0..vocab_size]);
                    }
                } else {
                    ms.reset();
                }
                return true;
            }

            // Non-megakernel or TP fallback: sync MTP every step.
            if (ms.cooldown_pending > 0) {
                const n_pend: usize = ms.cooldown_pending;
                const tok_slice = sl.history.items[ms.synced_pos + 1 .. ms.synced_pos + 1 + n_pend];
                var cd_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
                for (0..w) |r| cd_vas[r] = self.ranks[r].cooldown_s[sl.slot_idx].va;
                _ = try self.mtpForwardTokens(engine, sl.slot_idx, tok_slice, cd_vas[0..w], @intCast(ms.synced_pos - ms.pos_offset), false, sl.sampling, null, false);
                ms.synced_pos += n_pend;
                ms.cooldown_pending = 0;
            }
            engine.mtp_capture_sync = true;
            defer engine.mtp_capture_sync = false;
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
            if (engine.cfg.decode_snapshot_interval > 0 and sl.processed_pos % engine.cfg.decode_snapshot_interval == 0) {
                try engine.captureRadixPrefix(sl);
            }
            const next_tok = out_tok[0];
            try engine.recordGeneratedToken(sl, next_tok);
            if (sl.in_use and sl.req_id == ms.last_req_id) {
                const vas = try self.stageTargetSFromScratch(engine, 0, 1);
                const out_lg: ?[]f32 = if (is_stoch) self.draft_logits_host[0..vocab_size] else null;
                const d0 = try self.mtpForwardTokens(
                    engine,
                    sl.slot_idx,
                    &[_]u32{next_tok},
                    vas[0..w],
                    @intCast(pos_before - ms.pos_offset),
                    true,
                    sl.sampling,
                    out_lg,
                    false,
                );
                ms.synced_pos = pos_before + 1;
                ms.first_draft_tok = d0;
                ms.next_draft_valid = true;
                if (is_stoch) self.saveSlotD0Logits(sl.slot_idx, vocab_size, self.draft_logits_host[0..vocab_size]);
            } else {
                ms.reset();
            }
            return true;
        }

        if (ms.cooldown_pending > 0 and !k0_verify and !can_k0_verify_tail) {
            const n_pend: usize = ms.cooldown_pending;
            const tok_slice = sl.history.items[ms.synced_pos + 1 .. ms.synced_pos + 1 + n_pend];
            const out_lg_cd: ?[]f32 = if (is_stoch) self.draft_logits_host[0..vocab_size] else null;
            var cd_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
            for (0..w) |r| cd_vas[r] = self.ranks[r].cooldown_s[sl.slot_idx].va;
            const d0_cd = try self.mtpForwardTokens(
                engine,
                sl.slot_idx,
                tok_slice,
                cd_vas[0..w],
                @intCast(ms.synced_pos - ms.pos_offset),
                true,
                sl.sampling,
                out_lg_cd,
                false,
            );
            ms.synced_pos += n_pend;
            ms.cooldown_pending = 0;
            ms.first_draft_tok = d0_cd;
            ms.next_draft_valid = true;
            if (is_stoch) self.saveSlotD0Logits(sl.slot_idx, vocab_size, self.draft_logits_host[0..vocab_size]);
        }

        const prof_mtp = self.prof_mtp;
        const t_step0 = if (prof_mtp) util.common.nowNs() else 0;

        const pos_before = sl.processed_pos;

        const local_pos_before: usize = if (k0_verify) pos_before else pos_before - ms.pos_offset;

        const use_chain_graph = (k_draft > 1) and engine.cfg.enable_graphs and !is_stoch and
            (self.ranks[0].qsa_kvstream == null) and (k_draft - 1 <= MAX_MTP_DRAFT);

        // 1. Save MTP indexer tail ring (`1 KiB`) before chained speculative drafting (> 1 token)
        //    so truncation back to `pos_before` restores exact indexer state on every mod-4 boundary.
        if (k_draft > 1 and !use_chain_graph) {
            for (0..w) |r| {
                const rk = engine.rankAt(r);
                const rr = &self.ranks[r];
                const rsz = rr.idx_k_ring[sl.slot_idx].size;
                try rr.submitD2DCopy(
                    engine.device,
                    rk.q,
                    rk.k.batch_copy_u32,
                    3,
                    rr.idx_k_ring[sl.slot_idx].va,
                    rr.idx_ring_save[sl.slot_idx].va,
                    rsz,
                    q_pipe,
                );
            }
        }

        // 2. Collect `k_draft` speculative tokens (`d_0` already ready; chain `d_1 .. d_{k-1}`).
        var draft_toks: [MAX_MTP_DRAFT]u32 = @splat(0);
        if (k_draft > 0) draft_toks[0] = ms.first_draft_tok;
        if (k_draft > 1) {
            var prep_dummy_toks: [MAX_MTP_DRAFT]u32 = @splat(0);
            const kv_prep_item = [_]MtpBatchItem{.{
                .sl_idx = sl.slot_idx,
                .tokens = prep_dummy_toks[0 .. k_draft - 1],
                .pos_start = @intCast(local_pos_before),
                .do_sample = false,
                .sampling = sl.sampling,
            }};
            try self.prepareDraftKvRange(engine, &kv_prep_item);
            if (use_chain_graph) {
                try self.mtpDraftChainGreedy(
                    engine,
                    sl.slot_idx,
                    draft_toks[0],
                    @intCast(local_pos_before),
                    k_draft - 1,
                    draft_toks[1..k_draft],
                );
            } else {
                for (1..k_draft) |di| {
                    const out_lg: ?[]f32 = if (is_stoch) self.draft_logits_host[di * vocab_size ..][0..vocab_size] else null;
                    draft_toks[di] = try self.mtpForwardTokens(
                        engine,
                        sl.slot_idx,
                        &[_]u32{draft_toks[di - 1]},
                        null,
                        @intCast(local_pos_before + di - 1),
                        true,
                        sl.sampling,
                        out_lg,
                        true,
                    );
                }
            }
        }

        const t_after_draft = if (prof_mtp) util.common.nowNs() else 0;

        // 3. Ensure target KV capacity for `ver_n = k_draft + 1` tokens at `pos_before`.
        const ver_n: usize = k_draft + 1;
        if (engine.kv_pager) |_| {
            const cur_blks = (pos_before + RadixMod.BLOCK_SIZE - 1) / RadixMod.BLOCK_SIZE;
            const end_blks = (pos_before + ver_n + RadixMod.BLOCK_SIZE - 1) / RadixMod.BLOCK_SIZE;
            const need = end_blks -| cur_blks;
            if (need > 0) {
                const ok = try engine.ensureKvBudgetForSlot(need, sl.slot_idx);
                if (!ok) return false;
                try engine.ensureRangeAllRanks(sl.slot_idx, pos_before, ver_n);
            }
        }

        const use_verify_mega: bool = engine.supportsVerifyMegakernelForSlot(sl, ver_n) and
            ver_n >= (if (k0_verify or can_k0_verify_tail) @as(usize, 1) else @as(usize, 2));

        var ver_in: [MAX_VERIFY_ROWS]u32 = undefined;
        ver_in[0] = sl.history.items[sl.history.items.len - 1];
        @memcpy(ver_in[1..ver_n], draft_toks[0..k_draft]);

        const orig_hist_len = sl.history.items.len;
        try sl.history.appendSlice(engine.allocator, draft_toks[0..k_draft]);
        errdefer sl.history.items.len = orig_hist_len;

        var t_after_save: i128 = 0;
        var t_after_vfwd: i128 = 0;
        var t_after_vhead: i128 = 0;
        var t_after_rerun: i128 = 0;
        var v_cycles: u64 = 0;
        var prof_bb: u8 = 0;
        var ver_preds: [MAX_VERIFY_ROWS]u32 = @splat(0);
        var n_accepted: usize = 0;
        var bonus_or_fix_tok: u32 = 0;
        var commit_n: usize = 1;
        var target_s_vas: [abi.HIX2_TP_MAX_WORLD]u64 = undefined;

        if (use_verify_mega) {
            if (self.active_bank_slot) |abs| {
                if (abs != sl.slot_idx or self.active_bank >= abi.HIX2_QWEN4_VERIFY_BANKS) {
                    try self.syncSlotBankToLive(engine, abs);
                }
            }
            self.active_bank_slot = sl.slot_idx;
            const base_bank = self.active_bank;
            prof_bb = base_bank;

            t_after_save = if (prof_mtp) util.common.nowNs() else 0;

            const mc = &engine.w.mc;
            for (0..w) |r| {
                const rk = engine.rankAt(r);
                if (rk.kv_pager.*) |*kp| {
                    try kp.syncTablesToDevice(engine.device, rk.state_arena);
                }
            }

            const ng_eos: u32 = mc.eos_token_id orelse mc.eosTokenSlice()[0];
            const ple_dim: usize = mc.ple_embed_dim;
            const ple_e_stride: usize = types.pleEStrideBytes(ver_n, ple_dim);
            var ple_buf_idx: u32 = 0;
            var ple_async_active = false;
            defer if (ple_async_active) {
                engine.ple_worker.waitDone() catch {};
            };

            if (engine.w.num_ple_layers > 0) {
                if (engine.ple_worker.use_async) {
                    const buf_idx = engine.ple_buf_idx;
                    engine.ple_buf_idx ^= 1;
                    ple_buf_idx = buf_idx;
                    engine.batch_ple_slices[0] = .{
                        .history_ptr = sl.history.items.ptr,
                        .history_len = sl.history.items.len,
                        .pos_start = @intCast(pos_before),
                        .tok_off = 0,
                        .len = @intCast(ver_n),
                    };
                    try engine.ple_worker.startJob(buf_idx, @intCast(ver_n), ple_e_stride, ng_eos, engine.batch_ple_slices[0..1]);
                    ple_async_active = true;
                } else {
                    const rid_stride: usize = @as(usize, mc.ngram_size) * @as(usize, mc.heads_per_ngram);
                    var n_disk: usize = 0;
                    for (engine.w.layers) |*lw| {
                        const pw = if (lw.ple) |*p| p else continue;
                        const n_ng_heads: usize = pw.ngram_offsets.len;
                        const rids_slice = engine.host_ngram_rids[lw.ple_idx * rid_stride ..][0 .. ver_n * n_ng_heads];
                        const e_slice = engine.host_ngram_f16[lw.ple_idx * (ple_e_stride / 2) ..][0 .. ver_n * ple_dim];
                        try ngram.computeNgramRowIdsFromHistory(
                            sl.history.items,
                            @intCast(pos_before),
                            @intCast(ver_n),
                            ng_eos,
                            mc.ngram_size,
                            mc.heads_per_ngram,
                            pw.layer_multipliers,
                            pw.ngram_vocab_sizes,
                            pw.ngram_offsets,
                            rids_slice,
                        );
                        switch (pw.ngram_backing) {
                            .ram => |rb| try ngram.gatherInt8ShardsToF16(rids_slice, rb.views, pw.ngram_spec, e_slice),
                            .disk => |descs| {
                                engine.disk_ple_jobs[n_disk] = .{ .row_ids = rids_slice, .shards = descs, .spec = pw.ngram_spec, .out_f16 = e_slice };
                                n_disk += 1;
                            },
                        }
                    }
                    if (n_disk > 0) try engine.disk_ple_reader.?.gatherManyToF16(engine.disk_ple_jobs[0..n_disk]);
                    const up_bytes = (engine.w.num_ple_layers - 1) * ple_e_stride + ver_n * ple_dim * 2;
                    for (0..w) |r| {
                        const rk = engine.rankAt(r);
                        try rk.scratch_arena.copyIn(engine.device, rk.scratch.ple_e, std.mem.sliceAsBytes(engine.host_ngram_f16)[0..up_bytes]);
                    }
                }
            }

            engine.stopMegaWorker();
            try engine.drainInflightPrefill();
            try engine.ensureRingCleanBeforeMegakernel();

            var toks_buf: [abi.HIX2_QWEN4_VERIFY_MAX_M]u32 = @splat(0);
            @memcpy(toks_buf[0..ver_n], ver_in[0..ver_n]);
            const use_sparse: bool = (pos_before + ver_n > mc.indexer_budget);
            const t_mega_prof0: u64 = if (engine.prof != null) prof_mod.nowMonotonicNs() else 0;
            var verify_seqs: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
            for (0..w) |r| {
                verify_seqs[r] = try engine.verifyMegaWorkerAt(r).launchRunOnceStep(
                    @intCast(ver_n),
                    @intCast(sl.slot_idx),
                    @intCast(pos_before),
                    base_bank,
                    use_sparse,
                    is_stoch,
                    @backingInt(engine.cfg.kv_mode),
                    ple_buf_idx,
                    mc.final_logit_softcapping,
                    toks_buf,
                );
            }
            var vres_mega: @import("megakernel.zig").VerifyStepOut = undefined;
            for (0..w) |r| {
                const vout = try engine.verifyMegaWorkerAt(r).finishRunOnceStep(verify_seqs[r]);
                if (r == 0) vres_mega = vout;
            }
            v_cycles = vres_mega.cycles;
            engine.total_megakernel_steps += 1;
            var ple_ns_mega: u64 = 0;
            if (ple_async_active) {
                const t_ple0: u64 = if (engine.prof != null) prof_mod.nowMonotonicNs() else 0;
                try engine.ple_worker.waitDone();
                if (engine.prof != null) ple_ns_mega = prof_mod.nowMonotonicNs() -| t_ple0;
                ple_async_active = false;
            }
            if (engine.prof) |p| {
                const t_mega_now = prof_mod.nowMonotonicNs();
                p.recordStepEx(t_mega_now -| t_mega_prof0, v_cycles, 1, 0, 0, true, false, false, ple_ns_mega);
            }
            t_after_vfwd = if (prof_mtp) util.common.nowNs() else 0;

            if (!is_stoch) {
                for (0..ver_n) |ti| ver_preds[ti] = vres_mega.preds[ti];
                var acc: usize = 0;
                while (acc < k_draft) : (acc += 1) {
                    if (ver_preds[acc] != draft_toks[acc]) break;
                }
                n_accepted = acc;
                bonus_or_fix_tok = ver_preds[n_accepted];
            } else {
                const t_logits = self.target_logits_host[0 .. ver_n * vocab_size];
                try self.copyVerifyLogits(engine, t_logits, @intCast(ver_n));
                const vres = try spec.verifyStochasticF32WithScratch(
                    self.allocator,
                    &self.verify_scratch,
                    draft_toks[0..k_draft],
                    self.draft_logits_host[0 .. k_draft * vocab_size],
                    t_logits,
                    vocab_size,
                    mc.final_logit_softcapping,
                    @floatCast(sl.sampling.temperature),
                    sl.sampling.top_k,
                    @floatCast(sl.sampling.top_p),
                    &self.prng_state,
                );
                n_accepted = vres.n_accepted;
                bonus_or_fix_tok = vres.bonus_or_fix_tok;
            }

            commit_n = n_accepted + 1;
            t_after_vhead = if (prof_mtp) util.common.nowNs() else 0;
            if (k_draft > 0) {
                engine.total_spec_steps += 1;
                engine.total_spec_proposed += k_draft;
                engine.total_spec_accepted += n_accepted;
                if (engine.prof) |p| p.onSpecStep(sl.req_id, k_draft, n_accepted);
                ms.observeTokenAlpha(@intCast(n_accepted), @intCast(k_draft));
            }

            if (!k0_verify and !can_k0_verify_tail) {
                target_s_vas = try self.stageTargetSFromScratch(engine, 0, commit_n);
            }
            sl.processed_pos = pos_before + commit_n;

            if (commit_n < ver_n) {
                engine.truncateSequenceAllRanks(sl.slot_idx, pos_before + commit_n);
            }
            self.active_bank = @intCast((@as(u16, base_bank) + @as(u16, @intCast(n_accepted))) % abi.HIX2_QWEN4_VERIFY_BANKS);
            sl.history.items.len = orig_hist_len;
            t_after_rerun = if (prof_mtp) util.common.nowNs() else 0;
        } else {
            const use_banked_verify: bool = (ver_n <= NUM_VERIFY_BANKS and slotSupportsBankedVerify(engine, sl));

            var base_bank: u8 = 0;
            var snap_pool_vas: [abi.HIX2_TP_MAX_WORLD][7]u64 = @splat(@splat(0));
            if (use_banked_verify) {
                if (self.active_bank_slot) |abs| {
                    if (abs != sl.slot_idx or self.active_bank >= NUM_VERIFY_BANKS) {
                        try self.syncSlotBankToLive(engine, abs);
                    }
                }
                self.active_bank_slot = sl.slot_idx;
                base_bank = self.active_bank;
                prof_bb = base_bank;
                for (0..w) |r| {
                    const rr = &self.ranks[r];
                    for (0..NUM_BANK_POOLS) |pi| {
                        snap_pool_vas[r][pi] = rr.snap_pools[pi].va;
                    }
                }
            } else {
                try self.syncSlotBankToLive(engine, sl.slot_idx);

                for (0..w) |r| {
                    const rk = engine.rankAt(r);
                    const rr = &self.ranks[r];
                    try rr.submitTargetStateCopy(engine.device, rk.q, rk.k.batch_copy_u32, &rk.slots[sl.slot_idx], true, q_pipe);
                    if (prof_mtp) try engine.device.submitBarrier(rk.q, &.{}, rk.sig);
                }
                if (prof_mtp) {
                    for (0..w) |r| {
                        const rk = engine.rankAt(r);
                        try engine.device.waitSignal(rk.q, rk.sig, 10_000_000_000);
                    }
                }
            }

            t_after_save = if (prof_mtp) util.common.nowNs() else 0;

            engine.mtp_capture_sync = true;
            defer engine.mtp_capture_sync = false;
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
                .num_banks = if (use_banked_verify) @as(u8, @intCast(NUM_VERIFY_BANKS)) else 0,
                .snap_pool_vas = snap_pool_vas,
            });
            t_after_vfwd = if (prof_mtp) util.common.nowNs() else 0;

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
                const t_logits = self.target_logits_host[0 .. ver_n * vocab_size];
                try self.copyVerifyLogits(engine, t_logits, @intCast(ver_n));
                const vres = try spec.verifyStochasticF32WithScratch(
                    self.allocator,
                    &self.verify_scratch,
                    draft_toks[0..k_draft],
                    self.draft_logits_host[0 .. k_draft * vocab_size],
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

            commit_n = n_accepted + 1;
            t_after_vhead = if (prof_mtp) util.common.nowNs() else 0;
            if (k_draft > 0) {
                engine.total_spec_steps += 1;
                engine.total_spec_proposed += k_draft;
                engine.total_spec_accepted += n_accepted;
                if (engine.prof) |p| p.onSpecStep(sl.req_id, k_draft, n_accepted);
                ms.observeTokenAlpha(@intCast(n_accepted), @intCast(k_draft));
            }

            if (use_banked_verify) {
                target_s_vas = try self.stageTargetSFromScratch(engine, 0, commit_n);
                sl.processed_pos = pos_before + commit_n;
                if (commit_n < ver_n) {
                    engine.truncateSequenceAllRanks(sl.slot_idx, pos_before + commit_n);
                }
                self.active_bank = @intCast((@as(u16, base_bank) + @as(u16, @intCast(n_accepted))) % NUM_VERIFY_BANKS);
            } else if (commit_n == ver_n) {
                target_s_vas = try self.stageTargetSFromScratch(engine, 0, commit_n);
                sl.processed_pos = pos_before + commit_n;
            } else {
                sl.history.items.len = orig_hist_len + n_accepted;
                for (0..w) |r| {
                    const rk = engine.rankAt(r);
                    const rr = &self.ranks[r];
                    try rr.submitTargetStateCopy(engine.device, rk.q, rk.k.batch_copy_u32, &rk.slots[sl.slot_idx], false, q_pipe);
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
                target_s_vas = try self.stageTargetSFromScratch(engine, 0, commit_n);
                sl.processed_pos = pos_before + commit_n;
            }
            sl.history.items.len = orig_hist_len;
            t_after_rerun = if (prof_mtp) util.common.nowNs() else 0;
        }

        engine.total_decode_steps += commit_n;

        var emit_toks: [MAX_VERIFY_ROWS]u32 = undefined;
        @memcpy(emit_toks[0..n_accepted], draft_toks[0..n_accepted]);
        emit_toks[n_accepted] = bonus_or_fix_tok;

        const saved_req_id = ms.last_req_id;
        for (emit_toks[0..commit_n]) |tok| {
            try engine.recordGeneratedToken(sl, tok);
            if (!sl.in_use or sl.req_id != saved_req_id) break;
        }

        if (k_draft > 1) {
            for (0..w) |r| {
                const rk = engine.rankAt(r);
                const rr = &self.ranks[r];
                const rsz = rr.idx_k_ring[sl.slot_idx].size;
                try rr.submitD2DCopy(
                    engine.device,
                    rk.q,
                    rk.k.batch_copy_u32,
                    4,
                    rr.idx_ring_save[sl.slot_idx].va,
                    rr.idx_k_ring[sl.slot_idx].va,
                    rsz,
                    q_pipe,
                );
            }
        }
        for (self.ranks) |*rr| rr.kv_pager.truncateSequence(sl.slot_idx, local_pos_before);

        if (sl.in_use and sl.req_id == saved_req_id) {
            if (!k0_verify and !can_k0_verify_tail) {
                var d0: u32 = 0;
                var advanced_mega = false;
                if (!is_stoch) {
                    advanced_mega = try self.mtpAdvanceTokensMega(
                        engine,
                        sl.slot_idx,
                        emit_toks[0..commit_n],
                        target_s_vas[0..w],
                        @intCast(local_pos_before),
                        &d0,
                    );
                }
                if (!advanced_mega) {
                    const out_lg: ?[]f32 = if (is_stoch) self.draft_logits_host[0..vocab_size] else null;
                    d0 = try self.mtpForwardTokens(
                        engine,
                        sl.slot_idx,
                        emit_toks[0..commit_n],
                        target_s_vas[0..w],
                        @intCast(local_pos_before),
                        true,
                        sl.sampling,
                        out_lg,
                        false,
                    );
                }
                ms.synced_pos = pos_before + commit_n;
                ms.first_draft_tok = d0;
                ms.next_draft_valid = true;
                if (is_stoch) self.saveSlotD0Logits(sl.slot_idx, vocab_size, self.draft_logits_host[0..vocab_size]);
                if (prof_mtp) {
                    const t_end = util.common.nowNs();
                    std.debug.print(
                        "[MTP_PROF] k={d} acc={d} bb={d} cyc_ms={d:.2} in0={d} p0={d} p1={d} draft={d:.2}ms save={d:.2}ms vfwd={d:.2}ms vhead={d:.2}ms rerun={d:.2}ms post={d:.2}ms tot={d:.2}ms\n",
                        .{
                            k_draft,
                            n_accepted,
                            prof_bb,
                            @as(f64, @floatFromInt(v_cycles)) / 100_000.0,
                            ver_in[0],
                            ver_preds[0],
                            ver_preds[1],
                            @as(f64, @floatFromInt(t_after_draft -| t_step0)) / 1.0e6,
                            @as(f64, @floatFromInt(t_after_save -| t_after_draft)) / 1.0e6,
                            @as(f64, @floatFromInt(t_after_vfwd -| t_after_save)) / 1.0e6,
                            @as(f64, @floatFromInt(t_after_vhead -| t_after_vfwd)) / 1.0e6,
                            @as(f64, @floatFromInt(t_after_rerun -| t_after_vhead)) / 1.0e6,
                            @as(f64, @floatFromInt(t_end -| t_after_rerun)) / 1.0e6,
                            @as(f64, @floatFromInt(t_end -| t_step0)) / 1.0e6,
                        },
                    );
                }
            } else if (can_k0_verify_tail) {
                ms.next_draft_valid = false;
            }
            if (engine.cfg.decode_snapshot_interval > 0 and
                (sl.processed_pos / engine.cfg.decode_snapshot_interval) > (pos_before / engine.cfg.decode_snapshot_interval))
            {
                try engine.captureRadixPrefix(sl);
            }
        } else {
            ms.reset();
        }
        return true;
    }

    /// Runs one batched MTP speculative decode step for `cands.len >= 2` decode slots.
    /// Executes batched chained drafting (`mtpForwardBatch`), batched target verify
    /// (`forwardBatchVerify`), mismatch-only batched replay (`forwardBatch`), and
    /// post-commit batched MTP state sync in `1 + (max_k - 1) + (0 or 1) + 1` passes.
    pub fn runBatchDecodeSpecStep(
        self: *MtpRuntime,
        engine: anytype,
        cands: []const types.StepCandidate,
    ) !bool {
        const MAX_BATCH_SPEC: usize = 64;
        if (!self.batch_spec_enabled or self.force_k0_verify or cands.len < 2 or cands.len > self.batch_work.len or cands.len > MAX_BATCH_SPEC) {
            return false;
        }
        try self.drainAsyncPrefill(engine);
        const B: usize = cands.len;
        const w: usize = @intCast(engine.tp_world);
        const mc = &engine.w.mc;
        const vocab_size: usize = @intCast(mc.vocab_size);
        const HCH: usize = @as(usize, mc.hc_count) * @as(usize, mc.hidden_size);

        const ver_budget: usize = @min(@as(usize, engine.cfg.max_chunk), self.max_verify_rows_cap);
        const per_slot_ver_cap: usize = @min(@as(usize, MAX_VERIFY_ROWS), ver_budget / B);
        if (per_slot_ver_cap < 2) return false;

        var any_cooldown = false;
        for (cands) |c| {
            const sl = &engine.slots[c.slot_idx];
            if (!sl.in_use or sl.req_id != c.req_id) return false;
            const ms = &self.slots[c.slot_idx];
            if (ms.last_req_id != sl.req_id or ms.synced_pos < ms.pos_offset) return false;
            const can_cd = (ms.cooldown_pending > 0 and ms.synced_pos + ms.cooldown_pending == sl.processed_pos);
            if (!can_cd and (ms.synced_pos != sl.processed_pos or !ms.next_draft_valid)) return false;
            if (can_cd) any_cooldown = true;

            const rem_toks: usize = sl.sampling.max_tokens -| sl.generated_count;
            const rem_seq: usize = engine.cfg.max_seq_len -| (sl.history.items.len + 1);
            const max_room: usize = @min(rem_toks, rem_seq);
            if (max_room <= 1 or sl.processed_pos + MAX_VERIFY_ROWS + 2 >= engine.cfg.max_seq_len) return false;
        }

        try self.syncAllDirtyBankToLive(engine);

        if (any_cooldown) {
            for (cands) |c| {
                const sl = &engine.slots[c.slot_idx];
                const ms = &self.slots[c.slot_idx];
                if (ms.cooldown_pending == 0) continue;
                const is_s_cd = (sl.sampling.temperature > 0.0);
                if (is_s_cd) try self.ensureStochasticHostBuffers(vocab_size, B * MAX_MTP_DRAFT + B, B * per_slot_ver_cap);
                const n_pend: usize = ms.cooldown_pending;
                const tok_slice = sl.history.items[ms.synced_pos + 1 .. ms.synced_pos + 1 + n_pend];
                var cd_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
                for (0..w) |r| cd_vas[r] = self.ranks[r].cooldown_s[sl.slot_idx].va;
                const out_lg_cd: ?[]f32 = if (is_s_cd) self.draft_logits_host[0..vocab_size] else null;
                const d0_cd = try self.mtpForwardTokens(
                    engine,
                    sl.slot_idx,
                    tok_slice,
                    cd_vas[0..w],
                    @intCast(ms.synced_pos - ms.pos_offset),
                    true,
                    sl.sampling,
                    out_lg_cd,
                    false,
                );
                ms.synced_pos += n_pend;
                ms.cooldown_pending = 0;
                ms.first_draft_tok = d0_cd;
                ms.next_draft_valid = true;
                if (is_s_cd) self.saveSlotD0Logits(sl.slot_idx, vocab_size, self.draft_logits_host[0..vocab_size]);
            }
        }

        const work = self.batch_work[0..B];
        var m_verify_tot: usize = 0;
        var max_k: usize = 0;
        var any_stoch = false;
        for (cands, 0..) |c, bi| {
            const sl = &engine.slots[c.slot_idx];
            const ms = &self.slots[c.slot_idx];
            const rem_toks: usize = sl.sampling.max_tokens -| sl.generated_count;
            const rem_seq: usize = engine.cfg.max_seq_len -| (sl.history.items.len + 1);
            const max_room: usize = @min(rem_toks, rem_seq);
            const raw_k = ms.selectAdaptiveK(@intCast(B), self.max_draft_cap, false, max_room);
            var k_i: usize = @min(@as(usize, raw_k), per_slot_ver_cap - 1);
            var ver_n: usize = k_i + 1;

            if (engine.kv_pager) |_| {
                const cur_blks = (sl.processed_pos + RadixMod.BLOCK_SIZE - 1) / RadixMod.BLOCK_SIZE;
                const end_blks = (sl.processed_pos + ver_n + RadixMod.BLOCK_SIZE - 1) / RadixMod.BLOCK_SIZE;
                var need = end_blks -| cur_blks;
                if (need > 0) {
                    const ok_k = try engine.ensureKvBudgetForSlot(need, sl.slot_idx);
                    if (!ok_k) {
                        k_i = 0;
                        ver_n = 1;
                        const end1 = (sl.processed_pos + 1 + RadixMod.BLOCK_SIZE - 1) / RadixMod.BLOCK_SIZE;
                        need = end1 -| cur_blks;
                        if (need > 0) {
                            const ok_1 = try engine.ensureKvBudgetForSlot(need, sl.slot_idx);
                            if (!ok_1) return false;
                        }
                    }
                    try engine.ensureRangeAllRanks(sl.slot_idx, sl.processed_pos, ver_n);
                }
            }

            if (sl.sampling.temperature > 0.0) any_stoch = true;
            if (k_i > max_k) max_k = k_i;

            work[bi] = .{
                .sl = sl,
                .pos_before = sl.processed_pos,
                .k_draft = k_i,
                .ver_n = ver_n,
                .orig_hist_len = sl.history.items.len,
                .saved_req_id = ms.last_req_id,
                .verify_tok_off = m_verify_tot,
                .eligible = true,
            };
            if (k_i > 0) work[bi].draft_toks[0] = ms.first_draft_tok;
            m_verify_tot += ver_n;
        }
        if (m_verify_tot == 0 or m_verify_tot > self.max_verify_rows_cap or m_verify_tot > engine.cfg.max_chunk) {
            return false;
        }

        if (any_stoch) {
            try self.ensureStochasticHostBuffers(vocab_size, B * MAX_MTP_DRAFT + B, m_verify_tot);
            for (work, 0..) |*bw, bi| {
                if (bw.k_draft > 0 and bw.sl.sampling.temperature > 0.0) {
                    const dst = self.draft_logits_host[bi * MAX_MTP_DRAFT * vocab_size ..][0..vocab_size];
                    if (self.slot_d0_logits_host.len >= (bw.sl.slot_idx + 1) * vocab_size) {
                        @memcpy(dst, self.slot_d0_logits_host[bw.sl.slot_idx * vocab_size ..][0..vocab_size]);
                    } else {
                        return false;
                    }
                }
            }
        }

        // 1. Save MTP indexer ring buffers for every slot with `k_draft > 1` before chained drafting.
        if (max_k > 1) {
            for (0..w) |r| {
                const rk = engine.rankAt(r);
                const rr = &self.ranks[r];
                var n_descs: usize = 0;
                for (work) |*bw| {
                    if (bw.k_draft <= 1) continue;
                    const s = rr.idx_k_ring[bw.sl.slot_idx];
                    const d = rr.idx_ring_save[bw.sl.slot_idx];
                    if (s.size > 0) {
                        rr.snap_descs_host[n_descs] = .{
                            .src_va = s.va,
                            .dst_va = d.va,
                            .count_u32 = @intCast(s.size / 4),
                            .pad = 0,
                        };
                        n_descs += 1;
                    }
                }
                try rr.flushSnapDescsRegion(engine.device, rk.q, rk.k.batch_copy_u32, 3, n_descs, q_pipe);
            }

            var prep_dummy_toks: [MAX_MTP_DRAFT]u32 = @splat(0);
            var prep_items: [MAX_BATCH_SPEC]MtpBatchItem = undefined;
            var n_prep: usize = 0;
            for (work) |*bw| {
                if (bw.k_draft <= 1) continue;
                prep_items[n_prep] = .{
                    .sl_idx = bw.sl.slot_idx,
                    .tokens = prep_dummy_toks[0 .. bw.k_draft - 1],
                    .pos_start = @intCast(bw.pos_before - self.slots[bw.sl.slot_idx].pos_offset),
                    .do_sample = false,
                    .sampling = bw.sl.sampling,
                };
                n_prep += 1;
            }
            try self.prepareDraftKvRange(engine, prep_items[0..n_prep]);

            var draft_items: [MAX_BATCH_SPEC]MtpBatchItem = undefined;
            var draft_work_idx: [MAX_BATCH_SPEC]usize = undefined;
            var step_out_toks: [MAX_BATCH_SPEC]u32 = @splat(0);
            const scratch_step_lg: ?[]f32 = if (any_stoch)
                self.draft_logits_host[B * MAX_MTP_DRAFT * vocab_size ..][0 .. B * vocab_size]
            else
                null;

            for (1..max_k) |di| {
                var n_active: usize = 0;
                for (work, 0..) |*bw, bi| {
                    if (di >= bw.k_draft) continue;
                    draft_items[n_active] = .{
                        .sl_idx = bw.sl.slot_idx,
                        .tokens = bw.draft_toks[di - 1 .. di],
                        .pos_start = @intCast(bw.pos_before - self.slots[bw.sl.slot_idx].pos_offset + di - 1),
                        .do_sample = true,
                        .sampling = bw.sl.sampling,
                    };
                    draft_work_idx[n_active] = bi;
                    n_active += 1;
                }
                if (n_active == 0) break;
                try self.mtpForwardBatch(
                    engine,
                    draft_items[0..n_active],
                    step_out_toks[0..n_active],
                    scratch_step_lg,
                    true,
                );
                for (0..n_active) |ai| {
                    const bi = draft_work_idx[ai];
                    work[bi].draft_toks[di] = step_out_toks[ai];
                    if (any_stoch and work[bi].sl.sampling.temperature > 0.0) {
                        const src = scratch_step_lg.?[ai * vocab_size ..][0..vocab_size];
                        const dst = self.draft_logits_host[(bi * MAX_MTP_DRAFT + di) * vocab_size ..][0..vocab_size];
                        @memcpy(dst, src);
                    }
                }
            }
        }

        // 2. Snapshot target non-KV state for slots with `k_draft > 0` using snap pools `[0..B)`.
        for (0..w) |r| {
            const rk = engine.rankAt(r);
            const rr = &self.ranks[r];
            var n_descs: usize = 0;
            for (work, 0..) |*bw, bi| {
                if (bw.k_draft == 0) continue;
                rr.appendSlotPoolCopyDescs(&rk.slots[bw.sl.slot_idx], rr.snap_pools[bi].va, true, &n_descs);
            }
            try rr.flushSnapDescsRegion(engine.device, rk.q, rk.k.batch_copy_u32, 0, n_descs, q_pipe);
        }

        // 3. Build batched verify items and run `forwardBatchVerify` (`num_banks = 0`).
        var hist_pushed = false;
        errdefer if (hist_pushed) {
            for (work) |*bw| bw.sl.history.items.len = bw.orig_hist_len;
        };
        for (work) |*bw| {
            bw.ver_in[0] = bw.sl.history.items[bw.orig_hist_len - 1];
            if (bw.k_draft > 0) {
                @memcpy(bw.ver_in[1..bw.ver_n], bw.draft_toks[0..bw.k_draft]);
                try bw.sl.history.appendSlice(engine.allocator, bw.draft_toks[0..bw.k_draft]);
            }
        }
        hist_pushed = true;

        for (work, 0..) |*bw, bi| {
            engine.batch_items[bi] = .{
                .sl = bw.sl,
                .tokens = bw.ver_in[0..bw.ver_n],
                .pos_start = @intCast(bw.pos_before),
                .do_sample = false,
                .sampling = bw.sl.sampling,
            };
        }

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

        engine.mtp_capture_sync = true;
        errdefer engine.mtp_capture_sync = false;
        try forward.forwardBatchVerify(engine, engine.batch_items[0..B], .{
            .need_full_logits = any_stoch,
            .preds_vas = v_preds_vas,
            .final_h_vas = v_final_h_vas,
            .logits_vas = v_logits_vas,
            .argmax_part_val_vas = v_ap_val_vas,
            .argmax_part_idx_vas = v_ap_idx_vas,
            .tp_val_vas = v_tp_val_vas,
            .tp_idx_vas = v_tp_idx_vas,
            .base_bank = 0,
            .num_banks = 0,
            .snap_pool_vas = @splat(@splat(0)),
        });

        // 4. Verify each slot in the batch and collect acceptance + replay set.
        var all_preds: [32]u32 = @splat(0);
        if (!any_stoch) {
            const rr0 = &self.ranks[0];
            if (rr0.verify_preds_host.host_ptr) |hp| {
                asm volatile ("lfence" ::: .{ .memory = true });
                const p_ptr: [*]const u32 = @ptrCast(@alignCast(hp));
                @memcpy(all_preds[0..m_verify_tot], p_ptr[0..m_verify_tot]);
            } else {
                try rr0.arena.copyOut(engine.device, std.mem.sliceAsBytes(all_preds[0..m_verify_tot]), .{
                    .va = rr0.verify_preds.va,
                    .offset = rr0.verify_preds.offset,
                    .size = m_verify_tot * 4,
                });
            }
        } else {
            try self.copyVerifyLogits(engine, self.target_logits_host[0 .. m_verify_tot * vocab_size], @intCast(m_verify_tot));
        }

        var n_mismatch: usize = 0;
        var total_commit_toks: usize = 0;
        for (work, 0..) |*bw, bi| {
            const ms = &self.slots[bw.sl.slot_idx];
            if (!any_stoch) {
                @memcpy(bw.ver_preds[0..bw.ver_n], all_preds[bw.verify_tok_off .. bw.verify_tok_off + bw.ver_n]);
                var acc: usize = 0;
                while (acc < bw.k_draft) : (acc += 1) {
                    if (bw.ver_preds[acc] != bw.draft_toks[acc]) break;
                }
                bw.n_accepted = acc;
                bw.bonus_or_fix_tok = bw.ver_preds[bw.n_accepted];
            } else {
                const t_logits = self.target_logits_host[bw.verify_tok_off * vocab_size ..][0 .. bw.ver_n * vocab_size];
                if (bw.sl.sampling.temperature > 0.0) {
                    const d_logits = self.draft_logits_host[bi * MAX_MTP_DRAFT * vocab_size ..][0 .. bw.k_draft * vocab_size];
                    const vres = try spec.verifyStochasticF32WithScratch(
                        self.allocator,
                        &self.verify_scratch,
                        bw.draft_toks[0..bw.k_draft],
                        d_logits,
                        t_logits,
                        vocab_size,
                        mc.final_logit_softcapping,
                        @floatCast(bw.sl.sampling.temperature),
                        bw.sl.sampling.top_k,
                        @floatCast(bw.sl.sampling.top_p),
                        &self.prng_state,
                    );
                    bw.n_accepted = vres.n_accepted;
                    bw.bonus_or_fix_tok = vres.bonus_or_fix_tok;
                } else {
                    var acc: usize = 0;
                    while (acc < bw.k_draft) : (acc += 1) {
                        const row = t_logits[acc * vocab_size ..][0..vocab_size];
                        const p_tok = argmaxF32Row(row);
                        bw.ver_preds[acc] = p_tok;
                        if (p_tok != bw.draft_toks[acc]) break;
                    }
                    if (acc == bw.k_draft) {
                        const row = t_logits[acc * vocab_size ..][0..vocab_size];
                        bw.ver_preds[acc] = argmaxF32Row(row);
                    }
                    bw.n_accepted = acc;
                    bw.bonus_or_fix_tok = bw.ver_preds[acc];
                }
            }

            bw.commit_n = bw.n_accepted + 1;
            total_commit_toks += bw.commit_n;
            if (bw.commit_n < bw.ver_n) n_mismatch += 1;

            if (bw.k_draft > 0) {
                engine.total_spec_steps += 1;
                engine.total_spec_proposed += bw.k_draft;
                engine.total_spec_accepted += bw.n_accepted;
                if (engine.prof) |p| p.onSpecStep(bw.sl.req_id, bw.k_draft, bw.n_accepted);
                ms.observeTokenAlpha(@intCast(bw.n_accepted), @intCast(bw.k_draft));
            }
            if (bw.n_accepted > 0) {
                @memcpy(bw.emit_toks[0..bw.n_accepted], bw.draft_toks[0..bw.n_accepted]);
            }
            bw.emit_toks[bw.n_accepted] = bw.bonus_or_fix_tok;
        }

        // 5. Stage committed causal target S rows BEFORE any replay overwrites `rk.scratch.s`.
        try self.stageBatchTargetS(engine, work);

        // 6. Replay ONLY mismatched slots in a single batched `forwardBatch` call.
        if (n_mismatch > 0) {
            for (0..w) |r| {
                const rk = engine.rankAt(r);
                const rr = &self.ranks[r];
                var n_descs: usize = 0;
                for (work, 0..) |*bw, bi| {
                    if (bw.commit_n == bw.ver_n) continue;
                    rr.appendSlotPoolCopyDescs(&rk.slots[bw.sl.slot_idx], rr.snap_pools[bi].va, false, &n_descs);
                }
                try rr.flushSnapDescsRegion(engine.device, rk.q, rk.k.batch_copy_u32, 1, n_descs, q_pipe);
                try engine.device.submitBarrier(rk.q, &.{}, rk.sig);
            }
            for (0..w) |r| {
                const rk = engine.rankAt(r);
                try engine.device.waitSignal(rk.q, rk.sig, 10_000_000_000);
            }

            var rep_idx: usize = 0;
            for (work) |*bw| {
                if (bw.commit_n == bw.ver_n) continue;
                bw.sl.history.items.len = bw.orig_hist_len + bw.n_accepted;
                engine.truncateSequenceAllRanks(bw.sl.slot_idx, bw.pos_before);
                engine.batch_items[rep_idx] = .{
                    .sl = bw.sl,
                    .tokens = bw.ver_in[0..bw.commit_n],
                    .pos_start = @intCast(bw.pos_before),
                    .do_sample = false,
                    .sampling = bw.sl.sampling,
                };
                rep_idx += 1;
            }
            var dummy_out: [MAX_BATCH_SPEC]u32 = @splat(0);
            try engine.forwardBatch(engine.batch_items[0..rep_idx], dummy_out[0..rep_idx]);
        }
        engine.mtp_capture_sync = false;

        for (work) |*bw| {
            bw.sl.history.items.len = bw.orig_hist_len;
            bw.sl.processed_pos = bw.pos_before + bw.commit_n;
        }
        hist_pushed = false;
        engine.total_decode_steps += total_commit_toks;

        // 7. Record committed tokens, restore MTP draft ring, truncate draft KV, and batch-sync surviving slots.
        for (work) |*bw| {
            for (bw.emit_toks[0..bw.commit_n]) |tok| {
                try engine.recordGeneratedToken(bw.sl, tok);
                if (!bw.sl.in_use or bw.sl.req_id != bw.saved_req_id) break;
            }
        }

        if (max_k > 1) {
            for (0..w) |r| {
                const rk = engine.rankAt(r);
                const rr = &self.ranks[r];
                var n_descs: usize = 0;
                for (work) |*bw| {
                    if (bw.k_draft <= 1) continue;
                    const s = rr.idx_ring_save[bw.sl.slot_idx];
                    const d = rr.idx_k_ring[bw.sl.slot_idx];
                    if (s.size > 0) {
                        rr.snap_descs_host[n_descs] = .{
                            .src_va = s.va,
                            .dst_va = d.va,
                            .count_u32 = @intCast(s.size / 4),
                            .pad = 0,
                        };
                        n_descs += 1;
                    }
                }
                try rr.flushSnapDescsRegion(engine.device, rk.q, rk.k.batch_copy_u32, 3, n_descs, q_pipe);
            }
        }
        for (work) |*bw| {
            const local_pos = bw.pos_before - self.slots[bw.sl.slot_idx].pos_offset;
            for (self.ranks) |*rr| rr.kv_pager.truncateSequence(bw.sl.slot_idx, local_pos);
        }

        var surv_items: [MAX_BATCH_SPEC]MtpBatchItem = undefined;
        var surv_work_idx: [MAX_BATCH_SPEC]usize = undefined;
        var n_surv: usize = 0;
        var surv_stoch = false;
        for (work, 0..) |*bw, bi| {
            const ms = &self.slots[bw.sl.slot_idx];
            if (bw.sl.in_use and bw.sl.req_id == bw.saved_req_id) {
                var vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
                for (0..w) |r| {
                    vas[r] = self.ranks[r].target_s_stage.va + @as(u64, bw.target_s_off) * @as(u64, HCH) * 2;
                }
                if (bw.sl.sampling.temperature > 0.0) surv_stoch = true;
                surv_items[n_surv] = .{
                    .sl_idx = bw.sl.slot_idx,
                    .tokens = bw.emit_toks[0..bw.commit_n],
                    .target_s_vas = vas,
                    .pos_start = @intCast(bw.pos_before - ms.pos_offset),
                    .do_sample = true,
                    .sampling = bw.sl.sampling,
                };
                surv_work_idx[n_surv] = bi;
                n_surv += 1;
            } else {
                ms.reset();
            }
        }

        if (n_surv > 0) {
            var d0_out: [MAX_BATCH_SPEC]u32 = @splat(0);
            const out_lg_rows: ?[]f32 = if (surv_stoch) blk_lg: {
                try self.ensureStochasticHostBuffers(vocab_size, B * MAX_MTP_DRAFT + B, m_verify_tot);
                break :blk_lg self.draft_logits_host[0 .. n_surv * vocab_size];
            } else null;
            try self.mtpForwardBatch(engine, surv_items[0..n_surv], d0_out[0..n_surv], out_lg_rows, false);
            for (0..n_surv) |si| {
                const bw = &work[surv_work_idx[si]];
                const ms = &self.slots[bw.sl.slot_idx];
                ms.synced_pos = bw.pos_before + bw.commit_n;
                ms.first_draft_tok = d0_out[si];
                ms.next_draft_valid = true;
                if (surv_stoch and bw.sl.sampling.temperature > 0.0) {
                    self.saveSlotD0Logits(bw.sl.slot_idx, vocab_size, out_lg_rows.?[si * vocab_size ..][0..vocab_size]);
                }
                if (engine.cfg.decode_snapshot_interval > 0 and
                    (bw.sl.processed_pos / engine.cfg.decode_snapshot_interval) > (bw.pos_before / engine.cfg.decode_snapshot_interval))
                {
                    try engine.captureRadixPrefix(bw.sl);
                }
            }
        }
        return true;
    }
};

test "mtp 6-bank constants match max draft 5" {
    try std.testing.expectEqual(@as(usize, 5), MAX_MTP_DRAFT);
    try std.testing.expectEqual(@as(usize, 6), MAX_VERIFY_ROWS);
    try std.testing.expectEqual(@as(usize, 6), NUM_VERIFY_BANKS);
    try std.testing.expectEqual(@as(usize, 5), NUM_BANK_POOLS);
}

test "mtp observeTokenAlpha renewal invariance and adaptive K 3-5" {
    var ms = MtpSlotState{};
    // Steady ~0.78 conditional acceptance stays high regardless of draft depth 3 vs 5
    ms.observeTokenAlpha(3, 5); // 3 / 4 = 0.75
    ms.observeTokenAlpha(5, 5); // 5 / 5 = 1.00
    ms.observeTokenAlpha(3, 4); // 3 / 4 = 0.75
    try std.testing.expect(ms.token_alpha_ema >= 0.76);
    try std.testing.expectEqual(@as(u32, 5), ms.selectAdaptiveK(1, MAX_MTP_DRAFT, true, 128));
    try std.testing.expectEqual(@as(u32, 4), ms.selectAdaptiveK(2, MAX_MTP_DRAFT, false, 128));
    try std.testing.expectEqual(@as(u32, 3), ms.selectAdaptiveK(4, MAX_MTP_DRAFT, false, 128));
    try std.testing.expectEqual(@as(u32, 3), ms.selectAdaptiveK(8, MAX_MTP_DRAFT, false, 128));

    // Mid-acceptance (~0.66) selects K=4 on solo, K=3 on c=2..4
    var mid = MtpSlotState{ .token_alpha_ema = 0.66 };
    try std.testing.expectEqual(@as(u32, 4), mid.selectAdaptiveK(1, MAX_MTP_DRAFT, true, 128));
    try std.testing.expectEqual(@as(u32, 3), mid.selectAdaptiveK(2, MAX_MTP_DRAFT, false, 128));
    try std.testing.expectEqual(@as(u32, 3), mid.selectAdaptiveK(4, MAX_MTP_DRAFT, false, 128));

    // Lower acceptance (~0.48) selects K=3 on solo, K=0 on high-replay c=4
    var low = MtpSlotState{ .token_alpha_ema = 0.48 };
    try std.testing.expectEqual(@as(u32, 3), low.selectAdaptiveK(1, MAX_MTP_DRAFT, true, 128));
    try std.testing.expectEqual(@as(u32, 0), low.selectAdaptiveK(4, MAX_MTP_DRAFT, false, 128));

    // Zero-replay concurrency (e.g. after forward.zig multi-item banking lands) boosts K at c=2..4
    try std.testing.expectEqual(@as(u32, 5), ms.selectAdaptiveK(2, MAX_MTP_DRAFT, true, 128));
    try std.testing.expectEqual(@as(u32, 4), ms.selectAdaptiveK(4, MAX_MTP_DRAFT, true, 128));
}

test "mtp slot state pos_offset reset and cooldown invariants" {
    var ms = MtpSlotState{
        .synced_pos = 65540,
        .pos_offset = 65536,
        .cooldown_pending = 3,
        .next_draft_valid = false,
        .last_req_id = 7,
    };
    try std.testing.expectEqual(@as(usize, 4), ms.synced_pos - ms.pos_offset);
    try std.testing.expectEqual(@as(usize, 65543), ms.synced_pos + ms.cooldown_pending);
    ms.reset();
    try std.testing.expectEqual(@as(usize, 0), ms.synced_pos);
    try std.testing.expectEqual(@as(usize, 0), ms.pos_offset);
    try std.testing.expectEqual(@as(u32, 0), ms.cooldown_pending);
    try std.testing.expect(!ms.next_draft_valid);
}
