const std = @import("std");
const abi = @import("abi");
const util = @import("util").common;
const hal = @import("../../hal/hal.zig");
const arena_mod = @import("../../mem/arena.zig");
const KvPagerMod = @import("../../mem/kv_pager.zig");
const KvOffloadMod = @import("../../mem/kv_offload.zig");
const RadixMod = @import("../../mem/radix_tree.zig");
const backend_mod = @import("../backend.zig");
const mm = @import("../../server/multimodal_decode.zig");
const api = @import("../../server/openai_anthropic.zig");
const vcn = @import("../../hal/vcn.zig");
const vcn_pool_mod = @import("../vcn_vision_pool.zig");
const hix2pack = @import("../../loader/hix2pack.zig");
const model_config = @import("../../loader/model_config.zig");
const qwen4_cfg = @import("config.zig");
const ngram = @import("ngram.zig");
const megakernel = @import("megakernel.zig");
const p2p_tp = @import("../../sched/p2p_tp.zig");
const chunk_policy = @import("../../sched/chunk_policy.zig");
const prof_mod = @import("../../sched/prof.zig");
const types = @import("types.zig");
const weights = @import("weights.zig");
const qsa_ws = @import("qsa_ws.zig");
const qsa_kvstream_mod = @import("qsa_kvstream.zig");
const forward = @import("forward.zig");
const mtp_mod = @import("mtp.zig");
const dflash2_mod = @import("dflash2.zig");
const vision_mod = @import("vision.zig");

pub const Qwen4Engine = struct {
    allocator: std.mem.Allocator,
    locked_alloc: util.LockedAllocator,
    mapped_pack: ?[]align(4096) const u8 = null,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    drain_sig: hal.Signal,
    cfg: types.Qwen4EngineConfig,
    k: types.Qwen4Kernels,
    w: weights.Qwen4Weights,
    tp_world: u32 = 1,
    tp_group: ?p2p_tp.TpGroup = null,
    owns_tp_group: bool = false,
    peer_ranks: []weights.Qwen4PeerRank = &.{},
    tp_queues: [abi.HIX2_TP_MAX_WORLD]hal.QueueHandle = undefined,
    host_tp_logits: []f32 = &.{},

    state_arena: arena_mod.VramArena,
    scratch_arena: arena_mod.VramArena,
    kv_pager: ?KvPagerMod.KvPager = null,
    qsa_kvstream: ?qsa_kvstream_mod.QsaKvStream = null,
    qsa_ws: ?qsa_ws.QsaWsRuntime = null,
    radix: ?RadixMod.RadixTree = null,
    kv_q_copy: ?hal.QueueHandle = null,
    owns_kv_q_copy: bool = false,
    kv_offload: ?KvOffloadMod.KvOffloadStore = null,
    snaps: []weights.Qwen4SnapSlot,
    vram_snap: ?weights.VramQwen4PrefixSnapshot = null,
    tp_logits_stage: ?hal.GpuBuf = null,
    snap_lru_clock: u64 = 0,
    scratch: types.Qwen4Scratch,
    slots: []types.Qwen4SeqSlot,

    waiting: std.ArrayList(weights.Qwen4WaitingReq) = .empty,
    deltas: std.ArrayList(backend_mod.TokenDelta) = .empty,
    next_req_id: u64 = 1,
    eos: backend_mod.EosSet = .{},

    zero_descs_buf: hal.GpuBuf,
    zero_descs_per_slot: usize,
    host_ngram_rids: []u64,
    host_ngram_f16: []u16,
    host_rids: []u32,
    host_pred_rids: []u32,
    host_uniq_eids: []u32,
    host_batch_toks: []u32,
    host_batch_out_toks: []u32,
    batch_tok_offs: []u32,
    batch_sample_idx: []u32,
    batch_ple_slices: []types.PleSeqSlice,
    batch_items: []types.BatchSeqItem,
    batch_cands: []types.StepCandidate,
    ple_worker: *weights.PleWorker,
    ple_buf_idx: u8 = 0,
    max_split_toks: u32 = 4,
    disk_ple_jobs: []ngram.DiskPleReader.GatherJob,
    disk_ple_reader: ?ngram.DiskPleReader = null,
    mega_worker: ?megakernel.Qwen4MegaWorker = null,
    verify_mega_worker: ?megakernel.Qwen4VerifyMegaWorker = null,
    peer_mega_workers: [abi.HIX2_TP_MAX_WORLD - 1]?megakernel.Qwen4MegaWorker = @splat(null),
    peer_verify_mega_workers: [abi.HIX2_TP_MAX_WORLD - 1]?megakernel.Qwen4VerifyMegaWorker = @splat(null),
    vision: ?vision_mod.Qwen4Vision = null,
    vcn_ctx: ?vcn.VcnContext = null,
    vcn_pool: ?vcn_pool_mod.VcnVisionPool = null,
    total_radix_hits: u64 = 0,
    total_prefill_tokens_saved: u64 = 0,
    total_prefill_tokens_computed: u64 = 0,
    total_decode_steps: u64 = 0,
    total_megakernel_steps: u64 = 0,
    total_spec_steps: u64 = 0,
    total_spec_proposed: u64 = 0,
    total_spec_accepted: u64 = 0,
    total_ragged_steps: u64 = 0,
    total_preemptions: u64 = 0,
    total_radix_evictions: u64 = 0,
    total_kv_offload_demotions: u64 = 0,
    total_kv_offload_promotions: u64 = 0,
    total_seq_swaps_out: u64 = 0,
    total_seq_swaps_in: u64 = 0,
    total_requests_completed: u64 = 0,
    total_requests_cancelled: u64 = 0,
    graph_cache: types.Qwen4GraphCache = .{},
    graph_hits: u64 = 0,
    graph_captures: u64 = 0,
    mixed_policy: chunk_policy.MixedBatchPolicy,
    mixed_prefill_override: u32 = 0,
    step_io_bufs: [abi.HIX2_TP_MAX_WORLD]?hal.GpuBuf = @splat(null),
    step_io_tok_stride: usize = 0,
    step_io_out_off: usize = 0,
    step_io_slot: u8 = 0,
    chunk_sigs: [abi.HIX2_TP_MAX_WORLD][2]hal.Signal = undefined,
    chunk_sigs_inited: bool = false,
    chunk_inflight: [2]bool = .{ false, false },
    ple_job_pending: bool = false,
    mtp: ?mtp_mod.MtpRuntime = null,
    mtp_capture_sync: bool = false,
    prefill_mtp_handoff: bool = false,
    dflash2: ?dflash2_mod.DFlash2Runtime = null,
    dflash2_capture_active: bool = false,
    dflash2_num_aux: u32 = 0,
    dflash2_target_layers: [16]u32 = @splat(0),
    dflash2_aux_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0),
    prof: ?*prof_mod.ProfSession = null,
    prof_mem_sync_countdown: u32 = 0,
    hc_hybrid_enabled: bool = true,
    hc_up_shard_enabled: bool = false,

    pub const MEGA_SUPPORTS_TP: bool =
        @hasDecl(megakernel, "SUPPORTS_TP") or
        @hasField(megakernel.BuildConfig, "tp_world");
    pub const MEGA_SUPPORTS_HI2_V6: bool =
        @hasDecl(megakernel, "SUPPORTS_HI2_V6") or
        @hasField(megakernel.BuildConfig, "quant_format") or
        @hasField(megakernel.BuildConfig, "is_v6") or
        @hasField(megakernel.LayerBuildInput, "is_v6");

    pub fn supportsQuantForMegakernel(mc: *const model_config.ModelConfig) bool {
        if (mc.quant_format == .hi2_v5_0) return true;
        if (MEGA_SUPPORTS_HI2_V6 and mc.quant_format.isHi2V6()) return true;
        return false;
    }

    pub fn megaWorkerAt(self: *Qwen4Engine, r: usize) *megakernel.Qwen4MegaWorker {
        return if (r == 0) &(self.mega_worker.?) else &(self.peer_mega_workers[r - 1].?);
    }

    pub fn verifyMegaWorkerAt(self: *Qwen4Engine, r: usize) *megakernel.Qwen4VerifyMegaWorker {
        return if (r == 0) &(self.verify_mega_worker.?) else &(self.peer_verify_mega_workers[r - 1].?);
    }

    pub fn supportsMegakernelModel(self: *const Qwen4Engine) bool {
        const top_k_cap: u32 = if (MEGA_SUPPORTS_HI2_V6) 16 else 8;
        return self.cfg.enable_megakernel and
            (self.tp_world == 1 or (MEGA_SUPPORTS_TP and self.tp_group != null)) and
            supportsQuantForMegakernel(&self.w.mc) and
            self.w.mc.num_experts_per_tok <= top_k_cap and
            self.w.expert_pager == null and
            self.qsa_ws == null and
            self.cfg.qsa_ws_indexer_budget_override == 0;
    }

    pub fn supportsDecodeMegakernel(self: *const Qwen4Engine) bool {
        return self.mega_worker != null and self.supportsMegakernelModel();
    }

    pub fn supportsVerifyMegakernelForSlot(self: *const Qwen4Engine, sl: *const types.Qwen4SeqSlot, m_tokens: usize) bool {
        return self.verify_mega_worker != null and
            self.supportsMegakernelModel() and
            self.cfg.max_chunk >= m_tokens and
            m_tokens <= abi.HIX2_QWEN4_VERIFY_MAX_M and
            sl.mrope_pos.len == 0 and
            sl.vis_emb.len == 0 and
            sl.rope_delta == 0;
    }

    pub fn stepTokIdsVa(self: *const Qwen4Engine, r: usize, io_slot: u8, rk: weights.Qwen4RankView) u64 {
        if (self.step_io_bufs[r]) |b| {
            if (b.host_ptr != null) return b.va + @as(u64, io_slot) * self.step_io_tok_stride;
        }
        return rk.scratch.tok_ids.va;
    }

    pub fn stepOutTokVa(self: *const Qwen4Engine, r: usize, rk: weights.Qwen4RankView) u64 {
        if (self.step_io_bufs[r]) |b| {
            if (b.host_ptr != null) return b.va + self.step_io_out_off;
        }
        return rk.scratch.out_tok.va;
    }

    pub fn drainChunkSlot(self: *Qwen4Engine, io_slot: u8) !void {
        if (!self.chunk_inflight[io_slot]) return;
        const w: usize = @intCast(self.tp_world);
        for (0..w) |r| {
            const rk = self.rankAt(r);
            try self.device.waitSignal(rk.q, &self.chunk_sigs[r][io_slot], 10_000_000_000);
        }
        self.chunk_inflight[io_slot] = false;
    }

    pub fn drainInflightPrefill(self: *Qwen4Engine) !void {
        if (self.mtp) |*mt| try mt.drainAsyncPrefill(self);
        if (self.chunk_inflight[0]) try self.drainChunkSlot(0);
        if (self.chunk_inflight[1]) try self.drainChunkSlot(1);
        if (self.ple_job_pending) {
            self.ple_job_pending = false;
            try self.ple_worker.waitDone();
        }
    }

    pub fn rankGraphCache(self: *Qwen4Engine, r: usize) *types.Qwen4GraphCache {
        return if (r == 0) &self.graph_cache else &self.peer_ranks[r - 1].graph_cache;
    }

    pub fn rankAt(self: *Qwen4Engine, r: usize) weights.Qwen4RankView {
        if (r == 0) {
            return .{
                .rank = 0,
                .dev_idx = 0,
                .q = self.q,
                .sig = self.sig,
                .drain_sig = &self.drain_sig,
                .k = &self.k,
                .w = &self.w,
                .state_arena = &self.state_arena,
                .scratch_arena = &self.scratch_arena,
                .kv_pager = &self.kv_pager,
                .qsa_kvstream = &self.qsa_kvstream,
                .radix = &self.radix,
                .kv_offload = &self.kv_offload,
                .vram_snap = &self.vram_snap,
                .tp_logits_stage = self.tp_logits_stage,
                .scratch = &self.scratch,
                .slots = self.slots,
                .zero_descs_buf = self.zero_descs_buf,
            };
        }
        const pr = &self.peer_ranks[r - 1];
        return .{
            .rank = r,
            .dev_idx = pr.dev_idx,
            .q = pr.q,
            .sig = &pr.sig,
            .drain_sig = &pr.drain_sig,
            .k = &pr.k,
            .w = &pr.w,
            .state_arena = &pr.state_arena,
            .scratch_arena = &pr.scratch_arena,
            .kv_pager = &pr.kv_pager,
            .qsa_kvstream = &pr.qsa_kvstream,
            .radix = &pr.radix,
            .kv_offload = &pr.kv_offload,
            .vram_snap = &pr.vram_snap,
            .tp_logits_stage = pr.tp_logits_stage,
            .scratch = &pr.scratch,
            .slots = pr.slots,
            .zero_descs_buf = pr.zero_descs_buf,
        };
    }

    pub fn ensureRingCleanBeforeMegakernel(self: *Qwen4Engine) !void {
        var need_reset = false;
        for (0..self.tp_world) |r| {
            const rk = self.rankAt(r);
            if (rk.qsa_kvstream.*) |*qs| {
                if (qs.ring_dirty) {
                    need_reset = true;
                    break;
                }
            }
        }
        if (!need_reset) return;
        try self.drainInflightPrefill();
        var rank_needs_wait: [abi.HIX2_TP_MAX_WORLD]bool = @splat(false);
        for (0..self.tp_world) |r| {
            const rk = self.rankAt(r);
            if (rk.qsa_kvstream.*) |*qs| {
                if (qs.ring_dirty) {
                    if (rk.kv_pager.*) |*kp| {
                        if (try qs.seedRingMapsFromInRingPrefill(self.device, kp)) continue;
                    }
                    try qs.submitResetRingAllLayers(self.device, rk.q, rk.k.qsa_kv_reset_ring, types.q_pipe);
                    try self.device.submitBarrier(rk.q, &.{}, rk.sig);
                    rank_needs_wait[r] = true;
                }
            }
        }
        for (0..self.tp_world) |r| {
            if (rank_needs_wait[r]) {
                const rk = self.rankAt(r);
                try self.device.waitSignal(rk.q, rk.sig, 5_000_000_000);
            }
        }
    }

    pub fn syncQsaStreamStatsAndCheckOverflow(self: *Qwen4Engine) void {
        for (0..self.tp_world) |r| {
            const rk = self.rankAt(r);
            if (rk.qsa_kvstream.*) |*qs| {
                const ov = qs.checkOverflowAndSyncStats(self.device) catch false;
                if (ov) {
                    std.debug.print("[WARN][qsa_kvstream] ring overflow on rank={d}, marking ring_dirty for reset\n", .{r});
                    qs.ring_dirty = true;
                }
            }
        }
        if (self.mtp) |*mt| {
            for (mt.ranks, 0..) |*rr, r| {
                if (rr.qsa_kvstream) |*mqs| {
                    const ov = mqs.checkOverflowAndSyncStats(self.device) catch false;
                    if (ov) {
                        std.debug.print("[WARN][qsa_kvstream] mtp ring overflow on rank={d}, marking ring_dirty for reset\n", .{r});
                        mqs.ring_dirty = true;
                    }
                }
            }
        }
    }

    pub fn copyOutFullLogits(self: *const Qwen4Engine, dst_full: []f32, sample_row: usize) !void {
        const vocab_size: usize = @intCast(self.w.mc.vocab_size);
        if (dst_full.len < vocab_size) return error.LengthMismatch;
        if (self.tp_world == 1) {
            const v_loc = self.w.sh.vocab_local;
            const src_slice = arena_mod.VramSlice{
                .va = self.scratch.logits.va + sample_row * v_loc * 4,
                .offset = self.scratch.logits.offset + sample_row * v_loc * 4,
                .size = v_loc * 4,
            };
            try self.scratch_arena.copyOut(self.device, std.mem.sliceAsBytes(dst_full[0..v_loc]), src_slice);
            return;
        }
        for (0..self.tp_world) |r| {
            const sc: *const types.Qwen4Scratch = if (r == 0) &self.scratch else &self.peer_ranks[r - 1].scratch;
            const sa: *const arena_mod.VramArena = if (r == 0) &self.scratch_arena else &self.peer_ranks[r - 1].scratch_arena;
            const w_r: *const weights.Qwen4Weights = if (r == 0) &self.w else &self.peer_ranks[r - 1].w;
            const v_start: usize = w_r.sh.vocab_start;
            const v_loc: usize = w_r.sh.vocab_local;
            const src_slice = arena_mod.VramSlice{
                .va = sc.logits.va + sample_row * v_loc * 4,
                .offset = sc.logits.offset + sample_row * v_loc * 4,
                .size = v_loc * 4,
            };
            try sa.copyOut(self.device, std.mem.sliceAsBytes(dst_full[v_start .. v_start + v_loc]), src_slice);
        }
    }

    pub fn initFromPack(
        allocator: std.mem.Allocator,
        io: std.Io,
        device: hal.DeviceHAL,
        q: hal.QueueHandle,
        sig: *hal.Signal,
        hsaco_dir: []const u8,
        mem_kind: hal.MemKind,
        pack_path: []const u8,
        cfg: types.Qwen4EngineConfig,
    ) !*Qwen4Engine {
        return initFromPackTp(allocator, io, device, q, sig, hsaco_dir, mem_kind, pack_path, cfg, 1, null, &.{0}, null);
    }

    pub fn initFromPackTp(
        allocator: std.mem.Allocator,
        io: std.Io,
        device: hal.DeviceHAL,
        q: hal.QueueHandle,
        sig: *hal.Signal,
        hsaco_dir: []const u8,
        mem_kind: hal.MemKind,
        pack_path: []const u8,
        cfg: types.Qwen4EngineConfig,
        tp_world: u32,
        topo_opt: ?hal.TopologyInfo,
        gpu_ids: []const u32,
        ext_tp_group: ?p2p_tp.TpGroup,
    ) !*Qwen4Engine {
        if (tp_world != 1 and tp_world != 2 and tp_world != 4) return error.InvalidTpWorld;
        if (tp_world > 1 and gpu_ids.len < tp_world) return error.InvalidGpu;

        var eff_cfg = cfg;
        if (std.c.getenv("HIX2_QWEN4_NO_MEGA")) |raw| {
            if (std.mem.eql(u8, std.mem.sliceTo(raw, 0), "1")) {
                eff_cfg.enable_megakernel = false;
            }
        }
        if (std.c.getenv("HIX2_QWEN4_NO_GRAPHS")) |raw| {
            if (std.mem.eql(u8, std.mem.sliceTo(raw, 0), "1")) {
                eff_cfg.enable_graphs = false;
            }
        }
        const simd_cnt = device.simdCount(0);
        const cu_count: u32 = if (simd_cnt > 0) @max(@as(u32, 1), simd_cnt / 2) else 72;
        const fast_path_max_m: u32 = if (tp_world >= 4) 256 else if (tp_world >= 2) 192 else 128;
        const target_mixed_itl_ms: f64 = if (tp_world >= 2) 55.0 else 78.0;
        const mixed_policy = chunk_policy.MixedBatchPolicy.init(.{
            .cu_count = cu_count,
            .tp_world = tp_world,
            .tile_bm = 32,
            .min_fast_m = 64,
            .init_fast_m = @min(fast_path_max_m, 128),
            .fast_path_max_m = fast_path_max_m,
            .max_chunk = eff_cfg.max_chunk,
            .target_mixed_itl_ms = target_mixed_itl_ms,
        });
        var mixed_override: u32 = if (eff_cfg.mixed_prefill_chunk > 0)
            @min(@max(eff_cfg.mixed_prefill_chunk, 1), eff_cfg.max_chunk)
        else
            0;
        if (std.c.getenv("HIX2_QWEN4_MIXED_PREFILL_CHUNK")) |raw| {
            if (std.fmt.parseInt(u32, std.mem.sliceTo(raw, 0), 10)) |v| {
                if (v > 0) mixed_override = @min(v, eff_cfg.max_chunk);
            } else |_| {}
        }

        const t_tp_load0 = util.nowNs();
        const eng = try allocator.create(Qwen4Engine);
        errdefer allocator.destroy(eng);
        eng.locked_alloc = .{ .child = allocator };
        const ts_alloc = eng.locked_alloc.allocator();

        var shared_mmap: ?[]align(4096) const u8 = null;
        if (tp_world > 1) {
            var probe = try hix2pack.Hix2PackStream.open(allocator, pack_path, false, false);
            defer probe.deinit();
            if (weights.shouldUsePackMmap(&probe)) {
                shared_mmap = probe.mmapReadOnly() catch null;
            }
        }
        errdefer if (shared_mmap) |mp| hix2pack.Hix2PackStream.munmapReadOnly(mp);

        const kernels = try types.loadQwen4KernelsForDev(allocator, io, device, hsaco_dir, 0);
        const drain_sig = try device.allocSignal(0);
        errdefer device.freeSignal(0, drain_sig);

        const PeerDevInit = struct {
            q: hal.QueueHandle = undefined,
            sig: hal.Signal = undefined,
            drain_sig: hal.Signal = undefined,
            k: types.Qwen4Kernels = undefined,
            inited: bool = false,
            transferred: bool = false,
        };
        var peer_dev_init: [abi.HIX2_TP_MAX_WORLD]PeerDevInit = @splat(.{});
        errdefer for (1..tp_world) |r| {
            const pd = &peer_dev_init[r];
            if (pd.inited and !pd.transferred) {
                device.freeSignal(@intCast(r), pd.drain_sig);
                device.freeSignal(@intCast(r), pd.sig);
                device.destroyQueue(pd.q);
                pd.inited = false;
            }
        };
        if (tp_world > 1) {
            for (1..tp_world) |r| {
                const dev_idx: u32 = @intCast(r);
                const rq = try device.createQueue(dev_idx, .normal);
                errdefer device.destroyQueue(rq);
                const rsig = try device.allocSignal(dev_idx);
                errdefer device.freeSignal(dev_idx, rsig);
                const rdrain = try device.allocSignal(dev_idx);
                errdefer device.freeSignal(dev_idx, rdrain);
                const rk = try types.loadQwen4KernelsForDev(allocator, io, device, hsaco_dir, dev_idx);
                peer_dev_init[r] = .{ .q = rq, .sig = rsig, .drain_sig = rdrain, .k = rk, .inited = true };
            }
        }

        var moe_dp_bufs: [abi.HIX2_TP_MAX_WORLD]?[]u8 = @splat(null);
        defer for (moe_dp_bufs) |buf_opt| if (buf_opt) |b| allocator.free(b);
        var kv_dp_bufs: [abi.HIX2_TP_MAX_WORLD]?[]u8 = @splat(null);
        defer for (kv_dp_bufs) |buf_opt| if (buf_opt) |b| allocator.free(b);
        var rank_cfgs: [abi.HIX2_TP_MAX_WORLD]types.Qwen4EngineConfig = @splat(eff_cfg);
        for (0..tp_world) |r| {
            if (tp_world > 1) {
                if (cfg.moe_offload_disk_path) |dp| {
                    const p = try std.fmt.allocPrint(allocator, "{s}.r{d}", .{ dp, r });
                    moe_dp_bufs[r] = p;
                    rank_cfgs[r].moe_offload_disk_path = p;
                }
                if (cfg.kv_offload_disk_path) |dp| {
                    const p = try std.fmt.allocPrint(allocator, "{s}.r{d}", .{ dp, r });
                    kv_dp_bufs[r] = p;
                    rank_cfgs[r].kv_offload_disk_path = p;
                }
            }
        }

        const RankLoadOut = struct {
            w: ?weights.Qwen4Weights = null,
            rr: ?weights.RankResources = null,
            err: ?anyerror = null,
        };
        const RankLoadCtx = struct {
            ts_alloc: std.mem.Allocator,
            device: hal.DeviceHAL,
            dev_idx: u32,
            mem_kind: hal.MemKind,
            pack_path: []const u8,
            cfg: types.Qwen4EngineConfig,
            tp_world: u32,
            tp_rank: u32,
            shared_mmap: ?[]const u8,
            out: *RankLoadOut,

            fn run(ctx: *@This()) void {
                var lw = weights.Qwen4Weights.initFromPackShardedEx(
                    ctx.ts_alloc,
                    ctx.device,
                    ctx.dev_idx,
                    ctx.mem_kind,
                    ctx.pack_path,
                    ctx.cfg,
                    ctx.tp_world,
                    ctx.tp_rank,
                    .{ .shared_mmap = ctx.shared_mmap },
                ) catch |e| {
                    ctx.out.err = e;
                    return;
                };
                const lrr = weights.initRankResources(
                    ctx.ts_alloc,
                    ctx.device,
                    ctx.dev_idx,
                    ctx.mem_kind,
                    &lw,
                    ctx.cfg,
                    ctx.tp_world,
                    false,
                ) catch |e| {
                    lw.deinit();
                    ctx.out.err = e;
                    return;
                };
                ctx.out.w = lw;
                ctx.out.rr = lrr;
            }
        };

        var rank_outs: [abi.HIX2_TP_MAX_WORLD]RankLoadOut = @splat(.{});
        errdefer for (&rank_outs) |*ro| {
            if (ro.rr) |*rr_unmoved| rr_unmoved.deinitAll(ts_alloc, device);
            if (ro.w) |*w_unmoved| w_unmoved.deinit();
        };

        const shared_mmap_slice: ?[]const u8 = if (shared_mmap) |mp| mp else null;
        var w_r0: weights.Qwen4Weights = undefined;
        var r0: weights.RankResources = undefined;

        if (tp_world > 1) {
            var rank_ctxs: [abi.HIX2_TP_MAX_WORLD]RankLoadCtx = undefined;
            for (0..tp_world) |r| {
                rank_ctxs[r] = .{
                    .ts_alloc = ts_alloc,
                    .device = device,
                    .dev_idx = @intCast(r),
                    .mem_kind = mem_kind,
                    .pack_path = pack_path,
                    .cfg = rank_cfgs[r],
                    .tp_world = tp_world,
                    .tp_rank = @intCast(r),
                    .shared_mmap = shared_mmap_slice,
                    .out = &rank_outs[r],
                };
            }
            var rank_thrs: [abi.HIX2_TP_MAX_WORLD - 1]?std.Thread = @splat(null);
            for (1..tp_world) |r| {
                rank_thrs[r - 1] = std.Thread.spawn(.{}, RankLoadCtx.run, .{&rank_ctxs[r]}) catch blk_inline: {
                    RankLoadCtx.run(&rank_ctxs[r]);
                    break :blk_inline null;
                };
            }
            RankLoadCtx.run(&rank_ctxs[0]);
            for (rank_thrs) |t_opt| {
                if (t_opt) |t| t.join();
            }
            for (0..tp_world) |r| {
                if (rank_outs[r].err) |e| return e;
            }
            w_r0 = rank_outs[0].w.?;
            r0 = rank_outs[0].rr.?;
            rank_outs[0].w = null;
            rank_outs[0].rr = null;
        } else {
            w_r0 = try weights.Qwen4Weights.initFromPackShardedEx(
                allocator,
                device,
                0,
                mem_kind,
                pack_path,
                rank_cfgs[0],
                1,
                0,
                .{},
            );
        }
        errdefer w_r0.deinit();
        const cfg_r0 = rank_cfgs[0];

        var disk_ple_reader: ?ngram.DiskPleReader = null;
        if (w_r0.ple_storage == .disk and w_r0.num_ple_layers > 0) {
            var max_hd: usize = 128;
            for (w_r0.layers) |*lw| {
                if (lw.ple) |*p| {
                    max_hd = @max(max_hd, @as(usize, @intCast(p.ngram_spec.head_dim)));
                }
            }
            disk_ple_reader = try ngram.DiskPleReader.init(allocator, w_r0.stream.?.fd, max_hd);
        }
        errdefer if (disk_ple_reader) |*dr| dr.deinit();

        const mc = &w_r0.mc;
        const max_m: usize = @intCast(cfg.max_chunk);
        const H: usize = @intCast(mc.hidden_size);
        const top_k: usize = @intCast(mc.num_experts_per_tok);
        const max_pairs: usize = max_m * top_k;
        const max_ngram_heads: usize = @as(usize, @intCast(mc.ngram_size)) * @as(usize, @intCast(mc.heads_per_ngram));
        const num_ple_slices: usize = @max(@as(usize, 1), w_r0.num_ple_layers);
        const ple_stage_bytes: usize = num_ple_slices * types.pleEStrideBytes(max_m, @max(H, @as(usize, @intCast(mc.ple_embed_dim))));
        const host_ngram_rids = try allocator.alloc(u64, num_ple_slices * max_m * @max(@as(usize, 1), max_ngram_heads));
        errdefer allocator.free(host_ngram_rids);
        const ple_emb_dim: usize = @max(H, @as(usize, @intCast(mc.ple_embed_dim)));
        const host_rids = try allocator.alloc(u32, @max(max_pairs, 1));
        errdefer allocator.free(host_rids);
        const host_pred_rids = try allocator.alloc(u32, @max(top_k, 1));
        errdefer allocator.free(host_pred_rids);
        const host_uniq_eids = try allocator.alloc(u32, @max(max_pairs, 1));
        errdefer allocator.free(host_uniq_eids);
        const max_s: usize = @max(cfg.max_active_seqs, 1);
        const host_batch_toks = try allocator.alloc(u32, @max(max_m, 1));
        errdefer allocator.free(host_batch_toks);
        const host_batch_out_toks = try allocator.alloc(u32, max_s);
        errdefer allocator.free(host_batch_out_toks);
        const batch_tok_offs = try allocator.alloc(u32, max_s);
        errdefer allocator.free(batch_tok_offs);
        const batch_sample_idx = try allocator.alloc(u32, max_s);
        errdefer allocator.free(batch_sample_idx);
        const batch_ple_slices = try allocator.alloc(types.PleSeqSlice, max_s);
        errdefer allocator.free(batch_ple_slices);
        const batch_items = try allocator.alloc(types.BatchSeqItem, max_s);
        errdefer allocator.free(batch_items);
        const batch_cands = try allocator.alloc(types.StepCandidate, max_s);
        errdefer allocator.free(batch_cands);
        const disk_ple_jobs = try allocator.alloc(ngram.DiskPleReader.GatherJob, num_ple_slices);
        errdefer allocator.free(disk_ple_jobs);
        const host_tp_logits: []f32 = if (tp_world > 1) try allocator.alloc(f32, mc.vocab_size) else &.{};
        errdefer if (host_tp_logits.len > 0) allocator.free(host_tp_logits);

        const ple_worker = try weights.PleWorker.init(
            allocator,
            io,
            device,
            &w_r0,
            null,
            host_ngram_rids,
            cfg.max_active_seqs,
            ple_stage_bytes,
            tp_world,
            true,
        );
        errdefer ple_worker.freeGpuAndDestroy(device, true);
        const host_ngram_f16: []u16 = if (!ple_worker.use_async)
            try allocator.alloc(u16, num_ple_slices * types.pleEStrideBytes(max_m, ple_emb_dim) / 2)
        else
            &.{};
        errdefer if (host_ngram_f16.len > 0) allocator.free(host_ngram_f16);

        const use_qsa_ws = (tp_world == 1 and w_r0.num_qsa_layers > 0 and cfg.qsa_ws_vram_slots > 0);
        const snap_n = @max(@as(usize, 1), cfg.max_snapshots);
        const snaps = try allocator.alloc(weights.Qwen4SnapSlot, snap_n);
        errdefer allocator.free(snaps);
        @memset(snaps, weights.Qwen4SnapSlot{});

        if (tp_world == 1) {
            r0 = try weights.initRankResources(allocator, device, 0, mem_kind, &w_r0, cfg_r0, tp_world, use_qsa_ws);
        }
        errdefer r0.deinitAll(allocator, device);

        var qsa_ws_opt: ?qsa_ws.QsaWsRuntime = if (use_qsa_ws) blk: {
            const max_seq: usize = @intCast(cfg.max_seq_len);
            const blk_sz: usize = 16;
            const num_blocks: usize = (max_seq + blk_sz - 1) / blk_sz;
            const i_comp: usize = @max(@as(usize, 1), @as(usize, @intCast(mc.indexer_compress_ratio)));
            const max_sel: usize = @max(@as(usize, 1), @as(usize, @intCast(mc.indexer_budget)) / i_comp);
            const h_kv: usize = @intCast(w_r0.sh.h_kv_local);
            const D: usize = @intCast(mc.head_dim);
            break :blk try qsa_ws.QsaWsRuntime.init(
                allocator,
                device,
                mem_kind,
                w_r0.num_qsa_layers,
                cfg,
                num_blocks,
                max_m,
                max_sel,
                KvPagerMod.bytesPerBlock(cfg.kv_mode, h_kv, D, blk_sz),
            );
        } else null;
        errdefer if (qsa_ws_opt) |*ws| ws.deinit(allocator, device);

        var tp_group_opt: ?p2p_tp.TpGroup = ext_tp_group;
        var owns_tp_group = false;
        if (tp_world > 1 and tp_group_opt == null) {
            const topo = topo_opt orelse return error.InvalidGpu;
            const ar_max_bytes = @max(@as(usize, 4096), max_m * H * 2);
            tp_group_opt = try p2p_tp.TpGroup.init(
                allocator,
                io,
                device,
                hsaco_dir,
                topo,
                mem_kind,
                gpu_ids[0..tp_world],
                ar_max_bytes,
            );
            owns_tp_group = true;
        }
        errdefer if (owns_tp_group) {
            if (tp_group_opt) |*tg| tg.deinit();
        };

        var peer_ranks: []weights.Qwen4PeerRank = &.{};
        var peers_inited: usize = 0;
        errdefer {
            for (peer_ranks[0..peers_inited]) |*pr| {
                for (pr.snaps) |*ps| ps.deinit(allocator);
                allocator.free(pr.snaps);
                if (pr.tp_logits_stage) |b| device.freeMem(b);
                if (pr.vram_snap) |*vs| vs.deinit(device);
                if (pr.radix) |*rt| rt.deinit();
                for (pr.slots) |*sl| {
                    allocator.free(sl.ple_conv_state);
                    allocator.free(sl.gdn_conv_state);
                    allocator.free(sl.gdn_rec_state);
                    allocator.free(sl.qsa_idx_k_ring);
                    allocator.free(sl.qsa_idx_k_comp);
                }
                allocator.free(pr.slots);
                if (pr.kv_offload) |*kvo| kvo.deinit();
                if (pr.qsa_kvstream) |*qs| qs.deinit();
                if (pr.owns_kv_q_copy) {
                    if (pr.kv_q_copy) |kc| device.destroyQueue(kc);
                }
                if (pr.kv_pager) |*kp| kp.deinit();
                device.freeMem(pr.zero_descs_buf);
                pr.scratch_arena.deinit(device);
                pr.state_arena.deinit(device);
                pr.w.deinit();
                device.freeSignal(pr.dev_idx, pr.drain_sig);
                device.freeSignal(pr.dev_idx, pr.sig);
                device.destroyQueue(pr.q);
            }
            if (peer_ranks.len > 0) allocator.free(peer_ranks);
        }

        var tp_queues: [abi.HIX2_TP_MAX_WORLD]hal.QueueHandle = undefined;
        tp_queues[0] = q;

        if (tp_world > 1) {
            peer_ranks = try allocator.alloc(weights.Qwen4PeerRank, tp_world - 1);
            for (1..tp_world) |r| {
                const dev_idx: u32 = @intCast(r);
                const pd = &peer_dev_init[r];
                const rw = rank_outs[r].w.?;
                const rr = rank_outs[r].rr.?;
                rank_outs[r].w = null;
                rank_outs[r].rr = null;
                pd.transferred = true;
                const rsnaps = try allocator.alloc(weights.Qwen4PrefixSnapshot, snap_n);
                @memset(rsnaps, weights.Qwen4PrefixSnapshot{});

                peer_ranks[r - 1] = .{
                    .dev_idx = dev_idx,
                    .q = pd.q,
                    .sig = pd.sig,
                    .drain_sig = pd.drain_sig,
                    .k = pd.k,
                    .w = rw,
                    .state_arena = rr.state_arena,
                    .scratch_arena = rr.scratch_arena,
                    .kv_pager = rr.kv_pager,
                    .qsa_kvstream = rr.qsa_kvstream,
                    .radix = rr.radix,
                    .kv_q_copy = rr.kv_q_copy,
                    .owns_kv_q_copy = rr.owns_kv_q_copy,
                    .kv_offload = rr.kv_offload,
                    .snaps = rsnaps,
                    .vram_snap = rr.vram_snap,
                    .tp_logits_stage = rr.tp_logits_stage,
                    .scratch = rr.scratch,
                    .slots = rr.slots,
                    .zero_descs_buf = rr.zero_descs_buf,
                };
                tp_queues[r] = pd.q;
                peers_inited = r;
            }
        }

        const step_io_tok_stride = std.mem.alignForward(usize, @max(max_m, 1) * 4, 256);
        const step_io_out_off = 2 * step_io_tok_stride;
        const step_io_total = step_io_out_off + std.mem.alignForward(usize, @max(max_s * 4, 64), 256);
        var step_io_bufs: [abi.HIX2_TP_MAX_WORLD]?hal.GpuBuf = @splat(null);
        errdefer for (&step_io_bufs) |*ob| {
            if (ob.*) |b| device.freeMem(b);
        };
        for (0..tp_world) |r| {
            step_io_bufs[r] = device.allocMem(@intCast(r), step_io_total, .host_pinned) catch null;
        }
        var chunk_sigs: [abi.HIX2_TP_MAX_WORLD][2]hal.Signal = undefined;
        var chunk_sigs_inited = true;
        var sigs_alloced: usize = 0;
        errdefer if (sigs_alloced > 0) {
            for (0..sigs_alloced) |si| {
                device.freeSignal(@intCast(si / 2), chunk_sigs[si / 2][si % 2]);
            }
        };
        for (0..tp_world) |r| {
            for (0..2) |bi| {
                chunk_sigs[r][bi] = device.allocSignal(@intCast(r)) catch {
                    chunk_sigs_inited = false;
                    break;
                };
                sigs_alloced += 1;
            }
            if (!chunk_sigs_inited) break;
        }
        if (!chunk_sigs_inited) {
            for (0..sigs_alloced) |si| {
                device.freeSignal(@intCast(si / 2), chunk_sigs[si / 2][si % 2]);
            }
            sigs_alloced = 0;
        }

        eng.* = .{
            .allocator = allocator,
            .locked_alloc = .{ .child = allocator },
            .mapped_pack = shared_mmap,
            .device = device,
            .q = q,
            .sig = sig,
            .drain_sig = drain_sig,
            .cfg = eff_cfg,
            .mixed_policy = mixed_policy,
            .mixed_prefill_override = mixed_override,
            .step_io_bufs = step_io_bufs,
            .step_io_tok_stride = step_io_tok_stride,
            .step_io_out_off = step_io_out_off,
            .chunk_sigs = chunk_sigs,
            .chunk_sigs_inited = chunk_sigs_inited,
            .k = kernels,
            .w = w_r0,
            .tp_world = tp_world,
            .tp_group = tp_group_opt,
            .owns_tp_group = owns_tp_group,
            .peer_ranks = peer_ranks,
            .tp_queues = tp_queues,
            .host_tp_logits = host_tp_logits,
            .state_arena = r0.state_arena,
            .scratch_arena = r0.scratch_arena,
            .kv_pager = r0.kv_pager,
            .qsa_kvstream = r0.qsa_kvstream,
            .qsa_ws = qsa_ws_opt,
            .radix = r0.radix,
            .kv_q_copy = r0.kv_q_copy,
            .owns_kv_q_copy = r0.owns_kv_q_copy,
            .kv_offload = r0.kv_offload,
            .snaps = snaps,
            .vram_snap = r0.vram_snap,
            .tp_logits_stage = r0.tp_logits_stage,
            .scratch = r0.scratch,
            .slots = r0.slots,
            .zero_descs_buf = r0.zero_descs_buf,
            .zero_descs_per_slot = r0.zero_descs_per_slot,
            .host_ngram_rids = host_ngram_rids,
            .host_ngram_f16 = host_ngram_f16,
            .host_rids = host_rids,
            .host_pred_rids = host_pred_rids,
            .host_uniq_eids = host_uniq_eids,
            .host_batch_toks = host_batch_toks,
            .host_batch_out_toks = host_batch_out_toks,
            .batch_tok_offs = batch_tok_offs,
            .batch_sample_idx = batch_sample_idx,
            .batch_ple_slices = batch_ple_slices,
            .batch_items = batch_items,
            .batch_cands = batch_cands,
            .ple_worker = ple_worker,
            .max_split_toks = r0.max_split_toks,
            .disk_ple_jobs = disk_ple_jobs,
            .disk_ple_reader = disk_ple_reader,
        };
        eng.ple_worker.w = &eng.w;
        eng.ple_worker.disk_reader = if (eng.disk_ple_reader) |*dr| dr else null;
        if (eng.w.has_vision) {
            var vis_stream = try hix2pack.Hix2PackStream.open(allocator, pack_path, false, false);
            defer vis_stream.deinit();
            eng.vision = try vision_mod.Qwen4Vision.initFromPack(
                allocator,
                io,
                device,
                0,
                mem_kind,
                q,
                sig,
                hsaco_dir,
                &vis_stream,
                vision_mod.Qwen4VisionConfig.fromModelConfig(mc.*),
                4096,
            );
        }
        errdefer if (eng.vision) |*v| v.deinit();
        eng.setEosTokens(mc.eosTokenSlice());
        if (eff_cfg.speculator_mode == .dflash2) {
            const df_path = eff_cfg.dflash2_model_path orelse eff_cfg.mtp_model_path orelse return error.MissingDFlash2Weights;
            eng.dflash2 = try dflash2_mod.DFlash2Runtime.init(allocator, eng, df_path);
        } else if (eng.w.mtp != null) {
            eng.mtp = try mtp_mod.MtpRuntime.init(allocator, eng);
        }
        errdefer if (eng.dflash2) |*df| df.deinit(eng.device);
        errdefer if (eng.mtp) |*mt| mt.deinit(eng.device);
        if (eng.supportsMegakernelModel()) {
            errdefer eng.deinitMegaWorkers(true);
            try eng.initMegaWorker();
        }
        const prof_mode = prof_mod.parseProfModeEnv();
        if (prof_mode != .off) {
            if (prof_mod.ProfSession.init(allocator, device, q, prof_mode)) |p| {
                eng.prof = p;
                eng.syncProfMem();
            } else |_| {}
        }
        eng.hc_hybrid_enabled = if (std.c.getenv("HIX2_QWEN4_HC_HYBRID")) |raw|
            !std.mem.eql(u8, std.mem.sliceTo(raw, 0), "0")
        else
            true;
        eng.hc_up_shard_enabled = if (std.c.getenv("HIX2_QWEN4_HC_UP_SHARD")) |raw|
            std.mem.eql(u8, std.mem.sliceTo(raw, 0), "1")
        else
            false;
        if (eng.w.is_real_weights or std.c.getenv("HIX2_LOAD_PROF") != null) {
            const wall_dt = util.nowNs() - t_tp_load0;
            const wall_ms = @as(f64, @floatFromInt(if (wall_dt > 0) wall_dt else 0)) / 1_000_000.0;
            std.log.info(
                "qwen4 load complete: tp_world={d} shared_mmap={} wall={d:.1}ms",
                .{ tp_world, shared_mmap != null, wall_ms },
            );
        }
        return eng;
    }

    fn initMegaWorker(self: *Qwen4Engine) !void {
        const mc = &self.w.mc;
        const w: usize = @intCast(self.tp_world);
        const num_layers = self.w.layers.len;
        const max_s = self.slots.len;

        const layers_in = try self.allocator.alloc(megakernel.LayerBuildInput, num_layers);
        defer self.allocator.free(layers_in);
        const sls_in = try self.allocator.alloc(megakernel.SlotLayerStateInput, max_s * num_layers);
        defer self.allocator.free(sls_in);
        const ple_sig_vas = try self.allocator.alloc(u64, self.w.num_ple_layers);
        defer self.allocator.free(ple_sig_vas);

        const ple_e_stride: u64 = @intCast(types.pleEStrideBytes(1, mc.ple_embed_dim));
        const mega_prof = if (std.c.getenv("HIX2_QWEN4_MEGA_PROFILE")) |raw|
            std.mem.eql(u8, std.mem.sliceTo(raw, 0), "1")
        else
            false;
        const is_v6 = mc.quant_format.isHi2V6();
        const is_tp = (self.tp_world > 1);
        errdefer self.deinitMegaWorkers(true);

        for (0..w) |r| {
            const rk = self.rankAt(r);
            const sh = rk.w.sh;
            for (rk.w.layers, 0..) |*lw, l| {
                const ple_in: ?megakernel.PleLayerInput = if (lw.ple) |*pw| .{
                    .ple_idx = @intCast(lw.ple_idx),
                    .key_proj_va = pw.key_proj.va,
                    .value_proj_va = pw.value_proj.va,
                    .norm_key_va = pw.norm_key.va,
                    .norm_query_va = pw.norm_query.va,
                    .norm_conv_va = pw.norm_conv.va,
                    .conv1d_va = pw.conv1d.va,
                } else null;
                const attn_in: megakernel.AttnInput = switch (lw.attn) {
                    .gdn => |*gw| .{ .gdn = .{
                        .qkv_descs_va = gw.qkv.descs.va,
                        .z_descs_va = gw.z.descs.va,
                        .out_descs_va = gw.out.descs.va,
                        .in_proj_a_va = gw.in_proj_a.va,
                        .in_proj_b_va = gw.in_proj_b.va,
                        .conv1d_va = gw.conv1d.va,
                        .a_log_va = gw.a_log.va,
                        .dt_bias_va = gw.dt_bias.va,
                        .norm_va = gw.norm.va,
                    } },
                    .qsa => |*qw| blk_qsa: {
                        const kv_pool_va = if (rk.qsa_kvstream.*) |*qs|
                            qs.ringLayerVa(lw.sub_idx)
                        else if (rk.kv_pager.*) |*kp|
                            kp.kv_pool_slices[lw.sub_idx].va
                        else
                            0;
                        break :blk_qsa .{ .qsa = .{
                            .q_descs_va = qw.q.descs.va,
                            .k_descs_va = qw.k.descs.va,
                            .v_descs_va = qw.v.descs.va,
                            .o_descs_va = qw.o.descs.va,
                            .q_norm_va = qw.q_norm.va,
                            .k_norm_va = qw.k_norm.va,
                            .idx_qk_va = qw.idx_qk.va,
                            .idx_q_ln_va = qw.idx_q_ln.va,
                            .idx_k_ln_va = qw.idx_k_ln.va,
                            .kv_pool_va = kv_pool_va,
                            .kv_host_pool_va = if (rk.qsa_kvstream.*) |*qs| qs.hostLayerVa(lw.sub_idx) else 0,
                            .kv_res_va = if (rk.qsa_kvstream.*) |*qs| qs.resVa(lw.sub_idx) else 0,
                            .kv_slot_block_va = if (rk.qsa_kvstream.*) |*qs| qs.slotBlockVa(lw.sub_idx) else 0,
                            .kv_slot_state_va = if (rk.qsa_kvstream.*) |*qs| qs.slotStateVa(lw.sub_idx) else 0,
                            .kv_ctl_va = if (rk.qsa_kvstream.*) |*qs| qs.ctlVa(lw.sub_idx) else 0,
                            .kv_miss_block_va = if (rk.qsa_kvstream.*) |*qs| qs.missBlockVa(lw.sub_idx) else 0,
                            .kv_miss_slot_va = if (rk.qsa_kvstream.*) |*qs| qs.missSlotVa(lw.sub_idx) else 0,
                            .kv_n_blocks = if (rk.qsa_kvstream.*) |*qs| @intCast(qs.cfg.n_host_blocks) else 0,
                            .kv_n_slots = if (rk.qsa_kvstream.*) |*qs| @intCast(qs.cfg.n_ring_slots) else 0,
                        } };
                    },
                };
                layers_in[l] = .{
                    .ple = ple_in,
                    .sub_idx = @intCast(lw.sub_idx),
                    .attn_hc = .{
                        .norm_va = lw.attn_hc.norm.va,
                        .down_va = lw.attn_hc.down.va,
                        .up_va = lw.attn_hc.up.va,
                        .inj_va = lw.attn_hc.inj.va,
                        .down_i8_va = lw.attn_hc.down_i8.va,
                        .down_sc_va = lw.attn_hc.down_sc.va,
                        .up_i8_va = lw.attn_hc.up_i8.va,
                        .up_sc_va = lw.attn_hc.up_sc.va,
                    },
                    .mlp_hc = .{
                        .norm_va = lw.mlp_hc.norm.va,
                        .down_va = lw.mlp_hc.down.va,
                        .up_va = lw.mlp_hc.up.va,
                        .inj_va = lw.mlp_hc.inj.va,
                        .down_i8_va = lw.mlp_hc.down_i8.va,
                        .down_sc_va = lw.mlp_hc.down_sc.va,
                        .up_i8_va = lw.mlp_hc.up_i8.va,
                        .up_sc_va = lw.mlp_hc.up_sc.va,
                    },
                    .attn = attn_in,
                    .moe = .{
                        .gate_va = lw.moe.gate.va,
                        .w13_descs_va = lw.moe.w13.descs.va,
                        .w2_descs_va = lw.moe.w2.descs.va,
                        .w13_needs_pair_quant = lw.moe.w13.needs_pair_quant,
                        .w13_part_off = lw.moe.w13_part_off,
                        .sh_gate_w_va = lw.moe.sh_gate_w.va,
                        .sh_gate_descs_va = lw.moe.sh_gate.descs.va,
                        .sh_up_descs_va = lw.moe.sh_up.descs.va,
                        .sh_down_descs_va = lw.moe.sh_down.descs.va,
                    },
                };
            }

            for (rk.slots, 0..) |*sl, si| {
                for (rk.w.layers, 0..) |*lw, l| {
                    const is_qsa = (lw.attn == .qsa);
                    const bt_va: u64 = if (is_qsa) blk: {
                        if (rk.kv_pager.*) |*kp| {
                            const max_blks: u64 = kp.maxLogicalBlocksForLayer(lw.sub_idx);
                            break :blk kp.block_table_slices[lw.sub_idx].va + @as(u64, sl.slot_idx) * max_blks * 4;
                        }
                        break :blk 0;
                    } else 0;
                    sls_in[si * num_layers + l] = .{
                        .ple_conv_state_va = if (lw.ple != null) sl.ple_conv_state[lw.ple_idx].va else 0,
                        .gdn_conv_state_va = if (!is_qsa) sl.gdn_conv_state[lw.sub_idx].va else 0,
                        .gdn_rec_state_va = if (!is_qsa) sl.gdn_rec_state[lw.sub_idx].va else 0,
                        .qsa_block_table_va = bt_va,
                        .qsa_idx_k_ring_va = if (is_qsa) sl.qsa_idx_k_ring[lw.sub_idx].va else 0,
                        .qsa_idx_k_comp_va = if (is_qsa) sl.qsa_idx_k_comp[lw.sub_idx].va else 0,
                    };
                }
            }

            for (0..self.w.num_ple_layers) |ple_i| {
                ple_sig_vas[ple_i] = if (self.ple_worker.use_async)
                    self.ple_worker.pleSig(r, ple_i).valueVa()
                else
                    0;
            }
            const ple_stage_vas_r: [2]u64 = if (self.ple_worker.use_async)
                self.ple_worker.ple_stage_vas[r]
            else
                .{ 0, 0 };
            const p2p_va: u64 = if (self.tp_group) |*tg| tg.state_vas[r] else 0;

            const mega_k = if (is_tp)
                (if (is_v6)
                    (if (mega_prof) rk.k.decode_megakernel_v6_tp_prof else rk.k.decode_megakernel_v6_tp)
                else
                    rk.k.decode_megakernel_tp)
            else if (is_v6)
                rk.k.decode_megakernel_v6
            else if (mega_prof)
                rk.k.decode_megakernel_prof
            else
                rk.k.decode_megakernel;

            const scratch_in = megakernel.ScratchBuildInput{
                .x_va = rk.scratch.x.va,
                .s_va = rk.scratch.s.va,
                .s_hat_va = rk.scratch.s_hat.va,
                .hc_u_va = rk.scratch.hc_u.va,
                .hc_u_shard_va = rk.scratch.hc_u_shard.va,
                .hc_out_shard_va = rk.scratch.hc_out_shard.va,
                .hc_inj_va = rk.scratch.hc_inj.va,
                .blk_in_va = rk.scratch.blk_in.va,
                .sub_out_va = rk.scratch.sub_out.va,
                .ple_e_va = rk.scratch.ple_e.va,
                .ple_key_va = rk.scratch.ple_key.va,
                .ple_val_va = rk.scratch.ple_val.va,
                .ple_gated_va = rk.scratch.ple_gated.va,
                .ple_conv_in_va = rk.scratch.ple_conv_in.va,
                .gdn_qkv_va = rk.scratch.gdn_qkv.va,
                .gdn_z_va = rk.scratch.gdn_z.va,
                .gdn_a_va = rk.scratch.gdn_a.va,
                .gdn_b_va = rk.scratch.gdn_b.va,
                .gdn_y_raw_va = rk.scratch.gdn_y_raw.va,
                .gdn_out_va = rk.scratch.gdn_out.va,
                .qsa_q_gate_va = rk.scratch.qsa_q_gate.va,
                .qsa_k_va = rk.scratch.qsa_k.va,
                .qsa_v_va = rk.scratch.qsa_v.va,
                .qsa_q_va = rk.scratch.qsa_q.va,
                .qsa_gate_va = rk.scratch.qsa_gate.va,
                .qsa_idx_qk_va = rk.scratch.qsa_idx_qk.va,
                .qsa_idx_q_va = rk.scratch.qsa_idx_q.va,
                .qsa_scores_va = rk.scratch.qsa_scores.va,
                .qsa_sel_blocks_va = rk.scratch.qsa_sel_blocks.va,
                .qsa_sel_counts_va = rk.scratch.qsa_sel_counts.va,
                .qsa_split_ml_va = rk.scratch.qsa_split_ml.va,
                .qsa_split_acc_va = rk.scratch.qsa_split_acc.va,
                .qsa_attn_out_va = rk.scratch.qsa_attn_out.va,
                .router_ids_va = rk.scratch.rids.va,
                .router_wts_va = rk.scratch.rwts.va,
                .x_i8_va = rk.scratch.x_i8.va,
                .x_sc_va = rk.scratch.x_sc.va,
                .aux_x_i8_0_va = rk.scratch.aux_x_i8_0.va,
                .aux_x_i8_1_va = rk.scratch.aux_x_i8_1.va,
                .aux_x_sc_0_va = rk.scratch.aux_x_sc_0.va,
                .aux_x_sc_1_va = rk.scratch.aux_x_sc_1.va,
                .sh_x_i8_va = rk.scratch.sh_x_i8.va,
                .sh_x_sc_va = rk.scratch.sh_x_sc.va,
                .gu_va = rk.scratch.gu.va,
                .r_out_va = rk.scratch.r_out.va,
                .sh_gu_va = rk.scratch.sh_gu.va,
                .sh_out_va = rk.scratch.sh_out.va,
                .final_h_va = rk.scratch.final_h.va,
                .logits_va = rk.scratch.logits.va,
            };

            const mw = try megakernel.Qwen4MegaWorker.init(
                self.allocator,
                self.device,
                rk.q,
                self.weightsMemKind(),
                mega_k,
                .{
                    .mc = mc,
                    .max_seq_len = self.cfg.max_seq_len,
                    .max_active_seqs = @intCast(max_s),
                    .num_ple_layers = @intCast(self.w.num_ple_layers),
                    .ple_e_stride_bytes = ple_e_stride,
                    .use_async_ple = self.ple_worker.use_async,
                    .ple_stage_buf_vas = ple_stage_vas_r,
                    .ple_ready_sig_vas = ple_sig_vas,
                    .embed_row_i8_va = rk.w.embed_row_i8.va,
                    .embed_row_scale_va = rk.w.embed_row_scale.va,
                    .final_hc_norm_va = rk.w.final_hc_norm.va,
                    .final_hc_down_va = rk.w.final_hc_down.va,
                    .final_hc_up_va = rk.w.final_hc_up.va,
                    .lm_head_descs_va = rk.w.lm_head.descs.va,
                    .layers = layers_in,
                    .slot_layer_states = sls_in,
                    .scratch = scratch_in,
                    .is_v6 = is_v6,
                    .moe_ep = sh.moe_ep,
                    .tp_world = self.tp_world,
                    .tp_rank = @intCast(r),
                    .dev_idx = rk.dev_idx,
                    .p2p_state_va = p2p_va,
                    .vocab_start = sh.vocab_start,
                    .local_vocab_size = sh.vocab_local,
                    .global_vocab_size = mc.vocab_size,
                    .local_intermediate_size = sh.inter_local,
                    .global_intermediate_size = mc.intermediate_size,
                    .local_shared_intermediate_size = sh.sh_inter_local,
                    .local_linear_num_key_heads = sh.h_k_local,
                    .local_linear_num_value_heads = sh.h_v_local,
                    .local_num_attention_heads = sh.h_q_local,
                    .local_num_key_value_heads = sh.h_kv_local,
                    .gdn_q_row_off = sh.gdn_q_row_off,
                    .gdn_k_row_off = sh.gdn_k_row_off,
                    .gdn_v_row_off = sh.gdn_v_row_off,
                    .gdn_z_row_off = sh.gdn_z_row_off,
                    .qsa_q_row_off = sh.qsa_q_row_off,
                    .qsa_kv_row_off = sh.qsa_kv_row_off,
                    .moe_sh_row_off = sh.moe_sh_off,
                    .hc_r_local = sh.hc_r_local,
                    .hc_h_local = sh.hc_h_local,
                    .hc_h_off = sh.hc_h_off,
                },
            );
            if (r == 0) self.mega_worker = mw else self.peer_mega_workers[r - 1] = mw;

            if (self.mtp) |*mt| {
                if (self.cfg.max_chunk >= abi.HIX2_QWEN4_VERIFY_MAX_M) {
                    const rr = &mt.ranks[r];
                    var bank_sls: [abi.HIX2_QWEN4_VERIFY_BANKS][]megakernel.SlotLayerStateInput = undefined;
                    bank_sls[0] = sls_in;
                    var bank_alloced: usize = 1;
                    defer for (1..bank_alloced) |bi| self.allocator.free(bank_sls[bi]);
                    for (1..abi.HIX2_QWEN4_VERIFY_BANKS) |bi| {
                        bank_sls[bi] = try self.allocator.alloc(megakernel.SlotLayerStateInput, max_s * num_layers);
                        bank_alloced += 1;
                        rr.populateVerifyBankLayerStates(rk.slots, rk.w.layers, @intCast(bi), rk.kv_pager, bank_sls[bi]);
                    }
                    const verify_prof = (std.c.getenv("HIX2_MTP_PROF") != null);
                    const split_moe_eligible = blk_sme: {
                        if (!is_v6) break :blk_sme false;
                        for (rk.w.layers) |*lw| {
                            const w13 = lw.moe.w13;
                            const w2 = lw.moe.w2;
                            if (!w13.isV6() or !w2.isV6()) break :blk_sme false;
                            if ((w13.v6_desc0.flags & abi.HIX2_HI2V6_FLAG_SOA) != 0) break :blk_sme false;
                            if ((w2.v6_desc0.flags & abi.HIX2_HI2V6_FLAG_SOA) != 0) break :blk_sme false;
                            inline for (.{ lw.moe.sh_gate, lw.moe.sh_up, lw.moe.sh_down }) |shw| {
                                if (!shw.isV6()) break :blk_sme false;
                                const is_soa = (shw.v6_desc0.flags & abi.HIX2_HI2V6_FLAG_SOA) != 0;
                                if (is_soa and shw.v6_desc0.uniform_cid != 23) break :blk_sme false;
                            }
                        }
                        break :blk_sme true;
                    };
                    const split_env_disabled = (std.c.getenv("HIX2_QWEN4_VERIFY_NO_SPLIT_MOE") != null) or
                        (std.c.getenv("HIX2_QWEN4_NO_GRAPHS") != null);
                    const verify_k = if (is_tp)
                        (if (is_v6)
                            (if (verify_prof and (!split_moe_eligible or split_env_disabled)) rk.k.verify_megakernel_v6_tp_prof else rk.k.verify_megakernel_v6_tp)
                        else
                            rk.k.verify_megakernel_tp)
                    else if (is_v6)
                        rk.k.verify_megakernel_v6
                    else
                        rk.k.verify_megakernel;
                    const vmw = try megakernel.Qwen4VerifyMegaWorker.init(
                        self.allocator,
                        self.device,
                        rk.q,
                        self.weightsMemKind(),
                        verify_k,
                        .{
                            .mc = mc,
                            .max_seq_len = self.cfg.max_seq_len,
                            .max_active_seqs = @intCast(max_s),
                            .num_ple_layers = @intCast(self.w.num_ple_layers),
                            .ple_e_stride_bytes = ple_e_stride,
                            .use_async_ple = self.ple_worker.use_async,
                            .ple_stage_buf_vas = ple_stage_vas_r,
                            .ple_ready_sig_vas = ple_sig_vas,
                            .embed_row_i8_va = rk.w.embed_row_i8.va,
                            .embed_row_scale_va = rk.w.embed_row_scale.va,
                            .final_hc_norm_va = rk.w.final_hc_norm.va,
                            .final_hc_down_va = rk.w.final_hc_down.va,
                            .final_hc_up_va = rk.w.final_hc_up.va,
                            .lm_head_descs_va = rk.w.lm_head.descs.va,
                            .layers = layers_in,
                            .bank_slot_layer_states = bank_sls,
                            .scratch = scratch_in,
                            .verify_final_h_va = rr.verify_final_h.va,
                            .verify_logits_va = rr.verify_logits.va,
                            .is_v6 = is_v6,
                            .moe_ep = sh.moe_ep,
                            .tp_world = self.tp_world,
                            .tp_rank = @intCast(r),
                            .dev_idx = rk.dev_idx,
                            .p2p_state_va = p2p_va,
                            .vocab_start = sh.vocab_start,
                            .local_vocab_size = sh.vocab_local,
                            .global_vocab_size = mc.vocab_size,
                            .local_intermediate_size = sh.inter_local,
                            .global_intermediate_size = mc.intermediate_size,
                            .local_shared_intermediate_size = sh.sh_inter_local,
                            .local_linear_num_key_heads = sh.h_k_local,
                            .local_linear_num_value_heads = sh.h_v_local,
                            .local_num_attention_heads = sh.h_q_local,
                            .local_num_key_value_heads = sh.h_kv_local,
                            .gdn_q_row_off = sh.gdn_q_row_off,
                            .gdn_k_row_off = sh.gdn_k_row_off,
                            .gdn_v_row_off = sh.gdn_v_row_off,
                            .gdn_z_row_off = sh.gdn_z_row_off,
                            .qsa_q_row_off = sh.qsa_q_row_off,
                            .qsa_kv_row_off = sh.qsa_kv_row_off,
                            .moe_sh_row_off = sh.moe_sh_off,
                            .hc_r_local = sh.hc_r_local,
                            .hc_h_local = sh.hc_h_local,
                            .hc_h_off = sh.hc_h_off,
                            .attn_slice_k = if (is_v6) (if (self.tp_world > 1) rk.k.verify_attn_slice_v6_tp else rk.k.verify_attn_slice_v6) else std.mem.zeroes(hal.KernelDesc),
                            .gdn_slice_k = if (is_v6) (if (self.tp_world > 1) rk.k.verify_gdn_slice_v6_tp else rk.k.verify_gdn_slice_v6) else std.mem.zeroes(hal.KernelDesc),
                            .gdn_slice_prof_k = if (is_v6) (if (self.tp_world > 1) rk.k.verify_gdn_slice_v6_tp_prof else rk.k.verify_gdn_slice_v6_prof) else std.mem.zeroes(hal.KernelDesc),
                            .qsa_slice_k = if (is_v6) (if (self.tp_world > 1) rk.k.verify_qsa_slice_v6_tp else rk.k.verify_qsa_slice_v6) else std.mem.zeroes(hal.KernelDesc),
                            .qsa_slice_prof_k = if (is_v6) (if (self.tp_world > 1) rk.k.verify_qsa_slice_v6_tp_prof else rk.k.verify_qsa_slice_v6_prof) else std.mem.zeroes(hal.KernelDesc),
                            .lm_slice_k = if (is_v6) (if (self.tp_world > 1) rk.k.verify_lm_slice_v6_tp else rk.k.verify_lm_slice_v6) else std.mem.zeroes(hal.KernelDesc),
                            .lm_slice_prof_k = if (is_v6) (if (self.tp_world > 1) rk.k.verify_lm_slice_v6_tp_prof else rk.k.verify_lm_slice_v6_prof) else std.mem.zeroes(hal.KernelDesc),
                            .moe_layer_k = if (is_v6) (if (self.tp_world > 1) rk.k.verify_moe_layer_v6_tp else rk.k.verify_moe_layer_v6) else std.mem.zeroes(hal.KernelDesc),
                            .moe_layer_prof_k = if (is_v6) (if (self.tp_world > 1) rk.k.verify_moe_layer_v6_tp_prof else rk.k.verify_moe_layer_v6_prof) else std.mem.zeroes(hal.KernelDesc),
                            .split_moe_eligible = split_moe_eligible,
                        },
                    );
                    if (r == 0) self.verify_mega_worker = vmw else self.peer_verify_mega_workers[r - 1] = vmw;
                    if (r == 0) {
                        std.log.info("qwen4 verify_mega: split_verify={} specialized={} eligible={} layers={d} gdn_ctas={d} qsa_ctas={d} lm_ctas={d} moe_ctas={d}", .{
                            vmw.split_graph != null,
                            vmw.specialized,
                            split_moe_eligible,
                            rk.w.layers.len,
                            if (vmw.specialized) vmw.gdn_ctas else vmw.mega_ctas,
                            if (vmw.specialized) vmw.qsa_ctas else vmw.mega_ctas,
                            if (vmw.specialized) vmw.lm_ctas else vmw.mega_ctas,
                            vmw.moe_ctas,
                        });
                    }
                }
            }
        }
    }

    pub fn deinitMegaWorkers(self: *Qwen4Engine, gpu_idle: bool) void {
        if (self.mega_worker) |*mw| {
            mw.deinit(gpu_idle);
            self.mega_worker = null;
        }
        for (&self.peer_mega_workers) |*pmw| {
            if (pmw.*) |*mw| {
                mw.deinit(gpu_idle);
                pmw.* = null;
            }
        }
        if (self.verify_mega_worker) |*vmw| {
            vmw.deinit(gpu_idle);
            self.verify_mega_worker = null;
        }
        for (&self.peer_verify_mega_workers) |*pvmw| {
            if (pvmw.*) |*vmw| {
                vmw.deinit(gpu_idle);
                pvmw.* = null;
            }
        }
    }

    pub fn weightsMemKind(self: *const Qwen4Engine) hal.MemKind {
        return if (self.state_arena.buf.kind == .host_vram_bar) .host_vram_bar else .device_cached;
    }

    pub fn stopMegaWorker(self: *Qwen4Engine) void {
        if (self.mega_worker) |*mw| {
            mw.stopWorker();
        }
        for (&self.peer_mega_workers) |*pmw| {
            if (pmw.*) |*mw| mw.stopWorker();
        }
    }

    pub fn stopVerifyMegaWorker(self: *Qwen4Engine) void {
        if (self.verify_mega_worker) |*vmw| {
            vmw.stopWorker();
        }
        for (&self.peer_verify_mega_workers) |*pvmw| {
            if (pvmw.*) |*vmw| vmw.stopWorker();
        }
    }

    fn freeSwappedState(self: *Qwen4Engine, sw: *weights.Qwen4SwappedState) void {
        if (self.kv_offload) |*kvo| {
            kvo.freeSwappedSeq(self.allocator, &sw.swapped_kv);
        }
        sw.snap.deinit(self.allocator);
        for (self.peer_ranks, 0..) |*pr, pi| {
            if (pi < sw.peer_swapped_kv.len) {
                if (pr.kv_offload) |*kvo| {
                    kvo.freeSwappedSeq(self.allocator, &sw.peer_swapped_kv[pi]);
                }
            }
            if (pi < sw.peer_snaps.len) {
                sw.peer_snaps[pi].deinit(self.allocator);
            }
        }
        if (sw.peer_swapped_kv.len > 0) self.allocator.free(sw.peer_swapped_kv);
        if (sw.peer_snaps.len > 0) self.allocator.free(sw.peer_snaps);
        if (sw.mrope_pos.len > 0) self.allocator.free(sw.mrope_pos);
        if (sw.vis_emb.len > 0) self.allocator.free(sw.vis_emb);
        if (sw.vis_dst_pos.len > 0) self.allocator.free(sw.vis_dst_pos);
        sw.history.deinit(self.allocator);
        sw.* = .{};
    }

    pub fn jpegAvailable(self: *const Qwen4Engine) bool {
        return if (self.vcn_ctx) |*vc| vc.probe.hasHardwareJpeg() else false;
    }

    pub fn attachVcn(self: *Qwen4Engine, drm_render_minor: u32) !void {
        if (self.vcn_ctx != null) return;
        self.vcn_ctx = try vcn.VcnContext.openForRenderMinor(self.allocator, drm_render_minor);
        self.vcn_pool = try vcn_pool_mod.VcnVisionPool.init(self.device, 0);
    }

    pub fn attachSyntheticVision(
        self: *Qwen4Engine,
        io: std.Io,
        hsaco_dir: []const u8,
        mem_kind: hal.MemKind,
        cfg: vision_mod.Qwen4VisionConfig,
        max_patches: u32,
    ) !void {
        if (self.vision) |*v| v.deinit();
        self.vision = try vision_mod.Qwen4Vision.initSynthetic(
            self.allocator,
            io,
            self.device,
            0,
            mem_kind,
            self.q,
            self.sig,
            hsaco_dir,
            cfg,
            max_patches,
        );
    }

    pub fn clearRadixCache(self: *Qwen4Engine) void {
        self.drainInflightPrefill() catch {};
        for (0..self.tp_world) |r| {
            const rk = self.rankAt(r);
            if (rk.kv_offload.*) |*kvo| kvo.drainAll() catch {};
            if (rk.radix.*) |*rt| {
                if (rk.kv_pager.*) |*kp| {
                    const st: ?*KvOffloadMod.KvOffloadStore = if (rk.kv_offload.*) |*kvo| kvo else null;
                    _ = rt.clearAllWithOffload(kp, st);
                }
            }
        }
        for (self.snaps, 0..) |*ss, si| {
            if (ss.used) {
                ss.snap.deinit(self.allocator);
                for (self.peer_ranks) |*pr| {
                    pr.snaps[si].deinit(self.allocator);
                }
                ss.used = false;
                ss.in_vram = false;
                ss.last_used_seq = 0;
                ss.comp_bytes = 0;
            }
        }
    }

    pub fn deinit(self: *Qwen4Engine) void {
        self.stopMegaWorker();
        self.stopVerifyMegaWorker();
        self.drainInflightPrefill() catch {};
        self.ple_worker.stopAndJoin();
        var gpu_idle = true;
        for (0..self.tp_world) |r| {
            const rk = self.rankAt(r);
            self.device.submitBarrier(rk.q, &.{}, rk.drain_sig) catch {
                gpu_idle = false;
            };
        }
        self.deinitMegaWorkers(gpu_idle);
        if (gpu_idle) {
            for (0..self.tp_world) |r| {
                const rk = self.rankAt(r);
                self.device.waitSignal(rk.q, rk.drain_sig, 5_000_000_000) catch {
                    gpu_idle = false;
                };
            }
        }
        for (0..self.tp_world) |r| {
            const rk = self.rankAt(r);
            if (rk.kv_offload.*) |*kvo| kvo.drainAll() catch {};
        }

        self.clearRadixCache();
        for (0..self.tp_world) |r| {
            const rk = self.rankAt(r);
            if (rk.radix.*) |*rt| rt.deinit();
        }
        self.allocator.free(self.snaps);
        for (self.peer_ranks) |*pr| {
            for (pr.snaps) |*ps| ps.deinit(self.allocator);
            self.allocator.free(pr.snaps);
        }

        for (self.waiting.items) |*wr| {
            if (wr.swapped) |*sw| self.freeSwappedState(sw);
            wr.freeVisionHostState(self.allocator);
            self.allocator.free(wr.prompt_tokens);
        }
        self.waiting.deinit(self.allocator);
        self.deltas.deinit(self.allocator);
        for (0..self.tp_world) |r| {
            const rk = self.rankAt(r);
            for (rk.slots) |*sl| {
                sl.freeVisionHostState(self.allocator);
                sl.history.deinit(self.allocator);
                self.allocator.free(sl.ple_conv_state);
                self.allocator.free(sl.gdn_conv_state);
                self.allocator.free(sl.gdn_rec_state);
                self.allocator.free(sl.qsa_idx_k_ring);
                self.allocator.free(sl.qsa_idx_k_comp);
            }
            self.allocator.free(rk.slots);
        }
        self.ple_worker.freeGpuAndDestroy(self.device, gpu_idle);
        self.allocator.free(self.host_ngram_rids);
        if (self.host_ngram_f16.len > 0) self.allocator.free(self.host_ngram_f16);
        self.allocator.free(self.host_rids);
        self.allocator.free(self.host_pred_rids);
        self.allocator.free(self.host_uniq_eids);
        self.allocator.free(self.host_batch_toks);
        self.allocator.free(self.host_batch_out_toks);
        self.allocator.free(self.batch_tok_offs);
        self.allocator.free(self.batch_sample_idx);
        self.allocator.free(self.batch_ple_slices);
        self.allocator.free(self.batch_items);
        self.allocator.free(self.batch_cands);
        self.allocator.free(self.disk_ple_jobs);
        if (self.host_tp_logits.len > 0) self.allocator.free(self.host_tp_logits);
        if (self.disk_ple_reader) |*dr| dr.deinit();
        if (self.owns_tp_group) {
            if (self.tp_group) |*tg| tg.deinit();
            self.tp_group = null;
        }
        for (self.peer_ranks) |*pr| {
            if (pr.kv_offload) |*kvo| {
                kvo.deinit();
                pr.kv_offload = null;
            }
            if (pr.qsa_kvstream) |*qs| {
                qs.deinit();
                pr.qsa_kvstream = null;
            }
            if (pr.owns_kv_q_copy) {
                if (pr.kv_q_copy) |kc| self.device.destroyQueue(kc);
            }
            if (pr.kv_pager) |*kp| kp.deinit();
            if (gpu_idle) {
                pr.graph_cache.deinit();
                if (pr.tp_logits_stage) |b| self.device.freeMem(b);
                if (pr.vram_snap) |*vs| vs.deinit(self.device);
                self.device.freeMem(pr.zero_descs_buf);
                pr.scratch_arena.deinit(self.device);
                pr.state_arena.deinit(self.device);
                pr.w.deinit();
                self.device.freeSignal(pr.dev_idx, pr.drain_sig);
                self.device.freeSignal(pr.dev_idx, pr.sig);
                self.device.destroyQueue(pr.q);
            }
        }
        if (self.peer_ranks.len > 0) self.allocator.free(self.peer_ranks);

        if (self.kv_offload) |*kvo| {
            kvo.deinit();
            self.kv_offload = null;
        }
        if (self.qsa_kvstream) |*qs| {
            qs.deinit();
            self.qsa_kvstream = null;
        }
        if (self.owns_kv_q_copy) {
            if (self.kv_q_copy) |kc| self.device.destroyQueue(kc);
        }
        if (self.kv_pager) |*kp| kp.deinit();
        if (self.qsa_ws) |*ws| {
            ws.deinit(self.allocator, self.device);
            self.qsa_ws = null;
        }
        if (gpu_idle) {
            if (self.dflash2) |*df| {
                df.deinit(self.device);
                self.dflash2 = null;
            }
            if (self.mtp) |*mt| {
                mt.deinit(self.device);
                self.mtp = null;
            }
            if (self.vcn_pool) |*vp| vp.deinit(if (self.vcn_ctx) |*vc| vc else null, null);
            if (self.vcn_ctx) |*vc| vc.deinit();
            if (self.vision) |*v| v.deinit();
            self.graph_cache.deinit();
            if (self.tp_logits_stage) |b| self.device.freeMem(b);
            if (self.vram_snap) |*vs| vs.deinit(self.device);
            for (&self.step_io_bufs) |*ob| {
                if (ob.*) |b| {
                    self.device.freeMem(b);
                    ob.* = null;
                }
            }
            if (self.chunk_sigs_inited) {
                for (0..self.tp_world) |r| {
                    self.device.freeSignal(@intCast(r), self.chunk_sigs[r][0]);
                    self.device.freeSignal(@intCast(r), self.chunk_sigs[r][1]);
                }
                self.chunk_sigs_inited = false;
            }
            self.device.freeMem(self.zero_descs_buf);
            self.scratch_arena.deinit(self.device);
            self.state_arena.deinit(self.device);
            self.w.deinit();
            if (self.mapped_pack) |mp| {
                hix2pack.Hix2PackStream.munmapReadOnly(mp);
                self.mapped_pack = null;
            }
            self.device.freeSignal(0, self.drain_sig);
        } else {
            std.debug.print("[ERROR] Qwen4Engine.deinit: GPU queue failed to drain; retaining VRAM arenas to avoid UAF\n", .{});
        }
        if (self.prof) |p| {
            if (self.kv_offload) |*kvo| p.mem.disk_spill_bytes = kvo.stats.bytes_disk_write;
            p.printSummaryDebug();
            p.deinit(gpu_idle);
            self.prof = null;
        }
        self.allocator.destroy(self);
    }

    pub fn setEosTokens(self: *Qwen4Engine, ids: []const u32) void {
        self.eos.set(ids);
    }

    pub fn zeroSlotState(self: *Qwen4Engine, sl: *const types.Qwen4SeqSlot) !void {
        self.stopMegaWorker();
        self.stopVerifyMegaWorker();
        self.freeSequenceAllRanks(sl.slot_idx);
        for (0..self.tp_world) |r| {
            try self.zeroRankSlotState(self.rankAt(r), sl.slot_idx);
        }
    }

    fn zeroRankSlotState(self: *Qwen4Engine, rk: weights.Qwen4RankView, slot_idx: usize) !void {
        const r_sl = &rk.slots[slot_idx];
        const base_idx = r_sl.slot_idx * self.zero_descs_per_slot;
        const descs: [*]abi.Hix2BatchCopyDesc = @ptrCast(@alignCast(rk.zero_descs_buf.host_ptr.?));
        var n_descs: usize = 0;
        const groups = [_][]const arena_mod.VramSlice{
            r_sl.ple_conv_state,
            r_sl.gdn_conv_state,
            r_sl.gdn_rec_state,
            r_sl.qsa_idx_k_ring,
        };
        for (groups) |arr| {
            for (arr) |s| {
                descs[base_idx + n_descs] = .{
                    .src_va = 0,
                    .dst_va = s.va,
                    .count_u32 = @intCast(s.size / 4),
                    .pad = 0,
                };
                n_descs += 1;
            }
        }
        if (n_descs == 0) return;
        const args = abi.Hix2BatchCopyArgs{
            .descs_va = rk.zero_descs_buf.va + base_idx * @sizeOf(abi.Hix2BatchCopyDesc),
            .num_descs = @intCast(n_descs),
            .pad = 0,
        };
        try self.device.submitKernelEx(rk.q, rk.k.batch_copy_u32, .{ @intCast(n_descs), 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&args), null, types.q_sys);
    }

    pub fn effectiveIndexerBudget(self: *const Qwen4Engine) u32 {
        if (self.cfg.qsa_ws_indexer_budget_override > 0) {
            return @min(self.cfg.qsa_ws_indexer_budget_override, self.w.mc.indexer_budget);
        }
        return self.w.mc.indexer_budget;
    }

    pub fn syncComputeQueue(self: *Qwen4Engine) !void {
        try self.drainInflightPrefill();
        for (0..self.tp_world) |r| {
            const rk = self.rankAt(r);
            try self.device.submitBarrier(rk.q, &.{}, rk.sig);
        }
        for (0..self.tp_world) |r| {
            const rk = self.rankAt(r);
            try self.device.waitSignal(rk.q, rk.sig, 10_000_000_000);
        }
    }

    pub fn forwardBatch(
        self: *Qwen4Engine,
        items: []const types.BatchSeqItem,
        out_tokens: []u32,
    ) !void {
        return forward.forwardBatch(self, items, out_tokens);
    }

    pub fn forwardChunk(
        self: *Qwen4Engine,
        sl: *const types.Qwen4SeqSlot,
        tokens: []const u32,
        pos_start: u32,
        do_sample: bool,
        sampling: api.SamplingParams,
    ) !u32 {
        var out_tok: [1]u32 = .{0};
        const item = [_]types.BatchSeqItem{.{
            .sl = sl,
            .tokens = tokens,
            .pos_start = pos_start,
            .do_sample = do_sample,
            .sampling = sampling,
        }};
        try forward.forwardBatch(self, &item, &out_tok);
        return out_tok[0];
    }

    pub fn enqueue(
        self: *Qwen4Engine,
        prompt_tokens: []const u32,
        images: []mm.DecodedImage,
        sampling: api.SamplingParams,
        eos_token_id: ?u32,
    ) !u64 {
        if (prompt_tokens.len == 0 or prompt_tokens.len >= self.cfg.max_seq_len) return error.InvalidPromptLength;

        var vis_emb: []u16 = &.{};
        var vis_dst_pos: []u32 = &.{};
        var mrope_pos: []u32 = &.{};
        var rope_delta: i32 = 0;
        errdefer {
            if (vis_emb.len > 0) self.allocator.free(vis_emb);
            if (vis_dst_pos.len > 0) self.allocator.free(vis_dst_pos);
            if (mrope_pos.len > 0) self.allocator.free(mrope_pos);
        }

        var prompt_copy = try self.allocator.dupe(u32, prompt_tokens);
        errdefer self.allocator.free(prompt_copy);

        if (images.len > 0) {
            const vis = if (self.vision) |*v| v else return error.VisionNotSupportedYet;
            const img_tok_id: u32 = self.w.mc.image_token_id orelse 248_056;
            const H_out: usize = vis.cfg.out_hidden_size;
            if (H_out != self.w.mc.hidden_size) return error.ShapeMismatch;

            const Run = struct { start: usize, len: usize };
            var runs = std.ArrayList(Run).empty;
            defer runs.deinit(self.allocator);
            var ti: usize = 0;
            while (ti < prompt_copy.len) {
                if (prompt_copy[ti] != img_tok_id) {
                    ti += 1;
                    continue;
                }
                var tj = ti;
                while (tj < prompt_copy.len and prompt_copy[tj] == img_tok_id) tj += 1;
                try runs.append(self.allocator, .{ .start = ti, .len = tj - ti });
                ti = tj;
            }

            const ImgMeta = struct {
                grid: @import("../lfm3/image_prep.zig").Size,
                n_tok: usize,
                grid_h_merged: u32,
                grid_w_merged: u32,
            };
            const metas = try self.allocator.alloc(ImgMeta, images.len);
            defer self.allocator.free(metas);
            const grids = try self.allocator.alloc(vision_mod.ImageGrid, images.len);
            defer self.allocator.free(grids);

            var total_vis_tok: usize = 0;
            for (images, 0..) |im, k| {
                const g = try vis.cfg.smartResize(im.width, im.height);
                const gp_h = g.h / vis.cfg.patch_size;
                const gp_w = g.w / vis.cfg.patch_size;
                const gm_h = gp_h / vis.cfg.spatial_merge_size;
                const gm_w = gp_w / vis.cfg.spatial_merge_size;
                const n_tok: usize = @as(usize, gm_h) * gm_w;
                if (n_tok == 0) return error.ImageTokenCountMismatch;
                metas[k] = .{ .grid = g, .n_tok = n_tok, .grid_h_merged = gm_h, .grid_w_merged = gm_w };
                grids[k] = .{ .grid_h_merged = gm_h, .grid_w_merged = gm_w };
                total_vis_tok += n_tok;
            }

            // Synthetic test servers without a tokenizer emit raw prompt bytes without <|content_image|> expansion.
            if (!self.w.is_real_weights and runs.items.len == 0) {
                const expanded = try self.allocator.alloc(u32, total_vis_tok + prompt_copy.len);
                var off: usize = 0;
                for (metas) |mt| {
                    try runs.append(self.allocator, .{ .start = off, .len = mt.n_tok });
                    @memset(expanded[off .. off + mt.n_tok], img_tok_id);
                    off += mt.n_tok;
                }
                @memcpy(expanded[off..], prompt_copy);
                self.allocator.free(prompt_copy);
                prompt_copy = expanded;
            }

            if (runs.items.len != images.len) return error.ImageCountMismatch;
            for (metas, 0..) |mt, k| {
                if (mt.n_tok != runs.items[k].len) return error.ImageTokenCountMismatch;
            }
            if (prompt_copy.len >= self.cfg.max_seq_len) return error.InvalidPromptLength;

            vis_emb = try self.allocator.alloc(u16, total_vis_tok * H_out);
            vis_dst_pos = try self.allocator.alloc(u32, total_vis_tok);

            var mplan = try vision_mod.buildMropePositions(self.allocator, prompt_copy, img_tok_id, grids);
            errdefer mplan.deinit();

            var out_off: usize = 0;
            for (images, 0..) |im, k| {
                const mt = metas[k];
                const slot_id: usize = k & 1;
                if (im.rgb.len > 0) {
                    _ = try vis.encodeImage(.{ .rgb_u8 = im.rgb }, im.width, im.height, mt.grid);
                } else if (im.jpeg_bytes) |jb| {
                    if (self.jpegAvailable() and self.vcn_pool != null) {
                        const pool = &(self.vcn_pool.?);
                        const vctx = &(self.vcn_ctx.?);
                        const job = try pool.submitJpeg(vctx, self.q, slot_id, jb);
                        const frame = try pool.finishJpeg(vctx, job);
                        _ = try vis.encodeImage(.{ .nv12_va = .{
                            .y = frame.y_va,
                            .uv = frame.uv_va,
                            .y_pitch = frame.y_pitch,
                            .uv_pitch = frame.uv_pitch,
                            .is_gray = frame.is_gray,
                        } }, frame.width, frame.height, mt.grid);
                        try pool.markSlotGpuBusy(self.q, slot_id);
                    } else {
                        var dec = try mm.decodeBaselineJpegRgb(self.allocator, jb);
                        defer dec.deinit();
                        _ = try vis.encodeImage(.{ .rgb_u8 = dec.rgb }, dec.width, dec.height, mt.grid);
                    }
                } else {
                    return error.UnsupportedImageFormat;
                }
                const dst_slice = vis_emb[out_off * H_out ..][0 .. mt.n_tok * H_out];
                try self.device.copyD2H(std.mem.sliceAsBytes(dst_slice), vis.arena.buf, vis.out_slice.offset);
                for (0..mt.n_tok) |vi| {
                    vis_dst_pos[out_off + vi] = @intCast(runs.items[k].start + vi);
                }
                out_off += mt.n_tok;
            }
            mrope_pos = mplan.pos_triples;
            rope_delta = mplan.rope_delta;
            mplan.pos_triples = &.{};
        }

        const req_id = self.next_req_id;
        self.next_req_id += 1;
        try self.waiting.append(self.allocator, .{
            .req_id = req_id,
            .prompt_tokens = prompt_copy,
            .vis_emb = vis_emb,
            .vis_dst_pos = vis_dst_pos,
            .mrope_pos = mrope_pos,
            .rope_delta = rope_delta,
            .sampling = sampling,
            .eos_token_id = eos_token_id,
        });
        for (images) |*im| im.deinit();
        prof_mod.usdtProbe2("hix2", "req_enqueue", req_id, prompt_copy.len);
        if (self.prof) |p| p.onEnqueue(req_id, prompt_copy.len);
        return req_id;
    }

    fn activeSlotCount(self: *const Qwen4Engine) usize {
        var n: usize = 0;
        for (self.slots) |sl| {
            if (sl.in_use) n += 1;
        }
        return n;
    }

    fn freeSequenceAllRanks(self: *Qwen4Engine, slot_idx: usize) void {
        self.slots[slot_idx].freeVisionHostState(self.allocator);
        if (self.dflash2) |*df| df.resetSlot(slot_idx);
        if (self.mtp) |*mt| mt.resetSlot(slot_idx);
        if (self.qsa_ws) |*ws| _ = ws.pool.releaseSeq(@intCast(slot_idx));
        for (0..self.tp_world) |r| {
            const rk = self.rankAt(r);
            if (rk.kv_pager.*) |*kp| kp.freeSequence(slot_idx);
            if (rk.qsa_kvstream.*) |*qs| qs.onFreeSlot(slot_idx);
        }
    }

    pub fn truncateSequenceAllRanks(self: *Qwen4Engine, slot_idx: usize, pos: usize) void {
        for (0..self.tp_world) |r| {
            const rk = self.rankAt(r);
            if (rk.kv_pager.*) |*kp| kp.truncateSequence(slot_idx, pos);
        }
    }

    pub fn ensureRangeAllRanks(self: *Qwen4Engine, slot_idx: usize, pos: usize, len: usize) !void {
        for (0..self.tp_world) |r| {
            const rk = self.rankAt(r);
            if (rk.kv_pager.*) |*kp| try kp.ensureRangeAllLayers(slot_idx, pos, len);
        }
    }

    fn effectiveSnapCap(self: *const Qwen4Engine) usize {
        var cap = self.snaps.len;
        if (self.vram_snap) |*vs| cap = @min(cap, vs.num_slots);
        for (self.peer_ranks) |*pr| {
            if (pr.vram_snap) |*pvs| cap = @min(cap, pvs.num_slots);
        }
        return cap;
    }

    fn effectiveMaxCompBytes(self: *const Qwen4Engine) usize {
        var cap: usize = std.math.maxInt(usize);
        if (self.vram_snap) |*vs| cap = @min(cap, vs.max_comp_bytes);
        for (self.peer_ranks) |*pr| {
            if (pr.vram_snap) |*pvs| cap = @min(cap, pvs.max_comp_bytes);
        }
        return cap;
    }

    fn allRanksHaveVramSnap(self: *const Qwen4Engine) bool {
        if (self.vram_snap == null) return false;
        for (self.peer_ranks) |*pr| {
            if (pr.vram_snap == null) return false;
        }
        return true;
    }

    fn freeSnapSlot(self: *Qwen4Engine, ss_idx: u32) void {
        const idx: usize = @intCast(ss_idx);
        if (idx >= self.snaps.len) return;
        if (self.snaps[idx].used) {
            self.snaps[idx].snap.deinit(self.allocator);
            for (self.peer_ranks) |*pr| {
                pr.snaps[idx].deinit(self.allocator);
            }
            self.snaps[idx].used = false;
            self.snaps[idx].in_vram = false;
            self.snaps[idx].last_used_seq = 0;
            self.snaps[idx].comp_bytes = 0;
        }
    }

    fn allocOrRecycleSnapSlot(self: *Qwen4Engine) ?u32 {
        const cap = self.effectiveSnapCap();
        for (self.snaps[0..cap], 0..) |*ss, i| {
            if (!ss.used) return @intCast(i);
        }
        var lru_idx: usize = 0;
        var min_seq: u64 = std.math.maxInt(u64);
        for (self.snaps[0..cap], 0..) |*ss, i| {
            if (ss.used and ss.last_used_seq < min_seq) {
                min_seq = ss.last_used_seq;
                lru_idx = i;
            }
        }
        if (min_seq == std.math.maxInt(u64)) return null;
        for (0..self.tp_world) |r| {
            const rk = self.rankAt(r);
            if (rk.radix.*) |*rt| rt.detachSnapshotSlot(@intCast(lru_idx));
        }
        self.freeSnapSlot(@intCast(lru_idx));
        return @intCast(lru_idx);
    }

    fn evictRadixLru(self: *Qwen4Engine, min_blocks_needed: usize) usize {
        if (min_blocks_needed == 0) return 0;
        const rt0 = if (self.radix) |*r| r else return 0;
        const kp0 = if (self.kv_pager) |*k| k else return 0;
        var demoted: usize = 0;
        if (self.kv_offload) |*kvo| {
            demoted = rt0.demoteLruToOffload(kp0, kvo, min_blocks_needed) catch 0;
            if (demoted > 0) self.total_kv_offload_demotions += demoted;
        }
        for (self.peer_ranks) |*pr| {
            if (pr.kv_offload) |*kvo_r| {
                if (pr.radix) |*rt_r| {
                    if (pr.kv_pager) |*kp_r| {
                        _ = rt_r.demoteLruToOffload(kp_r, kvo_r, min_blocks_needed) catch 0;
                    }
                }
            }
        }
        const rem_needed = min_blocks_needed -| demoted;
        if (rem_needed == 0) return demoted;

        var rel_snaps = std.ArrayList(u32).empty;
        defer rel_snaps.deinit(self.allocator);
        const st_opt0: ?*KvOffloadMod.KvOffloadStore = if (self.kv_offload) |*kvo| kvo else null;
        const target_free = kp0.freeBlocksRemaining(0) + rem_needed;
        var freed_blocks = rt0.evictLruWithSnapsEx(kp0, st_opt0, rem_needed, &rel_snaps, self.allocator, false);
        while (kp0.freeBlocksRemaining(0) < target_free) {
            const extra = rt0.evictLruWithSnapsEx(kp0, st_opt0, 1, &rel_snaps, self.allocator, true);
            if (extra == 0) break;
            freed_blocks += extra;
        }
        if (freed_blocks > 0) {
            for (self.peer_ranks) |*pr| {
                if (pr.radix) |*rt_r| {
                    if (pr.kv_pager) |*kp_r| {
                        const st_r: ?*KvOffloadMod.KvOffloadStore = if (pr.kv_offload) |*kvo_r| kvo_r else null;
                        var peer_snaps = std.ArrayList(u32).empty;
                        defer peer_snaps.deinit(self.allocator);
                        const t_free_r = kp_r.freeBlocksRemaining(0) + rem_needed;
                        _ = rt_r.evictLruWithSnapsEx(kp_r, st_r, rem_needed, &peer_snaps, self.allocator, false);
                        while (kp_r.freeBlocksRemaining(0) < t_free_r) {
                            const ex_r = rt_r.evictLruWithSnapsEx(kp_r, st_r, 1, &peer_snaps, self.allocator, true);
                            if (ex_r == 0) break;
                        }
                    }
                }
            }
            for (rel_snaps.items) |ss_idx| self.freeSnapSlot(ss_idx);
            self.total_radix_evictions += freed_blocks;
        }
        return demoted + freed_blocks;
    }

    fn preemptSlot(self: *Qwen4Engine, slot_idx: usize) !void {
        var sl = &self.slots[slot_idx];
        if (!sl.in_use) return;

        const num_blocks: usize = if (sl.processed_pos > 0)
            (sl.processed_pos + RadixMod.BLOCK_SIZE - 1) / RadixMod.BLOCK_SIZE
        else
            0;

        var can_live_swap = (self.kv_offload != null and self.kv_pager != null and self.radix != null and sl.processed_pos > 0 and num_blocks > 0);
        if (can_live_swap) {
            for (0..self.tp_world) |r| {
                const rk = self.rankAt(r);
                if (rk.kv_offload.* == null or rk.kv_pager.* == null or rk.radix.* == null) {
                    can_live_swap = false;
                    break;
                }
                const kvo = &(rk.kv_offload.*.?);
                kvo.pollCompletions();
                if (kvo.freeRamSlots() + kvo.freeDiskSlots() < num_blocks) {
                    can_live_swap = false;
                    break;
                }
            }
        }

        if (can_live_swap) {
            try self.syncComputeQueue();
            const kp = &(self.kv_pager.?);
            const rt = &(self.radix.?);
            const kvo = &(self.kv_offload.?);

            var snap = try weights.Qwen4PrefixSnapshot.saveFromArenaSlot(
                self.allocator,
                self.device,
                &self.w.mc,
                &self.state_arena,
                sl,
                sl.processed_pos,
            );
            errdefer snap.deinit(self.allocator);

            var swapped_kv = try kvo.offloadSeqToRam(self.allocator, kp, rt.trackedLayers(), sl.slot_idx, num_blocks);
            errdefer kvo.freeSwappedSeq(self.allocator, &swapped_kv);

            var peer_swapped: []KvOffloadMod.SwappedSeq = &.{};
            var peer_snaps: []weights.Qwen4PrefixSnapshot = &.{};
            var peer_snaps_n: usize = 0;
            var peer_kv_n: usize = 0;
            if (self.peer_ranks.len > 0) {
                peer_snaps = try self.allocator.alloc(weights.Qwen4PrefixSnapshot, self.peer_ranks.len);
                errdefer {
                    for (peer_snaps[0..peer_snaps_n]) |*ps| ps.deinit(self.allocator);
                    self.allocator.free(peer_snaps);
                }
                peer_swapped = try self.allocator.alloc(KvOffloadMod.SwappedSeq, self.peer_ranks.len);
                errdefer {
                    for (peer_swapped[0..peer_kv_n], 0..) |*psk, pi| {
                        self.peer_ranks[pi].kv_offload.?.freeSwappedSeq(self.allocator, psk);
                    }
                    self.allocator.free(peer_swapped);
                }
                for (self.peer_ranks, 0..) |*pr, pi| {
                    peer_snaps[pi] = try weights.Qwen4PrefixSnapshot.saveFromArenaSlot(
                        self.allocator,
                        self.device,
                        &pr.w.mc,
                        &pr.state_arena,
                        &pr.slots[sl.slot_idx],
                        sl.processed_pos,
                    );
                    peer_snaps_n = pi + 1;
                    peer_swapped[pi] = try pr.kv_offload.?.offloadSeqToRam(
                        self.allocator,
                        &(pr.kv_pager.?),
                        pr.radix.?.trackedLayers(),
                        sl.slot_idx,
                        num_blocks,
                    );
                    peer_kv_n = pi + 1;
                }
            }

            const empty_prompt = try self.allocator.alloc(u32, 0);
            errdefer self.allocator.free(empty_prompt);

            var sw = weights.Qwen4SwappedState{
                .num_blocks = num_blocks,
                .prompt_len = sl.prompt_len,
                .processed_pos = sl.processed_pos,
                .generated_count = sl.generated_count,
                .cached_prefix_len = sl.cached_prefix_len,
                .cached_prompt_tokens = sl.cached_prompt_tokens,
                .rope_delta = sl.rope_delta,
                .mrope_pos = sl.mrope_pos,
                .vis_emb = sl.vis_emb,
                .vis_dst_pos = sl.vis_dst_pos,
                .history = sl.history,
                .swapped_kv = swapped_kv,
                .snap = snap,
                .peer_swapped_kv = peer_swapped,
                .peer_snaps = peer_snaps,
            };
            sl.history = .empty;
            sl.mrope_pos = &.{};
            sl.vis_emb = &.{};
            sl.vis_dst_pos = &.{};
            sl.rope_delta = 0;
            errdefer {
                sl.history = sw.history;
                sl.mrope_pos = sw.mrope_pos;
                sl.vis_emb = sw.vis_emb;
                sl.vis_dst_pos = sw.vis_dst_pos;
                sl.rope_delta = sw.rope_delta;
                sw.history = .empty;
                sw.mrope_pos = &.{};
                sw.vis_emb = &.{};
                sw.vis_dst_pos = &.{};
                sw.rope_delta = 0;
            }

            try self.waiting.insert(self.allocator, 0, .{
                .req_id = sl.req_id,
                .prompt_tokens = empty_prompt,
                .sampling = sl.sampling,
                .eos_token_id = sl.eos_token_id,
                .swapped = sw,
            });
        if (self.prof) |p| p.onPreempt(sl.req_id);
        sl.in_use = false;
            sl.req_id = 0;
            sl.prompt_len = 0;
            sl.processed_pos = 0;
            sl.generated_count = 0;
            sl.cached_prefix_len = 0;
            self.total_preemptions += 1;
            self.total_seq_swaps_out += 1;
            return;
        }

        const combined = try self.allocator.dupe(u32, sl.history.items);
        errdefer self.allocator.free(combined);

        var next_samp = sl.sampling;
        if (sl.generated_count < next_samp.max_tokens) {
            next_samp.max_tokens -= sl.generated_count;
        } else {
            next_samp.max_tokens = 1;
        }

        try self.waiting.insert(self.allocator, 0, .{
            .req_id = sl.req_id,
            .prompt_tokens = combined,
            .vis_emb = sl.vis_emb,
            .vis_dst_pos = sl.vis_dst_pos,
            .mrope_pos = sl.mrope_pos,
            .rope_delta = sl.rope_delta,
            .sampling = next_samp,
            .eos_token_id = sl.eos_token_id,
            .preserved_cached_prompt_tokens = sl.cached_prompt_tokens,
        });
        sl.vis_emb = &.{};
        sl.vis_dst_pos = &.{};
        sl.mrope_pos = &.{};
        sl.rope_delta = 0;
        self.freeSequenceAllRanks(sl.slot_idx);
        sl.history.clearRetainingCapacity();
        if (self.prof) |p| p.onPreempt(sl.req_id);
        sl.in_use = false;
        sl.req_id = 0;
        sl.prompt_len = 0;
        sl.processed_pos = 0;
        sl.generated_count = 0;
        sl.cached_prefix_len = 0;
        sl.cached_prompt_tokens = 0;
        self.total_preemptions += 1;
    }

    pub fn ensureKvBudgetForSlot(self: *Qwen4Engine, min_free_blocks: usize, exclude_slot: ?usize) !bool {
        const kp = if (self.kv_pager) |*k| k else return true;
        if (min_free_blocks == 0) return true;
        var free_now = kp.freeBlocksRemaining(0);
        if (free_now >= min_free_blocks) return true;

        _ = self.evictRadixLru(min_free_blocks - free_now);
        free_now = kp.freeBlocksRemaining(0);
        if (free_now >= min_free_blocks) return true;

        while (free_now < min_free_blocks) {
            var victim: ?usize = null;
            var i: usize = self.slots.len;
            while (i > 0) {
                i -= 1;
                if (exclude_slot != null and exclude_slot.? == i) continue;
                const sl = &self.slots[i];
                if (!sl.in_use) continue;
                if (sl.processed_pos >= sl.prompt_len) {
                    victim = i;
                    break;
                }
                if (victim == null) victim = i;
            }
            const v_idx = victim orelse return false;
            try self.preemptSlot(v_idx);
            _ = self.evictRadixLru(min_free_blocks -| kp.freeBlocksRemaining(0));
            free_now = kp.freeBlocksRemaining(0);
        }
        return true;
    }

    fn nextPrefillCheckpoint(self: *const Qwen4Engine, sl: *const types.Qwen4SeqSlot, is_mixed: bool) ?usize {
        if (sl.vis_emb.len > 0 or sl.mrope_pos.len > 0 or sl.rope_delta != 0) return null;
        if (sl.prompt_len <= RadixMod.BLOCK_SIZE) return null;
        const end_boundary = ((sl.prompt_len - 1) / RadixMod.BLOCK_SIZE) * RadixMod.BLOCK_SIZE;
        if (sl.processed_pos >= end_boundary) return null;

        const t256: usize = if (sl.prompt_len > 256) ((sl.prompt_len - 256) / 256) * 256 else 0;
        const stride: usize = @max(@as(usize, 2048), 4 * @as(usize, self.cfg.max_chunk));
        var best: usize = end_boundary;
        const next_stride = ((sl.processed_pos / stride) + 1) * stride;
        if (next_stride > sl.processed_pos and next_stride < best and (t256 == 0 or next_stride < t256)) {
            if (!is_mixed or (next_stride - sl.processed_pos) > 32) {
                best = next_stride;
            }
        }
        if (t256 > sl.processed_pos and t256 < best) best = t256;
        return best;
    }

    fn shouldCapturePrefillCheckpoint(self: *const Qwen4Engine, sl: *const types.Qwen4SeqSlot, is_last: bool) bool {
        if (sl.vis_emb.len > 0 or sl.mrope_pos.len > 0 or sl.rope_delta != 0) return false;
        if (sl.processed_pos <= sl.cached_prefix_len) return false;
        if (sl.processed_pos % RadixMod.BLOCK_SIZE != 0) return false;
        if (is_last) return true;
        if (sl.prompt_len > RadixMod.BLOCK_SIZE) {
            const end_boundary = ((sl.prompt_len - 1) / RadixMod.BLOCK_SIZE) * RadixMod.BLOCK_SIZE;
            if (sl.processed_pos == end_boundary) return true;
        }
        const stride: usize = @max(@as(usize, 2048), 4 * @as(usize, self.cfg.max_chunk));
        if (sl.processed_pos % stride == 0) return true;
        if (sl.prompt_len > 256 and sl.processed_pos == ((sl.prompt_len - 256) / 256) * 256) return true;
        return false;
    }

    pub fn captureRadixPrefix(self: *Qwen4Engine, sl: *types.Qwen4SeqSlot) !void {
        if (sl.vis_emb.len > 0 or sl.mrope_pos.len > 0 or sl.rope_delta != 0) return;
        if (sl.processed_pos <= sl.cached_prefix_len) return;
        if (sl.processed_pos % RadixMod.BLOCK_SIZE != 0) return;
        if (sl.history.items.len < sl.processed_pos) return;
        const rt = if (self.radix) |*r| r else return;
        const kp = if (self.kv_pager) |*k| k else return;
        if (self.dflash2) |*df| try df.syncSlotBankToLive(self, sl.slot_idx);

        const prefix_toks = sl.history.items[0..sl.processed_pos];
        const existing = rt.matchPrefix(prefix_toks);
        if (existing.matched_tokens == sl.processed_pos and existing.snapshot_tokens == sl.processed_pos) {
            if (existing.snapshot_slot) |old_ss| {
                self.snap_lru_clock += 1;
                if (old_ss < self.snaps.len and self.snaps[old_ss].used) {
                    self.snaps[old_ss].last_used_seq = self.snap_lru_clock;
                }
                sl.cached_prefix_len = sl.processed_pos;
                return;
            }
        }

        const ss = self.allocOrRecycleSnapSlot() orelse return;
        self.stopMegaWorker();
        self.stopVerifyMegaWorker();
        if (self.mtp) |*mt| try mt.syncSlotBankToLive(self, sl.slot_idx);
        const comp_bytes = weights.Qwen4PrefixSnapshot.compBytesForPrefix(&self.w.mc, sl.processed_pos);
        const use_vram = self.allRanksHaveVramSnap() and comp_bytes <= self.effectiveMaxCompBytes();
        if (!use_vram) {
            try self.syncComputeQueue();
        }
        if (use_vram) {
            try self.vram_snap.?.submitSlotCopyAsync(self.device, self.q, self.k.batch_copy_u32, ss, sl, comp_bytes, true);
        } else {
            self.snaps[ss].snap = try weights.Qwen4PrefixSnapshot.saveFromArenaSlot(
                self.allocator,
                self.device,
                &self.w.mc,
                &self.state_arena,
                sl,
                sl.processed_pos,
            );
        }
        self.snaps[ss].used = true;
        self.snaps[ss].in_vram = use_vram;
        self.snaps[ss].comp_bytes = comp_bytes;
        self.snap_lru_clock += 1;
        self.snaps[ss].last_used_seq = self.snap_lru_clock;
        errdefer self.freeSnapSlot(ss);

        for (self.peer_ranks) |*pr| {
            if (use_vram) {
                try pr.vram_snap.?.submitSlotCopyAsync(self.device, pr.q, pr.k.batch_copy_u32, ss, &pr.slots[sl.slot_idx], comp_bytes, true);
            } else {
                pr.snaps[ss] = try weights.Qwen4PrefixSnapshot.saveFromArenaSlot(
                    self.allocator,
                    self.device,
                    &pr.w.mc,
                    &pr.state_arena,
                    &pr.slots[sl.slot_idx],
                    sl.processed_pos,
                );
            }
            _ = try pr.radix.?.insertFromSeq(&(pr.kv_pager.?), sl.slot_idx, prefix_toks, ss);
        }

        _ = try rt.insertFromSeq(kp, sl.slot_idx, prefix_toks, ss);
        sl.cached_prefix_len = sl.processed_pos;
    }

    pub fn cancelRequest(self: *Qwen4Engine, req_id: u64) bool {
        for (self.waiting.items, 0..) |*wr, i| {
            if (wr.req_id == req_id) {
                if (wr.swapped) |*sw| self.freeSwappedState(sw);
                wr.freeVisionHostState(self.allocator);
                self.allocator.free(wr.prompt_tokens);
                _ = self.waiting.orderedRemove(i);
                self.total_requests_cancelled += 1;
                return true;
            }
        }
        for (self.slots) |*sl| {
            if (sl.in_use and sl.req_id == req_id) {
                self.drainInflightPrefill() catch {};
                self.deltas.append(self.allocator, .{
                    .req_id = req_id,
                    .token_id = 0,
                    .finished = true,
                    .finish_reason = "cancelled",
                    .prompt_tokens = sl.prompt_len,
                    .completion_tokens = sl.generated_count,
                    .cached_prompt_tokens = sl.cached_prompt_tokens,
                }) catch {};
                self.freeSequenceAllRanks(sl.slot_idx);
                sl.in_use = false;
                sl.prompt_len = 0;
                sl.processed_pos = 0;
                sl.generated_count = 0;
                sl.cached_prefix_len = 0;
                sl.cached_prompt_tokens = 0;
                self.total_requests_cancelled += 1;
                prof_mod.usdtProbe2("hix2", "req_cancel", req_id, 0);
                if (self.prof) |p| p.onCancel(req_id);
                return true;
            }
        }
        return false;
    }

    fn admitWaiting(self: *Qwen4Engine) !void {
        while (self.waiting.items.len > 0) {
            var free_slot: ?*types.Qwen4SeqSlot = null;
            for (self.slots) |*sl| {
                if (!sl.in_use) {
                    free_slot = sl;
                    break;
                }
            }
            const sl = free_slot orelse break;

            if (self.kv_pager) |*kp| {
                const need_blks: usize = if (self.waiting.items[0].swapped) |*sw|
                    sw.num_blocks + 1
                else blk: {
                    const peek_tok = self.waiting.items[0].prompt_tokens;
                    var reusable_blks: usize = 0;
                    if (self.waiting.items[0].vis_emb.len == 0 and self.waiting.items[0].mrope_pos.len == 0 and peek_tok.len > 1) {
                        if (self.radix) |*rt| {
                            const probe = rt.matchPrefix(peek_tok[0 .. peek_tok.len - 1]);
                            if (probe.snapshot_slot != null) {
                                reusable_blks = probe.vram_snapshot_blocks;
                            }
                        }
                    }
                    const full_blks = (peek_tok.len + RadixMod.BLOCK_SIZE - 1) / RadixMod.BLOCK_SIZE;
                    break :blk @max(@as(usize, 1), full_blks -| reusable_blks);
                };
                var free_now = kp.freeBlocksRemaining(0);
                if (free_now < need_blks) {
                    _ = self.evictRadixLru(need_blks - free_now);
                    free_now = kp.freeBlocksRemaining(0);
                }
                if (free_now < need_blks and self.activeSlotCount() > 0) break;
            }

            var wr = self.waiting.orderedRemove(0);
            defer self.allocator.free(wr.prompt_tokens);
            errdefer wr.freeVisionHostState(self.allocator);
            self.stopMegaWorker();

            if (wr.swapped) |*sw| {
                errdefer self.freeSwappedState(sw);
                if (self.kv_offload != null and self.kv_pager != null and self.radix != null) {
                    const kvo = &(self.kv_offload.?);
                    const kp = &(self.kv_pager.?);
                    const rt = &(self.radix.?);
                    try kvo.restoreSeqFromRam(self.allocator, kp, rt.trackedLayers(), self.q, sl.slot_idx, &sw.swapped_kv);
                    for (self.peer_ranks, 0..) |*pr, pi| {
                        try pr.kv_offload.?.restoreSeqFromRam(
                            self.allocator,
                            &(pr.kv_pager.?),
                            pr.radix.?.trackedLayers(),
                            pr.q,
                            sl.slot_idx,
                            &sw.peer_swapped_kv[pi],
                        );
                    }
                }
                try sw.snap.restoreToArenaSlot(self.device, &self.state_arena, sl);
                sw.snap.deinit(self.allocator);
                for (self.peer_ranks, 0..) |*pr, pi| {
                    if (pi < sw.peer_snaps.len) {
                        try sw.peer_snaps[pi].restoreToArenaSlot(self.device, &pr.state_arena, &pr.slots[sl.slot_idx]);
                        sw.peer_snaps[pi].deinit(self.allocator);
                    }
                }
                if (sw.peer_swapped_kv.len > 0) {
                    self.allocator.free(sw.peer_swapped_kv);
                    sw.peer_swapped_kv = &.{};
                }
                if (sw.peer_snaps.len > 0) {
                    self.allocator.free(sw.peer_snaps);
                    sw.peer_snaps = &.{};
                }

                sl.history.deinit(self.allocator);
                sl.history = sw.history;
                sw.history = .empty;
                sl.mrope_pos = sw.mrope_pos;
                sl.vis_emb = sw.vis_emb;
                sl.vis_dst_pos = sw.vis_dst_pos;
                sl.rope_delta = sw.rope_delta;
                sw.mrope_pos = &.{};
                sw.vis_emb = &.{};
                sw.vis_dst_pos = &.{};
                sw.rope_delta = 0;
                sl.in_use = true;
                sl.req_id = wr.req_id;
                sl.sampling = wr.sampling;
                sl.eos_token_id = wr.eos_token_id;
                sl.prompt_len = sw.prompt_len;
                sl.processed_pos = sw.processed_pos;
                sl.generated_count = sw.generated_count;
                sl.cached_prefix_len = sw.cached_prefix_len;
                sl.cached_prompt_tokens = sw.cached_prompt_tokens;
                self.total_seq_swaps_in += 1;
                continue;
            }

            var start_pos: usize = 0;
            if (wr.vis_emb.len == 0 and wr.mrope_pos.len == 0) {
                if (self.radix) |*rt| {
                    if (self.kv_pager) |*kp| {
                        if (wr.prompt_tokens.len > 1) {
                            const probe_len = wr.prompt_tokens.len - 1;
                            const probe = rt.matchPrefix(wr.prompt_tokens[0..probe_len]);
                            if (probe.snapshot_slot != null and probe.snapshot_tokens > 0 and probe.snapshot_tokens <= probe_len) {
                                const max_blks = probe.snapshot_tokens / RadixMod.BLOCK_SIZE;
                                const promo_blks = max_blks -| probe.vram_snapshot_blocks;
                                const m_res = if (self.kv_offload) |*kvo| blk: {
                                    if (promo_blks > kp.freeBlocksRemaining(0)) {
                                        _ = try self.ensureKvBudgetForSlot(promo_blks, sl.slot_idx);
                                    }
                                    const prom_before = kvo.stats.promotions_h2d;
                                    const res = try rt.bindPrefixWithOffload(kp, kvo, self.q, sl.slot_idx, wr.prompt_tokens[0..probe.snapshot_tokens], max_blks);
                                    self.total_kv_offload_promotions += kvo.stats.promotions_h2d - prom_before;
                                    break :blk res;
                                } else try rt.bindPrefixToSeq(kp, sl.slot_idx, wr.prompt_tokens[0..probe.snapshot_tokens]);

                                for (self.peer_ranks) |*pr| {
                                    const m_r = if (pr.kv_offload) |*kvo_r|
                                        try pr.radix.?.bindPrefixWithOffload(&(pr.kv_pager.?), kvo_r, pr.q, sl.slot_idx, wr.prompt_tokens[0..probe.snapshot_tokens], max_blks)
                                    else
                                        try pr.radix.?.bindPrefixToSeq(&(pr.kv_pager.?), sl.slot_idx, wr.prompt_tokens[0..probe.snapshot_tokens]);
                                    std.debug.assert(m_r.matched_tokens == m_res.matched_tokens and m_r.snapshot_slot == m_res.snapshot_slot);
                                }

                                if (m_res.snapshot_slot) |ss| {
                                    if (m_res.snapshot_tokens > 0 and m_res.snapshot_tokens <= probe_len and ss < self.snaps.len and self.snaps[ss].used) {
                                        if (self.snaps[ss].in_vram and self.allRanksHaveVramSnap()) {
                                            try self.vram_snap.?.submitSlotCopyAsync(self.device, self.q, self.k.batch_copy_u32, ss, sl, self.snaps[ss].comp_bytes, false);
                                        } else {
                                            try self.syncComputeQueue();
                                            try self.snaps[ss].snap.restoreToArenaSlot(self.device, &self.state_arena, sl);
                                        }
                                        for (self.peer_ranks) |*pr| {
                                            if (self.snaps[ss].in_vram and self.allRanksHaveVramSnap()) {
                                                try pr.vram_snap.?.submitSlotCopyAsync(self.device, pr.q, pr.k.batch_copy_u32, ss, &pr.slots[sl.slot_idx], self.snaps[ss].comp_bytes, false);
                                            } else {
                                                try pr.snaps[ss].restoreToArenaSlot(self.device, &pr.state_arena, &pr.slots[sl.slot_idx]);
                                            }
                                        }
                                        self.snap_lru_clock += 1;
                                        self.snaps[ss].last_used_seq = self.snap_lru_clock;
                                        if (m_res.matched_tokens > m_res.snapshot_tokens) {
                                            self.truncateSequenceAllRanks(sl.slot_idx, m_res.snapshot_tokens);
                                        }
                                        start_pos = m_res.snapshot_tokens;
                                        self.total_radix_hits += 1;
                                        self.total_prefill_tokens_saved += start_pos;
                                    } else if (m_res.matched_tokens > 0) {
                                        self.freeSequenceAllRanks(sl.slot_idx);
                                    }
                                } else if (m_res.matched_tokens > 0) {
                                    self.freeSequenceAllRanks(sl.slot_idx);
                                }
                            }
                        }
                    }
                }
            }
            if (start_pos == 0) try self.zeroSlotState(sl);

            sl.history.clearRetainingCapacity();
            try sl.history.appendSlice(self.allocator, wr.prompt_tokens);
            sl.in_use = true;
            sl.req_id = wr.req_id;
            sl.sampling = wr.sampling;
            sl.eos_token_id = wr.eos_token_id;
            sl.prompt_len = wr.prompt_tokens.len;
            sl.processed_pos = start_pos;
            sl.generated_count = 0;
            sl.cached_prefix_len = start_pos;
            sl.cached_prompt_tokens = wr.preserved_cached_prompt_tokens orelse start_pos;
            sl.vis_emb = wr.vis_emb;
            sl.vis_dst_pos = wr.vis_dst_pos;
            sl.mrope_pos = wr.mrope_pos;
            sl.rope_delta = wr.rope_delta;
            wr.vis_emb = &.{};
            wr.vis_dst_pos = &.{};
            wr.mrope_pos = &.{};
            wr.rope_delta = 0;
            prof_mod.usdtProbe2("hix2", "req_admit", sl.req_id, sl.cached_prompt_tokens);
            if (self.prof) |p| p.onAdmit(sl.req_id, sl.cached_prompt_tokens);
        }
    }

    pub fn step(self: *Qwen4Engine) !bool {
        try self.admitWaiting();

        var budget: usize = @intCast(self.cfg.max_chunk);
        var n_cand: usize = 0;

        for (self.slots) |*sl| {
            if (!sl.in_use or sl.processed_pos < sl.prompt_len) continue;
            if (budget < 1) break;
            self.batch_cands[n_cand] = .{
                .slot_idx = sl.slot_idx,
                .req_id = sl.req_id,
                .pos_start = @intCast(sl.processed_pos),
                .len = 1,
                .is_decode = true,
                .is_last = false,
                .do_sample = true,
                .sampling = sl.sampling,
            };
            n_cand += 1;
            budget -= 1;
        }
        const n_decode = n_cand;
        if (n_decode > 0) {
            const prefill_cap: usize = if (self.mixed_prefill_override > 0)
                @as(usize, self.mixed_prefill_override)
            else
                self.mixed_policy.prefillBudget(n_decode);
            budget = @min(budget, prefill_cap);
        }

        var has_mm_prefill = false;
        var pf_toks_this_step: usize = 0;
        var pf_blks_est: usize = 0;
        const stream_stage_cap: usize = if (self.qsa_kvstream) |*qs| qs.cfg.stage_cap_blocks else std.math.maxInt(usize);
        for (self.slots) |*sl| {
            if (!sl.in_use or sl.processed_pos >= sl.prompt_len) continue;
            if (sl.mrope_pos.len > 0 and has_mm_prefill) continue;
            if (budget == 0) break;
            if (sl.mrope_pos.len > 0) has_mm_prefill = true;
            var target_end: usize = sl.prompt_len;
            if (self.radix != null and (self.allRanksHaveVramSnap() or sl.prompt_len <= 512)) {
                if (self.nextPrefillCheckpoint(sl, n_decode > 0)) |cp| {
                    const cp_in_vram = self.allRanksHaveVramSnap() and
                        weights.Qwen4PrefixSnapshot.compBytesForPrefix(&self.w.mc, cp) <= self.effectiveMaxCompBytes();
                    if ((cp_in_vram or sl.prompt_len <= 512) and cp > sl.processed_pos and cp < target_end) {
                        target_end = cp;
                    }
                }
            }
            const rem = target_end - sl.processed_pos;
            const chunk_len = @min(budget, rem);
            const cand_blks = (sl.processed_pos + chunk_len + 15) / 16;
            if (pf_toks_this_step > 0 and pf_blks_est + cand_blks > stream_stage_cap) break;
            pf_blks_est += cand_blks;
            const is_last = (sl.processed_pos + chunk_len == sl.prompt_len);
            const want_tok = is_last and sl.sampling.max_tokens > 0;
            self.batch_cands[n_cand] = .{
                .slot_idx = sl.slot_idx,
                .req_id = sl.req_id,
                .pos_start = @intCast(sl.processed_pos),
                .len = @intCast(chunk_len),
                .is_decode = false,
                .is_last = is_last,
                .do_sample = want_tok,
                .sampling = sl.sampling,
            };
            n_cand += 1;
            budget -= chunk_len;
            pf_toks_this_step += chunk_len;
        }

        if (n_cand == 0) return false;

        if (self.dflash2) |*df| {
            if (n_decode == 1 and pf_toks_this_step == 0) {
                const dec_sl = &self.slots[self.batch_cands[0].slot_idx];
                if (try df.runDecodeSpecStep(self, dec_sl)) {
                    self.finishStepTelemetry();
                    return true;
                }
            }
        } else if (self.mtp) |*mt| {
            if (pf_toks_this_step == 0) {
                const spec_ok = if (n_decode == 1)
                    try mt.runDecodeSpecStep(self, &self.slots[self.batch_cands[0].slot_idx])
                else if (n_decode >= 2)
                    try mt.runBatchDecodeSpecStep(self, self.batch_cands[0..n_decode])
                else
                    false;
                if (spec_ok) {
                    self.finishStepTelemetry();
                    return true;
                }
            }
        }

        var kv_ok_count: usize = 0;
        for (self.batch_cands[0..n_cand]) |c| {
            const sl = &self.slots[c.slot_idx];
            if (!sl.in_use or sl.req_id != c.req_id) continue;
            if (self.kv_pager) |_| {
                const cur_blks = (sl.processed_pos + RadixMod.BLOCK_SIZE - 1) / RadixMod.BLOCK_SIZE;
                const end_blks = (sl.processed_pos + c.len + RadixMod.BLOCK_SIZE - 1) / RadixMod.BLOCK_SIZE;
                const need = end_blks -| cur_blks;
                if (need > 0) {
                    const ok = try self.ensureKvBudgetForSlot(need, sl.slot_idx);
                    if (!ok) continue;
                    if (!sl.in_use or sl.req_id != c.req_id) continue;
                    try self.ensureRangeAllRanks(sl.slot_idx, sl.processed_pos, c.len);
                }
            }
            self.batch_cands[kv_ok_count] = c;
            kv_ok_count += 1;
        }

        var n_batch: usize = 0;
        for (self.batch_cands[0..kv_ok_count]) |c| {
            const sl = &self.slots[c.slot_idx];
            if (!sl.in_use or sl.req_id != c.req_id) continue;
            const toks = if (c.is_decode)
                sl.history.items[sl.history.items.len - 1 .. sl.history.items.len]
            else
                sl.history.items[sl.processed_pos .. sl.processed_pos + c.len];
            self.batch_items[n_batch] = .{
                .sl = sl,
                .tokens = toks,
                .pos_start = c.pos_start,
                .do_sample = c.do_sample,
                .sampling = c.sampling,
            };
            self.batch_cands[n_batch] = c;
            n_batch += 1;
        }
        if (n_batch == 0) {
            self.stopMegaWorker();
            return false;
        }

        const had_inflight_prefill = self.chunk_inflight[0] or self.chunk_inflight[1];
        var ts0: std.os.linux.timespec = undefined;
        _ = std.os.linux.clock_gettime(.MONOTONIC, &ts0);
        const need_mtp_sync = if (self.mtp) |*mt| (!mt.force_k0_verify or pf_toks_this_step > 0) else false;
        const need_df2_prefill_sync = (self.dflash2 != null and pf_toks_this_step > 0);
        const pure_prefill_mid = (n_decode == 0 and pf_toks_this_step > 0 and need_mtp_sync and self.dflash2 == null and blk: {
            for (self.batch_cands[0..n_batch]) |c| {
                if (c.is_last or c.do_sample) break :blk false;
            }
            break :blk true;
        });
        self.mtp_capture_sync = need_mtp_sync;
        self.prefill_mtp_handoff = pure_prefill_mid;
        self.dflash2_capture_active = need_df2_prefill_sync;
        defer self.mtp_capture_sync = false;
        defer self.prefill_mtp_handoff = false;
        defer self.dflash2_capture_active = false;
        try self.forwardBatch(self.batch_items[0..n_batch], self.host_batch_out_toks[0..n_batch]);
        self.mtp_capture_sync = false;
        self.prefill_mtp_handoff = false;
        self.dflash2_capture_active = false;
        if (n_decode > 0 and pf_toks_this_step > 0) {
            self.total_ragged_steps += 1;
        }
        var ts1: std.os.linux.timespec = undefined;
        _ = std.os.linux.clock_gettime(.MONOTONIC, &ts1);
        const step_ns: i128 = (@as(i128, ts1.sec) - @as(i128, ts0.sec)) * 1_000_000_000 +
            (@as(i128, ts1.nsec) - @as(i128, ts0.nsec));
        if (step_ns > 0 and !(n_decode > 0 and had_inflight_prefill)) {
            self.mixed_policy.observeStep(n_decode, pf_toks_this_step, @as(f64, @floatFromInt(step_ns)) / 1.0e6);
        }

        for (self.batch_cands[0..n_batch], 0..) |c, bi| {
            const sl = &self.slots[c.slot_idx];
            sl.processed_pos += c.len;
            if (!c.is_decode) {
                self.total_prefill_tokens_computed += c.len;
                if (self.shouldCapturePrefillCheckpoint(sl, c.is_last)) {
                    try self.captureRadixPrefix(sl);
                }
                if (c.is_last) {
                    if (sl.sampling.max_tokens == 0) {
                        try self.deltas.append(self.allocator, .{
                            .req_id = sl.req_id,
                            .token_id = 0,
                            .finished = true,
                            .finish_reason = "length",
                            .prompt_tokens = sl.prompt_len,
                            .completion_tokens = 0,
                            .cached_prompt_tokens = sl.cached_prompt_tokens,
                        });
                        self.freeSequenceAllRanks(sl.slot_idx);
                        sl.in_use = false;
                        sl.cached_prefix_len = 0;
                        sl.cached_prompt_tokens = 0;
                        self.total_requests_completed += 1;
                        self.syncQsaStreamStatsAndCheckOverflow();
                    } else {
                        try self.recordGeneratedToken(sl, self.host_batch_out_toks[bi]);
                    }
                }
            } else {
                self.total_decode_steps += 1;
                if (self.cfg.decode_snapshot_interval > 0 and sl.processed_pos % self.cfg.decode_snapshot_interval == 0) {
                    try self.captureRadixPrefix(sl);
                }
                try self.recordGeneratedToken(sl, self.host_batch_out_toks[bi]);
            }
        }
        if (need_df2_prefill_sync) {
            if (self.dflash2) |*df| {
                for (self.batch_cands[0..n_batch], 0..) |c, bi| {
                    if (c.is_decode) continue;
                    const sl = &self.slots[c.slot_idx];
                    if (sl.in_use and sl.req_id == c.req_id) {
                        try df.syncPrefillChunk(self, sl, self.batch_tok_offs[bi], c.pos_start, c.len);
                    }
                }
            }
        }
        if (need_mtp_sync) {
            if (self.mtp) |*mt| {
                try mt.syncBatchStep(self, self.batch_cands[0..n_batch]);
            }
        }
        self.finishStepTelemetry();
        return true;
    }

    fn maybeSyncProfMem(self: *Qwen4Engine, any_active: bool) void {
        if (self.prof == null) return;
        if (!any_active or self.prof_mem_sync_countdown == 0) {
            self.syncProfMem();
            self.prof_mem_sync_countdown = 31;
        } else {
            self.prof_mem_sync_countdown -= 1;
        }
    }

    fn finishStepTelemetry(self: *Qwen4Engine) void {
        var any_active = self.waiting.items.len > 0;
        for (self.slots) |sl| {
            if (sl.in_use) {
                any_active = true;
                if (self.prof) |p| {
                    const r_blks = if (sl.cached_prefix_len > 0) (sl.cached_prefix_len + RadixMod.BLOCK_SIZE - 1) / RadixMod.BLOCK_SIZE else 0;
                    p.onReqContext(sl.req_id, sl.prompt_len + sl.generated_count, r_blks);
                }
            }
        }
        self.maybeSyncProfMem(any_active);
        if (!any_active) {
            self.stopMegaWorker();
            self.stopVerifyMegaWorker();
        }
    }

    pub fn syncProfMem(self: *Qwen4Engine) void {
        const p = self.prof orelse return;
        var m = prof_mod.SubsystemMem{
            .vram_weights_bytes = self.w.weights_arena.offset,
            .vram_state_bytes = self.state_arena.offset,
            .vram_scratch_bytes = self.scratch_arena.offset,
            .vram_aql_graph_bytes = self.graph_cache.totalVramBytes(),
        };
        for (self.peer_ranks) |*pr| {
            m.vram_weights_bytes += pr.w.weights_arena.offset;
            m.vram_state_bytes += pr.state_arena.offset;
            m.vram_scratch_bytes += pr.scratch_arena.offset;
            m.vram_aql_graph_bytes += pr.graph_cache.totalVramBytes();
        }
        var active_blks: usize = 0;
        for (self.slots) |sl| {
            if (sl.in_use and sl.processed_pos > 0) {
                active_blks += (sl.processed_pos + RadixMod.BLOCK_SIZE - 1) / RadixMod.BLOCK_SIZE;
            }
        }
        if (self.kv_pager) |*kp| {
            var kv_b: u64 = 0;
            for (kp.kv_pool_slices) |s| kv_b += s.size;
            for (self.peer_ranks) |*pr| {
                if (pr.kv_pager) |*pkp| {
                    for (pkp.kv_pool_slices) |s| kv_b += s.size;
                }
            }
            m.vram_kv_bytes = kv_b;
            const tot_b = @max(@as(usize, 1), kp.blocks_per_layer);
            const free_b = @min(kp.freeBlocksRemaining(0), tot_b);
            const used_b = tot_b -| free_b;
            const act_b = @min(active_blks, used_b);
            const radix_b = used_b -| act_b;
            m.vram_kv_free_bytes = (kv_b * free_b) / tot_b;
            m.vram_kv_active_bytes = (kv_b * act_b) / tot_b;
            m.vram_kv_radix_bytes = (kv_b * radix_b) / tot_b;
        }
        if (self.qsa_ws) |*ws| {
            if (ws.pool.vram_buf) |vb| m.vram_qsa_ws_bytes = vb.size;
        }
        for (0..self.tp_world) |r| {
            const rk = self.rankAt(r);
            if (rk.qsa_kvstream.*) |*qs| {
                m.vram_qsa_stream_bytes += qs.vramTotalBytes();
                m.ram_qsa_mirror_bytes += qs.hostMirrorBytes();
            }
        }
        if (self.w.expert_pager) |*ep| {
            for (ep.core.layers) |lp| {
                if (lp.pool.vram_buf) |vb| m.vram_moe_offload_bytes += vb.size;
            }
        }
        if (self.ple_worker.use_async) {
            m.gtt_ple_stage_bytes = self.ple_worker.ple_stage_bufs[0].size + self.ple_worker.ple_stage_bufs[1].size;
        }
        for (self.step_io_bufs) |ob| {
            if (ob) |b| m.gtt_step_io_bytes += b.size;
        }
        if (self.kv_offload) |*kvo| {
            if (kvo.ram_buf) |rb| m.gtt_kv_offload_bytes += rb.size;
            m.disk_spill_bytes += kvo.stats.bytes_disk_write;
        }
        for (self.peer_ranks) |*pr| {
            if (pr.kv_offload) |*pkvo| {
                if (pkvo.ram_buf) |rb| m.gtt_kv_offload_bytes += rb.size;
                m.disk_spill_bytes += pkvo.stats.bytes_disk_write;
            }
        }
        if (self.w.ple_storage == .ram) {
            m.ram_ple_bytes = self.w.ple_total_bytes;
        }
        for (self.snaps) |sn| {
            if (sn.used and !sn.in_vram) {
                inline for (.{ sn.snap.ple_states, sn.snap.gdn_cstates, sn.snap.gdn_rstates, sn.snap.qsa_rings, sn.snap.qsa_comps }) |arr| {
                    for (arr) |buf| m.ram_radix_snap_bytes += buf.len;
                }
            }
        }
        if (self.dflash2) |*df| {
            m.vram_weights_bytes += df.weights.arena.offset;
            for (df.ranks) |*rr| {
                m.vram_state_bytes += rr.arena.offset;
            }
        } else if (self.mtp) |*mt| {
            for (mt.ranks) |*rr| {
                m.vram_state_bytes += rr.arena.offset;
                m.vram_aql_graph_bytes += rr.graph_cache.totalVramBytes();
                if (rr.qsa_kvstream) |*mqs| {
                    m.vram_qsa_stream_bytes += mqs.vramTotalBytes();
                    m.ram_qsa_mirror_bytes += mqs.hostMirrorBytes();
                }
            }
        }
        p.updateMem(m);
    }

    pub fn formatProfileJson(self: *const Qwen4Engine, allocator: std.mem.Allocator) !?[]u8 {
        const p = self.prof orelse return null;
        return try p.formatJsonAlloc(allocator);
    }

    pub fn profSessionOpaque(self: *const Qwen4Engine) ?*anyopaque {
        return if (self.prof) |p| @ptrCast(p) else null;
    }

    pub fn recordGeneratedToken(self: *Qwen4Engine, sl: *types.Qwen4SeqSlot, tok: u32) !void {
        sl.generated_count += 1;
        const hit_eos = self.eos.contains(sl.eos_token_id, tok);
        const hit_len = sl.generated_count >= sl.sampling.max_tokens or (sl.history.items.len + 1) >= self.cfg.max_seq_len;
        const finished = hit_eos or hit_len;
        const reason: []const u8 = if (hit_eos) "stop" else if (hit_len) "length" else "";

        if (!finished) {
            try sl.history.append(self.allocator, tok);
        }
        try self.deltas.append(self.allocator, .{
            .req_id = sl.req_id,
            .token_id = tok,
            .finished = finished,
            .finish_reason = reason,
            .prompt_tokens = sl.prompt_len,
            .completion_tokens = sl.generated_count,
            .cached_prompt_tokens = sl.cached_prompt_tokens,
        });
        prof_mod.usdtProbe2("hix2", "req_token", sl.req_id, tok);
        if (self.prof) |p| p.onToken(sl.req_id, tok, finished);
        if (finished) {
            if (sl.processed_pos % RadixMod.BLOCK_SIZE == 0 and sl.processed_pos > sl.cached_prefix_len) {
                self.captureRadixPrefix(sl) catch {};
            }
            self.freeSequenceAllRanks(sl.slot_idx);
            sl.in_use = false;
            sl.cached_prefix_len = 0;
            sl.cached_prompt_tokens = 0;
            self.total_requests_completed += 1;
            self.syncQsaStreamStatsAndCheckOverflow();
        }
    }

    pub fn takeDeltas(self: *Qwen4Engine, allocator: std.mem.Allocator) ![]backend_mod.TokenDelta {
        const slice = try allocator.alloc(backend_mod.TokenDelta, self.deltas.items.len);
        @memcpy(slice, self.deltas.items);
        self.deltas.clearRetainingCapacity();
        return slice;
    }

    pub fn hasActiveWork(self: *const Qwen4Engine) bool {
        if (self.waiting.items.len > 0 or self.deltas.items.len > 0) return true;
        for (self.slots) |sl| {
            if (sl.in_use) return true;
        }
        return false;
    }

    pub fn snapshotMetrics(self: *const Qwen4Engine) api.EngineMetricsSnapshot {
        var active: usize = 0;
        for (self.slots) |sl| {
            if (sl.in_use) active += 1;
        }
        return .{
            .active_requests = active,
            .waiting_requests = self.waiting.items.len,
            .max_active_seqs = self.slots.len,
            .tp_world = self.tp_world,
            .kv_blocks_free = if (self.kv_pager) |*kp| kp.freeBlocksRemaining(0) else if (self.qsa_ws) |*ws| ws.pool.freeSlotCount() else 0,
            .kv_blocks_total = if (self.kv_pager) |*kp| kp.blocks_per_layer else if (self.qsa_ws) |*ws| ws.pool.cfg.num_vram_slots else 0,
            .total_radix_hits = self.total_radix_hits,
            .total_prefill_tokens_saved = self.total_prefill_tokens_saved,
            .total_prefill_tokens_computed = self.total_prefill_tokens_computed,
            .total_decode_steps = self.total_decode_steps,
            .total_megakernel_steps = self.total_megakernel_steps,
            .total_spec_steps = self.total_spec_steps,
            .total_spec_proposed = self.total_spec_proposed,
            .total_spec_accepted = self.total_spec_accepted,
            .total_preemptions = self.total_preemptions,
            .total_radix_evictions = self.total_radix_evictions,
            .total_ragged_steps = self.total_ragged_steps,
            .total_requests_completed = self.total_requests_completed,
            .total_requests_cancelled = self.total_requests_cancelled,
        };
    }

    pub fn modelInfo(self: *const Qwen4Engine) backend_mod.ModelInfo {
        return .{
            .arch = .qwen4_moe,
            .quant_format = self.w.mc.quant_format,
            .chat_template = .chatml,
            .vocab_size = self.w.mc.vocab_size,
            .max_seq_len = self.cfg.max_seq_len,
            .is_real_weights = self.w.is_real_weights,
            .eos_token_ids = self.eos.ids,
            .eos_token_count = self.eos.count,
            .image_token_id = self.w.mc.image_token_id orelse 248_056,
            .supports_vision = (self.vision != null),
            .vision_max_cells = if (self.vision) |*v| v.max_patches else 0,
            .vision_max_images = if (self.vision != null) 16 else 0,
            .has_vcn = (self.vision != null and self.jpegAvailable()),
            .image_token_count = if (self.vision != null) vision_mod.imageTokenCountStatic else null,
            .vision_start_id = self.w.mc.vision_start_token_id orelse 248_053,
            .vision_end_id = self.w.mc.vision_end_token_id orelse 248_054,
        };
    }

    pub fn backend(self: *Qwen4Engine) backend_mod.EngineBackend {
        return backend_mod.EngineBackend.from(@This(), self);
    }
};

test "Qwen4Engine.nextPrefillCheckpoint preserves t256/end_boundary and avoids mixed tiny stride splits" {
    var eng: Qwen4Engine = undefined;
    eng.cfg = .{ .max_chunk = 576 };

    var sl: types.Qwen4SeqSlot = .{
        .slot_idx = 0,
        .in_use = true,
        .prompt_len = 3998,
        .processed_pos = 0,
        .ple_conv_state = &.{},
        .gdn_conv_state = &.{},
        .gdn_rec_state = &.{},
        .qsa_idx_k_ring = &.{},
        .qsa_idx_k_comp = &.{},
    };
    // stride = max(2048, 4 * 576) = 2304
    try std.testing.expectEqual(@as(?usize, 2304), eng.nextPrefillCheckpoint(&sl, false));

    // When mixed and stride is <= 32 tokens away, skip stride split and advance to t256 (3584)
    sl.processed_pos = 2270;
    try std.testing.expectEqual(@as(?usize, 2304), eng.nextPrefillCheckpoint(&sl, true));
    sl.processed_pos = 2272;
    try std.testing.expectEqual(@as(?usize, 3584), eng.nextPrefillCheckpoint(&sl, true));

    // t256 is preserved (critical for multi-turn agentic radix hits) and end_boundary=3984
    sl.processed_pos = 2304;
    try std.testing.expectEqual(@as(?usize, 3584), eng.nextPrefillCheckpoint(&sl, false));
    sl.processed_pos = 3584;
    try std.testing.expectEqual(@as(?usize, 3984), eng.nextPrefillCheckpoint(&sl, false));
    sl.processed_pos = 3984;
    try std.testing.expectEqual(@as(?usize, null), eng.nextPrefillCheckpoint(&sl, false));
}

test "Qwen4Engine capability gates respect comptime TP and HI2 v6 ABI flags" {
    var mc_v5: model_config.ModelConfig = .{};
    mc_v5.quant_format = .hi2_v5_0;
    mc_v5.num_experts_per_tok = 8;

    var mc_v6: model_config.ModelConfig = .{};
    mc_v6.quant_format = .hi2_v6_1;
    mc_v6.num_experts_per_tok = 8;

    try std.testing.expect(Qwen4Engine.supportsQuantForMegakernel(&mc_v5));
    try std.testing.expectEqual(Qwen4Engine.MEGA_SUPPORTS_HI2_V6, Qwen4Engine.supportsQuantForMegakernel(&mc_v6));
}
