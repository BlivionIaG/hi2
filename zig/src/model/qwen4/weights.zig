const std = @import("std");
const linux = std.os.linux;
const abi = @import("abi");
const util = @import("util").common;
const hal = @import("../../hal/hal.zig");
const arena_mod = @import("../../mem/arena.zig");
const expert_pager = @import("../../mem/expert_pager.zig");
const KvPagerMod = @import("../../mem/kv_pager.zig");
const KvOffloadMod = @import("../../mem/kv_offload.zig");
const RadixMod = @import("../../mem/radix_tree.zig");
const hix2pack = @import("../../loader/hix2pack.zig");
const st_dir = @import("../../loader/safetensors_dir.zig");
const df_weights = @import("../../loader/dflash2_weights.zig");
const hi2_v5 = @import("../../loader/hi2_v5.zig");
const hi2_v6 = @import("../../loader/hi2_v6.zig");
const hi2_blob = @import("../../loader/hi2_blob.zig");
const model_config = @import("../../loader/model_config.zig");
const pack_qwen4 = @import("pack.zig");
const api = @import("../../server/openai_anthropic.zig");
const ngram = @import("ngram.zig");
const types = @import("types.zig");
const qsa_kvstream_mod = @import("qsa_kvstream.zig");
const vision_mod = @import("vision.zig");
const cpu_pool = @import("../../cpu/pool.zig");

fn visionVramBytes(mc: *const model_config.ModelConfig, has_vision: bool) u64 {
    if (!has_vision) return 0;
    const vcfg = vision_mod.Qwen4VisionConfig.fromModelConfig(mc.*);
    return @intCast(vision_mod.Qwen4Vision.weightBytes(vcfg) + vision_mod.Qwen4Vision.actBytes(vcfg, 4096));
}

pub const PackVramInfo = struct {
    mc: model_config.ModelConfig,
    full_weights_bytes: u64,
    offloaded_weights_bytes: u64,
    has_mtp: bool,
};

pub fn readPackVramInfo(
    allocator: std.mem.Allocator,
    pack_path: []const u8,
    tp_world: u32,
) !PackVramInfo {
    var stream = try hix2pack.Hix2PackStream.open(allocator, pack_path, false, false);
    defer stream.deinit();
    const cfg_bytes = try stream.readEntryAlloc(allocator, "meta.config_json");
    defer allocator.free(cfg_bytes);
    const mc = try model_config.parseConfigJson(allocator, cfg_bytes);
    try pack_qwen4.validateQwen4KernelInvariants(&mc);
    const w: u32 = @max(@as(u32, 1), tp_world);
    const sh = try types.Qwen4ShardingPlan.init(&mc, w, 0);
    const vis_bytes = visionVramBytes(&mc, stream.getEntry("vis.patch_w") != null);
    const hc_i8_bytes = computeHcI8Overhead(&mc, sh);
    return .{
        .mc = mc,
        .full_weights_bytes = types.computeWeightVramBytesTpEx(stream.entries, mc.n_routed_experts, false, w, sh.shard_qsa_kv, false) + vis_bytes + hc_i8_bytes,
        .offloaded_weights_bytes = types.computeWeightVramBytesTpEx(stream.entries, mc.n_routed_experts, true, w, sh.shard_qsa_kv, false) + vis_bytes + hc_i8_bytes,
        .has_mtp = stream.getEntry("mtp.fc_embedding") != null,
    };
}

fn computeHcI8Overhead(mc: *const model_config.ModelConfig, sh: types.Qwen4ShardingPlan) usize {
    const H_loc: usize = if (sh.hc_sharded) @intCast(sh.hc_h_local) else @intCast(mc.hidden_size);
    const H: usize = @intCast(mc.hidden_size);
    const HC: usize = @intCast(mc.hc_count);
    const HCH: usize = HC * H;
    const up_rows: usize = HC * H_loc;
    const R_hc: usize = @intCast(mc.hc_lowrank);
    const down_rows: usize = if (sh.hc_sharded) @intCast(sh.hc_r_local) else R_hc;
    if (up_rows == 0 or down_rows == 0 or R_hc == 0 or HCH == 0) return 0;
    const up_i8_b = std.mem.alignForward(usize, @max(up_rows * R_hc, 64), 128) + 256;
    const up_sc_b = std.mem.alignForward(usize, @max(up_rows * 4, 64), 128) + 256;
    const down_i8_b = std.mem.alignForward(usize, @max(down_rows * HCH, 64), 128) + 256;
    const down_sc_b = std.mem.alignForward(usize, @max(down_rows * 4, 64), 128) + 256;
    return 2 * @as(usize, @intCast(mc.num_hidden_layers)) * (up_i8_b + up_sc_b + down_i8_b + down_sc_b);
}

pub fn countLayerKinds(mc: *const model_config.ModelConfig) struct { ple: usize, gdn: usize, qsa: usize } {
    var ple: usize = 0;
    var gdn: usize = 0;
    var qsa: usize = 0;
    for (0..@as(usize, @intCast(mc.num_hidden_layers))) |l| {
        if (mc.isPleLayer(@intCast(l))) ple += 1;
        if (mc.isFullAttnLayer(@intCast(l))) qsa += 1 else gdn += 1;
    }
    return .{ .ple = ple, .gdn = gdn, .qsa = qsa };
}

pub fn computeKvBytesPerBlockTp(
    mc: *const model_config.ModelConfig,
    kv_mode: KvPagerMod.KvCacheMode,
    tp_world: u32,
    want_mtp: bool,
) u64 {
    const w: u32 = @max(@as(u32, 1), tp_world);
    const sh = types.Qwen4ShardingPlan.init(mc, w, 0) catch types.Qwen4ShardingPlan.init(mc, 1, 0) catch unreachable;
    const counts = countLayerKinds(mc);
    const qsa_layers: usize = counts.qsa + @as(usize, if (want_mtp) 1 else 0);
    const D: usize = @intCast(mc.head_dim);
    return @intCast(qsa_layers * KvPagerMod.bytesPerBlock(kv_mode, sh.h_kv_local, D, RadixMod.BLOCK_SIZE));
}

pub fn estimateServingVramFromConfig(
    mc: *const model_config.ModelConfig,
    base_weights_bytes: u64,
    max_seq: u32,
    max_chunk: u32,
    kv_mode: KvPagerMod.KvCacheMode,
    tp_world: u32,
    want_mtp: bool,
) !types.Qwen4VramEstimate {
    const w: u32 = @max(@as(u32, 1), tp_world);
    const counts = countLayerKinds(mc);
    const s_bytes = types.computePerSlotStateBytesTp(mc, counts.ple, counts.gdn, counts.qsa, @intCast(max_seq), kv_mode, w);
    const est_scratch = types.computeScratchVramBytesTp(mc, @intCast(max_seq), @intCast(max_chunk), 1, w);
    const snap_one = VramQwen4PrefixSnapshot.estimatePoolBytesTp(mc, counts.ple, counts.gdn, counts.qsa, @intCast(max_seq), 1, w);
    var est = types.Qwen4VramEstimate{
        .weights_bytes = base_weights_bytes,
        .per_slot_bytes = s_bytes,
        .scratch_bytes = est_scratch,
        .snapshot_slot_bytes = if (counts.qsa > 0) snap_one.fit_bytes else 0,
    };
    if (want_mtp) {
        est.weights_bytes += types.Qwen4MtpWeights.computeWeightVramBytes(mc, w) + 128 * 1024;
        const extra = try computeMtpVramExtra(mc, max_seq, max_chunk, kv_mode, w);
        est.per_slot_bytes += extra.per_slot_bytes;
        est.scratch_bytes += extra.scratch_bytes;
    }
    return est;
}

pub fn estimateServingVramFromPackTp(
    allocator: std.mem.Allocator,
    pack_path: []const u8,
    max_seq: u32,
    max_chunk: u32,
    moe_offload_vram_mb: usize,
    kv_mode: KvPagerMod.KvCacheMode,
    tp_world: u32,
) !types.Qwen4VramEstimate {
    var stream = try hix2pack.Hix2PackStream.open(allocator, pack_path, false, false);
    defer stream.deinit();
    const cfg_bytes = try stream.readEntryAlloc(allocator, "meta.config_json");
    defer allocator.free(cfg_bytes);
    const mc = try model_config.parseConfigJson(allocator, cfg_bytes);
    try pack_qwen4.validateQwen4KernelInvariants(&mc);

    const w: u32 = @max(@as(u32, 1), tp_world);
    const sh = try types.Qwen4ShardingPlan.init(&mc, w, 0);
    const offload_moe = (moe_offload_vram_mb > 0);
    const vis_bytes = visionVramBytes(&mc, stream.getEntry("vis.patch_w") != null);
    const w_bytes = types.computeWeightVramBytesTpEx(stream.entries, mc.n_routed_experts, offload_moe, w, sh.shard_qsa_kv, false) +
        vis_bytes +
        computeHcI8Overhead(&mc, sh) +
        (if (offload_moe) @as(u64, moe_offload_vram_mb) * 1024 * 1024 else 0);
    return try estimateServingVramFromConfig(&mc, w_bytes, max_seq, max_chunk, kv_mode, w, false);
}

pub fn packHasMtp(allocator: std.mem.Allocator, pack_path: []const u8) !bool {
    var stream = try hix2pack.Hix2PackStream.open(allocator, pack_path, false, false);
    defer stream.deinit();
    return stream.getEntry("mtp.fc_embedding") != null;
}

pub const MtpVramExtra = struct {
    per_slot_bytes: u64,
    scratch_bytes: u64,
};

pub fn computeMtpVramExtra(
    mc: *const model_config.ModelConfig,
    max_seq: u32,
    max_chunk: u32,
    kv_mode: KvPagerMod.KvCacheMode,
    tp_world: u32,
) !MtpVramExtra {
    const w: u32 = @max(@as(u32, 1), tp_world);
    const sh = try types.Qwen4ShardingPlan.init(mc, w, 0);
    const counts = countLayerKinds(mc);
    const H: usize = @intCast(mc.hidden_size);
    const HC: usize = @intCast(mc.hc_count);
    const HCH: usize = HC * H;
    const D: usize = @intCast(mc.head_dim);
    const c_gdn: usize = @intCast(sh.c_gdn_local);
    const h_v: usize = @intCast(sh.h_v_local);
    const d_k: usize = @intCast(sh.d_k);
    const d_v: usize = @intCast(sh.d_v);
    const i_comp: usize = @max(@as(usize, 1), @as(usize, @intCast(mc.indexer_compress_ratio)));
    const i_d: usize = @intCast(mc.indexer_head_dim);
    const ple_k_m1_dil: usize = @max(@as(usize, 1), @as(usize, @intCast(mc.ple_conv_kernel_size)) -| 1) * @as(usize, @intCast(@max(@as(u32, 1), mc.ngram_size)));
    const gdn_k_m1: usize = @max(@as(usize, 1), @as(usize, @intCast(mc.linear_conv_kernel_dim)) -| 1);
    const max_chunk_eff: usize = @max(@as(usize, 5), @as(usize, max_chunk));
    const max_seq_us: usize = @intCast(max_seq);
    const num_blks_per_seq: usize = (max_seq_us + RadixMod.BLOCK_SIZE - 1) / RadixMod.BLOCK_SIZE + 2;
    const qsa_specs = [_]KvPagerMod.KvLayerSpec{.{ .window = 0 }};

    const per_slot_kv = KvPagerMod.KvPager.requiredArenaBytes(
        kv_mode,
        &qsa_specs,
        1,
        num_blks_per_seq,
        max_seq_us,
        sh.h_kv_local,
        D,
    );
    const ring_sz = i_comp * i_d * 2;
    const comp_sz = (max_seq_us / i_comp + 2) * i_d * 2;
    const cooldown_s_sz = 32 * HCH * 2; // MtpRankRuntime.COOLDOWN_S_CAP
    const per_slot_extra =
        std.mem.alignForward(usize, HCH * 2, 256) + 256 +
        std.mem.alignForward(usize, ring_sz, 256) * 2 +
        std.mem.alignForward(usize, comp_sz, 256) +
        std.mem.alignForward(usize, cooldown_s_sz, 256) + 1280;

    const chunk_scratch = max_chunk_eff * (2 * H + 3 * HCH + @as(usize, sh.max_sh_inter_local)) * 2;
    const verify_scratch = 6 * (H * 2 + @as(usize, sh.vocab_local) * 4 + 12 + 64 * 8);
    const ple_st_sz = HCH * ple_k_m1_dil * 2;
    const gdn_cst_sz = c_gdn * gdn_k_m1 * 2;
    const gdn_rec_sz = h_v * d_v * d_k * 4;
    const fixed_snap_stride =
        counts.ple * std.mem.alignForward(usize, ple_st_sz, 256) +
        counts.gdn * (std.mem.alignForward(usize, gdn_cst_sz, 256) + std.mem.alignForward(usize, gdn_rec_sz, 256)) +
        counts.qsa * std.mem.alignForward(usize, ring_sz, 256);
    // Five shared target recurrent state banks (bank 1..5) for 6-bank verify in MtpRankRuntime.
    const rollback_snap_bytes: usize = 5 * (std.mem.alignForward(usize, fixed_snap_stride, 256) + 256);
    return .{
        .per_slot_bytes = @intCast(per_slot_kv + per_slot_extra),
        .scratch_bytes = @intCast(64 * 1024 + chunk_scratch + verify_scratch + rollback_snap_bytes + 4096),
    };
}

pub fn estimateServingVramFromPackTpWithSpec(
    allocator: std.mem.Allocator,
    pack_path: []const u8,
    max_seq: u32,
    max_chunk: u32,
    moe_offload_vram_mb: usize,
    kv_mode: KvPagerMod.KvCacheMode,
    tp_world: u32,
    want_mtp: bool,
) !types.Qwen4VramEstimate {
    var est = try estimateServingVramFromPackTp(allocator, pack_path, max_seq, max_chunk, moe_offload_vram_mb, kv_mode, tp_world);
    if (want_mtp) {
        var stream = try hix2pack.Hix2PackStream.open(allocator, pack_path, false, false);
        defer stream.deinit();
        const cfg_bytes = try stream.readEntryAlloc(allocator, "meta.config_json");
        defer allocator.free(cfg_bytes);
        const mc = try model_config.parseConfigJson(allocator, cfg_bytes);
        est.weights_bytes += types.Qwen4MtpWeights.computeWeightVramBytes(&mc, tp_world) + 128 * 1024;
        const extra = try computeMtpVramExtra(&mc, max_seq, max_chunk, kv_mode, tp_world);
        est.per_slot_bytes += extra.per_slot_bytes;
        est.scratch_bytes += extra.scratch_bytes;
    }
    return est;
}

pub fn addDFlash2VramEstimate(
    allocator: std.mem.Allocator,
    est: *types.Qwen4VramEstimate,
    pack_path: []const u8,
    max_seq: u32,
    max_chunk: u32,
    tp_world: u32,
    df_model_spec: ?[]const u8,
) !void {
    var stream = try hix2pack.Hix2PackStream.open(allocator, pack_path, false, false);
    defer stream.deinit();
    const cfg_bytes = try stream.readEntryAlloc(allocator, "meta.config_json");
    defer allocator.free(cfg_bytes);
    const mc = try model_config.parseConfigJson(allocator, cfg_bytes);
    const sh = try types.Qwen4ShardingPlan.init(&mc, @max(@as(u32, 1), tp_world), 0);

    var df_cfg = df_weights.DFlash2Config{};
    if (df_model_spec) |ms| {
        if (df_weights.resolveSpecPaths(allocator, ms)) |paths| {
            defer paths.deinit(allocator);
            if (paths.config_path) |cp| {
                if (df_weights.DFlash2Config.loadFromFile(allocator, cp)) |loaded_cfg| {
                    df_cfg = loaded_cfg;
                } else |_| {}
            }
        } else |_| {}
    }

    const use_w8 = df_weights.DFlash2Weights.resolveUseW8A16();
    est.weights_bytes += df_weights.DFlash2Weights.computeWeightVramBytes(df_cfg, use_w8);

    const win_blocks_per_seq: usize = (df_cfg.sliding_window + RadixMod.BLOCK_SIZE - 1) / RadixMod.BLOCK_SIZE;
    var kv_specs_buf: [16]KvPagerMod.KvLayerSpec = undefined;
    const L: usize = df_cfg.num_hidden_layers;
    for (0..L) |li| kv_specs_buf[li] = .{ .window = df_cfg.sliding_window };
    const per_slot_kv = KvPagerMod.KvPager.requiredArenaBytes(
        .fp16,
        kv_specs_buf[0..L],
        1,
        win_blocks_per_seq,
        max_seq,
        df_cfg.num_key_value_heads,
        df_cfg.head_dim,
    );
    est.per_slot_bytes += @intCast(per_slot_kv);

    const eff_chunk: u64 = @max(@as(u64, 8), @as(u64, max_chunk));
    const aux_bytes = eff_chunk * @as(u64, df_cfg.num_target_layers) * @as(u64, df_cfg.hidden_size) * 2;
    const verify_logits_bytes = @as(u64, df_cfg.block_size) * @as(u64, sh.vocab_local) * 4;
    const draft_logits_bytes = @as(u64, df_cfg.numDraftTokens()) * @as(u64, sh.vocab_local) * 4;
    const snap_and_scratch_bytes: u64 = 456 * 1024 * 1024;
    est.scratch_bytes += aux_bytes + verify_logits_bytes + draft_logits_bytes + snap_and_scratch_bytes;
}

test "computeMtpVramExtra scales per_slot_bytes with context length" {
    const mc = model_config.ModelConfig{
        .hidden_size = 2048,
        .hc_count = 4,
        .num_attention_heads = 16,
        .num_key_value_heads = 2,
        .head_dim = 256,
        .indexer_compress_ratio = 4,
        .indexer_head_dim = 128,
        .shared_expert_intermediate_size = 512,
        .vocab_size = 248320,
    };
    const e16 = try computeMtpVramExtra(&mc, 16384, 512, .fp16, 1);
    const e128 = try computeMtpVramExtra(&mc, 131072, 512, .fp16, 1);
    try std.testing.expect(e128.per_slot_bytes > e16.per_slot_bytes + 128 * 1024 * 1024);
    try std.testing.expectEqual(e16.scratch_bytes, e128.scratch_bytes);

    var mc40 = mc;
    mc40.arch = .qwen4_moe;
    mc40.num_hidden_layers = 40;
    mc40.full_attention_interval = 4;
    mc40.full_attn_layer_mask = 0x88_8888_8888;
    mc40.ple_layer_id = 2;
    mc40.linear_num_key_heads = 16;
    mc40.linear_num_value_heads = 32;
    mc40.linear_key_head_dim = 128;
    mc40.linear_value_head_dim = 128;
    mc40.linear_conv_kernel_dim = 4;
    mc40.ple_conv_kernel_size = 4;
    mc40.ngram_size = 3;
    const est_no_mtp = try estimateServingVramFromConfig(&mc40, 19_000_000_000, 131072, 768, .int8_per32, 1, false);
    const est_with_mtp = try estimateServingVramFromConfig(&mc40, 19_000_000_000, 131072, 768, .int8_per32, 1, true);
    try std.testing.expect(est_no_mtp.snapshot_slot_bytes > 80 * 1024 * 1024);
    try std.testing.expectEqual(est_no_mtp.snapshot_slot_bytes, est_with_mtp.snapshot_slot_bytes);
    // Optional snapshots must not be folded into required scratch_bytes
    try std.testing.expect(est_no_mtp.scratch_bytes < 700 * 1024 * 1024);
    // MTP 3 rollback banks (~185 MiB) must be reflected above non-MTP scratch
    try std.testing.expect(est_with_mtp.scratch_bytes > est_no_mtp.scratch_bytes + 180 * 1024 * 1024);

    // Vision weight+act budget on Qwen4 defaults must not double-count block bytes (~925 MiB, not ~1.7 GiB)
    const vis_b = visionVramBytes(&mc40, true);
    try std.testing.expect(vis_b > 800 * 1024 * 1024 and vis_b < 1100 * 1024 * 1024);
    try std.testing.expectEqual(@as(u64, 0), visionVramBytes(&mc40, false));
}

pub const LoadProfile = struct {
    open_mmap_ns: u64 = 0,
    embed_lm_ns: u64 = 0,
    ple_ns: u64 = 0,
    hc_quant_ns: u64 = 0,
    attn_ns: u64 = 0,
    moe_read_ns: u64 = 0,
    moe_slice_ns: u64 = 0,
    upload_ns: u64 = 0,
    mtp_ns: u64 = 0,
    rank_total_ns: u64 = 0,
    upload_bytes: u64 = 0,
};

pub const SharedPackOptions = struct {
    shared_mmap: ?[]const u8 = null,
};

const QuantBlobShard = union(enum) {
    full,
    row_shard: struct { row_lo: u32, row_count: u32 },
    row_ranges: []const hi2_v6.RowRange,
    k_shard: struct { k_lo: u32, k_slice: u32 },
    split_half_row_shard: struct { half_rows: u32, part_off: u32, part_len: u32 },
    expert_shard: struct { ep_world: u32, ep_rank: u32 },
};

const MtpTensorValues = struct {
    vals: []const u16,
    owned: ?[]u16 = null,

    fn deinit(self: MtpTensorValues, allocator: std.mem.Allocator) void {
        if (self.owned) |buf| allocator.free(buf);
    }
};

const PackView = struct {
    bytes: []const u8,
    owned_alloc: ?[]align(64) u8,

    fn deinit(self: PackView, allocator: std.mem.Allocator) void {
        if (self.owned_alloc) |buf| allocator.free(buf);
    }
};

pub fn shouldUsePackMmap(stream: *const hix2pack.Hix2PackStream) bool {
    if (std.c.getenv("HIX2_PACK_MMAP")) |raw| {
        const s = std.mem.sliceTo(raw, 0);
        if (std.mem.eql(u8, s, "0")) return false;
        if (std.mem.eql(u8, s, "1")) return true;
    }
    return !stream.drop_page_cache;
}

fn elapsedNsSince(t0: i128) u64 {
    const dt = util.nowNs() - t0;
    return if (dt > 0) @intCast(dt) else 0;
}

fn prefaultRangeWorker(views: []const ngram.ShardInt8View, lo: usize, hi: usize) void {
    var acc: u8 = 0;
    for (views[lo..hi]) |v| {
        const i8_bytes = std.mem.sliceAsBytes(v.row_i8);
        var off: usize = 0;
        while (off < i8_bytes.len) : (off += 4096) {
            acc +%= @as(*const volatile u8, @ptrCast(i8_bytes.ptr + off)).*;
        }
        const sc_bytes = std.mem.sliceAsBytes(v.row_scale_f16);
        off = 0;
        while (off < sc_bytes.len) : (off += 4096) {
            acc +%= @as(*const volatile u8, @ptrCast(sc_bytes.ptr + off)).*;
        }
    }
    std.mem.doNotOptimizeAway(acc);
}

fn prefaultPleShardsParallel(views: []const ngram.ShardInt8View, total_bytes: u64) void {
    if (views.len == 0 or total_bytes < 1024 * 1024) return;
    if (std.c.getenv("HIX2_PLE_PREFAULT")) |raw| {
        if (std.mem.eql(u8, std.mem.sliceTo(raw, 0), "0")) return;
    }
    const max_workers: usize = @min(views.len, 12);
    if (max_workers <= 1) {
        prefaultRangeWorker(views, 0, views.len);
        return;
    }
    var thrs: [12]?std.Thread = @splat(null);
    const chunk = (views.len + max_workers - 1) / max_workers;
    for (0..max_workers) |wi| {
        const lo = wi * chunk;
        if (lo >= views.len) break;
        const hi = @min(views.len, lo + chunk);
        thrs[wi] = std.Thread.spawn(.{}, prefaultRangeWorker, .{ views, lo, hi }) catch {
            prefaultRangeWorker(views, lo, hi);
            continue;
        };
    }
    for (thrs) |t_opt| {
        if (t_opt) |t| t.join();
    }
}

const PleReadJob = struct {
    i8_ent: *const hix2pack.Hix2PackEntry,
    sc_ent: *const hix2pack.Hix2PackEntry,
    i8_buf: []align(64) u8,
    sc_buf: []align(64) u8,
};

const PleReadCtx = struct {
    stream: *const hix2pack.Hix2PackStream,
    jobs: []const PleReadJob,
    err_flag: std.atomic.Value(bool) = .init(false),
};

fn pleReadWorker(ctx: *PleReadCtx, lo: usize, hi: usize) void {
    for (ctx.jobs[lo..hi]) |job| {
        ctx.stream.readEntryIntoPread(job.i8_ent, job.i8_buf) catch {
            ctx.err_flag.store(true, .release);
            return;
        };
        ctx.stream.readEntryIntoPread(job.sc_ent, job.sc_buf) catch {
            ctx.err_flag.store(true, .release);
            return;
        };
        if (ctx.stream.drop_page_cache) {
            ctx.stream.dropEntryPageCache(job.i8_ent);
            ctx.stream.dropEntryPageCache(job.sc_ent);
        }
    }
}

pub const Qwen4Weights = struct {
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    dev_idx: u32 = 0,
    tp_world: u32 = 1,
    tp_rank: u32 = 0,
    sh: types.Qwen4ShardingPlan,
    mc: model_config.ModelConfig,
    stream: ?hix2pack.Hix2PackStream,
    mapped_pack: ?[]const u8 = null,
    owned_mmap: ?[]align(4096) const u8 = null,
    profile: LoadProfile = .{},
    active_read_ns: ?*u64 = null,
    active_slice_ns: ?*u64 = null,
    ple_storage: ngram.PleStorageMode,
    ple_total_bytes: u64,
    weights_arena: arena_mod.VramArena,
    is_real_weights: bool,
    has_vision: bool = false,
    mtp: ?types.Qwen4MtpWeights = null,

    embed_row_i8: arena_mod.VramSlice,
    embed_row_scale: arena_mod.VramSlice,
    final_hc_norm: arena_mod.VramSlice,
    final_hc_down: arena_mod.VramSlice,
    final_hc_up: arena_mod.VramSlice,
    lm_head: types.V5WeightHandle,

    layers: []types.LayerWeights,
    num_ple_layers: usize,
    num_gdn_layers: usize,
    num_qsa_layers: usize,
    q_copy: ?hal.QueueHandle = null,
    expert_pager: ?expert_pager.MoeExpertPager = null,

    fn readPackEntry(self: *const Qwen4Weights, name: []const u8) ![]align(64) u8 {
        const s = &(self.stream.?);
        if (self.mapped_pack) |mp| {
            const e = s.getEntry(name) orelse return error.MissingEntry;
            const abs_off: usize = @intCast(s.header.payload_offset + e.data_offset);
            const len: usize = @intCast(e.byte_len);
            if (abs_off + len > mp.len) return error.InvalidPackLayout;
            const buf = try self.allocator.alignedAlloc(u8, .fromByteUnits(64), len);
            @memcpy(buf, mp[abs_off..][0..len]);
            return buf;
        }
        if (self.tp_world > 1 and self.tp_rank + 1 < self.tp_world) {
            return try s.readEntryAlloc(self.allocator, name);
        }
        return try s.readEntryAllocDropCache(self.allocator, name);
    }

    fn readPackView(self: *const Qwen4Weights, name: []const u8) !PackView {
        const t0 = util.nowNs();
        defer if (self.active_read_ns) |acc| {
            acc.* += elapsedNsSince(t0);
        };
        const s = &(self.stream.?);
        if (self.mapped_pack) |mp| {
            const e = s.getEntry(name) orelse return error.MissingEntry;
            const abs_off: usize = @intCast(s.header.payload_offset + e.data_offset);
            const len: usize = @intCast(e.byte_len);
            if (abs_off + len > mp.len) return error.InvalidPackLayout;
            const slice = mp[abs_off..][0..len];
            if ((@intFromPtr(slice.ptr) & 63) == 0) {
                return .{ .bytes = slice, .owned_alloc = null };
            }
        }
        const buf = try self.readPackEntry(name);
        return .{ .bytes = buf, .owned_alloc = buf };
    }

    fn uploadSlice(self: *Qwen4Weights, bytes: []const u8, alignment: usize) !arena_mod.VramSlice {
        const t0 = util.nowNs();
        const sl = try self.weights_arena.allocUpload(self.device, bytes, alignment);
        self.profile.upload_ns += elapsedNsSince(t0);
        self.profile.upload_bytes += bytes.len;
        return sl;
    }

    fn uploadEntry(self: *Qwen4Weights, name: []const u8) !arena_mod.VramSlice {
        const v = try self.readPackView(name);
        defer v.deinit(self.allocator);
        return try self.uploadSlice(v.bytes, 128);
    }

    fn readMtpRawF16Bytes(
        self: *Qwen4Weights,
        src_opt: ?*st_dir.MtpTensorSource,
        hf_name: []const u8,
        pack_name: []const u8,
        expected_elems: usize,
    ) ![]u16 {
        if (src_opt) |ms| {
            const vals = try ms.loadTensorAsF16U16(self.allocator, hf_name);
            errdefer self.allocator.free(vals);
            if (vals.len != expected_elems) return error.ShapeMismatch;
            return vals;
        }
        const ent = self.stream.?.getEntry(pack_name) orelse return error.MissingPackEntry;
        if (ent.byte_len != expected_elems * 2) return error.ShapeMismatch;
        const v = try self.readPackView(pack_name);
        defer v.deinit(self.allocator);
        const out = try self.allocator.alloc(u16, expected_elems);
        @memcpy(std.mem.sliceAsBytes(out), v.bytes);
        return out;
    }

    fn quantizeAndUploadMtpW8(
        self: *Qwen4Weights,
        vals: []const u16,
        rows: usize,
        cols: usize,
    ) !types.MtpW8Weight {
        std.debug.assert(vals.len == rows * cols);
        const q_u8 = try self.allocator.alloc(u8, rows * cols);
        defer self.allocator.free(q_u8);
        const scales = try self.allocator.alloc(f32, rows);
        defer self.allocator.free(scales);

        for (0..rows) |r_i| {
            const row = vals[r_i * cols ..][0..cols];
            var amax: f32 = 0.0;
            for (row) |hb| {
                const v: f32 = @floatCast(@as(f16, @bitCast(hb)));
                const av = @abs(v);
                if (av > amax) amax = av;
            }
            const sc: f32 = if (amax > 0.0) amax / 127.0 else 0.0;
            const inv: f32 = if (amax > 0.0) 127.0 / amax else 0.0;
            scales[r_i] = sc;
            const dst_row = q_u8[r_i * cols ..][0..cols];
            for (row, 0..) |hb, c_i| {
                const v: f32 = @floatCast(@as(f16, @bitCast(hb)));
                const qi: i32 = @intFromFloat(std.math.clamp(@round(v * inv), -127.0, 127.0));
                dst_row[c_i] = @intCast(qi + 128);
            }
        }
        return .{
            .q_u8 = try self.weights_arena.allocUpload(self.device, q_u8, 256),
            .row_scale = try self.weights_arena.allocUpload(self.device, std.mem.sliceAsBytes(scales), 256),
            .rows = @intCast(rows),
            .cols = @intCast(cols),
        };
    }

    fn sliceMtpTensor(
        self: *Qwen4Weights,
        src_opt: ?*st_dir.MtpTensorSource,
        hf_name: []const u8,
        pack_name: []const u8,
        total_rows: usize,
        total_cols: usize,
        row_off: usize,
        row_cnt: usize,
        col_off: usize,
        col_cnt: usize,
    ) !MtpTensorValues {
        const vals = try self.readMtpRawF16Bytes(src_opt, hf_name, pack_name, total_rows * total_cols);
        if (row_off == 0 and row_cnt == total_rows and col_off == 0 and col_cnt == total_cols) {
            return .{ .vals = vals, .owned = vals };
        }
        if (col_off == 0 and col_cnt == total_cols) {
            return .{
                .vals = vals[row_off * total_cols .. (row_off + row_cnt) * total_cols],
                .owned = vals,
            };
        }
        const sliced = self.allocator.alloc(u16, row_cnt * col_cnt) catch |err| {
            self.allocator.free(vals);
            return err;
        };
        for (0..row_cnt) |r_i| {
            @memcpy(sliced[r_i * col_cnt ..][0..col_cnt], vals[(row_off + r_i) * total_cols + col_off ..][0..col_cnt]);
        }
        self.allocator.free(vals);
        return .{ .vals = sliced, .owned = sliced };
    }

    fn uploadMtpTensorW8(
        self: *Qwen4Weights,
        src_opt: ?*st_dir.MtpTensorSource,
        hf_name: []const u8,
        pack_name: []const u8,
        rows: usize,
        cols: usize,
    ) !types.MtpW8Weight {
        const sliced = try self.sliceMtpTensor(src_opt, hf_name, pack_name, rows, cols, 0, rows, 0, cols);
        defer sliced.deinit(self.allocator);
        return self.quantizeAndUploadMtpW8(sliced.vals, rows, cols);
    }

    fn uploadMtpTensorRowSliceW8(
        self: *Qwen4Weights,
        src_opt: ?*st_dir.MtpTensorSource,
        hf_name: []const u8,
        pack_name: []const u8,
        total_rows: usize,
        cols: usize,
        row_off: usize,
        row_cnt: usize,
    ) !types.MtpW8Weight {
        const sliced = try self.sliceMtpTensor(src_opt, hf_name, pack_name, total_rows, cols, row_off, row_cnt, 0, cols);
        defer sliced.deinit(self.allocator);
        return self.quantizeAndUploadMtpW8(sliced.vals, row_cnt, cols);
    }

    fn uploadMtpTensorColSliceW8(
        self: *Qwen4Weights,
        src_opt: ?*st_dir.MtpTensorSource,
        hf_name: []const u8,
        pack_name: []const u8,
        rows: usize,
        total_cols: usize,
        col_off: usize,
        col_cnt: usize,
    ) !types.MtpW8Weight {
        const sliced = try self.sliceMtpTensor(src_opt, hf_name, pack_name, rows, total_cols, 0, rows, col_off, col_cnt);
        defer sliced.deinit(self.allocator);
        return self.quantizeAndUploadMtpW8(sliced.vals, rows, col_cnt);
    }

    fn sliceMtpExpertsW13(
        self: *Qwen4Weights,
        src_opt: ?*st_dir.MtpTensorSource,
        n_exp: usize,
        inter: usize,
        H: usize,
        part_off: usize,
        inter_local: usize,
    ) !MtpTensorValues {
        const vals = try self.readMtpRawF16Bytes(src_opt, "mtp.layers.0.mlp.experts.gate_up_proj", "mtp.L0.moe.w13", n_exp * 2 * inter * H);
        if (part_off == 0 and inter_local == inter) {
            return .{ .vals = vals, .owned = vals };
        }
        const sliced = self.allocator.alloc(u16, n_exp * 2 * inter_local * H) catch |err| {
            self.allocator.free(vals);
            return err;
        };
        for (0..n_exp) |e| {
            const src_e = vals[e * 2 * inter * H ..][0 .. 2 * inter * H];
            const dst_e = sliced[e * 2 * inter_local * H ..][0 .. 2 * inter_local * H];
            @memcpy(dst_e[0 .. inter_local * H], src_e[part_off * H ..][0 .. inter_local * H]);
            @memcpy(dst_e[inter_local * H .. 2 * inter_local * H], src_e[(inter + part_off) * H ..][0 .. inter_local * H]);
        }
        self.allocator.free(vals);
        return .{ .vals = sliced, .owned = sliced };
    }

    fn uploadMtpExpertsW13W8(
        self: *Qwen4Weights,
        src_opt: ?*st_dir.MtpTensorSource,
        n_exp: usize,
        inter: usize,
        H: usize,
        part_off: usize,
        inter_local: usize,
    ) !types.MtpW8Weight {
        const sliced = try self.sliceMtpExpertsW13(src_opt, n_exp, inter, H, part_off, inter_local);
        defer sliced.deinit(self.allocator);
        return self.quantizeAndUploadMtpW8(sliced.vals, n_exp * 2 * inter_local, H);
    }

    fn sliceMtpExpertsW2(
        self: *Qwen4Weights,
        src_opt: ?*st_dir.MtpTensorSource,
        n_exp: usize,
        H: usize,
        inter: usize,
        k_lo: usize,
        inter_local: usize,
    ) !MtpTensorValues {
        const vals = try self.readMtpRawF16Bytes(src_opt, "mtp.layers.0.mlp.experts.down_proj", "mtp.L0.moe.w2", n_exp * H * inter);
        if (k_lo == 0 and inter_local == inter) {
            return .{ .vals = vals, .owned = vals };
        }
        const sliced = self.allocator.alloc(u16, n_exp * H * inter_local) catch |err| {
            self.allocator.free(vals);
            return err;
        };
        for (0..n_exp) |e| {
            for (0..H) |r_i| {
                const src_off = (e * H + r_i) * inter + k_lo;
                const dst_off = (e * H + r_i) * inter_local;
                @memcpy(sliced[dst_off..][0..inter_local], vals[src_off..][0..inter_local]);
            }
        }
        self.allocator.free(vals);
        return .{ .vals = sliced, .owned = sliced };
    }

    fn uploadMtpExpertsW2W8(
        self: *Qwen4Weights,
        src_opt: ?*st_dir.MtpTensorSource,
        n_exp: usize,
        H: usize,
        inter: usize,
        k_lo: usize,
        inter_local: usize,
    ) !types.MtpW8Weight {
        const sliced = try self.sliceMtpExpertsW2(src_opt, n_exp, H, inter, k_lo, inter_local);
        defer sliced.deinit(self.allocator);
        return self.quantizeAndUploadMtpW8(sliced.vals, n_exp * H, inter_local);
    }

    fn quantizeQ4LmGroup(vals_f: *const [128]f32, dst_q4_grp: *[64]u8, dst_sc: *u16) void {
        var g_amax: f32 = 0.0;
        for (vals_f) |wf| {
            const av = @abs(wf);
            if (av > g_amax) g_amax = av;
        }
        const g_sc_h: f16 = @floatCast(if (g_amax > 0.0) g_amax / 7.0 else 0.0);
        dst_sc.* = @bitCast(g_sc_h);
        const g_sc_f: f32 = @floatCast(g_sc_h);
        const inv_g: f32 = if (g_sc_f != 0.0) (1.0 / g_sc_f) else 0.0;
        var sub: usize = 0;
        while (sub < 128) : (sub += 8) {
            const out_b = (sub >> 1);
            for (0..4) |b| {
                const q0: i32 = @intFromFloat(std.math.clamp(@round(vals_f[sub + b] * inv_g), -7.0, 7.0));
                const q1: i32 = @intFromFloat(std.math.clamp(@round(vals_f[sub + 4 + b] * inv_g), -7.0, 7.0));
                const p0: u8 = @intCast(q0 + 8);
                const p1: u8 = @intCast(q1 + 8);
                dst_q4_grp[out_b + b] = p0 | (p1 << 4);
            }
        }
    }

    fn buildQ4ShadowLmHeadV6(self: *Qwen4Weights) !?types.MtpQ4Weight {
        const H: usize = @intCast(self.mc.hidden_size);
        if (H == 0 or H > 4096 or (H & 127) != 0) return null;
        const v = try self.readPackView("lm_head.hi2v6blob");
        defer v.deinit(self.allocator);
        const raw = v.bytes;
        const hdr = hi2_v6.parseBlobHeader(raw) catch return null;
        if (hdr.num_slices != 1 or hdr.rot_out != 1 or
            (hdr.rot_in != 128 and hdr.rot_in != 0) or
            hdr.col_seed != hi2_v6.SEED_COL or hdr.k_pad != H or
            (hdr.r_slice % hi2_v6.TILE_H_V6) != 0 or (H % hi2_v6.TILE_W_V6) != 0)
        {
            return null;
        }
        const row_start: usize = @as(usize, self.sh.lm_block_lo) * hi2_v5.ROW_GROUP;
        const v_loc: usize = self.sh.vocab_local;
        if (v_loc == 0 or row_start + v_loc > hdr.r_slice) return null;

        const is_soa = (hdr.flags & hi2_v6.BLOB_FLAG_SOA) != 0;
        const has_cb3 = (hdr.flags & hi2_v6.BLOB_FLAG_HAS_CB3) != 0 and hdr.cb3_words_off != 0;
        const has_blk_scale = (hdr.flags & hi2_v6.BLOB_FLAG_HAS_BLK_SCALE) != 0 and hdr.blk_k > 0 and hdr.blk_scale_off != 0;
        if (is_soa and (hdr.uniform_cid < 0 or hdr.n_words == 0 or hdr.n_words > 64)) return null;

        const src_codes: [*]const u32 = @ptrCast(@alignCast(raw.ptr + @as(usize, @intCast(hdr.codes_off))));
        const src_rs: [*]const f32 = @ptrCast(@alignCast(raw.ptr + @as(usize, @intCast(hdr.row_scale_off))));
        const src_bs: ?[*]const u16 = if (has_blk_scale)
            @ptrCast(@alignCast(raw.ptr + @as(usize, @intCast(hdr.blk_scale_off))))
        else
            null;
        const n_blk_k: usize = if (has_blk_scale) H / hdr.blk_k else 0;
        const tile_off: ?[*]const u32 = if (!is_soa)
            @ptrCast(@alignCast(raw.ptr + @as(usize, @intCast(hdr.tile_off_off))))
        else
            null;
        const tile_cid: ?[*]const u8 = if (!is_soa)
            raw.ptr + @as(usize, @intCast(hdr.tile_cid_off))
        else
            null;

        var cb3_a: ?[8]i8 = null;
        var cb3_b: ?[8]i8 = null;
        if (has_cb3) {
            const cb_ptr: [*]const i8 = @ptrCast(raw.ptr + @as(usize, @intCast(hdr.cb3_words_off)));
            cb3_a = cb_ptr[0..8].*;
            cb3_b = cb_ptr[8..16].*;
        }

        const n_groups: usize = H >> 7;
        const n_kt: usize = H / hi2_v6.TILE_W_V6;
        const nw: usize = hdr.n_words;
        const is_plain8_soa = is_soa and (hdr.uniform_cid == hi2_v6.PLAIN8_CODE_ID);

        const w_q4 = try self.allocator.alloc(u8, v_loc * (H >> 1));
        defer self.allocator.free(w_q4);
        const w_scale = try self.allocator.alloc(u16, v_loc * n_groups);
        defer self.allocator.free(w_scale);

        const rt0: usize = row_start / hi2_v6.TILE_H_V6;
        const rt1: usize = (row_start + v_loc + hi2_v6.TILE_H_V6 - 1) / hi2_v6.TILE_H_V6;
        var tile_words: [64]u32 = undefined;
        var tile_i8: [hi2_v6.TILE_ELEMS_V6]i8 = undefined;
        var tile_group_i8: [hi2_v6.TILE_H_V6][128]i8 = undefined;
        var vals_f: [128]f32 = undefined;

        for (rt0..rt1) |rt| {
            const rt_code_base = rt * n_kt * nw;
            for (0..n_groups) |grp| {
                const kt_base = grp * 8;
                for (0..8) |tk| {
                    const kt = kt_base + tk;
                    if (is_plain8_soa) {
                        for (0..64) |t| {
                            const w = src_codes[rt_code_base + t * n_kt + kt];
                            const tr = t >> 2;
                            const tc0 = tk * 16 + (t & 3) * 4;
                            inline for (0..4) |b| {
                                const v_raw: i8 = @bitCast(@as(u8, @truncate(w >> (b * 8))));
                                tile_group_i8[tr][tc0 + b] = if (v_raw == -128) -127 else v_raw;
                            }
                        }
                    } else {
                        if (is_soa) {
                            for (0..nw) |wi| {
                                tile_words[wi] = src_codes[rt_code_base + wi * n_kt + kt];
                            }
                            try hi2_v6.decodeTileV6(
                                @intCast(hdr.uniform_cid),
                                tile_words[0..nw],
                                cb3_a,
                                cb3_b,
                                false,
                                &tile_i8,
                            );
                        } else {
                            const tid = rt * n_kt + kt;
                            const w0 = tile_off.?[tid];
                            const w1 = tile_off.?[tid + 1];
                            try hi2_v6.decodeTileV6(
                                tile_cid.?[tid],
                                src_codes[w0..w1],
                                cb3_a,
                                cb3_b,
                                false,
                                &tile_i8,
                            );
                        }
                        for (0..hi2_v6.TILE_H_V6) |tr| {
                            @memcpy(tile_group_i8[tr][tk * 16 ..][0..16], tile_i8[tr * 16 ..][0..16]);
                        }
                    }
                }

                for (0..hi2_v6.TILE_H_V6) |tr| {
                    const r_abs = rt * hi2_v6.TILE_H_V6 + tr;
                    if (r_abs < row_start or r_abs >= row_start + v_loc) continue;
                    const r_i = r_abs - row_start;
                    const rs = src_rs[r_abs];
                    const dst_q4_row = w_q4[r_i * (H >> 1) ..][0..(H >> 1)];
                    const dst_sc_row = w_scale[r_i * n_groups ..][0..n_groups];
                    if (src_bs) |bs| {
                        const bs_row = bs + r_abs * n_blk_k;
                        const blk_k: usize = hdr.blk_k;
                        for (0..128) |j| {
                            const bs_f: f32 = @floatCast(@as(f16, @bitCast(bs_row[(grp * 128 + j) / blk_k])));
                            vals_f[j] = @as(f32, @floatFromInt(tile_group_i8[tr][j])) * rs * bs_f;
                        }
                    } else {
                        for (0..128) |j| {
                            vals_f[j] = @as(f32, @floatFromInt(tile_group_i8[tr][j])) * rs;
                        }
                    }
                    quantizeQ4LmGroup(&vals_f, dst_q4_row[grp * 64 ..][0..64], &dst_sc_row[grp]);
                }
            }
        }

        return .{
            .w_q4 = try self.weights_arena.allocUpload(self.device, w_q4, 256),
            .w_scale = try self.weights_arena.allocUpload(self.device, std.mem.sliceAsBytes(w_scale), 256),
            .vocab_local = @intCast(v_loc),
            .hidden_size = @intCast(H),
            .col_off = hdr.col_off,
            .rot_in = hdr.rot_in,
        };
    }

    fn buildQ4ShadowLmHead(self: *Qwen4Weights) !?types.MtpQ4Weight {
        if (self.mc.quant_format.isHi2V6()) return try self.buildQ4ShadowLmHeadV6();
        if (self.mc.quant_format != .hi2_v5_0) return null;
        const H: usize = @intCast(self.mc.hidden_size);
        if (H == 0 or H > 4096 or (H & 127) != 0) return null;
        const v = try self.readPackView("lm_head.hi2v5blob");
        defer v.deinit(self.allocator);
        const raw = v.bytes;
        if (raw.len < @sizeOf(hi2_v5.Hi2V5BlobHeader) + @sizeOf(hi2_v5.Hi2V5BlobRecord)) return null;
        const hdr: *const hi2_v5.Hi2V5BlobHeader = @ptrCast(@alignCast(raw.ptr));
        if (!std.mem.eql(u8, &hdr.magic, &hi2_v5.HI2_V5_BLOB_MAGIC) or hdr.num_experts != 1) return null;
        const rec: *const hi2_v5.Hi2V5BlobRecord = @ptrCast(@alignCast(raw.ptr + @sizeOf(hi2_v5.Hi2V5BlobHeader)));
        if (rec.rot_out != 1 or rec.inv_col_scale_off != 0 or (rec.rot_in != 128 and rec.rot_in != 0) or rec.k_cols != H) {
            return null;
        }
        const row_start: usize = @as(usize, self.sh.lm_block_lo) * hi2_v5.ROW_GROUP;
        const v_loc: usize = self.sh.vocab_local;
        if (v_loc == 0 or row_start + v_loc > rec.r_total) return null;

        var cb2: [4]i8 = undefined;
        for (0..4) |i| cb2[i] = @bitCast(@as(u8, @intCast((rec.cb2_i8 >> @intCast(i * 8)) & 0xFF)));
        var cb3: [8]i8 = undefined;
        for (0..4) |m| {
            cb3[4 + m] = @bitCast(@as(u8, @intCast((rec.cb3_i8_pos >> @intCast(m * 8)) & 0xFF)));
            cb3[3 - m] = @bitCast(@as(u8, @intCast((rec.cb3_i8_neg >> @intCast(m * 8)) & 0xFF)));
        }
        var cb4: [16]i8 = undefined;
        for (0..4) |wi| {
            for (0..4) |bi| {
                cb4[wi * 4 + bi] = @bitCast(@as(u8, @intCast((rec.cb4_i8[wi] >> @intCast(bi * 8)) & 0xFF)));
            }
        }

        const src_bo: [*]const u32 = @ptrCast(@alignCast(raw.ptr + @as(usize, @intCast(rec.block_off_off))));
        const src_bnb = raw.ptr + @as(usize, @intCast(rec.block_nbits_off));
        const src_codes: [*]const u32 = @ptrCast(@alignCast(raw.ptr + @as(usize, @intCast(rec.codes_off))));
        const src_rs: [*]const f32 = @ptrCast(@alignCast(raw.ptr + @as(usize, @intCast(rec.row_scale_off))));

        const n_groups: usize = H >> 7;
        const w_q4 = try self.allocator.alloc(u8, v_loc * (H >> 1));
        defer self.allocator.free(w_q4);
        const w_scale = try self.allocator.alloc(u16, v_loc * n_groups);
        defer self.allocator.free(w_scale);
        const row_words = try self.allocator.alloc(u32, H);
        defer self.allocator.free(row_words);
        const row_codes = try self.allocator.alloc(u8, H);
        defer self.allocator.free(row_codes);

        for (0..v_loc) |r_i| {
            const r_abs = row_start + r_i;
            const g = r_abs / hi2_v5.ROW_GROUP;
            const lr = r_abs % hi2_v5.ROW_GROUP;
            const nb = src_bnb[g];
            const wr = try hi2_v5.rowWordsV5(@intCast(H), nb);
            const blk_base = src_bo[g];
            for (0..wr) |wi| {
                row_words[wi] = src_codes[blk_base + wi * hi2_v5.ROW_GROUP + lr];
            }
            try hi2_v5.unpackCodesV5(row_words[0..wr], nb, row_codes);
            const rs = src_rs[r_abs];
            const dst_q4_row = w_q4[r_i * (H >> 1) ..][0..(H >> 1)];
            const dst_sc_row = w_scale[r_i * n_groups ..][0..n_groups];

            for (0..n_groups) |grp| {
                const c0 = grp * 128;
                var vals_f: [128]f32 = undefined;
                for (0..128) |j| {
                    const code = row_codes[c0 + j];
                    const w_i8: i8 = switch (nb) {
                        2 => cb2[code],
                        3 => cb3[code],
                        4 => cb4[code],
                        8 => @bitCast(code),
                        else => return error.UnsupportedNbits,
                    };
                    vals_f[j] = @as(f32, @floatFromInt(w_i8)) * rs;
                }
                quantizeQ4LmGroup(&vals_f, dst_q4_row[grp * 64 ..][0..64], &dst_sc_row[grp]);
            }
        }
        return .{
            .w_q4 = try self.weights_arena.allocUpload(self.device, w_q4, 256),
            .w_scale = try self.weights_arena.allocUpload(self.device, std.mem.sliceAsBytes(w_scale), 256),
            .vocab_local = @intCast(v_loc),
            .hidden_size = @intCast(H),
            .col_off = rec.col_off,
            .rot_in = rec.rot_in,
        };
    }

    fn uploadMtpTensor(
        self: *Qwen4Weights,
        src_opt: ?*st_dir.MtpTensorSource,
        hf_name: []const u8,
        pack_name: []const u8,
        expected_elems: usize,
    ) !arena_mod.VramSlice {
        if (src_opt == null) {
            const ent = self.stream.?.getEntry(pack_name) orelse return error.MissingPackEntry;
            if (ent.byte_len != expected_elems * 2) return error.ShapeMismatch;
            return try self.uploadEntry(pack_name);
        }
        const sliced = try self.sliceMtpTensor(src_opt, hf_name, pack_name, 1, expected_elems, 0, 1, 0, expected_elems);
        defer sliced.deinit(self.allocator);
        return try self.weights_arena.allocUpload(self.device, std.mem.sliceAsBytes(sliced.vals), 128);
    }

    fn uploadMtpTensorRowSlice(
        self: *Qwen4Weights,
        src_opt: ?*st_dir.MtpTensorSource,
        hf_name: []const u8,
        pack_name: []const u8,
        total_rows: usize,
        cols: usize,
        row_off: usize,
        row_cnt: usize,
    ) !arena_mod.VramSlice {
        if (row_off == 0 and row_cnt == total_rows) {
            return try self.uploadMtpTensor(src_opt, hf_name, pack_name, total_rows * cols);
        }
        if (src_opt == null) {
            const ent = self.stream.?.getEntry(pack_name) orelse return error.MissingPackEntry;
            if (ent.byte_len != total_rows * cols * 2) return error.ShapeMismatch;
            return try self.uploadEntryByteRange(pack_name, row_off * cols * 2, row_cnt * cols * 2);
        }
        const sliced_vals = try self.sliceMtpTensor(src_opt, hf_name, pack_name, total_rows, cols, row_off, row_cnt, 0, cols);
        defer sliced_vals.deinit(self.allocator);
        return try self.weights_arena.allocUpload(self.device, std.mem.sliceAsBytes(sliced_vals.vals), 128);
    }

    fn uploadMtpTensorColSlice(
        self: *Qwen4Weights,
        src_opt: ?*st_dir.MtpTensorSource,
        hf_name: []const u8,
        pack_name: []const u8,
        rows: usize,
        total_cols: usize,
        col_off: usize,
        col_cnt: usize,
    ) !arena_mod.VramSlice {
        if (col_off == 0 and col_cnt == total_cols) {
            return try self.uploadMtpTensor(src_opt, hf_name, pack_name, rows * total_cols);
        }
        const sliced = try self.sliceMtpTensor(src_opt, hf_name, pack_name, rows, total_cols, 0, rows, col_off, col_cnt);
        defer sliced.deinit(self.allocator);
        return try self.weights_arena.allocUpload(self.device, std.mem.sliceAsBytes(sliced.vals), 128);
    }

    fn uploadMtpExpertsW13(
        self: *Qwen4Weights,
        src_opt: ?*st_dir.MtpTensorSource,
        n_exp: usize,
        inter: usize,
        H: usize,
        part_off: usize,
        inter_local: usize,
    ) !arena_mod.VramSlice {
        if (part_off == 0 and inter_local == inter) {
            return try self.uploadMtpTensor(src_opt, "mtp.layers.0.mlp.experts.gate_up_proj", "mtp.L0.moe.w13", n_exp * 2 * inter * H);
        }
        const sliced = try self.sliceMtpExpertsW13(src_opt, n_exp, inter, H, part_off, inter_local);
        defer sliced.deinit(self.allocator);
        return try self.weights_arena.allocUpload(self.device, std.mem.sliceAsBytes(sliced.vals), 128);
    }

    fn uploadMtpExpertsW2(
        self: *Qwen4Weights,
        src_opt: ?*st_dir.MtpTensorSource,
        n_exp: usize,
        H: usize,
        inter: usize,
        k_lo: usize,
        inter_local: usize,
    ) !arena_mod.VramSlice {
        if (k_lo == 0 and inter_local == inter) {
            return try self.uploadMtpTensor(src_opt, "mtp.layers.0.mlp.experts.down_proj", "mtp.L0.moe.w2", n_exp * H * inter);
        }
        const sliced = try self.sliceMtpExpertsW2(src_opt, n_exp, H, inter, k_lo, inter_local);
        defer sliced.deinit(self.allocator);
        return try self.weights_arena.allocUpload(self.device, std.mem.sliceAsBytes(sliced.vals), 128);
    }

    fn uploadEntryByteRange(self: *Qwen4Weights, name: []const u8, byte_off: usize, byte_len: usize) !arena_mod.VramSlice {
        const v = try self.readPackView(name);
        defer v.deinit(self.allocator);
        if (byte_off + byte_len > v.bytes.len) return error.ShapeMismatch;
        return try self.uploadSlice(v.bytes[byte_off..][0..byte_len], 128);
    }

    fn uploadHcProjectionWithI8(
        self: *Qwen4Weights,
        kind: enum { down, up },
        name: []const u8,
        want_i8: bool,
    ) !struct { f16_slice: arena_mod.VramSlice, i8_slice: arena_mod.VramSlice, sc_slice: arena_mod.VramSlice } {
        const HC: usize = @intCast(self.mc.hc_count);
        const H: usize = @intCast(self.mc.hidden_size);
        const R_hc: usize = @intCast(self.mc.hc_lowrank);
        const HCH: usize = HC * H;
        const v = try self.readPackView(name);
        defer v.deinit(self.allocator);
        const raw = v.bytes;
        var owned: ?[]u8 = null;
        defer {
            if (owned) |buf| self.allocator.free(buf);
        }
        var f16_bytes: []const u8 = undefined;
        var n_rows: usize = undefined;
        var k_cols: usize = undefined;
        switch (kind) {
            .down => {
                const R_loc: usize = if (self.sh.hc_sharded) @intCast(self.sh.hc_r_local) else @intCast(self.mc.hc_lowrank);
                const row_bytes: usize = HCH * 2;
                const byte_off: usize = if (self.sh.hc_sharded) @as(usize, self.sh.hc_r_off) * row_bytes else 0;
                const byte_len: usize = R_loc * row_bytes;
                if (byte_off + byte_len > raw.len) return error.ShapeMismatch;
                f16_bytes = raw[byte_off..][0..byte_len];
                n_rows = R_loc;
                k_cols = HCH;
            },
            .up => {
                if (raw.len != HC * H * R_hc * 2) return error.ShapeMismatch;
                if (!self.sh.hc_sharded) {
                    f16_bytes = raw;
                    n_rows = HC * H;
                    k_cols = R_hc;
                } else {
                    const H_loc: usize = @intCast(self.sh.hc_h_local);
                    const chunk_bytes: usize = H_loc * R_hc * 2;
                    const src_chan_bytes: usize = H * R_hc * 2;
                    const off_bytes: usize = @as(usize, self.sh.hc_h_off) * R_hc * 2;
                    const dst = try self.allocator.alloc(u8, HC * chunk_bytes);
                    owned = dst;
                    for (0..HC) |c| {
                        @memcpy(dst[c * chunk_bytes ..][0..chunk_bytes], raw[c * src_chan_bytes + off_bytes ..][0..chunk_bytes]);
                    }
                    f16_bytes = dst;
                    n_rows = HC * H_loc;
                    k_cols = R_hc;
                }
            },
        }
        const empty = arena_mod.VramSlice{ .va = 0, .offset = 0, .size = 0 };
        const f16_sl = try self.uploadSlice(f16_bytes, 128);
        if (!want_i8) return .{ .f16_slice = f16_sl, .i8_slice = empty, .sc_slice = empty };
        const q = try quantizeF16RowsToI8(self.allocator, f16_bytes, n_rows, k_cols);
        defer self.allocator.free(q.i8_buf);
        defer self.allocator.free(q.sc_buf);
        const i8_sl = try self.uploadSlice(q.i8_buf, 128);
        const sc_sl = try self.uploadSlice(std.mem.sliceAsBytes(q.sc_buf), 128);
        return .{ .f16_slice = f16_sl, .i8_slice = i8_sl, .sc_slice = sc_sl };
    }

    fn quantizeF16RowsToI8(
        allocator: std.mem.Allocator,
        f16_bytes: []const u8,
        n_rows: usize,
        k_cols: usize,
    ) !struct { i8_buf: []u8, sc_buf: []f32 } {
        const i8_buf = try allocator.alloc(u8, n_rows * k_cols);
        errdefer allocator.free(i8_buf);
        const sc_buf = try allocator.alloc(f32, n_rows);
        errdefer allocator.free(sc_buf);
        for (0..n_rows) |r| {
            const src_off = r * k_cols * 2;
            const dst_off = r * k_cols;
            var amax: f32 = 0.0;
            for (0..k_cols) |k| {
                const bits = std.mem.readInt(u16, f16_bytes[src_off + k * 2 ..][0..2], .little);
                const fv: f32 = @floatCast(@as(f16, @bitCast(bits)));
                amax = @max(amax, @abs(fv));
            }
            const inv: f32 = if (amax > 0.0) 127.0 / amax else 0.0;
            sc_buf[r] = amax * (1.0 / 127.0);
            for (0..k_cols) |k| {
                const bits = std.mem.readInt(u16, f16_bytes[src_off + k * 2 ..][0..2], .little);
                const fv: f32 = @floatCast(@as(f16, @bitCast(bits)));
                const qf = std.math.clamp(@round(fv * inv), -127.0, 127.0);
                const qi: i8 = @intFromFloat(qf);
                i8_buf[dst_off + k] = @bitCast(qi);
            }
        }
        return .{ .i8_buf = i8_buf, .sc_buf = sc_buf };
    }


    fn uploadGdnConv1dShard(self: *Qwen4Weights, name: []const u8, kernel_size: u32) !arena_mod.VramSlice {
        if (self.tp_world == 1) return self.uploadEntry(name);
        const v = try self.readPackView(name);
        defer v.deinit(self.allocator);
        const bytes = v.bytes;
        const row_bytes: usize = @as(usize, kernel_size) * 2;
        const sh = self.sh;
        const total_rows: usize = sh.c_gdn_local;
        const dst = try self.allocator.alloc(u8, total_rows * row_bytes);
        defer self.allocator.free(dst);

        const q_off = @as(usize, sh.gdn_q_row_off) * row_bytes;
        const k_off = @as(usize, sh.gdn_k_row_off) * row_bytes;
        const v_off = @as(usize, sh.gdn_v_row_off) * row_bytes;
        const q_len = @as(usize, sh.k_dim_local) * row_bytes;
        const v_len = @as(usize, sh.v_dim_local) * row_bytes;
        if (q_off + q_len > bytes.len or k_off + q_len > bytes.len or v_off + v_len > bytes.len) {
            return error.ShapeMismatch;
        }
        @memcpy(dst[0..q_len], bytes[q_off..][0..q_len]);
        @memcpy(dst[q_len..][0..q_len], bytes[k_off..][0..q_len]);
        @memcpy(dst[2 * q_len ..][0..v_len], bytes[v_off..][0..v_len]);
        return try self.uploadSlice(dst, 128);
    }

    fn v5MirrorFromV6Desc(d6: abi.Hix2Hi2V6Desc) abi.Hix2Hi2V5Desc {
        var d5 = std.mem.zeroes(abi.Hix2Hi2V5Desc);
        d5.row_scale_va = d6.row_scale_va;
        d5.r_total = d6.r_total;
        d5.k_cols = d6.k_cols;
        d5.rot_in = d6.rot_in;
        d5.rot_out = d6.rot_out;
        d5.col_off = d6.col_off;
        d5.row_off = d6.row_off;
        return d5;
    }

    fn fillV5OrV6BlobDescs(self: *Qwen4Weights, blob_bytes: []const u8, upload_blob: bool) !types.V5WeightHandle {
        if (blob_bytes.len >= @sizeOf(hi2_v6.Hi2V6BlobHeader) and
            std.mem.eql(u8, blob_bytes[0..8], &hi2_v6.HI2_V6_BLOB_MAGIC))
        {
            const hdr = try hi2_v6.parseBlobHeader(blob_bytes);
            if (hdr.num_slices == 0) return error.InvalidBlobMagic;
            const n_slices: usize = hdr.num_slices;
            const blob_slice: arena_mod.VramSlice = if (upload_blob)
                try self.uploadSlice(blob_bytes, 128)
            else
                .{ .va = 0, .offset = 0, .size = 0 };
            const descs_host = try self.allocator.alloc(abi.Hix2Hi2V6Desc, n_slices);
            defer self.allocator.free(descs_host);
            try hi2_blob.fillV6DescsFromBlob(blob_bytes, blob_slice.va, descs_host);
            const descs_slice = try self.uploadSlice(std.mem.sliceAsBytes(descs_host), 128);
            const d6 = descs_host[0];
            return .{
                .version = .v6,
                .blob = blob_slice,
                .descs = descs_slice,
                .desc0 = v5MirrorFromV6Desc(d6),
                .v6_desc0 = d6,
                .num_slices = hdr.num_slices,
                .needs_pair_quant = false,
            };
        }
        if (blob_bytes.len < @sizeOf(hi2_v5.Hi2V5BlobHeader)) return error.InvalidBlob;
        const hdr: *const hi2_v5.Hi2V5BlobHeader = @ptrCast(@alignCast(blob_bytes.ptr));
        if (!std.mem.eql(u8, &hdr.magic, &hi2_v5.HI2_V5_BLOB_MAGIC) or hdr.num_experts == 0) {
            return error.InvalidBlobMagic;
        }
        const n_slices: usize = hdr.num_experts;
        const blob_slice: arena_mod.VramSlice = if (upload_blob)
            try self.uploadSlice(blob_bytes, 128)
        else
            .{ .va = 0, .offset = 0, .size = 0 };
        const descs_host = try self.allocator.alloc(abi.Hix2Hi2V5Desc, n_slices);
        defer self.allocator.free(descs_host);
        try hi2_v5.fillV5DescsFromBlob(blob_bytes, blob_slice.va, descs_host);
        const descs_slice = try self.uploadSlice(std.mem.sliceAsBytes(descs_host), 128);
        const d0 = descs_host[0];
        var needs_pair = (n_slices > 1 and d0.inv_col_scale_va != 0);
        if (!needs_pair and n_slices > 1) {
            for (descs_host[1..]) |dj| {
                if (dj.inv_col_scale_va != 0 or dj.rot_in != d0.rot_in or dj.col_off != d0.col_off) {
                    needs_pair = true;
                    break;
                }
            }
        }
        return .{
            .version = .v5,
            .blob = blob_slice,
            .descs = descs_slice,
            .desc0 = d0,
            .num_slices = hdr.num_experts,
            .needs_pair_quant = needs_pair,
        };
    }

    fn sliceQuantBlob(self: *Qwen4Weights, name: []const u8, shard: QuantBlobShard) !types.V5WeightHandle {
        switch (shard) {
            .full => {
                const v = try self.readPackView(name);
                defer v.deinit(self.allocator);
                return self.fillV5OrV6BlobDescs(v.bytes, true);
            },
            .row_shard, .row_ranges, .k_shard, .split_half_row_shard => {
                if (self.tp_world == 1) return self.sliceQuantBlob(name, .full);
            },
            .expert_shard => |es| {
                if (es.ep_world <= 1) return self.sliceQuantBlob(name, .full);
            },
        }
        const v = try self.readPackView(name);
        defer v.deinit(self.allocator);
        const raw = v.bytes;
        const ts0 = util.nowNs();
        if (self.mc.quant_format.isHi2V6()) {
            const sliced: []align(64) u8 = switch (shard) {
                .full => unreachable,
                .row_shard => |s| try hi2_v6.sliceHi2V6BlobRowSharded(self.allocator, raw, s.row_lo, s.row_count),
                .row_ranges => |ranges| try hi2_v6.sliceHi2V6BlobRowRanges(self.allocator, raw, ranges),
                .k_shard => |s| try hi2_v6.sliceHi2V6BlobKShard(self.allocator, raw, s.k_lo, s.k_slice),
                .split_half_row_shard => |s| try hi2_v6.sliceHi2V6BlobSplitHalfRowSharded(self.allocator, raw, s.half_rows, s.part_off, s.part_len),
                .expert_shard => |s| try hi2_v6.sliceHi2V6BlobExpertShard(self.allocator, raw, s.ep_world, s.ep_rank),
            };
            if (self.active_slice_ns) |acc| acc.* += elapsedNsSince(ts0);
            defer self.allocator.free(sliced);
            return self.fillV5OrV6BlobDescs(sliced, true);
        }
        const sliced: []u8 = switch (shard) {
            .full => unreachable,
            .row_shard => |s| blk: {
                const b_lo = s.row_lo / hi2_v5.ROW_GROUP;
                const b_hi = (s.row_lo + s.row_count) / hi2_v5.ROW_GROUP;
                break :blk try hi2_v5.sliceRowShardedV5Blob(self.allocator, raw, b_lo, b_hi, s.row_count);
            },
            .row_ranges => |ranges| blk: {
                var v5_ranges: [8]hi2_v5.RowBlockRange = undefined;
                if (ranges.len > v5_ranges.len) return error.InvalidRowSlice;
                for (ranges, 0..) |rg, idx| {
                    v5_ranges[idx] = .{
                        .block_lo = rg.row_start / hi2_v5.ROW_GROUP,
                        .block_hi = (rg.row_start + rg.row_count) / hi2_v5.ROW_GROUP,
                        .r_slice = rg.row_count,
                    };
                }
                break :blk try hi2_v5.sliceRowRangesV5Blob(self.allocator, raw, v5_ranges[0..ranges.len]);
            },
            .k_shard => |s| try hi2_v5.sliceKShardedV5Blob(self.allocator, raw, s.k_lo, s.k_slice),
            .split_half_row_shard => |s| try hi2_v5.sliceSplitHalfRowShardedV5Blob(
                self.allocator,
                raw,
                s.half_rows,
                s.part_off / hi2_v5.ROW_GROUP,
                (s.part_off + s.part_len + hi2_v5.ROW_GROUP - 1) / hi2_v5.ROW_GROUP,
                s.part_len,
            ),
            .expert_shard => |s| try hi2_v5.sliceExpertShardedV5Blob(self.allocator, raw, s.ep_world, s.ep_rank),
        };
        if (self.active_slice_ns) |acc| acc.* += elapsedNsSince(ts0);
        defer self.allocator.free(sliced);
        return self.fillV5OrV6BlobDescs(sliced, true);
    }

    fn uploadV5DescsOnly(self: *Qwen4Weights, name: []const u8, shard_kind: enum { none, w13, w2 }, shard_off: u32, shard_len: u32) !struct { handle: types.V5WeightHandle, blob_bytes: []align(64) u8 } {
        const blob_bytes: []align(64) u8 = if (self.tp_world == 1 or shard_kind == .none)
            try self.readPackEntry(name)
        else blk: {
            const v = try self.readPackView(name);
            defer v.deinit(self.allocator);
            const raw = v.bytes;
            const ts0 = util.nowNs();
            defer if (self.active_slice_ns) |acc| {
                acc.* += elapsedNsSince(ts0);
            };
            if (self.mc.quant_format.isHi2V6()) {
                break :blk switch (shard_kind) {
                    .none => unreachable,
                    .w13 => try hi2_v6.sliceHi2V6BlobSplitHalfRowSharded(self.allocator, raw, self.mc.intermediate_size, shard_off, shard_len),
                    .w2 => try hi2_v6.sliceHi2V6BlobKShard(self.allocator, raw, shard_off, shard_len),
                };
            }
            const sliced = switch (shard_kind) {
                .none => unreachable,
                .w13 => try hi2_v5.sliceSplitHalfRowShardedV5Blob(
                    self.allocator,
                    raw,
                    self.mc.intermediate_size,
                    shard_off / hi2_v5.ROW_GROUP,
                    (shard_off + shard_len + hi2_v5.ROW_GROUP - 1) / hi2_v5.ROW_GROUP,
                    shard_len,
                ),
                .w2 => try hi2_v5.sliceKShardedV5Blob(self.allocator, raw, shard_off, shard_len),
            };
            defer self.allocator.free(sliced);
            const aligned = try self.allocator.alignedAlloc(u8, .@"64", sliced.len);
            @memcpy(aligned, sliced);
            break :blk aligned;
        };
        errdefer self.allocator.free(blob_bytes);
        const handle = try self.fillV5OrV6BlobDescs(blob_bytes, false);
        return .{ .handle = handle, .blob_bytes = blob_bytes };
    }

    fn readI64Array(self: *const Qwen4Weights, name: []const u8) ![]i64 {
        const v = try self.readPackView(name);
        defer v.deinit(self.allocator);
        const raw = v.bytes;
        if ((raw.len % 8) != 0) return error.CorruptPack;
        const n = raw.len / 8;
        const out = try self.allocator.alloc(i64, n);
        for (0..n) |i| {
            out[i] = std.mem.readInt(i64, raw[i * 8 ..][0..8], .little);
        }
        return out;
    }

    fn freePleBacking(allocator: std.mem.Allocator, backing: types.PleShardBacking) void {
        switch (backing) {
            .ram => |rb| {
                for (rb.i8_allocs) |b| allocator.free(b);
                for (rb.scale_allocs) |b| allocator.free(b);
                allocator.free(rb.i8_allocs);
                allocator.free(rb.scale_allocs);
                allocator.free(rb.views);
            },
            .disk => |descs| allocator.free(descs),
        }
    }

    pub fn initFromPack(
        allocator: std.mem.Allocator,
        device: hal.DeviceHAL,
        mem_kind: hal.MemKind,
        pack_path: []const u8,
        ple_storage_req: ngram.PleStorageMode,
    ) !Qwen4Weights {
        return initFromPackWithConfig(allocator, device, mem_kind, pack_path, .{
            .ple_storage = ple_storage_req,
        });
    }

    pub fn initFromPackWithConfig(
        allocator: std.mem.Allocator,
        device: hal.DeviceHAL,
        mem_kind: hal.MemKind,
        pack_path: []const u8,
        cfg: types.Qwen4EngineConfig,
    ) !Qwen4Weights {
        return initFromPackSharded(allocator, device, 0, mem_kind, pack_path, cfg, 1, 0);
    }

    pub fn initFromPackSharded(
        allocator: std.mem.Allocator,
        device: hal.DeviceHAL,
        dev_idx: u32,
        mem_kind: hal.MemKind,
        pack_path: []const u8,
        cfg: types.Qwen4EngineConfig,
        tp_world: u32,
        tp_rank: u32,
    ) !Qwen4Weights {
        return initFromPackShardedEx(allocator, device, dev_idx, mem_kind, pack_path, cfg, tp_world, tp_rank, .{});
    }

    pub fn initFromPackShardedEx(
        allocator: std.mem.Allocator,
        device: hal.DeviceHAL,
        dev_idx: u32,
        mem_kind: hal.MemKind,
        pack_path: []const u8,
        cfg: types.Qwen4EngineConfig,
        tp_world: u32,
        tp_rank: u32,
        opts: SharedPackOptions,
    ) !Qwen4Weights {
        const t_total0 = util.nowNs();
        const t_open0 = util.nowNs();
        var stream = try hix2pack.Hix2PackStream.open(allocator, pack_path, false, false);
        const drop_page_cache_val = stream.drop_page_cache;
        var stream_owned = true;
        errdefer if (stream_owned) stream.deinit();

        var owned_mmap_local: ?[]align(4096) const u8 = null;
        errdefer if (owned_mmap_local) |mm| hix2pack.Hix2PackStream.munmapReadOnly(mm);
        const mapped_pack: ?[]const u8 = if (opts.shared_mmap) |sm|
            sm
        else if (shouldUsePackMmap(&stream)) blk_mm: {
            const mm = stream.mmapReadOnly() catch null;
            owned_mmap_local = mm;
            break :blk_mm if (mm) |m| @as([]const u8, m) else null;
        } else null;
        const has_v5_flag = (stream.header.meta.flags & hix2pack.PACK_FLAG_HI2_V5) != 0;
        const has_v6_flag = (stream.header.meta.flags & hix2pack.PACK_FLAG_HI2_V6) != 0;
        const has_v6_1_flag = (stream.header.meta.flags & hix2pack.PACK_FLAG_HI2_V6_1) != 0;
        if ((stream.header.meta.flags & hix2pack.PACK_FLAG_ARCH_QWEN4) == 0 or (!has_v5_flag and !has_v6_flag)) {
            return error.UnsupportedPackFormat;
        }

        const cfg_bytes = try stream.readEntryAlloc(allocator, "meta.config_json");
        defer allocator.free(cfg_bytes);
        var mc = try model_config.parseConfigJson(allocator, cfg_bytes);
        if (try stream.readEntryOptAlloc(allocator, "meta.generation_config_json")) |gb| {
            defer allocator.free(gb);
            mc.applyGenerationConfigJson(allocator, gb);
        }
        try pack_qwen4.validateQwen4KernelInvariants(&mc);
        if ((mc.quant_format == .hi2_v6_1 and (!has_v6_flag or !has_v6_1_flag)) or
            (mc.quant_format == .hi2_v6_0 and !has_v6_flag) or
            (mc.quant_format == .hi2_v5_0 and !has_v5_flag))
        {
            return error.UnsupportedPackFormat;
        }
        const blob_ext: []const u8 = if (mc.quant_format.isHi2V6()) "hi2v6blob" else "hi2v5blob";

        const offload_moe = cfg.moeOffloadEnabled();
        const force_hc_shard = if (std.c.getenv("HIX2_QWEN4_HC_SHARD")) |raw|
            std.mem.eql(u8, std.mem.sliceTo(raw, 0), "1")
        else
            false;
        const allow_moe_ep = (!offload_moe) and types.Qwen4ShardingPlan.resolveAllowMoeEp(&mc, tp_world);
        const sh = try types.Qwen4ShardingPlan.initWithOptions(&mc, tp_world, tp_rank, .{
            .allow_hc_shard = offload_moe or force_hc_shard,
            .allow_moe_ep = allow_moe_ep,
        });
        if (tp_rank == 0 and tp_world > 1) {
            std.log.info(
                "qwen4 tp sharding: world={d} moe_ep={} ep_experts={d}/{d} inter_local={d} hc_sharded={}",
                .{ tp_world, sh.moe_ep, sh.n_routed_experts_local, mc.n_routed_experts, sh.inter_local, sh.hc_sharded },
            );
        }

        var ple_total_bytes: u64 = 0;
        for (stream.entries) |ent| {
            if (std.mem.indexOf(u8, ent.name, ".ple.ngram.") != null) {
                ple_total_bytes += ent.byte_len;
            }
        }
        const ple_mode = ngram.resolvePleStorageMode(cfg.ple_storage, ple_total_bytes);

        const has_mtp_pack = (stream.getEntry("mtp.fc_embedding") != null);
        if (cfg.speculator_mode == .mtp and cfg.mtp_model_path == null and !has_mtp_pack) {
            return error.MissingMtpWeights;
        }
        const load_mtp = (cfg.speculator_mode == .auto or cfg.speculator_mode == .mtp) and
            (cfg.mtp_model_path != null or has_mtp_pack);

        const vram_bytes = types.computeWeightVramBytesTpEx(stream.entries, mc.n_routed_experts, offload_moe, tp_world, sh.shard_qsa_kv, sh.hc_sharded) +
            computeHcI8Overhead(&mc, sh) +
            (if (load_mtp) types.Qwen4MtpWeights.computeWeightVramBytes(&mc, tp_world) + 64 * 1024 else 0);

        var weights_arena = try arena_mod.VramArena.init(device, dev_idx, vram_bytes, mem_kind);
        errdefer weights_arena.deinit(device);

        const num_layers: usize = @intCast(mc.num_hidden_layers);
        const layers = try allocator.alloc(types.LayerWeights, num_layers);
        errdefer allocator.free(layers);

        const moe_w13_blobs: ?[][]u8 = if (offload_moe) try allocator.alloc([]u8, num_layers) else null;
        if (moe_w13_blobs) |b| @memset(b, &.{});
        defer if (moe_w13_blobs) |b| {
            for (b) |sl| if (sl.len > 0) allocator.free(@as([]align(64) u8, @alignCast(sl)));
            allocator.free(b);
        };
        const moe_w2_blobs: ?[][]u8 = if (offload_moe) try allocator.alloc([]u8, num_layers) else null;
        if (moe_w2_blobs) |b| @memset(b, &.{});
        defer if (moe_w2_blobs) |b| {
            for (b) |sl| if (sl.len > 0) allocator.free(@as([]align(64) u8, @alignCast(sl)));
            allocator.free(b);
        };

        var self = Qwen4Weights{
            .allocator = allocator,
            .device = device,
            .dev_idx = dev_idx,
            .tp_world = tp_world,
            .tp_rank = tp_rank,
            .sh = sh,
            .mc = mc,
            .stream = stream,
            .mapped_pack = mapped_pack,
            .owned_mmap = owned_mmap_local,
            .ple_storage = ple_mode,
            .ple_total_bytes = ple_total_bytes,
            .weights_arena = weights_arena,
            .is_real_weights = num_layers >= 40,
            .embed_row_i8 = undefined,
            .embed_row_scale = undefined,
            .final_hc_norm = undefined,
            .final_hc_down = undefined,
            .final_hc_up = undefined,
            .lm_head = undefined,
            .layers = layers,
            .num_ple_layers = 0,
            .num_gdn_layers = 0,
            .num_qsa_layers = 0,
        };
        stream_owned = false;
        owned_mmap_local = null;
        errdefer if (self.stream) |*s| s.deinit();
        errdefer if (self.owned_mmap) |mm| hix2pack.Hix2PackStream.munmapReadOnly(mm);
        self.profile.open_mmap_ns = elapsedNsSince(t_open0);
        self.has_vision = (self.stream.?.getEntry("vis.patch_w") != null);

        const emb_i8_ent = self.stream.?.getEntry("embed.row_i8") orelse return error.MissingPackEntry;
        if (emb_i8_ent.ndim != 2 or
            emb_i8_ent.shape[0] < @as(usize, @intCast(mc.vocab_size)) or
            emb_i8_ent.shape[1] != @as(usize, @intCast(mc.hidden_size)))
        {
            return error.ShapeMismatch;
        }
        const emb_scale_ent = self.stream.?.getEntry("embed.row_scale") orelse return error.MissingPackEntry;
        if (emb_scale_ent.ndim != 1 or emb_scale_ent.shape[0] != emb_i8_ent.shape[0]) {
            return error.ShapeMismatch;
        }

        const t_emb0 = util.nowNs();
        self.embed_row_i8 = try self.uploadEntry("embed.row_i8");
        self.embed_row_scale = try self.uploadEntry("embed.row_scale");
        self.final_hc_norm = try self.uploadEntry("final_hc.norm");
        self.final_hc_down = (try self.uploadHcProjectionWithI8(.down, "final_hc.down", false)).f16_slice;
        self.final_hc_up = (try self.uploadHcProjectionWithI8(.up, "final_hc.up", false)).f16_slice;
        var nbuf: [256]u8 = undefined;
        self.lm_head = try self.sliceQuantBlob(
            try std.fmt.bufPrint(&nbuf, "lm_head.{s}", .{blob_ext}),
            .{ .row_shard = .{ .row_lo = sh.lm_block_lo * hi2_v5.ROW_GROUP, .row_count = sh.vocab_local } },
        );
        self.profile.embed_lm_ns = elapsedNsSince(t_emb0);

        var loaded_layers: usize = 0;
        errdefer {
            for (self.layers[0..loaded_layers]) |*lw| {
                if (lw.ple) |*p| {
                    allocator.free(p.layer_multipliers);
                    allocator.free(p.ngram_offsets);
                    allocator.free(p.ngram_vocab_sizes);
                    freePleBacking(allocator, p.ngram_backing);
                }
            }
        }

        const n_parts: usize = @intCast(mc.split_ngram_parts);
        const H: usize = @intCast(mc.hidden_size);
        for (0..num_layers) |l| {
            var lw: types.LayerWeights = undefined;
            lw.ple = null;
            lw.ple_idx = 0;

            if (mc.isPleLayer(@intCast(l))) {
                const t_ple0 = util.nowNs();
                const mults = try self.readI64Array(try std.fmt.bufPrint(&nbuf, "L{d}.ple.layer_multipliers", .{l}));
                errdefer allocator.free(mults);
                const offs = try self.readI64Array(try std.fmt.bufPrint(&nbuf, "L{d}.ple.ngram_offsets", .{l}));
                errdefer allocator.free(offs);
                const vszs = try self.readI64Array(try std.fmt.bufPrint(&nbuf, "L{d}.ple.ngram_vocab_sizes", .{l}));
                errdefer allocator.free(vszs);

                const head_dim: u32 = if (mults.len > 0) mc.ple_embed_dim / @as(u32, @intCast(offs.len)) else 128;
                const spec = ngram.computeTableSpec(vszs, @intCast(n_parts), mc.make_ngram_vocab_size_divisible_by, head_dim);

                var backing: types.PleShardBacking = undefined;
                if (tp_rank > 0) {
                    backing = .{ .ram = .{
                        .views = try allocator.alloc(ngram.ShardInt8View, 0),
                        .i8_allocs = try allocator.alloc([]align(64) u8, 0),
                        .scale_allocs = try allocator.alloc([]align(64) u8, 0),
                    } };
                } else if (ple_mode == .ram) {
                    const sref = &(self.stream.?);
                    const views = try allocator.alloc(ngram.ShardInt8View, n_parts);
                    errdefer allocator.free(views);

                    var can_mmap_ple = (self.mapped_pack != null);
                    if (self.mapped_pack) |mp| {
                        var layer_ple_bytes: u64 = 0;
                        for (0..n_parts) |s| {
                            const i8_ent = sref.getEntry(try std.fmt.bufPrint(&nbuf, "L{d}.ple.ngram.s{d}.row_i8", .{ l, s })) orelse return error.MissingPackEntry;
                            const sc_ent = sref.getEntry(try std.fmt.bufPrint(&nbuf, "L{d}.ple.ngram.s{d}.row_scale", .{ l, s })) orelse return error.MissingPackEntry;
                            if ((sc_ent.byte_len % 2) != 0) return error.CorruptPack;
                            const rows: usize = @intCast(sc_ent.byte_len / 2);
                            if (i8_ent.byte_len != @as(u64, rows) * @as(u64, head_dim)) return error.CorruptPack;
                            const i8_off: usize = @intCast(sref.header.payload_offset + i8_ent.data_offset);
                            const sc_off: usize = @intCast(sref.header.payload_offset + sc_ent.data_offset);
                            if (i8_off + i8_ent.byte_len > mp.len or sc_off + sc_ent.byte_len > mp.len) return error.InvalidPackLayout;
                            const i8_sl = mp[i8_off..][0..@intCast(i8_ent.byte_len)];
                            const sc_sl = mp[sc_off..][0..@intCast(sc_ent.byte_len)];
                            if ((@intFromPtr(sc_sl.ptr) & 1) != 0) {
                                can_mmap_ple = false;
                                break;
                            }
                            views[s] = .{
                                .rows = rows,
                                .row_i8 = @as([*]const i8, @ptrCast(i8_sl.ptr))[0..i8_sl.len],
                                .row_scale_f16 = @as([*]const u16, @ptrCast(@alignCast(sc_sl.ptr)))[0..rows],
                            };
                            layer_ple_bytes += i8_ent.byte_len + sc_ent.byte_len;
                        }
                        if (can_mmap_ple) {
                            prefaultPleShardsParallel(views, layer_ple_bytes);
                            const i8_allocs = try allocator.alloc([]align(64) u8, 0);
                            errdefer allocator.free(i8_allocs);
                            const scale_allocs = try allocator.alloc([]align(64) u8, 0);
                            backing = .{ .ram = .{
                                .views = views,
                                .i8_allocs = i8_allocs,
                                .scale_allocs = scale_allocs,
                            } };
                        }
                    }

                    if (!can_mmap_ple) {
                        const i8_allocs = try allocator.alloc([]align(64) u8, n_parts);
                        errdefer allocator.free(i8_allocs);
                        const scale_allocs = try allocator.alloc([]align(64) u8, n_parts);
                        errdefer allocator.free(scale_allocs);

                        var loaded_shards: usize = 0;
                        errdefer {
                            for (0..loaded_shards) |si| {
                                allocator.free(i8_allocs[si]);
                                allocator.free(scale_allocs[si]);
                            }
                        }

                        const jobs = try allocator.alloc(PleReadJob, n_parts);
                        defer allocator.free(jobs);
                        for (0..n_parts) |s| {
                            const i8_ent = sref.getEntry(try std.fmt.bufPrint(&nbuf, "L{d}.ple.ngram.s{d}.row_i8", .{ l, s })) orelse return error.MissingPackEntry;
                            const sc_ent = sref.getEntry(try std.fmt.bufPrint(&nbuf, "L{d}.ple.ngram.s{d}.row_scale", .{ l, s })) orelse return error.MissingPackEntry;
                            if ((sc_ent.byte_len % 2) != 0) return error.CorruptPack;
                            const rows: usize = @intCast(sc_ent.byte_len / 2);
                            if (i8_ent.byte_len != @as(u64, rows) * @as(u64, head_dim)) return error.CorruptPack;
                            const i8_buf = try allocator.alignedAlloc(u8, .fromByteUnits(64), @intCast(i8_ent.byte_len));
                            errdefer allocator.free(i8_buf);
                            const sc_buf = try allocator.alignedAlloc(u8, .fromByteUnits(64), @intCast(sc_ent.byte_len));
                            i8_allocs[s] = i8_buf;
                            scale_allocs[s] = sc_buf;
                            loaded_shards = s + 1;
                            jobs[s] = .{ .i8_ent = i8_ent, .sc_ent = sc_ent, .i8_buf = i8_buf, .sc_buf = sc_buf };
                            views[s] = .{
                                .rows = rows,
                                .row_i8 = @as([*]const i8, @ptrCast(i8_buf.ptr))[0..i8_buf.len],
                                .row_scale_f16 = @as([*]const u16, @ptrCast(@alignCast(sc_buf.ptr)))[0..rows],
                            };
                        }

                        var rctx = PleReadCtx{ .stream = sref, .jobs = jobs };
                        const max_workers: usize = @min(n_parts, 12);
                        if (max_workers <= 1) {
                            pleReadWorker(&rctx, 0, n_parts);
                        } else {
                            var thrs: [12]?std.Thread = @splat(null);
                            const chunk = (n_parts + max_workers - 1) / max_workers;
                            for (0..max_workers) |wi| {
                                const lo = wi * chunk;
                                if (lo >= n_parts) break;
                                const hi = @min(n_parts, lo + chunk);
                                thrs[wi] = std.Thread.spawn(.{}, pleReadWorker, .{ &rctx, lo, hi }) catch {
                                    pleReadWorker(&rctx, lo, hi);
                                    continue;
                                };
                            }
                            for (thrs) |t_opt| {
                                if (t_opt) |t| t.join();
                            }
                        }
                        if (rctx.err_flag.load(.acquire)) return error.UnexpectedEndOfFile;

                        backing = .{ .ram = .{
                            .views = views,
                            .i8_allocs = i8_allocs,
                            .scale_allocs = scale_allocs,
                        } };
                    }
                } else {
                    const descs = try allocator.alloc(ngram.ShardDiskDesc, n_parts);
                    errdefer allocator.free(descs);
                    const sref = &(self.stream.?);
                    for (0..n_parts) |s| {
                        const i8_ent = sref.getEntry(try std.fmt.bufPrint(&nbuf, "L{d}.ple.ngram.s{d}.row_i8", .{ l, s })) orelse return error.MissingPackEntry;
                        const sc_ent = sref.getEntry(try std.fmt.bufPrint(&nbuf, "L{d}.ple.ngram.s{d}.row_scale", .{ l, s })) orelse return error.MissingPackEntry;
                        if ((sc_ent.byte_len % 2) != 0) return error.CorruptPack;
                        const rows: usize = @intCast(sc_ent.byte_len / 2);
                        if (i8_ent.byte_len != @as(u64, rows) * @as(u64, head_dim)) return error.CorruptPack;
                        descs[s] = .{
                            .rows = rows,
                            .i8_file_off = sref.header.payload_offset + i8_ent.data_offset,
                            .scale_file_off = sref.header.payload_offset + sc_ent.data_offset,
                        };
                    }
                    backing = .{ .disk = descs };
                }
                errdefer freePleBacking(allocator, backing);

                lw.ple = .{
                    .key_proj = try self.uploadEntry(try std.fmt.bufPrint(&nbuf, "L{d}.ple.key_proj", .{l})),
                    .value_proj = try self.uploadEntry(try std.fmt.bufPrint(&nbuf, "L{d}.ple.value_proj", .{l})),
                    .norm_key = try self.uploadEntry(try std.fmt.bufPrint(&nbuf, "L{d}.ple.norm_key", .{l})),
                    .norm_query = try self.uploadEntry(try std.fmt.bufPrint(&nbuf, "L{d}.ple.norm_query", .{l})),
                    .norm_conv = try self.uploadEntry(try std.fmt.bufPrint(&nbuf, "L{d}.ple.norm_conv", .{l})),
                    .conv1d = try self.uploadEntry(try std.fmt.bufPrint(&nbuf, "L{d}.ple.conv1d", .{l})),
                    .layer_multipliers = mults,
                    .ngram_offsets = offs,
                    .ngram_vocab_sizes = vszs,
                    .ngram_spec = spec,
                    .ngram_backing = backing,
                };
                lw.ple_idx = self.num_ple_layers;
                self.num_ple_layers += 1;
                self.profile.ple_ns += elapsedNsSince(t_ple0);
            }

            const t_hc0 = util.nowNs();
            const attn_hc_down = try self.uploadHcProjectionWithI8(.down, try std.fmt.bufPrint(&nbuf, "L{d}.attn_hc.down", .{l}), true);
            const attn_hc_up = try self.uploadHcProjectionWithI8(.up, try std.fmt.bufPrint(&nbuf, "L{d}.attn_hc.up", .{l}), true);
            lw.attn_hc = .{
                .norm = try self.uploadEntry(try std.fmt.bufPrint(&nbuf, "L{d}.attn_hc.norm", .{l})),
                .down = attn_hc_down.f16_slice,
                .down_i8 = attn_hc_down.i8_slice,
                .down_sc = attn_hc_down.sc_slice,
                .up = attn_hc_up.f16_slice,
                .up_i8 = attn_hc_up.i8_slice,
                .up_sc = attn_hc_up.sc_slice,
                .inj = try self.uploadEntry(try std.fmt.bufPrint(&nbuf, "L{d}.attn_hc.inj", .{l})),
            };
            const mlp_hc_down = try self.uploadHcProjectionWithI8(.down, try std.fmt.bufPrint(&nbuf, "L{d}.mlp_hc.down", .{l}), true);
            const mlp_hc_up = try self.uploadHcProjectionWithI8(.up, try std.fmt.bufPrint(&nbuf, "L{d}.mlp_hc.up", .{l}), true);
            lw.mlp_hc = .{
                .norm = try self.uploadEntry(try std.fmt.bufPrint(&nbuf, "L{d}.mlp_hc.norm", .{l})),
                .down = mlp_hc_down.f16_slice,
                .down_i8 = mlp_hc_down.i8_slice,
                .down_sc = mlp_hc_down.sc_slice,
                .up = mlp_hc_up.f16_slice,
                .up_i8 = mlp_hc_up.i8_slice,
                .up_sc = mlp_hc_up.sc_slice,
                .inj = try self.uploadEntry(try std.fmt.bufPrint(&nbuf, "L{d}.mlp_hc.inj", .{l})),
            };
            self.profile.hc_quant_ns += elapsedNsSince(t_hc0);

            const t_attn0 = util.nowNs();
            if (!mc.isFullAttnLayer(@intCast(l))) {
                const qkv_ranges = [_]hi2_v6.RowRange{
                    .{ .row_start = sh.gdn_q_row_off, .row_count = sh.k_dim_local },
                    .{ .row_start = sh.gdn_k_row_off, .row_count = sh.k_dim_local },
                    .{ .row_start = sh.gdn_v_row_off, .row_count = sh.v_dim_local },
                };
                const hv_off: usize = sh.gdn_hv_lo;
                const hv_loc: usize = sh.h_v_local;
                lw.attn = .{ .gdn = .{
                    .qkv = try self.sliceQuantBlob(try std.fmt.bufPrint(&nbuf, "L{d}.gdn.qkv.{s}", .{ l, blob_ext }), .{ .row_ranges = &qkv_ranges }),
                    .z = try self.sliceQuantBlob(
                        try std.fmt.bufPrint(&nbuf, "L{d}.gdn.z.{s}", .{ l, blob_ext }),
                        .{ .row_shard = .{ .row_lo = sh.gdn_z_row_off, .row_count = sh.v_dim_local } },
                    ),
                    .out = try self.sliceQuantBlob(try std.fmt.bufPrint(&nbuf, "L{d}.gdn.out.{s}", .{ l, blob_ext }), .{ .k_shard = .{ .k_lo = sh.gdn_out_k_lo, .k_slice = sh.v_dim_local } }),
                    .in_proj_a = try self.uploadEntryByteRange(try std.fmt.bufPrint(&nbuf, "L{d}.gdn.in_proj_a", .{l}), hv_off * H * 2, hv_loc * H * 2),
                    .in_proj_b = try self.uploadEntryByteRange(try std.fmt.bufPrint(&nbuf, "L{d}.gdn.in_proj_b", .{l}), hv_off * H * 2, hv_loc * H * 2),
                    .conv1d = try self.uploadGdnConv1dShard(try std.fmt.bufPrint(&nbuf, "L{d}.gdn.conv1d", .{l}), mc.linear_conv_kernel_dim),
                    .a_log = try self.uploadEntryByteRange(try std.fmt.bufPrint(&nbuf, "L{d}.gdn.a_log", .{l}), hv_off * 4, hv_loc * 4),
                    .dt_bias = try self.uploadEntryByteRange(try std.fmt.bufPrint(&nbuf, "L{d}.gdn.dt_bias", .{l}), hv_off * 2, hv_loc * 2),
                    .norm = try self.uploadEntry(try std.fmt.bufPrint(&nbuf, "L{d}.gdn.norm", .{l})),
                } };
                lw.sub_idx = self.num_gdn_layers;
                self.num_gdn_layers += 1;
            } else {
                const q_name = try std.fmt.bufPrint(&nbuf, "L{d}.qsa.q.{s}", .{ l, blob_ext });
                const q_vh = try self.sliceQuantBlob(q_name, .{ .row_shard = .{ .row_lo = sh.qsa_q_row_off, .row_count = sh.qsa_q_rows_local } });
                const k_vh = if (sh.shard_qsa_kv)
                    try self.sliceQuantBlob(
                        try std.fmt.bufPrint(&nbuf, "L{d}.qsa.k.{s}", .{ l, blob_ext }),
                        .{ .row_shard = .{ .row_lo = sh.qsa_kv_row_off, .row_count = sh.qsa_kv_rows_local } },
                    )
                else
                    try self.sliceQuantBlob(try std.fmt.bufPrint(&nbuf, "L{d}.qsa.k.{s}", .{ l, blob_ext }), .full);
                const v_vh = if (sh.shard_qsa_kv)
                    try self.sliceQuantBlob(
                        try std.fmt.bufPrint(&nbuf, "L{d}.qsa.v.{s}", .{ l, blob_ext }),
                        .{ .row_shard = .{ .row_lo = sh.qsa_kv_row_off, .row_count = sh.qsa_kv_rows_local } },
                    )
                else
                    try self.sliceQuantBlob(try std.fmt.bufPrint(&nbuf, "L{d}.qsa.v.{s}", .{ l, blob_ext }), .full);

                lw.attn = .{ .qsa = .{
                    .q = q_vh,
                    .k = k_vh,
                    .v = v_vh,
                    .o = try self.sliceQuantBlob(try std.fmt.bufPrint(&nbuf, "L{d}.qsa.o.{s}", .{ l, blob_ext }), .{ .k_shard = .{ .k_lo = sh.qsa_o_k_lo, .k_slice = sh.qsa_o_k_slice } }),
                    .q_norm = try self.uploadEntry(try std.fmt.bufPrint(&nbuf, "L{d}.qsa.q_norm", .{l})),
                    .k_norm = try self.uploadEntry(try std.fmt.bufPrint(&nbuf, "L{d}.qsa.k_norm", .{l})),
                    .idx_qk = try self.uploadEntry(try std.fmt.bufPrint(&nbuf, "L{d}.qsa.idx_qk", .{l})),
                    .idx_q_ln = try self.uploadEntry(try std.fmt.bufPrint(&nbuf, "L{d}.qsa.idx_q_ln", .{l})),
                    .idx_k_ln = try self.uploadEntry(try std.fmt.bufPrint(&nbuf, "L{d}.qsa.idx_k_ln", .{l})),
                } };
                lw.sub_idx = self.num_qsa_layers;
                self.num_qsa_layers += 1;
            }
            self.profile.attn_ns += elapsedNsSince(t_attn0);

            self.active_read_ns = &self.profile.moe_read_ns;
            self.active_slice_ns = &self.profile.moe_slice_ns;
            defer {
                self.active_read_ns = null;
                self.active_slice_ns = null;
            }
            const moe_sh = sh.moeShardForLayer(&mc, l);
            const sh_sh = sh.shShardForLayer(&mc, l);

            const w13_res = if (offload_moe) blk: {
                const r = try self.uploadV5DescsOnly(try std.fmt.bufPrint(&nbuf, "L{d}.moe.w13.{s}", .{ l, blob_ext }), .w13, moe_sh.off, moe_sh.len);
                moe_w13_blobs.?[l] = r.blob_bytes;
                break :blk r.handle;
            } else if (sh.moe_ep)
                try self.sliceQuantBlob(
                    try std.fmt.bufPrint(&nbuf, "L{d}.moe.w13.{s}", .{ l, blob_ext }),
                    .{ .expert_shard = .{ .ep_world = sh.moe_ep_world, .ep_rank = sh.moe_ep_rank } },
                )
            else
                try self.sliceQuantBlob(
                    try std.fmt.bufPrint(&nbuf, "L{d}.moe.w13.{s}", .{ l, blob_ext }),
                    .{ .split_half_row_shard = .{ .half_rows = mc.intermediate_size, .part_off = moe_sh.off, .part_len = moe_sh.len } },
                );

            const w2_res = if (offload_moe) blk: {
                const r = try self.uploadV5DescsOnly(try std.fmt.bufPrint(&nbuf, "L{d}.moe.w2.{s}", .{ l, blob_ext }), .w2, moe_sh.off, moe_sh.len);
                moe_w2_blobs.?[l] = r.blob_bytes;
                break :blk r.handle;
            } else if (sh.moe_ep)
                try self.sliceQuantBlob(
                    try std.fmt.bufPrint(&nbuf, "L{d}.moe.w2.{s}", .{ l, blob_ext }),
                    .{ .expert_shard = .{ .ep_world = sh.moe_ep_world, .ep_rank = sh.moe_ep_rank } },
                )
            else
                try self.sliceQuantBlob(
                    try std.fmt.bufPrint(&nbuf, "L{d}.moe.w2.{s}", .{ l, blob_ext }),
                    .{ .k_shard = .{ .k_lo = moe_sh.off, .k_slice = moe_sh.len } },
                );

            lw.moe = .{
                .gate = try self.uploadEntry(try std.fmt.bufPrint(&nbuf, "L{d}.moe.gate", .{l})),
                .sh_gate_w = try self.uploadEntry(try std.fmt.bufPrint(&nbuf, "L{d}.moe.sh_gate_w", .{l})),
                .w13 = w13_res,
                .w2 = w2_res,
                .sh_gate = try self.sliceQuantBlob(
                    try std.fmt.bufPrint(&nbuf, "L{d}.moe.sh_gate.{s}", .{ l, blob_ext }),
                    .{ .row_shard = .{ .row_lo = sh_sh.off, .row_count = sh_sh.len } },
                ),
                .sh_up = try self.sliceQuantBlob(
                    try std.fmt.bufPrint(&nbuf, "L{d}.moe.sh_up.{s}", .{ l, blob_ext }),
                    .{ .row_shard = .{ .row_lo = sh_sh.off, .row_count = sh_sh.len } },
                ),
                .sh_down = try self.sliceQuantBlob(
                    try std.fmt.bufPrint(&nbuf, "L{d}.moe.sh_down.{s}", .{ l, blob_ext }),
                    .{ .k_shard = .{ .k_lo = sh_sh.off, .k_slice = sh_sh.len } },
                ),
                .inter_local = moe_sh.len,
                .w13_part_off = moe_sh.off,
                .sh_inter_local = sh_sh.len,
            };
            self.active_read_ns = null;
            self.active_slice_ns = null;

            self.layers[l] = lw;
            loaded_layers = l + 1;
        }

        if (load_mtp) {
            const t_mtp0 = util.nowNs();
            defer self.profile.mtp_ns = elapsedNsSince(t_mtp0);
            var mtp_src_opt: ?st_dir.MtpTensorSource = if (cfg.mtp_model_path) |mp|
                try st_dir.MtpTensorSource.open(allocator, mp)
            else
                null;
            defer if (mtp_src_opt) |*ms| ms.deinit();
            const ms_ptr: ?*st_dir.MtpTensorSource = if (mtp_src_opt) |*ms| ms else null;

            const HC_mtp: usize = @intCast(mc.hc_count);
            const HCH_mtp: usize = HC_mtp * H;
            const R_hc_mtp: usize = @intCast(mc.hc_lowrank);
            const h_q_mtp: usize = @intCast(mc.num_attention_heads);
            const h_kv_mtp: usize = @intCast(mc.num_key_value_heads);
            const D_mtp: usize = @intCast(mc.head_dim);
            const i_h_mtp: usize = @intCast(mc.indexer_n_heads);
            const i_d_mtp: usize = @intCast(mc.indexer_head_dim);
            const n_exp_mtp: usize = @intCast(mc.n_routed_experts);
            const inter_mtp: usize = @intCast(mc.intermediate_size);
            const sh_inter_mtp: usize = @intCast(mc.shared_expert_intermediate_size);

            self.mtp = .{
                .pre_fc_norm_embedding = try self.uploadMtpTensor(ms_ptr, "mtp.pre_fc_norm_embedding.weight", "mtp.pre_fc_norm_embedding", H),
                .pre_fc_norm_hidden = try self.uploadMtpTensor(ms_ptr, "mtp.pre_fc_norm_hidden.weight", "mtp.pre_fc_norm_hidden", HCH_mtp),
                .fc_embedding = try self.uploadMtpTensorW8(ms_ptr, "mtp.fc_embedding.weight", "mtp.fc_embedding", H, H),
                .fc_hidden = try self.uploadMtpTensorW8(ms_ptr, "mtp.fc_hidden.weight", "mtp.fc_hidden", H, H),
                .final_hc = .{
                    .norm = try self.uploadMtpTensor(ms_ptr, "mtp.hyper_connection_mixer.hc_norm.weight", "mtp.final_hc.norm", HCH_mtp),
                    .down = try self.uploadMtpTensor(ms_ptr, "mtp.hyper_connection_mixer.input_mix_weight_down.weight", "mtp.final_hc.down", R_hc_mtp * HCH_mtp),
                    .up = try self.uploadMtpTensor(ms_ptr, "mtp.hyper_connection_mixer.input_mix_weight_up.weight", "mtp.final_hc.up", HCH_mtp * R_hc_mtp),
                    .inj = .{ .va = 0, .offset = 0, .size = 0 },
                },
                .attn_hc = .{
                    .norm = try self.uploadMtpTensor(ms_ptr, "mtp.layers.0.attn_hyper_connection.hc_norm.weight", "mtp.L0.attn_hc.norm", HCH_mtp),
                    .down = try self.uploadMtpTensor(ms_ptr, "mtp.layers.0.attn_hyper_connection.input_mix_weight_down.weight", "mtp.L0.attn_hc.down", R_hc_mtp * HCH_mtp),
                    .up = try self.uploadMtpTensor(ms_ptr, "mtp.layers.0.attn_hyper_connection.input_mix_weight_up.weight", "mtp.L0.attn_hc.up", HCH_mtp * R_hc_mtp),
                    .inj = try self.uploadMtpTensor(ms_ptr, "mtp.layers.0.attn_hyper_connection.block_inject_weight.weight", "mtp.L0.attn_hc.inj", HC_mtp * HCH_mtp),
                },
                .mlp_hc = .{
                    .norm = try self.uploadMtpTensor(ms_ptr, "mtp.layers.0.mlp_hyper_connection.hc_norm.weight", "mtp.L0.mlp_hc.norm", HCH_mtp),
                    .down = try self.uploadMtpTensor(ms_ptr, "mtp.layers.0.mlp_hyper_connection.input_mix_weight_down.weight", "mtp.L0.mlp_hc.down", R_hc_mtp * HCH_mtp),
                    .up = try self.uploadMtpTensor(ms_ptr, "mtp.layers.0.mlp_hyper_connection.input_mix_weight_up.weight", "mtp.L0.mlp_hc.up", HCH_mtp * R_hc_mtp),
                    .inj = try self.uploadMtpTensor(ms_ptr, "mtp.layers.0.mlp_hyper_connection.block_inject_weight.weight", "mtp.L0.mlp_hc.inj", HC_mtp * HCH_mtp),
                },
                .q_proj = try self.uploadMtpTensorRowSliceW8(ms_ptr, "mtp.layers.0.self_attn.q_proj.weight", "mtp.L0.qsa.q", 2 * h_q_mtp * D_mtp, H, sh.qsa_q_row_off, sh.qsa_q_rows_local),
                .k_proj = try self.uploadMtpTensorRowSliceW8(ms_ptr, "mtp.layers.0.self_attn.k_proj.weight", "mtp.L0.qsa.k", h_kv_mtp * D_mtp, H, sh.qsa_kv_row_off, sh.qsa_kv_rows_local),
                .v_proj = try self.uploadMtpTensorRowSliceW8(ms_ptr, "mtp.layers.0.self_attn.v_proj.weight", "mtp.L0.qsa.v", h_kv_mtp * D_mtp, H, sh.qsa_kv_row_off, sh.qsa_kv_rows_local),
                .o_proj = try self.uploadMtpTensorColSliceW8(ms_ptr, "mtp.layers.0.self_attn.o_proj.weight", "mtp.L0.qsa.o", H, h_q_mtp * D_mtp, sh.qsa_o_k_lo, sh.qsa_o_k_slice),
                .q_norm = try self.uploadMtpTensor(ms_ptr, "mtp.layers.0.self_attn.q_norm.weight", "mtp.L0.qsa.q_norm", D_mtp),
                .k_norm = try self.uploadMtpTensor(ms_ptr, "mtp.layers.0.self_attn.k_norm.weight", "mtp.L0.qsa.k_norm", D_mtp),
                .idx_qk = try self.uploadMtpTensorW8(ms_ptr, "mtp.layers.0.self_attn.indexer.index_qk_proj.weight", "mtp.L0.qsa.idx_qk", (i_h_mtp + 1) * i_d_mtp, H),
                .idx_q_ln = try self.uploadMtpTensor(ms_ptr, "mtp.layers.0.self_attn.indexer.q_layernorm.weight", "mtp.L0.qsa.idx_q_ln", i_d_mtp),
                .idx_k_ln = try self.uploadMtpTensor(ms_ptr, "mtp.layers.0.self_attn.indexer.k_layernorm.weight", "mtp.L0.qsa.idx_k_ln", i_d_mtp),
                .moe_gate = try self.uploadMtpTensor(ms_ptr, "mtp.layers.0.mlp.gate.weight", "mtp.L0.moe.gate", n_exp_mtp * H),
                .sh_gate_w = try self.uploadMtpTensor(ms_ptr, "mtp.layers.0.mlp.shared_expert_gate.weight", "mtp.L0.moe.sh_gate_w", H),
                .sh_gate = try self.uploadMtpTensorRowSliceW8(ms_ptr, "mtp.layers.0.mlp.shared_expert.gate_proj.weight", "mtp.L0.moe.sh_gate", sh_inter_mtp, H, sh.moe_sh_off, sh.sh_inter_local),
                .sh_up = try self.uploadMtpTensorRowSliceW8(ms_ptr, "mtp.layers.0.mlp.shared_expert.up_proj.weight", "mtp.L0.moe.sh_up", sh_inter_mtp, H, sh.moe_sh_off, sh.sh_inter_local),
                .sh_down = try self.uploadMtpTensorColSliceW8(ms_ptr, "mtp.layers.0.mlp.shared_expert.down_proj.weight", "mtp.L0.moe.sh_down", H, sh_inter_mtp, sh.moe_sh_off, sh.sh_inter_local),
                .experts_w13 = try self.uploadMtpExpertsW13W8(ms_ptr, n_exp_mtp, inter_mtp, H, sh.tp_moe_off, sh.tp_inter_local),
                .experts_w2 = try self.uploadMtpExpertsW2W8(ms_ptr, n_exp_mtp, H, inter_mtp, sh.tp_moe_off, sh.tp_inter_local),
                .lm_head_q4 = try self.buildQ4ShadowLmHead(),
            };
        }

        if (offload_moe) {
            const qc = try device.createQueue(dev_idx, .normal);
            self.q_copy = qc;
            errdefer {
                device.destroyQueue(qc);
                self.q_copy = null;
            }
            var ep = try expert_pager.MoeExpertPager.initFromBlobs(
                allocator,
                device,
                qc,
                moe_w13_blobs.?,
                moe_w2_blobs.?,
                .{
                    .dev_idx = dev_idx,
                    .vram_kind = mem_kind,
                    .vram_budget_mb = cfg.moe_offload_vram_mb,
                    .ram_budget_mb = cfg.moe_offload_ram_mb,
                    .vram_slots_per_layer = cfg.moe_offload_vram_slots_per_layer,
                    .ram_slots_per_layer = cfg.moe_offload_ram_slots_per_layer,
                    .disk_path = cfg.moe_offload_disk_path,
                    .min_slots_per_layer = @max(@as(usize, 1), @as(usize, @intCast(mc.num_experts_per_tok))),
                },
            );
            errdefer ep.deinit();
            for (0..num_layers) |l| {
                ep.attachLayerDescTables(
                    l,
                    self.weights_arena.buf,
                    self.layers[l].moe.w13.descs.offset,
                    self.weights_arena.buf,
                    self.layers[l].moe.w2.descs.offset,
                );
            }
            self.expert_pager = ep;
        }

        if (self.ple_storage == .ram or self.num_ple_layers == 0 or tp_rank > 0) {
            if (self.stream) |*s| s.deinit();
            self.stream = null;
        }
        if (self.num_ple_layers == 0 or tp_rank > 0 or self.ple_storage != .ram) {
            if (self.owned_mmap) |mm| {
                hix2pack.Hix2PackStream.munmapReadOnly(mm);
                self.owned_mmap = null;
            }
            self.mapped_pack = null;
        }
        self.profile.rank_total_ns = elapsedNsSince(t_total0);
        if (self.is_real_weights or std.c.getenv("HIX2_LOAD_PROF") != null) {
            const ns_to_ms = 1.0 / 1_000_000.0;
            std.log.info(
                "load_profile rank={d}/{d} mmap={} drop_cache={} total={d:.1}ms open_mmap={d:.1}ms embed_lm={d:.1}ms ple={d:.1}ms hc={d:.1}ms attn={d:.1}ms moe_read={d:.1}ms moe_slice={d:.1}ms upload={d:.1}ms ({d:.2}GiB)",
                .{
                    tp_rank,
                    tp_world,
                    self.mapped_pack != null,
                    drop_page_cache_val,
                    @as(f64, @floatFromInt(self.profile.rank_total_ns)) * ns_to_ms,
                    @as(f64, @floatFromInt(self.profile.open_mmap_ns)) * ns_to_ms,
                    @as(f64, @floatFromInt(self.profile.embed_lm_ns)) * ns_to_ms,
                    @as(f64, @floatFromInt(self.profile.ple_ns)) * ns_to_ms,
                    @as(f64, @floatFromInt(self.profile.hc_quant_ns)) * ns_to_ms,
                    @as(f64, @floatFromInt(self.profile.attn_ns)) * ns_to_ms,
                    @as(f64, @floatFromInt(self.profile.moe_read_ns)) * ns_to_ms,
                    @as(f64, @floatFromInt(self.profile.moe_slice_ns)) * ns_to_ms,
                    @as(f64, @floatFromInt(self.profile.upload_ns)) * ns_to_ms,
                    @as(f64, @floatFromInt(self.profile.upload_bytes)) / (1024.0 * 1024.0 * 1024.0),
                },
            );
        }

        return self;
    }

    pub fn deinit(self: *Qwen4Weights) void {
        if (self.expert_pager) |*ep| {
            ep.deinit();
            self.expert_pager = null;
        }
        if (self.q_copy) |qc| {
            self.device.destroyQueue(qc);
            self.q_copy = null;
        }
        for (self.layers) |*lw| {
            if (lw.ple) |*p| {
                self.allocator.free(p.layer_multipliers);
                self.allocator.free(p.ngram_offsets);
                self.allocator.free(p.ngram_vocab_sizes);
                freePleBacking(self.allocator, p.ngram_backing);
            }
        }
        self.allocator.free(self.layers);
        self.weights_arena.deinit(self.device);
        if (self.stream) |*s| s.deinit();
        if (self.owned_mmap) |mm| {
            hix2pack.Hix2PackStream.munmapReadOnly(mm);
            self.owned_mmap = null;
        }
        self.mapped_pack = null;
    }
};

pub const Qwen4PrefixSnapshot = struct {
    prefix_tokens: usize = 0,
    comp_bytes: usize = 0,
    ple_states: [][]u8 = &.{},
    gdn_cstates: [][]u8 = &.{},
    gdn_rstates: [][]u8 = &.{},
    qsa_rings: [][]u8 = &.{},
    qsa_comps: [][]u8 = &.{},

    fn allocAndCopyArr(
        allocator: std.mem.Allocator,
        device: hal.DeviceHAL,
        arena: *const arena_mod.VramArena,
        slices: []const arena_mod.VramSlice,
        cap_bytes: ?usize,
    ) ![][]u8 {
        const out = try allocator.alloc([]u8, slices.len);
        var n_init: usize = 0;
        errdefer {
            for (0..n_init) |i| allocator.free(out[i]);
            allocator.free(out);
        }
        for (slices, 0..) |slc, i| {
            const sz = if (cap_bytes) |cb| @min(slc.size, cb) else slc.size;
            const buf = try allocator.alloc(u8, sz);
            errdefer allocator.free(buf);
            if (sz > 0) {
                try arena.copyOut(device, buf, .{ .va = slc.va, .offset = slc.offset, .size = sz });
            }
            out[i] = buf;
            n_init = i + 1;
        }
        return out;
    }

    fn freeArr(allocator: std.mem.Allocator, arr: [][]u8) void {
        for (arr) |b| allocator.free(b);
        if (arr.len > 0) allocator.free(arr);
    }

    pub fn compBytesForPrefix(mc: *const model_config.ModelConfig, prefix_tokens: usize) usize {
        const i_comp: usize = @max(@as(usize, 1), @as(usize, @intCast(mc.indexer_compress_ratio)));
        const i_d: usize = @intCast(mc.indexer_head_dim);
        return (prefix_tokens / i_comp) * i_d * 2;
    }

    pub fn saveFromArenaSlot(
        allocator: std.mem.Allocator,
        device: hal.DeviceHAL,
        mc: *const model_config.ModelConfig,
        state_arena: *const arena_mod.VramArena,
        sl: *const types.Qwen4SeqSlot,
        prefix_tokens: usize,
    ) !Qwen4PrefixSnapshot {
        const comp_bytes = compBytesForPrefix(mc, prefix_tokens);
        const ple = try allocAndCopyArr(allocator, device, state_arena, sl.ple_conv_state, null);
        errdefer freeArr(allocator, ple);
        const gdc = try allocAndCopyArr(allocator, device, state_arena, sl.gdn_conv_state, null);
        errdefer freeArr(allocator, gdc);
        const gdr = try allocAndCopyArr(allocator, device, state_arena, sl.gdn_rec_state, null);
        errdefer freeArr(allocator, gdr);
        const qr = try allocAndCopyArr(allocator, device, state_arena, sl.qsa_idx_k_ring, null);
        errdefer freeArr(allocator, qr);
        const qc = try allocAndCopyArr(allocator, device, state_arena, sl.qsa_idx_k_comp, comp_bytes);
        return .{
            .prefix_tokens = prefix_tokens,
            .comp_bytes = comp_bytes,
            .ple_states = ple,
            .gdn_cstates = gdc,
            .gdn_rstates = gdr,
            .qsa_rings = qr,
            .qsa_comps = qc,
        };
    }

    pub fn restoreToArenaSlot(
        self: *const Qwen4PrefixSnapshot,
        device: hal.DeviceHAL,
        state_arena: *const arena_mod.VramArena,
        sl: *const types.Qwen4SeqSlot,
    ) !void {
        for (self.ple_states, 0..) |b, i| try state_arena.copyIn(device, sl.ple_conv_state[i], b);
        for (self.gdn_cstates, 0..) |b, i| try state_arena.copyIn(device, sl.gdn_conv_state[i], b);
        for (self.gdn_rstates, 0..) |b, i| try state_arena.copyIn(device, sl.gdn_rec_state[i], b);
        for (self.qsa_rings, 0..) |b, i| try state_arena.copyIn(device, sl.qsa_idx_k_ring[i], b);
        for (self.qsa_comps, 0..) |b, i| {
            if (b.len > 0) {
                const dst = sl.qsa_idx_k_comp[i];
                try state_arena.copyIn(device, .{ .va = dst.va, .offset = dst.offset, .size = b.len }, b);
            }
        }
    }

    pub fn deinit(self: *Qwen4PrefixSnapshot, allocator: std.mem.Allocator) void {
        freeArr(allocator, self.ple_states);
        freeArr(allocator, self.gdn_cstates);
        freeArr(allocator, self.gdn_rstates);
        freeArr(allocator, self.qsa_rings);
        freeArr(allocator, self.qsa_comps);
        self.* = .{};
    }
};

/// Async VRAM-to-VRAM prefix snapshot engine using `hix2_batch_copy_u32` on a rank's
/// in-order compute queue (`rk.q`). Keeps zero PCIe BAR reads on capture/restore whenever
/// `snap_pool_buf` fits in VRAM, falling back to `Qwen4PrefixSnapshot` only on OOM.
pub const VramQwen4PrefixSnapshot = struct {
    pool_buf: hal.GpuBuf,
    descs_buf: hal.GpuBuf,
    slot_stride: usize,
    descs_per_slot: usize,
    num_slots: usize,
    max_comp_bytes: usize,
    ring_cap: usize,
    ring_cursor: usize = 0,

    pub const PoolEstimate = struct {
        full_bytes: u64,
        fit_bytes: u64,
        slot_stride_full: u64,
    };

    pub fn estimatePoolBytesTp(
        mc: *const model_config.ModelConfig,
        num_ple: usize,
        num_gdn: usize,
        num_qsa: usize,
        max_seq: usize,
        snap_n: usize,
        tp_world: u32,
    ) PoolEstimate {
        if (num_qsa == 0 or snap_n == 0) return .{ .full_bytes = 0, .fit_bytes = 0, .slot_stride_full = 0 };
        const sh = types.Qwen4ShardingPlan.init(mc, tp_world, 0) catch types.Qwen4ShardingPlan.init(mc, 1, 0) catch unreachable;
        const H: usize = @intCast(mc.hidden_size);
        const HC: usize = @intCast(mc.hc_count);
        const HCH: usize = HC * H;
        const c_gdn: usize = @intCast(sh.c_gdn_local);
        const h_v: usize = @intCast(sh.h_v_local);
        const d_k: usize = @intCast(sh.d_k);
        const d_v: usize = @intCast(sh.d_v);
        const i_d: usize = @intCast(mc.indexer_head_dim);
        const i_comp: usize = @max(@as(usize, 1), @as(usize, @intCast(mc.indexer_compress_ratio)));
        const ple_k_m1_dil: usize = @max(@as(usize, 1), @as(usize, @intCast(mc.ple_conv_kernel_size)) -| 1) * @as(usize, @intCast(@max(@as(u32, 1), mc.ngram_size)));
        const gdn_k_m1: usize = @max(@as(usize, 1), @as(usize, @intCast(mc.linear_conv_kernel_dim)) -| 1);

        const ple_st_sz = HCH * ple_k_m1_dil * 2;
        const gdn_cst_sz = c_gdn * gdn_k_m1 * 2;
        const gdn_rec_sz = h_v * d_v * d_k * 4;
        const qsa_ring_sz = i_comp * i_d * 2;
        const fixed_stride: u64 = @intCast(num_ple * std.mem.alignForward(usize, ple_st_sz, 256) +
            num_gdn * (std.mem.alignForward(usize, gdn_cst_sz, 256) + std.mem.alignForward(usize, gdn_rec_sz, 256)) +
            num_qsa * std.mem.alignForward(usize, qsa_ring_sz, 256));

        const comp_full = ((max_seq + i_comp - 1) / i_comp) * i_d * 2;
        const fit_seq: usize = @min(max_seq, @as(usize, 65536));
        const comp_fit = ((fit_seq + i_comp - 1) / i_comp) * i_d * 2;

        const stride_full = fixed_stride + @as(u64, num_qsa * std.mem.alignForward(usize, comp_full, 256));
        const stride_fit = fixed_stride + @as(u64, num_qsa * std.mem.alignForward(usize, comp_fit, 256));
        const n64: u64 = @intCast(snap_n);
        return .{
            .full_bytes = n64 * stride_full,
            .fit_bytes = n64 * stride_fit,
            .slot_stride_full = stride_full,
        };
    }

    pub fn tryInit(
        device: hal.DeviceHAL,
        dev_idx: u32,
        mem_kind: hal.MemKind,
        snap_n: usize,
        slot_stride: usize,
        descs_per_slot: usize,
        max_active_seqs: usize,
    ) ?VramQwen4PrefixSnapshot {
        return tryInitWithComp(device, dev_idx, mem_kind, snap_n, slot_stride, std.math.maxInt(usize), descs_per_slot, max_active_seqs);
    }

    fn tryInitWithComp(
        device: hal.DeviceHAL,
        dev_idx: u32,
        mem_kind: hal.MemKind,
        snap_n: usize,
        slot_stride: usize,
        max_comp_bytes: usize,
        descs_per_slot: usize,
        max_active_seqs: usize,
    ) ?VramQwen4PrefixSnapshot {
        if (snap_n == 0 or slot_stride == 0 or descs_per_slot == 0) return null;
        const pool_bytes = snap_n * slot_stride;
        const pool_buf = device.allocMem(dev_idx, pool_bytes, mem_kind) catch return null;
        const ring_cap = @max(snap_n * 2 + 8, max_active_seqs * 4 + 8);
        const descs_buf = device.allocMem(
            dev_idx,
            ring_cap * descs_per_slot * @sizeOf(abi.Hix2BatchCopyDesc),
            .host_pinned,
        ) catch {
            device.freeMem(pool_buf);
            return null;
        };
        if (descs_buf.host_ptr == null) {
            device.freeMem(descs_buf);
            device.freeMem(pool_buf);
            return null;
        }
        return .{
            .pool_buf = pool_buf,
            .descs_buf = descs_buf,
            .slot_stride = slot_stride,
            .descs_per_slot = descs_per_slot,
            .num_slots = snap_n,
            .max_comp_bytes = max_comp_bytes,
            .ring_cap = ring_cap,
        };
    }

    /// Attempts full VRAM snapshot pool first, then right-sizes `max_comp_bytes` and
    /// `num_slots` on OOM so tight-VRAM GPUs keep VRAM-to-VRAM snapshots without falling
    /// back to synchronous PCIe BAR `copyD2H`.
    pub fn tryInitFit(
        device: hal.DeviceHAL,
        dev_idx: u32,
        mem_kind: hal.MemKind,
        snap_n: usize,
        fixed_stride: usize,
        num_qsa_layers: usize,
        full_comp_sz: usize,
        descs_per_slot: usize,
        max_active_seqs: usize,
    ) ?VramQwen4PrefixSnapshot {
        if (snap_n == 0 or descs_per_slot == 0) return null;
        const comp_candidates = [_]usize{
            full_comp_sz,
            std.mem.alignForward(usize, full_comp_sz / 2, 256),
            std.mem.alignForward(usize, full_comp_sz / 4, 256),
            std.mem.alignForward(usize, full_comp_sz / 8, 256),
        };
        for (comp_candidates) |c_raw| {
            const c_cap = @min(full_comp_sz, c_raw);
            const stride = fixed_stride + num_qsa_layers * std.mem.alignForward(usize, c_cap, 256);
            if (tryInitWithComp(device, dev_idx, mem_kind, snap_n, stride, c_cap, descs_per_slot, max_active_seqs)) |vs| {
                return vs;
            }
        }
        var n = snap_n / 2;
        const small_comp = @min(full_comp_sz, std.mem.alignForward(usize, full_comp_sz / 4, 256));
        const small_stride = fixed_stride + num_qsa_layers * std.mem.alignForward(usize, small_comp, 256);
        while (n >= 2) : (n /= 2) {
            if (tryInitWithComp(device, dev_idx, mem_kind, n, small_stride, small_comp, descs_per_slot, max_active_seqs)) |vs| {
                return vs;
            }
        }
        return null;
    }

    pub fn deinit(self: *VramQwen4PrefixSnapshot, device: hal.DeviceHAL) void {
        device.freeMem(self.descs_buf);
        device.freeMem(self.pool_buf);
    }

    pub fn buildSlotCopyDescs(
        sl: *const types.Qwen4SeqSlot,
        snap_base_va: u64,
        comp_bytes: usize,
        is_save: bool,
        out_descs: []abi.Hix2BatchCopyDesc,
    ) usize {
        return buildSlotCopyDescsBounded(sl, snap_base_va, comp_bytes, std.math.maxInt(usize), is_save, out_descs);
    }

    pub fn buildSlotCopyDescsBounded(
        sl: *const types.Qwen4SeqSlot,
        snap_base_va: u64,
        comp_bytes: usize,
        max_comp_bytes: usize,
        is_save: bool,
        out_descs: []abi.Hix2BatchCopyDesc,
    ) usize {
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
                    const snap_va = snap_base_va + off;
                    out_descs[n_descs] = .{
                        .src_va = if (is_save) s.va else snap_va,
                        .dst_va = if (is_save) snap_va else s.va,
                        .count_u32 = @intCast(s.size / 4),
                        .pad = 0,
                    };
                    n_descs += 1;
                }
                off += std.mem.alignForward(usize, s.size, 256);
            }
        }
        for (sl.qsa_idx_k_comp) |s| {
            const cap = @min(s.size, max_comp_bytes);
            const copy_bytes = @min(cap, comp_bytes);
            if (copy_bytes > 0) {
                const snap_va = snap_base_va + off;
                out_descs[n_descs] = .{
                    .src_va = if (is_save) s.va else snap_va,
                    .dst_va = if (is_save) snap_va else s.va,
                    .count_u32 = @intCast(copy_bytes / 4),
                    .pad = 0,
                };
                n_descs += 1;
            }
            off += std.mem.alignForward(usize, cap, 256);
        }
        return n_descs;
    }

    pub fn submitSlotCopyAsync(
        self: *VramQwen4PrefixSnapshot,
        device: hal.DeviceHAL,
        q: hal.QueueHandle,
        batch_copy_u32: hal.KernelDesc,
        snap_idx: usize,
        sl: *const types.Qwen4SeqSlot,
        comp_bytes: usize,
        is_save: bool,
    ) !void {
        if (snap_idx >= self.num_slots or comp_bytes > self.max_comp_bytes) return error.OutOfMemory;
        const ring_slot = self.ring_cursor % self.ring_cap;
        self.ring_cursor +%= 1;
        const base_idx = ring_slot * self.descs_per_slot;
        const descs: [*]abi.Hix2BatchCopyDesc = @ptrCast(@alignCast(self.descs_buf.host_ptr.?));
        const snap_base_va = self.pool_buf.va + snap_idx * self.slot_stride;
        const n_descs = buildSlotCopyDescsBounded(
            sl,
            snap_base_va,
            comp_bytes,
            self.max_comp_bytes,
            is_save,
            descs[base_idx .. base_idx + self.descs_per_slot],
        );
        if (n_descs == 0) return;
        const args = abi.Hix2BatchCopyArgs{
            .descs_va = self.descs_buf.va + base_idx * @sizeOf(abi.Hix2BatchCopyDesc),
            .num_descs = @intCast(n_descs),
            .pad = 0,
        };
        try device.submitKernelEx(
            q,
            batch_copy_u32,
            .{ @intCast(n_descs), 1, 1 },
            .{ 256, 1, 1 },
            0,
            std.mem.asBytes(&args),
            null,
            types.q_sys,
        );
    }
};

pub const Qwen4SnapSlot = struct {
    used: bool = false,
    in_vram: bool = false,
    last_used_seq: u64 = 0,
    comp_bytes: usize = 0,
    snap: Qwen4PrefixSnapshot = .{},
};

pub const Qwen4SwappedState = struct {
    num_blocks: usize = 0,
    prompt_len: usize = 0,
    processed_pos: usize = 0,
    generated_count: u32 = 0,
    cached_prefix_len: usize = 0,
    cached_prompt_tokens: usize = 0,
    rope_delta: i32 = 0,
    mrope_pos: []u32 = &.{},
    vis_emb: []u16 = &.{},
    vis_dst_pos: []u32 = &.{},
    history: std.ArrayList(u32) = .empty,
    swapped_kv: KvOffloadMod.SwappedSeq = .{},
    snap: Qwen4PrefixSnapshot = .{},
    peer_swapped_kv: []KvOffloadMod.SwappedSeq = &.{},
    peer_snaps: []Qwen4PrefixSnapshot = &.{},
};

pub const Qwen4WaitingReq = struct {
    req_id: u64,
    prompt_tokens: []u32,
    vis_emb: []u16 = &.{},
    vis_dst_pos: []u32 = &.{},
    mrope_pos: []u32 = &.{},
    rope_delta: i32 = 0,
    sampling: api.SamplingParams,
    eos_token_id: ?u32,
    preserved_cached_prompt_tokens: ?usize = null,
    swapped: ?Qwen4SwappedState = null,

    pub fn freeVisionHostState(self: *Qwen4WaitingReq, allocator: std.mem.Allocator) void {
        if (self.mrope_pos.len > 0) allocator.free(self.mrope_pos);
        if (self.vis_emb.len > 0) allocator.free(self.vis_emb);
        if (self.vis_dst_pos.len > 0) allocator.free(self.vis_dst_pos);
        self.mrope_pos = &.{};
        self.vis_emb = &.{};
        self.vis_dst_pos = &.{};
        self.rope_delta = 0;
    }
};

pub const PleWorker = struct {
    allocator: std.mem.Allocator,
    io: std.Io,
    w: *const Qwen4Weights,
    disk_reader: ?*ngram.DiskPleReader,
    host_ngram_rids: []u64,
    ple_stage_bufs: [2]hal.GpuBuf,
    ple_stage_vas: [abi.HIX2_TP_MAX_WORLD][2]u64 = @splat(.{ 0, 0 }),
    ple_ready_sigs: []hal.Signal,
    tp_world: u32 = 1,
    use_async: bool,

    mutex: std.Io.Mutex = .init,
    cv_work: std.Io.Condition = .init,
    cv_done: std.Io.Condition = .init,
    stop: bool = false,
    has_job: bool = false,
    busy: bool = false,
    job_buf_idx: u8 = 0,
    job_m_tot: u32 = 0,
    job_ple_e_stride: usize = 0,
    job_ng_eos: u32 = 0,
    job_items: []types.PleSeqSlice,
    job_n_items: usize = 0,
    last_err: ?anyerror = null,
    thread: ?std.Thread = null,
    pool: ?*cpu_pool.ThreadPool = null,

    const min_mt_tokens: u32 = 32;

    pub fn pleSig(self: *const PleWorker, rank: usize, ple_idx: usize) hal.Signal {
        return self.ple_ready_sigs[ple_idx * @max(@as(usize, 1), self.tp_world) + rank];
    }

    pub fn init(
        allocator: std.mem.Allocator,
        io: std.Io,
        device: hal.DeviceHAL,
        w: *const Qwen4Weights,
        disk_reader: ?*ngram.DiskPleReader,
        host_ngram_rids: []u64,
        max_active_seqs: usize,
        stage_bytes: usize,
        tp_world: u32,
        enable_async: bool,
    ) !*PleWorker {
        const pw = try allocator.create(PleWorker);
        errdefer allocator.destroy(pw);

        const max_s = @max(max_active_seqs, 1);
        const job_items = try allocator.alloc(types.PleSeqSlice, max_s);
        errdefer allocator.free(job_items);

        const num_ple = w.num_ple_layers;
        const w_cnt: usize = @max(@as(usize, 1), tp_world);
        var stage0: hal.GpuBuf = .{ .va = 0, .size = 0, .handle = 0, .host_ptr = null, .kind = .host_pinned, .dev_idx = 0 };
        var stage1: hal.GpuBuf = .{ .va = 0, .size = 0, .handle = 0, .host_ptr = null, .kind = .host_pinned, .dev_idx = 0 };
        var stage_vas: [abi.HIX2_TP_MAX_WORLD][2]u64 = @splat(.{ 0, 0 });
        var sigs: []hal.Signal = &.{};
        var use_async = false;

        if (enable_async and num_ple > 0 and w_cnt <= abi.HIX2_TP_MAX_WORLD) {
            const total_sigs = num_ple * w_cnt;
            sigs = try allocator.alloc(hal.Signal, total_sigs);
            errdefer allocator.free(sigs);
            var sigs_inited: usize = 0;
            errdefer {
                for (0..sigs_inited) |idx| {
                    device.freeSignal(@intCast(idx % w_cnt), sigs[idx]);
                }
            }
            for (0..total_sigs) |idx| {
                sigs[idx] = try device.allocSignal(@intCast(idx % w_cnt));
                sigs_inited += 1;
            }
            var all_sigs_ok = true;
            for (sigs) |s| {
                if (s.host_ptr == null or s.handle_va == 0) {
                    all_sigs_ok = false;
                    break;
                }
            }
            if (all_sigs_ok) {
                stage0 = try device.allocMem(0, stage_bytes, .host_pinned);
                errdefer device.freeMem(stage0);
                stage1 = try device.allocMem(0, stage_bytes, .host_pinned);
                errdefer device.freeMem(stage1);
                if (stage0.host_ptr != null and stage1.host_ptr != null) {
                    stage_vas[0] = .{ stage0.va, stage1.va };
                    var peer_ok = true;
                    for (1..w_cnt) |r| {
                        stage_vas[r][0] = device.enablePeerAccess(0, @intCast(r), stage0) catch {
                            peer_ok = false;
                            break;
                        };
                        stage_vas[r][1] = device.enablePeerAccess(0, @intCast(r), stage1) catch {
                            peer_ok = false;
                            break;
                        };
                    }
                    if (peer_ok) {
                        use_async = true;
                    } else {
                        device.freeMem(stage1);
                        device.freeMem(stage0);
                        stage0.size = 0;
                        stage1.size = 0;
                    }
                } else {
                    device.freeMem(stage1);
                    device.freeMem(stage0);
                    stage0.size = 0;
                    stage1.size = 0;
                }
            }
        }

        pw.* = .{
            .allocator = allocator,
            .io = io,
            .w = w,
            .disk_reader = disk_reader,
            .host_ngram_rids = host_ngram_rids,
            .ple_stage_bufs = .{ stage0, stage1 },
            .ple_stage_vas = stage_vas,
            .ple_ready_sigs = sigs,
            .tp_world = @intCast(w_cnt),
            .use_async = use_async,
            .job_items = job_items,
        };
        return pw;
    }

    pub fn stopAndJoin(self: *PleWorker) void {
        self.mutex.lockUncancelable(self.io);
        self.stop = true;
        self.cv_work.signal(self.io);
        self.mutex.unlock(self.io);
        if (self.thread) |thr| {
            thr.join();
            self.thread = null;
        }
    }

    pub fn freeGpuAndDestroy(self: *PleWorker, device: hal.DeviceHAL, gpu_idle: bool) void {
        self.stopAndJoin();
        if (self.pool) |p| {
            p.deinit();
            self.pool = null;
        }
        if (gpu_idle) {
            if (self.ple_stage_bufs[1].size > 0) device.freeMem(self.ple_stage_bufs[1]);
            if (self.ple_stage_bufs[0].size > 0) device.freeMem(self.ple_stage_bufs[0]);
            const w_cnt: usize = @max(@as(usize, 1), self.tp_world);
            for (self.ple_ready_sigs, 0..) |s, idx| device.freeSignal(@intCast(idx % w_cnt), s);
        }
        if (self.ple_ready_sigs.len > 0) self.allocator.free(self.ple_ready_sigs);
        self.allocator.free(self.job_items);
        self.allocator.destroy(self);
    }

    pub fn startJob(
        self: *PleWorker,
        buf_idx: u8,
        m_tot: u32,
        ple_e_stride: usize,
        ng_eos: u32,
        items: []const types.PleSeqSlice,
    ) !void {
        if (self.thread == null) {
            self.thread = try std.Thread.spawn(.{}, run, .{self});
        }
        std.debug.assert(items.len <= self.job_items.len);
        for (self.ple_ready_sigs) |sig| {
            @atomicStore(i64, @as(*i64, @ptrCast(@volatileCast(sig.host_ptr.?))), 1, .release);
        }
        self.mutex.lockUncancelable(self.io);
        std.debug.assert(!self.has_job and !self.busy);
        self.job_buf_idx = buf_idx;
        self.job_m_tot = m_tot;
        self.job_ple_e_stride = ple_e_stride;
        self.job_ng_eos = ng_eos;
        @memcpy(self.job_items[0..items.len], items);
        self.job_n_items = items.len;
        self.last_err = null;
        self.has_job = true;
        self.cv_work.signal(self.io);
        self.mutex.unlock(self.io);
    }

    pub fn waitDone(self: *PleWorker) !void {
        self.mutex.lockUncancelable(self.io);
        while (self.has_job or self.busy) {
            self.cv_done.waitUncancelable(self.io, &self.mutex);
        }
        const err = self.last_err;
        self.last_err = null;
        self.mutex.unlock(self.io);
        if (err) |e| return e;
    }

    fn computeItemRowIds(
        self: *PleWorker,
        pw: *const types.LayerPleWeights,
        it: types.PleSeqSlice,
        m_tot: u32,
        ng_eos: u32,
        n_ng_heads: usize,
        it_rids: []u64,
    ) !void {
        const mc = &self.w.mc;
        const history = it.history_ptr[0..it.history_len];
        if (m_tot >= min_mt_tokens and it.len >= 64) {
            if (self.pool) |pool| {
                const HashCtx = struct {
                    history: []const u32,
                    pos_start: usize,
                    ng_eos: u32,
                    ngram_size: u32,
                    heads_per_ngram: u32,
                    n_ng_heads: usize,
                    mults: []const i64,
                    vsizes: []const i64,
                    offs: []const i64,
                    out_rids: []u64,
                    err_flag: std.atomic.Value(u32),
                };
                var hctx = HashCtx{
                    .history = history,
                    .pos_start = it.pos_start,
                    .ng_eos = ng_eos,
                    .ngram_size = mc.ngram_size,
                    .heads_per_ngram = mc.heads_per_ngram,
                    .n_ng_heads = n_ng_heads,
                    .mults = pw.layer_multipliers,
                    .vsizes = pw.ngram_vocab_sizes,
                    .offs = pw.ngram_offsets,
                    .out_rids = it_rids,
                    .err_flag = .init(0),
                };
                const hashWork = struct {
                    fn run(ctx: *const HashCtx, start: usize, end: usize) void {
                        if (start >= end) return;
                        ngram.computeNgramRowIdsFromHistory(
                            ctx.history,
                            ctx.pos_start + start,
                            end - start,
                            ctx.ng_eos,
                            ctx.ngram_size,
                            ctx.heads_per_ngram,
                            ctx.mults,
                            ctx.vsizes,
                            ctx.offs,
                            ctx.out_rids[start * ctx.n_ng_heads .. end * ctx.n_ng_heads],
                        ) catch {
                            @constCast(&ctx.err_flag).store(1, .release);
                        };
                    }
                }.run;
                pool.parallelForStatic(it.len, &hctx, hashWork);
                if (hctx.err_flag.load(.acquire) != 0) return error.OutOfBounds;
                return;
            }
        }
        try ngram.computeNgramRowIdsFromHistory(
            history,
            it.pos_start,
            it.len,
            ng_eos,
            mc.ngram_size,
            mc.heads_per_ngram,
            pw.layer_multipliers,
            pw.ngram_vocab_sizes,
            pw.ngram_offsets,
            it_rids,
        );
    }

    fn gatherRamShards(
        self: *PleWorker,
        pw: *const types.LayerPleWeights,
        views: []const ngram.ShardInt8View,
        m_tot: u32,
        rids_slice: []const u64,
        e_slice: []u16,
    ) !void {
        if (m_tot >= min_mt_tokens and rids_slice.len >= 512) {
            if (self.pool) |pool| {
                const GatherCtx = struct {
                    rids: []const u64,
                    views: []const ngram.ShardInt8View,
                    spec: ngram.NgramTableSpec,
                    out_f16: []u16,
                    hd: usize,
                    err_code: std.atomic.Value(u32),
                };
                var gctx = GatherCtx{
                    .rids = rids_slice,
                    .views = views,
                    .spec = pw.ngram_spec,
                    .out_f16 = e_slice,
                    .hd = @intCast(pw.ngram_spec.head_dim),
                    .err_code = .init(0),
                };
                const gatherWork = struct {
                    fn run(ctx: *const GatherCtx, start: usize, end: usize) void {
                        if (start >= end) return;
                        ngram.gatherInt8ShardsToF16(
                            ctx.rids[start..end],
                            ctx.views,
                            ctx.spec,
                            ctx.out_f16[start * ctx.hd .. end * ctx.hd],
                        ) catch |e| {
                            const code: u32 = switch (e) {
                                error.InvalidShardIndex => 1,
                                error.InvalidRowIndex => 2,
                                else => 3,
                            };
                            @constCast(&ctx.err_code).store(code, .release);
                        };
                    }
                }.run;
                pool.parallelForStatic(rids_slice.len, &gctx, gatherWork);
                return switch (gctx.err_code.load(.acquire)) {
                    0 => {},
                    1 => error.InvalidShardIndex,
                    2 => error.InvalidRowIndex,
                    else => error.LengthMismatch,
                };
            }
        }
        try ngram.gatherInt8ShardsToF16(rids_slice, views, pw.ngram_spec, e_slice);
    }

    fn gatherForJob(
        self: *PleWorker,
        buf_idx: u8,
        m_tot: u32,
        ple_e_stride: usize,
        ng_eos: u32,
        items: []const types.PleSeqSlice,
    ) void {
        const mc = &self.w.mc;
        const ple_dim: usize = @intCast(mc.ple_embed_dim);
        const rid_stride: usize = @as(usize, m_tot) * @as(usize, mc.ngram_size) * @as(usize, mc.heads_per_ngram);
        const stage_hp = self.ple_stage_bufs[buf_idx].host_ptr.?;
        var released: usize = 0;
        var run_err: ?anyerror = null;

        defer {
            if (released < self.ple_ready_sigs.len) {
                for (self.ple_ready_sigs[released..]) |sig| {
                    @atomicStore(i64, @as(*i64, @ptrCast(@volatileCast(sig.host_ptr.?))), 0, .release);
                }
            }
            self.mutex.lockUncancelable(self.io);
            if (run_err) |e| self.last_err = e;
            self.busy = false;
            self.cv_done.broadcast(self.io);
            self.mutex.unlock(self.io);
        }

        if (m_tot >= min_mt_tokens and self.pool == null) {
            const cpu_cnt = std.Thread.getCpuCount() catch 1;
            const n_thr = @max(@as(usize, 1), @min(cpu_cnt, 8));
            if (n_thr > 1) {
                self.pool = cpu_pool.ThreadPool.init(self.allocator, n_thr) catch null;
            }
        }

        for (self.w.layers) |*lw| {
            const pw = if (lw.ple) |*p| p else continue;
            const n_ng_heads: usize = pw.ngram_offsets.len;
            const rids_slice = self.host_ngram_rids[lw.ple_idx * rid_stride ..][0 .. @as(usize, m_tot) * n_ng_heads];
            const dst_ptr: [*]u16 = @ptrCast(@alignCast(stage_hp + lw.ple_idx * ple_e_stride));
            const e_slice = dst_ptr[0 .. @as(usize, m_tot) * ple_dim];

            for (items) |it| {
                const it_rids = rids_slice[@as(usize, it.tok_off) * n_ng_heads ..][0 .. @as(usize, it.len) * n_ng_heads];
                self.computeItemRowIds(pw, it, m_tot, ng_eos, n_ng_heads, it_rids) catch |e| {
                    run_err = e;
                    return;
                };
            }

            switch (pw.ngram_backing) {
                .ram => |rb| self.gatherRamShards(pw, rb.views, m_tot, rids_slice, e_slice) catch |e| {
                    run_err = e;
                    return;
                },
                .disk => |descs| {
                    const job = [_]ngram.DiskPleReader.GatherJob{.{
                        .row_ids = rids_slice,
                        .shards = descs,
                        .spec = pw.ngram_spec,
                        .out_f16 = e_slice,
                    }};
                    self.disk_reader.?.gatherManyToF16(&job) catch |e| {
                        run_err = e;
                        return;
                    };
                },
            }

            asm volatile ("sfence" ::: .{ .memory = true });
            const w_cnt: usize = @max(@as(usize, 1), self.tp_world);
            const sig_base = lw.ple_idx * w_cnt;
            const sig_end = sig_base + w_cnt;
            for (self.ple_ready_sigs[sig_base..sig_end]) |sig| {
                const sig_ptr: *i64 = @ptrCast(@volatileCast(sig.host_ptr.?));
                @atomicStore(i64, sig_ptr, 0, .release);
            }
            released = sig_end;
        }
    }

    fn run(self: *PleWorker) void {
        while (true) {
            self.mutex.lockUncancelable(self.io);
            while (!self.has_job and !self.stop) {
                self.cv_work.waitUncancelable(self.io, &self.mutex);
            }
            if (self.stop and !self.has_job) {
                self.mutex.unlock(self.io);
                return;
            }
            self.has_job = false;
            self.busy = true;
            const buf_idx = self.job_buf_idx;
            const m_tot = self.job_m_tot;
            const ple_e_stride = self.job_ple_e_stride;
            const ng_eos = self.job_ng_eos;
            const n_items = self.job_n_items;
            self.mutex.unlock(self.io);

            self.gatherForJob(buf_idx, m_tot, ple_e_stride, ng_eos, self.job_items[0..n_items]);
        }
    }
};

pub const Qwen4PeerRank = struct {
    dev_idx: u32,
    q: hal.QueueHandle,
    sig: hal.Signal,
    drain_sig: hal.Signal,
    k: types.Qwen4Kernels,
    w: Qwen4Weights,
    state_arena: arena_mod.VramArena,
    scratch_arena: arena_mod.VramArena,
    kv_pager: ?KvPagerMod.KvPager = null,
    qsa_kvstream: ?qsa_kvstream_mod.QsaKvStream = null,
    radix: ?RadixMod.RadixTree = null,
    kv_q_copy: ?hal.QueueHandle = null,
    owns_kv_q_copy: bool = false,
    kv_offload: ?KvOffloadMod.KvOffloadStore = null,
    snaps: []Qwen4PrefixSnapshot,
    vram_snap: ?VramQwen4PrefixSnapshot = null,
    tp_logits_stage: ?hal.GpuBuf = null,
    scratch: types.Qwen4Scratch,
    slots: []types.Qwen4SeqSlot,
    zero_descs_buf: hal.GpuBuf,
    graph_cache: types.Qwen4GraphCache = .{},
};

pub const Qwen4RankView = struct {
    rank: usize,
    dev_idx: u32,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    drain_sig: *hal.Signal,
    k: *const types.Qwen4Kernels,
    w: *Qwen4Weights,
    state_arena: *arena_mod.VramArena,
    scratch_arena: *arena_mod.VramArena,
    kv_pager: *?KvPagerMod.KvPager,
    qsa_kvstream: *?qsa_kvstream_mod.QsaKvStream,
    radix: *?RadixMod.RadixTree,
    kv_offload: *?KvOffloadMod.KvOffloadStore,
    vram_snap: *?VramQwen4PrefixSnapshot,
    tp_logits_stage: ?hal.GpuBuf,
    scratch: *const types.Qwen4Scratch,
    slots: []types.Qwen4SeqSlot,
    zero_descs_buf: hal.GpuBuf,
};

pub const RankResources = struct {
    state_arena: arena_mod.VramArena,
    scratch_arena: arena_mod.VramArena,
    kv_pager: ?KvPagerMod.KvPager,
    qsa_kvstream: ?qsa_kvstream_mod.QsaKvStream,
    radix: ?RadixMod.RadixTree,
    kv_q_copy: ?hal.QueueHandle,
    owns_kv_q_copy: bool,
    kv_offload: ?KvOffloadMod.KvOffloadStore,
    vram_snap: ?VramQwen4PrefixSnapshot,
    tp_logits_stage: ?hal.GpuBuf,
    scratch: types.Qwen4Scratch,
    slots: []types.Qwen4SeqSlot,
    zero_descs_buf: hal.GpuBuf,
    zero_descs_per_slot: usize,
    max_split_toks: u32,

    pub fn deinitAll(self: *RankResources, allocator: std.mem.Allocator, device: hal.DeviceHAL) void {
        if (self.tp_logits_stage) |b| device.freeMem(b);
        if (self.vram_snap) |*vs| vs.deinit(device);
        if (self.radix) |*rt| rt.deinit();
        for (self.slots) |*sl| {
            sl.history.deinit(allocator);
            allocator.free(sl.ple_conv_state);
            allocator.free(sl.gdn_conv_state);
            allocator.free(sl.gdn_rec_state);
            allocator.free(sl.qsa_idx_k_ring);
            allocator.free(sl.qsa_idx_k_comp);
        }
        allocator.free(self.slots);
        if (self.kv_offload) |*kvo| kvo.deinit();
        if (self.qsa_kvstream) |*qs| qs.deinit();
        if (self.owns_kv_q_copy) {
            if (self.kv_q_copy) |kc| device.destroyQueue(kc);
        }
        if (self.kv_pager) |*kp| kp.deinit();
        device.freeMem(self.zero_descs_buf);
        self.scratch_arena.deinit(device);
        self.state_arena.deinit(device);
    }
};

pub fn initRankResources(
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    dev_idx: u32,
    mem_kind: hal.MemKind,
    weights: *const Qwen4Weights,
    cfg: types.Qwen4EngineConfig,
    tp_world: u32,
    use_qsa_ws: bool,
) !RankResources {
    const mc = &weights.mc;
    const sh = weights.sh;
    const max_m: usize = @intCast(cfg.max_chunk);
    const max_seq: usize = @intCast(cfg.max_seq_len);
    const H: usize = @intCast(mc.hidden_size);
    const HC: usize = @intCast(mc.hc_count);
    const HCH: usize = HC * H;
    const R_hc: usize = @intCast(mc.hc_lowrank);
    const d_k: usize = @intCast(sh.d_k);
    const h_v: usize = @intCast(sh.h_v_local);
    const d_v: usize = @intCast(sh.d_v);
    const c_gdn: usize = @intCast(sh.c_gdn_local);
    const vdim: usize = @intCast(sh.v_dim_local);
    const h_q: usize = @intCast(sh.h_q_local);
    const h_kv: usize = @intCast(sh.h_kv_local);
    const D: usize = @intCast(mc.head_dim);
    const i_h: usize = @intCast(mc.indexer_n_heads);
    const i_d: usize = @intCast(mc.indexer_head_dim);
    const i_comp: usize = @max(@as(usize, 1), @as(usize, @intCast(mc.indexer_compress_ratio)));
    const top_k: usize = @intCast(mc.num_experts_per_tok);
    const n_exp: usize = @intCast(mc.n_routed_experts);
    const inter: usize = @intCast(sh.max_inter_local);
    const sh_inter: usize = @intCast(sh.max_sh_inter_local);
    const vocab_local: usize = @intCast(sh.vocab_local);
    const ple_k_m1_dil: usize = @max(@as(usize, 1), @as(usize, @intCast(mc.ple_conv_kernel_size)) -| 1) * @as(usize, @intCast(@max(@as(u32, 1), mc.ngram_size)));
    const gdn_k_m1: usize = @max(@as(usize, 1), @as(usize, @intCast(mc.linear_conv_kernel_dim)) -| 1);
    const blk_sz: usize = 16;
    const num_blocks: usize = (max_seq + blk_sz - 1) / blk_sz;
    const num_comp_blocks: usize = (max_seq + i_comp - 1) / i_comp;
    const max_sel: usize = @max(@as(usize, 1), @as(usize, @intCast(mc.indexer_budget)) / i_comp);
    const max_pairs: usize = max_m * top_k;
    const max_ctas: usize = types.moeMaxCtas(@intCast(max_pairs), @intCast(n_exp), 16);

    const ple_st_sz = HCH * ple_k_m1_dil * 2;
    const gdn_cst_sz = c_gdn * gdn_k_m1 * 2;
    const gdn_rec_sz = h_v * d_v * d_k * 4;
    const qsa_ring_sz = i_comp * i_d * 2;
    const qsa_comp_sz = num_comp_blocks * i_d * 2;

    const zero_descs_per_slot: usize = weights.num_ple_layers + 2 * weights.num_gdn_layers + weights.num_qsa_layers;
    const snap_descs_per_slot: usize = zero_descs_per_slot + weights.num_qsa_layers;
    const zero_descs_buf = try device.allocMem(
        dev_idx,
        @max(@as(usize, 1), cfg.max_active_seqs * zero_descs_per_slot) * @sizeOf(abi.Hix2BatchCopyDesc),
        .host_pinned,
    );
    errdefer device.freeMem(zero_descs_buf);

    const non_kv_per_slot =
        weights.num_ple_layers * (std.mem.alignForward(usize, ple_st_sz, 256) + 256) +
        weights.num_gdn_layers * (std.mem.alignForward(usize, gdn_cst_sz, 256) + std.mem.alignForward(usize, gdn_rec_sz, 256) + 512) +
        weights.num_qsa_layers * (std.mem.alignForward(usize, qsa_ring_sz, 256) + std.mem.alignForward(usize, qsa_comp_sz, 256) + 512);
    const use_qsa_stream = (weights.num_qsa_layers > 0 and !use_qsa_ws and cfg.kv_resident_tokens > 0);
    const blk_bytes = KvPagerMod.bytesPerBlock(cfg.kv_mode, h_kv, D, blk_sz);
    const total_host_qsa = weights.num_qsa_layers + @as(usize, if (cfg.speculator_mode == .mtp or weights.mtp != null) 1 else 0);
    const stream_plan_opt: ?qsa_kvstream_mod.StreamPlan = if (use_qsa_stream)
        qsa_kvstream_mod.planFromParams(
            weights.num_qsa_layers,
            total_host_qsa,
            cfg.max_seq_len,
            cfg.kv_resident_tokens,
            cfg.kv_host_tokens,
            cfg.max_active_seqs,
            mc.indexer_budget,
            @intCast(i_comp),
            blk_sz,
            blk_bytes,
            tp_world,
        )
    else
        null;
    const kv_blocks: usize = if (cfg.kv_blocks_per_layer > 0)
        cfg.kv_blocks_per_layer
    else if (stream_plan_opt) |sp|
        sp.n_host_blocks
    else
        cfg.max_active_seqs * num_blocks;
    const qsa_specs = try allocator.alloc(KvPagerMod.KvLayerSpec, weights.num_qsa_layers);
    defer allocator.free(qsa_specs);
    @memset(qsa_specs, KvPagerMod.KvLayerSpec{ .window = 0 });
    const kv_arena_bytes = if (weights.num_qsa_layers > 0 and use_qsa_stream)
        KvPagerMod.KvPager.requiredMetadataArenaBytes(qsa_specs, cfg.max_active_seqs, max_seq)
    else if (weights.num_qsa_layers > 0 and !use_qsa_ws)
        KvPagerMod.KvPager.requiredArenaBytes(cfg.kv_mode, qsa_specs, cfg.max_active_seqs, kv_blocks, max_seq, h_kv, D)
    else
        0;
    const state_bytes = cfg.max_active_seqs * non_kv_per_slot + kv_arena_bytes + 16384;

    var state_arena = try arena_mod.VramArena.init(device, dev_idx, state_bytes, mem_kind);
    errdefer state_arena.deinit(device);

    const slots = try allocator.alloc(types.Qwen4SeqSlot, cfg.max_active_seqs);
    errdefer allocator.free(slots);
    var slots_inited: usize = 0;
    errdefer {
        for (slots[0..slots_inited]) |*sl| {
            allocator.free(sl.ple_conv_state);
            allocator.free(sl.gdn_conv_state);
            allocator.free(sl.gdn_rec_state);
            allocator.free(sl.qsa_idx_k_ring);
            allocator.free(sl.qsa_idx_k_comp);
        }
    }
    for (0..cfg.max_active_seqs) |si| {
        const p_arr = try allocator.alloc(arena_mod.VramSlice, weights.num_ple_layers);
        errdefer allocator.free(p_arr);
        for (p_arr) |*v| v.* = try state_arena.alloc(ple_st_sz, 256);

        const gc_arr = try allocator.alloc(arena_mod.VramSlice, weights.num_gdn_layers);
        errdefer allocator.free(gc_arr);
        for (gc_arr) |*v| v.* = try state_arena.alloc(gdn_cst_sz, 256);

        const gr_arr = try allocator.alloc(arena_mod.VramSlice, weights.num_gdn_layers);
        errdefer allocator.free(gr_arr);
        for (gr_arr) |*v| v.* = try state_arena.alloc(gdn_rec_sz, 256);

        const qr_arr = try allocator.alloc(arena_mod.VramSlice, weights.num_qsa_layers);
        errdefer allocator.free(qr_arr);
        for (qr_arr) |*v| v.* = try state_arena.alloc(qsa_ring_sz, 256);

        const qc_arr = try allocator.alloc(arena_mod.VramSlice, weights.num_qsa_layers);
        errdefer allocator.free(qc_arr);
        for (qc_arr) |*v| v.* = try state_arena.alloc(qsa_comp_sz, 256);

        slots[si] = .{
            .slot_idx = si,
            .ple_conv_state = p_arr,
            .gdn_conv_state = gc_arr,
            .gdn_rec_state = gr_arr,
            .qsa_idx_k_ring = qr_arr,
            .qsa_idx_k_comp = qc_arr,
        };
        slots_inited = si + 1;
    }

    var kv_pager_opt: ?KvPagerMod.KvPager = if (weights.num_qsa_layers > 0 and !use_qsa_ws)
        try KvPagerMod.KvPager.initEx(allocator, device, &state_arena, cfg.kv_mode, qsa_specs, cfg.max_active_seqs, kv_blocks, max_seq, h_kv, D, !use_qsa_stream)
    else
        null;
    errdefer if (kv_pager_opt) |*kp| kp.deinit();

    var radix_opt: ?RadixMod.RadixTree = if (weights.num_qsa_layers > 0 and !use_qsa_ws) blk: {
        const l_idxs = try allocator.alloc(usize, weights.num_qsa_layers);
        defer allocator.free(l_idxs);
        for (0..weights.num_qsa_layers) |qi| l_idxs[qi] = qi;
        break :blk RadixMod.RadixTree.initWithLayers(allocator, l_idxs);
    } else null;
    errdefer if (radix_opt) |*rt| rt.deinit();

    var kv_q_copy: ?hal.QueueHandle = weights.q_copy;
    var owns_kv_q_copy = false;
    errdefer if (owns_kv_q_copy) {
        if (kv_q_copy) |kc| device.destroyQueue(kc);
    };
    var kv_offload_opt: ?KvOffloadMod.KvOffloadStore = null;
    if (cfg.kvOffloadEnabled() and !use_qsa_stream) {
        if (kv_pager_opt) |*kp| {
            if (kv_q_copy == null) {
                kv_q_copy = try device.createQueue(dev_idx, .normal);
                owns_kv_q_copy = true;
            }
            const slot_bytes = std.mem.alignForward(usize, weights.num_qsa_layers * kp.block_bytes, 4096);
            const n_ram = if (cfg.kv_offload_ram_slots > 0)
                cfg.kv_offload_ram_slots
            else
                @max(@as(usize, 4), (cfg.kv_offload_ram_mb * 1024 * 1024) / @max(@as(usize, 1), slot_bytes));
            kv_offload_opt = try KvOffloadMod.KvOffloadStore.init(allocator, device, kv_q_copy, .{
                .dev_idx = dev_idx,
                .block_bytes = kp.block_bytes,
                .num_tracked_layers = weights.num_qsa_layers,
                .num_ram_slots = n_ram,
                .disk_path = cfg.kv_offload_disk_path,
            });
        }
    }
    errdefer if (kv_offload_opt) |*kvo| kvo.deinit();

    var qsa_kvstream_opt: ?qsa_kvstream_mod.QsaKvStream = if (stream_plan_opt) |sp| blk: {
        var stream_cfg = sp.toConfig(
            dev_idx,
            weights.num_qsa_layers,
            blk_sz,
            @intCast(i_comp),
            @intCast(max_sel),
            blk_bytes,
            mem_kind,
        );
        stream_cfg.n_host_blocks = kv_blocks;
        stream_cfg.stage_cap_blocks = @min(kv_blocks, sp.stage_cap_blocks);
        stream_cfg.n_ring_slots = qsa_kvstream_mod.computeEffectiveRingSlots(
            cfg.kv_resident_tokens,
            kv_blocks,
            @max(cfg.max_active_seqs, 1),
            mc.indexer_budget,
            @intCast(i_comp),
            blk_sz,
        );
        break :blk try qsa_kvstream_mod.QsaKvStream.init(allocator, device, kv_q_copy, stream_cfg);
    } else null;
    errdefer if (qsa_kvstream_opt) |*qs| qs.deinit();

    const max_s: usize = @max(cfg.max_active_seqs, 1);
    const max_split_toks: usize = @max(@min(max_m, @max(max_s * 4, 32)), 4);
    const num_ple_slices: usize = @max(@as(usize, 1), weights.num_ple_layers);
    const ple_emb_dim: usize = @max(H, @as(usize, @intCast(mc.ple_embed_dim)));
    const qsa_score_stride = max_seq / i_comp + 1;
    const x_i8_max_cols = @max(H, @max(c_gdn, @max(h_q * 2 * D, @max(h_q * D, @max(inter, sh_inter)))));
    const scratch_bytes = types.computeScratchVramBytesTp(mc, max_seq, max_m, cfg.max_active_seqs, tp_world);

    var scratch_arena = try arena_mod.VramArena.init(device, dev_idx, scratch_bytes, mem_kind);
    errdefer scratch_arena.deinit(device);

    const tp_logits_stage: ?hal.GpuBuf = if (tp_world > 1)
        device.allocMem(dev_idx, max_s * vocab_local * 4, .host_pinned) catch null
    else
        null;
    errdefer if (tp_logits_stage) |b| device.freeMem(b);

    // Allocate optional VRAM prefix snapshot pool after required scratch_arena so tight-VRAM GPUs keep full context & chunk.
    const vram_snap_n: usize = cfg.max_vram_snapshots orelse @max(@as(usize, 1), cfg.max_snapshots);
    const snap_fixed_stride =
        weights.num_ple_layers * std.mem.alignForward(usize, ple_st_sz, 256) +
        weights.num_gdn_layers * (std.mem.alignForward(usize, gdn_cst_sz, 256) + std.mem.alignForward(usize, gdn_rec_sz, 256)) +
        weights.num_qsa_layers * std.mem.alignForward(usize, qsa_ring_sz, 256);
    var vram_snap_opt: ?VramQwen4PrefixSnapshot = if (radix_opt != null and vram_snap_n > 0)
        VramQwen4PrefixSnapshot.tryInitFit(device, dev_idx, mem_kind, vram_snap_n, snap_fixed_stride, weights.num_qsa_layers, qsa_comp_sz, snap_descs_per_slot, cfg.max_active_seqs)
    else
        null;
    errdefer if (vram_snap_opt) |*vs| vs.deinit(device);

    var v5_partials: [types.v5_splitk_slots]arena_mod.VramSlice = undefined;
    for (&v5_partials) |*slot| {
        slot.* = try scratch_arena.alloc(hi2_v5.V5_SPLITK_MAX_ELEMS * 4, 256);
    }

    const max_mrope: usize = @min(max_seq, @as(usize, 65536));
    const scratch = types.Qwen4Scratch{
        .tok_ids = try scratch_arena.alloc(max_m * 4, 256),
        .x = try scratch_arena.alloc(max_m * H * 2, 256),
        .vis_emb = try scratch_arena.alloc(max_m * H * 2, 256),
        .vis_dst_pos = try scratch_arena.alloc(max_m * 4, 256),
        .mrope_pos = try scratch_arena.alloc(max_mrope * 3 * 4, 256),
        .s = try scratch_arena.alloc(max_m * HCH * 2, 256),
        .s_hat = try scratch_arena.alloc(max_m * HCH * 2, 256),
        .hc_u = try scratch_arena.alloc(max_m * R_hc * 2, 256),
        .hc_u_shard = try scratch_arena.alloc(if (weights.sh.hc_sharded or weights.sh.hc_hybrid) max_m * @as(usize, weights.sh.hc_r_shard) * 2 else 64, 256),
        .hc_out_shard = try scratch_arena.alloc(if (weights.sh.hc_sharded or weights.sh.hc_hybrid) max_m * @as(usize, weights.sh.hc_h_shard) * 2 else 64, 256),
        .hc_inj = try scratch_arena.alloc(max_m * HC * 2, 256),
        .blk_in = try scratch_arena.alloc(max_m * H * 2, 256),
        .sub_out = try scratch_arena.alloc(max_m * H * 2, 256),
        .ple_e = try scratch_arena.alloc(num_ple_slices * types.pleEStrideBytes(max_m, ple_emb_dim), 256),
        .ple_key = try scratch_arena.alloc(max_m * HCH * 2, 256),
        .ple_val = try scratch_arena.alloc(max_m * H * 2, 256),
        .ple_gated = try scratch_arena.alloc(max_m * HCH * 2, 256),
        .ple_conv_in = try scratch_arena.alloc(max_m * HCH * 2, 256),
        .gdn_qkv = try scratch_arena.alloc(max_m * c_gdn * 2, 256),
        .gdn_z = try scratch_arena.alloc(max_m * vdim * 2, 256),
        .gdn_a = try scratch_arena.alloc(max_m * h_v * 2, 256),
        .gdn_b = try scratch_arena.alloc(max_m * h_v * 2, 256),
        .gdn_out = try scratch_arena.alloc(max_m * vdim * 2, 256),
        .gdn_y_raw = try scratch_arena.alloc(max_m * vdim * 4, 256),
        .gdn_arrive_ctr = try scratch_arena.alloc(64, 256),
        .qsa_q_gate = try scratch_arena.alloc(max_m * h_q * 2 * D * 2, 256),
        .qsa_k = try scratch_arena.alloc(max_m * h_kv * D * 2, 256),
        .qsa_v = try scratch_arena.alloc(max_m * h_kv * D * 2, 256),
        .qsa_q = try scratch_arena.alloc(max_m * h_q * D * 2, 256),
        .qsa_gate = try scratch_arena.alloc(max_m * h_q * D * 2, 256),
        .qsa_idx_qk = try scratch_arena.alloc(max_m * (i_h + 1) * i_d * 2, 256),
        .qsa_idx_q = try scratch_arena.alloc(max_m * i_h * i_d * 2, 256),
        .qsa_scores = try scratch_arena.alloc(max_m * qsa_score_stride * 4, 256),
        .qsa_sel_blocks = try scratch_arena.alloc(max_m * max_sel * 4, 256),
        .qsa_sel_counts = try scratch_arena.alloc(max_m * 4, 256),
        .qsa_attn_out = try scratch_arena.alloc(max_m * h_q * D * 2, 256),
        .qsa_split_ml = try scratch_arena.alloc(max_split_toks * h_q * types.qsa_max_splits * 2 * 4, 256),
        .qsa_split_acc = try scratch_arena.alloc(max_split_toks * h_q * types.qsa_max_splits * D * 4, 256),
        .rids = try scratch_arena.alloc(max_pairs * 4, 256),
        .rwts = try scratch_arena.alloc(max_pairs * 4, 256),
        .srt = try scratch_arena.alloc(max_pairs * 4, 256),
        .cta = try scratch_arena.alloc(max_ctas * @sizeOf(abi.Hix2MoeCtaInfo), 256),
        .ncta = try scratch_arena.alloc(64, 256),
        .x_i8 = try scratch_arena.alloc(max_pairs * x_i8_max_cols, 256),
        .x_sc = try scratch_arena.alloc(max_pairs * 4, 256),
        .aux_x_i8_0 = try scratch_arena.alloc(max_m * H, 256),
        .aux_x_i8_1 = try scratch_arena.alloc(max_m * H, 256),
        .aux_x_sc_0 = try scratch_arena.alloc(max_m * 4, 256),
        .aux_x_sc_1 = try scratch_arena.alloc(max_m * 4, 256),
        .sh_x_i8 = try scratch_arena.alloc(max_m * @max(H, sh_inter), 256),
        .sh_x_sc = try scratch_arena.alloc(max_m * 4, 256),
        .gu = try scratch_arena.alloc(max_pairs * 2 * inter * 2, 256),
        .r_out = try scratch_arena.alloc(max_pairs * H * 2, 256),
        .sh_gu = try scratch_arena.alloc(max_m * 2 * sh_inter * 2, 256),
        .sh_out = try scratch_arena.alloc(max_m * H * 2, 256),
        .final_h = try scratch_arena.alloc(max_s * H * 2, 256),
        .logits = try scratch_arena.alloc(max_s * vocab_local * 4, 256),
        .out_tok = try scratch_arena.alloc(@max(max_s * 4, 64), 256),
        .argmax_part_val = try scratch_arena.alloc(max_s * 64 * 4, 256),
        .argmax_part_idx = try scratch_arena.alloc(max_s * 64 * 4, 256),
        .argmax_tp_val = try scratch_arena.alloc(max_s * 4, 256),
        .argmax_tp_idx = try scratch_arena.alloc(max_s * 4, 256),
        .v5_splitk_partials = v5_partials,
        .dense_sk_partial = try scratch_arena.alloc(16 * 1024 * 1024, 256),
        .pred_rids = try scratch_arena.alloc(@max(top_k, 8) * 4, 256),
        .pred_rwts = try scratch_arena.alloc(@max(top_k, 8) * 4, 256),
    };
    try scratch_arena.zeroSlice(allocator, device, scratch.gdn_arrive_ctr);

    return .{
        .state_arena = state_arena,
        .scratch_arena = scratch_arena,
        .kv_pager = kv_pager_opt,
        .qsa_kvstream = qsa_kvstream_opt,
        .radix = radix_opt,
        .kv_q_copy = kv_q_copy,
        .owns_kv_q_copy = owns_kv_q_copy,
        .kv_offload = kv_offload_opt,
        .vram_snap = vram_snap_opt,
        .tp_logits_stage = tp_logits_stage,
        .scratch = scratch,
        .slots = slots,
        .zero_descs_buf = zero_descs_buf,
        .zero_descs_per_slot = zero_descs_per_slot,
        .max_split_toks = @intCast(max_split_toks),
    };
}
