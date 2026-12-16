const std = @import("std");
const abi = @import("abi");
const util = @import("util");
const hal = @import("../../hal/hal.zig");
const ArenaMod = @import("../../mem/arena.zig");
const PagerMod = @import("kv_conv_pager.zig");
const cfg = @import("config.zig").Inkling2Config;
const decode = @import("decode.zig");
const prefill = @import("prefill.zig");
const p2p_tp = @import("../../sched/p2p_tp.zig");
const aql_graph = @import("../../hal/aql_graph.zig");
const visit_ops = @import("visit_ops.zig");

const VOCAB_SIZE: usize = decode.VOCAB_SIZE;
const EXPERT_MOD: usize = decode.EXPERT_MOD;
const SOFTCAP: f32 = decode.SOFTCAP;

const q_pipe = hal.DispatchOpts{ .barrier = true, .flush_doorbell = false };
const q_par = hal.DispatchOpts{ .barrier = false, .flush_doorbell = false };
const q_sync = hal.DispatchOpts{ .barrier = true, .flush_doorbell = true };

comptime {
    if (@sizeOf(abi.Hix2BatchedDenseSeg) != 48) @compileError("Hix2BatchedDenseSeg size mismatch");
    if (@sizeOf(abi.Hix2BatchedDenseMultiArgs) != 400) @compileError("Hix2BatchedDenseMultiArgs size mismatch");
    if (@sizeOf(abi.Hix2BatchedKvPrepArgs) != 136) @compileError("Hix2BatchedKvPrepArgs size mismatch");
    if (@sizeOf(abi.Hix2BatchedAttnSplitArgs) != 160) @compileError("Hix2BatchedAttnSplitArgs size mismatch");
    if (@sizeOf(abi.Hix2DecodeL3MqSplitArgs) != 176) @compileError("Hix2DecodeL3MqSplitArgs size mismatch");
    if (@sizeOf(abi.Hix2BatchedAttnReduceArgs) != 80) @compileError("Hix2BatchedAttnReduceArgs size mismatch");
    if (@sizeOf(abi.Hix2BatchedSconvResArgs) != 88) @compileError("Hix2BatchedSconvResArgs size mismatch");
    if (@sizeOf(abi.Hix2BatchedMoeGroupArgs) != 56) @compileError("Hix2BatchedMoeGroupArgs size mismatch");
    if (@sizeOf(abi.Hix2BatchedMoeFwhtArgs) != 72) @compileError("Hix2BatchedMoeFwhtArgs size mismatch");
    if (@sizeOf(abi.Hix2BatchedHi2MoeArgs) != 72) @compileError("Hix2BatchedHi2MoeArgs size mismatch");
    if (@sizeOf(abi.Hix2BatchedMoeAccumSconvResArgs) != 80) @compileError("Hix2BatchedMoeAccumSconvResArgs size mismatch");
    if (@sizeOf(abi.Hix2BatchedSoftcapArgmaxArgs) != 32) @compileError("Hix2BatchedSoftcapArgmaxArgs size mismatch");
    if (@sizeOf(abi.Hix2CopyF32Args) != 24) @compileError("Hix2CopyF32Args size mismatch");
    if (@sizeOf(abi.Hix2MoeWeightedSumF32Args) != 40) @compileError("Hix2MoeWeightedSumF32Args size mismatch");
    if (@sizeOf(abi.Hix2SoftcapArgmaxValArgs) != 32) @compileError("Hix2SoftcapArgmaxValArgs size mismatch");
}

const CopyF32Args = abi.Hix2CopyF32Args;
const MoeWeightedSumF32Args = abi.Hix2MoeWeightedSumF32Args;
const SoftcapArgmaxValArgs = abi.Hix2SoftcapArgmaxValArgs;

pub const BatchedDecodeKernels = struct {
    dense_multi: hal.KernelDesc,
    kv_prep_paged: hal.KernelDesc,
    rel_attn_split: hal.KernelDesc,
    rel_attn_reduce: hal.KernelDesc,
    decode_l3_mq4_fp16: hal.KernelDesc,
    decode_l3_mq4_i8: hal.KernelDesc,
    decode_l3_mq8_fp16: hal.KernelDesc,
    decode_l3_mq8_i8: hal.KernelDesc,
    sconv_res: hal.KernelDesc,
    moe_group: hal.KernelDesc,
    moe_fwht_scale: hal.KernelDesc,
    hi2_moe: hal.KernelDesc,
    moe_accum_sconv_res: hal.KernelDesc,
    softcap_argmax: hal.KernelDesc,
    embed_norm: hal.KernelDesc,
    attn_res: hal.KernelDesc,
    msg_gate_prep: hal.KernelDesc,
    msg_gate_mix_norm: hal.KernelDesc,
    final_norm_tap: hal.KernelDesc,
    copy_f32: hal.KernelDesc,
    moe_router_topk8_prefill: hal.KernelDesc,
    decode_megakernel: hal.KernelDesc,
    sample_logits: ?hal.KernelDesc = null,
    sconv_res_attn_f32: ?hal.KernelDesc = null,
    sconv_res_f32: ?hal.KernelDesc = null,
    moe_weighted_sum_f32: ?hal.KernelDesc = null,
    softcap_argmax_val: ?hal.KernelDesc = null,
    softcap_argmax_part: ?hal.KernelDesc = null,
    softcap_argmax_final: ?hal.KernelDesc = null,
};

pub fn loadBatchedDecodeKernelsForDev(
    allocator: std.mem.Allocator,
    io: std.Io,
    device: hal.DeviceHAL,
    hsaco_dir: []const u8,
    dev_idx: u32,
    p3_k: prefill.Phase3Kernels,
) !BatchedDecodeKernels {
    const bat_mod = try device.loadHsacoFile(allocator, io, dev_idx, hsaco_dir, "inkling2_batched_decode.hsaco");

    return .{
        .dense_multi = p3_k.batched_dense_multi.?,
        .kv_prep_paged = try device.getKernel(bat_mod, "hix2_batched_kv_prep_paged"),
        .rel_attn_split = try device.getKernel(bat_mod, "hix2_batched_rel_attn_split"),
        .rel_attn_reduce = try device.getKernel(bat_mod, "hix2_batched_rel_attn_reduce"),
        .decode_l3_mq4_fp16 = try device.getKernel(bat_mod, "hix2_decode_l3_mq4_fp16"),
        .decode_l3_mq4_i8 = try device.getKernel(bat_mod, "hix2_decode_l3_mq4_i8"),
        .decode_l3_mq8_fp16 = try device.getKernel(bat_mod, "hix2_decode_l3_mq8_fp16"),
        .decode_l3_mq8_i8 = try device.getKernel(bat_mod, "hix2_decode_l3_mq8_i8"),
        .sconv_res = try device.getKernel(bat_mod, "hix2_batched_sconv_res"),
        .moe_group = try device.getKernel(bat_mod, "hix2_batched_moe_group"),
        .moe_fwht_scale = try device.getKernel(bat_mod, "hix2_batched_moe_fwht_scale"),
        .hi2_moe = try device.getKernel(bat_mod, "hix2_batched_hi2_moe"),
        .moe_accum_sconv_res = try device.getKernel(bat_mod, "hix2_batched_moe_accum_sconv_res"),
        .softcap_argmax = p3_k.batched_softcap_argmax.?,
        .embed_norm = p3_k.embed_norm,
        .attn_res = p3_k.attn_res,
        .msg_gate_prep = p3_k.msg_gate_prep,
        .msg_gate_mix_norm = p3_k.msg_gate_mix_norm,
        .final_norm_tap = p3_k.final_norm_tap,
        .copy_f32 = p3_k.copy_f32,
        .moe_router_topk8_prefill = p3_k.moe_router_topk8_prefill,
        .decode_megakernel = p3_k.decode_megakernel,
        .sample_logits = p3_k.sample_logits,
        .sconv_res_attn_f32 = try device.getKernel(bat_mod, "hix2_batched_sconv_res_attn_f32"),
        .sconv_res_f32 = try device.getKernel(bat_mod, "hix2_batched_sconv_res_f32"),
        .moe_weighted_sum_f32 = p3_k.moe_weighted_sum_f32,
        .softcap_argmax_val = p3_k.softcap_argmax_val,
        .softcap_argmax_part = p3_k.softcap_argmax_part,
        .softcap_argmax_final = p3_k.softcap_argmax_final,
    };
}

pub const GRAPH_CACHE_CAP: usize = 16;

pub const L3MqTarget = struct {
    gfx_target: u32 = 100300,
    cu_count: u32 = 72,

    pub fn fromGpuInfo(gpu: hal.GpuInfo) L3MqTarget {
        const simd_per_cu = @max(@as(u32, 1), gpu.simd_per_cu);
        const cu = if (gpu.simd_count > 0) @max(@as(u32, 1), gpu.simd_count / simd_per_cu) else 72;
        return .{
            .gfx_target = gpu.gfx_target,
            .cu_count = cu,
        };
    }

    pub fn isRdna3(self: L3MqTarget) bool {
        return self.gfx_target >= 110000 and self.gfx_target != hal.CPU_GFX_TARGET;
    }
};

pub const BatchedGraphKey = struct {
    batch_size: u32,
    kv_mode: PagerMod.KvCacheMode,
    dense_mode: u32,
    o_out_f32: bool,
    tp_world: u32,
    need_full_logits: bool,
    shared_prefix_tokens: u32,
    l3_mq_active: bool,
    gfx_target: u32,
    cu_count: u32,
    full_max_splits: u32,
    full_split_kv: u32,
    win_max_splits: u32,
    stochastic_mask: u32,
    sampling_sig: u64,
};

pub const BatchedGraphCache = aql_graph.AqlGraphCache(BatchedGraphKey, GRAPH_CACHE_CAP, 1024 * 1024);
pub const BatchedGraphEntry = BatchedGraphCache.Entry;

pub fn computeL3MqSplitKv(max_pos: u32, target: L3MqTarget) u32 {
    const span: u64 = @as(u64, max_pos) + 1;
    // L3 MQ launches (num_kv_heads=8) x num_splits CTAs (96 threads = 3 waves).
    // Target 97..193 splits (776..1544 CTAs, < ws.max_splits=256) so both 72-CU
    // gfx1030 and 96-CU gfx1100 stay saturated across 2^k context boundaries.
    const max_target_splits: u64 = if (target.cu_count >= 72) 192 else 128;
    var sh: u5 = 4;
    while (sh < 14 and span > (max_target_splits << sh)) : (sh += 1) {}
    return @as(u32, 1) << sh;
}

fn computeBatchMaxSplits(seq_pos: []const u32, shared_prefix_tokens: u32, target: L3MqTarget) struct { use_l3_mq: bool, full: u32, full_split_kv: u32, win: u32 } {
    var full_max: u32 = 1;
    var full_split_kv: u32 = 0;
    var win_max: u32 = 1;
    var max_pos_b: u32 = 0;
    for (seq_pos) |sp| {
        if (sp > max_pos_b) max_pos_b = sp;
    }
    const use_l3_mq = shouldUseL3Mq(0, shared_prefix_tokens, @intCast(seq_pos.len), max_pos_b, target);
    if (use_l3_mq) {
        const split_kv = computeL3MqSplitKv(max_pos_b, target);
        full_split_kv = split_kv;
        full_max = max_pos_b / split_kv + 1;
    } else {
        for (seq_pos) |sp| {
            const sk = decode.computeSplitKv(sp, 0);
            const ns = sp / sk + 1;
            if (ns > full_max) full_max = ns;
        }
    }
    const win = cfg.sliding_window_size;
    for (seq_pos) |sp| {
        const lo_tok: u32 = if (win > 0 and sp >= win) (sp - win + 1) else 0;
        const sk = decode.computeSplitKv(sp, win);
        const base_lo = (lo_tok / sk) * sk;
        const ns = if (sp >= base_lo) ((sp - base_lo) / sk + 1) else 1;
        if (ns > win_max) win_max = ns;
    }
    return .{ .use_l3_mq = use_l3_mq, .full = full_max, .full_split_kv = full_split_kv, .win = win_max };
}

fn computeStochasticMask(sampling_per_slot: ?[]const prefill.SamplingParams, n: usize) u32 {
    const sps = sampling_per_slot orelse return 0;
    var mask: u32 = 0;
    for (sps[0..n], 0..) |sp, bi| {
        if (sp.temperature > 0.0 and bi < 32) {
            mask |= (@as(u32, 1) << @intCast(bi));
        }
    }
    return mask;
}

fn computeSamplingSig(sampling_per_slot: ?[]const prefill.SamplingParams, n: usize) u64 {
    const sps = sampling_per_slot orelse return 0;
    var sig: u64 = 0;
    for (sps[0..n], 0..) |sp, bi| {
        if (sp.temperature > 0.0) {
            const mix = (@as(u64, @as(u32, @bitCast(sp.temperature))) << 32) ^
                (@as(u64, @as(u32, @bitCast(sp.top_p))) << 16) ^
                @as(u64, sp.top_k);
            sig = sig *% 0x9e3779b97f4a7c15 +% (mix ^ @as(u64, bi));
        }
    }
    return sig;
}

pub const BatchedDecodeWorkspace = struct {
    arena: ArenaMod.VramArena,
    max_batch: usize,
    max_splits: u32,
    max_tiles_w13: u32,
    max_tiles_w2: u32,
    enable_graphs: bool = true,
    graph_hits: u64 = 0,
    graph_captures: u64 = 0,
    graph_cache: BatchedGraphCache = .{},
    meta_s: ArenaMod.VramSlice,
    meta_stride_u32: usize,
    tokens_s: ArenaMod.VramSlice,
    seq_pos_s: ArenaMod.VramSlice,
    seq_ids_s: ArenaMod.VramSlice,
    out_tok_s: ArenaMod.VramSlice,
    hidden_s: ArenaMod.VramSlice,
    pre_hidden_s: ArenaMod.VramSlice,
    prev_hidden_s: ArenaMod.VramSlice,
    residual_s: ArenaMod.VramSlice,
    block_states_s: ArenaMod.VramSlice,
    prev_blocks_s: ArenaMod.VramSlice,
    messages_s: ArenaMod.VramSlice,
    ar_qkv_s: ArenaMod.VramSlice,
    cat_s: ArenaMod.VramSlice,
    msg_glow_s: ArenaMod.VramSlice,
    hq_s: ArenaMod.VramSlice,
    q_raw_s: ArenaMod.VramSlice,
    k_raw_s: ArenaMod.VramSlice,
    v_raw_s: ArenaMod.VramSlice,
    gate_raw_s: ArenaMod.VramSlice,
    rel_raw_s: ArenaMod.VramSlice,
    sinks_s: ArenaMod.VramSlice,
    dyn_k_s: ArenaMod.VramSlice,
    dyn_v_s: ArenaMod.VramSlice,
    split_m_s: ArenaMod.VramSlice,
    split_l_s: ArenaMod.VramSlice,
    split_o_s: ArenaMod.VramSlice,
    attn_out_s: ArenaMod.VramSlice,
    o_out_s: ArenaMod.VramSlice,
    ln2_s: ArenaMod.VramSlice,
    router_ids_s: ArenaMod.VramSlice,
    router_wts_s: ArenaMod.VramSlice,
    pred_rids_s: ArenaMod.VramSlice,
    pred_rwts_s: ArenaMod.VramSlice,
    active_experts_s: ArenaMod.VramSlice,
    expert_offsets_s: ArenaMod.VramSlice,
    expert_pairs_s: ArenaMod.VramSlice,
    num_active_s: ArenaMod.VramSlice,
    x_rot_s: ArenaMod.VramSlice,
    gu_s: ArenaMod.VramSlice,
    expert_outs_s: ArenaMod.VramSlice,
    moe_sum_s: ArenaMod.VramSlice,
    argmax_val_s: ArenaMod.VramSlice,
    argmax_idx_s: ArenaMod.VramSlice,
    argmax_part_val_s: ArenaMod.VramSlice,
    argmax_part_idx_s: ArenaMod.VramSlice,
    logits_s: ArenaMod.VramSlice,
    tp_logits_stage: ?hal.GpuBuf = null,
    host_full_logits: ?[]f32 = null,
    host_logits_alloc: ?std.mem.Allocator = null,

    pub fn init(device: hal.DeviceHAL, kind: hal.MemKind, m: *const decode.MegaModel) !BatchedDecodeWorkspace {
        return initWithMaxBatch(device, kind, m, abi.HIX2_MAX_BATCH_DECODE);
    }

    pub fn initWithMaxBatch(device: hal.DeviceHAL, kind: hal.MemKind, m: *const decode.MegaModel, max_batch_in: usize) !BatchedDecodeWorkspace {
        const B: usize = @max(max_batch_in, 1);
        const lm_B: usize = B + 1;
        const max_splits: usize = 256;
        const H = cfg.hidden_size;
        const nh: usize = m.num_heads;
        const nkv: usize = m.num_kv_heads;
        const D = cfg.head_dim;
        const q_ch = nh * D;
        const kv_ch = nkv * D;
        const inter: usize = m.inter_local;
        const top_k = cfg.num_experts_per_tok;
        const max_pairs = B * top_k;
        const emod: usize = m.expert_mod;
        const v_size: usize = m.vocab_local;
        const nh_sink_pad: usize = (nh + 3) & ~@as(usize, 3);
        const max_rot_cols: usize = @max(H, @as(usize, m.tp_k_pad));
        const meta_stride_bytes: usize = std.mem.alignForward(usize, B * @sizeOf(u32), 64);
        const meta_stride_u32: usize = meta_stride_bytes / @sizeOf(u32);

        const exact_bytes: usize =
            3 * meta_stride_bytes +
            lm_B * @sizeOf(u32) * 2 +
            B * H * @sizeOf(f32) * 4 +
            16 * B * H * @sizeOf(f32) * 2 +
            4 * B * H * @sizeOf(f32) +
            3 * B * H * @sizeOf(f32) +
            3 * B * 2 * H * @sizeOf(u16) +
            3 * B * cfg.loop_gate_rank * @sizeOf(f32) +
            3 * lm_B * H * @sizeOf(u16) +
            B * (2 * q_ch + 2 * kv_ch + nh * cfg.d_rel + 2 * H) * @sizeOf(u16) +
            B * (nh_sink_pad + 2 * nkv * 4) * @sizeOf(f32) +
            B * nh * max_splits * (2 + D) * @sizeOf(f32) +
            max_pairs * (@sizeOf(u32) * 2 + @sizeOf(f32) + max_rot_cols * 2 + 2 * inter * 2 + H * 2) +
            B * H * @sizeOf(f32) +
            lm_B * (@sizeOf(f32) + @sizeOf(u32)) +
            lm_B * 64 * (@sizeOf(f32) + @sizeOf(u32)) +
            (emod * 2 + 16) * @sizeOf(u32) +
            lm_B * v_size * @sizeOf(f32) +
            4 * 1024 * 1024;
        var arena = try ArenaMod.VramArena.init(device, m.dev_idx, exact_bytes, kind);
        errdefer arena.deinit(device);

        var mt_w13: u32 = m.max_tiles_dec_w1;
        var mt_w2: u32 = m.max_tiles_dec_w2;
        if (m.has_host_weights) {
            for (0..emod) |e| {
                const dw13 = m.packed_experts[e].desc_w13;
                const tw13 = (dw13.c3 + 63) / 64 + (dw13.c4 + 63) / 64 + (dw13.c2 + 63) / 64;
                if (tw13 > mt_w13) mt_w13 = tw13;
                const dw2 = m.packed_experts[e].desc_w2;
                const tw2 = (dw2.c3 + 63) / 64 + (dw2.c4 + 63) / 64 + (dw2.c2 + 63) / 64;
                if (tw2 > mt_w2) mt_w2 = tw2;
            }
        }

        const meta_s = try arena.alloc(3 * meta_stride_bytes, 64);

        return .{
            .arena = arena,
            .max_batch = B,
            .max_splits = @intCast(max_splits),
            .max_tiles_w13 = mt_w13,
            .max_tiles_w2 = mt_w2,
            .meta_s = meta_s,
            .meta_stride_u32 = meta_stride_u32,
            .tokens_s = .{ .va = meta_s.va, .offset = meta_s.offset, .size = B * @sizeOf(u32) },
            .seq_pos_s = .{ .va = meta_s.va + meta_stride_bytes, .offset = meta_s.offset + meta_stride_bytes, .size = B * @sizeOf(u32) },
            .seq_ids_s = .{ .va = meta_s.va + 2 * meta_stride_bytes, .offset = meta_s.offset + 2 * meta_stride_bytes, .size = B * @sizeOf(u32) },
            .out_tok_s = try arena.alloc(lm_B * @sizeOf(u32), 64),
            .hidden_s = try arena.alloc(B * H * @sizeOf(f32), 64),
            .pre_hidden_s = try arena.alloc(B * H * @sizeOf(f32), 64),
            .prev_hidden_s = try arena.alloc(B * H * @sizeOf(f32), 64),
            .residual_s = try arena.alloc(B * H * @sizeOf(f32), 64),
            .block_states_s = try arena.alloc(16 * B * H * @sizeOf(f32), 64),
            .prev_blocks_s = try arena.alloc(16 * B * H * @sizeOf(f32), 64),
            .messages_s = try arena.alloc(4 * B * H * @sizeOf(f32), 64),
            .ar_qkv_s = try arena.alloc(3 * B * H * @sizeOf(f32), 64),
            .cat_s = try arena.alloc(3 * B * 2 * H * @sizeOf(u16), 64),
            .msg_glow_s = try arena.alloc(3 * B * cfg.loop_gate_rank * @sizeOf(f32), 64),
            .hq_s = try arena.alloc(3 * lm_B * H * @sizeOf(u16), 64),
            .q_raw_s = try arena.alloc(B * q_ch * @sizeOf(u16), 64),
            .k_raw_s = try arena.alloc(B * kv_ch * @sizeOf(u16), 64),
            .v_raw_s = try arena.alloc(B * kv_ch * @sizeOf(u16), 64),
            .gate_raw_s = try arena.alloc(B * q_ch * @sizeOf(u16), 64),
            .rel_raw_s = try arena.alloc(B * nh * cfg.d_rel * @sizeOf(u16), 64),
            .sinks_s = try arena.alloc(B * nh_sink_pad * @sizeOf(f32), 64),
            .dyn_k_s = try arena.alloc(B * nkv * 4 * @sizeOf(f32), 64),
            .dyn_v_s = try arena.alloc(B * nkv * 4 * @sizeOf(f32), 64),
            .split_m_s = try arena.alloc(B * nh * max_splits * @sizeOf(f32), 64),
            .split_l_s = try arena.alloc(B * nh * max_splits * @sizeOf(f32), 64),
            .split_o_s = try arena.alloc(B * nh * max_splits * D * @sizeOf(f32), 64),
            .attn_out_s = try arena.alloc(B * q_ch * @sizeOf(u16), 64),
            .o_out_s = try arena.alloc(B * H * @sizeOf(u16), 64),
            .ln2_s = try arena.alloc(B * H * @sizeOf(u16), 64),
            .router_ids_s = try arena.alloc(max_pairs * @sizeOf(u32), 64),
            .router_wts_s = try arena.alloc(max_pairs * @sizeOf(f32), 64),
            .pred_rids_s = try arena.alloc(top_k * @sizeOf(u32), 64),
            .pred_rwts_s = try arena.alloc(top_k * @sizeOf(f32), 64),
            .active_experts_s = try arena.alloc((emod + 1) * @sizeOf(u32), 64),
            .expert_offsets_s = try arena.alloc((emod + 2) * @sizeOf(u32), 64),
            .expert_pairs_s = try arena.alloc(max_pairs * @sizeOf(u32), 64),
            .num_active_s = try arena.alloc(@sizeOf(u32), 64),
            .x_rot_s = try arena.alloc(max_pairs * max_rot_cols * @sizeOf(u16), 64),
            .gu_s = try arena.alloc(max_pairs * 2 * inter * @sizeOf(u16), 64),
            .expert_outs_s = try arena.alloc(max_pairs * H * @sizeOf(u16), 64),
            .moe_sum_s = try arena.alloc(B * H * @sizeOf(f32), 64),
            .argmax_val_s = try arena.alloc(lm_B * @sizeOf(f32), 64),
            .argmax_idx_s = try arena.alloc(lm_B * @sizeOf(u32), 64),
            .argmax_part_val_s = try arena.alloc(lm_B * 64 * @sizeOf(f32), 64),
            .argmax_part_idx_s = try arena.alloc(lm_B * 64 * @sizeOf(u32), 64),
            .logits_s = try arena.alloc(lm_B * v_size * @sizeOf(f32), 64),
        };
    }

    pub fn deinit(self: *BatchedDecodeWorkspace, device: hal.DeviceHAL) void {
        if (self.host_full_logits) |buf| {
            if (self.host_logits_alloc) |a| a.free(buf);
            self.host_full_logits = null;
        }
        if (self.tp_logits_stage) |buf| {
            device.freeMem(buf);
            self.tp_logits_stage = null;
        }
        self.graph_cache.deinit();
        self.arena.deinit(device);
    }

    pub fn asRaggedScratch(self: *const BatchedDecodeWorkspace) prefill.RaggedDecodeScratch {
        return .{
            .buf = self.arena.buf,
            .max_batch = self.max_batch,
            .max_splits = self.max_splits,
            .max_tiles_w13 = self.max_tiles_w13,
            .max_tiles_w2 = self.max_tiles_w2,
            .seq_pos_va = self.seq_pos_s.va,
            .seq_pos_off = self.seq_pos_s.offset,
            .seq_ids_va = self.seq_ids_s.va,
            .seq_ids_off = self.seq_ids_s.offset,
            .split_m_va = self.split_m_s.va,
            .split_l_va = self.split_l_s.va,
            .split_o_va = self.split_o_s.va,
            .active_experts_va = self.active_experts_s.va,
            .expert_offsets_va = self.expert_offsets_s.va,
            .expert_pairs_va = self.expert_pairs_s.va,
            .num_active_va = self.num_active_s.va,
            .x_rot_va = self.x_rot_s.va,
            .gu_va = self.gu_s.va,
            .hq_va = self.hq_s.va,
            .logits_va = self.logits_s.va,
            .logits_off = self.logits_s.offset,
            .argmax_val_va = self.argmax_val_s.va,
            .argmax_idx_va = self.argmax_idx_s.va,
            .argmax_part_val_va = self.argmax_part_val_s.va,
            .argmax_part_idx_va = self.argmax_part_idx_s.va,
            .out_tok_va = self.out_tok_s.va,
            .out_tok_off = self.out_tok_s.offset,
        };
    }
};

pub fn asRaggedKernels(k: BatchedDecodeKernels) !prefill.RaggedDecodeKernels {
    return .{
        .kv_prep_paged = k.kv_prep_paged,
        .rel_attn_split = k.rel_attn_split,
        .rel_attn_reduce = k.rel_attn_reduce,
        .sconv_res = k.sconv_res,
        .sconv_res_f32 = k.sconv_res_f32 orelse return error.KernelNotLoaded,
        .moe_group = k.moe_group,
        .moe_fwht_scale = k.moe_fwht_scale,
        .hi2_moe = k.hi2_moe,
    };
}

fn submitBatchedDenseMulti(
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    k: BatchedDecodeKernels,
    m_batch: u32,
    k_cols: u32,
    use_slc: u32,
    segs_in: []const abi.Hix2BatchedDenseSeg,
    sig: ?*hal.Signal,
) !void {
    const opts = if (sig != null) q_sync else q_pipe;
    return submitBatchedDenseMultiEx(device, q, k, m_batch, k_cols, use_slc, segs_in, sig, opts);
}

fn submitBatchedDenseMultiEx(
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    k: BatchedDecodeKernels,
    m_batch: u32,
    k_cols: u32,
    use_slc: u32,
    segs_in: []const abi.Hix2BatchedDenseSeg,
    sig: ?*hal.Signal,
    opts: hal.DispatchOpts,
) !void {
    if (segs_in.len == 0 or segs_in.len > abi.HIX2_BATCHED_DENSE_MAX_SEGS) return error.InvalidArgs;
    var args: abi.Hix2BatchedDenseMultiArgs = std.mem.zeroes(abi.Hix2BatchedDenseMultiArgs);
    args.num_segs = @intCast(segs_in.len);
    args.m_batch = m_batch;
    args.k_cols = k_cols;
    args.use_slc = use_slc;
    var total_tiles: u32 = 0;
    for (segs_in, 0..) |sg, i| {
        args.segs[i] = sg;
        total_tiles += (sg.n_rows + 3) / 4;
    }
    if (total_tiles == 0) return;
    const batch_tiles = (m_batch + abi.HIX2_MAX_BATCH_DECODE - 1) / abi.HIX2_MAX_BATCH_DECODE;
    try device.submitKernelEx(q, k.dense_multi, .{ total_tiles, batch_tiles, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&args), sig, opts);
}

pub fn runBatchedDecodeStep(
    m: *decode.MegaModel,
    ws: *BatchedDecodeWorkspace,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    k: BatchedDecodeKernels,
    kv_mode: PagerMod.KvCacheMode,
    dense_mode: u32,
    tokens: []const u32,
    seq_pos: []const u32,
    seq_ids: []const u32,
    out_tokens: []u32,
    out_logits: ?[]f32,
) !void {
    return runBatchedDecodeStepWithPrefix(m, ws, q, sig, k, kv_mode, dense_mode, tokens, seq_pos, seq_ids, 0, out_tokens, out_logits);
}

pub fn runBatchedDecodeStepWithPrefix(
    m: *decode.MegaModel,
    ws: *BatchedDecodeWorkspace,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    k: BatchedDecodeKernels,
    kv_mode: PagerMod.KvCacheMode,
    dense_mode: u32,
    tokens: []const u32,
    seq_pos: []const u32,
    seq_ids: []const u32,
    shared_prefix_tokens: u32,
    out_tokens: []u32,
    out_logits: ?[]f32,
) !void {
    return runBatchedDecodeStepWithSampling(m, ws, q, sig, k, kv_mode, dense_mode, tokens, seq_pos, seq_ids, shared_prefix_tokens, null, out_tokens, out_logits);
}

fn batchedStageOps(k: BatchedDecodeKernels) visit_ops.StageOps {
    return .{
        .copy_f32 = k.copy_f32,
        .attn_res = k.attn_res,
        .msg_gate_prep = k.msg_gate_prep,
        .msg_gate_mix_norm = k.msg_gate_mix_norm,
        .final_norm_tap = k.final_norm_tap,
        .moe_router_topk8_prefill = k.moe_router_topk8_prefill,
        .batched_dense_multi = k.dense_multi,
    };
}

fn batchedWsVas(ws: *const BatchedDecodeWorkspace) visit_ops.StageWsVas {
    return .{
        .hidden_va = ws.hidden_s.va,
        .pre_hidden_va = ws.pre_hidden_s.va,
        .prev_hidden_va = ws.prev_hidden_s.va,
        .residual_va = ws.residual_s.va,
        .block_states_va = ws.block_states_s.va,
        .prev_blocks_va = ws.prev_blocks_s.va,
        .messages_va = ws.messages_s.va,
        .ar_qkv_va = ws.ar_qkv_s.va,
        .cat_va = ws.cat_s.va,
        .msg_glow_va = ws.msg_glow_s.va,
        .hq_va = ws.hq_s.va,
        .q_raw_va = ws.q_raw_s.va,
        .k_raw_va = ws.k_raw_s.va,
        .v_raw_va = ws.v_raw_s.va,
        .gate_raw_va = ws.gate_raw_s.va,
        .rel_raw_va = ws.rel_raw_s.va,
        .sinks_va = ws.sinks_s.va,
        .dyn_k_va = ws.dyn_k_s.va,
        .dyn_v_va = ws.dyn_v_s.va,
        .ln2_va = ws.ln2_s.va,
        .router_ids_va = ws.router_ids_s.va,
        .router_wts_va = ws.router_wts_s.va,
        .bs_stride_elems = @intCast(ws.max_batch * cfg.hidden_size),
    };
}

pub fn shouldUseL3Mq(window: u32, shared_prefix_tokens: u32, batch_size: u32, max_pos: u32, target: L3MqTarget) bool {
    if (window != 0) return false;
    if (batch_size < 2 or batch_size > 8) return false;
    if (@as(u64, shared_prefix_tokens) * 2 < @as(u64, max_pos) + 1) return false;

    const min_prefix: u32 = if (target.isRdna3() or target.cu_count >= 90)
        (if (batch_size == 2) 32768 else 16384)
    else
        16384;
    return shared_prefix_tokens >= min_prefix;
}

fn submitVisitPreD1(
    m: *const decode.MegaModel,
    ws: *const BatchedDecodeWorkspace,
    q: hal.QueueHandle,
    k: BatchedDecodeKernels,
    kv_mode: PagerMod.KvCacheMode,
    dense_mode: u32,
    o_out_f32: bool,
    B: u32,
    seq_pos: []const u32,
    shared_prefix_tokens: u32,
    v: usize,
    n_blocks: *u32,
    n_pre: *u32,
    n_prev: *u32,
) !void {
    const nh: u32 = m.num_heads;
    const nkv: u32 = m.num_kv_heads;
    const D: u32 = cfg.head_dim;
    const q_ch: u32 = nh * D;
    const w8 = (dense_mode == abi.HIX2_DENSE_MODE_W8A16);

    const ve = PagerMod.VISIT_TABLE[v];
    const lay = &m.layer_descs[ve.layer_idx];
    const vis = &m.visit_descs[v];
    const max_l_blocks: u32 = @intCast(m.pager.maxLogicalBlocksForVisit(v));

    const ops = batchedStageOps(k);
    const ws_vas = batchedWsVas(ws);
    try visit_ops.submitPreLoopMessages(m.device, q, ops, ws_vas, vis.msg_query_va, v, B, ve.has_msgs, n_blocks, n_pre, n_prev);
    try visit_ops.submitVisitStageAandB(.batched, m.device, q, ops, ws_vas, lay, v, B, nh, nkv, w8, n_blocks.*);

    // Stage C1: Paged KV Prep + State Update
    const kp = abi.Hix2BatchedKvPrepArgs{
        .k_raw_va = ws.k_raw_s.va,
        .v_raw_va = ws.v_raw_s.va,
        .k_state_va = m.pager.kStateVaForSeq(v, 0),
        .v_state_va = m.pager.vStateVaForSeq(v, 0),
        .k_w_va = lay.k_conv_w_va,
        .v_w_va = lay.v_conv_w_va,
        .dyn_k_va = ws.dyn_k_s.va,
        .dyn_v_va = ws.dyn_v_s.va,
        .kv_pool_va = vis.kv_pool_va,
        .block_table_va = m.pager.blockTableVaForSeq(v, 0),
        .seq_pos_va = ws.seq_pos_s.va,
        .seq_ids_va = ws.seq_ids_s.va,
        .m_batch = B,
        .num_kv_heads = nkv,
        .head_dim = D,
        .is_dynamic = if (lay.is_sliding == 0) 1 else 0,
        .window = ve.window,
        .kv_mode = @backingInt(kv_mode),
        .block_size = PagerMod.BLOCK_SIZE,
        .max_l_blocks = max_l_blocks,
        .qk_clip = cfg.qk_l2_clip_threshold,
        .rms_eps = cfg.rms_norm_eps,
    };
    try m.device.submitKernelEx(q, k.kv_prep_paged, .{ nkv, B, 1 }, .{ D, 1, 1 }, 0, std.mem.asBytes(&kp), null, q_pipe);

    // Stage C2+C3: Split-KV Paged Attention (Infinity Cache L3 Multi-Query on shared-prefix full attention)
    var max_splits_launch: u32 = 1;
    var override_splits: u32 = 0;
    var max_pos_b: u32 = 0;
    for (seq_pos) |sp| {
        if (sp > max_pos_b) max_pos_b = sp;
    }
    const target = L3MqTarget.fromGpuInfo(m.device.gpuInfo(m.dev_idx));
    const use_l3_mq = shouldUseL3Mq(ve.window, shared_prefix_tokens, B, max_pos_b, target);
    if (use_l3_mq) {
        const split_kv = computeL3MqSplitKv(max_pos_b, target);
        const num_splits_mq = max_pos_b / split_kv + 1;
        if (num_splits_mq > ws.max_splits) return error.OutOfMemory;
        override_splits = num_splits_mq;
        const mq_args = abi.Hix2DecodeL3MqSplitArgs{
            .q_raw_va = ws.q_raw_s.va,
            .q_scale_va = lay.q_scale_va,
            .rel_raw_va = ws.rel_raw_s.va,
            .rel_scale_va = lay.rel_scale_va,
            .rel_proj_t_va = lay.rel_proj_t_va,
            .kv_pool_va = vis.kv_pool_va,
            .block_table_va = m.pager.blockTableVaForSeq(v, 0),
            .seq_pos_va = ws.seq_pos_s.va,
            .seq_ids_va = ws.seq_ids_s.va,
            .split_m_va = ws.split_m_s.va,
            .split_l_va = ws.split_l_s.va,
            .split_o_va = ws.split_o_s.va,
            .m_queries = B,
            .num_heads = nh,
            .num_kv_heads = nkv,
            .head_dim = D,
            .d_rel = cfg.d_rel,
            .rel_extent = cfg.rel_extent,
            .window = 0,
            .kv_mode = @backingInt(kv_mode),
            .block_size = PagerMod.BLOCK_SIZE,
            .max_l_blocks = max_l_blocks,
            .max_splits = ws.max_splits,
            .num_splits = num_splits_mq,
            .split_kv = split_kv,
            .base_lo = 0,
            .shared_prefix_tokens = shared_prefix_tokens,
            .pad = 0,
            .qk_clip = cfg.qk_l2_clip_threshold,
            .rel_clip = cfg.rel_l2_clip_threshold,
            .log_alpha = cfg.log_scaling_alpha,
            .log_n_floor = @floatFromInt(cfg.log_scaling_n_floor),
        };
        const mq_k = if (B <= 4)
            (if (kv_mode == .fp16) k.decode_l3_mq4_fp16 else k.decode_l3_mq4_i8)
        else
            (if (kv_mode == .fp16) k.decode_l3_mq8_fp16 else k.decode_l3_mq8_i8);
        try m.device.submitKernelEx(q, mq_k, .{ nkv, num_splits_mq, 1 }, .{ 96, 1, 1 }, 0, std.mem.asBytes(&mq_args), null, q_pipe);
    } else {
        for (seq_pos) |sp| {
            const lo_tok: u32 = if (ve.window > 0 and sp >= ve.window) (sp - ve.window + 1) else 0;
            const sk = decode.computeSplitKv(sp, ve.window);
            const base_lo = (lo_tok / sk) * sk;
            const ns = if (sp >= base_lo) ((sp - base_lo) / sk + 1) else 1;
            if (ns > max_splits_launch) max_splits_launch = ns;
        }
        if (max_splits_launch > ws.max_splits) return error.OutOfMemory;

        const sp_args = abi.Hix2BatchedAttnSplitArgs{
            .q_raw_va = ws.q_raw_s.va,
            .q_scale_va = lay.q_scale_va,
            .rel_raw_va = ws.rel_raw_s.va,
            .rel_scale_va = lay.rel_scale_va,
            .rel_proj_t_va = lay.rel_proj_t_va,
            .kv_pool_va = vis.kv_pool_va,
            .block_table_va = m.pager.blockTableVaForSeq(v, 0),
            .seq_pos_va = ws.seq_pos_s.va,
            .seq_ids_va = ws.seq_ids_s.va,
            .split_m_va = ws.split_m_s.va,
            .split_l_va = ws.split_l_s.va,
            .split_o_va = ws.split_o_s.va,
            .m_batch = B,
            .num_heads = nh,
            .num_kv_heads = nkv,
            .head_dim = D,
            .d_rel = cfg.d_rel,
            .rel_extent = cfg.rel_extent,
            .window = ve.window,
            .kv_mode = @backingInt(kv_mode),
            .block_size = PagerMod.BLOCK_SIZE,
            .max_l_blocks = max_l_blocks,
            .max_splits = ws.max_splits,
            .pad = 0,
            .qk_clip = cfg.qk_l2_clip_threshold,
            .rel_clip = cfg.rel_l2_clip_threshold,
            .log_alpha = cfg.log_scaling_alpha,
            .log_n_floor = @floatFromInt(cfg.log_scaling_n_floor),
        };
        try m.device.submitKernelEx(q, k.rel_attn_split, .{ nh, max_splits_launch, B }, .{ 32, 1, 1 }, 0, std.mem.asBytes(&sp_args), null, q_pipe);
    }

    const rd_args = abi.Hix2BatchedAttnReduceArgs{
        .split_m_va = ws.split_m_s.va,
        .split_l_va = ws.split_l_s.va,
        .split_o_va = ws.split_o_s.va,
        .sinks_va = ws.sinks_s.va,
        .gate_raw_va = ws.gate_raw_s.va,
        .seq_pos_va = ws.seq_pos_s.va,
        .out_va = ws.attn_out_s.va,
        .m_batch = B,
        .num_heads = nh,
        .head_dim = D,
        .window = ve.window,
        .max_splits = ws.max_splits,
        .override_num_splits = override_splits,
    };
    try m.device.submitKernelEx(q, k.rel_attn_reduce, .{ nh, B, 1 }, .{ D, 1, 1 }, 0, std.mem.asBytes(&rd_args), null, q_pipe);

    // Stage D1: O_proj
    const H: u32 = cfg.hidden_size;
    const o_seg = [_]abi.Hix2BatchedDenseSeg{
        .{
            .x_va = ws.attn_out_s.va,
            .w_va = if (w8) lay.w_o_i8_va else lay.w_o_va,
            .w_scale_va = if (w8) lay.w_o_scale_va else 0,
            .out_va = if (o_out_f32) ws.moe_sum_s.va else ws.o_out_s.va,
            .n_rows = H,
            .ldx = q_ch,
            .ldo = H,
            .out_f32 = if (o_out_f32) 1 else 0,
        },
    };
    try submitBatchedDenseMulti(m.device, q, k, B, q_ch, 1, &o_seg, null);
}

fn submitBatchedMoeBody(
    m: *const decode.MegaModel,
    ws: *const BatchedDecodeWorkspace,
    q: hal.QueueHandle,
    k: BatchedDecodeKernels,
    lay: *const abi.Hix2LayerDesc,
    sub_b: u32,
    router_ids_va: u64,
    ln2_va: u64,
    expert_outs_va: u64,
) !void {
    const H: u32 = cfg.hidden_size;
    const inter: u32 = m.inter_local;
    const top_k: u32 = cfg.num_experts_per_tok;
    const emod = lay.expert_mod;
    const pairs: u32 = sub_b * top_k;

    const grp_a = abi.Hix2BatchedMoeGroupArgs{
        .router_ids_va = router_ids_va,
        .active_experts_va = ws.active_experts_s.va,
        .expert_offsets_va = ws.expert_offsets_s.va,
        .expert_pairs_va = ws.expert_pairs_s.va,
        .num_active_va = ws.num_active_s.va,
        .m_batch = sub_b,
        .top_k = top_k,
        .expert_mod = emod,
        .pad = 0,
    };
    try m.device.submitKernelEx(q, k.moe_group, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&grp_a), null, q_pipe);

    const fw1 = abi.Hix2BatchedMoeFwhtArgs{
        .x_va = ln2_va,
        .experts_desc_va = lay.experts_w13_va,
        .router_ids_va = router_ids_va,
        .y_rot_va = ws.x_rot_s.va,
        .pairs = pairs,
        .x_src_div = top_k,
        .expert_mod = emod,
        .k_len = H,
        .k_pad = H,
        .use_swiglu = 0,
        .gate_cap = cfg.mlp_gate_softcap,
        .up_cap = cfg.mlp_up_softcap,
        .col_off = 0,
        .act_off = 0,
    };
    try m.device.submitKernelEx(q, k.moe_fwht_scale, .{ pairs, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&fw1), null, q_par);

    const hm1 = abi.Hix2BatchedHi2MoeArgs{
        .x_rot_va = ws.x_rot_s.va,
        .experts_desc_va = lay.experts_w13_va,
        .active_experts_va = ws.active_experts_s.va,
        .expert_offsets_va = ws.expert_offsets_s.va,
        .expert_pairs_va = ws.expert_pairs_s.va,
        .num_active_va = ws.num_active_s.va,
        .out_f16_va = ws.gu_s.va,
        .out_stride = 2 * inter,
        .max_row_tiles = ws.max_tiles_w13,
        .pad0 = 0,
        .pad1 = 0,
    };
    try m.device.submitKernelEx(q, k.hi2_moe, .{ ws.max_tiles_w13, emod, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&hm1), null, q_pipe);
    if (lay.experts_w3_va != 0) {
        var hm1_w3 = hm1;
        hm1_w3.experts_desc_va = lay.experts_w3_va;
        try m.device.submitKernelEx(q, k.hi2_moe, .{ ws.max_tiles_w13, emod, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&hm1_w3), null, q_par);
    }

    const fw2 = abi.Hix2BatchedMoeFwhtArgs{
        .x_va = ws.gu_s.va,
        .experts_desc_va = lay.experts_w2_va,
        .router_ids_va = router_ids_va,
        .y_rot_va = ws.x_rot_s.va,
        .pairs = pairs,
        .x_src_div = 1,
        .expert_mod = emod,
        .k_len = inter,
        .k_pad = m.tp_k_pad,
        .use_swiglu = 1,
        .gate_cap = cfg.mlp_gate_softcap,
        .up_cap = cfg.mlp_up_softcap,
        .col_off = m.tp_col_off,
        .act_off = m.tp_act_off,
    };
    try m.device.submitKernelEx(q, k.moe_fwht_scale, .{ pairs, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&fw2), null, q_pipe);

    const hm2 = abi.Hix2BatchedHi2MoeArgs{
        .x_rot_va = ws.x_rot_s.va,
        .experts_desc_va = lay.experts_w2_va,
        .active_experts_va = ws.active_experts_s.va,
        .expert_offsets_va = ws.expert_offsets_s.va,
        .expert_pairs_va = ws.expert_pairs_s.va,
        .num_active_va = ws.num_active_s.va,
        .out_f16_va = expert_outs_va,
        .out_stride = H,
        .max_row_tiles = ws.max_tiles_w2,
        .pad0 = 0,
        .pad1 = 0,
    };
    try m.device.submitKernelEx(q, k.hi2_moe, .{ ws.max_tiles_w2, emod, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&hm2), null, q_pipe);
}

fn submitVisitD2ToRouter(
    m: *decode.MegaModel,
    ws: *const BatchedDecodeWorkspace,
    q: hal.QueueHandle,
    k: BatchedDecodeKernels,
    dense_mode: u32,
    o_out_f32: bool,
    B: u32,
    v: usize,
    n_blocks: *u32,
) !void {
    const H: u32 = cfg.hidden_size;
    const bs_stride: u32 = @intCast(ws.max_batch * H);
    const h_grid: u32 = (H + 255) / 256;
    const w8 = (dense_mode == abi.HIX2_DENSE_MODE_W8A16);

    const ve = PagerMod.VISIT_TABLE[v];
    const lay = &m.layer_descs[ve.layer_idx];

    // Stage D2: Fused post_attn SConv + state commit + boundary block save + residual
    const scr = abi.Hix2BatchedSconvResArgs{
        .o_out_va = if (o_out_f32) ws.moe_sum_s.va else ws.o_out_s.va,
        .attn_state_va = m.pager.attnStateVaForSeq(v, 0),
        .conv_w_va = lay.post_attn_conv_w_va,
        .hidden_va = ws.hidden_s.va,
        .residual_va = ws.residual_s.va,
        .block_states_va = ws.block_states_s.va,
        .seq_pos_va = ws.seq_pos_s.va,
        .seq_ids_va = ws.seq_ids_s.va,
        .m_batch = B,
        .hidden_size = H,
        .is_boundary = lay.is_boundary,
        .n_blocks = n_blocks.*,
        .block_stride_elems = bs_stride,
        .pad = 0,
    };
    const d2_k = if (o_out_f32) (k.sconv_res_attn_f32 orelse return error.KernelNotLoaded) else k.sconv_res;
    try m.device.submitKernelEx(q, d2_k, .{ h_grid, B, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&scr), null, q_pipe);
    if (lay.is_boundary != 0) n_blocks.* += 1;

    try visit_ops.submitVisitD3AndRouter(.batched, m.device, q, batchedStageOps(k), batchedWsVas(ws), lay, v, B, w8, n_blocks.*);
}

fn submitVisitLookaheadRouter(
    m: *decode.MegaModel,
    ws: *const BatchedDecodeWorkspace,
    q: hal.QueueHandle,
    k: BatchedDecodeKernels,
    v: usize,
) !void {
    const H: u32 = cfg.hidden_size;
    const top_k: u32 = cfg.num_experts_per_tok;
    const next_lay = &m.layer_descs[PagerMod.VISIT_TABLE[v + 1].layer_idx];
    const pred_rtr = abi.Hix2RouterPrefillArgs{
        .x_va = ws.ln2_s.va,
        .w_router_va = next_lay.w_router_va,
        .bias_va = next_lay.router_bias_va,
        .out_ids_va = ws.pred_rids_s.va,
        .out_weights_va = ws.pred_rwts_s.va,
        .m_tokens = 1,
        .hidden_size = H,
        .num_experts = cfg.n_routed_experts,
        .top_k = top_k,
        .route_scale = cfg.route_scale,
        .pad = 0,
    };
    try m.device.submitKernelEx(q, k.moe_router_topk8_prefill, .{ 1, 1, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&pred_rtr), null, q_par);
}

fn submitBatchedMoeWeightedSum(
    m: *const decode.MegaModel,
    ws: *const BatchedDecodeWorkspace,
    q: hal.QueueHandle,
    k: BatchedDecodeKernels,
    B: u32,
) !void {
    const H: u32 = cfg.hidden_size;
    const top_k: u32 = cfg.num_experts_per_tok;
    const h_grid: u32 = (H + 255) / 256;
    const m32_grid: u32 = (B + 31) / 32;
    const mws_k = k.moe_weighted_sum_f32 orelse return error.KernelNotLoaded;
    const mw = MoeWeightedSumF32Args{
        .expert_outs_va = ws.expert_outs_s.va,
        .router_wts_va = ws.router_wts_s.va,
        .out_f32_va = ws.moe_sum_s.va,
        .m_tokens = B,
        .hidden_size = H,
        .top_k = top_k,
        .pad = 0,
    };
    try m.device.submitKernelEx(q, mws_k, .{ h_grid, m32_grid, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&mw), null, q_pipe);
}

fn submitVisitD2ToMoE(
    m: *decode.MegaModel,
    ws: *BatchedDecodeWorkspace,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    k: BatchedDecodeKernels,
    dense_mode: u32,
    o_out_f32: bool,
    B: u32,
    v: usize,
    n_blocks: *u32,
) !void {
    try submitVisitD2ToRouter(m, ws, q, k, dense_mode, o_out_f32, B, v, n_blocks);

    const H: u32 = cfg.hidden_size;
    const top_k: u32 = cfg.num_experts_per_tok;
    const ve = PagerMod.VISIT_TABLE[v];
    const lay = &m.layer_descs[ve.layer_idx];
    const emod = lay.expert_mod;

    if (m.expert_pager) |*ep| {
        const b_usize: usize = @intCast(B);
        const tk_usize: usize = @intCast(top_k);
        const rids_len = b_usize * tk_usize;
        if (rids_len > m.host_rids.len) return error.InvalidBatchSize;

        const do_lookahead = m.moe_lookahead and B == 1 and (v + 1) < PagerMod.NUM_VISITS and
            PagerMod.VISIT_TABLE[v + 1].layer_idx != ve.layer_idx;
        if (do_lookahead) {
            try submitVisitLookaheadRouter(m, ws, q, k, v);
        }

        try m.device.submitBarrier(q, &.{}, sig);
        try m.device.waitSignal(q, sig, 10_000_000_000);

        const rids_host = m.host_rids[0..rids_len];
        try m.device.copyD2H(std.mem.sliceAsBytes(rids_host), ws.arena.buf, ws.router_ids_s.offset);
        if (do_lookahead) {
            try m.device.copyD2H(std.mem.sliceAsBytes(m.host_pred_rids[0..tk_usize]), ws.arena.buf, ws.pred_rids_s.offset);
        }

        const cap_slots = ep.layerVramSlots(ve.layer_idx);
        const uniq_n = decode.dedupU32ModInto(rids_host, emod, m.host_uniq_eids);
        if (uniq_n <= cap_slots) {
            try ep.prepareLayerExperts(ve.layer_idx, m.host_uniq_eids[0..uniq_n], q);
            if (do_lookahead) {
                const next_lay_idx = PagerMod.VISIT_TABLE[v + 1].layer_idx;
                const pred_emod = m.layer_descs[next_lay_idx].expert_mod;
                const pred_uniq_n = decode.dedupU32ModInto(m.host_pred_rids[0..tk_usize], pred_emod, m.host_pred_uniq);
                ep.prefetchLayerExperts(next_lay_idx, m.host_pred_uniq[0..pred_uniq_n]) catch {};
            }
            try submitBatchedMoeBody(m, ws, q, k, lay, B, ws.router_ids_s.va, ws.ln2_s.va, ws.expert_outs_s.va);
        } else {
            var sub_start: usize = 0;
            while (sub_start < b_usize) {
                if (sub_start > 0) {
                    try m.device.submitBarrier(q, &.{}, sig);
                    try m.device.waitSignal(q, sig, 10_000_000_000);
                }
                const sub = try visit_ops.packNextMoeSubBatch(rids_host, sub_start, b_usize, tk_usize, emod, cap_slots, m.host_uniq_eids);
                try ep.prepareLayerExperts(ve.layer_idx, m.host_uniq_eids[0..sub.uniq_n], q);
                const sub_b: u32 = @intCast(sub.sub_end - sub_start);
                try submitBatchedMoeBody(
                    m,
                    ws,
                    q,
                    k,
                    lay,
                    sub_b,
                    ws.router_ids_s.va + @as(u64, sub_start * tk_usize) * @sizeOf(u32),
                    ws.ln2_s.va + @as(u64, sub_start * H) * @sizeOf(u16),
                    ws.expert_outs_s.va + @as(u64, sub_start * tk_usize * H) * @sizeOf(u16),
                );
                sub_start = sub.sub_end;
            }
        }
        return;
    }

    try submitBatchedMoeBody(m, ws, q, k, lay, B, ws.router_ids_s.va, ws.ln2_s.va, ws.expert_outs_s.va);
}

fn uploadMetaH2D(
    device: hal.DeviceHAL,
    ws: *const BatchedDecodeWorkspace,
    tokens: []const u32,
    seq_pos: []const u32,
    seq_ids: []const u32,
) !void {
    const stride = ws.meta_stride_u32;
    const total_u32 = 2 * stride + seq_ids.len;
    if (3 * stride <= 768) {
        var packed_meta: [768]u32 = undefined;
        @memcpy(packed_meta[0..tokens.len], tokens);
        @memcpy(packed_meta[stride..][0..seq_pos.len], seq_pos);
        @memcpy(packed_meta[2 * stride ..][0..seq_ids.len], seq_ids);
        try device.copyH2D(ws.arena.buf, ws.meta_s.offset, std.mem.sliceAsBytes(packed_meta[0..total_u32]));
    } else {
        try device.copyH2D(ws.arena.buf, ws.tokens_s.offset, std.mem.sliceAsBytes(tokens));
        try device.copyH2D(ws.arena.buf, ws.seq_pos_s.offset, std.mem.sliceAsBytes(seq_pos));
        try device.copyH2D(ws.arena.buf, ws.seq_ids_s.offset, std.mem.sliceAsBytes(seq_ids));
    }
}

pub fn runBatchedDecodeStepWithSampling(
    m: *decode.MegaModel,
    ws: *BatchedDecodeWorkspace,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    k: BatchedDecodeKernels,
    kv_mode: PagerMod.KvCacheMode,
    dense_mode: u32,
    tokens: []const u32,
    seq_pos: []const u32,
    seq_ids: []const u32,
    shared_prefix_tokens: u32,
    sampling_per_slot: ?[]const prefill.SamplingParams,
    out_tokens: []u32,
    out_logits: ?[]f32,
) !void {
    const models_1 = [_]*decode.MegaModel{m};
    const ws_1 = [_]*BatchedDecodeWorkspace{ws};
    const qs_1 = [_]hal.QueueHandle{q};
    const sigs_1 = sig[0..1];
    const ks_1 = [_]BatchedDecodeKernels{k};
    return runBatchedDecodeStepCore(
        &models_1,
        &ws_1,
        &qs_1,
        sigs_1,
        &ks_1,
        null,
        kv_mode,
        dense_mode,
        tokens,
        seq_pos,
        seq_ids,
        shared_prefix_tokens,
        sampling_per_slot,
        out_tokens,
        out_logits,
    );
}

pub fn runBatchedDecodeStepTp(
    models: []const *decode.MegaModel,
    workspaces: []const *BatchedDecodeWorkspace,
    queues: []const hal.QueueHandle,
    sigs: []hal.Signal,
    kernels: []const BatchedDecodeKernels,
    tp_group: *p2p_tp.TpGroup,
    kv_mode: PagerMod.KvCacheMode,
    dense_mode: u32,
    tokens: []const u32,
    seq_pos: []const u32,
    seq_ids: []const u32,
    shared_prefix_tokens: u32,
    sampling_per_slot: ?[]const prefill.SamplingParams,
    out_tokens: []u32,
    out_logits: ?[]f32,
) !void {
    if (models.len != tp_group.world) return error.InvalidArgs;
    return runBatchedDecodeStepCore(
        models,
        workspaces,
        queues,
        sigs,
        kernels,
        tp_group,
        kv_mode,
        dense_mode,
        tokens,
        seq_pos,
        seq_ids,
        shared_prefix_tokens,
        sampling_per_slot,
        out_tokens,
        out_logits,
    );
}

fn runBatchedDecodeStepCore(
    models: []const *decode.MegaModel,
    workspaces: []const *BatchedDecodeWorkspace,
    queues: []const hal.QueueHandle,
    sigs: []hal.Signal,
    kernels: []const BatchedDecodeKernels,
    tp_group: ?*p2p_tp.TpGroup,
    kv_mode: PagerMod.KvCacheMode,
    dense_mode: u32,
    tokens: []const u32,
    seq_pos: []const u32,
    seq_ids: []const u32,
    shared_prefix_tokens: u32,
    sampling_per_slot: ?[]const prefill.SamplingParams,
    out_tokens: []u32,
    out_logits: ?[]f32,
) !void {
    const w = models.len;
    if (w == 0 or w > 8 or w != workspaces.len or w != queues.len or w != sigs.len or w != kernels.len) {
        return error.InvalidArgs;
    }
    const is_tp = (w > 1);
    if (is_tp and (tp_group == null or w != tp_group.?.world)) return error.InvalidArgs;
    const B_usize = tokens.len;
    if (B_usize == 0 or B_usize > workspaces[0].max_batch) return error.InvalidArgs;
    if (seq_pos.len != B_usize or seq_ids.len != B_usize or out_tokens.len != B_usize) return error.InvalidArgs;
    if (sampling_per_slot) |sps| {
        if (sps.len != B_usize) return error.InvalidArgs;
    }
    errdefer for (models) |mm| {
        if (mm.expert_pager) |*ep| ep.unpinAllLayers();
    };

    const B: u32 = @intCast(B_usize);
    const H: u32 = cfg.hidden_size;
    const top_k: u32 = cfg.num_experts_per_tok;
    const h_grid: u32 = (H + 255) / 256;

    var moe_sum_vas: [8]u64 = undefined;
    var val_vas: [8]u64 = undefined;
    var idx_vas: [8]u64 = undefined;
    var out_tok_vas: [8]u64 = undefined;
    var vocab_offsets: [8]u32 = undefined;
    var n_blocks: [8]u32 = @splat(0);
    var n_pre: [8]u32 = @splat(0);
    var n_prev: [8]u32 = @splat(0);

    for (0..w) |r| {
        const m = models[r];
        const ws = workspaces[r];
        moe_sum_vas[r] = ws.moe_sum_s.va;
        val_vas[r] = ws.argmax_val_s.va;
        idx_vas[r] = ws.argmax_idx_s.va;
        out_tok_vas[r] = ws.out_tok_s.va;
        vocab_offsets[r] = m.vocab_start;

        try uploadMetaH2D(m.device, ws, tokens, seq_pos, seq_ids);
    }

    var any_stochastic = false;
    if (sampling_per_slot) |sps| {
        for (sps) |sp| {
            if (sp.temperature > 0.0) {
                any_stochastic = true;
                break;
            }
        }
    }
    const host_sample_tp = is_tp and ((out_logits != null) or any_stochastic);
    const copy_logits_1p = (!is_tp) and (out_logits != null);
    const need_stage = host_sample_tp or copy_logits_1p;
    const gpu_sample_1p = (!is_tp and any_stochastic);
    const stoch_mask: u32 = if (!is_tp) computeStochasticMask(sampling_per_slot, B_usize) else 0;
    const sampling_sig: u64 = if (!is_tp) computeSamplingSig(sampling_per_slot, B_usize) else 0;

    var all_staged = false;
    if (need_stage) {
        all_staged = true;
        for (0..w) |r| {
            const m = models[r];
            const ws = workspaces[r];
            if (ws.tp_logits_stage == null) {
                ws.tp_logits_stage = m.device.allocMem(m.dev_idx, ws.max_batch * m.vocab_local * @sizeOf(f32), .host_pinned) catch null;
            }
            if (ws.tp_logits_stage == null or ws.tp_logits_stage.?.host_ptr == null) {
                all_staged = false;
            }
        }
    }

    var use_graphs = workspaces[0].enable_graphs and models[0].expert_pager == null and (B_usize <= 32);
    for (1..w) |r| {
        if (!workspaces[r].enable_graphs or models[r].expert_pager != null) use_graphs = false;
    }

    var tp_entries: [8]*BatchedGraphEntry = undefined;
    var tp_hits: [8]bool = @splat(false);
    var tp_all_hit = use_graphs;
    var tp_capturing: [8]bool = @splat(false);
    if (use_graphs) {
        const target = L3MqTarget.fromGpuInfo(models[0].device.gpuInfo(models[0].dev_idx));
        const splits = computeBatchMaxSplits(seq_pos, shared_prefix_tokens, target);
        const tp_key = BatchedGraphKey{
            .batch_size = B,
            .kv_mode = kv_mode,
            .dense_mode = dense_mode,
            .o_out_f32 = is_tp,
            .tp_world = @intCast(w),
            .need_full_logits = host_sample_tp,
            .shared_prefix_tokens = shared_prefix_tokens,
            .l3_mq_active = splits.use_l3_mq,
            .gfx_target = target.gfx_target,
            .cu_count = target.cu_count,
            .full_max_splits = splits.full,
            .full_split_kv = splits.full_split_kv,
            .win_max_splits = splits.win,
            .stochastic_mask = stoch_mask,
            .sampling_sig = sampling_sig,
        };
        for (0..w) |r| {
            tp_entries[r] = try workspaces[r].graph_cache.acquire(models[r].allocator, models[r].device, models[r].dev_idx, tp_key, &tp_hits[r]);
            if (!tp_hits[r]) tp_all_hit = false;
        }
        if (!tp_all_hit) {
            for (0..w) |r| {
                try models[r].device.beginGraphCapture(queues[r], &tp_entries[r].graph);
                tp_capturing[r] = true;
            }
        }
    }
    errdefer {
        for (0..w) |r| {
            if (tp_capturing[r]) {
                models[r].device.endGraphCapture(queues[r]) catch {};
                workspaces[r].graph_cache.invalidate(tp_entries[r]);
            }
        }
    }

    if (!use_graphs or !tp_all_hit) {
        const cap = !tp_all_hit and use_graphs;
        for (0..w) |r| {
            const m = models[r];
            const ws = workspaces[r];
            const k = kernels[r];
            const emb_args = abi.Hix2PrefillEmbedArgs{
                .tokens_va = ws.tokens_s.va,
                .embed_table_va = m.embed_table_va,
                .embed_norm_w_va = m.state_struct.embed_norm_w_va,
                .out_hidden_va = ws.hidden_s.va,
                .m_tokens = B,
                .hidden_size = H,
                .rms_eps = cfg.rms_norm_eps,
                .pad = 0,
            };
            try m.device.submitKernelEx(queues[r], k.embed_norm, .{ B, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&emb_args), null, q_pipe);
        }

        for (PagerMod.VISIT_TABLE, 0..) |ve, v| {
            for (0..w) |r| {
                try submitVisitPreD1(
                    models[r],
                    workspaces[r],
                    queues[r],
                    kernels[r],
                    kv_mode,
                    dense_mode,
                    is_tp,
                    B,
                    seq_pos,
                    shared_prefix_tokens,
                    v,
                    &n_blocks[r],
                    &n_pre[r],
                    &n_prev[r],
                );
            }
            if (is_tp) {
                try tp_group.?.allReduceF32Async(moe_sum_vas[0..w], moe_sum_vas[0..w], B_usize * H, queues[0..w]);
            }
            if (is_tp and models[0].expert_pager != null) {
                const tk_usize: usize = @intCast(top_k);
                const rids_len = B_usize * tk_usize;
                if (rids_len > models[0].host_rids.len) return error.InvalidBatchSize;
                const do_lookahead = models[0].moe_lookahead and B == 1 and (v + 1) < PagerMod.NUM_VISITS and
                    PagerMod.VISIT_TABLE[v + 1].layer_idx != ve.layer_idx;

                for (0..w) |r| {
                    try submitVisitD2ToRouter(models[r], workspaces[r], queues[r], kernels[r], dense_mode, true, B, v, &n_blocks[r]);
                    if (do_lookahead) {
                        try submitVisitLookaheadRouter(models[r], workspaces[r], queues[r], kernels[r], v);
                    }
                    try models[r].device.submitBarrier(queues[r], &.{}, &sigs[r]);
                }
                for (0..w) |r| {
                    try models[r].device.waitSignal(queues[r], &sigs[r], 10_000_000_000);
                }

                const rids_host = models[0].host_rids[0..rids_len];
                try models[0].device.copyD2H(std.mem.sliceAsBytes(rids_host), workspaces[0].arena.buf, workspaces[0].router_ids_s.offset);
                if (do_lookahead) {
                    try models[0].device.copyD2H(std.mem.sliceAsBytes(models[0].host_pred_rids[0..tk_usize]), workspaces[0].arena.buf, workspaces[0].pred_rids_s.offset);
                }

                const emod = models[0].layer_descs[ve.layer_idx].expert_mod;
                const cap_slots = models[0].expert_pager.?.layerVramSlots(ve.layer_idx);
                const uniq_n = decode.dedupU32ModInto(rids_host, emod, models[0].host_uniq_eids);
                if (uniq_n <= cap_slots) {
                    var pred_uniq_n: usize = 0;
                    var next_lay_idx: usize = 0;
                    if (do_lookahead) {
                        next_lay_idx = PagerMod.VISIT_TABLE[v + 1].layer_idx;
                        const pred_emod = models[0].layer_descs[next_lay_idx].expert_mod;
                        pred_uniq_n = decode.dedupU32ModInto(models[0].host_pred_rids[0..tk_usize], pred_emod, models[0].host_pred_uniq);
                    }
                    for (0..w) |r| {
                        const m = models[r];
                        const ws = workspaces[r];
                        const k = kernels[r];
                        const lay = &m.layer_descs[ve.layer_idx];
                        var ep_r = &m.expert_pager.?;
                        try ep_r.prepareLayerExperts(ve.layer_idx, models[0].host_uniq_eids[0..uniq_n], queues[r]);
                        if (do_lookahead) {
                            ep_r.prefetchLayerExperts(next_lay_idx, models[0].host_pred_uniq[0..pred_uniq_n]) catch {};
                        }
                        try submitBatchedMoeBody(m, ws, queues[r], k, lay, B, ws.router_ids_s.va, ws.ln2_s.va, ws.expert_outs_s.va);
                        try submitBatchedMoeWeightedSum(m, ws, queues[r], k, B);
                    }
                } else {
                    var sub_start: usize = 0;
                    while (sub_start < B_usize) {
                        if (sub_start > 0) {
                            for (0..w) |r| try models[r].device.submitBarrier(queues[r], &.{}, &sigs[r]);
                            for (0..w) |r| try models[r].device.waitSignal(queues[r], &sigs[r], 10_000_000_000);
                        }
                        const sub = try visit_ops.packNextMoeSubBatch(rids_host, sub_start, B_usize, tk_usize, emod, cap_slots, models[0].host_uniq_eids);
                        const sub_b: u32 = @intCast(sub.sub_end - sub_start);
                        for (0..w) |r| {
                            const m = models[r];
                            const ws = workspaces[r];
                            const lay = &m.layer_descs[ve.layer_idx];
                            try m.expert_pager.?.prepareLayerExperts(ve.layer_idx, models[0].host_uniq_eids[0..sub.uniq_n], queues[r]);
                            try submitBatchedMoeBody(
                                m,
                                ws,
                                queues[r],
                                kernels[r],
                                lay,
                                sub_b,
                                ws.router_ids_s.va + @as(u64, sub_start * tk_usize) * @sizeOf(u32),
                                ws.ln2_s.va + @as(u64, sub_start * H) * @sizeOf(u16),
                                ws.expert_outs_s.va + @as(u64, sub_start * tk_usize * H) * @sizeOf(u16),
                            );
                        }
                        sub_start = sub.sub_end;
                    }
                    for (0..w) |r| {
                        try submitBatchedMoeWeightedSum(models[r], workspaces[r], queues[r], kernels[r], B);
                    }
                }
            } else {
                for (0..w) |r| {
                    const m = models[r];
                    const ws = workspaces[r];
                    const k = kernels[r];
                    if (is_tp) {
                        try submitVisitD2ToMoE(m, ws, queues[r], &sigs[r], k, dense_mode, true, B, v, &n_blocks[r]);
                        try submitBatchedMoeWeightedSum(m, ws, queues[r], k, B);
                    } else {
                        try submitVisitD2ToMoE(m, ws, queues[r], &sigs[r], k, dense_mode, false, B, v, &n_blocks[r]);
                    }
                }
            }
            if (is_tp) {
                try tp_group.?.allReduceF32Async(moe_sum_vas[0..w], moe_sum_vas[0..w], B_usize * H, queues[0..w]);
                for (0..w) |r| {
                    const m = models[r];
                    const ws = workspaces[r];
                    const k = kernels[r];
                    const lay = &m.layer_descs[ve.layer_idx];
                    const sr_k = k.sconv_res_f32 orelse return error.KernelNotLoaded;
                    const scr = abi.Hix2BatchedSconvResArgs{
                        .o_out_va = ws.moe_sum_s.va,
                        .attn_state_va = m.pager.mlpStateVaForSeq(v, 0),
                        .conv_w_va = lay.post_mlp_conv_w_va,
                        .hidden_va = ws.hidden_s.va,
                        .residual_va = ws.residual_s.va,
                        .block_states_va = ws.block_states_s.va,
                        .seq_pos_va = ws.seq_pos_s.va,
                        .seq_ids_va = ws.seq_ids_s.va,
                        .m_batch = B,
                        .hidden_size = H,
                        .is_boundary = lay.is_boundary,
                        .n_blocks = n_blocks[r],
                        .block_stride_elems = @intCast(ws.max_batch * H),
                        .pad = 0,
                    };
                    try m.device.submitKernelEx(queues[r], sr_k, .{ h_grid, B, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&scr), null, q_pipe);
                }
            } else {
                const m = models[0];
                const ws = workspaces[0];
                const k = kernels[0];
                const lay = &m.layer_descs[ve.layer_idx];
                const macc = abi.Hix2BatchedMoeAccumSconvResArgs{
                    .expert_outs_va = ws.expert_outs_s.va,
                    .router_wts_va = ws.router_wts_s.va,
                    .mlp_state_va = m.pager.mlpStateVaForSeq(v, 0),
                    .conv_w_va = lay.post_mlp_conv_w_va,
                    .residual_va = ws.residual_s.va,
                    .hidden_va = ws.hidden_s.va,
                    .seq_pos_va = ws.seq_pos_s.va,
                    .seq_ids_va = ws.seq_ids_s.va,
                    .m_batch = B,
                    .hidden_size = H,
                    .top_k = top_k,
                    .pad = 0,
                };
                try m.device.submitKernelEx(queues[0], k.moe_accum_sconv_res, .{ h_grid, B, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&macc), null, q_pipe);
            }
        }

        for (0..w) |r| {
            const m = models[r];
            const ws = workspaces[r];
            const k = kernels[r];
            const v_loc: u32 = m.vocab_local;

            try visit_ops.submitFinalAttnResAndNorm(m.device, queues[r], k.attn_res, k.final_norm_tap, batchedWsVas(ws), m.final_ar_q_va, m.final_norm_w_va, ws.hq_s.va, n_blocks[r], B);

            const lm_seg = [_]abi.Hix2BatchedDenseSeg{
                .{ .x_va = ws.hq_s.va, .w_va = m.lm_head_w_va, .w_scale_va = 0, .out_va = ws.logits_s.va, .n_rows = v_loc, .ldx = H, .ldo = v_loc, .out_f32 = 1 },
            };
            try submitBatchedDenseMulti(m.device, queues[r], k, B, H, 1, &lm_seg, if (host_sample_tp and !all_staged and !cap) &sigs[r] else null);

            if (!host_sample_tp) {
                const use_two_stage = (v_loc >= 4096 and k.softcap_argmax_part != null and k.softcap_argmax_final != null);
                const emit_end_sig_1p = !is_tp and !cap and !(copy_logits_1p and all_staged);
                if (!is_tp and !gpu_sample_1p) {
                    if (use_two_stage) {
                        try prefill.submitTwoStageArgmax(
                            m.device,
                            queues[r],
                            k.softcap_argmax_part.?,
                            k.softcap_argmax_final.?,
                            ws.logits_s.va,
                            v_loc,
                            ws.argmax_part_val_s.va,
                            ws.argmax_part_idx_s.va,
                            ws.out_tok_s.va,
                            0,
                            v_loc,
                            B_usize,
                            SOFTCAP,
                            if (emit_end_sig_1p) &sigs[r] else null,
                            q_sync,
                        );
                    } else {
                        const sc_args = abi.Hix2BatchedSoftcapArgmaxArgs{
                            .logits_va = ws.logits_s.va,
                            .out_tok_va = ws.out_tok_s.va,
                            .m_batch = B,
                            .vocab_size = v_loc,
                            .softcap = SOFTCAP,
                            .pad = 0,
                        };
                        try m.device.submitKernelEx(queues[r], k.softcap_argmax, .{ B, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&sc_args), if (emit_end_sig_1p) &sigs[r] else null, q_sync);
                    }
                } else if (gpu_sample_1p) {
                    const sps = sampling_per_slot.?;
                    const sm_k = k.sample_logits orelse return error.KernelNotLoaded;
                    const n_parts: u32 = if (use_two_stage) @min(@as(u32, 64), (v_loc + 1023) / 1024) else 0;
                    var any_two_stage = false;
                    for (sps, 0..) |sp, bi| {
                        const end_sig: ?*hal.Signal = if (emit_end_sig_1p and B_usize == 1 and (sp.temperature > 0.0 or !use_two_stage)) &sigs[0] else null;
                        const s_opts = if (B_usize == 1 and (sp.temperature > 0.0 or !use_two_stage))
                            q_sync
                        else
                            hal.DispatchOpts{ .barrier = (bi == 0), .flush_doorbell = false };
                        const l_va = ws.logits_s.va + @as(u64, bi) * v_loc * @sizeOf(f32);
                        const o_va = ws.out_tok_s.va + @as(u64, bi) * @sizeOf(u32);
                        if (sp.temperature > 0.0) {
                            const s_args = abi.Hix2SampleLogitsArgs{
                                .logits_va = l_va,
                                .out_tok_va = o_va,
                                .vocab_size = v_loc,
                                .top_k = sp.top_k,
                                .softcap = SOFTCAP,
                                .temperature = sp.temperature,
                                .top_p = sp.top_p,
                                .rand_u01 = prefill.randU01FromSeed(sp.seed, seq_pos[bi]),
                            };
                            try m.device.submitKernelEx(queues[0], sm_k, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&s_args), end_sig, s_opts);
                            if (cap) {
                                try tp_entries[0].graph.recordPatch(@intCast(bi), @offsetOf(abi.Hix2SampleLogitsArgs, "rand_u01"), .rand_f32);
                            }
                        } else if (use_two_stage) {
                            any_two_stage = true;
                            const p_args = abi.Hix2SoftcapArgmaxPartArgs{
                                .logits_va = l_va,
                                .part_val_va = ws.argmax_part_val_s.va + @as(u64, bi) * 64 * 4,
                                .part_idx_va = ws.argmax_part_idx_s.va + @as(u64, bi) * 64 * 4,
                                .vocab_size = v_loc,
                                .softcap = SOFTCAP,
                            };
                            try m.device.submitKernelEx(queues[0], k.softcap_argmax_part.?, .{ n_parts, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&p_args), null, s_opts);
                        } else {
                            const sc_args = abi.Hix2BatchedSoftcapArgmaxArgs{
                                .logits_va = l_va,
                                .out_tok_va = o_va,
                                .m_batch = 1,
                                .vocab_size = v_loc,
                                .softcap = SOFTCAP,
                                .pad = 0,
                            };
                            try m.device.submitKernelEx(queues[0], k.softcap_argmax, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&sc_args), end_sig, s_opts);
                        }
                    }
                    if (any_two_stage) {
                        var first_s2 = true;
                        for (sps, 0..) |sp, bi| {
                            if (sp.temperature > 0.0) continue;
                            const f_args = abi.Hix2SoftcapArgmaxFinalArgs{
                                .part_val_va = ws.argmax_part_val_s.va + @as(u64, bi) * 64 * 4,
                                .part_idx_va = ws.argmax_part_idx_s.va + @as(u64, bi) * 64 * 4,
                                .out_tok_va = ws.out_tok_s.va + @as(u64, bi) * @sizeOf(u32),
                                .out_val_va = 0,
                                .num_parts = n_parts,
                                .pad = 0,
                            };
                            try m.device.submitKernelEx(queues[0], k.softcap_argmax_final.?, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&f_args), null, .{ .barrier = first_s2, .flush_doorbell = false });
                            first_s2 = false;
                        }
                    }
                    if ((B_usize > 1 or any_two_stage) and emit_end_sig_1p) {
                        try m.device.submitBarrier(queues[0], &.{}, &sigs[0]);
                    }
                } else if (use_two_stage) {
                    try prefill.submitTwoStageArgmax(
                        m.device,
                        queues[r],
                        k.softcap_argmax_part.?,
                        k.softcap_argmax_final.?,
                        ws.logits_s.va,
                        v_loc,
                        ws.argmax_part_val_s.va,
                        ws.argmax_part_idx_s.va,
                        ws.argmax_idx_s.va,
                        ws.argmax_val_s.va,
                        v_loc,
                        B_usize,
                        SOFTCAP,
                        null,
                        .{ .barrier = true, .flush_doorbell = true },
                    );
                } else {
                    const sav_k = k.softcap_argmax_val orelse return error.KernelNotLoaded;
                    for (0..B_usize) |bi| {
                        const sav = SoftcapArgmaxValArgs{
                            .logits_va = ws.logits_s.va + @as(u64, bi) * v_loc * @sizeOf(f32),
                            .out_val_va = ws.argmax_val_s.va + @as(u64, bi) * @sizeOf(f32),
                            .out_idx_va = ws.argmax_idx_s.va + @as(u64, bi) * @sizeOf(u32),
                            .vocab_size = v_loc,
                            .softcap = SOFTCAP,
                        };
                        try m.device.submitKernelEx(
                            queues[r],
                            sav_k,
                            .{ 1, 1, 1 },
                            .{ 256, 1, 1 },
                            0,
                            std.mem.asBytes(&sav),
                            null,
                            .{ .barrier = (bi == 0), .flush_doorbell = !cap and (bi + 1 == B_usize) },
                        );
                    }
                }
            }
        }
        if (cap) {
            if (!host_sample_tp and is_tp) {
                try tp_group.?.argmaxF32Async(val_vas[0..w], idx_vas[0..w], out_tok_vas[0..w], vocab_offsets[0..w], B_usize, queues[0..w], null);
            }
            for (0..w) |r| {
                try models[r].device.endGraphCapture(queues[r]);
                tp_capturing[r] = false;
                workspaces[r].graph_captures += 1;
            }
        }
    }

    if (use_graphs) {
        if (tp_all_hit) {
            for (0..w) |r| workspaces[r].graph_hits += 1;
        }
        if (gpu_sample_1p) {
            var rand_arr: [32]f32 = @splat(0.0);
            const sps = sampling_per_slot.?;
            for (sps[0..B_usize], 0..) |sp, bi| {
                if (sp.temperature > 0.0) {
                    rand_arr[bi] = prefill.randU01FromSeed(sp.seed, seq_pos[bi]);
                }
            }
            tp_entries[0].graph.applyPatches(&.{}, rand_arr[0..B_usize]);
        }
        const replay_sig_all_staged = need_stage and all_staged;
        for (0..w) |r| {
            try models[r].device.replayGraph(queues[r], &tp_entries[r].graph, if (replay_sig_all_staged) null else &sigs[r]);
        }
        if (!replay_sig_all_staged) {
            for (0..w) |r| {
                try models[r].device.waitSignal(queues[r], &sigs[r], 10_000_000_000);
            }
            if (is_tp) try tp_group.?.checkAbort();
        }
    }

    if (!host_sample_tp) {
        if (!use_graphs and !(copy_logits_1p and all_staged)) {
            if (is_tp) {
                try tp_group.?.argmaxF32(val_vas[0..w], idx_vas[0..w], out_tok_vas[0..w], vocab_offsets[0..w], B_usize, queues[0..w], sigs[0..w]);
            } else {
                try models[0].device.waitSignal(queues[0], &sigs[0], 10_000_000_000);
            }
        }
        if (copy_logits_1p) {
            if (all_staged) {
                const n_bytes = B_usize * models[0].vocab_local * @sizeOf(f32);
                try models[0].device.submitCopyAsync(queues[0], workspaces[0].tp_logits_stage.?.va, workspaces[0].logits_s.va, n_bytes, &sigs[0]);
                try models[0].device.waitSignal(queues[0], &sigs[0], 10_000_000_000);
                const s_ptr: [*]const f32 = @ptrCast(@alignCast(workspaces[0].tp_logits_stage.?.host_ptr.?));
                @memcpy(out_logits.?, s_ptr[0 .. B_usize * models[0].vocab_local]);
            } else {
                try models[0].device.copyD2H(std.mem.sliceAsBytes(out_logits.?), workspaces[0].arena.buf, workspaces[0].logits_s.offset);
            }
        }
        try models[0].device.copyD2H(std.mem.sliceAsBytes(out_tokens), workspaces[0].arena.buf, workspaces[0].out_tok_s.offset);
    } else {
        if (all_staged) {
            for (0..w) |r| {
                const m = models[r];
                const ws = workspaces[r];
                const n_bytes = B_usize * m.vocab_local * @sizeOf(f32);
                try m.device.submitCopyAsync(queues[r], ws.tp_logits_stage.?.va, ws.logits_s.va, n_bytes, &sigs[r]);
            }
            for (0..w) |r| {
                try models[r].device.waitSignal(queues[r], &sigs[r], 10_000_000_000);
            }
            if (is_tp) try tp_group.?.checkAbort();
        } else if (!use_graphs) {
            for (0..w) |r| {
                try models[r].device.waitSignal(queues[r], &sigs[r], 10_000_000_000);
            }
            if (is_tp) try tp_group.?.checkAbort();
        }

        const vocab_sz: usize = models[0].vocab_size;
        const alloc = models[0].allocator;
        const full_logits: []f32 = if (out_logits) |olg| blk: {
            std.debug.assert(olg.len == B_usize * vocab_sz);
            break :blk olg;
        } else blk: {
            if (workspaces[0].host_full_logits == null) {
                workspaces[0].host_full_logits = try alloc.alloc(f32, workspaces[0].max_batch * vocab_sz);
                workspaces[0].host_logits_alloc = alloc;
            }
            break :blk workspaces[0].host_full_logits.?[0 .. B_usize * vocab_sz];
        };

        if (all_staged) {
            for (0..w) |r| {
                const m = models[r];
                const ws = workspaces[r];
                const v_loc: usize = m.vocab_local;
                const s_ptr: [*]const f32 = @ptrCast(@alignCast(ws.tp_logits_stage.?.host_ptr.?));
                for (0..B_usize) |bi| {
                    @memcpy(
                        full_logits[bi * vocab_sz + m.vocab_start ..][0..v_loc],
                        s_ptr[bi * v_loc ..][0..v_loc],
                    );
                }
            }
        } else {
            var max_v_loc: usize = 0;
            for (0..w) |r| max_v_loc = @max(max_v_loc, models[r].vocab_local);
            const shard_buf = try alloc.alloc(f32, B_usize * max_v_loc);
            defer alloc.free(shard_buf);

            for (0..w) |r| {
                const m = models[r];
                const ws = workspaces[r];
                const v_loc: usize = m.vocab_local;
                const n_elems = B_usize * v_loc;
                const s_slice = shard_buf[0..n_elems];
                try m.device.copyD2H(std.mem.sliceAsBytes(s_slice), ws.arena.buf, ws.logits_s.offset);
                for (0..B_usize) |bi| {
                    @memcpy(
                        full_logits[bi * vocab_sz + m.vocab_start ..][0..v_loc],
                        s_slice[bi * v_loc ..][0..v_loc],
                    );
                }
            }
        }
        for (0..B_usize) |bi| {
            const sp = if (sampling_per_slot) |sps| sps[bi] else util.sampling.SamplingParams{};
            out_tokens[bi] = util.sampling.sampleFromLogits(
                full_logits[bi * vocab_sz ..][0..vocab_sz],
                sp,
                SOFTCAP,
                @as(f64, util.sampling.randU01FromSeed(sp.seed, seq_pos[bi])),
            );
        }
    }
    for (models) |mm| {
        if (mm.expert_pager) |*ep| ep.unpinAllLayers();
    }
}

test "batched decode ABI sizes match C header" {
    try std.testing.expectEqual(@as(usize, 400), @sizeOf(abi.Hix2BatchedDenseMultiArgs));
    try std.testing.expectEqual(@as(usize, 160), @sizeOf(abi.Hix2BatchedAttnSplitArgs));
    try std.testing.expectEqual(@as(usize, 176), @sizeOf(abi.Hix2DecodeL3MqSplitArgs));
}

test "shouldUseL3Mq crossover gate policy" {
    const gfx1030_72 = L3MqTarget{ .gfx_target = 100300, .cu_count = 72 };
    const gfx1100_96 = L3MqTarget{ .gfx_target = 110000, .cu_count = 96 };

    // Windowed attention, batch=1, batch>8, and low shared-prefix ratio stay disabled on all GPUs
    try std.testing.expect(!shouldUseL3Mq(128, 65536, 4, 65536, gfx1030_72));
    try std.testing.expect(!shouldUseL3Mq(0, 32768, 1, 32768, gfx1030_72));
    try std.testing.expect(!shouldUseL3Mq(0, 32768, 9, 32768, gfx1030_72));
    try std.testing.expect(!shouldUseL3Mq(0, 16384, 4, 65536, gfx1030_72));

    // gfx1030 (72 CUs): engages at >=16K for q=2..8, disabled below 16K
    try std.testing.expect(!shouldUseL3Mq(0, 16383, 4, 16384, gfx1030_72));
    try std.testing.expect(shouldUseL3Mq(0, 16384, 2, 16384, gfx1030_72));
    try std.testing.expect(shouldUseL3Mq(0, 16384, 3, 16384, gfx1030_72));
    try std.testing.expect(shouldUseL3Mq(0, 16384, 4, 16384, gfx1030_72));
    try std.testing.expect(shouldUseL3Mq(0, 16384, 8, 16384, gfx1030_72));
    try std.testing.expect(shouldUseL3Mq(0, 65536, 4, 65536, gfx1030_72));
    try std.testing.expect(shouldUseL3Mq(0, 131072, 8, 131072, gfx1030_72));

    // gfx1100 (96 CUs): q=2 requires >=32K, while q=3..8 engage at >=16K
    try std.testing.expect(!shouldUseL3Mq(0, 16384, 2, 16384, gfx1100_96));
    try std.testing.expect(shouldUseL3Mq(0, 32768, 2, 32768, gfx1100_96));
    try std.testing.expect(shouldUseL3Mq(0, 16384, 3, 16384, gfx1100_96));
    try std.testing.expect(shouldUseL3Mq(0, 16384, 4, 16384, gfx1100_96));
    try std.testing.expect(shouldUseL3Mq(0, 131072, 4, 131072, gfx1100_96));

    // Split-KV tuning: shared_prefix below threshold falls back to decode.computeSplitKv
    const below_cutoff_mix = computeBatchMaxSplits(&.{ 32767, 32768 }, 1000, gfx1030_72);
    const below_cutoff_eq = computeBatchMaxSplits(&.{ 32768, 32768 }, 1000, gfx1030_72);
    try std.testing.expect(!below_cutoff_mix.use_l3_mq);
    try std.testing.expectEqual(@as(u32, 0), below_cutoff_mix.full_split_kv);
    try std.testing.expectEqual(@as(u32, 64), below_cutoff_mix.full);
    try std.testing.expectEqual(@as(u32, 33), below_cutoff_eq.full);

    // L3 MQ active: avoids 2^k cliff at 16K/32K/128K (128..129 splits instead of 33)
    const mq_splits_32k = computeBatchMaxSplits(&.{ 32767, 32768 }, 32768, gfx1030_72);
    try std.testing.expect(mq_splits_32k.use_l3_mq);
    try std.testing.expectEqual(@as(u32, 256), mq_splits_32k.full_split_kv);
    try std.testing.expectEqual(@as(u32, 129), mq_splits_32k.full);

    const mq_splits_16k = computeBatchMaxSplits(&.{ 16384, 16386 }, 16384, gfx1030_72);
    try std.testing.expect(mq_splits_16k.use_l3_mq);
    try std.testing.expectEqual(@as(u32, 128), mq_splits_16k.full_split_kv);
    try std.testing.expectEqual(@as(u32, 129), mq_splits_16k.full);

    const mq_splits_128k_1100 = computeBatchMaxSplits(&.{ 131072, 131075 }, 131072, gfx1100_96);
    try std.testing.expect(mq_splits_128k_1100.use_l3_mq);
    try std.testing.expectEqual(@as(u32, 1024), mq_splits_128k_1100.full_split_kv);
    try std.testing.expectEqual(@as(u32, 129), mq_splits_128k_1100.full);
}
