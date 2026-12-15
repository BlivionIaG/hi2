const std = @import("std");
const abi = @import("abi");
const hal = @import("../../hal/hal.zig");
const cfg = @import("config.zig").Inkling2Config;
const PagerMod = @import("kv_conv_pager.zig");
const dense_gemm = @import("../dense_gemm.zig");

pub const q_pipe = hal.DispatchOpts{ .barrier = true, .flush_doorbell = false };
pub const q_par = hal.DispatchOpts{ .barrier = false, .flush_doorbell = false };

pub const CopyF32Args = extern struct {
    src_va: u64,
    dst_va: u64,
    count: u32,
    pad: u32,
};

pub const DenseModeTag = enum {
    prefill,
    batched,
};

/// Shared kernel/workspace view covering Stage A/B, D3+Router, and final norm
/// across `prefill.zig` (including `runRaggedStep48VisitTp`) and `batched_decode.zig`.
pub const StageOps = struct {
    copy_f32: hal.KernelDesc,
    attn_res: hal.KernelDesc,
    msg_gate_prep: hal.KernelDesc,
    msg_gate_mix_norm: hal.KernelDesc,
    final_norm_tap: hal.KernelDesc,
    moe_router_topk8_prefill: hal.KernelDesc,
    dense_gemm_k: ?dense_gemm.Kernels = null,
    batched_dense_multi: ?hal.KernelDesc = null,
    msg_gate_mix_gv: ?hal.KernelDesc = null,
    msg_gate_norm_f16: ?hal.KernelDesc = null,
    moe_router_logits: ?hal.KernelDesc = null,
    moe_router_logits_bm64: ?hal.KernelDesc = null,
    moe_router_select: ?hal.KernelDesc = null,
    dense_partial_va: u64 = 0,
    dense_partial_bytes: usize = 0,
};

pub const StageWsVas = struct {
    hidden_va: u64,
    pre_hidden_va: u64,
    prev_hidden_va: u64,
    residual_va: u64,
    block_states_va: u64,
    prev_blocks_va: u64,
    messages_va: u64,
    ar_qkv_va: u64,
    cat_va: u64,
    msg_glow_va: u64,
    hq_va: u64,
    q_raw_va: u64,
    k_raw_va: u64,
    v_raw_va: u64,
    gate_raw_va: u64,
    rel_raw_va: u64,
    sinks_va: u64,
    dyn_k_va: u64,
    dyn_v_va: u64,
    ln2_va: u64,
    router_ids_va: u64,
    router_wts_va: u64,
    bs_stride_elems: u32,
};

pub const DenseSeg = struct {
    x_va: u64,
    w_va: u64,
    w_scale_va: u64 = 0,
    out_va: u64,
    n_rows: u32,
    ldx: u32,
    ldo: u32,
    out_f32: u32,
};

pub fn submitDenseSegs(
    comptime mode: DenseModeTag,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    ops: StageOps,
    m_tokens: u32,
    k_cols: u32,
    w8: bool,
    force_64x128: bool,
    opts: hal.DispatchOpts,
    segs: []const DenseSeg,
) !void {
    switch (mode) {
        .prefill => {
            _ = w8;
            if (segs.len > abi.HIX2_PREFILL_MAX_GEMM_SEG) return error.InvalidArgs;
            var gemm_segs: [abi.HIX2_PREFILL_MAX_GEMM_SEG]abi.Hix2DenseGemmSeg = undefined;
            for (segs, 0..) |sg, si| {
                gemm_segs[si] = .{
                    .x_va = sg.x_va,
                    .w_va = sg.w_va,
                    .out_va = sg.out_va,
                    .g_begin = 0,
                    .g_end = 0,
                    .n_rows = sg.n_rows,
                    .ldx = sg.ldx,
                    .ldo = sg.ldo,
                    .out_f32 = sg.out_f32,
                };
            }
            const gk = ops.dense_gemm_k orelse return error.KernelNotLoaded;
            const partial_opt: ?dense_gemm.PartialBuf = if (ops.dense_partial_va != 0 and ops.dense_partial_bytes > 0)
                .{ .va = ops.dense_partial_va, .bytes = ops.dense_partial_bytes }
            else
                null;
            _ = try dense_gemm.submitExWithSplitK(device, q, 0, gk, m_tokens, k_cols, gemm_segs[0..segs.len], force_64x128, partial_opt, null, opts);
        },
        .batched => {
            _ = w8;
            if (segs.len == 0 or segs.len > abi.HIX2_BATCHED_DENSE_MAX_SEGS) return error.InvalidArgs;
            var args: abi.Hix2BatchedDenseMultiArgs = std.mem.zeroes(abi.Hix2BatchedDenseMultiArgs);
            args.num_segs = @intCast(segs.len);
            args.m_batch = m_tokens;
            args.k_cols = k_cols;
            args.use_slc = if (opts.barrier) 1 else 0;
            var total_tiles: u32 = 0;
            for (segs, 0..) |sg, si| {
                args.segs[si] = .{
                    .x_va = sg.x_va,
                    .w_va = sg.w_va,
                    .w_scale_va = sg.w_scale_va,
                    .out_va = sg.out_va,
                    .n_rows = sg.n_rows,
                    .ldx = sg.ldx,
                    .ldo = sg.ldo,
                    .out_f32 = sg.out_f32,
                };
                total_tiles += (sg.n_rows + 3) / 4;
            }
            if (total_tiles == 0) return;
            const batch_tiles = (m_tokens + abi.HIX2_MAX_BATCH_DECODE - 1) / abi.HIX2_MAX_BATCH_DECODE;
            const dk = ops.batched_dense_multi orelse return error.KernelNotLoaded;
            try device.submitKernelEx(q, dk, .{ total_tiles, batch_tiles, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&args), null, opts);
        },
    }
}

pub fn submitPreLoopMessages(
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    ops: StageOps,
    ws: StageWsVas,
    msg_query_va: u64,
    v: usize,
    m_tokens: u32,
    has_msgs: bool,
    n_blocks: *u32,
    n_pre: *u32,
    n_prev: *u32,
) !void {
    const H: u32 = cfg.hidden_size;
    if (v == cfg.loop_start) {
        n_pre.* = n_blocks.*;
        const cp = CopyF32Args{ .src_va = ws.hidden_va, .dst_va = ws.pre_hidden_va, .count = m_tokens * H, .pad = 0 };
        try device.submitKernelEx(q, ops.copy_f32, .{ (cp.count + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&cp), null, q_pipe);
    }
    const ve = PagerMod.VISIT_TABLE[v];
    if (has_msgs and ve.layer_idx == cfg.loop_start) {
        n_prev.* = if (n_blocks.* > n_pre.* + 1) (n_blocks.* - n_pre.* - 1) else 0;
        const cp_prev = CopyF32Args{ .src_va = ws.hidden_va, .dst_va = ws.prev_hidden_va, .count = m_tokens * H, .pad = 0 };
        try device.submitKernelEx(q, ops.copy_f32, .{ (cp_prev.count + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&cp_prev), null, q_pipe);

        for (0..n_prev.*) |b_i| {
            const b_off = @as(u64, n_pre.* + 1 + @as(u32, @intCast(b_i))) * ws.bs_stride_elems * @sizeOf(f32);
            const d_off = @as(u64, b_i) * ws.bs_stride_elems * @sizeOf(f32);
            const cp_b = CopyF32Args{ .src_va = ws.block_states_va + b_off, .dst_va = ws.prev_blocks_va + d_off, .count = m_tokens * H, .pad = 0 };
            try device.submitKernelEx(q, ops.copy_f32, .{ (cp_b.count + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&cp_b), null, q_par);
        }

        const cp_hid = CopyF32Args{ .src_va = ws.pre_hidden_va, .dst_va = ws.hidden_va, .count = m_tokens * H, .pad = 0 };
        try device.submitKernelEx(q, ops.copy_f32, .{ (cp_hid.count + 255) / 256, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&cp_hid), null, q_pipe);
        n_blocks.* = n_pre.*;
    }

    if (has_msgs) {
        const mar = abi.Hix2PrefillAttnResArgs{
            .block_states_va = ws.prev_blocks_va,
            .partial_va = ws.prev_hidden_va,
            .query_va = msg_query_va,
            .norm_w_va = 0,
            .out_f32_va = ws.messages_va,
            .out_f16_va = 0,
            .m_tokens = m_tokens,
            .n_blocks = n_prev.*,
            .num_queries = 4,
            .hidden_size = H,
            .block_stride_elems = ws.bs_stride_elems,
            .tok_stride_elems = H,
            .eps = cfg.rms_norm_eps,
            .pad = 0,
        };
        try device.submitKernelEx(q, ops.attn_res, .{ m_tokens, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&mar), null, q_pipe);
    }
}

pub fn submitVisitStageAandB(
    comptime mode: DenseModeTag,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    ops: StageOps,
    ws: StageWsVas,
    lay: *const abi.Hix2LayerDesc,
    v: usize,
    m_tokens: u32,
    num_heads: u32,
    num_kv_heads: u32,
    w8: bool,
    n_blocks: u32,
) !void {
    const H: u32 = cfg.hidden_size;
    const D: u32 = cfg.head_dim;
    const q_ch: u32 = num_heads * D;
    const kv_ch: u32 = num_kv_heads * D;
    const ve = PagerMod.VISIT_TABLE[v];

    // Stage A
    if (ve.layer_idx == 0) {
        const l0n = abi.Hix2PrefillFinalNormArgs{
            .in_f32_va = ws.hidden_va,
            .norm_w_va = lay.attn_norm_w_va,
            .out_f16_va = ws.hq_va,
            .tap_bf16_va = 0,
            .hidden_size = H,
            .write_tap = 0,
            .rms_eps = cfg.rms_norm_eps,
            .pad = 0,
        };
        try device.submitKernelEx(q, ops.final_norm_tap, .{ m_tokens, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&l0n), null, q_pipe);
    } else {
        const g_ar: u32 = if (lay.is_sliding != 0) 1 else 3;
        const aar = abi.Hix2PrefillAttnResArgs{
            .block_states_va = ws.block_states_va,
            .partial_va = ws.hidden_va,
            .query_va = lay.attn_ar_q_va,
            .norm_w_va = if (ve.has_msgs) 0 else lay.attn_norm_w_va,
            .out_f32_va = ws.ar_qkv_va,
            .out_f16_va = if (ve.has_msgs) 0 else ws.hq_va,
            .m_tokens = m_tokens,
            .n_blocks = n_blocks,
            .num_queries = g_ar,
            .hidden_size = H,
            .block_stride_elems = ws.bs_stride_elems,
            .tok_stride_elems = H,
            .eps = cfg.rms_norm_eps,
            .pad = 0,
        };
        try device.submitKernelEx(q, ops.attn_res, .{ m_tokens, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&aar), null, if (ve.has_msgs) q_par else q_pipe);

        if (ve.has_msgs) {
            const prep = abi.Hix2PrefillMsgPrepArgs{
                .ar_qkv_va = ws.ar_qkv_va,
                .messages_va = ws.messages_va,
                .out_cat_va = ws.cat_va,
                .m_tokens = m_tokens,
                .hidden_size = H,
                .num_streams = 3,
                .is_sliding = lay.is_sliding,
                .rms_eps = cfg.rms_norm_eps,
                .pad = 0,
            };
            try device.submitKernelEx(q, ops.msg_gate_prep, .{ m_tokens, 3, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&prep), null, q_pipe);

            var wd_segs: [3]DenseSeg = undefined;
            for (0..3) |s_i| {
                const w_base = if (w8) lay.qkv_msg_wd_i8_va else lay.qkv_msg_wd_va;
                const s_base = if (w8) lay.qkv_msg_wd_scale_va else 0;
                wd_segs[s_i] = .{
                    .x_va = ws.cat_va + @as(u64, s_i) * m_tokens * (2 * H) * @sizeOf(u16),
                    .w_va = w_base + @as(u64, s_i) * cfg.loop_gate_rank * (2 * H) * (if (w8) @as(usize, @sizeOf(i8)) else @sizeOf(u16)),
                    .w_scale_va = if (w8) (s_base + @as(u64, s_i) * cfg.loop_gate_rank * @sizeOf(f32)) else 0,
                    .out_va = ws.msg_glow_va + @as(u64, s_i) * m_tokens * cfg.loop_gate_rank * @sizeOf(f32),
                    .n_rows = cfg.loop_gate_rank,
                    .ldx = 2 * H,
                    .ldo = cfg.loop_gate_rank,
                    .out_f32 = 1,
                };
            }
            try submitDenseSegs(mode, device, q, ops, m_tokens, 2 * H, w8, true, q_pipe, &wd_segs);

            if (ops.msg_gate_mix_gv != null and ops.msg_gate_norm_f16 != null) {
                const gv_a = abi.Hix2PrefillMsgMixGvArgs{
                    .ar_qkv_va = ws.ar_qkv_va,
                    .messages_va = ws.messages_va,
                    .g_low_va = ws.msg_glow_va,
                    .w_forget_va = lay.qkv_msg_wf_va,
                    .w_msg_va = lay.qkv_msg_wg_va,
                    .out_gv_f32_va = ws.cat_va,
                    .m_tokens = m_tokens,
                    .hidden_size = H,
                    .gate_rank = cfg.loop_gate_rank,
                    .num_streams = 3,
                    .is_sliding = lay.is_sliding,
                    .pad = 0,
                };
                try device.submitKernelEx(q, ops.msg_gate_mix_gv.?, .{ (H + 31) / 32, (m_tokens + 31) / 32, 3 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&gv_a), null, q_pipe);

                const nm_a = abi.Hix2PrefillMsgNormArgs{
                    .gv_f32_va = ws.cat_va,
                    .norm_w_va = lay.attn_norm_w_va,
                    .out_f16_va = ws.hq_va,
                    .m_tokens = m_tokens,
                    .hidden_size = H,
                    .num_streams = 3,
                    .is_sliding = lay.is_sliding,
                    .rms_eps = cfg.rms_norm_eps,
                    .pad = 0,
                };
                try device.submitKernelEx(q, ops.msg_gate_norm_f16.?, .{ m_tokens, 3, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&nm_a), null, q_pipe);
            } else {
                const mix = abi.Hix2PrefillMsgMixArgs{
                    .ar_qkv_va = ws.ar_qkv_va,
                    .messages_va = ws.messages_va,
                    .g_low_va = ws.msg_glow_va,
                    .w_forget_va = lay.qkv_msg_wf_va,
                    .w_msg_va = lay.qkv_msg_wg_va,
                    .norm_w_va = lay.attn_norm_w_va,
                    .out_f16_va = ws.hq_va,
                    .m_tokens = m_tokens,
                    .hidden_size = H,
                    .gate_rank = cfg.loop_gate_rank,
                    .num_streams = 3,
                    .is_sliding = lay.is_sliding,
                    .rms_eps = cfg.rms_norm_eps,
                };
                try device.submitKernelEx(q, ops.msg_gate_mix_norm, .{ m_tokens, 3, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&mix), null, q_pipe);
            }
        }
    }

    // Stage B: Multi-Segment Projections
    const one_stream = (lay.is_sliding != 0) and !ve.has_msgs;
    const hq_ptr = ws.hq_va;
    const hk_ptr = if (one_stream) ws.hq_va else (ws.hq_va + @as(u64, m_tokens) * H * @sizeOf(u16));
    const hv_ptr = if (one_stream) ws.hq_va else (ws.hq_va + 2 * @as(u64, m_tokens) * H * @sizeOf(u16));

    const b_segs = [_]DenseSeg{
        .{ .x_va = hq_ptr, .w_va = if (w8) lay.w_q_i8_va else lay.w_q_va, .w_scale_va = if (w8) lay.w_q_scale_va else 0, .out_va = ws.q_raw_va, .n_rows = q_ch, .ldx = H, .ldo = q_ch, .out_f32 = 0 },
        .{ .x_va = hq_ptr, .w_va = if (w8) lay.w_gate_i8_va else lay.w_gate_va, .w_scale_va = if (w8) lay.w_gate_scale_va else 0, .out_va = ws.gate_raw_va, .n_rows = q_ch, .ldx = H, .ldo = q_ch, .out_f32 = 0 },
        .{ .x_va = hq_ptr, .w_va = if (w8) lay.w_rel_i8_va else lay.w_rel_va, .w_scale_va = if (w8) lay.w_rel_scale_va else 0, .out_va = ws.rel_raw_va, .n_rows = num_heads * cfg.d_rel, .ldx = H, .ldo = num_heads * cfg.d_rel, .out_f32 = 0 },
        .{ .x_va = hk_ptr, .w_va = if (w8) lay.w_k_i8_va else lay.w_k_va, .w_scale_va = if (w8) lay.w_k_scale_va else 0, .out_va = ws.k_raw_va, .n_rows = kv_ch, .ldx = H, .ldo = kv_ch, .out_f32 = 0 },
        .{ .x_va = hv_ptr, .w_va = if (w8) lay.w_v_i8_va else lay.w_v_va, .w_scale_va = if (w8) lay.w_v_scale_va else 0, .out_va = ws.v_raw_va, .n_rows = kv_ch, .ldx = H, .ldo = kv_ch, .out_f32 = 0 },
        .{ .x_va = hq_ptr, .w_va = if (w8) lay.w_sink_i8_va else lay.w_sink_va, .w_scale_va = if (w8) lay.w_sink_scale_va else 0, .out_va = ws.sinks_va, .n_rows = num_heads, .ldx = H, .ldo = num_heads, .out_f32 = 1 },
    };
    try submitDenseSegs(mode, device, q, ops, m_tokens, H, w8, false, q_pipe, &b_segs);

    if (lay.is_sliding == 0) {
        const dyn_segs = [_]DenseSeg{
            .{ .x_va = hk_ptr, .w_va = if (w8) lay.w_dyn_k_i8_va else lay.w_dyn_k_va, .w_scale_va = if (w8) lay.w_dyn_k_scale_va else 0, .out_va = ws.dyn_k_va, .n_rows = num_kv_heads * 4, .ldx = H, .ldo = num_kv_heads * 4, .out_f32 = 1 },
            .{ .x_va = hv_ptr, .w_va = if (w8) lay.w_dyn_v_i8_va else lay.w_dyn_v_va, .w_scale_va = if (w8) lay.w_dyn_v_scale_va else 0, .out_va = ws.dyn_v_va, .n_rows = num_kv_heads * 4, .ldx = H, .ldo = num_kv_heads * 4, .out_f32 = 1 },
        };
        try submitDenseSegs(mode, device, q, ops, m_tokens, H, w8, true, q_pipe, &dyn_segs);
    }
}

pub fn submitVisitD3AndRouter(
    comptime mode: DenseModeTag,
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    ops: StageOps,
    ws: StageWsVas,
    lay: *const abi.Hix2LayerDesc,
    v: usize,
    m_tokens: u32,
    w8: bool,
    n_blocks: u32,
) !void {
    const H: u32 = cfg.hidden_size;
    const top_k: u32 = cfg.num_experts_per_tok;
    const ve = PagerMod.VISIT_TABLE[v];

    const mar_d3 = abi.Hix2PrefillAttnResArgs{
        .block_states_va = ws.block_states_va,
        .partial_va = ws.residual_va,
        .query_va = lay.mlp_ar_q_va,
        .norm_w_va = if (ve.has_msgs) 0 else lay.post_attn_norm_w_va,
        .out_f32_va = ws.ar_qkv_va,
        .out_f16_va = if (ve.has_msgs) 0 else ws.ln2_va,
        .m_tokens = m_tokens,
        .n_blocks = n_blocks,
        .num_queries = 1,
        .hidden_size = H,
        .block_stride_elems = ws.bs_stride_elems,
        .tok_stride_elems = H,
        .eps = cfg.rms_norm_eps,
        .pad = 0,
    };
    try device.submitKernelEx(q, ops.attn_res, .{ m_tokens, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&mar_d3), null, q_pipe);

    if (ve.has_msgs) {
        const m3_va = ws.messages_va + 3 * @as(u64, m_tokens) * H * @sizeOf(f32);
        const prep_m = abi.Hix2PrefillMsgPrepArgs{
            .ar_qkv_va = ws.ar_qkv_va,
            .messages_va = m3_va,
            .out_cat_va = ws.cat_va,
            .m_tokens = m_tokens,
            .hidden_size = H,
            .num_streams = 1,
            .is_sliding = 0,
            .rms_eps = cfg.rms_norm_eps,
            .pad = 0,
        };
        try device.submitKernelEx(q, ops.msg_gate_prep, .{ m_tokens, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&prep_m), null, q_pipe);

        const mwd_seg = [_]DenseSeg{.{
            .x_va = ws.cat_va,
            .w_va = if (w8) lay.mlp_msg_wd_i8_va else lay.mlp_msg_wd_va,
            .w_scale_va = if (w8) lay.mlp_msg_wd_scale_va else 0,
            .out_va = ws.msg_glow_va,
            .n_rows = cfg.loop_gate_rank,
            .ldx = 2 * H,
            .ldo = cfg.loop_gate_rank,
            .out_f32 = 1,
        }};
        try submitDenseSegs(mode, device, q, ops, m_tokens, 2 * H, w8, true, q_pipe, &mwd_seg);

        if (ops.msg_gate_mix_gv != null and ops.msg_gate_norm_f16 != null) {
            const gv_m = abi.Hix2PrefillMsgMixGvArgs{
                .ar_qkv_va = ws.ar_qkv_va,
                .messages_va = m3_va,
                .g_low_va = ws.msg_glow_va,
                .w_forget_va = lay.mlp_msg_wf_va,
                .w_msg_va = lay.mlp_msg_wg_va,
                .out_gv_f32_va = ws.cat_va,
                .m_tokens = m_tokens,
                .hidden_size = H,
                .gate_rank = cfg.loop_gate_rank,
                .num_streams = 1,
                .is_sliding = 0,
                .pad = 0,
            };
            try device.submitKernelEx(q, ops.msg_gate_mix_gv.?, .{ (H + 31) / 32, (m_tokens + 31) / 32, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&gv_m), null, q_pipe);

            const nm_m = abi.Hix2PrefillMsgNormArgs{
                .gv_f32_va = ws.cat_va,
                .norm_w_va = lay.post_attn_norm_w_va,
                .out_f16_va = ws.ln2_va,
                .m_tokens = m_tokens,
                .hidden_size = H,
                .num_streams = 1,
                .is_sliding = 0,
                .rms_eps = cfg.rms_norm_eps,
                .pad = 0,
            };
            try device.submitKernelEx(q, ops.msg_gate_norm_f16.?, .{ m_tokens, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&nm_m), null, q_pipe);
        } else {
            const mix_m = abi.Hix2PrefillMsgMixArgs{
                .ar_qkv_va = ws.ar_qkv_va,
                .messages_va = m3_va,
                .g_low_va = ws.msg_glow_va,
                .w_forget_va = lay.mlp_msg_wf_va,
                .w_msg_va = lay.mlp_msg_wg_va,
                .norm_w_va = lay.post_attn_norm_w_va,
                .out_f16_va = ws.ln2_va,
                .m_tokens = m_tokens,
                .hidden_size = H,
                .gate_rank = cfg.loop_gate_rank,
                .num_streams = 1,
                .is_sliding = 0,
                .rms_eps = cfg.rms_norm_eps,
            };
            try device.submitKernelEx(q, ops.msg_gate_mix_norm, .{ m_tokens, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&mix_m), null, q_pipe);
        }
    }

    if (ops.moe_router_logits != null and ops.moe_router_select != null) {
        const use_bm64 = (m_tokens >= 128) and (ops.moe_router_logits_bm64 != null);
        const rtr_k = if (use_bm64) ops.moe_router_logits_bm64.? else ops.moe_router_logits.?;
        const gy_m: u32 = if (use_bm64) ((m_tokens + 63) / 64) else ((m_tokens + 31) / 32);
        const rl = abi.Hix2RouterLogitsArgs{
            .x_va = ws.ln2_va,
            .w_router_va = lay.w_router_va,
            .out_scores_va = ws.cat_va,
            .m_tokens = m_tokens,
            .hidden_size = H,
            .num_experts = cfg.n_routed_experts,
            .pad = 0,
        };
        try device.submitKernelEx(q, rtr_k, .{ (cfg.n_routed_experts + 7) / 8, gy_m, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&rl), null, q_pipe);

        const rs = abi.Hix2RouterSelectArgs{
            .scores_va = ws.cat_va,
            .bias_va = lay.router_bias_va,
            .out_ids_va = ws.router_ids_va,
            .out_weights_va = ws.router_wts_va,
            .m_tokens = m_tokens,
            .num_experts = cfg.n_routed_experts,
            .top_k = top_k,
            .route_scale = cfg.route_scale,
        };
        try device.submitKernelEx(q, ops.moe_router_select.?, .{ (m_tokens + 3) / 4, 1, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&rs), null, q_pipe);
    } else {
        const rtr = abi.Hix2RouterPrefillArgs{
            .x_va = ws.ln2_va,
            .w_router_va = lay.w_router_va,
            .bias_va = lay.router_bias_va,
            .out_ids_va = ws.router_ids_va,
            .out_weights_va = ws.router_wts_va,
            .m_tokens = m_tokens,
            .hidden_size = H,
            .num_experts = cfg.n_routed_experts,
            .top_k = top_k,
            .route_scale = cfg.route_scale,
            .pad = 0,
        };
        try device.submitKernelEx(q, ops.moe_router_topk8_prefill, .{ m_tokens, 1, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&rtr), null, q_pipe);
    }
}

pub fn submitFinalAttnResAndNorm(
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    attn_res_k: hal.KernelDesc,
    final_norm_k: hal.KernelDesc,
    ws: StageWsVas,
    final_ar_q_va: u64,
    final_norm_w_va: u64,
    out_hq_va: u64,
    n_blocks: u32,
    m_tokens: u32,
) !void {
    const H: u32 = cfg.hidden_size;
    const far = abi.Hix2PrefillAttnResArgs{
        .block_states_va = ws.block_states_va,
        .partial_va = ws.hidden_va,
        .query_va = final_ar_q_va,
        .norm_w_va = 0,
        .out_f32_va = ws.ar_qkv_va,
        .out_f16_va = 0,
        .m_tokens = m_tokens,
        .n_blocks = n_blocks,
        .num_queries = 1,
        .hidden_size = H,
        .block_stride_elems = ws.bs_stride_elems,
        .tok_stride_elems = H,
        .eps = cfg.rms_norm_eps,
        .pad = 0,
    };
    try device.submitKernelEx(q, attn_res_k, .{ m_tokens, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&far), null, q_pipe);

    const fn_args = abi.Hix2PrefillFinalNormArgs{
        .in_f32_va = ws.ar_qkv_va,
        .norm_w_va = final_norm_w_va,
        .out_f16_va = out_hq_va,
        .tap_bf16_va = 0,
        .hidden_size = H,
        .write_tap = 0,
        .rms_eps = cfg.rms_norm_eps,
        .pad = 0,
    };
    try device.submitKernelEx(q, final_norm_k, .{ m_tokens, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&fn_args), null, q_pipe);
}

/// Packs the next maximal slice `[sub_start .. sub_end)` of tokens whose deduplicated
/// `mod emod` expert IDs fit within `cap_slots` into `out_uniq[0..uniq_n]`.
pub fn packNextMoeSubBatch(
    rids_host: []const u32,
    sub_start: usize,
    total_tokens: usize,
    top_k: usize,
    emod: u32,
    cap_slots: usize,
    out_uniq: []u32,
) !struct { sub_end: usize, uniq_n: usize } {
    var bits: [16]u64 = @splat(0);
    var sub_uniq_n: usize = 0;
    var sub_end: usize = sub_start;
    while (sub_end < total_tokens) : (sub_end += 1) {
        const start_uniq = sub_uniq_n;
        const tok_rids = rids_host[sub_end * top_k ..][0..top_k];
        var fits = true;
        for (tok_rids) |rid| {
            const eid = rid % emod;
            if (eid < 1024) {
                const w = eid >> 6;
                const mask = @as(u64, 1) << @as(u6, @intCast(eid & 63));
                if ((bits[w] & mask) != 0) continue;
                if (sub_uniq_n >= cap_slots or sub_uniq_n >= out_uniq.len) {
                    fits = false;
                    break;
                }
                bits[w] |= mask;
            } else {
                if (std.mem.indexOfScalar(u32, out_uniq[0..sub_uniq_n], eid) != null) continue;
                if (sub_uniq_n >= cap_slots or sub_uniq_n >= out_uniq.len) {
                    fits = false;
                    break;
                }
            }
            out_uniq[sub_uniq_n] = eid;
            sub_uniq_n += 1;
        }
        if (!fits) {
            for (out_uniq[start_uniq..sub_uniq_n]) |ue| {
                if (ue < 1024) bits[ue >> 6] &= ~(@as(u64, 1) << @as(u6, @intCast(ue & 63)));
            }
            sub_uniq_n = start_uniq;
            break;
        }
    }
    if (sub_end == sub_start) return error.TooManyActiveExperts;
    return .{ .sub_end = sub_end, .uniq_n = sub_uniq_n };
}
