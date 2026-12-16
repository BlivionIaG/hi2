const std = @import("std");
const abi = @import("abi");
const util = @import("util");
const hal = @import("../../hal/hal.zig");
const arena_mod = @import("../../mem/arena.zig");
const model_config = @import("../../loader/model_config.zig");

const nowNs = util.common.nowNs;

pub const DEFAULT_MEGA_CTAS: u32 = 72;
pub const SUPPORTS_TP: bool = true;
pub const SUPPORTS_HI2_V6: bool = true;

comptime {
    if (@sizeOf(abi.Hix2Qwen4MegaLayerDesc) != 472) @compileError("Hix2Qwen4MegaLayerDesc size mismatch");
    if (@sizeOf(abi.Hix2Qwen4MegaSlotLayerState) != 48) @compileError("Hix2Qwen4MegaSlotLayerState size mismatch");
    if (@sizeOf(abi.Hix2Qwen4StepPacket) != 128) @compileError("Hix2Qwen4StepPacket size mismatch");
    if (@offsetOf(abi.Hix2Qwen4StepPacket, "complete_seq") != 64) @compileError("Hix2Qwen4StepPacket cacheline split mismatch");
    if (@sizeOf(abi.Hix2Qwen4MegaState) != 768) @compileError("Hix2Qwen4MegaState size mismatch");
    if (@sizeOf(abi.Hix2Qwen4MegaLaunchArgs) != 8) @compileError("Hix2Qwen4MegaLaunchArgs size mismatch");
    if (@alignOf(abi.Hix2Qwen4MegaLayerDesc) != 8) @compileError("Hix2Qwen4MegaLayerDesc align mismatch");
    if (@alignOf(abi.Hix2Qwen4MegaSlotLayerState) != 8) @compileError("Hix2Qwen4MegaSlotLayerState align mismatch");
    if (@alignOf(abi.Hix2Qwen4StepPacket) != 8) @compileError("Hix2Qwen4StepPacket align mismatch");
    if (@alignOf(abi.Hix2Qwen4MegaState) != 8) @compileError("Hix2Qwen4MegaState align mismatch");
    if (@sizeOf(abi.Hix2Qwen4VerifyStepPacket) != 128) @compileError("Hix2Qwen4VerifyStepPacket size mismatch");
    if (@offsetOf(abi.Hix2Qwen4VerifyStepPacket, "done_seq") != 64) @compileError("Hix2Qwen4VerifyStepPacket cacheline split mismatch");
    if (@sizeOf(abi.Hix2Qwen4VerifyState) != 856) @compileError("Hix2Qwen4VerifyState size mismatch");
    if (@sizeOf(abi.Hix2Qwen4VerifyLaunchArgs) != 8) @compileError("Hix2Qwen4VerifyLaunchArgs size mismatch");
    if (@alignOf(abi.Hix2Qwen4VerifyStepPacket) != 8) @compileError("Hix2Qwen4VerifyStepPacket align mismatch");
    if (@alignOf(abi.Hix2Qwen4VerifyState) != 8) @compileError("Hix2Qwen4VerifyState align mismatch");
}

pub fn resolveMegaCtas(simd_count: u32) u32 {
    const want: u32 = if (simd_count >= 2) simd_count / 2 else DEFAULT_MEGA_CTAS;
    return @min(want, abi.HIX2_QWEN4_MEGA_MAX_CTAS);
}

/// Extend `hal.maxResidentCtasForKernel` with RDNA2 (gfx103x) per-SIMD SGPR file
/// residency (800 SGPRs/SIMD, 16-SGPR allocation granule, per-CU CTA residency).
pub fn maxResidentCtasWithSgpr(
    gpu: hal.GpuInfo,
    block_threads: u32,
    lds_bytes: u32,
    kernel: hal.KernelDesc,
) u32 {
    const hal_res = hal.maxResidentCtasForKernel(gpu, block_threads, lds_bytes, kernel);
    if (gpu.gfx_target >= 100000 and gpu.gfx_target < 110000 and kernel.sgpr_count > 0) {
        const simd_per_cu = @max(@as(u32, 1), gpu.simd_per_cu);
        const cu_count = @max(@as(u32, 1), gpu.simd_count / simd_per_cu);
        const wave_sz = @max(@as(u32, 1), if (kernel.wavefront_size > 0) kernel.wavefront_size else gpu.wave_size);
        const waves_per_cta = @max(@as(u32, 1), (block_threads + wave_sz - 1) / wave_sz);
        const aligned_sgprs = @max(@as(u32, 16), ((kernel.sgpr_count + 15) / 16) * 16);
        const waves_per_simd_sgpr = @min(@max(@as(u32, 1), gpu.max_waves_per_simd), 800 / aligned_sgprs);
        const ctas_per_cu = (simd_per_cu * waves_per_simd_sgpr) / waves_per_cta;
        const ctas_by_sgpr = cu_count * ctas_per_cu;
        return @min(hal_res, ctas_by_sgpr);
    }
    return hal_res;
}

pub fn checkMegaResidency(
    gpu: hal.GpuInfo,
    mega_ctas: u32,
    block_threads: u32,
    lds_bytes: u32,
    kernel: hal.KernelDesc,
) hal.Error!u32 {
    _ = try hal.checkMegakernelResidency(gpu, mega_ctas, block_threads, lds_bytes, kernel);
    const max_res = maxResidentCtasWithSgpr(gpu, block_threads, lds_bytes, kernel);
    if (mega_ctas > max_res) {
        if (!@import("builtin").is_test) {
            std.log.err(
                "megakernel SGPR residency exceeded: requested {d} CTAs > max resident {d} CTAs " ++
                    "(simd={d} simd/cu={d} sgprs={d} vgprs={d}/{d} lds={d}/{d}B block={d})",
                .{
                    mega_ctas,
                    max_res,
                    gpu.simd_count,
                    gpu.simd_per_cu,
                    kernel.sgpr_count,
                    kernel.vgpr_count,
                    kernel.kd_vgprs,
                    @max(lds_bytes, kernel.group_segment_size),
                    gpu.lds_size_bytes,
                    block_threads,
                },
            );
        }
        return error.OccupancyExceeded;
    }
    return max_res;
}

fn selectMegaCtasImpl(gpu_info: hal.GpuInfo, raw_res: u32, prefer_full_simd: bool) u32 {
    const simd_count = gpu_info.simd_count;
    const cap_res = if (raw_res > 0) raw_res else abi.HIX2_QWEN4_MEGA_MAX_CTAS;
    const default_ctas = if (prefer_full_simd and simd_count > 0)
        @min(simd_count, abi.HIX2_QWEN4_MEGA_MAX_CTAS)
    else
        resolveMegaCtas(simd_count);
    const hw_ctas = @min(default_ctas, cap_res);
    const max_hw_ctas: u32 = @min(
        if (simd_count > 0) @min(simd_count, abi.HIX2_QWEN4_MEGA_MAX_CTAS) else abi.HIX2_QWEN4_MEGA_MAX_CTAS,
        cap_res,
    );
    if (std.c.getenv("HIX2_QWEN4_MEGA_CTAS")) |raw| {
        const s = std.mem.sliceTo(raw, 0);
        if (std.fmt.parseInt(u32, s, 10)) |v| {
            if (v >= 1) return @min(v, max_hw_ctas);
        } else |_| {}
    }
    return hw_ctas;
}

fn selectMegaCtas(gpu_info: hal.GpuInfo, kernel: hal.KernelDesc) u32 {
    return selectMegaCtasImpl(gpu_info, maxResidentCtasWithSgpr(gpu_info, 256, 0, kernel), false);
}

fn selectSliceCtas(gpu_info: hal.GpuInfo, kernel: hal.KernelDesc) u32 {
    return selectMegaCtasImpl(gpu_info, maxResidentCtasWithSgpr(gpu_info, 256, 0, kernel), true);
}

pub const PleLayerInput = struct {
    ple_idx: u32,
    key_proj_va: u64,
    value_proj_va: u64,
    norm_key_va: u64,
    norm_query_va: u64,
    norm_conv_va: u64,
    conv1d_va: u64,
};

pub const HcInput = struct {
    norm_va: u64,
    down_va: u64,
    up_va: u64,
    inj_va: u64,
    down_i8_va: u64 = 0,
    down_sc_va: u64 = 0,
    up_i8_va: u64 = 0,
    up_sc_va: u64 = 0,
};

pub const GdnLayerInput = struct {
    qkv_descs_va: u64,
    z_descs_va: u64,
    out_descs_va: u64,
    in_proj_a_va: u64,
    in_proj_b_va: u64,
    conv1d_va: u64,
    a_log_va: u64,
    dt_bias_va: u64,
    norm_va: u64,
};

pub const QsaLayerInput = struct {
    q_descs_va: u64,
    k_descs_va: u64,
    v_descs_va: u64,
    o_descs_va: u64,
    q_norm_va: u64,
    k_norm_va: u64,
    idx_qk_va: u64,
    idx_q_ln_va: u64,
    idx_k_ln_va: u64,
    kv_pool_va: u64,
    kv_host_pool_va: u64 = 0,
    kv_res_va: u64 = 0,
    kv_slot_block_va: u64 = 0,
    kv_slot_state_va: u64 = 0,
    kv_ctl_va: u64 = 0,
    kv_miss_block_va: u64 = 0,
    kv_miss_slot_va: u64 = 0,
    kv_n_blocks: u32 = 0,
    kv_n_slots: u32 = 0,
};

pub const AttnInput = union(enum) {
    gdn: GdnLayerInput,
    qsa: QsaLayerInput,
};

pub const MoeInput = struct {
    gate_va: u64,
    w13_descs_va: u64,
    w2_descs_va: u64,
    w13_needs_pair_quant: bool,
    w13_part_off: u32 = 0,
    sh_gate_w_va: u64,
    sh_gate_descs_va: u64,
    sh_up_descs_va: u64,
    sh_down_descs_va: u64,
};

pub const LayerBuildInput = struct {
    ple: ?PleLayerInput,
    sub_idx: u32,
    attn_hc: HcInput,
    mlp_hc: HcInput,
    attn: AttnInput,
    moe: MoeInput,
};

pub const SlotLayerStateInput = struct {
    ple_conv_state_va: u64 = 0,
    gdn_conv_state_va: u64 = 0,
    gdn_rec_state_va: u64 = 0,
    qsa_block_table_va: u64 = 0,
    qsa_idx_k_ring_va: u64 = 0,
    qsa_idx_k_comp_va: u64 = 0,
};

pub const ScratchBuildInput = struct {
    x_va: u64,
    s_va: u64,
    s_hat_va: u64,
    hc_u_va: u64,
    hc_u_shard_va: u64 = 0,
    hc_out_shard_va: u64 = 0,
    hc_inj_va: u64,
    blk_in_va: u64,
    sub_out_va: u64,
    ple_e_va: u64,
    ple_key_va: u64,
    ple_val_va: u64,
    ple_gated_va: u64,
    ple_conv_in_va: u64,
    gdn_qkv_va: u64,
    gdn_z_va: u64,
    gdn_a_va: u64,
    gdn_b_va: u64,
    gdn_y_raw_va: u64,
    gdn_out_va: u64,
    qsa_q_gate_va: u64,
    qsa_k_va: u64,
    qsa_v_va: u64,
    qsa_q_va: u64,
    qsa_gate_va: u64,
    qsa_idx_qk_va: u64,
    qsa_idx_q_va: u64,
    qsa_scores_va: u64,
    qsa_sel_blocks_va: u64,
    qsa_sel_counts_va: u64,
    qsa_split_ml_va: u64,
    qsa_split_acc_va: u64,
    qsa_attn_out_va: u64,
    router_ids_va: u64,
    router_wts_va: u64,
    x_i8_va: u64,
    x_sc_va: u64,
    aux_x_i8_0_va: u64,
    aux_x_i8_1_va: u64,
    aux_x_sc_0_va: u64,
    aux_x_sc_1_va: u64,
    sh_x_i8_va: u64,
    sh_x_sc_va: u64,
    gu_va: u64,
    r_out_va: u64,
    sh_gu_va: u64,
    sh_out_va: u64,
    final_h_va: u64,
    logits_va: u64,
};

pub const BuildConfig = struct {
    mc: *const model_config.ModelConfig,
    max_seq_len: u32,
    max_active_seqs: u32,
    num_ple_layers: u32,
    ple_e_stride_bytes: u64,
    use_async_ple: bool,
    ple_stage_buf_vas: [2]u64,
    ple_ready_sig_vas: []const u64,
    embed_row_i8_va: u64,
    embed_row_scale_va: u64,
    final_hc_norm_va: u64,
    final_hc_down_va: u64,
    final_hc_up_va: u64,
    lm_head_descs_va: u64,
    layers: []const LayerBuildInput,
    slot_layer_states: []const SlotLayerStateInput, // [max_active_seqs * num_layers]
    scratch: ScratchBuildInput,
    profile_va: u64 = 0,
    is_v6: ?bool = null, // null => mc.quant_format.isHi2V6()
    moe_ep: bool = false,
    tp_world: u32 = 1,
    tp_rank: u32 = 0,
    dev_idx: u32 = 0,
    p2p_state_va: u64 = 0,
    vocab_start: u32 = 0,
    local_vocab_size: u32 = 0, // 0 => mc.vocab_size
    global_vocab_size: u32 = 0, // 0 => mc.vocab_size
    local_intermediate_size: u32 = 0, // 0 => mc.intermediate_size
    global_intermediate_size: u32 = 0, // 0 => mc.intermediate_size
    local_shared_intermediate_size: u32 = 0, // 0 => mc.shared_expert_intermediate_size
    local_linear_num_key_heads: u32 = 0, // 0 => mc.linear_num_key_heads
    local_linear_num_value_heads: u32 = 0, // 0 => mc.linear_num_value_heads
    local_num_attention_heads: u32 = 0, // 0 => mc.num_attention_heads
    local_num_key_value_heads: u32 = 0, // 0 => mc.num_key_value_heads
    gdn_q_row_off: u32 = 0,
    gdn_k_row_off: u32 = 0,
    gdn_v_row_off: u32 = 0,
    gdn_z_row_off: u32 = 0,
    qsa_q_row_off: u32 = 0,
    qsa_kv_row_off: u32 = 0,
    moe_sh_row_off: u32 = 0,
    hc_r_local: u32 = 0,
    hc_h_local: u32 = 0,
    hc_h_off: u32 = 0,
};

pub const StepOut = struct {
    token_id: u32,
    status: u32,
    cycles: u64,
};

pub const VerifyBuildConfig = struct {
    mc: *const model_config.ModelConfig,
    max_seq_len: u32,
    max_active_seqs: u32,
    num_ple_layers: u32,
    ple_e_stride_bytes: u64,
    use_async_ple: bool,
    ple_stage_buf_vas: [2]u64,
    ple_ready_sig_vas: []const u64,
    embed_row_i8_va: u64,
    embed_row_scale_va: u64,
    final_hc_norm_va: u64,
    final_hc_down_va: u64,
    final_hc_up_va: u64,
    lm_head_descs_va: u64,
    layers: []const LayerBuildInput,
    bank_slot_layer_states: [abi.HIX2_QWEN4_VERIFY_BANKS][]const SlotLayerStateInput,
    scratch: ScratchBuildInput,
    verify_final_h_va: u64,
    verify_logits_va: u64,
    num_banks: u32 = abi.HIX2_QWEN4_VERIFY_BANKS,
    is_v6: ?bool = null, // null => mc.quant_format.isHi2V6()
    moe_ep: bool = false,
    tp_world: u32 = 1,
    tp_rank: u32 = 0,
    dev_idx: u32 = 0,
    p2p_state_va: u64 = 0,
    vocab_start: u32 = 0,
    local_vocab_size: u32 = 0, // 0 => mc.vocab_size
    global_vocab_size: u32 = 0, // 0 => mc.vocab_size
    local_intermediate_size: u32 = 0, // 0 => mc.intermediate_size
    global_intermediate_size: u32 = 0, // 0 => mc.intermediate_size
    local_shared_intermediate_size: u32 = 0, // 0 => mc.shared_expert_intermediate_size
    local_linear_num_key_heads: u32 = 0, // 0 => mc.linear_num_key_heads
    local_linear_num_value_heads: u32 = 0, // 0 => mc.linear_num_value_heads
    local_num_attention_heads: u32 = 0, // 0 => mc.num_attention_heads
    local_num_key_value_heads: u32 = 0, // 0 => mc.num_key_value_heads
    gdn_q_row_off: u32 = 0,
    gdn_k_row_off: u32 = 0,
    gdn_v_row_off: u32 = 0,
    gdn_z_row_off: u32 = 0,
    qsa_q_row_off: u32 = 0,
    qsa_kv_row_off: u32 = 0,
    moe_sh_row_off: u32 = 0,
    hc_r_local: u32 = 0,
    hc_h_local: u32 = 0,
    hc_h_off: u32 = 0,
    attn_slice_k: hal.KernelDesc = std.mem.zeroes(hal.KernelDesc),
    gdn_slice_k: hal.KernelDesc = std.mem.zeroes(hal.KernelDesc),
    gdn_slice_prof_k: hal.KernelDesc = std.mem.zeroes(hal.KernelDesc),
    qsa_slice_k: hal.KernelDesc = std.mem.zeroes(hal.KernelDesc),
    qsa_slice_prof_k: hal.KernelDesc = std.mem.zeroes(hal.KernelDesc),
    lm_slice_k: hal.KernelDesc = std.mem.zeroes(hal.KernelDesc),
    lm_slice_prof_k: hal.KernelDesc = std.mem.zeroes(hal.KernelDesc),
    moe_layer_k: hal.KernelDesc = std.mem.zeroes(hal.KernelDesc),
    moe_layer_prof_k: hal.KernelDesc = std.mem.zeroes(hal.KernelDesc),
    split_moe_eligible: bool = true,
};

pub const VerifyStepOut = struct {
    preds: [abi.HIX2_QWEN4_VERIFY_MAX_M]u32,
    status: u32,
    cycles: u64,
};

pub fn buildLayerDescs(
    layers_in: []const LayerBuildInput,
    out_descs: []abi.Hix2Qwen4MegaLayerDesc,
) void {
    std.debug.assert(layers_in.len == out_descs.len);
    for (layers_in, 0..) |lin, i| {
        const ple_vals = if (lin.ple) |p| p else PleLayerInput{
            .ple_idx = 0,
            .key_proj_va = 0,
            .value_proj_va = 0,
            .norm_key_va = 0,
            .norm_query_va = 0,
            .norm_conv_va = 0,
            .conv1d_va = 0,
        };
        const is_qsa = (lin.attn == .qsa);
        const gdn_vals = switch (lin.attn) {
            .gdn => |g| g,
            .qsa => GdnLayerInput{
                .qkv_descs_va = 0,
                .z_descs_va = 0,
                .out_descs_va = 0,
                .in_proj_a_va = 0,
                .in_proj_b_va = 0,
                .conv1d_va = 0,
                .a_log_va = 0,
                .dt_bias_va = 0,
                .norm_va = 0,
            },
        };
        const qsa_vals = switch (lin.attn) {
            .qsa => |q| q,
            .gdn => QsaLayerInput{
                .q_descs_va = 0,
                .k_descs_va = 0,
                .v_descs_va = 0,
                .o_descs_va = 0,
                .q_norm_va = 0,
                .k_norm_va = 0,
                .idx_qk_va = 0,
                .idx_q_ln_va = 0,
                .idx_k_ln_va = 0,
                .kv_pool_va = 0,
            },
        };
        out_descs[i] = .{
            .has_ple = if (lin.ple != null) 1 else 0,
            .ple_idx = ple_vals.ple_idx,
            .attn_type = if (is_qsa) abi.HIX2_QWEN4_ATTN_QSA else abi.HIX2_QWEN4_ATTN_GDN,
            .sub_idx = lin.sub_idx,
            .w13_needs_pair_quant = if (lin.moe.w13_needs_pair_quant) 1 else 0,
            .moe_w13_part_off = lin.moe.w13_part_off,
            .ple_key_proj_va = ple_vals.key_proj_va,
            .ple_value_proj_va = ple_vals.value_proj_va,
            .ple_norm_key_va = ple_vals.norm_key_va,
            .ple_norm_query_va = ple_vals.norm_query_va,
            .ple_norm_conv_va = ple_vals.norm_conv_va,
            .ple_conv1d_va = ple_vals.conv1d_va,
            .attn_hc_norm_va = lin.attn_hc.norm_va,
            .attn_hc_down_va = lin.attn_hc.down_va,
            .attn_hc_up_va = lin.attn_hc.up_va,
            .attn_hc_inj_va = lin.attn_hc.inj_va,
            .mlp_hc_norm_va = lin.mlp_hc.norm_va,
            .mlp_hc_down_va = lin.mlp_hc.down_va,
            .mlp_hc_up_va = lin.mlp_hc.up_va,
            .mlp_hc_inj_va = lin.mlp_hc.inj_va,
            .gdn_qkv_descs_va = gdn_vals.qkv_descs_va,
            .gdn_z_descs_va = gdn_vals.z_descs_va,
            .gdn_out_descs_va = gdn_vals.out_descs_va,
            .gdn_in_proj_a_va = gdn_vals.in_proj_a_va,
            .gdn_in_proj_b_va = gdn_vals.in_proj_b_va,
            .gdn_conv1d_va = gdn_vals.conv1d_va,
            .gdn_a_log_va = gdn_vals.a_log_va,
            .gdn_dt_bias_va = gdn_vals.dt_bias_va,
            .gdn_norm_va = gdn_vals.norm_va,
            .qsa_q_descs_va = qsa_vals.q_descs_va,
            .qsa_k_descs_va = qsa_vals.k_descs_va,
            .qsa_v_descs_va = qsa_vals.v_descs_va,
            .qsa_o_descs_va = qsa_vals.o_descs_va,
            .qsa_q_norm_va = qsa_vals.q_norm_va,
            .qsa_k_norm_va = qsa_vals.k_norm_va,
            .qsa_idx_qk_va = qsa_vals.idx_qk_va,
            .qsa_idx_q_ln_va = qsa_vals.idx_q_ln_va,
            .qsa_idx_k_ln_va = qsa_vals.idx_k_ln_va,
            .qsa_kv_pool_va = qsa_vals.kv_pool_va,
            .qsa_kv_host_pool_va = qsa_vals.kv_host_pool_va,
            .qsa_kv_res_va = qsa_vals.kv_res_va,
            .qsa_kv_slot_block_va = qsa_vals.kv_slot_block_va,
            .qsa_kv_slot_state_va = qsa_vals.kv_slot_state_va,
            .qsa_kv_ctl_va = qsa_vals.kv_ctl_va,
            .qsa_kv_miss_block_va = qsa_vals.kv_miss_block_va,
            .qsa_kv_miss_slot_va = qsa_vals.kv_miss_slot_va,
            .qsa_kv_n_blocks = qsa_vals.kv_n_blocks,
            .qsa_kv_n_slots = qsa_vals.kv_n_slots,
            .moe_gate_va = lin.moe.gate_va,
            .moe_w13_descs_va = lin.moe.w13_descs_va,
            .moe_w2_descs_va = lin.moe.w2_descs_va,
            .moe_sh_gate_w_va = lin.moe.sh_gate_w_va,
            .moe_sh_gate_descs_va = lin.moe.sh_gate_descs_va,
            .moe_sh_up_descs_va = lin.moe.sh_up_descs_va,
            .moe_sh_down_descs_va = lin.moe.sh_down_descs_va,
            .attn_hc_down_i8_va = lin.attn_hc.down_i8_va,
            .attn_hc_down_sc_va = lin.attn_hc.down_sc_va,
            .attn_hc_up_i8_va = lin.attn_hc.up_i8_va,
            .attn_hc_up_sc_va = lin.attn_hc.up_sc_va,
            .mlp_hc_down_i8_va = lin.mlp_hc.down_i8_va,
            .mlp_hc_down_sc_va = lin.mlp_hc.down_sc_va,
            .mlp_hc_up_i8_va = lin.mlp_hc.up_i8_va,
            .mlp_hc_up_sc_va = lin.mlp_hc.up_sc_va,
        };
    }
}

inline fn resolveOr(val: u32, fallback: u32) u32 {
    return if (val != 0) val else fallback;
}

inline fn resolveIsV6(mc: *const model_config.ModelConfig, is_v6_opt: ?bool, moe_ep: bool) u32 {
    const v6 = is_v6_opt orelse mc.quant_format.isHi2V6();
    return (if (v6) abi.HIX2_QWEN4_MEGA_IS_V6_BIT else 0) |
        (if (v6 and moe_ep) abi.HIX2_QWEN4_MEGA_MOE_EP_BIT else 0);
}

pub fn buildMegaState(
    cfg: BuildConfig,
    step_pkt_va: u64,
    layers_va: u64,
    slot_layer_states_va: u64,
    barrier_ctr_va: u64,
    barrier_gen_va: u64,
    ple_ready_sigs_va: u64,
    argmax_val_va: u64,
    argmax_idx_va: u64,
    mega_ctas: u32,
) abi.Hix2Qwen4MegaState {
    const mc = cfg.mc;
    const i_comp: u32 = @max(@as(u32, 1), mc.indexer_compress_ratio);
    const max_sel: u32 = @max(@as(u32, 1), mc.indexer_budget / i_comp);
    const rot_dim: u32 = @intFromFloat(@round(@as(f64, @floatFromInt(mc.head_dim)) * @as(f64, mc.partial_rotary_factor)));
    const q_scale_gdn: f32 = @floatCast(1.0 / @sqrt(@as(f64, @floatFromInt(mc.linear_key_head_dim))));
    const attn_scale_qsa: f32 = @floatCast(1.0 / @sqrt(@as(f64, @floatFromInt(mc.head_dim))));
    const idx_scale_qsa: f32 = @floatCast(1.0 / @sqrt(@as(f64, @floatFromInt(mc.indexer_head_dim))));
    const inv_hc: f32 = 1.0 / @as(f32, @floatFromInt(@max(@as(u32, 1), mc.hc_count)));
    return .{
        .step_pkt_va = step_pkt_va,
        .layers_va = layers_va,
        .slot_layer_states_va = slot_layer_states_va,
        .barrier_ctr_va = barrier_ctr_va,
        .barrier_gen_va = barrier_gen_va,
        .embed_row_i8_va = cfg.embed_row_i8_va,
        .embed_row_scale_va = cfg.embed_row_scale_va,
        .final_hc_norm_va = cfg.final_hc_norm_va,
        .final_hc_down_va = cfg.final_hc_down_va,
        .final_hc_up_va = cfg.final_hc_up_va,
        .lm_head_descs_va = cfg.lm_head_descs_va,
        .ple_stage_buf_vas = cfg.ple_stage_buf_vas,
        .ple_ready_sigs_va = ple_ready_sigs_va,
        .ple_e_stride_bytes = cfg.ple_e_stride_bytes,
        .x_va = cfg.scratch.x_va,
        .s_va = cfg.scratch.s_va,
        .s_hat_va = cfg.scratch.s_hat_va,
        .hc_u_va = cfg.scratch.hc_u_va,
        .hc_inj_va = cfg.scratch.hc_inj_va,
        .blk_in_va = cfg.scratch.blk_in_va,
        .sub_out_va = cfg.scratch.sub_out_va,
        .ple_e_va = cfg.scratch.ple_e_va,
        .ple_key_va = cfg.scratch.ple_key_va,
        .ple_val_va = cfg.scratch.ple_val_va,
        .ple_gated_va = cfg.scratch.ple_gated_va,
        .ple_conv_in_va = cfg.scratch.ple_conv_in_va,
        .gdn_qkv_va = cfg.scratch.gdn_qkv_va,
        .gdn_z_va = cfg.scratch.gdn_z_va,
        .gdn_a_va = cfg.scratch.gdn_a_va,
        .gdn_b_va = cfg.scratch.gdn_b_va,
        .gdn_y_raw_va = cfg.scratch.gdn_y_raw_va,
        .gdn_out_va = cfg.scratch.gdn_out_va,
        .qsa_q_gate_va = cfg.scratch.qsa_q_gate_va,
        .qsa_k_va = cfg.scratch.qsa_k_va,
        .qsa_v_va = cfg.scratch.qsa_v_va,
        .qsa_q_va = cfg.scratch.qsa_q_va,
        .qsa_gate_va = cfg.scratch.qsa_gate_va,
        .qsa_idx_qk_va = cfg.scratch.qsa_idx_qk_va,
        .qsa_idx_q_va = cfg.scratch.qsa_idx_q_va,
        .qsa_scores_va = cfg.scratch.qsa_scores_va,
        .qsa_sel_blocks_va = cfg.scratch.qsa_sel_blocks_va,
        .qsa_sel_counts_va = cfg.scratch.qsa_sel_counts_va,
        .qsa_split_ml_va = cfg.scratch.qsa_split_ml_va,
        .qsa_split_acc_va = cfg.scratch.qsa_split_acc_va,
        .qsa_attn_out_va = cfg.scratch.qsa_attn_out_va,
        .router_ids_va = cfg.scratch.router_ids_va,
        .router_wts_va = cfg.scratch.router_wts_va,
        .x_i8_va = cfg.scratch.x_i8_va,
        .x_sc_va = cfg.scratch.x_sc_va,
        .aux_x_i8_0_va = cfg.scratch.aux_x_i8_0_va,
        .aux_x_i8_1_va = cfg.scratch.aux_x_i8_1_va,
        .aux_x_sc_0_va = cfg.scratch.aux_x_sc_0_va,
        .aux_x_sc_1_va = cfg.scratch.aux_x_sc_1_va,
        .sh_x_i8_va = cfg.scratch.sh_x_i8_va,
        .sh_x_sc_va = cfg.scratch.sh_x_sc_va,
        .gu_va = cfg.scratch.gu_va,
        .r_out_va = cfg.scratch.r_out_va,
        .sh_gu_va = cfg.scratch.sh_gu_va,
        .sh_out_va = cfg.scratch.sh_out_va,
        .final_h_va = cfg.scratch.final_h_va,
        .logits_va = cfg.scratch.logits_va,
        .argmax_val_va = argmax_val_va,
        .argmax_idx_va = argmax_idx_va,
        .hidden_size = mc.hidden_size,
        .hc_count = mc.hc_count,
        .hc_lowrank = mc.hc_lowrank,
        .num_layers = mc.num_hidden_layers,
        .num_ple_layers = cfg.num_ple_layers,
        .ple_embed_dim = mc.ple_embed_dim,
        .ple_conv_kernel_size = mc.ple_conv_kernel_size,
        .ple_dilation = @max(@as(u32, 1), mc.ngram_size),
        .linear_num_key_heads = resolveOr(cfg.local_linear_num_key_heads, mc.linear_num_key_heads),
        .linear_key_head_dim = mc.linear_key_head_dim,
        .linear_num_value_heads = resolveOr(cfg.local_linear_num_value_heads, mc.linear_num_value_heads),
        .linear_value_head_dim = mc.linear_value_head_dim,
        .linear_conv_kernel_dim = mc.linear_conv_kernel_dim,
        .output_gate_type = @backingInt(mc.output_gate_type),
        .num_attention_heads = resolveOr(cfg.local_num_attention_heads, mc.num_attention_heads),
        .num_key_value_heads = resolveOr(cfg.local_num_key_value_heads, mc.num_key_value_heads),
        .head_dim = mc.head_dim,
        .rotary_dim = rot_dim,
        .indexer_n_heads = mc.indexer_n_heads,
        .indexer_head_dim = mc.indexer_head_dim,
        .indexer_compress_ratio = i_comp,
        .indexer_budget = mc.indexer_budget,
        .max_sel_blocks = max_sel,
        .max_seq_len = cfg.max_seq_len,
        .block_size = 16,
        .n_routed_experts = mc.n_routed_experts,
        .top_k = mc.num_experts_per_tok,
        .intermediate_size = resolveOr(cfg.local_intermediate_size, mc.intermediate_size),
        .shared_expert_intermediate_size = resolveOr(cfg.local_shared_intermediate_size, mc.shared_expert_intermediate_size),
        .norm_topk_prob = if (mc.norm_topk_prob) 1 else 0,
        .vocab_size = resolveOr(cfg.local_vocab_size, mc.vocab_size),
        .max_active_seqs = cfg.max_active_seqs,
        .mega_ctas = mega_ctas,
        .use_async_ple = if (cfg.use_async_ple) 1 else 0,
        .rms_eps = mc.rms_norm_eps,
        .rope_theta = mc.rope_theta,
        .gdn_q_scale = q_scale_gdn,
        .qsa_attn_scale = attn_scale_qsa,
        .qsa_idx_scale = idx_scale_qsa,
        .inv_hc = inv_hc,
        .profile_va = cfg.profile_va,
        .p2p_state_va = cfg.p2p_state_va,
        .is_v6 = resolveIsV6(mc, cfg.is_v6, cfg.moe_ep and cfg.tp_world > 1),
        .tp_world = @max(@as(u32, 1), cfg.tp_world),
        .tp_rank = cfg.tp_rank,
        .vocab_start = cfg.vocab_start,
        .global_vocab_size = resolveOr(cfg.global_vocab_size, mc.vocab_size),
        .global_intermediate_size = resolveOr(cfg.global_intermediate_size, mc.intermediate_size),
        .gdn_q_row_off = cfg.gdn_q_row_off,
        .gdn_k_row_off = cfg.gdn_k_row_off,
        .gdn_v_row_off = cfg.gdn_v_row_off,
        .gdn_z_row_off = cfg.gdn_z_row_off,
        .qsa_q_row_off = cfg.qsa_q_row_off,
        .qsa_kv_row_off = cfg.qsa_kv_row_off,
        .moe_sh_row_off = cfg.moe_sh_row_off,
        .hc_r_local = resolveOr(cfg.hc_r_local, mc.hc_lowrank),
        .hc_u_shard_va = cfg.scratch.hc_u_shard_va,
        .hc_out_shard_va = cfg.scratch.hc_out_shard_va,
        .hc_h_local = resolveOr(cfg.hc_h_local, mc.hidden_size),
        .hc_h_off = cfg.hc_h_off,
    };
}

pub const Qwen4MegaWorker = struct {
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    dev_idx: u32 = 0,
    q: hal.QueueHandle,
    worker_sig: hal.Signal,
    mega_k: hal.KernelDesc,
    mega_ctas: u32,
    pkt_buf: hal.GpuBuf,
    mega_arena: arena_mod.VramArena,
    barrier_ctr_slice: arena_mod.VramSlice,
    barrier_gen_slice: arena_mod.VramSlice,
    state_slice: arena_mod.VramSlice,
    worker_active: bool = false,
    profile_enabled: bool = false,
    next_seq: u64 = 1,
    steps_executed: u64 = 0,
    session_steps_executed: u64 = 0,

    pub fn init(
        allocator: std.mem.Allocator,
        device: hal.DeviceHAL,
        q: hal.QueueHandle,
        mem_kind: hal.MemKind,
        mega_k: hal.KernelDesc,
        cfg: BuildConfig,
    ) !Qwen4MegaWorker {
        const gpu_info = device.gpuInfo(cfg.dev_idx);
        const mega_ctas = selectMegaCtas(gpu_info, mega_k);
        _ = try checkMegaResidency(gpu_info, mega_ctas, 256, 0, mega_k);
        const num_layers: usize = cfg.layers.len;
        const n_slot_states: usize = cfg.slot_layer_states.len;
        std.debug.assert(n_slot_states == @as(usize, cfg.max_active_seqs) * num_layers);

        const pkt_buf = try device.allocMem(cfg.dev_idx, 4096, .host_pinned);
        errdefer device.freeMem(pkt_buf);
        const pkt_ptr = pkt_buf.host_ptr orelse return error.InvalidGpu;
        std.debug.assert((@intFromPtr(pkt_ptr) & 63) == 0);
        @memset(pkt_ptr[0..@sizeOf(abi.Hix2Qwen4StepPacket)], 0);
        const profile_enabled = blk: {
            if (std.c.getenv("HIX2_QWEN4_MEGA_PROFILE")) |raw| {
                break :blk std.mem.eql(u8, std.mem.sliceTo(raw, 0), "1");
            }
            break :blk false;
        };
        if (profile_enabled) {
            @memset(pkt_ptr[256..512], 0);
        }

        const worker_sig = try device.allocSignal(cfg.dev_idx);
        errdefer device.freeSignal(cfg.dev_idx, worker_sig);

        const layers_bytes = std.mem.alignForward(usize, @max(num_layers * @sizeOf(abi.Hix2Qwen4MegaLayerDesc), 64), 256);
        const slot_states_bytes = std.mem.alignForward(usize, @max(n_slot_states * @sizeOf(abi.Hix2Qwen4MegaSlotLayerState), 64), 256);
        const ple_sigs_bytes = std.mem.alignForward(usize, @max(cfg.ple_ready_sig_vas.len * @sizeOf(u64), 64), 256);
        const argmax_val_bytes = std.mem.alignForward(usize, @as(usize, mega_ctas) * @sizeOf(f32), 256);
        const argmax_idx_bytes = std.mem.alignForward(usize, @as(usize, mega_ctas) * @sizeOf(u32), 256);
        const state_bytes = std.mem.alignForward(usize, @sizeOf(abi.Hix2Qwen4MegaState), 256);
        const total_arena_bytes = layers_bytes + slot_states_bytes + ple_sigs_bytes + argmax_val_bytes + argmax_idx_bytes + state_bytes + 8192;

        var mega_arena = try arena_mod.VramArena.init(device, cfg.dev_idx, total_arena_bytes, mem_kind);
        errdefer mega_arena.deinit(device);

        const layers_host = try allocator.alloc(abi.Hix2Qwen4MegaLayerDesc, num_layers);
        defer allocator.free(layers_host);
        buildLayerDescs(cfg.layers, layers_host);
        const layers_slice = try mega_arena.allocUpload(device, std.mem.sliceAsBytes(layers_host), 256);

        const slot_states_host = try allocator.alloc(abi.Hix2Qwen4MegaSlotLayerState, n_slot_states);
        defer allocator.free(slot_states_host);
        for (cfg.slot_layer_states, 0..) |sl_in, i| {
            slot_states_host[i] = .{
                .ple_conv_state_va = sl_in.ple_conv_state_va,
                .gdn_conv_state_va = sl_in.gdn_conv_state_va,
                .gdn_rec_state_va = sl_in.gdn_rec_state_va,
                .qsa_block_table_va = sl_in.qsa_block_table_va,
                .qsa_idx_k_ring_va = sl_in.qsa_idx_k_ring_va,
                .qsa_idx_k_comp_va = sl_in.qsa_idx_k_comp_va,
            };
        }
        const slot_states_slice = try mega_arena.allocUpload(device, std.mem.sliceAsBytes(slot_states_host), 256);

        const ple_sigs_slice = if (cfg.ple_ready_sig_vas.len > 0)
            try mega_arena.allocUpload(device, std.mem.sliceAsBytes(cfg.ple_ready_sig_vas), 256)
        else blk: {
            const s = try mega_arena.alloc(64, 256);
            try mega_arena.zeroSlice(allocator, device, s);
            break :blk s;
        };

        const barrier_ctr_slice = try mega_arena.alloc(2048, 256);
        const barrier_gen_slice = try mega_arena.alloc(3072, 256);
        try mega_arena.zeroSlice(allocator, device, barrier_ctr_slice);
        try mega_arena.zeroSlice(allocator, device, barrier_gen_slice);

        const argmax_val_slice = try mega_arena.alloc(@as(usize, mega_ctas) * @sizeOf(f32), 256);
        const argmax_idx_slice = try mega_arena.alloc(@as(usize, mega_ctas) * @sizeOf(u32), 256);

        var cfg_mut = cfg;
        cfg_mut.profile_va = if (profile_enabled) pkt_buf.va + 256 else 0;
        const state_struct = buildMegaState(
            cfg_mut,
            pkt_buf.va,
            layers_slice.va,
            slot_states_slice.va,
            barrier_ctr_slice.va,
            barrier_gen_slice.va,
            ple_sigs_slice.va,
            argmax_val_slice.va,
            argmax_idx_slice.va,
            mega_ctas,
        );
        const state_slice = try mega_arena.allocUpload(device, std.mem.asBytes(&state_struct), 256);

        return .{
            .allocator = allocator,
            .device = device,
            .dev_idx = cfg.dev_idx,
            .q = q,
            .worker_sig = worker_sig,
            .mega_k = mega_k,
            .mega_ctas = mega_ctas,
            .pkt_buf = pkt_buf,
            .mega_arena = mega_arena,
            .barrier_ctr_slice = barrier_ctr_slice,
            .barrier_gen_slice = barrier_gen_slice,
            .state_slice = state_slice,
            .profile_enabled = profile_enabled,
        };
    }

    pub fn startWorker(self: *Qwen4MegaWorker) !void {
        if (self.worker_active) return;
        @memset(self.pkt_buf.host_ptr.?[0..@sizeOf(abi.Hix2Qwen4StepPacket)], 0);
        if (self.profile_enabled) {
            @memset(self.pkt_buf.host_ptr.?[256..512], 0);
        }
        self.session_steps_executed = 0;
        try self.mega_arena.zeroSlice(self.allocator, self.device, self.barrier_ctr_slice);
        try self.mega_arena.zeroSlice(self.allocator, self.device, self.barrier_gen_slice);
        self.next_seq = 1;
        _ = try checkMegaResidency(self.device.gpuInfo(self.dev_idx), self.mega_ctas, 256, 0, self.mega_k);
        const launch_args = abi.Hix2Qwen4MegaLaunchArgs{ .state_va = self.state_slice.va };
        try self.device.submitKernel(
            self.q,
            self.mega_k,
            .{ self.mega_ctas, 1, 1 },
            .{ 256, 1, 1 },
            0,
            std.mem.asBytes(&launch_args),
            &self.worker_sig,
        );
        self.worker_active = true;
    }

    pub fn submitStep(
        self: *Qwen4MegaWorker,
        token_id: u32,
        pos: u32,
        ple_buf_idx: u32,
        slot_idx: u32,
        use_sparse: bool,
        softcap: f32,
        rope_delta: i32,
        kv_mode: u32,
        temperature: f32,
        top_p: f32,
        top_k: u32,
        rand_u01: f32,
    ) !u64 {
        if (!self.worker_active) return error.WorkerNotStarted;
        const pkt: *volatile abi.Hix2Qwen4StepPacket = @ptrCast(@alignCast(self.pkt_buf.host_ptr.?));
        pkt.token_id = token_id;
        pkt.pos = pos;
        pkt.ple_buf_idx = ple_buf_idx;
        pkt.slot_idx = slot_idx;
        pkt.use_sparse = if (use_sparse) 1 else 0;
        pkt.softcap = softcap;
        pkt.rope_delta = rope_delta;
        pkt.kv_mode = kv_mode;
        pkt.temperature = temperature;
        pkt.top_p = top_p;
        pkt.top_k = top_k;
        pkt.rand_u01 = rand_u01;
        @atomicStore(u32, @as(*u32, @ptrCast(@volatileCast(&pkt.cmd))), abi.HIX2_QWEN4_STEP_CMD_RUN, .release);

        const seq = self.next_seq;
        self.next_seq += 1;
        @atomicStore(u64, @as(*u64, @ptrCast(@volatileCast(&pkt.seq))), seq, .release);
        return seq;
    }

    pub fn readBarrierAbort(self: *const Qwen4MegaWorker) bool {
        var buf: [abi.HIX2_MEGA_SYNC_BYTES]u8 = @splat(0);
        if (self.barrier_gen_slice.size < buf.len) return false;
        self.mega_arena.copyOut(self.device, &buf, .{
            .va = self.barrier_gen_slice.va,
            .offset = self.barrier_gen_slice.offset,
            .size = buf.len,
        }) catch return false;
        return std.mem.readInt(u32, buf[abi.HIX2_MEGA_ABORT_BYTE_OFF..][0..4], .little) != 0;
    }

    pub fn checkStepPacketStatus(status: u32, barrier_aborted: bool) !void {
        if (status == abi.HIX2_QWEN4_STEP_STATUS_ABORT or barrier_aborted) return error.BarrierAborted;
        if (status != abi.HIX2_QWEN4_STEP_STATUS_OK) return error.KernelFailed;
    }

    pub fn waitStep(self: *Qwen4MegaWorker, seq: u64) !StepOut {
        const pkt: *const volatile abi.Hix2Qwen4StepPacket = @ptrCast(@alignCast(self.pkt_buf.host_ptr.?));
        const t0 = nowNs();
        var spin_i: u32 = 0;
        while (true) {
            const cur = @atomicLoad(u64, @as(*const u64, @ptrCast(@volatileCast(&pkt.complete_seq))), .acquire);
            if (cur >= seq) break;
            if ((spin_i & 255) == 0 and (nowNs() - t0) > 10_000_000_000) {
                if (self.readBarrierAbort()) return error.BarrierAborted;
                return error.Timeout;
            }
            spin_i +%= 1;
            std.atomic.spinLoopHint();
        }
        asm volatile ("lfence" ::: .{ .memory = true });
        if (pkt.status != abi.HIX2_QWEN4_STEP_STATUS_OK) {
            try checkStepPacketStatus(pkt.status, self.readBarrierAbort());
        }
        self.steps_executed += 1;
        self.session_steps_executed += 1;
        return .{
            .token_id = pkt.out_token_id,
            .status = pkt.status,
            .cycles = pkt.step_cycles,
        };
    }

    pub fn stopWorker(self: *Qwen4MegaWorker) void {
        if (!self.worker_active) return;
        const pkt: *volatile abi.Hix2Qwen4StepPacket = @ptrCast(@alignCast(self.pkt_buf.host_ptr.?));
        @atomicStore(u32, @as(*u32, @ptrCast(@volatileCast(&pkt.cmd))), abi.HIX2_QWEN4_STEP_CMD_SHUTDOWN, .release);
        const seq = self.next_seq;
        self.next_seq += 1;
        @atomicStore(u64, @as(*u64, @ptrCast(@volatileCast(&pkt.seq))), seq, .release);
        self.device.waitSignal(self.q, &self.worker_sig, 5_000_000_000) catch {};
        self.worker_active = false;
        if (self.profile_enabled and self.session_steps_executed > 0) {
            asm volatile ("lfence" ::: .{ .memory = true });
            const names = [_][]const u8{
                "embed",     "ple",         "attn_hc_in", "gdn_g1_g2",
                "gdn_g3_g4", "gdn_g4b_g5",  "qsa_q1_q2",  "qsa_q3_q4",
                "qsa_q5",    "attn_hc_out", "mlp_hc_in",  "moe_m1",
                "moe_m2",    "moe_m3_m4",   "moe_m5",     "moe_m6_m7",
                "final_hc",  "lm_head",     "argmax",
            };
            const base: [*]const u64 = @ptrCast(@alignCast(self.pkt_buf.host_ptr.? + 256));
            const steps_f: f64 = @floatFromInt(self.session_steps_executed);
            var sum_ticks: u64 = 0;
            for (0..names.len) |i| sum_ticks += base[i];
            std.debug.print(
                "[MEGA-PROFILE] ctas={d} steps={d} total_ticks_per_step={d:.0} (~{d:.3} ms @100MHz):\n",
                .{ self.mega_ctas, self.session_steps_executed, @as(f64, @floatFromInt(sum_ticks)) / steps_f, @as(f64, @floatFromInt(sum_ticks)) / (steps_f * 100_000.0) },
            );
            for (names, 0..) |nm, i| {
                const ms = @as(f64, @floatFromInt(base[i])) / (steps_f * 100_000.0);
                const pct = if (sum_ticks > 0) (@as(f64, @floatFromInt(base[i])) * 100.0) / @as(f64, @floatFromInt(sum_ticks)) else 0.0;
                std.debug.print("  [{d:2}] {s:12}: {d:6.3} ms/step ({d:5.1}%)\n", .{ i, nm, ms, pct });
            }
        }
    }

    pub fn deinit(self: *Qwen4MegaWorker, gpu_idle: bool) void {
        self.stopWorker();
        if (gpu_idle) {
            self.device.freeMem(self.pkt_buf);
            self.mega_arena.deinit(self.device);
            self.device.freeSignal(self.dev_idx, self.worker_sig);
        }
    }
};

pub fn buildVerifyState(
    cfg: VerifyBuildConfig,
    step_pkt_va: u64,
    layers_va: u64,
    bank_slot_layer_states_va: [abi.HIX2_QWEN4_VERIFY_BANKS]u64,
    barrier_ctr_va: u64,
    barrier_gen_va: u64,
    ple_ready_sigs_va: u64,
    argmax_val_va: u64,
    argmax_idx_va: u64,
    moe_uniq_eids_va: u64,
    moe_uniq_masks_va: u64,
    moe_uniq_pairs_va: u64,
    moe_uniq_cnt_va: u64,
    mega_ctas: u32,
) abi.Hix2Qwen4VerifyState {
    const mc = cfg.mc;
    const i_comp: u32 = @max(@as(u32, 1), mc.indexer_compress_ratio);
    const max_sel: u32 = @max(@as(u32, 1), mc.indexer_budget / i_comp);
    const rot_dim: u32 = @intFromFloat(@round(@as(f64, @floatFromInt(mc.head_dim)) * @as(f64, mc.partial_rotary_factor)));
    const q_scale_gdn: f32 = @floatCast(1.0 / @sqrt(@as(f64, @floatFromInt(mc.linear_key_head_dim))));
    const attn_scale_qsa: f32 = @floatCast(1.0 / @sqrt(@as(f64, @floatFromInt(mc.head_dim))));
    const idx_scale_qsa: f32 = @floatCast(1.0 / @sqrt(@as(f64, @floatFromInt(mc.indexer_head_dim))));
    const inv_hc: f32 = 1.0 / @as(f32, @floatFromInt(@max(@as(u32, 1), mc.hc_count)));
    const qsa_score_stride: u32 = cfg.max_seq_len / i_comp + 1;
    return .{
        .step_pkt_va = step_pkt_va,
        .layers_va = layers_va,
        .slot_layer_states_va = bank_slot_layer_states_va,
        .barrier_ctr_va = barrier_ctr_va,
        .barrier_gen_va = barrier_gen_va,
        .embed_row_i8_va = cfg.embed_row_i8_va,
        .embed_row_scale_va = cfg.embed_row_scale_va,
        .final_hc_norm_va = cfg.final_hc_norm_va,
        .final_hc_down_va = cfg.final_hc_down_va,
        .final_hc_up_va = cfg.final_hc_up_va,
        .lm_head_descs_va = cfg.lm_head_descs_va,
        .ple_stage_buf_vas = cfg.ple_stage_buf_vas,
        .ple_ready_sigs_va = ple_ready_sigs_va,
        .ple_e_stride_bytes = cfg.ple_e_stride_bytes,
        .x_va = cfg.scratch.x_va,
        .s_va = cfg.scratch.s_va,
        .s_hat_va = cfg.scratch.s_hat_va,
        .hc_u_va = cfg.scratch.hc_u_va,
        .hc_inj_va = cfg.scratch.hc_inj_va,
        .blk_in_va = cfg.scratch.blk_in_va,
        .sub_out_va = cfg.scratch.sub_out_va,
        .ple_e_va = cfg.scratch.ple_e_va,
        .ple_key_va = cfg.scratch.ple_key_va,
        .ple_val_va = cfg.scratch.ple_val_va,
        .ple_gated_va = cfg.scratch.ple_gated_va,
        .ple_conv_in_va = cfg.scratch.ple_conv_in_va,
        .gdn_qkv_va = cfg.scratch.gdn_qkv_va,
        .gdn_z_va = cfg.scratch.gdn_z_va,
        .gdn_a_va = cfg.scratch.gdn_a_va,
        .gdn_b_va = cfg.scratch.gdn_b_va,
        .gdn_y_raw_va = cfg.scratch.gdn_y_raw_va,
        .gdn_out_va = cfg.scratch.gdn_out_va,
        .qsa_q_gate_va = cfg.scratch.qsa_q_gate_va,
        .qsa_k_va = cfg.scratch.qsa_k_va,
        .qsa_v_va = cfg.scratch.qsa_v_va,
        .qsa_q_va = cfg.scratch.qsa_q_va,
        .qsa_gate_va = cfg.scratch.qsa_gate_va,
        .qsa_idx_qk_va = cfg.scratch.qsa_idx_qk_va,
        .qsa_idx_q_va = cfg.scratch.qsa_idx_q_va,
        .qsa_scores_va = cfg.scratch.qsa_scores_va,
        .qsa_sel_blocks_va = cfg.scratch.qsa_sel_blocks_va,
        .qsa_sel_counts_va = cfg.scratch.qsa_sel_counts_va,
        .qsa_split_ml_va = cfg.scratch.qsa_split_ml_va,
        .qsa_split_acc_va = cfg.scratch.qsa_split_acc_va,
        .qsa_attn_out_va = cfg.scratch.qsa_attn_out_va,
        .router_ids_va = cfg.scratch.router_ids_va,
        .router_wts_va = cfg.scratch.router_wts_va,
        .x_i8_va = cfg.scratch.x_i8_va,
        .x_sc_va = cfg.scratch.x_sc_va,
        .aux_x_i8_0_va = cfg.scratch.aux_x_i8_0_va,
        .aux_x_i8_1_va = cfg.scratch.aux_x_i8_1_va,
        .aux_x_sc_0_va = cfg.scratch.aux_x_sc_0_va,
        .aux_x_sc_1_va = cfg.scratch.aux_x_sc_1_va,
        .sh_x_i8_va = cfg.scratch.sh_x_i8_va,
        .sh_x_sc_va = cfg.scratch.sh_x_sc_va,
        .gu_va = cfg.scratch.gu_va,
        .r_out_va = cfg.scratch.r_out_va,
        .sh_gu_va = cfg.scratch.sh_gu_va,
        .sh_out_va = cfg.scratch.sh_out_va,
        .final_h_va = cfg.verify_final_h_va,
        .verify_logits_va = cfg.verify_logits_va,
        .argmax_val_va = argmax_val_va,
        .argmax_idx_va = argmax_idx_va,
        .moe_uniq_eids_va = moe_uniq_eids_va,
        .moe_uniq_masks_va = moe_uniq_masks_va,
        .moe_uniq_pairs_va = moe_uniq_pairs_va,
        .moe_uniq_cnt_va = moe_uniq_cnt_va,
        .hidden_size = mc.hidden_size,
        .hc_count = mc.hc_count,
        .hc_lowrank = mc.hc_lowrank,
        .num_layers = mc.num_hidden_layers,
        .num_ple_layers = cfg.num_ple_layers,
        .ple_embed_dim = mc.ple_embed_dim,
        .ple_conv_kernel_size = mc.ple_conv_kernel_size,
        .ple_dilation = @max(@as(u32, 1), mc.ngram_size),
        .linear_num_key_heads = resolveOr(cfg.local_linear_num_key_heads, mc.linear_num_key_heads),
        .linear_key_head_dim = mc.linear_key_head_dim,
        .linear_num_value_heads = resolveOr(cfg.local_linear_num_value_heads, mc.linear_num_value_heads),
        .linear_value_head_dim = mc.linear_value_head_dim,
        .linear_conv_kernel_dim = mc.linear_conv_kernel_dim,
        .output_gate_type = @backingInt(mc.output_gate_type),
        .num_attention_heads = resolveOr(cfg.local_num_attention_heads, mc.num_attention_heads),
        .num_key_value_heads = resolveOr(cfg.local_num_key_value_heads, mc.num_key_value_heads),
        .head_dim = mc.head_dim,
        .rotary_dim = rot_dim,
        .indexer_n_heads = mc.indexer_n_heads,
        .indexer_head_dim = mc.indexer_head_dim,
        .indexer_compress_ratio = i_comp,
        .indexer_budget = mc.indexer_budget,
        .max_sel_blocks = max_sel,
        .max_seq_len = cfg.max_seq_len,
        .qsa_score_stride = qsa_score_stride,
        .block_size = 16,
        .n_routed_experts = mc.n_routed_experts,
        .top_k = mc.num_experts_per_tok,
        .intermediate_size = resolveOr(cfg.local_intermediate_size, mc.intermediate_size),
        .shared_expert_intermediate_size = resolveOr(cfg.local_shared_intermediate_size, mc.shared_expert_intermediate_size),
        .norm_topk_prob = if (mc.norm_topk_prob) 1 else 0,
        .vocab_size = resolveOr(cfg.local_vocab_size, mc.vocab_size),
        .max_active_seqs = cfg.max_active_seqs,
        .mega_ctas = mega_ctas,
        .use_async_ple = if (cfg.use_async_ple) 1 else 0,
        .rms_eps = mc.rms_norm_eps,
        .rope_theta = mc.rope_theta,
        .gdn_q_scale = q_scale_gdn,
        .qsa_attn_scale = attn_scale_qsa,
        .qsa_idx_scale = idx_scale_qsa,
        .inv_hc = inv_hc,
        .num_banks = cfg.num_banks,
        .p2p_state_va = cfg.p2p_state_va,
        .is_v6 = resolveIsV6(mc, cfg.is_v6, cfg.moe_ep and cfg.tp_world > 1),
        .tp_world = @max(@as(u32, 1), cfg.tp_world),
        .tp_rank = cfg.tp_rank,
        .vocab_start = cfg.vocab_start,
        .global_vocab_size = resolveOr(cfg.global_vocab_size, mc.vocab_size),
        .global_intermediate_size = resolveOr(cfg.global_intermediate_size, mc.intermediate_size),
        .gdn_q_row_off = cfg.gdn_q_row_off,
        .gdn_k_row_off = cfg.gdn_k_row_off,
        .gdn_v_row_off = cfg.gdn_v_row_off,
        .gdn_z_row_off = cfg.gdn_z_row_off,
        .qsa_q_row_off = cfg.qsa_q_row_off,
        .qsa_kv_row_off = cfg.qsa_kv_row_off,
        .moe_sh_row_off = cfg.moe_sh_row_off,
        .hc_r_local = resolveOr(cfg.hc_r_local, mc.hc_lowrank),
        .hc_u_shard_va = cfg.scratch.hc_u_shard_va,
        .hc_out_shard_va = cfg.scratch.hc_out_shard_va,
        .hc_h_local = resolveOr(cfg.hc_h_local, mc.hidden_size),
        .hc_h_off = cfg.hc_h_off,
    };
}

pub const Qwen4VerifyMegaWorker = struct {
    allocator: std.mem.Allocator,
    device: hal.DeviceHAL,
    dev_idx: u32 = 0,
    q: hal.QueueHandle,
    worker_sig: hal.Signal,
    verify_k: hal.KernelDesc,
    mega_ctas: u32,
    gdn_ctas: u32 = 0,
    qsa_ctas: u32 = 0,
    lm_ctas: u32 = 0,
    moe_ctas: u32 = 0,
    split_graph: ?hal.AqlGraph = null,
    pkt_buf: hal.GpuBuf,
    mega_arena: arena_mod.VramArena,
    barrier_ctr_slice: arena_mod.VramSlice,
    barrier_gen_slice: arena_mod.VramSlice,
    state_slice: arena_mod.VramSlice,
    worker_active: bool = false,
    profile_enabled: bool = false,
    specialized: bool = false,
    next_seq: u64 = 1,
    steps_executed: u64 = 0,
    session_steps_executed: u64 = 0,

    pub fn init(
        allocator: std.mem.Allocator,
        device: hal.DeviceHAL,
        q: hal.QueueHandle,
        mem_kind: hal.MemKind,
        verify_k: hal.KernelDesc,
        cfg: VerifyBuildConfig,
    ) !Qwen4VerifyMegaWorker {
        const gpu_info = device.gpuInfo(cfg.dev_idx);
        const profile_enabled = (std.c.getenv("HIX2_MTP_PROF") != null);
        const attn_slice_k = cfg.attn_slice_k;
        const gdn_slice_k = if (profile_enabled and cfg.gdn_slice_prof_k.symbol_ptr != 0) cfg.gdn_slice_prof_k else cfg.gdn_slice_k;
        const qsa_slice_k = if (profile_enabled and cfg.qsa_slice_prof_k.symbol_ptr != 0) cfg.qsa_slice_prof_k else cfg.qsa_slice_k;
        const lm_slice_k = if (profile_enabled and cfg.lm_slice_prof_k.symbol_ptr != 0) cfg.lm_slice_prof_k else cfg.lm_slice_k;
        const moe_layer_k = if (profile_enabled and cfg.moe_layer_prof_k.symbol_ptr != 0) cfg.moe_layer_prof_k else cfg.moe_layer_k;
        const is_v6_flag = resolveIsV6(cfg.mc, cfg.is_v6, cfg.moe_ep and cfg.tp_world > 1) != 0;
        const has_specialized_slices = gdn_slice_k.symbol_ptr != 0 and qsa_slice_k.symbol_ptr != 0 and lm_slice_k.symbol_ptr != 0;
        const specialized_layout_ok = cfg.layers.len > 0 and cfg.layers[0].attn == .gdn and blk: {
            for (cfg.layers) |lin| {
                if (lin.attn == .qsa and lin.ple != null) break :blk false;
            }
            break :blk true;
        };
        const use_specialized = has_specialized_slices and specialized_layout_ok;
        const split_verify = is_v6_flag and cfg.split_moe_eligible and
            (use_specialized or attn_slice_k.symbol_ptr != 0) and moe_layer_k.symbol_ptr != 0 and
            std.c.getenv("HIX2_QWEN4_VERIFY_NO_SPLIT_MOE") == null and
            std.c.getenv("HIX2_QWEN4_NO_GRAPHS") == null;
        const specialized = split_verify and use_specialized;
        const gdn_ctas: u32 = if (specialized) selectSliceCtas(gpu_info, gdn_slice_k) else 0;
        const qsa_ctas: u32 = if (specialized) selectSliceCtas(gpu_info, qsa_slice_k) else 0;
        const lm_ctas: u32 = if (specialized) selectSliceCtas(gpu_info, lm_slice_k) else 0;
        const mega_ctas = if (specialized)
            @max(gdn_ctas, @max(qsa_ctas, lm_ctas))
        else if (split_verify)
            selectMegaCtas(gpu_info, attn_slice_k)
        else
            selectMegaCtas(gpu_info, verify_k);
        if (specialized) {
            _ = try checkMegaResidency(gpu_info, gdn_ctas, 256, 0, gdn_slice_k);
            _ = try checkMegaResidency(gpu_info, qsa_ctas, 256, 0, qsa_slice_k);
            _ = try checkMegaResidency(gpu_info, lm_ctas, 256, 0, lm_slice_k);
        } else if (split_verify) {
            _ = try checkMegaResidency(gpu_info, mega_ctas, 256, 0, attn_slice_k);
        } else {
            _ = try checkMegaResidency(gpu_info, mega_ctas, 256, 0, verify_k);
        }
        const num_layers: usize = cfg.layers.len;
        const n_slot_states: usize = @as(usize, cfg.max_active_seqs) * num_layers;
        for (cfg.bank_slot_layer_states) |b_states| {
            std.debug.assert(b_states.len == n_slot_states);
        }

        const pkt_buf = try device.allocMem(cfg.dev_idx, 4096, .host_pinned);
        errdefer device.freeMem(pkt_buf);
        const pkt_ptr = pkt_buf.host_ptr orelse return error.InvalidGpu;
        std.debug.assert((@intFromPtr(pkt_ptr) & 63) == 0);
        @memset(pkt_ptr[0..512], 0);

        const worker_sig = try device.allocSignal(cfg.dev_idx);
        errdefer device.freeSignal(cfg.dev_idx, worker_sig);

        const layers_bytes = std.mem.alignForward(usize, @max(num_layers * @sizeOf(abi.Hix2Qwen4MegaLayerDesc), 64), 256);
        const slot_states_bytes = std.mem.alignForward(usize, @max(n_slot_states * @sizeOf(abi.Hix2Qwen4MegaSlotLayerState), 64), 256);
        const ple_sigs_bytes = std.mem.alignForward(usize, @max(cfg.ple_ready_sig_vas.len * @sizeOf(u64), 64), 256);
        const argmax_val_bytes = std.mem.alignForward(usize, abi.HIX2_QWEN4_VERIFY_MAX_M * @as(usize, mega_ctas) * @sizeOf(f32), 256);
        const argmax_idx_bytes = std.mem.alignForward(usize, abi.HIX2_QWEN4_VERIFY_MAX_M * @as(usize, mega_ctas) * @sizeOf(u32), 256);
        const uniq_eids_req = abi.HIX2_QWEN4_VERIFY_MAX_UNIQ_EXPERTS * @sizeOf(u32);
        const uniq_masks_req = abi.HIX2_QWEN4_VERIFY_MAX_UNIQ_EXPERTS * @sizeOf(u32);
        const uniq_pairs_req = abi.HIX2_QWEN4_VERIFY_MAX_UNIQ_EXPERTS * abi.HIX2_QWEN4_VERIFY_MAX_M * @sizeOf(u16);
        const moe_uniq_bytes = std.mem.alignForward(usize, uniq_eids_req, 256) +
            std.mem.alignForward(usize, uniq_masks_req, 256) +
            std.mem.alignForward(usize, uniq_pairs_req, 256) +
            256;
        const state_bytes = std.mem.alignForward(usize, @sizeOf(abi.Hix2Qwen4VerifyState), 256);
        const total_arena_bytes = layers_bytes +
            abi.HIX2_QWEN4_VERIFY_BANKS * (slot_states_bytes + 256) +
            ple_sigs_bytes + argmax_val_bytes + argmax_idx_bytes + moe_uniq_bytes + state_bytes * 3 + 32768;

        var mega_arena = try arena_mod.VramArena.init(device, cfg.dev_idx, total_arena_bytes, mem_kind);
        errdefer mega_arena.deinit(device);

        const layers_host = try allocator.alloc(abi.Hix2Qwen4MegaLayerDesc, num_layers);
        defer allocator.free(layers_host);
        buildLayerDescs(cfg.layers, layers_host);
        const layers_slice = try mega_arena.allocUpload(device, std.mem.sliceAsBytes(layers_host), 256);

        const slot_states_host = try allocator.alloc(abi.Hix2Qwen4MegaSlotLayerState, n_slot_states);
        defer allocator.free(slot_states_host);
        var bank_vas: [abi.HIX2_QWEN4_VERIFY_BANKS]u64 = undefined;
        for (0..abi.HIX2_QWEN4_VERIFY_BANKS) |bi| {
            for (cfg.bank_slot_layer_states[bi], 0..) |sl_in, i| {
                slot_states_host[i] = .{
                    .ple_conv_state_va = sl_in.ple_conv_state_va,
                    .gdn_conv_state_va = sl_in.gdn_conv_state_va,
                    .gdn_rec_state_va = sl_in.gdn_rec_state_va,
                    .qsa_block_table_va = sl_in.qsa_block_table_va,
                    .qsa_idx_k_ring_va = sl_in.qsa_idx_k_ring_va,
                    .qsa_idx_k_comp_va = sl_in.qsa_idx_k_comp_va,
                };
            }
            const sls_slice = try mega_arena.allocUpload(device, std.mem.sliceAsBytes(slot_states_host), 256);
            bank_vas[bi] = sls_slice.va;
        }

        const ple_sigs_slice = if (cfg.ple_ready_sig_vas.len > 0)
            try mega_arena.allocUpload(device, std.mem.sliceAsBytes(cfg.ple_ready_sig_vas), 256)
        else blk: {
            const s = try mega_arena.alloc(64, 256);
            try mega_arena.zeroSlice(allocator, device, s);
            break :blk s;
        };

        // 3 disjoint barrier regions so specialized slices with independent CTA counts
        // (gdn=144, qsa=72, lm=144) never mix cumulative barrier tickets; MoE uses +1024B inside region 0.
        const barrier_ctr_slice = try mega_arena.alloc(2048 * 3, 256);
        const barrier_gen_slice = try mega_arena.alloc(3072 * 3, 256);
        try mega_arena.zeroSlice(allocator, device, barrier_ctr_slice);
        try mega_arena.zeroSlice(allocator, device, barrier_gen_slice);

        const argmax_val_slice = try mega_arena.alloc(abi.HIX2_QWEN4_VERIFY_MAX_M * @as(usize, mega_ctas) * @sizeOf(f32), 256);
        const argmax_idx_slice = try mega_arena.alloc(abi.HIX2_QWEN4_VERIFY_MAX_M * @as(usize, mega_ctas) * @sizeOf(u32), 256);
        const moe_uniq_eids_slice = try mega_arena.alloc(uniq_eids_req, 256);
        const moe_uniq_masks_slice = try mega_arena.alloc(uniq_masks_req, 256);
        const moe_uniq_pairs_slice = try mega_arena.alloc(uniq_pairs_req, 256);
        const moe_uniq_cnt_slice = try mega_arena.alloc(64, 256);

        const state_struct = buildVerifyState(
            cfg,
            pkt_buf.va,
            layers_slice.va,
            bank_vas,
            barrier_ctr_slice.va,
            barrier_gen_slice.va,
            ple_sigs_slice.va,
            argmax_val_slice.va,
            argmax_idx_slice.va,
            moe_uniq_eids_slice.va,
            moe_uniq_masks_slice.va,
            moe_uniq_pairs_slice.va,
            moe_uniq_cnt_slice.va,
            if (specialized) gdn_ctas else mega_ctas,
        );
        const state_slice = try mega_arena.allocUpload(device, std.mem.asBytes(&state_struct), 256);
        var qsa_state_va: u64 = state_slice.va;
        var lm_state_va: u64 = state_slice.va;
        const qsa_disjoint = specialized and (qsa_ctas != gdn_ctas);
        const lm_disjoint = specialized and (lm_ctas != gdn_ctas);
        if (qsa_disjoint) {
            var qsa_st = state_struct;
            qsa_st.mega_ctas = qsa_ctas;
            qsa_st.barrier_ctr_va = barrier_ctr_slice.va + 2048;
            qsa_st.barrier_gen_va = barrier_gen_slice.va + 3072;
            const qsa_st_slice = try mega_arena.allocUpload(device, std.mem.asBytes(&qsa_st), 256);
            qsa_state_va = qsa_st_slice.va;
        }
        if (lm_disjoint) {
            var lm_st = state_struct;
            lm_st.mega_ctas = lm_ctas;
            lm_st.barrier_ctr_va = barrier_ctr_slice.va + 4096;
            lm_st.barrier_gen_va = barrier_gen_slice.va + 6144;
            const lm_st_slice = try mega_arena.allocUpload(device, std.mem.asBytes(&lm_st), 256);
            lm_state_va = lm_st_slice.va;
        }

        var split_graph: ?hal.AqlGraph = null;
        var moe_ctas: u32 = 0;
        if (split_verify) {
            const raw_moe_ctas = maxResidentCtasWithSgpr(gpu_info, 256, 0, moe_layer_k);
            moe_ctas = if (raw_moe_ctas > 0) raw_moe_ctas else mega_ctas;
            _ = try checkMegaResidency(gpu_info, moe_ctas, 256, 0, moe_layer_k);
            if (!specialized) {
                _ = try checkMegaResidency(gpu_info, mega_ctas, 256, 0, attn_slice_k);
            }

            const ka_cap: usize = (cfg.layers.len * 2 + 4) * 512;
            var g = try hal.AqlGraph.init(allocator, device, cfg.dev_idx, ka_cap);
            var capture_active = false;
            errdefer {
                if (capture_active) device.endGraphCapture(q) catch {};
                g.deinit();
            }
            try device.beginGraphCapture(q, &g);
            capture_active = true;
            var seen_qsa_slice = false;
            for (cfg.layers, 0..) |lin, l_idx| {
                const is_qsa_layer = (lin.attn == .qsa);
                const qsa_init_cache: u32 = if (qsa_disjoint and is_qsa_layer and !seen_qsa_slice) 8 else 0;
                if (is_qsa_layer) seen_qsa_slice = true;
                const s_flags: u32 = (if (l_idx == 0) @as(u32, 1) else 0) |
                    (if (l_idx > 0 and lin.ple == null) @as(u32, 4) else 0) |
                    qsa_init_cache;
                const slice_args = abi.Hix2Qwen4VerifySliceArgs{
                    .state_va = if (qsa_disjoint and is_qsa_layer) qsa_state_va else state_slice.va,
                    .layer_idx = @intCast(l_idx),
                    .flags = s_flags,
                };
                const slice_grid_ctas: u32 = if (specialized)
                    (if (is_qsa_layer) qsa_ctas else gdn_ctas)
                else
                    mega_ctas;
                try device.submitKernelEx(
                    q,
                    if (specialized)
                        (if (is_qsa_layer) qsa_slice_k else gdn_slice_k)
                    else
                        attn_slice_k,
                    .{ slice_grid_ctas, 1, 1 },
                    .{ 256, 1, 1 },
                    0,
                    std.mem.asBytes(&slice_args),
                    null,
                    .{ .barrier = true },
                );

                const next_norm: u64 = if (l_idx + 1 < cfg.layers.len)
                    (if (cfg.layers[l_idx + 1].ple != null) 0 else cfg.layers[l_idx + 1].attn_hc.norm_va)
                else
                    cfg.final_hc_norm_va;
                const moe_args = abi.Hix2Qwen4VerifyMoeLayerArgs{
                    .state_va = state_slice.va,
                    .next_norm_va = next_norm,
                    .layer_idx = @intCast(l_idx),
                    .m_tokens = 0,
                    .flags = 0,
                    .pad = 0,
                };
                try device.submitKernelEx(
                    q,
                    moe_layer_k,
                    .{ moe_ctas, 1, 1 },
                    .{ 256, 1, 1 },
                    0,
                    std.mem.asBytes(&moe_args),
                    null,
                    .{ .barrier = true },
                );
            }
            const lm_args = abi.Hix2Qwen4VerifySliceArgs{
                .state_va = if (lm_disjoint) lm_state_va else state_slice.va,
                .layer_idx = @intCast(cfg.layers.len),
                .flags = (2 | 4) | (if (lm_disjoint) @as(u32, 8) else 0),
            };
            try device.submitKernelEx(
                q,
                if (specialized) lm_slice_k else attn_slice_k,
                .{ if (specialized) lm_ctas else mega_ctas, 1, 1 },
                .{ 256, 1, 1 },
                0,
                std.mem.asBytes(&lm_args),
                null,
                .{ .barrier = true },
            );
            try device.endGraphCapture(q);
            capture_active = false;
            split_graph = g;
        }

        return .{
            .allocator = allocator,
            .device = device,
            .dev_idx = cfg.dev_idx,
            .q = q,
            .worker_sig = worker_sig,
            .verify_k = verify_k,
            .mega_ctas = mega_ctas,
            .gdn_ctas = gdn_ctas,
            .qsa_ctas = qsa_ctas,
            .lm_ctas = lm_ctas,
            .moe_ctas = moe_ctas,
            .split_graph = split_graph,
            .pkt_buf = pkt_buf,
            .mega_arena = mega_arena,
            .barrier_ctr_slice = barrier_ctr_slice,
            .barrier_gen_slice = barrier_gen_slice,
            .state_slice = state_slice,
            .profile_enabled = profile_enabled,
            .specialized = specialized,
        };
    }

    pub fn startWorker(self: *Qwen4VerifyMegaWorker) !void {
        if (self.worker_active) return;
        @memset(self.pkt_buf.host_ptr.?[0..@sizeOf(abi.Hix2Qwen4VerifyStepPacket)], 0);
        if (self.profile_enabled) {
            @memset(self.pkt_buf.host_ptr.?[256..512], 0);
        }
        self.session_steps_executed = 0;
        try self.mega_arena.zeroSlice(self.allocator, self.device, self.barrier_ctr_slice);
        try self.mega_arena.zeroSlice(self.allocator, self.device, self.barrier_gen_slice);
        self.next_seq = 1;
        _ = try checkMegaResidency(self.device.gpuInfo(self.dev_idx), self.mega_ctas, 256, 0, self.verify_k);
        const launch_args = abi.Hix2Qwen4VerifyLaunchArgs{ .state_va = self.state_slice.va };
        try self.device.submitKernel(
            self.q,
            self.verify_k,
            .{ self.mega_ctas, 1, 1 },
            .{ 256, 1, 1 },
            0,
            std.mem.asBytes(&launch_args),
            &self.worker_sig,
        );
        self.worker_active = true;
    }

    fn writeStepPacket(
        pkt: *volatile abi.Hix2Qwen4VerifyStepPacket,
        m_tokens: u32,
        slot_idx: u32,
        pos_start: u32,
        base_bank: u32,
        use_sparse: bool,
        need_full_logits: bool,
        kv_mode: u32,
        ple_buf_idx: u32,
        softcap: f32,
        tokens: [abi.HIX2_QWEN4_VERIFY_MAX_M]u32,
    ) void {
        std.debug.assert(m_tokens >= 1 and m_tokens <= abi.HIX2_QWEN4_VERIFY_MAX_M);
        pkt.m_tokens = m_tokens;
        pkt.slot_idx = slot_idx;
        pkt.pos_start = pos_start;
        pkt.base_bank = base_bank;
        pkt.flags = (if (use_sparse) abi.HIX2_QWEN4_VPKT_SPARSE_BIT else 0) |
            (if (need_full_logits) abi.HIX2_QWEN4_VPKT_FULL_LOGITS_BIT else 0) |
            (if (kv_mode != 0) abi.HIX2_QWEN4_VPKT_KV_INT8_BIT else 0) |
            (if ((ple_buf_idx & 1) != 0) abi.HIX2_QWEN4_VPKT_PLE_BUF1_BIT else 0);
        pkt.softcap = softcap;
        pkt.num_banks = 0;
        for (0..abi.HIX2_QWEN4_VERIFY_MAX_M) |ti| {
            pkt.tokens[ti] = tokens[ti];
        }
    }

    pub fn submitStep(
        self: *Qwen4VerifyMegaWorker,
        m_tokens: u32,
        slot_idx: u32,
        pos_start: u32,
        base_bank: u32,
        use_sparse: bool,
        need_full_logits: bool,
        kv_mode: u32,
        ple_buf_idx: u32,
        softcap: f32,
        tokens: [abi.HIX2_QWEN4_VERIFY_MAX_M]u32,
    ) !u64 {
        if (!self.worker_active) return error.WorkerNotStarted;
        const pkt: *volatile abi.Hix2Qwen4VerifyStepPacket = @ptrCast(@alignCast(self.pkt_buf.host_ptr.?));
        writeStepPacket(pkt, m_tokens, slot_idx, pos_start, base_bank, use_sparse, need_full_logits, kv_mode, ple_buf_idx, softcap, tokens);
        @atomicStore(u32, @as(*u32, @ptrCast(@volatileCast(&pkt.cmd))), abi.HIX2_QWEN4_VERIFY_CMD_RUN, .release);

        const seq = self.next_seq;
        self.next_seq += 1;
        @atomicStore(u64, @as(*u64, @ptrCast(@volatileCast(&pkt.seq))), seq, .release);
        return seq;
    }

    /// Launches a single one-shot verify megakernel invocation (`CMD_RUN_ONCE`) without
    /// waiting so multi-rank TP callers can enqueue every rank before waiting.
    pub fn launchRunOnceStep(
        self: *Qwen4VerifyMegaWorker,
        m_tokens: u32,
        slot_idx: u32,
        pos_start: u32,
        base_bank: u32,
        use_sparse: bool,
        need_full_logits: bool,
        kv_mode: u32,
        ple_buf_idx: u32,
        softcap: f32,
        tokens: [abi.HIX2_QWEN4_VERIFY_MAX_M]u32,
    ) !u64 {
        if (self.worker_active) self.stopWorker();
        if (self.steps_executed > 0 and (self.steps_executed & 0xFFFF) == 0) {
            try self.mega_arena.zeroSlice(self.allocator, self.device, self.barrier_ctr_slice);
            try self.mega_arena.zeroSlice(self.allocator, self.device, self.barrier_gen_slice);
        }
        const pkt: *volatile abi.Hix2Qwen4VerifyStepPacket = @ptrCast(@alignCast(self.pkt_buf.host_ptr.?));
        writeStepPacket(pkt, m_tokens, slot_idx, pos_start, base_bank, use_sparse, need_full_logits, kv_mode, ple_buf_idx, softcap, tokens);
        @atomicStore(u32, @as(*u32, @ptrCast(@volatileCast(&pkt.cmd))), abi.HIX2_QWEN4_VERIFY_CMD_RUN_ONCE, .release);

        const seq = self.next_seq;
        self.next_seq += 1;
        @atomicStore(u64, @as(*u64, @ptrCast(@volatileCast(&pkt.seq))), seq, .release);

        if (self.split_graph) |*sg| {
            try self.device.replayGraph(self.q, sg, &self.worker_sig);
        } else {
            const launch_args = abi.Hix2Qwen4VerifyLaunchArgs{ .state_va = self.state_slice.va };
            try self.device.submitKernel(
                self.q,
                self.verify_k,
                .{ self.mega_ctas, 1, 1 },
                .{ 256, 1, 1 },
                0,
                std.mem.asBytes(&launch_args),
                &self.worker_sig,
            );
        }
        return seq;
    }

    pub fn finishRunOnceStep(self: *Qwen4VerifyMegaWorker, seq: u64) !VerifyStepOut {
        errdefer {
            self.mega_arena.zeroSlice(self.allocator, self.device, self.barrier_ctr_slice) catch {};
            self.mega_arena.zeroSlice(self.allocator, self.device, self.barrier_gen_slice) catch {};
        }
        const out = try self.waitStep(seq);
        try self.device.waitSignal(self.q, &self.worker_sig, 10_000_000_000);
        return out;
    }

    pub fn runOnceStep(
        self: *Qwen4VerifyMegaWorker,
        m_tokens: u32,
        slot_idx: u32,
        pos_start: u32,
        base_bank: u32,
        use_sparse: bool,
        need_full_logits: bool,
        kv_mode: u32,
        ple_buf_idx: u32,
        softcap: f32,
        tokens: [abi.HIX2_QWEN4_VERIFY_MAX_M]u32,
    ) !VerifyStepOut {
        const seq = try self.launchRunOnceStep(
            m_tokens,
            slot_idx,
            pos_start,
            base_bank,
            use_sparse,
            need_full_logits,
            kv_mode,
            ple_buf_idx,
            softcap,
            tokens,
        );
        return self.finishRunOnceStep(seq);
    }

    pub fn readBarrierAbort(self: *const Qwen4VerifyMegaWorker) bool {
        var buf: [abi.HIX2_MEGA_SYNC_BYTES]u8 = @splat(0);
        const regions: [3]usize = .{ 0, 3072, 6144 };
        for (regions) |reg_off| {
            if (self.barrier_gen_slice.size < reg_off + buf.len) continue;
            self.mega_arena.copyOut(self.device, &buf, .{
                .va = self.barrier_gen_slice.va + reg_off,
                .offset = self.barrier_gen_slice.offset + reg_off,
                .size = buf.len,
            }) catch continue;
            if (std.mem.readInt(u32, buf[abi.HIX2_MEGA_ABORT_BYTE_OFF..][0..4], .little) != 0) return true;
        }
        return false;
    }

    pub fn waitStep(self: *Qwen4VerifyMegaWorker, seq: u64) !VerifyStepOut {
        const pkt: *const volatile abi.Hix2Qwen4VerifyStepPacket = @ptrCast(@alignCast(self.pkt_buf.host_ptr.?));
        const t0 = nowNs();
        var spin_i: u32 = 0;
        while (true) {
            const cur = @atomicLoad(u64, @as(*const u64, @ptrCast(@volatileCast(&pkt.done_seq))), .acquire);
            if (cur >= seq) break;
            if ((spin_i & 255) == 0 and (nowNs() - t0) > 10_000_000_000) {
                if (self.readBarrierAbort()) return error.BarrierAborted;
                return error.Timeout;
            }
            spin_i +%= 1;
            std.atomic.spinLoopHint();
        }
        asm volatile ("lfence" ::: .{ .memory = true });
        if (pkt.status != abi.HIX2_QWEN4_STEP_STATUS_OK) {
            try Qwen4MegaWorker.checkStepPacketStatus(pkt.status, self.readBarrierAbort());
        }
        var preds: [abi.HIX2_QWEN4_VERIFY_MAX_M]u32 = undefined;
        for (0..abi.HIX2_QWEN4_VERIFY_MAX_M) |ti| {
            preds[ti] = pkt.preds[ti];
        }
        self.steps_executed += 1;
        self.session_steps_executed += 1;
        return .{
            .preds = preds,
            .status = pkt.status,
            .cycles = pkt.step_cycles,
        };
    }

    pub fn stopWorker(self: *Qwen4VerifyMegaWorker) void {
        if (!self.worker_active) return;
        const pkt: *volatile abi.Hix2Qwen4VerifyStepPacket = @ptrCast(@alignCast(self.pkt_buf.host_ptr.?));
        @atomicStore(u32, @as(*u32, @ptrCast(@volatileCast(&pkt.cmd))), abi.HIX2_QWEN4_VERIFY_CMD_SHUTDOWN, .release);
        const seq = self.next_seq;
        self.next_seq += 1;
        @atomicStore(u64, @as(*u64, @ptrCast(@volatileCast(&pkt.seq))), seq, .release);
        self.device.waitSignal(self.q, &self.worker_sig, 5_000_000_000) catch {};
        self.worker_active = false;
    }

    pub fn deinit(self: *Qwen4VerifyMegaWorker, gpu_idle: bool) void {
        self.stopWorker();
        if (self.profile_enabled and self.steps_executed > 0) {
            if (self.pkt_buf.host_ptr) |hp| {
                asm volatile ("lfence" ::: .{ .memory = true });
                const names = [_][]const u8{
                    "embed",     "ple",         "attn_hc_in", "gdn_g1_g2",
                    "gdn_g3_g4", "gdn_g5",      "qsa_q1_q2",  "qsa_q3_q4",
                    "qsa_q5",    "attn_hc_out", "mlp_hc_in",  "moe_m1",
                    "moe_m2",    "moe_m3_m4",   "moe_m5",     "moe_m6_m7",
                    "final_hc",  "lm_head",     "argmax",
                };
                const base: [*]const u64 = @ptrCast(@alignCast(hp + 256));
                const steps_f: f64 = @floatFromInt(self.steps_executed);
                var sum_ticks: u64 = 0;
                for (0..names.len) |i| sum_ticks += base[i];
                std.debug.print(
                    "[VERIFY-MEGA-PROFILE] split_verify={} ctas={d} moe_ctas={d} steps={d} total_ticks_per_step={d:.0} (~{d:.3} ms @100MHz):\n",
                    .{ self.split_graph != null, self.mega_ctas, self.moe_ctas, self.steps_executed, @as(f64, @floatFromInt(sum_ticks)) / steps_f, @as(f64, @floatFromInt(sum_ticks)) / (steps_f * 100_000.0) },
                );
                for (names, 0..) |nm, i| {
                    const ms = @as(f64, @floatFromInt(base[i])) / (steps_f * 100_000.0);
                    const pct = if (sum_ticks > 0) (@as(f64, @floatFromInt(base[i])) * 100.0) / @as(f64, @floatFromInt(sum_ticks)) else 0.0;
                    std.debug.print("  [{d:2}] {s:12}: {d:6.3} ms/step ({d:5.1}%)\n", .{ i, nm, ms, pct });
                }
            }
        }
        if (gpu_idle) {
            if (self.split_graph) |*sg| {
                sg.deinit();
                self.split_graph = null;
            }
            self.device.freeMem(self.pkt_buf);
            self.mega_arena.deinit(self.device);
            self.device.freeSignal(self.dev_idx, self.worker_sig);
        }
    }
};

test "qwen4 megakernel ABI sizes and cacheline packet alignment" {
    try std.testing.expectEqual(@as(usize, 472), @sizeOf(abi.Hix2Qwen4MegaLayerDesc));
    try std.testing.expectEqual(@as(usize, 48), @sizeOf(abi.Hix2Qwen4MegaSlotLayerState));
    try std.testing.expectEqual(@as(usize, 128), @sizeOf(abi.Hix2Qwen4StepPacket));
    try std.testing.expectEqual(@as(usize, 64), @offsetOf(abi.Hix2Qwen4StepPacket, "complete_seq"));
    try std.testing.expectEqual(@as(usize, 768), @sizeOf(abi.Hix2Qwen4MegaState));
    try std.testing.expectEqual(@as(usize, 8), @sizeOf(abi.Hix2Qwen4MegaLaunchArgs));

    var pkt_mem: [128]u8 align(64) = std.mem.zeroes([128]u8);
    try std.testing.expectEqual(@as(usize, 0), @intFromPtr(&pkt_mem) & 63);
    const pkt: *abi.Hix2Qwen4StepPacket = @ptrCast(&pkt_mem);
    try std.testing.expectEqual(@as(usize, 0), @intFromPtr(&pkt.seq) & 63);
    try std.testing.expectEqual(@as(usize, 0), @intFromPtr(&pkt.complete_seq) & 63);
    try std.testing.expectEqual(@as(u64, 0x1008), (hal.Signal{ .handle_va = 0x1000, .host_ptr = null }).valueVa());
    try std.testing.expectEqual(@as(u64, 0), (hal.Signal{ .handle_va = 0, .host_ptr = null }).valueVa());
    try std.testing.expectEqual(@as(usize, 128), @sizeOf(abi.Hix2Qwen4VerifyStepPacket));
    try std.testing.expectEqual(@as(usize, 64), @offsetOf(abi.Hix2Qwen4VerifyStepPacket, "done_seq"));
    try std.testing.expectEqual(@as(usize, 856), @sizeOf(abi.Hix2Qwen4VerifyState));
    try std.testing.expectEqual(@as(usize, 8), @sizeOf(abi.Hix2Qwen4VerifyLaunchArgs));
    try std.testing.expectEqual(@as(usize, 16), @sizeOf(abi.Hix2Qwen4VerifySliceArgs));
    try std.testing.expectEqual(@as(usize, 32), @sizeOf(abi.Hix2Qwen4VerifyMoeLayerArgs));
    try std.testing.expect(SUPPORTS_TP);
    try std.testing.expect(SUPPORTS_HI2_V6);
}

test "qwen4 megakernel resolveMegaCtas handles auto-detect and clamping" {
    try std.testing.expectEqual(@as(u32, 72), resolveMegaCtas(144));
    try std.testing.expectEqual(@as(u32, 96), resolveMegaCtas(192));
    try std.testing.expectEqual(abi.HIX2_QWEN4_MEGA_MAX_CTAS, resolveMegaCtas(1024));
    try std.testing.expectEqual(DEFAULT_MEGA_CTAS, resolveMegaCtas(0));
}

test "qwen4 megakernel maxResidentCtasWithSgpr enforces RDNA2 SGPR limit" {
    const v620 = hal.GpuInfo{
        .dev_idx = 0,
        .gpu_id = 1,
        .drm_render_minor = 128,
        .simd_count = 144,
        .gfx_target = 100300,
        .simd_per_cu = 2,
        .max_waves_per_simd = 16,
        .lds_size_bytes = 64 * 1024,
        .wave_size = 32,
    };
    const vk_107 = hal.KernelDesc{
        .module_idx = 0,
        .symbol_ptr = 0,
        .kernarg_size = 8,
        .group_segment_size = 32144,
        .private_segment_size = 0,
        .hidden_offset = null,
        .vgpr_count = 126,
        .kd_vgprs = 128,
        .sgpr_count = 107,
        .wavefront_size = 32,
    };
    try std.testing.expectEqual(@as(u32, 72), maxResidentCtasWithSgpr(v620, 256, 0, vk_107));
    try std.testing.expectEqual(@as(u32, 72), try checkMegaResidency(v620, 72, 256, 0, vk_107));
    try std.testing.expectError(error.OccupancyExceeded, checkMegaResidency(v620, 108, 256, 0, vk_107));
    try std.testing.expectError(error.OccupancyExceeded, checkMegaResidency(v620, 144, 256, 0, vk_107));

    var vk_96 = vk_107;
    vk_96.sgpr_count = 96;
    try std.testing.expectEqual(@as(u32, 144), maxResidentCtasWithSgpr(v620, 256, 0, vk_96));
    try std.testing.expectEqual(@as(u32, 144), try checkMegaResidency(v620, 144, 256, 0, vk_96));

    const xtx = hal.GpuInfo{
        .dev_idx = 0,
        .gpu_id = 2,
        .drm_render_minor = 129,
        .simd_count = 192,
        .gfx_target = 110000,
        .simd_per_cu = 2,
        .max_waves_per_simd = 16,
        .lds_size_bytes = 64 * 1024,
        .wave_size = 32,
    };
    try std.testing.expectEqual(@as(u32, 192), maxResidentCtasWithSgpr(xtx, 256, 0, vk_107));
}

test "qwen4 megakernel buildLayerDescs and buildMegaState populate GDN/QSA/PLE fields" {
    const qwen4_cfg = @import("config.zig");
    const mc = qwen4_cfg.defaultModelConfig();
    const layers_in = [_]LayerBuildInput{
        .{
            .ple = .{
                .ple_idx = 0,
                .key_proj_va = 0x1000,
                .value_proj_va = 0x2000,
                .norm_key_va = 0x3000,
                .norm_query_va = 0x4000,
                .norm_conv_va = 0x5000,
                .conv1d_va = 0x6000,
            },
            .sub_idx = 0,
            .attn_hc = .{ .norm_va = 0x100, .down_va = 0x110, .up_va = 0x120, .inj_va = 0x130 },
            .mlp_hc = .{ .norm_va = 0x200, .down_va = 0x210, .up_va = 0x220, .inj_va = 0x230 },
            .attn = .{ .gdn = .{
                .qkv_descs_va = 0xA000,
                .z_descs_va = 0xA100,
                .out_descs_va = 0xA200,
                .in_proj_a_va = 0xA300,
                .in_proj_b_va = 0xA400,
                .conv1d_va = 0xA500,
                .a_log_va = 0xA600,
                .dt_bias_va = 0xA700,
                .norm_va = 0xA800,
            } },
            .moe = .{
                .gate_va = 0xB000,
                .w13_descs_va = 0xB100,
                .w2_descs_va = 0xB200,
                .w13_needs_pair_quant = true,
                .sh_gate_w_va = 0xB300,
                .sh_gate_descs_va = 0xB400,
                .sh_up_descs_va = 0xB500,
                .sh_down_descs_va = 0xB600,
            },
        },
        .{
            .ple = null,
            .sub_idx = 0,
            .attn_hc = .{ .norm_va = 0x300, .down_va = 0x310, .up_va = 0x320, .inj_va = 0x330 },
            .mlp_hc = .{ .norm_va = 0x400, .down_va = 0x410, .up_va = 0x420, .inj_va = 0x430 },
            .attn = .{ .qsa = .{
                .q_descs_va = 0xC000,
                .k_descs_va = 0xC100,
                .v_descs_va = 0xC200,
                .o_descs_va = 0xC300,
                .q_norm_va = 0xC400,
                .k_norm_va = 0xC500,
                .idx_qk_va = 0xC600,
                .idx_q_ln_va = 0xC700,
                .idx_k_ln_va = 0xC800,
                .kv_pool_va = 0xC900,
            } },
            .moe = .{
                .gate_va = 0xD000,
                .w13_descs_va = 0xD100,
                .w2_descs_va = 0xD200,
                .w13_needs_pair_quant = false,
                .sh_gate_w_va = 0xD300,
                .sh_gate_descs_va = 0xD400,
                .sh_up_descs_va = 0xD500,
                .sh_down_descs_va = 0xD600,
            },
        },
    };
    var descs: [2]abi.Hix2Qwen4MegaLayerDesc = undefined;
    buildLayerDescs(&layers_in, &descs);
    try std.testing.expectEqual(@as(u32, 1), descs[0].has_ple);
    try std.testing.expectEqual(@as(u32, abi.HIX2_QWEN4_ATTN_GDN), descs[0].attn_type);
    try std.testing.expectEqual(@as(u32, 1), descs[0].w13_needs_pair_quant);
    try std.testing.expectEqual(@as(u64, 0xA000), descs[0].gdn_qkv_descs_va);
    try std.testing.expectEqual(@as(u32, 0), descs[1].has_ple);
    try std.testing.expectEqual(@as(u32, abi.HIX2_QWEN4_ATTN_QSA), descs[1].attn_type);
    try std.testing.expectEqual(@as(u64, 0xC900), descs[1].qsa_kv_pool_va);

    const scratch_in = std.mem.zeroes(ScratchBuildInput);
    const st = buildMegaState(.{
        .mc = &mc,
        .max_seq_len = 8192,
        .max_active_seqs = 2,
        .num_ple_layers = 1,
        .ple_e_stride_bytes = 4096,
        .use_async_ple = true,
        .ple_stage_buf_vas = .{ 0xE000, 0xF000 },
        .ple_ready_sig_vas = &.{0x7777},
        .embed_row_i8_va = 0x1111,
        .embed_row_scale_va = 0x2222,
        .final_hc_norm_va = 0x3333,
        .final_hc_down_va = 0x4444,
        .final_hc_up_va = 0x5555,
        .lm_head_descs_va = 0x6666,
        .layers = &layers_in,
        .slot_layer_states = &.{},
        .scratch = scratch_in,
    }, 0x9000, 0x9100, 0x9200, 0x9300, 0x9400, 0x9500, 0x9600, 0x9700, 72);
    try std.testing.expectEqual(@as(u64, 0x9000), st.step_pkt_va);
    try std.testing.expectEqual(@as(u32, 72), st.mega_ctas);
    try std.testing.expectEqual(@as(u32, 1), st.use_async_ple);
    try std.testing.expectEqual(@as(u32, 64), st.rotary_dim);
    try std.testing.expectEqual(@as(u32, 512), st.max_sel_blocks);
}

test "Qwen4MegaWorker checkStepPacketStatus distinguishes OK, ABORT, and KernelFailed" {
    try Qwen4MegaWorker.checkStepPacketStatus(abi.HIX2_QWEN4_STEP_STATUS_OK, false);
    try std.testing.expectError(error.BarrierAborted, Qwen4MegaWorker.checkStepPacketStatus(abi.HIX2_QWEN4_STEP_STATUS_ABORT, false));
    try std.testing.expectError(error.BarrierAborted, Qwen4MegaWorker.checkStepPacketStatus(abi.HIX2_QWEN4_STEP_STATUS_OK, true));
    try std.testing.expectError(error.KernelFailed, Qwen4MegaWorker.checkStepPacketStatus(99, false));
}

test "qwen4 megakernel TP HI2 v6 buildVerifyState and writeStepPacket pack fields" {
    const qwen4_cfg = @import("config.zig");
    var mc = qwen4_cfg.defaultModelConfig();
    mc.quant_format = .hi2_v6_1;
    mc.num_experts_per_tok = 16;
    mc.n_routed_experts = 512;

    const layers_in = [_]LayerBuildInput{
        .{
            .ple = null,
            .sub_idx = 0,
            .attn_hc = .{ .norm_va = 0x100, .down_va = 0x110, .up_va = 0x120, .inj_va = 0x130 },
            .mlp_hc = .{ .norm_va = 0x200, .down_va = 0x210, .up_va = 0x220, .inj_va = 0x230 },
            .attn = .{ .gdn = .{
                .qkv_descs_va = 0xA000,
                .z_descs_va = 0xA100,
                .out_descs_va = 0xA200,
                .in_proj_a_va = 0xA300,
                .in_proj_b_va = 0xA400,
                .conv1d_va = 0xA500,
                .a_log_va = 0xA600,
                .dt_bias_va = 0xA700,
                .norm_va = 0xA800,
            } },
            .moe = .{
                .gate_va = 0xB000,
                .w13_descs_va = 0xB100,
                .w2_descs_va = 0xB200,
                .w13_needs_pair_quant = true,
                .w13_part_off = 384,
                .sh_gate_w_va = 0xB300,
                .sh_gate_descs_va = 0xB400,
                .sh_up_descs_va = 0xB500,
                .sh_down_descs_va = 0xB600,
            },
        },
    };
    var descs: [1]abi.Hix2Qwen4MegaLayerDesc = undefined;
    buildLayerDescs(&layers_in, &descs);
    try std.testing.expectEqual(@as(u32, 384), descs[0].moe_w13_part_off);

    const scratch_in = std.mem.zeroes(ScratchBuildInput);
    const banks: [abi.HIX2_QWEN4_VERIFY_BANKS]u64 = .{ 0x10, 0x20, 0x30, 0x40, 0x50, 0x60, 0x70, 0x80 };
    const vst = buildVerifyState(.{
        .mc = &mc,
        .max_seq_len = 8192,
        .max_active_seqs = 2,
        .num_ple_layers = 0,
        .ple_e_stride_bytes = 0,
        .use_async_ple = false,
        .ple_stage_buf_vas = .{ 0, 0 },
        .ple_ready_sig_vas = &.{},
        .embed_row_i8_va = 0x1111,
        .embed_row_scale_va = 0x2222,
        .final_hc_norm_va = 0x3333,
        .final_hc_down_va = 0x4444,
        .final_hc_up_va = 0x5555,
        .lm_head_descs_va = 0x6666,
        .layers = &layers_in,
        .bank_slot_layer_states = .{ &.{}, &.{}, &.{}, &.{}, &.{}, &.{}, &.{}, &.{} },
        .scratch = scratch_in,
        .verify_final_h_va = 0x7777,
        .verify_logits_va = 0x8888,
        .tp_world = 4,
        .tp_rank = 2,
        .p2p_state_va = 0x9999,
        .vocab_start = 65536,
        .local_vocab_size = 32768,
        .global_vocab_size = 131072,
        .local_intermediate_size = 256,
        .global_intermediate_size = 1024,
        .gdn_q_row_off = 1024,
        .qsa_kv_row_off = 512,
        .moe_sh_row_off = 256,
    }, 0x9000, 0x9100, banks, 0x9200, 0x9300, 0x9400, 0x9500, 0x9600, 0x9700, 0x9800, 0x9900, 0x9A00, 72);
    try std.testing.expectEqual(@as(u32, 1), vst.is_v6);
    try std.testing.expectEqual(@as(u32, 4), vst.tp_world);
    try std.testing.expectEqual(@as(u32, 2), vst.tp_rank);
    try std.testing.expectEqual(@as(u64, 0x9999), vst.p2p_state_va);
    try std.testing.expectEqual(@as(u32, 65536), vst.vocab_start);
    try std.testing.expectEqual(@as(u32, 32768), vst.vocab_size);
    try std.testing.expectEqual(@as(u32, 131072), vst.global_vocab_size);
    try std.testing.expectEqual(@as(u32, 256), vst.intermediate_size);
    try std.testing.expectEqual(@as(u32, 1024), vst.global_intermediate_size);
    try std.testing.expectEqual(@as(u32, 1024), vst.gdn_q_row_off);
    try std.testing.expectEqual(@as(u32, 512), vst.qsa_kv_row_off);
    try std.testing.expectEqual(@as(u32, 256), vst.moe_sh_row_off);
    try std.testing.expectEqual(@as(u32, 8), vst.num_banks);

    var pkt_mem: [128]u8 align(64) = std.mem.zeroes([128]u8);
    const vp: *volatile abi.Hix2Qwen4VerifyStepPacket = @ptrCast(&pkt_mem);
    Qwen4VerifyMegaWorker.writeStepPacket(vp, 6, 1, 42, 3, true, true, 1, 1, 0.0, .{ 10, 11, 12, 13, 14, 15 });
    const exp_flags = abi.HIX2_QWEN4_VPKT_SPARSE_BIT |
        abi.HIX2_QWEN4_VPKT_FULL_LOGITS_BIT |
        abi.HIX2_QWEN4_VPKT_KV_INT8_BIT |
        abi.HIX2_QWEN4_VPKT_PLE_BUF1_BIT;
    try std.testing.expectEqual(exp_flags, vp.flags);
    try std.testing.expectEqual(@as(u32, 6), vp.m_tokens);
    try std.testing.expectEqual(@as(u32, 15), vp.tokens[5]);
}
