const std = @import("std");
const abi = @import("abi");
const util = @import("util");
const hal = @import("../../hal/hal.zig");
const ArenaMod = @import("../../mem/arena.zig");
const PagerMod = @import("kv_conv_pager.zig");
const cfg = @import("config.zig").Inkling2Config;
const decode = @import("decode.zig");
const p2p_tp = @import("../../sched/p2p_tp.zig");
const prof_mod = @import("../../sched/prof.zig");
const dense_gemm = @import("../dense_gemm.zig");
const visit_ops = @import("visit_ops.zig");

const SEED_BASE: u64 = decode.SEED_BASE;
pub const VOCAB_SIZE: usize = decode.VOCAB_SIZE;
const EXPERT_MOD: usize = decode.EXPERT_MOD;
pub const SOFTCAP: f32 = decode.SOFTCAP;
pub const NUM_TAPS: usize = decode.NUM_TAPS;

const q_pipe = hal.DispatchOpts{ .barrier = true, .flush_doorbell = false };
const q_par = hal.DispatchOpts{ .barrier = false, .flush_doorbell = false };
const q_sync = hal.DispatchOpts{ .barrier = true, .flush_doorbell = true };

comptime {
    if (@sizeOf(abi.Hix2RouterPrefillArgs) != 64) @compileError("Hix2RouterPrefillArgs size mismatch");
    if (@sizeOf(abi.Hix2MoeCtaInfo) != 16) @compileError("Hix2MoeCtaInfo size mismatch");
    if (@sizeOf(abi.Hix2MoeSortTilesArgs) != 48) @compileError("Hix2MoeSortTilesArgs size mismatch");
    if (@sizeOf(abi.Hix2MoeFwhtI8Args) != 80) @compileError("Hix2MoeFwhtI8Args size mismatch");
    if (@sizeOf(abi.Hix2MoePrefillA8Args) != 72) @compileError("Hix2MoePrefillA8Args size mismatch");
    if (@sizeOf(abi.Hix2PrefillKvPrepArgs) != 120) @compileError("Hix2PrefillKvPrepArgs size mismatch");
    if (@sizeOf(abi.Hix2PrefillKvStateCommitArgs) != 48) @compileError("Hix2PrefillKvStateCommitArgs size mismatch");
    if (@sizeOf(abi.Hix2PrefillAttnArgs) != 144) @compileError("Hix2PrefillAttnArgs size mismatch");
    if (@sizeOf(abi.Hix2PrefillAttnSplitArgs) != 176) @compileError("Hix2PrefillAttnSplitArgs size mismatch");
    if (@sizeOf(abi.Hix2PrefillAttnCombineArgs) != 72) @compileError("Hix2PrefillAttnCombineArgs size mismatch");
    if (@sizeOf(abi.Hix2PrefillEmbedArgs) != 48) @compileError("Hix2PrefillEmbedArgs size mismatch");
    if (@sizeOf(abi.Hix2PrefillAttnResArgs) != 80) @compileError("Hix2PrefillAttnResArgs size mismatch");
    if (@sizeOf(abi.Hix2PrefillMsgPrepArgs) != 48) @compileError("Hix2PrefillMsgPrepArgs size mismatch");
    if (@sizeOf(abi.Hix2PrefillMsgMixArgs) != 80) @compileError("Hix2PrefillMsgMixArgs size mismatch");
    if (@sizeOf(abi.Hix2PrefillSconvResArgs) != 80) @compileError("Hix2PrefillSconvResArgs size mismatch");
    if (@sizeOf(abi.Hix2PrefillMoeAccumArgs) != 64) @compileError("Hix2PrefillMoeAccumArgs size mismatch");
    if (@sizeOf(abi.Hix2PrefillFinalNormArgs) != 48) @compileError("Hix2PrefillFinalNormArgs size mismatch");
    if (@sizeOf(abi.Hix2SoftcapArgmaxArgs) != 24) @compileError("Hix2SoftcapArgmaxArgs size mismatch");
    if (@sizeOf(abi.Hix2SconvCommitArgs) != 24) @compileError("Hix2SconvCommitArgs size mismatch");
    if (@sizeOf(abi.Hix2MoeCommitArgs) != 40) @compileError("Hix2MoeCommitArgs size mismatch");
    if (@sizeOf(abi.Hix2CaptureTapArgs) != 24) @compileError("Hix2CaptureTapArgs size mismatch");
    if (@sizeOf(abi.Hix2CopyF32Args) != 24) @compileError("Hix2CopyF32Args size mismatch");
    if (@sizeOf(abi.Hix2MoeWeightedSumF32Args) != 40) @compileError("Hix2MoeWeightedSumF32Args size mismatch");
    if (@sizeOf(abi.Hix2SoftcapArgmaxValArgs) != 32) @compileError("Hix2SoftcapArgmaxValArgs size mismatch");
}

const SconvCommitArgs = abi.Hix2SconvCommitArgs;
const MoeCommitArgs = abi.Hix2MoeCommitArgs;
const CaptureTapArgs = abi.Hix2CaptureTapArgs;
const CopyF32Args = abi.Hix2CopyF32Args;
const MoeWeightedSumF32Args = abi.Hix2MoeWeightedSumF32Args;
const SoftcapArgmaxValArgs = abi.Hix2SoftcapArgmaxValArgs;

pub const SamplingParams = util.sampling.SamplingParams;
pub const randU01FromSeed = util.sampling.randU01FromSeed;

pub const Phase3Kernels = struct {
    dense_gemm_128x128: hal.KernelDesc,
    dense_gemm_64x128: hal.KernelDesc,
    moe_router_topk8_prefill: hal.KernelDesc,
    moe_sort_tiles_prefill: hal.KernelDesc,
    moe_fwht_i8_prefill: hal.KernelDesc,
    moe_prefill_a8_v8: hal.KernelDesc,
    moe_prefill_a16: ?hal.KernelDesc = null,
    kv_prep_paged: hal.KernelDesc,
    kv_state_commit: hal.KernelDesc,
    attn_tiled_fp16: hal.KernelDesc,
    attn_tiled_i8: hal.KernelDesc,
    attn_l3_split_fp16: hal.KernelDesc,
    attn_l3_split_i8: hal.KernelDesc,
    attn_l3_combine: hal.KernelDesc,
    embed_norm: hal.KernelDesc,
    attn_res: hal.KernelDesc,
    msg_gate_prep: hal.KernelDesc,
    msg_gate_mix_norm: hal.KernelDesc,
    sconv_residual: hal.KernelDesc,
    sconv_state_commit_f16: hal.KernelDesc,
    moe_accum: hal.KernelDesc,
    moe_state_commit: hal.KernelDesc,
    capture_tap_bf16: hal.KernelDesc,
    copy_f32: hal.KernelDesc,
    final_norm_tap: hal.KernelDesc,
    softcap_argmax: hal.KernelDesc,
    dense_gemv: hal.KernelDesc,
    decode_megakernel: hal.KernelDesc,
    vis_inject: ?hal.KernelDesc = null,
    copy_bytes_u32: ?hal.KernelDesc = null,
    batch_copy_u32: ?hal.KernelDesc = null,
    sample_logits: ?hal.KernelDesc = null,
    moe_weighted_sum_f32: ?hal.KernelDesc = null,
    sconv_residual_f32: ?hal.KernelDesc = null,
    sconv_state_commit_f32: ?hal.KernelDesc = null,
    softcap_argmax_val: ?hal.KernelDesc = null,
    softcap_argmax_part: ?hal.KernelDesc = null,
    softcap_argmax_final: ?hal.KernelDesc = null,
    moe_group: ?hal.KernelDesc = null,
    moe_fwht_scale: ?hal.KernelDesc = null,
    hi2_moe: ?hal.KernelDesc = null,
    batched_dense_multi: ?hal.KernelDesc = null,
    batched_softcap_argmax: ?hal.KernelDesc = null,
    dense_gemm_k: ?dense_gemm.Kernels = null,
    moe_prefill_a8_bm16: ?hal.KernelDesc = null,
    msg_gate_mix_gv: ?hal.KernelDesc = null,
    msg_gate_norm_f16: ?hal.KernelDesc = null,
    moe_router_logits: ?hal.KernelDesc = null,
    moe_router_logits_bm64: ?hal.KernelDesc = null,
    moe_router_select: ?hal.KernelDesc = null,
};

pub fn loadPhase3KernelsForDev(
    allocator: std.mem.Allocator,
    io: std.Io,
    device: hal.DeviceHAL,
    hsaco_dir: []const u8,
    dev_idx: u32,
    load_vit_inject: bool,
) !Phase3Kernels {
    const common_mod = try device.loadHsacoFile(allocator, io, dev_idx, hsaco_dir, "common_ops.hsaco");
    const dgemm_mod = try device.loadHsacoFile(allocator, io, dev_idx, hsaco_dir, "dense_gemm.hsaco");
    const pa8_mod = try device.loadHsacoFile(allocator, io, dev_idx, hsaco_dir, "hi2_prefill_a8.hsaco");
    const pa16_mod = try device.loadHsacoFile(allocator, io, dev_idx, hsaco_dir, "hi2_prefill_a16.hsaco");
    const pattn_mod = try device.loadHsacoFile(allocator, io, dev_idx, hsaco_dir, "inkling2_prefill_attn.hsaco");
    const pglue_mod = try device.loadHsacoFile(allocator, io, dev_idx, hsaco_dir, "inkling2_prefill_glue.hsaco");
    const mega_mod = try device.loadHsacoFile(allocator, io, dev_idx, hsaco_dir, "inkling2_megakernel.hsaco");
    const bdec_mod = try device.loadHsacoFile(allocator, io, dev_idx, hsaco_dir, "inkling2_batched_decode.hsaco");

    var vis_inject_k: ?hal.KernelDesc = null;
    if (load_vit_inject) {
        const vit_mod = try device.loadHsacoFile(allocator, io, dev_idx, hsaco_dir, "inkling2_vit.hsaco");
        vis_inject_k = try device.getKernel(vit_mod, "hix2_vit_inject_embeds");
    }

    return .{
        .dense_gemm_128x128 = try device.getKernel(dgemm_mod, "hix2_dense_gemm_128x128"),
        .dense_gemm_64x128 = try device.getKernel(dgemm_mod, "hix2_dense_gemm_64x128"),
        .dense_gemm_k = try dense_gemm.Kernels.load(device, dgemm_mod),
        .moe_router_topk8_prefill = try device.getKernel(pa8_mod, "hix2_moe_router_topk8_prefill"),
        .moe_router_logits = device.getKernel(pa8_mod, "hix2_moe_router_logits_prefill") catch null,
        .moe_router_logits_bm64 = device.getKernel(pa8_mod, "hix2_moe_router_logits_bm64_prefill") catch null,
        .moe_router_select = device.getKernel(pa8_mod, "hix2_moe_router_select_prefill") catch null,
        .moe_sort_tiles_prefill = try device.getKernel(pa8_mod, "hix2_moe_sort_tiles_prefill"),
        .moe_fwht_i8_prefill = try device.getKernel(pa8_mod, "hix2_moe_fwht_i8_prefill"),
        .moe_prefill_a8_v8 = try device.getKernel(pa8_mod, "hix2_moe_prefill_a8_v8"),
        .moe_prefill_a8_bm16 = device.getKernel(pa8_mod, "hix2_moe_prefill_a8_bm16") catch null,
        .moe_prefill_a16 = try device.getKernel(pa16_mod, "hix2_moe_prefill_a16"),
        .kv_prep_paged = try device.getKernel(pattn_mod, "hix2_prefill_kv_prep_paged"),
        .kv_state_commit = try device.getKernel(pattn_mod, "hix2_prefill_kv_state_commit"),
        .attn_tiled_fp16 = try device.getKernel(pattn_mod, "hix2_prefill_attn_tiled_fp16"),
        .attn_tiled_i8 = try device.getKernel(pattn_mod, "hix2_prefill_attn_tiled_i8"),
        .attn_l3_split_fp16 = try device.getKernel(pattn_mod, "hix2_prefill_attn_l3_split_fp16"),
        .attn_l3_split_i8 = try device.getKernel(pattn_mod, "hix2_prefill_attn_l3_split_i8"),
        .attn_l3_combine = try device.getKernel(pattn_mod, "hix2_prefill_attn_l3_combine"),
        .embed_norm = try device.getKernel(pglue_mod, "hix2_embed_norm_prefill"),
        .attn_res = try device.getKernel(pglue_mod, "hix2_attn_res_prefill"),
        .msg_gate_prep = try device.getKernel(pglue_mod, "hix2_msg_gate_prep_prefill"),
        .msg_gate_mix_norm = try device.getKernel(pglue_mod, "hix2_msg_gate_mix_norm_prefill"),
        .msg_gate_mix_gv = device.getKernel(pglue_mod, "hix2_msg_gate_mix_gv_prefill") catch null,
        .msg_gate_norm_f16 = device.getKernel(pglue_mod, "hix2_msg_gate_norm_f16_prefill") catch null,
        .sconv_residual = try device.getKernel(pglue_mod, "hix2_sconv_residual_prefill"),
        .sconv_state_commit_f16 = try device.getKernel(pglue_mod, "hix2_sconv_state_commit_f16"),
        .moe_accum = try device.getKernel(pglue_mod, "hix2_moe_accum_prefill"),
        .moe_state_commit = try device.getKernel(pglue_mod, "hix2_moe_state_commit"),
        .capture_tap_bf16 = try device.getKernel(pglue_mod, "hix2_capture_tap_bf16"),
        .copy_f32 = try device.getKernel(common_mod, "hix2_copy_f32"),
        .final_norm_tap = try device.getKernel(pglue_mod, "hix2_final_norm_tap_prefill"),
        .softcap_argmax = try device.getKernel(common_mod, "hix2_softcap_argmax_f32"),
        .dense_gemv = try device.getKernel(common_mod, "hix2_dense_gemv_f16"),
        .decode_megakernel = try device.getKernel(mega_mod, "hix2_decode_megakernel"),
        .vis_inject = vis_inject_k,
        .copy_bytes_u32 = try device.getKernel(common_mod, "hix2_copy_bytes_u32"),
        .batch_copy_u32 = try device.getKernel(common_mod, "hix2_batch_copy_u32"),
        .sample_logits = try device.getKernel(common_mod, "hix2_sample_logits_f32"),
        .moe_weighted_sum_f32 = try device.getKernel(common_mod, "hix2_moe_weighted_sum_f32"),
        .sconv_residual_f32 = try device.getKernel(pglue_mod, "hix2_sconv_residual_f32_prefill"),
        .sconv_state_commit_f32 = try device.getKernel(pglue_mod, "hix2_sconv_state_commit_f32"),
        .softcap_argmax_val = try device.getKernel(common_mod, "hix2_softcap_argmax_val_f32"),
        .softcap_argmax_part = try device.getKernel(common_mod, "hix2_softcap_argmax_part_f32"),
        .softcap_argmax_final = try device.getKernel(common_mod, "hix2_softcap_argmax_final_f32"),
        .moe_group = try device.getKernel(bdec_mod, "hix2_batched_moe_group"),
        .moe_fwht_scale = try device.getKernel(bdec_mod, "hix2_batched_moe_fwht_scale"),
        .hi2_moe = try device.getKernel(bdec_mod, "hix2_batched_hi2_moe"),
        .batched_dense_multi = try device.getKernel(common_mod, "hix2_batched_dense_multi"),
        .batched_softcap_argmax = try device.getKernel(common_mod, "hix2_batched_softcap_argmax"),
    };
}

pub const PrefillWorkspace = struct {
    arena: ArenaMod.VramArena,
    max_chunk: usize,
    tokens_s: ArenaMod.VramSlice,
    vis_pos_s: ArenaMod.VramSlice,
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
    attn_out_s: ArenaMod.VramSlice,
    split_o_s: ArenaMod.VramSlice,
    split_m_s: ArenaMod.VramSlice,
    split_l_s: ArenaMod.VramSlice,
    o_out_s: ArenaMod.VramSlice,
    post_attn_s: ArenaMod.VramSlice,
    ln2_s: ArenaMod.VramSlice,
    router_ids_s: ArenaMod.VramSlice,
    router_wts_s: ArenaMod.VramSlice,
    pred_rids_s: ArenaMod.VramSlice,
    pred_rwts_s: ArenaMod.VramSlice,
    sorted_ids_s: ArenaMod.VramSlice,
    cta_info_s: ArenaMod.VramSlice,
    num_ctas_s: ArenaMod.VramSlice,
    x_i8_s: ArenaMod.VramSlice,
    x_sc_s: ArenaMod.VramSlice,
    gu_s: ArenaMod.VramSlice,
    expert_outs_s: ArenaMod.VramSlice,
    out_tok_s: ArenaMod.VramSlice,
    argmax_val_s: ArenaMod.VramSlice,
    argmax_idx_s: ArenaMod.VramSlice,
    argmax_part_val_s: ArenaMod.VramSlice,
    argmax_part_idx_s: ArenaMod.VramSlice,
    verify_out_toks_s: ArenaMod.VramSlice,
    verify_logits_s: ArenaMod.VramSlice,
    verify_taps_s: ArenaMod.VramSlice,
    active_experts_s: ArenaMod.VramSlice,
    expert_offsets_s: ArenaMod.VramSlice,
    expert_pairs_s: ArenaMod.VramSlice,
    num_active_s: ArenaMod.VramSlice,
    moe_x_f16_s: ArenaMod.VramSlice,
    max_tiles_w13: u32,
    max_tiles_w2: u32,
    max_tiles_dec_w13: u32,
    max_tiles_dec_w2: u32,
    prof: ?*prof_mod.ProfSession = null,

    pub fn init(device: hal.DeviceHAL, kind: hal.MemKind, max_chunk: usize, m: *const decode.MegaModel) !PrefillWorkspace {
        const H = cfg.hidden_size;
        const nh = m.num_heads;
        const nkv = m.num_kv_heads;
        const D = cfg.head_dim;
        const q_ch = nh * D;
        const kv_ch = nkv * D;
        const inter = m.inter_local;
        const nh_sink_pad = (nh + 3) & ~@as(usize, 3);
        const top_k = cfg.num_experts_per_tok;
        const pairs = max_chunk * top_k;
        const emod: usize = m.expert_mod;
        const max_ctas = (pairs + 15) / 16 + emod;
        const v_size: usize = m.vocab_local;

        const max_rot_cols: usize = @max(@as(usize, H), @as(usize, m.tp_k_pad));
        const exact_bytes: usize =
            1_048_576 * @sizeOf(u32) +
            max_chunk * @sizeOf(u32) +
            max_chunk * H * @sizeOf(f32) * 4 +
            10 * max_chunk * H * @sizeOf(f32) * 2 +
            4 * max_chunk * H * @sizeOf(f32) +
            3 * max_chunk * H * @sizeOf(f32) +
            3 * max_chunk * 2 * H * @sizeOf(u16) +
            3 * max_chunk * cfg.loop_gate_rank * @sizeOf(f32) +
            3 * max_chunk * H * @sizeOf(u16) +
            max_chunk * (2 * q_ch + 2 * kv_ch + nh * cfg.d_rel + 2 * H) * @sizeOf(u16) +
            max_chunk * (nh_sink_pad + 2 * nkv * 4 + H) * @sizeOf(f32) +
            abi.HIX2_PREFILL_MAX_SPLITS * max_chunk * nh * (2 + D) * @sizeOf(f32) +
            pairs * (@sizeOf(u32) + @sizeOf(f32) + @sizeOf(i32) + H + @sizeOf(f32) + 2 * inter * 2 + H * 2) +
            max_ctas * @sizeOf(abi.Hix2MoeCtaInfo) +
            (2 * emod + 2 + pairs) * @sizeOf(u32) +
            pairs * max_rot_cols * @sizeOf(u16) +
            8 * v_size * @sizeOf(f32) +
            8 * (@sizeOf(f32) + @sizeOf(u32)) +
            8 * 64 * (@sizeOf(f32) + @sizeOf(u32)) +
            8 * NUM_TAPS * H * @sizeOf(u16) +
            32 * 1024 * 1024;
        var arena = try ArenaMod.VramArena.init(device, m.dev_idx, exact_bytes, kind);
        errdefer arena.deinit(device);

        var mt_w13: u32 = m.max_tiles_a8_w1;
        var mt_w2: u32 = m.max_tiles_a8_w2;
        var mt_dec_w13: u32 = m.max_tiles_dec_w1;
        var mt_dec_w2: u32 = m.max_tiles_dec_w2;
        if (m.has_host_weights) {
            for (0..emod) |e| {
                const dw13 = m.packed_experts[e].desc_w13;
                const tw13 = (dw13.c3 + 511) / 512 + (dw13.c4 + 511) / 512 + (dw13.c2 + 511) / 512;
                if (tw13 > mt_w13) mt_w13 = tw13;
                const tdw13 = (dw13.c3 + 63) / 64 + (dw13.c4 + 63) / 64 + (dw13.c2 + 63) / 64;
                if (tdw13 > mt_dec_w13) mt_dec_w13 = tdw13;
                const dw2 = m.packed_experts[e].desc_w2;
                const tw2 = (dw2.c3 + 511) / 512 + (dw2.c4 + 511) / 512 + (dw2.c2 + 511) / 512;
                if (tw2 > mt_w2) mt_w2 = tw2;
                const tdw2 = (dw2.c3 + 63) / 64 + (dw2.c4 + 63) / 64 + (dw2.c2 + 63) / 64;
                if (tdw2 > mt_dec_w2) mt_dec_w2 = tdw2;
            }
        }

        return .{
            .arena = arena,
            .max_chunk = max_chunk,
            .tokens_s = try arena.alloc(1_048_576 * @sizeOf(u32), 64),
            .vis_pos_s = try arena.alloc(max_chunk * @sizeOf(u32), 64),
            .hidden_s = try arena.alloc(max_chunk * H * @sizeOf(f32), 64),
            .pre_hidden_s = try arena.alloc(max_chunk * H * @sizeOf(f32), 64),
            .prev_hidden_s = try arena.alloc(max_chunk * H * @sizeOf(f32), 64),
            .residual_s = try arena.alloc(max_chunk * H * @sizeOf(f32), 64),
            .block_states_s = try arena.alloc(10 * max_chunk * H * @sizeOf(f32), 64),
            .prev_blocks_s = try arena.alloc(10 * max_chunk * H * @sizeOf(f32), 64),
            .messages_s = try arena.alloc(4 * max_chunk * H * @sizeOf(f32), 64),
            .ar_qkv_s = try arena.alloc(3 * max_chunk * H * @sizeOf(f32), 64),
            .cat_s = try arena.alloc(3 * max_chunk * 2 * H * @sizeOf(u16), 64),
            .msg_glow_s = try arena.alloc(3 * max_chunk * cfg.loop_gate_rank * @sizeOf(f32), 64),
            .hq_s = try arena.alloc(3 * max_chunk * H * @sizeOf(u16), 64),
            .q_raw_s = try arena.alloc(max_chunk * q_ch * @sizeOf(u16), 64),
            .k_raw_s = try arena.alloc(max_chunk * kv_ch * @sizeOf(u16), 64),
            .v_raw_s = try arena.alloc(max_chunk * kv_ch * @sizeOf(u16), 64),
            .gate_raw_s = try arena.alloc(max_chunk * q_ch * @sizeOf(u16), 64),
            .rel_raw_s = try arena.alloc(max_chunk * nh * cfg.d_rel * @sizeOf(u16), 64),
            .sinks_s = try arena.alloc(max_chunk * nh_sink_pad * @sizeOf(f32), 64),
            .dyn_k_s = try arena.alloc(max_chunk * nkv * 4 * @sizeOf(f32), 64),
            .dyn_v_s = try arena.alloc(max_chunk * nkv * 4 * @sizeOf(f32), 64),
            .attn_out_s = try arena.alloc(max_chunk * q_ch * @sizeOf(u16), 64),
            .split_o_s = try arena.alloc(abi.HIX2_PREFILL_MAX_SPLITS * max_chunk * nh * D * @sizeOf(f32), 64),
            .split_m_s = try arena.alloc(abi.HIX2_PREFILL_MAX_SPLITS * max_chunk * nh * @sizeOf(f32), 64),
            .split_l_s = try arena.alloc(abi.HIX2_PREFILL_MAX_SPLITS * max_chunk * nh * @sizeOf(f32), 64),
            .o_out_s = try arena.alloc(max_chunk * H * @sizeOf(u16), 64),
            .post_attn_s = try arena.alloc(max_chunk * H * @sizeOf(f32), 64),
            .ln2_s = try arena.alloc(max_chunk * H * @sizeOf(u16), 64),
            .router_ids_s = try arena.alloc(pairs * @sizeOf(u32), 64),
            .router_wts_s = try arena.alloc(pairs * @sizeOf(f32), 64),
            .pred_rids_s = try arena.alloc(top_k * @sizeOf(u32), 64),
            .pred_rwts_s = try arena.alloc(top_k * @sizeOf(f32), 64),
            .sorted_ids_s = try arena.alloc(pairs * @sizeOf(i32), 64),
            .cta_info_s = try arena.alloc(max_ctas * @sizeOf(abi.Hix2MoeCtaInfo), 64),
            .num_ctas_s = try arena.alloc(@sizeOf(u32), 64),
            .x_i8_s = try arena.alloc(pairs * H, 64),
            .x_sc_s = try arena.alloc(pairs * @sizeOf(f32), 64),
            .gu_s = try arena.alloc(pairs * 2 * inter * @sizeOf(u16), 64),
            .expert_outs_s = try arena.alloc(pairs * H * @sizeOf(u16), 64),
            .out_tok_s = try arena.alloc(@sizeOf(u32), 64),
            .argmax_val_s = try arena.alloc(8 * @sizeOf(f32), 64),
            .argmax_idx_s = try arena.alloc(8 * @sizeOf(u32), 64),
            .argmax_part_val_s = try arena.alloc(8 * 64 * @sizeOf(f32), 64),
            .argmax_part_idx_s = try arena.alloc(8 * 64 * @sizeOf(u32), 64),
            .verify_out_toks_s = try arena.alloc(8 * @sizeOf(u32), 64),
            .verify_logits_s = try arena.alloc(8 * v_size * @sizeOf(f32), 64),
            .verify_taps_s = try arena.alloc(8 * NUM_TAPS * H * @sizeOf(u16), 64),
            .active_experts_s = try arena.alloc(emod * @sizeOf(u32), 64),
            .expert_offsets_s = try arena.alloc((emod + 1) * @sizeOf(u32), 64),
            .expert_pairs_s = try arena.alloc(pairs * @sizeOf(u32), 64),
            .num_active_s = try arena.alloc(@sizeOf(u32), 64),
            .moe_x_f16_s = try arena.alloc(pairs * max_rot_cols * @sizeOf(u16), 64),
            .max_tiles_w13 = mt_w13,
            .max_tiles_w2 = mt_w2,
            .max_tiles_dec_w13 = mt_dec_w13,
            .max_tiles_dec_w2 = mt_dec_w2,
            .prof = null,
        };
    }

    fn emitProfPhase(
        prof_opt: ?*prof_mod.ProfSession,
        dev: hal.DeviceHAL,
        q: hal.QueueHandle,
        phase: prof_mod.PhaseId,
    ) !void {
        const p = prof_opt orelse return;
        if (!p.wantPhases()) return;
        const ps = p.allocPhaseSignal(phase) orelse return;
        try dev.submitBarrierEx(q, &.{}, ps, .{ .barrier = true, .acquire = .none, .release = .agent, .suppress_doorbell = true });
    }

    pub fn deinit(self: *PrefillWorkspace, device: hal.DeviceHAL) void {
        self.arena.deinit(device);
    }
};

pub fn computePrefillL3Splits(pos_start: u32, cur_m: u32, window: u32, nkv: u32, cu_count: u32, kv_mode: PagerMod.KvCacheMode) struct { num_splits: u32, tiles_per_split: u32 } {
    if (window > 0) return .{ .num_splits = 1, .tiles_per_split = 0 };
    const t1: u32 = (pos_start + cur_m + 63) / 64;
    if (t1 <= 32) return .{ .num_splits = 1, .tiles_per_split = 0 };
    const cu_target: u32 = if (cu_count > 0) cu_count else 72;
    const is_rdna3 = cu_target >= 96;
    const l3_min: u32 = if (is_rdna3) blk: {
        if (t1 <= 256) break :blk 4;
        if (t1 < 512) break :blk 8;
        break :blk if (kv_mode == .fp16) 16 else 12;
    } else blk: {
        if (t1 <= 256) break :blk if (kv_mode == .int8_per32) 2 else 4;
        if (t1 < 1024) break :blk if (kv_mode == .int8_per32) 4 else 8;
        break :blk 8;
    };
    const q_tiles: u32 = (cur_m + 15) / 16;
    const base_ctas: u32 = @max(@as(u32, 1), q_tiles * @max(@as(u32, 1), nkv));
    const cu_splits: u32 = (cu_target + base_ctas - 1) / base_ctas;
    const max_useful: u32 = @max(@as(u32, 1), t1 / 8);
    const arch_cap: u32 = if (!is_rdna3 and t1 < 1024) @max(@as(u32, 8), cu_splits) else abi.HIX2_PREFILL_MAX_SPLITS;
    const num_splits: u32 = @min(abi.HIX2_PREFILL_MAX_SPLITS, @min(arch_cap, @min(max_useful, @max(l3_min, cu_splits))));
    const tps: u32 = (t1 + num_splits - 1) / num_splits;
    return .{ .num_splits = num_splits, .tiles_per_split = tps };
}

pub fn submitDenseGemm(
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    k: Phase3Kernels,
    m_tokens: u32,
    k_cols: u32,
    segs_in: []const abi.Hix2DenseGemmSeg,
    force_64x128: bool,
) !void {
    return submitDenseGemmEx(device, q, k, m_tokens, k_cols, segs_in, force_64x128, q_pipe);
}

pub fn submitDenseGemmEx(
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    k: Phase3Kernels,
    m_tokens: u32,
    k_cols: u32,
    segs_in: []const abi.Hix2DenseGemmSeg,
    force_64x128: bool,
    opts: hal.DispatchOpts,
) !void {
    const gk = k.dense_gemm_k orelse dense_gemm.Kernels{ .g128 = k.dense_gemm_128x128, .g64 = k.dense_gemm_64x128 };
    try dense_gemm.submitEx(device, q, gk, m_tokens, k_cols, segs_in, force_64x128, opts);
}

pub fn submitDenseGemmWithPartial(
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    dev_idx: u32,
    k: Phase3Kernels,
    m_tokens: u32,
    k_cols: u32,
    segs_in: []const abi.Hix2DenseGemmSeg,
    force_64x128: bool,
    partial_opt: ?dense_gemm.PartialBuf,
    opts: hal.DispatchOpts,
) !void {
    const gk = k.dense_gemm_k orelse dense_gemm.Kernels{ .g128 = k.dense_gemm_128x128, .g64 = k.dense_gemm_64x128 };
    _ = try dense_gemm.submitExWithSplitK(device, q, dev_idx, gk, m_tokens, k_cols, segs_in, force_64x128, partial_opt, null, opts);
}

// ---------------------------------------------------------------------------
// Chunked 48-Visit Prefill Execution Engine
// ---------------------------------------------------------------------------

pub const ConvStateSnapshot = struct {
    k_states: [PagerMod.NUM_VISITS][]u8,
    v_states: [PagerMod.NUM_VISITS][]u8,
    attn_states: [PagerMod.NUM_VISITS][]u8,
    mlp_states: [PagerMod.NUM_VISITS][]u8,

    pub fn init(allocator: std.mem.Allocator, m: *const decode.MegaModel) !ConvStateSnapshot {
        var snap: ConvStateSnapshot = undefined;
        var inited: usize = 0;
        errdefer {
            for (0..inited) |v| {
                allocator.free(snap.k_states[v]);
                allocator.free(snap.v_states[v]);
                allocator.free(snap.attn_states[v]);
                allocator.free(snap.mlp_states[v]);
            }
        }
        for (0..PagerMod.NUM_VISITS) |v| {
            snap.k_states[v] = try allocator.alloc(u8, m.pager.k_state_slices[v].size);
            snap.v_states[v] = try allocator.alloc(u8, m.pager.v_state_slices[v].size);
            snap.attn_states[v] = try allocator.alloc(u8, m.pager.attn_state_slices[v].size);
            snap.mlp_states[v] = try allocator.alloc(u8, m.pager.mlp_state_slices[v].size);
            inited = v + 1;
        }
        return snap;
    }

    pub fn deinit(self: *ConvStateSnapshot, allocator: std.mem.Allocator) void {
        for (0..PagerMod.NUM_VISITS) |v| {
            allocator.free(self.k_states[v]);
            allocator.free(self.v_states[v]);
            allocator.free(self.attn_states[v]);
            allocator.free(self.mlp_states[v]);
        }
    }

    pub fn save(self: *ConvStateSnapshot, m: *const decode.MegaModel) !void {
        for (0..PagerMod.NUM_VISITS) |v| {
            try m.arena.copyOut(m.device, self.k_states[v], m.pager.k_state_slices[v]);
            try m.arena.copyOut(m.device, self.v_states[v], m.pager.v_state_slices[v]);
            try m.arena.copyOut(m.device, self.attn_states[v], m.pager.attn_state_slices[v]);
            try m.arena.copyOut(m.device, self.mlp_states[v], m.pager.mlp_state_slices[v]);
        }
    }

    pub fn restore(self: *const ConvStateSnapshot, m: *decode.MegaModel) !void {
        for (0..PagerMod.NUM_VISITS) |v| {
            try m.arena.copyIn(m.device, m.pager.k_state_slices[v], self.k_states[v]);
            try m.arena.copyIn(m.device, m.pager.v_state_slices[v], self.v_states[v]);
            try m.arena.copyIn(m.device, m.pager.attn_state_slices[v], self.attn_states[v]);
            try m.arena.copyIn(m.device, m.pager.mlp_state_slices[v], self.mlp_states[v]);
        }
    }
};

fn runPrefillChunkCore(
    m: *decode.MegaModel,
    ws: *PrefillWorkspace,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    k: Phase3Kernels,
    kv_mode: PagerMod.KvCacheMode,
    tok_va: u64,
    pos: usize,
    cur_m: usize,
    capture_last: bool,
    want_last_taps: bool,
    verify_all_logits: bool,
    verify_all_taps: bool,
) !void {
    return runPrefillChunkCoreForSeq(
        m,
        ws,
        q,
        sig,
        k,
        kv_mode,
        0,
        tok_va,
        pos,
        cur_m,
        capture_last,
        want_last_taps,
        verify_all_logits,
        verify_all_taps,
        0,
        0,
        0,
        .{},
        pos,
    );
}

const PrefillLoopState = struct {
    n_blocks: u32 = 0,
    n_pre: u32 = 0,
    n_prev: u32 = 0,
};

fn adjustedVisitDesc(m: *const decode.MegaModel, v: usize, seq_idx: usize, kv_ch: usize) abi.Hix2VisitDesc {
    _ = kv_ch;
    var vis = m.visit_descs[v];
    vis.block_table_va = m.pager.blockTableVaForSeq(v, seq_idx);
    vis.k_state_va = m.pager.kStateVaForSeq(v, seq_idx);
    vis.v_state_va = m.pager.vStateVaForSeq(v, seq_idx);
    vis.attn_state_va = m.pager.attnStateVaForSeq(v, seq_idx);
    vis.mlp_state_va = m.pager.mlpStateVaForSeq(v, seq_idx);
    return vis;
}

fn prefillStageOps(k: Phase3Kernels) visit_ops.StageOps {
    return .{
        .copy_f32 = k.copy_f32,
        .attn_res = k.attn_res,
        .msg_gate_prep = k.msg_gate_prep,
        .msg_gate_mix_norm = k.msg_gate_mix_norm,
        .final_norm_tap = k.final_norm_tap,
        .moe_router_topk8_prefill = k.moe_router_topk8_prefill,
        .dense_gemm_k = k.dense_gemm_k orelse .{ .g128 = k.dense_gemm_128x128, .g64 = k.dense_gemm_64x128 },
        .msg_gate_mix_gv = k.msg_gate_mix_gv,
        .msg_gate_norm_f16 = k.msg_gate_norm_f16,
        .moe_router_logits = k.moe_router_logits,
        .moe_router_logits_bm64 = k.moe_router_logits_bm64,
        .moe_router_select = k.moe_router_select,
    };
}

fn prefillStageOpsWithPartial(k: Phase3Kernels, ws: *const PrefillWorkspace) visit_ops.StageOps {
    var ops = prefillStageOps(k);
    ops.dense_partial_va = ws.expert_outs_s.va;
    ops.dense_partial_bytes = ws.expert_outs_s.size;
    return ops;
}

fn prefillWsVas(ws: *const PrefillWorkspace) visit_ops.StageWsVas {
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
        .bs_stride_elems = @intCast(ws.max_chunk * cfg.hidden_size),
    };
}

fn submitVisitStageAandB(
    m: *decode.MegaModel,
    ws: *PrefillWorkspace,
    q: hal.QueueHandle,
    k: Phase3Kernels,
    v: usize,
    cur_m: usize,
    capture_last: bool,
    want_last_taps: bool,
    verify_all_taps: bool,
    lst: *PrefillLoopState,
) !void {
    const H = cfg.hidden_size;
    const nh = m.num_heads;
    const nkv = m.num_kv_heads;
    const cur_m_u32: u32 = @intCast(cur_m);
    const h_grid: u32 = (H + 255) / 256;
    const ve = PagerMod.VISIT_TABLE[v];
    const lay = &m.layer_descs[ve.layer_idx];
    const ops = prefillStageOpsWithPartial(k, ws);
    const ws_vas = prefillWsVas(ws);

    try visit_ops.submitPreLoopMessages(
        m.device,
        q,
        ops,
        ws_vas,
        m.visit_descs[v].msg_query_va,
        v,
        cur_m_u32,
        ve.has_msgs,
        &lst.n_blocks,
        &lst.n_pre,
        &lst.n_prev,
    );

    if (ve.tap_slot != abi.HIX2_TAP_NONE) {
        if (verify_all_taps) {
            for (0..cur_m) |ti| {
                const cap = CaptureTapArgs{
                    .src_f32_va = ws.hidden_s.va + @as(u64, ti) * H * @sizeOf(f32),
                    .dst_bf16_va = ws.verify_taps_s.va + (@as(u64, ti) * NUM_TAPS + ve.tap_slot) * H * @sizeOf(u16),
                    .hidden_size = H,
                    .pad = 0,
                };
                try m.device.submitKernelEx(q, k.capture_tap_bf16, .{ h_grid, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&cap), null, if (ti == 0) q_pipe else q_par);
            }
        } else if (capture_last and want_last_taps) {
            const cap = CaptureTapArgs{
                .src_f32_va = ws.hidden_s.va + @as(u64, cur_m - 1) * H * @sizeOf(f32),
                .dst_bf16_va = m.taps_bf16_slice.va + @as(u64, ve.tap_slot) * H * @sizeOf(u16),
                .hidden_size = H,
                .pad = 0,
            };
            try m.device.submitKernelEx(q, k.capture_tap_bf16, .{ h_grid, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&cap), null, q_pipe);
        }
    }

    try visit_ops.submitVisitStageAandB(.prefill, m.device, q, ops, ws_vas, lay, v, cur_m_u32, nh, nkv, false, lst.n_blocks);
}

fn submitVisitPreD1(
    m: *decode.MegaModel,
    ws: *PrefillWorkspace,
    q: hal.QueueHandle,
    k: Phase3Kernels,
    kv_mode: PagerMod.KvCacheMode,
    seq_idx: usize,
    v: usize,
    pos_u32: u32,
    cur_m: usize,
    capture_last: bool,
    want_last_taps: bool,
    verify_all_taps: bool,
    lst: *PrefillLoopState,
) !void {
    const H = cfg.hidden_size;
    const nh = m.num_heads;
    const nkv = m.num_kv_heads;
    const D = cfg.head_dim;
    const q_ch = nh * D;
    const kv_ch = nkv * D;
    const cur_m_u32: u32 = @intCast(cur_m);
    const ve = PagerMod.VISIT_TABLE[v];
    const lay = &m.layer_descs[ve.layer_idx];
    const vis = adjustedVisitDesc(m, v, seq_idx, kv_ch);

    try submitVisitStageAandB(m, ws, q, k, v, cur_m, capture_last, want_last_taps, verify_all_taps, lst);

    // Stage C1: Paged KV Prep + State Commit
    const kp = abi.Hix2PrefillKvPrepArgs{
        .k_raw_va = ws.k_raw_s.va,
        .v_raw_va = ws.v_raw_s.va,
        .k_state_va = vis.k_state_va,
        .v_state_va = vis.v_state_va,
        .k_w_va = lay.k_conv_w_va,
        .v_w_va = lay.v_conv_w_va,
        .dyn_k_va = ws.dyn_k_s.va,
        .dyn_v_va = ws.dyn_v_s.va,
        .kv_pool_va = vis.kv_pool_va,
        .block_table_va = vis.block_table_va,
        .m_tokens = cur_m_u32,
        .num_kv_heads = nkv,
        .head_dim = D,
        .is_dynamic = if (lay.is_sliding == 0) 1 else 0,
        .seq_pos_start = pos_u32,
        .window = ve.window,
        .kv_mode = @backingInt(kv_mode),
        .block_size = PagerMod.BLOCK_SIZE,
        .qk_clip = cfg.qk_l2_clip_threshold,
        .rms_eps = cfg.rms_norm_eps,
    };
    try m.device.submitKernelEx(q, k.kv_prep_paged, .{ nkv, cur_m_u32, 1 }, .{ D, 1, 1 }, 0, std.mem.asBytes(&kp), null, q_pipe);

    const kvc = abi.Hix2PrefillKvStateCommitArgs{
        .k_raw_va = ws.k_raw_s.va,
        .v_raw_va = ws.v_raw_s.va,
        .k_state_va = vis.k_state_va,
        .v_state_va = vis.v_state_va,
        .m_tokens = cur_m_u32,
        .num_kv_heads = nkv,
        .head_dim = D,
        .pad = 0,
    };
    try m.device.submitKernelEx(q, k.kv_state_commit, .{ nkv, 1, 1 }, .{ D, 1, 1 }, 0, std.mem.asBytes(&kvc), null, q_pipe);

    // Stage C2+C3: Tiled FlashAttention (Infinity Cache L3 Split-KV for long full-attention contexts)
    const q_tiles: u32 = (cur_m_u32 + 15) / 16;
    const l3_cfg = computePrefillL3Splits(pos_u32, cur_m_u32, ve.window, nkv, m.mega_ctas, kv_mode);
    if (l3_cfg.num_splits == 1) {
        const at_args = abi.Hix2PrefillAttnArgs{
            .q_raw_va = ws.q_raw_s.va,
            .q_scale_va = lay.q_scale_va,
            .rel_raw_va = ws.rel_raw_s.va,
            .rel_scale_va = lay.rel_scale_va,
            .rel_proj_t_va = lay.rel_proj_t_va,
            .sinks_va = ws.sinks_s.va,
            .gate_raw_va = ws.gate_raw_s.va,
            .kv_pool_va = vis.kv_pool_va,
            .block_table_va = vis.block_table_va,
            .out_va = ws.attn_out_s.va,
            .m_tokens = cur_m_u32,
            .seq_pos_start = pos_u32,
            .num_heads = nh,
            .num_kv_heads = nkv,
            .head_dim = D,
            .d_rel = cfg.d_rel,
            .rel_extent = cfg.rel_extent,
            .window = ve.window,
            .kv_mode = @backingInt(kv_mode),
            .block_size = PagerMod.BLOCK_SIZE,
            .qk_clip = cfg.qk_l2_clip_threshold,
            .rel_clip = cfg.rel_l2_clip_threshold,
            .log_alpha = cfg.log_scaling_alpha,
            .log_n_floor = @floatFromInt(cfg.log_scaling_n_floor),
            .out_stride = q_ch,
            .pad = 0,
        };
        const attn_k = if (kv_mode == .fp16) k.attn_tiled_fp16 else k.attn_tiled_i8;
        try m.device.submitKernelEx(q, attn_k, .{ q_tiles, nkv, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&at_args), null, q_pipe);
    } else {
        const sp_args = abi.Hix2PrefillAttnSplitArgs{
            .q_raw_va = ws.q_raw_s.va,
            .q_scale_va = lay.q_scale_va,
            .rel_raw_va = ws.rel_raw_s.va,
            .rel_scale_va = lay.rel_scale_va,
            .rel_proj_t_va = lay.rel_proj_t_va,
            .sinks_va = ws.sinks_s.va,
            .gate_raw_va = ws.gate_raw_s.va,
            .kv_pool_va = vis.kv_pool_va,
            .block_table_va = vis.block_table_va,
            .out_va = ws.attn_out_s.va,
            .split_o_va = ws.split_o_s.va,
            .split_m_va = ws.split_m_s.va,
            .split_l_va = ws.split_l_s.va,
            .m_tokens = cur_m_u32,
            .seq_pos_start = pos_u32,
            .num_heads = nh,
            .num_kv_heads = nkv,
            .head_dim = D,
            .d_rel = cfg.d_rel,
            .rel_extent = cfg.rel_extent,
            .window = ve.window,
            .kv_mode = @backingInt(kv_mode),
            .block_size = PagerMod.BLOCK_SIZE,
            .qk_clip = cfg.qk_l2_clip_threshold,
            .rel_clip = cfg.rel_l2_clip_threshold,
            .log_alpha = cfg.log_scaling_alpha,
            .log_n_floor = @floatFromInt(cfg.log_scaling_n_floor),
            .out_stride = q_ch,
            .num_splits = l3_cfg.num_splits,
            .tiles_per_split = l3_cfg.tiles_per_split,
            .pad = 0,
        };
        const split_k = if (kv_mode == .fp16) k.attn_l3_split_fp16 else k.attn_l3_split_i8;
        try m.device.submitKernelEx(q, split_k, .{ q_tiles, nkv, l3_cfg.num_splits }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&sp_args), null, q_pipe);

        const cb_args = abi.Hix2PrefillAttnCombineArgs{
            .split_o_va = ws.split_o_s.va,
            .split_m_va = ws.split_m_s.va,
            .split_l_va = ws.split_l_s.va,
            .sinks_va = ws.sinks_s.va,
            .gate_raw_va = ws.gate_raw_s.va,
            .out_va = ws.attn_out_s.va,
            .m_tokens = cur_m_u32,
            .num_heads = nh,
            .head_dim = D,
            .num_splits = l3_cfg.num_splits,
            .out_stride = q_ch,
            .pad = 0,
        };
        try m.device.submitKernelEx(q, k.attn_l3_combine, .{ cur_m_u32, nh, 1 }, .{ 32, 1, 1 }, 0, std.mem.asBytes(&cb_args), null, q_pipe);
    }

    // Stage D1: O_proj
    const o_seg = [_]abi.Hix2DenseGemmSeg{
        .{ .x_va = ws.attn_out_s.va, .w_va = lay.w_o_va, .out_va = ws.o_out_s.va, .g_begin = 0, .g_end = 0, .n_rows = H, .ldx = q_ch, .ldo = H, .out_f32 = 0 },
    };
    try submitDenseGemmWithPartial(m.device, q, m.dev_idx, k, cur_m_u32, q_ch, &o_seg, false, .{ .va = ws.expert_outs_s.va, .bytes = ws.expert_outs_s.size }, q_pipe);
}

fn submitVisitD2ToRouter(
    m: *decode.MegaModel,
    ws: *PrefillWorkspace,
    q: hal.QueueHandle,
    k: Phase3Kernels,
    seq_idx: usize,
    v: usize,
    pos_u32: u32,
    cur_m: usize,
    lst: *PrefillLoopState,
) !void {
    const H = cfg.hidden_size;
    const kv_ch = m.num_kv_heads * cfg.head_dim;
    const cur_m_u32: u32 = @intCast(cur_m);
    const bs_stride: u32 = @intCast(ws.max_chunk * H);
    const h_grid: u32 = (H + 255) / 256;
    const m32_grid: u32 = (cur_m_u32 + 31) / 32;
    const ve = PagerMod.VISIT_TABLE[v];
    const lay = &m.layer_descs[ve.layer_idx];
    const vis = adjustedVisitDesc(m, v, seq_idx, kv_ch);

    // Stage D2: post_attn_sconv + block boundary + residual
    const scr = abi.Hix2PrefillSconvResArgs{
        .o_out_va = ws.o_out_s.va,
        .attn_state_va = vis.attn_state_va,
        .conv_w_va = lay.post_attn_conv_w_va,
        .post_attn_va = ws.post_attn_s.va,
        .hidden_va = ws.hidden_s.va,
        .residual_va = ws.residual_s.va,
        .block_states_va = ws.block_states_s.va,
        .m_tokens = cur_m_u32,
        .hidden_size = H,
        .seq_pos_start = pos_u32,
        .is_boundary = lay.is_boundary,
        .n_blocks = lst.n_blocks,
        .block_stride_elems = bs_stride,
    };
    try m.device.submitKernelEx(q, k.sconv_residual, .{ h_grid, m32_grid, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&scr), null, q_pipe);
    const scom = SconvCommitArgs{ .src_va = ws.o_out_s.va, .state_f32_va = vis.attn_state_va, .m_tokens = cur_m_u32, .hidden_size = H };
    try m.device.submitKernelEx(q, k.sconv_state_commit_f16, .{ h_grid, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&scom), null, q_pipe);

    if (lay.is_boundary != 0) lst.n_blocks += 1;
    try submitVisitD3AndRouter(m, ws, q, k, v, cur_m, lst.n_blocks);
}

fn submitVisitLookaheadRouterPrefill(
    m: *decode.MegaModel,
    ws: *const PrefillWorkspace,
    q: hal.QueueHandle,
    k: Phase3Kernels,
    v: usize,
    row_offset: usize,
) !void {
    const H = cfg.hidden_size;
    const top_k = cfg.num_experts_per_tok;
    const next_lay = &m.layer_descs[PagerMod.VISIT_TABLE[v + 1].layer_idx];
    const pred_rtr = abi.Hix2RouterPrefillArgs{
        .x_va = ws.ln2_s.va + @as(u64, row_offset) * H * @sizeOf(u16),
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

fn submitPrefillMoeWeightedSum(
    m: *const decode.MegaModel,
    ws: *const PrefillWorkspace,
    q: hal.QueueHandle,
    k: Phase3Kernels,
    m_tokens: usize,
) !void {
    const H = cfg.hidden_size;
    const top_k = cfg.num_experts_per_tok;
    const m_u32: u32 = @intCast(m_tokens);
    const h_grid: u32 = (H + 255) / 256;
    const m32_grid: u32 = (m_u32 + 31) / 32;
    const mws_k = k.moe_weighted_sum_f32 orelse return error.KernelNotLoaded;
    const mw = MoeWeightedSumF32Args{
        .expert_outs_va = ws.expert_outs_s.va,
        .router_wts_va = ws.router_wts_s.va,
        .out_f32_va = ws.post_attn_s.va,
        .m_tokens = m_u32,
        .hidden_size = H,
        .top_k = top_k,
        .pad = 0,
    };
    try m.device.submitKernelEx(q, mws_k, .{ h_grid, m32_grid, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&mw), null, q_pipe);
}

fn submitVisitD2ToE(
    m: *decode.MegaModel,
    ws: *PrefillWorkspace,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    k: Phase3Kernels,
    seq_idx: usize,
    v: usize,
    pos_u32: u32,
    cur_m: usize,
    lst: *PrefillLoopState,
) !void {
    try submitVisitD2ToRouter(m, ws, q, k, seq_idx, v, pos_u32, cur_m, lst);
    try submitVisitMoEA8Prefill(m, ws, q, sig, k, v, 0, cur_m);
}

fn submitVisitD3AndRouter(
    m: *decode.MegaModel,
    ws: *PrefillWorkspace,
    q: hal.QueueHandle,
    k: Phase3Kernels,
    v: usize,
    cur_m: usize,
    n_blocks: u32,
) !void {
    const ve = PagerMod.VISIT_TABLE[v];
    const lay = &m.layer_descs[ve.layer_idx];
    try visit_ops.submitVisitD3AndRouter(.prefill, m.device, q, prefillStageOpsWithPartial(k, ws), prefillWsVas(ws), lay, v, @intCast(cur_m), false, n_blocks);
}

fn readRouterIdsHost(
    m: *decode.MegaModel,
    ws: *const PrefillWorkspace,
    row_offset: usize,
    count: usize,
) ![]u32 {
    const tk_usize: usize = @intCast(cfg.num_experts_per_tok);
    const rids_len = count * tk_usize;
    if (rids_len > m.host_rids.len) {
        m.host_rids = try m.allocator.realloc(m.host_rids, rids_len);
    }
    const rids_host = m.host_rids[0..rids_len];
    const byte_off = ws.router_ids_s.offset + row_offset * tk_usize * @sizeOf(u32);
    try m.device.copyD2H(std.mem.sliceAsBytes(rids_host), ws.arena.buf, byte_off);
    return rids_host;
}

fn submitVisitMoEA8Prefill(
    m: *decode.MegaModel,
    ws: *PrefillWorkspace,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    k: Phase3Kernels,
    v: usize,
    row_offset: usize,
    count: usize,
) !void {
    return submitVisitMoEA8PrefillEx(m, ws, q, sig, k, v, row_offset, count, q_pipe);
}

fn submitVisitMoEA8PrefillEx(
    m: *decode.MegaModel,
    ws: *PrefillWorkspace,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    k: Phase3Kernels,
    v: usize,
    row_offset: usize,
    count: usize,
    first_opts: hal.DispatchOpts,
) !void {
    if (m.expert_pager) |*ep| {
        const H = cfg.hidden_size;
        const top_k = cfg.num_experts_per_tok;
        const tk_usize: usize = @intCast(top_k);
        const ve = PagerMod.VISIT_TABLE[v];
        const lay = &m.layer_descs[ve.layer_idx];
        const emod = lay.expert_mod;

        const do_lookahead = m.moe_lookahead and count == 1 and (v + 1) < PagerMod.NUM_VISITS and
            PagerMod.VISIT_TABLE[v + 1].layer_idx != ve.layer_idx;
        if (do_lookahead) {
            const next_lay = &m.layer_descs[PagerMod.VISIT_TABLE[v + 1].layer_idx];
            const pred_rtr = abi.Hix2RouterPrefillArgs{
                .x_va = ws.ln2_s.va + @as(u64, row_offset) * H * @sizeOf(u16),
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

        try m.device.submitBarrier(q, &.{}, sig);
        try m.device.waitSignal(q, sig, 10_000_000_000);

        const rids_host = try readRouterIdsHost(m, ws, row_offset, count);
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
            try submitVisitMoEA8PrefillCore(m, ws, q, k, v, row_offset, count, first_opts);
        } else {
            var sub_start: usize = 0;
            while (sub_start < count) {
                if (sub_start > 0) {
                    try m.device.submitBarrier(q, &.{}, sig);
                    try m.device.waitSignal(q, sig, 10_000_000_000);
                }
                const sub = try visit_ops.packNextMoeSubBatch(rids_host, sub_start, count, tk_usize, emod, cap_slots, m.host_uniq_eids);
                try ep.prepareLayerExperts(ve.layer_idx, m.host_uniq_eids[0..sub.uniq_n], q);
                try submitVisitMoEA8PrefillCore(m, ws, q, k, v, row_offset + sub_start, sub.sub_end - sub_start, if (sub_start == 0) first_opts else q_pipe);
                sub_start = sub.sub_end;
            }
        }
        return;
    }

    try submitVisitMoEA8PrefillCore(m, ws, q, k, v, row_offset, count, first_opts);
}

fn submitVisitMoEA8PrefillCore(
    m: *decode.MegaModel,
    ws: *PrefillWorkspace,
    q: hal.QueueHandle,
    k: Phase3Kernels,
    v: usize,
    row_offset: usize,
    count: usize,
    first_opts: hal.DispatchOpts,
) !void {
    const H = cfg.hidden_size;
    const inter = m.inter_local;
    const top_k = cfg.num_experts_per_tok;
    const count_u32: u32 = @intCast(count);
    const ve = PagerMod.VISIT_TABLE[v];
    const lay = &m.layer_descs[ve.layer_idx];
    const emod = lay.expert_mod;

    const rids_off_va = ws.router_ids_s.va + @as(u64, row_offset) * top_k * @sizeOf(u32);
    const ln2_off_va = ws.ln2_s.va + @as(u64, row_offset) * H * @sizeOf(u16);
    const exp_out_off_va = ws.expert_outs_s.va + @as(u64, row_offset) * top_k * H * @sizeOf(u16);

    const pairs_u32: u32 = count_u32 * top_k;
    if (m.moe_prefill_fp16) {
        const moe_fwht = k.moe_fwht_scale orelse return error.KernelNotLoaded;
        const moe_a16_crossover: u32 = 32;
        if (count_u32 > moe_a16_crossover and k.moe_prefill_a16 != null) {
            const a16_k = k.moe_prefill_a16.?;
            const max_ctas: u32 = (pairs_u32 + 31) / 32 + emod;
            const sort_a = abi.Hix2MoeSortTilesArgs{
                .router_ids_va = rids_off_va,
                .sorted_ids_va = ws.sorted_ids_s.va,
                .cta_info_va = ws.cta_info_s.va,
                .num_ctas_va = ws.num_ctas_s.va,
                .m_tokens = count_u32,
                .top_k = top_k,
                .expert_mod = emod,
                .tile_bm = 32,
            };
            try m.device.submitKernelEx(q, k.moe_sort_tiles_prefill, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&sort_a), null, first_opts);

            const fw1 = abi.Hix2BatchedMoeFwhtArgs{
                .x_va = ln2_off_va,
                .experts_desc_va = lay.experts_w13_va,
                .router_ids_va = rids_off_va,
                .y_rot_va = ws.moe_x_f16_s.va,
                .pairs = pairs_u32,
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
            try m.device.submitKernelEx(q, moe_fwht, .{ pairs_u32, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&fw1), null, q_par);

            // Both RDNA2 and RDNA3 tile BN=256 (<= 2 * max_tiles_w13).
            const nt_w13_a16: u32 = ws.max_tiles_w13 * 2;
            const mm1 = abi.Hix2MoePrefillA8Args{
                .x_i8_va = ws.moe_x_f16_s.va,
                .x_sc_va = 0,
                .sorted_ids_va = ws.sorted_ids_s.va,
                .cta_info_va = ws.cta_info_s.va,
                .num_ctas_va = ws.num_ctas_s.va,
                .experts_desc_va = lay.experts_w13_va,
                .out_f16_va = ws.gu_s.va,
                .pairs = pairs_u32,
                .x_src_div = top_k,
                .out_stride = 2 * inter,
                .expert_mod = emod,
            };
            try m.device.submitKernelEx(q, a16_k, .{ max_ctas, nt_w13_a16, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&mm1), null, q_pipe);
            if (lay.experts_w3_va != 0) {
                var mm1_w3 = mm1;
                mm1_w3.experts_desc_va = lay.experts_w3_va;
                try m.device.submitKernelEx(q, a16_k, .{ max_ctas, nt_w13_a16, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&mm1_w3), null, q_par);
            }

            const fw2 = abi.Hix2BatchedMoeFwhtArgs{
                .x_va = ws.gu_s.va,
                .experts_desc_va = lay.experts_w2_va,
                .router_ids_va = rids_off_va,
                .y_rot_va = ws.moe_x_f16_s.va,
                .pairs = pairs_u32,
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
            try m.device.submitKernelEx(q, moe_fwht, .{ pairs_u32, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&fw2), null, q_pipe);

            const nt_w2_a16: u32 = ws.max_tiles_w2 * 2;
            const mm2 = abi.Hix2MoePrefillA8Args{
                .x_i8_va = ws.moe_x_f16_s.va,
                .x_sc_va = 0,
                .sorted_ids_va = ws.sorted_ids_s.va,
                .cta_info_va = ws.cta_info_s.va,
                .num_ctas_va = ws.num_ctas_s.va,
                .experts_desc_va = lay.experts_w2_va,
                .out_f16_va = exp_out_off_va,
                .pairs = pairs_u32,
                .x_src_div = 1,
                .out_stride = H,
                .expert_mod = emod,
            };
            try m.device.submitKernelEx(q, a16_k, .{ max_ctas, nt_w2_a16, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&mm2), null, q_pipe);
            return;
        }

        const moe_grp = k.moe_group orelse return error.KernelNotLoaded;
        const hi2_moe = k.hi2_moe orelse return error.KernelNotLoaded;

        const grp_a = abi.Hix2BatchedMoeGroupArgs{
            .router_ids_va = rids_off_va,
            .active_experts_va = ws.active_experts_s.va,
            .expert_offsets_va = ws.expert_offsets_s.va,
            .expert_pairs_va = ws.expert_pairs_s.va,
            .num_active_va = ws.num_active_s.va,
            .m_batch = count_u32,
            .top_k = top_k,
            .expert_mod = emod,
            .pad = 0,
        };
        try m.device.submitKernelEx(q, moe_grp, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&grp_a), null, first_opts);

        const fw1 = abi.Hix2BatchedMoeFwhtArgs{
            .x_va = ln2_off_va,
            .experts_desc_va = lay.experts_w13_va,
            .router_ids_va = rids_off_va,
            .y_rot_va = ws.moe_x_f16_s.va,
            .pairs = pairs_u32,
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
        try m.device.submitKernelEx(q, moe_fwht, .{ pairs_u32, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&fw1), null, q_par);

        const hm1 = abi.Hix2BatchedHi2MoeArgs{
            .x_rot_va = ws.moe_x_f16_s.va,
            .experts_desc_va = lay.experts_w13_va,
            .active_experts_va = ws.active_experts_s.va,
            .expert_offsets_va = ws.expert_offsets_s.va,
            .expert_pairs_va = ws.expert_pairs_s.va,
            .num_active_va = ws.num_active_s.va,
            .out_f16_va = ws.gu_s.va,
            .out_stride = 2 * inter,
            .max_row_tiles = ws.max_tiles_dec_w13,
            .pad0 = 0,
            .pad1 = 0,
        };
        try m.device.submitKernelEx(q, hi2_moe, .{ ws.max_tiles_dec_w13, emod, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&hm1), null, q_pipe);
        if (lay.experts_w3_va != 0) {
            var hm1_w3 = hm1;
            hm1_w3.experts_desc_va = lay.experts_w3_va;
            try m.device.submitKernelEx(q, hi2_moe, .{ ws.max_tiles_dec_w13, emod, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&hm1_w3), null, q_par);
        }

        const fw2 = abi.Hix2BatchedMoeFwhtArgs{
            .x_va = ws.gu_s.va,
            .experts_desc_va = lay.experts_w2_va,
            .router_ids_va = rids_off_va,
            .y_rot_va = ws.moe_x_f16_s.va,
            .pairs = pairs_u32,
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
        try m.device.submitKernelEx(q, moe_fwht, .{ pairs_u32, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&fw2), null, q_pipe);

        const hm2 = abi.Hix2BatchedHi2MoeArgs{
            .x_rot_va = ws.moe_x_f16_s.va,
            .experts_desc_va = lay.experts_w2_va,
            .active_experts_va = ws.active_experts_s.va,
            .expert_offsets_va = ws.expert_offsets_s.va,
            .expert_pairs_va = ws.expert_pairs_s.va,
            .num_active_va = ws.num_active_s.va,
            .out_f16_va = exp_out_off_va,
            .out_stride = H,
            .max_row_tiles = ws.max_tiles_dec_w2,
            .pad0 = 0,
            .pad1 = 0,
        };
        try m.device.submitKernelEx(q, hi2_moe, .{ ws.max_tiles_dec_w2, emod, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&hm2), null, q_pipe);
        return;
    }

    const use_bm16 = (count <= 96) and (k.moe_prefill_a8_bm16 != null);
    const tile_bm: u32 = if (use_bm16) 16 else 32;
    const moe_k: hal.KernelDesc = if (use_bm16) k.moe_prefill_a8_bm16.? else k.moe_prefill_a8_v8;
    const tiles_w13: u32 = ws.max_tiles_w13;
    const tiles_w2: u32 = ws.max_tiles_w2;
    const max_ctas: u32 = (pairs_u32 + tile_bm - 1) / tile_bm + emod;
    const sort_a = abi.Hix2MoeSortTilesArgs{
        .router_ids_va = rids_off_va,
        .sorted_ids_va = ws.sorted_ids_s.va,
        .cta_info_va = ws.cta_info_s.va,
        .num_ctas_va = ws.num_ctas_s.va,
        .m_tokens = count_u32,
        .top_k = top_k,
        .expert_mod = emod,
        .tile_bm = tile_bm,
    };
    try m.device.submitKernelEx(q, k.moe_sort_tiles_prefill, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&sort_a), null, first_opts);

    const fw1 = abi.Hix2MoeFwhtI8Args{
        .x_va = ln2_off_va,
        .experts_desc_va = lay.experts_w13_va,
        .router_ids_va = rids_off_va,
        .out_i8_va = ws.x_i8_s.va,
        .out_sc_va = ws.x_sc_s.va,
        .pairs = pairs_u32,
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
    try m.device.submitKernelEx(q, k.moe_fwht_i8_prefill, .{ pairs_u32, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&fw1), null, q_par);

    const mm1 = abi.Hix2MoePrefillA8Args{
        .x_i8_va = ws.x_i8_s.va,
        .x_sc_va = ws.x_sc_s.va,
        .sorted_ids_va = ws.sorted_ids_s.va,
        .cta_info_va = ws.cta_info_s.va,
        .num_ctas_va = ws.num_ctas_s.va,
        .experts_desc_va = lay.experts_w13_va,
        .out_f16_va = ws.gu_s.va,
        .pairs = pairs_u32,
        .x_src_div = top_k,
        .out_stride = 2 * inter,
        .expert_mod = emod,
    };
    try m.device.submitKernelEx(q, moe_k, .{ max_ctas, tiles_w13, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&mm1), null, q_pipe);
    if (lay.experts_w3_va != 0) {
        var mm1_w3 = mm1;
        mm1_w3.experts_desc_va = lay.experts_w3_va;
        try m.device.submitKernelEx(q, moe_k, .{ max_ctas, tiles_w13, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&mm1_w3), null, q_par);
    }

    const fw2 = abi.Hix2MoeFwhtI8Args{
        .x_va = ws.gu_s.va,
        .experts_desc_va = lay.experts_w2_va,
        .router_ids_va = rids_off_va,
        .out_i8_va = ws.x_i8_s.va,
        .out_sc_va = ws.x_sc_s.va,
        .pairs = pairs_u32,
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
    try m.device.submitKernelEx(q, k.moe_fwht_i8_prefill, .{ pairs_u32, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&fw2), null, q_pipe);

    const mm2 = abi.Hix2MoePrefillA8Args{
        .x_i8_va = ws.x_i8_s.va,
        .x_sc_va = ws.x_sc_s.va,
        .sorted_ids_va = ws.sorted_ids_s.va,
        .cta_info_va = ws.cta_info_s.va,
        .num_ctas_va = ws.num_ctas_s.va,
        .experts_desc_va = lay.experts_w2_va,
        .out_f16_va = exp_out_off_va,
        .pairs = pairs_u32,
        .x_src_div = 1,
        .out_stride = H,
        .expert_mod = emod,
    };
    try m.device.submitKernelEx(q, moe_k, .{ max_ctas, tiles_w2, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&mm2), null, q_pipe);
}

fn submitVisitD3ToMoE(
    m: *decode.MegaModel,
    ws: *PrefillWorkspace,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    k: Phase3Kernels,
    v: usize,
    cur_m: usize,
    n_blocks: u32,
) !void {
    try submitVisitD3AndRouter(m, ws, q, k, v, cur_m, n_blocks);
    try submitVisitMoEA8Prefill(m, ws, q, sig, k, v, 0, cur_m);
}

fn submitSampleOrArgmax(
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    k: Phase3Kernels,
    logits_va: u64,
    out_tok_va: u64,
    vocab_size: u32,
    sampling: SamplingParams,
    sample_step: usize,
    end_sig: ?*hal.Signal,
    opts: hal.DispatchOpts,
) !void {
    if (sampling.temperature > 0.0) {
        const sm_k = k.sample_logits orelse return error.KernelNotLoaded;
        const s_args = abi.Hix2SampleLogitsArgs{
            .logits_va = logits_va,
            .out_tok_va = out_tok_va,
            .vocab_size = vocab_size,
            .top_k = sampling.top_k,
            .softcap = SOFTCAP,
            .temperature = sampling.temperature,
            .top_p = sampling.top_p,
            .rand_u01 = randU01FromSeed(sampling.seed, sample_step),
        };
        try device.submitKernelEx(q, sm_k, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&s_args), end_sig, opts);
    } else {
        const sc_args = abi.Hix2SoftcapArgmaxArgs{
            .logits_va = logits_va,
            .out_tok_va = out_tok_va,
            .vocab_size = vocab_size,
            .softcap = SOFTCAP,
        };
        try device.submitKernelEx(q, k.softcap_argmax, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&sc_args), end_sig, opts);
    }
}

pub fn submitTwoStageArgmax(
    device: hal.DeviceHAL,
    q: hal.QueueHandle,
    part_k: hal.KernelDesc,
    final_k: hal.KernelDesc,
    logits_base_va: u64,
    logits_stride_elems: u64,
    part_val_va: u64,
    part_idx_va: u64,
    out_tok_base_va: u64,
    out_val_base_va: u64,
    vocab_size: u32,
    n_rows: usize,
    softcap: f32,
    end_sig: ?*hal.Signal,
    opts1: hal.DispatchOpts,
) !void {
    const n_parts: u32 = @min(@as(u32, 64), (vocab_size + 1023) / 1024);
    for (0..n_rows) |ti| {
        const p_args = abi.Hix2SoftcapArgmaxPartArgs{
            .logits_va = logits_base_va + @as(u64, ti) * logits_stride_elems * 4,
            .part_val_va = part_val_va + @as(u64, ti) * 64 * 4,
            .part_idx_va = part_idx_va + @as(u64, ti) * 64 * 4,
            .vocab_size = vocab_size,
            .softcap = softcap,
        };
        try device.submitKernelEx(
            q,
            part_k,
            .{ n_parts, 1, 1 },
            .{ 256, 1, 1 },
            0,
            std.mem.asBytes(&p_args),
            null,
            if (ti == 0) .{ .barrier = opts1.barrier, .flush_doorbell = false } else .{ .barrier = false, .flush_doorbell = false },
        );
    }
    for (0..n_rows) |ti| {
        const f_args = abi.Hix2SoftcapArgmaxFinalArgs{
            .part_val_va = part_val_va + @as(u64, ti) * 64 * 4,
            .part_idx_va = part_idx_va + @as(u64, ti) * 64 * 4,
            .out_tok_va = out_tok_base_va + @as(u64, ti) * 4,
            .out_val_va = if (out_val_base_va != 0) out_val_base_va + @as(u64, ti) * 4 else 0,
            .num_parts = n_parts,
            .pad = 0,
        };
        const is_last = (ti + 1 == n_rows);
        try device.submitKernelEx(
            q,
            final_k,
            .{ 1, 1, 1 },
            .{ 256, 1, 1 },
            0,
            std.mem.asBytes(&f_args),
            if (is_last) end_sig else null,
            .{ .barrier = (ti == 0), .flush_doorbell = is_last and opts1.flush_doorbell },
        );
    }
}

fn submitFinalAttnResAndNorm(
    m: *const decode.MegaModel,
    ws: *const PrefillWorkspace,
    q: hal.QueueHandle,
    k: Phase3Kernels,
    n_blocks: u32,
    cur_m: usize,
    capture_all_tokens: bool,
    write_taps: bool,
    tap_dst_base_va: u64,
) !void {
    const H = cfg.hidden_size;
    const bs_stride: u32 = @intCast(ws.max_chunk * H);
    const in_off: u64 = if (capture_all_tokens) 0 else @as(u64, cur_m - 1) * H * @sizeOf(f32);
    const m_tok: u32 = if (capture_all_tokens) @intCast(cur_m) else 1;
    const ar_out_va: u64 = if (capture_all_tokens) ws.ar_qkv_s.va else m.state_struct.ar_qkv_va;
    const hq_base_va: u64 = if (capture_all_tokens) ws.hq_s.va else m.state_struct.hq_va;
    const tok_stride: u32 = if (capture_all_tokens) H else 0;

    const far = abi.Hix2PrefillAttnResArgs{
        .block_states_va = ws.block_states_s.va + in_off,
        .partial_va = ws.hidden_s.va + in_off,
        .query_va = m.final_ar_q_va,
        .norm_w_va = 0,
        .out_f32_va = ar_out_va,
        .out_f16_va = 0,
        .m_tokens = m_tok,
        .n_blocks = n_blocks,
        .num_queries = 1,
        .hidden_size = H,
        .block_stride_elems = bs_stride,
        .tok_stride_elems = tok_stride,
        .eps = cfg.rms_norm_eps,
        .pad = 0,
    };
    try m.device.submitKernelEx(q, k.attn_res, .{ m_tok, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&far), null, q_pipe);

    const n_norm: usize = if (capture_all_tokens) cur_m else 1;
    for (0..n_norm) |ti| {
        const tap_va = if (write_taps) (tap_dst_base_va + (@as(u64, ti) * NUM_TAPS + 3) * H * @sizeOf(u16)) else 0;
        const fn_args = abi.Hix2PrefillFinalNormArgs{
            .in_f32_va = ar_out_va + @as(u64, ti) * H * @sizeOf(f32),
            .norm_w_va = m.final_norm_w_va,
            .out_f16_va = hq_base_va + @as(u64, ti) * H * @sizeOf(u16),
            .tap_bf16_va = tap_va,
            .hidden_size = H,
            .write_tap = if (write_taps) 1 else 0,
            .rms_eps = cfg.rms_norm_eps,
            .pad = 0,
        };
        try m.device.submitKernelEx(q, k.final_norm_tap, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&fn_args), null, if (ti == 0) q_pipe else q_par);
    }
}

fn runPrefillChunkMulti(
    models: []const *decode.MegaModel,
    workspaces: []const *PrefillWorkspace,
    queues: []const hal.QueueHandle,
    sigs: []hal.Signal,
    kernels: []const Phase3Kernels,
    tp_group: ?*p2p_tp.TpGroup,
    kv_mode: PagerMod.KvCacheMode,
    seq_idx: usize,
    tok_vas: []const u64,
    pos: usize,
    cur_m: usize,
    capture_last: bool,
    want_last_taps: bool,
    verify_all_logits: bool,
    verify_all_taps: bool,
    vis_embeds_vas: ?[]const u64,
    vis_pos_vas: ?[]const u64,
    vis_count: u32,
    sampling: SamplingParams,
    sample_step: usize,
) !void {
    const w: usize = if (tp_group) |tg| @intCast(tg.world) else 1;
    if (w == 0 or w > abi.HIX2_TP_MAX_WORLD) return error.InvalidArgs;
    if (models.len < w or workspaces.len < w or queues.len < w or sigs.len < w or kernels.len < w or tok_vas.len < w) return error.InvalidArgs;
    if (vis_count > 0 and (vis_embeds_vas == null or vis_pos_vas == null or vis_embeds_vas.?.len < w or vis_pos_vas.?.len < w)) return error.InvalidArgs;

    const H = cfg.hidden_size;
    const kv_ch: usize = @as(usize, models[0].num_kv_heads) * cfg.head_dim;
    const top_k = cfg.num_experts_per_tok;
    const cur_m_u32: u32 = @intCast(cur_m);
    const pos_u32: u32 = @intCast(pos);
    const h_grid: u32 = (H + 255) / 256;
    const m32_grid: u32 = (cur_m_u32 + 31) / 32;
    const use_f32_sconv = (tp_group != null) or
        (kernels[0].moe_weighted_sum_f32 != null and kernels[0].sconv_residual_f32 != null and kernels[0].sconv_state_commit_f32 != null);

    errdefer for (models[0..w]) |mm| {
        if (mm.expert_pager) |*ep| ep.unpinAllLayers();
    };

    var o_out_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
    var post_attn_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
    var val_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
    var idx_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
    var out_tok_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
    var verify_out_tok_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
    var vocab_offsets: [abi.HIX2_TP_MAX_WORLD]u32 = @splat(0);
    var lst: [abi.HIX2_TP_MAX_WORLD]PrefillLoopState = @splat(PrefillLoopState{});
    const prof_opt = workspaces[0].prof;
    const want_phases = if (prof_opt) |p| p.wantPhases() else false;
    try PrefillWorkspace.emitProfPhase(prof_opt, models[0].device, queues[0], .step_total);

    for (0..w) |r| {
        const m = models[r];
        const ws = workspaces[r];
        const k = kernels[r];
        o_out_vas[r] = ws.o_out_s.va;
        post_attn_vas[r] = ws.post_attn_s.va;
        val_vas[r] = ws.argmax_val_s.va;
        idx_vas[r] = ws.argmax_idx_s.va;
        out_tok_vas[r] = ws.out_tok_s.va;
        verify_out_tok_vas[r] = ws.verify_out_toks_s.va;
        vocab_offsets[r] = m.vocab_start;

        const emb_args = abi.Hix2PrefillEmbedArgs{
            .tokens_va = tok_vas[r],
            .embed_table_va = m.embed_table_va,
            .embed_norm_w_va = m.state_struct.embed_norm_w_va,
            .out_hidden_va = ws.hidden_s.va,
            .m_tokens = cur_m_u32,
            .hidden_size = H,
            .rms_eps = cfg.rms_norm_eps,
            .pad = 0,
        };
        try m.device.submitKernelEx(queues[r], k.embed_norm, .{ cur_m_u32, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&emb_args), null, q_pipe);
        if (vis_count > 0) {
            const inj_k = k.vis_inject orelse return error.KernelNotLoaded;
            const inj_args = abi.Hix2VitInjectArgs{
                .vis_pos_va = vis_pos_vas.?[r],
                .text_emb_va = ws.hidden_s.va,
                .vis_emb_va = vis_embeds_vas.?[r],
                .num_vis_tokens = vis_count,
                .hidden_dim = H,
                .seq_len = cur_m_u32,
                .dst_is_f32 = 1,
            };
            try m.device.submitKernelEx(queues[r], inj_k, .{ vis_count, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&inj_args), null, q_pipe);
        }
    }
    try PrefillWorkspace.emitProfPhase(prof_opt, models[0].device, queues[0], .embed_hc);

    for (0..PagerMod.NUM_VISITS) |v| {
        const ve = PagerMod.VISIT_TABLE[v];
        const wait_this_visit = (!capture_last and !verify_all_logits) and (v + 1 == PagerMod.NUM_VISITS);
        const sig_on_commit = wait_this_visit and !want_phases;

        for (0..w) |r| {
            try submitVisitPreD1(models[r], workspaces[r], queues[r], kernels[r], kv_mode, seq_idx, v, pos_u32, cur_m, capture_last, (r == 0) and want_last_taps, (r == 0) and verify_all_taps, &lst[r]);
        }
        if (w > 1) {
            try tp_group.?.allReduceF16Async(o_out_vas[0..w], o_out_vas[0..w], cur_m * H, queues[0..w]);
        }
        try PrefillWorkspace.emitProfPhase(prof_opt, models[0].device, queues[0], .attn);

        if (use_f32_sconv) {
            if (w > 1 and models[0].expert_pager != null) {
                const tk_usize: usize = @intCast(top_k);
                const do_lookahead = models[0].moe_lookahead and cur_m == 1 and (v + 1) < PagerMod.NUM_VISITS and
                    PagerMod.VISIT_TABLE[v + 1].layer_idx != ve.layer_idx;
                for (0..w) |r| {
                    try submitVisitD2ToRouter(models[r], workspaces[r], queues[r], kernels[r], seq_idx, v, pos_u32, cur_m, &lst[r]);
                    if (do_lookahead) {
                        try submitVisitLookaheadRouterPrefill(models[r], workspaces[r], queues[r], kernels[r], v, 0);
                    }
                    try models[r].device.submitBarrier(queues[r], &.{}, &sigs[r]);
                }
                for (0..w) |r| {
                    try models[r].device.waitSignal(queues[r], &sigs[r], 10_000_000_000);
                }

                const rids_host = try readRouterIdsHost(models[0], workspaces[0], 0, cur_m);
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
                        try models[r].expert_pager.?.prepareLayerExperts(ve.layer_idx, models[0].host_uniq_eids[0..uniq_n], queues[r]);
                        if (do_lookahead) {
                            models[r].expert_pager.?.prefetchLayerExperts(next_lay_idx, models[0].host_pred_uniq[0..pred_uniq_n]) catch {};
                        }
                        try submitVisitMoEA8PrefillCore(models[r], workspaces[r], queues[r], kernels[r], v, 0, cur_m, q_pipe);
                        try submitPrefillMoeWeightedSum(models[r], workspaces[r], queues[r], kernels[r], cur_m);
                    }
                } else {
                    var sub_start: usize = 0;
                    while (sub_start < cur_m) {
                        if (sub_start > 0) {
                            for (0..w) |r| try models[r].device.submitBarrier(queues[r], &.{}, &sigs[r]);
                            for (0..w) |r| try models[r].device.waitSignal(queues[r], &sigs[r], 10_000_000_000);
                        }
                        const sub = try visit_ops.packNextMoeSubBatch(rids_host, sub_start, cur_m, tk_usize, emod, cap_slots, models[0].host_uniq_eids);
                        for (0..w) |r| {
                            try models[r].expert_pager.?.prepareLayerExperts(ve.layer_idx, models[0].host_uniq_eids[0..sub.uniq_n], queues[r]);
                            try submitVisitMoEA8PrefillCore(models[r], workspaces[r], queues[r], kernels[r], v, sub_start, sub.sub_end - sub_start, q_pipe);
                        }
                        sub_start = sub.sub_end;
                    }
                    for (0..w) |r| {
                        try submitPrefillMoeWeightedSum(models[r], workspaces[r], queues[r], kernels[r], cur_m);
                    }
                }
            } else {
                for (0..w) |r| {
                    const m = models[r];
                    const ws = workspaces[r];
                    const k = kernels[r];
                    try submitVisitD2ToE(m, ws, queues[r], &sigs[r], k, seq_idx, v, pos_u32, cur_m, &lst[r]);
                    try submitPrefillMoeWeightedSum(m, ws, queues[r], k, cur_m);
                }
            }
            if (w > 1) {
                try tp_group.?.allReduceF32Async(post_attn_vas[0..w], post_attn_vas[0..w], cur_m * H, queues[0..w]);
            }
            for (0..w) |r| {
                const m = models[r];
                const ws = workspaces[r];
                const k = kernels[r];
                const lay = &m.layer_descs[ve.layer_idx];
                const vis = adjustedVisitDesc(m, v, seq_idx, kv_ch);
                const bs_stride: u32 = @intCast(ws.max_chunk * H);
                const scr_k = k.sconv_residual_f32 orelse return error.KernelNotLoaded;
                const scr = abi.Hix2PrefillSconvResArgs{
                    .o_out_va = ws.post_attn_s.va,
                    .attn_state_va = vis.mlp_state_va,
                    .conv_w_va = lay.post_mlp_conv_w_va,
                    .post_attn_va = 0,
                    .hidden_va = ws.residual_s.va,
                    .residual_va = ws.hidden_s.va,
                    .block_states_va = ws.block_states_s.va,
                    .m_tokens = cur_m_u32,
                    .hidden_size = H,
                    .seq_pos_start = pos_u32,
                    .is_boundary = 0,
                    .n_blocks = lst[r].n_blocks,
                    .block_stride_elems = bs_stride,
                };
                try m.device.submitKernelEx(queues[r], scr_k, .{ h_grid, m32_grid, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&scr), null, q_pipe);

                const scom_k = k.sconv_state_commit_f32 orelse return error.KernelNotLoaded;
                const scom = SconvCommitArgs{
                    .src_va = ws.post_attn_s.va,
                    .state_f32_va = vis.mlp_state_va,
                    .m_tokens = cur_m_u32,
                    .hidden_size = H,
                };
                try m.device.submitKernelEx(queues[r], scom_k, .{ h_grid, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&scom), if (sig_on_commit) &sigs[r] else null, if (sig_on_commit) q_sync else q_pipe);
            }
        } else {
            const m = models[0];
            const ws = workspaces[0];
            const k = kernels[0];
            const lay = &m.layer_descs[ve.layer_idx];
            const vis = adjustedVisitDesc(m, v, seq_idx, kv_ch);
            try submitVisitD2ToE(m, ws, queues[0], &sigs[0], k, seq_idx, v, pos_u32, cur_m, &lst[0]);
            const acc_args = abi.Hix2PrefillMoeAccumArgs{
                .expert_outs_va = ws.expert_outs_s.va,
                .router_wts_va = ws.router_wts_s.va,
                .mlp_state_va = vis.mlp_state_va,
                .conv_w_va = lay.post_mlp_conv_w_va,
                .residual_va = ws.residual_s.va,
                .hidden_va = ws.hidden_s.va,
                .m_tokens = cur_m_u32,
                .hidden_size = H,
                .top_k = top_k,
                .seq_pos_start = pos_u32,
            };
            try m.device.submitKernelEx(queues[0], k.moe_accum, .{ h_grid, m32_grid, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&acc_args), null, q_pipe);

            const mcom = MoeCommitArgs{
                .expert_outs_va = ws.expert_outs_s.va,
                .router_wts_va = ws.router_wts_s.va,
                .mlp_state_va = vis.mlp_state_va,
                .m_tokens = cur_m_u32,
                .hidden_size = H,
                .top_k = top_k,
                .pad = 0,
            };
            try m.device.submitKernelEx(queues[0], k.moe_state_commit, .{ h_grid, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&mcom), if (sig_on_commit) &sigs[0] else null, if (sig_on_commit) q_sync else q_pipe);
        }
        try PrefillWorkspace.emitProfPhase(prof_opt, models[0].device, queues[0], .moe);
        if (wait_this_visit and want_phases) {
            for (0..w) |r| {
                try models[r].device.submitBarrier(queues[r], &.{}, &sigs[r]);
            }
        }
    }

    if (verify_all_logits) {
        for (0..w) |r| {
            const m = models[r];
            const ws = workspaces[r];
            const k = kernels[r];
            const v_loc: u32 = if (tp_group != null) m.vocab_local else m.vocab_size;

            try submitFinalAttnResAndNorm(m, ws, queues[r], k, lst[r].n_blocks, cur_m, true, (r == 0) and verify_all_taps, ws.verify_taps_s.va);

            const lm_seg = [_]abi.Hix2DenseGemmSeg{
                .{ .x_va = ws.hq_s.va, .w_va = m.lm_head_w_va, .out_va = ws.verify_logits_s.va, .g_begin = 0, .g_end = 0, .n_rows = v_loc, .ldx = H, .ldo = v_loc, .out_f32 = 1 },
            };
            try submitDenseGemm(m.device, queues[r], k, cur_m_u32, H, &lm_seg, true);

            if (tp_group != null) {
                if (v_loc >= 4096 and k.softcap_argmax_part != null and k.softcap_argmax_final != null) {
                    try submitTwoStageArgmax(
                        m.device,
                        queues[r],
                        k.softcap_argmax_part.?,
                        k.softcap_argmax_final.?,
                        ws.verify_logits_s.va,
                        v_loc,
                        ws.argmax_part_val_s.va,
                        ws.argmax_part_idx_s.va,
                        if (w == 1) ws.verify_out_toks_s.va else ws.argmax_idx_s.va,
                        ws.argmax_val_s.va,
                        v_loc,
                        cur_m,
                        SOFTCAP,
                        if (w == 1) &sigs[r] else null,
                        .{ .barrier = true, .flush_doorbell = true },
                    );
                } else {
                    const sav_k = k.softcap_argmax_val orelse return error.KernelNotLoaded;
                    for (0..cur_m) |ti| {
                        const sav = SoftcapArgmaxValArgs{
                            .logits_va = ws.verify_logits_s.va + @as(u64, ti) * v_loc * @sizeOf(f32),
                            .out_val_va = ws.argmax_val_s.va + @as(u64, ti) * @sizeOf(f32),
                            .out_idx_va = (if (w == 1) ws.verify_out_toks_s.va else ws.argmax_idx_s.va) + @as(u64, ti) * @sizeOf(u32),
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
                            if (w == 1 and cur_m == 1) &sigs[r] else null,
                            .{ .barrier = (ti == 0), .flush_doorbell = (w == 1 and cur_m == 1) or (w > 1 and ti + 1 == cur_m) },
                        );
                    }
                    if (w == 1 and cur_m > 1) {
                        try m.device.submitBarrier(queues[r], &.{}, &sigs[r]);
                    }
                }
            } else if (sampling.temperature <= 0.0 and v_loc >= 4096 and k.softcap_argmax_part != null and k.softcap_argmax_final != null) {
                try submitTwoStageArgmax(
                    m.device,
                    queues[0],
                    k.softcap_argmax_part.?,
                    k.softcap_argmax_final.?,
                    ws.verify_logits_s.va,
                    v_loc,
                    ws.argmax_part_val_s.va,
                    ws.argmax_part_idx_s.va,
                    ws.verify_out_toks_s.va,
                    0,
                    v_loc,
                    cur_m,
                    SOFTCAP,
                    &sigs[0],
                    .{ .barrier = true, .flush_doorbell = true },
                );
            } else {
                for (0..cur_m) |ti| {
                    const l_va = ws.verify_logits_s.va + @as(u64, ti) * v_loc * @sizeOf(f32);
                    const o_va = ws.verify_out_toks_s.va + @as(u64, ti) * @sizeOf(u32);
                    const end_sig: ?*hal.Signal = if (cur_m == 1) &sigs[0] else null;
                    try submitSampleOrArgmax(m.device, queues[0], k, l_va, o_va, v_loc, sampling, sample_step + ti, end_sig, .{ .barrier = (ti == 0), .flush_doorbell = (cur_m == 1) });
                }
                if (cur_m > 1) {
                    try m.device.submitBarrier(queues[0], &.{}, &sigs[0]);
                }
            }
        }
        if (w > 1) {
            try tp_group.?.argmaxF32(val_vas[0..w], idx_vas[0..w], verify_out_tok_vas[0..w], vocab_offsets[0..w], cur_m, queues[0..w], sigs[0..w]);
        } else {
            try models[0].device.waitSignal(queues[0], &sigs[0], 60_000_000_000);
        }
    } else if (capture_last) {
        for (0..w) |r| {
            const m = models[r];
            const ws = workspaces[r];
            const k = kernels[r];
            const v_loc: u32 = if (tp_group != null) m.vocab_local else m.vocab_size;

            try submitFinalAttnResAndNorm(m, ws, queues[r], k, lst[r].n_blocks, cur_m, false, (r == 0) and want_last_taps, m.taps_bf16_slice.va);

            const lm = abi.Hix2DenseGemvArgs{
                .x_va = m.state_struct.hq_va,
                .w_va = m.lm_head_w_va,
                .out_f16_va = 0,
                .out_f32_va = m.out_logits_slice.va,
                .m_tokens = 1,
                .n_rows = v_loc,
                .k_cols = H,
                .use_slc = 1,
            };
            try m.device.submitKernelEx(queues[r], k.dense_gemv, .{ (v_loc + 1) / 2, 1, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&lm), null, q_pipe);

            if (tp_group != null) {
                if (v_loc >= 4096 and k.softcap_argmax_part != null and k.softcap_argmax_final != null) {
                    try submitTwoStageArgmax(
                        m.device,
                        queues[r],
                        k.softcap_argmax_part.?,
                        k.softcap_argmax_final.?,
                        m.out_logits_slice.va,
                        v_loc,
                        ws.argmax_part_val_s.va,
                        ws.argmax_part_idx_s.va,
                        if (w == 1) ws.out_tok_s.va else ws.argmax_idx_s.va,
                        ws.argmax_val_s.va,
                        v_loc,
                        1,
                        SOFTCAP,
                        if (w == 1) &sigs[r] else null,
                        q_sync,
                    );
                } else {
                    const sav_k = k.softcap_argmax_val orelse return error.KernelNotLoaded;
                    const sav = SoftcapArgmaxValArgs{
                        .logits_va = m.out_logits_slice.va,
                        .out_val_va = ws.argmax_val_s.va,
                        .out_idx_va = if (w == 1) ws.out_tok_s.va else ws.argmax_idx_s.va,
                        .vocab_size = v_loc,
                        .softcap = SOFTCAP,
                    };
                    try m.device.submitKernelEx(queues[r], sav_k, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&sav), if (w == 1) &sigs[r] else null, q_sync);
                }
            } else if (sampling.temperature <= 0.0 and v_loc >= 4096 and k.softcap_argmax_part != null and k.softcap_argmax_final != null) {
                try submitTwoStageArgmax(
                    m.device,
                    queues[0],
                    k.softcap_argmax_part.?,
                    k.softcap_argmax_final.?,
                    m.out_logits_slice.va,
                    v_loc,
                    ws.argmax_part_val_s.va,
                    ws.argmax_part_idx_s.va,
                    ws.out_tok_s.va,
                    0,
                    v_loc,
                    1,
                    SOFTCAP,
                    &sigs[0],
                    q_sync,
                );
            } else {
                try submitSampleOrArgmax(m.device, queues[0], k, m.out_logits_slice.va, ws.out_tok_s.va, v_loc, sampling, sample_step, &sigs[0], q_sync);
            }
        }
        if (w > 1) {
            try tp_group.?.argmaxF32(val_vas[0..w], idx_vas[0..w], out_tok_vas[0..w], vocab_offsets[0..w], 1, queues[0..w], sigs[0..w]);
        } else {
            try models[0].device.waitSignal(queues[0], &sigs[0], 60_000_000_000);
        }
    } else {
        for (0..w) |r| {
            try models[r].device.waitSignal(queues[r], &sigs[r], 60_000_000_000);
        }
        if (w > 1) try tp_group.?.checkAbort();
    }
    for (models[0..w]) |mm| {
        if (mm.expert_pager) |*ep| ep.unpinAllLayers();
    }
}

fn runPrefillChunkCoreForSeq(
    m: *decode.MegaModel,
    ws: *PrefillWorkspace,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    k: Phase3Kernels,
    kv_mode: PagerMod.KvCacheMode,
    seq_idx: usize,
    tok_va: u64,
    pos: usize,
    cur_m: usize,
    capture_last: bool,
    want_last_taps: bool,
    verify_all_logits: bool,
    verify_all_taps: bool,
    vis_embeds_va: u64,
    vis_pos_va: u64,
    vis_count: u32,
    sampling: SamplingParams,
    sample_step: usize,
) !void {
    const models_arr = [_]*decode.MegaModel{m};
    const ws_arr = [_]*PrefillWorkspace{ws};
    const q_arr = [_]hal.QueueHandle{q};
    var sig_arr = [_]hal.Signal{sig.*};
    defer sig.* = sig_arr[0];
    const k_arr = [_]Phase3Kernels{k};
    const tok_vas = [_]u64{tok_va};
    const vis_e_arr = [_]u64{vis_embeds_va};
    const vis_p_arr = [_]u64{vis_pos_va};

    return runPrefillChunkMulti(
        &models_arr,
        &ws_arr,
        &q_arr,
        &sig_arr,
        &k_arr,
        null,
        kv_mode,
        seq_idx,
        &tok_vas,
        pos,
        cur_m,
        capture_last,
        want_last_taps,
        verify_all_logits,
        verify_all_taps,
        if (vis_count > 0) &vis_e_arr else null,
        if (vis_count > 0) &vis_p_arr else null,
        vis_count,
        sampling,
        sample_step,
    );
}

fn runPrefillChunkTpCore(
    models: []const *decode.MegaModel,
    workspaces: []const *PrefillWorkspace,
    queues: []const hal.QueueHandle,
    sigs: []hal.Signal,
    kernels: []const Phase3Kernels,
    tp_group: *p2p_tp.TpGroup,
    kv_mode: PagerMod.KvCacheMode,
    seq_idx: usize,
    tokens: []const u32,
    pos: usize,
    capture_last: bool,
    want_last_taps: bool,
    verify_all_logits: bool,
    verify_all_taps: bool,
    vis_embeds_vas: ?[]const u64,
    vis_pos_vas: ?[]const u64,
    vis_count: u32,
) !void {
    const w: usize = @intCast(tp_group.world);
    if (w == 0 or w > abi.HIX2_TP_MAX_WORLD) return error.InvalidArgs;
    if (models.len < w or workspaces.len < w or queues.len < w or sigs.len < w or kernels.len < w) return error.InvalidArgs;
    if (vis_count > 0 and (vis_embeds_vas == null or vis_pos_vas == null or vis_embeds_vas.?.len < w or vis_pos_vas.?.len < w)) return error.InvalidArgs;
    const cur_m = tokens.len;
    if (cur_m == 0 or cur_m > workspaces[0].max_chunk) return error.InvalidArgs;
    if (verify_all_logits and cur_m > 8) return error.InvalidArgs;

    var tok_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
    for (0..w) |r| {
        try workspaces[r].arena.copyIn(models[r].device, workspaces[r].tokens_s, std.mem.sliceAsBytes(tokens));
        try models[r].syncBlockTableForSeqRange(seq_idx, pos, cur_m);
        tok_vas[r] = workspaces[r].tokens_s.va;
    }
    return runPrefillChunkMulti(
        models,
        workspaces,
        queues,
        sigs,
        kernels,
        tp_group,
        kv_mode,
        seq_idx,
        tok_vas[0..w],
        pos,
        cur_m,
        capture_last,
        want_last_taps,
        verify_all_logits,
        verify_all_taps,
        vis_embeds_vas,
        vis_pos_vas,
        vis_count,
        .{},
        pos,
    );
}

pub fn runPrefillChunkTpEx(
    models: []const *decode.MegaModel,
    workspaces: []const *PrefillWorkspace,
    queues: []const hal.QueueHandle,
    sigs: []hal.Signal,
    kernels: []const Phase3Kernels,
    tp_group: *p2p_tp.TpGroup,
    kv_mode: PagerMod.KvCacheMode,
    tokens: []const u32,
    pos: usize,
    capture_last: bool,
    vis_embeds_vas: ?[]const u64,
    vis_pos_vas: ?[]const u64,
    vis_count: u32,
) !void {
    return runPrefillChunkTpCore(
        models,
        workspaces,
        queues,
        sigs,
        kernels,
        tp_group,
        kv_mode,
        0,
        tokens,
        pos,
        capture_last,
        false,
        false,
        false,
        vis_embeds_vas,
        vis_pos_vas,
        vis_count,
    );
}

pub fn runPrefillChunkTp(
    models: []const *decode.MegaModel,
    workspaces: []const *PrefillWorkspace,
    queues: []const hal.QueueHandle,
    sigs: []hal.Signal,
    kernels: []const Phase3Kernels,
    tp_group: *p2p_tp.TpGroup,
    kv_mode: PagerMod.KvCacheMode,
    tokens: []const u32,
    pos: usize,
    capture_last: bool,
) !void {
    return runPrefillChunkTpEx(models, workspaces, queues, sigs, kernels, tp_group, kv_mode, tokens, pos, capture_last, null, null, 0);
}

pub fn runPrefillSeqRange48VisitTpEx(
    models: []const *decode.MegaModel,
    workspaces: []const *PrefillWorkspace,
    queues: []const hal.QueueHandle,
    sigs: []hal.Signal,
    kernels: []const Phase3Kernels,
    tp_group: *p2p_tp.TpGroup,
    kv_mode: PagerMod.KvCacheMode,
    seq_idx: usize,
    start_pos: usize,
    tokens: []const u32,
    capture_last: bool,
    vis_embeds_vas: ?[]const u64,
    vis_pos_vas: ?[]const u64,
    vis_count: u32,
    out_taps_bf16: ?[]u16,
    out_token: ?*u32,
) !void {
    const w: usize = @intCast(tp_group.world);
    if (tokens.len == 0 or tokens.len > workspaces[0].max_chunk) return error.InvalidArgs;
    for (0..w) |r| {
        try models[r].syncBlockTableForSeqRange(seq_idx, start_pos, tokens.len + 2);
    }
    try runPrefillChunkTpCore(
        models,
        workspaces,
        queues,
        sigs,
        kernels,
        tp_group,
        kv_mode,
        seq_idx,
        tokens,
        start_pos,
        capture_last,
        out_taps_bf16 != null,
        false,
        false,
        vis_embeds_vas,
        vis_pos_vas,
        vis_count,
    );
    if (out_taps_bf16) |ot| {
        try models[0].device.copyD2H(std.mem.sliceAsBytes(ot), models[0].arena.buf, models[0].taps_bf16_slice.offset);
    }
    if (out_token) |otok| {
        var tok_arr: [1]u32 = undefined;
        try workspaces[0].arena.copyOut(models[0].device, std.mem.sliceAsBytes(&tok_arr), workspaces[0].out_tok_s);
        otok.* = tok_arr[0];
    }
}

pub fn runVerifySeqRange48VisitTp(
    models: []const *decode.MegaModel,
    workspaces: []const *PrefillWorkspace,
    queues: []const hal.QueueHandle,
    sigs: []hal.Signal,
    kernels: []const Phase3Kernels,
    tp_group: *p2p_tp.TpGroup,
    kv_mode: PagerMod.KvCacheMode,
    seq_idx: usize,
    start_pos: usize,
    tokens: []const u32,
    out_tokens: []u32,
    out_all_taps_bf16: ?[]u16,
) !void {
    return runVerifySeqRange48VisitTpDev(
        models,
        workspaces,
        queues,
        sigs,
        kernels,
        tp_group,
        kv_mode,
        seq_idx,
        start_pos,
        tokens,
        out_tokens,
        out_all_taps_bf16 != null,
        out_all_taps_bf16,
    );
}

pub fn runVerifySeqRange48VisitTpDev(
    models: []const *decode.MegaModel,
    workspaces: []const *PrefillWorkspace,
    queues: []const hal.QueueHandle,
    sigs: []hal.Signal,
    kernels: []const Phase3Kernels,
    tp_group: *p2p_tp.TpGroup,
    kv_mode: PagerMod.KvCacheMode,
    seq_idx: usize,
    start_pos: usize,
    tokens: []const u32,
    out_tokens: []u32,
    capture_taps_to_ws: bool,
    out_all_taps_bf16: ?[]u16,
) !void {
    const H = cfg.hidden_size;
    const w: usize = @intCast(tp_group.world);
    if (tokens.len == 0 or tokens.len > 8 or tokens.len > workspaces[0].max_chunk) return error.InvalidArgs;
    if (out_tokens.len != tokens.len) return error.InvalidArgs;
    if (out_all_taps_bf16) |ot| {
        if (ot.len != tokens.len * NUM_TAPS * H) return error.InvalidArgs;
    }
    for (0..w) |r| {
        try models[r].syncBlockTableForSeqRange(seq_idx, start_pos, tokens.len + 2);
    }
    try runPrefillChunkTpCore(
        models,
        workspaces,
        queues,
        sigs,
        kernels,
        tp_group,
        kv_mode,
        seq_idx,
        tokens,
        start_pos,
        false,
        false,
        true,
        capture_taps_to_ws or (out_all_taps_bf16 != null),
        null,
        null,
        0,
    );
    try models[0].device.copyD2H(std.mem.sliceAsBytes(out_tokens), workspaces[0].arena.buf, workspaces[0].verify_out_toks_s.offset);
    if (out_all_taps_bf16) |ot| {
        try models[0].device.copyD2H(std.mem.sliceAsBytes(ot), workspaces[0].arena.buf, workspaces[0].verify_taps_s.offset);
    }
}

fn runVerifySeqCommon(
    m: *decode.MegaModel,
    ws: *PrefillWorkspace,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    k: Phase3Kernels,
    kv_mode: PagerMod.KvCacheMode,
    seq_idx: usize,
    start_pos: usize,
    tokens: []const u32,
    sync_full_seq_pager: bool,
    sampling: SamplingParams,
    out_tokens: ?[]u32,
    out_all_logits: ?[]f32,
    capture_taps_to_ws: bool,
    out_all_taps_bf16: ?[]u16,
) !void {
    const H = cfg.hidden_size;
    if (tokens.len == 0 or tokens.len > 8 or tokens.len > ws.max_chunk) return error.InvalidArgs;
    if (out_tokens) |ot| {
        if (ot.len != tokens.len) return error.InvalidArgs;
    }
    if (out_all_logits) |olg| {
        if (olg.len != tokens.len * @as(usize, m.vocab_size)) return error.InvalidArgs;
    }
    if (out_all_taps_bf16) |ot| {
        if (ot.len != tokens.len * NUM_TAPS * H) return error.InvalidArgs;
    }

    if (sync_full_seq_pager) {
        try m.pager.ensureRangeAllVisits(seq_idx, start_pos, tokens.len + 2);
        try m.pager.syncTablesToDevice(m.device, &m.arena);
    } else {
        try m.syncBlockTableForRange(0, start_pos + tokens.len + 2);
    }
    try m.device.copyH2D(ws.arena.buf, ws.tokens_s.offset, std.mem.sliceAsBytes(tokens));

    try runPrefillChunkCoreForSeq(
        m,
        ws,
        q,
        sig,
        k,
        kv_mode,
        seq_idx,
        ws.tokens_s.va,
        start_pos,
        tokens.len,
        false,
        false,
        true,
        capture_taps_to_ws or (out_all_taps_bf16 != null),
        0,
        0,
        0,
        sampling,
        start_pos,
    );

    if (out_tokens) |ot| {
        try m.device.copyD2H(std.mem.sliceAsBytes(ot), ws.arena.buf, ws.verify_out_toks_s.offset);
    }
    if (out_all_logits) |olg| {
        try m.device.copyD2H(std.mem.sliceAsBytes(olg), ws.arena.buf, ws.verify_logits_s.offset);
    }
    if (out_all_taps_bf16) |ot| {
        try m.device.copyD2H(std.mem.sliceAsBytes(ot), ws.arena.buf, ws.verify_taps_s.offset);
    }
}

pub fn runVerifyRange48Visit(
    m: *decode.MegaModel,
    ws: *PrefillWorkspace,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    k: Phase3Kernels,
    kv_mode: PagerMod.KvCacheMode,
    start_pos: usize,
    tokens: []const u32,
    out_all_logits: []f32,
    out_all_taps_bf16: ?[]u16,
) !void {
    return runVerifySeqCommon(m, ws, q, sig, k, kv_mode, 0, start_pos, tokens, false, .{}, null, out_all_logits, out_all_taps_bf16 != null, out_all_taps_bf16);
}

pub fn runVerifySeqRange48Visit(
    m: *decode.MegaModel,
    ws: *PrefillWorkspace,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    k: Phase3Kernels,
    kv_mode: PagerMod.KvCacheMode,
    seq_idx: usize,
    start_pos: usize,
    tokens: []const u32,
    sampling: SamplingParams,
    out_tokens: []u32,
    out_all_taps_bf16: ?[]u16,
) !void {
    return runVerifySeqCommon(m, ws, q, sig, k, kv_mode, seq_idx, start_pos, tokens, true, sampling, out_tokens, null, out_all_taps_bf16 != null, out_all_taps_bf16);
}

pub fn runVerifySeqRange48VisitDev(
    m: *decode.MegaModel,
    ws: *PrefillWorkspace,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    k: Phase3Kernels,
    kv_mode: PagerMod.KvCacheMode,
    seq_idx: usize,
    start_pos: usize,
    tokens: []const u32,
    sampling: SamplingParams,
    out_tokens: []u32,
    capture_taps_to_ws: bool,
) !void {
    return runVerifySeqCommon(m, ws, q, sig, k, kv_mode, seq_idx, start_pos, tokens, true, sampling, out_tokens, null, capture_taps_to_ws, null);
}

pub fn runVerifySeqRange48VisitLogits(
    m: *decode.MegaModel,
    ws: *PrefillWorkspace,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    k: Phase3Kernels,
    kv_mode: PagerMod.KvCacheMode,
    seq_idx: usize,
    start_pos: usize,
    tokens: []const u32,
    out_all_logits: []f32,
    out_all_taps_bf16: ?[]u16,
) !void {
    return runVerifySeqCommon(m, ws, q, sig, k, kv_mode, seq_idx, start_pos, tokens, true, .{}, null, out_all_logits, out_all_taps_bf16 != null, out_all_taps_bf16);
}

pub fn runVerifySeqRange48VisitLogitsDev(
    m: *decode.MegaModel,
    ws: *PrefillWorkspace,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    k: Phase3Kernels,
    kv_mode: PagerMod.KvCacheMode,
    seq_idx: usize,
    start_pos: usize,
    tokens: []const u32,
    out_all_logits: []f32,
    capture_taps_to_ws: bool,
) !void {
    return runVerifySeqCommon(m, ws, q, sig, k, kv_mode, seq_idx, start_pos, tokens, true, .{}, null, out_all_logits, capture_taps_to_ws, null);
}

pub fn runVerifySeqRange48VisitTpLogits(
    models: []const *decode.MegaModel,
    workspaces: []const *PrefillWorkspace,
    queues: []const hal.QueueHandle,
    sigs: []hal.Signal,
    kernels: []const Phase3Kernels,
    tp_group: *p2p_tp.TpGroup,
    kv_mode: PagerMod.KvCacheMode,
    seq_idx: usize,
    start_pos: usize,
    tokens: []const u32,
    out_all_logits: []f32,
    out_all_taps_bf16: ?[]u16,
) !void {
    return runVerifySeqRange48VisitTpLogitsDev(
        models,
        workspaces,
        queues,
        sigs,
        kernels,
        tp_group,
        kv_mode,
        seq_idx,
        start_pos,
        tokens,
        out_all_logits,
        out_all_taps_bf16 != null,
        out_all_taps_bf16,
    );
}

pub fn runVerifySeqRange48VisitTpLogitsDev(
    models: []const *decode.MegaModel,
    workspaces: []const *PrefillWorkspace,
    queues: []const hal.QueueHandle,
    sigs: []hal.Signal,
    kernels: []const Phase3Kernels,
    tp_group: *p2p_tp.TpGroup,
    kv_mode: PagerMod.KvCacheMode,
    seq_idx: usize,
    start_pos: usize,
    tokens: []const u32,
    out_all_logits: []f32,
    capture_taps_to_ws: bool,
    out_all_taps_bf16: ?[]u16,
) !void {
    const H = cfg.hidden_size;
    const w: usize = @intCast(tp_group.world);
    const v_tot: usize = models[0].vocab_size;
    if (tokens.len == 0 or tokens.len > 8 or tokens.len > workspaces[0].max_chunk) return error.InvalidArgs;
    if (out_all_logits.len != tokens.len * v_tot) return error.InvalidArgs;
    if (out_all_taps_bf16) |ot| {
        if (ot.len != tokens.len * NUM_TAPS * H) return error.InvalidArgs;
    }
    for (0..w) |r| {
        try models[r].syncBlockTableForSeqRange(seq_idx, start_pos, tokens.len + 2);
    }
    try runPrefillChunkTpCore(
        models,
        workspaces,
        queues,
        sigs,
        kernels,
        tp_group,
        kv_mode,
        seq_idx,
        tokens,
        start_pos,
        false,
        false,
        true,
        capture_taps_to_ws or (out_all_taps_bf16 != null),
        null,
        null,
        0,
    );
    var max_v_loc: usize = 0;
    for (0..w) |r| max_v_loc = @max(max_v_loc, models[r].vocab_local);
    const shard = try models[0].allocator.alloc(f32, tokens.len * max_v_loc);
    defer models[0].allocator.free(shard);
    for (0..w) |r| {
        const mr = models[r];
        const ws = workspaces[r];
        const v_loc: usize = mr.vocab_local;
        const dst_s = shard[0 .. tokens.len * v_loc];
        try mr.device.copyD2H(std.mem.sliceAsBytes(dst_s), ws.arena.buf, ws.verify_logits_s.offset);
        for (0..tokens.len) |ti| {
            @memcpy(
                out_all_logits[ti * v_tot + mr.vocab_start ..][0..v_loc],
                dst_s[ti * v_loc ..][0..v_loc],
            );
        }
    }
    if (out_all_taps_bf16) |ot| {
        try models[0].device.copyD2H(std.mem.sliceAsBytes(ot), workspaces[0].arena.buf, workspaces[0].verify_taps_s.offset);
    }
}

pub fn runPrefill48Visit(
    m: *decode.MegaModel,
    ws: *PrefillWorkspace,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    k: Phase3Kernels,
    kv_mode: PagerMod.KvCacheMode,
    prompt_tokens: []const u32,
    chunk_size: usize,
    out_logits: ?[]f32,
    out_taps_bf16: ?[]u16,
    out_token: ?*u32,
) !void {
    const a = m.allocator;
    try m.resetForKvMode(kv_mode);
    try m.syncBlockTableForRange(0, prompt_tokens.len + 4);
    if (prompt_tokens.len > 1_048_576) return error.OutOfMemory;
    try m.device.copyH2D(ws.arena.buf, ws.tokens_s.offset, std.mem.sliceAsBytes(prompt_tokens));

    var pos: usize = 0;
    var chunk_idx: usize = 0;
    while (pos < prompt_tokens.len) : (chunk_idx += 1) {
        const cur_m: usize = @min(chunk_size, prompt_tokens.len - pos);
        const is_last_chunk = (pos + cur_m == prompt_tokens.len);

        try runPrefillChunkCore(
            m,
            ws,
            q,
            sig,
            k,
            kv_mode,
            ws.tokens_s.va + @as(u64, pos) * @sizeOf(u32),
            pos,
            cur_m,
            is_last_chunk,
            out_taps_bf16 != null,
            false,
            false,
        );

        if (!is_last_chunk and (chunk_idx + 1) % 16 == 0) {
            try m.device.submitBarrier(q, &.{}, sig);
            try m.device.waitSignal(q, sig, 60_000_000_000);
        }

        pos += cur_m;
    }

    if (out_logits) |olg| {
        try m.device.copyD2H(std.mem.sliceAsBytes(olg), m.arena.buf, m.out_logits_slice.offset);
    }
    if (out_taps_bf16) |ot| {
        try m.device.copyD2H(std.mem.sliceAsBytes(ot), m.arena.buf, m.taps_bf16_slice.offset);
    }
    if (out_token) |otok| {
        var tok_arr: [1]u32 = undefined;
        try ws.arena.copyOut(m.device, std.mem.sliceAsBytes(&tok_arr), ws.out_tok_s);
        otok.* = tok_arr[0];
    }
    _ = a;
}

/// Captures a single sequence's 48-visit ShortConv states + SWA KV ring blocks
/// so a subsequent sequence hitting a RadixTree prefix can restore exact SWA+conv state
/// without recomputing `[0 .. prefix_len)`.
pub const SeqPrefixSnapshot = struct {
    prefix_tokens: usize,
    k_states: [PagerMod.NUM_VISITS][]u8,
    v_states: [PagerMod.NUM_VISITS][]u8,
    attn_states: [PagerMod.NUM_VISITS][]u8,
    mlp_states: [PagerMod.NUM_VISITS][]u8,
    swa_blocks: [PagerMod.NUM_VISITS][]u8,
    swa_num_blocks: usize,

    pub fn init(allocator: std.mem.Allocator, m: *const decode.MegaModel, prefix_tokens: usize) !SeqPrefixSnapshot {
        const H = cfg.hidden_size;
        const kv_ch = @as(usize, m.num_kv_heads) * cfg.head_dim;
        const k_bytes = 3 * kv_ch * @sizeOf(f32);
        const h_bytes = 3 * H * @sizeOf(f32);
        const swa_blks = @min((prefix_tokens + PagerMod.BLOCK_SIZE - 1) / PagerMod.BLOCK_SIZE, cfg.sliding_window_size / PagerMod.BLOCK_SIZE);

        var snap = SeqPrefixSnapshot{
            .prefix_tokens = prefix_tokens,
            .k_states = undefined,
            .v_states = undefined,
            .attn_states = undefined,
            .mlp_states = undefined,
            .swa_blocks = undefined,
            .swa_num_blocks = swa_blks,
        };
        var inited: usize = 0;
        errdefer {
            for (0..inited) |v| {
                allocator.free(snap.k_states[v]);
                allocator.free(snap.v_states[v]);
                allocator.free(snap.attn_states[v]);
                allocator.free(snap.mlp_states[v]);
                allocator.free(snap.swa_blocks[v]);
            }
        }
        for (0..PagerMod.NUM_VISITS) |v| {
            snap.k_states[v] = try allocator.alloc(u8, k_bytes);
            snap.v_states[v] = try allocator.alloc(u8, k_bytes);
            snap.attn_states[v] = try allocator.alloc(u8, h_bytes);
            snap.mlp_states[v] = try allocator.alloc(u8, h_bytes);
            const swa_bytes = if (PagerMod.VISIT_TABLE[v].is_sliding) swa_blks * m.pager.block_bytes else 0;
            snap.swa_blocks[v] = try allocator.alloc(u8, swa_bytes);
            inited = v + 1;
        }
        return snap;
    }

    pub fn deinit(self: *SeqPrefixSnapshot, allocator: std.mem.Allocator) void {
        for (0..PagerMod.NUM_VISITS) |v| {
            allocator.free(self.k_states[v]);
            allocator.free(self.v_states[v]);
            allocator.free(self.attn_states[v]);
            allocator.free(self.mlp_states[v]);
            allocator.free(self.swa_blocks[v]);
        }
    }

    pub fn saveFromSeq(self: *SeqPrefixSnapshot, m: *const decode.MegaModel, seq_idx: usize) !void {
        const H = cfg.hidden_size;
        const kv_ch = @as(usize, m.num_kv_heads) * cfg.head_dim;
        const k_bytes = 3 * kv_ch * @sizeOf(f32);
        const h_bytes = 3 * H * @sizeOf(f32);
        const blk_bytes = m.pager.block_bytes;

        for (0..PagerMod.NUM_VISITS) |v| {
            try m.device.copyD2H(self.k_states[v], m.arena.buf, m.pager.k_state_slices[v].offset + seq_idx * k_bytes);
            try m.device.copyD2H(self.v_states[v], m.arena.buf, m.pager.v_state_slices[v].offset + seq_idx * k_bytes);
            try m.device.copyD2H(self.attn_states[v], m.arena.buf, m.pager.attn_state_slices[v].offset + seq_idx * h_bytes);
            try m.device.copyD2H(self.mlp_states[v], m.arena.buf, m.pager.mlp_state_slices[v].offset + seq_idx * h_bytes);
            if (PagerMod.VISIT_TABLE[v].is_sliding and self.swa_num_blocks > 0) {
                const max_l = m.pager.maxLogicalBlocksForVisit(v);
                for (0..self.swa_num_blocks) |lb| {
                    const phys = m.pager.kv.host_tables[v][seq_idx * max_l + lb];
                    if (phys == PagerMod.TAP_NONE) continue;
                    try m.device.copyD2H(self.swa_blocks[v][lb * blk_bytes ..][0..blk_bytes], m.arena.buf, m.pager.kv.kv_pool_slices[v].offset + @as(usize, phys) * blk_bytes);
                }
            }
        }
    }

    pub fn restoreToSeq(self: *const SeqPrefixSnapshot, m: *decode.MegaModel, seq_idx: usize) !void {
        const H = cfg.hidden_size;
        const kv_ch = @as(usize, m.num_kv_heads) * cfg.head_dim;
        const k_bytes = 3 * kv_ch * @sizeOf(f32);
        const h_bytes = 3 * H * @sizeOf(f32);
        const blk_bytes = m.pager.block_bytes;

        if (self.prefix_tokens > 0) {
            for (0..PagerMod.NUM_VISITS) |v| {
                if (PagerMod.VISIT_TABLE[v].is_sliding) {
                    const n_t = @min(self.prefix_tokens, cfg.sliding_window_size);
                    for (0..n_t) |p| _ = try m.pager.ensureSlot(seq_idx, v, p);
                }
            }
            try m.pager.syncTablesToDevice(m.device, &m.arena);
        }

        for (0..PagerMod.NUM_VISITS) |v| {
            try m.device.copyH2D(m.arena.buf, m.pager.k_state_slices[v].offset + seq_idx * k_bytes, self.k_states[v]);
            try m.device.copyH2D(m.arena.buf, m.pager.v_state_slices[v].offset + seq_idx * k_bytes, self.v_states[v]);
            try m.device.copyH2D(m.arena.buf, m.pager.attn_state_slices[v].offset + seq_idx * h_bytes, self.attn_states[v]);
            try m.device.copyH2D(m.arena.buf, m.pager.mlp_state_slices[v].offset + seq_idx * h_bytes, self.mlp_states[v]);
            if (PagerMod.VISIT_TABLE[v].is_sliding and self.swa_num_blocks > 0) {
                const max_l = m.pager.maxLogicalBlocksForVisit(v);
                for (0..self.swa_num_blocks) |lb| {
                    const phys = m.pager.kv.host_tables[v][seq_idx * max_l + lb];
                    if (phys == PagerMod.TAP_NONE) continue;
                    try m.device.copyH2D(m.arena.buf, m.pager.kv.kv_pool_slices[v].offset + @as(usize, phys) * blk_bytes, self.swa_blocks[v][lb * blk_bytes ..][0..blk_bytes]);
                }
            }
        }
    }
};

/// Zero-PCIe GPU-only snapshot of 48-visit ShortConv states + SWA KV ring blocks
/// copied directly in VRAM via `hix2_batch_copy_u32`. Supports arbitrary `prefix_tokens > 1024`.
pub const VramSeqSnapshot = struct {
    prefix_tokens: usize,
    buf: hal.GpuBuf,
    desc_buf: hal.GpuBuf,
    max_descs: usize,
    k_off: [PagerMod.NUM_VISITS]usize,
    v_off: [PagerMod.NUM_VISITS]usize,
    attn_off: [PagerMod.NUM_VISITS]usize,
    mlp_off: [PagerMod.NUM_VISITS]usize,
    swa_off: [PagerMod.NUM_VISITS]usize,
    saved_swa_mask: [PagerMod.NUM_VISITS]u64 = @splat(0),
    k_bytes: usize,
    h_bytes: usize,
    blk_bytes: usize,
    swa_num_blocks: usize,

    pub fn init(device: hal.DeviceHAL, m: *const decode.MegaModel, prefix_tokens: usize) !VramSeqSnapshot {
        comptime {
            std.debug.assert(cfg.sliding_window_size / PagerMod.BLOCK_SIZE <= 64);
        }
        const H = cfg.hidden_size;
        const kv_ch = @as(usize, m.num_kv_heads) * cfg.head_dim;
        const k_bytes = 3 * kv_ch * @sizeOf(f32);
        const h_bytes = 3 * H * @sizeOf(f32);
        const blk_bytes = m.pager.block_bytes;
        const swa_blks = @min((prefix_tokens + PagerMod.BLOCK_SIZE - 1) / PagerMod.BLOCK_SIZE, cfg.sliding_window_size / PagerMod.BLOCK_SIZE);

        const max_descs = @max(@as(usize, 1), PagerMod.NUM_VISITS * (4 + swa_blks));
        var snap = VramSeqSnapshot{
            .prefix_tokens = prefix_tokens,
            .buf = undefined,
            .desc_buf = undefined,
            .max_descs = max_descs,
            .k_off = undefined,
            .v_off = undefined,
            .attn_off = undefined,
            .mlp_off = undefined,
            .swa_off = undefined,
            .saved_swa_mask = @splat(0),
            .k_bytes = k_bytes,
            .h_bytes = h_bytes,
            .blk_bytes = blk_bytes,
            .swa_num_blocks = swa_blks,
        };
        var cursor: usize = 0;
        for (0..PagerMod.NUM_VISITS) |v| {
            snap.k_off[v] = cursor;
            cursor += k_bytes;
            snap.v_off[v] = cursor;
            cursor += k_bytes;
            snap.attn_off[v] = cursor;
            cursor += h_bytes;
            snap.mlp_off[v] = cursor;
            cursor += h_bytes;
            snap.swa_off[v] = cursor;
            if (PagerMod.VISIT_TABLE[v].is_sliding) {
                cursor += swa_blks * blk_bytes;
            }
        }
        snap.buf = try device.allocMem(m.dev_idx, std.mem.alignForward(usize, cursor, 4096), m.arena.buf.kind);
        errdefer device.freeMem(snap.buf);
        // Reserve independent save [0..max_descs) and restore [max_descs..2*max_descs) ranges
        // so pipelined async save/restore dispatches never overwrite active descriptors.
        snap.desc_buf = try device.allocMem(m.dev_idx, 2 * max_descs * @sizeOf(abi.Hix2BatchCopyDesc), .host_pinned);
        return snap;
    }

    pub fn deinit(self: *VramSeqSnapshot, device: hal.DeviceHAL) void {
        device.freeMem(self.desc_buf);
        device.freeMem(self.buf);
    }

    fn swaRangeMask(self: *const VramSeqSnapshot, v: usize, pos_start: usize, pos_count: usize) u64 {
        if (!PagerMod.VISIT_TABLE[v].is_sliding or self.swa_num_blocks == 0 or pos_count == 0) return 0;
        const win_blks = @max(@as(usize, 1), PagerMod.VISIT_TABLE[v].window / PagerMod.BLOCK_SIZE);
        const blk0 = pos_start / PagerMod.BLOCK_SIZE;
        const blk1 = (pos_start + pos_count - 1) / PagerMod.BLOCK_SIZE;
        var mask: u64 = 0;
        for (blk0..blk1 + 1) |raw_b| {
            const lb = raw_b % win_blks;
            if (lb < self.swa_num_blocks) {
                mask |= (@as(u64, 1) << @as(u6, @intCast(lb)));
            }
        }
        return mask;
    }

    const PosRange = struct { start: usize, count: usize };

    fn transferSeq(
        self: anytype,
        m: *const decode.MegaModel,
        q: hal.QueueHandle,
        opt_sig: ?*hal.Signal,
        batch_copy_k: hal.KernelDesc,
        seq_idx: usize,
        comptime is_save: bool,
        pos_range: ?PosRange,
    ) !void {
        const desc_off: usize = if (is_save) 0 else self.max_descs;
        const all_descs: [*]abi.Hix2BatchCopyDesc = @ptrCast(@alignCast(self.desc_buf.host_ptr.?));
        const descs = all_descs + desc_off;
        var n_descs: usize = 0;
        for (0..PagerMod.NUM_VISITS) |v| {
            const has_swa = PagerMod.VISIT_TABLE[v].is_sliding and self.swa_num_blocks > 0;
            if (has_swa) {
                const full_mask: u64 = if (self.swa_num_blocks == 64) std.math.maxInt(u64) else ((@as(u64, 1) << @as(u6, @intCast(self.swa_num_blocks))) - 1);
                const range_mask = if (pos_range) |pr| self.swaRangeMask(v, pr.start, pr.count) else full_mask;
                var new_mask: u64 = 0;
                if (is_save or (self.saved_swa_mask[v] & range_mask) != 0) {
                    const max_l = m.pager.maxLogicalBlocksForVisit(v);
                    for (0..self.swa_num_blocks) |lb| {
                        const bit = @as(u64, 1) << @as(u6, @intCast(lb));
                        if ((range_mask & bit) == 0) continue;
                        if (!is_save and (self.saved_swa_mask[v] & bit) == 0) continue;
                        const phys = m.pager.kv.host_tables[v][seq_idx * max_l + lb];
                        if (phys == PagerMod.TAP_NONE) continue;
                        if (is_save) new_mask |= bit;
                        const kv_va = m.pager.kv.kv_pool_slices[v].va + @as(u64, phys) * self.blk_bytes;
                        const snap_va = self.buf.va + self.swa_off[v] + lb * self.blk_bytes;
                        descs[n_descs] = .{
                            .src_va = if (is_save) kv_va else snap_va,
                            .dst_va = if (is_save) snap_va else kv_va,
                            .count_u32 = @intCast(self.blk_bytes / 4),
                            .pad = 0,
                        };
                        n_descs += 1;
                    }
                }
                if (is_save) {
                    self.saved_swa_mask[v] = if (pos_range != null) ((self.saved_swa_mask[v] & ~range_mask) | new_mask) else new_mask;
                }
            } else if (is_save and pos_range == null) {
                self.saved_swa_mask[v] = 0;
            }
            const pairs = [_][2]u64{
                .{ m.pager.kStateVaForSeq(v, seq_idx), self.buf.va + self.k_off[v] },
                .{ m.pager.vStateVaForSeq(v, seq_idx), self.buf.va + self.v_off[v] },
                .{ m.pager.attnStateVaForSeq(v, seq_idx), self.buf.va + self.attn_off[v] },
                .{ m.pager.mlpStateVaForSeq(v, seq_idx), self.buf.va + self.mlp_off[v] },
            };
            const sizes = [_]usize{ self.k_bytes, self.k_bytes, self.h_bytes, self.h_bytes };
            inline for (0..4) |pi| {
                descs[n_descs] = .{
                    .src_va = pairs[pi][if (is_save) 0 else 1],
                    .dst_va = pairs[pi][if (is_save) 1 else 0],
                    .count_u32 = @intCast(sizes[pi] / 4),
                    .pad = 0,
                };
                n_descs += 1;
            }
        }
        if (n_descs == 0) return;
        const args = abi.Hix2BatchCopyArgs{
            .descs_va = self.desc_buf.va + @as(u64, desc_off) * @sizeOf(abi.Hix2BatchCopyDesc),
            .num_descs = @intCast(n_descs),
            .pad = 0,
        };
        const opts: hal.DispatchOpts = if (opt_sig != null)
            .{ .acquire = .system, .flush_doorbell = true }
        else
            .{ .acquire = .system, .flush_doorbell = false };
        try m.device.submitKernelEx(q, batch_copy_k, .{ @intCast(n_descs), 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&args), opt_sig, opts);
        if (opt_sig) |sig| {
            try m.device.waitSignal(q, sig, 60_000_000_000);
        }
    }

    pub fn saveFromSeq(self: *VramSeqSnapshot, m: *const decode.MegaModel, q: hal.QueueHandle, sig: *hal.Signal, copy_k: hal.KernelDesc, seq_idx: usize) !void {
        return self.transferSeq(m, q, sig, copy_k, seq_idx, true, null);
    }

    pub fn saveRangeAsync(self: *VramSeqSnapshot, m: *const decode.MegaModel, q: hal.QueueHandle, copy_k: hal.KernelDesc, seq_idx: usize, pos_start: usize, pos_count: usize) !void {
        return self.transferSeq(m, q, null, copy_k, seq_idx, true, .{ .start = pos_start, .count = pos_count });
    }

    fn ensureRestoredSlots(self: *const VramSeqSnapshot, m: *decode.MegaModel, seq_idx: usize, pos_range: ?PosRange) !void {
        var ensured_any = false;
        for (0..PagerMod.NUM_VISITS) |v| {
            if (PagerMod.VISIT_TABLE[v].is_sliding and self.saved_swa_mask[v] != 0) {
                const range_mask = if (pos_range) |pr| self.swaRangeMask(v, pr.start, pr.count) else self.saved_swa_mask[v];
                const todo = self.saved_swa_mask[v] & range_mask;
                if (todo == 0) continue;
                for (0..self.swa_num_blocks) |lb| {
                    if ((todo & (@as(u64, 1) << @as(u6, @intCast(lb)))) != 0) {
                        _ = try m.pager.ensureSlot(seq_idx, v, lb * PagerMod.BLOCK_SIZE);
                        ensured_any = true;
                    }
                }
            }
        }
        if (ensured_any) {
            try m.pager.syncTablesToDevice(m.device, &m.arena);
        }
    }

    pub fn restoreToSeq(self: *const VramSeqSnapshot, m: *decode.MegaModel, q: hal.QueueHandle, sig: *hal.Signal, copy_k: hal.KernelDesc, seq_idx: usize) !void {
        try self.ensureRestoredSlots(m, seq_idx, null);
        return self.transferSeq(m, q, sig, copy_k, seq_idx, false, null);
    }

    pub fn restoreRangeAsync(self: *const VramSeqSnapshot, m: *decode.MegaModel, q: hal.QueueHandle, copy_k: hal.KernelDesc, seq_idx: usize, pos_start: usize, pos_count: usize) !void {
        const pr: PosRange = .{ .start = pos_start, .count = pos_count };
        try self.ensureRestoredSlots(m, seq_idx, pr);
        return self.transferSeq(m, q, null, copy_k, seq_idx, false, pr);
    }
};

/// Prefills `tokens` starting at `start_pos` for an arbitrary `seq_idx` in `MegaModel`
/// without resetting other sequences in the multi-seq pool.
pub fn runPrefillSeqRange48Visit(
    m: *decode.MegaModel,
    ws: *PrefillWorkspace,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    k: Phase3Kernels,
    kv_mode: PagerMod.KvCacheMode,
    seq_idx: usize,
    start_pos: usize,
    tokens: []const u32,
    capture_last: bool,
    out_logits: ?[]f32,
    out_token: ?*u32,
) !void {
    return runPrefillSeqRange48VisitEx(m, ws, q, sig, k, kv_mode, seq_idx, start_pos, tokens, capture_last, null, null, .{}, out_logits, null, out_token);
}

pub fn runPrefillSeqRange48VisitEx(
    m: *decode.MegaModel,
    ws: *PrefillWorkspace,
    q: hal.QueueHandle,
    sig: *hal.Signal,
    k: Phase3Kernels,
    kv_mode: PagerMod.KvCacheMode,
    seq_idx: usize,
    start_pos: usize,
    tokens: []const u32,
    capture_last: bool,
    vis_embeds_va: ?u64,
    vis_positions: ?[]const u32,
    sampling: SamplingParams,
    out_logits: ?[]f32,
    out_taps_bf16: ?[]u16,
    out_token: ?*u32,
) !void {
    if (tokens.len == 0 or tokens.len > ws.max_chunk) return error.InvalidArgs;
    try m.pager.ensureRangeAllVisits(seq_idx, start_pos, tokens.len + 2);
    try m.pager.syncTablesToDevice(m.device, &m.arena);
    try m.device.copyH2D(ws.arena.buf, ws.tokens_s.offset, std.mem.sliceAsBytes(tokens));

    var vis_va: u64 = 0;
    var vis_pos_va: u64 = 0;
    var vis_cnt: u32 = 0;
    if (vis_positions) |vp| {
        if (vp.len > 0) {
            vis_va = vis_embeds_va orelse return error.InvalidArgs;
            if (vp.len > ws.max_chunk) return error.InvalidArgs;
            try m.device.copyH2D(ws.arena.buf, ws.vis_pos_s.offset, std.mem.sliceAsBytes(vp));
            vis_pos_va = ws.vis_pos_s.va;
            vis_cnt = @intCast(vp.len);
        }
    }

    try runPrefillChunkCoreForSeq(
        m,
        ws,
        q,
        sig,
        k,
        kv_mode,
        seq_idx,
        ws.tokens_s.va,
        start_pos,
        tokens.len,
        capture_last,
        out_taps_bf16 != null,
        false,
        false,
        vis_va,
        vis_pos_va,
        vis_cnt,
        sampling,
        start_pos + tokens.len,
    );

    if (out_logits) |olg| {
        try m.device.copyD2H(std.mem.sliceAsBytes(olg), m.arena.buf, m.out_logits_slice.offset);
    }
    if (out_taps_bf16) |ot| {
        try m.device.copyD2H(std.mem.sliceAsBytes(ot), m.arena.buf, m.taps_bf16_slice.offset);
    }
    if (out_token) |otok| {
        var tok_arr: [1]u32 = undefined;
        try ws.arena.copyOut(m.device, std.mem.sliceAsBytes(&tok_arr), ws.out_tok_s);
        otok.* = tok_arr[0];
    }
}

pub const RaggedDecodeKernels = struct {
    kv_prep_paged: hal.KernelDesc,
    rel_attn_split: hal.KernelDesc,
    rel_attn_reduce: hal.KernelDesc,
    sconv_res: hal.KernelDesc,
    sconv_res_f32: hal.KernelDesc,
    moe_group: hal.KernelDesc,
    moe_fwht_scale: hal.KernelDesc,
    hi2_moe: hal.KernelDesc,
};

pub const RaggedDecodeScratch = struct {
    buf: hal.GpuBuf,
    max_batch: usize,
    max_splits: u32,
    max_tiles_w13: u32,
    max_tiles_w2: u32,
    seq_pos_va: u64,
    seq_pos_off: usize,
    seq_ids_va: u64,
    seq_ids_off: usize,
    split_m_va: u64,
    split_l_va: u64,
    split_o_va: u64,
    active_experts_va: u64,
    expert_offsets_va: u64,
    expert_pairs_va: u64,
    num_active_va: u64,
    x_rot_va: u64,
    gu_va: u64,
    hq_va: u64,
    logits_va: u64,
    logits_off: usize,
    argmax_val_va: u64,
    argmax_idx_va: u64,
    argmax_part_val_va: u64,
    argmax_part_idx_va: u64,
    out_tok_va: u64,
    out_tok_off: usize,
};

fn submitRaggedDecodeMoeBody(
    m: *const decode.MegaModel,
    ws: *const PrefillWorkspace,
    rs: RaggedDecodeScratch,
    q: hal.QueueHandle,
    rk: RaggedDecodeKernels,
    lay: *const abi.Hix2LayerDesc,
    row_offset: usize,
    dec_count: usize,
    first_opts: hal.DispatchOpts,
) !void {
    const H: u32 = cfg.hidden_size;
    const inter: u32 = m.inter_local;
    const top_k: u32 = cfg.num_experts_per_tok;
    const emod = lay.expert_mod;
    const d_u32: u32 = @intCast(dec_count);
    const d_pairs: u32 = d_u32 * top_k;
    const rids_va = ws.router_ids_s.va + @as(u64, row_offset) * top_k * @sizeOf(u32);
    const ln2_va = ws.ln2_s.va + @as(u64, row_offset) * H * @sizeOf(u16);
    const exp_out_va = ws.expert_outs_s.va + @as(u64, row_offset) * top_k * H * @sizeOf(u16);

    const d_grp = abi.Hix2BatchedMoeGroupArgs{
        .router_ids_va = rids_va,
        .active_experts_va = rs.active_experts_va,
        .expert_offsets_va = rs.expert_offsets_va,
        .expert_pairs_va = rs.expert_pairs_va,
        .num_active_va = rs.num_active_va,
        .m_batch = d_u32,
        .top_k = top_k,
        .expert_mod = emod,
        .pad = 0,
    };
    try m.device.submitKernelEx(q, rk.moe_group, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&d_grp), null, first_opts);

    const d_fw1 = abi.Hix2BatchedMoeFwhtArgs{
        .x_va = ln2_va,
        .experts_desc_va = lay.experts_w13_va,
        .router_ids_va = rids_va,
        .y_rot_va = rs.x_rot_va,
        .pairs = d_pairs,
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
    try m.device.submitKernelEx(q, rk.moe_fwht_scale, .{ d_pairs, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&d_fw1), null, q_par);

    const d_hm1 = abi.Hix2BatchedHi2MoeArgs{
        .x_rot_va = rs.x_rot_va,
        .experts_desc_va = lay.experts_w13_va,
        .active_experts_va = rs.active_experts_va,
        .expert_offsets_va = rs.expert_offsets_va,
        .expert_pairs_va = rs.expert_pairs_va,
        .num_active_va = rs.num_active_va,
        .out_f16_va = rs.gu_va,
        .out_stride = 2 * inter,
        .max_row_tiles = rs.max_tiles_w13,
        .pad0 = 0,
        .pad1 = 0,
    };
    try m.device.submitKernelEx(q, rk.hi2_moe, .{ rs.max_tiles_w13, emod, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&d_hm1), null, q_pipe);
    if (lay.experts_w3_va != 0) {
        var d_hm1_w3 = d_hm1;
        d_hm1_w3.experts_desc_va = lay.experts_w3_va;
        try m.device.submitKernelEx(q, rk.hi2_moe, .{ rs.max_tiles_w13, emod, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&d_hm1_w3), null, q_par);
    }

    const d_fw2 = abi.Hix2BatchedMoeFwhtArgs{
        .x_va = rs.gu_va,
        .experts_desc_va = lay.experts_w2_va,
        .router_ids_va = rids_va,
        .y_rot_va = rs.x_rot_va,
        .pairs = d_pairs,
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
    try m.device.submitKernelEx(q, rk.moe_fwht_scale, .{ d_pairs, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&d_fw2), null, q_pipe);

    const d_hm2 = abi.Hix2BatchedHi2MoeArgs{
        .x_rot_va = rs.x_rot_va,
        .experts_desc_va = lay.experts_w2_va,
        .active_experts_va = rs.active_experts_va,
        .expert_offsets_va = rs.expert_offsets_va,
        .expert_pairs_va = rs.expert_pairs_va,
        .num_active_va = rs.num_active_va,
        .out_f16_va = exp_out_va,
        .out_stride = H,
        .max_row_tiles = rs.max_tiles_w2,
        .pad0 = 0,
        .pad1 = 0,
    };
    try m.device.submitKernelEx(q, rk.hi2_moe, .{ rs.max_tiles_w2, emod, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&d_hm2), null, q_pipe);
}

/// Fuses D decode tokens (rows `[0..D)`) and one P-token prefill chunk (rows `[D..D+P)`)
/// across all 48 visits on TP >= 1 so Stage A/B, D1 o_proj, D3+D4+E MoE, TP AllReduces,
/// and LM head run once per step in unified weight-load passes.
pub fn runRaggedStep48VisitTp(
    models: []const *decode.MegaModel,
    workspaces: []const *PrefillWorkspace,
    scratches: []const RaggedDecodeScratch,
    queues: []const hal.QueueHandle,
    sigs: []hal.Signal,
    kernels: []const Phase3Kernels,
    r_kernels: []const RaggedDecodeKernels,
    tp_group: ?*p2p_tp.TpGroup,
    kv_mode: PagerMod.KvCacheMode,
    dec_tokens: []const u32,
    dec_pos: []const u32,
    dec_seq_ids: []const u32,
    dec_sampling: []const SamplingParams,
    pref_seq_idx: usize,
    pref_pos: usize,
    pref_tokens: []const u32,
    pref_capture_last: bool,
    pref_vis_embeds_vas: ?[]const u64,
    pref_vis_pos_vas: ?[]const u64,
    pref_vis_count: u32,
    pref_sampling: SamplingParams,
    out_dec_tokens: []u32,
    out_pref_token: ?*u32,
    out_pref_taps_bf16: ?[]u16,
    out_lm_logits: ?[]f32,
) !void {
    const w: usize = if (tp_group) |tg| @intCast(tg.world) else 1;
    if (w == 0 or w > abi.HIX2_TP_MAX_WORLD) return error.InvalidArgs;
    if (models.len < w or workspaces.len < w or scratches.len < w or queues.len < w or sigs.len < w or kernels.len < w or r_kernels.len < w) return error.InvalidArgs;

    const D_len = dec_tokens.len;
    const P_len = pref_tokens.len;
    const M_tot = D_len + P_len;
    if (D_len == 0 or P_len == 0 or D_len > scratches[0].max_batch or M_tot > workspaces[0].max_chunk) return error.InvalidArgs;
    if (dec_pos.len != D_len or dec_seq_ids.len != D_len or dec_sampling.len != D_len or out_dec_tokens.len != D_len) return error.InvalidArgs;
    if (pref_vis_count > 0 and (pref_vis_embeds_vas == null or pref_vis_pos_vas == null)) return error.InvalidArgs;

    errdefer for (models[0..w]) |mm| {
        if (mm.expert_pager) |*ep| ep.unpinAllLayers();
    };

    const H = cfg.hidden_size;
    const nh = models[0].num_heads;
    const nkv = models[0].num_kv_heads;
    const hd = cfg.head_dim;
    const q_ch = nh * hd;
    const kv_ch = nkv * hd;
    const top_k = cfg.num_experts_per_tok;
    const D_u32: u32 = @intCast(D_len);
    const P_u32: u32 = @intCast(P_len);
    const M_u32: u32 = @intCast(M_tot);
    const pref_pos_u32: u32 = @intCast(pref_pos);
    const lm_m: usize = D_len + @as(usize, if (pref_capture_last) 1 else 0);
    const lm_m_u32: u32 = @intCast(lm_m);
    const h_grid: u32 = (H + 255) / 256;
    const p32_grid: u32 = (P_u32 + 31) / 32;

    var o_out_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
    var post_attn_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
    var val_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
    var idx_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
    var out_tok_vas: [abi.HIX2_TP_MAX_WORLD]u64 = @splat(0);
    var vocab_offsets: [abi.HIX2_TP_MAX_WORLD]u32 = @splat(0);
    var lst: [abi.HIX2_TP_MAX_WORLD]PrefillLoopState = @splat(PrefillLoopState{});
    const prof_opt = workspaces[0].prof;
    try PrefillWorkspace.emitProfPhase(prof_opt, models[0].device, queues[0], .step_total);

    for (0..w) |r| {
        const m = models[r];
        const ws = workspaces[r];
        const rs = scratches[r];
        try m.pager.ensureRangeAllVisits(pref_seq_idx, pref_pos, P_len + 2);
        for (0..D_len) |di| {
            try m.pager.ensureRangeAllVisits(dec_seq_ids[di], dec_pos[di], 2);
        }
        try m.pager.syncTablesToDevice(m.device, &m.arena);

        try m.device.copyH2D(ws.arena.buf, ws.tokens_s.offset, std.mem.sliceAsBytes(dec_tokens));
        try m.device.copyH2D(ws.arena.buf, ws.tokens_s.offset + D_len * @sizeOf(u32), std.mem.sliceAsBytes(pref_tokens));
        try m.device.copyH2D(rs.buf, rs.seq_pos_off, std.mem.sliceAsBytes(dec_pos));
        try m.device.copyH2D(rs.buf, rs.seq_ids_off, std.mem.sliceAsBytes(dec_seq_ids));

        o_out_vas[r] = ws.o_out_s.va;
        post_attn_vas[r] = ws.post_attn_s.va;
        val_vas[r] = rs.argmax_val_va;
        idx_vas[r] = rs.argmax_idx_va;
        out_tok_vas[r] = rs.out_tok_va;
        vocab_offsets[r] = m.vocab_start;

        const emb_args = abi.Hix2PrefillEmbedArgs{
            .tokens_va = ws.tokens_s.va,
            .embed_table_va = m.embed_table_va,
            .embed_norm_w_va = m.state_struct.embed_norm_w_va,
            .out_hidden_va = ws.hidden_s.va,
            .m_tokens = M_u32,
            .hidden_size = H,
            .rms_eps = cfg.rms_norm_eps,
            .pad = 0,
        };
        try m.device.submitKernelEx(queues[r], kernels[r].embed_norm, .{ M_u32, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&emb_args), null, q_pipe);
        if (pref_vis_count > 0) {
            const inj_k = kernels[r].vis_inject orelse return error.KernelNotLoaded;
            const inj_args = abi.Hix2VitInjectArgs{
                .vis_pos_va = pref_vis_pos_vas.?[r],
                .text_emb_va = ws.hidden_s.va + @as(u64, D_len) * H * @sizeOf(f32),
                .vis_emb_va = pref_vis_embeds_vas.?[r],
                .num_vis_tokens = pref_vis_count,
                .hidden_dim = H,
                .seq_len = P_u32,
                .dst_is_f32 = 1,
            };
            try m.device.submitKernelEx(queues[r], inj_k, .{ pref_vis_count, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&inj_args), null, q_pipe);
        }
    }
    try PrefillWorkspace.emitProfPhase(prof_opt, models[0].device, queues[0], .embed_hc);

    const pref_q_off_u16: u64 = @as(u64, D_len) * q_ch * @sizeOf(u16);
    const pref_kv_off_u16: u64 = @as(u64, D_len) * kv_ch * @sizeOf(u16);
    const pref_rel_off_u16: u64 = @as(u64, D_len) * nh * cfg.d_rel * @sizeOf(u16);
    const pref_sink_off_f32: u64 = @as(u64, D_len) * nh * @sizeOf(f32);
    const pref_dyn_off_f32: u64 = @as(u64, D_len) * nkv * 4 * @sizeOf(f32);
    const pref_h_off_u16: u64 = @as(u64, D_len) * H * @sizeOf(u16);
    const pref_h_off_f32: u64 = @as(u64, D_len) * H * @sizeOf(f32);

    const want_pref_taps = (out_pref_taps_bf16 != null) and pref_capture_last;
    for (0..PagerMod.NUM_VISITS) |v| {
        const ve = PagerMod.VISIT_TABLE[v];
        const l3_cfg = computePrefillL3Splits(pref_pos_u32, P_u32, ve.window, nkv, models[0].mega_ctas, kv_mode);
        const q_tiles: u32 = (P_u32 + 15) / 16;

        for (0..w) |r| {
            const m = models[r];
            const ws = workspaces[r];
            const rs = scratches[r];
            const k = kernels[r];
            const rk = r_kernels[r];
            const lay = &m.layer_descs[ve.layer_idx];
            const pvis = adjustedVisitDesc(m, v, pref_seq_idx, kv_ch);
            const max_l_blocks: u32 = @intCast(m.pager.maxLogicalBlocksForVisit(v));

            // Shared Stage A + Stage B across all D + P tokens
            try submitVisitStageAandB(m, ws, queues[r], k, v, M_tot, pref_capture_last, (r == 0) and want_pref_taps, false, &lst[r]);

            // Stage C1a: Decode slots [0..D) KV prep
            const dkp = abi.Hix2BatchedKvPrepArgs{
                .k_raw_va = ws.k_raw_s.va,
                .v_raw_va = ws.v_raw_s.va,
                .k_state_va = m.pager.kStateVaForSeq(v, 0),
                .v_state_va = m.pager.vStateVaForSeq(v, 0),
                .k_w_va = lay.k_conv_w_va,
                .v_w_va = lay.v_conv_w_va,
                .dyn_k_va = ws.dyn_k_s.va,
                .dyn_v_va = ws.dyn_v_s.va,
                .kv_pool_va = pvis.kv_pool_va,
                .block_table_va = m.pager.blockTableVaForSeq(v, 0),
                .seq_pos_va = rs.seq_pos_va,
                .seq_ids_va = rs.seq_ids_va,
                .m_batch = D_u32,
                .num_kv_heads = nkv,
                .head_dim = hd,
                .is_dynamic = if (lay.is_sliding == 0) 1 else 0,
                .window = ve.window,
                .kv_mode = @backingInt(kv_mode),
                .block_size = PagerMod.BLOCK_SIZE,
                .max_l_blocks = max_l_blocks,
                .qk_clip = cfg.qk_l2_clip_threshold,
                .rms_eps = cfg.rms_norm_eps,
            };
            try m.device.submitKernelEx(queues[r], rk.kv_prep_paged, .{ nkv, D_u32, 1 }, .{ hd, 1, 1 }, 0, std.mem.asBytes(&dkp), null, q_pipe);

            // Stage C1b: Prefill chunk [D..D+P) KV prep + state commit
            const pkp = abi.Hix2PrefillKvPrepArgs{
                .k_raw_va = ws.k_raw_s.va + pref_kv_off_u16,
                .v_raw_va = ws.v_raw_s.va + pref_kv_off_u16,
                .k_state_va = pvis.k_state_va,
                .v_state_va = pvis.v_state_va,
                .k_w_va = lay.k_conv_w_va,
                .v_w_va = lay.v_conv_w_va,
                .dyn_k_va = ws.dyn_k_s.va + pref_dyn_off_f32,
                .dyn_v_va = ws.dyn_v_s.va + pref_dyn_off_f32,
                .kv_pool_va = pvis.kv_pool_va,
                .block_table_va = pvis.block_table_va,
                .m_tokens = P_u32,
                .num_kv_heads = nkv,
                .head_dim = hd,
                .is_dynamic = if (lay.is_sliding == 0) 1 else 0,
                .seq_pos_start = pref_pos_u32,
                .window = ve.window,
                .kv_mode = @backingInt(kv_mode),
                .block_size = PagerMod.BLOCK_SIZE,
                .qk_clip = cfg.qk_l2_clip_threshold,
                .rms_eps = cfg.rms_norm_eps,
            };
            try m.device.submitKernelEx(queues[r], k.kv_prep_paged, .{ nkv, P_u32, 1 }, .{ hd, 1, 1 }, 0, std.mem.asBytes(&pkp), null, q_par);

            const pkvc = abi.Hix2PrefillKvStateCommitArgs{
                .k_raw_va = ws.k_raw_s.va + pref_kv_off_u16,
                .v_raw_va = ws.v_raw_s.va + pref_kv_off_u16,
                .k_state_va = pvis.k_state_va,
                .v_state_va = pvis.v_state_va,
                .m_tokens = P_u32,
                .num_kv_heads = nkv,
                .head_dim = hd,
                .pad = 0,
            };
            try m.device.submitKernelEx(queues[r], k.kv_state_commit, .{ nkv, 1, 1 }, .{ hd, 1, 1 }, 0, std.mem.asBytes(&pkvc), null, q_pipe);

            // Stage C2+C3a: Decode attention [0..D) into ws.attn_out_s[0..D)
            var max_splits_launch: u32 = 1;
            for (dec_pos) |sp| {
                const lo_tok: u32 = if (ve.window > 0 and sp >= ve.window) (sp - ve.window + 1) else 0;
                const sk = decode.computeSplitKv(sp, ve.window);
                const base_lo = (lo_tok / sk) * sk;
                const ns = if (sp >= base_lo) ((sp - base_lo) / sk + 1) else 1;
                if (ns > max_splits_launch) max_splits_launch = ns;
            }
            if (max_splits_launch > rs.max_splits) return error.OutOfMemory;

            const dsp = abi.Hix2BatchedAttnSplitArgs{
                .q_raw_va = ws.q_raw_s.va,
                .q_scale_va = lay.q_scale_va,
                .rel_raw_va = ws.rel_raw_s.va,
                .rel_scale_va = lay.rel_scale_va,
                .rel_proj_t_va = lay.rel_proj_t_va,
                .kv_pool_va = pvis.kv_pool_va,
                .block_table_va = m.pager.blockTableVaForSeq(v, 0),
                .seq_pos_va = rs.seq_pos_va,
                .seq_ids_va = rs.seq_ids_va,
                .split_m_va = rs.split_m_va,
                .split_l_va = rs.split_l_va,
                .split_o_va = rs.split_o_va,
                .m_batch = D_u32,
                .num_heads = nh,
                .num_kv_heads = nkv,
                .head_dim = hd,
                .d_rel = cfg.d_rel,
                .rel_extent = cfg.rel_extent,
                .window = ve.window,
                .kv_mode = @backingInt(kv_mode),
                .block_size = PagerMod.BLOCK_SIZE,
                .max_l_blocks = max_l_blocks,
                .max_splits = rs.max_splits,
                .pad = 0,
                .qk_clip = cfg.qk_l2_clip_threshold,
                .rel_clip = cfg.rel_l2_clip_threshold,
                .log_alpha = cfg.log_scaling_alpha,
                .log_n_floor = @floatFromInt(cfg.log_scaling_n_floor),
            };
            try m.device.submitKernelEx(queues[r], rk.rel_attn_split, .{ nh, max_splits_launch, D_u32 }, .{ 32, 1, 1 }, 0, std.mem.asBytes(&dsp), null, q_pipe);

            // Stage C2+C3b (overlapped with decode split): Prefill split/tiled FlashAttention [D..D+P)
            if (l3_cfg.num_splits == 1) {
                const at_args = abi.Hix2PrefillAttnArgs{
                    .q_raw_va = ws.q_raw_s.va + pref_q_off_u16,
                    .q_scale_va = lay.q_scale_va,
                    .rel_raw_va = ws.rel_raw_s.va + pref_rel_off_u16,
                    .rel_scale_va = lay.rel_scale_va,
                    .rel_proj_t_va = lay.rel_proj_t_va,
                    .sinks_va = ws.sinks_s.va + pref_sink_off_f32,
                    .gate_raw_va = ws.gate_raw_s.va + pref_q_off_u16,
                    .kv_pool_va = pvis.kv_pool_va,
                    .block_table_va = pvis.block_table_va,
                    .out_va = ws.attn_out_s.va + pref_q_off_u16,
                    .m_tokens = P_u32,
                    .seq_pos_start = pref_pos_u32,
                    .num_heads = nh,
                    .num_kv_heads = nkv,
                    .head_dim = hd,
                    .d_rel = cfg.d_rel,
                    .rel_extent = cfg.rel_extent,
                    .window = ve.window,
                    .kv_mode = @backingInt(kv_mode),
                    .block_size = PagerMod.BLOCK_SIZE,
                    .qk_clip = cfg.qk_l2_clip_threshold,
                    .rel_clip = cfg.rel_l2_clip_threshold,
                    .log_alpha = cfg.log_scaling_alpha,
                    .log_n_floor = @floatFromInt(cfg.log_scaling_n_floor),
                    .out_stride = q_ch,
                    .pad = 0,
                };
                const attn_k = if (kv_mode == .fp16) k.attn_tiled_fp16 else k.attn_tiled_i8;
                try m.device.submitKernelEx(queues[r], attn_k, .{ q_tiles, nkv, 1 }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&at_args), null, q_par);
            } else {
                const sp_args = abi.Hix2PrefillAttnSplitArgs{
                    .q_raw_va = ws.q_raw_s.va + pref_q_off_u16,
                    .q_scale_va = lay.q_scale_va,
                    .rel_raw_va = ws.rel_raw_s.va + pref_rel_off_u16,
                    .rel_scale_va = lay.rel_scale_va,
                    .rel_proj_t_va = lay.rel_proj_t_va,
                    .sinks_va = ws.sinks_s.va + pref_sink_off_f32,
                    .gate_raw_va = ws.gate_raw_s.va + pref_q_off_u16,
                    .kv_pool_va = pvis.kv_pool_va,
                    .block_table_va = pvis.block_table_va,
                    .out_va = ws.attn_out_s.va + pref_q_off_u16,
                    .split_o_va = ws.split_o_s.va,
                    .split_m_va = ws.split_m_s.va,
                    .split_l_va = ws.split_l_s.va,
                    .m_tokens = P_u32,
                    .seq_pos_start = pref_pos_u32,
                    .num_heads = nh,
                    .num_kv_heads = nkv,
                    .head_dim = hd,
                    .d_rel = cfg.d_rel,
                    .rel_extent = cfg.rel_extent,
                    .window = ve.window,
                    .kv_mode = @backingInt(kv_mode),
                    .block_size = PagerMod.BLOCK_SIZE,
                    .qk_clip = cfg.qk_l2_clip_threshold,
                    .rel_clip = cfg.rel_l2_clip_threshold,
                    .log_alpha = cfg.log_scaling_alpha,
                    .log_n_floor = @floatFromInt(cfg.log_scaling_n_floor),
                    .out_stride = q_ch,
                    .num_splits = l3_cfg.num_splits,
                    .tiles_per_split = l3_cfg.tiles_per_split,
                    .pad = 0,
                };
                const split_k = if (kv_mode == .fp16) k.attn_l3_split_fp16 else k.attn_l3_split_i8;
                try m.device.submitKernelEx(queues[r], split_k, .{ q_tiles, nkv, l3_cfg.num_splits }, .{ 128, 1, 1 }, 0, std.mem.asBytes(&sp_args), null, q_par);
            }

            const drd = abi.Hix2BatchedAttnReduceArgs{
                .split_m_va = rs.split_m_va,
                .split_l_va = rs.split_l_va,
                .split_o_va = rs.split_o_va,
                .sinks_va = ws.sinks_s.va,
                .gate_raw_va = ws.gate_raw_s.va,
                .seq_pos_va = rs.seq_pos_va,
                .out_va = ws.attn_out_s.va,
                .m_batch = D_u32,
                .num_heads = nh,
                .head_dim = hd,
                .window = ve.window,
                .max_splits = rs.max_splits,
                .override_num_splits = 0,
            };
            try m.device.submitKernelEx(queues[r], rk.rel_attn_reduce, .{ nh, D_u32, 1 }, .{ hd, 1, 1 }, 0, std.mem.asBytes(&drd), null, q_pipe);

            if (l3_cfg.num_splits > 1) {
                const cb_args = abi.Hix2PrefillAttnCombineArgs{
                    .split_o_va = ws.split_o_s.va,
                    .split_m_va = ws.split_m_s.va,
                    .split_l_va = ws.split_l_s.va,
                    .sinks_va = ws.sinks_s.va + pref_sink_off_f32,
                    .gate_raw_va = ws.gate_raw_s.va + pref_q_off_u16,
                    .out_va = ws.attn_out_s.va + pref_q_off_u16,
                    .m_tokens = P_u32,
                    .num_heads = nh,
                    .head_dim = hd,
                    .num_splits = l3_cfg.num_splits,
                    .out_stride = q_ch,
                    .pad = 0,
                };
                try m.device.submitKernelEx(queues[r], k.attn_l3_combine, .{ P_u32, nh, 1 }, .{ 32, 1, 1 }, 0, std.mem.asBytes(&cb_args), null, q_par);
            }

            // Stage D1: Unified O_proj across D + P tokens
            const o_seg = [_]abi.Hix2DenseGemmSeg{
                .{ .x_va = ws.attn_out_s.va, .w_va = lay.w_o_va, .out_va = ws.o_out_s.va, .g_begin = 0, .g_end = 0, .n_rows = H, .ldx = q_ch, .ldo = H, .out_f32 = 0 },
            };
            try submitDenseGemmWithPartial(m.device, queues[r], m.dev_idx, k, M_u32, q_ch, &o_seg, false, .{ .va = ws.expert_outs_s.va, .bytes = ws.expert_outs_s.size }, q_pipe);
        }

        if (w > 1) {
            try tp_group.?.allReduceF16Async(o_out_vas[0..w], o_out_vas[0..w], M_tot * H, queues[0..w]);
        }
        try PrefillWorkspace.emitProfPhase(prof_opt, models[0].device, queues[0], .attn);

        for (0..w) |r| {
            const m = models[r];
            const ws = workspaces[r];
            const rs = scratches[r];
            const k = kernels[r];
            const lay = &m.layer_descs[ve.layer_idx];
            const pvis = adjustedVisitDesc(m, v, pref_seq_idx, kv_ch);
            const bs_stride: u32 = @intCast(ws.max_chunk * H);

            // Stage D2a: Decode post_attn SConv [0..D)
            const dscr = abi.Hix2BatchedSconvResArgs{
                .o_out_va = ws.o_out_s.va,
                .attn_state_va = m.pager.attnStateVaForSeq(v, 0),
                .conv_w_va = lay.post_attn_conv_w_va,
                .hidden_va = ws.hidden_s.va,
                .residual_va = ws.residual_s.va,
                .block_states_va = ws.block_states_s.va,
                .seq_pos_va = rs.seq_pos_va,
                .seq_ids_va = rs.seq_ids_va,
                .m_batch = D_u32,
                .hidden_size = H,
                .is_boundary = lay.is_boundary,
                .n_blocks = lst[r].n_blocks,
                .block_stride_elems = bs_stride,
                .pad = 0,
            };
            try m.device.submitKernelEx(queues[r], r_kernels[r].sconv_res, .{ h_grid, D_u32, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&dscr), null, q_pipe);

            // Stage D2b: Prefill post_attn SConv + state commit [D..D+P)
            const pscr = abi.Hix2PrefillSconvResArgs{
                .o_out_va = ws.o_out_s.va + pref_h_off_u16,
                .attn_state_va = pvis.attn_state_va,
                .conv_w_va = lay.post_attn_conv_w_va,
                .post_attn_va = ws.post_attn_s.va + pref_h_off_f32,
                .hidden_va = ws.hidden_s.va + pref_h_off_f32,
                .residual_va = ws.residual_s.va + pref_h_off_f32,
                .block_states_va = ws.block_states_s.va + pref_h_off_f32,
                .m_tokens = P_u32,
                .hidden_size = H,
                .seq_pos_start = pref_pos_u32,
                .is_boundary = lay.is_boundary,
                .n_blocks = lst[r].n_blocks,
                .block_stride_elems = bs_stride,
            };
            try m.device.submitKernelEx(queues[r], k.sconv_residual, .{ h_grid, p32_grid, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&pscr), null, q_par);
            const pscom = SconvCommitArgs{
                .src_va = ws.o_out_s.va + pref_h_off_u16,
                .state_f32_va = pvis.attn_state_va,
                .m_tokens = P_u32,
                .hidden_size = H,
            };
            try m.device.submitKernelEx(queues[r], k.sconv_state_commit_f16, .{ h_grid, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&pscom), null, q_pipe);

            if (lay.is_boundary != 0) lst[r].n_blocks += 1;

            // Shared Stage D3 + D4 across all D + P tokens; Stage E splits decode [0..D) on exact HI2 MoE
            // and prefill [D..D+P) on high-throughput A8 MoE before fused weighted sum + TP reduction.
            try submitVisitD3AndRouter(m, ws, queues[r], k, v, M_tot, lst[r].n_blocks);
            if (models[0].expert_pager != null) {
                try m.device.submitBarrier(queues[r], &.{}, &sigs[r]);
            } else {
                try submitRaggedDecodeMoeBody(m, ws, rs, queues[r], r_kernels[r], lay, 0, D_len, q_pipe);
                try submitVisitMoEA8PrefillCore(m, ws, queues[r], k, v, D_len, P_len, q_par);
                try submitPrefillMoeWeightedSum(m, ws, queues[r], k, M_tot);
            }
        }

        if (models[0].expert_pager != null) {
            const tk_usize: usize = @intCast(top_k);
            for (0..w) |r| {
                try models[r].device.waitSignal(queues[r], &sigs[r], 10_000_000_000);
            }
            const rids_host = try readRouterIdsHost(models[0], workspaces[0], 0, M_tot);
            const emod = models[0].layer_descs[ve.layer_idx].expert_mod;
            const cap_slots = models[0].expert_pager.?.layerVramSlots(ve.layer_idx);
            const uniq_all = decode.dedupU32ModInto(rids_host, emod, models[0].host_uniq_eids);
            if (uniq_all <= cap_slots) {
                for (0..w) |r| {
                    try models[r].expert_pager.?.prepareLayerExperts(ve.layer_idx, models[0].host_uniq_eids[0..uniq_all], queues[r]);
                    try submitRaggedDecodeMoeBody(models[r], workspaces[r], scratches[r], queues[r], r_kernels[r], &models[r].layer_descs[ve.layer_idx], 0, D_len, q_pipe);
                    try submitVisitMoEA8PrefillCore(models[r], workspaces[r], queues[r], kernels[r], v, D_len, P_len, q_par);
                    try submitPrefillMoeWeightedSum(models[r], workspaces[r], queues[r], kernels[r], M_tot);
                }
            } else {
                var sub_start: usize = 0;
                while (sub_start < D_len) {
                    if (sub_start > 0) {
                        for (0..w) |r| try models[r].device.submitBarrier(queues[r], &.{}, &sigs[r]);
                        for (0..w) |r| try models[r].device.waitSignal(queues[r], &sigs[r], 10_000_000_000);
                    }
                    const sub = try visit_ops.packNextMoeSubBatch(rids_host, sub_start, D_len, tk_usize, emod, cap_slots, models[0].host_uniq_eids);
                    for (0..w) |r| {
                        try models[r].expert_pager.?.prepareLayerExperts(ve.layer_idx, models[0].host_uniq_eids[0..sub.uniq_n], queues[r]);
                        try submitRaggedDecodeMoeBody(models[r], workspaces[r], scratches[r], queues[r], r_kernels[r], &models[r].layer_descs[ve.layer_idx], sub_start, sub.sub_end - sub_start, q_pipe);
                    }
                    sub_start = sub.sub_end;
                }
                for (0..w) |r| try models[r].device.submitBarrier(queues[r], &.{}, &sigs[r]);
                for (0..w) |r| try models[r].device.waitSignal(queues[r], &sigs[r], 10_000_000_000);

                var p_sub_start: usize = 0;
                while (p_sub_start < P_len) {
                    if (p_sub_start > 0) {
                        for (0..w) |r| try models[r].device.submitBarrier(queues[r], &.{}, &sigs[r]);
                        for (0..w) |r| try models[r].device.waitSignal(queues[r], &sigs[r], 10_000_000_000);
                    }
                    const sub = try visit_ops.packNextMoeSubBatch(rids_host[D_len * tk_usize ..], p_sub_start, P_len, tk_usize, emod, cap_slots, models[0].host_uniq_eids);
                    for (0..w) |r| {
                        try models[r].expert_pager.?.prepareLayerExperts(ve.layer_idx, models[0].host_uniq_eids[0..sub.uniq_n], queues[r]);
                        try submitVisitMoEA8PrefillCore(models[r], workspaces[r], queues[r], kernels[r], v, D_len + p_sub_start, sub.sub_end - p_sub_start, q_pipe);
                    }
                    p_sub_start = sub.sub_end;
                }
                for (0..w) |r| {
                    try submitPrefillMoeWeightedSum(models[r], workspaces[r], queues[r], kernels[r], M_tot);
                }
            }
        }

        if (w > 1) {
            try tp_group.?.allReduceF32Async(post_attn_vas[0..w], post_attn_vas[0..w], M_tot * H, queues[0..w]);
        }

        for (0..w) |r| {
            const m = models[r];
            const ws = workspaces[r];
            const rs = scratches[r];
            const k = kernels[r];
            const rk = r_kernels[r];
            const lay = &m.layer_descs[ve.layer_idx];
            const pvis = adjustedVisitDesc(m, v, pref_seq_idx, kv_ch);
            const bs_stride: u32 = @intCast(ws.max_chunk * H);

            // Decode post_mlp SConv + residual [0..D)
            const dmlp = abi.Hix2BatchedSconvResArgs{
                .o_out_va = ws.post_attn_s.va,
                .attn_state_va = m.pager.mlpStateVaForSeq(v, 0),
                .conv_w_va = lay.post_mlp_conv_w_va,
                .hidden_va = ws.hidden_s.va,
                .residual_va = ws.residual_s.va,
                .block_states_va = ws.block_states_s.va,
                .seq_pos_va = rs.seq_pos_va,
                .seq_ids_va = rs.seq_ids_va,
                .m_batch = D_u32,
                .hidden_size = H,
                .is_boundary = 0,
                .n_blocks = lst[r].n_blocks,
                .block_stride_elems = bs_stride,
                .pad = 0,
            };
            try m.device.submitKernelEx(queues[r], rk.sconv_res_f32, .{ h_grid, D_u32, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&dmlp), null, q_pipe);

            // Prefill post_mlp SConv + state commit [D..D+P)
            const scr_k = k.sconv_residual_f32 orelse return error.KernelNotLoaded;
            const pmlp = abi.Hix2PrefillSconvResArgs{
                .o_out_va = ws.post_attn_s.va + pref_h_off_f32,
                .attn_state_va = pvis.mlp_state_va,
                .conv_w_va = lay.post_mlp_conv_w_va,
                .post_attn_va = 0,
                .hidden_va = ws.residual_s.va + pref_h_off_f32,
                .residual_va = ws.hidden_s.va + pref_h_off_f32,
                .block_states_va = ws.block_states_s.va + pref_h_off_f32,
                .m_tokens = P_u32,
                .hidden_size = H,
                .seq_pos_start = pref_pos_u32,
                .is_boundary = 0,
                .n_blocks = lst[r].n_blocks,
                .block_stride_elems = bs_stride,
            };
            try m.device.submitKernelEx(queues[r], scr_k, .{ h_grid, p32_grid, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&pmlp), null, q_par);

            const scom_k = k.sconv_state_commit_f32 orelse return error.KernelNotLoaded;
            const pscom_f32 = SconvCommitArgs{
                .src_va = ws.post_attn_s.va + pref_h_off_f32,
                .state_f32_va = pvis.mlp_state_va,
                .m_tokens = P_u32,
                .hidden_size = H,
            };
            try m.device.submitKernelEx(queues[r], scom_k, .{ h_grid, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&pscom_f32), null, q_pipe);
        }
        try PrefillWorkspace.emitProfPhase(prof_opt, models[0].device, queues[0], .moe);
    }

    // Final AttnRes + RMSNorm + Unified LM Head for D decode tokens (+ last prefill token if pref_capture_last)
    for (0..w) |r| {
        const m = models[r];
        const ws = workspaces[r];
        const rs = scratches[r];
        const k = kernels[r];
        const bs_stride: u32 = @intCast(ws.max_chunk * H);
        const v_loc: u32 = m.vocab_local;

        const far_dec = abi.Hix2PrefillAttnResArgs{
            .block_states_va = ws.block_states_s.va,
            .partial_va = ws.hidden_s.va,
            .query_va = m.final_ar_q_va,
            .norm_w_va = 0,
            .out_f32_va = ws.ar_qkv_s.va,
            .out_f16_va = 0,
            .m_tokens = D_u32,
            .n_blocks = lst[r].n_blocks,
            .num_queries = 1,
            .hidden_size = H,
            .block_stride_elems = bs_stride,
            .tok_stride_elems = H,
            .eps = cfg.rms_norm_eps,
            .pad = 0,
        };
        try m.device.submitKernelEx(queues[r], k.attn_res, .{ D_u32, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&far_dec), null, q_pipe);

        if (pref_capture_last) {
            const last_off = @as(u64, M_tot - 1) * H * @sizeOf(f32);
            const far_pref = abi.Hix2PrefillAttnResArgs{
                .block_states_va = ws.block_states_s.va + last_off,
                .partial_va = ws.hidden_s.va + last_off,
                .query_va = m.final_ar_q_va,
                .norm_w_va = 0,
                .out_f32_va = ws.ar_qkv_s.va + @as(u64, D_len) * H * @sizeOf(f32),
                .out_f16_va = 0,
                .m_tokens = 1,
                .n_blocks = lst[r].n_blocks,
                .num_queries = 1,
                .hidden_size = H,
                .block_stride_elems = bs_stride,
                .tok_stride_elems = 0,
                .eps = cfg.rms_norm_eps,
                .pad = 0,
            };
            try m.device.submitKernelEx(queues[r], k.attn_res, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&far_pref), null, q_par);
        }

        for (0..lm_m) |ti| {
            const is_pref_last = pref_capture_last and (ti == D_len);
            const wt: u32 = if (r == 0 and is_pref_last and want_pref_taps) 1 else 0;
            const tap_va: u64 = if (wt != 0) (m.taps_bf16_slice.va + 3 * H * @sizeOf(u16)) else 0;
            const fn_args = abi.Hix2PrefillFinalNormArgs{
                .in_f32_va = ws.ar_qkv_s.va + @as(u64, ti) * H * @sizeOf(f32),
                .norm_w_va = m.final_norm_w_va,
                .out_f16_va = rs.hq_va + @as(u64, ti) * H * @sizeOf(u16),
                .tap_bf16_va = tap_va,
                .hidden_size = H,
                .write_tap = wt,
                .rms_eps = cfg.rms_norm_eps,
                .pad = 0,
            };
            try m.device.submitKernelEx(queues[r], k.final_norm_tap, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&fn_args), null, if (ti == 0) q_pipe else q_par);
        }

        if (lm_m_u32 <= 16) {
            const lm = abi.Hix2DenseGemvArgs{
                .x_va = rs.hq_va,
                .w_va = m.lm_head_w_va,
                .out_f16_va = 0,
                .out_f32_va = rs.logits_va,
                .m_tokens = lm_m_u32,
                .n_rows = v_loc,
                .k_cols = H,
                .use_slc = if (lm_m_u32 == 1) 1 else 0,
            };
            try m.device.submitKernelEx(queues[r], k.dense_gemv, .{ (v_loc + 1) / 2, lm_m_u32, 1 }, .{ 64, 1, 1 }, 0, std.mem.asBytes(&lm), null, q_pipe);
        } else {
            const lm_seg = [_]abi.Hix2DenseGemmSeg{
                .{ .x_va = rs.hq_va, .w_va = m.lm_head_w_va, .out_va = rs.logits_va, .g_begin = 0, .g_end = 0, .n_rows = v_loc, .ldx = H, .ldo = v_loc, .out_f32 = 1 },
            };
            try submitDenseGemm(m.device, queues[r], k, lm_m_u32, H, &lm_seg, true);
        }

        if (w == 1) {
            const use_two_stage = (v_loc >= 4096 and k.softcap_argmax_part != null and k.softcap_argmax_final != null);
            const n_parts: u32 = if (use_two_stage) @min(@as(u32, 64), (v_loc + 1023) / 1024) else 0;
            var any_two_stage = false;
            for (0..lm_m) |ti| {
                const is_pref_last = pref_capture_last and (ti == D_len);
                const sp = if (is_pref_last) pref_sampling else dec_sampling[ti];
                const step_idx: u64 = if (is_pref_last) (pref_pos + P_len) else dec_pos[ti];
                const l_va = rs.logits_va + @as(u64, ti) * v_loc * @sizeOf(f32);
                const o_va = rs.out_tok_va + @as(u64, ti) * @sizeOf(u32);
                const end_sig: ?*hal.Signal = if (lm_m == 1 and (sp.temperature > 0.0 or !use_two_stage)) &sigs[0] else null;
                const s_opts = hal.DispatchOpts{ .barrier = (ti == 0), .flush_doorbell = (lm_m == 1 and (sp.temperature > 0.0 or !use_two_stage)) };
                if (sp.temperature > 0.0) {
                    const sm_k = k.sample_logits orelse return error.KernelNotLoaded;
                    const s_args = abi.Hix2SampleLogitsArgs{
                        .logits_va = l_va,
                        .out_tok_va = o_va,
                        .vocab_size = v_loc,
                        .top_k = sp.top_k,
                        .softcap = SOFTCAP,
                        .temperature = sp.temperature,
                        .top_p = sp.top_p,
                        .rand_u01 = randU01FromSeed(sp.seed, step_idx),
                    };
                    try m.device.submitKernelEx(queues[0], sm_k, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&s_args), end_sig, s_opts);
                } else if (use_two_stage) {
                    any_two_stage = true;
                    const p_args = abi.Hix2SoftcapArgmaxPartArgs{
                        .logits_va = l_va,
                        .part_val_va = rs.argmax_part_val_va + @as(u64, ti) * 64 * 4,
                        .part_idx_va = rs.argmax_part_idx_va + @as(u64, ti) * 64 * 4,
                        .vocab_size = v_loc,
                        .softcap = SOFTCAP,
                    };
                    try m.device.submitKernelEx(queues[0], k.softcap_argmax_part.?, .{ n_parts, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&p_args), null, s_opts);
                } else {
                    const sc_args = abi.Hix2SoftcapArgmaxArgs{
                        .logits_va = l_va,
                        .out_tok_va = o_va,
                        .vocab_size = v_loc,
                        .softcap = SOFTCAP,
                    };
                    try m.device.submitKernelEx(queues[0], k.softcap_argmax, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&sc_args), end_sig, s_opts);
                }
            }
            if (any_two_stage) {
                var first_s2 = true;
                for (0..lm_m) |ti| {
                    const is_pref_last = pref_capture_last and (ti == D_len);
                    const sp = if (is_pref_last) pref_sampling else dec_sampling[ti];
                    if (sp.temperature > 0.0) continue;
                    const f_args = abi.Hix2SoftcapArgmaxFinalArgs{
                        .part_val_va = rs.argmax_part_val_va + @as(u64, ti) * 64 * 4,
                        .part_idx_va = rs.argmax_part_idx_va + @as(u64, ti) * 64 * 4,
                        .out_tok_va = rs.out_tok_va + @as(u64, ti) * @sizeOf(u32),
                        .out_val_va = 0,
                        .num_parts = n_parts,
                        .pad = 0,
                    };
                    try m.device.submitKernelEx(queues[0], k.softcap_argmax_final.?, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&f_args), null, .{ .barrier = first_s2, .flush_doorbell = false });
                    first_s2 = false;
                }
            }
            if (lm_m > 1 or any_two_stage) {
                try m.device.submitBarrier(queues[0], &.{}, &sigs[0]);
            }
        } else if (v_loc >= 4096 and k.softcap_argmax_part != null and k.softcap_argmax_final != null) {
            try submitTwoStageArgmax(
                m.device,
                queues[r],
                k.softcap_argmax_part.?,
                k.softcap_argmax_final.?,
                rs.logits_va,
                v_loc,
                rs.argmax_part_val_va,
                rs.argmax_part_idx_va,
                rs.argmax_idx_va,
                rs.argmax_val_va,
                v_loc,
                lm_m,
                SOFTCAP,
                null,
                .{ .barrier = true, .flush_doorbell = true },
            );
        } else {
            const sav_k = k.softcap_argmax_val orelse return error.KernelNotLoaded;
            for (0..lm_m) |ti| {
                const sav = SoftcapArgmaxValArgs{
                    .logits_va = rs.logits_va + @as(u64, ti) * v_loc * @sizeOf(f32),
                    .out_val_va = rs.argmax_val_va + @as(u64, ti) * @sizeOf(f32),
                    .out_idx_va = rs.argmax_idx_va + @as(u64, ti) * @sizeOf(u32),
                    .vocab_size = v_loc,
                    .softcap = SOFTCAP,
                };
                try m.device.submitKernelEx(queues[r], sav_k, .{ 1, 1, 1 }, .{ 256, 1, 1 }, 0, std.mem.asBytes(&sav), null, .{ .barrier = (ti == 0), .flush_doorbell = (ti + 1 == lm_m) });
            }
        }
    }

    if (w > 1) {
        try tp_group.?.argmaxF32(val_vas[0..w], idx_vas[0..w], out_tok_vas[0..w], vocab_offsets[0..w], lm_m, queues[0..w], sigs[0..w]);
    } else {
        try models[0].device.waitSignal(queues[0], &sigs[0], 60_000_000_000);
    }

    var tok_buf: [65]u32 = undefined;
    try models[0].device.copyD2H(std.mem.sliceAsBytes(tok_buf[0..lm_m]), scratches[0].buf, scratches[0].out_tok_off);
    @memcpy(out_dec_tokens, tok_buf[0..D_len]);
    if (out_pref_token) |pt| {
        if (pref_capture_last) pt.* = tok_buf[D_len];
    }
    if (out_pref_taps_bf16) |ot| {
        if (pref_capture_last) {
            try models[0].device.copyD2H(std.mem.sliceAsBytes(ot), models[0].arena.buf, models[0].taps_bf16_slice.offset);
        }
    }
    if (out_lm_logits) |olg| {
        const v_full = models[0].vocab_size;
        for (0..w) |r| {
            const m = models[r];
            const rs = scratches[r];
            for (0..lm_m) |ti| {
                const dst = olg[ti * v_full + m.vocab_start .. ti * v_full + m.vocab_start + m.vocab_local];
                try m.device.copyD2H(std.mem.sliceAsBytes(dst), rs.buf, rs.logits_off + ti * @as(usize, m.vocab_local) * @sizeOf(f32));
            }
        }
    }
    for (models[0..w]) |mm| {
        if (mm.expert_pager) |*ep| ep.unpinAllLayers();
    }
}

test "computePrefillL3Splits CU scaling" {
    try std.testing.expectEqual(@as(u32, 1), computePrefillL3Splits(65536, 256, 512, 8, 96, .fp16).num_splits);
    try std.testing.expectEqual(@as(u32, 1), computePrefillL3Splits(0, 1024, 0, 8, 96, .fp16).num_splits);

    try std.testing.expectEqual(@as(u32, 8), computePrefillL3Splits(16384, 256, 0, 8, 60, .fp16).num_splits);
    try std.testing.expectEqual(@as(u32, 8), computePrefillL3Splits(16384, 256, 0, 8, 72, .fp16).num_splits);
    try std.testing.expectEqual(@as(u32, 4), computePrefillL3Splits(16384, 256, 0, 8, 72, .int8_per32).num_splits);
    try std.testing.expectEqual(@as(u32, 8), computePrefillL3Splits(16384, 256, 0, 8, 96, .fp16).num_splits);

    try std.testing.expectEqual(@as(u32, 16), computePrefillL3Splits(32768, 512, 0, 8, 96, .fp16).num_splits);
    try std.testing.expectEqual(@as(u32, 12), computePrefillL3Splits(32768, 512, 0, 8, 96, .int8_per32).num_splits);
    try std.testing.expectEqual(@as(u32, 8), computePrefillL3Splits(32768, 512, 0, 8, 72, .fp16).num_splits);
    try std.testing.expectEqual(@as(u32, 4), computePrefillL3Splits(32768, 512, 0, 8, 72, .int8_per32).num_splits);

    try std.testing.expectEqual(@as(u32, 8), computePrefillL3Splits(131072, 16, 0, 8, 60, .fp16).num_splits);
    try std.testing.expectEqual(@as(u32, 9), computePrefillL3Splits(131072, 16, 0, 8, 72, .fp16).num_splits);
    try std.testing.expectEqual(@as(u32, 16), computePrefillL3Splits(131072, 16, 0, 8, 96, .fp16).num_splits);
    try std.testing.expectEqual(@as(u32, 12), computePrefillL3Splits(131072, 16, 0, 8, 96, .int8_per32).num_splits);

    try std.testing.expectEqual(@as(u32, 24), computePrefillL3Splits(131072, 16, 0, 4, 96, .fp16).num_splits);
    try std.testing.expectEqual(@as(u32, 8), computePrefillL3Splits(4096, 16, 0, 8, 96, .fp16).num_splits);
    try std.testing.expectEqual(abi.HIX2_PREFILL_MAX_SPLITS, computePrefillL3Splits(131072, 16, 0, 2, 96, .fp16).num_splits);
}
