const std = @import("std");
const abi = @import("abi");
const hal = @import("../../hal/hal.zig");
const aql_graph = @import("../../hal/aql_graph.zig");
const arena_mod = @import("../../mem/arena.zig");
const KvPagerMod = @import("../../mem/kv_pager.zig");
const KvOffloadMod = @import("../../mem/kv_offload.zig");
const hix2pack = @import("../../loader/hix2pack.zig");
const hi2_v5 = @import("../../loader/hi2_v5.zig");
const hi2_v6 = @import("../../loader/hi2_v6.zig");
const model_config = @import("../../loader/model_config.zig");
const backend_mod = @import("../backend.zig");
const api = @import("../../server/openai_anthropic.zig");
const dense_gemm = @import("../dense_gemm.zig");
const spec = @import("../../spec/spec.zig");
const ngram = @import("ngram.zig");

comptime {
    if (@sizeOf(abi.Hix2Qwen4MtpGemmaNormArgs) != 40) @compileError("Hix2Qwen4MtpGemmaNormArgs size mismatch");
    if (@sizeOf(abi.Hix2Qwen4MtpBroadcastAddArgs) != 40) @compileError("Hix2Qwen4MtpBroadcastAddArgs size mismatch");
    if (@sizeOf(abi.Hix2Qwen4MtpSwigluArgs) != 32) @compileError("Hix2Qwen4MtpSwigluArgs size mismatch");
    if (@sizeOf(abi.Hix2Qwen4MtpMoeGateUpArgs) != 48) @compileError("Hix2Qwen4MtpMoeGateUpArgs size mismatch");
    if (@sizeOf(abi.Hix2Qwen4MtpMoeDownArgs) != 48) @compileError("Hix2Qwen4MtpMoeDownArgs size mismatch");
    if (@sizeOf(abi.Hix2Qwen4MtpDenseW8Args) != 48) @compileError("Hix2Qwen4MtpDenseW8Args size mismatch");
    if (@sizeOf(abi.Hix2Qwen4MtpMoeGateUpW8Args) != 56) @compileError("Hix2Qwen4MtpMoeGateUpW8Args size mismatch");
    if (@sizeOf(abi.Hix2Qwen4MtpMoeDownW8Args) != 56) @compileError("Hix2Qwen4MtpMoeDownW8Args size mismatch");
    if (@sizeOf(abi.Hix2Qwen4MtpQ4LmArgmaxArgs) != 64) @compileError("Hix2Qwen4MtpQ4LmArgmaxArgs size mismatch");
    if (@sizeOf(abi.Hix2Qwen4MtpMegaState) != 776) @compileError("Hix2Qwen4MtpMegaState size mismatch");
    if (@sizeOf(abi.Hix2Qwen4MtpMegaStepArgs) != 72) @compileError("Hix2Qwen4MtpMegaStepArgs size mismatch");
    if (@sizeOf(abi.Hix2Dflash2HcMeanArgs) != 40) @compileError("Hix2Dflash2HcMeanArgs size mismatch");
    if (@sizeOf(abi.Hix2Dflash2EmbedRmsNormArgs) != 48) @compileError("Hix2Dflash2EmbedRmsNormArgs size mismatch");
    if (@sizeOf(abi.Hix2Dflash2RmsNormArgs) != 40) @compileError("Hix2Dflash2RmsNormArgs size mismatch");
    if (@sizeOf(abi.Hix2Dflash2AddRmsNormArgs) != 48) @compileError("Hix2Dflash2AddRmsNormArgs size mismatch");
    if (@sizeOf(abi.Hix2Dflash2W8GemmArgs) != 56) @compileError("Hix2Dflash2W8GemmArgs size mismatch");
    if (@sizeOf(abi.Hix2Dflash2F16GemmArgs) != 56) @compileError("Hix2Dflash2F16GemmArgs size mismatch");
    if (@sizeOf(abi.Hix2Dflash2GroupedConvArgs) != 64) @compileError("Hix2Dflash2GroupedConvArgs size mismatch");
    if (@sizeOf(abi.Hix2Dflash2CtxKvPrepArgs) != 72) @compileError("Hix2Dflash2CtxKvPrepArgs size mismatch");
    if (@sizeOf(abi.Hix2Dflash2QkPrepArgs) != 104) @compileError("Hix2Dflash2QkPrepArgs size mismatch");
    if (@sizeOf(abi.Hix2Dflash2AttnArgs) != 72) @compileError("Hix2Dflash2AttnArgs size mismatch");
    if (@sizeOf(abi.Hix2Dflash2SwigluArgs) != 32) @compileError("Hix2Dflash2SwigluArgs size mismatch");
    if (@sizeOf(abi.Hix2Dflash2TopkArgs) != 64) @compileError("Hix2Dflash2TopkArgs size mismatch");
    if (@sizeOf(abi.Hix2Dflash2ScoreEdgesArgs) != 88) @compileError("Hix2Dflash2ScoreEdgesArgs size mismatch");
    if (@sizeOf(abi.Hix2Dflash2SelectorWalkArgs) != 48) @compileError("Hix2Dflash2SelectorWalkArgs size mismatch");
    if (@sizeOf(abi.Hix2Qwen4QsaPrepArgs) != 152) @compileError("Hix2Qwen4QsaPrepArgs size mismatch");
    if (@sizeOf(abi.Hix2Qwen4QsaIdxPrepArgs) != 96) @compileError("Hix2Qwen4QsaIdxPrepArgs size mismatch");
    if (@sizeOf(abi.Hix2Qwen4VitGemmArgs) != 64) @compileError("Hix2Qwen4VitGemmArgs size mismatch");
    if (@sizeOf(abi.Hix2Qwen4VitPosAddArgs) != 48) @compileError("Hix2Qwen4VitPosAddArgs size mismatch");
    if (@sizeOf(abi.Hix2Qwen4VitQkvRopeArgs) != 40) @compileError("Hix2Qwen4VitQkvRopeArgs size mismatch");
    if (@sizeOf(abi.Hix2Qwen4VitAttnArgs) != 48) @compileError("Hix2Qwen4VitAttnArgs size mismatch");
    if (@sizeOf(abi.Hix2Qwen4EmbedInjectArgs) != 32) @compileError("Hix2Qwen4EmbedInjectArgs size mismatch");
    if (@sizeOf(abi.Hix2Qwen4QsaIdxTopkArgs) != 72) @compileError("Hix2Qwen4QsaIdxTopkArgs size mismatch");
    if (@sizeOf(abi.Hix2Qwen4QsaAttnArgs) != 112) @compileError("Hix2Qwen4QsaAttnArgs size mismatch");
    if (@sizeOf(abi.Hix2Qwen4QsaAttnSplitArgs) != 120) @compileError("Hix2Qwen4QsaAttnSplitArgs size mismatch");
    if (@sizeOf(abi.Hix2Qwen4QsaAttnReduceArgs) != 48) @compileError("Hix2Qwen4QsaAttnReduceArgs size mismatch");
    if (@sizeOf(abi.Hix2Qwen4QsaKvResolveItem) != 40) @compileError("Hix2Qwen4QsaKvResolveItem size mismatch");
    if (@sizeOf(abi.Hix2Qwen4QsaKvResolveArgs) != 80) @compileError("Hix2Qwen4QsaKvResolveArgs size mismatch");
    if (@sizeOf(abi.Hix2Qwen4QsaKvCopyMissesArgs) != 56) @compileError("Hix2Qwen4QsaKvCopyMissesArgs size mismatch");
    if (@sizeOf(abi.Hix2Qwen4QsaKvStageCopyArgs) != 32) @compileError("Hix2Qwen4QsaKvStageCopyArgs size mismatch");
    if (@sizeOf(abi.Hix2Qwen4QsaKvResetRingArgs) != 40) @compileError("Hix2Qwen4QsaKvResetRingArgs size mismatch");
    if (@sizeOf(abi.Hix2Qwen4GdnRecurrenceBatchedArgs) != 144) @compileError("Hix2Qwen4GdnRecurrenceBatchedArgs size mismatch");
    if (@sizeOf(abi.Hix2Qwen4GdnRecNormGateFwhtArgs) != 200) @compileError("Hix2Qwen4GdnRecNormGateFwhtArgs size mismatch");
    if (@sizeOf(abi.Hix2Qwen4GdnConvSilu2dArgs) != 48) @compileError("Hix2Qwen4GdnConvSilu2dArgs size mismatch");
    if (@sizeOf(abi.Hix2Qwen4GdnConvStateCommitArgs) != 32) @compileError("Hix2Qwen4GdnConvStateCommitArgs size mismatch");
    if (@sizeOf(abi.Hix2Qwen4GdnChunkPrepArgs) != 112) @compileError("Hix2Qwen4GdnChunkPrepArgs size mismatch");
    if (@sizeOf(abi.Hix2Qwen4GdnChunkScanArgs) != 80) @compileError("Hix2Qwen4GdnChunkScanArgs size mismatch");
    if (@sizeOf(abi.Hix2MoeUniqueGroup) != 24) @compileError("Hix2MoeUniqueGroup size mismatch");
    if (@sizeOf(abi.Hix2V5GemvA8GroupedArgs) != 64) @compileError("Hix2V5GemvA8GroupedArgs size mismatch");
    if (@sizeOf(abi.Hix2Qwen4PleConvAddBankedArgs) != 120) @compileError("Hix2Qwen4PleConvAddBankedArgs size mismatch");
    if (@sizeOf(abi.Hix2Qwen4GdnConvSiluBankedArgs) != 104) @compileError("Hix2Qwen4GdnConvSiluBankedArgs size mismatch");
    if (@sizeOf(abi.Hix2Qwen4GdnRecNormGateFwhtBankedArgs) != 208) @compileError("Hix2Qwen4GdnRecNormGateFwhtBankedArgs size mismatch");
    if (@sizeOf(abi.Hix2Qwen4GdnRecurrenceBankedArgs) != 144) @compileError("Hix2Qwen4GdnRecurrenceBankedArgs size mismatch");
    if (@sizeOf(abi.Hix2Qwen4QsaIdxRingCommitBankedArgs) != 104) @compileError("Hix2Qwen4QsaIdxRingCommitBankedArgs size mismatch");
    if (@sizeOf(abi.Hix2Qwen4MoeGroupSmallMArgs) != 40) @compileError("Hix2Qwen4MoeGroupSmallMArgs size mismatch");
}

pub const q_pipe = hal.DispatchOpts{ .barrier = true, .flush_doorbell = false };
pub const q_par = hal.DispatchOpts{ .barrier = false, .flush_doorbell = false };
pub const q_sys = hal.DispatchOpts{ .barrier = true, .acquire = .system, .release = .system, .flush_doorbell = false };

pub const GRAPH_MAX_BATCH: usize = 16;
pub const GRAPH_CACHE_CAP: usize = 32;
pub const GRAPH_KA_CAPACITY: usize = 2 * 1024 * 1024;

pub const Qwen4GraphKey = struct {
    n_seqs: u16 = 0,
    m_tokens: u8 = 1,
    is_verify: u8 = 0,
    ple_mode: u8 = 0, // 0=none, 1=async (ple_e_va patched), 3=sync
    sampling_mask: u16 = 0,
    sparse_mask: u16 = 0,
    sampling_sig: u64 = 0,
    slots: [GRAPH_MAX_BATCH]u8 = @splat(0xFF),
    tok_lens: [GRAPH_MAX_BATCH]u8 = @splat(0),
    split_cnts: [GRAPH_MAX_BATCH]u8 = @splat(0),
};

pub const Qwen4GraphCache = aql_graph.AqlGraphCache(Qwen4GraphKey, GRAPH_CACHE_CAP, GRAPH_KA_CAPACITY);
pub const Qwen4GraphEntry = Qwen4GraphCache.Entry;

pub const PleStorageMode = ngram.PleStorageMode;

pub const Qwen4EngineConfig = struct {
    max_seq_len: u32 = 8192,
    max_chunk: u32 = 256,
    max_active_seqs: usize = 2,
    served_model_name: []const u8 = "qwen4-35b-a3b",
    ple_storage: PleStorageMode = .auto,
    kv_mode: KvPagerMod.KvCacheMode = .fp16,
    moe_offload_vram_mb: usize = 0,
    moe_offload_ram_mb: usize = 0,
    moe_offload_vram_slots_per_layer: usize = 0,
    moe_offload_ram_slots_per_layer: usize = 0,
    moe_offload_disk_path: ?[]const u8 = null,
    moe_lookahead: bool = true,
    enable_megakernel: bool = true,
    kv_blocks_per_layer: usize = 0,
    max_snapshots: usize = 16,
    max_vram_snapshots: ?usize = null,
    kv_offload_ram_mb: usize = 0,
    kv_offload_ram_slots: usize = 0,
    kv_offload_disk_path: ?[]const u8 = null,
    kv_resident_tokens: u32 = 0,
    kv_host_tokens: usize = 0,
    qsa_ws_vram_slots: u32 = 0,
    qsa_ws_indexer_budget_override: u32 = 0,
    decode_snapshot_interval: usize = 512,
    enable_graphs: bool = true,
    mixed_prefill_chunk: u32 = 0, // 0=auto (64 on simd>=160, else 32)
    speculator_mode: spec.SpeculatorMode = .auto,
    mtp_model_path: ?[]const u8 = null,
    dflash2_model_path: ?[]const u8 = null,

    pub fn moeOffloadEnabled(self: Qwen4EngineConfig) bool {
        return self.moe_offload_vram_mb > 0 or self.moe_offload_vram_slots_per_layer > 0;
    }

    pub fn kvOffloadEnabled(self: Qwen4EngineConfig) bool {
        return self.kv_offload_ram_mb > 0 or self.kv_offload_ram_slots > 0;
    }
};

pub const Qwen4Kernels = struct {
    // HyperConnections
    hc_expand: hal.KernelDesc,
    hc_norm: hal.KernelDesc,
    hc_silu_div: hal.KernelDesc,
    hc_gate_mix: hal.KernelDesc,
    hc_combine: hal.KernelDesc,
    hc_combine_norm: hal.KernelDesc,
    hc_combine_norm_quant_inj: hal.KernelDesc,
    hc_down_silu_inj: hal.KernelDesc,
    hc_up_gate_mix: hal.KernelDesc,
    hc_inj: hal.KernelDesc,
    hc_up_gate_mix_32x64: hal.KernelDesc,
    hc_up_gate_mix_64x64: hal.KernelDesc,
    hc_quant_rows_i8: hal.KernelDesc,
    hc_up_gate_mix_64x64_i8: hal.KernelDesc,
    hc_up_gate_mix_64x128_i8: hal.KernelDesc,
    hc_up_gate_mix_64x128_i8_shat8: hal.KernelDesc,
    hc_down_silu_inj_64x64_4w_i8: hal.KernelDesc,
    hc_down_splitk_64x128_i8: hal.KernelDesc,
    hc_down_splitk_64x80_i8: hal.KernelDesc,
    hc_down_splitk_reduce_f16: hal.KernelDesc,
    hc_inj_i8: hal.KernelDesc,
    // PLE
    ple_gate: hal.KernelDesc,
    ple_conv_add: hal.KernelDesc,
    ple_conv_update_state: hal.KernelDesc,
    ple_conv_add_banked: hal.KernelDesc,
    ple_kv_proj: hal.KernelDesc,
    // GDN
    gdn_conv_silu: hal.KernelDesc,
    gdn_conv_silu_banked: hal.KernelDesc,
    gdn_conv_silu_2d: hal.KernelDesc,
    gdn_conv_state_commit: hal.KernelDesc,
    gdn_step: hal.KernelDesc,
    gdn_recurrence: hal.KernelDesc,
    gdn_recurrence_batched: hal.KernelDesc,
    gdn_recurrence_banked: hal.KernelDesc,
    gdn_norm_gate: hal.KernelDesc,
    gdn_norm_gate_fwht: hal.KernelDesc,
    gdn_rec_norm_gate_fwht: hal.KernelDesc,
    gdn_rec_norm_gate_fwht_banked: hal.KernelDesc,
    gdn_chunk_prep_16: hal.KernelDesc,
    gdn_chunk_prep_32: hal.KernelDesc,
    gdn_chunk_scan_16: hal.KernelDesc,
    gdn_chunk_scan_32: hal.KernelDesc,
    // QSA
    qsa_prep: hal.KernelDesc,
    qsa_idx_prep: hal.KernelDesc,
    qsa_idx_prep_prefill: hal.KernelDesc,
    qsa_idx_ring_commit: hal.KernelDesc,
    qsa_idx_ring_commit_banked: hal.KernelDesc,
    qsa_idx_topk: hal.KernelDesc,
    qsa_idx_score_gemm: hal.KernelDesc,
    qsa_idx_topk_select: hal.KernelDesc,
    qsa_attn: hal.KernelDesc,
    qsa_attn_split: hal.KernelDesc,
    qsa_attn_prefill: hal.KernelDesc,
    qsa_attn_prefill_split: hal.KernelDesc,
    qsa_attn_prefill_bm16: hal.KernelDesc,
    qsa_attn_prefill_bm16_split: hal.KernelDesc,
    qsa_attn_prefill_bm16_p1: hal.KernelDesc,
    qsa_attn_prefill_bm16_p1_split: hal.KernelDesc,
    qsa_attn_reduce: hal.KernelDesc,
    qsa_tail_warmup: hal.KernelDesc,
    qsa_miss_plan: hal.KernelDesc,
    qsa_kv_resolve_meta: hal.KernelDesc,
    qsa_kv_copy_misses: hal.KernelDesc,
    qsa_kv_stage_copy: hal.KernelDesc,
    qsa_kv_reset_ring: hal.KernelDesc,
    // MoE + Embed
    router_topk8: hal.KernelDesc,
    router_logits: hal.KernelDesc,
    router_select: hal.KernelDesc,
    router_select_batch: hal.KernelDesc,
    moe_combine: hal.KernelDesc,
    moe_combine_ep: hal.KernelDesc,
    moe_unrot_combine_ep: hal.KernelDesc,
    moe_hc_combine: hal.KernelDesc,
    moe_hc_combine_norm: hal.KernelDesc,
    moe_hc_combine_norm_prefill: hal.KernelDesc,
    embed_int8: hal.KernelDesc,
    embed_inject: hal.KernelDesc,
    // Common ops
    dense_gemv: hal.KernelDesc,
    dense_gemv_m8: hal.KernelDesc,
    dense_gemm: dense_gemm.Kernels,
    softcap_argmax: hal.KernelDesc,
    softcap_argmax_val: hal.KernelDesc,
    softcap_argmax_part: hal.KernelDesc,
    softcap_argmax_final: hal.KernelDesc,
    sample_logits: hal.KernelDesc,
    copy_bytes_u32: hal.KernelDesc,
    batch_copy_u32: hal.KernelDesc,
    // HI2 v5.0 & MoE sort
    v5_fwht_quant: hal.KernelDesc,
    v5_fwht_quant_multirow: hal.KernelDesc,
    v5_unrot_out128: hal.KernelDesc,
    v5_gemv_a8: hal.KernelDesc,
    v5_gemv_a8_splitk: hal.KernelDesc,
    v5_gemv_a8_cta_sk2: hal.KernelDesc,
    v5_gemv_a8_cta_sk4: hal.KernelDesc,
    v5_gemv_a8_cta_sk4_conv_silu: hal.KernelDesc,
    v5_gemv_a8_grouped: hal.KernelDesc,
    v5_gemv_a8_cta_sk2_grouped: hal.KernelDesc,
    v5_gemv_a8_cta_sk4_grouped: hal.KernelDesc,
    v5_gemv_a8_cta_sk4_m8: hal.KernelDesc,
    v5_gemv_a8_cta_sk4_conv_silu_m8: hal.KernelDesc,
    moe_group_small_m: hal.KernelDesc,
    v5_gemm_a8: hal.KernelDesc,
    v5_gemm_a8_splitk: hal.KernelDesc,
    v5_gemm_a8_bm16: hal.KernelDesc,
    v5_gemm_a8_bm16_splitk: hal.KernelDesc,
    v5_splitk_reduce: hal.KernelDesc,
    moe_sort_tiles: hal.KernelDesc,
    // HI2 v6.0 kernels
    v6_gemv_a8: hal.KernelDesc,
    v6_gemv_a8_cta_sk4: hal.KernelDesc,
    v6_gemv_a8_smallk: hal.KernelDesc,
    v6_gemv_a8_m4: hal.KernelDesc,
    v6_gemv_a8_m6: hal.KernelDesc,
    v6_gemv_a8_m8: hal.KernelDesc,
    v6_gemv_a8_grouped: hal.KernelDesc,
    v6_gemm_a8: hal.KernelDesc,
    v6_gemm_a8_bm16: hal.KernelDesc,
    v6_gemm_a8_bm64: hal.KernelDesc,
    v6_gemm_a8_bm32_bn128: hal.KernelDesc,
    v6_gemm_a8_bm64_bn128: hal.KernelDesc,
    v6_gemm_a8_bm64_bn128_plain8: hal.KernelDesc,
    v6_gemm_a8_splitk: hal.KernelDesc,
    v6_gemm_a8_bm16_splitk: hal.KernelDesc,
    v6_gemm_a8_bm64_splitk: hal.KernelDesc,
    v6_splitk_reduce: hal.KernelDesc,
    v6_mul_row_scale: hal.KernelDesc,
    v6_mul_row_scale_moe: hal.KernelDesc,
    v6_unrot_out_128: hal.KernelDesc,
    v6_unrot_out_128_moe: hal.KernelDesc,
    // Persistent decode megakernel
    decode_megakernel: hal.KernelDesc,
    decode_megakernel_prof: hal.KernelDesc,
    decode_megakernel_v6: hal.KernelDesc,
    decode_megakernel_tp: hal.KernelDesc,
    decode_megakernel_v6_tp: hal.KernelDesc,
    decode_megakernel_v6_tp_prof: hal.KernelDesc,
    verify_megakernel: hal.KernelDesc,
    verify_megakernel_v6: hal.KernelDesc,
    verify_megakernel_tp: hal.KernelDesc,
    verify_megakernel_v6_tp: hal.KernelDesc,
    verify_megakernel_v6_tp_prof: hal.KernelDesc,
    verify_attn_slice_v6: hal.KernelDesc,
    verify_attn_slice_v6_tp: hal.KernelDesc,
    verify_gdn_slice_v6: hal.KernelDesc,
    verify_gdn_slice_v6_tp: hal.KernelDesc,
    verify_gdn_slice_v6_prof: hal.KernelDesc,
    verify_gdn_slice_v6_tp_prof: hal.KernelDesc,
    verify_qsa_slice_v6: hal.KernelDesc,
    verify_qsa_slice_v6_tp: hal.KernelDesc,
    verify_qsa_slice_v6_prof: hal.KernelDesc,
    verify_qsa_slice_v6_tp_prof: hal.KernelDesc,
    verify_lm_slice_v6: hal.KernelDesc,
    verify_lm_slice_v6_tp: hal.KernelDesc,
    verify_lm_slice_v6_prof: hal.KernelDesc,
    verify_lm_slice_v6_tp_prof: hal.KernelDesc,
    verify_moe_layer_v6: hal.KernelDesc,
    verify_moe_layer_v6_tp: hal.KernelDesc,
    verify_moe_layer_v6_prof: hal.KernelDesc,
    verify_moe_layer_v6_tp_prof: hal.KernelDesc,
    // Wave 2 HI2v5 & MoE sort additions
    moe_sort_hist: hal.KernelDesc,
    moe_sort_scatter: hal.KernelDesc,
    moe_sort_tiles_1cta: hal.KernelDesc,
    v5_gemm_a8_bm64: hal.KernelDesc,
    v5_gemm_a8_bm64_splitk: hal.KernelDesc,
    moe_unrot_swiglu_fwht_i8: hal.KernelDesc,
    moe_unrot_swiglu_fwht_v6_i8: hal.KernelDesc,
    // MTP speculative drafter kernels
    mtp_gemma_rmsnorm: hal.KernelDesc,
    mtp_broadcast_add: hal.KernelDesc,
    mtp_swiglu: hal.KernelDesc,
    mtp_moe_gate_up: hal.KernelDesc,
    mtp_moe_down: hal.KernelDesc,
    mtp_dense_w8a16: hal.KernelDesc,
    mtp_dense_w8a16_prefill: hal.KernelDesc,
    mtp_moe_gate_up_w8a16: hal.KernelDesc,
    mtp_moe_down_w8a16: hal.KernelDesc,
    mtp_q4_lm_argmax_part: hal.KernelDesc,
    mtp_embed_gemma_norm: hal.KernelDesc,
    mtp_dense_gate_up_swiglu_w8a16: hal.KernelDesc,
    mtp_draft_mega: hal.KernelDesc,
    mtp_draft_mega_tp: hal.KernelDesc,
    // DFlash2 speculative drafter kernels
    dflash2: DFlash2Kernels,
};

pub const DFlash2Kernels = struct {
    hc_mean: hal.KernelDesc,
    embed_rmsnorm: hal.KernelDesc,
    rmsnorm: hal.KernelDesc,
    add_rmsnorm: hal.KernelDesc,
    w8_gemm: hal.KernelDesc,
    f16_gemm: hal.KernelDesc,
    grouped_conv: hal.KernelDesc,
    ctx_kv_prep: hal.KernelDesc,
    qk_prep: hal.KernelDesc,
    attn: hal.KernelDesc,
    swiglu: hal.KernelDesc,
    topk16_part: hal.KernelDesc,
    topk16_final: hal.KernelDesc,
    score_edges: hal.KernelDesc,
    selector_walk: hal.KernelDesc,
};

pub fn loadQwen4KernelsForDev(
    allocator: std.mem.Allocator,
    io: std.Io,
    device: hal.DeviceHAL,
    hsaco_dir: []const u8,
    dev_idx: u32,
) !Qwen4Kernels {
    const hc_mod = try device.loadHsacoFile(allocator, io, dev_idx, hsaco_dir, "qwen4_hc.hsaco");
    const ple_mod = try device.loadHsacoFile(allocator, io, dev_idx, hsaco_dir, "qwen4_ple.hsaco");
    const gdn_mod = try device.loadHsacoFile(allocator, io, dev_idx, hsaco_dir, "qwen4_gdn.hsaco");
    const qsa_mod = try device.loadHsacoFile(allocator, io, dev_idx, hsaco_dir, "qwen4_qsa.hsaco");
    const qsa_ws_mod = try device.loadHsacoFile(allocator, io, dev_idx, hsaco_dir, "qwen4_qsa_ws.hsaco");
    const qsa_kvstream_mod = try device.loadHsacoFile(allocator, io, dev_idx, hsaco_dir, "qwen4_qsa_kvstream.hsaco");
    const moe_mod = try device.loadHsacoFile(allocator, io, dev_idx, hsaco_dir, "qwen4_moe.hsaco");
    const common_mod = try device.loadHsacoFile(allocator, io, dev_idx, hsaco_dir, "common_ops.hsaco");
    const dgemm_mod = try device.loadHsacoFile(allocator, io, dev_idx, hsaco_dir, "dense_gemm.hsaco");
    const v5_mod = try device.loadHsacoFile(allocator, io, dev_idx, hsaco_dir, "hi2_v5.hsaco");
    const v6_mod = try device.loadHsacoFile(allocator, io, dev_idx, hsaco_dir, "hi2_v6.hsaco");
    const pa8_mod = try device.loadHsacoFile(allocator, io, dev_idx, hsaco_dir, "hi2_prefill_a8.hsaco");
    const mega_mod = try device.loadHsacoFile(allocator, io, dev_idx, hsaco_dir, "qwen4_megakernel.hsaco");
    const verify_mega_mod = try device.loadHsacoFile(allocator, io, dev_idx, hsaco_dir, "qwen4_verify_megakernel.hsaco");
    const verify_moe_mod = try device.loadHsacoFile(allocator, io, dev_idx, hsaco_dir, "qwen4_verify_moe.hsaco");
    const qvis_mod = try device.loadHsacoFile(allocator, io, dev_idx, hsaco_dir, "qwen4_vision.hsaco");
    const mtp_mod = try device.loadHsacoFile(allocator, io, dev_idx, hsaco_dir, "qwen4_mtp.hsaco");
    const mtp_mega_mod = try device.loadHsacoFile(allocator, io, dev_idx, hsaco_dir, "qwen4_mtp_megakernel.hsaco");
    const df2_mod = try device.loadHsacoFile(allocator, io, dev_idx, hsaco_dir, "dflash2.hsaco");
    const verify_attn_slice_v6 = try device.getKernel(verify_mega_mod, "hix2_qwen4_verify_attn_slice_v6");
    const verify_attn_slice_v6_tp = try device.getKernel(verify_mega_mod, "hix2_qwen4_verify_attn_slice_v6_tp");
    const verify_moe_layer_v6 = try device.getKernel(verify_moe_mod, "hix2_qwen4_verify_moe_layer_v6");
    const verify_moe_layer_v6_tp = try device.getKernel(verify_moe_mod, "hix2_qwen4_verify_moe_layer_v6_tp");
    const zero_kern = std.mem.zeroes(hal.KernelDesc);
    const verify_gdn_slice_v6 = device.getKernel(verify_mega_mod, "hix2_qwen4_verify_gdn_slice_v6") catch zero_kern;
    const verify_gdn_slice_v6_tp = device.getKernel(verify_mega_mod, "hix2_qwen4_verify_gdn_slice_v6_tp") catch zero_kern;
    const verify_gdn_slice_v6_prof = device.getKernel(verify_mega_mod, "hix2_qwen4_verify_gdn_slice_v6_prof") catch zero_kern;
    const verify_gdn_slice_v6_tp_prof = device.getKernel(verify_mega_mod, "hix2_qwen4_verify_gdn_slice_v6_tp_prof") catch zero_kern;
    const verify_qsa_slice_v6 = device.getKernel(verify_mega_mod, "hix2_qwen4_verify_qsa_slice_v6") catch zero_kern;
    const verify_qsa_slice_v6_tp = device.getKernel(verify_mega_mod, "hix2_qwen4_verify_qsa_slice_v6_tp") catch zero_kern;
    const verify_qsa_slice_v6_prof = device.getKernel(verify_mega_mod, "hix2_qwen4_verify_qsa_slice_v6_prof") catch zero_kern;
    const verify_qsa_slice_v6_tp_prof = device.getKernel(verify_mega_mod, "hix2_qwen4_verify_qsa_slice_v6_tp_prof") catch zero_kern;
    const verify_lm_slice_v6 = device.getKernel(verify_mega_mod, "hix2_qwen4_verify_lm_slice_v6") catch zero_kern;
    const verify_lm_slice_v6_tp = device.getKernel(verify_mega_mod, "hix2_qwen4_verify_lm_slice_v6_tp") catch zero_kern;
    const verify_lm_slice_v6_prof = device.getKernel(verify_mega_mod, "hix2_qwen4_verify_lm_slice_v6_prof") catch zero_kern;
    const verify_lm_slice_v6_tp_prof = device.getKernel(verify_mega_mod, "hix2_qwen4_verify_lm_slice_v6_tp_prof") catch zero_kern;
    const verify_moe_layer_v6_prof = device.getKernel(verify_moe_mod, "hix2_qwen4_verify_moe_layer_v6_prof") catch verify_moe_layer_v6;
    const verify_moe_layer_v6_tp_prof = device.getKernel(verify_moe_mod, "hix2_qwen4_verify_moe_layer_v6_tp_prof") catch verify_moe_layer_v6_tp;

    return .{
        .hc_expand = try device.getKernel(hc_mod, "hix2_qwen4_hc_expand_f16"),
        .hc_norm = try device.getKernel(hc_mod, "hix2_qwen4_hc_norm_f16"),
        .hc_silu_div = try device.getKernel(hc_mod, "hix2_qwen4_hc_silu_div_f16"),
        .hc_gate_mix = try device.getKernel(hc_mod, "hix2_qwen4_hc_gate_mix_f16"),
        .hc_combine = try device.getKernel(hc_mod, "hix2_qwen4_hc_combine_f16"),
        .hc_combine_norm = try device.getKernel(hc_mod, "hix2_qwen4_hc_combine_norm_f16"),
        .hc_combine_norm_quant_inj = try device.getKernel(hc_mod, "hix2_qwen4_hc_combine_norm_quant_inj_f16"),
        .hc_down_silu_inj = try device.getKernel(hc_mod, "hix2_qwen4_hc_down_silu_inj_f16"),
        .hc_up_gate_mix = try device.getKernel(hc_mod, "hix2_qwen4_hc_up_gate_mix_f16"),
        .hc_inj = try device.getKernel(hc_mod, "hix2_qwen4_hc_inj_f16"),
        .hc_up_gate_mix_32x64 = try device.getKernel(hc_mod, "hix2_qwen4_hc_up_gate_mix_32x64_f16"),
        .hc_up_gate_mix_64x64 = try device.getKernel(hc_mod, "hix2_qwen4_hc_up_gate_mix_64x64_f16"),
        .hc_quant_rows_i8 = try device.getKernel(hc_mod, "hix2_qwen4_hc_quant_rows_i8"),
        .hc_up_gate_mix_64x64_i8 = try device.getKernel(hc_mod, "hix2_qwen4_hc_up_gate_mix_64x64_i8"),
            .hc_up_gate_mix_64x128_i8 = try device.getKernel(hc_mod, "hix2_qwen4_hc_up_gate_mix_64x128_i8"),
            .hc_up_gate_mix_64x128_i8_shat8 = try device.getKernel(hc_mod, "hix2_qwen4_hc_up_gate_mix_64x128_i8_shat8"),
        .hc_down_silu_inj_64x64_4w_i8 = try device.getKernel(hc_mod, "hix2_qwen4_hc_down_silu_inj_64x64_4w_i8"),
        .hc_down_splitk_64x128_i8 = try device.getKernel(hc_mod, "hix2_qwen4_hc_down_splitk_64x128_i8"),
        .hc_down_splitk_64x80_i8 = try device.getKernel(hc_mod, "hix2_qwen4_hc_down_splitk_64x80_i8"),
        .hc_down_splitk_reduce_f16 = try device.getKernel(hc_mod, "hix2_qwen4_hc_down_splitk_reduce_f16"),
        .hc_inj_i8 = try device.getKernel(hc_mod, "hix2_qwen4_hc_inj_i8"),
        .ple_gate = try device.getKernel(ple_mod, "hix2_qwen4_ple_gate_f16"),
        .ple_conv_add = try device.getKernel(ple_mod, "hix2_qwen4_ple_conv_add_f16"),
        .ple_conv_update_state = try device.getKernel(ple_mod, "hix2_qwen4_ple_conv_update_state_f16"),
        .ple_conv_add_banked = try device.getKernel(ple_mod, "hix2_qwen4_ple_conv_add_banked_f16"),
        .ple_kv_proj = try device.getKernel(ple_mod, "hix2_qwen4_ple_kv_proj_f16"),
        .gdn_conv_silu = try device.getKernel(gdn_mod, "hix2_qwen4_gdn_conv_silu_f16"),
        .gdn_conv_silu_banked = try device.getKernel(gdn_mod, "hix2_qwen4_gdn_conv_silu_banked_f16"),
        .gdn_conv_silu_2d = try device.getKernel(gdn_mod, "hix2_qwen4_gdn_conv_silu_2d_f16"),
        .gdn_conv_state_commit = try device.getKernel(gdn_mod, "hix2_qwen4_gdn_conv_state_commit_f16"),
        .gdn_step = try device.getKernel(gdn_mod, "hix2_qwen4_gdn_step_f32"),
        .gdn_recurrence = try device.getKernel(gdn_mod, "hix2_qwen4_gdn_recurrence_f32"),
        .gdn_recurrence_batched = try device.getKernel(gdn_mod, "hix2_qwen4_gdn_recurrence_batched_f32"),
        .gdn_recurrence_banked = try device.getKernel(gdn_mod, "hix2_qwen4_gdn_recurrence_banked_f32"),
        .gdn_norm_gate = try device.getKernel(gdn_mod, "hix2_qwen4_gdn_norm_gate_f16"),
        .gdn_norm_gate_fwht = try device.getKernel(gdn_mod, "hix2_qwen4_gdn_norm_gate_fwht_i8"),
        .gdn_rec_norm_gate_fwht = try device.getKernel(gdn_mod, "hix2_qwen4_gdn_rec_norm_gate_fwht_i8"),
        .gdn_rec_norm_gate_fwht_banked = try device.getKernel(gdn_mod, "hix2_qwen4_gdn_rec_norm_gate_fwht_banked_i8"),
        .gdn_chunk_prep_16 = try device.getKernel(gdn_mod, "hix2_qwen4_gdn_chunk_prep_16_f32"),
        .gdn_chunk_prep_32 = try device.getKernel(gdn_mod, "hix2_qwen4_gdn_chunk_prep_32_f32"),
        .gdn_chunk_scan_16 = try device.getKernel(gdn_mod, "hix2_qwen4_gdn_chunk_scan_16_f32"),
        .gdn_chunk_scan_32 = try device.getKernel(gdn_mod, "hix2_qwen4_gdn_chunk_scan_32_f32"),
        .qsa_prep = try device.getKernel(qsa_mod, "hix2_qwen4_qsa_prep_f16"),
        .qsa_idx_prep = try device.getKernel(qsa_mod, "hix2_qwen4_qsa_idx_prep_f16"),
        .qsa_idx_prep_prefill = try device.getKernel(qsa_mod, "hix2_qwen4_qsa_idx_prep_prefill_f16"),
        .qsa_idx_ring_commit = try device.getKernel(qsa_mod, "hix2_qwen4_qsa_idx_ring_commit_f16"),
        .qsa_idx_ring_commit_banked = try device.getKernel(qsa_mod, "hix2_qwen4_qsa_idx_ring_commit_banked_f16"),
        .qsa_idx_topk = try device.getKernel(qsa_mod, "hix2_qwen4_qsa_idx_topk"),
        .qsa_idx_score_gemm = try device.getKernel(qsa_mod, "hix2_qwen4_qsa_idx_score_gemm"),
        .qsa_idx_topk_select = try device.getKernel(qsa_mod, "hix2_qwen4_qsa_idx_topk_select"),
        .qsa_attn = try device.getKernel(qsa_mod, "hix2_qwen4_qsa_attn_f16"),
        .qsa_attn_split = try device.getKernel(qsa_mod, "hix2_qwen4_qsa_attn_split_f16"),
        .qsa_attn_prefill = try device.getKernel(qsa_mod, "hix2_qwen4_qsa_attn_prefill_f16"),
        .qsa_attn_prefill_split = try device.getKernel(qsa_mod, "hix2_qwen4_qsa_attn_prefill_split_f16"),
        .qsa_attn_prefill_bm16 = try device.getKernel(qsa_mod, "hix2_qwen4_qsa_attn_prefill_bm16_f16"),
        .qsa_attn_prefill_bm16_split = try device.getKernel(qsa_mod, "hix2_qwen4_qsa_attn_prefill_bm16_split_f16"),
        .qsa_attn_prefill_bm16_p1 = try device.getKernel(qsa_mod, "hix2_qwen4_qsa_attn_prefill_bm16_p1_f16"),
        .qsa_attn_prefill_bm16_p1_split = try device.getKernel(qsa_mod, "hix2_qwen4_qsa_attn_prefill_bm16_p1_split_f16"),
        .qsa_attn_reduce = try device.getKernel(qsa_mod, "hix2_qwen4_qsa_attn_reduce_f16"),
        .qsa_tail_warmup = try device.getKernel(qsa_ws_mod, "hix2_qwen4_qsa_tail_union_warmup"),
        .qsa_miss_plan = try device.getKernel(qsa_ws_mod, "hix2_qwen4_qsa_miss_plan"),
        .qsa_kv_resolve_meta = try device.getKernel(qsa_kvstream_mod, "hix2_qwen4_qsa_kv_resolve_meta"),
        .qsa_kv_copy_misses = try device.getKernel(qsa_kvstream_mod, "hix2_qwen4_qsa_kv_copy_misses"),
        .qsa_kv_stage_copy = try device.getKernel(qsa_kvstream_mod, "hix2_qwen4_qsa_kv_stage_copy"),
        .qsa_kv_reset_ring = try device.getKernel(qsa_kvstream_mod, "hix2_qwen4_qsa_kv_reset_ring"),
        .router_topk8 = try device.getKernel(moe_mod, "hix2_qwen4_router_topk8_f32"),
        .router_logits = try device.getKernel(moe_mod, "hix2_qwen4_router_logits_f32"),
        .router_select = try device.getKernel(moe_mod, "hix2_qwen4_router_select_f32"),
        .router_select_batch = try device.getKernel(moe_mod, "hix2_qwen4_router_select_batch_f32"),
        .moe_combine = try device.getKernel(moe_mod, "hix2_qwen4_moe_combine_f16"),
        .moe_combine_ep = try device.getKernel(moe_mod, "hix2_qwen4_moe_combine_ep_f16"),
        .moe_unrot_combine_ep = try device.getKernel(moe_mod, "hix2_qwen4_moe_unrot_combine_ep_f16"),
        .moe_hc_combine = try device.getKernel(moe_mod, "hix2_qwen4_moe_hc_combine_f16"),
        .moe_hc_combine_norm = try device.getKernel(moe_mod, "hix2_qwen4_moe_hc_combine_norm_f16"),
        .moe_hc_combine_norm_prefill = try device.getKernel(moe_mod, "hix2_qwen4_moe_hc_combine_norm_prefill_f16"),
        .embed_int8 = try device.getKernel(moe_mod, "hix2_qwen4_embed_int8_f16"),
        .embed_inject = try device.getKernel(qvis_mod, "hix2_qwen4_embed_inject_f16"),
        .dense_gemv = try device.getKernel(common_mod, "hix2_dense_gemv_f16"),
        .dense_gemv_m8 = try device.getKernel(common_mod, "hix2_dense_gemv_f16_m8"),
        .dense_gemm = try dense_gemm.Kernels.load(device, dgemm_mod),
        .softcap_argmax = try device.getKernel(common_mod, "hix2_softcap_argmax_f32"),
        .softcap_argmax_val = try device.getKernel(common_mod, "hix2_softcap_argmax_val_f32"),
        .softcap_argmax_part = try device.getKernel(common_mod, "hix2_softcap_argmax_part_f32"),
        .softcap_argmax_final = try device.getKernel(common_mod, "hix2_softcap_argmax_final_f32"),
        .sample_logits = try device.getKernel(common_mod, "hix2_sample_logits_f32"),
        .copy_bytes_u32 = try device.getKernel(common_mod, "hix2_copy_bytes_u32"),
        .batch_copy_u32 = try device.getKernel(common_mod, "hix2_batch_copy_u32"),
        .v5_fwht_quant = try device.getKernel(v5_mod, "hix2_v5_fwht_quant_i8"),
        .v5_fwht_quant_multirow = try device.getKernel(v5_mod, "hix2_v5_fwht_quant_i8_multirow"),
        .v5_unrot_out128 = try device.getKernel(v5_mod, "hix2_v5_unrot_out_128"),
        .v5_gemv_a8 = try device.getKernel(v5_mod, "hix2_v5_gemv_a8"),
        .v5_gemv_a8_splitk = try device.getKernel(v5_mod, "hix2_v5_gemv_a8_splitk"),
        .v5_gemv_a8_cta_sk2 = try device.getKernel(v5_mod, "hix2_v5_gemv_a8_cta_sk2"),
        .v5_gemv_a8_cta_sk4 = try device.getKernel(v5_mod, "hix2_v5_gemv_a8_cta_sk4"),
        .v5_gemv_a8_cta_sk4_conv_silu = try device.getKernel(v5_mod, "hix2_v5_gemv_a8_cta_sk4_conv_silu"),
        .v5_gemv_a8_grouped = try device.getKernel(v5_mod, "hix2_v5_gemv_a8_grouped"),
        .v5_gemv_a8_cta_sk2_grouped = try device.getKernel(v5_mod, "hix2_v5_gemv_a8_cta_sk2_grouped"),
        .v5_gemv_a8_cta_sk4_grouped = try device.getKernel(v5_mod, "hix2_v5_gemv_a8_cta_sk4_grouped"),
        .v5_gemv_a8_cta_sk4_m8 = try device.getKernel(v5_mod, "hix2_v5_gemv_a8_cta_sk4_m8"),
        .v5_gemv_a8_cta_sk4_conv_silu_m8 = try device.getKernel(v5_mod, "hix2_v5_gemv_a8_cta_sk4_conv_silu_m8"),
        .moe_group_small_m = try device.getKernel(moe_mod, "hix2_qwen4_moe_group_small_m"),
        .v5_gemm_a8 = try device.getKernel(v5_mod, "hix2_v5_gemm_a8"),
        .v5_gemm_a8_splitk = try device.getKernel(v5_mod, "hix2_v5_gemm_a8_splitk"),
        .v5_gemm_a8_bm16 = try device.getKernel(v5_mod, "hix2_v5_gemm_a8_bm16"),
        .v5_gemm_a8_bm16_splitk = try device.getKernel(v5_mod, "hix2_v5_gemm_a8_bm16_splitk"),
        .v5_splitk_reduce = try device.getKernel(v5_mod, "hix2_v5_splitk_reduce"),
        .moe_sort_tiles = try device.getKernel(pa8_mod, "hix2_moe_sort_tiles_prefill"),
        .v6_gemv_a8 = try device.getKernel(v6_mod, "hix2_v6_gemv_a8"),
        .v6_gemv_a8_cta_sk4 = try device.getKernel(v6_mod, "hix2_v6_gemv_a8_cta_sk4"),
        .v6_gemv_a8_smallk = try device.getKernel(v6_mod, "hix2_v6_gemv_a8_smallk"),
        .v6_gemv_a8_m4 = try device.getKernel(v6_mod, "hix2_v6_gemv_a8_m4"),
        .v6_gemv_a8_m6 = try device.getKernel(v6_mod, "hix2_v6_gemv_a8_m6"),
        .v6_gemv_a8_m8 = try device.getKernel(v6_mod, "hix2_v6_gemv_a8_m8"),
        .v6_gemv_a8_grouped = try device.getKernel(v6_mod, "hix2_v6_gemv_a8_grouped"),
        .v6_gemm_a8 = try device.getKernel(v6_mod, "hix2_v6_gemm_a8"),
        .v6_gemm_a8_bm16 = try device.getKernel(v6_mod, "hix2_v6_gemm_a8_bm16"),
        .v6_gemm_a8_bm64 = try device.getKernel(v6_mod, "hix2_v6_gemm_a8_bm64"),
        .v6_gemm_a8_bm32_bn128 = try device.getKernel(v6_mod, "hix2_v6_gemm_a8_bm32_bn128"),
        .v6_gemm_a8_bm64_bn128 = try device.getKernel(v6_mod, "hix2_v6_gemm_a8_bm64_bn128"),
        .v6_gemm_a8_bm64_bn128_plain8 = try device.getKernel(v6_mod, "hix2_v6_gemm_a8_bm64_bn128_plain8"),
        .v6_gemm_a8_splitk = try device.getKernel(v6_mod, "hix2_v6_gemm_a8_splitk"),
        .v6_gemm_a8_bm16_splitk = try device.getKernel(v6_mod, "hix2_v6_gemm_a8_bm16_splitk"),
        .v6_gemm_a8_bm64_splitk = try device.getKernel(v6_mod, "hix2_v6_gemm_a8_bm64_splitk"),
        .v6_splitk_reduce = try device.getKernel(v6_mod, "hix2_v6_splitk_reduce"),
        .v6_mul_row_scale = try device.getKernel(v6_mod, "hix2_v6_mul_row_scale"),
        .v6_mul_row_scale_moe = try device.getKernel(v6_mod, "hix2_v6_mul_row_scale_moe"),
        .v6_unrot_out_128 = try device.getKernel(v6_mod, "hix2_v6_unrot_out_128"),
        .v6_unrot_out_128_moe = try device.getKernel(v6_mod, "hix2_v6_unrot_out_128_moe"),
        .decode_megakernel = try device.getKernel(mega_mod, "hix2_qwen4_decode_megakernel"),
        .decode_megakernel_prof = try device.getKernel(mega_mod, "hix2_qwen4_decode_megakernel_prof"),
        .decode_megakernel_v6 = try device.getKernel(mega_mod, "hix2_qwen4_decode_megakernel_v6"),
        .decode_megakernel_tp = try device.getKernel(mega_mod, "hix2_qwen4_decode_megakernel_tp"),
        .decode_megakernel_v6_tp = try device.getKernel(mega_mod, "hix2_qwen4_decode_megakernel_v6_tp"),
        .decode_megakernel_v6_tp_prof = try device.getKernel(mega_mod, "hix2_qwen4_decode_megakernel_v6_tp_prof"),
        .verify_megakernel = try device.getKernel(verify_mega_mod, "hix2_qwen4_verify_megakernel"),
        .verify_megakernel_v6 = try device.getKernel(verify_mega_mod, "hix2_qwen4_verify_megakernel_v6"),
        .verify_megakernel_tp = try device.getKernel(verify_mega_mod, "hix2_qwen4_verify_megakernel_tp"),
        .verify_megakernel_v6_tp = try device.getKernel(verify_mega_mod, "hix2_qwen4_verify_megakernel_v6_tp"),
        .verify_megakernel_v6_tp_prof = try device.getKernel(verify_mega_mod, "hix2_qwen4_verify_megakernel_v6_tp_prof"),
        .verify_attn_slice_v6 = verify_attn_slice_v6,
        .verify_attn_slice_v6_tp = verify_attn_slice_v6_tp,
        .verify_gdn_slice_v6 = verify_gdn_slice_v6,
        .verify_gdn_slice_v6_tp = verify_gdn_slice_v6_tp,
        .verify_gdn_slice_v6_prof = verify_gdn_slice_v6_prof,
        .verify_gdn_slice_v6_tp_prof = verify_gdn_slice_v6_tp_prof,
        .verify_qsa_slice_v6 = verify_qsa_slice_v6,
        .verify_qsa_slice_v6_tp = verify_qsa_slice_v6_tp,
        .verify_qsa_slice_v6_prof = verify_qsa_slice_v6_prof,
        .verify_qsa_slice_v6_tp_prof = verify_qsa_slice_v6_tp_prof,
        .verify_lm_slice_v6 = verify_lm_slice_v6,
        .verify_lm_slice_v6_tp = verify_lm_slice_v6_tp,
        .verify_lm_slice_v6_prof = verify_lm_slice_v6_prof,
        .verify_lm_slice_v6_tp_prof = verify_lm_slice_v6_tp_prof,
        .verify_moe_layer_v6 = verify_moe_layer_v6,
        .verify_moe_layer_v6_tp = verify_moe_layer_v6_tp,
        .verify_moe_layer_v6_prof = verify_moe_layer_v6_prof,
        .verify_moe_layer_v6_tp_prof = verify_moe_layer_v6_tp_prof,
        .moe_sort_hist = try device.getKernel(moe_mod, "hix2_qwen4_moe_sort_hist"),
        .moe_sort_scatter = try device.getKernel(moe_mod, "hix2_qwen4_moe_sort_scatter"),
        .moe_sort_tiles_1cta = try device.getKernel(moe_mod, "hix2_qwen4_moe_sort_tiles_1cta"),
        .v5_gemm_a8_bm64 = try device.getKernel(v5_mod, "hix2_v5_gemm_a8_bm64"),
        .v5_gemm_a8_bm64_splitk = try device.getKernel(v5_mod, "hix2_v5_gemm_a8_bm64_splitk"),
        .moe_unrot_swiglu_fwht_i8 = try device.getKernel(moe_mod, "hix2_qwen4_moe_unrot_swiglu_fwht_i8"),
        .moe_unrot_swiglu_fwht_v6_i8 = try device.getKernel(moe_mod, "hix2_qwen4_moe_unrot_swiglu_fwht_v6_i8"),
        .mtp_gemma_rmsnorm = try device.getKernel(mtp_mod, "hix2_qwen4_mtp_gemma_rmsnorm_f16"),
        .mtp_broadcast_add = try device.getKernel(mtp_mod, "hix2_qwen4_mtp_broadcast_add_f16"),
        .mtp_swiglu = try device.getKernel(mtp_mod, "hix2_qwen4_mtp_swiglu_f16"),
        .mtp_moe_gate_up = try device.getKernel(mtp_mod, "hix2_qwen4_mtp_moe_gate_up_swiglu_f16"),
        .mtp_moe_down = try device.getKernel(mtp_mod, "hix2_qwen4_mtp_moe_down_f16"),
        .mtp_dense_w8a16 = try device.getKernel(mtp_mod, "hix2_qwen4_mtp_dense_w8a16"),
        .mtp_dense_w8a16_prefill = try device.getKernel(mtp_mod, "hix2_qwen4_mtp_dense_w8a16_prefill"),
        .mtp_moe_gate_up_w8a16 = try device.getKernel(mtp_mod, "hix2_qwen4_mtp_moe_gate_up_swiglu_w8a16"),
        .mtp_moe_down_w8a16 = try device.getKernel(mtp_mod, "hix2_qwen4_mtp_moe_down_w8a16"),
        .mtp_q4_lm_argmax_part = try device.getKernel(mtp_mod, "hix2_qwen4_mtp_q4_lm_argmax_part"),
        .mtp_embed_gemma_norm = try device.getKernel(mtp_mod, "hix2_qwen4_mtp_embed_gemma_norm_f16"),
        .mtp_dense_gate_up_swiglu_w8a16 = try device.getKernel(mtp_mod, "hix2_qwen4_mtp_dense_gate_up_swiglu_w8a16"),
        .mtp_draft_mega = try device.getKernel(mtp_mega_mod, "hix2_qwen4_mtp_draft_mega"),
        .mtp_draft_mega_tp = try device.getKernel(mtp_mega_mod, "hix2_qwen4_mtp_draft_mega_tp"),
        .dflash2 = .{
            .hc_mean = try device.getKernel(df2_mod, "hix2_dflash2_hc_mean_f16"),
            .embed_rmsnorm = try device.getKernel(df2_mod, "hix2_dflash2_embed_rmsnorm_f16"),
            .rmsnorm = try device.getKernel(df2_mod, "hix2_dflash2_rmsnorm_f16"),
            .add_rmsnorm = try device.getKernel(df2_mod, "hix2_dflash2_add_rmsnorm_f32_to_f16"),
            .w8_gemm = try device.getKernel(df2_mod, "hix2_dflash2_w8_gemm"),
            .f16_gemm = try device.getKernel(df2_mod, "hix2_dflash2_f16_gemm"),
            .grouped_conv = try device.getKernel(df2_mod, "hix2_dflash2_grouped_conv_f16"),
            .ctx_kv_prep = try device.getKernel(df2_mod, "hix2_dflash2_ctx_kv_prep_f16"),
            .qk_prep = try device.getKernel(df2_mod, "hix2_dflash2_qk_prep_f16"),
            .attn = try device.getKernel(df2_mod, "hix2_dflash2_attn_f16"),
            .swiglu = try device.getKernel(df2_mod, "hix2_dflash2_swiglu_f16"),
            .topk16_part = try device.getKernel(df2_mod, "hix2_dflash2_topk16_part_f32"),
            .topk16_final = try device.getKernel(df2_mod, "hix2_dflash2_topk16_final_f32"),
            .score_edges = try device.getKernel(df2_mod, "hix2_dflash2_score_edges_f32"),
            .selector_walk = try device.getKernel(df2_mod, "hix2_dflash2_selector_walk"),
        },
    };
}

pub const QuantVersion = enum { v5, v6 };

pub const V5WeightHandle = struct {
    version: QuantVersion = .v5,
    blob: arena_mod.VramSlice,
    descs: arena_mod.VramSlice,
    desc0: abi.Hix2Hi2V5Desc,
    v6_desc0: abi.Hix2Hi2V6Desc = std.mem.zeroes(abi.Hix2Hi2V6Desc),
    num_slices: u32,
    needs_pair_quant: bool,

    pub fn isV6(self: V5WeightHandle) bool {
        return self.version == .v6;
    }

    pub fn needsPostUnrotRowScale(self: V5WeightHandle) bool {
        return self.version == .v6 and
            self.v6_desc0.rot_out > 1 and
            (self.v6_desc0.flags & abi.HIX2_HI2V6_FLAG_APPLY_RS) == 0;
    }
};

pub const PleShardBacking = union(enum) {
    ram: struct {
        views: []ngram.ShardInt8View,
        i8_allocs: [][]align(64) u8,
        scale_allocs: [][]align(64) u8,
    },
    disk: []ngram.ShardDiskDesc,
};

pub const LayerPleWeights = struct {
    key_proj: arena_mod.VramSlice,
    value_proj: arena_mod.VramSlice,
    norm_key: arena_mod.VramSlice,
    norm_query: arena_mod.VramSlice,
    norm_conv: arena_mod.VramSlice,
    conv1d: arena_mod.VramSlice,
    layer_multipliers: []i64,
    ngram_offsets: []i64,
    ngram_vocab_sizes: []i64,
    ngram_spec: ngram.NgramTableSpec,
    ngram_backing: PleShardBacking,
};

pub const LayerGdnWeights = struct {
    qkv: V5WeightHandle,
    z: V5WeightHandle,
    out: V5WeightHandle,
    in_proj_a: arena_mod.VramSlice,
    in_proj_b: arena_mod.VramSlice,
    conv1d: arena_mod.VramSlice,
    a_log: arena_mod.VramSlice,
    dt_bias: arena_mod.VramSlice,
    norm: arena_mod.VramSlice,
};

pub const LayerQsaWeights = struct {
    q: V5WeightHandle,
    k: V5WeightHandle,
    v: V5WeightHandle,
    o: V5WeightHandle,
    q_norm: arena_mod.VramSlice,
    k_norm: arena_mod.VramSlice,
    idx_qk: arena_mod.VramSlice,
    idx_q_ln: arena_mod.VramSlice,
    idx_k_ln: arena_mod.VramSlice,
};

pub const LayerAttentionWeights = union(enum) {
    gdn: LayerGdnWeights,
    qsa: LayerQsaWeights,
};

pub const LayerHcWeights = struct {
    norm: arena_mod.VramSlice,
    down: arena_mod.VramSlice,
    down_i8: arena_mod.VramSlice = .{ .va = 0, .offset = 0, .size = 0 },
    down_sc: arena_mod.VramSlice = .{ .va = 0, .offset = 0, .size = 0 },
    up: arena_mod.VramSlice,
    up_i8: arena_mod.VramSlice = .{ .va = 0, .offset = 0, .size = 0 },
    up_sc: arena_mod.VramSlice = .{ .va = 0, .offset = 0, .size = 0 },
    inj: arena_mod.VramSlice,
};

pub const LayerMoeWeights = struct {
    gate: arena_mod.VramSlice,
    sh_gate_w: arena_mod.VramSlice,
    w13: V5WeightHandle,
    w2: V5WeightHandle,
    sh_gate: V5WeightHandle,
    sh_up: V5WeightHandle,
    sh_down: V5WeightHandle,
    inter_local: u32 = 0,
    w13_part_off: u32 = 0,
    sh_inter_local: u32 = 0,
};

pub const LayerWeights = struct {
    ple: ?LayerPleWeights = null,
    ple_idx: usize = 0,
    attn_hc: LayerHcWeights,
    mlp_hc: LayerHcWeights,
    attn: LayerAttentionWeights,
    sub_idx: usize = 0, // GDN layer index or QSA layer index
    moe: LayerMoeWeights,
};

pub const MtpTensorEntry = struct {
    hf_name: []const u8,
    pack_name: []const u8,
    shape_kind: enum {
        h,
        hch,
        h_h,
        r_hch,
        hch_r,
        hc_hch,
        q_proj,
        kv_proj,
        o_proj,
        d,
        idx_qk,
        i_d,
        gate,
        sh_inter_h,
        h_sh_inter,
        experts_w13,
        experts_w2,
    },
};

pub const QWEN4_MTP_TENSOR_MAP = [_]MtpTensorEntry{
    .{ .hf_name = "mtp.pre_fc_norm_embedding.weight", .pack_name = "mtp.pre_fc_norm_embedding", .shape_kind = .h },
    .{ .hf_name = "mtp.pre_fc_norm_hidden.weight", .pack_name = "mtp.pre_fc_norm_hidden", .shape_kind = .hch },
    .{ .hf_name = "mtp.fc_embedding.weight", .pack_name = "mtp.fc_embedding", .shape_kind = .h_h },
    .{ .hf_name = "mtp.fc_hidden.weight", .pack_name = "mtp.fc_hidden", .shape_kind = .h_h },
    .{ .hf_name = "mtp.hyper_connection_mixer.hc_norm.weight", .pack_name = "mtp.final_hc.norm", .shape_kind = .hch },
    .{ .hf_name = "mtp.hyper_connection_mixer.input_mix_weight_down.weight", .pack_name = "mtp.final_hc.down", .shape_kind = .r_hch },
    .{ .hf_name = "mtp.hyper_connection_mixer.input_mix_weight_up.weight", .pack_name = "mtp.final_hc.up", .shape_kind = .hch_r },
    .{ .hf_name = "mtp.layers.0.attn_hyper_connection.hc_norm.weight", .pack_name = "mtp.L0.attn_hc.norm", .shape_kind = .hch },
    .{ .hf_name = "mtp.layers.0.attn_hyper_connection.input_mix_weight_down.weight", .pack_name = "mtp.L0.attn_hc.down", .shape_kind = .r_hch },
    .{ .hf_name = "mtp.layers.0.attn_hyper_connection.input_mix_weight_up.weight", .pack_name = "mtp.L0.attn_hc.up", .shape_kind = .hch_r },
    .{ .hf_name = "mtp.layers.0.attn_hyper_connection.block_inject_weight.weight", .pack_name = "mtp.L0.attn_hc.inj", .shape_kind = .hc_hch },
    .{ .hf_name = "mtp.layers.0.mlp_hyper_connection.hc_norm.weight", .pack_name = "mtp.L0.mlp_hc.norm", .shape_kind = .hch },
    .{ .hf_name = "mtp.layers.0.mlp_hyper_connection.input_mix_weight_down.weight", .pack_name = "mtp.L0.mlp_hc.down", .shape_kind = .r_hch },
    .{ .hf_name = "mtp.layers.0.mlp_hyper_connection.input_mix_weight_up.weight", .pack_name = "mtp.L0.mlp_hc.up", .shape_kind = .hch_r },
    .{ .hf_name = "mtp.layers.0.mlp_hyper_connection.block_inject_weight.weight", .pack_name = "mtp.L0.mlp_hc.inj", .shape_kind = .hc_hch },
    .{ .hf_name = "mtp.layers.0.self_attn.q_proj.weight", .pack_name = "mtp.L0.qsa.q", .shape_kind = .q_proj },
    .{ .hf_name = "mtp.layers.0.self_attn.k_proj.weight", .pack_name = "mtp.L0.qsa.k", .shape_kind = .kv_proj },
    .{ .hf_name = "mtp.layers.0.self_attn.v_proj.weight", .pack_name = "mtp.L0.qsa.v", .shape_kind = .kv_proj },
    .{ .hf_name = "mtp.layers.0.self_attn.o_proj.weight", .pack_name = "mtp.L0.qsa.o", .shape_kind = .o_proj },
    .{ .hf_name = "mtp.layers.0.self_attn.q_norm.weight", .pack_name = "mtp.L0.qsa.q_norm", .shape_kind = .d },
    .{ .hf_name = "mtp.layers.0.self_attn.k_norm.weight", .pack_name = "mtp.L0.qsa.k_norm", .shape_kind = .d },
    .{ .hf_name = "mtp.layers.0.self_attn.indexer.index_qk_proj.weight", .pack_name = "mtp.L0.qsa.idx_qk", .shape_kind = .idx_qk },
    .{ .hf_name = "mtp.layers.0.self_attn.indexer.q_layernorm.weight", .pack_name = "mtp.L0.qsa.idx_q_ln", .shape_kind = .i_d },
    .{ .hf_name = "mtp.layers.0.self_attn.indexer.k_layernorm.weight", .pack_name = "mtp.L0.qsa.idx_k_ln", .shape_kind = .i_d },
    .{ .hf_name = "mtp.layers.0.mlp.gate.weight", .pack_name = "mtp.L0.moe.gate", .shape_kind = .gate },
    .{ .hf_name = "mtp.layers.0.mlp.shared_expert_gate.weight", .pack_name = "mtp.L0.moe.sh_gate_w", .shape_kind = .h },
    .{ .hf_name = "mtp.layers.0.mlp.shared_expert.gate_proj.weight", .pack_name = "mtp.L0.moe.sh_gate", .shape_kind = .sh_inter_h },
    .{ .hf_name = "mtp.layers.0.mlp.shared_expert.up_proj.weight", .pack_name = "mtp.L0.moe.sh_up", .shape_kind = .sh_inter_h },
    .{ .hf_name = "mtp.layers.0.mlp.shared_expert.down_proj.weight", .pack_name = "mtp.L0.moe.sh_down", .shape_kind = .h_sh_inter },
    .{ .hf_name = "mtp.layers.0.mlp.experts.gate_up_proj", .pack_name = "mtp.L0.moe.w13", .shape_kind = .experts_w13 },
    .{ .hf_name = "mtp.layers.0.mlp.experts.down_proj", .pack_name = "mtp.L0.moe.w2", .shape_kind = .experts_w2 },
};

pub fn mtpExpectedDims(mc: *const model_config.ModelConfig, kind: anytype, out_buf: *[4]usize) []const usize {
    const H: usize = @intCast(mc.hidden_size);
    const HC: usize = @intCast(mc.hc_count);
    const HCH: usize = HC * H;
    const R_hc: usize = @intCast(mc.hc_lowrank);
    const h_q: usize = @intCast(mc.num_attention_heads);
    const h_kv: usize = @intCast(mc.num_key_value_heads);
    const D: usize = @intCast(mc.head_dim);
    const i_h: usize = @intCast(mc.indexer_n_heads);
    const i_d: usize = @intCast(mc.indexer_head_dim);
    const n_exp: usize = @intCast(mc.n_routed_experts);
    const inter: usize = @intCast(mc.intermediate_size);
    const sh_inter: usize = @intCast(mc.shared_expert_intermediate_size);
    switch (kind) {
        .h => {
            out_buf[0] = H;
            return out_buf[0..1];
        },
        .hch => {
            out_buf[0] = HCH;
            return out_buf[0..1];
        },
        .h_h => {
            out_buf[0] = H;
            out_buf[1] = H;
            return out_buf[0..2];
        },
        .r_hch => {
            out_buf[0] = R_hc;
            out_buf[1] = HCH;
            return out_buf[0..2];
        },
        .hch_r => {
            out_buf[0] = HCH;
            out_buf[1] = R_hc;
            return out_buf[0..2];
        },
        .hc_hch => {
            out_buf[0] = HC;
            out_buf[1] = HCH;
            return out_buf[0..2];
        },
        .q_proj => {
            out_buf[0] = 2 * h_q * D;
            out_buf[1] = H;
            return out_buf[0..2];
        },
        .kv_proj => {
            out_buf[0] = h_kv * D;
            out_buf[1] = H;
            return out_buf[0..2];
        },
        .o_proj => {
            out_buf[0] = H;
            out_buf[1] = h_q * D;
            return out_buf[0..2];
        },
        .d => {
            out_buf[0] = D;
            return out_buf[0..1];
        },
        .idx_qk => {
            out_buf[0] = (i_h + 1) * i_d;
            out_buf[1] = H;
            return out_buf[0..2];
        },
        .i_d => {
            out_buf[0] = i_d;
            return out_buf[0..1];
        },
        .gate => {
            out_buf[0] = n_exp;
            out_buf[1] = H;
            return out_buf[0..2];
        },
        .sh_inter_h => {
            out_buf[0] = sh_inter;
            out_buf[1] = H;
            return out_buf[0..2];
        },
        .h_sh_inter => {
            out_buf[0] = H;
            out_buf[1] = sh_inter;
            return out_buf[0..2];
        },
        .experts_w13 => {
            out_buf[0] = n_exp;
            out_buf[1] = 2 * inter;
            out_buf[2] = H;
            return out_buf[0..3];
        },
        .experts_w2 => {
            out_buf[0] = n_exp;
            out_buf[1] = H;
            out_buf[2] = inter;
            return out_buf[0..3];
        },
    }
}

pub const MtpW8Weight = struct {
    q_u8: arena_mod.VramSlice, // [rows, cols] uint8 = i8 + 128
    row_scale: arena_mod.VramSlice, // [rows] f32
    rows: u32,
    cols: u32,
};

pub const MtpQ4Weight = struct {
    w_q4: arena_mod.VramSlice, // [vocab_local, H / 2] u8 packed nibbles
    w_scale: arena_mod.VramSlice, // [vocab_local, H / 128] u16 fp16
    vocab_local: u32,
    hidden_size: u32,
    col_off: u32,
    rot_in: u32,
};

pub const Qwen4MtpWeights = struct {
    pre_fc_norm_embedding: arena_mod.VramSlice,
    pre_fc_norm_hidden: arena_mod.VramSlice,
    fc_embedding: MtpW8Weight,
    fc_hidden: MtpW8Weight,
    final_hc: LayerHcWeights,
    attn_hc: LayerHcWeights,
    mlp_hc: LayerHcWeights,
    q_proj: MtpW8Weight,
    k_proj: MtpW8Weight,
    v_proj: MtpW8Weight,
    o_proj: MtpW8Weight,
    q_norm: arena_mod.VramSlice,
    k_norm: arena_mod.VramSlice,
    idx_qk: MtpW8Weight,
    idx_q_ln: arena_mod.VramSlice,
    idx_k_ln: arena_mod.VramSlice,
    moe_gate: arena_mod.VramSlice,
    sh_gate_w: arena_mod.VramSlice,
    sh_gate: MtpW8Weight,
    sh_up: MtpW8Weight,
    sh_down: MtpW8Weight,
    experts_w13: MtpW8Weight,
    experts_w2: MtpW8Weight,
    lm_head_q4: ?MtpQ4Weight = null,

    fn w8Bytes(rows: u64, cols: u64) u64 {
        return std.mem.alignForward(u64, rows * cols, 256) + 256 +
            std.mem.alignForward(u64, rows * 4, 256) + 256;
    }

    pub fn computeWeightVramBytes(mc: *const model_config.ModelConfig, tp_world: u32) u64 {
        const w_eff: u32 = @max(@as(u32, 1), tp_world);
        const sh = Qwen4ShardingPlan.init(mc, w_eff, 0) catch Qwen4ShardingPlan.init(mc, 1, 0) catch unreachable;
        const H: u64 = @intCast(mc.hidden_size);
        const HC: u64 = @intCast(mc.hc_count);
        const HCH: u64 = HC * H;
        const R_hc: u64 = @intCast(mc.hc_lowrank);
        const h_q_loc: u64 = @intCast(sh.h_q_local);
        const h_kv_loc: u64 = @intCast(sh.h_kv_local);
        const D: u64 = @intCast(mc.head_dim);
        const i_h: u64 = @intCast(mc.indexer_n_heads);
        const i_d: u64 = @intCast(mc.indexer_head_dim);
        const n_exp: u64 = @intCast(mc.n_routed_experts);
        const inter_loc: u64 = @intCast(sh.inter_local);
        const sh_inter_loc: u64 = @intCast(sh.sh_inter_local);
        const v_loc: u64 = @intCast(sh.vocab_local);

        var total: u64 = 0;
        // FP16 norms, HC adapters, router gate & shared gate weight
        const f16_elems = [_]u64{
            H, // pre_fc_norm_embedding
            HCH, // pre_fc_norm_hidden
            HCH, R_hc * HCH, HCH * R_hc, // final_hc
            HCH, R_hc * HCH, HCH * R_hc, HC * HCH, // attn_hc
            HCH, R_hc * HCH, HCH * R_hc, HC * HCH, // mlp_hc
            D, D, // q_norm, k_norm
            i_d, i_d, // idx_q_ln, idx_k_ln
            n_exp * H, // moe_gate
            H, // sh_gate_w
        };
        for (f16_elems) |n| {
            total += std.mem.alignForward(u64, n * 2, 256) + 256;
        }
        // W8A16 matrix weights (per-row f32 scale)
        total += w8Bytes(H, H); // fc_embedding
        total += w8Bytes(H, H); // fc_hidden
        total += w8Bytes(2 * h_q_loc * D, H); // q_proj
        total += w8Bytes(h_kv_loc * D, H); // k_proj
        total += w8Bytes(h_kv_loc * D, H); // v_proj
        total += w8Bytes(H, h_q_loc * D); // o_proj
        total += w8Bytes((i_h + 1) * i_d, H); // idx_qk
        total += w8Bytes(sh_inter_loc, H); // sh_gate
        total += w8Bytes(sh_inter_loc, H); // sh_up
        total += w8Bytes(H, sh_inter_loc); // sh_down
        total += w8Bytes(n_exp * 2 * inter_loc, H); // experts_w13
        total += w8Bytes(n_exp * H, inter_loc); // experts_w2
        // Draft-only Q4 shadow lm_head
        if ((H & 127) == 0 and H <= 4096) {
            total += std.mem.alignForward(u64, v_loc * (H / 2), 256) + 256;
            total += std.mem.alignForward(u64, v_loc * (H / 128) * 2, 256) + 256;
        }
        return total;
    }
};

pub const Qwen4ShardingPlan = struct {
    tp_world: u32,
    tp_rank: u32,
    // GDN
    h_k_local: u32,
    h_v_local: u32,
    d_k: u32,
    d_v: u32,
    k_dim_local: u32,
    v_dim_local: u32,
    c_gdn_local: u32,
    gdn_q_row_off: u32,
    gdn_k_row_off: u32,
    gdn_v_row_off: u32,
    gdn_z_row_off: u32,
    gdn_out_k_lo: u32,
    gdn_hv_lo: u32,
    // QSA
    h_q_local: u32,
    h_kv_local: u32,
    d_qsa: u32,
    shard_qsa_kv: bool,
    qsa_q_rows_local: u32,
    qsa_q_row_off: u32,
    qsa_kv_rows_local: u32,
    qsa_kv_row_off: u32,
    qsa_o_k_lo: u32,
    qsa_o_k_slice: u32,
    // MoE
    inter_k_align: u32,
    inter_local: u32,
    max_inter_local: u32,
    moe_w13_part_off: u32,
    moe_w2_k_lo: u32,
    moe_ep: bool,
    moe_ep_world: u32,
    moe_ep_rank: u32,
    n_routed_experts_local: u32,
    tp_inter_local: u32,
    tp_moe_off: u32,
    sh_inter_local: u32,
    max_sh_inter_local: u32,
    moe_sh_off: u32,
    // LM head
    vocab_start: u32,
    vocab_local: u32,
    lm_block_lo: u32,
    lm_block_hi: u32,
    // HyperConnections
    hc_sharded: bool,
    hc_hybrid: bool,
    hc_r_local: u32,
    hc_r_off: u32,
    hc_h_local: u32,
    hc_h_off: u32,
    hc_r_shard: u32,
    hc_r_shard_off: u32,
    hc_h_shard: u32,
    hc_h_shard_off: u32,

    pub const InterShard = struct {
        off: u32,
        len: u32,
    };

    pub fn computeInterShard(total: u32, tp_world: u32, tp_rank: u32, k_align: u32, rotate_shift: u32) !InterShard {
        if (tp_world != 1 and tp_world != 2 and tp_world != 4) return error.InvalidTpWorld;
        if (tp_rank >= tp_world or total == 0) return error.InvalidTpRank;
        if (tp_world == 1) {
            return .{ .off = 0, .len = total };
        }
        if (k_align < 64 or (total % k_align) != 0) return error.InvalidTpWorld;
        const n_blocks: u32 = total / k_align;
        if (n_blocks < tp_world) return error.InvalidTpWorld;
        const base: u32 = n_blocks / tp_world;
        const rem: u32 = n_blocks % tp_world;
        const rot: u32 = rotate_shift % tp_world;

        var off_blocks: u32 = 0;
        var my_blocks: u32 = 0;
        for (0..tp_world) |ri| {
            const r_u32: u32 = @intCast(ri);
            const slot: u32 = (r_u32 + tp_world - rot) % tp_world;
            const b: u32 = base + (if (slot < rem) @as(u32, 1) else 0);
            if (r_u32 < tp_rank) {
                off_blocks += b;
            } else if (r_u32 == tp_rank) {
                my_blocks = b;
            }
        }
        return .{ .off = off_blocks * k_align, .len = my_blocks * k_align };
    }

    pub fn maxInterShardLen(total: u32, tp_world: u32, k_align: u32) u32 {
        if (tp_world <= 1) return total;
        const n_blocks = total / k_align;
        const max_blocks = (n_blocks + tp_world - 1) / tp_world;
        return max_blocks * k_align;
    }

    pub fn moeShardForLayer(self: Qwen4ShardingPlan, mc: *const model_config.ModelConfig, layer_idx: usize) InterShard {
        if (self.moe_ep) return .{ .off = 0, .len = mc.intermediate_size };
        return computeInterShard(mc.intermediate_size, self.tp_world, self.tp_rank, self.inter_k_align, @intCast(layer_idx)) catch unreachable;
    }

    pub fn shShardForLayer(self: Qwen4ShardingPlan, mc: *const model_config.ModelConfig, layer_idx: usize) InterShard {
        return computeInterShard(mc.shared_expert_intermediate_size, self.tp_world, self.tp_rank, self.inter_k_align, @intCast(layer_idx)) catch unreachable;
    }

    pub fn computeVocabShard(vocab_size: u32, tp_world: u32, tp_rank: u32, rot_out: u16) !struct {
        vocab_start: u32,
        vocab_local: u32,
        block_lo: u32,
        block_hi: u32,
    } {
        if (tp_world != 1 and tp_world != 2 and tp_world != 4) return error.InvalidTpWorld;
        if (tp_rank >= tp_world or vocab_size == 0) return error.InvalidTpRank;
        if (tp_world == 1) {
            return .{
                .vocab_start = 0,
                .vocab_local = vocab_size,
                .block_lo = 0,
                .block_hi = (vocab_size + 63) / 64,
            };
        }
        const row_align: u32 = @max(@as(u32, 64), @as(u32, rot_out));
        const raw_chunk: u32 = (vocab_size + tp_world - 1) / tp_world;
        const vocab_chunk: u32 = std.mem.alignForward(u32, raw_chunk, row_align);
        const v_start: u32 = @min(vocab_size, tp_rank * vocab_chunk);
        const v_local: u32 = @min(vocab_chunk, vocab_size - v_start);
        if (v_local == 0) return error.InvalidTpWorld;
        if (rot_out > 1 and ((v_start % rot_out) != 0 or (v_local % rot_out) != 0)) {
            return error.InvalidRowSlice;
        }
        return .{
            .vocab_start = v_start,
            .vocab_local = v_local,
            .block_lo = v_start / 64,
            .block_hi = (v_start + v_local + 63) / 64,
        };
    }

    pub const ShardingOptions = struct {
        allow_hc_shard: bool = true,
        allow_moe_ep: bool = false,
    };

    pub fn resolveAllowMoeEp(mc: *const model_config.ModelConfig, tp_world: u32) bool {
        if (tp_world <= 1) return false;
        if (!mc.quant_format.isHi2V6()) return false;
        if (mc.n_routed_experts == 0 or (mc.n_routed_experts % tp_world) != 0) return false;
        if (std.c.getenv("HIX2_QWEN4_MOE_EP")) |raw| {
            if (std.mem.eql(u8, std.mem.sliceTo(raw, 0), "0")) return false;
        }
        return true;
    }

    pub fn init(mc: *const model_config.ModelConfig, tp_world: u32, tp_rank: u32) !Qwen4ShardingPlan {
        return initWithOptions(mc, tp_world, tp_rank, .{});
    }

    pub fn initWithOptions(mc: *const model_config.ModelConfig, tp_world: u32, tp_rank: u32, opts: ShardingOptions) !Qwen4ShardingPlan {
        if (tp_world != 1 and tp_world != 2 and tp_world != 4) return error.InvalidTpWorld;
        if (tp_rank >= tp_world) return error.InvalidTpRank;

        const h_k: u32 = mc.linear_num_key_heads;
        const d_k: u32 = mc.linear_key_head_dim;
        const h_v: u32 = mc.linear_num_value_heads;
        const d_v: u32 = mc.linear_value_head_dim;
        const h_q: u32 = mc.num_attention_heads;
        const h_kv: u32 = mc.num_key_value_heads;
        const d_qsa: u32 = mc.head_dim;
        const inter: u32 = mc.intermediate_size;
        const sh_inter: u32 = mc.shared_expert_intermediate_size;

        if ((h_k % tp_world) != 0 or (h_v % tp_world) != 0 or (h_q % tp_world) != 0) {
            return error.InvalidTpWorld;
        }

        const h_k_loc = h_k / tp_world;
        const h_v_loc = h_v / tp_world;
        const k_dim_loc = h_k_loc * d_k;
        const v_dim_loc = h_v_loc * d_v;
        const c_gdn_loc = 2 * k_dim_loc + v_dim_loc;

        const h_q_loc = h_q / tp_world;
        const shard_qsa_kv = (tp_world > 1) and (((h_kv % tp_world) == 0) or ((tp_world % h_kv) == 0));
        const h_kv_loc: u32 = if (!shard_qsa_kv)
            h_kv
        else if (h_kv >= tp_world)
            h_kv / tp_world
        else
            1;
        const kv_group_idx: u32 = if (!shard_qsa_kv)
            0
        else if (h_kv >= tp_world)
            tp_rank
        else
            tp_rank / (tp_world / h_kv);
        const qsa_q_rows_loc = h_q_loc * 2 * d_qsa;
        const qsa_kv_rows_loc = h_kv_loc * d_qsa;
        const qsa_o_k_slice = h_q_loc * d_qsa;

        const k_align: u32 = if (tp_world == 1) 1 else @max(@as(u32, 64), @max(@as(u32, mc.hi2_rot_in), mc.hi2_blk_k));
        const moe0 = try computeInterShard(inter, tp_world, tp_rank, k_align, 0);
        const sh0 = try computeInterShard(sh_inter, tp_world, tp_rank, k_align, 0);
        const max_inter_loc = maxInterShardLen(inter, tp_world, k_align);
        const max_sh_inter_loc = maxInterShardLen(sh_inter, tp_world, k_align);

        if (tp_world > 1) {
            if ((k_dim_loc % 64) != 0 or (v_dim_loc % 64) != 0 or (c_gdn_loc % 256) != 0 or
                (qsa_q_rows_loc % 64) != 0 or (qsa_kv_rows_loc % 64) != 0 or
                (moe0.len % 64) != 0 or (sh0.len % 64) != 0)
            {
                return error.InvalidTpWorld;
            }
        }

        const moe_ep = opts.allow_moe_ep and (tp_world > 1) and mc.quant_format.isHi2V6() and
            (mc.n_routed_experts > 0) and ((mc.n_routed_experts % tp_world) == 0);
        const moe_ep_world: u32 = if (moe_ep) tp_world else 1;
        const moe_ep_rank: u32 = if (moe_ep) tp_rank else 0;
        const n_routed_experts_local: u32 = if (moe_ep) mc.n_routed_experts / tp_world else mc.n_routed_experts;

        const lm = try computeVocabShard(mc.vocab_size, tp_world, tp_rank, mc.hi2_rot_out);
        const hc_shard_eligible = (tp_world > 1) and
            (mc.hc_lowrank <= 512) and (mc.hc_count <= 8) and
            (mc.hc_lowrank >= tp_world) and ((mc.hc_lowrank % tp_world) == 0) and
            (mc.hidden_size >= tp_world) and ((mc.hidden_size % tp_world) == 0) and
            (((mc.hc_lowrank / tp_world) & 7) == 0) and (((mc.hidden_size / tp_world) & 7) == 0);
        const hc_sharded = opts.allow_hc_shard and hc_shard_eligible;
        const hc_hybrid = (!hc_sharded) and hc_shard_eligible;
        const hc_r_shard: u32 = if (hc_shard_eligible) mc.hc_lowrank / tp_world else mc.hc_lowrank;
        const hc_h_shard: u32 = if (hc_shard_eligible) mc.hidden_size / tp_world else mc.hidden_size;
        const hc_r_loc: u32 = if (hc_sharded) hc_r_shard else mc.hc_lowrank;
        const hc_h_loc: u32 = if (hc_sharded) hc_h_shard else mc.hidden_size;
        return .{
            .tp_world = tp_world,
            .tp_rank = tp_rank,
            .h_k_local = h_k_loc,
            .h_v_local = h_v_loc,
            .d_k = d_k,
            .d_v = d_v,
            .k_dim_local = k_dim_loc,
            .v_dim_local = v_dim_loc,
            .c_gdn_local = c_gdn_loc,
            .gdn_q_row_off = tp_rank * k_dim_loc,
            .gdn_k_row_off = h_k * d_k + tp_rank * k_dim_loc,
            .gdn_v_row_off = 2 * h_k * d_k + tp_rank * v_dim_loc,
            .gdn_z_row_off = tp_rank * v_dim_loc,
            .gdn_out_k_lo = tp_rank * v_dim_loc,
            .gdn_hv_lo = tp_rank * h_v_loc,
            .h_q_local = h_q_loc,
            .h_kv_local = h_kv_loc,
            .d_qsa = d_qsa,
            .shard_qsa_kv = shard_qsa_kv,
            .qsa_q_rows_local = qsa_q_rows_loc,
            .qsa_q_row_off = tp_rank * qsa_q_rows_loc,
            .qsa_kv_rows_local = qsa_kv_rows_loc,
            .qsa_kv_row_off = kv_group_idx * qsa_kv_rows_loc,
            .qsa_o_k_lo = tp_rank * qsa_o_k_slice,
            .qsa_o_k_slice = qsa_o_k_slice,
            .inter_k_align = k_align,
            .inter_local = if (moe_ep) inter else moe0.len,
            .max_inter_local = if (moe_ep) inter else max_inter_loc,
            .moe_w13_part_off = if (moe_ep) 0 else moe0.off,
            .moe_w2_k_lo = if (moe_ep) 0 else moe0.off,
            .moe_ep = moe_ep,
            .moe_ep_world = moe_ep_world,
            .moe_ep_rank = moe_ep_rank,
            .n_routed_experts_local = n_routed_experts_local,
            .tp_inter_local = moe0.len,
            .tp_moe_off = moe0.off,
            .sh_inter_local = sh0.len,
            .max_sh_inter_local = max_sh_inter_loc,
            .moe_sh_off = sh0.off,
            .vocab_start = lm.vocab_start,
            .vocab_local = lm.vocab_local,
            .lm_block_lo = lm.block_lo,
            .lm_block_hi = lm.block_hi,
            .hc_sharded = hc_sharded,
            .hc_hybrid = hc_hybrid,
            .hc_r_local = hc_r_loc,
            .hc_r_off = if (hc_sharded) tp_rank * hc_r_loc else 0,
            .hc_h_local = hc_h_loc,
            .hc_h_off = if (hc_sharded) tp_rank * hc_h_loc else 0,
            .hc_r_shard = hc_r_shard,
            .hc_r_shard_off = if (hc_shard_eligible) tp_rank * hc_r_shard else 0,
            .hc_h_shard = hc_h_shard,
            .hc_h_shard_off = if (hc_shard_eligible) tp_rank * hc_h_shard else 0,
        };
    }
};

fn endsWithQuantBlob(name: []const u8) bool {
    return std.mem.endsWith(u8, name, ".hi2v5blob") or std.mem.endsWith(u8, name, ".hi2v6blob");
}

fn matchQuantBlobName(name: []const u8, stem: []const u8) bool {
    if (!std.mem.startsWith(u8, name, stem)) return false;
    return std.mem.eql(u8, name[stem.len..], ".hi2v5blob") or std.mem.eql(u8, name[stem.len..], ".hi2v6blob");
}

fn endsWithQuantBlobSub(name: []const u8, sub: []const u8) bool {
    const ext: []const u8 = if (std.mem.endsWith(u8, name, ".hi2v5blob"))
        ".hi2v5blob"
    else if (std.mem.endsWith(u8, name, ".hi2v6blob"))
        ".hi2v6blob"
    else
        return false;
    const prefix = name[0 .. name.len - ext.len];
    return std.mem.endsWith(u8, prefix, sub);
}

fn isHcDownUpEntry(name: []const u8) bool {
    return std.mem.eql(u8, name, "final_hc.down") or
        std.mem.eql(u8, name, "final_hc.up") or
        std.mem.endsWith(u8, name, ".attn_hc.down") or
        std.mem.endsWith(u8, name, ".attn_hc.up") or
        std.mem.endsWith(u8, name, ".mlp_hc.down") or
        std.mem.endsWith(u8, name, ".mlp_hc.up");
}

pub fn isEntryShardedForTpEx(name: []const u8, shard_qsa_kv: bool, hc_sharded: bool) bool {
    if (hc_sharded and isHcDownUpEntry(name)) return true;
    if (matchQuantBlobName(name, "lm_head")) return true;
    if (std.mem.indexOf(u8, name, ".gdn.") != null and !std.mem.endsWith(u8, name, ".gdn.norm")) return true;
    if (endsWithQuantBlobSub(name, ".qsa.q") or endsWithQuantBlobSub(name, ".qsa.o")) return true;
    if (shard_qsa_kv and (endsWithQuantBlobSub(name, ".qsa.k") or endsWithQuantBlobSub(name, ".qsa.v"))) return true;
    if (endsWithQuantBlobSub(name, ".moe.w13") or
        endsWithQuantBlobSub(name, ".moe.w2") or
        endsWithQuantBlobSub(name, ".moe.sh_gate") or
        endsWithQuantBlobSub(name, ".moe.sh_up") or
        endsWithQuantBlobSub(name, ".moe.sh_down"))
    {
        return true;
    }
    return false;
}

pub fn isEntryShardedForTp(name: []const u8, shard_qsa_kv: bool) bool {
    return isEntryShardedForTpEx(name, shard_qsa_kv, true);
}

pub fn computeWeightVramBytesTp(
    entries: []const hix2pack.Hix2PackEntry,
    n_routed_experts: u32,
    offload_moe: bool,
    tp_world: u32,
    shard_qsa_kv: bool,
) usize {
    return computeWeightVramBytesTpEx(entries, n_routed_experts, offload_moe, tp_world, shard_qsa_kv, true);
}

pub fn computeWeightVramBytesTpEx(
    entries: []const hix2pack.Hix2PackEntry,
    n_routed_experts: u32,
    offload_moe: bool,
    tp_world: u32,
    shard_qsa_kv: bool,
    hc_sharded: bool,
) usize {
    const w: usize = @max(@as(usize, 1), @as(usize, tp_world));
    var vram_bytes: usize = 64 * 1024;
    for (entries) |ent| {
        if (std.mem.startsWith(u8, ent.name, "meta.") or std.mem.startsWith(u8, ent.name, "vis.") or std.mem.startsWith(u8, ent.name, "mtp.")) continue;
        if (std.mem.indexOf(u8, ent.name, ".ple.ngram.") != null) continue;
        if (std.mem.endsWith(u8, ent.name, ".ple.layer_multipliers") or
            std.mem.endsWith(u8, ent.name, ".ple.ngram_offsets") or
            std.mem.endsWith(u8, ent.name, ".ple.ngram_vocab_sizes"))
        {
            continue;
        }
        const is_routed_moe = offload_moe and
            (endsWithQuantBlobSub(ent.name, ".moe.w13") or endsWithQuantBlobSub(ent.name, ".moe.w2"));
        if (!is_routed_moe) {
            const raw_len: usize = @intCast(ent.byte_len);
            const eff_len: usize = if (w > 1 and isEntryShardedForTpEx(ent.name, shard_qsa_kv, hc_sharded)) blk: {
                const is_qsa_kv = shard_qsa_kv and
                    (endsWithQuantBlobSub(ent.name, ".qsa.k") or endsWithQuantBlobSub(ent.name, ".qsa.v"));
                const shard_overhead: usize = if (isHcDownUpEntry(ent.name))
                    0
                else if (endsWithQuantBlobSub(ent.name, ".moe.w2"))
                    @as(usize, n_routed_experts) * 16384 + 65536
                else if (endsWithQuantBlobSub(ent.name, ".moe.w13"))
                    @as(usize, n_routed_experts) * 2048 + 65536
                else
                    131072;
                const base_shard: usize = if (is_qsa_kv and w > 2)
                    (raw_len + 1) / 2
                else
                    (raw_len + w - 1) / w;
                const v6_margin: usize = if (std.mem.endsWith(u8, ent.name, ".hi2v6blob"))
                    base_shard / 16
                else
                    0;
                break :blk base_shard + v6_margin + shard_overhead;
            } else raw_len;
            vram_bytes += std.mem.alignForward(usize, @max(eff_len, 64), 128) + 256;
        }
        if (endsWithQuantBlob(ent.name)) {
            const desc_sz: usize = if (std.mem.endsWith(u8, ent.name, ".hi2v6blob")) @sizeOf(abi.Hix2Hi2V6Desc) else @sizeOf(abi.Hix2Hi2V5Desc);
            const desc_bytes = @as(usize, n_routed_experts) * desc_sz;
            vram_bytes += std.mem.alignForward(usize, @max(desc_bytes, 64), 128) + 256;
        }
    }
    return vram_bytes;
}

pub fn computePerSlotStateBytes(
    mc: *const model_config.ModelConfig,
    num_ple: usize,
    num_gdn: usize,
    num_qsa: usize,
    max_seq: usize,
    kv_mode: KvPagerMod.KvCacheMode,
) usize {
    return computePerSlotStateBytesTp(mc, num_ple, num_gdn, num_qsa, max_seq, kv_mode, 1);
}

pub fn computePerSlotStateBytesTp(
    mc: *const model_config.ModelConfig,
    num_ple: usize,
    num_gdn: usize,
    num_qsa: usize,
    max_seq: usize,
    kv_mode: KvPagerMod.KvCacheMode,
    tp_world: u32,
) usize {
    const sh = Qwen4ShardingPlan.initWithOptions(mc, tp_world, 0, .{
        .allow_hc_shard = true,
        .allow_moe_ep = Qwen4ShardingPlan.resolveAllowMoeEp(mc, tp_world),
    }) catch Qwen4ShardingPlan.init(mc, 1, 0) catch unreachable;
    const H: usize = @intCast(mc.hidden_size);
    const HC: usize = @intCast(mc.hc_count);
    const HCH: usize = HC * H;
    const c_gdn: usize = @intCast(sh.c_gdn_local);
    const h_v: usize = @intCast(sh.h_v_local);
    const d_k: usize = @intCast(sh.d_k);
    const d_v: usize = @intCast(sh.d_v);
    const h_kv: usize = @intCast(sh.h_kv_local);
    const D: usize = @intCast(mc.head_dim);
    const i_d: usize = @intCast(mc.indexer_head_dim);
    const i_comp: usize = @max(@as(usize, 1), @as(usize, @intCast(mc.indexer_compress_ratio)));
    const ple_k_m1_dil: usize = @max(@as(usize, 1), @as(usize, @intCast(mc.ple_conv_kernel_size)) -| 1) * @as(usize, @intCast(@max(@as(u32, 1), mc.ngram_size)));
    const gdn_k_m1: usize = @max(@as(usize, 1), @as(usize, @intCast(mc.linear_conv_kernel_dim)) -| 1);
    const num_blocks: usize = (max_seq + 15) / 16;
    const num_comp_blocks: usize = (max_seq + i_comp - 1) / i_comp;

    const ple_st_sz = HCH * ple_k_m1_dil * 2;
    const gdn_cst_sz = c_gdn * gdn_k_m1 * 2;
    const gdn_rec_sz = h_v * d_v * d_k * 4;
    const qsa_kv_sz = num_blocks * KvPagerMod.bytesPerBlock(kv_mode, h_kv, D, 16);
    const qsa_ring_sz = i_comp * i_d * 2;
    const qsa_comp_sz = num_comp_blocks * i_d * 2;

    return num_ple * (std.mem.alignForward(usize, ple_st_sz, 256) + 256) +
        num_gdn * (std.mem.alignForward(usize, gdn_cst_sz, 256) + std.mem.alignForward(usize, gdn_rec_sz, 256) + 512) +
        num_qsa * (std.mem.alignForward(usize, qsa_kv_sz, 256) + std.mem.alignForward(usize, qsa_ring_sz, 256) + std.mem.alignForward(usize, qsa_comp_sz, 256) + 768);
}

pub fn countPleLayers(mc: *const model_config.ModelConfig) usize {
    var n: usize = 0;
    for (0..@as(usize, @intCast(mc.num_hidden_layers))) |l| {
        if (mc.isPleLayer(@intCast(l))) n += 1;
    }
    return n;
}

/// Byte stride between per-PLE-layer `ple_e` slices for a chunk of `m` tokens. Every PLE
/// layer of a chunk owns its own slice, so all layers are uploaded once before the first
/// kernel of the chunk is queued and no host write ever lands on a buffer the GPU may still read.
pub fn pleEStrideBytes(m: usize, ple_emb_dim: usize) usize {
    return std.mem.alignForward(usize, m * ple_emb_dim * 2, 256);
}

/// Upper bound on `hix2_moe_sort_tiles_prefill`'s `num_ctas` for `pairs` routed pairs:
/// sum_e ceil(c_e / bm) <= (pairs + (bm - 1) * nonempty) / bm, nonempty <= min(pairs, n_exp).
/// Launching this fixed grid lets `hix2_v5_gemm_a8` read the device-side count itself
/// (CTAs with `bx >= *num_ctas` exit before touching LDS), with no host readback.
pub fn moeMaxCtas(pairs: u32, n_exp: u32, bm: u32) u32 {
    const nonempty: u64 = @min(pairs, n_exp);
    return @intCast((@as(u64, pairs) + (@as(u64, bm) - 1) * nonempty) / bm);
}

pub const qsa_max_splits: usize = 32;
pub const v5_splitk_slots: usize = 3;

pub fn computeScratchSizesTp(
    mc: *const model_config.ModelConfig,
    max_seq: usize,
    max_m: usize,
    max_active_seqs: usize,
    tp_world: u32,
) [65 + v5_splitk_slots]usize {
    const sh = Qwen4ShardingPlan.initWithOptions(mc, tp_world, 0, .{
        .allow_hc_shard = true,
        .allow_moe_ep = Qwen4ShardingPlan.resolveAllowMoeEp(mc, tp_world),
    }) catch Qwen4ShardingPlan.init(mc, 1, 0) catch unreachable;
    const max_s: usize = @max(max_active_seqs, 1);
    const max_split_toks: usize = @max(@min(max_m, @max(max_s * 4, 32)), 4);
    const H: usize = @intCast(mc.hidden_size);
    const HC: usize = @intCast(mc.hc_count);
    const HCH: usize = HC * H;
    const R_hc: usize = @intCast(mc.hc_lowrank);
    const h_v: usize = @intCast(sh.h_v_local);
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
    const ple_emb_dim: usize = @max(H, @as(usize, @intCast(mc.ple_embed_dim)));
    const max_sel: usize = @max(@as(usize, 1), @as(usize, @intCast(mc.indexer_budget)) / i_comp);
    const max_pairs: usize = max_m * top_k;
    const max_ctas: usize = moeMaxCtas(@intCast(max_pairs), @intCast(n_exp), 16);
    const cta_group_elems: usize = if (max_pairs > 128) 128 else max_pairs;
    const cta_scratch_bytes: usize = @max(
        max_ctas * @sizeOf(abi.Hix2MoeCtaInfo),
        cta_group_elems * @sizeOf(abi.Hix2MoeUniqueGroup),
    );
    const qsa_score_stride = max_seq / i_comp + 1;
    const x_i8_max_cols = @max(H, @max(c_gdn, @max(h_q * 2 * D, @max(h_q * D, @max(inter, sh_inter)))));
    const num_ple = @max(@as(usize, 1), countPleLayers(mc));
    const max_mrope: usize = @min(max_seq, @as(usize, 65536));

    return .{
        max_m * 4,
        max_m * H * 2,
        max_m * H * 2, // vis_emb
        max_m * 4, // vis_dst_pos
        max_mrope * 3 * 4, // mrope_pos
        max_m * HCH * 2,
        max_m * HCH * 2,
        max_m * R_hc * 2,
        if (sh.hc_sharded or sh.hc_hybrid) max_m * @as(usize, sh.hc_r_shard) * 2 else 64, // hc_u_shard
        if (sh.hc_sharded or sh.hc_hybrid) max_m * @as(usize, sh.hc_h_shard) * 2 else 64, // hc_out_shard
        max_m * HC * 2,
        max_m * H * 2,
        max_m * H * 2,
        num_ple * pleEStrideBytes(max_m, ple_emb_dim),
        max_m * HCH * 2,
        max_m * H * 2,
        max_m * HCH * 2,
        max_m * HCH * 2,
        max_m * c_gdn * 2,
        max_m * vdim * 2,
        max_m * h_v * 2,
        max_m * h_v * 2,
        max_m * vdim * 2,
        max_m * vdim * 4, // gdn_y_raw
        64, // gdn_arrive_ctr
        max_m * h_q * 2 * D * 2,
        max_m * h_kv * D * 2,
        max_m * h_kv * D * 2,
        max_m * h_q * D * 2,
        max_m * h_q * D * 2,
        max_m * (i_h + 1) * i_d * 2,
        max_m * i_h * i_d * 2,
        max_m * qsa_score_stride * 4,
        max_m * max_sel * 4,
        max_m * 4,
        max_m * h_q * D * 2,
        max_split_toks * h_q * qsa_max_splits * 2 * 4, // qsa_split_ml
        max_split_toks * h_q * qsa_max_splits * D * 4, // qsa_split_acc
        max_pairs * 4,
        max_pairs * 4,
        max_pairs * 4,
        cta_scratch_bytes,
        64,
        max_pairs * x_i8_max_cols,
        max_pairs * 4,
        max_m * H, // aux_x_i8_0
        max_m * H, // aux_x_i8_1
        max_m * 4, // aux_x_sc_0
        max_m * 4, // aux_x_sc_1
        max_m * @max(H, sh_inter), // sh_x_i8
        max_m * 4, // sh_x_sc
        max_pairs * 2 * inter * 2,
        max_pairs * H * 2,
        max_m * 2 * sh_inter * 2,
        max_m * H * 2,
        max_s * H * 2,
        max_s * vocab_local * 4,
        @max(max_s * 4, 64),
        max_s * 64 * 4, // argmax_part_val
        max_s * 64 * 4, // argmax_part_idx
        max_s * 4, // argmax_tp_val
        max_s * 4, // argmax_tp_idx
        hi2_v5.V5_SPLITK_MAX_ELEMS * 4,
        hi2_v5.V5_SPLITK_MAX_ELEMS * 4,
        hi2_v5.V5_SPLITK_MAX_ELEMS * 4,
        16 * 1024 * 1024, // dense_sk_partial
        @max(top_k, 8) * 4,
        @max(top_k, 8) * 4,
    };
}

pub fn computeScratchVramBytesTp(
    mc: *const model_config.ModelConfig,
    max_seq: usize,
    max_m: usize,
    max_active_seqs: usize,
    tp_world: u32,
) usize {
    const scratch_sizes = computeScratchSizesTp(mc, max_seq, max_m, max_active_seqs, tp_world);
    var scratch_bytes: usize = 64 * 1024;
    for (scratch_sizes) |sz| scratch_bytes += std.mem.alignForward(usize, @max(sz, 64), 256) + 256;
    return scratch_bytes;
}

pub const Qwen4VramEstimate = struct {
    weights_bytes: u64,
    per_slot_bytes: u64,
    scratch_bytes: u64,
    snapshot_slot_bytes: u64 = 0,
};

pub const Qwen4SeqSlot = struct {
    slot_idx: usize = 0,
    in_use: bool = false,
    req_id: u64 = 0,
    sampling: api.SamplingParams = .{},
    eos_token_id: ?u32 = null,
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

    ple_conv_state: []arena_mod.VramSlice,
    gdn_conv_state: []arena_mod.VramSlice,
    gdn_rec_state: []arena_mod.VramSlice,
    qsa_idx_k_ring: []arena_mod.VramSlice,
    qsa_idx_k_comp: []arena_mod.VramSlice,

    pub fn freeVisionHostState(self: *Qwen4SeqSlot, allocator: std.mem.Allocator) void {
        if (self.mrope_pos.len > 0) allocator.free(self.mrope_pos);
        if (self.vis_emb.len > 0) allocator.free(self.vis_emb);
        if (self.vis_dst_pos.len > 0) allocator.free(self.vis_dst_pos);
        self.mrope_pos = &.{};
        self.vis_emb = &.{};
        self.vis_dst_pos = &.{};
        self.rope_delta = 0;
    }
};

pub const Qwen4Scratch = struct {
    tok_ids: arena_mod.VramSlice,
    x: arena_mod.VramSlice,
    vis_emb: arena_mod.VramSlice,
    vis_dst_pos: arena_mod.VramSlice,
    mrope_pos: arena_mod.VramSlice,
    s: arena_mod.VramSlice,
    s_hat: arena_mod.VramSlice,
    hc_u: arena_mod.VramSlice,
    hc_u_shard: arena_mod.VramSlice,
    hc_out_shard: arena_mod.VramSlice,
    hc_inj: arena_mod.VramSlice,
    blk_in: arena_mod.VramSlice,
    sub_out: arena_mod.VramSlice,

    ple_e: arena_mod.VramSlice,
    ple_key: arena_mod.VramSlice,
    ple_val: arena_mod.VramSlice,
    ple_gated: arena_mod.VramSlice,
    ple_conv_in: arena_mod.VramSlice,

    gdn_qkv: arena_mod.VramSlice,
    gdn_z: arena_mod.VramSlice,
    gdn_a: arena_mod.VramSlice,
    gdn_b: arena_mod.VramSlice,
    gdn_out: arena_mod.VramSlice,
    gdn_y_raw: arena_mod.VramSlice,
    gdn_arrive_ctr: arena_mod.VramSlice,

    qsa_q_gate: arena_mod.VramSlice,
    qsa_k: arena_mod.VramSlice,
    qsa_v: arena_mod.VramSlice,
    qsa_q: arena_mod.VramSlice,
    qsa_gate: arena_mod.VramSlice,
    qsa_idx_qk: arena_mod.VramSlice,
    qsa_idx_q: arena_mod.VramSlice,
    qsa_scores: arena_mod.VramSlice,
    qsa_sel_blocks: arena_mod.VramSlice,
    qsa_sel_counts: arena_mod.VramSlice,
    qsa_attn_out: arena_mod.VramSlice,
    qsa_split_ml: arena_mod.VramSlice,
    qsa_split_acc: arena_mod.VramSlice,

    rids: arena_mod.VramSlice,
    rwts: arena_mod.VramSlice,
    srt: arena_mod.VramSlice,
    cta: arena_mod.VramSlice,
    ncta: arena_mod.VramSlice,
    x_i8: arena_mod.VramSlice,
    x_sc: arena_mod.VramSlice,
    aux_x_i8_0: arena_mod.VramSlice,
    aux_x_i8_1: arena_mod.VramSlice,
    aux_x_sc_0: arena_mod.VramSlice,
    aux_x_sc_1: arena_mod.VramSlice,
    sh_x_i8: arena_mod.VramSlice,
    sh_x_sc: arena_mod.VramSlice,
    gu: arena_mod.VramSlice,
    r_out: arena_mod.VramSlice,
    sh_gu: arena_mod.VramSlice,
    sh_out: arena_mod.VramSlice,
    final_h: arena_mod.VramSlice,
    logits: arena_mod.VramSlice,
    out_tok: arena_mod.VramSlice,
    argmax_part_val: arena_mod.VramSlice,
    argmax_part_idx: arena_mod.VramSlice,
    argmax_tp_val: arena_mod.VramSlice,
    argmax_tp_idx: arena_mod.VramSlice,
    v5_splitk_partials: [v5_splitk_slots]arena_mod.VramSlice,
    dense_sk_partial: arena_mod.VramSlice,
    pred_rids: arena_mod.VramSlice,
    pred_rwts: arena_mod.VramSlice,
};

pub const BatchSeqItem = struct {
    sl: *const Qwen4SeqSlot,
    tokens: []const u32,
    pos_start: u32,
    do_sample: bool,
    sampling: api.SamplingParams = .{},
};

pub const PleSeqSlice = struct {
    history_ptr: [*]const u32,
    history_len: usize,
    pos_start: u32,
    tok_off: u32,
    len: u32,
};

pub const StepCandidate = struct {
    slot_idx: usize,
    req_id: u64,
    pos_start: u32,
    len: u32,
    is_decode: bool,
    is_last: bool,
    do_sample: bool,
    sampling: api.SamplingParams,
};

pub const SharedStage = enum {
    fwht_in,
    gate_up_mm,
    gate_up_unrot,
    fwht_down,
    down_mm,
    down_unrot,
    done,
};

pub fn writeHostBuf(device: hal.DeviceHAL, buf: hal.GpuBuf, bytes: []const u8) !void {
    if (bytes.len == 0) return;
    if (buf.host_ptr) |hp| {
        @memcpy(hp[0..bytes.len], bytes);
    } else {
        try device.copyH2D(buf, 0, bytes);
    }
}

pub fn readHostBufAt(device: hal.DeviceHAL, dst: []u8, buf: hal.GpuBuf, offset: usize) !void {
    if (dst.len == 0) return;
    if (buf.host_ptr) |hp| {
        @memcpy(dst, hp[offset .. offset + dst.len]);
    } else {
        try device.copyD2H(dst, buf, offset);
    }
}

pub fn readHostBuf(device: hal.DeviceHAL, dst: []u8, buf: hal.GpuBuf) !void {
    return readHostBufAt(device, dst, buf, 0);
}

pub fn dedupU32Into(src: []const u32, dst: []u32) usize {
    var bits: [8]u64 = @splat(0);
    var n: usize = 0;
    for (src) |v| {
        if (n >= dst.len) break;
        if (v < 512) {
            const w = v >> 6;
            const mask = @as(u64, 1) << @as(u6, @intCast(v & 63));
            if ((bits[w] & mask) != 0) continue;
            bits[w] |= mask;
        } else {
            var seen = false;
            for (dst[0..n]) |ex| {
                if (ex == v) {
                    seen = true;
                    break;
                }
            }
            if (seen) continue;
        }
        dst[n] = v;
        n += 1;
    }
    return n;
}

test "computeWeightVramBytesTp reserves per-expert metadata for TP MoE shards" {
    var w2_name = "L0.moe.w2.hi2v5blob".*;
    var w13_name = "L0.moe.w13.hi2v5blob".*;
    const entries = [_]hix2pack.Hix2PackEntry{
        .{ .name = &w2_name, .dtype = .u8, .ndim = 1, .shape = @splat(0), .data_offset = 0, .byte_len = 8 * 1024 * 1024 },
        .{ .name = &w13_name, .dtype = .u8, .ndim = 1, .shape = @splat(0), .data_offset = 0, .byte_len = 16 * 1024 * 1024 },
    };
    const tp2 = computeWeightVramBytesTp(&entries, 256, false, 2, true);
    const naive_tp2 = 64 * 1024 + (4 * 1024 * 1024 + 65536 + 256 + 256 * @sizeOf(abi.Hix2Hi2V5Desc) + 256) +
        (8 * 1024 * 1024 + 65536 + 256 + 256 * @sizeOf(abi.Hix2Hi2V5Desc) + 256);
    try std.testing.expect(tp2 > naive_tp2);
    try std.testing.expect(tp2 >= naive_tp2 + 256 * (16384 + 2048));

    var w2_v6 = "L0.moe.w2.hi2v6blob".*;
    var w13_v6 = "L0.moe.w13.hi2v6blob".*;
    const entries_v6 = [_]hix2pack.Hix2PackEntry{
        .{ .name = &w2_v6, .dtype = .u8, .ndim = 1, .shape = @splat(0), .data_offset = 0, .byte_len = 8 * 1024 * 1024 },
        .{ .name = &w13_v6, .dtype = .u8, .ndim = 1, .shape = @splat(0), .data_offset = 0, .byte_len = 16 * 1024 * 1024 },
    };
    const tp2_v6 = computeWeightVramBytesTp(&entries_v6, 256, false, 2, true);
    const naive_tp2_v6 = 64 * 1024 + (4 * 1024 * 1024 + 65536 + 256 + 256 * @sizeOf(abi.Hix2Hi2V6Desc) + 256) +
        (8 * 1024 * 1024 + 65536 + 256 + 256 * @sizeOf(abi.Hix2Hi2V6Desc) + 256);
    try std.testing.expect(tp2_v6 >= naive_tp2_v6 + 256 * (16384 + 2048));
    try std.testing.expect(isEntryShardedForTp(&w2_v6, false));
    try std.testing.expect(isEntryShardedForTp("lm_head.hi2v6blob", false));
    try std.testing.expect(isEntryShardedForTp("final_hc.down", false));
    try std.testing.expect(isEntryShardedForTp("L0.attn_hc.up", false));
    try std.testing.expect(isEntryShardedForTp("L47.mlp_hc.down", false));
    try std.testing.expect(!isEntryShardedForTp("L0.attn_hc.norm", false));
    try std.testing.expect(!isEntryShardedForTp("L0.attn_hc.inj", false));

    var hc_dn_name = "L0.attn_hc.down".*;
    var hc_up_name = "L0.attn_hc.up".*;
    const hc_entries = [_]hix2pack.Hix2PackEntry{
        .{ .name = &hc_dn_name, .dtype = .f16, .ndim = 2, .shape = .{ 320, 10240, 0, 0, 0, 0, 0, 0 }, .data_offset = 0, .byte_len = 320 * 10240 * 2 },
        .{ .name = &hc_up_name, .dtype = .f16, .ndim = 2, .shape = .{ 10240, 320, 0, 0, 0, 0, 0, 0 }, .data_offset = 0, .byte_len = 10240 * 320 * 2 },
    };
    const hc_tp1 = computeWeightVramBytesTp(&hc_entries, 512, false, 1, false);
    const hc_tp4 = computeWeightVramBytesTp(&hc_entries, 512, false, 4, false);
    try std.testing.expect(hc_tp4 < hc_tp1 / 3);
    const hc_tp4_noshard = computeWeightVramBytesTpEx(&hc_entries, 512, false, 4, false, false);
    try std.testing.expectEqual(hc_tp1, hc_tp4_noshard);
    try std.testing.expect(hc_tp4_noshard > hc_tp4 + (hc_entries[0].byte_len + hc_entries[1].byte_len) / 2);
}

test {
    _ = dense_gemm;
}
