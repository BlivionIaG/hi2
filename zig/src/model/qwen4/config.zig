const std = @import("std");
const model_config = @import("../../loader/model_config.zig");

pub const Qwen4Defaults = struct {
    pub const vocab_size: u32 = 248_320;
    pub const max_position_embeddings: usize = 1_048_576;
    pub const hidden_size: u32 = 2048;
    pub const num_hidden_layers: u32 = 40;
    pub const num_experts: u32 = 256;
    pub const num_experts_per_tok: u32 = 8;
    pub const moe_intermediate_size: u32 = 512;
    pub const shared_expert_intermediate_size: u32 = 512;
    pub const hc_count: u32 = 4;
    pub const hc_lowrank: u32 = 256;

    pub const num_attention_heads: u32 = 16;
    pub const num_key_value_heads: u32 = 2;
    pub const head_dim: u32 = 256;
    pub const rotary_dim: u32 = 64;
    pub const partial_rotary_factor: f32 = 0.25;
    pub const rope_theta: f32 = 10_000_000.0;
    pub const full_attention_interval: u32 = 4;

    pub const indexer_budget: u32 = 2048;
    pub const indexer_compress_ratio: u32 = 4;
    pub const indexer_head_dim: u32 = 128;
    pub const indexer_kv_heads: u32 = 1;
    pub const indexer_n_heads: u32 = 4;

    pub const linear_conv_kernel_dim: u32 = 4;
    pub const linear_key_head_dim: u32 = 128;
    pub const linear_num_key_heads: u32 = 16;
    pub const linear_num_value_heads: u32 = 32;
    pub const linear_value_head_dim: u32 = 128;

    pub const ple_layer_id_1idx: u32 = 2;
    pub const ple_embed_dim: u32 = 2048;
    pub const ple_conv_kernel_size: u32 = 4;
    pub const ngram_size: u32 = 3;
    pub const ngram_vocab_size_base: u32 = 10_000_000;
    pub const heads_per_ngram: u32 = 8;
    pub const split_ngram_parts: u32 = 128;
    pub const make_ngram_vocab_size_divisible_by: u32 = 512;

    pub const rms_norm_eps: f32 = 1.0e-6;
    pub const eos_token_id: u32 = 248_044;
    pub const bos_token_id: u32 = 248_044;
    pub const alt_eos_token_id: u32 = 248_046;
};

pub fn defaultModelConfig() model_config.ModelConfig {
    var mc: model_config.ModelConfig = .{
        .arch = .qwen4_moe,
        .quant_format = .hi2_v5_0,
        .quant_version = 5,
        .chat_template = .chatml,
        .vocab_size = Qwen4Defaults.vocab_size,
        .padded_vocab_size = Qwen4Defaults.vocab_size,
        .max_position_embeddings = Qwen4Defaults.max_position_embeddings,
        .hidden_size = Qwen4Defaults.hidden_size,
        .num_hidden_layers = Qwen4Defaults.num_hidden_layers,
        .intermediate_size = Qwen4Defaults.moe_intermediate_size,
        .n_routed_experts = Qwen4Defaults.num_experts,
        .num_experts_per_tok = Qwen4Defaults.num_experts_per_tok,
        .shared_expert_intermediate_size = Qwen4Defaults.shared_expert_intermediate_size,
        .num_attention_heads = Qwen4Defaults.num_attention_heads,
        .num_key_value_heads = Qwen4Defaults.num_key_value_heads,
        .head_dim = Qwen4Defaults.head_dim,
        .full_attention_interval = Qwen4Defaults.full_attention_interval,
        .hc_count = Qwen4Defaults.hc_count,
        .hc_lowrank = Qwen4Defaults.hc_lowrank,
        .linear_conv_kernel_dim = Qwen4Defaults.linear_conv_kernel_dim,
        .linear_key_head_dim = Qwen4Defaults.linear_key_head_dim,
        .linear_num_key_heads = Qwen4Defaults.linear_num_key_heads,
        .linear_num_value_heads = Qwen4Defaults.linear_num_value_heads,
        .linear_value_head_dim = Qwen4Defaults.linear_value_head_dim,
        .indexer_budget = Qwen4Defaults.indexer_budget,
        .indexer_compress_ratio = Qwen4Defaults.indexer_compress_ratio,
        .indexer_head_dim = Qwen4Defaults.indexer_head_dim,
        .indexer_kv_heads = Qwen4Defaults.indexer_kv_heads,
        .indexer_n_heads = Qwen4Defaults.indexer_n_heads,
        .ple_layer_id = Qwen4Defaults.ple_layer_id_1idx,
        .ple_embed_dim = Qwen4Defaults.ple_embed_dim,
        .ple_conv_kernel_size = Qwen4Defaults.ple_conv_kernel_size,
        .ngram_size = Qwen4Defaults.ngram_size,
        .ngram_vocab_size_base = Qwen4Defaults.ngram_vocab_size_base,
        .heads_per_ngram = Qwen4Defaults.heads_per_ngram,
        .split_ngram_parts = Qwen4Defaults.split_ngram_parts,
        .make_ngram_vocab_size_divisible_by = Qwen4Defaults.make_ngram_vocab_size_divisible_by,
        .output_gate_type = .sigmoid,
        .norm_topk_prob = true,
        .rope_theta = Qwen4Defaults.rope_theta,
        .partial_rotary_factor = Qwen4Defaults.partial_rotary_factor,
        .mrope_interleaved = true,
        .mrope_section = .{ 11, 11, 10 },
        .final_logit_softcapping = 0.0,
        .mlp_gate_softcap = 0.0,
        .mlp_up_softcap = 0.0,
        .rms_norm_eps = Qwen4Defaults.rms_norm_eps,
        .route_scale = 1.0,
        .loop_start = 0,
        .loop_end = 0,
        .loop_num_passes = 1,
        .local_layer_mask = 0,
        .bos_token_id = Qwen4Defaults.bos_token_id,
        .pad_token_id = Qwen4Defaults.eos_token_id,
        .image_token_id = 248_056,
        .video_token_id = 248_057,
        .vision_start_token_id = 248_053,
        .vision_end_token_id = 248_054,
        .vis_hidden_size = 1152,
        .vis_layer_norm_eps = 1.0e-6,
        .vis_depth = 27,
        .vis_intermediate_size = 4304,
        .vis_out_hidden_size = 2048,
        .vis_num_heads = 16,
        .vis_patch_size = 16,
        .vis_temporal_patch_size = 2,
        .vis_spatial_merge_size = 2,
        .vis_num_position_embeddings = 2304,
    };
    mc.addEosTokenId(Qwen4Defaults.alt_eos_token_id);
    mc.addEosTokenId(Qwen4Defaults.eos_token_id);
    var full_mask: u64 = 0;
    var l: u32 = 0;
    while (l < mc.num_hidden_layers) : (l += 1) {
        if (((l + 1) % mc.full_attention_interval) == 0) {
            full_mask |= (@as(u64, 1) << @intCast(l));
        }
    }
    mc.full_attn_layer_mask = full_mask;
    return mc;
}
