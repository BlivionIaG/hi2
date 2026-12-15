#ifndef HIX2_QWEN4_ABI_H
#define HIX2_QWEN4_ABI_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define HIX2_QWEN4_HC_COUNT          4u
#define HIX2_QWEN4_OUTPUT_GATE_SIG   0u
#define HIX2_QWEN4_OUTPUT_GATE_SILU  1u
#define HIX2_QWEN4_GDN_MAX_BATCH     4u

#define HIX2_QWEN4_VIT_EPI_F16            0u
#define HIX2_QWEN4_VIT_EPI_F16_BIAS       1u
#define HIX2_QWEN4_VIT_EPI_F16_GELU_TANH  2u
#define HIX2_QWEN4_VIT_EPI_F16_GELU_EXACT 3u
#define HIX2_QWEN4_VIT_EPI_F16_BIAS_RESID 4u

struct Hix2Qwen4VitGemmArgs {
    uint64_t x_va;
    uint64_t w_va;
    uint64_t bias_va;
    uint64_t out_va;
    uint64_t resid_va;
    uint32_t m_rows;
    uint32_t n_cols;
    uint32_t k_cols;
    uint32_t epi;
    uint32_t ldx;
    uint32_t ldo;
};

struct Hix2Qwen4VitPosAddArgs {
    uint64_t h_io_va;
    uint64_t pos_embed_va;
    uint64_t bias_va;
    uint32_t grid_h;
    uint32_t grid_w;
    uint32_t grid_side;
    uint32_t hidden_size;
    uint32_t merge_size;
    uint32_t frames;
};

struct Hix2Qwen4VitQkvRopeArgs {
    uint64_t qkv_io_va;
    uint32_t grid_h;
    uint32_t grid_w;
    uint32_t tokens_per_frame;
    uint32_t num_heads;
    uint32_t head_dim;
    uint32_t frames;
    float rope_theta;
    uint32_t pad;
};

struct Hix2Qwen4VitAttnArgs {
    uint64_t qkv_va;
    uint64_t out_va;
    uint64_t cu_seqlens_va;
    uint32_t total_tokens;
    uint32_t num_segs;
    uint32_t num_heads;
    uint32_t head_dim;
    float scale;
    uint32_t pad;
};

struct Hix2Qwen4EmbedInjectArgs {
    uint64_t x_io_va;
    uint64_t vis_emb_va;
    uint64_t dst_pos_va;
    uint32_t n_vis;
    uint32_t hidden_size;
};

struct Hix2Qwen4HcExpandArgs {
    uint64_t x_va;
    uint64_t out_va;
    uint32_t m_tokens;
    uint32_t hidden_size;
    uint32_t hc_count;
    uint32_t pad;
};

struct Hix2Qwen4HcNormArgs {
    uint64_t x_va;
    uint64_t weight_va;
    uint64_t out_va;
    uint32_t m_tokens;
    uint32_t hidden_size;
    uint32_t hc_count;
    float eps;
};

struct Hix2Qwen4HcSiluDivArgs {
    uint64_t x_io_va;
    uint32_t m_tokens;
    uint32_t dim;
    float inv_scale;
    uint32_t pad;
};

struct Hix2Qwen4HcGateMixArgs {
    uint64_t s_hat_va;
    uint64_t g_logits_va;
    uint64_t out_va;
    uint32_t m_tokens;
    uint32_t hidden_size;
    uint32_t hc_count;
    float inv_hc;
};

struct Hix2Qwen4HcCombineArgs {
    uint64_t s_io_va;
    uint64_t sublayer_out_va;
    uint64_t inj_logits_va;
    uint32_t m_tokens;
    uint32_t hidden_size;
    uint32_t hc_count;
    float inv_hc;
};

struct Hix2Qwen4PleGateArgs {
    uint64_t h_in_va;
    uint64_t key_va;
    uint64_t value_va;
    uint64_t norm_key_w_va;
    uint64_t norm_query_w_va;
    uint64_t norm_conv_w_va;
    uint64_t gated_out_va;
    uint64_t conv_in_out_va;
    uint32_t m_tokens;
    uint32_t hidden_size;
    uint32_t hc_count;
    float eps;
};

struct Hix2Qwen4PleConvAddArgs {
    uint64_t h_io_va;
    uint64_t gated_va;
    uint64_t conv_in_va;
    uint64_t conv_w_va;
    uint64_t conv_state_io_va;
    uint32_t m_tokens;
    uint32_t total_dim;
    uint32_t kernel_size;
    uint32_t dilation;
    uint32_t update_state;
    uint32_t pad;
};

struct Hix2Qwen4PleKvProjArgs {
    uint64_t x_va;
    uint64_t key_w_va;
    uint64_t val_w_va;
    uint64_t key_out_va;
    uint64_t val_out_va;
    uint32_t m_tokens;
    uint32_t key_rows;
    uint32_t val_rows;
    uint32_t k_cols;
};

struct Hix2Qwen4GdnConvSiluArgs {
    uint64_t qkv_io_va;
    uint64_t conv_w_va;
    uint64_t conv_state_io_va;
    uint32_t m_tokens;
    uint32_t channels;
    uint32_t kernel_size;
    uint32_t update_state;
};

struct Hix2Qwen4GdnStepArgs {
    uint64_t qkv_va;
    uint64_t z_va;
    uint64_t a_va;
    uint64_t b_va;
    uint64_t a_log_va;
    uint64_t dt_bias_va;
    uint64_t norm_w_va;
    uint64_t state_io_va;
    uint64_t out_va;
    uint32_t m_tokens;
    uint32_t num_k_heads;
    uint32_t num_v_heads;
    uint32_t head_dim;
    uint32_t update_state;
    uint32_t output_gate_type;
    float eps;
    float q_scale;
};

struct Hix2Qwen4QsaPrepArgs {
    uint64_t q_gate_va;
    uint64_t k_va;
    uint64_t v_va;
    uint64_t q_norm_w_va;
    uint64_t k_norm_w_va;
    uint64_t q_out_va;
    uint64_t gate_out_va;
    uint64_t kv_pool_va;
    uint64_t block_table_va;
    uint32_t m_tokens;
    uint32_t pos_start;
    uint32_t num_q_heads;
    uint32_t num_kv_heads;
    uint32_t head_dim;
    uint32_t rotary_dim;
    uint32_t block_size;
    float rope_theta;
    float eps;
    uint32_t kv_mode; /* 0 = HIX2_KV_MODE_FP16, 1 = HIX2_KV_MODE_INT8_PER32 */
    uint64_t mrope_pos_va;
    uint32_t mrope_len;
    int32_t rope_delta;
    uint64_t kv_host_pool_va;
    uint64_t kv_res_va;
    uint32_t kv_stream_blocks;
    uint32_t kv_stream_slots;
};

struct Hix2Qwen4QsaIdxPrepArgs {
    uint64_t qk_idx_va;
    uint64_t q_ln_w_va;
    uint64_t k_ln_w_va;
    uint64_t q_out_va;
    uint64_t k_raw_ring_va;
    uint64_t k_comp_va;
    uint32_t m_tokens;
    uint32_t pos_start;
    uint32_t idx_n_heads;
    uint32_t idx_head_dim;
    uint32_t compress_ratio;
    uint32_t rotary_dim;
    float rope_theta;
    float eps;
    uint64_t mrope_pos_va;
    uint32_t mrope_len;
    int32_t rope_delta;
};

struct Hix2Qwen4QsaIdxTopkArgs {
    uint64_t q_idx_va;
    uint64_t k_comp_va;
    uint64_t scores_scratch_va;
    uint64_t sel_blocks_va;
    uint64_t sel_counts_va;
    uint32_t m_tokens;
    uint32_t pos_start;
    uint32_t seq_len_total;
    uint32_t idx_n_heads;
    uint32_t idx_head_dim;
    uint32_t compress_ratio;
    uint32_t max_sel_blocks;
    float idx_scale;
};

struct Hix2Qwen4QsaAttnArgs {
    uint64_t q_va;
    uint64_t gate_va;
    uint64_t kv_pool_va;
    uint64_t block_table_va;
    uint64_t sel_blocks_va;
    uint64_t sel_counts_va;
    uint64_t out_va;
    uint32_t m_tokens;
    uint32_t pos_start;
    uint32_t seq_len_total;
    uint32_t num_q_heads;
    uint32_t num_kv_heads;
    uint32_t head_dim;
    uint32_t block_size;
    uint32_t compress_ratio;
    uint32_t max_sel_blocks;
    uint32_t use_sparse;
    float attn_scale;
    uint32_t kv_mode; /* 0 = HIX2_KV_MODE_FP16, 1 = HIX2_KV_MODE_INT8_PER32 */
    uint64_t kv_res_va;
};

struct Hix2Qwen4RouterTopk8Args {
    uint64_t x_va;
    uint64_t gate_w_va;
    uint64_t out_ids_va;
    uint64_t out_weights_va;
    uint32_t m_tokens;
    uint32_t hidden_size;
    uint32_t num_experts;
    uint32_t top_k;
    uint32_t norm_topk_prob;
    uint32_t pad;
};

struct Hix2Qwen4MoeCombineArgs {
    uint64_t x_va;
    uint64_t routed_outs_va;
    uint64_t shared_out_va;
    uint64_t shared_gate_w_va;
    uint64_t router_wts_va;
    uint64_t out_va;
    uint32_t m_tokens;
    uint32_t hidden_size;
    uint32_t top_k;
    uint32_t pad;
};

struct Hix2Qwen4MoeCombineEpArgs {
    uint64_t x_va;
    uint64_t routed_outs_va;
    uint64_t shared_out_va;
    uint64_t shared_gate_w_va;
    uint64_t router_wts_va;
    uint64_t router_ids_va;
    uint64_t out_va;
    uint32_t m_tokens;
    uint32_t hidden_size;
    uint32_t top_k;
    uint32_t expert_mod;
    uint32_t ep_world;
    uint32_t ep_rank;
};

struct Hix2Qwen4MoeUnrotCombineEpArgs {
    uint64_t x_va;
    uint64_t routed_outs_va;
    uint64_t shared_out_va;
    uint64_t shared_gate_w_va;
    uint64_t router_wts_va;
    uint64_t router_ids_va;
    uint64_t w2_descs_va;
    uint64_t out_va;
    uint32_t m_tokens;
    uint32_t hidden_size;
    uint32_t top_k;
    uint32_t expert_mod;
    uint32_t ep_world;
    uint32_t ep_rank;
};

#define HIX2_QWEN4_MEGA_IS_V6_BIT  (1u << 0)
#define HIX2_QWEN4_MEGA_MOE_EP_BIT (1u << 1)

struct Hix2Qwen4EmbedInt8Args {
    uint64_t tok_ids_va;
    uint64_t row_i8_va;
    uint64_t row_scale_va;
    uint64_t out_f16_va;
    uint32_t m_tokens;
    uint32_t hidden_size;
    uint32_t vocab_size;
    uint32_t pad;
};

struct Hix2Qwen4HcDownSiluInjArgs {
    uint64_t s_hat_va;
    uint64_t down_w_va;
    uint64_t inj_w_va;
    uint64_t hc_u_out_va;
    uint64_t hc_inj_out_va;
    uint32_t m_tokens;
    uint32_t r_hc;
    uint32_t hc_count;
    uint32_t hch_cols;
    float inv_hc;
    uint32_t pad;
};

struct Hix2Qwen4HcDownSiluInjI8Args {
    uint64_t s_hat_i8_va;
    uint64_t s_hat_sc_va;
    uint64_t down_w_i8_va;
    uint64_t down_w_sc_va;
    uint64_t inj_w_va;
    uint64_t hc_u_out_va;
    uint64_t hc_inj_out_va;
    uint32_t m_tokens;
    uint32_t r_hc;
    uint32_t hc_count;
    uint32_t hch_cols;
    float inv_hc;
    uint32_t pad;
};

struct Hix2Qwen4HcUpGateMixArgs {
    uint64_t s_hat_va;
    uint64_t hc_u_va;
    uint64_t up_w_va;
    uint64_t out_va;
    uint32_t m_tokens;
    uint32_t hidden_size;
    uint32_t hc_count;
    uint32_t r_hc;
    float inv_hc;
    uint32_t pad;
};

struct Hix2Qwen4HcQuantRowsI8Args {
    uint64_t x_va;
    uint64_t out_i8_va;
    uint64_t out_sc_va;
    uint32_t n_rows;
    uint32_t k_cols;
};

struct Hix2Qwen4HcUpGateMixI8Args {
    uint64_t s_hat_va;
    uint64_t hc_u_i8_va;
    uint64_t hc_u_sc_va;
    uint64_t up_w_i8_va;
    uint64_t up_w_sc_va;
    uint64_t out_va;
    uint64_t s_hat_sc_va;
    uint32_t m_tokens;
    uint32_t hidden_size;
    uint32_t hc_count;
    uint32_t r_hc;
    float inv_hc;
    uint32_t pad;
};

struct Hix2Qwen4MoeHcCombineArgs {
    uint64_t x_va;
    uint64_t routed_outs_va;
    uint64_t shared_out_va;
    uint64_t shared_gate_w_va;
    uint64_t router_wts_va;
    uint64_t inj_logits_va;
    uint64_t s_io_va;
    uint32_t m_tokens;
    uint32_t hidden_size;
    uint32_t top_k;
    uint32_t hc_count;
    float inv_hc;
    uint32_t pad;
};

struct Hix2Qwen4HcCombineNormArgs {
    uint64_t s_io_va;
    uint64_t sublayer_out_va;
    uint64_t inj_logits_va;
    uint64_t norm_w_va;
    uint64_t s_hat_out_va;
    uint32_t m_tokens;
    uint32_t hidden_size;
    uint32_t hc_count;
    float inv_hc;
    float eps;
    uint32_t pad;
};

struct Hix2Qwen4HcCombineNormQuantInjArgs {
    uint64_t s_io_va;
    uint64_t sublayer_out_va;
    uint64_t inj_logits_va;
    uint64_t norm_w_va;
    uint64_t next_inj_w_va;
    uint64_t s_hat_out_va;
    uint64_t s_hat_i8_out_va;
    uint64_t s_hat_sc_out_va;
    uint64_t next_hc_inj_out_va;
    uint32_t m_tokens;
    uint32_t hidden_size;
    uint32_t hc_count;
    float inv_hc;
    float eps;
    uint32_t pad;
};

struct Hix2Qwen4MoeHcCombineNormArgs {
    uint64_t x_va;
    uint64_t routed_outs_va;
    uint64_t shared_out_va;
    uint64_t shared_gate_w_va;
    uint64_t router_wts_va;
    uint64_t inj_logits_va;
    uint64_t s_io_va;
    uint64_t next_norm_w_va;
    uint64_t s_hat_out_va;
    uint32_t m_tokens;
    uint32_t hidden_size;
    uint32_t top_k;
    uint32_t hc_count;
    float inv_hc;
    float eps;
};

struct Hix2Qwen4RouterLogitsArgs {
    uint64_t x_va;
    uint64_t gate_w_va;
    uint64_t out_logits_va;
    uint32_t m_tokens;
    uint32_t hidden_size;
    uint32_t num_experts;
    uint32_t pad;
};

struct Hix2Qwen4RouterSelectArgs {
    uint64_t logits_va;
    uint64_t out_ids_va;
    uint64_t out_weights_va;
    uint32_t m_tokens;
    uint32_t num_experts;
    uint32_t top_k;
    uint32_t norm_topk_prob;
    uint32_t pad;
    uint32_t pad2;
};

struct Hix2Qwen4GdnRecurrenceArgs {
    uint64_t qkv_va;
    uint64_t a_va;
    uint64_t b_va;
    uint64_t a_log_va;
    uint64_t dt_bias_va;
    uint64_t state_io_va;
    uint64_t y_raw_va;
    uint32_t m_tokens;
    uint32_t num_k_heads;
    uint32_t num_v_heads;
    uint32_t head_dim;
    uint32_t update_state;
    float eps;
    float q_scale;
    uint32_t pad;
};

struct Hix2Qwen4GdnNormGateArgs {
    uint64_t y_raw_va;
    uint64_t z_va;
    uint64_t norm_w_va;
    uint64_t out_va;
    uint32_t m_tokens;
    uint32_t num_v_heads;
    uint32_t head_dim;
    uint32_t output_gate_type;
    float eps;
    uint32_t pad;
};

struct Hix2Qwen4GdnNormGateFwhtArgs {
    uint64_t y_raw_va;
    uint64_t z_va;
    uint64_t norm_w_va;
    uint64_t inv_col_scale_va;
    uint64_t out_i8_va;
    uint64_t out_sc_va;
    uint32_t m_tokens;
    uint32_t num_v_heads;
    uint32_t head_dim;
    uint32_t output_gate_type;
    uint32_t col_off;
    uint32_t seed;
    float eps;
    uint32_t pad;
};

struct Hix2Qwen4GdnRecurrenceBatchedArgs {
    uint64_t qkv_va;
    uint64_t a_va;
    uint64_t b_va;
    uint64_t a_log_va;
    uint64_t dt_bias_va;
    uint64_t y_raw_va;
    uint64_t state_io_vas[HIX2_QWEN4_GDN_MAX_BATCH];
    uint32_t tok_offs[HIX2_QWEN4_GDN_MAX_BATCH];
    uint32_t m_tokens[HIX2_QWEN4_GDN_MAX_BATCH];
    uint32_t batch_count;
    uint32_t num_k_heads;
    uint32_t num_v_heads;
    uint32_t head_dim;
    uint32_t update_state;
    float eps;
    float q_scale;
    uint32_t pad;
};

struct Hix2Qwen4GdnRecNormGateFwhtArgs {
    uint64_t qkv_va;
    uint64_t a_va;
    uint64_t b_va;
    uint64_t a_log_va;
    uint64_t dt_bias_va;
    uint64_t y_raw_va;
    uint64_t z_va;
    uint64_t norm_w_va;
    uint64_t inv_col_scale_va;
    uint64_t out_i8_va;
    uint64_t out_sc_va;
    uint64_t arrive_ctr_va;
    uint64_t state_io_vas[HIX2_QWEN4_GDN_MAX_BATCH];
    uint32_t tok_offs[HIX2_QWEN4_GDN_MAX_BATCH];
    uint32_t m_tokens[HIX2_QWEN4_GDN_MAX_BATCH];
    uint32_t batch_count;
    uint32_t num_k_heads;
    uint32_t num_v_heads;
    uint32_t head_dim;
    uint32_t update_state;
    uint32_t output_gate_type;
    uint32_t col_off;
    uint32_t seed;
    float eps;
    float q_scale;
};

struct Hix2Qwen4GdnConvSilu2dArgs {
    uint64_t src_va;
    uint64_t dst_va;
    uint64_t conv_w_va;
    uint64_t conv_state_va;
    uint32_t m_tokens;
    uint32_t channels;
    uint32_t kernel_size;
    uint32_t chunk_t;
};

struct Hix2Qwen4GdnConvStateCommitArgs {
    uint64_t src_va;
    uint64_t conv_state_io_va;
    uint32_t m_tokens;
    uint32_t channels;
    uint32_t kernel_size;
    uint32_t dilation;
};

struct Hix2Qwen4GdnChunkPrepArgs {
    uint64_t qkv_va;
    uint64_t a_va;
    uint64_t b_va;
    uint64_t a_log_va;
    uint64_t dt_bias_va;
    uint64_t w_out_va;
    uint64_t uv_out_va;
    uint64_t kend_out_va;
    uint64_t qeff_out_va;
    uint64_t ointra_out_va;
    uint64_t decay_out_va;
    uint32_t m_tokens;
    uint32_t num_k_heads;
    uint32_t num_v_heads;
    uint32_t head_dim;
    float eps;
    float q_scale;
};

struct Hix2Qwen4GdnChunkScanArgs {
    uint64_t w_va;
    uint64_t uv_va;
    uint64_t kend_va;
    uint64_t qeff_va;
    uint64_t ointra_va;
    uint64_t decay_va;
    uint64_t state_io_va;
    uint64_t y_raw_va;
    uint32_t m_tokens;
    uint32_t num_v_heads;
    uint32_t head_dim;
    uint32_t update_state;
};

struct Hix2Qwen4QsaAttnSplitArgs {
    uint64_t q_va;
    uint64_t kv_pool_va;
    uint64_t block_table_va;
    uint64_t sel_blocks_va;
    uint64_t sel_counts_va;
    uint64_t partial_ml_va;
    uint64_t partial_acc_va;
    uint32_t m_tokens;
    uint32_t pos_start;
    uint32_t seq_len_total;
    uint32_t num_q_heads;
    uint32_t num_kv_heads;
    uint32_t head_dim;
    uint32_t block_size;
    uint32_t compress_ratio;
    uint32_t max_sel_blocks;
    uint32_t use_sparse;
    uint32_t num_splits;
    float attn_scale;
    uint32_t kv_mode; /* 0 = HIX2_KV_MODE_FP16, 1 = HIX2_KV_MODE_INT8_PER32 */
    uint32_t pad;
    uint64_t kv_res_va;
};

struct Hix2Qwen4QsaAttnReduceArgs {
    uint64_t partial_ml_va;
    uint64_t partial_acc_va;
    uint64_t gate_va;
    uint64_t out_va;
    uint32_t m_tokens;
    uint32_t num_q_heads;
    uint32_t head_dim;
    uint32_t num_splits;
};

struct Hix2Qwen4QsaTailWarmupArgs {
    uint64_t scores_va;
    uint64_t max_scores_scratch_va;
    uint64_t out_warm_blocks_va;
    uint64_t out_warm_count_va;
    uint32_t num_tail_tokens;
    uint32_t num_comp_blocks;
    uint32_t score_stride;
    uint32_t comp_per_logical;
    uint32_t budget_blocks;
    uint32_t pad;
};

struct Hix2Qwen4QsaMissPlanArgs {
    uint64_t sel_blocks_va;
    uint64_t sel_count_va;
    uint64_t ram_to_vram_slot_va;
    uint64_t free_vram_slots_va;
    uint64_t out_planned_vram_slots_va;
    uint64_t out_blit_descs_va;
    uint64_t miss_count_va;
    uint64_t ram_pool_va;
    uint64_t vram_pool_va;
    uint64_t block_bytes;
    uint32_t ram_base_slot;
    uint32_t max_blocks_per_seq;
    uint32_t max_sel_blocks;
    uint32_t max_free_slots;
    uint32_t comp_per_logical;
    uint32_t reset_miss_count;
};

struct Hix2Qwen4QsaKvResolveItem {
    uint64_t block_table_va;
    uint64_t sel_blocks_va;
    uint64_t sel_counts_va;
    uint32_t pos_start;
    uint32_t m_tokens;
    uint32_t use_sparse;
    uint32_t pad;
};

struct Hix2Qwen4QsaKvResolveArgs {
    uint64_t items_va;
    uint64_t res_va;
    uint64_t slot_block_va;
    uint64_t slot_state_va;
    uint64_t ctl_va;
    uint64_t miss_block_va;
    uint64_t miss_slot_va;
    uint32_t n_items;
    uint32_t n_blocks;
    uint32_t n_slots;
    uint32_t compress_ratio;
    uint32_t block_size;
    uint32_t max_sel_blocks;
};

struct Hix2Qwen4QsaKvCopyMissesArgs {
    uint64_t ctl_va;
    uint64_t miss_block_va;
    uint64_t miss_slot_va;
    uint64_t host_mirror_va;
    uint64_t vram_ring_va;
    uint32_t block_bytes;
    uint32_t n_blocks;
    uint32_t n_slots;
    uint32_t pad;
};

struct Hix2Qwen4QsaKvStageCopyArgs {
    uint64_t host_mirror_va;
    uint64_t vram_stage_va;
    uint64_t active_blocks_va;
    uint32_t num_active;
    uint32_t block_bytes;
};

struct Hix2Qwen4QsaKvResetRingArgs {
    uint64_t res_va;
    uint64_t slot_block_va;
    uint64_t slot_state_va;
    uint64_t ctl_va;
    uint32_t n_blocks;
    uint32_t n_slots;
};

#define HIX2_QWEN4_MEGA_MAX_CTAS     256u
#define HIX2_QWEN4_STEP_CMD_NONE     0u
#define HIX2_QWEN4_STEP_CMD_RUN      1u
#define HIX2_QWEN4_STEP_CMD_SHUTDOWN 2u
#define HIX2_QWEN4_ATTN_GDN          0u
#define HIX2_QWEN4_ATTN_QSA          1u
#define HIX2_QWEN4_STEP_STATUS_OK    0u
#define HIX2_QWEN4_STEP_STATUS_ABORT 1u

struct Hix2Qwen4MegaLayerDesc {
    uint32_t has_ple;
    uint32_t ple_idx;
    uint32_t attn_type; /* HIX2_QWEN4_ATTN_GDN or HIX2_QWEN4_ATTN_QSA */
    uint32_t sub_idx;
    uint32_t w13_needs_pair_quant;
    uint32_t moe_w13_part_off; /* global row offset within gate/up halves for TP */
    /* Optional PLE weights */
    uint64_t ple_key_proj_va;
    uint64_t ple_value_proj_va;
    uint64_t ple_norm_key_va;
    uint64_t ple_norm_query_va;
    uint64_t ple_norm_conv_va;
    uint64_t ple_conv1d_va;
    /* HyperConnections */
    uint64_t attn_hc_norm_va;
    uint64_t attn_hc_down_va;
    uint64_t attn_hc_up_va;
    uint64_t attn_hc_inj_va;
    uint64_t mlp_hc_norm_va;
    uint64_t mlp_hc_down_va;
    uint64_t mlp_hc_up_va;
    uint64_t mlp_hc_inj_va;
    /* GDN weights */
    uint64_t gdn_qkv_descs_va;
    uint64_t gdn_z_descs_va;
    uint64_t gdn_out_descs_va;
    uint64_t gdn_in_proj_a_va;
    uint64_t gdn_in_proj_b_va;
    uint64_t gdn_conv1d_va;
    uint64_t gdn_a_log_va;
    uint64_t gdn_dt_bias_va;
    uint64_t gdn_norm_va;
    /* QSA weights & shared KV pool */
    uint64_t qsa_q_descs_va;
    uint64_t qsa_k_descs_va;
    uint64_t qsa_v_descs_va;
    uint64_t qsa_o_descs_va;
    uint64_t qsa_q_norm_va;
    uint64_t qsa_k_norm_va;
    uint64_t qsa_idx_qk_va;
    uint64_t qsa_idx_q_ln_va;
    uint64_t qsa_idx_k_ln_va;
    uint64_t qsa_kv_pool_va;
    /* MoE routed + shared */
    uint64_t moe_gate_va;
    uint64_t moe_w13_descs_va;
    uint64_t moe_w2_descs_va;
    uint64_t moe_sh_gate_w_va;
    uint64_t moe_sh_gate_descs_va;
    uint64_t moe_sh_up_descs_va;
    uint64_t moe_sh_down_descs_va;
    /* HyperConnections pre-quantized INT8 weights + scales */
    uint64_t attn_hc_down_i8_va;
    uint64_t attn_hc_down_sc_va;
    uint64_t attn_hc_up_i8_va;
    uint64_t attn_hc_up_sc_va;
    uint64_t mlp_hc_down_i8_va;
    uint64_t mlp_hc_down_sc_va;
    uint64_t mlp_hc_up_i8_va;
    uint64_t mlp_hc_up_sc_va;
    /* Host-authoritative QSA KV streaming (0 = disabled / resident VRAM) */
    uint64_t qsa_kv_host_pool_va;
    uint64_t qsa_kv_res_va;
    uint64_t qsa_kv_slot_block_va;
    uint64_t qsa_kv_slot_state_va;
    uint64_t qsa_kv_ctl_va;
    uint64_t qsa_kv_miss_block_va;
    uint64_t qsa_kv_miss_slot_va;
    uint32_t qsa_kv_n_blocks;
    uint32_t qsa_kv_n_slots;
};

struct Hix2Qwen4MegaSlotLayerState {
    uint64_t ple_conv_state_va;
    uint64_t gdn_conv_state_va;
    uint64_t gdn_rec_state_va;
    uint64_t qsa_block_table_va;
    uint64_t qsa_idx_k_ring_va;
    uint64_t qsa_idx_k_comp_va;
};

struct Hix2Qwen4StepPacket {
    /* Cacheline 0 (64 bytes): Host -> GPU command & step inputs */
    uint64_t seq;
    uint32_t cmd;
    uint32_t token_id;
    uint32_t pos;
    uint32_t ple_buf_idx;
    uint32_t slot_idx;
    uint32_t use_sparse;
    float softcap;
    int32_t rope_delta;
    float temperature;
    float top_p;
    float rand_u01;
    uint32_t top_k;
    uint32_t kv_mode; /* 0 = HIX2_KV_MODE_FP16, 1 = HIX2_KV_MODE_INT8_PER32 */
    uint32_t pad_cl0;
    /* Cacheline 1 (64 bytes): GPU -> Host completion & outputs */
    uint64_t complete_seq;
    uint64_t step_cycles;
    uint32_t out_token_id;
    uint32_t status;
    uint32_t pad_cl1[10];
};

struct Hix2Qwen4MegaState {
    uint64_t step_pkt_va;
    uint64_t layers_va;
    uint64_t slot_layer_states_va;
    uint64_t barrier_ctr_va;
    uint64_t barrier_gen_va;
    /* Global weights */
    uint64_t embed_row_i8_va;
    uint64_t embed_row_scale_va;
    uint64_t final_hc_norm_va;
    uint64_t final_hc_down_va;
    uint64_t final_hc_up_va;
    uint64_t lm_head_descs_va;
    /* Async PLE double-buffered stage & KFD/host-pinned ready signals */
    uint64_t ple_stage_buf_vas[2];
    uint64_t ple_ready_sigs_va;
    uint64_t ple_e_stride_bytes;
    /* Scratch buffers */
    uint64_t x_va;
    uint64_t s_va;
    uint64_t s_hat_va;
    uint64_t hc_u_va;
    uint64_t hc_inj_va;
    uint64_t blk_in_va;
    uint64_t sub_out_va;
    uint64_t ple_e_va;
    uint64_t ple_key_va;
    uint64_t ple_val_va;
    uint64_t ple_gated_va;
    uint64_t ple_conv_in_va;
    uint64_t gdn_qkv_va;
    uint64_t gdn_z_va;
    uint64_t gdn_a_va;
    uint64_t gdn_b_va;
    uint64_t gdn_y_raw_va;
    uint64_t gdn_out_va;
    uint64_t qsa_q_gate_va;
    uint64_t qsa_k_va;
    uint64_t qsa_v_va;
    uint64_t qsa_q_va;
    uint64_t qsa_gate_va;
    uint64_t qsa_idx_qk_va;
    uint64_t qsa_idx_q_va;
    uint64_t qsa_scores_va;
    uint64_t qsa_sel_blocks_va;
    uint64_t qsa_sel_counts_va;
    uint64_t qsa_split_ml_va;
    uint64_t qsa_split_acc_va;
    uint64_t qsa_attn_out_va;
    uint64_t router_ids_va;
    uint64_t router_wts_va;
    uint64_t x_i8_va;
    uint64_t x_sc_va;
    uint64_t aux_x_i8_0_va;
    uint64_t aux_x_i8_1_va;
    uint64_t aux_x_sc_0_va;
    uint64_t aux_x_sc_1_va;
    uint64_t sh_x_i8_va;
    uint64_t sh_x_sc_va;
    uint64_t gu_va;
    uint64_t r_out_va;
    uint64_t sh_gu_va;
    uint64_t sh_out_va;
    uint64_t final_h_va;
    uint64_t logits_va;
    uint64_t argmax_val_va;
    uint64_t argmax_idx_va;
    /* Global model dimensions & hyperparameters */
    uint32_t hidden_size;
    uint32_t hc_count;
    uint32_t hc_lowrank;
    uint32_t num_layers;
    uint32_t num_ple_layers;
    uint32_t ple_embed_dim;
    uint32_t ple_conv_kernel_size;
    uint32_t ple_dilation;
    uint32_t linear_num_key_heads;
    uint32_t linear_key_head_dim;
    uint32_t linear_num_value_heads;
    uint32_t linear_value_head_dim;
    uint32_t linear_conv_kernel_dim;
    uint32_t output_gate_type;
    uint32_t num_attention_heads;
    uint32_t num_key_value_heads;
    uint32_t head_dim;
    uint32_t rotary_dim;
    uint32_t indexer_n_heads;
    uint32_t indexer_head_dim;
    uint32_t indexer_compress_ratio;
    uint32_t indexer_budget;
    uint32_t max_sel_blocks;
    uint32_t max_seq_len;
    uint32_t block_size;
    uint32_t n_routed_experts;
    uint32_t top_k;
    uint32_t intermediate_size;
    uint32_t shared_expert_intermediate_size;
    uint32_t norm_topk_prob;
    uint32_t vocab_size;
    uint32_t max_active_seqs;
    uint32_t mega_ctas;
    uint32_t use_async_ple;
    float rms_eps;
    float rope_theta;
    float gdn_q_scale;
    float qsa_attn_scale;
    float qsa_idx_scale;
    float inv_hc;
    uint64_t profile_va;
    /* TP & HI2 v6/v6.1 configuration */
    uint64_t p2p_state_va;
    uint32_t is_v6;                    /* 0 = HI2 v5, 1 = HI2 v6/v6.1 */
    uint32_t tp_world;                 /* >= 1 */
    uint32_t tp_rank;                  /* 0 .. tp_world - 1 */
    uint32_t vocab_start;              /* global vocab row start for this rank */
    uint32_t global_vocab_size;        /* full vocab size */
    uint32_t global_intermediate_size; /* full MoE intermediate size (for W13 up-half row_off) */
    uint32_t gdn_q_row_off;            /* global row offset of GDN Q slice */
    uint32_t gdn_k_row_off;            /* global row offset of GDN K slice */
    uint32_t gdn_v_row_off;            /* global row offset of GDN V slice */
    uint32_t gdn_z_row_off;            /* global row offset of GDN Z slice */
    uint32_t qsa_q_row_off;            /* global row offset of QSA Q slice */
    uint32_t qsa_kv_row_off;           /* global row offset of QSA K/V slices */
    uint32_t moe_sh_row_off;           /* global row offset of MoE shared gate/up */
    uint32_t hc_r_local;               /* local HC low-rank rows when HC is TP-sharded */
    uint64_t hc_u_shard_va;            /* [max_m, hc_r_local] F16 scratch */
    uint64_t hc_out_shard_va;          /* [max_m, hc_h_local] F16 scratch */
    uint32_t hc_h_local;               /* local HC hidden cols when HC is TP-sharded */
    uint32_t hc_h_off;                 /* global HC hidden col offset */
};

struct Hix2Qwen4MegaLaunchArgs {
    uint64_t state_va;
};

#define HIX2_QWEN4_VERIFY_MAX_M            6u
#define HIX2_QWEN4_VERIFY_BANKS            8u
#define HIX2_QWEN4_VERIFY_MAX_UNIQ_EXPERTS 96u
#define HIX2_QWEN4_VERIFY_CMD_NONE         0u
#define HIX2_QWEN4_VERIFY_CMD_RUN          1u
#define HIX2_QWEN4_VERIFY_CMD_SHUTDOWN     2u
#define HIX2_QWEN4_VERIFY_CMD_RUN_ONCE     3u

#define HIX2_QWEN4_VPKT_SPARSE_BIT      (1u << 0)
#define HIX2_QWEN4_VPKT_FULL_LOGITS_BIT (1u << 1)
#define HIX2_QWEN4_VPKT_KV_INT8_BIT     (1u << 2)
#define HIX2_QWEN4_VPKT_PLE_BUF1_BIT    (1u << 3)

struct Hix2Qwen4VerifyStepPacket {
    /* Cacheline 0 (64 bytes): Host -> GPU command & inputs */
    uint64_t seq;
    uint32_t cmd;
    uint32_t m_tokens;          /* 1 .. HIX2_QWEN4_VERIFY_MAX_M */
    uint32_t slot_idx;
    uint32_t pos_start;
    uint32_t base_bank;         /* 0 .. num_banks - 1 */
    uint32_t flags;             /* HIX2_QWEN4_VPKT_* */
    float softcap;
    uint32_t num_banks;         /* optional override (0 => state->num_banks) */
    uint32_t tokens[HIX2_QWEN4_VERIFY_MAX_M];
    /* Cacheline 1 (64 bytes): GPU -> Host completion & outputs */
    uint64_t done_seq;
    uint64_t step_cycles;
    uint32_t status;
    uint32_t preds[HIX2_QWEN4_VERIFY_MAX_M];
    uint32_t pad_cl1[5];
};

struct Hix2Qwen4VerifyState {
    uint64_t step_pkt_va;
    uint64_t layers_va;
    uint64_t slot_layer_states_va[HIX2_QWEN4_VERIFY_BANKS];
    uint64_t barrier_ctr_va;
    uint64_t barrier_gen_va;
    /* Global weights */
    uint64_t embed_row_i8_va;
    uint64_t embed_row_scale_va;
    uint64_t final_hc_norm_va;
    uint64_t final_hc_down_va;
    uint64_t final_hc_up_va;
    uint64_t lm_head_descs_va;
    /* Async PLE double-buffered stage & KFD/host-pinned ready signals */
    uint64_t ple_stage_buf_vas[2];
    uint64_t ple_ready_sigs_va;
    uint64_t ple_e_stride_bytes;
    /* Scratch buffers (sized for M <= 6) */
    uint64_t x_va;
    uint64_t s_va;
    uint64_t s_hat_va;
    uint64_t hc_u_va;
    uint64_t hc_inj_va;
    uint64_t blk_in_va;
    uint64_t sub_out_va;
    uint64_t ple_e_va;
    uint64_t ple_key_va;
    uint64_t ple_val_va;
    uint64_t ple_gated_va;
    uint64_t ple_conv_in_va;
    uint64_t gdn_qkv_va;
    uint64_t gdn_z_va;
    uint64_t gdn_a_va;
    uint64_t gdn_b_va;
    uint64_t gdn_y_raw_va;
    uint64_t gdn_out_va;
    uint64_t qsa_q_gate_va;
    uint64_t qsa_k_va;
    uint64_t qsa_v_va;
    uint64_t qsa_q_va;
    uint64_t qsa_gate_va;
    uint64_t qsa_idx_qk_va;
    uint64_t qsa_idx_q_va;
    uint64_t qsa_scores_va;
    uint64_t qsa_sel_blocks_va;
    uint64_t qsa_sel_counts_va;
    uint64_t qsa_split_ml_va;
    uint64_t qsa_split_acc_va;
    uint64_t qsa_attn_out_va;
    uint64_t router_ids_va;
    uint64_t router_wts_va;
    uint64_t x_i8_va;
    uint64_t x_sc_va;
    uint64_t aux_x_i8_0_va;
    uint64_t aux_x_i8_1_va;
    uint64_t aux_x_sc_0_va;
    uint64_t aux_x_sc_1_va;
    uint64_t sh_x_i8_va;
    uint64_t sh_x_sc_va;
    uint64_t gu_va;
    uint64_t r_out_va;
    uint64_t sh_gu_va;
    uint64_t sh_out_va;
    uint64_t final_h_va;
    uint64_t verify_logits_va;
    uint64_t argmax_val_va;
    uint64_t argmax_idx_va;
    /* Dedicated workspace for MoE M=1..6 unique active expert deduplication */
    uint64_t moe_uniq_eids_va;
    uint64_t moe_uniq_masks_va;
    uint64_t moe_uniq_pairs_va;
    uint64_t moe_uniq_cnt_va;
    /* Global model dimensions & hyperparameters */
    uint32_t hidden_size;
    uint32_t hc_count;
    uint32_t hc_lowrank;
    uint32_t num_layers;
    uint32_t num_ple_layers;
    uint32_t ple_embed_dim;
    uint32_t ple_conv_kernel_size;
    uint32_t ple_dilation;
    uint32_t linear_num_key_heads;
    uint32_t linear_key_head_dim;
    uint32_t linear_num_value_heads;
    uint32_t linear_value_head_dim;
    uint32_t linear_conv_kernel_dim;
    uint32_t output_gate_type;
    uint32_t num_attention_heads;
    uint32_t num_key_value_heads;
    uint32_t head_dim;
    uint32_t rotary_dim;
    uint32_t indexer_n_heads;
    uint32_t indexer_head_dim;
    uint32_t indexer_compress_ratio;
    uint32_t indexer_budget;
    uint32_t max_sel_blocks;
    uint32_t max_seq_len;
    uint32_t qsa_score_stride;
    uint32_t block_size;
    uint32_t n_routed_experts;
    uint32_t top_k;
    uint32_t intermediate_size;
    uint32_t shared_expert_intermediate_size;
    uint32_t norm_topk_prob;
    uint32_t vocab_size;
    uint32_t max_active_seqs;
    uint32_t mega_ctas;
    uint32_t use_async_ple;
    float rms_eps;
    float rope_theta;
    float gdn_q_scale;
    float qsa_attn_scale;
    float qsa_idx_scale;
    float inv_hc;
    uint32_t num_banks;                /* active bank ring size (4 .. 8, 0 => 4) */
    /* TP & HI2 v6/v6.1 configuration */
    uint64_t p2p_state_va;
    uint32_t is_v6;                    /* 0 = HI2 v5, 1 = HI2 v6/v6.1 */
    uint32_t tp_world;                 /* >= 1 */
    uint32_t tp_rank;                  /* 0 .. tp_world - 1 */
    uint32_t vocab_start;              /* global vocab row start for this rank */
    uint32_t global_vocab_size;        /* full vocab size */
    uint32_t global_intermediate_size; /* full MoE intermediate size */
    uint32_t gdn_q_row_off;
    uint32_t gdn_k_row_off;
    uint32_t gdn_v_row_off;
    uint32_t gdn_z_row_off;
    uint32_t qsa_q_row_off;
    uint32_t qsa_kv_row_off;
    uint32_t moe_sh_row_off;
    uint32_t hc_r_local;
    uint64_t hc_u_shard_va;
    uint64_t hc_out_shard_va;
    uint32_t hc_h_local;
    uint32_t hc_h_off;
};

struct Hix2Qwen4VerifyLaunchArgs {
    uint64_t state_va;
};

struct Hix2Qwen4VerifySliceArgs {
    uint64_t state_va;
    uint32_t layer_idx;
    uint32_t flags; /* bit0: do_embed, bit1: do_lm_head, bit2: s_hat_ready */
};

struct Hix2Qwen4VerifyMoeLayerArgs {
    uint64_t state_va;
    uint64_t next_norm_va;
    uint32_t layer_idx;
    uint32_t m_tokens;
    uint32_t flags; /* bit 0: skip_hc_comb_norm, bit 1: pair_q (read from router_ids) */
    uint32_t pad;
};

struct Hix2Qwen4MoeSortParArgs {
    uint64_t router_ids_va;
    uint64_t sorted_ids_va;
    uint64_t cta_info_va;
    uint64_t num_ctas_va;
    uint64_t cta_hist_va;
    uint32_t m_tokens;
    uint32_t top_k;
    uint32_t expert_mod;
    uint32_t tile_bm;
    uint32_t num_ctas_sort;
    uint32_t pad;
};

struct Hix2Qwen4MoeSwigluFwhtArgs {
    uint64_t gu_va;
    uint64_t experts_desc_va;
    uint64_t router_ids_va;
    uint64_t out_i8_va;
    uint64_t out_sc_va;
    uint32_t pairs;
    uint32_t expert_mod;
    uint32_t k_cols;
    uint32_t row_off_gate;
    uint32_t row_off_up;
    uint32_t col_off;
    uint32_t rot_out;
    uint32_t pad;
};

struct Hix2Qwen4MoeSwigluFwhtV6Args {
    uint64_t gu_va;
    uint64_t w13_descs_va;
    uint64_t w2_descs_va;
    uint64_t router_ids_va;
    uint64_t out_i8_va;
    uint64_t out_sc_va;
    uint32_t pairs;
    uint32_t expert_mod;
    uint32_t k_cols;
    uint32_t row_off_gate;
    uint32_t row_off_up;
    uint32_t col_off;
    uint32_t rot_in;
    uint32_t rot_out;
    uint32_t col_seed;
    uint32_t row_seed;
    uint32_t flags;
    uint32_t pad;
    uint64_t sorted_ids_va;
    uint64_t num_ctas_va;
};

struct Hix2Qwen4MtpGemmaNormArgs {
    uint64_t x_va;
    uint64_t weight_va;
    uint64_t out_va;
    uint32_t m_tokens;
    uint32_t dim;
    float eps;
    uint32_t pad;
};

struct Hix2Qwen4MtpBroadcastAddArgs {
    uint64_t hidden_proj_va;
    uint64_t embed_proj_va;
    uint64_t out_va;
    uint32_t m_tokens;
    uint32_t hidden_size;
    uint32_t hc_count;
    uint32_t pad;
};

struct Hix2Qwen4MtpSwigluArgs {
    uint64_t gate_va;
    uint64_t up_va;
    uint64_t out_va;
    uint32_t n_elems;
    uint32_t pad;
};

struct Hix2Qwen4MtpMoeGateUpArgs {
    uint64_t x_va;
    uint64_t w13_va;
    uint64_t router_ids_va;
    uint64_t out_va;
    uint32_t m_tokens;
    uint32_t top_k;
    uint32_t hidden_size;
    uint32_t inter_size;
};

struct Hix2Qwen4MtpMoeDownArgs {
    uint64_t x_va;
    uint64_t w2_va;
    uint64_t router_ids_va;
    uint64_t out_va;
    uint32_t m_tokens;
    uint32_t top_k;
    uint32_t hidden_size;
    uint32_t inter_size;
};

struct Hix2Qwen4MtpDenseW8Args {
    uint64_t x_va;
    uint64_t w_u8_va;
    uint64_t w_scale_va;
    uint64_t out_va;
    uint32_t m_tokens;
    uint32_t n_rows;
    uint32_t k_cols;
    uint32_t pad;
};

struct Hix2Qwen4MtpMoeGateUpW8Args {
    uint64_t x_va;
    uint64_t w13_u8_va;
    uint64_t w13_scale_va;
    uint64_t router_ids_va;
    uint64_t out_va;
    uint32_t m_tokens;
    uint32_t top_k;
    uint32_t hidden_size;
    uint32_t inter_size;
};

struct Hix2Qwen4MtpMoeDownW8Args {
    uint64_t x_va;
    uint64_t w2_u8_va;
    uint64_t w2_scale_va;
    uint64_t router_ids_va;
    uint64_t out_va;
    uint32_t m_tokens;
    uint32_t top_k;
    uint32_t hidden_size;
    uint32_t inter_size;
};

struct Hix2Qwen4MtpQ4LmArgmaxArgs {
    uint64_t x_va;
    uint64_t w_q4_va;
    uint64_t w_scale_va;
    uint64_t part_val_va;
    uint64_t part_idx_va;
    uint32_t vocab_local;
    uint32_t hidden_size;
    uint32_t col_off;
    uint32_t seed;
    uint32_t rot_in;
    uint32_t pad;
};

struct Hix2Qwen4MtpEmbedGemmaNormArgs {
    uint64_t tok_ids_va;
    uint64_t row_i8_va;
    uint64_t row_scale_va;
    uint64_t norm_w_va;
    uint64_t out_va;
    uint32_t m_tokens;
    uint32_t hidden_size;
    uint32_t vocab_size;
    float eps;
};

struct Hix2Qwen4MtpDenseGateUpSwigluW8Args {
    uint64_t x_va;
    uint64_t w_gate_u8_va;
    uint64_t w_gate_scale_va;
    uint64_t w_up_u8_va;
    uint64_t w_up_scale_va;
    uint64_t out_va;
    uint32_t m_tokens;
    uint32_t n_rows;
    uint32_t k_cols;
    uint32_t pad;
};

struct Hix2Qwen4MtpMegaState {
    uint64_t barrier_ctr_va;
    uint64_t barrier_gen_va;
    uint64_t p2p_state_va;
    uint64_t embed_row_i8_va;
    uint64_t embed_row_scale_va;
    uint64_t pre_fc_norm_emb_va;
    uint64_t pre_fc_norm_hid_va;
    uint64_t fc_emb_u8_va;
    uint64_t fc_emb_sc_va;
    uint64_t fc_hid_u8_va;
    uint64_t fc_hid_sc_va;
    uint64_t attn_hc_norm_va;
    uint64_t attn_hc_down_va;
    uint64_t attn_hc_up_va;
    uint64_t attn_hc_inj_va;
    uint64_t q_u8_va;
    uint64_t q_sc_va;
    uint64_t k_u8_va;
    uint64_t k_sc_va;
    uint64_t v_u8_va;
    uint64_t v_sc_va;
    uint64_t o_u8_va;
    uint64_t o_sc_va;
    uint64_t q_norm_va;
    uint64_t k_norm_va;
    uint64_t idx_qk_u8_va;
    uint64_t idx_qk_sc_va;
    uint64_t idx_q_ln_va;
    uint64_t idx_k_ln_va;
    uint64_t mlp_hc_norm_va;
    uint64_t mlp_hc_down_va;
    uint64_t mlp_hc_up_va;
    uint64_t mlp_hc_inj_va;
    uint64_t moe_gate_va;
    uint64_t sh_gate_w_va;
    uint64_t sh_gate_u8_va;
    uint64_t sh_gate_sc_va;
    uint64_t sh_up_u8_va;
    uint64_t sh_up_sc_va;
    uint64_t sh_down_u8_va;
    uint64_t sh_down_sc_va;
    uint64_t exp_w13_u8_va;
    uint64_t exp_w13_sc_va;
    uint64_t exp_w2_u8_va;
    uint64_t exp_w2_sc_va;
    uint64_t final_hc_norm_va;
    uint64_t final_hc_down_va;
    uint64_t final_hc_up_va;
    uint64_t lm_q4_w_va;
    uint64_t lm_q4_sc_va;
    uint64_t s_va;
    uint64_t s_hat_va;
    uint64_t hc_u_va;
    uint64_t hc_inj_va;
    uint64_t blk_in_va;
    uint64_t sub_out_va;
    uint64_t final_h_va;
    uint64_t norm_emb_va;
    uint64_t norm_hid_va;
    uint64_t qsa_q_gate_va;
    uint64_t qsa_k_va;
    uint64_t qsa_v_va;
    uint64_t qsa_idx_qk_va;
    uint64_t qsa_idx_q_va;
    uint64_t qsa_q_va;
    uint64_t qsa_gate_va;
    uint64_t qsa_attn_out_va;
    uint64_t qsa_scores_va;
    uint64_t qsa_sel_blocks_va;
    uint64_t qsa_sel_counts_va;
    uint64_t qsa_split_ml_va;
    uint64_t qsa_split_acc_va;
    uint64_t kv_pool_va;
    uint64_t rids_va;
    uint64_t rwts_va;
    uint64_t sh_gu_va;
    uint64_t sh_out_va;
    uint64_t gu_va;
    uint64_t tok_ids_va;
    uint64_t q4_part_val_va;
    uint64_t q4_part_idx_va;
    uint64_t out_tok_host_va;
    uint32_t hidden_size;
    uint32_t hc_count;
    uint32_t hc_lowrank;
    uint32_t head_dim;
    uint32_t rotary_dim;
    uint32_t num_q_heads;
    uint32_t num_kv_heads;
    uint32_t idx_n_heads;
    uint32_t idx_head_dim;
    uint32_t idx_compress_ratio;
    uint32_t n_routed_experts;
    uint32_t top_k;
    uint32_t inter_local;
    uint32_t sh_inter_local;
    uint32_t vocab_size;
    uint32_t vocab_local;
    uint32_t vocab_start;
    uint32_t q4_col_off;
    uint32_t q4_rot_in;
    uint32_t block_size;
    uint32_t kv_mode;
    uint32_t norm_topk_prob;
    uint32_t mega_ctas;
    uint32_t rank;
    float rms_eps;
    float rope_theta;
    float inv_hc;
    float qsa_attn_scale;
    float qsa_idx_scale;
    uint32_t pad;
};

struct Hix2Qwen4MtpMegaStepArgs {
    uint64_t state_va;
    uint64_t last_s_slot_va;
    uint64_t kv_bt_va;
    uint64_t idx_k_ring_va;
    uint64_t idx_ring_save_va;
    uint64_t idx_k_comp_va;
    uint32_t d0;
    uint32_t pos_start;
    uint32_t n_steps;
    uint32_t eff_budget;
    uint32_t max_sel_blocks;
    uint32_t pad;
};

struct Hix2Qwen4PleConvAddBankedArgs {
    uint64_t h_io_va;
    uint64_t gated_va;
    uint64_t conv_in_va;
    uint64_t conv_w_va;
    uint64_t conv_state_bank_vas[8];
    uint32_t m_tokens;
    uint32_t total_dim;
    uint32_t kernel_size;
    uint32_t dilation;
    uint32_t base_bank;
    uint32_t num_banks;
};

struct Hix2Qwen4GdnConvSiluBankedArgs {
    uint64_t qkv_io_va;
    uint64_t conv_w_va;
    uint64_t conv_state_bank_vas[8];
    uint32_t m_tokens;
    uint32_t channels;
    uint32_t kernel_size;
    uint32_t base_bank;
    uint32_t num_banks;
    uint32_t pad;
};

struct Hix2Qwen4GdnRecNormGateFwhtBankedArgs {
    uint64_t qkv_va;
    uint64_t a_va;
    uint64_t b_va;
    uint64_t a_log_va;
    uint64_t dt_bias_va;
    uint64_t y_raw_va;
    uint64_t z_va;
    uint64_t norm_w_va;
    uint64_t inv_col_scale_va;
    uint64_t out_i8_va;
    uint64_t out_sc_va;
    uint64_t arrive_ctr_va;
    uint64_t state_bank_vas[8];
    uint32_t m_tokens;
    uint32_t base_bank;
    uint32_t num_banks;
    uint32_t num_k_heads;
    uint32_t num_v_heads;
    uint32_t head_dim;
    uint32_t output_gate_type;
    uint32_t col_off;
    uint32_t seed;
    float eps;
    float q_scale;
    uint32_t pad;
};

struct Hix2Qwen4GdnRecurrenceBankedArgs {
    uint64_t qkv_va;
    uint64_t a_va;
    uint64_t b_va;
    uint64_t a_log_va;
    uint64_t dt_bias_va;
    uint64_t y_raw_va;
    uint64_t state_bank_vas[8];
    uint32_t m_tokens;
    uint32_t base_bank;
    uint32_t num_banks;
    uint32_t num_k_heads;
    uint32_t num_v_heads;
    uint32_t head_dim;
    float eps;
    float q_scale;
};

struct Hix2Qwen4QsaIdxRingCommitBankedArgs {
    uint64_t qk_idx_va;
    uint64_t ring_vas[8];
    uint32_t m_tokens;
    uint32_t pos_start;
    uint32_t idx_n_heads;
    uint32_t idx_head_dim;
    uint32_t compress_ratio;
    uint32_t base_bank;
    uint32_t num_banks;
    uint32_t pad;
};

struct Hix2Qwen4MoeGroupSmallMArgs {
    uint64_t router_ids_va;
    uint64_t groups_va;
    uint64_t num_uniq_va;
    uint32_t pairs;
    uint32_t top_k;
    uint32_t expert_mod;
    uint32_t pad;
};

struct Hix2Dflash2HcMeanArgs {
    uint64_t s_va;
    uint64_t out_va;
    uint32_t m_tokens;
    uint32_t hidden_size;
    uint32_t hc_count;
    uint32_t num_aux;
    uint32_t aux_slot;
    uint32_t pad;
};

struct Hix2Dflash2EmbedRmsNormArgs {
    uint64_t embed_va;
    uint64_t norm_w_va;
    uint64_t resid_f32_va;
    uint64_t out_f16_va;
    uint32_t m_tokens;
    uint32_t hidden_size;
    float eps;
    float scale;
};

struct Hix2Dflash2RmsNormArgs {
    uint64_t x_va;
    uint64_t norm_w_va;
    uint64_t out_f16_va;
    uint32_t m_tokens;
    uint32_t hidden_size;
    uint32_t x_is_f32;
    float eps;
};

struct Hix2Dflash2AddRmsNormArgs {
    uint64_t delta_f32_va;
    uint64_t resid_f32_va;
    uint64_t norm_w_va;
    uint64_t out_f16_va;
    uint32_t m_tokens;
    uint32_t hidden_size;
    float eps;
    uint32_t pad;
};

struct Hix2Dflash2W8GemmArgs {
    uint64_t x_va;
    uint64_t w_u8_va;
    uint64_t w_scale_va;
    uint64_t out_va;
    uint32_t m_tokens;
    uint32_t n_rows;
    uint32_t k_cols;
    uint32_t ldx;
    uint32_t ldo;
    uint32_t out_is_f32;
};

struct Hix2Dflash2F16GemmArgs {
    uint64_t x_va;
    uint64_t w_va;
    uint64_t out_va;
    uint32_t m_tokens;
    uint32_t n_rows;
    uint32_t k_cols;
    uint32_t ldx;
    uint32_t ldo;
    uint32_t out_is_f32;
    uint32_t pad;
};

struct Hix2Dflash2GroupedConvArgs {
    uint64_t x_va;
    uint64_t delta_va;
    uint64_t base_va;
    uint64_t out_va;
    uint32_t m_tokens;
    uint32_t hidden_size;
    uint32_t block_size;
    uint32_t group_size;
    uint32_t delta_stride;
    uint32_t delta_side_off;
    uint32_t out_is_f32;
    uint32_t pad;
};

struct Hix2Dflash2CtxKvPrepArgs {
    uint64_t k_in_va;
    uint64_t v_in_va;
    uint64_t k_norm_w_va;
    uint64_t kv_pool_va;
    uint64_t block_table_va;
    uint32_t m_tokens;
    uint32_t pos_start;
    uint32_t num_kv_heads;
    uint32_t head_dim;
    uint32_t block_size;
    uint32_t window_size;
    float rope_theta;
    float eps;
};

struct Hix2Dflash2QkPrepArgs {
    uint64_t q_in_va;
    uint64_t k_in_va;
    uint64_t v_in_va;
    uint64_t q_norm_w_va;
    uint64_t k_norm_w_va;
    uint64_t q_out_va;
    uint64_t kv_pool_va;
    uint64_t block_table_va;
    uint32_t m_tokens;
    uint32_t pos_start;
    uint32_t num_q_heads;
    uint32_t num_kv_heads;
    uint32_t head_dim;
    uint32_t block_size;
    uint32_t window_size;
    float rope_theta;
    float eps;
    uint32_t pad;
};

struct Hix2Dflash2AttnArgs {
    uint64_t q_va;
    uint64_t kv_pool_va;
    uint64_t block_table_va;
    uint64_t out_va;
    uint32_t m_tokens;
    uint32_t pos_start;
    uint32_t num_q_heads;
    uint32_t num_kv_heads;
    uint32_t head_dim;
    uint32_t block_size;
    uint32_t window_size;
    uint32_t is_causal;
    float attn_scale;
    uint32_t pad;
};

struct Hix2Dflash2SwigluArgs {
    uint64_t gate_va;
    uint64_t up_va;
    uint64_t out_va;
    uint32_t n_elems;
    uint32_t pad;
};

struct Hix2Dflash2TopkArgs {
    uint64_t logits_va;
    uint64_t part_val_va;
    uint64_t part_idx_va;
    uint64_t out_ids_va;
    uint64_t out_vals_va;
    uint32_t vocab_size;
    uint32_t num_steps;
    uint32_t num_parts;
    uint32_t top_k;
    float output_multiplier;
    float softcap;
};

struct Hix2Dflash2ScoreEdgesArgs {
    uint64_t pred_cb_va;
    uint64_t pred_scale_va;
    uint64_t succ_cb_va;
    uint64_t succ_scale_va;
    uint64_t cand_ids_va;
    uint64_t unary_va;
    uint64_t hidden_va;
    uint64_t out_scores_va;
    uint32_t vocab_size;
    uint32_t num_steps;
    uint32_t top_k;
    uint32_t rank;
    uint32_t anchor_tok;
    uint32_t pad;
};

struct Hix2Dflash2SelectorWalkArgs {
    uint64_t scores_va;
    uint64_t cand_ids_va;
    uint64_t out_tokens_va;
    uint64_t out_realized_va;
    uint32_t num_steps;
    uint32_t top_k;
    uint32_t pad0;
    uint32_t pad1;
};

#ifdef __cplusplus
}

static_assert(sizeof(struct Hix2Qwen4VitGemmArgs) == 64, "Hix2Qwen4VitGemmArgs size");
static_assert(sizeof(struct Hix2Qwen4VitPosAddArgs) == 48, "Hix2Qwen4VitPosAddArgs size");
static_assert(sizeof(struct Hix2Qwen4VitQkvRopeArgs) == 40, "Hix2Qwen4VitQkvRopeArgs size");
static_assert(sizeof(struct Hix2Qwen4VitAttnArgs) == 48, "Hix2Qwen4VitAttnArgs size");
static_assert(sizeof(struct Hix2Qwen4EmbedInjectArgs) == 32, "Hix2Qwen4EmbedInjectArgs size");
static_assert(sizeof(struct Hix2Qwen4HcExpandArgs) == 32, "Hix2Qwen4HcExpandArgs size");
static_assert(sizeof(struct Hix2Qwen4HcNormArgs) == 40, "Hix2Qwen4HcNormArgs size");
static_assert(sizeof(struct Hix2Qwen4HcSiluDivArgs) == 24, "Hix2Qwen4HcSiluDivArgs size");
static_assert(sizeof(struct Hix2Qwen4HcGateMixArgs) == 40, "Hix2Qwen4HcGateMixArgs size");
static_assert(sizeof(struct Hix2Qwen4HcCombineArgs) == 40, "Hix2Qwen4HcCombineArgs size");
static_assert(sizeof(struct Hix2Qwen4PleGateArgs) == 80, "Hix2Qwen4PleGateArgs size");
static_assert(sizeof(struct Hix2Qwen4PleConvAddArgs) == 64, "Hix2Qwen4PleConvAddArgs size");
static_assert(sizeof(struct Hix2Qwen4PleKvProjArgs) == 56, "Hix2Qwen4PleKvProjArgs size");
static_assert(sizeof(struct Hix2Qwen4GdnConvSiluArgs) == 40, "Hix2Qwen4GdnConvSiluArgs size");
static_assert(sizeof(struct Hix2Qwen4GdnStepArgs) == 104, "Hix2Qwen4GdnStepArgs size");
static_assert(sizeof(struct Hix2Qwen4QsaPrepArgs) == 152, "Hix2Qwen4QsaPrepArgs size");
static_assert(sizeof(struct Hix2Qwen4QsaIdxPrepArgs) == 96, "Hix2Qwen4QsaIdxPrepArgs size");
static_assert(sizeof(struct Hix2Qwen4QsaIdxTopkArgs) == 72, "Hix2Qwen4QsaIdxTopkArgs size");
static_assert(sizeof(struct Hix2Qwen4QsaAttnArgs) == 112, "Hix2Qwen4QsaAttnArgs size");
static_assert(sizeof(struct Hix2Qwen4RouterTopk8Args) == 56, "Hix2Qwen4RouterTopk8Args size");
static_assert(sizeof(struct Hix2Qwen4MoeCombineArgs) == 64, "Hix2Qwen4MoeCombineArgs size");
static_assert(sizeof(struct Hix2Qwen4MoeCombineEpArgs) == 80, "Hix2Qwen4MoeCombineEpArgs size");
static_assert(sizeof(struct Hix2Qwen4MoeUnrotCombineEpArgs) == 88, "Hix2Qwen4MoeUnrotCombineEpArgs size");
static_assert(sizeof(struct Hix2Qwen4EmbedInt8Args) == 48, "Hix2Qwen4EmbedInt8Args size");
static_assert(sizeof(struct Hix2Qwen4HcDownSiluInjArgs) == 64, "Hix2Qwen4HcDownSiluInjArgs size");
static_assert(sizeof(struct Hix2Qwen4HcDownSiluInjI8Args) == 80, "Hix2Qwen4HcDownSiluInjI8Args size");
static_assert(sizeof(struct Hix2Qwen4HcUpGateMixArgs) == 56, "Hix2Qwen4HcUpGateMixArgs size");
static_assert(sizeof(struct Hix2Qwen4HcQuantRowsI8Args) == 32, "Hix2Qwen4HcQuantRowsI8Args size");
static_assert(sizeof(struct Hix2Qwen4HcUpGateMixI8Args) == 80, "Hix2Qwen4HcUpGateMixI8Args size");
static_assert(sizeof(struct Hix2Qwen4MoeHcCombineArgs) == 80, "Hix2Qwen4MoeHcCombineArgs size");
static_assert(sizeof(struct Hix2Qwen4GdnRecurrenceArgs) == 88, "Hix2Qwen4GdnRecurrenceArgs size");
static_assert(sizeof(struct Hix2Qwen4GdnNormGateArgs) == 56, "Hix2Qwen4GdnNormGateArgs size");
static_assert(sizeof(struct Hix2Qwen4GdnNormGateFwhtArgs) == 80, "Hix2Qwen4GdnNormGateFwhtArgs size");
static_assert(sizeof(struct Hix2Qwen4GdnRecurrenceBatchedArgs) == 144, "Hix2Qwen4GdnRecurrenceBatchedArgs size");
static_assert(sizeof(struct Hix2Qwen4GdnRecNormGateFwhtArgs) == 200, "Hix2Qwen4GdnRecNormGateFwhtArgs size");
static_assert(sizeof(struct Hix2Qwen4QsaAttnSplitArgs) == 120, "Hix2Qwen4QsaAttnSplitArgs size");
static_assert(sizeof(struct Hix2Qwen4QsaAttnReduceArgs) == 48, "Hix2Qwen4QsaAttnReduceArgs size");
static_assert(sizeof(struct Hix2Qwen4QsaTailWarmupArgs) == 56, "Hix2Qwen4QsaTailWarmupArgs size");
static_assert(sizeof(struct Hix2Qwen4QsaMissPlanArgs) == 104, "Hix2Qwen4QsaMissPlanArgs size");
static_assert(sizeof(struct Hix2Qwen4QsaKvResolveItem) == 40, "Hix2Qwen4QsaKvResolveItem size");
static_assert(sizeof(struct Hix2Qwen4QsaKvResolveArgs) == 80, "Hix2Qwen4QsaKvResolveArgs size");
static_assert(sizeof(struct Hix2Qwen4QsaKvCopyMissesArgs) == 56, "Hix2Qwen4QsaKvCopyMissesArgs size");
static_assert(sizeof(struct Hix2Qwen4QsaKvStageCopyArgs) == 32, "Hix2Qwen4QsaKvStageCopyArgs size");
static_assert(sizeof(struct Hix2Qwen4QsaKvResetRingArgs) == 40, "Hix2Qwen4QsaKvResetRingArgs size");
static_assert(sizeof(struct Hix2Qwen4MegaLayerDesc) == 472, "Hix2Qwen4MegaLayerDesc size");
static_assert(sizeof(struct Hix2Qwen4MegaSlotLayerState) == 48, "Hix2Qwen4MegaSlotLayerState size");
static_assert(sizeof(struct Hix2Qwen4StepPacket) == 128, "Hix2Qwen4StepPacket size");
static_assert(__builtin_offsetof(struct Hix2Qwen4StepPacket, complete_seq) == 64, "Hix2Qwen4StepPacket cacheline split");
static_assert(sizeof(struct Hix2Qwen4MegaState) == 768, "Hix2Qwen4MegaState size");
static_assert(sizeof(struct Hix2Qwen4MegaLaunchArgs) == 8, "Hix2Qwen4MegaLaunchArgs size");
static_assert(sizeof(struct Hix2Qwen4VerifyStepPacket) == 128, "Hix2Qwen4VerifyStepPacket size");
static_assert(__builtin_offsetof(struct Hix2Qwen4VerifyStepPacket, done_seq) == 64, "Hix2Qwen4VerifyStepPacket cacheline split");
static_assert(sizeof(struct Hix2Qwen4VerifyState) == 856, "Hix2Qwen4VerifyState size");
static_assert(sizeof(struct Hix2Qwen4VerifyLaunchArgs) == 8, "Hix2Qwen4VerifyLaunchArgs size");
static_assert(sizeof(struct Hix2Qwen4VerifySliceArgs) == 16, "Hix2Qwen4VerifySliceArgs size");
static_assert(sizeof(struct Hix2Qwen4VerifyMoeLayerArgs) == 32, "Hix2Qwen4VerifyMoeLayerArgs size");
static_assert(sizeof(struct Hix2Qwen4HcCombineNormArgs) == 64, "Hix2Qwen4HcCombineNormArgs size");
static_assert(sizeof(struct Hix2Qwen4HcCombineNormQuantInjArgs) == 96, "Hix2Qwen4HcCombineNormQuantInjArgs size");
static_assert(sizeof(struct Hix2Qwen4MoeHcCombineNormArgs) == 96, "Hix2Qwen4MoeHcCombineNormArgs size");
static_assert(sizeof(struct Hix2Qwen4RouterLogitsArgs) == 40, "Hix2Qwen4RouterLogitsArgs size");
static_assert(sizeof(struct Hix2Qwen4RouterSelectArgs) == 48, "Hix2Qwen4RouterSelectArgs size");
static_assert(sizeof(struct Hix2Qwen4GdnConvSilu2dArgs) == 48, "Hix2Qwen4GdnConvSilu2dArgs size");
static_assert(sizeof(struct Hix2Qwen4GdnConvStateCommitArgs) == 32, "Hix2Qwen4GdnConvStateCommitArgs size");
static_assert(sizeof(struct Hix2Qwen4GdnChunkPrepArgs) == 112, "Hix2Qwen4GdnChunkPrepArgs size");
static_assert(sizeof(struct Hix2Qwen4GdnChunkScanArgs) == 80, "Hix2Qwen4GdnChunkScanArgs size");
static_assert(sizeof(struct Hix2Qwen4MoeSortParArgs) == 64, "Hix2Qwen4MoeSortParArgs size");
static_assert(sizeof(struct Hix2Qwen4MoeSwigluFwhtArgs) == 72, "Hix2Qwen4MoeSwigluFwhtArgs size");
static_assert(sizeof(struct Hix2Qwen4MoeSwigluFwhtV6Args) == 112, "Hix2Qwen4MoeSwigluFwhtV6Args size");
static_assert(sizeof(struct Hix2Qwen4MtpGemmaNormArgs) == 40, "Hix2Qwen4MtpGemmaNormArgs size");
static_assert(sizeof(struct Hix2Qwen4MtpBroadcastAddArgs) == 40, "Hix2Qwen4MtpBroadcastAddArgs size");
static_assert(sizeof(struct Hix2Qwen4MtpSwigluArgs) == 32, "Hix2Qwen4MtpSwigluArgs size");
static_assert(sizeof(struct Hix2Qwen4MtpMoeGateUpArgs) == 48, "Hix2Qwen4MtpMoeGateUpArgs size");
static_assert(sizeof(struct Hix2Qwen4MtpMoeDownArgs) == 48, "Hix2Qwen4MtpMoeDownArgs size");
static_assert(sizeof(struct Hix2Qwen4MtpDenseW8Args) == 48, "Hix2Qwen4MtpDenseW8Args size");
static_assert(sizeof(struct Hix2Qwen4MtpMoeGateUpW8Args) == 56, "Hix2Qwen4MtpMoeGateUpW8Args size");
static_assert(sizeof(struct Hix2Qwen4MtpMoeDownW8Args) == 56, "Hix2Qwen4MtpMoeDownW8Args size");
static_assert(sizeof(struct Hix2Qwen4MtpQ4LmArgmaxArgs) == 64, "Hix2Qwen4MtpQ4LmArgmaxArgs size");
static_assert(sizeof(struct Hix2Qwen4MtpEmbedGemmaNormArgs) == 56, "Hix2Qwen4MtpEmbedGemmaNormArgs size");
static_assert(sizeof(struct Hix2Qwen4MtpDenseGateUpSwigluW8Args) == 64, "Hix2Qwen4MtpDenseGateUpSwigluW8Args size");
static_assert(sizeof(struct Hix2Qwen4MtpMegaState) == 776, "Hix2Qwen4MtpMegaState size");
static_assert(sizeof(struct Hix2Qwen4MtpMegaStepArgs) == 72, "Hix2Qwen4MtpMegaStepArgs size");
static_assert(sizeof(struct Hix2Qwen4PleConvAddBankedArgs) == 120, "Hix2Qwen4PleConvAddBankedArgs size");
static_assert(sizeof(struct Hix2Qwen4GdnConvSiluBankedArgs) == 104, "Hix2Qwen4GdnConvSiluBankedArgs size");
static_assert(sizeof(struct Hix2Qwen4GdnRecNormGateFwhtBankedArgs) == 208, "Hix2Qwen4GdnRecNormGateFwhtBankedArgs size");
static_assert(sizeof(struct Hix2Qwen4GdnRecurrenceBankedArgs) == 144, "Hix2Qwen4GdnRecurrenceBankedArgs size");
static_assert(sizeof(struct Hix2Qwen4QsaIdxRingCommitBankedArgs) == 104, "Hix2Qwen4QsaIdxRingCommitBankedArgs size");
static_assert(sizeof(struct Hix2Qwen4MoeGroupSmallMArgs) == 40, "Hix2Qwen4MoeGroupSmallMArgs size");
static_assert(sizeof(struct Hix2Dflash2HcMeanArgs) == 40, "Hix2Dflash2HcMeanArgs size");
static_assert(sizeof(struct Hix2Dflash2EmbedRmsNormArgs) == 48, "Hix2Dflash2EmbedRmsNormArgs size");
static_assert(sizeof(struct Hix2Dflash2RmsNormArgs) == 40, "Hix2Dflash2RmsNormArgs size");
static_assert(sizeof(struct Hix2Dflash2AddRmsNormArgs) == 48, "Hix2Dflash2AddRmsNormArgs size");
static_assert(sizeof(struct Hix2Dflash2W8GemmArgs) == 56, "Hix2Dflash2W8GemmArgs size");
static_assert(sizeof(struct Hix2Dflash2F16GemmArgs) == 56, "Hix2Dflash2F16GemmArgs size");
static_assert(sizeof(struct Hix2Dflash2GroupedConvArgs) == 64, "Hix2Dflash2GroupedConvArgs size");
static_assert(sizeof(struct Hix2Dflash2CtxKvPrepArgs) == 72, "Hix2Dflash2CtxKvPrepArgs size");
static_assert(sizeof(struct Hix2Dflash2QkPrepArgs) == 104, "Hix2Dflash2QkPrepArgs size");
static_assert(sizeof(struct Hix2Dflash2AttnArgs) == 72, "Hix2Dflash2AttnArgs size");
static_assert(sizeof(struct Hix2Dflash2SwigluArgs) == 32, "Hix2Dflash2SwigluArgs size");
static_assert(sizeof(struct Hix2Dflash2TopkArgs) == 64, "Hix2Dflash2TopkArgs size");
static_assert(sizeof(struct Hix2Dflash2ScoreEdgesArgs) == 88, "Hix2Dflash2ScoreEdgesArgs size");
static_assert(sizeof(struct Hix2Dflash2SelectorWalkArgs) == 48, "Hix2Dflash2SelectorWalkArgs size");
#endif

#endif /* HIX2_QWEN4_ABI_H */
