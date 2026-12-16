#ifndef HIX2_INKLING2_ABI_H
#define HIX2_INKLING2_ABI_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

struct Hix2AttnResArgs {
    uint64_t block_states_va;
    uint64_t partial_va;
    uint64_t query_va;
    uint64_t norm_w_va;
    uint64_t out_f32_va;
    uint64_t out_f16_va;
    uint32_t m_tokens;
    uint32_t n_blocks;
    uint32_t num_queries;
    uint32_t hidden_size;
    float eps;
    uint32_t pad;
};

struct Hix2MsgGateDownArgs {
    uint64_t hidden_va;
    uint64_t msg_va;
    uint64_t w_down_va;
    uint64_t g_low_va;
    uint32_t m_tokens;
    uint32_t hidden_size;
    uint32_t gate_rank;
    float eps;
};

struct Hix2MsgGateMixArgs {
    uint64_t hidden_va;
    uint64_t msg_va;
    uint64_t g_low_va;
    uint64_t w_forget_va;
    uint64_t w_msg_va;
    uint64_t out_f32_va;
    uint32_t m_tokens;
    uint32_t hidden_size;
    uint32_t gate_rank;
    uint32_t pad;
};

struct Hix2SconvArgs {
    uint64_t x_va;
    uint64_t state_va;
    uint64_t weight_va;
    uint64_t dyn_w_va;
    uint64_t out_f32_va;
    uint32_t m_tokens;
    uint32_t channels;
    uint32_t num_heads;
    uint32_t is_dynamic;
    uint32_t x_is_f16;
    uint32_t seq_pos;
};

struct Hix2KvPrepArgs {
    uint64_t k_raw_va;
    uint64_t v_raw_va;
    uint64_t k_state_va;
    uint64_t v_state_va;
    uint64_t k_w_va;
    uint64_t v_w_va;
    uint64_t dyn_k_va;
    uint64_t dyn_v_va;
    uint64_t kv_cache_va;
    uint32_t m_tokens;
    uint32_t num_kv_heads;
    uint32_t head_dim;
    uint32_t is_dynamic;
    uint32_t seq_pos;
    float qk_clip;
    float rms_eps;
    uint32_t pad;
};

struct Hix2RelAttnArgs {
    uint64_t q_raw_va;
    uint64_t q_scale_va;
    uint64_t rel_raw_va;
    uint64_t rel_scale_va;
    uint64_t rel_proj_t_va;
    uint64_t sinks_va;
    uint64_t gate_raw_va;
    uint64_t kv_cache_va;
    uint64_t out_va;
    uint32_t m_tokens;
    uint32_t seq_pos;
    uint32_t num_heads;
    uint32_t num_kv_heads;
    uint32_t head_dim;
    uint32_t d_rel;
    uint32_t rel_extent;
    uint32_t window;
    float qk_clip;
    float rel_clip;
    float log_alpha;
    float log_n_floor;
};

struct Hix2RouterTopK8Args {
    uint64_t x_va;
    uint64_t w_router_va;
    uint64_t bias_va;
    uint64_t out_ids_va;
    uint64_t out_weights_va;
    uint32_t m_tokens;
    uint32_t hidden_size;
    uint32_t num_experts;
    uint32_t top_k;
    float route_scale;
    uint32_t pad;
};

struct Hix2SwiGluArgs {
    uint64_t gate_up_va;
    uint64_t out_va;
    uint32_t n_rows;
    uint32_t inter_size;
    float gate_cap;
    float up_cap;
};

/* ---- Phase 2: Paged KV (FP16 + INT8 per-32), Split-KV Attention, Persistent Decode Megakernel ---- */

#define HIX2_KV_BLOCK_SIZE      16u
#define HIX2_SPLIT_KV           256u
#define HIX2_KV_MODE_FP16       0u
#define HIX2_KV_MODE_INT8_PER32 1u
#define HIX2_KV_INT8_HEAD_BYTES 144u
#define HIX2_NUM_VISITS         48u
#define HIX2_NUM_LAYERS         24u
#define HIX2_MEGA_CTAS          72u
#define HIX2_MEGA_MAX_CTAS      256u
#define HIX2_STEP_CMD_NONE      0u
#define HIX2_STEP_CMD_DECODE    1u
#define HIX2_STEP_CMD_SHUTDOWN  2u
#define HIX2_STEP_STATUS_OK     0u
#define HIX2_STEP_STATUS_ABORT  1u
#define HIX2_TAP_NONE           0xFFFFFFFFu

struct Hix2KvPrepPagedArgs {
    uint64_t k_raw_va;
    uint64_t v_raw_va;
    uint64_t k_state_va;
    uint64_t v_state_va;
    uint64_t k_w_va;
    uint64_t v_w_va;
    uint64_t dyn_k_va;
    uint64_t dyn_v_va;
    uint64_t kv_pool_va;
    uint64_t block_table_va;
    uint32_t m_tokens;
    uint32_t num_kv_heads;
    uint32_t head_dim;
    uint32_t is_dynamic;
    uint32_t seq_pos;
    uint32_t window;
    uint32_t kv_mode;
    uint32_t block_size;
    float qk_clip;
    float rms_eps;
};

struct Hix2RelAttnSplitArgs {
    uint64_t q_raw_va;
    uint64_t q_scale_va;
    uint64_t rel_raw_va;
    uint64_t rel_scale_va;
    uint64_t rel_proj_t_va;
    uint64_t kv_pool_va;
    uint64_t block_table_va;
    uint64_t split_m_va;
    uint64_t split_l_va;
    uint64_t split_o_va;
    uint32_t m_tokens;
    uint32_t seq_pos;
    uint32_t num_heads;
    uint32_t num_kv_heads;
    uint32_t head_dim;
    uint32_t d_rel;
    uint32_t rel_extent;
    uint32_t window;
    uint32_t kv_mode;
    uint32_t block_size;
    uint32_t split_kv;
    uint32_t num_splits;
    float qk_clip;
    float rel_clip;
    float log_alpha;
    float log_n_floor;
};

struct Hix2RelAttnReduceArgs {
    uint64_t split_m_va;
    uint64_t split_l_va;
    uint64_t split_o_va;
    uint64_t sinks_va;
    uint64_t gate_raw_va;
    uint64_t out_va;
    uint32_t m_tokens;
    uint32_t num_heads;
    uint32_t head_dim;
    uint32_t num_splits;
};

struct Hix2LayerDesc {
    uint64_t attn_ar_q_va;
    uint64_t mlp_ar_q_va;
    uint64_t qkv_msg_wd_va;
    uint64_t qkv_msg_wf_va;
    uint64_t qkv_msg_wg_va;
    uint64_t mlp_msg_wd_va;
    uint64_t mlp_msg_wf_va;
    uint64_t mlp_msg_wg_va;
    uint64_t attn_norm_w_va;
    uint64_t post_attn_norm_w_va;
    uint64_t w_q_va;
    uint64_t w_k_va;
    uint64_t w_v_va;
    uint64_t w_gate_va;
    uint64_t w_rel_va;
    uint64_t w_sink_va;
    uint64_t w_o_va;
    uint64_t w_dyn_k_va;
    uint64_t w_dyn_v_va;
    uint64_t q_scale_va;
    uint64_t rel_scale_va;
    uint64_t rel_proj_t_va;
    uint64_t k_conv_w_va;
    uint64_t v_conv_w_va;
    uint64_t post_attn_conv_w_va;
    uint64_t post_mlp_conv_w_va;
    uint64_t w_router_va;
    uint64_t router_bias_va;
    uint64_t experts_w13_va;
    uint64_t experts_w3_va; /* 0 = merged gate_up in experts_w13_va; non-zero = split per-part QAD up_proj */
    uint64_t experts_w2_va;
    uint32_t expert_mod;
    uint32_t is_sliding;
    uint32_t is_boundary;
    uint32_t is_loop;
    uint64_t w_q_i8_va;
    uint64_t w_q_scale_va;
    uint64_t w_k_i8_va;
    uint64_t w_k_scale_va;
    uint64_t w_v_i8_va;
    uint64_t w_v_scale_va;
    uint64_t w_gate_i8_va;
    uint64_t w_gate_scale_va;
    uint64_t w_rel_i8_va;
    uint64_t w_rel_scale_va;
    uint64_t w_sink_i8_va;
    uint64_t w_sink_scale_va;
    uint64_t w_dyn_k_i8_va;
    uint64_t w_dyn_k_scale_va;
    uint64_t w_dyn_v_i8_va;
    uint64_t w_dyn_v_scale_va;
    uint64_t w_o_i8_va;
    uint64_t w_o_scale_va;
    uint64_t w_router_f16_va;
    uint64_t qkv_msg_wd_i8_va;
    uint64_t qkv_msg_wd_scale_va;
    uint64_t qkv_msg_wf_i8_va;
    uint64_t qkv_msg_wf_scale_va;
    uint64_t qkv_msg_wg_i8_va;
    uint64_t qkv_msg_wg_scale_va;
    uint64_t mlp_msg_wd_i8_va;
    uint64_t mlp_msg_wd_scale_va;
    uint64_t mlp_msg_wf_i8_va;
    uint64_t mlp_msg_wf_scale_va;
    uint64_t mlp_msg_wg_i8_va;
    uint64_t mlp_msg_wg_scale_va;
};

struct Hix2VisitDesc {
    uint64_t kv_pool_va;
    uint64_t block_table_va;
    uint64_t k_state_va;
    uint64_t v_state_va;
    uint64_t attn_state_va;
    uint64_t mlp_state_va;
    uint64_t msg_query_va;
    uint32_t layer_idx;
    uint32_t pass_idx;
    uint32_t has_msgs;
    uint32_t tap_slot;
    uint32_t window;
    uint32_t pad;
};

struct Hix2StepPacket {
    uint64_t doorbell_seq;
    uint64_t complete_seq;
    uint64_t out_logits_va;
    uint64_t taps_bf16_va;
    uint64_t step_cycles;
    uint32_t cmd;
    uint32_t seq_pos;
    uint32_t token_id;
    uint32_t kv_mode;
    uint32_t num_visits;
    uint32_t vocab_size;
    uint32_t capture_taps;
    uint32_t out_token_id;
    float softcap;
    uint32_t dense_mode;
    float temperature;
    float top_p;
    float rand_u01;
    uint32_t top_k;
    uint32_t status;
};

struct Hix2MegaState {
    uint64_t step_pkt_va;
    uint64_t layers_va;
    uint64_t visits_va;
    uint64_t embed_table_va;
    uint64_t embed_norm_w_va;
    uint64_t final_ar_q_va;
    uint64_t final_norm_w_va;
    uint64_t lm_head_w_va;
    uint64_t barrier_ctr_va;
    uint64_t barrier_gen_va;
    /* Pre-allocated device scratch buffers */
    uint64_t hidden_va;
    uint64_t pre_hidden_va;
    uint64_t prev_hidden_va;
    uint64_t residual_va;
    uint64_t block_states_va;
    uint64_t prev_blocks_va;
    uint64_t messages_va;
    uint64_t ar_qkv_va;
    uint64_t msg_glow_va;
    uint64_t gated_va;
    uint64_t hq_va;
    uint64_t hk_va;
    uint64_t hv_va;
    uint64_t q_raw_va;
    uint64_t k_raw_va;
    uint64_t v_raw_va;
    uint64_t gate_raw_va;
    uint64_t rel_raw_va;
    uint64_t sinks_va;
    uint64_t dyn_k_va;
    uint64_t dyn_v_va;
    uint64_t split_m_va;
    uint64_t split_l_va;
    uint64_t split_o_va;
    uint64_t attn_out_va;
    uint64_t o_out_va;
    uint64_t post_attn_va;
    uint64_t ln2_va;
    uint64_t router_ids_va;
    uint64_t router_wts_va;
    uint64_t x_rot_va;
    uint64_t gu_va;
    uint64_t swi_va;
    uint64_t expert_outs_va;
    uint64_t moe_acc_va;
    uint64_t post_mlp_va;
    uint64_t logits_va;
    uint64_t argmax_val_va;
    uint64_t argmax_idx_va;
    /* Dimensions & hyperparameters */
    uint32_t hidden_size;
    uint32_t intermediate_size;
    uint32_t num_heads;
    uint32_t num_kv_heads;
    uint32_t head_dim;
    uint32_t d_rel;
    uint32_t rel_extent;
    uint32_t gate_rank;
    uint32_t num_experts;
    uint32_t top_k;
    uint32_t loop_start;
    uint32_t loop_end;
    uint32_t loop_passes;
    uint32_t num_layers;
    uint32_t block_size;
    uint32_t split_kv;
    uint32_t max_splits;
    float rms_eps;
    float qk_clip;
    float rel_clip;
    float log_alpha;
    float log_n_floor;
    float route_scale;
    float gate_cap;
    float up_cap;
    uint32_t mega_ctas;
    uint64_t p2p_state_va;
    uint32_t tp_rank;
    uint32_t tp_world;
    uint32_t tp_col_off;
    uint32_t tp_act_off;
    uint32_t tp_k_pad;
    uint32_t vocab_start;
    uint32_t vocab_local;
    uint32_t pad_tp;
};

struct Hix2MegaLaunchArgs {
    uint64_t state_va;
};

/* ---------- Phase 3: High-Throughput Prefill Kernels (Step 4-7) ---------- */

struct Hix2RouterPrefillArgs {
    uint64_t x_va;
    uint64_t w_router_va;
    uint64_t bias_va;
    uint64_t out_ids_va;
    uint64_t out_weights_va;
    uint32_t m_tokens;
    uint32_t hidden_size;
    uint32_t num_experts;
    uint32_t top_k;
    float route_scale;
    uint32_t pad;
};

struct Hix2PrefillKvPrepArgs {
    uint64_t k_raw_va;
    uint64_t v_raw_va;
    uint64_t k_state_va;
    uint64_t v_state_va;
    uint64_t k_w_va;
    uint64_t v_w_va;
    uint64_t dyn_k_va;
    uint64_t dyn_v_va;
    uint64_t kv_pool_va;
    uint64_t block_table_va;
    uint32_t m_tokens;
    uint32_t num_kv_heads;
    uint32_t head_dim;
    uint32_t is_dynamic;
    uint32_t seq_pos_start;
    uint32_t window;
    uint32_t kv_mode;
    uint32_t block_size;
    float qk_clip;
    float rms_eps;
};

struct Hix2PrefillKvStateCommitArgs {
    uint64_t k_raw_va;
    uint64_t v_raw_va;
    uint64_t k_state_va;
    uint64_t v_state_va;
    uint32_t m_tokens;
    uint32_t num_kv_heads;
    uint32_t head_dim;
    uint32_t pad;
};

struct Hix2PrefillAttnArgs {
    uint64_t q_raw_va;
    uint64_t q_scale_va;
    uint64_t rel_raw_va;
    uint64_t rel_scale_va;
    uint64_t rel_proj_t_va;
    uint64_t sinks_va;
    uint64_t gate_raw_va;
    uint64_t kv_pool_va;
    uint64_t block_table_va;
    uint64_t out_va;
    uint32_t m_tokens;
    uint32_t seq_pos_start;
    uint32_t num_heads;
    uint32_t num_kv_heads;
    uint32_t head_dim;
    uint32_t d_rel;
    uint32_t rel_extent;
    uint32_t window;
    uint32_t kv_mode;
    uint32_t block_size;
    float qk_clip;
    float rel_clip;
    float log_alpha;
    float log_n_floor;
    uint32_t out_stride;
    uint32_t pad;
};

#define HIX2_PREFILL_MAX_SPLITS 32u

struct Hix2PrefillAttnSplitArgs {
    uint64_t q_raw_va;
    uint64_t q_scale_va;
    uint64_t rel_raw_va;
    uint64_t rel_scale_va;
    uint64_t rel_proj_t_va;
    uint64_t sinks_va;
    uint64_t gate_raw_va;
    uint64_t kv_pool_va;
    uint64_t block_table_va;
    uint64_t out_va;
    uint64_t split_o_va;
    uint64_t split_m_va;
    uint64_t split_l_va;
    uint32_t m_tokens;
    uint32_t seq_pos_start;
    uint32_t num_heads;
    uint32_t num_kv_heads;
    uint32_t head_dim;
    uint32_t d_rel;
    uint32_t rel_extent;
    uint32_t window;
    uint32_t kv_mode;
    uint32_t block_size;
    float qk_clip;
    float rel_clip;
    float log_alpha;
    float log_n_floor;
    uint32_t out_stride;
    uint32_t num_splits;
    uint32_t tiles_per_split;
    uint32_t pad;
};

struct Hix2PrefillAttnCombineArgs {
    uint64_t split_o_va;
    uint64_t split_m_va;
    uint64_t split_l_va;
    uint64_t sinks_va;
    uint64_t gate_raw_va;
    uint64_t out_va;
    uint32_t m_tokens;
    uint32_t num_heads;
    uint32_t head_dim;
    uint32_t num_splits;
    uint32_t out_stride;
    uint32_t pad;
};

struct Hix2PrefillEmbedArgs {
    uint64_t tokens_va;
    uint64_t embed_table_va;
    uint64_t embed_norm_w_va;
    uint64_t out_hidden_va;
    uint32_t m_tokens;
    uint32_t hidden_size;
    float rms_eps;
    uint32_t pad;
};

struct Hix2PrefillAttnResArgs {
    uint64_t block_states_va;
    uint64_t partial_va;
    uint64_t query_va;
    uint64_t norm_w_va;
    uint64_t out_f32_va;
    uint64_t out_f16_va;
    uint32_t m_tokens;
    uint32_t n_blocks;
    uint32_t num_queries;
    uint32_t hidden_size;
    uint32_t block_stride_elems;
    uint32_t tok_stride_elems;
    float eps;
    uint32_t pad;
};

struct Hix2PrefillMsgPrepArgs {
    uint64_t ar_qkv_va;
    uint64_t messages_va;
    uint64_t out_cat_va;
    uint32_t m_tokens;
    uint32_t hidden_size;
    uint32_t num_streams;
    uint32_t is_sliding;
    float rms_eps;
    uint32_t pad;
};

struct Hix2PrefillMsgMixArgs {
    uint64_t ar_qkv_va;
    uint64_t messages_va;
    uint64_t g_low_va;
    uint64_t w_forget_va;
    uint64_t w_msg_va;
    uint64_t norm_w_va;
    uint64_t out_f16_va;
    uint32_t m_tokens;
    uint32_t hidden_size;
    uint32_t gate_rank;
    uint32_t num_streams;
    uint32_t is_sliding;
    float rms_eps;
};

struct Hix2PrefillSconvResArgs {
    uint64_t o_out_va;
    uint64_t attn_state_va;
    uint64_t conv_w_va;
    uint64_t post_attn_va;
    uint64_t hidden_va;
    uint64_t residual_va;
    uint64_t block_states_va;
    uint32_t m_tokens;
    uint32_t hidden_size;
    uint32_t seq_pos_start;
    uint32_t is_boundary;
    uint32_t n_blocks;
    uint32_t block_stride_elems;
};

struct Hix2PrefillMoeAccumArgs {
    uint64_t expert_outs_va;
    uint64_t router_wts_va;
    uint64_t mlp_state_va;
    uint64_t conv_w_va;
    uint64_t residual_va;
    uint64_t hidden_va;
    uint32_t m_tokens;
    uint32_t hidden_size;
    uint32_t top_k;
    uint32_t seq_pos_start;
};

struct Hix2PrefillFinalNormArgs {
    uint64_t in_f32_va;
    uint64_t norm_w_va;
    uint64_t out_f16_va;
    uint64_t tap_bf16_va;
    uint32_t hidden_size;
    uint32_t write_tap;
    float rms_eps;
    uint32_t pad;
};

struct Hix2SconvCommitArgs {
    uint64_t src_va;
    uint64_t state_f32_va;
    uint32_t m_tokens;
    uint32_t hidden_size;
};

struct Hix2MoeCommitArgs {
    uint64_t expert_outs_va;
    uint64_t router_wts_va;
    uint64_t mlp_state_va;
    uint32_t m_tokens;
    uint32_t hidden_size;
    uint32_t top_k;
    uint32_t pad;
};

struct Hix2CaptureTapArgs {
    uint64_t src_f32_va;
    uint64_t dst_bf16_va;
    uint32_t hidden_size;
    uint32_t pad;
};

/* ---------- Phase 4: Multi-Sequence Batched Decode (c = 1..8) ---------- */

struct Hix2BatchedKvPrepArgs {
    uint64_t k_raw_va;
    uint64_t v_raw_va;
    uint64_t k_state_va;
    uint64_t v_state_va;
    uint64_t k_w_va;
    uint64_t v_w_va;
    uint64_t dyn_k_va;
    uint64_t dyn_v_va;
    uint64_t kv_pool_va;
    uint64_t block_table_va;
    uint64_t seq_pos_va;
    uint64_t seq_ids_va;
    uint32_t m_batch;
    uint32_t num_kv_heads;
    uint32_t head_dim;
    uint32_t is_dynamic;
    uint32_t window;
    uint32_t kv_mode;
    uint32_t block_size;
    uint32_t max_l_blocks;
    float qk_clip;
    float rms_eps;
};

struct Hix2BatchedAttnSplitArgs {
    uint64_t q_raw_va;
    uint64_t q_scale_va;
    uint64_t rel_raw_va;
    uint64_t rel_scale_va;
    uint64_t rel_proj_t_va;
    uint64_t kv_pool_va;
    uint64_t block_table_va;
    uint64_t seq_pos_va;
    uint64_t seq_ids_va;
    uint64_t split_m_va;
    uint64_t split_l_va;
    uint64_t split_o_va;
    uint32_t m_batch;
    uint32_t num_heads;
    uint32_t num_kv_heads;
    uint32_t head_dim;
    uint32_t d_rel;
    uint32_t rel_extent;
    uint32_t window;
    uint32_t kv_mode;
    uint32_t block_size;
    uint32_t max_l_blocks;
    uint32_t max_splits;
    uint32_t pad;
    float qk_clip;
    float rel_clip;
    float log_alpha;
    float log_n_floor;
};

struct Hix2DecodeL3MqSplitArgs {
    uint64_t q_raw_va;
    uint64_t q_scale_va;
    uint64_t rel_raw_va;
    uint64_t rel_scale_va;
    uint64_t rel_proj_t_va;
    uint64_t kv_pool_va;
    uint64_t block_table_va;
    uint64_t seq_pos_va;
    uint64_t seq_ids_va;
    uint64_t split_m_va;
    uint64_t split_l_va;
    uint64_t split_o_va;
    uint32_t m_queries;
    uint32_t num_heads;
    uint32_t num_kv_heads;
    uint32_t head_dim;
    uint32_t d_rel;
    uint32_t rel_extent;
    uint32_t window;
    uint32_t kv_mode;
    uint32_t block_size;
    uint32_t max_l_blocks;
    uint32_t max_splits;
    uint32_t num_splits;
    uint32_t split_kv;
    uint32_t base_lo;
    uint32_t shared_prefix_tokens;
    uint32_t pad;
    float qk_clip;
    float rel_clip;
    float log_alpha;
    float log_n_floor;
};

struct Hix2BatchedAttnReduceArgs {
    uint64_t split_m_va;
    uint64_t split_l_va;
    uint64_t split_o_va;
    uint64_t sinks_va;
    uint64_t gate_raw_va;
    uint64_t seq_pos_va;
    uint64_t out_va;
    uint32_t m_batch;
    uint32_t num_heads;
    uint32_t head_dim;
    uint32_t window;
    uint32_t max_splits;
    uint32_t override_num_splits;
};

struct Hix2BatchedSconvResArgs {
    uint64_t o_out_va;
    uint64_t attn_state_va;
    uint64_t conv_w_va;
    uint64_t hidden_va;
    uint64_t residual_va;
    uint64_t block_states_va;
    uint64_t seq_pos_va;
    uint64_t seq_ids_va;
    uint32_t m_batch;
    uint32_t hidden_size;
    uint32_t is_boundary;
    uint32_t n_blocks;
    uint32_t block_stride_elems;
    uint32_t pad;
};

struct Hix2BatchedMoeAccumSconvResArgs {
    uint64_t expert_outs_va;
    uint64_t router_wts_va;
    uint64_t mlp_state_va;
    uint64_t conv_w_va;
    uint64_t residual_va;
    uint64_t hidden_va;
    uint64_t seq_pos_va;
    uint64_t seq_ids_va;
    uint32_t m_batch;
    uint32_t hidden_size;
    uint32_t top_k;
    uint32_t pad;
};

/* -------------------------------------------------------------------------
 * Phase 3B: Zero-ROCm Inkling-2-Mini DSpark / MTP Speculative Drafter ABI
 * ------------------------------------------------------------------------- */
enum {
    HIX2_DSPARK_BLOCK = 8u,
    HIX2_DSPARK_LAYERS = 3u,
    HIX2_DSPARK_TAPS = 4u,
    HIX2_DSPARK_MARKOV_RANK = 256u,
    HIX2_DSPARK_INTER = 9216u,
    HIX2_DSPARK_KV_BLOCK_SIZE = 16u,
};

struct Hix2DsparkMixRmsArgs {
    uint64_t taps_bf16_va;
    uint64_t fuse_weight_va;
    uint64_t norm_w_va;
    uint64_t out_va;
    uint32_t alpha_row0;
    uint32_t num_layers;
    uint32_t num_rows;
    uint32_t hidden_size;
    float eps;
    uint32_t pad;
};

struct Hix2DsparkEmbedBlockArgs {
    uint64_t ids_va;
    uint64_t embed_va;
    uint64_t embed_norm_w_va;
    uint64_t mask_embed_va;
    uint64_t in_norm_w_va;
    uint64_t resid_va;
    uint64_t xn_va;
    uint32_t vocab_rows;
    uint32_t rows;
    uint32_t block_size;
    uint32_t hidden_size;
    float eps;
    uint32_t pad;
};

struct Hix2DsparkAddRmsNormArgs {
    uint64_t resid_va;
    uint64_t delta_va;
    uint64_t norm_w_va;
    uint64_t out_va;
    uint32_t rows;
    uint32_t hidden_size;
    float eps;
    uint32_t pad;
};

struct Hix2DsparkSiluMulArgs {
    uint64_t gu_va;
    uint64_t out_va;
    uint32_t total_quads;
    uint32_t pad;
};

struct Hix2DsparkLinearArgs {
    uint64_t x_va;
    uint64_t w_va;
    uint64_t w_row_ids_va;
    uint64_t out_va;
    uint32_t rows_m;
    uint32_t out_n;
    uint32_t k_cols;
    uint32_t ldx;
    uint32_t ldo;
    uint32_t out_f32;
};

struct Hix2DsparkQkvPrepArgs {
    uint64_t qkv_va;
    uint64_t positions_va;
    uint64_t slots_va;
    uint64_t q_norm_w_va;
    uint64_t k_norm_w_va;
    uint64_t inv_freq_va;
    uint64_t q_out_va;
    uint64_t kv_cache_va;
    uint32_t rows;
    uint32_t q_heads;
    uint32_t kv_heads;
    uint32_t block_size;
    float eps;
    uint32_t pad;
};

struct Hix2DsparkAttnSplitArgs {
    uint64_t q_va;
    uint64_t kv_cache_va;
    uint64_t block_table_va;
    uint64_t seq_lens_va;
    uint64_t part_m_va;
    uint64_t part_l_va;
    uint64_t part_o_va;
    uint32_t num_reqs;
    uint32_t num_heads;
    uint32_t num_kv_heads;
    uint32_t head_dim;
    uint32_t block_size;
    uint32_t max_l_blocks;
    uint32_t window;
    uint32_t splits;
    uint32_t max_splits;
    uint32_t pad;
};

struct Hix2DsparkAttnCombineArgs {
    uint64_t part_m_va;
    uint64_t part_l_va;
    uint64_t part_o_va;
    uint64_t out_va;
    uint32_t num_reqs;
    uint32_t num_heads;
    uint32_t head_dim;
    uint32_t splits;
    uint32_t max_splits;
    uint32_t pad;
};

struct Hix2DsparkMarkovStepArgs {
    uint64_t prev_tok_va;
    uint64_t state_va;
    uint64_t w1_va;
    uint64_t rnn_wt_va;
    uint64_t rnn_bias_va;
    uint64_t ctx_h_va;
    uint64_t ctx_f_va;
    uint64_t latent_va;
    uint32_t w1_rows;
    uint32_t prev_stride;
    uint32_t step;
    uint32_t nsteps;
    uint32_t first;
    uint32_t pad;
};

struct Hix2DsparkHeadLogitsArgs {
    uint64_t base_va;
    uint64_t latent_va;
    uint64_t fold_w_va;
    uint64_t fold_b_va;
    uint64_t logits_va;
    uint32_t ld_base;
    uint32_t ld_logits;
    uint32_t step;
    uint32_t nsteps;
    uint32_t num_reqs;
    uint32_t vocab_size;
    float softcap;
    uint32_t pad;
};

struct Hix2DsparkArgmaxArgs {
    uint64_t logits_va;
    uint64_t vocab_ids_va;
    uint64_t out_tok_va;
    uint32_t ld_logits;
    uint32_t vocab_size;
    uint32_t num_reqs;
    uint32_t pad;
};

// ---------------------------------------------------------------------------
// Phase 3E: Inkling-2-Mini Vision (ViT) Constants & Kernel Args
// ---------------------------------------------------------------------------

#define HIX2_VIT_CELL              40u
#define HIX2_VIT_PATCH_PIXELS      20u
#define HIX2_VIT_PATCH_K           1200u
#define HIX2_VIT_PATCH_K_PAD       1216u
#define HIX2_VIT_WIDTH             1024u
#define HIX2_VIT_HEADS             16u
#define HIX2_VIT_HEAD_DIM          64u
#define HIX2_VIT_MLP_DIM           4096u
#define HIX2_VIT_PROJ_DIM          4096u
#define HIX2_VIT_LAYERS            23u
#define HIX2_VIT_POS_GRID          24u
#define HIX2_VIT_MAX_CHUNK_TOKENS  65536u
#define HIX2_VIT_PIXEL_EXACT       0u
#define HIX2_VIT_PIXEL_CLIP_BF16   1u
#define HIX2_VIT_EPI_F16           0u
#define HIX2_VIT_EPI_F16_BIAS      1u
#define HIX2_VIT_EPI_F16_BIAS_GELU 2u
#define HIX2_VIT_EPI_F16_GELU      3u
#define HIX2_VIT_EPI_F32           4u
#define HIX2_VIT_EPI_RESIDUAL      5u

struct Hix2VitGatherArgs {
    uint64_t raw_va;
    uint64_t out_va;
    uint64_t n_vec;
    uint32_t kpad;
    uint32_t mode;
};

struct Hix2VitGemmArgs {
    uint64_t a_va;
    uint64_t w_va;
    uint64_t c_va;
    uint64_t bias_va;
    uint64_t gamma_va;
    uint64_t res_va;
    uint32_t m;
    uint32_t n;
    uint32_t k;
    uint32_t lda;
    uint32_t ldw;
    uint32_t ldc;
    uint32_t epilogue;
    uint32_t pad;
};

struct Hix2VitEmbedArgs {
    uint64_t emb_va;
    uint64_t pos_va;
    uint64_t cls_va;
    uint64_t ln_w_va;
    uint64_t ln_b_va;
    uint64_t meta_va;
    uint64_t h_va;
    uint32_t n_img;
    uint32_t t_tokens;
    uint32_t dim;
    uint32_t grid;
    float eps;
    uint32_t pad;
};

struct Hix2VitLayerNormArgs {
    uint64_t h_va;
    uint64_t w_va;
    uint64_t b_va;
    uint64_t out_va;
    uint32_t rows;
    uint32_t dim;
    float eps;
    uint32_t pad;
};

struct Hix2VitRopeTablesArgs {
    uint64_t meta_va;
    uint64_t inv_freq_va;
    uint64_t cs_va;
    uint32_t n_img;
    uint32_t t_tokens;
};

struct Hix2VitRopeQkArgs {
    uint64_t qkv_va;
    uint64_t cs_va;
    uint32_t t_tokens;
    uint32_t dim;
};

struct Hix2VitAttnArgs {
    uint64_t qkv_va;
    uint64_t out_va;
    uint64_t meta_va;
    uint64_t blk_prefix_va;
    uint32_t n_img;
    uint32_t nq_total;
    uint32_t dim;
    float scale;
};

struct Hix2VitPoolArgs {
    uint64_t h_va;
    uint64_t meta_va;
    uint64_t out_va;
    uint32_t n_img;
    uint32_t t_tokens;
    uint32_t dim;
    uint32_t pad;
};

struct Hix2VitInjectArgs {
    uint64_t vis_pos_va;
    uint64_t text_emb_va;
    uint64_t vis_emb_va;
    uint32_t num_vis_tokens;
    uint32_t hidden_dim;
    uint32_t seq_len;
    uint32_t dst_is_f32;
};

struct Hix2VitRgbToCellsArgs {
    uint64_t rgb_va;
    uint64_t cells_va;
    uint32_t width;
    uint32_t height;
    uint32_t stride_px;
    uint32_t cell_base;
    uint32_t rows;
    uint32_t cols;
};

struct Hix2VitNv12ToCellsArgs {
    uint64_t y_va;
    uint64_t uv_va;
    uint64_t cells_va;
    uint32_t width;
    uint32_t height;
    uint32_t y_pitch;
    uint32_t uv_pitch;
    uint32_t cell_base;
    uint32_t rows;
    uint32_t cols;
    uint32_t is_gray;
    uint32_t pad;
};

struct Hix2PrefillMsgMixGvArgs {
    uint64_t ar_qkv_va;
    uint64_t messages_va;
    uint64_t g_low_va;
    uint64_t w_forget_va;
    uint64_t w_msg_va;
    uint64_t out_gv_f32_va;
    uint32_t m_tokens;
    uint32_t hidden_size;
    uint32_t gate_rank;
    uint32_t num_streams;
    uint32_t is_sliding;
    uint32_t pad;
};

struct Hix2PrefillMsgNormArgs {
    uint64_t gv_f32_va;
    uint64_t norm_w_va;
    uint64_t out_f16_va;
    uint32_t m_tokens;
    uint32_t hidden_size;
    uint32_t num_streams;
    uint32_t is_sliding;
    float rms_eps;
    uint32_t pad;
};

struct Hix2RouterLogitsArgs {
    uint64_t x_va;
    uint64_t w_router_va;
    uint64_t out_scores_va;
    uint32_t m_tokens;
    uint32_t hidden_size;
    uint32_t num_experts;
    uint32_t pad;
};

struct Hix2RouterSelectArgs {
    uint64_t scores_va;
    uint64_t bias_va;
    uint64_t out_ids_va;
    uint64_t out_weights_va;
    uint32_t m_tokens;
    uint32_t num_experts;
    uint32_t top_k;
    float route_scale;
};

#ifdef __cplusplus
}
#endif

#endif /* HIX2_INKLING2_ABI_H */
