#ifndef HIX2_LFM3_ABI_H
#define HIX2_LFM3_ABI_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* LFM block primitives (kernels/hip/lfm3_block.hip), shared by every LFM3-Omni stack. */

struct Hix2Lfm3RmsNormArgs {
    uint64_t x_va;
    uint64_t w_va;
    uint64_t resid_va; /* 0 = none; may alias out_va */
    uint64_t out_va;
    uint32_t hidden;
    float eps;
};

struct Hix2Lfm3PostAddRmsNormArgs {
    uint64_t x_va;
    uint64_t w_post_va;
    uint64_t resid_va;    /* updated in place: resid += rmsnorm(x) * w_post */
    uint64_t w_next_va;
    uint64_t out_next_va; /* rmsnorm(resid_new) * w_next */
    uint32_t hidden;
    float eps;
};

struct Hix2Lfm3SwigluArgs {
    uint64_t a_va;
    uint64_t b_va;
    uint64_t out_va;
    uint64_t n;
};

#define HIX2_LFM3_DESC_LAYERS 24
/* Per-sequence decode descriptor (one row per sequence): lets one launch serve a whole decode batch. */
struct Hix2Lfm3SeqDesc {
    uint64_t conv_state[HIX2_LFM3_DESC_LAYERS];
    uint64_t k_cache[HIX2_LFM3_DESC_LAYERS];
    uint64_t v_cache[HIX2_LFM3_DESC_LAYERS];
    uint64_t block_table;
    uint32_t start_pos;
    uint32_t pad;
};

struct Hix2Lfm3ShortConvArgs {
    uint64_t bcx_va;
    uint64_t w_va;
    uint64_t state_va; /* [hidden][ksize-1] f16 ring */
    uint64_t out_va;
    uint32_t hidden;
    uint32_t m_tokens;
    uint32_t ksize;
    uint32_t update_state;
    uint64_t desc_va; /* != 0: batched decode, grid.y = sequence; state/caches/pos come from desc[seq] (m_tokens == 1) */
    uint32_t layer;
    uint32_t pad;
};

struct Hix2Lfm3QkPrepArgs {
    uint64_t q_va;
    uint64_t k_va;
    uint64_t v_va;
    uint64_t q_norm_w_va;
    uint64_t k_norm_w_va;
    uint64_t q_out_va;
    uint64_t k_cache_va;
    uint64_t v_cache_va;
    uint64_t block_table_va;
    uint32_t page_size;
    uint32_t start_pos;
    uint32_t n_q;
    uint32_t n_kv;
    uint32_t head_dim;
    uint32_t rope_angles;
    float rope_theta;
    float eps;
    uint64_t desc_va; /* != 0: batched decode, token t = sequence t (see Hix2Lfm3SeqDesc) */
    uint32_t layer;
    uint32_t pad;
};

struct Hix2Lfm3AttnArgs {
    uint64_t q_va;
    uint64_t k_cache_va;
    uint64_t v_cache_va;
    uint64_t gate_va;
    uint64_t out_va;
    uint64_t block_table_va;
    uint64_t partial_va; /* split-K scratch: [m][n_q][n_splits][head_dim + 2] f32 = {max, sum, acc[hd]} (decode path only) */
    uint32_t page_size;
    uint32_t start_pos;
    uint32_t n_q;
    uint32_t n_kv;
    uint32_t head_dim;
    uint32_t window; /* 0 = full causal */
    uint32_t m_tokens;
    uint32_t n_splits; /* split-K chunks per (token, head); set by the launcher */
    uint64_t desc_va;  /* != 0: batched decode, token t = sequence t (see Hix2Lfm3SeqDesc) */
    uint32_t layer;
    uint32_t pad;
};

struct Hix2Lfm3EmbedArgs {
    uint64_t embed_va; /* [vocab, hidden] f16 */
    uint64_t ids_va;   /* [m] u32 */
    uint64_t out_va;   /* [m, hidden] f16 */
    uint32_t hidden;
    uint32_t m_tokens;
};

struct Hix2Lfm3AddArgs {
    uint64_t a_va; /* out = a + b (rounded to f16); out may alias a */
    uint64_t b_va;
    uint64_t out_va;
    uint64_t n;
};

struct Hix2Lfm3LayerNormArgs {
    uint64_t x_va; /* [rows, width] f16 */
    uint64_t w_va;
    uint64_t b_va;
    uint64_t out_va;
    uint32_t width;
    float eps;
};

struct Hix2Lfm3BiasActArgs {
    uint64_t x_va; /* out[r,c] = act(x[r,c] + bias[c]); in place allowed */
    uint64_t bias_va;
    uint64_t out_va;
    uint64_t n;       /* rows * width */
    uint32_t width;
    uint32_t act;     /* 0 = none, 1 = GELU (erf), 2 = SiLU */
};

/* Vision tower (kernels/hip/lfm3_vision.hip). Tokens are in 2x2 merge-block order, grid_h x grid_w patches per frame. */
struct Hix2Lfm3VConvArgs {
    uint64_t bcx_va; /* [tokens, 3*channels] = [B | C | x] */
    uint64_t w_va;   /* [channels, 3, 3] depthwise */
    uint64_t out_va; /* [tokens, channels] = C * conv(B*x) */
    uint32_t channels;
    uint32_t grid_h;
    uint32_t grid_w;
    uint32_t tokens_per_frame;
};

struct Hix2Lfm3VQkPrepArgs {
    uint64_t q_va; /* [tokens, n_q, hd], normalized + rotated in place */
    uint64_t k_va; /* [tokens, n_kv, hd] */
    uint64_t q_norm_w_va;
    uint64_t k_norm_w_va;
    uint32_t n_q;
    uint32_t n_kv;
    uint32_t head_dim; /* 64 */
    uint32_t grid_h;
    uint32_t grid_w;
    uint32_t tokens_per_frame;
    float rope_theta;
    float eps;
};

struct Hix2Lfm3VAttnArgs {
    uint64_t q_va;
    uint64_t k_va;
    uint64_t v_va;
    uint64_t out_va; /* [tokens, n_q, hd] */
    uint32_t n_q;
    uint32_t n_kv;
    uint32_t head_dim; /* 64 */
    uint32_t tokens_per_frame;
};

/* NV12 (VCN JPEG output) -> interleaved RGB u8 [height, width, 3]; is_gray: Y only. */
struct Hix2Lfm3Nv12ToRgbArgs {
    uint64_t y_va;
    uint64_t uv_va;
    uint64_t rgb_va;
    uint32_t width;
    uint32_t height;
    uint32_t y_pitch;
    uint32_t uv_pitch;
    uint32_t is_gray;
    uint32_t pad;
};

/* Antialiased bicubic resize (PIL semantics). Pass 1 (horizontal): rgb[h,w,3] -> mid[h,out_w,3] u8.
   Pass 2 (vertical) + normalise + patchify: mid -> f16 patches [out_h/16*out_w/16, 1536] in 2x2 merge-block order. */
struct Hix2Lfm3ResizeArgs {
    uint64_t src_va;
    uint64_t dst_va;
    uint32_t in_w;
    uint32_t in_h;
    uint32_t out_w;
    uint32_t out_h;
    uint32_t t_mode; /* resize_v_patchify: 0 = frame fills both temporal slots (image), 1 = slot 0 only, 2 = slot 1 only (video pair) */
    uint32_t pad;
};

/* Audio encoder front end (kernels/hip/lfm3_audio.hip). */
struct Hix2Lfm3MelArgs {
    uint64_t pcm_va;  /* f32 samples, already right-padded to (n_frames-1)*hop + win */
    uint64_t dft_va;  /* f32 [win][2*n_bins]: hann(i)*cos(2*pi*i*b/win) | hann(i)*sin(..) */
    uint64_t fb_va;   /* f32 [n_mels][n_bins] slaney mel filterbank */
    uint64_t out_va;  /* f16 [n_frames][n_mels] = (log10(max(mel, 1e-12)) + 4) / 4 */
    uint32_t n_frames;
    uint32_t hop;
    uint32_t win;
    uint32_t n_bins;
    uint32_t n_mels;
    uint32_t pad;
};

/* Conv2d(1->C, k3, s2, p1) + SiLU. in: f16 [W][H] (time-major mel), out: f16 [oh][ow][C]. */
struct Hix2Lfm3DsInArgs {
    uint64_t in_va;
    uint64_t w_va; /* [C][3][3] */
    uint64_t b_va; /* [C] */
    uint64_t out_va;
    uint32_t in_h;
    uint32_t in_w;
    uint32_t out_h;
    uint32_t out_w;
    uint32_t channels;
    uint32_t pad;
};

/* Depthwise conv 3x3 s2 p1 (+bias) on channel-last [h][w][C]. */
struct Hix2Lfm3DsDwArgs {
    uint64_t in_va;
    uint64_t w_va; /* [C][3][3] */
    uint64_t b_va;
    uint64_t out_va;
    uint32_t in_h;
    uint32_t in_w;
    uint32_t out_h;
    uint32_t out_w;
    uint32_t channels;
    uint32_t pad;
};

/* [h][w][C] -> [w][C*h]  (row index c*h + m, as flatten(1,2) of [C, H] gives). */
struct Hix2Lfm3DsFlattenArgs {
    uint64_t in_va;
    uint64_t out_va;
    uint32_t h;
    uint32_t w;
    uint32_t channels;
    uint32_t pad;
};

/* Per-head RMSNorm + RoPE (rotate_half over the full head, positions 0..T-1) in place. */
struct Hix2Lfm3AQkPrepArgs {
    uint64_t q_va; /* [T][n_q][hd] */
    uint64_t k_va; /* [T][n_kv][hd] */
    uint64_t q_norm_w_va;
    uint64_t k_norm_w_va;
    uint32_t n_q;
    uint32_t n_kv;
    uint32_t head_dim; /* 96 */
    uint32_t tokens;
    float rope_theta;
    float eps;
};

/* Small dense attention for the audio encoder, depthformer and codec decoder (head_dim 32/64/96, <= 32 keys per query):
 * causal != 0: key j visible to query q iff q - window < j <= q; causal == 0: every key (tokens <= 32).
 * gate_va != 0: out *= sigmoid(gate[t][h]) per head (LFM3 attention output gate; gate is [T][n_q] f16). */
struct Hix2Lfm3AAttnArgs {
    uint64_t q_va;
    uint64_t k_va;
    uint64_t v_va;
    uint64_t out_va; /* [T][n_q][hd] */
    uint32_t n_q;
    uint32_t n_kv;
    uint32_t head_dim;
    uint32_t tokens;
    uint32_t window;
    uint32_t causal;
    uint64_t gate_va;
};

/* Depthformer input: out[k][:] = s[k][:] + (codes[k] < 0 ? mask : emb_k[codes[k]][:]), 12 codebooks, width <= 1024. */
struct Hix2Lfm3DepthZArgs {
    uint64_t s_va;
    uint64_t mask_va;
    uint64_t codes_va; /* int32[12], -1 = still hidden */
    uint64_t out_va;
    uint64_t emb_va[12]; /* [2017][width] f16 each */
    uint32_t width;
    uint32_t pad;
};

/* Speech feedback embedding: out[i] = sum_k table[(codes[k] + vocab*k) * hidden + i] over n codebooks. */
struct Hix2Lfm3CodebookSumArgs {
    uint64_t table_va;
    uint64_t codes_va; /* int32[n] */
    uint64_t out_va;
    uint32_t hidden;
    uint32_t n;
    uint32_t vocab;
    uint32_t pad;
};

/* out[(r*rep + j)][c] = in[r][c] for j < rep (nearest upsample in time). */
struct Hix2Lfm3RepeatRowsArgs {
    uint64_t in_va;
    uint64_t out_va;
    uint32_t rows;
    uint32_t cols;
    uint32_t rep;
    uint32_t pad;
};

/* Fused LFM3 prefill MLP (w1 + w3 + SiLU-gate): out[M, N] = silu(x[M, K] * W1^T) * (x[M, K] * W3^T). */
struct Hix2Lfm3MlpSwigluGemmArgs {
    uint64_t x_va;
    uint64_t w1_va;
    uint64_t w3_va;
    uint64_t out_va;
    uint32_t m_tokens;
    uint32_t n_rows;
    uint32_t k_cols;
    uint32_t pad;
};

#define HIX2_LFM3_MEGA_MAX_B 16

struct Hix2Lfm3MegaLayerDesc {
    uint64_t op_norm;
    uint64_t post_op_norm;
    uint64_t ffn_norm;
    uint64_t post_ffn_norm;
    uint64_t w1;
    uint64_t w3;
    uint64_t w2;
    uint64_t in_proj;
    uint64_t conv_w;
    uint64_t out_proj;
    uint64_t q_proj;
    uint64_t k_proj;
    uint64_t v_proj;
    uint64_t o_proj;
    uint64_t gate_proj;
    uint64_t q_norm;
    uint64_t k_norm;
    uint32_t kind;        /* 0=conv, 1=full_attn, 2=sliding_attn */
    uint32_t window;      /* 0 or 256 */
    uint32_t rope_angles; /* 32 or 64 */
    float rope_theta;     /* 1e6 or 1e4 */
};

struct Hix2Lfm3MegaState {
    uint64_t layers_va;       /* Hix2Lfm3MegaLayerDesc[24] */
    uint64_t embed_va;        /* [vocab, hidden] f16 */
    uint64_t embed_norm_va;   /* [hidden] f16 */
    uint64_t n_va;            /* [max_batch, hidden] f16 */
    uint64_t t1_va;           /* [max_batch, hidden] f16 */
    uint64_t bcx_va;          /* [max_batch, 3*hidden] f16 */
    uint64_t qb_va;           /* [max_batch, hidden] f16 */
    uint64_t kb_va;           /* [max_batch, n_kv*hd] f16 */
    uint64_t vb_va;           /* [max_batch, n_kv*hd] f16 */
    uint64_t gate_va;         /* [max_batch, n_q] f16 */
    uint64_t qo_va;           /* [max_batch, hidden] f16 */
    uint64_t ao_va;           /* [max_batch, hidden] f16 */
    uint64_t ms_va;           /* [max_batch, inter] f16 */
    uint64_t attn_partial_va; /* [max_batch, n_q, max_splits, hd+2] f32 */
    uint64_t argmax_val_va;   /* [mega_ctas * max_batch] f32 */
    uint64_t argmax_idx_va;   /* [mega_ctas * max_batch] u32 */
    uint64_t logits_va;       /* [max_batch, vocab] f32 */
    uint64_t out_tok_va;      /* [max_batch] u32 (host_pinned) */
    uint64_t barrier_ctr_va;  /* 2 * 1024 B zero-init */
    uint64_t barrier_gen_va;  /* 2 * 1024 B zero-init */
    uint32_t mega_ctas;
    uint32_t hidden;
    uint32_t inter;
    uint32_t vocab_size;
    uint32_t n_q;
    uint32_t n_kv;
    uint32_t head_dim;
    uint32_t conv_k;
    uint32_t page_size;
    uint32_t max_attn_splits;
    float eps;
    uint32_t pad;
};

struct Hix2Lfm3DecodeMegaArgs {
    uint64_t state_va;
    uint64_t seq_desc_va;  /* Hix2Lfm3SeqDesc[batch_n] */
    uint64_t h_va;         /* [batch_n, hidden] f16 */
    uint32_t batch_n;      /* 1..16 */
    uint32_t embed_mask;   /* bit i: gather embed[in_tok[i]] into h[i] */
    uint32_t do_head;      /* 0=backbone only, 1=backbone+lm_head+argmax, 2=backbone+lm_head_f32 */
    uint32_t update_state; /* 1=normal, 0=no conv/kv state write */
    uint32_t barrier_slot; /* 0 or 1 alternating per launch */
    uint32_t pad;
    uint32_t in_tok[HIX2_LFM3_MEGA_MAX_B];
    uint32_t start_pos[HIX2_LFM3_MEGA_MAX_B];
};

#ifdef __cplusplus
}
#endif

#endif /* HIX2_LFM3_ABI_H */
