#ifndef HIX2_QUANT_ABI_H
#define HIX2_QUANT_ABI_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define HIX2_SEED_COL 0x12345678u
#define HIX2_SEED_ROW 0x9E3779B9u
#define HIX2_HASH_MUL 2654435761u
#define HIX2_TILE     128u

struct Hix2Fwht128Args {
    uint64_t x_va;
    uint64_t y_va;
    uint32_t num_tiles;
    uint32_t col_off;
    uint32_t seed;
    uint32_t pad;
};

struct Hix2FwhtScaleArgs {
    uint64_t x_va;
    uint64_t inv_col_scale_va;
    uint64_t y_va;
    uint32_t m_tokens;
    uint32_t k_local;
    uint32_t k_pad;
    uint32_t act_offset;
    uint32_t col_off;
    uint32_t seed;
};

struct Hix2GemvArgs {
    uint64_t x_rot_va;
    uint64_t w_i3_va;
    uint64_t w_i4_va;
    uint64_t w_i2_va;
    uint64_t row_scale_va;
    uint64_t row_id_va;
    uint64_t cb2_va;
    uint64_t cb4_va;
    uint64_t out_va;
    uint32_t cb3_pack[4];
    uint32_t m_tokens;
    uint32_t r_total;
    uint32_t c3;
    uint32_t c4;
    uint32_t c2;
    uint32_t k_pad;
};

struct Hix2Hi2ExpertDesc {
    uint64_t w_i3_va;
    uint64_t w_i4_va;
    uint64_t w_i2_va;
    uint64_t row_scale_va;
    uint64_t row_id_va;
    uint64_t inv_col_scale_va;
    uint64_t cb2_va;
    uint64_t cb4_va;
    uint64_t w_i3_i8_va;
    uint64_t w_i4_i8_va;
    uint64_t w_i2_i8_va;
    uint64_t row_scale_i8_va;
    uint32_t cb3_pack[4];
    uint32_t cb2_i8;
    uint32_t cb3_i8[2];
    uint32_t cb4_i8[4];
    uint32_t r_total;
    uint32_t c3;
    uint32_t c4;
    uint32_t c2;
    uint32_t k_pad;
};

struct Hix2MoeCtaInfo {
    int32_t eid;
    int32_t start;
    int32_t count;
    int32_t pad;
};

struct Hix2MoeSortTilesArgs {
    uint64_t router_ids_va;
    uint64_t sorted_ids_va;
    uint64_t cta_info_va;
    uint64_t num_ctas_va;
    uint32_t m_tokens;
    uint32_t top_k;
    uint32_t expert_mod;
    uint32_t tile_bm;
};

struct Hix2MoeFwhtI8Args {
    uint64_t x_va;
    uint64_t experts_desc_va;
    uint64_t router_ids_va;
    uint64_t out_i8_va;
    uint64_t out_sc_va;
    uint32_t pairs;
    uint32_t x_src_div;
    uint32_t expert_mod;
    uint32_t k_len;
    uint32_t k_pad;
    uint32_t use_swiglu;
    float gate_cap;
    float up_cap;
    uint32_t col_off;
    uint32_t act_off;
};

struct Hix2MoePrefillA8Args {
    uint64_t x_i8_va;
    uint64_t x_sc_va;
    uint64_t sorted_ids_va;
    uint64_t cta_info_va;
    uint64_t num_ctas_va;
    uint64_t experts_desc_va;
    uint64_t out_f16_va;
    uint32_t pairs;
    uint32_t x_src_div;
    uint32_t out_stride;
    uint32_t expert_mod;
};

struct Hix2BatchedMoeGroupArgs {
    uint64_t router_ids_va;
    uint64_t active_experts_va;
    uint64_t expert_offsets_va;
    uint64_t expert_pairs_va;
    uint64_t num_active_va;
    uint32_t m_batch;
    uint32_t top_k;
    uint32_t expert_mod;
    uint32_t pad;
};

struct Hix2BatchedMoeFwhtArgs {
    uint64_t x_va;
    uint64_t experts_desc_va;
    uint64_t router_ids_va;
    uint64_t y_rot_va;
    uint32_t pairs;
    uint32_t x_src_div;
    uint32_t expert_mod;
    uint32_t k_len;
    uint32_t k_pad;
    uint32_t use_swiglu;
    float gate_cap;
    float up_cap;
    uint32_t col_off;
    uint32_t act_off;
};

struct Hix2BatchedHi2MoeArgs {
    uint64_t x_rot_va;
    uint64_t experts_desc_va;
    uint64_t active_experts_va;
    uint64_t expert_offsets_va;
    uint64_t expert_pairs_va;
    uint64_t num_active_va;
    uint64_t out_f16_va;
    uint32_t out_stride;
    uint32_t max_row_tiles;
    uint32_t pad0;
    uint32_t pad1;
};

/* -------------------------------------------------------------------------
 * HI2 v5.0 (hi2v5) ABI (R_GROUP=64 uniform blocks, byte-lane 2/3/4 + plain8)
 * ------------------------------------------------------------------------- */
#define HIX2_HI2V5_R_GROUP          64u
#define HIX2_HI2V5_FLAG_PLAIN8_ONLY (1u << 0)
#define HIX2_HI2V5_FLAG_UNIFORM_NB  (1u << 1)

#define HIX2_ACT_SWIGLU_NONE        0u
#define HIX2_ACT_SWIGLU_SOFTCAPPED  1u
#define HIX2_ACT_SWIGLU_PLAIN       2u /* standard silu(gate) * up (Qwen4) */

#define HIX2_V5_CB2_I8_DEFAULT      0x7F26DA81u
#define HIX2_V5_CB3_I8_POS_DEFAULT  0x7F4F2D0Eu
#define HIX2_V5_CB3_I8_NEG_DEFAULT  0x81B1D3F2u

struct Hix2Hi2V5Desc {
    uint64_t codes_va;         /* K-first block-transposed words: block g at block_off[g], layout [wr, 64] */
    uint64_t block_off_va;     /* uint32_t[G_R + 1] word offsets into codes_va (each block padded to 64 rows) */
    uint64_t block_nbits_va;   /* uint8_t[G_R] bit-width in {2, 3, 4, 8} per 64-row block */
    uint64_t row_scale_va;     /* float[r_total] pre-folded scale */
    uint64_t inv_col_scale_va; /* optional uint16_t[k_cols] fp16 (0 if absent; mandatory 0 on MoE w13) */
    uint32_t cb2_i8;           /* 4x int8 LE: default 0x7F26DA81 */
    uint32_t cb3_i8_pos;       /* 4x int8 [cb3[4], cb3[5], cb3[6], cb3[7]]: default 0x7F4F2D0E */
    uint32_t cb3_i8_neg;       /* 4x int8 [cb3[3], cb3[2], cb3[1], cb3[0]]: default 0x81B1D3F2 */
    uint32_t cb4_i8[4];        /* 16x int8 LE: ascending levels */
    uint32_t r_total;          /* logical output rows R */
    uint32_t k_cols;           /* logical input cols K (multiple of rot_in) */
    uint16_t rot_in;           /* 128, 256, or 512 */
    uint16_t rot_out;          /* 1 or 128 */
    uint32_t flags;            /* HIX2_HI2V5_FLAG_* | (uniform_nbits << 8) */
    uint32_t col_off;          /* global K shard offset for SEED_COL */
    uint32_t row_off;          /* global R shard offset for SEED_ROW */
    uint32_t pad;
};

struct Hix2FwhtQuantI8Args {
    uint64_t x_va;
    uint64_t inv_col_scale_va;
    uint64_t experts_desc_va;
    uint64_t router_ids_va;
    uint64_t out_i8_va;
    uint64_t out_sc_va;
    uint32_t n_rows;
    uint32_t x_src_div;
    uint32_t expert_mod;
    uint32_t k_cols;
    uint32_t rot_in;
    uint32_t swiglu_mode;
    float gate_cap;
    float up_cap;
    uint32_t col_off;
    uint32_t seed;
};

struct Hix2UnrotOut128Args {
    uint64_t in_va;
    uint64_t out_va;
    uint32_t m_tokens;
    uint32_t n_cols;
    uint32_t row_off;
    uint32_t seed;
    uint32_t is_f32;
    uint32_t out_stride;
};

struct Hix2V5GemvA8Args {
    uint64_t x_i8_va;
    uint64_t x_sc_va;
    uint64_t desc_va;
    uint64_t router_ids_va;
    uint64_t out_va;
    uint32_t m_tokens;
    uint32_t out_stride;
    uint32_t expert_mod;
    uint32_t x_src_div;
    uint32_t out_f32;
    uint32_t use_slc;
};

struct Hix2V5GemmA8Args {
    uint64_t x_i8_va;
    uint64_t x_sc_va;
    uint64_t sorted_ids_va;
    uint64_t cta_info_va;
    uint64_t num_ctas_va;
    uint64_t descs_va;
    uint64_t out_va;        /* out_f16/out_f32 (normal) or int32_t partial[split_k, pairs, out_stride] (split_k) */
    uint32_t pairs;
    uint32_t x_src_div;
    uint32_t out_stride;
    uint32_t expert_mod;
    uint32_t out_f32;
    uint32_t split_k;       /* 0 or 1 = normal, >1 = K slices for hix2_v5_gemm_a8_splitk */
};

struct Hix2V5SplitKReduceArgs {
    uint64_t partial_va;    /* int32_t[split_k, m_tokens, r_total] */
    uint64_t row_scale_va;  /* float[r_total] */
    uint64_t x_sc_va;       /* float[m_tokens] */
    uint64_t out_va;        /* uint16_t or float [m_tokens, out_stride] */
    uint32_t m_tokens;
    uint32_t r_total;
    uint32_t out_stride;
    uint32_t split_k;
    uint32_t out_f32;
    uint32_t pad;
};

struct Hix2V5GemvA8ConvSiluArgs {
    uint64_t x_i8_va;
    uint64_t x_sc_va;
    uint64_t desc_va;
    uint64_t out_va;
    uint64_t conv_w_va;
    uint64_t conv_state_vas[4];
    uint32_t m_tokens;
    uint32_t out_stride;
    uint32_t kernel_size;
    uint32_t update_state;
    uint32_t use_slc;
    uint32_t batched_slots;
};

struct Hix2MoeUniqueGroup {
    uint32_t eid;
    uint32_t count;      /* 1 .. 8 */
    uint8_t xrow[8];     /* source token row (pid / top_k) */
    uint8_t out_pid[8];  /* output pair index pid */
};

struct Hix2V5GemvA8GroupedArgs {
    uint64_t x_i8_va;
    uint64_t x_sc_va;
    uint64_t desc_va;
    uint64_t groups_va;   /* Hix2MoeUniqueGroup[pairs] */
    uint64_t num_uniq_va; /* uint32_t[1] */
    uint64_t out_va;
    uint32_t out_stride;
    uint32_t out_f32;
    uint32_t use_slc;
    uint32_t x_is_pid;    /* 0 = use grp.xrow[m], 1 = use grp.out_pid[m] */
};

/* -------------------------------------------------------------------------
 * HI2 v6.0 / v6.1 (hi2v6) ABI (16x16 tiles, 33 u24_trellis/plain codecs, outer_svh, optional blk_scale)
 * ------------------------------------------------------------------------- */
#define HIX2_HI2V6_TILE_H           16u
#define HIX2_HI2V6_TILE_W           16u
#define HIX2_HI2V6_FLAG_SOA             (1u << 0)
#define HIX2_HI2V6_FLAG_HAS_CB3         (1u << 1)
#define HIX2_HI2V6_FLAG_OUTER_SVH       (1u << 2)
#define HIX2_HI2V6_FLAG_APPLY_RS        (1u << 3) /* apply row_scale in GEMV/GEMM epilogue */
#define HIX2_HI2V6_FLAG_HAS_BLK_SCALE   (1u << 4) /* blk_scale_va != 0 (HI2 v6.1) */

struct Hix2Hi2V6Desc {
    uint64_t codes_va;       /* SoA int32[n_rt, n_words, n_kt] or AoS tile words */
    uint64_t tile_off_va;    /* 0 if SoA; else uint32_t[n_rt * n_kt + 1] */
    uint64_t tile_cid_va;    /* 0 if SoA; else uint8_t[n_rt * n_kt] */
    uint64_t row_scale_va;   /* float[r_total] */
    uint32_t cb3_a_words[2]; /* 8x int8 packed LE */
    uint32_t cb3_b_words[2]; /* 8x int8 packed LE */
    uint32_t r_total;        /* logical output rows R (multiple of 16) */
    uint32_t k_cols;         /* logical input cols K (multiple of 16 and rot_in) */
    int32_t  uniform_cid;    /* 0..32 if uniform SoA, -1 if mixed */
    uint32_t n_words;        /* words per tile if uniform_cid >= 0, else 0 */
    uint16_t rot_in;         /* 128, 256, or 512 */
    uint16_t rot_out;        /* 1 or 128 */
    uint32_t flags;          /* HIX2_HI2V6_FLAG_* */
    uint32_t col_off;        /* global K shard offset for SEED_COL */
    uint32_t row_off;        /* global R shard offset for SEED_ROW */
    uint32_t col_seed;       /* column sign-flip PRNG seed (default HIX2_SEED_COL) */
    uint32_t row_seed;       /* row sign-flip PRNG seed (default HIX2_SEED_ROW) */
    uint64_t blk_scale_va;   /* 0 if v6.0; else uint16_t (FP16) [r_total, k_cols / blk_k] */
    uint32_t blk_k;          /* 0 if v6.0; else block K size (positive multiple of rot_in) */
    uint32_t _pad;
};

struct Hix2V6MulRowScaleArgs {
    uint64_t inout_va;     /* f16 or f32 [m_tokens, out_stride] */
    uint64_t row_scale_va; /* float[n_cols] */
    uint32_t m_tokens;
    uint32_t n_cols;
    uint32_t out_stride;
    uint32_t is_f32;
};

struct Hix2V6MulRowScaleMoeArgs {
    uint64_t inout_va;       /* f16 [pairs, n_cols] */
    uint64_t descs_va;       /* Hix2Hi2V6Desc[expert_mod] */
    uint64_t router_ids_va;  /* int32[pairs] */
    uint32_t pairs;
    uint32_t n_cols;
    uint32_t expert_mod;
    uint32_t _pad;
};

/* HI4 v0: W4A4 uniform int4, stage-2 E4M3 groups of g in {16,32},          */
/* per-row fp16 stage-1, asymmetric per-token int4 activations,             */
/* signed-Hadamard-128 rotation. Decoded by v_dot8_i32_i4 (gfx103x only).   */
struct Hix2Hi4GemmArgs {
    uint64_t wq_va;        /* int32 [n_rows, k_cols/8] */
    uint64_t s1_va;        /* f16   [n_rows] */
    uint64_t s2_va;        /* e4m3  [n_rows, k_cols/group] */
    uint64_t sumq_va;      /* int32 [n_rows, k_cols/group] */
    uint64_t aq_va;        /* int32 [m_tokens, k_cols/8] */
    uint64_t sa_va;        /* f32   [m_tokens, k_cols/group] */
    uint64_t zp_va;        /* int32 [m_tokens, k_cols/group] */
    uint64_t out_va;
    uint64_t esc_x_va;     /* f16 [m_tokens, n_esc_cols], or 0 */
    uint64_t esc_w8_va;    /* int8 [n_rows, n_esc_cols], or 0 */
    uint64_t esc_scale_va; /* f16 [n_esc_cols], or 0 */
    uint32_t m_tokens;
    uint32_t n_rows;
    uint32_t k_cols;
    uint32_t ldo;
    uint32_t out_f32;
    uint32_t group;        /* 16 or 32 */
    uint32_t n_esc_cols;
    uint32_t _pad;
};

struct Hix2Hi4PrepSumsArgs {
    uint64_t wq_va;    /* int32 [n_rows, k_cols/8] */
    uint64_t sumq_va;  /* int32 [n_rows, k_cols/group] out */
    uint32_t n_rows;
    uint32_t k_cols;
    uint32_t group;    /* 16 or 32 */
    uint32_t _pad1;
};

struct Hix2Hi4ActQuantArgs {
    uint64_t x_va;      /* f16 [m_tokens, k_cols] */
    uint64_t signs_va;  /* int8 [k_cols/128, 128], or 0 */
    uint64_t aq_va;     /* int32 [m_tokens, k_cols/8] out */
    uint64_t sa_va;     /* f32 [m_tokens, k_cols/group] out */
    uint64_t zp_va;     /* int32 [m_tokens, k_cols/group] out */
    uint32_t m_tokens;
    uint32_t k_cols;
    uint32_t n_blocks;
    uint32_t group;     /* 16 or 32 */
    uint32_t qad;       /* 0 or 1 */
    uint32_t n_esc_cols;
    uint32_t _pad0;
    uint32_t _pad1;
    uint64_t esc_cols_va; /* int32 [n_esc_cols], or 0 */
    uint64_t esc_x_va;    /* f16 [m_tokens, n_esc_cols] out, or 0 */
};

struct Hix2Hi4EscRowsGemmArgs {
    uint64_t esc_rows_va;  /* int32 [n_esc_rows] */
    uint64_t esc_w8_va;    /* int8  [n_esc_rows, k_cols] */
    uint64_t esc_sumq_va;  /* int32 [n_esc_rows, k_cols/group] */
    uint64_t s1_va;        /* f16   [n_rows] */
    uint64_t s2_va;        /* e4m3  [n_rows, k_cols/group] */
    uint64_t aq_va;        /* int32 [m_tokens, k_cols/8] */
    uint64_t sa_va;        /* f32   [m_tokens, k_cols/group] */
    uint64_t zp_va;        /* int32 [m_tokens, k_cols/group] */
    uint64_t out_va;
    uint32_t m_tokens;
    uint32_t n_esc_rows;
    uint32_t n_rows;
    uint32_t k_cols;
    uint32_t ldo;
    uint32_t out_f32;
    uint32_t group;
    uint32_t _pad;
};

struct Hix2Hi4PrepEscSumsArgs {
    uint64_t esc_w8_va;    /* int8  [n_esc_rows, k_cols] */
    uint64_t esc_sumq_va;  /* int32 [n_esc_rows, k_cols/group] out */
    uint32_t n_esc_rows;
    uint32_t k_cols;
    uint32_t group;
    uint32_t _pad;
};

#ifdef __cplusplus
}

static_assert(sizeof(struct Hix2V5GemvA8ConvSiluArgs) == 96, "Hix2V5GemvA8ConvSiluArgs size");
static_assert(sizeof(struct Hix2MoeUniqueGroup) == 24, "Hix2MoeUniqueGroup size");
static_assert(sizeof(struct Hix2V5GemvA8GroupedArgs) == 64, "Hix2V5GemvA8GroupedArgs size");
static_assert(sizeof(struct Hix2Hi2V6Desc) == 104, "Hix2Hi2V6Desc size");
static_assert(sizeof(struct Hix2V6MulRowScaleArgs) == 32, "Hix2V6MulRowScaleArgs size");
static_assert(sizeof(struct Hix2V6MulRowScaleMoeArgs) == 40, "Hix2V6MulRowScaleMoeArgs size");
static_assert(sizeof(struct Hix2Hi4GemmArgs) == 120, "Hix2Hi4GemmArgs size");
static_assert(sizeof(struct Hix2Hi4PrepSumsArgs) == 32, "Hix2Hi4PrepSumsArgs size");
static_assert(sizeof(struct Hix2Hi4ActQuantArgs) == 88, "Hix2Hi4ActQuantArgs size");
static_assert(sizeof(struct Hix2Hi4EscRowsGemmArgs) == 104, "Hix2Hi4EscRowsGemmArgs size");
static_assert(sizeof(struct Hix2Hi4PrepEscSumsArgs) == 32, "Hix2Hi4PrepEscSumsArgs size");
#endif

#endif /* HIX2_QUANT_ABI_H */
