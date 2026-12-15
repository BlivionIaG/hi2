#ifndef HIX2_COMMON_ABI_H
#define HIX2_COMMON_ABI_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define HIX2_WAVE 32u

#define HIX2_DENSE_MODE_FP16  0u
#define HIX2_DENSE_MODE_W8A16 1u

/*
 * Megakernel cross-CTA barrier buffer geometry & bounded-spin abort contract.
 * Striped barrier uses ctr[0..255] (256 u32s = 1024 B) and gen[0..112].
 * Word 128 in gen (byte offset 512) sits on its own cacheline and holds the
 * persistent abort flag (0 = ok, 1 = timeout/abort).
 */
#define HIX2_MEGA_SYNC_WORDS        256u
#define HIX2_MEGA_SYNC_BYTES        (HIX2_MEGA_SYNC_WORDS * 4u)
#define HIX2_MEGA_ABORT_WORD_OFF    128u
#define HIX2_MEGA_ABORT_BYTE_OFF    (HIX2_MEGA_ABORT_WORD_OFF * 4u)
#define HIX2_MEGA_BARRIER_MAX_SPINS 50000000u

struct Hix2PingArgs {
    uint64_t out_va;
    uint64_t val;
};

struct Hix2RmsNormArgs {
    uint64_t x0_va;
    uint64_t x1_va;
    uint64_t weight_va;
    uint64_t out_f16_va;
    uint64_t out_f32_va;
    uint32_t m_tokens;
    uint32_t hidden_size;
    float eps;
    uint32_t pad;
};

struct Hix2DenseGemvArgs {
    uint64_t x_va;
    uint64_t w_va;
    uint64_t out_f16_va;
    uint64_t out_f32_va;
    uint32_t m_tokens;
    uint32_t n_rows;
    uint32_t k_cols;
    uint32_t use_slc;
};

struct Hix2MoeAccumArgs {
    uint64_t expert_outs_va;
    uint64_t topk_weights_va;
    uint64_t out_f32_va;
    uint32_t m_tokens;
    uint32_t hidden_size;
    uint32_t top_k;
    uint32_t pad;
};

struct Hix2MoeWeightedSumF32Args {
    uint64_t expert_outs_va;
    uint64_t router_wts_va;
    uint64_t out_f32_va;
    uint32_t m_tokens;
    uint32_t hidden_size;
    uint32_t top_k;
    uint32_t pad;
};

#define HIX2_PREFILL_MAX_GEMM_SEG 6u

struct Hix2DenseGemmSeg {
    uint64_t x_va;
    uint64_t w_va;
    uint64_t out_va;
    uint32_t g_begin;
    uint32_t g_end;
    uint32_t n_rows;
    uint32_t ldx;
    uint32_t ldo;
    uint32_t out_f32;
};

struct Hix2DenseGemmArgs {
    struct Hix2DenseGemmSeg seg[HIX2_PREFILL_MAX_GEMM_SEG];
    uint32_t m_tokens;
    uint32_t k_cols;
    uint32_t n_seg;
    uint32_t pad;
};

#define HIX2_MAX_BATCH_DECODE      8u
#define HIX2_BATCHED_DENSE_MAX_SEGS 8u

struct Hix2BatchedDenseSeg {
    uint64_t x_va;
    uint64_t w_va;
    uint64_t w_scale_va; /* 0 = FP16 weights; non-zero = W8A16 u8-biased-128 + FP32 row scale */
    uint64_t out_va;
    uint32_t n_rows;
    uint32_t ldx;
    uint32_t ldo;
    uint32_t out_f32;
};

struct Hix2BatchedDenseMultiArgs {
    struct Hix2BatchedDenseSeg segs[HIX2_BATCHED_DENSE_MAX_SEGS];
    uint32_t num_segs;
    uint32_t m_batch;
    uint32_t k_cols;
    uint32_t use_slc;
};

struct Hix2SoftcapArgmaxArgs {
    uint64_t logits_va;
    uint64_t out_tok_va;
    uint32_t vocab_size;
    float softcap;
};

struct Hix2SoftcapArgmaxValArgs {
    uint64_t logits_va;
    uint64_t out_val_va;
    uint64_t out_idx_va;
    uint32_t vocab_size;
    float softcap;
};

struct Hix2BatchedSoftcapArgmaxArgs {
    uint64_t logits_va;
    uint64_t out_tok_va;
    uint32_t m_batch;
    uint32_t vocab_size;
    float softcap;
    uint32_t pad;
};

struct Hix2SoftcapArgmaxPartArgs {
    uint64_t logits_va;
    uint64_t part_val_va;
    uint64_t part_idx_va;
    uint32_t vocab_size;
    float softcap;
};

struct Hix2SoftcapArgmaxFinalArgs {
    uint64_t part_val_va;
    uint64_t part_idx_va;
    uint64_t out_tok_va;
    uint64_t out_val_va;
    uint32_t num_parts;
    uint32_t pad;
};

struct Hix2CopyF32Args {
    uint64_t src_va;
    uint64_t dst_va;
    uint32_t count;
    uint32_t pad;
};

struct Hix2CopyBytesU32Args {
    uint64_t src_va;
    uint64_t dst_va;
    uint32_t count_u32;
    uint32_t pad;
};

struct Hix2BatchCopyDesc {
    uint64_t src_va;
    uint64_t dst_va;
    uint32_t count_u32;
    uint32_t pad;
};

struct Hix2BatchCopyArgs {
    uint64_t descs_va;
    uint32_t num_descs;
    uint32_t pad;
};

struct Hix2SampleLogitsArgs {
    uint64_t logits_va;
    uint64_t out_tok_va;
    uint32_t vocab_size;
    uint32_t top_k;
    float softcap;
    float temperature;
    float top_p;
    float rand_u01;
};

/* -------------------------------------------------------------------------
 * Bare-Metal Single-Process TP=2,4 Push-Only P2P Collective ABI
 * ------------------------------------------------------------------------- */
enum {
    HIX2_TP_MAX_WORLD = 8u,
    HIX2_AR_FLAG_PAGE = 4096u,
    HIX2_AR_REC_LIVE  = 2u,
    HIX2_AR_REC_SEEN  = 4u,
};

#define HIX2_AR_SLOW_MS  2000ull
#define HIX2_AR_PROBE_MS 1000ull
#define HIX2_AR_LOST_MS  10000ull
#define HIX2_AR_WAIT_MS  60000ull

struct Hix2P2pState {
    uint64_t peer_stage_va[HIX2_TP_MAX_WORLD];
    uint64_t peer_flags_va[HIX2_TP_MAX_WORLD];
    uint64_t arrive_va;
    uint64_t seq_va;
    uint64_t timeout_va;
    uint64_t report_va;
    uint64_t max_bytes;
    uint64_t wait_ticks;
    uint64_t ticks_per_ms;
    uint32_t rank;
    uint32_t world;
    uint32_t pace;
    uint32_t pad;
};

struct Hix2P2pAllReduceArgs {
    uint64_t p2p_state_va;
    uint64_t in_va;
    uint64_t out_va;
    uint32_t n_elems;
    uint32_t n_blocks;
    uint32_t dtype; /* 0 = fp16, 1 = fp32 */
    uint32_t pad;
};

struct Hix2P2pArgmaxArgs {
    uint64_t p2p_state_va;
    uint64_t in_val_va;
    uint64_t in_idx_va;
    uint64_t out_idx_va;
    uint32_t n_rows;
    uint32_t n_blocks;
    uint32_t vocab_offset;
    uint32_t pad;
};

struct Hix2ZeroU32Args {
    uint64_t va;
    uint32_t n_words;
    uint32_t pad;
};

#if !defined(__HIP_DEVICE_COMPILE__) && !defined(__HIP__)
struct Hix2BlitCopyArgs {
    uint64_t dst_va;
    uint64_t src_va;
    uint64_t nbytes;
};
#endif

typedef struct {
    uint64_t dst_va;
    uint64_t src_va;
    uint64_t nbytes;
    uint64_t flags;   /* reserved (0) */
} Hix2BlitDesc; /* 32 bytes */

typedef struct {
    uint64_t descs_va;   /* pointer to Hix2BlitDesc[max_descs] */
    uint64_t count_va;   /* 0 => copy max_descs entries; non-zero => device reads uint32_t count = min(*count_va, max_descs) */
    uint32_t max_descs;
    uint32_t pad;
} Hix2BlitBatchArgs; /* 24 bytes */

#ifdef __cplusplus
}

static_assert(sizeof(Hix2BlitDesc) == 32, "Hix2BlitDesc size");
#endif

#endif /* HIX2_COMMON_ABI_H */
