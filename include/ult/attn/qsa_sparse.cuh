#ifndef ULT_ATTN_QSA_SPARSE_CUH
#define ULT_ATTN_QSA_SPARSE_CUH

#include <cstdint>

#include "ult/core/ult_status.h"
#include "ult/core/ult_types.h"

#ifdef __cplusplus
extern "C" {
#endif

/* =========================================================================
 * 1. Fixed Qwen4 QSA 2-Level Hierarchical Indexer (CUDAGraph-safe d_pos)
 *    - Guarantees 16/16 recent tail inclusion placed immediately after
 *      `n_sel_tokens = n_sel_blocks * 8`, NEVER truncated (works for both
 *      qsa_top_k=2048 and qsa_top_k=512, across ctx=512..131072+).
 *    - Zero duplicate indices, all indices strictly in [0 .. seq_len-1].
 *    - Uses int64_t offsets throughout (safe past 128K).
 * ========================================================================= */
ULT_API ult_status_t ult_qsa_indexer_select_dpos(
    const uint16_t* q_idx_bf16,      /* [4, 128] BF16 */
    const int8_t*   k_pool_int8,     /* [max_blocks, 128] INT8 (kpool=4) */
    const float*    k_pool_scale,    /* [max_blocks] FP32 */
    const int8_t*   k_super_int8,    /* [max_super, 128] INT8 (kpool=16) */
    const float*    k_super_scale,   /* [max_super] FP32 */
    const int32_t*  d_pos,           /* [1] INT32 (current token pos = seq_len - 1) */
    int8_t*         q_int8_buf,      /* [4, 128] INT8 scratch */
    float*          q_scale_buf,     /* [4] FP32 scratch */
    int32_t*        top_super_buf,   /* [1024] INT32 scratch */
    int32_t*        sel_tokens_out,  /* [>= qsa_top_k + 32] INT32 output */
    int32_t*        d_n_sel_out,     /* [1] INT32 output */
    int             qsa_top_k,       /* e.g., 2048 or 512 */
    void*           stream
);

/* =========================================================================
 * 2. Qwen4 QSA Group-32 Symmetric INT4 KV Decode (GQA 8:1 Shared-KV)
 *    - Stage 0: Q/K RMSNorm + Partial RoPE + Group-32 INT4 KV Cache Write
 *               at d_pos[0] + even/odd-interleaved INT8 Q quantization.
 *    - Stage 1: GQA 8:1 Shared-KV Split-KV Flash-Decode (LDG.E.128 + dp4a).
 *    - Stage 2: Online softmax combine + sigmoid(gate) BF16 epilogue.
 *    - Supports n_head_q = n_head_kv * 8, head_dim = 256, int64_t KV offsets.
 * ========================================================================= */
ULT_API ult_status_t ult_qsa_decode_int4_dpos(
    const uint16_t* q_in_bf16,       /* [n_head_q, 256] BF16 */
    const uint16_t* k_in_bf16,       /* [n_head_kv, 256] BF16 */
    const uint16_t* v_in_bf16,       /* [n_head_kv, 256] BF16 */
    const uint16_t* gate_bf16,       /* [n_head_q, 256] BF16 */
    const float*    q_norm_w,        /* [256] FP32 */
    const float*    k_norm_w,        /* [256] FP32 */
    const float*    rope_cos,        /* [max_seq, rope_dim/2] FP32 */
    const float*    rope_sin,        /* [max_seq, rope_dim/2] FP32 */
    const int32_t*  d_pos,           /* [1] INT32 */
    const int32_t*  sel_tokens,      /* [>= n_sel] INT32 */
    const int32_t*  d_n_sel,         /* [1] INT32 */
    int32_t*        q_i8_even_buf,   /* [n_head_q, 32] INT32 scratch */
    int32_t*        q_i8_odd_buf,    /* [n_head_q, 32] INT32 scratch */
    int32_t*        q_sum8_buf,      /* [n_head_q, 32] INT32 scratch */
    float*          q_scale_buf,     /* [n_head_q, 8]  FP32 scratch */
    uint8_t*        k_int4_cache,    /* [max_seq, n_head_kv, 128] UINT8 */
    uint8_t*        v_int4_cache,    /* [max_seq, n_head_kv, 128] UINT8 */
    uint16_t*       k_scale_f16,     /* [max_seq, n_head_kv, 8] UINT16 (FP16) */
    uint16_t*       v_scale_f16,     /* [max_seq, n_head_kv, 8] UINT16 (FP16) */
    float*          partial_out,     /* [n_head_q, n_splits, 256] FP32 scratch */
    float*          partial_m,       /* [n_head_q, n_splits] FP32 scratch */
    float*          partial_l,       /* [n_head_q, n_splits] FP32 scratch */
    uint16_t*       out_bf16,        /* [n_head_q, 256] BF16 output */
    int             n_head_q,
    int             n_head_kv,
    int             rope_dim,
    int             n_splits,
    float           eps,
    float           kq_scale,
    void*           stream
);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* ULT_ATTN_QSA_SPARSE_CUH */
