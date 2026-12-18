#ifndef ULT_ATTN_GQA_SPLITK_CUH
#define ULT_ATTN_GQA_SPLITK_CUH

#include <cstdint>

#include "ult/core/ult_status.h"
#include "ult/core/ult_types.h"

#ifdef __cplusplus
extern "C" {
#endif

/* =========================================================================
 * 1. Non-Divergent RoPE + Symmetric INT8 Paged KV Cache Write
 *    - Applies RoPE to Q [num_q_heads, head_dim] and K [num_kv_heads, head_dim]
 *      at token position `pos` (int64_t offsets safe past 128K).
 *    - Quantizes K and V into symmetric INT8 paged KV cache:
 *        k_cache: [num_pages, page_size, num_kv_heads, head_dim] int8_t
 *        v_cache: [num_pages, page_size, num_kv_heads, head_dim] int8_t
 *        k_scale: [num_pages, page_size, num_kv_heads]           float
 *        v_scale: [num_pages, page_size, num_kv_heads]           float
 *    - ZERO divergent __syncthreads() (all threads participate unconditionally).
 * ========================================================================= */
ULT_API ult_status_t ult_attn_rope_kv_write_i8(
    const uint16_t* q_in_bf16,
    const uint16_t* k_in_bf16,
    const uint16_t* v_in_bf16,
    const float*    rope_cos,
    const float*    rope_sin,
    const int32_t*  block_table,
    uint16_t*       q_out_bf16,
    int8_t*         k_cache_i8,
    int8_t*         v_cache_i8,
    float*          k_scale_f32,
    float*          v_scale_f32,
    int             num_q_heads,
    int             num_kv_heads,
    int             head_dim,
    int             rope_dim,
    int             page_size,
    int             pos,
    void*           stream
);

/* =========================================================================
 * 2. GQA-Shared Split-KV LDG.E.128 + 4x __dp4a INT8 Paged Decode Attention
 *    - FlashInfer / fattn-vec inspired 2-stage split-KV decode with lossless
 *      softmax V-skip (threshold exp(-18) < 1.5e-8).
 *    - Supports head_dim in {64, 128, 256}, arbitrary GQA ratio (1..16),
 *      and int64_t KV offsets safe past 128K context.
 *    - Workspace sizes:
 *        partial_out: [num_q_heads, num_splits, head_dim] float
 *        partial_m:   [num_q_heads, num_splits]           float
 *        partial_l:   [num_q_heads, num_splits]           float
 * ========================================================================= */
ULT_API ult_status_t ult_attn_gqa_paged_splitk_i8(
    const uint16_t* q_bf16,
    const int8_t*   k_cache_i8,
    const int8_t*   v_cache_i8,
    const float*    k_scale_f32,
    const float*    v_scale_f32,
    const int32_t*  block_table,
    float*          partial_out,
    float*          partial_m,
    float*          partial_l,
    uint16_t*       out_bf16,
    int             num_q_heads,
    int             num_kv_heads,
    int             head_dim,
    int             page_size,
    int             seq_len,
    int             num_splits,
    float           scale,
    void*           stream
);

/* =========================================================================
 * 3. 64-Token Super-Page Quest Scout (dp4a(q_pos, k_max) + dp4a(q_neg, k_min))
 *    - `ult_attn_quest_build_bounds_64`: Builds per-super-page (64 tokens)
 *      INT8 min/max K envelopes + FP32 scale from paged INT8 K cache.
 *    - `ult_attn_quest_scout_64`: Scores all super-pages via exact Quest
 *      dp4a upper bound and selects Top-K super-pages (always including
 *      the most recent super-page).
 * ========================================================================= */
ULT_API ult_status_t ult_attn_quest_build_bounds_64(
    const int8_t*  k_cache_i8,
    const float*   k_scale_f32,
    const int32_t* block_table,
    int8_t*        k_min_i8,
    int8_t*        k_max_i8,
    float*         k_sp_scale_f32,
    int            num_kv_heads,
    int            head_dim,
    int            page_size,
    int            seq_len,
    void*          stream
);

ULT_API ult_status_t ult_attn_quest_scout_64(
    const uint16_t* q_bf16,
    const int8_t*   k_min_i8,
    const int8_t*   k_max_i8,
    const float*    k_sp_scale_f32,
    float*          sp_scores_out,
    int32_t*        top_pages_out,
    int             num_q_heads,
    int             num_kv_heads,
    int             head_dim,
    int             num_super_pages,
    int             top_k_pages,
    void*           stream
);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* ULT_ATTN_GQA_SPLITK_CUH */
