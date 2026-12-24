#ifndef ULT_RUNTIME_LFM_OPS_BATCH_CUH
#define ULT_RUNTIME_LFM_OPS_BATCH_CUH

#include "ult/core/ult_types.h"

#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>

namespace ult::runtime::ops {

void launch_embed_lookup_q6k_soa_batch(
    const uint8_t* embd_soa,
    const int32_t* d_toks,
    uint16_t*      out_bf16,
    int            n_embd,
    int            vocab_size,
    size_t         row_stride,
    int            M,
    cudaStream_t   s
);

void launch_embed_lookup_q6k_soa_batch_rmsnorm_q8_1(
    const uint8_t* embd_soa,
    const int32_t* d_toks,
    const float*   w_next_f32,
    uint16_t*      out_bf16,
    BlockQ8_1*     out_q8,
    int            n_embd,
    int            vocab_size,
    size_t         row_stride,
    float          eps,
    int            M,
    cudaStream_t   s
);

void launch_rmsnorm_f32w_q8_1_batch(
    const uint16_t* x,
    const float*    w,
    BlockQ8_1*      out_q8,
    int             n,
    float           eps,
    int             M,
    cudaStream_t    s
);

void launch_res_rmsnorm_f32w_q8_1_batch(
    const uint16_t* a,
    const uint16_t* b,
    const float*    w,
    uint16_t*       out_res,
    BlockQ8_1*      out_q8,
    int             n,
    float           eps,
    int             M,
    cudaStream_t    s
);

void launch_postnorm_res_rmsnorm_f32w_q8_1_batch(
    const uint16_t* a,
    const uint16_t* b,
    const float*    w_post,
    const float*    w_next,
    uint16_t*       out_res,
    BlockQ8_1*      out_q8,
    int             n,
    float           eps,
    int             M,
    cudaStream_t    s
);

void launch_fused_qkv_gate_gemv_m4(
    const BlockQ4_K* wq,
    const BlockQ4_K* wk,
    const void*      wv,
    int              wv_is_q6k_soa,
    const BlockQ4_K* wgate,
    const BlockQ8_1* xq,
    uint16_t*        out_q,
    uint16_t*        out_k,
    uint16_t*        out_v,
    uint16_t*        out_gate,
    int              dim_q,
    int              dim_kv,
    int              dim_gate,
    int              K,
    int              M,
    cudaStream_t     s
);

void launch_q4k_swiglu_q8_1_m4(
    const BlockQ4_K* wg,
    const BlockQ4_K* wu,
    const BlockQ8_1* xq,
    BlockQ8_1*       out_q8,
    int              out_features,
    int              K,
    int              M,
    cudaStream_t     s
);

/* Single-weight-read M in [1..8] fused QKV+Gate & SwiGLU->Q8_1 (K <= 2048). */
void launch_fused_qkv_gate_gemv_m8(
    const BlockQ4_K* wq,
    const BlockQ4_K* wk,
    const void*      wv,
    int              wv_is_q6k_soa,
    const BlockQ4_K* wgate,
    const BlockQ8_1* xq,
    uint16_t*        out_q,
    uint16_t*        out_k,
    uint16_t*        out_v,
    uint16_t*        out_gate,
    int              dim_q,
    int              dim_kv,
    int              dim_gate,
    int              K,
    int              M,
    cudaStream_t     s
);

void launch_q4k_swiglu_q8_1_m8(
    const BlockQ4_K* wg,
    const BlockQ4_K* wu,
    const BlockQ8_1* xq,
    BlockQ8_1*       out_q8,
    int              out_features,
    int              K,
    int              M,
    cudaStream_t     s
);

/* Single-weight-read M in [1..16] fused QKV+Gate & SwiGLU->Q8_1 (K <= 2048). */
void launch_fused_qkv_gate_gemv_m16(
    const BlockQ4_K* wq,
    const BlockQ4_K* wk,
    const void*      wv,
    int              wv_is_q6k_soa,
    const BlockQ4_K* wgate,
    const BlockQ8_1* xq,
    uint16_t*        out_q,
    uint16_t*        out_k,
    uint16_t*        out_v,
    uint16_t*        out_gate,
    int              dim_q,
    int              dim_kv,
    int              dim_gate,
    int              K,
    int              M,
    cudaStream_t     s
);

void launch_q4k_swiglu_q8_1_m16(
    const BlockQ4_K* wg,
    const BlockQ4_K* wu,
    const BlockQ8_1* xq,
    BlockQ8_1*       out_q8,
    int              out_features,
    int              K,
    int              M,
    cudaStream_t     s
);

void launch_shortconv_gated_q8_1_ring_batch(
    const uint16_t* bcx,
    const float*    w_conv,
    float*          state,
    float*          snap_out,
    float*          bx_out,
    BlockQ8_1*      out_q8,
    int             base_pos,
    int             H,
    int             L,
    int             M,
    cudaStream_t    s
);

void launch_shortconv_rollback_replay(
    const float* snap_in,
    const float* bx_in,
    float*       state,
    int          base_pos,
    int          H,
    int          L,
    int          n_accept,
    cudaStream_t s
);

void launch_qk_norm_rope_lut_kv_batch(
    uint16_t*       q_bf16,
    const uint16_t* k_bf16,
    const uint16_t* v_bf16,
    const float*    q_norm,
    const float*    k_norm,
    const float2*   rope_lut,
    uint16_t*       k_cache,
    uint16_t*       v_cache,
    int             base_pos,
    int             max_ctx,
    int             n_q,
    int             n_kv,
    int             hd,
    float           eps,
    int             M,
    cudaStream_t    s,
    int             kv_cap = 0,
    int             kv_ring_mask = 0
);

void launch_qk_norm_rope_lut_kv_batch_q8(
    uint16_t*       q_bf16,
    const uint16_t* k_bf16,
    const uint16_t* v_bf16,
    const float*    q_norm,
    const float*    k_norm,
    const float2*   rope_lut,
    int8_t*         k_cache_q8,
    int8_t*         v_cache_q8,
    uint16_t*       k_scale,
    uint16_t*       v_scale,
    int             base_pos,
    int             max_ctx,
    int             n_q,
    int             n_kv,
    int             hd,
    float           eps,
    int             M,
    cudaStream_t    s,
    int             kv_cap = 0,
    int             kv_ring_mask = 0
);

/* Wave 36: KV-only norm/RoPE cache write (skips Q when fused into FlashAttn TC Q-prologue). */
void launch_kv_norm_rope_lut_batch(
    const uint16_t* k_bf16,
    const uint16_t* v_bf16,
    const float*    k_norm,
    const float2*   rope_lut,
    uint16_t*       k_cache,
    uint16_t*       v_cache,
    int             base_pos,
    int             max_ctx,
    int             n_q,
    int             n_kv,
    int             hd,
    float           eps,
    int             M,
    cudaStream_t    s,
    int             kv_cap = 0,
    int             kv_ring_mask = 0
);

void launch_kv_norm_rope_lut_batch_q8(
    const uint16_t* k_bf16,
    const uint16_t* v_bf16,
    const float*    k_norm,
    const float2*   rope_lut,
    int8_t*         k_cache_q8,
    int8_t*         v_cache_q8,
    uint16_t*       k_scale,
    uint16_t*       v_scale,
    int             base_pos,
    int             max_ctx,
    int             n_q,
    int             n_kv,
    int             hd,
    float           eps,
    int             M,
    cudaStream_t    s,
    int             kv_cap = 0,
    int             kv_ring_mask = 0
);

void launch_gqa_causal_batch_f16_q8_1(
    const uint16_t* q_bf16,
    const uint16_t* k_cache,
    const uint16_t* v_cache,
    const uint16_t* attn_gate_bf16,
    BlockQ8_1*      out_q8,
    int             base_pos,
    int             max_ctx,
    int             n_q,
    int             n_kv,
    int             hd,
    int             swa_window,
    float           scale,
    int             M,
    cudaStream_t    s,
    int             kv_cap = 0,
    int             kv_ring_mask = 0
);

void launch_gqa_causal_batch_q8_q8_1(
    const uint16_t* q_bf16,
    const int8_t*   k_cache_q8,
    const int8_t*   v_cache_q8,
    const uint16_t* k_scale,
    const uint16_t* v_scale,
    const uint16_t* attn_gate_bf16,
    BlockQ8_1*      out_q8,
    int             base_pos,
    int             max_ctx,
    int             n_q,
    int             n_kv,
    int             hd,
    int             swa_window,
    float           scale,
    int             M,
    cudaStream_t    s,
    int             kv_cap = 0,
    int             kv_ring_mask = 0
);

void launch_argmax_bf16_batch(
    const uint16_t* logits_bf16,
    int32_t*        out_toks,
    int             vocab_size,
    int             M,
    cudaStream_t    s
);

} /* namespace ult::runtime::ops */

#endif /* ULT_RUNTIME_LFM_OPS_BATCH_CUH */
