#ifndef ULT_RUNTIME_LFM_OPS_PREFILL_CUH
#define ULT_RUNTIME_LFM_OPS_PREFILL_CUH

#include "ult/core/ult_types.h"

#include <cstdint>
#include <cuda_runtime.h>

namespace ult::runtime::ops {

/* Fused BF16 Gate * SiLU(Up) -> Direct BlockQ8_1 (eliminates BF16 HBM round-trip + quantize pass). */
void launch_silu_mul_q8_1_batch(
    const uint16_t* gate_bf16,
    const uint16_t* up_bf16,
    BlockQ8_1*      out_q8,
    int             M,
    int             I,
    cudaStream_t    s
);

/* Register-resident chunked ShortConv (M <= 64): loads (L-1) ring state into registers ONCE,
 * processes all M tokens in registers, quantizes directly to BlockQ8_1, stores final state ONCE. */
void launch_shortconv_gated_q8_1_ring_chunk(
    const uint16_t* bcx,
    const float*    w_conv,
    float*          state,
    BlockQ8_1*      out_q8,
    int             base_pos,
    int             H,
    int             L,
    int             M,
    cudaStream_t    s
);

/* Tiled Flash-Style Causal GQA Prefill (Bq=8 query warps sharing Bkv=32 FP16 K/V tiles in SMEM)
 * with SWA, optional attn_gate, and fused BlockQ8_1 epilogue. Returns false if hd not in {64, 128}. */
bool launch_gqa_prefill_flash_f16_q8_1(
    const uint16_t* q_bf16,
    const uint16_t* k_cache_f16,
    const uint16_t* v_cache_f16,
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

bool launch_gqa_prefill_flash_q8_q8_1(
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

} /* namespace ult::runtime::ops */

#endif /* ULT_RUNTIME_LFM_OPS_PREFILL_CUH */
