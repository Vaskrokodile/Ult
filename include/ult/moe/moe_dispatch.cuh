#ifndef ULT_MOE_MOE_DISPATCH_CUH
#define ULT_MOE_MOE_DISPATCH_CUH

#include <cstdint>

#include "ult/core/ult_status.h"
#include "ult/core/ult_types.h"

#ifdef __cplusplus
extern "C" {
#endif

/* =========================================================================
 * 1. Zero-Sync 1-Warp Native / W2_G128 Expert Partition
 *    - Single warp (Grid=(1,), Block=(32,)) partitions `topk_ids[0..top_k-1]`
 *      using `is_native[expert_id]` via __ballot_sync + __popc.
 *    - Zero CPU sync, zero __syncthreads(), 100% CUDAGraph-safe.
 *    - Supports top_k in [1..32].
 * ========================================================================= */
ULT_API ult_status_t ult_moe_split_native_w2(
    const int32_t* topk_ids,    /* [top_k] INT32 */
    const uint8_t* is_native,   /* [num_experts] UINT8 (1=Native, 0=W2_G128) */
    int32_t*       nat_ids,     /* [top_k] INT32 output */
    int32_t*       nat_slot,    /* [top_k] INT32 output (original slot 0..top_k-1) */
    int32_t*       d_n_nat,     /* [1] INT32 output */
    int32_t*       w2_ids,      /* [top_k] INT32 output */
    int32_t*       w2_slot,     /* [top_k] INT32 output (original slot 0..top_k-1) */
    int32_t*       d_n_w2,      /* [1] INT32 output */
    int            num_experts,
    int            top_k,
    void*          stream
);

/* =========================================================================
 * 2. Fused Split-Reduce + Gated Shared Expert + HC Combine + Next RMSNorm
 *    (+ Optional BlockQ8_1 Quantization Epilogue)
 *    - Eliminates separate native/w2 merge + reduce + HC combine + RMSNorm.
 *    - `sh_down`, `sh_gate_w`, `cur_bf16` are optional (pass nullptr to skip
 *      shared expert addition).
 *    - `next_w_norm` and `out_xn` are optional (pass nullptr to skip next
 *      RMSNorm); `out_xn_q8_1` is optional (pass nullptr to skip Q8_1 quant).
 * ========================================================================= */
ULT_API ult_status_t ult_moe_reduce_hc_rmsnorm(
    const uint16_t* nat_down,      /* [top_k, n_embd] BF16 */
    const int32_t*  nat_slot,      /* [top_k] INT32 */
    const int32_t*  d_n_nat,       /* [1] INT32 */
    const uint16_t* w2_down,       /* [top_k, n_embd] BF16 */
    const int32_t*  w2_slot,       /* [top_k] INT32 */
    const int32_t*  d_n_w2,        /* [1] INT32 */
    const float*    topk_weights,  /* [top_k] FP32 */
    const uint16_t* sh_down,       /* [n_embd] BF16 (nullable) */
    const float*    sh_gate_w,     /* [n_embd] FP32 (nullable) */
    const uint16_t* cur_bf16,      /* [n_embd] BF16 (nullable) */
    uint16_t*       res_hc,        /* [hc, n_embd] BF16 (in-place update) */
    const float*    ffn_inject,    /* [hc] FP32 */
    const uint16_t* next_w_norm,   /* [hc, n_embd] BF16 (nullable) */
    uint16_t*       out_xn,        /* [hc, n_embd] BF16 (nullable) */
    BlockQ8_1*      out_xn_q8_1,   /* [hc * (n_embd/32)] BlockQ8_1 (nullable) */
    int             hc,
    int             top_k,
    int             n_embd,
    float           eps,
    void*           stream
);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* ULT_MOE_MOE_DISPATCH_CUH */
