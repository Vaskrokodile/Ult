#ifndef ULT_MOE_MOE_PREFILL_TC_CUH
#define ULT_MOE_MOE_PREFILL_TC_CUH

#include <cstdint>

#include "ult/core/ult_status.h"
#include "ult/core/ult_types.h"

#ifdef __cplusplus
extern "C" {
#endif

/* =========================================================================
 * 1. Fast BF16 -> BlockQ8_1 Activation Quantizer (for TC Prefill)
 *    - Quantizes x_bf16 [M, K] -> out_q8_1 [M, K/32] (K must be multiple of 32).
 * ========================================================================= */
ULT_API ult_status_t ult_moe_quantize_bf16_to_q8_1(
    const uint16_t* x_bf16,
    BlockQ8_1*      out_q8_1,
    int             M,
    int             K,
    void*           stream
);

/* =========================================================================
 * 2. Direct-Quantized INT8 Tensor-Core (mma.sync.aligned.m16n8k32) GEMM Prefill
 *    for BlockQ4_1 Weights x BlockQ8_1 Activations -> BF16 Output [M, N]
 *    - Dequantizes BlockQ4_1 tiles directly in SMEM/registers; ZERO global
 *      BF16 weight expansion HBM round-trip!
 *    - K must be a multiple of 32; M, N > 0 (arbitrary non-multiples supported).
 * ========================================================================= */
ULT_API ult_status_t ult_moe_prefill_tc_q4_1(
    const BlockQ8_1* activations, /* [M, K/32] */
    const BlockQ4_1* weights,     /* [N, K/32] */
    uint16_t*        out_bf16,    /* [M, N] */
    int              M,
    int              N,
    int              K,
    void*            stream
);

/* =========================================================================
 * 3. Direct-Quantized INT8 Tensor-Core (mma.sync.aligned.m16n8k32) GEMM Prefill
 *    for BlockW2_G128 Weights x BlockQ8_1 Activations -> BF16 Output [M, N]
 *    - Unpacks 2-bit W2_G128 tiles directly in SMEM/registers; ZERO global
 *      BF16 weight expansion HBM round-trip!
 *    - K must be a multiple of 128; M, N > 0 (arbitrary non-multiples supported).
 * ========================================================================= */
ULT_API ult_status_t ult_moe_prefill_tc_w2_g128(
    const BlockQ8_1*    activations, /* [M, K/32] */
    const BlockW2_G128* weights,     /* [N, K/128] */
    uint16_t*           out_bf16,    /* [M, N] */
    int                 M,
    int                 N,
    int                 K,
    void*               stream
);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* ULT_MOE_MOE_PREFILL_TC_CUH */
