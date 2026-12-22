#ifndef ULT_QUANT_PREFILL_TC_KQUANTS_CUH
#define ULT_QUANT_PREFILL_TC_KQUANTS_CUH

#include <stdint.h>

#include "ult/core/ult_status.h"
#include "ult/core/ult_types.h"
#include "ult/ult_c_api.h"

#ifdef __cplusplus
extern "C" {
#endif

/* =========================================================================
 * Direct-Quantized Ampere INT8 Tensor-Core Prefill GEMMs (Q4_K & Q6_K_SoA)
 *   activations : [M, K / 32] BlockQ8_1 (row-major)
 *   weights     : [N, K / 256] BlockQ4_K  or  [N, row_stride] Q6_K_SoA
 *   out_bf16    : [M, N] BF16 (row-major)
 * Requirements: M > 0, N > 0, K > 0, (K % 256) == 0.
 * Zero global --use_fast_math, zero register spills (STACK:0, LOCAL:0).
 * ========================================================================= */
ULT_API ult_status_t ult_prefill_tc_q4k(
    const BlockQ8_1* activations,
    const BlockQ4_K* weights,
    uint16_t*        out_bf16,
    int              M,
    int              N,
    int              K,
    void*            stream
);

ULT_API ult_status_t ult_prefill_tc_q6k_soa(
    const BlockQ8_1* activations,
    const uint8_t*   weights_soa,
    uint16_t*        out_bf16,
    int              M,
    int              N,
    int              K,
    void*            stream
);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* ULT_QUANT_PREFILL_TC_KQUANTS_CUH */
