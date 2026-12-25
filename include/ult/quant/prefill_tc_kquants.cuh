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

/* Wave 42: Persistent Hybrid DP + Tail-Stream-K (Path A, grid = num_sms, 2 MiB workspace).
 * sk_partial : [>= 32, 128 * 128] FP32 (16B-aligned).
 * sk_flags   : [>= 32] uint32_t, zero-initialized once and self-reset to 0u per launch.
 * Falls back cleanly to standard DP when shape does not benefit or num_sms not in [2..32]. */
ULT_API ult_status_t ult_prefill_tc_q4k_sk(
    const BlockQ8_1* activations,
    const BlockQ4_K* weights,
    uint16_t*        out_bf16,
    float*           sk_partial,
    uint32_t*        sk_flags,
    int              num_sms,
    int              M,
    int              N,
    int              K,
    void*            stream
);

ULT_API ult_status_t ult_prefill_tc_q6k_soa_sk(
    const BlockQ8_1* activations,
    const uint8_t*   weights_soa,
    uint16_t*        out_bf16,
    float*           sk_partial,
    uint32_t*        sk_flags,
    int              num_sms,
    int              M,
    int              N,
    int              K,
    void*            stream
);

/* Fused Direct-Quantized INT8 Tensor-Core Q4_K Gate + Up -> SiLU(Gate)*Up -> BlockQ8_1.
 * Shares sm_a across gate & up and stages the epilogue via a zero-extra-SMEM union.
 * Requirements: M > 0, I > 0, (I % 32) == 0, K > 0, (K % 256) == 0. */
ULT_API ult_status_t ult_prefill_tc_q4k_swiglu_q8_1(
    const BlockQ8_1* activations,
    const BlockQ4_K* w_gate,
    const BlockQ4_K* w_up,
    BlockQ8_1*       out_q8,
    int              M,
    int              I,
    int              K,
    void*            stream
);

/* Wave 54A: Pure-remainder multi-split persistent Stream-K SwiGLU 128x128.
 * Uses single-flag dual-partial slot packing (2*R*(ns-1) <= 32 slots, pair < 16).
 * Falls back cleanly to ult_prefill_tc_q4k_swiglu_q8_1 when preconditions are not met. */
ULT_API ult_status_t ult_prefill_tc_q4k_swiglu_q8_1_sk(
    const BlockQ8_1* activations,
    const BlockQ4_K* w_gate,
    const BlockQ4_K* w_up,
    BlockQ8_1*       out_q8,
    float*           sk_partial,
    uint32_t*        sk_flags,
    int              num_sms,
    int              M,
    int              I,
    int              K,
    void*            stream
);

/* Block-partitioned Fused INT8 Tensor-Core Q4_K QKV (+ optional Gate) projection.
 * wv_opt may be nullptr (e.g., when W_v is Q6_K_SoA); wgate_opt may be nullptr.
 * Requirements: M > 0, dim_q > 0, dim_kv > 0, K > 0, (K % 256) == 0. */
ULT_API ult_status_t ult_prefill_tc_q4k_qkv_gate(
    const BlockQ8_1* activations,
    const BlockQ4_K* wq,
    const BlockQ4_K* wk,
    const BlockQ4_K* wv_opt,
    const BlockQ4_K* wgate_opt,
    uint16_t*        out_q,
    uint16_t*        out_k,
    uint16_t*        out_v_opt,
    uint16_t*        out_gate_opt,
    int              M,
    int              dim_q,
    int              dim_kv,
    int              dim_gate,
    int              K,
    void*            stream
);

/* Wave 48D: Pure-remainder multi-split persistent Stream-K QKV(+Gate) 128x128.
 * Splits R tail tiles across all nb_k256 K-blocks when 1 <= R and R*nb_k256 <= min(num_sms, 32).
 * Falls back cleanly to ult_prefill_tc_q4k_qkv_gate when preconditions are not met. */
ULT_API ult_status_t ult_prefill_tc_q4k_qkv_gate_sk(
    const BlockQ8_1* activations,
    const BlockQ4_K* wq,
    const BlockQ4_K* wk,
    const BlockQ4_K* wv_opt,
    const BlockQ4_K* wgate_opt,
    uint16_t*        out_q,
    uint16_t*        out_k,
    uint16_t*        out_v_opt,
    uint16_t*        out_gate_opt,
    float*           sk_partial,
    uint32_t*        sk_flags,
    int              num_sms,
    int              M,
    int              dim_q,
    int              dim_kv,
    int              dim_gate,
    int              K,
    void*            stream
);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* ULT_QUANT_PREFILL_TC_KQUANTS_CUH */
