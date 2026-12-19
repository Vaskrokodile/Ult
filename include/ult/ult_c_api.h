#ifndef ULT_ULT_C_API_H
#define ULT_ULT_C_API_H

#include <stddef.h>
#include <stdint.h>

#include "ult/core/ult_status.h"
#include "ult/core/ult_types.h"

#ifdef __cplusplus
extern "C" {
#endif

/* =========================================================================
 * Phase 1: Core Runtime & Normalization ABI
 * ========================================================================= */

ULT_API const char* ult_version(void);

ULT_API ult_status_t ult_device_info(
    int                device_id,
    ult_device_info_t* out_info
);

ULT_API ult_status_t ult_rmsnorm_bf16(
    const uint16_t* x,
    const uint16_t* weight,
    uint16_t*       out,
    int             rows,
    int             hidden_dim,
    float           eps,
    void*           stream
);

/* Ampere+ L2 persisting cache window pinning for hot weights/activations.
 * Safely clamps bytes to min(max_persisting_l2, max_access_policy_window).
 * Returns ULT_ERR_UNSUPPORTED if the device reports 0 persisting L2 capacity.
 */
ULT_API ult_status_t ult_l2_pin_window(
    const void* ptr,
    size_t      bytes,
    float       hit_ratio,
    void*       stream
);

ULT_API ult_status_t ult_l2_reset_window(void* stream);

/* =========================================================================
 * Phase 2 Reserved ABI Declarations (quant, attn, moe, megakernel)
 * All GPU entry points accept an opaque cudaStream_t as `void* stream`.
 * ========================================================================= */

/* Quantized GEMV / GEMM (ult_quant) */
ULT_API ult_status_t ult_quant_gemv_w2_g128(
    const BlockW2_G128* weights,
    const BlockQ8_1*    activations,
    uint16_t*           out_bf16,
    int                 out_features,
    int                 in_features,
    void*               stream
);

ULT_API ult_status_t ult_quant_gemv_q4k(
    const BlockQ4_K* weights,
    const BlockQ8_1* activations,
    uint16_t*        out_bf16,
    int              out_features,
    int              in_features,
    void*            stream
);

/* Paged / Flash Decode Attention (ult_attn) */
ULT_API ult_status_t ult_attn_decode_bf16(
    const uint16_t* q,
    const uint16_t* k_cache,
    const uint16_t* v_cache,
    uint16_t*       out,
    int             batch_size,
    int             num_q_heads,
    int             num_kv_heads,
    int             head_dim,
    int             seq_len,
    float           scale,
    void*           stream
);

/* Mixture-of-Experts Routing & Dispatch (ult_moe) */
ULT_API ult_status_t ult_moe_topk_route_f32(
    const float* router_logits,
    int32_t*     topk_indices,
    float*       topk_weights,
    int          num_tokens,
    int          num_experts,
    int          top_k,
    void*        stream
);

/* Fused Decode Megakernel (ult_megakernel) */
ULT_API ult_status_t ult_megakernel_decode_step(
    const void* layer_params,
    void*       workspace,
    int         num_layers,
    int         position,
    void*       stream
);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* ULT_ULT_C_API_H */
