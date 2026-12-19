#ifndef ULT_QUANT_W4A16_LOP3_CUH
#define ULT_QUANT_W4A16_LOP3_CUH

#include <cstdint>

#include "ult/core/ult_math.cuh"
#include "ult/core/ult_ptx.cuh"
#include "ult/core/ult_status.h"
#include "ult/core/ult_types.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Marlin-style lop3.b32 + 0x64006400u FP16x2 W4A16 Group-128 GEMV.
 * Weight dequant: w = (q - zero) * scale, q in [0..15] packed 8 nibbles/uint32_t.
 * Optional exact IEEE SiLU (apply_silu != 0), ZERO poly_silu, ZERO atomicAdd.
 *   w_q4          [out_features, in_features / 8]   uint32_t
 *   w_scales_bf16 [out_features, in_features / 128] BF16
 *   w_zeros_bf16  [out_features, in_features / 128] BF16
 *   x_bf16        [in_features]                     BF16
 *   out_bf16      [out_features]                    BF16
 */
ULT_API ult_status_t ult_w4a16_lop3_gemv_bf16(
    const uint32_t* w_q4,
    const uint16_t* w_scales_bf16,
    const uint16_t* w_zeros_bf16,
    const uint16_t* x_bf16,
    uint16_t*       out_bf16,
    int             out_features,
    int             in_features,
    int             apply_silu,
    void*           stream
);

/* Fused Marlin W4A16 LOP3 Gate + Up + exact IEEE SwiGLU GEMV (1 launch, 1 x_bf16 staging pass). */
ULT_API ult_status_t ult_w4a16_lop3_gate_up_swiglu_bf16(
    const uint32_t* w_gate_q4,
    const uint16_t* w_gate_scales_bf16,
    const uint16_t* w_gate_zeros_bf16,
    const uint32_t* w_up_q4,
    const uint16_t* w_up_scales_bf16,
    const uint16_t* w_up_zeros_bf16,
    const uint16_t* x_bf16,
    uint16_t*       out_bf16,
    int             out_features,
    int             in_features,
    void*           stream
);

/* Multi-token (M in [1..4]) W4A16 LOP3 GEMV reading each weight tile once across M tokens.
 *   x_bf16   [num_tokens, in_features]  BF16
 *   out_bf16 [num_tokens, out_features] BF16
 */
ULT_API ult_status_t ult_w4a16_lop3_gemv_m4_bf16(
    const uint32_t* w_q4,
    const uint16_t* w_scales_bf16,
    const uint16_t* w_zeros_bf16,
    const uint16_t* x_bf16,
    uint16_t*       out_bf16,
    int             out_features,
    int             in_features,
    int             num_tokens,
    int             apply_silu,
    void*           stream
);

/* Multi-token (M in [1..4]) fused W4A16 LOP3 Gate + Up + exact IEEE SwiGLU GEMV.
 * Sequential gate-then-up passes keep wg and wu out of simultaneous register residency.
 */
ULT_API ult_status_t ult_w4a16_lop3_gate_up_swiglu_m4_bf16(
    const uint32_t* w_gate_q4,
    const uint16_t* w_gate_scales_bf16,
    const uint16_t* w_gate_zeros_bf16,
    const uint32_t* w_up_q4,
    const uint16_t* w_up_scales_bf16,
    const uint16_t* w_up_zeros_bf16,
    const uint16_t* x_bf16,
    uint16_t*       out_bf16,
    int             out_features,
    int             in_features,
    int             num_tokens,
    void*           stream
);

/* Q4_1 M<=8 INT8 Tensor-Core (mma.sync.aligned.m16n8k32) GEMM.
 * Explicitly bounds-guarded for arbitrary out_features (including N % 64 != 0)
 * and num_tokens in [1..8].
 *   weights     [out_features, in_features / 32] BlockQ4_1
 *   activations [num_tokens,   in_features / 32] BlockQ8_1
 *   out_bf16    [num_tokens,   out_features]     BF16
 */
ULT_API ult_status_t ult_q4_1_tc_m8_bf16(
    const BlockQ4_1* weights,
    const BlockQ8_1* activations,
    uint16_t*        out_bf16,
    int              out_features,
    int              in_features,
    int              num_tokens,
    void*            stream
);

#ifdef __cplusplus
} /* extern "C" */
#endif

#if defined(__CUDACC__)

namespace ult {
namespace quant {

__device__ __forceinline__ uint32_t pack_f32_to_h2(float a, float b) {
    /* Clamp to finite FP16 range so q==8 ((q-8)==0.0) never yields 0.0 * Inf = NaN. */
    constexpr float kF16Max = 65504.0f;
    const float ac = fminf(fmaxf(ult::finite_or_zero(a), -kF16Max), kF16Max);
    const float bc = fminf(fmaxf(ult::finite_or_zero(b), -kF16Max), kF16Max);
    const uint16_t ha = ult::f32_to_f16(ac);
    const uint16_t hb = ult::f32_to_f16(bc);
    return static_cast<uint32_t>(ha) | (static_cast<uint32_t>(hb) << 16);
}

__device__ __forceinline__ float h2_sum_to_f32(uint32_t h2) {
    const uint16_t lo = static_cast<uint16_t>(h2 & 0xFFFFu);
    const uint16_t hi = static_cast<uint16_t>(h2 >> 16);
    return ult::f16_to_f32(lo) + ult::f16_to_f32(hi);
}

/* Marlin-style lop3.b32 (0xEA) + 0x64006400u FP16x2 nibble unpack (centered by -8 via 0x64086408u)
 * + fma.rn.f16x2 accumulation.
 * Computes sum_{j=0..7} (q_j - 8) * x_j in FP16x2 with zero catastrophic cancellation.
 */
__device__ __forceinline__ uint32_t dot_word8_lop3_h2(
    uint32_t packed,
    uint4    xh2,
    uint32_t acc_h2
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr uint32_t kMask   = 0x000F000Fu;
    constexpr uint32_t kBias   = 0x64006400u; /* FP16x2(1024.0, 1024.0) */
    constexpr uint32_t kBiasM8 = 0x64086408u; /* FP16x2(1032.0, 1032.0) -> (q - 8) in [-8..+7] */

    const uint32_t h04 = ult::ptx::lop3_b32<0xEA>(packed,       kMask, kBias);
    const uint32_t h15 = ult::ptx::lop3_b32<0xEA>(packed >> 4,  kMask, kBias);
    const uint32_t h26 = ult::ptx::lop3_b32<0xEA>(packed >> 8,  kMask, kBias);
    const uint32_t h37 = ult::ptx::lop3_b32<0xEA>(packed >> 12, kMask, kBias);

    uint32_t q04, q15, q26, q37;
    asm("sub.f16x2 %0, %1, %2;" : "=r"(q04) : "r"(h04), "r"(kBiasM8));
    asm("sub.f16x2 %0, %1, %2;" : "=r"(q15) : "r"(h15), "r"(kBiasM8));
    asm("sub.f16x2 %0, %1, %2;" : "=r"(q26) : "r"(h26), "r"(kBiasM8));
    asm("sub.f16x2 %0, %1, %2;" : "=r"(q37) : "r"(h37), "r"(kBiasM8));

    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(acc_h2) : "r"(q04), "r"(xh2.x), "r"(acc_h2));
    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(acc_h2) : "r"(q15), "r"(xh2.y), "r"(acc_h2));
    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(acc_h2) : "r"(q26), "r"(xh2.z), "r"(acc_h2));
    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(acc_h2) : "r"(q37), "r"(xh2.w), "r"(acc_h2));
    return acc_h2;
#else
    (void)packed;
    (void)xh2;
    return acc_h2;
#endif
}

} /* namespace quant */
} /* namespace ult */

#endif /* defined(__CUDACC__) */

#endif /* ULT_QUANT_W4A16_LOP3_CUH */
