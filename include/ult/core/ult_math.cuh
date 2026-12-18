#ifndef ULT_CORE_ULT_MATH_CUH
#define ULT_CORE_ULT_MATH_CUH

#include <cmath>
#include <cstdint>
#include <cstring>

#if defined(__CUDACC__)
#  include <cuda_fp16.h>
#endif

namespace ult {

#if defined(__CUDACC__)
#  define ULT_HD __host__ __device__ __forceinline__
#  define ULT_D  __device__ __forceinline__
#else
#  define ULT_HD inline
#  define ULT_D  inline
#endif

/* =========================================================================
 * BF16 <-> FP32 conversions (IEEE-754 RNE with explicit NaN guard)
 * ========================================================================= */

ULT_HD float bf16_to_f32(uint16_t bits) {
    const uint32_t u = static_cast<uint32_t>(bits) << 16;
#if defined(__CUDA_ARCH__)
    return __uint_as_float(u);
#else
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
#endif
}

ULT_HD uint16_t f32_to_bf16(float x) {
    uint32_t u = 0;
#if defined(__CUDA_ARCH__)
    u = __float_as_uint(x);
#else
    std::memcpy(&u, &x, sizeof(u));
#endif
    /* Explicit IEEE-754 NaN guard -> canonical quiet NaN (0x7FC0u) */
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>(0x7FC0u);
    }
    /* Preserve +/-Inf without wrapping */
    if ((u & 0x7FFFFFFFu) == 0x7F800000u) {
        return static_cast<uint16_t>(u >> 16);
    }
    /* Round-to-Nearest-Even (RNE) */
    const uint32_t lsb = (u >> 16) & 1u;
    const uint32_t rounding_bias = 0x00007FFFu + lsb;
    return static_cast<uint16_t>((u + rounding_bias) >> 16);
}

/* =========================================================================
 * FP16 <-> FP32 conversions
 * ========================================================================= */

ULT_HD float f16_to_f32(uint16_t bits) {
#if defined(__CUDACC__)
    return __half2float(__ushort_as_half(bits));
#else
    const uint32_t sign = (static_cast<uint32_t>(bits & 0x8000u)) << 16;
    const uint32_t exp  = (bits >> 10) & 0x1Fu;
    const uint32_t mant = bits & 0x03FFu;
    uint32_t u = 0;
    if (exp == 0u) {
        if (mant == 0u) {
            u = sign;
        } else {
            uint32_t m = mant;
            int32_t e = -14;
            while ((m & 0x0400u) == 0u) {
                m <<= 1;
                --e;
            }
            m &= 0x03FFu;
            u = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31u) {
        u = sign | 0x7F800000u | (mant << 13);
    } else {
        u = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
#endif
}

ULT_HD uint16_t f32_to_f16(float x) {
#if defined(__CUDACC__)
    return __half_as_ushort(__float2half_rn(x));
#else
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    const uint16_t sign = static_cast<uint16_t>((u >> 16) & 0x8000u);
    const uint32_t abs_u = u & 0x7FFFFFFFu;
    if (abs_u > 0x7F800000u) {
        return static_cast<uint16_t>(sign | 0x7E00u);
    }
    if (abs_u >= 0x47800000u) {
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    if (abs_u < 0x38800000u) {
        if (abs_u < 0x33000000u) {
            return sign;
        }
        const uint32_t exp = abs_u >> 23;
        const uint32_t mant = (abs_u & 0x007FFFFFu) | 0x00800000u;
        const uint32_t shift = 126u - exp;
        const uint32_t half_bit = 1u << (shift - 1u);
        const uint32_t lsb = (mant >> shift) & 1u;
        const uint32_t rounded = (mant + half_bit - 1u + lsb) >> shift;
        return static_cast<uint16_t>(sign | rounded);
    }
    const uint32_t exp = (abs_u >> 23) - 112u;
    const uint32_t mant = abs_u & 0x007FFFFFu;
    const uint32_t lsb = (mant >> 13) & 1u;
    const uint32_t rounded = ((exp << 10) + ((mant + 0x00000FFFu + lsb) >> 13));
    return static_cast<uint16_t>(sign | rounded);
#endif
}

/* =========================================================================
 * Scalar Numerical Helpers (Exact IEEE — ZERO polynomial approximations)
 * ========================================================================= */

ULT_HD float finite_or_zero(float x) {
#if defined(__CUDA_ARCH__)
    return isfinite(x) ? x : 0.0f;
#else
    return std::isfinite(x) ? x : 0.0f;
#endif
}

ULT_HD float silu_exact(float x) {
#if defined(__CUDA_ARCH__)
    return x / (1.0f + expf(-x));
#else
    return x / (1.0f + std::exp(-x));
#endif
}

/* =========================================================================
 * Non-divergent Warp & Sub-Warp Reductions (full 0xffffffffu mask)
 * Callers MUST ensure all 32 lanes in the warp execute these collectively.
 * ========================================================================= */

#if defined(__CUDACC__)

ULT_D float warp_reduce_sum(float val) {
    constexpr unsigned FULL_MASK = 0xffffffffu;
    val += __shfl_xor_sync(FULL_MASK, val, 16);
    val += __shfl_xor_sync(FULL_MASK, val, 8);
    val += __shfl_xor_sync(FULL_MASK, val, 4);
    val += __shfl_xor_sync(FULL_MASK, val, 2);
    val += __shfl_xor_sync(FULL_MASK, val, 1);
    return val;
}

ULT_D float warp_reduce_max(float val) {
    constexpr unsigned FULL_MASK = 0xffffffffu;
    val = fmaxf(val, __shfl_xor_sync(FULL_MASK, val, 16));
    val = fmaxf(val, __shfl_xor_sync(FULL_MASK, val, 8));
    val = fmaxf(val, __shfl_xor_sync(FULL_MASK, val, 4));
    val = fmaxf(val, __shfl_xor_sync(FULL_MASK, val, 2));
    val = fmaxf(val, __shfl_xor_sync(FULL_MASK, val, 1));
    return val;
}

ULT_D float subwarp8_reduce_sum(float val) {
    constexpr unsigned FULL_MASK = 0xffffffffu;
    val += __shfl_xor_sync(FULL_MASK, val, 4, 8);
    val += __shfl_xor_sync(FULL_MASK, val, 2, 8);
    val += __shfl_xor_sync(FULL_MASK, val, 1, 8);
    return val;
}

#endif /* defined(__CUDACC__) */

#undef ULT_HD
#undef ULT_D

} /* namespace ult */

#endif /* ULT_CORE_ULT_MATH_CUH */
