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
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if ((__float_as_uint(x) & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>(0x7FC0u);
    }
    uint16_t res = 0;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(res) : "f"(x));
    return res;
#else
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
#endif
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

/* Wave 9: Bit-exact transposed multi-token butterfly reductions.
 *   warp_reduce_sum_4_exact: 6 shuffles (vs 20); token m = lane >> 3 on lanes 8*m..8*m+7.
 *   warp_reduce_sum_8_exact: 9 shuffles (vs 40); token m = lane >> 2 on lanes 4*m..4*m+3.
 * Bit-for-bit identical to separate warp_reduce_sum() because FP32 addition is strictly
 * commutative at every butterfly stage 16 -> 8 -> 4 -> 2 -> 1. */
ULT_D float warp_reduce_sum_4_exact(
    float v0, float v1, float v2, float v3, int lane
) {
    constexpr unsigned FULL_MASK = 0xffffffffu;
    const bool b4 = (lane & 16) != 0;
    const bool b3 = (lane & 8)  != 0;
    float p02 = (b4 ? v2 : v0) + __shfl_xor_sync(FULL_MASK, b4 ? v0 : v2, 16);
    float p13 = (b4 ? v3 : v1) + __shfl_xor_sync(FULL_MASK, b4 ? v1 : v3, 16);
    float r   = (b3 ? p13 : p02) + __shfl_xor_sync(FULL_MASK, b3 ? p02 : p13, 8);
    r += __shfl_xor_sync(FULL_MASK, r, 4);
    r += __shfl_xor_sync(FULL_MASK, r, 2);
    r += __shfl_xor_sync(FULL_MASK, r, 1);
    return r;
}

ULT_D float warp_reduce_sum_8_exact(
    float v0, float v1, float v2, float v3,
    float v4, float v5, float v6, float v7, int lane
) {
    constexpr unsigned FULL_MASK = 0xffffffffu;
    const bool b4 = (lane & 16) != 0;
    const bool b3 = (lane & 8)  != 0;
    const bool b2 = (lane & 4)  != 0;
    float p04 = (b4 ? v4 : v0) + __shfl_xor_sync(FULL_MASK, b4 ? v0 : v4, 16);
    float p15 = (b4 ? v5 : v1) + __shfl_xor_sync(FULL_MASK, b4 ? v1 : v5, 16);
    float p26 = (b4 ? v6 : v2) + __shfl_xor_sync(FULL_MASK, b4 ? v2 : v6, 16);
    float p37 = (b4 ? v7 : v3) + __shfl_xor_sync(FULL_MASK, b4 ? v3 : v7, 16);
    float q0246 = (b3 ? p26 : p04) + __shfl_xor_sync(FULL_MASK, b3 ? p04 : p26, 8);
    float q1357 = (b3 ? p37 : p15) + __shfl_xor_sync(FULL_MASK, b3 ? p15 : p37, 8);
    float r     = (b2 ? q1357 : q0246) + __shfl_xor_sync(FULL_MASK, b2 ? q0246 : q1357, 4);
    r += __shfl_xor_sync(FULL_MASK, r, 2);
    r += __shfl_xor_sync(FULL_MASK, r, 1);
    return r;
}

/* Wave 10: 16-lane sub-warp collective & transposed multi-token butterfly reductions.
 *   subwarp16_reduce_sum:         4 shuffles; each 16-lane half reduces independently.
 *   subwarp16_reduce_sum_4_exact: 5 shuffles (vs 16); token m = (lane & 15) >> 2, owner (lane & 3) == 0.
 *   subwarp16_reduce_sum_8_exact: 8 shuffles (vs 32); token m = (lane & 15) >> 1, owner (lane & 1) == 0.
 * All 32 lanes MUST execute collectively (mask 0xffffffffu). */
ULT_D float subwarp16_reduce_sum(float val) {
    constexpr unsigned FULL_MASK = 0xffffffffu;
    val += __shfl_xor_sync(FULL_MASK, val, 8);
    val += __shfl_xor_sync(FULL_MASK, val, 4);
    val += __shfl_xor_sync(FULL_MASK, val, 2);
    val += __shfl_xor_sync(FULL_MASK, val, 1);
    return val;
}

ULT_D float subwarp16_reduce_sum_4_exact(
    float v0, float v1, float v2, float v3, int lane
) {
    constexpr unsigned FULL_MASK = 0xffffffffu;
    const int  sl  = lane & 15;
    const bool hi8 = (sl & 8) != 0;
    const bool hi4 = (sl & 4) != 0;
    float s0 = (hi8 ? v2 : v0) + __shfl_xor_sync(FULL_MASK, hi8 ? v0 : v2, 8);
    float s1 = (hi8 ? v3 : v1) + __shfl_xor_sync(FULL_MASK, hi8 ? v1 : v3, 8);
    float r  = (hi4 ? s1 : s0) + __shfl_xor_sync(FULL_MASK, hi4 ? s0 : s1, 4);
    r += __shfl_xor_sync(FULL_MASK, r, 2);
    r += __shfl_xor_sync(FULL_MASK, r, 1);
    return r;
}

ULT_D float subwarp16_reduce_sum_8_exact(
    float v0, float v1, float v2, float v3,
    float v4, float v5, float v6, float v7, int lane
) {
    constexpr unsigned FULL_MASK = 0xffffffffu;
    const int  sl  = lane & 15;
    const bool hi8 = (sl & 8) != 0;
    const bool hi4 = (sl & 4) != 0;
    const bool hi2 = (sl & 2) != 0;
    float s0 = (hi8 ? v4 : v0) + __shfl_xor_sync(FULL_MASK, hi8 ? v0 : v4, 8);
    float s1 = (hi8 ? v5 : v1) + __shfl_xor_sync(FULL_MASK, hi8 ? v1 : v5, 8);
    float s2 = (hi8 ? v6 : v2) + __shfl_xor_sync(FULL_MASK, hi8 ? v2 : v6, 8);
    float s3 = (hi8 ? v7 : v3) + __shfl_xor_sync(FULL_MASK, hi8 ? v3 : v7, 8);
    float t0 = (hi4 ? s2 : s0) + __shfl_xor_sync(FULL_MASK, hi4 ? s0 : s2, 4);
    float t1 = (hi4 ? s3 : s1) + __shfl_xor_sync(FULL_MASK, hi4 ? s1 : s3, 4);
    float r  = (hi2 ? t1 : t0) + __shfl_xor_sync(FULL_MASK, hi2 ? t0 : t1, 2);
    r += __shfl_xor_sync(FULL_MASK, r, 1);
    return r;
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
