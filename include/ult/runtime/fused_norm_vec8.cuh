#ifndef ULT_RUNTIME_FUSED_NORM_VEC8_CUH
#define ULT_RUNTIME_FUSED_NORM_VEC8_CUH

#include "ult/core/ult_math.cuh"
#include "ult/core/ult_ptx.cuh"
#include "ult/core/ult_types.h"
#include "ult/quant/q8_1.cuh"

#include <cstdint>

#if defined(__CUDACC__)

namespace ult::runtime::ops {

/* Wave 29: Zero-SMEM register-resident uint4 (vec8) + subwarp4_quantize_q8_1_vec8
 * Fused [Optional PostNorm] + Residual Add + RMSNorm + Q8_1.
 * Shared verbatim across B=1 (grid=1), Tree, and Prefill (grid=M) => 100% 0-ULP parity!
 * Intentionally omits __restrict__ on a_bf16, b_bf16, out_resid_bf16 for safe in-place aliasing. */
template <int H, bool FusePostNorm>
__global__ __launch_bounds__(H / 8, (H == 2048) ? 6 : 12)
void fused_norm_res_rmsnorm_q8_1_vec8_kernel(
    const uint16_t*              a_bf16,
    const uint16_t*              b_bf16,
    const float*    __restrict__ w_post_f32,
    const float*    __restrict__ w_next_f32,
    uint16_t*                    out_resid_bf16,
    BlockQ8_1*      __restrict__ out_q8,
    float                        eps
) {
    static_assert(H == 1024 || H == 2048, "vec8 fused norm supports H in {1024, 2048}");
    constexpr int kWarps   = H / 256;   /* 4 or 8 */
    constexpr int kQ8Row   = H / 32;    /* 32 or 64 */
    constexpr float kInvH  = 1.0f / static_cast<float>(H);

    __shared__ float s_red[kWarps]; /* 16 B (H=1024) or 32 B (H=2048) */

    const int m   = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int wid = tid >> 5;
    const int lid = tid & 31;
    const int i0  = tid * 8;

    const uint16_t* a_row = a_bf16 + static_cast<size_t>(m) * H;
    const uint16_t* b_row = b_bf16 + static_cast<size_t>(m) * H;
    uint16_t*       o_row = out_resid_bf16 + static_cast<size_t>(m) * H;
    BlockQ8_1*      q_row = out_q8 + static_cast<size_t>(m) * kQ8Row;

    auto unpack_u4_bf16 = [](const uint4& p, float (&dst)[8]) {
        dst[0] = ult::finite_or_zero(ult::bf16_to_f32(static_cast<uint16_t>(p.x & 0xFFFFu)));
        dst[1] = ult::finite_or_zero(ult::bf16_to_f32(static_cast<uint16_t>(p.x >> 16)));
        dst[2] = ult::finite_or_zero(ult::bf16_to_f32(static_cast<uint16_t>(p.y & 0xFFFFu)));
        dst[3] = ult::finite_or_zero(ult::bf16_to_f32(static_cast<uint16_t>(p.y >> 16)));
        dst[4] = ult::finite_or_zero(ult::bf16_to_f32(static_cast<uint16_t>(p.z & 0xFFFFu)));
        dst[5] = ult::finite_or_zero(ult::bf16_to_f32(static_cast<uint16_t>(p.z >> 16)));
        dst[6] = ult::finite_or_zero(ult::bf16_to_f32(static_cast<uint16_t>(p.w & 0xFFFFu)));
        dst[7] = ult::finite_or_zero(ult::bf16_to_f32(static_cast<uint16_t>(p.w >> 16)));
    };
    auto pack_bf16x8 = [](const float (&src)[8]) -> uint4 {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        return make_uint4(
            ult::ptx::cvt_rn_bf16x2_f32(src[0], src[1]),
            ult::ptx::cvt_rn_bf16x2_f32(src[2], src[3]),
            ult::ptx::cvt_rn_bf16x2_f32(src[4], src[5]),
            ult::ptx::cvt_rn_bf16x2_f32(src[6], src[7]));
#else
        auto p2 = [](float lo, float hi) -> uint32_t {
            return static_cast<uint32_t>(ult::f32_to_bf16(lo)) |
                   (static_cast<uint32_t>(ult::f32_to_bf16(hi)) << 16);
        };
        return make_uint4(p2(src[0], src[1]), p2(src[2], src[3]), p2(src[4], src[5]), p2(src[6], src[7]));
#endif
    };

    float rb[8];
    float inv_post = 1.0f;
    if constexpr (FusePostNorm) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        const uint4 bp = (gridDim.x >= 64u)
            ? ult::ptx::ldg_u4_cs(b_row + i0)
            : reinterpret_cast<const uint4*>(b_row)[tid];
#else
        const uint4 bp = reinterpret_cast<const uint4*>(b_row)[tid];
#endif
        unpack_u4_bf16(bp, rb);
        float sqp = fmaf(rb[0], rb[0], fmaf(rb[1], rb[1],
                    fmaf(rb[2], rb[2], fmaf(rb[3], rb[3],
                    fmaf(rb[4], rb[4], fmaf(rb[5], rb[5],
                    fmaf(rb[6], rb[6], rb[7] * rb[7])))))));
        sqp = ult::warp_reduce_sum(sqp);
        if (lid == 0) s_red[wid] = sqp;
        __syncthreads();
        if (wid == 0) {
            float t = (lid < kWarps) ? s_red[lid] : 0.0f;
            t = ult::warp_reduce_sum(t);
            if (lid == 0) {
                const float denom = fmaf(t, kInvH, eps);
                s_red[0] = (denom > 0.0f) ? rsqrtf(denom) : 0.0f;
            }
        }
        __syncthreads();
        inv_post = s_red[0];
    }

    const uint4 ap = reinterpret_cast<const uint4*>(a_row)[tid];
    float v[8];
    unpack_u4_bf16(ap, v);

    float bv[8];
    if constexpr (FusePostNorm) {
        const float4 wp0 = __ldg(reinterpret_cast<const float4*>(w_post_f32 + i0));
        const float4 wp1 = __ldg(reinterpret_cast<const float4*>(w_post_f32 + i0 + 4));
        float tmp[8];
        tmp[0] = rb[0] * inv_post * ult::finite_or_zero(wp0.x);
        tmp[1] = rb[1] * inv_post * ult::finite_or_zero(wp0.y);
        tmp[2] = rb[2] * inv_post * ult::finite_or_zero(wp0.z);
        tmp[3] = rb[3] * inv_post * ult::finite_or_zero(wp0.w);
        tmp[4] = rb[4] * inv_post * ult::finite_or_zero(wp1.x);
        tmp[5] = rb[5] * inv_post * ult::finite_or_zero(wp1.y);
        tmp[6] = rb[6] * inv_post * ult::finite_or_zero(wp1.z);
        tmp[7] = rb[7] * inv_post * ult::finite_or_zero(wp1.w);
        const uint4 bp_rn = pack_bf16x8(tmp);
        unpack_u4_bf16(bp_rn, bv);
    } else {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        const uint4 bp = (gridDim.x >= 64u)
            ? ult::ptx::ldg_u4_cs(b_row + i0)
            : reinterpret_cast<const uint4*>(b_row)[tid];
#else
        const uint4 bp = reinterpret_cast<const uint4*>(b_row)[tid];
#endif
        unpack_u4_bf16(bp, bv);
    }

#pragma unroll
    for (int k = 0; k < 8; ++k) {
        v[k] = ult::finite_or_zero(v[k] + bv[k]);
    }
    const uint4 out_u4 = pack_bf16x8(v);
    reinterpret_cast<uint4*>(o_row)[tid] = out_u4;
    unpack_u4_bf16(out_u4, v);

    float sq = fmaf(v[0], v[0], fmaf(v[1], v[1],
               fmaf(v[2], v[2], fmaf(v[3], v[3],
               fmaf(v[4], v[4], fmaf(v[5], v[5],
               fmaf(v[6], v[6], v[7] * v[7])))))));
    sq = ult::warp_reduce_sum(sq);
    if (lid == 0) s_red[wid] = sq;
    __syncthreads();
    if (wid == 0) {
        float t = (lid < kWarps) ? s_red[lid] : 0.0f;
        t = ult::warp_reduce_sum(t);
        if (lid == 0) {
            const float denom = fmaf(t, kInvH, eps);
            s_red[0] = (denom > 0.0f) ? rsqrtf(denom) : 0.0f;
        }
    }
    __syncthreads();
    const float inv_rms = s_red[0];

    const float4 wn0 = __ldg(reinterpret_cast<const float4*>(w_next_f32 + i0));
    const float4 wn1 = __ldg(reinterpret_cast<const float4*>(w_next_f32 + i0 + 4));
    float x[8];
    x[0] = ult::finite_or_zero(v[0] * inv_rms * ult::finite_or_zero(wn0.x));
    x[1] = ult::finite_or_zero(v[1] * inv_rms * ult::finite_or_zero(wn0.y));
    x[2] = ult::finite_or_zero(v[2] * inv_rms * ult::finite_or_zero(wn0.z));
    x[3] = ult::finite_or_zero(v[3] * inv_rms * ult::finite_or_zero(wn0.w));
    x[4] = ult::finite_or_zero(v[4] * inv_rms * ult::finite_or_zero(wn1.x));
    x[5] = ult::finite_or_zero(v[5] * inv_rms * ult::finite_or_zero(wn1.y));
    x[6] = ult::finite_or_zero(v[6] * inv_rms * ult::finite_or_zero(wn1.z));
    x[7] = ult::finite_or_zero(v[7] * inv_rms * ult::finite_or_zero(wn1.w));
    ult::quant::subwarp4_quantize_q8_1_vec8(x, tid & 3, true, q_row + (tid >> 2));
}

inline bool fused_norm_vec8_aligned16(
    const void* a, const void* b, const void* wp, const void* wn, const void* o
) {
    return ((reinterpret_cast<uintptr_t>(a) |
             reinterpret_cast<uintptr_t>(b) |
             reinterpret_cast<uintptr_t>(wp) |
             reinterpret_cast<uintptr_t>(wn) |
             reinterpret_cast<uintptr_t>(o)) & 15u) == 0u;
}

} /* namespace ult::runtime::ops */

#endif /* __CUDACC__ */
#endif /* ULT_RUNTIME_FUSED_NORM_VEC8_CUH */
