#ifndef ULT_QUANT_Q8_1_CUH
#define ULT_QUANT_Q8_1_CUH

#include <cstdint>
#if defined(__CUDACC__)
#include <cuda_fp16.h>
#endif

#include "ult/core/ult_math.cuh"
#include "ult/core/ult_ptx.cuh"
#include "ult/core/ult_status.h"
#include "ult/core/ult_types.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Vectorized uint4 Group-32 BlockQ8_1 quantizer with finite_or_zero() NaN/Inf clamping.
 * Input:  x_bf16   [rows, hidden_dim] BF16 (hidden_dim must be a positive multiple of 32)
 * Output: out_q8_1 [rows, hidden_dim / 32] BlockQ8_1
 */
ULT_API ult_status_t ult_quantize_bf16_to_q8_1(
    const uint16_t* x_bf16,
    BlockQ8_1*      out_q8_1,
    int             rows,
    int             hidden_dim,
    void*           stream
);

/* Fused IEEE-exact RMSNorm + Group-32 BlockQ8_1 quantizer with finite_or_zero() clamping.
 * Input:  x_bf16      [rows, hidden_dim] BF16 (hidden_dim must be a positive multiple of 32)
 *         weight_bf16 [hidden_dim] BF16
 * Output: out_q8_1    [rows, hidden_dim / 32] BlockQ8_1
 */
ULT_API ult_status_t ult_rmsnorm_q8_1_bf16(
    const uint16_t* x_bf16,
    const uint16_t* weight_bf16,
    BlockQ8_1*      out_q8_1,
    int             rows,
    int             hidden_dim,
    float           eps,
    void*           stream
);

/* Fused Residual Add (BF16) + IEEE-exact RMSNorm + Group-32 BlockQ8_1 quantizer.
 * out_residual_bf16 may alias x_bf16 or residual_bf16 for in-place residual update.
 * Input:  x_bf16            [rows, hidden_dim] BF16
 *         residual_bf16     [rows, hidden_dim] BF16
 *         weight_bf16       [hidden_dim]       BF16
 * Output: out_residual_bf16 [rows, hidden_dim] BF16
 *         out_q8_1          [rows, hidden_dim / 32] BlockQ8_1
 */
ULT_API ult_status_t ult_residual_rmsnorm_q8_1_bf16(
    const uint16_t* x_bf16,
    const uint16_t* residual_bf16,
    const uint16_t* weight_bf16,
    uint16_t*       out_residual_bf16,
    BlockQ8_1*      out_q8_1,
    int             rows,
    int             hidden_dim,
    float           eps,
    void*           stream
);

#ifdef __cplusplus
} /* extern "C" */
#endif

#if defined(__CUDACC__)

namespace ult {
namespace quant {

/* Pack 4 signed int8 values in [-127, 127] into one uint32_t (little-endian). */
__device__ __forceinline__ uint32_t pack_i8x4(int q0, int q1, int q2, int q3) {
    const uint32_t b0 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q0)));
    const uint32_t b1 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q1)));
    const uint32_t b2 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q2)));
    const uint32_t b3 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q3)));
    return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
}

__device__ __forceinline__ int clamp_q8(float val) {
    int q = __float2int_rn(val);
    if (q > 127) {
        q = 127;
    }
    if (q < -127) {
        q = -127;
    }
    return q;
}

/* Warp-level Group-32 BlockQ8_1 quantization (1 lane = 1 element, full 32-lane warp).
 * Clamps any NaN/Inf to 0.0f via ult::finite_or_zero() before computing amax/d/s.
 */
__device__ __forceinline__ void warp_quantize_q8_1(
    float      v,
    int        lane,
    BlockQ8_1* dst_blk
) {
    const float vf = ult::finite_or_zero(v);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const float amax = __uint_as_float(ult::ptx::redux_sync_max_u32(__float_as_uint(vf) & 0x7FFFFFFFu));
#else
    const float amax = ult::warp_reduce_max(fabsf(vf));
#endif
    const float d = amax * (1.0f / 127.0f);
    const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    const int q = clamp_q8(vf * inv_d);

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int q_sum = ult::ptx::redux_sync_add_s32(q);
    if (lane == 0) {
        const __half2 ds = __floats2half2_rn(d, d * static_cast<float>(q_sum));
        *reinterpret_cast<uint32_t*>(&dst_blk->d_f16) = *reinterpret_cast<const uint32_t*>(&ds);
    }
#else
    constexpr unsigned FULL_MASK = 0xffffffffu;
    int q_sum = q;
    q_sum += __shfl_xor_sync(FULL_MASK, q_sum, 16);
    q_sum += __shfl_xor_sync(FULL_MASK, q_sum, 8);
    q_sum += __shfl_xor_sync(FULL_MASK, q_sum, 4);
    q_sum += __shfl_xor_sync(FULL_MASK, q_sum, 2);
    q_sum += __shfl_xor_sync(FULL_MASK, q_sum, 1);
    if (lane == 0) {
        dst_blk->d_f16 = ult::f32_to_f16(d);
        dst_blk->s_f16 = ult::f32_to_f16(d * static_cast<float>(q_sum));
    }
#endif
    dst_blk->qs[lane] = static_cast<int8_t>(q);
}

/* Prefill-only call-free variant: Ampere redux.sync + rcp.approx.ftz.f32 + packed STG.32. */
__device__ __forceinline__ void warp_quantize_q8_1_prefill(
    float      v,
    int        lane,
    BlockQ8_1* dst_blk
) {
    const float vf = ult::finite_or_zero(v);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const float amax = __uint_as_float(ult::ptx::redux_sync_max_u32(__float_as_uint(vf) & 0x7FFFFFFFu));
#else
    const float amax = ult::warp_reduce_max(fabsf(vf));
#endif
    const float d = amax * (1.0f / 127.0f);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const float inv_d = (amax > 0.0f) ? (127.0f * ult::ptx::rcp_approx_ftz_f32(amax)) : 0.0f;
#else
    const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
#endif
    const int q = clamp_q8(vf * inv_d);

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int q_sum = ult::ptx::redux_sync_add_s32(q);
    if (lane == 0) {
        const __half2 ds = __floats2half2_rn(d, d * static_cast<float>(q_sum));
        *reinterpret_cast<uint32_t*>(&dst_blk->d_f16) = *reinterpret_cast<const uint32_t*>(&ds);
    }
#else
    constexpr unsigned FULL_MASK = 0xffffffffu;
    int q_sum = q;
    q_sum += __shfl_xor_sync(FULL_MASK, q_sum, 16);
    q_sum += __shfl_xor_sync(FULL_MASK, q_sum, 8);
    q_sum += __shfl_xor_sync(FULL_MASK, q_sum, 4);
    q_sum += __shfl_xor_sync(FULL_MASK, q_sum, 2);
    q_sum += __shfl_xor_sync(FULL_MASK, q_sum, 1);
    if (lane == 0) {
        dst_blk->d_f16 = ult::f32_to_f16(d);
        dst_blk->s_f16 = ult::f32_to_f16(d * static_cast<float>(q_sum));
    }
#endif
    dst_blk->qs[lane] = static_cast<int8_t>(q);
}

/* Sub-warp-4 vectorized Group-32 BlockQ8_1 quantization (4 lanes x 8 elements = 32 elements).
 * All 32 lanes in the warp MUST execute this collectively (mask = 0xffffffffu).
 * When active == false, the lane passes zeros through the shuffles and does not write.
 */
__device__ __forceinline__ void subwarp4_quantize_q8_1_vec8(
    const float (&vals)[8],
    int        sub_lane,
    bool       active,
    BlockQ8_1* dst_blk
) {
    float v[8];
    float local_amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        v[i] = active ? ult::finite_or_zero(vals[i]) : 0.0f;
        local_amax = fmaxf(local_amax, fabsf(v[i]));
    }

    constexpr unsigned FULL_MASK = 0xffffffffu;
    float amax = local_amax;
    amax = fmaxf(amax, __shfl_xor_sync(FULL_MASK, amax, 2, 4));
    amax = fmaxf(amax, __shfl_xor_sync(FULL_MASK, amax, 1, 4));

    const float d = amax * (1.0f / 127.0f);
    const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;

    int q[8];
    int local_sum = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        q[i] = clamp_q8(v[i] * inv_d);
        local_sum += q[i];
    }

    int q_sum = local_sum;
    q_sum += __shfl_xor_sync(FULL_MASK, q_sum, 2, 4);
    q_sum += __shfl_xor_sync(FULL_MASK, q_sum, 1, 4);

    if (active) {
        if (sub_lane == 0) {
            const uint32_t ds = static_cast<uint32_t>(ult::f32_to_f16(d)) |
                                (static_cast<uint32_t>(ult::f32_to_f16(d * static_cast<float>(q_sum))) << 16);
            *reinterpret_cast<uint32_t*>(&dst_blk->d_f16) = ds;
        }
        const uint32_t p0 = pack_i8x4(q[0], q[1], q[2], q[3]);
        const uint32_t p1 = pack_i8x4(q[4], q[5], q[6], q[7]);
        uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(dst_blk->qs);
        dst_u32[sub_lane * 2 + 0] = p0;
        dst_u32[sub_lane * 2 + 1] = p1;
    }
}

/* Wave 31: Sub-warp-8 vectorized Group-32 BlockQ8_1 quantization (8 lanes x 4 elements = 32).
 * Uses FULL converged mask 0xffffffffu __shfl_xor_sync with width=8 (NEVER masked redux.sync!).
 * All 32 lanes in the warp MUST execute collectively. */
__device__ __forceinline__ void subwarp8_quantize_q8_1_vec4_prefill(
    const float (&vals)[4],
    int        lane8,
    BlockQ8_1* dst_blk
) {
    float v[4];
    float local_amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        v[i] = ult::finite_or_zero(vals[i]);
        local_amax = fmaxf(local_amax, fabsf(v[i]));
    }

    constexpr unsigned FULL_MASK = 0xffffffffu;
    float amax = local_amax;
    amax = fmaxf(amax, __shfl_xor_sync(FULL_MASK, amax, 4, 8));
    amax = fmaxf(amax, __shfl_xor_sync(FULL_MASK, amax, 2, 8));
    amax = fmaxf(amax, __shfl_xor_sync(FULL_MASK, amax, 1, 8));

    const float d = amax * (1.0f / 127.0f);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const float inv_d = (amax > 0.0f) ? (127.0f * ult::ptx::rcp_approx_ftz_f32(amax)) : 0.0f;
#else
    const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
#endif

    int q[4];
    int local_sum = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        q[i] = clamp_q8(v[i] * inv_d);
        local_sum += q[i];
    }

    int q_sum = local_sum;
    q_sum += __shfl_xor_sync(FULL_MASK, q_sum, 4, 8);
    q_sum += __shfl_xor_sync(FULL_MASK, q_sum, 2, 8);
    q_sum += __shfl_xor_sync(FULL_MASK, q_sum, 1, 8);

    if (lane8 == 0) {
        const __half2 ds = __floats2half2_rn(d, d * static_cast<float>(q_sum));
        *reinterpret_cast<uint32_t*>(&dst_blk->d_f16) = *reinterpret_cast<const uint32_t*>(&ds);
    }
    reinterpret_cast<uint32_t*>(dst_blk->qs)[lane8] = pack_i8x4(q[0], q[1], q[2], q[3]);
}

/* Wave 33/34: Register-direct 4-lane subwarp BlockQ8_1 quantizer for MMA fragment layout
 * (3-shuffle 4x4 transpose, 4-byte aligned STG.32).
 * IMPORTANT: All 32 lanes of the warp must invoke this together for mask 0xffffffffu; caller guards stores via write_ok.
 * BlockQ8_1 is 36 B (36 % 8 == 4), so qs is only 4-byte aligned on odd blocks (use STG.32, NOT uint2 STG.64!). */
__device__ __forceinline__ void subwarp4_quantize_q8_1_vec8_mma_prefill(
    const float (&v)[8],
    int         tid_in_grp,
    bool        write_ok,
    BlockQ8_1*  dst_blk
) {
    float vf[8];
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        vf[i] = ult::finite_or_zero(v[i]);
        amax = fmaxf(amax, fabsf(vf[i]));
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    amax = fmaxf(amax, ult::ptx::shfl_xor_sync_f32(0xffffffffu, amax, 2));
    amax = fmaxf(amax, ult::ptx::shfl_xor_sync_f32(0xffffffffu, amax, 1));
    const float d = amax * (1.0f / 127.0f);
    const float inv_d = (amax > 0.0f) ? (127.0f * ult::ptx::rcp_approx_ftz_f32(amax)) : 0.0f;
#else
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    const float d = amax * (1.0f / 127.0f);
    const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
#endif
    int q[8];
    int qsum = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        q[i] = clamp_q8(vf[i] * inv_d);
        qsum += q[i];
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    qsum += ult::ptx::shfl_xor_sync_s32(0xffffffffu, qsum, 2);
    qsum += ult::ptx::shfl_xor_sync_s32(0xffffffffu, qsum, 1);
#else
    qsum += __shfl_xor_sync(0xffffffffu, qsum, 2);
    qsum += __shfl_xor_sync(0xffffffffu, qsum, 1);
#endif

    auto pack_i8x2 = [](int a, int b) -> uint32_t {
        const uint32_t lo = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(a)));
        const uint32_t hi = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(b)));
        return lo | (hi << 8);
    };
    const uint32_t p0 = pack_i8x2(q[0], q[1]);
    const uint32_t p1 = pack_i8x2(q[2], q[3]);
    const uint32_t p2 = pack_i8x2(q[4], q[5]);
    const uint32_t p3 = pack_i8x2(q[6], q[7]);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t e0 = ult::ptx::shfl_xor_sync_u32(0xffffffffu, (tid_in_grp & 1) ? p0 : p1, 1);
    const uint32_t pair01 = (tid_in_grp & 1) ? (e0 | (p1 << 16)) : (p0 | (e0 << 16));
    const uint32_t e2 = ult::ptx::shfl_xor_sync_u32(0xffffffffu, (tid_in_grp & 1) ? p2 : p3, 1);
    const uint32_t pair23 = (tid_in_grp & 1) ? (e2 | (p3 << 16)) : (p2 | (e2 << 16));
    const uint32_t other  = ult::ptx::shfl_xor_sync_u32(0xffffffffu, (tid_in_grp & 2) ? pair01 : pair23, 2);
#else
    const uint32_t e0 = __shfl_xor_sync(0xffffffffu, (tid_in_grp & 1) ? p0 : p1, 1);
    const uint32_t pair01 = (tid_in_grp & 1) ? (e0 | (p1 << 16)) : (p0 | (e0 << 16));
    const uint32_t e2 = __shfl_xor_sync(0xffffffffu, (tid_in_grp & 1) ? p2 : p3, 1);
    const uint32_t pair23 = (tid_in_grp & 1) ? (e2 | (p3 << 16)) : (p2 | (e2 << 16));
    const uint32_t other  = __shfl_xor_sync(0xffffffffu, (tid_in_grp & 2) ? pair01 : pair23, 2);
#endif
    const uint32_t lo32   = (tid_in_grp & 2) ? other  : pair01;
    const uint32_t hi32   = (tid_in_grp & 2) ? pair23 : other;
    if (write_ok) {
        uint32_t* q32 = reinterpret_cast<uint32_t*>(dst_blk->qs) + tid_in_grp * 2;
        q32[0] = lo32;
        q32[1] = hi32;
        if (tid_in_grp == 0) {
            const __half2 ds = __floats2half2_rn(d, d * static_cast<float>(qsum));
            *reinterpret_cast<uint32_t*>(&dst_blk->d_f16) = *reinterpret_cast<const uint32_t*>(&ds);
        }
    }
}

/* Coherent (non-.nc) 8-element BF16 load for buffers mutated within the same kernel launch. */
__device__ __forceinline__ void load_bf16x8_coherent(const uint16_t* ptr, float (&out)[8]) {
    if ((reinterpret_cast<uintptr_t>(ptr) & 15u) == 0u) {
        const uint4 v = *reinterpret_cast<const uint4*>(ptr);
        out[0] = ult::bf16_to_f32(static_cast<uint16_t>(v.x & 0xFFFFu));
        out[1] = ult::bf16_to_f32(static_cast<uint16_t>(v.x >> 16));
        out[2] = ult::bf16_to_f32(static_cast<uint16_t>(v.y & 0xFFFFu));
        out[3] = ult::bf16_to_f32(static_cast<uint16_t>(v.y >> 16));
        out[4] = ult::bf16_to_f32(static_cast<uint16_t>(v.z & 0xFFFFu));
        out[5] = ult::bf16_to_f32(static_cast<uint16_t>(v.z >> 16));
        out[6] = ult::bf16_to_f32(static_cast<uint16_t>(v.w & 0xFFFFu));
        out[7] = ult::bf16_to_f32(static_cast<uint16_t>(v.w >> 16));
    } else {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            out[i] = ult::bf16_to_f32(ptr[i]);
        }
    }
}

/* Load 8 consecutive BF16 values using 128-bit uint4 when 16B-aligned, else safe scalar loads. */
__device__ __forceinline__ void load_bf16x8(const uint16_t* ptr, float (&out)[8]) {
    if ((reinterpret_cast<uintptr_t>(ptr) & 15u) == 0u) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        const uint4 v = ult::ptx::ldg_u4(ptr);
#else
        const uint4 v = *reinterpret_cast<const uint4*>(ptr);
#endif
        out[0] = ult::bf16_to_f32(static_cast<uint16_t>(v.x & 0xFFFFu));
        out[1] = ult::bf16_to_f32(static_cast<uint16_t>(v.x >> 16));
        out[2] = ult::bf16_to_f32(static_cast<uint16_t>(v.y & 0xFFFFu));
        out[3] = ult::bf16_to_f32(static_cast<uint16_t>(v.y >> 16));
        out[4] = ult::bf16_to_f32(static_cast<uint16_t>(v.z & 0xFFFFu));
        out[5] = ult::bf16_to_f32(static_cast<uint16_t>(v.z >> 16));
        out[6] = ult::bf16_to_f32(static_cast<uint16_t>(v.w & 0xFFFFu));
        out[7] = ult::bf16_to_f32(static_cast<uint16_t>(v.w >> 16));
    } else {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            out[i] = ult::bf16_to_f32(__ldg(ptr + i));
        }
    }
}

/* Stage BlockQ8_1 from global memory into pre-scaled SMEM BlockQ8_1_Pre (d2=2*d, neg_s3=-3*s). */
__device__ __forceinline__ void stage_q8_1_pre(
    const BlockQ8_1& src,
    BlockQ8_1_Pre&   dst
) {
    dst.d2 = 2.0f * ult::f16_to_f32(__ldg(&src.d_f16));
    dst.neg_s3 = -3.0f * ult::f16_to_f32(__ldg(&src.s_f16));
    const int32_t* src_u32 = reinterpret_cast<const int32_t*>(src.qs);
    int32_t* dst_u32 = reinterpret_cast<int32_t*>(dst.qs);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        dst_u32[i] = __ldg(src_u32 + i);
    }
}

} /* namespace quant */
} /* namespace ult */

#endif /* defined(__CUDACC__) */

#endif /* ULT_QUANT_Q8_1_CUH */
