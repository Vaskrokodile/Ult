#include "ult/quant/ggml_vecdotq.cuh"
#include "ult/quant/q8_1.cuh"

#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstring>

#include <cuda_runtime.h>

namespace ult::quant::detail {

constexpr int kGemvWarpsPerCta = 4;
constexpr int kGemvThreads     = kGemvWarpsPerCta * 32;
constexpr int kW2SmemQ8Tile    = 256; /* 256 BlockQ8_1_Pre = 10,240 B = K_tile 8192 */
constexpr int kQ8SmemMaxBlks   = 128; /* 128 BlockQ8_1 = 4,608 B = K <= 4096 */
constexpr int kLmHeadCtas      = 128;

/* Compact SMEM BlockQ8_1 representation (40 B: pre-converted FP32 d, s + 8 x int32 qs). */
struct __align__(16) SmemQ8_1 {
    int32_t qs[8];
    float   d;
    float   s;
};

__device__ __forceinline__ void stage_q8_1_smem(
    const BlockQ8_1* __restrict__ src,
    SmemQ8_1*        __restrict__ dst,
    int                           n_q8,
    int                           tid
) {
    for (int i = tid; i < n_q8; i += kGemvThreads) {
        const int32_t* s32 = reinterpret_cast<const int32_t*>(src[i].qs);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            dst[i].qs[k] = __ldg(s32 + k);
        }
        dst[i].d = ult::f16_to_f32(__ldg(&src[i].d_f16));
        dst[i].s = ult::f16_to_f32(__ldg(&src[i].s_f16));
    }
}

/* Shared helper: dot one BlockQ4_K chunk (64 weights = 2x32B) against two SmemQ8_1/global Q8_1 blocks
 * using 128-bit ldg_u4 (qs + c*32 is provably 16B-aligned since sizeof(BlockQ4_K)=144, offsetof(qs)=16). */
__device__ __forceinline__ float q4k_chunk64_u4_dot(
    const BlockQ4_K* __restrict__ blk,
    int                           c,
    float                         d,
    float                         dmin,
    const int32_t*                x0_u32,
    const int32_t*                x1_u32,
    float                         dx0,
    float                         sx0,
    float                         dx1,
    float                         sx1
) {
    uint32_t d03 = 0u, m03 = 0u, d47 = 0u, m47 = 0u;
    ult::quant::get_scales_mins_k4_branchless(blk->scales, d03, m03, d47, m47);
    const int shift0 = (c & 1) * 16;
    const int shift1 = shift0 + 8;
    const uint32_t d_pack = (c < 2) ? d03 : d47;
    const uint32_t m_pack = (c < 2) ? m03 : m47;
    const float sc0 = static_cast<float>((d_pack >> shift0) & 0xFFu);
    const float sc1 = static_cast<float>((d_pack >> shift1) & 0xFFu);
    const float mn0 = static_cast<float>((m_pack >> shift0) & 0xFFu);
    const float mn1 = static_cast<float>((m_pack >> shift1) & 0xFFu);

    const uint8_t* qs_ptr = blk->qs + c * 32;
    const uint4 v0 = ult::quant::ldg_u4_exact(qs_ptr);
    const uint4 v1 = ult::quant::ldg_u4_exact(qs_ptr + 16);

    int32_t dot0 = 0;
    int32_t dot1 = 0;
    dot0 = ult::quant::dp4a(static_cast<int32_t>(v0.x & 0x0F0F0F0Fu), x0_u32[0], dot0);
    dot1 = ult::quant::dp4a(static_cast<int32_t>((v0.x >> 4) & 0x0F0F0F0Fu), x1_u32[0], dot1);
    dot0 = ult::quant::dp4a(static_cast<int32_t>(v0.y & 0x0F0F0F0Fu), x0_u32[1], dot0);
    dot1 = ult::quant::dp4a(static_cast<int32_t>((v0.y >> 4) & 0x0F0F0F0Fu), x1_u32[1], dot1);
    dot0 = ult::quant::dp4a(static_cast<int32_t>(v0.z & 0x0F0F0F0Fu), x0_u32[2], dot0);
    dot1 = ult::quant::dp4a(static_cast<int32_t>((v0.z >> 4) & 0x0F0F0F0Fu), x1_u32[2], dot1);
    dot0 = ult::quant::dp4a(static_cast<int32_t>(v0.w & 0x0F0F0F0Fu), x0_u32[3], dot0);
    dot1 = ult::quant::dp4a(static_cast<int32_t>((v0.w >> 4) & 0x0F0F0F0Fu), x1_u32[3], dot1);

    dot0 = ult::quant::dp4a(static_cast<int32_t>(v1.x & 0x0F0F0F0Fu), x0_u32[4], dot0);
    dot1 = ult::quant::dp4a(static_cast<int32_t>((v1.x >> 4) & 0x0F0F0F0Fu), x1_u32[4], dot1);
    dot0 = ult::quant::dp4a(static_cast<int32_t>(v1.y & 0x0F0F0F0Fu), x0_u32[5], dot0);
    dot1 = ult::quant::dp4a(static_cast<int32_t>((v1.y >> 4) & 0x0F0F0F0Fu), x1_u32[5], dot1);
    dot0 = ult::quant::dp4a(static_cast<int32_t>(v1.z & 0x0F0F0F0Fu), x0_u32[6], dot0);
    dot1 = ult::quant::dp4a(static_cast<int32_t>((v1.z >> 4) & 0x0F0F0F0Fu), x1_u32[6], dot1);
    dot0 = ult::quant::dp4a(static_cast<int32_t>(v1.w & 0x0F0F0F0Fu), x0_u32[7], dot0);
    dot1 = ult::quant::dp4a(static_cast<int32_t>((v1.w >> 4) & 0x0F0F0F0Fu), x1_u32[7], dot1);

    const float sum_d = fmaf(sc0 * dx0, static_cast<float>(dot0),
                             sc1 * dx1 * static_cast<float>(dot1));
    const float sum_m = fmaf(mn0, sx0, mn1 * sx1);
    return fmaf(d, sum_d, -dmin * sum_m);
}

/* =========================================================================
 * Q4_K GEMV Kernel (1 warp = 1 output row, 4 lanes/block -> 8 blocks/step)
 *   - 128-bit ldg_u4 loads on qs (provably 16B-aligned)
 *   - SMEM BlockQ8_1 staging when n_blocks <= 16 (K <= 4096)
 * ========================================================================= */
template <bool UseSmem>
__global__ __launch_bounds__(kGemvThreads, 6) void gemv_q4k_kernel(
    const BlockQ4_K* __restrict__ weights,
    const BlockQ8_1* __restrict__ activations,
    uint16_t* __restrict__        out_bf16,
    int                           out_features,
    int                           n_blocks
) {
    __shared__ SmemQ8_1 s_q8[UseSmem ? kQ8SmemMaxBlks : 1];

    const int tid     = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int row     = static_cast<int>(blockIdx.x) * kGemvWarpsPerCta + warp_id;

    if constexpr (UseSmem) {
        stage_q8_1_smem(activations, s_q8, n_blocks << 3, tid);
        __syncthreads();
    }

    float acc = 0.0f;
    if (row < out_features) {
        const int64_t row_off = static_cast<int64_t>(row) * static_cast<int64_t>(n_blocks);
        const BlockQ4_K* row_w = weights + row_off;
        const int b_lane = lane >> 2;
        const int c      = lane & 3;

        for (int b = b_lane; b < n_blocks; b += 8) {
            const BlockQ4_K* blk = row_w + b;
            const float d    = ult::f16_to_f32(__ldg(&blk->d));
            const float dmin = ult::f16_to_f32(__ldg(&blk->dmin));
            const int q8_i0 = (b << 3) + (2 * c + 0);
            const int q8_i1 = (b << 3) + (2 * c + 1);
            if constexpr (UseSmem) {
                acc += q4k_chunk64_u4_dot(
                    blk, c, d, dmin,
                    s_q8[q8_i0].qs, s_q8[q8_i1].qs,
                    s_q8[q8_i0].d, s_q8[q8_i0].s,
                    s_q8[q8_i1].d, s_q8[q8_i1].s);
            } else {
                const BlockQ8_1* bq0 = activations + q8_i0;
                const BlockQ8_1* bq1 = activations + q8_i1;
                acc += q4k_chunk64_u4_dot(
                    blk, c, d, dmin,
                    reinterpret_cast<const int32_t*>(bq0->qs),
                    reinterpret_cast<const int32_t*>(bq1->qs),
                    ult::f16_to_f32(bq0->d_f16), ult::f16_to_f32(bq0->s_f16),
                    ult::f16_to_f32(bq1->d_f16), ult::f16_to_f32(bq1->s_f16));
            }
        }
    }

    const float sum = ult::warp_reduce_sum(acc);
    if (lane == 0 && row < out_features) {
        out_bf16[row] = ult::f32_to_bf16(sum);
    }
}

/* =========================================================================
 * Q4_K Small-K (n_blocks <= 4, e.g. LFM2 K=1024) Full-Warp Kernel
 *   - 8 lanes/block (b_lane = lane >> 3, sub = lane & 7): 0% dead lanes!
 *   - Each lane reads 1 x uint4 (16B = 32 weights) -> 100% coalesced, 0 idle lanes!
 * ========================================================================= */
__global__ __launch_bounds__(kGemvThreads, 8) void gemv_q4k_smallk_kernel(
    const BlockQ4_K* __restrict__ weights,
    const BlockQ8_1* __restrict__ activations,
    uint16_t* __restrict__        out_bf16,
    int                           out_features,
    int                           n_blocks
) {
    __shared__ SmemQ8_1 s_q8[32]; /* n_blocks <= 4 -> <= 32 BlockQ8_1 (1,280 B) */

    const int tid     = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int row     = static_cast<int>(blockIdx.x) * kGemvWarpsPerCta + warp_id;

    stage_q8_1_smem(activations, s_q8, n_blocks << 3, tid);
    __syncthreads();

    float acc = 0.0f;
    if (row < out_features) {
        const int b_lane = lane >> 3; /* 0..3 */
        const int sub    = lane & 7;  /* 0..7: c = sub >> 1, half = sub & 1 */
        const int c      = sub >> 1;  /* 0..3 */
        const int half   = sub & 1;   /* 0 = first 16B of qs+c*32, 1 = second 16B */
        if (b_lane < n_blocks) {
            const BlockQ4_K* blk = weights + static_cast<int64_t>(row) * n_blocks + b_lane;
            const float d    = ult::f16_to_f32(__ldg(&blk->d));
            const float dmin = ult::f16_to_f32(__ldg(&blk->dmin));

            uint32_t d03 = 0u, m03 = 0u, d47 = 0u, m47 = 0u;
            ult::quant::get_scales_mins_k4_branchless(blk->scales, d03, m03, d47, m47);
            const int shift0 = (c & 1) * 16;
            const int shift1 = shift0 + 8;
            const uint32_t d_pack = (c < 2) ? d03 : d47;
            const uint32_t m_pack = (c < 2) ? m03 : m47;
            const float sc0 = static_cast<float>((d_pack >> shift0) & 0xFFu);
            const float sc1 = static_cast<float>((d_pack >> shift1) & 0xFFu);
            const float mn0 = static_cast<float>((m_pack >> shift0) & 0xFFu);
            const float mn1 = static_cast<float>((m_pack >> shift1) & 0xFFu);

            const uint4 v = ult::quant::ldg_u4_exact(blk->qs + c * 32 + half * 16);
            const int q8_i0 = (b_lane << 3) + (2 * c + 0);
            const int q8_i1 = (b_lane << 3) + (2 * c + 1);
            const int x_off = half * 4;

            int32_t dot0 = 0;
            int32_t dot1 = 0;
            dot0 = ult::quant::dp4a(static_cast<int32_t>(v.x & 0x0F0F0F0Fu), s_q8[q8_i0].qs[x_off + 0], dot0);
            dot1 = ult::quant::dp4a(static_cast<int32_t>((v.x >> 4) & 0x0F0F0F0Fu), s_q8[q8_i1].qs[x_off + 0], dot1);
            dot0 = ult::quant::dp4a(static_cast<int32_t>(v.y & 0x0F0F0F0Fu), s_q8[q8_i0].qs[x_off + 1], dot0);
            dot1 = ult::quant::dp4a(static_cast<int32_t>((v.y >> 4) & 0x0F0F0F0Fu), s_q8[q8_i1].qs[x_off + 1], dot1);
            dot0 = ult::quant::dp4a(static_cast<int32_t>(v.z & 0x0F0F0F0Fu), s_q8[q8_i0].qs[x_off + 2], dot0);
            dot1 = ult::quant::dp4a(static_cast<int32_t>((v.z >> 4) & 0x0F0F0F0Fu), s_q8[q8_i1].qs[x_off + 2], dot1);
            dot0 = ult::quant::dp4a(static_cast<int32_t>(v.w & 0x0F0F0F0Fu), s_q8[q8_i0].qs[x_off + 3], dot0);
            dot1 = ult::quant::dp4a(static_cast<int32_t>((v.w >> 4) & 0x0F0F0F0Fu), s_q8[q8_i1].qs[x_off + 3], dot1);

            const float sum_d = fmaf(sc0 * s_q8[q8_i0].d, static_cast<float>(dot0),
                                     sc1 * s_q8[q8_i1].d * static_cast<float>(dot1));
            acc = d * sum_d;
            if (half == 0) {
                acc = fmaf(-dmin, fmaf(mn0, s_q8[q8_i0].s, mn1 * s_q8[q8_i1].s), acc);
            }
        }
    }

    const float sum = ult::warp_reduce_sum(acc);
    if (lane == 0 && row < out_features) {
        out_bf16[row] = ult::f32_to_bf16(sum);
    }
}

/* =========================================================================
 * Q4_K Small-K (n_blocks <= 4) M=1..4 Speculative-Verify GEMV
 * Uses exact same 8-lanes/block reduction order as gemv_q4k_smallk_kernel!
 * ========================================================================= */
__global__ __launch_bounds__(kGemvThreads, 4) void gemv_q4k_m4_smallk_kernel(
    const BlockQ4_K* __restrict__ weights,
    const BlockQ8_1* __restrict__ activations,
    uint16_t* __restrict__        out_bf16,
    int                           out_features,
    int                           n_blocks,
    int                           num_tokens
) {
    __shared__ SmemQ8_1 s_q8[4][32];
    const int tid     = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int row     = static_cast<int>(blockIdx.x) * kGemvWarpsPerCta + warp_id;
    const int n_q8    = n_blocks << 3;

    for (int m = 0; m < num_tokens; ++m) {
        stage_q8_1_smem(activations + static_cast<size_t>(m) * static_cast<size_t>(n_q8), s_q8[m], n_q8, tid);
    }
    __syncthreads();

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    if (row < out_features) {
        const int b_lane = lane >> 3;
        const int sub    = lane & 7;
        const int c      = sub >> 1;
        const int half   = sub & 1;
        if (b_lane < n_blocks) {
            const BlockQ4_K* blk = weights + static_cast<int64_t>(row) * n_blocks + b_lane;
            const float d    = ult::f16_to_f32(__ldg(&blk->d));
            const float dmin = ult::f16_to_f32(__ldg(&blk->dmin));
            uint32_t d03 = 0u, m03 = 0u, d47 = 0u, m47 = 0u;
            ult::quant::get_scales_mins_k4_branchless(blk->scales, d03, m03, d47, m47);
            const int shift0 = (c & 1) * 16;
            const uint32_t d_pack = (c < 2) ? d03 : d47;
            const uint32_t m_pack = (c < 2) ? m03 : m47;
            const float sc0 = static_cast<float>((d_pack >> shift0) & 0xFFu);
            const float sc1 = static_cast<float>((d_pack >> (shift0 + 8)) & 0xFFu);
            const float mn0 = static_cast<float>((m_pack >> shift0) & 0xFFu);
            const float mn1 = static_cast<float>((m_pack >> (shift0 + 8)) & 0xFFu);
            const uint4 v = ult::quant::ldg_u4_exact(blk->qs + c * 32 + half * 16);
            const int i0 = (b_lane << 3) + (2 * c + 0);
            const int i1 = (b_lane << 3) + (2 * c + 1);
            const int xo = half * 4;

            auto do_tok = [&](int m, float& a) {
                int32_t dot0 = 0, dot1 = 0;
                dot0 = ult::quant::dp4a(static_cast<int32_t>(v.x & 0x0F0F0F0Fu), s_q8[m][i0].qs[xo + 0], dot0);
                dot1 = ult::quant::dp4a(static_cast<int32_t>((v.x >> 4) & 0x0F0F0F0Fu), s_q8[m][i1].qs[xo + 0], dot1);
                dot0 = ult::quant::dp4a(static_cast<int32_t>(v.y & 0x0F0F0F0Fu), s_q8[m][i0].qs[xo + 1], dot0);
                dot1 = ult::quant::dp4a(static_cast<int32_t>((v.y >> 4) & 0x0F0F0F0Fu), s_q8[m][i1].qs[xo + 1], dot1);
                dot0 = ult::quant::dp4a(static_cast<int32_t>(v.z & 0x0F0F0F0Fu), s_q8[m][i0].qs[xo + 2], dot0);
                dot1 = ult::quant::dp4a(static_cast<int32_t>((v.z >> 4) & 0x0F0F0F0Fu), s_q8[m][i1].qs[xo + 2], dot1);
                dot0 = ult::quant::dp4a(static_cast<int32_t>(v.w & 0x0F0F0F0Fu), s_q8[m][i0].qs[xo + 3], dot0);
                dot1 = ult::quant::dp4a(static_cast<int32_t>((v.w >> 4) & 0x0F0F0F0Fu), s_q8[m][i1].qs[xo + 3], dot1);
                const float sum_d = fmaf(sc0 * s_q8[m][i0].d, static_cast<float>(dot0),
                                         sc1 * s_q8[m][i1].d * static_cast<float>(dot1));
                float r = d * sum_d;
                if (half == 0) r = fmaf(-dmin, fmaf(mn0, s_q8[m][i0].s, mn1 * s_q8[m][i1].s), r);
                a = r;
            };
            do_tok(0, acc0);
            if (num_tokens > 1) do_tok(1, acc1);
            if (num_tokens > 2) do_tok(2, acc2);
            if (num_tokens > 3) do_tok(3, acc3);
        }
    }

    const float s0 = ult::warp_reduce_sum(acc0);
    const float s1 = (num_tokens > 1) ? ult::warp_reduce_sum(acc1) : 0.0f;
    const float s2 = (num_tokens > 2) ? ult::warp_reduce_sum(acc2) : 0.0f;
    const float s3 = (num_tokens > 3) ? ult::warp_reduce_sum(acc3) : 0.0f;
    if (lane == 0 && row < out_features) {
        const size_t n = static_cast<size_t>(out_features);
        out_bf16[row] = ult::f32_to_bf16(s0);
        if (num_tokens > 1) out_bf16[n + row] = ult::f32_to_bf16(s1);
        if (num_tokens > 2) out_bf16[2 * n + row] = ult::f32_to_bf16(s2);
        if (num_tokens > 3) out_bf16[3 * n + row] = ult::f32_to_bf16(s3);
    }
}

/* =========================================================================
 * Q4_K M=1..4 Speculative-Verify GEMV (reads each BlockQ4_K weight once!)
 * 4 lanes per BlockQ4_K (b_lane = lane >> 2, c = lane & 3, b += 8).
 * ========================================================================= */
__global__ __launch_bounds__(kGemvThreads, 4) void gemv_q4k_m4_kernel(
    const BlockQ4_K* __restrict__ weights,
    const BlockQ8_1* __restrict__ activations,
    uint16_t* __restrict__        out_bf16,
    int                           out_features,
    int                           n_blocks,
    int                           num_tokens
) {
    const int tid     = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int row     = static_cast<int>(blockIdx.x) * kGemvWarpsPerCta + warp_id;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    if (row < out_features) {
        const int64_t row_off = static_cast<int64_t>(row) * static_cast<int64_t>(n_blocks);
        const int64_t n_q8    = static_cast<int64_t>(n_blocks) << 3;
        const BlockQ4_K* row_w = weights + row_off;
        const int b_lane = lane >> 2;
        const int c      = lane & 3;
        const int shift0 = (c & 1) * 16;
        const int shift1 = shift0 + 8;

        for (int b = b_lane; b < n_blocks; b += 8) {
            const BlockQ4_K* blk = row_w + b;
            const float d    = ult::f16_to_f32(__ldg(&blk->d));
            const float dmin = ult::f16_to_f32(__ldg(&blk->dmin));

            uint32_t d03 = 0u, m03 = 0u, d47 = 0u, m47 = 0u;
            ult::quant::get_scales_mins_k4_branchless(blk->scales, d03, m03, d47, m47);

            const uint32_t d_pack = (c < 2) ? d03 : d47;
            const uint32_t m_pack = (c < 2) ? m03 : m47;
            const float sc0 = static_cast<float>((d_pack >> shift0) & 0xFFu);
            const float sc1 = static_cast<float>((d_pack >> shift1) & 0xFFu);
            const float mn0 = static_cast<float>((m_pack >> shift0) & 0xFFu);
            const float mn1 = static_cast<float>((m_pack >> shift1) & 0xFFu);

            const uint8_t* qs_ptr = blk->qs + c * 32;
            const int64_t x_blk_off = (static_cast<int64_t>(b) << 3) + (2 * c);

            int32_t dot0_0 = 0, dot1_0 = 0;
            int32_t dot0_1 = 0, dot1_1 = 0;
            int32_t dot0_2 = 0, dot1_2 = 0;
            int32_t dot0_3 = 0, dot1_3 = 0;

            const BlockQ8_1* a0 = activations + x_blk_off;
            const BlockQ8_1* a1 = a0 + n_q8;
            const BlockQ8_1* a2 = a1 + n_q8;
            const BlockQ8_1* a3 = a2 + n_q8;

#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const uint32_t v    = ult::quant::load_u32_a4(qs_ptr + k * 4);
                const int32_t  q_lo = static_cast<int32_t>(v & 0x0F0F0F0Fu);
                const int32_t  q_hi = static_cast<int32_t>((v >> 4) & 0x0F0F0F0Fu);

                dot0_0 = ult::quant::dp4a(q_lo, __ldg(reinterpret_cast<const int32_t*>(a0[0].qs) + k), dot0_0);
                dot1_0 = ult::quant::dp4a(q_hi, __ldg(reinterpret_cast<const int32_t*>(a0[1].qs) + k), dot1_0);
                if (num_tokens > 1) {
                    dot0_1 = ult::quant::dp4a(q_lo, __ldg(reinterpret_cast<const int32_t*>(a1[0].qs) + k), dot0_1);
                    dot1_1 = ult::quant::dp4a(q_hi, __ldg(reinterpret_cast<const int32_t*>(a1[1].qs) + k), dot1_1);
                }
                if (num_tokens > 2) {
                    dot0_2 = ult::quant::dp4a(q_lo, __ldg(reinterpret_cast<const int32_t*>(a2[0].qs) + k), dot0_2);
                    dot1_2 = ult::quant::dp4a(q_hi, __ldg(reinterpret_cast<const int32_t*>(a2[1].qs) + k), dot1_2);
                }
                if (num_tokens > 3) {
                    dot0_3 = ult::quant::dp4a(q_lo, __ldg(reinterpret_cast<const int32_t*>(a3[0].qs) + k), dot0_3);
                    dot1_3 = ult::quant::dp4a(q_hi, __ldg(reinterpret_cast<const int32_t*>(a3[1].qs) + k), dot1_3);
                }
            }

            auto finalize = [&](const BlockQ8_1* a, int32_t dt0, int32_t dt1, float& acc) {
                const float dx0 = ult::f16_to_f32(__ldg(&a[0].d_f16));
                const float sx0 = ult::f16_to_f32(__ldg(&a[0].s_f16));
                const float dx1 = ult::f16_to_f32(__ldg(&a[1].d_f16));
                const float sx1 = ult::f16_to_f32(__ldg(&a[1].s_f16));
                const float sum_d = fmaf(sc0 * dx0, static_cast<float>(dt0),
                                         sc1 * dx1 * static_cast<float>(dt1));
                const float sum_m = fmaf(mn0, sx0, mn1 * sx1);
                acc += fmaf(d, sum_d, -dmin * sum_m);
            };

            finalize(a0, dot0_0, dot1_0, acc0);
            if (num_tokens > 1) finalize(a1, dot0_1, dot1_1, acc1);
            if (num_tokens > 2) finalize(a2, dot0_2, dot1_2, acc2);
            if (num_tokens > 3) finalize(a3, dot0_3, dot1_3, acc3);
        }
    }

    const float s0 = ult::warp_reduce_sum(acc0);
    const float s1 = (num_tokens > 1) ? ult::warp_reduce_sum(acc1) : 0.0f;
    const float s2 = (num_tokens > 2) ? ult::warp_reduce_sum(acc2) : 0.0f;
    const float s3 = (num_tokens > 3) ? ult::warp_reduce_sum(acc3) : 0.0f;
    if (lane == 0 && row < out_features) {
        const int64_t n = static_cast<int64_t>(out_features);
        out_bf16[row] = ult::f32_to_bf16(s0);
        if (num_tokens > 1) out_bf16[n + row] = ult::f32_to_bf16(s1);
        if (num_tokens > 2) out_bf16[2 * n + row] = ult::f32_to_bf16(s2);
        if (num_tokens > 3) out_bf16[3 * n + row] = ult::f32_to_bf16(s3);
    }
}

/* =========================================================================
 * Q5_K GEMV Kernel (1 warp = 1 output row, 4 lanes/block -> 8 blocks/step)
 * ========================================================================= */
__global__ __launch_bounds__(kGemvThreads, 4) void gemv_q5k_kernel(
    const BlockQ5_K* __restrict__ weights,
    const BlockQ8_1* __restrict__ activations,
    uint16_t* __restrict__        out_bf16,
    int                           out_features,
    int                           n_blocks
) {
    const int tid     = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int row     = static_cast<int>(blockIdx.x) * kGemvWarpsPerCta + warp_id;

    float acc = 0.0f;
    if (row < out_features) {
        const int64_t row_off = static_cast<int64_t>(row) * static_cast<int64_t>(n_blocks);
        const BlockQ5_K* row_w = weights + row_off;
        const int b_lane   = lane >> 2;
        const int c        = lane & 3;
        const int shift0   = (c & 1) * 16;
        const int shift1   = shift0 + 8;
        const int h_shift0 = 2 * c;
        const int h_shift1 = 2 * c + 1;

        for (int b = b_lane; b < n_blocks; b += 8) {
            const BlockQ5_K* blk = row_w + b;
            const float d    = ult::f16_to_f32(__ldg(&blk->d));
            const float dmin = ult::f16_to_f32(__ldg(&blk->dmin));

            uint32_t d03 = 0u, m03 = 0u, d47 = 0u, m47 = 0u;
            ult::quant::get_scales_mins_k4_branchless(blk->scales, d03, m03, d47, m47);

            const uint32_t d_pack = (c < 2) ? d03 : d47;
            const uint32_t m_pack = (c < 2) ? m03 : m47;
            const float sc0 = static_cast<float>((d_pack >> shift0) & 0xFFu);
            const float sc1 = static_cast<float>((d_pack >> shift1) & 0xFFu);
            const float mn0 = static_cast<float>((m_pack >> shift0) & 0xFFu);
            const float mn1 = static_cast<float>((m_pack >> shift1) & 0xFFu);

            const BlockQ8_1* bq0 = activations + (b << 3) + (2 * c + 0);
            const BlockQ8_1* bq1 = activations + (b << 3) + (2 * c + 1);
            const int32_t* x0_u32 = reinterpret_cast<const int32_t*>(bq0->qs);
            const int32_t* x1_u32 = reinterpret_cast<const int32_t*>(bq1->qs);
            const uint8_t* qs_ptr = blk->qs + c * 32;

            int32_t dot0 = 0;
            int32_t dot1 = 0;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const uint32_t v  = ult::quant::load_u32_a4(qs_ptr + k * 4);
                const uint32_t qh = ult::quant::load_u32_a4(blk->qh + k * 4);
                const uint32_t h0 = ((qh >> h_shift0) & 0x01010101u) << 4;
                const uint32_t h1 = ((qh >> h_shift1) & 0x01010101u) << 4;
                dot0 = ult::quant::dp4a(static_cast<int32_t>((v & 0x0F0F0F0Fu) | h0), __ldg(x0_u32 + k), dot0);
                dot1 = ult::quant::dp4a(static_cast<int32_t>(((v >> 4) & 0x0F0F0F0Fu) | h1), __ldg(x1_u32 + k), dot1);
            }

            const float dx0 = ult::f16_to_f32(__ldg(&bq0->d_f16));
            const float sx0 = ult::f16_to_f32(__ldg(&bq0->s_f16));
            const float dx1 = ult::f16_to_f32(__ldg(&bq1->d_f16));
            const float sx1 = ult::f16_to_f32(__ldg(&bq1->s_f16));

            const float sum_d = fmaf(sc0 * dx0, static_cast<float>(dot0),
                                     sc1 * dx1 * static_cast<float>(dot1));
            const float sum_m = fmaf(mn0, sx0, mn1 * sx1);
            acc = fmaf(d, sum_d, fmaf(-dmin, sum_m, acc));
        }
    }

    const float sum = ult::warp_reduce_sum(acc);
    if (lane == 0 && row < out_features) {
        out_bf16[row] = ult::f32_to_bf16(sum);
    }
}

/* =========================================================================
 * Q6_K_SoA Helper: dot 1/4 of a super-block (n in {0,1}, sub in {0,1})
 * Uses 3x 128-bit ldg_u4 (ql0, ql1, qh read ONCE!), __vsubss4, SMEM Q8_1.
 * ========================================================================= */
__device__ __forceinline__ float q6k_soa_sub_u4_dot(
    const uint8_t*  __restrict__ ql_row,
    const uint8_t*  __restrict__ qh_row,
    const int8_t*   __restrict__ sc_row,
    const uint16_t* __restrict__ d_row,
    const SmemQ8_1*              s_q8,
    int                          b,
    int                          n,
    int                          sub
) {
    const int byte_off = sub * 16;
    const int x_off    = sub * 4;

    const uint4 ql0 = ult::quant::ldg_u4_exact(ql_row + b * 128 + n * 64 + byte_off);
    const uint4 ql1 = ult::quant::ldg_u4_exact(ql_row + b * 128 + n * 64 + 32 + byte_off);
    const uint4 qh  = ult::quant::ldg_u4_exact(qh_row + b * 64  + n * 32 + byte_off);

    const int8_t* sc_base = sc_row + b * 16 + n * 8 + sub;
    const int q8_base = (b << 3) + n * 4;

    auto step_k = [](uint32_t l0, uint32_t l1, uint32_t h0,
                     const int32_t* x0, const int32_t* x1, const int32_t* x2, const int32_t* x3,
                     int k, int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3) {
        const uint32_t w0 = (l0 & 0x0F0F0F0Fu) | ((h0 & 0x03030303u) << 4);
        const uint32_t w1 = (l1 & 0x0F0F0F0Fu) | (((h0 >> 2) & 0x03030303u) << 4);
        const uint32_t w2 = ((l0 >> 4) & 0x0F0F0F0Fu) | (((h0 >> 4) & 0x03030303u) << 4);
        const uint32_t w3 = ((l1 >> 4) & 0x0F0F0F0Fu) | (((h0 >> 6) & 0x03030303u) << 4);
        d0 = ult::quant::dp4a(ult::quant::q6_sub32_i8x4(w0), x0[k], d0);
        d1 = ult::quant::dp4a(ult::quant::q6_sub32_i8x4(w1), x1[k], d1);
        d2 = ult::quant::dp4a(ult::quant::q6_sub32_i8x4(w2), x2[k], d2);
        d3 = ult::quant::dp4a(ult::quant::q6_sub32_i8x4(w3), x3[k], d3);
    };

    const int32_t* x0 = s_q8[q8_base + 0].qs + x_off;
    const int32_t* x1 = s_q8[q8_base + 1].qs + x_off;
    const int32_t* x2 = s_q8[q8_base + 2].qs + x_off;
    const int32_t* x3 = s_q8[q8_base + 3].qs + x_off;

    int32_t dot0 = 0, dot1 = 0, dot2 = 0, dot3 = 0;
    step_k(ql0.x, ql1.x, qh.x, x0, x1, x2, x3, 0, dot0, dot1, dot2, dot3);
    step_k(ql0.y, ql1.y, qh.y, x0, x1, x2, x3, 1, dot0, dot1, dot2, dot3);
    step_k(ql0.z, ql1.z, qh.z, x0, x1, x2, x3, 2, dot0, dot1, dot2, dot3);
    step_k(ql0.w, ql1.w, qh.w, x0, x1, x2, x3, 3, dot0, dot1, dot2, dot3);

    float sub_sum = s_q8[q8_base + 0].d * static_cast<float>(static_cast<int32_t>(__ldg(sc_base + 0)) * dot0);
    sub_sum = fmaf(s_q8[q8_base + 1].d, static_cast<float>(static_cast<int32_t>(__ldg(sc_base + 2)) * dot1), sub_sum);
    sub_sum = fmaf(s_q8[q8_base + 2].d, static_cast<float>(static_cast<int32_t>(__ldg(sc_base + 4)) * dot2), sub_sum);
    sub_sum = fmaf(s_q8[q8_base + 3].d, static_cast<float>(static_cast<int32_t>(__ldg(sc_base + 6)) * dot3), sub_sum);
    return ult::f16_to_f32(__ldg(d_row + b)) * sub_sum;
}

__device__ __forceinline__ float q6k_soa_row_dot_u4(
    const uint8_t*  __restrict__ row_ptr,
    const SmemQ8_1*              s_q8,
    int                          n_blocks,
    int                          lane
) {
    const uint8_t*  ql_row = row_ptr;
    const uint8_t*  qh_row = row_ptr + n_blocks * 128;
    const int8_t*   sc_row = reinterpret_cast<const int8_t*>(row_ptr + n_blocks * 192);
    const uint16_t* d_row  = reinterpret_cast<const uint16_t*>(row_ptr + n_blocks * 208);

    const int b_lane = lane >> 2;
    const int n      = (lane >> 1) & 1;
    const int sub    = lane & 1;
    float acc = 0.0f;
    for (int b = b_lane; b < n_blocks; b += 8) {
        acc += q6k_soa_sub_u4_dot(ql_row, qh_row, sc_row, d_row, s_q8, b, n, sub);
    }
    return ult::warp_reduce_sum(acc);
}

/* 8-lane-per-block full-warp dot for Q6_K_SoA when n_blocks <= 4 (K=1024, 0% dead lanes!). */
__device__ __forceinline__ float q6k_soa_row_dot_smallk(
    const uint8_t*  __restrict__ row_ptr,
    const SmemQ8_1*              s_q8,
    int                          n_blocks,
    int                          lane
) {
    const int b   = lane >> 3;       /* 0..3 */
    const int n   = (lane >> 2) & 1; /* 0..1 */
    const int sub = (lane >> 1) & 1; /* 0..1 */
    const int hi8 = lane & 1;        /* 0..1 (8 bytes = 2 uint32) */

    float acc = 0.0f;
    if (b < n_blocks) {
        const uint8_t*  ql_row = row_ptr;
        const uint8_t*  qh_row = row_ptr + n_blocks * 128;
        const int8_t*   sc_row = reinterpret_cast<const int8_t*>(row_ptr + n_blocks * 192);
        const uint16_t* d_row  = reinterpret_cast<const uint16_t*>(row_ptr + n_blocks * 208);

        const int byte_off = sub * 16 + hi8 * 8;
        const int x_off    = sub * 4  + hi8 * 2;

        const uint2 ql0 = __ldg(reinterpret_cast<const uint2*>(ql_row + b * 128 + n * 64 + byte_off));
        const uint2 ql1 = __ldg(reinterpret_cast<const uint2*>(ql_row + b * 128 + n * 64 + 32 + byte_off));
        const uint2 qh  = __ldg(reinterpret_cast<const uint2*>(qh_row + b * 64  + n * 32 + byte_off));

        const int q8_base = (b << 3) + n * 4;
        const int32_t* x0 = s_q8[q8_base + 0].qs + x_off;
        const int32_t* x1 = s_q8[q8_base + 1].qs + x_off;
        const int32_t* x2 = s_q8[q8_base + 2].qs + x_off;
        const int32_t* x3 = s_q8[q8_base + 3].qs + x_off;

        int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
        uint32_t l0 = ql0.x, l1 = ql1.x, h0 = qh.x;
        d0 = ult::quant::dp4a(ult::quant::q6_sub32_i8x4((l0 & 0x0F0F0F0Fu) | ((h0 & 0x03030303u) << 4)), x0[0], d0);
        d1 = ult::quant::dp4a(ult::quant::q6_sub32_i8x4((l1 & 0x0F0F0F0Fu) | (((h0 >> 2) & 0x03030303u) << 4)), x1[0], d1);
        d2 = ult::quant::dp4a(ult::quant::q6_sub32_i8x4(((l0 >> 4) & 0x0F0F0F0Fu) | (((h0 >> 4) & 0x03030303u) << 4)), x2[0], d2);
        d3 = ult::quant::dp4a(ult::quant::q6_sub32_i8x4(((l1 >> 4) & 0x0F0F0F0Fu) | (((h0 >> 6) & 0x03030303u) << 4)), x3[0], d3);

        l0 = ql0.y; l1 = ql1.y; h0 = qh.y;
        d0 = ult::quant::dp4a(ult::quant::q6_sub32_i8x4((l0 & 0x0F0F0F0Fu) | ((h0 & 0x03030303u) << 4)), x0[1], d0);
        d1 = ult::quant::dp4a(ult::quant::q6_sub32_i8x4((l1 & 0x0F0F0F0Fu) | (((h0 >> 2) & 0x03030303u) << 4)), x1[1], d1);
        d2 = ult::quant::dp4a(ult::quant::q6_sub32_i8x4(((l0 >> 4) & 0x0F0F0F0Fu) | (((h0 >> 4) & 0x03030303u) << 4)), x2[1], d2);
        d3 = ult::quant::dp4a(ult::quant::q6_sub32_i8x4(((l1 >> 4) & 0x0F0F0F0Fu) | (((h0 >> 6) & 0x03030303u) << 4)), x3[1], d3);

        const int8_t* sc_base = sc_row + b * 16 + n * 8 + sub;
        float sub_sum = s_q8[q8_base + 0].d * static_cast<float>(static_cast<int32_t>(__ldg(sc_base + 0)) * d0);
        sub_sum = fmaf(s_q8[q8_base + 1].d, static_cast<float>(static_cast<int32_t>(__ldg(sc_base + 2)) * d1), sub_sum);
        sub_sum = fmaf(s_q8[q8_base + 2].d, static_cast<float>(static_cast<int32_t>(__ldg(sc_base + 4)) * d2), sub_sum);
        sub_sum = fmaf(s_q8[q8_base + 3].d, static_cast<float>(static_cast<int32_t>(__ldg(sc_base + 6)) * d3), sub_sum);
        acc = ult::f16_to_f32(__ldg(d_row + b)) * sub_sum;
    }
    return ult::warp_reduce_sum(acc);
}

template <bool SmallK>
__global__ __launch_bounds__(kGemvThreads, 6) void gemv_q6k_soa_kernel(
    const uint8_t*   __restrict__ weights_soa,
    const BlockQ8_1* __restrict__ activations,
    uint16_t*        __restrict__ out_bf16,
    int                           out_features,
    int                           n_blocks,
    size_t                        row_stride
) {
    __shared__ SmemQ8_1 s_q8[SmallK ? 32 : kQ8SmemMaxBlks];
    const int tid     = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int row     = static_cast<int>(blockIdx.x) * kGemvWarpsPerCta + warp_id;

    stage_q8_1_smem(activations, s_q8, n_blocks << 3, tid);
    __syncthreads();

    if (row < out_features) {
        const uint8_t* row_ptr = weights_soa + static_cast<size_t>(row) * row_stride;
        const float sum = SmallK
            ? q6k_soa_row_dot_smallk(row_ptr, s_q8, n_blocks, lane)
            : q6k_soa_row_dot_u4(row_ptr, s_q8, n_blocks, lane);
        if (lane == 0) out_bf16[row] = ult::f32_to_bf16(sum);
    }
}

/* Fallback for K > 4096 (no SMEM overflow). */
__global__ __launch_bounds__(kGemvThreads, 6) void gemv_q6k_soa_global_kernel(
    const uint8_t*   __restrict__ weights_soa,
    const BlockQ8_1* __restrict__ activations,
    uint16_t*        __restrict__ out_bf16,
    int                           out_features,
    int                           n_blocks,
    size_t                        row_stride
) {
    const int tid     = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int row     = static_cast<int>(blockIdx.x) * kGemvWarpsPerCta + warp_id;

    float acc = 0.0f;
    if (row < out_features) {
        const uint8_t*  row_ptr = weights_soa + static_cast<size_t>(row) * row_stride;
        const uint8_t*  ql_row  = row_ptr;
        const uint8_t*  qh_row  = row_ptr + n_blocks * 128;
        const int8_t*   sc_row  = reinterpret_cast<const int8_t*>(row_ptr + n_blocks * 192);
        const uint16_t* d_row   = reinterpret_cast<const uint16_t*>(row_ptr + n_blocks * 208);

        const int b_lane   = lane >> 2;
        const int n        = (lane >> 1) & 1;
        const int sub      = lane & 1;
        const int byte_off = sub * 16;
        const int x_off    = sub * 4;

        for (int b = b_lane; b < n_blocks; b += 8) {
            const uint4 ql0 = ult::quant::ldg_u4_exact(ql_row + b * 128 + n * 64 + byte_off);
            const uint4 ql1 = ult::quant::ldg_u4_exact(ql_row + b * 128 + n * 64 + 32 + byte_off);
            const uint4 qh  = ult::quant::ldg_u4_exact(qh_row + b * 64  + n * 32 + byte_off);
            const BlockQ8_1* bq = activations + (b << 3) + n * 4;
            const int32_t* x0 = reinterpret_cast<const int32_t*>(bq[0].qs) + x_off;
            const int32_t* x1 = reinterpret_cast<const int32_t*>(bq[1].qs) + x_off;
            const int32_t* x2 = reinterpret_cast<const int32_t*>(bq[2].qs) + x_off;
            const int32_t* x3 = reinterpret_cast<const int32_t*>(bq[3].qs) + x_off;

            int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
            uint32_t l0, l1, h0;
            l0 = ql0.x; l1 = ql1.x; h0 = qh.x;
            d0 = ult::quant::dp4a(ult::quant::q6_sub32_i8x4((l0 & 0x0F0F0F0Fu) | ((h0 & 0x03030303u) << 4)), x0[0], d0);
            d1 = ult::quant::dp4a(ult::quant::q6_sub32_i8x4((l1 & 0x0F0F0F0Fu) | (((h0 >> 2) & 0x03030303u) << 4)), x1[0], d1);
            d2 = ult::quant::dp4a(ult::quant::q6_sub32_i8x4(((l0 >> 4) & 0x0F0F0F0Fu) | (((h0 >> 4) & 0x03030303u) << 4)), x2[0], d2);
            d3 = ult::quant::dp4a(ult::quant::q6_sub32_i8x4(((l1 >> 4) & 0x0F0F0F0Fu) | (((h0 >> 6) & 0x03030303u) << 4)), x3[0], d3);
            l0 = ql0.y; l1 = ql1.y; h0 = qh.y;
            d0 = ult::quant::dp4a(ult::quant::q6_sub32_i8x4((l0 & 0x0F0F0F0Fu) | ((h0 & 0x03030303u) << 4)), x0[1], d0);
            d1 = ult::quant::dp4a(ult::quant::q6_sub32_i8x4((l1 & 0x0F0F0F0Fu) | (((h0 >> 2) & 0x03030303u) << 4)), x1[1], d1);
            d2 = ult::quant::dp4a(ult::quant::q6_sub32_i8x4(((l0 >> 4) & 0x0F0F0F0Fu) | (((h0 >> 4) & 0x03030303u) << 4)), x2[1], d2);
            d3 = ult::quant::dp4a(ult::quant::q6_sub32_i8x4(((l1 >> 4) & 0x0F0F0F0Fu) | (((h0 >> 6) & 0x03030303u) << 4)), x3[1], d3);
            l0 = ql0.z; l1 = ql1.z; h0 = qh.z;
            d0 = ult::quant::dp4a(ult::quant::q6_sub32_i8x4((l0 & 0x0F0F0F0Fu) | ((h0 & 0x03030303u) << 4)), x0[2], d0);
            d1 = ult::quant::dp4a(ult::quant::q6_sub32_i8x4((l1 & 0x0F0F0F0Fu) | (((h0 >> 2) & 0x03030303u) << 4)), x1[2], d1);
            d2 = ult::quant::dp4a(ult::quant::q6_sub32_i8x4(((l0 >> 4) & 0x0F0F0F0Fu) | (((h0 >> 4) & 0x03030303u) << 4)), x2[2], d2);
            d3 = ult::quant::dp4a(ult::quant::q6_sub32_i8x4(((l1 >> 4) & 0x0F0F0F0Fu) | (((h0 >> 6) & 0x03030303u) << 4)), x3[2], d3);
            l0 = ql0.w; l1 = ql1.w; h0 = qh.w;
            d0 = ult::quant::dp4a(ult::quant::q6_sub32_i8x4((l0 & 0x0F0F0F0Fu) | ((h0 & 0x03030303u) << 4)), x0[3], d0);
            d1 = ult::quant::dp4a(ult::quant::q6_sub32_i8x4((l1 & 0x0F0F0F0Fu) | (((h0 >> 2) & 0x03030303u) << 4)), x1[3], d1);
            d2 = ult::quant::dp4a(ult::quant::q6_sub32_i8x4(((l0 >> 4) & 0x0F0F0F0Fu) | (((h0 >> 4) & 0x03030303u) << 4)), x2[3], d2);
            d3 = ult::quant::dp4a(ult::quant::q6_sub32_i8x4(((l1 >> 4) & 0x0F0F0F0Fu) | (((h0 >> 6) & 0x03030303u) << 4)), x3[3], d3);

            const int8_t* sc_base = sc_row + b * 16 + n * 8 + sub;
            float sub_sum = ult::f16_to_f32(bq[0].d_f16) * static_cast<float>(static_cast<int32_t>(__ldg(sc_base + 0)) * d0);
            sub_sum = fmaf(ult::f16_to_f32(bq[1].d_f16), static_cast<float>(static_cast<int32_t>(__ldg(sc_base + 2)) * d1), sub_sum);
            sub_sum = fmaf(ult::f16_to_f32(bq[2].d_f16), static_cast<float>(static_cast<int32_t>(__ldg(sc_base + 4)) * d2), sub_sum);
            sub_sum = fmaf(ult::f16_to_f32(bq[3].d_f16), static_cast<float>(static_cast<int32_t>(__ldg(sc_base + 6)) * d3), sub_sum);
            acc = fmaf(ult::f16_to_f32(__ldg(d_row + b)), sub_sum, acc);
        }
    }
    const float sum = ult::warp_reduce_sum(acc);
    if (lane == 0 && row < out_features) out_bf16[row] = ult::f32_to_bf16(sum);
}

/* Fused Q6_K_SoA LM-Head + Stage-1 Argmax (128 CTAs x 4 warps = 512 concurrent rows).
 * Uses BF16-rounded value for exact parity with standalone BF16-logit argmax. */
template <bool SmallK>
__global__ __launch_bounds__(kGemvThreads, 4) void gemv_q6k_soa_argmax_stage1_kernel(
    const uint8_t*   __restrict__ weights_soa,
    const BlockQ8_1* __restrict__ activations,
    uint16_t*        __restrict__ out_bf16,
    float*           __restrict__ part_val,
    int32_t*         __restrict__ part_idx,
    int                           vocab_size,
    int                           n_blocks,
    size_t                        row_stride
) {
    __shared__ SmemQ8_1 s_q8[SmallK ? 32 : kQ8SmemMaxBlks];
    __shared__ float    s_v[kGemvWarpsPerCta];
    __shared__ int32_t  s_i[kGemvWarpsPerCta];

    const int tid     = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int bid     = static_cast<int>(blockIdx.x);

    stage_q8_1_smem(activations, s_q8, n_blocks << 3, tid);
    __syncthreads();

    float   best_v = -FLT_MAX;
    int32_t best_i = 0;

    const int stride = kLmHeadCtas * kGemvWarpsPerCta;
    for (int row = bid * kGemvWarpsPerCta + warp_id; row < vocab_size; row += stride) {
        const uint8_t* row_ptr = weights_soa + static_cast<size_t>(row) * row_stride;
        const float raw = SmallK
            ? q6k_soa_row_dot_smallk(row_ptr, s_q8, n_blocks, lane)
            : q6k_soa_row_dot_u4(row_ptr, s_q8, n_blocks, lane);
        if (lane == 0) {
            const uint16_t bf = ult::f32_to_bf16(raw);
            if (out_bf16 != nullptr) out_bf16[row] = bf;
            const float rf = ult::bf16_to_f32(bf);
            const float v  = isnan(rf) ? -FLT_MAX : rf;
            if (v > best_v || (v == best_v && row < best_i)) {
                best_v = v;
                best_i = row;
            }
        }
    }

    if (lane == 0) {
        s_v[warp_id] = best_v;
        s_i[warp_id] = best_i;
    }
    __syncthreads();

    if (warp_id == 0 && lane == 0) {
        float   bv = s_v[0];
        int32_t bi = s_i[0];
#pragma unroll
        for (int w = 1; w < kGemvWarpsPerCta; ++w) {
            const float   wv = s_v[w];
            const int32_t wi = s_i[w];
            if (wv > bv || (wv == bv && wi < bi)) {
                bv = wv;
                bi = wi;
            }
        }
        part_val[bid] = bv;
        part_idx[bid] = bi;
    }
}

/* =========================================================================
 * Q6_K GEMV Kernel (1 warp = 1 output row, 4 lanes/block -> 8 blocks/step)
 * Refactored into two tight nibble pairs with __launch_bounds__(128, 8) to
 * keep register usage <= 64 regs/thread (2x occupancy vs 108-reg version).
 * ========================================================================= */
__global__ __launch_bounds__(kGemvThreads, 8) void gemv_q6k_kernel(
    const BlockQ6_K* __restrict__ weights,
    const BlockQ8_1* __restrict__ activations,
    uint16_t* __restrict__        out_bf16,
    int                           out_features,
    int                           n_blocks
) {
    const int tid     = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int row     = static_cast<int>(blockIdx.x) * kGemvWarpsPerCta + warp_id;

    float acc = 0.0f;
    if (row < out_features) {
        const int64_t row_off = static_cast<int64_t>(row) * static_cast<int64_t>(n_blocks);
        const BlockQ6_K* row_w = weights + row_off;
        const int b_lane   = lane >> 2;      /* 0..7 blocks per warp step */
        const int n        = (lane >> 1) & 1; /* 0 or 1 half (128 weights) */
        const int sub      = lane & 1;        /* 0 or 1 (low-16 / high-16) */
        const int byte_off = sub * 16;
        const int x_off    = sub * 4;

        for (int b = b_lane; b < n_blocks; b += 8) {
            const BlockQ6_K* blk     = row_w + b;
            const uint8_t*   ql_base = blk->ql + n * 64 + byte_off;
            const uint8_t*   qh_base = blk->qh + n * 32 + byte_off;
            const int8_t*    sc_base = blk->scales + n * 8 + sub;
            const BlockQ8_1* bq      = activations + (b << 3) + n * 4;

            /* Pair A: bq[0] (ql0 low + qh bits 0..1) and bq[2] (ql0 high + qh bits 4..5) */
            int32_t dot0 = 0;
            int32_t dot2 = 0;
            {
                const int32_t* x0 = reinterpret_cast<const int32_t*>(bq[0].qs) + x_off;
                const int32_t* x2 = reinterpret_cast<const int32_t*>(bq[2].qs) + x_off;
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const uint32_t ql0 = ult::quant::load_u32_a2(ql_base + k * 4);
                    const uint32_t qh0 = ult::quant::load_u32_a2(qh_base + k * 4);
                    const uint32_t w0  = (ql0 & 0x0F0F0F0Fu) | ((qh0 & 0x03030303u) << 4);
                    const uint32_t w2  = ((ql0 >> 4) & 0x0F0F0F0Fu) | (((qh0 >> 4) & 0x03030303u) << 4);
                    dot0 = ult::quant::dp4a(ult::quant::q6_sub32_i8x4(w0), __ldg(x0 + k), dot0);
                    dot2 = ult::quant::dp4a(ult::quant::q6_sub32_i8x4(w2), __ldg(x2 + k), dot2);
                }
            }

            float sub_sum =
                ult::f16_to_f32(__ldg(&bq[0].d_f16)) * static_cast<float>(static_cast<int32_t>(__ldg(sc_base + 0)) * dot0);
            sub_sum = fmaf(
                ult::f16_to_f32(__ldg(&bq[2].d_f16)),
                static_cast<float>(static_cast<int32_t>(__ldg(sc_base + 4)) * dot2),
                sub_sum);

            /* Pair B: bq[1] (ql1 low + qh bits 2..3) and bq[3] (ql1 high + qh bits 6..7) */
            int32_t dot1 = 0;
            int32_t dot3 = 0;
            {
                const int32_t* x1 = reinterpret_cast<const int32_t*>(bq[1].qs) + x_off;
                const int32_t* x3 = reinterpret_cast<const int32_t*>(bq[3].qs) + x_off;
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const uint32_t ql1 = ult::quant::load_u32_a2(ql_base + 32 + k * 4);
                    const uint32_t qh0 = ult::quant::load_u32_a2(qh_base + k * 4);
                    const uint32_t w1  = (ql1 & 0x0F0F0F0Fu) | (((qh0 >> 2) & 0x03030303u) << 4);
                    const uint32_t w3  = ((ql1 >> 4) & 0x0F0F0F0Fu) | (((qh0 >> 6) & 0x03030303u) << 4);
                    dot1 = ult::quant::dp4a(ult::quant::q6_sub32_i8x4(w1), __ldg(x1 + k), dot1);
                    dot3 = ult::quant::dp4a(ult::quant::q6_sub32_i8x4(w3), __ldg(x3 + k), dot3);
                }
            }

            sub_sum = fmaf(
                ult::f16_to_f32(__ldg(&bq[1].d_f16)),
                static_cast<float>(static_cast<int32_t>(__ldg(sc_base + 2)) * dot1),
                sub_sum);
            sub_sum = fmaf(
                ult::f16_to_f32(__ldg(&bq[3].d_f16)),
                static_cast<float>(static_cast<int32_t>(__ldg(sc_base + 6)) * dot3),
                sub_sum);

            const float d = ult::f16_to_f32(__ldg(&blk->d));
            acc = fmaf(d, sub_sum, acc);
        }
    }

    const float sum = ult::warp_reduce_sum(acc);
    if (lane == 0 && row < out_features) {
        out_bf16[row] = ult::f32_to_bf16(sum);
    }
}

/* =========================================================================
 * IQ2_S GEMV Kernel (1 warp = 1 output row, 8 lanes/block -> 4 blocks/step)
 * Caches the 8 KiB iq2s_grid[1024] LUT in __shared__ once per CTA so every
 * random grid lookup is a single-cycle SMEM hit instead of L1/global thrash.
 * ========================================================================= */
__global__ __launch_bounds__(kGemvThreads, 6) void gemv_iq2_s_kernel(
    const BlockIQ2_S* __restrict__ weights,
    const BlockQ8_1* __restrict__  activations,
    const uint64_t* __restrict__   iq2s_grid,
    uint16_t* __restrict__         out_bf16,
    int                            out_features,
    int                            n_blocks
) {
    __shared__ uint64_t s_grid[1024];

    const int tid     = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int row     = static_cast<int>(blockIdx.x) * kGemvWarpsPerCta + warp_id;

    /* Cooperative 128-thread load of 8 KiB iq2s_grid into SMEM */
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        s_grid[i * kGemvThreads + tid] = __ldg(iq2s_grid + i * kGemvThreads + tid);
    }
    __syncthreads();

    float acc = 0.0f;
    if (row < out_features) {
        const int64_t row_off = static_cast<int64_t>(row) * static_cast<int64_t>(n_blocks);
        const BlockIQ2_S* row_w = weights + row_off;
        const int b_lane = lane >> 3; /* 0..3 blocks per warp step */
        const int ib     = lane & 7;  /* 0..7 sub-block of 32 weights */

        for (int b = b_lane; b < n_blocks; b += 4) {
            const BlockIQ2_S* blk = row_w + b;
            const float d_eff = ult::f16_to_f32(__ldg(&blk->d)) * 0.125f;
            const uint32_t qs32  = ult::quant::load_u32_a2(blk->qs + 4 * ib);
            const uint32_t sgn32 = ult::quant::load_u32_a2(blk->qs + 32 + 4 * ib);
            const uint32_t qh_b  = static_cast<uint32_t>(__ldg(blk->qh + ib));
            const uint32_t sc_b  = static_cast<uint32_t>(__ldg(blk->scales + ib));

            const int32_t ls0 = 2 * static_cast<int32_t>(sc_b & 0xFu) + 1;
            const int32_t ls1 = 2 * static_cast<int32_t>(sc_b >> 4) + 1;

            const BlockQ8_1* bq = activations + (b << 3) + ib;
            const int32_t* x_u32 = reinterpret_cast<const int32_t*>(bq->qs);
            const float dx = ult::f16_to_f32(__ldg(&bq->d_f16));

            int32_t sumi0 = 0;
            int32_t sumi1 = 0;
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const uint32_t idx  = ((qs32 >> (8 * l)) & 0xFFu) | (((qh_b >> (2 * l)) & 3u) << 8);
                const uint64_t g64  = s_grid[idx];
                const uint32_t g_lo = static_cast<uint32_t>(g64 & 0xFFFFFFFFull);
                const uint32_t g_hi = static_cast<uint32_t>(g64 >> 32);
                const uint32_t sb_l = (sgn32 >> (8 * l)) & 0xFFu;

                const int32_t w0 = ult::quant::apply_signs_i8x4(g_lo, sb_l & 0xFu);
                const int32_t w1 = ult::quant::apply_signs_i8x4(g_hi, sb_l >> 4);

                if (l < 2) {
                    sumi0 = ult::quant::dp4a(w0, __ldg(x_u32 + 2 * l + 0), sumi0);
                    sumi0 = ult::quant::dp4a(w1, __ldg(x_u32 + 2 * l + 1), sumi0);
                } else {
                    sumi1 = ult::quant::dp4a(w0, __ldg(x_u32 + 2 * l + 0), sumi1);
                    sumi1 = ult::quant::dp4a(w1, __ldg(x_u32 + 2 * l + 1), sumi1);
                }
            }

            acc = fmaf(dx * d_eff, static_cast<float>(sumi0 * ls0 + sumi1 * ls1), acc);
        }
    }

    const float sum = ult::warp_reduce_sum(acc);
    if (lane == 0 && row < out_features) {
        out_bf16[row] = ult::f32_to_bf16(sum);
    }
}

/* =========================================================================
 * W2_G128 v3 GEMV Kernel with pre-scaled SMEM BlockQ8_1_Pre
 *   - __launch_bounds__(128, 8) forces <= 64 regs/thread (8 blocks/SM).
 *   - Dedicated 8-lane sub-warp fast path for small K <= 1024 (e.g. MoE K=512).
 *   - Fused Gate+Up+exact IEEE SwiGLU variant reads s_x once.
 * ========================================================================= */
__global__ __launch_bounds__(kGemvThreads, 8) void gemv_w2_g128_v3_kernel(
    const BlockW2_G128* __restrict__ weights,
    const BlockQ8_1* __restrict__    activations,
    uint16_t* __restrict__           out_bf16,
    int                              out_features,
    int                              n_g128
) {
    __shared__ BlockQ8_1_Pre s_x[kW2SmemQ8Tile];

    const int tid     = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int row     = static_cast<int>(blockIdx.x) * kGemvWarpsPerCta + warp_id;
    const int n_q8    = n_g128 << 2;

    const BlockW2_G128* row_w =
        (row < out_features)
            ? (weights + static_cast<int64_t>(row) * static_cast<int64_t>(n_g128))
            : nullptr;

    float acc = 0.0f;

    constexpr int kTileG128 = kW2SmemQ8Tile >> 2; /* 64 BlockW2_G128 per SMEM tile */
    for (int g_base = 0; g_base < n_g128; g_base += kTileG128) {
        const int q8_base = g_base << 2;
        const int tile_q8 = ((n_q8 - q8_base) < kW2SmemQ8Tile) ? (n_q8 - q8_base) : kW2SmemQ8Tile;
        const int tile_g128 = tile_q8 >> 2;

        for (int i = tid; i < tile_q8; i += kGemvThreads) {
            ult::quant::stage_q8_1_pre(activations[q8_base + i], s_x[i]);
        }
        __syncthreads();

        if (row < out_features) {
            for (int g = lane; g < tile_g128; g += 32) {
                acc += ult::quant::vecdot_w2_g128_pre(row_w + g_base + g, s_x + (g << 2));
            }
        }
        __syncthreads();
    }

    const float sum = ult::warp_reduce_sum(acc);
    if (lane == 0 && row < out_features) {
        out_bf16[row] = ult::f32_to_bf16(sum);
    }
}

/* 8-lane sub-warp W2_G128 v3 kernel for small K <= 1024 (4 rows/warp = 16 rows/CTA) */
__global__ __launch_bounds__(kGemvThreads, 8) void gemv_w2_g128_v3_smallk_kernel(
    const BlockW2_G128* __restrict__ weights,
    const BlockQ8_1* __restrict__    activations,
    uint16_t* __restrict__           out_bf16,
    int                              out_features,
    int                              n_g128
) {
    __shared__ BlockQ8_1_Pre s_x[32]; /* up to K = 1024 -> 32 BlockQ8_1_Pre */

    const int tid    = static_cast<int>(threadIdx.x);
    const int n_q8   = n_g128 << 2;
    if (tid < n_q8) {
        ult::quant::stage_q8_1_pre(activations[tid], s_x[tid]);
    }
    __syncthreads();

    const int sub_warp = tid >> 3; /* 0..15 rows per CTA */
    const int slane    = tid & 7;  /* 0..7 lanes per row */
    const int row      = static_cast<int>(blockIdx.x) * 16 + sub_warp;

    float acc = 0.0f;
    if (row < out_features && slane < n_g128) {
        const BlockW2_G128* row_w = weights + static_cast<int64_t>(row) * static_cast<int64_t>(n_g128);
        acc = ult::quant::vecdot_w2_g128_pre(row_w + slane, s_x + (slane << 2));
    }

    acc += __shfl_xor_sync(0xffffffffu, acc, 4, 8);
    acc += __shfl_xor_sync(0xffffffffu, acc, 2, 8);
    acc += __shfl_xor_sync(0xffffffffu, acc, 1, 8);

    if (slane == 0 && row < out_features) {
        out_bf16[row] = ult::f32_to_bf16(acc);
    }
}

/* Fused W2_G128 v3 Gate + Up + exact IEEE SwiGLU GEMV (reads s_x once!) */
__global__ __launch_bounds__(kGemvThreads, 8) void gemv_w2_g128_v3_swiglu_kernel(
    const BlockW2_G128* __restrict__ w_gate,
    const BlockW2_G128* __restrict__ w_up,
    const BlockQ8_1* __restrict__    activations,
    uint16_t* __restrict__           out_bf16,
    int                              out_features,
    int                              n_g128
) {
    __shared__ BlockQ8_1_Pre s_x[kW2SmemQ8Tile];

    const int tid     = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int row     = static_cast<int>(blockIdx.x) * kGemvWarpsPerCta + warp_id;
    const int n_q8    = n_g128 << 2;

    const int64_t row_off = static_cast<int64_t>(row) * static_cast<int64_t>(n_g128);
    const BlockW2_G128* gate_w = (row < out_features) ? (w_gate + row_off) : nullptr;
    const BlockW2_G128* up_w   = (row < out_features) ? (w_up + row_off)   : nullptr;

    float g_acc = 0.0f;
    float u_acc = 0.0f;

    constexpr int kTileG128 = kW2SmemQ8Tile >> 2;
    for (int g_base = 0; g_base < n_g128; g_base += kTileG128) {
        const int q8_base   = g_base << 2;
        const int tile_q8   = ((n_q8 - q8_base) < kW2SmemQ8Tile) ? (n_q8 - q8_base) : kW2SmemQ8Tile;
        const int tile_g128 = tile_q8 >> 2;

        for (int i = tid; i < tile_q8; i += kGemvThreads) {
            ult::quant::stage_q8_1_pre(activations[q8_base + i], s_x[i]);
        }
        __syncthreads();

        if (row < out_features) {
            for (int g = lane; g < tile_g128; g += 32) {
                g_acc += ult::quant::vecdot_w2_g128_pre(gate_w + g_base + g, s_x + (g << 2));
            }
            for (int g = lane; g < tile_g128; g += 32) {
                u_acc += ult::quant::vecdot_w2_g128_pre(up_w + g_base + g, s_x + (g << 2));
            }
        }
        __syncthreads();
    }

    const float g_sum = ult::warp_reduce_sum(g_acc);
    const float u_sum = ult::warp_reduce_sum(u_acc);
    if (lane == 0 && row < out_features) {
        out_bf16[row] = ult::f32_to_bf16(ult::silu_exact(g_sum) * u_sum);
    }
}

static inline ult_status_t cuda_err_to_ult_status(cudaError_t err) {
    if (err == cudaSuccess) {
        return ULT_OK;
    }
    if (err == cudaErrorMemoryAllocation) {
        return ULT_ERR_OOM;
    }
    return ULT_ERR_CUDA;
}

} /* namespace ult::quant::detail */

using namespace ult::quant::detail;

extern "C" {

ULT_API ult_status_t ult_quant_gemv_q4k(
    const BlockQ4_K* weights,
    const BlockQ8_1* activations,
    uint16_t*        out_bf16,
    int              out_features,
    int              in_features,
    void*            stream
) {
    if (weights == nullptr || activations == nullptr || out_bf16 == nullptr) {
        return ULT_ERR_INVALID_ARG;
    }
    if (out_features <= 0 || in_features <= 0 || (in_features % 256) != 0) {
        return ULT_ERR_INVALID_ARG;
    }

    const int n_blocks = in_features >> 8;
    const cudaStream_t cuda_stream = static_cast<cudaStream_t>(stream);

    if (n_blocks <= 4) {
        const int64_t grid_x64 = (static_cast<int64_t>(out_features) + kGemvWarpsPerCta - 1) / kGemvWarpsPerCta;
        if (grid_x64 <= 0 || grid_x64 > 2147483647LL) return ULT_ERR_INVALID_ARG;
        gemv_q4k_smallk_kernel<<<dim3(static_cast<unsigned int>(grid_x64), 1u, 1u),
                                 dim3(static_cast<unsigned int>(kGemvThreads), 1u, 1u),
                                 0, cuda_stream>>>(
            weights, activations, out_bf16, out_features, n_blocks);
    } else if (n_blocks <= (kQ8SmemMaxBlks >> 3)) {
        const int64_t grid_x64 = (static_cast<int64_t>(out_features) + kGemvWarpsPerCta - 1) / kGemvWarpsPerCta;
        if (grid_x64 <= 0 || grid_x64 > 2147483647LL) return ULT_ERR_INVALID_ARG;
        gemv_q4k_kernel<true><<<dim3(static_cast<unsigned int>(grid_x64), 1u, 1u),
                                dim3(static_cast<unsigned int>(kGemvThreads), 1u, 1u),
                                0, cuda_stream>>>(
            weights, activations, out_bf16, out_features, n_blocks);
    } else {
        const int64_t grid_x64 = (static_cast<int64_t>(out_features) + kGemvWarpsPerCta - 1) / kGemvWarpsPerCta;
        if (grid_x64 <= 0 || grid_x64 > 2147483647LL) return ULT_ERR_INVALID_ARG;
        gemv_q4k_kernel<false><<<dim3(static_cast<unsigned int>(grid_x64), 1u, 1u),
                                 dim3(static_cast<unsigned int>(kGemvThreads), 1u, 1u),
                                 0, cuda_stream>>>(
            weights, activations, out_bf16, out_features, n_blocks);
    }

    return cuda_err_to_ult_status(cudaGetLastError());
}

ULT_API ult_status_t ult_quant_gemv_q5k(
    const BlockQ5_K* weights,
    const BlockQ8_1* activations,
    uint16_t*        out_bf16,
    int              out_features,
    int              in_features,
    void*            stream
) {
    if (weights == nullptr || activations == nullptr || out_bf16 == nullptr) {
        return ULT_ERR_INVALID_ARG;
    }
    if (out_features <= 0 || in_features <= 0 || (in_features % 256) != 0) {
        return ULT_ERR_INVALID_ARG;
    }

    const int n_blocks = in_features >> 8;
    const int64_t grid_x64 = (static_cast<int64_t>(out_features) + kGemvWarpsPerCta - 1) / kGemvWarpsPerCta;
    if (grid_x64 <= 0 || grid_x64 > 2147483647LL) return ULT_ERR_INVALID_ARG;
    const int grid_x = static_cast<int>(grid_x64);
    const cudaStream_t cuda_stream = static_cast<cudaStream_t>(stream);

    gemv_q5k_kernel<<<dim3(static_cast<unsigned int>(grid_x), 1u, 1u),
                      dim3(static_cast<unsigned int>(kGemvThreads), 1u, 1u),
                      0, cuda_stream>>>(
        weights, activations, out_bf16, out_features, n_blocks);

    return cuda_err_to_ult_status(cudaGetLastError());
}

ULT_API ult_status_t ult_quant_gemv_q6k(
    const BlockQ6_K* weights,
    const BlockQ8_1* activations,
    uint16_t*        out_bf16,
    int              out_features,
    int              in_features,
    void*            stream
) {
    if (weights == nullptr || activations == nullptr || out_bf16 == nullptr) {
        return ULT_ERR_INVALID_ARG;
    }
    if (out_features <= 0 || in_features <= 0 || (in_features % 256) != 0) {
        return ULT_ERR_INVALID_ARG;
    }

    const int n_blocks = in_features >> 8;
    const int64_t grid_x64 = (static_cast<int64_t>(out_features) + kGemvWarpsPerCta - 1) / kGemvWarpsPerCta;
    if (grid_x64 <= 0 || grid_x64 > 2147483647LL) return ULT_ERR_INVALID_ARG;
    const int grid_x = static_cast<int>(grid_x64);
    const cudaStream_t cuda_stream = static_cast<cudaStream_t>(stream);

    gemv_q6k_kernel<<<dim3(static_cast<unsigned int>(grid_x), 1u, 1u),
                      dim3(static_cast<unsigned int>(kGemvThreads), 1u, 1u),
                      0, cuda_stream>>>(
        weights, activations, out_bf16, out_features, n_blocks);

    return cuda_err_to_ult_status(cudaGetLastError());
}

ULT_API ult_status_t ult_quant_gemv_iq2_s(
    const BlockIQ2_S* weights,
    const BlockQ8_1*  activations,
    const uint64_t*   iq2s_grid,
    uint16_t*         out_bf16,
    int               out_features,
    int               in_features,
    void*             stream
) {
    if (weights == nullptr || activations == nullptr || iq2s_grid == nullptr || out_bf16 == nullptr) {
        return ULT_ERR_INVALID_ARG;
    }
    if (out_features <= 0 || in_features <= 0 || (in_features % 256) != 0) {
        return ULT_ERR_INVALID_ARG;
    }

    const int n_blocks = in_features >> 8;
    const int64_t grid_x64 = (static_cast<int64_t>(out_features) + kGemvWarpsPerCta - 1) / kGemvWarpsPerCta;
    if (grid_x64 <= 0 || grid_x64 > 2147483647LL) return ULT_ERR_INVALID_ARG;
    const int grid_x = static_cast<int>(grid_x64);
    const cudaStream_t cuda_stream = static_cast<cudaStream_t>(stream);

    gemv_iq2_s_kernel<<<dim3(static_cast<unsigned int>(grid_x), 1u, 1u),
                        dim3(static_cast<unsigned int>(kGemvThreads), 1u, 1u),
                        0, cuda_stream>>>(
        weights, activations, iq2s_grid, out_bf16, out_features, n_blocks);

    return cuda_err_to_ult_status(cudaGetLastError());
}

ULT_API ult_status_t ult_quant_gemv_w2_g128(
    const BlockW2_G128* weights,
    const BlockQ8_1*    activations,
    uint16_t*           out_bf16,
    int                 out_features,
    int                 in_features,
    void*               stream
) {
    if (weights == nullptr || activations == nullptr || out_bf16 == nullptr) {
        return ULT_ERR_INVALID_ARG;
    }
    if (out_features <= 0 || in_features <= 0 || (in_features % 128) != 0) {
        return ULT_ERR_INVALID_ARG;
    }

    const int n_g128 = in_features >> 7;
    const cudaStream_t cuda_stream = static_cast<cudaStream_t>(stream);

    if (n_g128 <= 8) {
        const int64_t grid_x64 = (static_cast<int64_t>(out_features) + 15) / 16;
        if (grid_x64 <= 0 || grid_x64 > 2147483647LL) return ULT_ERR_INVALID_ARG;
        const int grid_x = static_cast<int>(grid_x64);
        gemv_w2_g128_v3_smallk_kernel<<<dim3(static_cast<unsigned int>(grid_x), 1u, 1u),
                                        dim3(static_cast<unsigned int>(kGemvThreads), 1u, 1u),
                                        0, cuda_stream>>>(
            weights, activations, out_bf16, out_features, n_g128);
    } else {
        const int64_t grid_x64 = (static_cast<int64_t>(out_features) + kGemvWarpsPerCta - 1) / kGemvWarpsPerCta;
        if (grid_x64 <= 0 || grid_x64 > 2147483647LL) return ULT_ERR_INVALID_ARG;
        const int grid_x = static_cast<int>(grid_x64);
        gemv_w2_g128_v3_kernel<<<dim3(static_cast<unsigned int>(grid_x), 1u, 1u),
                                 dim3(static_cast<unsigned int>(kGemvThreads), 1u, 1u),
                                 0, cuda_stream>>>(
            weights, activations, out_bf16, out_features, n_g128);
    }

    return cuda_err_to_ult_status(cudaGetLastError());
}

ULT_API ult_status_t ult_quant_gemv_w2_g128_swiglu(
    const BlockW2_G128* w_gate,
    const BlockW2_G128* w_up,
    const BlockQ8_1*    activations,
    uint16_t*           out_bf16,
    int                 out_features,
    int                 in_features,
    void*               stream
) {
    if (w_gate == nullptr || w_up == nullptr || activations == nullptr || out_bf16 == nullptr) {
        return ULT_ERR_INVALID_ARG;
    }
    if (out_features <= 0 || in_features <= 0 || (in_features % 128) != 0) {
        return ULT_ERR_INVALID_ARG;
    }

    const int n_g128 = in_features >> 7;
    const int64_t grid_x64 = (static_cast<int64_t>(out_features) + kGemvWarpsPerCta - 1) / kGemvWarpsPerCta;
    if (grid_x64 <= 0 || grid_x64 > 2147483647LL) return ULT_ERR_INVALID_ARG;
    const int grid_x = static_cast<int>(grid_x64);
    const cudaStream_t cuda_stream = static_cast<cudaStream_t>(stream);

    gemv_w2_g128_v3_swiglu_kernel<<<dim3(static_cast<unsigned int>(grid_x), 1u, 1u),
                                    dim3(static_cast<unsigned int>(kGemvThreads), 1u, 1u),
                                    0, cuda_stream>>>(
        w_gate, w_up, activations, out_bf16, out_features, n_g128);

    return cuda_err_to_ult_status(cudaGetLastError());
}

ULT_API ult_status_t ult_quant_gemv_q4k_m4(
    const BlockQ4_K* weights,
    const BlockQ8_1* activations,
    uint16_t*        out_bf16,
    int              out_features,
    int              in_features,
    int              num_tokens,
    void*            stream
) {
    if (weights == nullptr || activations == nullptr || out_bf16 == nullptr) {
        return ULT_ERR_INVALID_ARG;
    }
    if (out_features <= 0 || in_features <= 0 || (in_features % 256) != 0) {
        return ULT_ERR_INVALID_ARG;
    }
    if (num_tokens < 1 || num_tokens > 4) {
        return ULT_ERR_INVALID_ARG;
    }

    const int n_blocks = in_features >> 8;
    const int64_t grid_x64 = (static_cast<int64_t>(out_features) + kGemvWarpsPerCta - 1) / kGemvWarpsPerCta;
    if (grid_x64 <= 0 || grid_x64 > 2147483647LL) return ULT_ERR_INVALID_ARG;
    const int grid_x = static_cast<int>(grid_x64);
    const cudaStream_t cuda_stream = static_cast<cudaStream_t>(stream);

    if (n_blocks <= 4) {
        gemv_q4k_m4_smallk_kernel<<<dim3(static_cast<unsigned int>(grid_x), 1u, 1u),
                                    dim3(static_cast<unsigned int>(kGemvThreads), 1u, 1u),
                                    0, cuda_stream>>>(
            weights, activations, out_bf16, out_features, n_blocks, num_tokens);
    } else {
        gemv_q4k_m4_kernel<<<dim3(static_cast<unsigned int>(grid_x), 1u, 1u),
                             dim3(static_cast<unsigned int>(kGemvThreads), 1u, 1u),
                             0, cuda_stream>>>(
            weights, activations, out_bf16, out_features, n_blocks, num_tokens);
    }

    return cuda_err_to_ult_status(cudaGetLastError());
}

ULT_API size_t ult_quant_q6k_soa_row_stride(int in_features) {
    if (in_features <= 0 || (in_features % 256) != 0) return 0;
    const size_t nb = static_cast<size_t>(in_features >> 8);
    return (nb * 210u + 15u) & ~static_cast<size_t>(15u);
}

ULT_API ult_status_t ult_quant_repack_q6k_to_soa(
    const BlockQ6_K* src,
    uint8_t*         dst_soa,
    int              out_features,
    int              in_features
) {
    if (src == nullptr || dst_soa == nullptr) return ULT_ERR_INVALID_ARG;
    if (out_features <= 0 || in_features <= 0 || (in_features % 256) != 0) return ULT_ERR_INVALID_ARG;

    const int    n_blocks = in_features >> 8;
    const size_t nb       = static_cast<size_t>(n_blocks);
    const size_t stride   = (nb * 210u + 15u) & ~static_cast<size_t>(15u);

    for (int r = 0; r < out_features; ++r) {
        const BlockQ6_K* s_row = src + static_cast<size_t>(r) * nb;
        uint8_t*         d_row = dst_soa + static_cast<size_t>(r) * stride;
        uint8_t*         ql_d  = d_row;
        uint8_t*         qh_d  = d_row + nb * 128u;
        int8_t*          sc_d  = reinterpret_cast<int8_t*>(d_row + nb * 192u);
        uint16_t*        d_d   = reinterpret_cast<uint16_t*>(d_row + nb * 208u);
        for (int b = 0; b < n_blocks; ++b) {
            std::memcpy(ql_d + static_cast<size_t>(b) * 128u, s_row[b].ql, 128u);
            std::memcpy(qh_d + static_cast<size_t>(b) * 64u,  s_row[b].qh, 64u);
            std::memcpy(sc_d + static_cast<size_t>(b) * 16u,  s_row[b].scales, 16u);
            d_d[b] = s_row[b].d;
        }
        /* Zero trailing alignment padding bytes for deterministic memory. */
        if (stride > nb * 210u) {
            std::memset(d_row + nb * 210u, 0, stride - nb * 210u);
        }
    }
    return ULT_OK;
}

ULT_API ult_status_t ult_quant_gemv_q6k_soa(
    const uint8_t*   weights_soa,
    const BlockQ8_1* activations,
    uint16_t*        out_bf16,
    int              out_features,
    int              in_features,
    void*            stream
) {
    if (weights_soa == nullptr || activations == nullptr || out_bf16 == nullptr) return ULT_ERR_INVALID_ARG;
    if (out_features <= 0 || in_features <= 0 || (in_features % 256) != 0) return ULT_ERR_INVALID_ARG;
    if ((reinterpret_cast<uintptr_t>(weights_soa) & 15u) != 0u) return ULT_ERR_INVALID_ARG;

    const int    n_blocks   = in_features >> 8;
    const size_t row_stride = ult_quant_q6k_soa_row_stride(in_features);
    const int64_t grid_x64  = (static_cast<int64_t>(out_features) + kGemvWarpsPerCta - 1) / kGemvWarpsPerCta;
    if (grid_x64 <= 0 || grid_x64 > 2147483647LL) return ULT_ERR_INVALID_ARG;
    const cudaStream_t cuda_stream = static_cast<cudaStream_t>(stream);

    if (n_blocks <= 4) {
        gemv_q6k_soa_kernel<true><<<dim3(static_cast<unsigned int>(grid_x64), 1u, 1u),
                                    dim3(static_cast<unsigned int>(kGemvThreads), 1u, 1u),
                                    0, cuda_stream>>>(
            weights_soa, activations, out_bf16, out_features, n_blocks, row_stride);
    } else if (n_blocks <= (kQ8SmemMaxBlks >> 3)) {
        gemv_q6k_soa_kernel<false><<<dim3(static_cast<unsigned int>(grid_x64), 1u, 1u),
                                     dim3(static_cast<unsigned int>(kGemvThreads), 1u, 1u),
                                     0, cuda_stream>>>(
            weights_soa, activations, out_bf16, out_features, n_blocks, row_stride);
    } else {
        gemv_q6k_soa_global_kernel<<<dim3(static_cast<unsigned int>(grid_x64), 1u, 1u),
                                     dim3(static_cast<unsigned int>(kGemvThreads), 1u, 1u),
                                     0, cuda_stream>>>(
            weights_soa, activations, out_bf16, out_features, n_blocks, row_stride);
    }

    return cuda_err_to_ult_status(cudaGetLastError());
}

ULT_API ult_status_t ult_quant_gemv_q6k_soa_argmax_stage1(
    const uint8_t*   weights_soa,
    const BlockQ8_1* activations,
    uint16_t*        out_bf16,
    float*           part_val,
    int32_t*         part_idx,
    int              vocab_size,
    int              in_features,
    void*            stream
) {
    if (weights_soa == nullptr || activations == nullptr || part_val == nullptr || part_idx == nullptr) {
        return ULT_ERR_INVALID_ARG;
    }
    if (vocab_size <= 0 || in_features <= 0 || (in_features % 256) != 0) return ULT_ERR_INVALID_ARG;
    if ((reinterpret_cast<uintptr_t>(weights_soa) & 15u) != 0u) return ULT_ERR_INVALID_ARG;

    const int n_blocks = in_features >> 8;
    if (n_blocks > (kQ8SmemMaxBlks >> 3)) return ULT_ERR_UNSUPPORTED;

    const size_t row_stride = ult_quant_q6k_soa_row_stride(in_features);
    const cudaStream_t cuda_stream = static_cast<cudaStream_t>(stream);

    if (n_blocks <= 4) {
        gemv_q6k_soa_argmax_stage1_kernel<true><<<dim3(static_cast<unsigned int>(kLmHeadCtas), 1u, 1u),
                                                  dim3(static_cast<unsigned int>(kGemvThreads), 1u, 1u),
                                                  0, cuda_stream>>>(
            weights_soa, activations, out_bf16, part_val, part_idx, vocab_size, n_blocks, row_stride);
    } else {
        gemv_q6k_soa_argmax_stage1_kernel<false><<<dim3(static_cast<unsigned int>(kLmHeadCtas), 1u, 1u),
                                                   dim3(static_cast<unsigned int>(kGemvThreads), 1u, 1u),
                                                   0, cuda_stream>>>(
            weights_soa, activations, out_bf16, part_val, part_idx, vocab_size, n_blocks, row_stride);
    }

    return cuda_err_to_ult_status(cudaGetLastError());
}

} /* extern "C" */

namespace ult::quant::detail {

/* Planar 16B-aligned Q6_K_SoA M=1..4 GEMV (reads each weight row ONCE across M tokens).
 * Keeps exact same lane->block reduction order as gemv_q6k_soa_kernel for bit-for-bit parity. */
template <bool SmallK>
__global__ __launch_bounds__(kGemvThreads, 4) void gemv_q6k_soa_m4_kernel(
    const uint8_t*   __restrict__ weights_soa,
    const BlockQ8_1* __restrict__ activations,
    uint16_t*        __restrict__ out_bf16,
    int                           out_features,
    int                           n_blocks,
    size_t                        row_stride,
    int                           num_tokens
) {
    constexpr int kPerTok = SmallK ? 32 : kQ8SmemMaxBlks;
    __shared__ SmemQ8_1 s_q8[4][kPerTok];

    const int tid     = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int row     = static_cast<int>(blockIdx.x) * kGemvWarpsPerCta + warp_id;
    const int n_q8    = n_blocks << 3;

    for (int m = 0; m < num_tokens; ++m) {
        stage_q8_1_smem(activations + static_cast<size_t>(m) * static_cast<size_t>(n_q8),
                        s_q8[m], n_q8, tid);
    }
    __syncthreads();

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    if (row < out_features) {
        const uint8_t*  row_ptr = weights_soa + static_cast<size_t>(row) * row_stride;
        const uint8_t*  ql_row  = row_ptr;
        const uint8_t*  qh_row  = row_ptr + n_blocks * 128;
        const int8_t*   sc_row  = reinterpret_cast<const int8_t*>(row_ptr + n_blocks * 192);
        const uint16_t* d_row   = reinterpret_cast<const uint16_t*>(row_ptr + n_blocks * 208);

        if constexpr (SmallK) {
            const int b   = lane >> 3;
            const int n   = (lane >> 2) & 1;
            const int sub = (lane >> 1) & 1;
            const int hi8 = lane & 1;
            if (b < n_blocks) {
                const int byte_off = sub * 16 + hi8 * 8;
                const int x_off    = sub * 4  + hi8 * 2;
                const uint2 ql0 = __ldg(reinterpret_cast<const uint2*>(ql_row + b * 128 + n * 64 + byte_off));
                const uint2 ql1 = __ldg(reinterpret_cast<const uint2*>(ql_row + b * 128 + n * 64 + 32 + byte_off));
                const uint2 qh  = __ldg(reinterpret_cast<const uint2*>(qh_row + b * 64  + n * 32 + byte_off));
                const int8_t* sc_base = sc_row + b * 16 + n * 8 + sub;
                const int32_t sc0 = static_cast<int32_t>(__ldg(sc_base + 0));
                const int32_t sc1 = static_cast<int32_t>(__ldg(sc_base + 2));
                const int32_t sc2 = static_cast<int32_t>(__ldg(sc_base + 4));
                const int32_t sc3 = static_cast<int32_t>(__ldg(sc_base + 6));
                const float db = ult::f16_to_f32(__ldg(d_row + b));

                const uint32_t w0_0 = static_cast<uint32_t>(ult::quant::q6_sub32_i8x4((ql0.x & 0x0F0F0F0Fu) | ((qh.x & 0x03030303u) << 4)));
                const uint32_t w1_0 = static_cast<uint32_t>(ult::quant::q6_sub32_i8x4((ql1.x & 0x0F0F0F0Fu) | (((qh.x >> 2) & 0x03030303u) << 4)));
                const uint32_t w2_0 = static_cast<uint32_t>(ult::quant::q6_sub32_i8x4(((ql0.x >> 4) & 0x0F0F0F0Fu) | (((qh.x >> 4) & 0x03030303u) << 4)));
                const uint32_t w3_0 = static_cast<uint32_t>(ult::quant::q6_sub32_i8x4(((ql1.x >> 4) & 0x0F0F0F0Fu) | (((qh.x >> 6) & 0x03030303u) << 4)));
                const uint32_t w0_1 = static_cast<uint32_t>(ult::quant::q6_sub32_i8x4((ql0.y & 0x0F0F0F0Fu) | ((qh.y & 0x03030303u) << 4)));
                const uint32_t w1_1 = static_cast<uint32_t>(ult::quant::q6_sub32_i8x4((ql1.y & 0x0F0F0F0Fu) | (((qh.y >> 2) & 0x03030303u) << 4)));
                const uint32_t w2_1 = static_cast<uint32_t>(ult::quant::q6_sub32_i8x4(((ql0.y >> 4) & 0x0F0F0F0Fu) | (((qh.y >> 4) & 0x03030303u) << 4)));
                const uint32_t w3_1 = static_cast<uint32_t>(ult::quant::q6_sub32_i8x4(((ql1.y >> 4) & 0x0F0F0F0Fu) | (((qh.y >> 6) & 0x03030303u) << 4)));

                const int qb = (b << 3) + n * 4;
                auto do_tok = [&](int m, float& a) {
                    int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
                    d0 = ult::quant::dp4a(static_cast<int32_t>(w0_0), s_q8[m][qb + 0].qs[x_off], d0);
                    d1 = ult::quant::dp4a(static_cast<int32_t>(w1_0), s_q8[m][qb + 1].qs[x_off], d1);
                    d2 = ult::quant::dp4a(static_cast<int32_t>(w2_0), s_q8[m][qb + 2].qs[x_off], d2);
                    d3 = ult::quant::dp4a(static_cast<int32_t>(w3_0), s_q8[m][qb + 3].qs[x_off], d3);
                    d0 = ult::quant::dp4a(static_cast<int32_t>(w0_1), s_q8[m][qb + 0].qs[x_off + 1], d0);
                    d1 = ult::quant::dp4a(static_cast<int32_t>(w1_1), s_q8[m][qb + 1].qs[x_off + 1], d1);
                    d2 = ult::quant::dp4a(static_cast<int32_t>(w2_1), s_q8[m][qb + 2].qs[x_off + 1], d2);
                    d3 = ult::quant::dp4a(static_cast<int32_t>(w3_1), s_q8[m][qb + 3].qs[x_off + 1], d3);
                    float ss = s_q8[m][qb + 0].d * static_cast<float>(sc0 * d0);
                    ss = fmaf(s_q8[m][qb + 1].d, static_cast<float>(sc1 * d1), ss);
                    ss = fmaf(s_q8[m][qb + 2].d, static_cast<float>(sc2 * d2), ss);
                    ss = fmaf(s_q8[m][qb + 3].d, static_cast<float>(sc3 * d3), ss);
                    a = db * ss;
                };
                do_tok(0, acc0);
                if (num_tokens > 1) do_tok(1, acc1);
                if (num_tokens > 2) do_tok(2, acc2);
                if (num_tokens > 3) do_tok(3, acc3);
            }
        } else {
            const int b_lane = lane >> 2;
            const int n      = (lane >> 1) & 1;
            const int sub    = lane & 1;
            const int bo     = sub * 16;
            const int xo     = sub * 4;
            for (int b = b_lane; b < n_blocks; b += 8) {
                const uint4 ql0 = ult::quant::ldg_u4_exact(ql_row + b * 128 + n * 64 + bo);
                const uint4 ql1 = ult::quant::ldg_u4_exact(ql_row + b * 128 + n * 64 + 32 + bo);
                const uint4 qh  = ult::quant::ldg_u4_exact(qh_row + b * 64  + n * 32 + bo);
                const int8_t* sc_base = sc_row + b * 16 + n * 8 + sub;
                const int32_t sc0 = static_cast<int32_t>(__ldg(sc_base + 0));
                const int32_t sc1 = static_cast<int32_t>(__ldg(sc_base + 2));
                const int32_t sc2 = static_cast<int32_t>(__ldg(sc_base + 4));
                const int32_t sc3 = static_cast<int32_t>(__ldg(sc_base + 6));
                const float db = ult::f16_to_f32(__ldg(d_row + b));
                const int qb = (b << 3) + n * 4;

                auto do_tok = [&](int m, float& a) {
                    int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
                    uint32_t l0, l1, h0;
                    l0 = ql0.x; l1 = ql1.x; h0 = qh.x;
                    d0 = ult::quant::dp4a(ult::quant::q6_sub32_i8x4((l0 & 0x0F0F0F0Fu) | ((h0 & 0x03030303u) << 4)), s_q8[m][qb + 0].qs[xo + 0], d0);
                    d1 = ult::quant::dp4a(ult::quant::q6_sub32_i8x4((l1 & 0x0F0F0F0Fu) | (((h0 >> 2) & 0x03030303u) << 4)), s_q8[m][qb + 1].qs[xo + 0], d1);
                    d2 = ult::quant::dp4a(ult::quant::q6_sub32_i8x4(((l0 >> 4) & 0x0F0F0F0Fu) | (((h0 >> 4) & 0x03030303u) << 4)), s_q8[m][qb + 2].qs[xo + 0], d2);
                    d3 = ult::quant::dp4a(ult::quant::q6_sub32_i8x4(((l1 >> 4) & 0x0F0F0F0Fu) | (((h0 >> 6) & 0x03030303u) << 4)), s_q8[m][qb + 3].qs[xo + 0], d3);
                    l0 = ql0.y; l1 = ql1.y; h0 = qh.y;
                    d0 = ult::quant::dp4a(ult::quant::q6_sub32_i8x4((l0 & 0x0F0F0F0Fu) | ((h0 & 0x03030303u) << 4)), s_q8[m][qb + 0].qs[xo + 1], d0);
                    d1 = ult::quant::dp4a(ult::quant::q6_sub32_i8x4((l1 & 0x0F0F0F0Fu) | (((h0 >> 2) & 0x03030303u) << 4)), s_q8[m][qb + 1].qs[xo + 1], d1);
                    d2 = ult::quant::dp4a(ult::quant::q6_sub32_i8x4(((l0 >> 4) & 0x0F0F0F0Fu) | (((h0 >> 4) & 0x03030303u) << 4)), s_q8[m][qb + 2].qs[xo + 1], d2);
                    d3 = ult::quant::dp4a(ult::quant::q6_sub32_i8x4(((l1 >> 4) & 0x0F0F0F0Fu) | (((h0 >> 6) & 0x03030303u) << 4)), s_q8[m][qb + 3].qs[xo + 1], d3);
                    l0 = ql0.z; l1 = ql1.z; h0 = qh.z;
                    d0 = ult::quant::dp4a(ult::quant::q6_sub32_i8x4((l0 & 0x0F0F0F0Fu) | ((h0 & 0x03030303u) << 4)), s_q8[m][qb + 0].qs[xo + 2], d0);
                    d1 = ult::quant::dp4a(ult::quant::q6_sub32_i8x4((l1 & 0x0F0F0F0Fu) | (((h0 >> 2) & 0x03030303u) << 4)), s_q8[m][qb + 1].qs[xo + 2], d1);
                    d2 = ult::quant::dp4a(ult::quant::q6_sub32_i8x4(((l0 >> 4) & 0x0F0F0F0Fu) | (((h0 >> 4) & 0x03030303u) << 4)), s_q8[m][qb + 2].qs[xo + 2], d2);
                    d3 = ult::quant::dp4a(ult::quant::q6_sub32_i8x4(((l1 >> 4) & 0x0F0F0F0Fu) | (((h0 >> 6) & 0x03030303u) << 4)), s_q8[m][qb + 3].qs[xo + 2], d3);
                    l0 = ql0.w; l1 = ql1.w; h0 = qh.w;
                    d0 = ult::quant::dp4a(ult::quant::q6_sub32_i8x4((l0 & 0x0F0F0F0Fu) | ((h0 & 0x03030303u) << 4)), s_q8[m][qb + 0].qs[xo + 3], d0);
                    d1 = ult::quant::dp4a(ult::quant::q6_sub32_i8x4((l1 & 0x0F0F0F0Fu) | (((h0 >> 2) & 0x03030303u) << 4)), s_q8[m][qb + 1].qs[xo + 3], d1);
                    d2 = ult::quant::dp4a(ult::quant::q6_sub32_i8x4(((l0 >> 4) & 0x0F0F0F0Fu) | (((h0 >> 4) & 0x03030303u) << 4)), s_q8[m][qb + 2].qs[xo + 3], d2);
                    d3 = ult::quant::dp4a(ult::quant::q6_sub32_i8x4(((l1 >> 4) & 0x0F0F0F0Fu) | (((h0 >> 6) & 0x03030303u) << 4)), s_q8[m][qb + 3].qs[xo + 3], d3);
                    float ss = s_q8[m][qb + 0].d * static_cast<float>(sc0 * d0);
                    ss = fmaf(s_q8[m][qb + 1].d, static_cast<float>(sc1 * d1), ss);
                    ss = fmaf(s_q8[m][qb + 2].d, static_cast<float>(sc2 * d2), ss);
                    ss = fmaf(s_q8[m][qb + 3].d, static_cast<float>(sc3 * d3), ss);
                    a = fmaf(db, ss, a);
                };
                do_tok(0, acc0);
                if (num_tokens > 1) do_tok(1, acc1);
                if (num_tokens > 2) do_tok(2, acc2);
                if (num_tokens > 3) do_tok(3, acc3);
            }
        }
    }

    const float s0 = ult::warp_reduce_sum(acc0);
    const float s1 = (num_tokens > 1) ? ult::warp_reduce_sum(acc1) : 0.0f;
    const float s2 = (num_tokens > 2) ? ult::warp_reduce_sum(acc2) : 0.0f;
    const float s3 = (num_tokens > 3) ? ult::warp_reduce_sum(acc3) : 0.0f;
    if (lane == 0 && row < out_features) {
        const size_t n = static_cast<size_t>(out_features);
        out_bf16[row] = ult::f32_to_bf16(s0);
        if (num_tokens > 1) out_bf16[n + row] = ult::f32_to_bf16(s1);
        if (num_tokens > 2) out_bf16[2 * n + row] = ult::f32_to_bf16(s2);
        if (num_tokens > 3) out_bf16[3 * n + row] = ult::f32_to_bf16(s3);
    }
}

__global__ __launch_bounds__(kGemvThreads, 4) void gemv_q6k_soa_m4_global_kernel(
    const uint8_t*   __restrict__ weights_soa,
    const BlockQ8_1* __restrict__ activations,
    uint16_t*        __restrict__ out_bf16,
    int                           out_features,
    int                           n_blocks,
    size_t                        row_stride,
    int                           num_tokens
) {
    const int tid     = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int row     = static_cast<int>(blockIdx.x) * kGemvWarpsPerCta + warp_id;
    const int64_t n_q8 = static_cast<int64_t>(n_blocks) << 3;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    if (row < out_features) {
        const uint8_t*  row_ptr = weights_soa + static_cast<size_t>(row) * row_stride;
        const uint8_t*  ql_row  = row_ptr;
        const uint8_t*  qh_row  = row_ptr + n_blocks * 128;
        const int8_t*   sc_row  = reinterpret_cast<const int8_t*>(row_ptr + n_blocks * 192);
        const uint16_t* d_row   = reinterpret_cast<const uint16_t*>(row_ptr + n_blocks * 208);

        const int b_lane = lane >> 2;
        const int n      = (lane >> 1) & 1;
        const int sub    = lane & 1;
        const int bo     = sub * 16;
        const int xo     = sub * 4;
        for (int b = b_lane; b < n_blocks; b += 8) {
            const uint4 ql0 = ult::quant::ldg_u4_exact(ql_row + b * 128 + n * 64 + bo);
            const uint4 ql1 = ult::quant::ldg_u4_exact(ql_row + b * 128 + n * 64 + 32 + bo);
            const uint4 qh  = ult::quant::ldg_u4_exact(qh_row + b * 64  + n * 32 + bo);
            const int8_t* sc_base = sc_row + b * 16 + n * 8 + sub;
            const int32_t sc0 = static_cast<int32_t>(__ldg(sc_base + 0));
            const int32_t sc1 = static_cast<int32_t>(__ldg(sc_base + 2));
            const int32_t sc2 = static_cast<int32_t>(__ldg(sc_base + 4));
            const int32_t sc3 = static_cast<int32_t>(__ldg(sc_base + 6));
            const float db = ult::f16_to_f32(__ldg(d_row + b));
            const int qb = (b << 3) + n * 4;

            auto do_tok = [&](int m, float& a) {
                const BlockQ8_1* bq = activations + static_cast<int64_t>(m) * n_q8 + qb;
                const int32_t* x0 = reinterpret_cast<const int32_t*>(bq[0].qs) + xo;
                const int32_t* x1 = reinterpret_cast<const int32_t*>(bq[1].qs) + xo;
                const int32_t* x2 = reinterpret_cast<const int32_t*>(bq[2].qs) + xo;
                const int32_t* x3 = reinterpret_cast<const int32_t*>(bq[3].qs) + xo;
                int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
                uint32_t l0, l1, h0;
                l0 = ql0.x; l1 = ql1.x; h0 = qh.x;
                d0 = ult::quant::dp4a(ult::quant::q6_sub32_i8x4((l0 & 0x0F0F0F0Fu) | ((h0 & 0x03030303u) << 4)), x0[0], d0);
                d1 = ult::quant::dp4a(ult::quant::q6_sub32_i8x4((l1 & 0x0F0F0F0Fu) | (((h0 >> 2) & 0x03030303u) << 4)), x1[0], d1);
                d2 = ult::quant::dp4a(ult::quant::q6_sub32_i8x4(((l0 >> 4) & 0x0F0F0F0Fu) | (((h0 >> 4) & 0x03030303u) << 4)), x2[0], d2);
                d3 = ult::quant::dp4a(ult::quant::q6_sub32_i8x4(((l1 >> 4) & 0x0F0F0F0Fu) | (((h0 >> 6) & 0x03030303u) << 4)), x3[0], d3);
                l0 = ql0.y; l1 = ql1.y; h0 = qh.y;
                d0 = ult::quant::dp4a(ult::quant::q6_sub32_i8x4((l0 & 0x0F0F0F0Fu) | ((h0 & 0x03030303u) << 4)), x0[1], d0);
                d1 = ult::quant::dp4a(ult::quant::q6_sub32_i8x4((l1 & 0x0F0F0F0Fu) | (((h0 >> 2) & 0x03030303u) << 4)), x1[1], d1);
                d2 = ult::quant::dp4a(ult::quant::q6_sub32_i8x4(((l0 >> 4) & 0x0F0F0F0Fu) | (((h0 >> 4) & 0x03030303u) << 4)), x2[1], d2);
                d3 = ult::quant::dp4a(ult::quant::q6_sub32_i8x4(((l1 >> 4) & 0x0F0F0F0Fu) | (((h0 >> 6) & 0x03030303u) << 4)), x3[1], d3);
                l0 = ql0.z; l1 = ql1.z; h0 = qh.z;
                d0 = ult::quant::dp4a(ult::quant::q6_sub32_i8x4((l0 & 0x0F0F0F0Fu) | ((h0 & 0x03030303u) << 4)), x0[2], d0);
                d1 = ult::quant::dp4a(ult::quant::q6_sub32_i8x4((l1 & 0x0F0F0F0Fu) | (((h0 >> 2) & 0x03030303u) << 4)), x1[2], d1);
                d2 = ult::quant::dp4a(ult::quant::q6_sub32_i8x4(((l0 >> 4) & 0x0F0F0F0Fu) | (((h0 >> 4) & 0x03030303u) << 4)), x2[2], d2);
                d3 = ult::quant::dp4a(ult::quant::q6_sub32_i8x4(((l1 >> 4) & 0x0F0F0F0Fu) | (((h0 >> 6) & 0x03030303u) << 4)), x3[2], d3);
                l0 = ql0.w; l1 = ql1.w; h0 = qh.w;
                d0 = ult::quant::dp4a(ult::quant::q6_sub32_i8x4((l0 & 0x0F0F0F0Fu) | ((h0 & 0x03030303u) << 4)), x0[3], d0);
                d1 = ult::quant::dp4a(ult::quant::q6_sub32_i8x4((l1 & 0x0F0F0F0Fu) | (((h0 >> 2) & 0x03030303u) << 4)), x1[3], d1);
                d2 = ult::quant::dp4a(ult::quant::q6_sub32_i8x4(((l0 >> 4) & 0x0F0F0F0Fu) | (((h0 >> 4) & 0x03030303u) << 4)), x2[3], d2);
                d3 = ult::quant::dp4a(ult::quant::q6_sub32_i8x4(((l1 >> 4) & 0x0F0F0F0Fu) | (((h0 >> 6) & 0x03030303u) << 4)), x3[3], d3);
                float ss = ult::f16_to_f32(bq[0].d_f16) * static_cast<float>(sc0 * d0);
                ss = fmaf(ult::f16_to_f32(bq[1].d_f16), static_cast<float>(sc1 * d1), ss);
                ss = fmaf(ult::f16_to_f32(bq[2].d_f16), static_cast<float>(sc2 * d2), ss);
                ss = fmaf(ult::f16_to_f32(bq[3].d_f16), static_cast<float>(sc3 * d3), ss);
                a = fmaf(db, ss, a);
            };
            do_tok(0, acc0);
            if (num_tokens > 1) do_tok(1, acc1);
            if (num_tokens > 2) do_tok(2, acc2);
            if (num_tokens > 3) do_tok(3, acc3);
        }
    }
    const float s0 = ult::warp_reduce_sum(acc0);
    const float s1 = (num_tokens > 1) ? ult::warp_reduce_sum(acc1) : 0.0f;
    const float s2 = (num_tokens > 2) ? ult::warp_reduce_sum(acc2) : 0.0f;
    const float s3 = (num_tokens > 3) ? ult::warp_reduce_sum(acc3) : 0.0f;
    if (lane == 0 && row < out_features) {
        const size_t n = static_cast<size_t>(out_features);
        out_bf16[row] = ult::f32_to_bf16(s0);
        if (num_tokens > 1) out_bf16[n + row] = ult::f32_to_bf16(s1);
        if (num_tokens > 2) out_bf16[2 * n + row] = ult::f32_to_bf16(s2);
        if (num_tokens > 3) out_bf16[3 * n + row] = ult::f32_to_bf16(s3);
    }
}

} /* namespace ult::quant::detail */

extern "C" {

ULT_API ult_status_t ult_quant_gemv_q6k_soa_m4(
    const uint8_t*   weights_soa,
    const BlockQ8_1* activations,
    uint16_t*        out_bf16,
    int              out_features,
    int              in_features,
    int              num_tokens,
    void*            stream
) {
    if (weights_soa == nullptr || activations == nullptr || out_bf16 == nullptr) return ULT_ERR_INVALID_ARG;
    if (out_features <= 0 || in_features <= 0 || (in_features % 256) != 0) return ULT_ERR_INVALID_ARG;
    if (num_tokens < 1 || num_tokens > 4) return ULT_ERR_INVALID_ARG;
    if ((reinterpret_cast<uintptr_t>(weights_soa) & 15u) != 0u) return ULT_ERR_INVALID_ARG;

    const int    n_blocks   = in_features >> 8;
    const size_t row_stride = ult_quant_q6k_soa_row_stride(in_features);
    const int64_t grid_x64  = (static_cast<int64_t>(out_features) + kGemvWarpsPerCta - 1) / kGemvWarpsPerCta;
    if (grid_x64 <= 0 || grid_x64 > 2147483647LL) return ULT_ERR_INVALID_ARG;
    const cudaStream_t cuda_stream = static_cast<cudaStream_t>(stream);

    if (n_blocks <= 4) {
        gemv_q6k_soa_m4_kernel<true><<<dim3(static_cast<unsigned int>(grid_x64), 1u, 1u),
                                       dim3(static_cast<unsigned int>(kGemvThreads), 1u, 1u),
                                       0, cuda_stream>>>(
            weights_soa, activations, out_bf16, out_features, n_blocks, row_stride, num_tokens);
    } else if (n_blocks <= (kQ8SmemMaxBlks >> 3)) {
        gemv_q6k_soa_m4_kernel<false><<<dim3(static_cast<unsigned int>(grid_x64), 1u, 1u),
                                        dim3(static_cast<unsigned int>(kGemvThreads), 1u, 1u),
                                        0, cuda_stream>>>(
            weights_soa, activations, out_bf16, out_features, n_blocks, row_stride, num_tokens);
    } else {
        gemv_q6k_soa_m4_global_kernel<<<dim3(static_cast<unsigned int>(grid_x64), 1u, 1u),
                                        dim3(static_cast<unsigned int>(kGemvThreads), 1u, 1u),
                                        0, cuda_stream>>>(
            weights_soa, activations, out_bf16, out_features, n_blocks, row_stride, num_tokens);
    }

    return cuda_err_to_ult_status(cudaGetLastError());
}

} /* extern "C" */
