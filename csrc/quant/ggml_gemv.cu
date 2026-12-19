#include "ult/quant/ggml_vecdotq.cuh"
#include "ult/quant/q8_1.cuh"

#include <cstdint>

#include <cuda_runtime.h>

namespace ult::quant::detail {

constexpr int kGemvWarpsPerCta = 4;
constexpr int kGemvThreads     = kGemvWarpsPerCta * 32;
constexpr int kW2SmemQ8Tile    = 256; /* 256 BlockQ8_1_Pre = 10,240 B = K_tile 8192 */

/* =========================================================================
 * Q4_K GEMV Kernel (1 warp = 1 output row, 4 lanes/block -> 8 blocks/step)
 * ========================================================================= */
__global__ __launch_bounds__(kGemvThreads, 4) void gemv_q4k_kernel(
    const BlockQ4_K* __restrict__ weights,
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
        const BlockQ4_K* row_w = weights + row_off;
        const int b_lane = lane >> 2; /* 0..7 blocks per warp step */
        const int c      = lane & 3;  /* 0..3 chunk of 64 weights  */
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

            const BlockQ8_1* bq0 = activations + (b << 3) + (2 * c + 0);
            const BlockQ8_1* bq1 = activations + (b << 3) + (2 * c + 1);
            const int32_t* x0_u32 = reinterpret_cast<const int32_t*>(bq0->qs);
            const int32_t* x1_u32 = reinterpret_cast<const int32_t*>(bq1->qs);
            const uint8_t* qs_ptr = blk->qs + c * 32;

            int32_t dot0 = 0;
            int32_t dot1 = 0;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const uint32_t v = ult::quant::load_u32_a4(qs_ptr + k * 4);
                dot0 = ult::quant::dp4a(static_cast<int32_t>(v & 0x0F0F0F0Fu), __ldg(x0_u32 + k), dot0);
                dot1 = ult::quant::dp4a(static_cast<int32_t>((v >> 4) & 0x0F0F0F0Fu), __ldg(x1_u32 + k), dot1);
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
                acc = fmaf(d, sum_d, fmaf(-dmin, sum_m, acc));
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
    const int64_t grid_x64 = (static_cast<int64_t>(out_features) + kGemvWarpsPerCta - 1) / kGemvWarpsPerCta;
    if (grid_x64 <= 0 || grid_x64 > 2147483647LL) return ULT_ERR_INVALID_ARG;
    const int grid_x = static_cast<int>(grid_x64);
    const cudaStream_t cuda_stream = static_cast<cudaStream_t>(stream);

    gemv_q4k_kernel<<<dim3(static_cast<unsigned int>(grid_x), 1u, 1u),
                      dim3(static_cast<unsigned int>(kGemvThreads), 1u, 1u),
                      0, cuda_stream>>>(
        weights, activations, out_bf16, out_features, n_blocks);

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

    gemv_q4k_m4_kernel<<<dim3(static_cast<unsigned int>(grid_x), 1u, 1u),
                         dim3(static_cast<unsigned int>(kGemvThreads), 1u, 1u),
                         0, cuda_stream>>>(
        weights, activations, out_bf16, out_features, n_blocks, num_tokens);

    return cuda_err_to_ult_status(cudaGetLastError());
}

} /* extern "C" */
