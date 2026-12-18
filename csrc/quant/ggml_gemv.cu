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
 * ========================================================================= */
__global__ __launch_bounds__(kGemvThreads, 4) void gemv_q6k_kernel(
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
        const int b_lane = lane >> 2; /* 0..7 blocks per warp step */
        const int n      = (lane >> 1) & 1; /* 0 or 1 half (128 weights) */
        const int sub    = lane & 1;        /* 0 or 1 (low-16 / high-16) */
        const int byte_off = sub * 16;
        const int x_off    = sub * 4;

        for (int b = b_lane; b < n_blocks; b += 8) {
            const BlockQ6_K* blk = row_w + b;
            const float d = ult::f16_to_f32(__ldg(&blk->d));
            const uint8_t* ql_base = blk->ql + n * 64;
            const uint8_t* qh_base = blk->qh + n * 32;
            const int8_t*  sc_base = blk->scales + n * 8;
            const BlockQ8_1* bq = activations + (b << 3) + n * 4;

            const int32_t* x0_u32 = reinterpret_cast<const int32_t*>(bq[0].qs);
            const int32_t* x1_u32 = reinterpret_cast<const int32_t*>(bq[1].qs);
            const int32_t* x2_u32 = reinterpret_cast<const int32_t*>(bq[2].qs);
            const int32_t* x3_u32 = reinterpret_cast<const int32_t*>(bq[3].qs);

            int32_t dot0 = 0, dot1 = 0, dot2 = 0, dot3 = 0;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const uint32_t ql0 = ult::quant::load_u32_a2(ql_base + byte_off + k * 4);
                const uint32_t ql1 = ult::quant::load_u32_a2(ql_base + 32 + byte_off + k * 4);
                const uint32_t qh0 = ult::quant::load_u32_a2(qh_base + byte_off + k * 4);

                const uint32_t w0 = (ql0 & 0x0F0F0F0Fu) | ((qh0 & 0x03030303u) << 4);
                const uint32_t w1 = (ql1 & 0x0F0F0F0Fu) | (((qh0 >> 2) & 0x03030303u) << 4);
                const uint32_t w2 = ((ql0 >> 4) & 0x0F0F0F0Fu) | (((qh0 >> 4) & 0x03030303u) << 4);
                const uint32_t w3 = ((ql1 >> 4) & 0x0F0F0F0Fu) | (((qh0 >> 6) & 0x03030303u) << 4);

                dot0 = ult::quant::dp4a(ult::quant::q6_sub32_i8x4(w0), __ldg(x0_u32 + x_off + k), dot0);
                dot1 = ult::quant::dp4a(ult::quant::q6_sub32_i8x4(w1), __ldg(x1_u32 + x_off + k), dot1);
                dot2 = ult::quant::dp4a(ult::quant::q6_sub32_i8x4(w2), __ldg(x2_u32 + x_off + k), dot2);
                dot3 = ult::quant::dp4a(ult::quant::q6_sub32_i8x4(w3), __ldg(x3_u32 + x_off + k), dot3);
            }

            const float dx0 = ult::f16_to_f32(__ldg(&bq[0].d_f16));
            const float dx1 = ult::f16_to_f32(__ldg(&bq[1].d_f16));
            const float dx2 = ult::f16_to_f32(__ldg(&bq[2].d_f16));
            const float dx3 = ult::f16_to_f32(__ldg(&bq[3].d_f16));

            const int32_t sc0 = static_cast<int32_t>(__ldg(sc_base + 0 + sub));
            const int32_t sc1 = static_cast<int32_t>(__ldg(sc_base + 2 + sub));
            const int32_t sc2 = static_cast<int32_t>(__ldg(sc_base + 4 + sub));
            const int32_t sc3 = static_cast<int32_t>(__ldg(sc_base + 6 + sub));

            float sub_sum = dx0 * static_cast<float>(sc0 * dot0);
            sub_sum = fmaf(dx1, static_cast<float>(sc1 * dot1), sub_sum);
            sub_sum = fmaf(dx2, static_cast<float>(sc2 * dot2), sub_sum);
            sub_sum = fmaf(dx3, static_cast<float>(sc3 * dot3), sub_sum);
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
 * ========================================================================= */
__global__ __launch_bounds__(kGemvThreads, 4) void gemv_iq2_s_kernel(
    const BlockIQ2_S* __restrict__ weights,
    const BlockQ8_1* __restrict__  activations,
    const uint64_t* __restrict__   iq2s_grid,
    uint16_t* __restrict__         out_bf16,
    int                            out_features,
    int                            n_blocks
) {
    const int tid     = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane    = tid & 31;
    const int row     = static_cast<int>(blockIdx.x) * kGemvWarpsPerCta + warp_id;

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
                const uint32_t idx = ((qs32 >> (8 * l)) & 0xFFu) | (((qh_b >> (2 * l)) & 3u) << 8);
                const uint64_t g64 = __ldg(iq2s_grid + idx);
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
 * Supports arbitrary K (multiple of 128) via tiled SMEM staging of 256 BlockQ8_1_Pre.
 * ========================================================================= */
__global__ __launch_bounds__(kGemvThreads, 4) void gemv_w2_g128_v3_kernel(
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
    const int grid_x = (out_features + kGemvWarpsPerCta - 1) / kGemvWarpsPerCta;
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
    const int grid_x = (out_features + kGemvWarpsPerCta - 1) / kGemvWarpsPerCta;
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
    const int grid_x = (out_features + kGemvWarpsPerCta - 1) / kGemvWarpsPerCta;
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
    const int grid_x = (out_features + kGemvWarpsPerCta - 1) / kGemvWarpsPerCta;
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
    const int grid_x = (out_features + kGemvWarpsPerCta - 1) / kGemvWarpsPerCta;
    const cudaStream_t cuda_stream = static_cast<cudaStream_t>(stream);

    gemv_w2_g128_v3_kernel<<<dim3(static_cast<unsigned int>(grid_x), 1u, 1u),
                             dim3(static_cast<unsigned int>(kGemvThreads), 1u, 1u),
                             0, cuda_stream>>>(
        weights, activations, out_bf16, out_features, n_g128);

    return cuda_err_to_ult_status(cudaGetLastError());
}

} /* extern "C" */
