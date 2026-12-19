#include "ult/quant/q8_1.cuh"

#include <cmath>
#include <cstdint>

#include <cuda_runtime.h>

namespace ult::quant::detail {

constexpr int kQuantThreads   = 256;
constexpr int kRmsNormThreads = 256;
constexpr int kWarpSize       = 32;
constexpr int kNumWarps       = kRmsNormThreads / kWarpSize;

/* Each 4-lane sub-warp quantizes 1 BlockQ8_1 (32 BF16 elements = 4 x uint4).
 * Block = 256 threads = 64 BlockQ8_1 blocks per CTA.
 * All threads in every warp execute shuffles collectively (non-divergent).
 */
__global__ __launch_bounds__(kQuantThreads, 4) void quantize_bf16_to_q8_1_kernel(
    const uint16_t* __restrict__ x_bf16,
    BlockQ8_1* __restrict__      out_q8_1,
    int64_t                      total_blocks
) {
    const int tid = static_cast<int>(threadIdx.x);
    const int sub_warp_in_blk = tid >> 2; /* 0..63 */
    const int sub_lane = tid & 3;         /* 0..3  */
    const int64_t blk_idx =
        static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(kQuantThreads >> 2) +
        static_cast<int64_t>(sub_warp_in_blk);

    const bool active = (blk_idx < total_blocks);
    float vals[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    if (active) {
        const int64_t elem_off = (blk_idx << 5) + static_cast<int64_t>(sub_lane << 3);
        ult::quant::load_bf16x8(x_bf16 + elem_off, vals);
    }

    BlockQ8_1* dst = active ? (out_q8_1 + blk_idx) : nullptr;
    ult::quant::subwarp4_quantize_q8_1_vec8(vals, sub_lane, active, dst);
}

/* Fused IEEE-exact RMSNorm + Group-32 BlockQ8_1 quantizer.
 * Grid = (rows,), Block = (256,).
 * Uses vectorized uint4 loads when 16B-aligned, exact FP32 sum of squares + IEEE sqrtf,
 * and finite_or_zero() NaN/Inf clamping inside Group-32 Q8_1 quantization.
 */
__global__ __launch_bounds__(kRmsNormThreads, 4) void rmsnorm_q8_1_bf16_kernel(
    const uint16_t* __restrict__ x_bf16,
    const uint16_t* __restrict__ weight_bf16,
    BlockQ8_1* __restrict__      out_q8_1,
    int                          hidden_dim,
    float                        eps
) {
    const int row = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;

    const int64_t row_off = static_cast<int64_t>(row) * static_cast<int64_t>(hidden_dim);
    const uint16_t* x_row = x_bf16 + row_off;

    /* Pass 1: exact FP32 sum of squares over 8-element vectorized chunks */
    const int n_vec8 = hidden_dim >> 3;
    float thread_sum_sq = 0.0f;
    for (int v_idx = tid; v_idx < n_vec8; v_idx += kRmsNormThreads) {
        float vx[8];
        ult::quant::load_bf16x8(x_row + static_cast<int64_t>(v_idx << 3), vx);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float vf = ult::finite_or_zero(vx[i]);
            thread_sum_sq = fmaf(vf, vf, thread_sum_sq);
        }
    }

    const float warp_sum = ult::warp_reduce_sum(thread_sum_sq);

    __shared__ float smem_warp_sums[kNumWarps];
    if (lane_id == 0) {
        smem_warp_sums[warp_id] = warp_sum;
    }
    __syncthreads();

    float block_sum_sq = (tid < kNumWarps) ? smem_warp_sums[tid] : 0.0f;
    if (warp_id == 0) {
        block_sum_sq = ult::warp_reduce_sum(block_sum_sq);
        if (lane_id == 0) {
            const float mean_sq = block_sum_sq / static_cast<float>(hidden_dim);
            const float denom   = mean_sq + eps;
            smem_warp_sums[0] = (denom > 0.0f) ? (1.0f / sqrtf(denom)) : 0.0f;
        }
    }
    __syncthreads();

    const float inv_rms = smem_warp_sums[0];

    /* Pass 2: normalize, scale by weight, and quantize into Group-32 BlockQ8_1 via 4-lane sub-warps */
    const int n_blocks = hidden_dim >> 5;
    const int64_t out_row_off = static_cast<int64_t>(row) * static_cast<int64_t>(n_blocks);
    BlockQ8_1* out_row = out_q8_1 + out_row_off;

    const int sub_warp_id = tid >> 2; /* 0..63 */
    const int sub_lane = tid & 3;     /* 0..3  */
    constexpr int kBlocksPerIter = kRmsNormThreads >> 2; /* 64 */

    const int n_iters = (n_blocks + kBlocksPerIter - 1) / kBlocksPerIter;
    for (int it = 0; it < n_iters; ++it) {
        const int blk = it * kBlocksPerIter + sub_warp_id;
        const bool active = (blk < n_blocks);
        float normed[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        if (active) {
            const int64_t col = static_cast<int64_t>(blk << 5) + static_cast<int64_t>(sub_lane << 3);
            float vx[8];
            float vw[8];
            ult::quant::load_bf16x8(x_row + col, vx);
            ult::quant::load_bf16x8(weight_bf16 + col, vw);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                normed[i] = ult::finite_or_zero(vx[i]) * inv_rms * ult::finite_or_zero(vw[i]);
            }
        }
        BlockQ8_1* dst = active ? (out_row + blk) : nullptr;
        ult::quant::subwarp4_quantize_q8_1_vec8(normed, sub_lane, active, dst);
    }
}

/* Fused Residual Add (BF16) + IEEE-exact RMSNorm + Group-32 BlockQ8_1 quantizer.
 * Safe for in-place aliasing when out_residual_bf16 == x_bf16 or residual_bf16,
 * and when x_bf16 == residual_bf16 (__restrict__ omitted intentionally).
 * Overflowed sums are sanitized with finite_or_zero before storing so both outputs agree.
 */
__global__ __launch_bounds__(kRmsNormThreads, 4) void residual_rmsnorm_q8_1_bf16_kernel(
    const uint16_t*              x_bf16,
    const uint16_t*              residual_bf16,
    const uint16_t* __restrict__ weight_bf16,
    uint16_t*                    out_residual_bf16,
    BlockQ8_1* __restrict__      out_q8_1,
    int                          hidden_dim,
    float                        eps
) {
    const int row     = static_cast<int>(blockIdx.x);
    const int tid     = static_cast<int>(threadIdx.x);
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;

    const int64_t row_off = static_cast<int64_t>(row) * static_cast<int64_t>(hidden_dim);
    const uint16_t* x_row = x_bf16 + row_off;
    const uint16_t* r_row = residual_bf16 + row_off;
    uint16_t*       o_row = out_residual_bf16 + row_off;

    const int n_vec8 = hidden_dim >> 3;
    float thread_sum_sq = 0.0f;
    for (int v_idx = tid; v_idx < n_vec8; v_idx += kRmsNormThreads) {
        const int64_t col = static_cast<int64_t>(v_idx << 3);
        float vx[8];
        float vr[8];
        ult::quant::load_bf16x8_coherent(x_row + col, vx);
        ult::quant::load_bf16x8_coherent(r_row + col, vr);

        uint16_t packed[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float sum = ult::finite_or_zero(ult::finite_or_zero(vx[i]) + ult::finite_or_zero(vr[i]));
            const uint16_t sb = ult::f32_to_bf16(sum);
            const float sf = ult::finite_or_zero(ult::bf16_to_f32(sb));
            packed[i] = ult::f32_to_bf16(sf);
            thread_sum_sq = fmaf(sf, sf, thread_sum_sq);
        }
        if ((reinterpret_cast<uintptr_t>(o_row + col) & 15u) == 0u) {
            uint4 st;
            st.x = static_cast<uint32_t>(packed[0]) | (static_cast<uint32_t>(packed[1]) << 16);
            st.y = static_cast<uint32_t>(packed[2]) | (static_cast<uint32_t>(packed[3]) << 16);
            st.z = static_cast<uint32_t>(packed[4]) | (static_cast<uint32_t>(packed[5]) << 16);
            st.w = static_cast<uint32_t>(packed[6]) | (static_cast<uint32_t>(packed[7]) << 16);
            *reinterpret_cast<uint4*>(o_row + col) = st;
        } else {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                o_row[col + i] = packed[i];
            }
        }
    }

    const float warp_sum = ult::warp_reduce_sum(thread_sum_sq);
    __shared__ float smem_warp_sums[kNumWarps];
    if (lane_id == 0) {
        smem_warp_sums[warp_id] = warp_sum;
    }
    __syncthreads();

    float block_sum_sq = (tid < kNumWarps) ? smem_warp_sums[tid] : 0.0f;
    if (warp_id == 0) {
        block_sum_sq = ult::warp_reduce_sum(block_sum_sq);
        if (lane_id == 0) {
            const float mean_sq = block_sum_sq / static_cast<float>(hidden_dim);
            const float denom   = mean_sq + eps;
            smem_warp_sums[0] = (denom > 0.0f) ? (1.0f / sqrtf(denom)) : 0.0f;
        }
    }
    __syncthreads();

    const float inv_rms = smem_warp_sums[0];
    const int n_blocks = hidden_dim >> 5;
    BlockQ8_1* out_row = out_q8_1 + static_cast<int64_t>(row) * static_cast<int64_t>(n_blocks);

    const int sub_warp_id = tid >> 2;
    const int sub_lane    = tid & 3;
    constexpr int kBlocksPerIter = kRmsNormThreads >> 2;
    const int n_iters = (n_blocks + kBlocksPerIter - 1) / kBlocksPerIter;
    for (int it = 0; it < n_iters; ++it) {
        const int blk = it * kBlocksPerIter + sub_warp_id;
        const bool active = (blk < n_blocks);
        float normed[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        if (active) {
            const int64_t col = static_cast<int64_t>(blk << 5) + static_cast<int64_t>(sub_lane << 3);
            float vs[8];
            float vw[8];
            ult::quant::load_bf16x8_coherent(o_row + col, vs);
            ult::quant::load_bf16x8(weight_bf16 + col, vw);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                normed[i] = ult::finite_or_zero(vs[i]) * inv_rms * ult::finite_or_zero(vw[i]);
            }
        }
        BlockQ8_1* dst = active ? (out_row + blk) : nullptr;
        ult::quant::subwarp4_quantize_q8_1_vec8(normed, sub_lane, active, dst);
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

extern "C" {

ULT_API ult_status_t ult_quantize_bf16_to_q8_1(
    const uint16_t* x_bf16,
    BlockQ8_1*      out_q8_1,
    int             rows,
    int             hidden_dim,
    void*           stream
) {
    if (x_bf16 == nullptr || out_q8_1 == nullptr) {
        return ULT_ERR_INVALID_ARG;
    }
    if (rows <= 0 || hidden_dim <= 0 || (hidden_dim % 32) != 0) {
        return ULT_ERR_INVALID_ARG;
    }

    const int64_t n_blocks_per_row = static_cast<int64_t>(hidden_dim >> 5);
    const int64_t total_blocks = static_cast<int64_t>(rows) * n_blocks_per_row;
    const int64_t blocks_per_cta = static_cast<int64_t>(ult::quant::detail::kQuantThreads >> 2);
    const int64_t grid_x = (total_blocks + blocks_per_cta - 1) / blocks_per_cta;
    if (grid_x <= 0 || grid_x > 2147483647LL) {
        return ULT_ERR_INVALID_ARG;
    }

    const cudaStream_t cuda_stream = static_cast<cudaStream_t>(stream);
    const dim3 grid(static_cast<unsigned int>(grid_x), 1u, 1u);
    const dim3 block(static_cast<unsigned int>(ult::quant::detail::kQuantThreads), 1u, 1u);

    ult::quant::detail::quantize_bf16_to_q8_1_kernel<<<grid, block, 0, cuda_stream>>>(
        x_bf16, out_q8_1, total_blocks);

    return ult::quant::detail::cuda_err_to_ult_status(cudaGetLastError());
}

ULT_API ult_status_t ult_rmsnorm_q8_1_bf16(
    const uint16_t* x_bf16,
    const uint16_t* weight_bf16,
    BlockQ8_1*      out_q8_1,
    int             rows,
    int             hidden_dim,
    float           eps,
    void*           stream
) {
    if (x_bf16 == nullptr || weight_bf16 == nullptr || out_q8_1 == nullptr) {
        return ULT_ERR_INVALID_ARG;
    }
    if (rows <= 0 || hidden_dim <= 0 || (hidden_dim % 32) != 0) {
        return ULT_ERR_INVALID_ARG;
    }
    if (!std::isfinite(eps) || eps < 0.0f) {
        return ULT_ERR_INVALID_ARG;
    }

    const cudaStream_t cuda_stream = static_cast<cudaStream_t>(stream);
    const dim3 grid(static_cast<unsigned int>(rows), 1u, 1u);
    const dim3 block(static_cast<unsigned int>(ult::quant::detail::kRmsNormThreads), 1u, 1u);

    ult::quant::detail::rmsnorm_q8_1_bf16_kernel<<<grid, block, 0, cuda_stream>>>(
        x_bf16, weight_bf16, out_q8_1, hidden_dim, eps);

    return ult::quant::detail::cuda_err_to_ult_status(cudaGetLastError());
}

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
) {
    if (x_bf16 == nullptr || residual_bf16 == nullptr || weight_bf16 == nullptr ||
        out_residual_bf16 == nullptr || out_q8_1 == nullptr) {
        return ULT_ERR_INVALID_ARG;
    }
    if (rows <= 0 || hidden_dim <= 0 || (hidden_dim % 32) != 0) {
        return ULT_ERR_INVALID_ARG;
    }
    if (!std::isfinite(eps) || eps < 0.0f) {
        return ULT_ERR_INVALID_ARG;
    }

    const cudaStream_t cuda_stream = static_cast<cudaStream_t>(stream);
    const dim3 grid(static_cast<unsigned int>(rows), 1u, 1u);
    const dim3 block(static_cast<unsigned int>(ult::quant::detail::kRmsNormThreads), 1u, 1u);

    ult::quant::detail::residual_rmsnorm_q8_1_bf16_kernel<<<grid, block, 0, cuda_stream>>>(
        x_bf16, residual_bf16, weight_bf16, out_residual_bf16, out_q8_1, hidden_dim, eps);

    return ult::quant::detail::cuda_err_to_ult_status(cudaGetLastError());
}

} /* extern "C" */
