#include "runtime_internal.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>

#include <cuda_runtime.h>

#include "ult/core/ult_math.cuh"
#include "ult/core/ult_ptx.cuh"

namespace ult::detail {

constexpr int kRmsNormThreads = 256;
constexpr int kWarpSize       = 32;
constexpr int kNumWarps       = kRmsNormThreads / kWarpSize;

__global__ void rmsnorm_bf16_kernel(
    const uint16_t* __restrict__ x,
    const uint16_t* __restrict__ weight,
    uint16_t* __restrict__       out,
    int                          hidden_dim,
    float                        eps
) {
    const int row = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_id = tid / kWarpSize;
    const int lane_id = tid % kWarpSize;

    const std::size_t row_offset =
        static_cast<std::size_t>(row) * static_cast<std::size_t>(hidden_dim);
    const uint16_t* x_row = x + row_offset;
    uint16_t* out_row = out + row_offset;

    /* Pass 1: exact FP32 sum of squares with full-warp participation */
    float thread_sum_sq = 0.0f;
    for (int col = tid; col < hidden_dim; col += kRmsNormThreads) {
        const float v = ult::bf16_to_f32(x_row[col]);
        thread_sum_sq += v * v;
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
            /* Zero guard prevents 0*Inf=NaN on all-zero rows when eps==0,
             * while preserving IEEE NaN propagation when input contains NaN. */
            smem_warp_sums[0] = (denom == 0.0f) ? 0.0f : (1.0f / sqrtf(denom));
        }
    }
    __syncthreads();

    const float inv_rms = smem_warp_sums[0];

    /* Pass 2: normalize and scale with IEEE RNE BF16 rounding (NaN-safe) */
    for (int col = tid; col < hidden_dim; col += kRmsNormThreads) {
        const float v = ult::bf16_to_f32(x_row[col]);
        const float w = ult::bf16_to_f32(weight[col]);
        out_row[col] = ult::f32_to_bf16(v * inv_rms * w);
    }
}

ult_status_t query_device_info(int device_id, ult_device_info_t* out_info) {
    if (out_info == nullptr) {
        return ULT_ERR_INVALID_ARG;
    }

    int device_count = 0;
    const cudaError_t count_err = cudaGetDeviceCount(&device_count);
    if (count_err != cudaSuccess || device_count <= 0) {
        return ULT_ERR_CUDA;
    }
    if (device_id < 0 || device_id >= device_count) {
        return ULT_ERR_INVALID_ARG;
    }

    cudaDeviceProp prop{};
    const cudaError_t prop_err = cudaGetDeviceProperties(&prop, device_id);
    if (prop_err != cudaSuccess) {
        return ULT_ERR_CUDA;
    }

    std::memset(out_info, 0, sizeof(ult_device_info_t));
    out_info->device_id            = device_id;
    out_info->sm_major             = prop.major;
    out_info->sm_minor             = prop.minor;
    out_info->multiprocessor_count = prop.multiProcessorCount;
    out_info->warp_size            = prop.warpSize;
    out_info->total_global_mem     = prop.totalGlobalMem;
    out_info->shared_mem_per_block = prop.sharedMemPerBlock;
    std::snprintf(out_info->name, sizeof(out_info->name), "%s", prop.name);

    return ULT_OK;
}

ult_status_t launch_rmsnorm_bf16(
    const uint16_t* x,
    const uint16_t* weight,
    uint16_t*       out,
    int             rows,
    int             hidden_dim,
    float           eps,
    void*           stream
) {
    if (x == nullptr || weight == nullptr || out == nullptr) {
        return ULT_ERR_INVALID_ARG;
    }
    if (rows <= 0 || hidden_dim <= 0) {
        return ULT_ERR_INVALID_ARG;
    }
    if (!std::isfinite(eps) || eps < 0.0f) {
        return ULT_ERR_INVALID_ARG;
    }

    const cudaStream_t cuda_stream = static_cast<cudaStream_t>(stream);
    const dim3 grid(static_cast<unsigned int>(rows), 1u, 1u);
    const dim3 block(static_cast<unsigned int>(kRmsNormThreads), 1u, 1u);

    rmsnorm_bf16_kernel<<<grid, block, 0, cuda_stream>>>(
        x, weight, out, hidden_dim, eps);

    const cudaError_t err = cudaGetLastError();
    if (err == cudaErrorMemoryAllocation) {
        return ULT_ERR_OOM;
    }
    if (err != cudaSuccess) {
        return ULT_ERR_CUDA;
    }
    return ULT_OK;
}

ult_status_t l2_pin_window(
    const void* ptr,
    size_t      bytes,
    float       hit_ratio,
    void*       stream
) {
    if (ptr == nullptr || bytes == 0u) {
        return ULT_ERR_INVALID_ARG;
    }
    if (!std::isfinite(hit_ratio) || hit_ratio <= 0.0f) {
        return ULT_ERR_INVALID_ARG;
    }
    if (hit_ratio > 1.0f) {
        hit_ratio = 1.0f;
    }

    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        return ULT_ERR_CUDA;
    }
    int max_persist = 0;
    int max_window  = 0;
    if (cudaDeviceGetAttribute(&max_persist, cudaDevAttrMaxPersistingL2CacheSize, dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&max_window, cudaDevAttrMaxAccessPolicyWindowSize, dev) != cudaSuccess) {
        return ULT_ERR_CUDA;
    }
    if (max_persist <= 0 || max_window <= 0) {
        return ULT_ERR_UNSUPPORTED;
    }

    const size_t cap = static_cast<size_t>((max_persist < max_window) ? max_persist : max_window);
    const size_t clamped = (bytes < cap) ? bytes : cap;

    if (cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, static_cast<size_t>(max_persist)) != cudaSuccess) {
        return ULT_ERR_CUDA;
    }

    cudaStreamAttrValue attr{};
    attr.accessPolicyWindow.base_ptr  = const_cast<void*>(ptr);
    attr.accessPolicyWindow.num_bytes = clamped;
    attr.accessPolicyWindow.hitRatio  = hit_ratio;
    attr.accessPolicyWindow.hitProp   = cudaAccessPropertyPersisting;
    attr.accessPolicyWindow.missProp  = cudaAccessPropertyStreaming;

    const cudaError_t err = cudaStreamSetAttribute(
        static_cast<cudaStream_t>(stream),
        cudaStreamAttributeAccessPolicyWindow,
        &attr);
    return (err == cudaSuccess) ? ULT_OK : ULT_ERR_CUDA;
}

ult_status_t l2_reset_window(void* stream) {
    cudaStreamAttrValue attr{};
    attr.accessPolicyWindow.base_ptr  = nullptr;
    attr.accessPolicyWindow.num_bytes = 0u;
    attr.accessPolicyWindow.hitRatio  = 0.0f;
    attr.accessPolicyWindow.hitProp   = cudaAccessPropertyNormal;
    attr.accessPolicyWindow.missProp  = cudaAccessPropertyNormal;
    const cudaError_t err = cudaStreamSetAttribute(
        static_cast<cudaStream_t>(stream),
        cudaStreamAttributeAccessPolicyWindow,
        &attr);
    const cudaError_t lim_err = cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, 0u);
    return (err == cudaSuccess && lim_err == cudaSuccess) ? ULT_OK : ULT_ERR_CUDA;
}

} /* namespace ult::detail */
